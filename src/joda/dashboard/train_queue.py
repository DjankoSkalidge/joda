"""The Train queue: Training runs started one after the other, while nobody is at the Dashboard (ADR 0052).

The queue is the Project's runs that wait: their folders are there, with what was asked of them, and they
have not started (ADR 0055). Only their order, and whether the queue is paused, are in joda serve's memory.
When joda serve starts again, the runs that still wait are there, in the order they were queued, and paused.

A run's turn comes when no run trains or is tested in the Project (their locks say so; ADR 0013, 0023). It is
started as `joda train --run FOLDER`, which divides the Pool as it is then. A run refused then stays in the
queue with the reason, passed over, and the next one starts.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from pydantic import ValidationError

from joda.dashboard.commands import BadRequest, Commands, Refused, new_run, run_request, start_args
from joda.dashboard.models import Command, QueuedRun, TrainQueue, TrainRequest
from joda.errors import JodaError
from joda.project_layout import RUNS_DIR
from joda.run_request import EXIT_BUSY, RunRequest, discard_waiting, set_refused
from joda.training_run import RunState, read_record, run_state, running_in, waiting_runs

log = logging.getLogger(__name__)


class Queue:
    """The Project's Train queue, and the thread that starts its runs while any wait.

    `interval` is how often, in seconds, the thread looks whether the next run can start.
    """

    def __init__(self, project: Path, commands: Commands, interval: float = 2.0):
        self._runs = project / RUNS_DIR
        self._project = project
        self._commands = commands
        self._interval = interval
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._current: tuple[str, str] | None = None  # the command started for a run, and the run's name
        self._order: list[str] = []  # the runs' names, first to start first; the current one's included
        self._unwritten: dict[str, str] = {}  # why a run was refused, when its record could not be written
        # Left from an earlier joda serve: the GPU is not set going until somebody is there to resume.
        self._paused = any(entry.refused is None for entry in self._entries())

    # --- what the page asks for -----------------------------------------------------------------

    def state(self) -> TrainQueue:
        with self._lock:
            return TrainQueue(paused=self._paused, running=self._current[1] if self._current else None,
                              entries=self._entries())

    def add(self, request: TrainRequest) -> QueuedRun:
        """Create the run the Train dialog asks for, to wait for its turn after the others."""
        with self._lock:
            name = new_run(self._project, request).name
            entry = self._find(name)
            self._go()
            return entry

    def start(self, request: TrainRequest) -> Command:
        """Create a run and start it at once, ahead of those that wait; refused while another run trains.

        Done here, under the queue's lock, so the queue's thread never takes it for a run that waits.
        """
        with self._lock:
            self._note_ended()
            asked = run_request(self._project, request)  # what is wrong with the request is said first
            if holder := running_in(self._runs):
                raise Refused(f"another Training run is training or being tested in {self._runs}: "
                              f"{holder.describe()}; wait for it to finish, or stop it")
            if self._current is not None:
                raise Refused(f"Training run {self._current[1]} is starting; wait for it to finish, or stop it")
            run_dir = new_run(self._project, request, asked)
            try:
                command = self._launch(run_dir.name)
            except OSError:
                discard_waiting(run_dir)
                raise
            self._order.insert(0, run_dir.name)
            self._go()
            return command

    def remove(self, id: str) -> None:
        """Take a run out of the queue, and delete its folder: it never trained."""
        with self._lock:
            entry = self._find(id)
            try:
                discard_waiting(self._runs / entry.name)
            except JodaError as e:  # it has been started just now
                raise Refused(str(e)) from None

    def order(self, ids: list[str]) -> None:
        """Put the runs in this order; `ids` must name each queued run once."""
        with self._lock:
            if sorted(ids) != sorted(entry.id for entry in self._entries()):
                raise BadRequest("name every queued run once, in the order they are to start")
            self._order = [*([self._current[1]] if self._current else []), *ids]

    def retry(self, id: str) -> None:
        """Let a refused run wait for its turn again."""
        with self._lock:
            entry = self._find(id)
            try:
                set_refused(self._runs / entry.name, None)
            except JodaError as e:
                raise Refused(str(e)) from None
            self._unwritten.pop(entry.name, None)
            self._go()

    def pause(self) -> None:
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self._paused = False
            self._go()

    def run_stopped(self) -> None:
        """A run was stopped from the Dashboard: whoever stopped it is there, so the next does not start."""
        with self._lock:
            if any(entry.refused is None for entry in self._entries()):
                self._paused = True

    def close(self) -> None:
        """Stop the thread; a run it started keeps running."""
        with self._lock:
            self._closed = True
            thread = self._thread
        self._wake.set()
        if thread is not None:
            thread.join()

    def _entries(self) -> list[QueuedRun]:
        """The runs that wait, in order; not the one started last, whose process may not hold its lock yet."""
        waiting = {run_dir.name: record for run_dir, record in waiting_runs(self._runs)}
        current = self._current[1] if self._current else None
        self._order = [name for name in self._order if name in waiting or name == current]
        self._order += [name for name in waiting if name not in self._order]  # in the order they were queued
        self._unwritten = {name: reason for name, reason in self._unwritten.items() if name in waiting}
        return [self._entry(name, waiting[name]) for name in self._order if name != current]

    def _entry(self, name: str, record: dict) -> QueuedRun:
        refused = record.get("refused") or self._unwritten.get(name)
        try:
            request = _train_request(name, record)
        except (JodaError, ValidationError) as e:  # written by a newer joda, or by hand: it can only be removed
            request = TrainRequest(family=str(record.get("family")), name=name)
            refused = refused or f"its request cannot be read: {e}"
        return QueuedRun(id=name, name=name, request=request, queued=str(record.get("queued")), refused=refused)

    def _find(self, id: str) -> QueuedRun:
        for entry in self._entries():
            if entry.id == id:
                return entry
        raise Refused(f"no queued run {id}; it may have started already")

    # --- starting the runs ------------------------------------------------------------------------

    def _go(self) -> None:
        """Have the thread look at once, starting it when it is not running. Called holding the lock."""
        if self._closed:
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="joda-train-queue")
            self._thread.start()
        self._wake.set()

    def _loop(self) -> None:
        while True:
            try:
                self.step()
            except Exception:  # never let one bad turn end the queue
                log.exception("the Train queue could not start its next run")
            with self._lock:
                idle = self._current is None and not any(e.refused is None for e in self._entries())
                if self._closed or idle or (self._paused and self._current is None):
                    self._thread = None
                    return
            self._wake.wait(self._interval)
            self._wake.clear()

    def step(self) -> None:
        """Note how the run started last ended, and start the next one when its turn has come."""
        with self._lock:
            self._note_ended()
            if self._paused or self._current is not None:
                return
            turn = next((e for e in self._entries() if e.refused is None), None)
            if turn is None or running_in(self._runs):
                return
            try:
                self._launch(turn.name)
            except OSError as e:
                self._refuse(turn.name, str(e))

    def _launch(self, name: str) -> Command:
        command = self._commands.start("train", start_args(self._runs / name), run=name)
        self._current = (command.id, name)
        return command

    def _note_ended(self) -> None:
        """When the `joda train` started last has ended, see whether its run started."""
        if self._current is None:
            return
        id, name = self._current
        command = self._commands.record(id)
        if command is None or command.exit_code is None:
            return
        self._current = None
        run_dir = self._runs / name
        record = read_record(run_dir)
        if record is None or run_state(run_dir, record) is not RunState.WAITING:
            return  # it started; its folder says how it ended
        if command.exit_code == EXIT_BUSY or record.get("refused"):
            return  # another run was first, so its turn comes again; or it was refused, and says why
        # Anything else that ends it before it starts: passed over too, or it would be started for ever.
        self._refuse(name, self._commands.last_error(id) or f"train ended with exit code {command.exit_code}")

    def _refuse(self, name: str, reason: str) -> None:
        try:
            set_refused(self._runs / name, reason)
        except (JodaError, OSError):  # such as a full disk, which may be why it was refused
            self._unwritten[name] = reason
        self._wake.set()  # the next run need not wait


def _train_request(name: str, record: dict) -> TrainRequest:
    """What a waiting run was asked, as the Train dialog sends it."""
    asked = RunRequest.from_json(record["request"]).to_json()
    del asked["folder"]  # the Project's Pool
    return TrainRequest(**asked, name=name, note=record.get("note"))

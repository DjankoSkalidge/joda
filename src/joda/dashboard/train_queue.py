"""The Train queue: Training runs started one after the other, while nobody is at the Dashboard (ADR 0052).

The queue is `joda_train_queue.json` in the Project, so it outlasts joda serve, but only joda serve
starts the runs in it, and only while it runs. A queue that waited when joda serve started is paused:
a restart never sets the GPU going by itself.

A run's name is chosen when it is queued, so it is known, and taken, before it starts. Its turn comes
when no run trains or is tested in the Project (their locks say so; ADR 0013, 0023). It is checked
again then, as a run started from the Train dialog is, since the Pool may have changed since: a run
refused then stays in the queue with the reason, passed over, and the next one starts.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from pathlib import Path

from pydantic import ValidationError

from joda.atomic import atomic_replace
from joda.dashboard.commands import CLASS_MAPS_DIR, BadRequest, Commands, Refused, train_args
from joda.dashboard.models import QueuedRun, TrainQueue, TrainRequest
from joda.errors import JodaError
from joda.project_layout import RUNS_DIR
from joda.project_log import now
from joda.training_run import running_in

QUEUE_FILENAME = "joda_train_queue.json"
FORMAT_VERSION = 1
log = logging.getLogger(__name__)


class Queue:
    """The Project's Train queue, and the thread that starts its runs while any wait.

    `interval` is how often, in seconds, the thread looks whether the next run can start.
    """

    def __init__(self, project: Path, commands: Commands, interval: float = 2.0):
        self._project = project
        self._commands = commands
        self._interval = interval
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._current: tuple[str, QueuedRun] | None = None  # the command started for a run, and the run
        self._entries = self._read()
        self._paused = any(entry.refused is None for entry in self._entries)

    @property
    def path(self) -> Path:
        return self._project / QUEUE_FILENAME

    # --- what the page asks for -----------------------------------------------------------------

    def state(self) -> TrainQueue:
        with self._lock:
            return TrainQueue(paused=self._paused, running=self._current[1].name if self._current else None,
                              entries=list(self._entries))

    def taken(self) -> list[str]:
        """The names the queue holds for its runs, the one it started last included."""
        with self._lock:
            return [entry.name for entry in self._entries] + ([self._current[1].name] if self._current else [])

    def add(self, request: TrainRequest) -> QueuedRun:
        """Check a run as the Train dialog's Start does, give it its name, and queue it last."""
        with self._lock:
            _, name = train_args(self._project, request, taken=self.taken(), wait=True)
            entry = QueuedRun(id=uuid.uuid4().hex[:8], name=name, request=request, queued=now(), refused=None)
            self._entries.append(entry)
            self._save()
            self._go()
            return entry

    def remove(self, id: str) -> None:
        """Take a run out of the queue, with the Class map kept for it."""
        with self._lock:
            entry = self._find(id)
            self._entries.remove(entry)
            self._save()
            if entry.request.class_map is not None and not (self._project / RUNS_DIR / entry.name).exists():
                (self._project / CLASS_MAPS_DIR / f"{entry.name}.json").unlink(missing_ok=True)

    def order(self, ids: list[str]) -> None:
        """Put the runs in this order; `ids` must name each queued run once."""
        with self._lock:
            if sorted(ids) != sorted(entry.id for entry in self._entries):
                raise BadRequest("name every queued run once, in the order they are to start")
            by_id = {entry.id: entry for entry in self._entries}
            self._entries = [by_id[id] for id in ids]
            self._save()

    def retry(self, id: str) -> None:
        """Let a refused run wait for its turn again."""
        with self._lock:
            entry = self._find(id)
            self._replace(entry, entry.model_copy(update={"refused": None}))
            self._save()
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
            if any(entry.refused is None for entry in self._entries):
                self._paused = True

    def close(self) -> None:
        """Stop the thread; a run it started keeps running, and the queue stays in its file."""
        with self._lock:
            self._closed = True
            thread = self._thread
        self._wake.set()
        if thread is not None:
            thread.join()

    def _find(self, id: str) -> QueuedRun:
        for entry in self._entries:
            if entry.id == id:
                return entry
        raise Refused(f"no queued run {id}; it may have started already")

    def _replace(self, old: QueuedRun, new: QueuedRun) -> None:
        self._entries[self._entries.index(old)] = new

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
                idle = self._current is None and not any(e.refused is None for e in self._entries)
                if self._closed or idle or (self._paused and self._current is None):
                    self._thread = None
                    return
            self._wake.wait(self._interval)
            self._wake.clear()

    def step(self) -> None:
        """Note how the run started last ended, and start the next one when its turn has come."""
        with self._lock:
            runs = self._project / RUNS_DIR
            if self._current is not None:
                id, entry = self._current
                record = self._commands.record(id)
                if record is None or record.exit_code is None:
                    return
                self._current = None
                if not (runs / entry.name).exists():  # train ended before it made its run's folder
                    if running_in(runs):  # started from a terminal just before it: its turn comes again
                        self._entries.insert(0, entry)
                    else:
                        reason = self._commands.last_error(id) or f"train ended with exit code {record.exit_code}"
                        # Back where it was: after the runs refused before it, before those that wait.
                        place = next((i for i, e in enumerate(self._entries) if e.refused is None),
                                     len(self._entries))
                        self._entries.insert(place, entry.model_copy(update={"refused": reason}))
                    self._save()
            if self._paused:
                return
            turn = next((e for e in self._entries if e.refused is None), None)
            if turn is None or running_in(runs):
                return
            others = [e.name for e in self._entries if e is not turn]
            try:
                args, _ = train_args(self._project, turn.request.model_copy(update={"name": turn.name}),
                                     taken=others)
                record = self._commands.start("train", args, run=turn.name)
            except Refused as e:
                if running_in(runs):  # a run started just now: wait for it
                    return
                self._refuse(turn, str(e))
                return
            except (JodaError, OSError) as e:
                self._refuse(turn, str(e))
                return
            self._entries.remove(turn)
            self._save()
            self._current = (record.id, turn)

    def _refuse(self, entry: QueuedRun, reason: str) -> None:
        self._replace(entry, entry.model_copy(update={"refused": reason}))
        self._save()
        self._wake.set()  # the next run need not wait

    # --- the file ---------------------------------------------------------------------------------

    def _read(self) -> list[QueuedRun]:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        except OSError as e:
            raise JodaError(f"cannot read the Train queue {self.path}: {e}") from e
        try:
            data = json.loads(text)
            if not isinstance(data, dict) or data.get("version") != FORMAT_VERSION:
                raise ValueError(f"not a version {FORMAT_VERSION} Train queue")
            return [QueuedRun.model_validate(entry) for entry in data["entries"]]
        except (ValueError, KeyError, TypeError, ValidationError) as e:
            raise JodaError(f"cannot read the Train queue {self.path}: {e}; fix it, or delete it to empty "
                            "the queue") from None

    def _save(self) -> None:
        if not self._entries:
            self.path.unlink(missing_ok=True)
            return
        data = {"version": FORMAT_VERSION, "entries": [entry.model_dump(mode="json") for entry in self._entries]}
        with atomic_replace(self.path) as tmp:
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

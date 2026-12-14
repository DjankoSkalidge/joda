"""Inspections open in the Dashboard's own page, held by `joda serve` itself (ADR 0041).

An Inspection is the InspectionSession the inspect window shows, opened the same way
(`inspect_setup.open_inspection`), with the page as its UI. What takes a while (running
the model on a new image, on its tiles, or a scan for the nearest Mistake) runs on a
thread of its own, so no request waits on it: the page sees `busy` and asks again,
with `wait` to be answered as soon as it is done. Meanwhile, nothing else changes it,
as in the window; a scan can be stopped.

Inspecting never changes the folder, so an Inspection takes no lock on the Pool, and
several can be open at once, up to MAX_OPEN: each holds a model in memory.
"""

from __future__ import annotations

import itertools
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from joda.dashboard.commands import BadRequest, Refused
from joda.dashboard.models import (
    Busy,
    InspectionLabel,
    InspectionResult,
    InspectionState,
    InspectionSummary,
    InspectionView,
    GroundTruthBox,
    MistakeCount,
    PredictionBox,
)
from joda.errors import JodaError
from joda.inspect_setup import InspectOptions, InvalidOption, LoadModel, OpenedInspection, open_inspection
from joda.inspection import InspectionSession, Scan
from joda.palette import label_color
from joda.web_images import Images, Unreadable

log = logging.getLogger(__name__)

MAX_OPEN = 3  # each one holds its model in memory
WAIT_LONGEST = 10.0  # seconds a request may wait for a busy Inspection

Change = Callable[[InspectionSession], Scan | None]


class NoSuchInspection(JodaError):
    """No open Inspection has the id (it was closed, or the server restarted since)."""


def _load_detector(model: Path, min_score: float):
    from joda.detector import load_detector  # ONNX Runtime is only needed here

    return load_detector(model, min_score)


class Inspections:
    """The Inspections open in this server, by id."""

    def __init__(self, load_model: LoadModel = _load_detector, max_open: int = MAX_OPEN):
        self._load = load_model
        self._max = max_open
        self._lock = threading.Lock()
        self._open: dict[str, Inspection] = {}
        self._opening = 0
        self._numbers = itertools.count(1)

    def open(self, run: str, options: InspectOptions) -> InspectionState:
        """Open an Inspection with the run's model; refused as `joda inspect` would refuse it."""
        with self._lock:
            if len(self._open) + self._opening >= self._max:
                raise Refused(f"{self._max} Inspections are open already, each with its model in memory; "
                              "close one first")
            self._opening += 1
            id = f"{next(self._numbers)}"
        messages: list[str] = []
        try:
            opened = open_inspection(options, self._load, messages.append)
        except InvalidOption as e:
            raise BadRequest(str(e)) from None
        except JodaError as e:
            raise Refused(str(e)) from None
        finally:
            with self._lock:
                self._opening -= 1
        inspection = Inspection(id, run, options.folder, opened, messages)
        with self._lock:
            self._open[id] = inspection
        return inspection.start()

    def get(self, id: str) -> Inspection:
        with self._lock:
            inspection = self._open.get(id)
        if inspection is None:
            raise NoSuchInspection(f"no open Inspection {id!r}; it was closed, or joda serve was restarted since")
        return inspection

    def list(self) -> list[InspectionSummary]:
        with self._lock:
            open_now = list(self._open.values())
        return [inspection.summary() for inspection in open_now]

    def close(self, id: str) -> InspectionResult:
        """Close the Inspection; its Marked images are in the answer, and nowhere else."""
        with self._lock:
            inspection = self._open.pop(id, None)
        if inspection is None:
            raise NoSuchInspection(f"no open Inspection {id!r}; it was closed, or joda serve was restarted since")
        return inspection.close()


class _Job:
    """Something an Inspection does in the background."""

    def __init__(self, kind: str):
        self.kind = kind
        self.checking: int | None = None
        self.cancel = threading.Event()
        self.done = threading.Event()


class Inspection:
    """One InspectionSession and the page's requests to it.

    `_lock` is the session's: one thread at a time uses it, and a job holds it for a step
    at a time. `_status` guards what a request reads while a job runs; it is never held
    long, and it is taken inside `_lock`, never the other way round.
    """

    def __init__(self, id: str, run: str, folder: Path, opened: OpenedInspection, messages: list[str]):
        self.id = id
        self.run = run
        self.folder = folder
        self._session = opened.session
        self._labels = [InspectionLabel(name=label, color=label_color(i)) for i, label in enumerate(opened.labels)]
        self._messages = list(messages)
        self._lock = threading.Lock()
        self._status = threading.Lock()
        self._job: _Job | None = None
        self._where: dict[str, Any] = {}  # where the session was when the running job started
        self._problem: str | None = None
        self._closed = False
        self._images = Images()

    # --- what the page asks

    def start(self) -> InspectionState:
        """Show the first image; with Only Mistakes on, look for the first Mistake from it, as the window does."""
        with self._lock:
            s = self._session
            return self._after(s.scan(+1, from_current=True) if s.only_mistakes else None)

    def state(self, wait: float = 0) -> InspectionState:
        """The state now; while busy, after waiting up to `wait` seconds for it to be done."""
        with self._status:
            self._check_open()
            job = self._job
        if job is not None and wait > 0:
            job.done.wait(min(wait, WAIT_LONGEST))
        with self._status:
            if self._job is not None:
                return self._busy_state(self._job)
        with self._lock:
            with self._status:  # a job may have started meanwhile
                if self._job is not None:
                    return self._busy_state(self._job)
            return self._full_state()

    def browse(self, direction: int) -> InspectionState:
        return self._act(lambda s: s.browse(direction))

    def set_threshold(self, value: float) -> InspectionState:
        return self._act(lambda s: s.set_threshold(value))

    def set_marked(self, position: int, marked: bool) -> InspectionState:
        def mark(s: InspectionSession) -> None:
            if s.position[0] != position:
                raise Refused(f"the Inspection is at image {s.position[0]}, not {position}; it moved on")
            if s.is_marked != marked:
                s.toggle_mark()

        return self._act(mark)

    def set_only_mistakes(self, on: bool) -> InspectionState:
        return self._act(lambda s: s.set_only_mistakes(on))

    def set_tiled(self, on: bool) -> InspectionState:
        def tiles(s: InspectionSession) -> None:
            if not s.can_tile:
                raise Refused("this Inspection cannot run the model on tiles")
            if s.tiled != on:
                s.toggle_tiled()

        return self._act(tiles)

    def stop_scan(self) -> InspectionState:
        """Stop a scan for Mistakes on the last image it checked, as Esc does; nothing running is no error."""
        with self._status:
            self._check_open()
            job = self._job
        if job is not None:
            if job.kind != "scan":
                raise Refused("only a scan for Mistakes can be stopped; running the model on an image cannot")
            job.cancel.set()
        return self.state(wait=WAIT_LONGEST)

    def image(self, position: int) -> bytes:
        """The image at `position` (from 1), upright, as a JPEG; asked for by position, never by name."""
        images = self._session.images  # never changes, so this needs no lock
        if not 1 <= position <= len(images):
            raise NoSuchInspection(f"the Inspection has no image {position}")
        try:
            return self._images.get(self.folder / images[position - 1])
        except Unreadable as e:
            raise NoSuchInspection(str(e)) from None

    def summary(self) -> InspectionSummary:
        with self._status:
            where = self._where if self._job is not None else None
        if where is None:
            with self._lock:
                where = self._where_now()
        return InspectionSummary(id=self.id, run=self.run, folder=str(self.folder), position=where["position"],
                                 total=where["total"], marked=where["marked"])

    def close(self) -> InspectionResult:
        with self._status:
            self._closed = True
            job = self._job
        if job is not None:
            job.cancel.set()
        with self._lock:  # after the step a job is in
            s = self._session
            index, total = s.position
            return InspectionResult(marked=s.marked, stopped_at=s.image_name, position=index, total=total)

    # --- changes, and the jobs they start

    def _act(self, change: Change) -> InspectionState:
        self._refuse_while_busy()  # at once: a job's step can hold `_lock` for seconds
        with self._lock:
            self._refuse_while_busy()  # a job may have started meanwhile
            return self._after(change(self._session))

    def _refuse_while_busy(self) -> None:
        with self._status:
            self._check_open()
            if self._job is not None:
                raise Refused(f"the Inspection is busy {_DOING[self._job.kind]}; wait until it is done"
                              + (", or stop the scan" if self._job.kind == "scan" else ""))

    def _after(self, scan: Scan | None) -> InspectionState:
        """With `_lock` held: the state, or a job to run first when there is a scan or the model to run."""
        s = self._session
        if scan is not None:
            kind = "scan"
        elif s.tiles_pending:
            kind = "tiles"
        elif s.predictions_pending:
            kind = "model"
        else:
            return self._full_state()
        job = _Job(kind)
        if scan is not None:
            job.checking = min(scan.progress[0], len(s.images))
        with self._status:
            self._job, self._problem, self._where = job, None, self._where_now()
            state = self._busy_state(job)
        threading.Thread(target=self._work, args=(job, scan), daemon=True, name=f"joda-inspection-{self.id}").start()
        return state

    def _work(self, job: _Job, scan: Scan | None) -> None:
        try:
            if scan is not None:
                self._scan(job, scan)
            with self._lock:
                if not self._closed:  # the image it ends on, ready to show
                    _ = self._session.predictions
                    _ = self._session.error
        except Exception as e:  # a bug must not leave the Inspection busy for good
            log.exception("joda serve: Inspection %s failed in the background", self.id)
            with self._status:
                self._problem = f"{type(e).__name__}: {e}"
        finally:
            with self._status:
                self._job = None
            job.done.set()

    def _scan(self, job: _Job, scan: Scan) -> None:
        total = len(self._session.images)
        while True:
            with self._lock:
                if job.cancel.is_set():
                    scan.cancel()
                    return
                with self._status:
                    job.checking = min(scan.progress[0], total)
                if scan.step():
                    return

    # --- state -> page

    def _check_open(self) -> None:
        if self._closed:
            raise NoSuchInspection(f"Inspection {self.id} has been closed")

    def _where_now(self) -> dict[str, Any]:
        s = self._session
        index, total = s.position
        return dict(position=index, total=total, image=s.image_name, threshold=s.threshold, tiled=s.tiled,
                    only_mistakes=s.only_mistakes, is_marked=s.is_marked, marked=len(s.marked))

    def _fixed(self) -> dict[str, Any]:
        s = self._session
        return dict(id=self.id, run=self.run, folder=str(self.folder), labels=self._labels, messages=self._messages,
                    has_ground_truth=s.has_ground_truth, can_tile=s.can_tile)

    def _busy_state(self, job: _Job) -> InspectionState:
        """With `_status` held."""
        return InspectionState(**self._fixed(), **self._where, busy=Busy(kind=job.kind, checking=job.checking),
                               view=None, problem=None)  # type: ignore[arg-type]

    def _full_state(self) -> InspectionState:
        """With `_lock` held, and nothing left to run the model for."""
        s = self._session
        predictions = s.predictions
        from_tiles = {id(p) for p in s.tile_predictions}
        disagreement = s.disagreement
        ground_truth = s.ground_truth.lookup(s.image_name)[1] if s.ground_truth is not None else []
        status = s.ground_truth_status
        view = InspectionView(
            predictions=[PredictionBox(label=p.box.label, cx=p.box.cx, cy=p.box.cy, w=p.box.w, h=p.box.h,
                                       confidence=p.confidence, from_tiles=id(p) in from_tiles)
                         for p in predictions],
            ground_truth_boxes=[GroundTruthBox(label=b.label, cx=b.cx, cy=b.cy, w=b.w, h=b.h) for b in ground_truth],
            ground_truth_status=None if status is None else status.value,
            mistakes=None if disagreement is None else MistakeCount(missed=disagreement.missed,
                                                                    extra=disagreement.extra),
            in_test_reserve=s.in_test_reserve, error=s.error, notice=s.notice,
        )
        with self._status:
            problem = self._problem
        return InspectionState(**self._fixed(), **self._where_now(), busy=None, view=view, problem=problem)


_DOING = {
    "model": "running the model on the image",
    "tiles": "running the model on the image's tiles",
    "scan": "looking for the nearest Mistake",
}

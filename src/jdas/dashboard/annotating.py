"""Annotate on this computer, held by `jdas serve` itself and shown over the Dashboard (ADR 0047).

The same as Sort Boxes (jdas.dashboard.label_splitting) for a Label split. An image is annotated in an
AnnotationSession. On a phone or tablet it is served by a `jdas annotate --remote` process of its
own, which listens on the home network and so exposes much less than the Dashboard (ADR 0036).
On this computer there is no such reason, so, as with an Inspection (ADR 0041), the Dashboard
holds the session: one origin, no second link or port, and no window that needs a display.

Annotating changes the Pool. So the session holds the Pool's lock (ADR 0014) from when it opens
until it closes, as the command would for as long as it ran; at most one is open. It closes when
the page closes it (Close, or leaving the page) or when `jdas serve` stops, and then writes its
line in the Project log, as the command does. Like closing the window, that drops the current
image's unsaved Boxes: the page holds them until Save & Next.
"""

from __future__ import annotations

import shlex
import threading
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from jdas.annotate_setup import AnnotateOptions, annotate_args, open_annotation
from jdas.annotate_web.models import AnnotateCounts, AnnotateState, annotate_counts, annotate_state, why_stale
from jdas.annotation import AnnotationSession, Summary, log_annotate
from jdas.box import Box
from jdas.dashboard.commands import BadRequest, Refused
from jdas.errors import JdasError
from jdas.lock import LockHeld, hold_pool
from jdas.project_layout import POOL_DIR
from jdas.project_log import now as log_now
from jdas.suggestions import LoadModel
from jdas.web_images import Images, Unreadable

# Who holds the Pool's lock meanwhile, as the Dashboard and other commands show it.
HOLDER = "Annotate in the Dashboard (jdas serve)"


class NoAnnotating(JdasError):
    """No Annotate is open in this server (it was closed, or the server restarted since)."""


def _load_detector(model: Path, min_score: float):
    from jdas.detector import load_detector  # ONNX Runtime is only needed here, for Suggestions

    return load_detector(model, min_score)


@dataclass
class _Open:
    session: AnnotationSession
    folder: Path
    project: str
    started: str
    command_line: str  # what does the same from a terminal, for the Project log
    added: list[str]
    only: list[str] | None
    held: ExitStack


class Annotating:
    """The one Annotate open in this server, if any."""

    def __init__(self, load_model: LoadModel = _load_detector) -> None:
        self._load = load_model
        self._lock = threading.Lock()  # one request at a time opens, changes, reads or closes it
        self._open: _Open | None = None
        self._images = Images()

    def open(self, project: Path, options: AnnotateOptions) -> AnnotateState:
        """Open a session on the Pool's queue; refused at once, as `jdas annotate` would be."""
        folder = project / POOL_DIR
        with self._lock:
            if self._open is not None:
                raise Refused("Annotate is open already, in another tab of the Dashboard; close it there first")
            held = ExitStack()
            try:
                held.enter_context(hold_pool(folder, HOLDER))
            except LockHeld as e:
                raise Refused(str(e)) from None
            try:
                started = log_now()
                try:
                    opened = open_annotation(folder, options, self._load)
                except (Refused, BadRequest):
                    raise
                except JdasError as e:  # what annotate refuses: a Label to check that is being split, a model
                    raise Refused(str(e)) from None
                command_line = shlex.join(["jdas", "annotate", *annotate_args(folder, options)])
                if opened.session is None:
                    log_annotate(folder, started, command_line, Summary(), opened.added, opened.only, None,
                                 dashboard=True)
                    raise Refused(opened.nothing)
            except BaseException:
                held.close()
                raise
            self._open = _Open(opened.session, folder, project.resolve().name, started, command_line, opened.added,
                               opened.only, held)
            return annotate_state(opened.session, self._open.project)

    def state(self) -> AnnotateState:
        with self._lock:
            open_now = self._get()
            return annotate_state(open_now.session, open_now.project)

    def image(self, position: int) -> bytes:
        """The image at `position` in the queue, upright, as a JPEG; asked for by position, never by name."""
        with self._lock:
            path = self._get().session.path_at(position)
        if path is None:
            raise NoAnnotating(f"Annotate has no image {position}")
        try:
            return self._images.get(path)
        except Unreadable as e:
            raise NoAnnotating(str(e)) from None

    def save(self, position: int, boxes: list[Box]) -> AnnotateState:
        return self._change(position, lambda s: s.save_with(boxes))

    def skip(self, position: int) -> AnnotateState:
        return self._change(position, lambda s: s.skip())

    def discard(self, position: int) -> AnnotateState:
        return self._change(position, lambda s: s.discard())

    def previous(self, position: int) -> AnnotateState:
        return self._change(position, lambda s: s.previous(), previous=True)

    def close(self) -> AnnotateCounts:
        """Close it: write its Project log line and let go of the Pool. Unsaved Boxes are dropped."""
        with self._lock:
            open_now = self._get()
            self._open = None
            return _close(open_now)

    def close_all(self) -> None:
        """When `jdas serve` stops: close it, if one is open, so its log line is written."""
        with self._lock:
            open_now, self._open = self._open, None
        if open_now is not None:
            _close(open_now)

    def _change(self, position: int, change: Callable[[AnnotationSession], None],
                previous: bool = False) -> AnnotateState:
        with self._lock:
            open_now = self._get()
            if reason := why_stale(open_now.session, position, previous):
                raise Refused(reason)
            try:
                change(open_now.session)
            except ValueError as e:
                raise BadRequest(str(e)) from None
            return annotate_state(open_now.session, open_now.project)

    def _get(self) -> _Open:
        if self._open is None:
            raise NoAnnotating("Annotate is not open; it was closed, or jdas serve was restarted since")
        return self._open


def _close(open_now: _Open) -> AnnotateCounts:
    session = open_now.session
    try:
        log_annotate(open_now.folder, open_now.started, open_now.command_line, session.summary, open_now.added,
                     open_now.only, session.suggesting_from, dashboard=True)
    finally:
        open_now.held.close()
    return annotate_counts(session)

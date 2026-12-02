"""Sort Boxes on this computer, held by `jdas serve` itself and shown over the Dashboard (ADR 0046, ADR 0047).

A Label split's Boxes are sorted in a SplitSession. On a phone or tablet it is served by a
`jdas split-label --remote` process of its own, which listens on the home network and so
exposes much less than the Dashboard (ADR 0036). On this computer there is no such reason, so,
as with an Inspection, the Dashboard holds the session: one origin, no second link or port.
jdas.dashboard.annotating does the same for annotate.

Unlike an Inspection, sorting changes the Pool. So the session holds the Pool's lock (ADR 0014)
from when it opens until it closes, as the command would for as long as it ran; at most one is
open. It closes when the page closes it (Close, or leaving the page) or when `jdas serve` stops,
and then writes its line in the Project log, as the command does.
"""

from __future__ import annotations

import shlex
import threading
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from jdas.dashboard.commands import BadRequest, Refused
from jdas.dashboard.models import SortBoxesRequest
from jdas.errors import JdasError
from jdas.label_split_web.models import SplitCounts, SplitState, split_state, why_stale
from jdas.label_split import SplitSession, log_split, split_label_args
from jdas.lock import LockHeld, hold_pool
from jdas.pool import Pool, check_label_split
from jdas.project_layout import POOL_DIR
from jdas.project_log import now as log_now
from jdas.web_images import Images, Unreadable

# Who holds the Pool's lock meanwhile, as the Dashboard and other commands show it.
HOLDER = "Sort Boxes in the Dashboard (jdas serve)"


class NoLabelSplitting(JdasError):
    """No Sort Boxes is open in this server (it was closed, or the server restarted since)."""


@dataclass
class _Open:
    session: SplitSession
    folder: Path
    project: str
    action: str
    started: str
    command_line: str  # what does the same from a terminal, for the Project log
    held: ExitStack


class LabelSplitting:
    """The one Sort Boxes open in this server, if any."""

    def __init__(self) -> None:
        self._lock = threading.Lock()  # one request at a time opens, changes, reads or closes it
        self._open: _Open | None = None
        self._images = Images()

    def open(self, project: Path, request: SortBoxesRequest) -> SplitState:
        """Start the Label split and sort its Boxes, or continue it; refused at once, as split-label would be."""
        folder = project / POOL_DIR
        with self._lock:
            if self._open is not None:
                raise Refused("Sort Boxes is open already, in another tab of the Dashboard; close it there first")
            held = ExitStack()
            try:
                held.enter_context(hold_pool(folder, HOLDER))
            except LockHeld as e:
                raise Refused(str(e)) from None
            try:
                started = log_now()
                pool = Pool.open(folder)
                if request.action == "start":
                    into = _start(pool, request)
                    command_line = shlex.join(["jdas", "split-label", *split_label_args(folder, request.label, into)])
                elif pool.label_split is None:
                    raise Refused("no Label split is in progress")
                else:
                    command_line = shlex.join(["jdas", "split-label", *split_label_args(folder)])
                session = SplitSession(pool)
            except BaseException:
                held.close()
                raise
            self._open = _Open(session, folder, _project_name(project), request.action, started, command_line, held)
            return split_state(session, self._open.project)

    def state(self) -> SplitState:
        with self._lock:
            open_now = self._get()
            return split_state(open_now.session, open_now.project)

    def image(self, position: int) -> bytes:
        """The image of the Box at `position` in the queue, upright, as a JPEG; asked for by position, never by name."""
        with self._lock:
            path = self._get().session.path_at(position)
        if path is None:
            raise NoLabelSplitting(f"Sort Boxes has no Box {position}")
        try:
            return self._images.get(path)
        except Unreadable as e:
            raise NoLabelSplitting(str(e)) from None

    def sort(self, position: int, option: int) -> SplitState:
        return self._change(position, lambda s: s.sort(option))

    def delete(self, position: int) -> SplitState:
        return self._change(position, lambda s: s.delete())

    def skip(self, position: int) -> SplitState:
        return self._change(position, lambda s: s.skip())

    def back(self, position: int) -> SplitState:
        return self._change(position, lambda s: s.back(), back=True)

    def close(self) -> SplitCounts:
        """Close it: write its Project log line and let go of the Pool. Every decision is saved already."""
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

    def _change(self, position: int, change, back: bool = False) -> SplitState:
        with self._lock:
            open_now = self._get()
            if reason := why_stale(open_now.session, position, back):
                raise Refused(reason)
            try:
                change(open_now.session)
            except ValueError as e:
                raise BadRequest(str(e)) from None
            return split_state(open_now.session, open_now.project)

    def _get(self) -> _Open:
        if self._open is None:
            raise NoLabelSplitting("Sort Boxes is not open; it was closed, or jdas serve was restarted since")
        return self._open


def _start(pool: Pool, request: SortBoxesRequest) -> list[str]:
    """Start the Label split; the new Labels, as given."""
    if request.label is None:
        raise BadRequest("starting a Label split needs the Label to split")
    into = [label.strip() for label in request.into]
    running = pool.label_split
    try:
        check_label_split(pool.labels, request.label, into, running)
    except JdasError as e:
        raise (Refused if running is not None else BadRequest)(str(e)) from None
    try:
        pool.start_label_split(request.label, into)
    except JdasError as e:  # no Box has the Label
        raise Refused(str(e)) from None
    return into


def _close(open_now: _Open) -> SplitCounts:
    try:
        log_split(open_now.folder, open_now.started, open_now.command_line, open_now.session, open_now.action,
                  dashboard=True)
    finally:
        open_now.held.close()
    summary = open_now.session.summary
    return SplitCounts(sorted=summary.sorted_total, deleted=summary.deleted, skipped=summary.skipped)


def _project_name(project: Path) -> str:
    return project.resolve().name

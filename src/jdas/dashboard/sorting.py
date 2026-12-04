"""Sort Boxes on this computer, held by `jdas serve` itself and shown over the Dashboard (ADR 0050, ADR 0047).

An Attribute is set on a Label's Boxes in a SortSession. On a phone or tablet it is served by a
`jdas sort-boxes --remote` process of its own, which listens on the home network and so exposes
much less than the Dashboard (ADR 0036). On this computer there is no such reason, so, as with an
Inspection, the Dashboard holds the session: one origin, no second link or port.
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
from jdas.lock import LockHeld, hold_pool
from jdas.pool import Pool
from jdas.sorting import SortSession, log_sort, sort_boxes_args
from jdas.sorting_web.models import SortCounts, SortState, sort_counts, sort_state, why_stale
from jdas.project_layout import POOL_DIR
from jdas.project_log import now as log_now
from jdas.web_images import Images, Unreadable

# Who holds the Pool's lock meanwhile, as the Dashboard and other commands show it.
HOLDER = "Sort Boxes in the Dashboard (jdas serve)"


class NoSorting(JdasError):
    """No Sort Boxes is open in this server (it was closed, or the server restarted since)."""


@dataclass
class _Open:
    session: SortSession
    folder: Path
    project: str
    started: str
    command_line: str  # what does the same from a terminal, for the Project log
    held: ExitStack


class Sorting:
    """The one Sort Boxes open in this server, if any."""

    def __init__(self) -> None:
        self._lock = threading.Lock()  # one request at a time opens, changes, reads or closes it
        self._open: _Open | None = None
        self._images = Images()

    def open(self, project: Path, request: SortBoxesRequest) -> SortState:
        """Sort the Boxes of a Label's Attribute; refused at once, as sort-boxes would be."""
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
                try:
                    session = SortSession(Pool.open(folder), request.label, request.attribute)
                except JdasError as e:
                    raise Refused(str(e)) from None
                command_line = shlex.join(["jdas", "sort-boxes",
                                           *sort_boxes_args(folder, request.label, request.attribute)])
            except BaseException:
                held.close()
                raise
            self._open = _Open(session, folder, _project_name(project), started, command_line, held)
            return sort_state(session, self._open.project)

    def state(self) -> SortState:
        with self._lock:
            open_now = self._get()
            return sort_state(open_now.session, open_now.project)

    def image(self, position: int) -> bytes:
        """The image of the Box at `position` in the queue, upright, as a JPEG; asked for by position, never by name."""
        with self._lock:
            path = self._get().session.path_at(position)
        if path is None:
            raise NoSorting(f"Sort Boxes has no Box {position}")
        try:
            return self._images.get(path)
        except Unreadable as e:
            raise NoSorting(str(e)) from None

    def sort(self, position: int, option: int) -> SortState:
        return self._change(position, lambda s: s.sort(option))

    def delete(self, position: int) -> SortState:
        return self._change(position, lambda s: s.delete())

    def skip(self, position: int) -> SortState:
        return self._change(position, lambda s: s.skip())

    def back(self, position: int) -> SortState:
        return self._change(position, lambda s: s.back(), back=True)

    def close(self) -> SortCounts:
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

    def _change(self, position: int, change, back: bool = False) -> SortState:
        with self._lock:
            open_now = self._get()
            if reason := why_stale(open_now.session, position, back):
                raise Refused(reason)
            try:
                change(open_now.session)
            except ValueError as e:
                raise BadRequest(str(e)) from None
            return sort_state(open_now.session, open_now.project)

    def _get(self) -> _Open:
        if self._open is None:
            raise NoSorting("Sort Boxes is not open; it was closed, or jdas serve was restarted since")
        return self._open


def _close(open_now: _Open) -> SortCounts:
    try:
        log_sort(open_now.folder, open_now.started, open_now.command_line, open_now.session, dashboard=True)
    finally:
        open_now.held.close()
    return sort_counts(open_now.session)


def _project_name(project: Path) -> str:
    return project.resolve().name

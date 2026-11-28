"""The Project log: `jdas_log.jsonl` in a Project's root, one JSON line per thing that changed the Project.

annotate and add-to-pool (ADR 0016); reshuffle, train's start and end, and deleting a run (ADR 0038).

Only Pools inside a Project have one. Writing it never makes a command fail, and
reading it skips any line it cannot read.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path

from jdas.project import PROJECT_FILENAME, RUNS_DIR

LOG_FILENAME = "jdas_log.jsonl"
log = logging.getLogger(__name__)


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def project_of(pool_dir: Path) -> Path | None:
    """The Project a Pool is in, or None for a Pool outside a Project."""
    project = pool_dir.resolve().parent
    return project if (project / PROJECT_FILENAME).is_file() else None


def append_event(pool_dir: Path, event: dict) -> None:
    """Append one event to the log of the Project `pool_dir` is in; a warning when that fails."""
    project = project_of(pool_dir)
    if project is None:
        return
    line = (json.dumps(event, ensure_ascii=False) + "\n").encode()
    path = project / LOG_FILENAME
    try:
        # One write with O_APPEND: the line lands whole, after whatever is there.
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except OSError as e:
        log.warning("could not write to the Project log %s: %s", path, e)


def append_run_event(run_dir: Path, event: dict) -> None:
    """Append an event about a Training run, when its runs folder is a Project's `runs/` (ADR 0038).

    A run in another runs folder (`train --runs`) is not one the Dashboard lists, so it is not logged.
    """
    runs = run_dir.resolve().parent
    if runs.name == RUNS_DIR:
        append_event(runs, {**event, "run": run_dir.name})


def read_events(project: Path) -> list[dict]:
    """Every event in the Project's log, oldest first; lines that are not a JSON object are left out."""
    try:
        text = (project / LOG_FILENAME).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    events = []
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue  # damaged, or the end of a line still being written
        if isinstance(event, dict):
            events.append(event)
    return events

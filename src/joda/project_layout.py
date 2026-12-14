"""What a Project folder holds, by name (ADR 0010): its record, its Pool and its runs folder.

Imports nothing of joda's own, so any module can find its way around a Project, the Project
log included, without importing `joda.project` and everything that needs.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_FILENAME = "joda_project.json"
POOL_DIR = "pool"
RUNS_DIR = "runs"


def project_of(pool_dir: Path) -> Path | None:
    """The Project a Pool is in, or None for a Pool outside a Project."""
    project = pool_dir.resolve().parent
    return project if (project / PROJECT_FILENAME).is_file() else None

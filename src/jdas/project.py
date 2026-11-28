"""A Project: one Pool and the Training runs made from it, in one folder (see GLOSSARY.md, ADR 0010).

    PROJECT/
    ├── jdas_project.json   marks the folder as a Project; holds only a version and a date
    ├── pool/               the Pool
    └── runs/               the Training runs (train's default for a Pool in pool/)

Everything else about a Project is read from the Pool and its runs, never stored twice.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from jdas.errors import JdasError
from jdas.lock import hold_pool
from jdas.pool import (
    DEFAULT_RESERVE_FRACTION,
    DEFAULT_RESERVE_NEGATIVE_RATIO,
    METADATA_FILENAME,
    NegativeRatio,
    Pool,
    TestReserve,
    check_reserve_settings,
)

PROJECT_FILENAME = "jdas_project.json"
PROJECT_VERSION = 1
POOL_DIR = "pool"
RUNS_DIR = "runs"


@dataclass
class InitReport:
    folder: Path
    pool: Pool
    adopted: bool  # an existing pool/ was taken in, rather than a new one made


def resolve_pool(folder: Path) -> Path:
    """The Pool a folder stands for: a Project's pool/, or the folder itself."""
    return folder / POOL_DIR if (folder / PROJECT_FILENAME).is_file() else folder


def init_project(
    folder: Path,
    labels: list[str] | None,
    fraction: float | None = None,
    negative_ratio: NegativeRatio | None = None,
    command: str | None = None,
) -> InitReport:
    """Make `folder` a Project with a new Pool, or adopt the pool/ already in it.

    Nothing outside the new files is moved or changed. Reserve settings (None
    for the default) can only be chosen while no image of the Pool is decided.
    """
    if (folder / PROJECT_FILENAME).is_file():
        raise JdasError(f"{folder} is already a Project")
    if folder.exists() and not folder.is_dir():
        raise JdasError(f"{folder} is not a folder")
    pool_dir = folder / POOL_DIR
    adopting = pool_dir.is_dir()
    if folder.is_dir() and any(folder.iterdir()) and not adopting:
        raise JdasError(
            f"{folder} is not empty and holds no {POOL_DIR}/ to adopt; choose an empty or new folder"
        )
    check_reserve_settings(
        DEFAULT_RESERVE_FRACTION if fraction is None else fraction,
        DEFAULT_RESERVE_NEGATIVE_RATIO if negative_ratio is None else negative_ratio,
    )

    has_metadata = adopting and (pool_dir / METADATA_FILENAME).is_file()
    if not has_metadata and not labels:
        raise JdasError("a new Pool needs its Label set: pass --labels, e.g. --labels cat,dog")
    pool_dir.mkdir(parents=True, exist_ok=True)
    with hold_pool(pool_dir, command):  # one command changes a Pool at a time (ADR 0014)
        if has_metadata:
            pool = _adopt_pool(pool_dir, labels, fraction, negative_ratio)
        else:
            reserve = TestReserve(
                fraction=DEFAULT_RESERVE_FRACTION if fraction is None else fraction,
                negative_ratio=DEFAULT_RESERVE_NEGATIVE_RATIO if negative_ratio is None else negative_ratio,
            )
            pool = Pool.create(pool_dir, labels, {}, reserve=reserve)
    (folder / RUNS_DIR).mkdir(exist_ok=True)
    # Written last: a Project record means everything above is in place.
    record = {"version": PROJECT_VERSION, "created": datetime.now().isoformat(timespec="seconds")}
    (folder / PROJECT_FILENAME).write_text(json.dumps(record, indent=2) + "\n")
    return InitReport(folder, pool, adopting)


def _adopt_pool(pool_dir: Path, labels: list[str] | None, fraction, negative_ratio) -> Pool:
    pool = Pool.open(pool_dir)
    if labels and list(labels) != pool.labels:
        raise JdasError(
            f"{pool_dir} already has the Label set {', '.join(pool.labels)}; leave out --labels "
            "to keep it, or add Labels later with 'jdas annotate --labels'"
        )
    if fraction is not None or negative_ratio is not None:
        pool.set_reserve_settings(
            pool.reserve_fraction if fraction is None else fraction,
            pool.reserve_negative_ratio if negative_ratio is None else negative_ratio,
        )
    return pool

"""A Project: one Pool and the Training runs made from it, in one folder (see GLOSSARY.md, ADR 0010).

    PROJECT/
    ├── jdas_project.json   marks the folder as a Project; holds a version, a date and its name
    ├── pool/               the Pool
    └── runs/               the Training runs (train's default for a Pool in pool/)

Everything else about a Project is read from the Pool and its runs, never stored twice.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from jdas.atomic import atomic_replace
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
MAX_NAME_LENGTH = 80


@dataclass
class InitReport:
    folder: Path
    pool: Pool
    adopted: bool  # an existing pool/ was taken in, rather than a new one made


def project_name(project: Path) -> str:
    """The name the Project is shown by: the one set on the Dashboard, or its folder's (ADR 0039)."""
    try:
        record = json.loads((project / PROJECT_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    name = record.get("name") if isinstance(record, dict) else None
    return name if isinstance(name, str) and _name_problem(name) is None else project.name


def set_project_name(project: Path, name: str) -> str:
    """Write `name` into the Project's record, or take it out when it is empty; returns the name shown now.

    Only the `name` field changes; the record is replaced in one rename, so a reader never sees half
    of it (ADR 0039). A name is one line of at most MAX_NAME_LENGTH characters, spaces at the ends cut.
    """
    name = name.strip()
    if problem := _name_problem(name):
        raise ValueError(problem)
    path = project / PROJECT_FILENAME
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise JdasError(f"cannot read {path}: {e}") from None
    if not isinstance(record, dict):
        raise JdasError(f"{path} does not hold a JSON object; the name was not changed")
    record.pop("name", None)
    if name:
        record["name"] = name
    with atomic_replace(path) as temporary:
        temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return name or project.name


def _name_problem(name: str) -> str | None:
    if len(name) > MAX_NAME_LENGTH:
        return f"a Project's name is at most {MAX_NAME_LENGTH} characters; this one is {len(name)}"
    if any(not character.isprintable() for character in name):
        return "a Project's name is one line, without tabs or other control characters"
    return None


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
            assert labels, "a new Pool needs its Label set; checked above"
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

"""A Project: one Pool and the Training runs made from it, in one folder (see GLOSSARY.md, ADR 0010).

    PROJECT/
    ├── joda_project.json   marks the folder as a Project; holds a version, a date and its name
    ├── pool/               the Pool
    └── runs/               the Training runs (train's default for a Pool in pool/)

Everything else about a Project is read from the Pool and its runs, never stored twice.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from joda.atomic import atomic_replace
from joda.box import Box
from joda.errors import JodaError
from joda.lock import hold_pool
from joda.project_layout import POOL_DIR, PROJECT_FILENAME, RUNS_DIR
from joda.project_log import append_event
from joda.pool import (
    DEFAULT_RESERVE_FRACTION,
    DEFAULT_RESERVE_BACKGROUND_RATIO,
    METADATA_FILENAME,
    BackgroundRatio,
    Pool,
    TestReserve,
    check_reserve_settings,
)

PROJECT_VERSION = 1
MAX_NAME_LENGTH = 80


@dataclass
class InitReport:
    folder: Path
    pool: Pool
    adopted: bool  # an existing pool/ was taken in, rather than a new one made


@dataclass
class ImportReport:
    """What `init --from` made: the Project, and what came in from the dataset (ADR 0040)."""

    folder: Path
    pool: Pool
    format: str
    images: int
    annotated: int  # with Boxes
    background: int
    unannotated: int
    linked: int  # hard links; the rest are copies
    reserve_from_test_split: bool  # the dataset's test Split became the Test reserve
    warnings: list[str]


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
        raise JodaError(f"cannot read {path}: {e}") from None
    if not isinstance(record, dict):
        raise JodaError(f"{path} does not hold a JSON object; the name was not changed")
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
    background_ratio: BackgroundRatio | None = None,
    command: str | None = None,
) -> InitReport:
    """Make `folder` a Project with a new Pool, or adopt the pool/ already in it.

    Nothing outside the new files is moved or changed. Reserve settings (None
    for the default) can only be chosen while no image of the Pool is decided.
    """
    if (folder / PROJECT_FILENAME).is_file():
        raise JodaError(f"{folder} is already a Project")
    if folder.exists() and not folder.is_dir():
        raise JodaError(f"{folder} is not a folder")
    pool_dir = folder / POOL_DIR
    adopting = pool_dir.is_dir()
    if folder.is_dir() and any(folder.iterdir()) and not adopting:
        raise JodaError(
            f"{folder} is not empty and holds no {POOL_DIR}/ to adopt; choose an empty or new folder"
        )
    check_reserve_settings(
        DEFAULT_RESERVE_FRACTION if fraction is None else fraction,
        DEFAULT_RESERVE_BACKGROUND_RATIO if background_ratio is None else background_ratio,
    )

    has_metadata = adopting and (pool_dir / METADATA_FILENAME).is_file()
    if not has_metadata and not labels:
        raise JodaError("a new Pool needs its Label set: pass --labels, e.g. --labels cat,dog")
    pool_dir.mkdir(parents=True, exist_ok=True)
    with hold_pool(pool_dir, command):  # one command changes a Pool at a time (ADR 0014)
        if has_metadata:
            pool = _adopt_pool(pool_dir, labels, fraction, background_ratio)
        else:
            reserve = TestReserve(
                fraction=DEFAULT_RESERVE_FRACTION if fraction is None else fraction,
                background_ratio=DEFAULT_RESERVE_BACKGROUND_RATIO if background_ratio is None else background_ratio,
            )
            assert labels, "a new Pool needs its Label set; checked above"
            pool = Pool.create(pool_dir, labels, {}, reserve=reserve)
    (folder / RUNS_DIR).mkdir(exist_ok=True)
    # Written last: a Project record means everything above is in place.
    record = {"version": PROJECT_VERSION, "created": datetime.now().isoformat(timespec="seconds")}
    (folder / PROJECT_FILENAME).write_text(json.dumps(record, indent=2) + "\n")
    return InitReport(folder, pool, adopting)


def init_from_dataset(
    folder: Path,
    source: Path,
    fmt: str = "auto",
    labels: list[str] | None = None,
    fraction: float | None = None,
    background_ratio: BackgroundRatio | None = None,
    hardlink: bool = False,
    draw_reserve: bool = False,
    command: str | None = None,
) -> ImportReport:
    """Make `folder`, new or empty, a Project whose Pool holds the dataset in `source` (ADR 0040).

    `labels` picks and orders the dataset's Labels, or names its class IDs when it names none.
    The dataset's test Split becomes the Test reserve, unless `draw_reserve` or it has none.
    """
    from joda.dataset_import import import_into_pool, read_dataset

    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise JodaError(f"--from needs a new or empty PROJECT folder; {folder} is not one")
    if folder.resolve().is_relative_to(source.resolve()):
        raise JodaError(f"{folder} is inside {source}; put the Project somewhere else")
    ratio = DEFAULT_RESERVE_BACKGROUND_RATIO if background_ratio is None else background_ratio
    check_reserve_settings(DEFAULT_RESERVE_FRACTION if fraction is None else fraction, ratio)
    dataset = read_dataset(source, fmt, labels)
    chosen = list(labels) if labels else dataset.labels
    if unknown := [label for label in chosen if label not in dataset.labels]:
        raise JodaError(f"--labels {', '.join(unknown)}: not in the dataset, whose Labels are "
                        f"{', '.join(dataset.labels)}")

    started = datetime.now().isoformat(timespec="seconds")
    pool_dir = folder / POOL_DIR
    pool_dir.mkdir(parents=True)
    with hold_pool(pool_dir, command):  # one command changes a Pool at a time (ADR 0014)
        imported = import_into_pool(dataset, pool_dir, chosen, hardlink, started, source)
        annotations = imported.annotations
        test = set() if draw_reserve else imported.test
        if test:  # the dataset's own test Split, and its share for the images annotated later
            with_boxes = [name for name, boxes in annotations.items() if boxes]
            share = round(sum(name in test for name in with_boxes) / len(with_boxes), 2) if with_boxes else 0.0
            reserve = TestReserve(fraction=share if fraction is None else fraction, background_ratio=ratio,
                                  reserved=test, not_reserved=set(annotations) - test)
            check_reserve_settings(reserve.fraction, ratio)
            pool = Pool.create(pool_dir, chosen, annotations, reserve=reserve)
        else:
            reserve = TestReserve(fraction=DEFAULT_RESERVE_FRACTION if fraction is None else fraction,
                                  background_ratio=ratio)
            pool = Pool.create(pool_dir, chosen, annotations, reserve=reserve)
            pool.decide_undecided()
    (folder / RUNS_DIR).mkdir()
    # Written last: a Project record means everything above is in place.
    record = {"version": PROJECT_VERSION, "created": started}
    (folder / PROJECT_FILENAME).write_text(json.dumps(record, indent=2) + "\n")

    background = sum(1 for boxes in annotations.values() if not boxes)
    report = ImportReport(folder, pool, dataset.format, len(dataset.images), len(annotations) - background, background,
                          imported.unannotated, imported.linked, bool(test), dataset.warnings)
    append_event(pool_dir, {
        "event": "init", "started": started, "ended": datetime.now().isoformat(timespec="seconds"),
        "command": command, "source": str(source.resolve()), "format": dataset.format, "images": report.images,
        "annotated": report.annotated, "background": background, "unannotated": report.unannotated,
        "labels": chosen, "reserve_from_test_split": report.reserve_from_test_split,
    })
    return report


DEFAULT_EXAMPLE_IMAGES = 300
ANNOTATED_SHARE = 0.8  # of an example's pictures, when --annotated is not given: 240 of 300


@dataclass
class ExampleReport:
    """What `init --example` made: the Project, and its drawn pictures by what they are (ADR 0049)."""

    folder: Path
    pool: Pool
    example: str
    images: int
    annotated: int  # with Boxes
    background: int
    unannotated: int


def init_example(
    folder: Path,
    name: str,
    images: int = DEFAULT_EXAMPLE_IMAGES,
    annotated: int | None = None,
    seed: int | None = None,
    fraction: float | None = None,
    background_ratio: BackgroundRatio | None = None,
    command: str | None = None,
) -> ExampleReport:
    """Make `folder`, new or empty, a Project whose Pool holds `images` pictures drawn by the
    Example `name`, `annotated` of them with their Ground Truth saved (ADR 0049).

    The rest are Unannotated, for annotate; `annotated` None is ANNOTATED_SHARE of them.
    The same `seed` makes the same Project.
    """
    from joda.examples import example as find_example

    example = find_example(name)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise JodaError(f"--example needs a new or empty PROJECT folder; {folder} is not one")
    if images < 1:
        raise JodaError(f"--images {images}: an example needs at least 1 image")
    if annotated is None:
        annotated = round(images * ANNOTATED_SHARE)
    if not 0 <= annotated <= images:
        raise JodaError(f"--annotated {annotated}: must be between 0 and --images ({images})")
    ratio = DEFAULT_RESERVE_BACKGROUND_RATIO if background_ratio is None else background_ratio
    reserve = TestReserve(fraction=DEFAULT_RESERVE_FRACTION if fraction is None else fraction, background_ratio=ratio)
    check_reserve_settings(reserve.fraction, ratio)

    rng = random.Random(seed)
    saved = set(rng.sample(range(images), annotated))  # which pictures are annotated
    digits = max(4, len(str(images)))
    started = datetime.now().isoformat(timespec="seconds")
    pool_dir = folder / POOL_DIR
    pool_dir.mkdir(parents=True)
    annotations: dict[str, list[Box]] = {}
    with hold_pool(pool_dir, command):  # one command changes a Pool at a time (ADR 0014)
        for index in range(images):
            drawn = example.draw(rng)
            image_name = f"{index + 1:0{digits}d}.jpg"
            drawn.image.convert("RGB").save(pool_dir / image_name, "JPEG", quality=92)
            if index in saved:
                annotations[image_name] = list(drawn.boxes)
        pool = Pool.create(pool_dir, list(example.labels), annotations, reserve=reserve,
                           rng=random.Random(rng.random()))
        pool.decide_undecided()
    (folder / RUNS_DIR).mkdir()
    # Written last: a Project record means everything above is in place.
    record = {"version": PROJECT_VERSION, "created": started}
    (folder / PROJECT_FILENAME).write_text(json.dumps(record, indent=2) + "\n")

    background = sum(1 for boxes in annotations.values() if not boxes)
    report = ExampleReport(folder, pool, name, images, annotated - background, background, images - annotated)
    append_event(pool_dir, {
        "event": "init", "started": started, "ended": datetime.now().isoformat(timespec="seconds"),
        "command": command, "example": name, "seed": seed, "images": images, "annotated": report.annotated,
        "background": background, "unannotated": report.unannotated, "labels": list(example.labels),
    })
    return report


def _adopt_pool(pool_dir: Path, labels: list[str] | None, fraction, background_ratio) -> Pool:
    pool = Pool.open(pool_dir)
    if labels and list(labels) != pool.labels:
        raise JodaError(
            f"{pool_dir} already has the Label set {', '.join(pool.labels)}; leave out --labels "
            "to keep it, or add Labels later with 'joda annotate --labels'"
        )
    if fraction is not None or background_ratio is not None:
        pool.set_reserve_settings(
            pool.reserve_fraction if fraction is None else fraction,
            pool.reserve_background_ratio if background_ratio is None else background_ratio,
        )
    return pool

"""Structuring: turn a Pool into a Training set for a Training run (see GLOSSARY.md)."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import random
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from joda.box import Box
from joda.classes import Classes, choose_classes
from joda.errors import JodaError
from joda.pool import PROPORTIONAL, Pool
from joda.source_folders import left_out_images, normalize, source_folders
from joda.yolo_folder import DATA_YAML

SPLITS = ("train", "val", "test")
STRUCTURE_RECORD = "joda_structure.json"
DEFAULT_BACKGROUND_RATIO = 0.1
DEFAULT_VAL = 0.2  # the share of the images not reserved for Test that go to val


@dataclass
class Plan:
    """Which annotated image goes into which Split; nothing is written yet."""

    pool: Pool
    splits: dict[str, list[str]]
    seed: int
    options: Mapping[str, object]  # val, the Background ratio actually used, the Test reserve's settings, the Labels
    classes: Classes  # what it trains on, by class ID: each a Label's Boxes, or those with some values (ADR 0051)
    warnings: list[str] = field(default_factory=list)

    @property
    def labels(self) -> list[str]:
        """Its classes' names, by class ID: what data.yaml names."""
        return self.classes.names

    def boxes(self, name: str) -> list[Box]:
        """The image's Boxes of the Labels trained on, named by class; Boxes of other Labels are left out (ADR 0017).

        A Label trained by its values gives each Box the class that holds them (ADRs 0050, 0051).
        """
        return self.classes.boxes(self.pool.annotation(name) or [])

    def label_gaps(self) -> list[str]:
        """Short notes for each Label with no Boxes in a non-empty val or test Split."""
        gaps = []
        for split in ("val", "test"):
            if not self.splits[split]:
                continue
            present = {box.label for name in self.splits[split] for box in self.boxes(name)}
            gaps += [f"{split}: no {label}" for label in self.labels if label not in present]
        return gaps


def plan_training_set(
    pool: Pool,
    val: float = DEFAULT_VAL,
    backgrounds: float | None = None,
    seed: int | None = None,
    count: int | None = None,
    only_labels: list[str] | None = None,
    without_folders: list[str] | None = None,
    by: dict[str, str] | None = None,
    classes: Classes | None = None,
) -> Plan:
    """Divide the usable images: test is the Test reserve, the rest go to train and val.

    Only reads the Pool: annotate decides the Test reserve (ADR 0008), so every
    usable image must be decided already. With `only_labels`, only those Labels are
    trained on: Boxes of others are left out, and an image needs to be checked for
    those Labels only (ADR 0017). With `without_folders`, images from those Source
    folders are left out of train and val, but stay in test (ADR 0028). With `by`, those Labels are
    trained by that Attribute: a class per Choice, refused while a Box has it unset (ADR 0050).
    With `classes`, from a Class map, the run trains on those and on their Labels only (ADR 0051).
    """
    if classes is None:
        labels = _chosen_labels(pool, only_labels)
        classes = choose_classes(pool, labels, by)
    elif only_labels is not None or by:
        raise JodaError("a Class map names the classes and their Labels; give it without --only-labels or --classes")
    else:
        labels = [label for label in pool.labels if label in classes.labels]
    if count is not None and count < 1:
        raise JodaError(f"--count must be at least 1, got {count}")
    if not 0.0 <= val < 1.0:
        raise JodaError(f"--val must be at least 0 and below 1, got {val}")
    explicit_backgrounds = backgrounds is not None
    ratio = DEFAULT_BACKGROUND_RATIO if backgrounds is None else backgrounds
    if not 0.0 <= ratio < 1.0:
        raise JodaError(f"--backgrounds must be at least 0 and below 1, got {ratio}")
    if seed is None:
        seed = random.randrange(2**31)
    rng = random.Random(seed)

    warnings: list[str] = []
    names = _usable_images(pool, labels, warnings)
    if without_folders is not None:
        without_folders = [normalize(folder) for folder in without_folders]
        left_out = left_out_images(source_folders(pool), without_folders) - pool.reserved()
        if left_out & set(names):
            warnings.append(f"{len(left_out & set(names))} annotated images in left-out Source folders are left out")
        names = [n for n in names if n not in left_out]
    classes.check_sorted(pool, names, "train by it")
    undecided = [n for n in names if not pool.is_decided(n)]
    if undecided:
        raise JodaError(
            f"{len(undecided)} annotated images are not decided for the Test reserve yet; "
            f"run 'joda annotate {pool.folder}' once to decide them"
        )
    # Background for these Labels: an image whose only Boxes are of other Labels is one too (ADR 0017).
    background = {n for n in names if not any(box.label in labels for box in pool.annotation(n) or [])}
    reserved = {n for n in names if pool.is_reserved(n)}
    _check_reserve_backgrounds(pool, reserved, background, warnings)

    rest = [n for n in names if n not in reserved]
    rng.shuffle(rest)
    with_boxes = [n for n in rest if n not in background]
    backgrounds_only = [n for n in rest if n in background]
    if count is not None:
        if count > len(rest):
            warnings.append(
                f"--count {count} is more than the {len(rest)} usable images not reserved for Test; "
                "using them all"
            )
        else:
            # The Background ratio's share of `count` are Background images (as far
            # as they go), the rest are images with Boxes.
            wanted_backgrounds = min(round(ratio * count), len(backgrounds_only))
            with_boxes = with_boxes[: count - wanted_backgrounds]
            backgrounds_only = backgrounds_only[:wanted_backgrounds]

    # Share out images with Boxes and Background images separately, so that
    # leaving out surplus Background images later shrinks both Splits alike.
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": sorted(reserved)}
    for kind in (with_boxes, backgrounds_only):
        n_val = round(val * len(kind))
        splits["val"].extend(kind[:n_val])
        splits["train"].extend(kind[n_val:])

    # The test Split is the whole Test reserve, never trimmed, so it stays the
    # same between Training sets; its Background ratio was kept when reserving.
    _apply_background_ratio(splits, ("train", "val"), background, ratio, explicit_backgrounds, rng, warnings)

    for split, asked in (("train", True), ("val", val > 0)):
        if asked and not splits[split]:
            raise JodaError(
                f"the {split} Split would be empty ({len(names)} usable images); "
                "annotate more images or change --val"
            )
    if not splits["test"]:
        warnings.append("no images are reserved for Test yet, so there is no test Split; annotate more images")
    options: dict[str, object] = {
        "val": val, "backgrounds": ratio, "count": count,
        "reserve_fraction": pool.reserve_fraction, "reserve_background_ratio": pool.reserve_background_ratio,
    }
    if labels != pool.labels:
        options["only_labels"] = labels
    if without_folders:
        options["without_folders"] = without_folders
    if not classes.is_plain:
        options["classes"] = classes.record()
    return Plan(pool, {s: sorted(v) for s, v in splits.items()}, seed, options, classes, warnings)


def _chosen_labels(pool: Pool, only_labels: list[str] | None) -> list[str]:
    """The Labels to train on, in the Label set's order, so their class IDs are predictable."""
    if only_labels is None:
        return list(pool.labels)
    unknown = [label for label in only_labels if label not in pool.labels]
    if unknown:
        raise JodaError(f"--only-labels: {', '.join(unknown)} not in the Label set ({', '.join(pool.labels)})")
    if not only_labels:
        raise JodaError("--only-labels needs at least one Label")
    return [label for label in pool.labels if label in only_labels]


def _check_reserve_backgrounds(pool: Pool, reserved: set[str], background: set[str], warnings: list[str]) -> None:
    """Warn when the Test reserve holds 2 or more Background images fewer than its enforced ratio asks.

    That happens when many Background images were annotated before the images
    with Boxes: they were decided while the reserve still needed few of them.
    By default the reserve has no ratio of its own to fall short of (ADR 0037).
    """
    ratio = pool.reserve_background_ratio
    if ratio == PROPORTIONAL:  # the default: nothing to check
        return
    backgrounds = len(reserved & background)
    wanted = ratio / (1 - ratio) * (len(reserved) - backgrounds)
    if wanted - backgrounds >= 2:
        warnings.append(
            f"the Test reserve has {backgrounds / len(reserved):.0%} Background images, "
            f"below its {ratio:.0%}; Background images annotated from now on fill it up"
        )


def _usable_images(pool: Pool, labels: list[str], warnings: list[str]) -> list[str]:
    """Annotated images present in the folder, checked for `labels`, at most one per file stem."""
    unannotated = sum(1 for n in pool.images() if pool.annotation(n) is None and not pool.is_discarded(n))
    if unannotated:
        warnings.append(f"{unannotated} Unannotated images are left out")

    def unchecked(name: str) -> bool:
        checked = pool.checked_labels(name)
        return checked is not None and not set(labels) <= set(checked)

    incomplete = sum(1 for n in pool.images() if unchecked(n))
    if incomplete:
        which = "every Label" if labels == pool.labels else ", ".join(labels)
        warnings.append(f"{incomplete} Incomplete images (not checked for {which}) are left out")
    gone = [n for n in pool.missing_images() if pool.annotation(n) is not None]
    if gone:
        warnings.append(f"annotated but no longer in the folder, left out: {', '.join(gone)}")

    kept: dict[str, str] = {}  # stem -> image; label files are named by stem
    for name in pool.images():  # sorted, so the first in filename order wins
        if pool.annotation(name) is None or unchecked(name):
            continue
        stem = Path(name).stem
        if stem in kept:
            warnings.append(f"skipped {name} (same name as {kept[stem]})")
            continue
        kept[stem] = name
    return list(kept.values())


def _apply_background_ratio(
    splits: dict[str, list[str]],
    trimmed: tuple[str, ...],
    background: set[str],
    ratio: float,
    explicit: bool,
    rng: random.Random,
    warnings: list[str],
) -> None:
    """Leave out surplus Background images so each of the `trimmed` Splits has `ratio` of them.

    Images with Boxes are never left out. A shortfall is refused when the ratio
    was asked for explicitly, and only warned about for the default.
    """
    short = False
    best = 1.0  # the highest ratio every Split can reach
    for split in trimmed:
        names = splits[split]
        backgrounds = sorted(n for n in names if n in background)
        positives = len(names) - len(backgrounds)
        if names:
            best = min(best, len(backgrounds) / len(names))
        wanted = round(ratio * positives / (1 - ratio))
        if len(backgrounds) < wanted:
            short = True
            continue
        dropped = set(rng.sample(backgrounds, len(backgrounds) - wanted))
        splits[split] = [n for n in names if n not in dropped]

    if short:
        available = len(background)
        best = int(best * 100) / 100  # round down: that ratio is reachable
        if explicit:
            raise JodaError(
                f"only {available} Background images, too few for --backgrounds {ratio} "
                f"in every Split; at most {best:.2f}"
            )
        warnings.append(
            f"only {available} Background images, below the default {ratio}; using as many as possible"
        )


def write_yolo(plan: Plan, output: Path) -> None:
    """Write the Training set in Ultralytics YOLO layout into `output`.

    Images are hard links to the Pool's, so a Training set takes no extra space
    and keeps the exact pixels it was made from: annotate replaces an image it
    rewrites instead of changing it in place. Where linking is not possible,
    such as on another disk, images are copied. `output` must not exist or be
    empty; nothing is ever overwritten.
    """
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise JodaError(f"{output} is not empty; choose another output folder or delete it")
    output.mkdir(parents=True, exist_ok=True)
    for split, names in plan.splits.items():
        if not names:
            continue
        images_dir = output / "images" / split
        labels_dir = output / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            _link_or_copy(plan.pool.folder / name, images_dir / name)
            (labels_dir / f"{Path(name).stem}.txt").write_text(_label_file(plan, name))

    _write_data_yaml(plan, output)
    record = {
        "source": str(plan.pool.folder.resolve()),
        "seed": plan.seed,
        "options": {**plan.options, "format": "yolo"},
        "counts": {split: len(names) for split, names in plan.splits.items()},
        "test_fingerprint": _test_fingerprint(plan),
        "reserve_draw": plan.pool.reserve_draw,  # the Reserve draw the test Split comes from (ADR 0035)
    }
    (output / STRUCTURE_RECORD).write_text(json.dumps(record, indent=2) + "\n")


# Why a hard link can fail although copying would work: another filesystem, a
# filesystem without hard links, or too many links to one file. Any other error
# (a missing source, an existing target) is real and is not hidden behind a copy.
CANNOT_LINK = frozenset({errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP, errno.EOPNOTSUPP})


def _link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError as e:
        if e.errno not in CANNOT_LINK:
            raise
        shutil.copy2(source, target)


def _label_file(plan: Plan, name: str) -> str:
    """The YOLO label file of `name`: one `class cx cy w h` line per Box."""
    class_ids = {label: i for i, label in enumerate(plan.labels)}
    return "".join(
        f"{class_ids[b.label]} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}\n" for b in plan.boxes(name)
    )


def current_test_fingerprint(pool: Pool, classes: Classes | None = None) -> str | None:
    """The fingerprint a Training set on `classes` built from `pool` now would have (None: the whole Label set).

    The test Split is the usable part of the Test reserve, whatever the other options are, so
    it needs no Plan of the other Splits. None when no Training set can have these classes now:
    the Pool no longer has one of them, or a Box of them is unset (ADR 0050).
    """
    classes = classes or Classes.plain(list(pool.labels))
    if classes.missing(pool):
        return None
    tested = test_split(pool, classes.labels)
    try:
        classes.check_sorted(pool, tested, "test")
    except JodaError:
        return None
    return _test_fingerprint(Plan(pool, {"train": [], "val": [], "test": tested}, 0, {}, classes))


def test_split(pool: Pool, labels: list[str]) -> list[str]:
    """The usable images of the Test reserve, for `labels`: a Training set's test Split (ADR 0008)."""
    return [n for n in _usable_images(pool, labels, []) if pool.is_reserved(n)]


def test_fingerprint(plan: Plan) -> str | None:
    """The fingerprint of `plan`'s test Split; see _test_fingerprint."""
    return _test_fingerprint(plan)


def _test_fingerprint(plan: Plan) -> str | None:
    """A short hash of the test Split: its images, their Boxes and the Label set.

    Scores measured on test Splits with the same fingerprint can be compared
    (ADR 0008); None when there is no test Split.
    """
    if not plan.splits["test"]:
        return None
    h = hashlib.sha256(json.dumps(plan.labels).encode())
    for name in sorted(plan.splits["test"]):
        h.update(f"\0{name}\0{_label_file(plan, name)}".encode())
    return h.hexdigest()[:16]


def _write_data_yaml(plan: Plan, output: Path) -> None:
    # No 'path:' line: Ultralytics then uses the folder holding data.yaml, so a
    # Training set keeps working after it is moved. Strings are written
    # JSON-quoted, which is valid YAML for any label name.
    lines = []
    for split in SPLITS:
        if plan.splits[split]:
            lines.append(f"{split}: images/{split}")
    # nc as well: rfdetr's documented form has it (ADR 0031); Ultralytics counts names itself.
    lines.append(f"nc: {len(plan.labels)}")
    lines.append("names:")
    lines += [f"  {i}: {json.dumps(label)}" for i, label in enumerate(plan.labels)]
    (output / DATA_YAML).write_text("\n".join(lines) + "\n")


def summary_table(plan: Plan) -> str:
    """The images, Background images and Boxes per class in each Split, for a terminal."""
    labels = plan.labels
    rows = [["Split", "Images", "Backgrounds", "", *labels]]
    for split in SPLITS:
        names = plan.splits[split]
        if not names:
            continue
        backgrounds = sum(1 for n in names if not plan.boxes(n))
        per_label = {label: 0 for label in labels}
        for name in names:
            for box in plan.boxes(name):
                per_label[box.label] += 1
        rows.append([
            split, str(len(names)), str(backgrounds), f"({backgrounds / len(names):.0%})",
            *(str(per_label[label]) for label in labels),
        ])
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(w) if i == 0 else cell.rjust(w)
                  for i, (cell, w) in enumerate(zip(row, widths, strict=True)))
        for row in rows
    )

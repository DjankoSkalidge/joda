"""The structuring tool: turn a Pool into a Training set (see GLOSSARY.md)."""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from jdas.pool import Box, JdasError, Pool

SPLITS = ("train", "val", "test")
DEFAULT_NEGATIVE_RATIO = 0.1


@dataclass
class Plan:
    """Which annotated image goes into which Split; nothing is written yet."""

    pool: Pool
    splits: dict[str, list[str]]
    seed: int
    options: dict[str, float]  # val, test and the Negative ratio actually used
    warnings: list[str] = field(default_factory=list)

    def boxes(self, name: str) -> list[Box]:
        return self.pool.annotation(name) or []

    def label_gaps(self) -> list[str]:
        """Short notes for each Label with no Boxes in a non-empty val or test Split."""
        gaps = []
        for split in ("val", "test"):
            if not self.splits[split]:
                continue
            present = {box.label for name in self.splits[split] for box in self.boxes(name)}
            gaps += [f"{split}: no {label}" for label in self.pool.labels if label not in present]
        return gaps


def plan_training_set(
    pool: Pool,
    val: float = 0.2,
    test: float = 0.0,
    negatives: float | None = None,
    seed: int | None = None,
    count: int | None = None,
) -> Plan:
    if count is not None and count < 1:
        raise JdasError(f"--count must be at least 1, got {count}")
    for flag, value in (("--val", val), ("--test", test)):
        if not 0.0 <= value < 1.0:
            raise JdasError(f"{flag} must be at least 0 and below 1, got {value}")
    if val + test >= 1.0:
        raise JdasError(f"--val {val} and --test {test} leave nothing for train")
    explicit_negatives = negatives is not None
    ratio = negatives if explicit_negatives else DEFAULT_NEGATIVE_RATIO
    if not 0.0 <= ratio < 1.0:
        raise JdasError(f"--negatives must be at least 0 and below 1, got {ratio}")
    if seed is None:
        seed = random.randrange(2**31)
    rng = random.Random(seed)

    warnings: list[str] = []
    names = _usable_images(pool, warnings)
    rng.shuffle(names)

    total = len(names)
    negative = {n for n in names if not pool.annotation(n)}
    with_boxes = [n for n in names if n not in negative]
    negatives_only = [n for n in names if n in negative]
    if count is not None:
        if count > total:
            warnings.append(f"--count {count} is more than the {total} usable images; using them all")
        else:
            # The Negative ratio's share of `count` are Negative samples (as far
            # as they go), the rest are images with Boxes.
            wanted_negatives = min(round(ratio * count), len(negatives_only))
            with_boxes = with_boxes[: count - wanted_negatives]
            negatives_only = negatives_only[:wanted_negatives]

    # Share out images with Boxes and Negative samples separately, so that
    # leaving out surplus Negative samples later shrinks every Split alike.
    splits: dict[str, list[str]] = {s: [] for s in SPLITS}
    for kind in (with_boxes, negatives_only):
        for split, members in _assign(kind, val, test).items():
            splits[split].extend(members)

    _apply_negative_ratio(splits, negative, ratio, explicit_negatives, rng, warnings)

    asked = {"train": True, "val": val > 0, "test": test > 0}
    for split in SPLITS:
        if asked[split] and not splits[split]:
            raise JdasError(
                f"the {split} Split would be empty ({total} usable images); "
                "annotate more images or change --val/--test"
            )
    options = {"val": val, "test": test, "negatives": ratio, "count": count}
    return Plan(pool, {s: sorted(v) for s, v in splits.items()}, seed, options, warnings)


def _usable_images(pool: Pool, warnings: list[str]) -> list[str]:
    """Annotated images present in the folder, at most one per file stem."""
    unannotated = sum(1 for n in pool.images() if pool.annotation(n) is None and not pool.is_lost(n))
    if unannotated:
        warnings.append(f"{unannotated} Unannotated images are left out")
    incomplete = sum(1 for n in pool.images() if pool.is_incomplete(n))
    if incomplete:
        warnings.append(f"{incomplete} Incomplete images (not checked for every Label) are left out")
    gone = [n for n in pool.missing_images() if pool.annotation(n) is not None]
    if gone:
        warnings.append(f"annotated but no longer in the folder, left out: {', '.join(gone)}")

    kept: dict[str, str] = {}  # stem -> image; label files are named by stem
    for name in pool.images():  # sorted, so the first in filename order wins
        if pool.annotation(name) is None or pool.is_incomplete(name):
            continue
        stem = Path(name).stem
        if stem in kept:
            warnings.append(f"skipped {name} (same name as {kept[stem]})")
            continue
        kept[stem] = name
    return list(kept.values())


def _apply_negative_ratio(
    splits: dict[str, list[str]],
    negative: set[str],
    ratio: float,
    explicit: bool,
    rng: random.Random,
    warnings: list[str],
) -> None:
    """Leave out surplus Negative samples so each Split has `ratio` of them.

    Images with Boxes are never left out. A shortfall is refused when the ratio
    was asked for explicitly, and only warned about for the default.
    """
    short = False
    best = 1.0  # the highest ratio every Split can reach
    for split in SPLITS:
        names = splits[split]
        negatives = sorted(n for n in names if n in negative)
        positives = len(names) - len(negatives)
        if names:
            best = min(best, len(negatives) / len(names))
        wanted = round(ratio * positives / (1 - ratio))
        if len(negatives) < wanted:
            short = True
            continue
        dropped = set(rng.sample(negatives, len(negatives) - wanted))
        splits[split] = [n for n in names if n not in dropped]

    if short:
        available = len(negative)
        best = int(best * 100) / 100  # round down: that ratio is reachable
        if explicit:
            raise JdasError(
                f"only {available} Negative samples, too few for --negatives {ratio} "
                f"in every Split; at most {best:.2f}"
            )
        warnings.append(
            f"only {available} Negative samples, below the default {ratio}; using as many as possible"
        )


def _assign(names: list[str], val: float, test: float) -> dict[str, list[str]]:
    """Divide `names`, in the given (shuffled) order, over the Splits by the fractions."""
    n_test, n_val = round(test * len(names)), round(val * len(names))
    return {
        "test": names[:n_test],
        "val": names[n_test : n_test + n_val],
        "train": names[n_test + n_val :],
    }


def write_yolo(plan: Plan, output: Path) -> None:
    """Write the Training set in Ultralytics YOLO layout into `output`.

    `output` must not exist or be empty; nothing is ever overwritten.
    """
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise JdasError(f"{output} is not empty; choose another output folder or delete it")
    output.mkdir(parents=True, exist_ok=True)
    class_ids = {label: i for i, label in enumerate(plan.pool.labels)}
    for split, names in plan.splits.items():
        if not names:
            continue
        images_dir = output / "images" / split
        labels_dir = output / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copy2(plan.pool.folder / name, images_dir / name)
            lines = [
                f"{class_ids[b.label]} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}\n"
                for b in plan.boxes(name)
            ]
            (labels_dir / f"{Path(name).stem}.txt").write_text("".join(lines))

    _write_data_yaml(plan, output)
    record = {
        "source": str(plan.pool.folder.resolve()),
        "seed": plan.seed,
        "options": {**plan.options, "format": "yolo"},
        "counts": {split: len(names) for split, names in plan.splits.items()},
    }
    (output / "jdas_structure.json").write_text(json.dumps(record, indent=2) + "\n")


def _write_data_yaml(plan: Plan, output: Path) -> None:
    # No 'path:' line: Ultralytics then uses the folder holding data.yaml, so a
    # Training set keeps working after it is moved. Strings are written
    # JSON-quoted, which is valid YAML for any label name.
    lines = []
    for split in SPLITS:
        if plan.splits[split]:
            lines.append(f"{split}: images/{split}")
    lines.append("names:")
    lines += [f"  {i}: {json.dumps(label)}" for i, label in enumerate(plan.pool.labels)]
    (output / "data.yaml").write_text("\n".join(lines) + "\n")

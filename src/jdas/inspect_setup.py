"""Opening an Inspection: from inspect's options to an InspectionSession, for any UI.

`jdas inspect` opens it in the Tkinter window; the Dashboard opens it in its own page
(ADR 0041). Both refuse the same things, in the same order, and say the same things.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from jdas.classes import Classes, classes_of_model
from jdas.errors import JdasError
from jdas.inspection import (
    DEFAULT_THRESHOLD,
    JUDGED,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    STATUSES,
    InspectionSession,
    GroundTruth,
    PoolBoxes,
    find_images,
    ground_truth_for,
)
from jdas.pool import METADATA_FILENAME, Pool
from jdas.tiling import DEFAULT_OVERLAP, MAX_OVERLAP, MIN_OVERLAP, predict_tiles

if TYPE_CHECKING:
    from jdas.detector import Detector

Say = Callable[[str], None]
LoadModel = Callable[[Path, float], "Detector"]


class InvalidOption(JdasError):
    """An option outside its range; the command line shows it as a usage error."""


@dataclass(frozen=True)
class InspectOptions:
    """What `jdas inspect` is given, whoever gives it."""

    model: Path
    folder: Path
    min_confidence: float | None = None
    status: list[str] = field(default_factory=list)
    test_reserve: bool = False
    start_from: str | None = None
    mistakes: bool = False
    tiled: bool = False
    tile_overlap: float = DEFAULT_OVERLAP


@dataclass
class OpenedInspection:
    session: InspectionSession
    labels: list[str]  # every Label it can show, in the order they are coloured: the model's, then the Pool's


def open_inspection(options: InspectOptions, load_model: LoadModel, say: Say) -> OpenedInspection:
    """The session for `options`, with the model loaded; `say` is told what the user should know."""
    o = options
    if o.min_confidence is not None and not MIN_THRESHOLD <= o.min_confidence <= MAX_THRESHOLD:
        raise InvalidOption(f"--min-confidence must be from {MIN_THRESHOLD} to {MAX_THRESHOLD}")
    if not MIN_OVERLAP <= o.tile_overlap <= MAX_OVERLAP:
        raise InvalidOption(f"--tile-overlap must be from {MIN_OVERLAP} to {MAX_OVERLAP}")
    if not o.folder.is_dir():
        raise JdasError(f"{o.folder} is not a folder")
    if o.mistakes and o.status and not {STATUSES[s] for s in o.status} & JUDGED:
        raise JdasError(
            f"--mistakes judges only annotated and background images; --status {' '.join(o.status)} has none"
        )
    images = find_images(o.folder)
    if not images:
        raise JdasError(f"no images in {o.folder} or its subfolders")
    if (o.test_reserve or o.status) and not (o.folder / METADATA_FILENAME).exists():
        flag = "--test-reserve" if o.test_reserve else "--status"
        raise JdasError(f"{flag} needs a Pool, a folder with a {METADATA_FILENAME}; {o.folder} has none")
    if o.mistakes and ground_truth_for(o.folder, images, None) is None:  # refused before the model loads
        _count_judged(o.folder, images, None, say)

    model = load_model(o.model, MIN_THRESHOLD)
    say(f"Model {o.model.name} on the {model.device}, Labels: {', '.join(model.labels)}")
    # The Pool's Boxes are read as the model's classes: a Label trained by an Attribute by its Choice (ADR 0050).
    classes = classes_of_model(o.model, list(model.labels))
    if o.test_reserve:
        images = _images_in_test_reserve(o.folder, images, classes.labels, say)
    if o.status:
        images = _images_with_status(o.folder, images, o.status, classes, say)
    ground_truth = ground_truth_for(o.folder, images, classes)
    if o.mistakes:
        _count_judged(o.folder, images, ground_truth, say)
    start = _start_index(o, images)
    labels = list(model.labels)
    if isinstance(ground_truth, PoolBoxes):
        labels += [label for label in ground_truth.pool.labels if label not in labels]
        say(f"Ground Truth from {METADATA_FILENAME}")
    elif ground_truth is not None:
        say("Ground Truth from YOLO label files")

    threshold = o.min_confidence
    if threshold is None:
        threshold = starting_threshold(o.model, say)
    tile, overlap = model.input_size, o.tile_overlap
    session = InspectionSession(
        o.folder, images, model.predict, threshold, ground_truth, start, o.mistakes, labels=list(model.labels),
        predict_tiles=lambda image: predict_tiles(model.predict, image, tile, overlap), tiled=o.tiled,
    )
    say(f"Tiles of {tile[0]}x{tile[1]} with overlap {overlap}: {'on' if o.tiled else 'off'}, T toggles")
    return OpenedInspection(session, labels)


def starting_threshold(model: Path, say: Say = lambda _message: None) -> float:
    """Where an Inspection starts: the run's best-F1 threshold, within the slider's range, or the default."""
    from jdas.training_run import best_confidence

    best = best_confidence(model)
    if best is None:
        return DEFAULT_THRESHOLD
    threshold = round(min(max(best, MIN_THRESHOLD), MAX_THRESHOLD), 2)
    say(f"Confidence threshold {threshold:.2f}: where F1 was best when this run was tested")
    return threshold


def _start_index(options: InspectOptions, images: list[str]) -> int:
    if options.start_from is None:
        return 0
    if options.start_from in images:
        return images.index(options.start_from)
    if options.status and (options.folder / options.start_from).is_file():
        raise JdasError(f"--start-from {options.start_from} is not one of the {' or '.join(options.status)} images")
    raise JdasError(f"--start-from {options.start_from} is not an image in {options.folder}")


def _count_judged(folder: Path, images: list[str], ground_truth: GroundTruth | None, say: Say) -> None:
    """Say how many of the images can be judged for Mistakes; refuse when none can (ADR 0025)."""
    if ground_truth is None:
        raise JdasError(
            f"--mistakes needs Ground Truth: a Pool, or a Training set with YOLO label files; {folder} has neither"
        )
    judged = sum(1 for name in images if ground_truth.lookup(name)[0] in JUDGED)
    if not judged:
        raise JdasError(f"no annotated or background images in {folder} to judge for Mistakes")
    say(f"{judged} of {len(images)} images can be judged for Mistakes (annotated or background)")


def _images_in_test_reserve(folder: Path, images: list[str], model_labels: list[str], say: Say) -> list[str]:
    """The images a run on the model's Labels is tested on now: the Pool's Test reserve (ADR 0027)."""
    from jdas.structure import test_split

    pool = Pool.open(folder)
    labels = [label for label in pool.labels if label in model_labels]
    if not labels:
        raise JdasError(f"none of the model's Labels ({', '.join(model_labels)}) is in the Pool's Label set "
                        f"({', '.join(pool.labels)})")
    reserved = set(test_split(pool, labels))
    kept = [name for name in images if name in reserved]
    if not kept:
        raise JdasError(f"the Test reserve of {folder} has no usable images for {', '.join(labels)}")
    say(f"{len(kept)} images in the Test reserve, as they are now")
    return kept


def _images_with_status(folder: Path, images: list[str], statuses: list[str], classes: Classes,
                        say: Say) -> list[str]:
    pool = PoolBoxes(Pool.open(folder), classes)
    wanted = {STATUSES[s] for s in statuses}
    kept = [name for name in images if pool.lookup(name)[0] in wanted]
    if not kept:
        raise JdasError(f"no {' or '.join(statuses)} images in {folder}")
    say(f"{len(kept)} of {len(images)} images are {' or '.join(statuses)}")
    return kept

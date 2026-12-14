"""Inspection: browsing a folder with a model's Predictions, independent of any GUI toolkit.

An Inspection never changes anything in the folder.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageOps

from joda.box import Box, iou
from joda.classes import Classes
from joda.detector import Prediction
from joda.media import SOURCE_IMAGE_EXTENSIONS
from joda.pool import METADATA_FILENAME, Pool
from joda.scoring import MATCH_IOU, MAX_THRESHOLD, MIN_THRESHOLD
from joda.tiling import merge
from joda.yolo_folder import DATA_YAML, read_data_yaml_names, yolo_label_path

THRESHOLD_STEP = 0.05
DEFAULT_THRESHOLD = 0.25  # as in Ultralytics


def find_images(folder: Path) -> list[str]:
    """Every image under `folder`, subfolders included, as sorted relative POSIX paths.

    Hidden files and folders are left out.
    """
    found = []
    for directory, subfolders, filenames in folder.walk():
        subfolders[:] = [name for name in subfolders if not name.startswith(".")]
        for filename in filenames:
            if not filename.startswith(".") and Path(filename).suffix.lower() in SOURCE_IMAGE_EXTENSIONS:
                found.append((directory / filename).relative_to(folder).as_posix())
    return sorted(found)


# --- Ground Truth -----------------------------------------------------------


class GroundTruthStatus(enum.Enum):
    """What is known about an image's Ground Truth; the value is shown to the user."""

    ANNOTATED = "annotated"
    BACKGROUND = "Background image"
    INCOMPLETE = "Incomplete"
    UNANNOTATED = "Unannotated"
    DISCARDED = "Discarded"
    NO_LABEL_FILE = "no label file"
    UNREADABLE = "unreadable label file"


# The Pool statuses `joda inspect --status` filters on, by the name given on the command line.
STATUSES = {
    "annotated": GroundTruthStatus.ANNOTATED,
    "background": GroundTruthStatus.BACKGROUND,
    "incomplete": GroundTruthStatus.INCOMPLETE,
    "unannotated": GroundTruthStatus.UNANNOTATED,
    "discarded": GroundTruthStatus.DISCARDED,
}


# The statuses whose Ground Truth is complete enough to judge Predictions by (ADR 0025).
JUDGED = {GroundTruthStatus.ANNOTATED, GroundTruthStatus.BACKGROUND}


class GroundTruth(Protocol):
    def lookup(self, name: str) -> tuple[GroundTruthStatus, list[Box]]:
        """The status and Ground Truth of an image, by its path relative to the folder."""
        ...

    def in_test_reserve(self, name: str) -> bool:
        """Whether the image is reserved for Test; only a Pool knows."""
        ...


class PoolBoxes:
    """Ground Truth from the Metadata file in the folder's root.

    `classes` are the model's (None: the Label set's, each Label its own class). Their Labels are
    the ones an image is judged by: an image checked for those is complete, and one with no Boxes
    of them is a Background image, as in a Training set with only those Labels (ADR 0017). Each
    Box is named by its class, as the model learned it (ADR 0050); a Box of no class keeps its
    Label. Every Box is still returned, to show.
    """

    def __init__(self, pool: Pool, classes: Classes | None = None):
        self.pool = pool
        self.classes = classes or Classes.plain(list(pool.labels))
        self.labels = [label for label in pool.labels if label in self.classes.labels] or list(pool.labels)

    def lookup(self, name: str) -> tuple[GroundTruthStatus, list[Box]]:
        if self.pool.is_discarded(name):
            return GroundTruthStatus.DISCARDED, []
        boxes = self.pool.annotation(name)
        if boxes is None:
            return GroundTruthStatus.UNANNOTATED, []
        boxes = [self._named(box) for box in boxes]
        if not set(self.labels) <= set(self.pool.checked_labels(name) or []):
            return GroundTruthStatus.INCOMPLETE, boxes
        judged = any(box.label in self.labels or self.classes.named(box.label) for box in boxes)
        return (GroundTruthStatus.ANNOTATED if judged else GroundTruthStatus.BACKGROUND), boxes

    def _named(self, box: Box) -> Box:
        # A Box whose class is its own Label stays as it is, values and all: the Pool summary counts them.
        name = self.classes.of(box)
        return box if name is None or name == box.label else Box(name, box.cx, box.cy, box.w, box.h)

    def in_test_reserve(self, name: str) -> bool:
        return self.pool.is_reserved(name)


class YoloLabelBoxes:
    """Ground Truth from the YOLO label files of a Training set.

    Label numbers are named from the data.yaml next to the `images` folder, or
    else from `fallback_names` (the model's labels).
    """

    def __init__(self, folder: Path, fallback_names: list[str]):
        self.folder = folder.resolve()
        self.fallback = dict(enumerate(fallback_names))
        self._names: dict[Path, dict[int, str]] = {}

    def lookup(self, name: str) -> tuple[GroundTruthStatus, list[Box]]:
        label_path = yolo_label_path(self.folder / name)
        if label_path is None or not label_path.is_file():
            return GroundTruthStatus.NO_LABEL_FILE, []
        names = self._names_for(label_path)
        try:
            boxes = []
            for line in label_path.read_text().splitlines():
                if not line.strip():
                    continue
                number, cx, cy, w, h = line.split()[:5]
                label = names.get(int(number), number)
                boxes.append(Box(label, float(cx), float(cy), float(w), float(h)))
        except (OSError, UnicodeDecodeError, ValueError):
            return GroundTruthStatus.UNREADABLE, []
        return (GroundTruthStatus.ANNOTATED if boxes else GroundTruthStatus.BACKGROUND), boxes

    def in_test_reserve(self, name: str) -> bool:
        return False

    def _names_for(self, label_path: Path) -> dict[int, str]:
        # The Training set root is the folder holding the `labels` folder.
        root = next(p for p in label_path.parents if p.name == "labels").parent
        if root not in self._names:
            self._names[root] = read_data_yaml_names(root / DATA_YAML) or self.fallback
        return self._names[root]


def ground_truth_for(folder: Path, images: list[str], classes: Classes | None) -> GroundTruth | None:
    """Where the folder's Ground Truth comes from, or None if it has none.

    A Metadata file in the folder's root wins; otherwise YOLO label files are
    used when at least one image has one. `classes`: the model's; None before
    a model is loaded.
    """
    if (folder / METADATA_FILENAME).exists():
        return PoolBoxes(Pool.open(folder), classes)
    source = YoloLabelBoxes(folder, classes.names if classes is not None else [])
    for name in images:
        path = yolo_label_path(source.folder / name)
        if path is not None and path.is_file():
            return source
    return None


# --- Mistakes (ADR 0025) ---------------------------------------------------------------

@dataclass(frozen=True)
class Disagreement:
    """How an image's Predictions differ from its Ground Truth."""

    missed: int  # Ground Truth Boxes no Prediction matches
    extra: int  # Predictions matching no Ground Truth Box

    @property
    def is_mistake(self) -> bool:
        return bool(self.missed or self.extra)


def compare(predictions: list[Prediction], ground_truth: list[Box]) -> Disagreement:
    """Match Predictions to Ground Truth Boxes, the most confident Prediction first.

    A Prediction takes the unmatched Ground Truth Box with its Label that it overlaps most,
    if their IoU is at least MATCH_IOU. A wrong Label is so one missed and one extra.
    """
    unmatched = list(ground_truth)
    extra = 0
    for prediction in sorted(predictions, key=lambda p: p.confidence, reverse=True):
        p = prediction.box
        candidates = [(iou(p, box), i) for i, box in enumerate(unmatched) if box.label == p.label]
        best = max(candidates, default=(0.0, -1))
        if best[0] >= MATCH_IOU:
            del unmatched[best[1]]
        else:
            extra += 1
    return Disagreement(missed=len(unmatched), extra=extra)


class Scan:
    """A search for the nearest Mistake, one image per step so a window stays responsive.

    The session moves along as images are checked. Found, it stays at the Mistake;
    not found, it goes back to where the scan started; cancelled, it stays at the
    last image checked.
    """

    def __init__(self, session: InspectionSession, direction: int, from_current: bool):
        self._session = session
        self._direction = direction
        self._start = session._index
        self._next = session._index if from_current else session._index + direction
        self.found: bool | None = None

    @property
    def done(self) -> bool:
        return self.found is not None

    @property
    def progress(self) -> tuple[int, int]:
        """The image to check next, counted from 1, and how many there are."""
        return self._next + 1, len(self._session.images)

    def step(self) -> bool:
        """Check one image; True when the scan is done."""
        if self.done:
            return True
        s = self._session
        if not 0 <= self._next < len(s.images):
            s._move(self._start)
            word = "after" if self._direction > 0 else "before"
            s.notice = f"no more Mistakes {word} this at threshold {s.threshold:.2f}"
            self.found = False
            return True
        s._move(self._next)
        self._next += self._direction
        if s.disagreement is not None and s.disagreement.is_mistake:
            self.found = True
        return self.done

    def cancel(self) -> None:
        if not self.done:
            self.found = False


# --- the session ---------------------------------------------------------------


class InspectionSession:
    def __init__(
        self,
        folder: Path,
        images: list[str],
        predict: Callable[[Image.Image], list[Prediction]],
        threshold: float = DEFAULT_THRESHOLD,
        ground_truth: GroundTruth | None = None,
        start: int = 0,
        only_mistakes: bool = False,
        labels: list[str] | None = None,
        predict_tiles: Callable[[Image.Image], list[Prediction]] | None = None,
        tiled: bool = False,
    ):
        if not images:
            raise ValueError("an Inspection needs at least one image")
        if not 0 <= start < len(images):
            raise ValueError(f"start {start} is outside the {len(images)} images")
        self.folder = folder
        self.images = list(images)
        self._predict = predict
        self.threshold = threshold
        self.ground_truth = ground_truth
        self.labels = None if labels is None else list(labels)  # the model's; only their Boxes are judged
        self.show_ground_truth = False
        self.only_mistakes = only_mistakes and ground_truth is not None
        self.notice: str | None = None  # what the last scan has to say, until the image changes
        self._index = start
        self._marked: set[str] = set()
        self._predictions: dict[str, list[Prediction]] = {}
        self._errors: dict[str, str] = {}
        # Tiled inspection (ADR 0029): the tiles' Predictions, cached apart from the whole
        # image's, so switching tiles off and on again never runs the model again.
        self._predict_tiles = predict_tiles
        self.tiled = tiled and predict_tiles is not None
        self._tile_predictions: dict[str, list[Prediction]] = {}
        self._tile_errors: dict[str, str] = {}
        self._merged: tuple[str, float, list[Prediction]] | None = None
        self._image: tuple[str, Image.Image | None] | None = None

    # --- where we are

    @property
    def image_name(self) -> str:
        return self.images[self._index]

    @property
    def image_path(self) -> Path:
        return self.folder / self.image_name

    @property
    def position(self) -> tuple[int, int]:
        return self._index + 1, len(self.images)

    def browse(self, direction: int) -> Scan | None:
        """Next (+1) or Previous (-1): moved at once, or with Only Mistakes on, a Scan to the nearest Mistake to run."""
        if self.only_mistakes:
            return self.scan(direction)
        if direction > 0:
            self.next()
        else:
            self.previous()
        return None

    def next(self) -> None:
        self._move(min(self._index + 1, len(self.images) - 1))

    def previous(self) -> None:
        self._move(max(self._index - 1, 0))

    def _move(self, index: int) -> None:
        if index != self._index:
            self.notice = None
        self._index = index

    # --- the current image and its Predictions

    @property
    def image(self) -> Image.Image | None:
        """The current image, upright per its EXIF tag; None if it cannot be read."""
        name = self.image_name
        if self._image is None or self._image[0] != name:
            try:
                with Image.open(self.image_path) as raw:
                    picture = ImageOps.exif_transpose(raw).convert("RGB")
            except (OSError, Image.DecompressionBombError) as e:
                self._errors[name] = f"cannot read the image: {e}"
                picture = None
            self._image = (name, picture)
        return self._image[1]

    @property
    def error(self) -> str | None:
        """Why the current image or its Predictions could not be shown, if so."""
        self._all_predictions()
        if self.tiled:
            self._all_tile_predictions()
            return self._errors.get(self.image_name) or self._tile_errors.get(self.image_name)
        return self._errors.get(self.image_name)

    def _all_predictions(self) -> list[Prediction]:
        name = self.image_name
        if name not in self._predictions:
            picture = self.image
            found: list[Prediction] = []
            if picture is not None:
                try:
                    found = self._predict(picture)
                except Exception as e:  # a model failing on one image must not end the Inspection
                    self._errors[name] = f"the model failed on this image: {e}"
            self._predictions[name] = found
        return self._predictions[name]

    def _all_tile_predictions(self) -> list[Prediction]:
        """The current image's tile Predictions, at every confidence, not yet merged; run once per image."""
        name = self.image_name
        if self._predict_tiles is None or name in self._errors:  # no image, or the model already failed on it
            return []
        if name not in self._tile_predictions:
            picture = self.image
            found: list[Prediction] = []
            if picture is not None:
                try:
                    found = self._predict_tiles(picture)
                except Exception as e:  # as for the whole image: shown, not fatal
                    self._tile_errors[name] = f"the model failed on a tile of this image: {e}"
            self._tile_predictions[name] = found
        return self._tile_predictions[name]

    @property
    def predictions(self) -> list[Prediction]:
        """The current image's Predictions at or above the Confidence threshold, best first.

        With tiles on, those of the tiles that add to the whole image's are among them.
        """
        whole = [p for p in self._all_predictions() if p.confidence >= self.threshold]
        if not self.tiled:
            return whole
        return sorted([*whole, *self.tile_predictions], key=lambda p: p.confidence, reverse=True)

    @property
    def tile_predictions(self) -> list[Prediction]:
        """The Predictions that tiles add at the Confidence threshold; none with tiles off (ADR 0029)."""
        if not self.tiled:
            return []
        name = self.image_name
        if self._merged is None or self._merged[:2] != (name, self.threshold):
            whole = [p for p in self._all_predictions() if p.confidence >= self.threshold]
            tiles = [p for p in self._all_tile_predictions() if p.confidence >= self.threshold]
            self._merged = (name, self.threshold, merge(whole, tiles))
        return self._merged[2]

    @property
    def predictions_pending(self) -> bool:
        """Whether showing the current image will first read it and run the model on it."""
        return self.image_name not in self._predictions

    @property
    def tiles_pending(self) -> bool:
        """Whether showing the current image will first run the model on its tiles."""
        name = self.image_name
        return self.tiled and name not in self._tile_predictions and name not in self._errors

    @property
    def can_tile(self) -> bool:
        return self._predict_tiles is not None

    def toggle_tiled(self) -> None:
        if self.can_tile:
            self.tiled = not self.tiled

    # --- Confidence threshold

    def set_threshold(self, value: float) -> None:
        """Set the Confidence threshold, kept within its limits and to two decimals."""
        self.threshold = round(min(max(value, MIN_THRESHOLD), MAX_THRESHOLD), 2)

    def raise_threshold(self) -> None:
        self.set_threshold(self.threshold + THRESHOLD_STEP)

    def lower_threshold(self) -> None:
        self.set_threshold(self.threshold - THRESHOLD_STEP)

    # --- Ground Truth

    @property
    def has_ground_truth(self) -> bool:
        return self.ground_truth is not None

    def toggle_ground_truth(self) -> None:
        if self.has_ground_truth:
            self.show_ground_truth = not self.show_ground_truth

    @property
    def ground_truth_status(self) -> GroundTruthStatus | None:
        return None if self.ground_truth is None else self.ground_truth.lookup(self.image_name)[0]

    @property
    def ground_truth_boxes(self) -> list[Box]:
        """The current image's Ground Truth, when it is switched on."""
        if self.ground_truth is None or not self.show_ground_truth:
            return []
        return self.ground_truth.lookup(self.image_name)[1]

    # --- Mistakes

    def toggle_only_mistakes(self) -> None:
        if self.has_ground_truth:
            self.only_mistakes = not self.only_mistakes

    def set_only_mistakes(self, on: bool) -> Scan | None:
        """Only Mistakes on or off; switched on away from a Mistake, a Scan from this image to run."""
        if on != self.only_mistakes:
            self.toggle_only_mistakes()
            if self.only_mistakes and not (self.disagreement and self.disagreement.is_mistake):
                return self.scan(+1, from_current=True)
        return None

    @property
    def disagreement(self) -> Disagreement | None:
        """How the current image's Predictions differ from its Ground Truth at the threshold.

        None when the image is not judged: it has no complete Ground Truth, or the model
        could not run on it.
        """
        if self.ground_truth is None:
            return None
        status, boxes = self.ground_truth.lookup(self.image_name)
        if status not in JUDGED:
            return None
        predictions = self.predictions
        if self.error:
            return None
        if self.labels is not None:  # a Box of a Label the model does not know is no Mistake of the model's
            boxes = [box for box in boxes if box.label in self.labels]
        return compare(predictions, boxes)

    def scan(self, direction: int, from_current: bool = False) -> Scan:
        """A search for the nearest Mistake: forward (+1) or back (-1), from the next image or this one."""
        return Scan(self, direction, from_current)

    @property
    def in_test_reserve(self) -> bool:
        return self.ground_truth is not None and self.ground_truth.in_test_reserve(self.image_name)

    # --- Marked images

    @property
    def is_marked(self) -> bool:
        return self.image_name in self._marked

    def toggle_mark(self) -> None:
        self._marked ^= {self.image_name}

    @property
    def marked(self) -> list[str]:
        """The Marked images, in folder order."""
        return [name for name in self.images if name in self._marked]

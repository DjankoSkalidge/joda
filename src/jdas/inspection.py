"""Inspection: browsing a folder with a model's Predictions, independent of any GUI toolkit.

An Inspection never changes anything in the folder.
"""

from __future__ import annotations

import enum
import json
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageOps

from jdas.detector import Prediction
from jdas.media import IMAGE_EXTENSIONS
from jdas.pool import METADATA_FILENAME, Box, Pool

MIN_THRESHOLD = 0.05
MAX_THRESHOLD = 0.95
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
            if not filename.startswith(".") and Path(filename).suffix.lower() in IMAGE_EXTENSIONS:
                found.append((directory / filename).relative_to(folder).as_posix())
    return sorted(found)


# --- Manual Boxes -----------------------------------------------------------


class ManualStatus(enum.Enum):
    """What is known about an image's Manual Boxes; the value is shown to the user."""

    ANNOTATED = "annotated"
    NEGATIVE = "Negative sample"
    INCOMPLETE = "Incomplete"
    UNANNOTATED = "Unannotated"
    LOST = "Lost"
    NO_LABEL_FILE = "no label file"
    UNREADABLE = "unreadable label file"


class ManualBoxes(Protocol):
    def lookup(self, name: str) -> tuple[ManualStatus, list[Box]]:
        """The status and Manual Boxes of an image, by its path relative to the folder."""
        ...


class PoolBoxes:
    """Manual Boxes from the Metadata file in the folder's root."""

    def __init__(self, pool: Pool):
        self.pool = pool

    def lookup(self, name: str) -> tuple[ManualStatus, list[Box]]:
        if self.pool.is_lost(name):
            return ManualStatus.LOST, []
        boxes = self.pool.annotation(name)
        if boxes is None:
            return ManualStatus.UNANNOTATED, []
        if self.pool.is_incomplete(name):
            return ManualStatus.INCOMPLETE, boxes
        return (ManualStatus.ANNOTATED if boxes else ManualStatus.NEGATIVE), boxes


def yolo_label_path(image: Path) -> Path | None:
    """Where Ultralytics looks for an image's label file: its last `images` folder becomes `labels`."""
    parts = image.parts
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            return Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
    return None


def read_data_yaml_names(path: Path) -> dict[int, str] | None:
    """The `names` of a YOLO data.yaml, in either the mapping or the list form; None if unreadable.

    Only the forms jdas and Ultralytics write are understood, so no YAML library is needed.
    """
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    for i, line in enumerate(lines):
        if not line.startswith("names:"):
            continue
        inline = line[len("names:") :].strip()
        if inline.startswith("["):
            items = [item for item in inline.strip("[]").split(",") if item.strip()]
            return {n: _unquote(item) for n, item in enumerate(items)} or None
        names = {}
        for entry in lines[i + 1 :]:
            if not entry.startswith((" ", "\t")):
                break
            key, sep, value = entry.strip().partition(":")
            if not sep or not key.strip().isdigit():
                return None
            names[int(key)] = _unquote(value)
        return names or None
    return None


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text[1:-1]
    if len(text) >= 2 and text[0] == text[-1] == "'":
        return text[1:-1].replace("''", "'")
    return text


class YoloLabelBoxes:
    """Manual Boxes from the YOLO label files of a Training set.

    Label numbers are named from the data.yaml next to the `images` folder, or
    else from `fallback_names` (the model's labels).
    """

    def __init__(self, folder: Path, fallback_names: list[str]):
        self.folder = folder.resolve()
        self.fallback = dict(enumerate(fallback_names))
        self._names: dict[Path, dict[int, str]] = {}

    def lookup(self, name: str) -> tuple[ManualStatus, list[Box]]:
        label_path = yolo_label_path(self.folder / name)
        if label_path is None or not label_path.is_file():
            return ManualStatus.NO_LABEL_FILE, []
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
            return ManualStatus.UNREADABLE, []
        return (ManualStatus.ANNOTATED if boxes else ManualStatus.NEGATIVE), boxes

    def _names_for(self, label_path: Path) -> dict[int, str]:
        # The Training set root is the folder holding the `labels` folder.
        root = next(p for p in label_path.parents if p.name == "labels").parent
        if root not in self._names:
            self._names[root] = read_data_yaml_names(root / "data.yaml") or self.fallback
        return self._names[root]


def manual_boxes_for(folder: Path, images: list[str], model_labels: list[str]) -> ManualBoxes | None:
    """Where the folder's Manual Boxes come from, or None if it has none.

    A Metadata file in the folder's root wins; otherwise YOLO label files are
    used when at least one image has one.
    """
    if (folder / METADATA_FILENAME).exists():
        return PoolBoxes(Pool.open(folder))
    source = YoloLabelBoxes(folder, model_labels)
    for name in images:
        path = yolo_label_path(source.folder / name)
        if path is not None and path.is_file():
            return source
    return None


# --- the session ---------------------------------------------------------------


class InspectionSession:
    def __init__(
        self,
        folder: Path,
        images: list[str],
        predict: Callable[[Image.Image], list[Prediction]],
        threshold: float = DEFAULT_THRESHOLD,
        manual: ManualBoxes | None = None,
    ):
        if not images:
            raise ValueError("an Inspection needs at least one image")
        self.folder = folder
        self.images = list(images)
        self._predict = predict
        self.threshold = threshold
        self.manual = manual
        self.show_manual = False
        self._index = 0
        self._marked: set[str] = set()
        self._predictions: dict[str, list[Prediction]] = {}
        self._errors: dict[str, str] = {}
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

    def next(self) -> None:
        self._index = min(self._index + 1, len(self.images) - 1)

    def previous(self) -> None:
        self._index = max(self._index - 1, 0)

    # --- the current image and its Predictions

    @property
    def image(self) -> Image.Image | None:
        """The current image, upright per its EXIF tag; None if it cannot be read."""
        name = self.image_name
        if self._image is None or self._image[0] != name:
            try:
                with Image.open(self.image_path) as raw:
                    picture = ImageOps.exif_transpose(raw).convert("RGB")
            except OSError as e:
                self._errors[name] = f"cannot read the image: {e}"
                picture = None
            self._image = (name, picture)
        return self._image[1]

    @property
    def error(self) -> str | None:
        """Why the current image or its Predictions could not be shown, if so."""
        self._all_predictions()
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

    @property
    def predictions(self) -> list[Prediction]:
        """The current image's Predictions at or above the Confidence threshold, best first."""
        return [p for p in self._all_predictions() if p.confidence >= self.threshold]

    # --- Confidence threshold

    def set_threshold(self, value: float) -> None:
        """Set the Confidence threshold, kept within its limits and to two decimals."""
        self.threshold = round(min(max(value, MIN_THRESHOLD), MAX_THRESHOLD), 2)

    def raise_threshold(self) -> None:
        self.set_threshold(self.threshold + THRESHOLD_STEP)

    def lower_threshold(self) -> None:
        self.set_threshold(self.threshold - THRESHOLD_STEP)

    # --- Manual Boxes

    @property
    def has_manual(self) -> bool:
        return self.manual is not None

    def toggle_manual(self) -> None:
        if self.has_manual:
            self.show_manual = not self.show_manual

    @property
    def manual_status(self) -> ManualStatus | None:
        return None if self.manual is None else self.manual.lookup(self.image_name)[0]

    @property
    def manual_boxes(self) -> list[Box]:
        """The current image's Manual Boxes, when they are switched on."""
        if self.manual is None or not self.show_manual:
            return []
        return self.manual.lookup(self.image_name)[1]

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

"""A dataset folder and its Metadata file (see GLOSSARY.md)."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

METADATA_FILENAME = "jdas_metadata.json"
FORMAT_VERSION = 1
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class JdasError(Exception):
    """A problem the user must fix; the message is shown to them as-is."""


@dataclass(frozen=True)
class Box:
    """A rectangle with one Label; geometry is YOLO-style, normalised to 0-1."""

    label: str
    cx: float
    cy: float
    w: float
    h: float


class Dataset:
    def __init__(
        self,
        folder: Path,
        labels: list[str],
        annotations: dict[str, list[Box]],
        lost: set[str],
    ):
        self.folder = folder
        self.labels = labels
        self._annotations = annotations
        self._lost = lost

    @property
    def metadata_path(self) -> Path:
        return self.folder / METADATA_FILENAME

    @classmethod
    def open(cls, folder: Path | str, labels: list[str] | None = None) -> Dataset:
        folder = Path(folder)
        if labels is not None:
            _check_labels(labels)
        path = folder / METADATA_FILENAME
        if not path.exists():
            if not labels:
                raise JdasError(
                    f"No {METADATA_FILENAME} in {folder} yet: "
                    "pass the Label set with --labels on the first run"
                )
            return cls(folder, list(labels), {}, set())
        stored_labels, annotations, lost = _parse_metadata(path)
        return cls(folder, _merge_labels(stored_labels, labels), annotations, lost)

    @classmethod
    def create(cls, folder: Path, labels: list[str], annotations: dict[str, list[Box]]) -> Dataset:
        """Write a new Metadata file in `folder` in one go."""
        _check_labels(labels)
        dataset = cls(folder, list(labels), dict(annotations), set())
        dataset._write()
        return dataset

    def images(self) -> list[str]:
        return sorted(
            p.name
            for p in self.folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    def queue(self, redo: list[str] | None = None) -> list[str]:
        """Images to show: the Unannotated images, or exactly `redo` if given."""
        images = self.images()
        if redo:
            unknown = [name for name in redo if name not in images]
            if unknown:
                raise JdasError(f"--redo names images not in {self.folder}: {', '.join(unknown)}")
            return list(dict.fromkeys(redo))
        return [
            name
            for name in images
            if name not in self._annotations and name not in self._lost
        ]

    def missing_images(self) -> list[str]:
        """Annotated or Lost images whose file is no longer in the folder."""
        present = set(self.images())
        return sorted((self._annotations.keys() | self._lost) - present)

    def annotation(self, name: str) -> list[Box] | None:
        boxes = self._annotations.get(name)
        return None if boxes is None else list(boxes)

    def is_lost(self, name: str) -> bool:
        return name in self._lost

    def save_annotation(self, name: str, boxes: list[Box]) -> None:
        """Record `name`'s Annotation, recovering it if it was Lost."""
        self._lost.discard(name)
        self._annotations[name] = list(boxes)
        self._write()

    def lose(self, name: str) -> None:
        """Mark `name` as a Lost image, discarding any Annotation."""
        self._annotations.pop(name, None)
        self._lost.add(name)
        self._write()

    def _write(self) -> None:
        data = {
            "version": FORMAT_VERSION,
            "labels": self.labels,
            "annotations": {
                name: [asdict(box) for box in boxes]
                for name, boxes in sorted(self._annotations.items())
            },
            "lost": sorted(self._lost),
        }
        # Write to a temp file in the same folder, then rename: a crash mid-write
        # can never leave a truncated Metadata file behind.
        fd, tmp = tempfile.mkstemp(dir=self.folder, prefix=".jdas_metadata.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2)
                f.write("\n")
            os.replace(tmp, self.metadata_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def _check_labels(labels: list[str]) -> None:
    if any(not label.strip() for label in labels):
        raise JdasError("Labels must not be blank")
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise JdasError(f"Duplicate labels: {', '.join(duplicates)}")


def _merge_labels(stored: list[str], given: list[str] | None) -> list[str]:
    """Keep the stored order (it fixes class IDs) and append new labels."""
    if not given:
        return list(stored)
    missing = [label for label in stored if label not in given]
    if missing:
        raise JdasError(
            f"--labels leaves out stored labels: {', '.join(missing)}. "
            "Removing labels is not supported; pass the full Label set or omit --labels."
        )
    return list(stored) + [label for label in given if label not in stored]


def _parse_metadata(path: Path) -> tuple[list[str], dict[str, list[Box]], set[str]]:
    """Read and validate the Metadata file; never modifies it."""

    def damaged(reason: str) -> JdasError:
        return JdasError(f"{path} is damaged ({reason}); fix or move it, jdas will not overwrite it")

    try:
        data = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise damaged(f"unreadable: {e}") from e
    if not isinstance(data, dict):
        raise damaged("not a JSON object")
    if "lost" not in data and "excluded" in data:
        # Lost images were called "excluded" before the rename; the next write
        # stores them under "lost".
        data["lost"] = data.pop("excluded")
    missing ={"version", "labels", "annotations", "lost"} - data.keys()
    if missing:
        raise damaged(f"missing keys: {', '.join(sorted(missing))}")
    if data["version"] != FORMAT_VERSION:
        raise damaged(f"unsupported version {data['version']!r}, expected {FORMAT_VERSION}")

    labels = data["labels"]
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise damaged("'labels' must be a list of strings")
    lost = data["lost"]
    if not isinstance(lost, list) or not all(isinstance(x, str) for x in lost):
        raise damaged("'lost' must be a list of filenames")
    if not isinstance(data["annotations"], dict):
        raise damaged("'annotations' must be an object")

    annotations: dict[str, list[Box]] = {}
    for name, boxes in data["annotations"].items():
        if not isinstance(boxes, list):
            raise damaged(f"annotation of {name} is not a list")
        annotations[name] = []
        for raw in boxes:
            try:
                box = Box(
                    label=raw["label"],
                    cx=float(raw["cx"]),
                    cy=float(raw["cy"]),
                    w=float(raw["w"]),
                    h=float(raw["h"]),
                )
            except (KeyError, TypeError, ValueError) as e:
                raise damaged(f"invalid box in {name}: {raw!r}") from e
            if box.label not in labels:
                raise damaged(f"box in {name} has label {box.label!r}, which is not in the Label set")
            annotations[name].append(box)

    both = sorted(set(lost) & annotations.keys())
    if both:
        raise damaged(f"images both annotated and lost: {', '.join(both)}")
    return list(labels), annotations, set(lost)

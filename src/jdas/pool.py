"""A pool and its Metadata file (see GLOSSARY.md)."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

METADATA_FILENAME = "jdas_metadata.json"
FORMAT_VERSION = 2  # 2 added the Test reserve; version 1 files are still read
DEFAULT_RESERVE_FRACTION = 0.1
# Images a Pool or Training set can hold: formats Ultralytics trains on.
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


class JdasError(Exception):
    """A problem the user must fix; the message is shown to them as-is."""


@dataclass
class TestReserve:
    """Which images are decided for the Test reserve (ADR 0008), and the share to reserve."""

    __test__ = False  # not a pytest test class, despite the name

    fraction: float = DEFAULT_RESERVE_FRACTION
    reserved: set[str] = field(default_factory=set)
    not_reserved: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class Box:
    """A rectangle with one Label; geometry is YOLO-style, normalised to 0-1."""

    label: str
    cx: float
    cy: float
    w: float
    h: float


class Pool:
    def __init__(
        self,
        folder: Path,
        labels: list[str],
        annotations: dict[str, list[Box]],
        lost: set[str],
        checked: dict[str, list[str]] | None = None,
        reserve: TestReserve | None = None,
    ):
        self.folder = folder
        self.labels = labels
        self._annotations = annotations
        self._lost = lost
        self._reserve = reserve or TestReserve()
        # Checked Labels per annotated image; missing means the whole Label set.
        self._checked = {name: list((checked or {}).get(name, labels)) for name in annotations}

    @property
    def metadata_path(self) -> Path:
        return self.folder / METADATA_FILENAME

    @classmethod
    def open(cls, folder: Path | str, labels: list[str] | None = None) -> Pool:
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
        stored_labels, annotations, lost, checked, reserve = _parse_metadata(path)
        return cls(folder, _merge_labels(stored_labels, labels), annotations, lost, checked, reserve)

    @classmethod
    def create(
        cls,
        folder: Path,
        labels: list[str],
        annotations: dict[str, list[Box]],
        checked: dict[str, list[str]] | None = None,
        reserve: TestReserve | None = None,
    ) -> Pool:
        """Write a new Metadata file in `folder` in one go.

        `checked` gives Checked Labels per image; an image not in it is checked for all Labels.
        """
        _check_labels(labels)
        pool = cls(folder, list(labels), dict(annotations), set(), checked, reserve)
        pool._write()
        return pool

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
            if (name not in self._annotations and name not in self._lost) or self.is_incomplete(name)
        ]

    def missing_images(self) -> list[str]:
        """Annotated or Lost images whose file is no longer in the folder."""
        present = set(self.images())
        return sorted((self._annotations.keys() | self._lost) - present)

    def annotation(self, name: str) -> list[Box] | None:
        boxes = self._annotations.get(name)
        return None if boxes is None else list(boxes)

    def checked_labels(self, name: str) -> list[str] | None:
        """The Labels `name`'s Annotation was checked for, in Label set order; None if unannotated."""
        if name not in self._annotations:
            return None
        return [label for label in self.labels if label in self._checked[name]]

    def is_incomplete(self, name: str) -> bool:
        """Annotated, but not yet checked for every Label in the Label set."""
        checked = self.checked_labels(name)
        return checked is not None and len(checked) < len(self.labels)

    def is_lost(self, name: str) -> bool:
        return name in self._lost

    @property
    def reserve_fraction(self) -> float:
        """The share of newly decided images with Boxes to reserve for Test."""
        return self._reserve.fraction

    def is_reserved(self, name: str) -> bool:
        """Reserved for Test: `name` only ever goes into the test Split."""
        return name in self._reserve.reserved

    def is_decided(self, name: str) -> bool:
        """Whether `name` has been decided for the Test reserve, either way."""
        return name in self._reserve.reserved or name in self._reserve.not_reserved

    def reserved(self) -> set[str]:
        return set(self._reserve.reserved)

    def record_decisions(self, reserved: list[str], not_reserved: list[str]) -> None:
        """Record new Test reserve decisions; an image already decided is refused."""
        again = sorted(n for n in [*reserved, *not_reserved] if self.is_decided(n))
        both = sorted(set(reserved) & set(not_reserved))
        if again or both:
            raise JdasError(f"Test reserve decisions are made once; already decided: {', '.join(again or both)}")
        self._reserve.reserved |= set(reserved)
        self._reserve.not_reserved |= set(not_reserved)
        self._write()

    def save_annotation(self, name: str, boxes: list[Box]) -> None:
        """Record `name`'s Annotation, checked for the whole Label set; recovers a Lost image."""
        self._lost.discard(name)
        self._annotations[name] = list(boxes)
        self._checked[name] = list(self.labels)
        self._write()

    def lose(self, name: str) -> None:
        """Mark `name` as a Lost image, discarding any Annotation."""
        self._annotations.pop(name, None)
        self._checked.pop(name, None)
        self._lost.add(name)
        self._write()

    def _write(self) -> None:
        data = {
            "version": FORMAT_VERSION,
            "labels": self.labels,
            "annotations": {
                name: {
                    "checked": self.checked_labels(name),
                    "boxes": [asdict(box) for box in boxes],
                }
                for name, boxes in sorted(self._annotations.items())
            },
            "lost": sorted(self._lost),
            "test_reserve": {
                "fraction": self._reserve.fraction,
                "reserved": sorted(self._reserve.reserved),
                "not_reserved": sorted(self._reserve.not_reserved),
            },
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


def _parse_metadata(
    path: Path,
) -> tuple[list[str], dict[str, list[Box]], set[str], dict[str, list[str]], TestReserve]:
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
    if data["version"] not in (1, FORMAT_VERSION):
        raise damaged(f"unsupported version {data['version']!r}, expected {FORMAT_VERSION}")
    if (data["version"] == 1) == ("test_reserve" in data):
        raise damaged("'test_reserve' belongs in version 2, and only there")

    labels = data["labels"]
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise damaged("'labels' must be a list of strings")
    lost = data["lost"]
    if not isinstance(lost, list) or not all(isinstance(x, str) for x in lost):
        raise damaged("'lost' must be a list of filenames")
    if not isinstance(data["annotations"], dict):
        raise damaged("'annotations' must be an object")

    annotations: dict[str, list[Box]] = {}
    checked: dict[str, list[str]] = {}
    for name, record in data["annotations"].items():
        if not isinstance(record, dict) or not {"checked", "boxes"} <= record.keys():
            raise damaged(f"annotation of {name} must be an object with 'checked' and 'boxes'")
        boxes, checked_labels = record["boxes"], record["checked"]
        if not isinstance(boxes, list):
            raise damaged(f"boxes of {name} are not a list")
        if not isinstance(checked_labels, list) or not all(x in labels for x in checked_labels):
            raise damaged(f"'checked' of {name} must list Labels from the Label set")
        checked[name] = list(checked_labels)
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
    return list(labels), annotations, set(lost), checked, _parse_reserve(data.get("test_reserve"), damaged)


def _parse_reserve(raw: object, damaged) -> TestReserve:
    if raw is None:
        return TestReserve()
    if not isinstance(raw, dict) or not {"fraction", "reserved", "not_reserved"} <= raw.keys():
        raise damaged("'test_reserve' must be an object with 'fraction', 'reserved' and 'not_reserved'")
    fraction = raw["fraction"]
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 <= fraction < 1:
        raise damaged("the Test reserve 'fraction' must be at least 0 and below 1")
    lists = {}
    for key in ("reserved", "not_reserved"):
        value = raw[key]
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            raise damaged(f"'{key}' in 'test_reserve' must be a list of filenames")
        lists[key] = set(value)
    both = sorted(lists["reserved"] & lists["not_reserved"])
    if both:
        raise damaged(f"images both reserved and not reserved for Test: {', '.join(both)}")
    return TestReserve(float(fraction), lists["reserved"], lists["not_reserved"])

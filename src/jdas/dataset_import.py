"""Reading a dataset annotated elsewhere, for `jdas init --from` (ADR 0040).

A reader turns a dataset into a Dataset: its Labels, and each image with its Boxes
(None: Unannotated) and its Split. Writing it into a Pool is `import_into_pool`.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from jdas.box import Box
from jdas.errors import JdasError
from jdas.image_formats import IMAGE_EXTENSIONS
from jdas.manifest import ManifestWriter, Pick
from jdas.orientation import normalize_orientation
from jdas.structure import CANNOT_LINK
from jdas.yolo_folder import DATA_YAML, read_data_yaml_names

FORMATS = ("auto", "yolo", "coco")
NAME_FILES = ("classes.txt", "obj.names")  # one class name per line, in class-ID order
SPLIT_NAMES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


@dataclass
class ImportedImage:
    source: Path
    boxes: list[Box] | None  # None: Unannotated; [] a Negative sample
    split: str | None  # train, val or test, from its folders; None when they do not say


@dataclass
class _Cut:
    """Boxes changed to fit the image, counted so a large dataset gives one warning, not thousands."""

    cut: int = 0
    dropped: int = 0
    example: str | None = None

    def warnings(self) -> list[str]:
        said = []
        if self.cut:
            said.append(f"{_boxes(self.cut)} reaching past {'its' if self.cut == 1 else 'their'} image "
                        f"{'was' if self.cut == 1 else 'were'} cut to it (e.g. {self.example})")
        if self.dropped:
            said.append(f"{_boxes(self.dropped)} with no area inside {'its' if self.dropped == 1 else 'their'} "
                        f"image {'was' if self.dropped == 1 else 'were'} left out")
        return said


def _boxes(count: int) -> str:
    return f"{count} Box" if count == 1 else f"{count} Boxes"


@dataclass
class Dataset:
    format: str
    labels: list[str]  # by class ID
    images: list[ImportedImage]
    warnings: list[str] = field(default_factory=list)


def read_dataset(folder: Path, fmt: str = "auto", labels: list[str] | None = None) -> Dataset:
    """The dataset in `folder`; `labels` names the class IDs when the dataset does not."""
    if not folder.is_dir():
        raise JdasError(f"--from {folder} is not a folder")
    if fmt == "auto":
        fmt = detect_format(folder)
    if fmt == "yolo":
        return read_yolo(folder, labels)
    if fmt == "coco":
        raise JdasError("reading COCO datasets is not done yet; --format yolo reads YOLO datasets")
    raise JdasError(f"--format must be one of {', '.join(FORMATS)}, not {fmt!r}")


def detect_format(folder: Path) -> str:
    """yolo when the folder looks like a YOLO dataset; otherwise an error that says what was looked for."""
    if (folder / DATA_YAML).is_file() or any((folder / name).is_file() for name in NAME_FILES):
        return "yolo"
    if any(p.is_dir() and p.name == "labels" for p in folder.rglob("labels")):
        return "yolo"
    raise JdasError(f"{folder} does not look like a YOLO dataset (no {DATA_YAML}, {' or '.join(NAME_FILES)}, "
                    "or labels/ folder); pass --format to say which it is")


# --- YOLO -------------------------------------------------------------------------------------


def read_yolo(folder: Path, labels: list[str] | None = None) -> Dataset:
    """Every image under `folder`, with the Boxes of its label file found by Ultralytics' rule (ADR 0040)."""
    names = _yolo_names(folder)
    if names is None:
        if not labels:
            raise JdasError(f"{folder} has no {DATA_YAML}, {' or '.join(NAME_FILES)} naming its classes; "
                            "pass --labels to name class IDs 0, 1, ... in order")
        names = dict(enumerate(labels))
    dataset = Dataset("yolo", [names[i] for i in sorted(names)], [])
    cut = _Cut()
    other_formats = 0
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and not _hidden(p, folder)):
        suffix = path.suffix.lower()
        if suffix not in IMAGE_EXTENSIONS:
            other_formats += suffix in (".tif", ".tiff", ".gif", ".heic", ".jfif")
            continue
        if "labels" in path.relative_to(folder).parts[:-1]:
            continue  # a picture kept next to the labels is not one of the dataset's images
        label_file = yolo_label_path(path)
        boxes = _read_yolo_labels(label_file, names, cut) if label_file.is_file() else None
        dataset.images.append(ImportedImage(path, boxes, _split_of(path, folder)))
    dataset.warnings += cut.warnings()
    if other_formats:
        dataset.warnings.append(f"{other_formats} images in formats jdas does not read were left out "
                                f"(it reads {', '.join(sorted(IMAGE_EXTENSIONS))})")
    if not dataset.images:
        raise JdasError(f"{folder} holds no images jdas reads")
    return dataset


def yolo_label_path(image: Path) -> Path:
    """Where Ultralytics looks for an image's labels: its last `images` folder becomes `labels`, else beside it."""
    parts = image.parts[:-1]
    if "images" not in parts:
        return image.with_suffix(".txt")
    i = len(parts) - 1 - parts[::-1].index("images")
    return Path(*parts[:i], "labels", *parts[i + 1:], image.name).with_suffix(".txt")


def _yolo_names(folder: Path) -> dict[int, str] | None:
    if (folder / DATA_YAML).is_file():
        try:
            names = read_data_yaml_names(folder / DATA_YAML)
        except (OSError, UnicodeDecodeError) as e:
            raise JdasError(f"cannot read {folder / DATA_YAML}: {e}") from None
        if names is None:
            raise JdasError(f"{folder / DATA_YAML} has no names jdas can read")
        return names
    for name in NAME_FILES:
        if (folder / name).is_file():
            lines = [line.strip() for line in (folder / name).read_text(encoding="utf-8").splitlines()]
            return dict(enumerate(line for line in lines if line))
    return None


def _read_yolo_labels(path: Path, names: dict[int, str], cut: _Cut) -> list[Box]:
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        where = f"{path}:{number}"
        try:
            class_id, values = int(fields[0]), [float(v) for v in fields[1:]]
        except ValueError:
            raise JdasError(f"{where}: not a YOLO label line: {line.strip()!r}") from None
        if class_id not in names:
            raise JdasError(f"{where}: class {class_id} has no name (names: {len(names)})")
        if len(values) == 4:
            cx, cy, w, h = values
            x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            if min(x0, y0) >= 0 and max(x1, y1) <= 1 and w > 0 and h > 0:
                boxes.append(Box(names[class_id], cx, cy, w, h))  # inside the image: its numbers as they are
                continue
        elif len(values) >= 6 and len(values) % 2 == 0:  # a polygon: the Box around its points
            xs, ys = values[0::2], values[1::2]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        else:
            raise JdasError(f"{where}: expected 'class cx cy w h' or a polygon 'class x1 y1 x2 y2 ...', "
                            f"got {len(values)} numbers after the class")
        box = _box_within_image(names[class_id], x0, y0, x1, y1)
        if box is None:
            cut.dropped += 1
            continue
        if box != _unclipped(names[class_id], x0, y0, x1, y1):
            cut.cut += 1
            cut.example = cut.example or where
        boxes.append(box)
    return boxes


def _box_within_image(label: str, x0: float, y0: float, x1: float, y1: float) -> Box | None:
    x0, y0, x1, y1 = (min(max(v, 0.0), 1.0) for v in (x0, y0, x1, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return _unclipped(label, x0, y0, x1, y1)


def _unclipped(label: str, x0: float, y0: float, x1: float, y1: float) -> Box:
    return Box(label, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)


def _split_of(image: Path, folder: Path) -> str | None:
    for part in reversed(image.relative_to(folder).parts[:-1]):
        if part.lower() in SPLIT_NAMES:
            return SPLIT_NAMES[part.lower()]
    return None


def _hidden(path: Path, folder: Path) -> bool:
    return any(part.startswith(".") for part in path.relative_to(folder).parts)


# --- writing into a Pool ----------------------------------------------------------------------


@dataclass
class Imported:
    """What `import_into_pool` wrote: image names in the Pool, by what they are."""

    annotations: dict[str, list[Box]]  # the annotated images, Negative samples included
    test: set[str]  # the annotated images of the dataset's test Split
    unannotated: int
    linked: int  # hard links; the rest are copies


def import_into_pool(dataset: Dataset, pool_dir: Path, labels: list[str], hardlink: bool, date: str,
                     source: Path) -> Imported:
    """Copy (or hard-link) the dataset's images into `pool_dir` as 0001.ext, ..., upright, and record each.

    Boxes of Labels not in `labels` are left out. The Manifest gets a block for the import, so
    add-to-pool never picks these images from the dataset's folder again.
    """
    chosen = set(labels)
    imported = Imported({}, set(), 0, 0)
    manifest = ManifestWriter(pool_dir, {"date": date, "import": f"{dataset.format} from {source.resolve()}"})
    try:
        for number, image in enumerate(dataset.images, start=1):
            name = f"{number:04d}{image.source.suffix.lower()}"
            target = pool_dir / name
            if hardlink and _link(image.source, target):
                imported.linked += 1
            else:
                shutil.copy2(image.source, target)
            normalize_orientation(target)  # replaces the file when it rotates it: a link is never written through
            manifest.add(name, Pick(image.source.resolve()))
            if image.boxes is None:
                imported.unannotated += 1
                continue
            imported.annotations[name] = [box for box in image.boxes if box.label in chosen]
            if image.split == "test":
                imported.test.add(name)
    finally:
        manifest.close(len(imported.annotations) + imported.unannotated, len(dataset.images))
    return imported


def _link(source: Path, target: Path) -> bool:
    """Hard-link `target` to `source`; False where links cannot be made (another filesystem), to copy instead."""
    try:
        os.link(source, target)
    except OSError as e:
        if e.errno not in CANNOT_LINK:
            raise
        return False
    return True

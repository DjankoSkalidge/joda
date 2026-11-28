"""Reading a dataset annotated elsewhere, for `jdas init --from` (ADR 0040).

A reader turns a dataset into a Dataset: its Labels, and each image with its Boxes
(None: Unannotated) and its Split. Writing it into a Pool is `import_into_pool`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path

from PIL import Image

from jdas.box import Box
from jdas.errors import JdasError
from jdas.image_formats import IMAGE_EXTENSIONS
from jdas.manifest import ManifestWriter, Pick
from jdas.orientation import ORIENTATION_TAG, normalize_orientation
from jdas.structure import CANNOT_LINK
from jdas.yolo_folder import DATA_YAML, read_data_yaml_names

FORMATS = ("auto", "yolo", "coco")
NAME_FILES = ("classes.txt", "obj.names")  # one class name per line, in class-ID order
SPLIT_NAMES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


@dataclass
class ImportedImage:
    source: Path
    boxes: list[Box] | None  # None: Unannotated; [] a Background image
    split: str | None  # train, val or test, from its folders; None when they do not say
    on_stored_pixels: bool = False  # Boxes measured on the image as stored, before its EXIF rotation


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


def _counted(count: int, one: str, many: str, was: str = "was", were: str = "were") -> str:
    """'1 image was', '3 images were': a count with its noun and verb in agreement."""
    return f"{count} {one} {was}" if count == 1 else f"{count} {many} {were}"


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
        return read_coco(folder)  # its files are read once, here: COCO's own are hundreds of MB
    raise JdasError(f"--format must be one of {', '.join(FORMATS)}, not {fmt!r}")


def detect_format(folder: Path) -> str:
    """yolo or coco, from the files that mark each; otherwise an error that says what was looked for."""
    if (folder / DATA_YAML).is_file() or any((folder / name).is_file() for name in NAME_FILES):
        return "yolo"
    if any(p.is_dir() and p.name == "labels" for p in folder.rglob("labels")):
        return "yolo"
    if any(_looks_like_coco(path) for path in _json_files(folder)):
        return "coco"
    raise JdasError(f"{folder} looks like neither a YOLO dataset (no {DATA_YAML}, {' or '.join(NAME_FILES)}, "
                    "or labels/ folder) nor a COCO one (no .json with images and categories); "
                    "pass --format to say which it is")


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
        dataset.warnings.append(f"{_counted(other_formats, 'image', 'images')} in a format jdas does not read, "
                                f"and left out "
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


# --- COCO -------------------------------------------------------------------------------------


def _json_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*.json") if p.is_file() and not _hidden(p, folder))


def _looks_like_coco(path: Path) -> bool:
    """A quick look, without reading a file that can be hundreds of MB: its keys near its start or end."""
    try:
        with path.open("rb") as file:
            head = file.read(1 << 16)
            file.seek(max(0, path.stat().st_size - (1 << 16)))
            tail = file.read()
    except OSError:
        return False
    text = head + tail
    return b'"images"' in text and b'"categories"' in text


def _coco_file(path: Path) -> dict | None:
    """The COCO file at `path`, checked: None when it is not one; an error when it is one, damaged."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not (isinstance(data, dict) and isinstance(data.get("images"), list)
            and isinstance(data.get("categories"), list)):
        return None
    for key, needs in (("categories", ("id", "name")), ("images", ("id", "file_name"))):
        for number, entry in enumerate(data[key]):
            if not (isinstance(entry, dict) and all(k in entry for k in needs)):
                raise JdasError(f"{path}: {key}[{number}] needs {' and '.join(needs)}")
    if not isinstance(data.get("annotations", []), list):
        raise JdasError(f"{path}: annotations is not a list")
    return data


def read_coco(folder: Path) -> Dataset:
    """Every image the COCO files under `folder` list, with its Boxes (ADR 0040).

    One file is one Split, named in the file's name (instances_train2017.json) or folder
    (train/_annotations.coco.json). An image with no annotations is a Background image; every
    image of a file with no `annotations` at all (COCO's image_info files) is Unannotated.
    """
    loaded = [(path, data) for path in _json_files(folder) if (data := _coco_file(path)) is not None]
    if not loaded:
        raise JdasError(f"{folder} holds no COCO annotation file (a .json with images and categories)")
    labels = _coco_labels([data for _, data in loaded])
    dataset = Dataset("coco", labels, [])
    cut = _Cut()
    by_name = _images_by_name(folder)
    seen: set[Path] = set()
    missing = crowd = 0
    for path, data in loaded:
        names = {c["id"]: c["name"] for c in data["categories"] if c["name"] in labels}
        split = _coco_split(path, folder)
        annotated = "annotations" in data
        boxes: dict[object, list[Box]] = {}
        for number, annotation in enumerate(data.get("annotations") or []):
            if annotation.get("iscrowd"):
                crowd += 1  # one Box around a crowd of objects: not one to learn an object from
                continue
            boxes.setdefault(annotation.get("image_id"), []).append(
                _coco_box(annotation, names, f"{path}: annotations[{number}]"))
        for entry in data["images"]:
            image = _coco_image_path(entry, path, folder, by_name)
            if image is None:
                missing += 1
                continue
            if image in seen:
                continue  # listed in two files: the first one counts
            seen.add(image)
            found = _normalised(boxes.get(entry["id"], []), entry, image, cut, path) if annotated else None
            dataset.images.append(ImportedImage(image, found, split, _on_stored_pixels(entry, image)))
    dataset.warnings += cut.warnings()
    if missing:
        dataset.warnings.append(f"{_counted(missing, 'image', 'images')} listed in the COCO files but not found, "
                                "and left out")
    if crowd:
        dataset.warnings.append(f"{_counted(crowd, 'crowd annotation', 'crowd annotations')} left out (iscrowd): "
                                "each covers many objects")
    unlisted = sum(1 for image in {p for paths in by_name.values() for p in paths} if image not in seen)
    if unlisted:
        listed_in = "is listed in no COCO file, and was" if unlisted == 1 else "are listed in no COCO file, and were"
        dataset.warnings.append(f"{_counted(unlisted, 'image', 'images', 'under', 'under')} {folder} {listed_in} "
                                "left out")
    if not dataset.images:
        raise JdasError(f"none of the images the COCO files under {folder} list were found")
    return dataset


def _coco_labels(files: list) -> list[str]:
    """The Labels of all files, by category id; Roboflow's own category, which holds the others, left out."""
    categories = sorted((c for data in files for c in data["categories"]), key=lambda c: c["id"])
    holders = {c.get("supercategory") for c in categories}
    used = {a.get("category_id") for data in files for a in data.get("annotations") or []}
    labels: list[str] = []
    for c in categories:
        if c["name"] in holders and c["id"] not in used:
            continue  # a dataset-wide category such as Roboflow adds as id 0: only a holder of the others
        if c["name"] not in labels:
            labels.append(c["name"])
    return labels


def _coco_box(annotation: dict, names: dict, where: str) -> Box:
    """The Box of one annotation, still in pixels (normalised once the image's size is known)."""
    category = annotation.get("category_id")
    if category not in names:
        raise JdasError(f"{where}: category {category} is not one of the file's categories")
    bbox = annotation.get("bbox")
    if not (isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox)):
        polygon = _polygon_box(annotation.get("segmentation"))
        if polygon is None:
            raise JdasError(f"{where}: no bbox [x, y, width, height], and no polygon to make one from")
        bbox = polygon
    x, y, w, h = (float(v) for v in bbox)
    return Box(names[category], x + w / 2, y + h / 2, w, h)


def _polygon_box(segmentation: object) -> list[float] | None:
    if not isinstance(segmentation, list) or not segmentation or not all(isinstance(p, list) for p in segmentation):
        return None  # an RLE mask, or nothing
    xs = [v for p in segmentation for v in p[0::2]]
    ys = [v for p in segmentation for v in p[1::2]]
    if not xs or not ys:
        return None
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def _normalised(boxes: list[Box], entry: dict, image: Path, cut: _Cut, path: Path) -> list[Box]:
    """`boxes`, in pixels of the image its COCO entry describes, normalised to it; its size from the file if missing.

    A Box reaching past the image is cut to it; one with no area inside it is left out.
    """
    width, height = entry.get("width"), entry.get("height")
    if not (isinstance(width, (int, float)) and isinstance(height, (int, float)) and width > 0 and height > 0):
        with Image.open(image) as opened:
            width, height = opened.size
    found = []
    for box in boxes:
        corners = ((box.cx - box.w / 2) / width, (box.cy - box.h / 2) / height,
                   (box.cx + box.w / 2) / width, (box.cy + box.h / 2) / height)
        if min(corners) >= 0 and max(corners) <= 1 and box.w > 0 and box.h > 0:
            found.append(Box(box.label, box.cx / width, box.cy / height, box.w / width, box.h / height))
            continue  # inside the image: only scaled
        within = _box_within_image(box.label, *corners)
        if within is None:
            cut.dropped += 1
            continue
        if within != _unclipped(box.label, *corners):
            cut.cut += 1
            cut.example = cut.example or f"{path}: {entry['file_name']}"
        found.append(within)
    return found


def _on_stored_pixels(entry: dict, image: Path) -> bool:
    """Whether the entry's Boxes are measured on the stored pixels, before the image's EXIF rotation.

    COCO's width and height are those of the pixels it was annotated on. For a rotation by 90
    degrees, stored and upright sizes differ, so they tell which; otherwise COCO's own reading,
    the stored pixels, is taken.
    """
    with Image.open(image) as opened:
        orientation = opened.getexif().get(ORIENTATION_TAG, 1)
        stored = opened.size
    if orientation in (5, 6, 7, 8):
        return (entry.get("width"), entry.get("height")) != (stored[1], stored[0])
    return orientation != 1


def _coco_split(path: Path, folder: Path) -> str | None:
    """The Split a COCO file is: from its name (instances_val2017), else its folders, nearest first."""
    for word in reversed(re.split(r"[^a-z]+", path.stem.lower())):
        if word in SPLIT_NAMES:
            return SPLIT_NAMES[word]
    return _split_of(path, folder)


def _images_by_name(folder: Path) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and not _hidden(path, folder):
            found.setdefault(path.name, []).append(path.resolve())
    return found


def _coco_image_path(entry: dict, json_path: Path, folder: Path, by_name: dict[str, list[Path]]) -> Path | None:
    """Where the image a COCO entry names is: COCO does not say what its file_name is relative to.

    Tried in order: beside the file, in an images/ folder there, in the folder above (and its
    images/), in a folder named after the file (instances_train2017.json: train2017/), and at the
    top; else the one image under `folder` with that name, when only one has it.
    """
    name = entry.get("file_name")
    if not isinstance(name, str) or Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
        return None
    here, above = json_path.parent, json_path.parent.parent
    named = json_path.stem.rsplit("_", 1)[-1]
    for base in (here, here / "images", above, above / "images", above / named, above / "images" / named,
                 folder, folder / "images"):
        candidate = base / name
        if candidate.is_file() and candidate.resolve().is_relative_to(folder.resolve()):
            return candidate.resolve()
    matches = by_name.get(Path(name).name, [])
    return matches[0] if len(matches) == 1 else None


# --- writing into a Pool ----------------------------------------------------------------------


@dataclass
class Imported:
    """What `import_into_pool` wrote: image names in the Pool, by what they are."""

    annotations: dict[str, list[Box]]  # the annotated images, Background images included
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
            with Image.open(target) as opened:
                orientation = opened.getexif().get(ORIENTATION_TAG, 1)
            normalize_orientation(target)  # replaces the file when it rotates it: a link is never written through
            manifest.add(name, Pick(image.source.resolve()))
            if image.boxes is None:
                imported.unannotated += 1
                continue
            boxes = [box for box in image.boxes if box.label in chosen]
            if image.on_stored_pixels:
                boxes = [upright_box(box, orientation) for box in boxes]
            imported.annotations[name] = boxes
            if image.split == "test":
                imported.test.add(name)
    finally:
        manifest.close(len(imported.annotations) + imported.unannotated, len(dataset.images))
    return imported


def upright_box(box: Box, orientation: int) -> Box:
    """`box`, measured on an image as stored, where it is once the image is turned as its EXIF `orientation` says.

    The same turns as PIL's `ImageOps.exif_transpose`; 5 to 8 swap width and height.
    """
    cx, cy, w, h = box.cx, box.cy, box.w, box.h
    turned = {
        2: (1 - cx, cy, w, h),  # mirrored left to right
        3: (1 - cx, 1 - cy, w, h),  # turned 180 degrees
        4: (cx, 1 - cy, w, h),  # mirrored top to bottom
        5: (cy, cx, h, w),  # mirrored along the diagonal from top left
        6: (1 - cy, cx, h, w),  # turned 90 degrees clockwise
        7: (1 - cy, 1 - cx, h, w),  # mirrored along the other diagonal
        8: (cy, 1 - cx, h, w),  # turned 90 degrees anticlockwise
    }.get(orientation, (cx, cy, w, h))
    return replace(box, cx=turned[0], cy=turned[1], w=turned[2], h=turned[3])


def _link(source: Path, target: Path) -> bool:
    """Hard-link `target` to `source`; False where links cannot be made (another filesystem), to copy instead."""
    try:
        os.link(source, target)
    except OSError as e:
        if e.errno not in CANNOT_LINK:
            raise
        return False
    return True

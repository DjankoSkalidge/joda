"""Reading and checking a YOLO-format Training set: `data.yaml`, `images/<split>/`, `labels/<split>/`.

Only the parts of `data.yaml` that joda and Ultralytics write are understood
(top-level `key: value` lines and the `names` block), so no YAML library is needed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from joda.errors import JodaError
from joda.image_formats import IMAGE_EXTENSIONS

DATA_YAML = "data.yaml"
SPLIT_KEYS = ("train", "val", "test")


def yolo_label_path(image: Path) -> Path | None:
    """Where Ultralytics looks for an image's label file: its last `images` folder becomes `labels`."""
    parts = image.parts
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            return Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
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


def read_data_yaml(path: Path) -> tuple[dict[str, str], dict[int, str] | None]:
    """The top-level `key: value` entries and the `names` of a data.yaml.

    `names` is None when it is missing or not in a form understood here. Raises
    OSError or UnicodeDecodeError when the file cannot be read.
    """
    lines = path.read_text().splitlines()
    entries: dict[str, str] = {}
    names: dict[int, str] | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#") or line.startswith((" ", "\t", "-")):
            continue
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key, value = key.strip(), value.strip()
        if key != "names":
            entries[key] = _unquote(value)
            continue
        if value.startswith("["):
            items = [item for item in value.strip("[]").split(",") if item.strip()]
            names = {n: _unquote(item) for n, item in enumerate(items)} or None
            continue
        block: dict[int, str] | None = {}
        while i < len(lines) and lines[i].startswith((" ", "\t")):
            number, sep, label = lines[i].strip().partition(":")
            i += 1
            if block is None:
                continue
            if not sep or not number.strip().isdigit():
                block = None  # e.g. a "- name" list: not understood
                continue
            block[int(number)] = _unquote(label)
        names = block or None
    return entries, names


def read_data_yaml_names(path: Path) -> dict[int, str] | None:
    """The `names` of a data.yaml; None if the file or its names cannot be read."""
    try:
        return read_data_yaml(path)[1]
    except (OSError, UnicodeDecodeError):
        return None


@dataclass(frozen=True)
class Split:
    name: str  # train, val or test
    images: Path
    image_count: int


@dataclass
class YoloFolder:
    """A checked YOLO Training set."""

    root: Path
    names: dict[int, str]
    splits: dict[str, Split]
    warnings: list[str] = field(default_factory=list)

    @property
    def data_yaml(self) -> Path:
        return self.root / DATA_YAML

    @property
    def has_test(self) -> bool:
        return "test" in self.splits


def images_of(split: Split) -> list[Path]:
    """The images of a Split, sorted."""
    return _images_in(split.images)


def _images_in(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".")
    )


def _label_file(image: Path) -> Path:
    """Where Ultralytics looks for an image's labels: its last `images` folder becomes `labels`."""
    parts = image.parts
    i = len(parts) - 2 - parts[-2::-1].index("images")
    return Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")


def check_yolo_folder(folder: Path) -> YoloFolder:
    """Check that `folder` is a YOLO Training set Ultralytics can train on, or raise JodaError.

    Refused: no data.yaml, unreadable names, a `path:` pointing elsewhere, a
    missing or empty train or val Split, an `images/test` folder data.yaml does
    not list, or a label file with an unreadable line or unknown label number.
    An image without a label file is only warned about: Ultralytics treats it as
    a Background image.
    """
    if not folder.is_dir():
        raise JodaError(f"{folder} is not a folder")
    root = folder.resolve()
    yaml_path = root / DATA_YAML
    if not yaml_path.is_file():
        raise JodaError(f"{folder} is not a YOLO Training set: it has no {DATA_YAML}")
    try:
        entries, names = read_data_yaml(yaml_path)
    except (OSError, UnicodeDecodeError) as e:
        raise JodaError(f"cannot read {yaml_path}: {e}") from e
    if not names:
        raise JodaError(
            f"{yaml_path} has no readable 'names'; expected a block like\n"
            "names:\n  0: cat\n  1: dog"
        )
    if sorted(names) != list(range(len(names))):
        raise JodaError(f"the names in {yaml_path} must be numbered 0, 1, 2, ... without gaps")

    if entries.get("path"):
        stated = Path(entries["path"]).expanduser()
        if not stated.is_absolute() or stated.resolve() != root:
            raise JodaError(
                f"{yaml_path} says 'path: {entries['path']}', but it is in {root}. "
                "Ultralytics would look there instead: delete the 'path:' line, "
                "or set it to this folder"
            )

    splits: dict[str, Split] = {}
    for key in SPLIT_KEYS:
        if key not in entries:
            continue
        if not entries[key] or entries[key].startswith("["):
            raise JodaError(f"'{key}:' in {yaml_path} must name one folder, such as images/{key}")
        images = (root / entries[key]).resolve()
        if not images.is_dir():
            raise JodaError(f"'{key}: {entries[key]}' in {yaml_path}, but {images} is not a folder")
        inside = images.is_relative_to(root) and "images" in images.relative_to(root).parts
        if not inside:
            raise JodaError(
                f"'{key}: {entries[key]}' in {yaml_path} must be a folder inside "
                f"{root}/images, so its labels are found in {root}/labels"
            )
        splits[key] = Split(key, images, len(_images_in(images)))
    for key in ("train", "val"):
        if key not in splits:
            raise JodaError(f"{yaml_path} lists no '{key}:' Split; Ultralytics needs train and val")
        if splits[key].image_count == 0:
            raise JodaError(f"the {key} Split ({splits[key].images}) has no images")
    if "test" not in splits and (root / "images" / "test").is_dir():
        raise JodaError(
            f"{root}/images/test exists, but {yaml_path} does not list it; "
            "add the line 'test: images/test' so the model can be tested on it"
        )

    result = YoloFolder(root, names, splits)
    for split in splits.values():
        missing = 0
        for image in _images_in(split.images):
            label = _label_file(image)
            if not label.is_file():
                missing += 1
                continue
            _check_label_file(label, names)
        if missing:
            result.warnings.append(
                f"{missing} image(s) in the {split.name} Split have no label file; "
                "they are trained as Background images"
            )
    return result


def _check_label_file(label: Path, names: dict[int, str]) -> None:
    try:
        lines = label.read_text().splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise JodaError(f"cannot read {label}: {e}") from e
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            label_number = int(fields[0])
            values = [float(v) for v in fields[1:]]
        except ValueError:
            label_number, values = -1, []
        if len(values) < 4:
            raise JodaError(
                f"{label}, line {number}: expected 'label x y width height', got {line.strip()!r}"
            )
        if label_number not in names:
            raise JodaError(
                f"{label}, line {number}: label number {fields[0]} is not in the names of {DATA_YAML}"
            )

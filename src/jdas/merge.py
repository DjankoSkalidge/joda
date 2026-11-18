"""The merge tool: combine Dataset folders into one (see ADR 0005)."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from jdas.dataset import METADATA_FILENAME, Box, Dataset, JdasError
from jdas.manifest import MANIFEST_FILENAME, ForeignManifest, read_manifest, write_manifest


@dataclass
class InputReport:
    folder: Path
    copied: int = 0
    lost: int = 0  # Lost images, never copied
    duplicates: int = 0  # byte-identical to an image of an earlier input


@dataclass
class MergeReport:
    inputs: list[InputReport]
    warnings: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(i.copied for i in self.inputs)


@dataclass
class _Copy:
    """One image file in one input."""

    input: int
    name: str
    lost: bool
    boxes: list[Box] | None


@dataclass
class _Picture:
    """A distinct picture: all byte-identical copies across the inputs, in input order."""

    copies: list[_Copy]

    @property
    def first(self) -> _Copy:
        return self.copies[0]


def merge_datasets(inputs: list[Path], output: Path) -> MergeReport:
    datasets = _open_inputs([Path(folder) for folder in inputs])
    _check_output(output)
    report = MergeReport([InputReport(Path(folder)) for folder in inputs])

    manifests = [_input_manifest(d, report) for d in datasets]
    pictures: dict[str, _Picture] = {}  # content digest -> picture, in first-seen order
    for i, dataset in enumerate(datasets):
        gone = [n for n in dataset.missing_images() if dataset.annotation(n) is not None]
        if gone:
            report.warnings.append(
                f"annotated in {dataset.folder} but no longer in the folder, left out: {', '.join(gone)}"
            )
        for name in dataset.images():
            copy = _Copy(i, name, dataset.is_lost(name), dataset.annotation(name))
            digest = _digest(dataset.folder / name)
            pictures.setdefault(digest, _Picture([])).copies.append(copy)

    kept: list[tuple[_Copy, list[Box] | None]] = []
    for picture in pictures.values():
        for copy in picture.copies:
            if copy.lost:
                report.inputs[copy.input].lost += 1
            elif copy is not picture.first or any(c.lost for c in picture.copies):
                report.inputs[copy.input].duplicates += 1
        if any(c.lost for c in picture.copies):
            continue  # someone decided this picture is unusable
        kept.append((picture.first, _chosen_boxes(picture, datasets, report)))
        report.inputs[picture.first.input].copied += 1

    width = max(4, len(str(len(kept))))
    output.mkdir(parents=True, exist_ok=True)
    annotations: dict[str, list[Box]] = {}
    sources: dict[str, str] = {}
    for number, (copy, boxes) in enumerate(kept, start=1):
        new_name = f"{number:0{width}d}{Path(copy.name).suffix}"
        shutil.copy2(datasets[copy.input].folder / copy.name, output / new_name)
        if boxes is not None:
            annotations[new_name] = boxes
        if copy.name in manifests[copy.input]:
            sources[new_name] = manifests[copy.input][copy.name]

    Dataset.create(output, datasets[0].labels, annotations)
    if sources:
        inputs_text = ", ".join(str(d.folder) for d in datasets)
        write_manifest(output, f"merged by jdas from {inputs_text}", sources)
    return report


def _input_manifest(dataset: Dataset, report: MergeReport) -> dict[str, str]:
    try:
        return read_manifest(dataset.folder)
    except ForeignManifest:
        report.warnings.append(
            f"{dataset.folder / MANIFEST_FILENAME} is not from dataset-picker; its sources are not kept"
        )
        return {}


def _chosen_boxes(picture: _Picture, datasets: list[Dataset], report: MergeReport) -> list[Box] | None:
    """The first Annotation among the copies; warn if later ones disagree."""
    annotated = [c for c in picture.copies if c.boxes is not None]
    if not annotated:
        return None
    chosen = annotated[0]
    for other in annotated[1:]:
        if other.boxes != chosen.boxes:
            report.warnings.append(
                f"{datasets[other.input].folder / other.name} is the same picture as "
                f"{datasets[chosen.input].folder / chosen.name} with different Boxes; kept the first"
            )
    return chosen.boxes


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open_inputs(inputs: list[Path]) -> list[Dataset]:
    seen: set[Path] = set()
    for folder in inputs:
        if folder.resolve() in seen:
            raise JdasError(f"{folder} is given more than once")
        seen.add(folder.resolve())
        if not folder.is_dir():
            raise JdasError(f"{folder} is not a folder")
        if not (folder / METADATA_FILENAME).exists():
            raise JdasError(f"{folder} has no {METADATA_FILENAME}; run 'jdas annotate' on it first")
    datasets = [Dataset.open(folder) for folder in inputs]

    first = datasets[0]
    for other in datasets[1:]:
        if set(other.labels) != set(first.labels):
            extra = sorted(set(other.labels) - set(first.labels))
            missing = sorted(set(first.labels) - set(other.labels))
            parts = []
            if extra:
                parts.append(f"has {', '.join(extra)}, which {first.folder} does not")
            if missing:
                parts.append(f"lacks {', '.join(missing)}")
            raise JdasError(f"Label sets differ: {other.folder} {' and '.join(parts)}")
    return datasets


def _check_output(output: Path) -> None:
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise JdasError(f"{output} is not empty; choose another output folder or delete it")

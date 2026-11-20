"""The merge tool: combine Pools into one (see ADR 0005)."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from jdas.manifest import (
    MANIFEST_FILENAME,
    ForeignManifest,
    read_manifest,
    write_manifest,
)
from jdas.pool import METADATA_FILENAME, Box, JdasError, Pool, TestReserve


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
    checked: list[str] | None  # Checked Labels; None when unannotated
    reserved: bool  # reserved for Test
    decided: bool  # decided for the Test reserve, either way


@dataclass
class _Picture:
    """A distinct picture: all byte-identical copies across the inputs, in input order."""

    copies: list[_Copy]

    @property
    def first(self) -> _Copy:
        return self.copies[0]


def merge_pools(inputs: list[Path], output: Path) -> MergeReport:
    pools = _open_inputs([Path(folder) for folder in inputs])
    _check_output(output)
    report = MergeReport([InputReport(Path(folder)) for folder in inputs])

    manifests = [_input_manifest(d, report) for d in pools]
    pictures: dict[str, _Picture] = {}  # content digest -> picture, in first-seen order
    for i, pool in enumerate(pools):
        gone = [n for n in pool.missing_images() if pool.annotation(n) is not None]
        if gone:
            report.warnings.append(
                f"annotated in {pool.folder} but no longer in the folder, left out: {', '.join(gone)}"
            )
        for name in pool.images():
            copy = _Copy(
                i, name, pool.is_lost(name), pool.annotation(name), pool.checked_labels(name),
                pool.is_reserved(name), pool.is_decided(name),
            )
            digest = _digest(pool.folder / name)
            pictures.setdefault(digest, _Picture([])).copies.append(copy)

    kept: list[tuple[_Copy, _Copy | None, _Picture]] = []  # (file to copy, Annotation to keep, all copies)
    for picture in pictures.values():
        for copy in picture.copies:
            if copy.lost:
                report.inputs[copy.input].lost += 1
            elif copy is not picture.first or any(c.lost for c in picture.copies):
                report.inputs[copy.input].duplicates += 1
        if any(c.lost for c in picture.copies):
            continue  # someone decided this picture is unusable
        kept.append((picture.first, _chosen_annotation(picture, pools, report), picture))
        report.inputs[picture.first.input].copied += 1

    width = max(4, len(str(len(kept))))
    output.mkdir(parents=True, exist_ok=True)
    annotations: dict[str, list[Box]] = {}
    checked: dict[str, list[str]] = {}
    sources: dict[str, str] = {}
    # Reserved for Test in any input wins, so a test image never leaks into train (ADR 0008).
    reserve = TestReserve(fraction=pools[0].reserve_fraction, negative_ratio=pools[0].reserve_negative_ratio)
    for number, (copy, chosen, picture) in enumerate(kept, start=1):
        new_name = f"{number:0{width}d}{Path(copy.name).suffix}"
        shutil.copy2(pools[copy.input].folder / copy.name, output / new_name)
        if chosen is not None:
            annotations[new_name] = chosen.boxes
            checked[new_name] = chosen.checked
        if copy.name in manifests[copy.input]:
            sources[new_name] = manifests[copy.input][copy.name]
        if any(c.reserved for c in picture.copies):
            reserve.reserved.add(new_name)
        elif any(c.decided for c in picture.copies):
            reserve.not_reserved.add(new_name)

    Pool.create(output, pools[0].labels, annotations, checked=checked, reserve=reserve)
    if sources:
        inputs_text = ", ".join(str(d.folder) for d in pools)
        write_manifest(output, f"merged by jdas from {inputs_text}", sources)
    return report


def _input_manifest(pool: Pool, report: MergeReport) -> dict[str, str]:
    try:
        return read_manifest(pool.folder)
    except ForeignManifest:
        report.warnings.append(
            f"{pool.folder / MANIFEST_FILENAME} is not a Manifest; its sources are not kept"
        )
        return {}


def _chosen_annotation(picture: _Picture, pools: list[Pool], report: MergeReport) -> _Copy | None:
    """The copy checked for the most Labels, the first input's on a tie.

    Warns about tied copies whose Boxes differ.
    """
    annotated = [c for c in picture.copies if c.boxes is not None]
    if not annotated:
        return None
    chosen = max(annotated, key=lambda c: len(c.checked or []))  # max keeps the first on a tie
    for other in annotated:
        if other is not chosen and len(other.checked or []) == len(chosen.checked or []) and other.boxes != chosen.boxes:
            report.warnings.append(
                f"{pools[other.input].folder / other.name} is the same picture as "
                f"{pools[chosen.input].folder / chosen.name} with different Boxes; kept the first"
            )
    return chosen


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open_inputs(inputs: list[Path]) -> list[Pool]:
    seen: set[Path] = set()
    for folder in inputs:
        if folder.resolve() in seen:
            raise JdasError(f"{folder} is given more than once")
        seen.add(folder.resolve())
        if not folder.is_dir():
            raise JdasError(f"{folder} is not a folder")
        if not (folder / METADATA_FILENAME).exists():
            raise JdasError(f"{folder} has no {METADATA_FILENAME}; run 'jdas annotate' on it first")
    pools = [Pool.open(folder) for folder in inputs]

    first = pools[0]
    for other in pools[1:]:
        if set(other.labels) != set(first.labels):
            extra = sorted(set(other.labels) - set(first.labels))
            missing = sorted(set(first.labels) - set(other.labels))
            parts = []
            if extra:
                parts.append(f"has {', '.join(extra)}, which {first.folder} does not")
            if missing:
                parts.append(f"lacks {', '.join(missing)}")
            raise JdasError(f"Label sets differ: {other.folder} {' and '.join(parts)}")
    return pools


def _check_output(output: Path) -> None:
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise JdasError(f"{output} is not empty; choose another output folder or delete it")

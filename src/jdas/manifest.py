"""The Manifest: `manifest.txt` in a Pool, recording each picked image's source.

add-to-pool reads it so it never picks a source twice.

Format: blocks of `#` comment lines (the first starting with `# dataset-picker`,
kept from the tool's old name so existing Manifests stay valid), and one
`<image name>\t<source>` line per picture, where a video frame's source is
`<path>@<seconds>`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

MANIFEST_FILENAME = "manifest.txt"
MANIFEST_MARKER = "# dataset-picker"
_VIDEO_MOMENT = re.compile(r"^(.*)@(\d+\.\d{3})$")
_NUMBERED_NAME = re.compile(r"^(\d+)\.[A-Za-z0-9]+$")


class ForeignManifest(Exception):
    """A manifest.txt that was not written by add-to-pool or dataset-picker."""


@dataclass(frozen=True)
class Pick:
    """Where one picture in a Pool came from."""

    source: Path
    seconds: float | None = None  # the moment in a video; None for an image

    def __str__(self) -> str:
        return str(self.source) if self.seconds is None else f"{self.source}@{self.seconds:.3f}"

    @classmethod
    def parse(cls, text: str) -> Pick:
        match = _VIDEO_MOMENT.match(text)
        if match:
            return cls(Path(match[1]), float(match[2]))
        return cls(Path(text))


def has_manifest(folder: Path) -> bool:
    """True when the folder holds a Manifest (not a foreign manifest.txt)."""
    try:
        with (folder / MANIFEST_FILENAME).open(encoding="utf-8") as manifest:
            return manifest.readline().startswith(MANIFEST_MARKER)
    except (OSError, UnicodeDecodeError):
        return False


def read_manifest(folder: Path) -> dict[str, str]:
    """Image name -> source; empty when the folder has no Manifest.

    Raises ForeignManifest when manifest.txt exists but is not a Manifest.
    """
    path = folder / MANIFEST_FILENAME
    if not path.is_file():
        return {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        lines = []
    if not lines or not lines[0].startswith(MANIFEST_MARKER):
        raise ForeignManifest(path)
    sources = {}
    for line in lines:
        if line and not line.startswith("#") and "\t" in line:
            name, source = line.split("\t", 1)
            sources[name] = source
    return sources


def earlier_picks(folder: Path) -> list[Pick]:
    """Every source recorded in the folder's Manifest; empty when there is none."""
    try:
        return [Pick.parse(source) for source in read_manifest(folder).values()]
    except ForeignManifest:
        return []


def next_number(folder: Path) -> int:
    """One more than the highest numbered image in the folder, so new pictures follow on.

    Every extension counts: a merged Pool can hold `0007.png`, and a new
    `0007.jpg` beside it would clash in a Training set.
    """
    numbers = [int(m[1]) for p in folder.iterdir() if (m := _NUMBERED_NAME.match(p.name))]
    return max(numbers, default=0) + 1


def write_manifest(folder: Path, header: str, sources: dict[str, str]) -> None:
    """Write a whole Manifest at once (used when merging Pools)."""
    lines = [f"{MANIFEST_MARKER} {header}"] + [f"{name}\t{source}" for name, source in sources.items()]
    (folder / MANIFEST_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


class ManifestWriter:
    """Appends one run's block to the Manifest, a line at a time, so a crash loses nothing."""

    def __init__(self, folder: Path, header: dict[str, str]):
        path = folder / MANIFEST_FILENAME
        separator = "\n" if path.is_file() and path.stat().st_size else ""
        self._file: TextIO = path.open("a", encoding="utf-8")
        self._file.write(separator + f"{MANIFEST_MARKER} run {header.pop('date')}\n")
        for key, value in header.items():
            self._file.write(f"# {key}: {value}\n")
        self._file.flush()

    def add(self, name: str, pick: Pick) -> None:
        self._file.write(f"{name}\t{pick}\n")
        self._file.flush()

    def close(self, written: int, wanted: int) -> None:
        self._file.write(f"# written: {written} of {wanted}\n")
        self._file.close()

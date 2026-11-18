"""dataset-picker's Manifest (`manifest.txt`): each image's source (ADR 0004)."""

from __future__ import annotations

from pathlib import Path

MANIFEST_FILENAME = "manifest.txt"
MANIFEST_MARKER = "# dataset-picker"


class ForeignManifest(Exception):
    """A manifest.txt that was not written by dataset-picker."""


def read_manifest(folder: Path) -> dict[str, str]:
    """Image name -> source; empty when the folder has no Manifest.

    Raises ForeignManifest when manifest.txt exists but is not dataset-picker's.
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


def write_manifest(folder: Path, header: str, sources: dict[str, str]) -> None:
    """Write a Manifest that dataset-picker and jdas both accept."""
    lines = [f"{MANIFEST_MARKER} {header}"] + [f"{name}\t{source}" for name, source in sources.items()]
    (folder / MANIFEST_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")

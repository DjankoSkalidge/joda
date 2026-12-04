"""Source folders: the parts of a Pool by the folder its pictures were picked from (ADR 0028).

A picture's Source folder is the folder of its source in the Manifest. Pictures
whose source is not a path (an upload, `upload:<name>`) or that have no Manifest
line together form one Source folder, `by-hand`. A Source folder holds
everything under it: leaving out `/photos` leaves out `/photos/2023/...` too.
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass

from jdas.errors import JdasError
from jdas.manifest import ForeignManifest, Pick, read_manifest
from jdas.pool import Pool

BY_HAND = "by-hand"
BY_HAND_NAME = "Added by hand"
DEFAULT_LIST_LENGTH = 25


@dataclass(frozen=True)
class SourceFolder:
    """One entry of the Dashboard's list of Source folders.

    `images` and `annotated` count the pictures under `path` that no entry
    nested under it (with `parent` pointing up to it) counts already.
    """

    path: str
    name: str
    parent: str | None
    images: int
    annotated: int
    left_out: bool


def source_folders(pool: Pool) -> dict[str, str]:
    """Every image in the Pool's folder -> its Source folder: a path, or BY_HAND."""
    try:
        sources = read_manifest(pool.folder)
    except ForeignManifest:
        sources = {}
    folders = {}
    for name in pool.images():
        source = Pick.parse(sources[name]).source if name in sources else None
        folders[name] = str(source.parent) if source is not None and source.is_absolute() else BY_HAND
    return folders


def normalize(folder: str) -> str:
    """A folder as typed, in the form Source folders are compared in: no trailing slash."""
    folder = folder.strip()
    if folder == BY_HAND:
        return folder
    if not folder:
        raise JdasError("--without-folders: an empty folder name")
    return posixpath.normpath(folder)


def covers(outer: str, folder: str) -> bool:
    """True when `folder` is `outer` or lies under it; `/a` does not cover `/ab`."""
    if outer == BY_HAND or folder == BY_HAND:
        return outer == folder
    return folder == outer or folder.startswith(outer.rstrip("/") + "/")


def left_out_images(folder_of: dict[str, str], without: list[str]) -> set[str]:
    """The images in the Source folders `without`; refuses a folder that holds none of them."""
    empty = [w for w in without if not any(covers(w, f) for f in folder_of.values())]
    if empty:
        raise JdasError(f"--without-folders: no picture of the Pool comes from {', '.join(empty)}")
    return {name for name, folder in folder_of.items() if any(covers(w, folder) for w in without)}


def folder_list(pool: Pool, left_out: list[str] | None = None,
                length: int = DEFAULT_LIST_LENGTH) -> list[SourceFolder]:
    """The Pool's Source folders as a short list, for switching them off in the Dashboard.

    The tree of folders is collapsed: starting from the folder all pictures share,
    the entry with the most pictures is split into its subfolders first, as long as
    the list stays at most `length` long. A folder that also holds pictures itself
    stays listed, with its subfolders nested under it. Every folder of `left_out`
    is listed on its own, even past `length`, so a run's choice can be shown.
    """
    left_out = [normalize(w) for w in left_out or []]
    images: dict[str, int] = {}
    annotated: dict[str, int] = {}
    for name, folder in source_folders(pool).items():
        if pool.is_discarded(name):
            continue
        images[folder] = images.get(folder, 0) + 1
        annotated[folder] = annotated.get(folder, 0) + (pool.annotation(name) is not None)
    paths = [f for f in images if f != BY_HAND]

    listed: set[str] = set()
    if paths:
        root = posixpath.commonpath(paths)
        listed.add(root)
        children = _children(paths)

        def under(entry: str) -> int:
            return sum(n for f, n in images.items() if covers(entry, f)
                       and not any(o != entry and covers(entry, o) and covers(o, f) for o in listed))

        def split(entry: str) -> None:
            listed.update(children.get(entry, ()))
            if entry not in images:
                listed.discard(entry)

        def grows(entry: str) -> int:
            return len(children.get(entry, ())) - (entry not in images)

        extra = 1 if BY_HAND in images else 0
        while True:
            splittable = sorted((e for e in listed if children.get(e) and not children[e] <= listed),
                                key=lambda e: (-under(e), e))
            fits = [e for e in splittable if len(listed) + extra + grows(e) <= length]
            if not fits:
                break
            split(fits[0])
        for w in left_out:
            if w != BY_HAND and any(covers(w, f) for f in paths):
                listed.add(w)
        listed = {e for e in listed if under(e) > 0}

    entries = []
    for entry in sorted(listed):
        parent = max((o for o in listed if o != entry and covers(o, entry)), key=len, default=None)
        base = parent if parent is not None else posixpath.dirname(root)
        nested = [o for o in listed if o != entry and covers(entry, o)]
        counted = [f for f in images if covers(entry, f) and not any(covers(o, f) for o in nested)]
        entries.append(SourceFolder(
            path=entry,
            name=posixpath.relpath(entry, base) if entry != base else entry,
            parent=parent,
            images=sum(images[f] for f in counted),
            annotated=sum(annotated[f] for f in counted),
            left_out=any(covers(w, entry) for w in left_out),
        ))
    if BY_HAND in images:
        entries.append(SourceFolder(BY_HAND, BY_HAND_NAME, None, images[BY_HAND], annotated[BY_HAND],
                                    BY_HAND in left_out))
    return entries


def _children(paths: list[str]) -> dict[str, set[str]]:
    """Folder -> its subfolders that lead to pictures, for every folder from the root down."""
    root = posixpath.commonpath(paths)
    children: dict[str, set[str]] = {}
    for path in paths:
        while path != root:
            parent = posixpath.dirname(path)
            children.setdefault(parent, set()).add(path)
            path = parent
    return children

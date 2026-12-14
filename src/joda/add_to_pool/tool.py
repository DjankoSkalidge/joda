"""Picking images and video frames at random from Source Media into a Pool."""

from __future__ import annotations

import fnmatch
import logging
import math
import random
import secrets
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from joda.add_to_pool import checks
from joda.add_to_pool.shares import ShareType, allocate, weight
from joda.errors import JodaError
from joda.lock import hold_pool
from joda.manifest import (
    MANIFEST_FILENAME,
    ManifestWriter,
    Pick,
    earlier_picks,
    has_manifest,
    next_number,
)
from joda.media import (
    SOURCE_IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    MediaTypes,
    VideoInfo,
    frame_at,
    probe_video,
    save_jpeg,
    source_media_by_folder,
)
from joda.pool import METADATA_FILENAME, Pool
from joda.project_log import append_event
from joda.project_log import now as log_now

log = logging.getLogger(__name__)

DEFAULT_MIN_SIZE = 320  # pixels on the shorter side; half of YOLO's 640 training size
MIN_VIDEO_FRAMES = 5
VIDEO_WINDOW = (0.10, 0.90)  # frames are taken between these shares of a video's length
DEFAULT_FRAME_GAP = 60.0  # seconds at least between two frames of one video (ADR 0030)
DEFAULT_MAX_FRAMES_PER_VIDEO = 10  # frames one video gives at most, over every run (ADR 0030)
FRAME_TRIES = 3  # moments tried in a video before it is given up
JPEG_QUALITY = 95


@dataclass(frozen=True)
class Result:
    pool: Path
    written: int
    seed: int


def is_pool(folder: Path) -> bool:
    """A folder holding a Manifest or a Metadata file is a Pool."""
    return has_manifest(folder) or (folder / METADATA_FILENAME).is_file()


def add_to_pool(
    source: Path,
    pool: Path,
    *,
    count: int,
    types: MediaTypes = MediaTypes.BOTH,
    share_type: ShareType = ShareType.EQUAL,
    seed: int | None = None,
    min_size: int = DEFAULT_MIN_SIZE,
    filter_blur: float | None = None,
    frame_gap: float = DEFAULT_FRAME_GAP,
    max_frames_per_video: int = DEFAULT_MAX_FRAMES_PER_VIDEO,
    ignore: frozenset[str] = frozenset(),
    ignore_folders: frozenset[str] = frozenset(),
    command: str = "",
    recorded_source: str | None = None,
) -> Result:
    """Add up to `count` randomly picked pictures from `source` to the Pool.

    `source` is a folder of Source Media, or one photo or video. The Pool must
    exist: it is started with `joda init` (ADR 0010). Numbering continues after
    the highest numbered image already there, and no source is picked twice.

    Frames of one video lie at least `frame_gap` seconds apart, and one video gives
    at most `max_frames_per_video` frames, counting those of earlier runs (ADR 0030).

    `recorded_source` is written in the Manifest and the Project log in place of
    a single-file `source`'s path, for a file that will not stay where it is,
    such as one uploaded in the Dashboard (`upload:IMG_2041.jpg`, ADR 0019).
    """
    now = datetime.now()
    source = source.resolve()
    pool = pool.resolve()
    _check_pool(pool)
    if recorded_source is not None:
        if not source.is_file():
            raise JodaError("a recorded source is only for a single file, not a folder")
        if not recorded_source.strip() or any(c in recorded_source for c in "\t\n\r"):
            raise JodaError(f"not a recorded source: {recorded_source!r}")
    shown_source = recorded_source or str(source)

    with hold_pool(pool, command or None):  # one command changes a Pool at a time (ADR 0014)
        groups = _gather(source, pool, types, ignore, ignore_folders, share_type)
        if not groups:
            wanted = {MediaTypes.IMAGES: "images", MediaTypes.VIDEOS: "videos"}
            raise JodaError(f"no {wanted.get(types, 'images or videos')} found in {source}")
        if Pool.open(pool).images() and not has_manifest(pool):
            log.warning("%s has no %s; starting one, so the images already there have no "
                        "recorded source", pool, MANIFEST_FILENAME)

        seed = secrets.randbelow(2**31) if seed is None else seed
        picker = _Picker(
            rng=random.Random(seed),
            pool=pool,
            min_size=min_size,
            filter_blur=filter_blur,
            frame_gap=frame_gap,
            max_frames=max_frames_per_video,
            earlier=earlier_picks(pool),
            recorded_source=recorded_source,
        )
        options = [f"--count {count}", f"--types {types.value}", f"--share-type {share_type.value}",
                   f"--min-size {min_size}",
                   f"--filter-blur {filter_blur:g}" if filter_blur is not None else "--filter-blur off",
                   f"--frame-gap {frame_gap:g}", f"--max-frames-per-video {max_frames_per_video}",
                   *(f"--ignore {name}" for name in sorted(ignore)),
                   *(f"--ignore-folder {pattern}" for pattern in sorted(ignore_folders))]
        picker.manifest = ManifestWriter(pool, {
            "date": now.isoformat(timespec="seconds"),
            "command": command or "(not recorded)",
            "source": shown_source,
            "seed": str(seed),
            "options": " ".join(options),
        })
        error = None
        try:
            picker.run(groups, count, share_type)
        except BaseException as e:
            error = str(e) or type(e).__name__
            raise
        finally:
            picker.manifest.close(picker.written, count)
            append_event(pool, {  # the Project log (ADR 0016)
                "event": "add-to-pool", "started": now.isoformat(timespec="seconds"), "ended": log_now(),
                "command": command or None, "source": shown_source, "wanted": count,
                "written": picker.written, "seed": seed, **({"error": error} if error else {}),
            })

        if picker.written < count:
            log.warning("only %d of %d pictures written to %s: the source has no more usable media",
                        picker.written, count, pool)
        else:
            log.info("written: %d pictures to %s (seed %d)", picker.written, pool, seed)
        return Result(pool, picker.written, seed)


def _check_pool(pool: Path) -> None:
    """Refuse anything but a Pool: a folder holding a Metadata file."""
    if pool.exists() and not pool.is_dir():
        raise JodaError(f"{pool} is not a folder")
    if not (pool / METADATA_FILENAME).is_file():
        raise JodaError(
            f"{pool} is not a Pool (it has no {METADATA_FILENAME}); start one with "
            "'joda init PROJECT --labels ...', or run 'joda init' on the folder around a pool/ to adopt it"
        )
    if (pool / MANIFEST_FILENAME).exists() and not has_manifest(pool):
        raise JodaError(f"{pool / MANIFEST_FILENAME} is not a Manifest; move it out of the way first")


def _gather(
    source: Path,
    pool: Path,
    types: MediaTypes,
    ignore: frozenset[str],
    ignore_folders: frozenset[str],
    share_type: ShareType,
) -> dict[Path, list[Path]]:
    """The Source Media to pick from, keyed by the folder that gets a share (one key for random).

    The Pool itself, any other Pool inside `source`, and folders whose name
    matches a pattern in `ignore_folders` are never picked from. A single file
    is its folder's one item: named on purpose, it is not held to `ignore`.
    """
    if source.is_file():
        return _single_file(source, types)
    by_folder = source_media_by_folder(
        source,
        ignore,
        prune=lambda folder: folder == pool or is_pool(folder) or _matches(folder.name, ignore_folders),
    )
    groups: dict[Path, list[Path]] = {}
    for folder, media in by_folder.items():
        items = []
        if types is not MediaTypes.VIDEOS:
            items += media.images
        if types is not MediaTypes.IMAGES:
            items += media.videos
        if items:
            groups[folder] = items
    if share_type is ShareType.RANDOM and groups:
        return {source: [item for items in groups.values() for item in items]}
    return groups


def _single_file(source: Path, types: MediaTypes) -> dict[Path, list[Path]]:
    extension = source.suffix.lower()
    if extension not in SOURCE_IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
        raise JodaError(f"{source} is not a photo or video joda can read "
                        f"({', '.join(sorted(SOURCE_IMAGE_EXTENSIONS | VIDEO_EXTENSIONS))})")
    if is_pool(source.parent):
        raise JodaError(f"{source} is in a Pool already; add-to-pool never picks from a Pool")
    is_video = extension in VIDEO_EXTENSIONS
    if (types is MediaTypes.IMAGES and is_video) or (types is MediaTypes.VIDEOS and not is_video):
        return {}
    return {source.parent: [source]}


def _matches(name: str, patterns: frozenset[str]) -> bool:
    """Whether `name` matches any glob pattern, without regard to case."""
    return any(fnmatch.fnmatchcase(name.lower(), pattern.lower()) for pattern in patterns)


def _is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


@dataclass
class _Picker:
    rng: random.Random
    pool: Path
    min_size: int
    filter_blur: float | None
    earlier: list[Pick]
    frame_gap: float = DEFAULT_FRAME_GAP
    max_frames: int = DEFAULT_MAX_FRAMES_PER_VIDEO
    recorded_source: str | None = None  # written in place of the source's path
    manifest: ManifestWriter | None = None
    written: int = 0
    _moments: dict[Path, list[float]] = field(default_factory=dict)  # frames taken per video
    _videos: dict[Path, VideoInfo | None] = field(default_factory=dict)  # None: unusable
    _used_images: set[Path] = field(default_factory=set)
    _number: int = 0

    def __post_init__(self) -> None:
        for pick in self.earlier:
            if pick.seconds is None:
                self._used_images.add(pick.source)
            else:
                self._moments.setdefault(pick.source, []).append(pick.seconds)
        self._number = next_number(self.pool)

    def run(self, groups: dict[Path, list[Path]], count: int, share_type: ShareType) -> None:
        # Fresh items first: images not used before, videos with no frame taken yet.
        fresh = {}
        for folder, items in groups.items():
            unused = [
                item for item in items if item not in self._used_images and item not in self._moments
            ]
            self.rng.shuffle(unused)
            fresh[folder] = unused
        weights = {folder: weight(share_type, len(items)) for folder, items in groups.items()}

        while self.written < count:
            open_folders = {folder: items for folder, items in fresh.items() if items}
            if not open_folders:
                break
            quotas = allocate(
                count - self.written,
                {folder: weights[folder] for folder in open_folders},
                {folder: len(items) for folder, items in open_folders.items()},
                self.rng,
            )
            for folder, quota in quotas.items():
                taken = 0
                while taken < quota and fresh[folder]:
                    if self._take(fresh[folder].pop()):
                        taken += 1

        # Fresh Source Media has run out: more frames from videos, round by round.
        videos = sorted({item for items in groups.values() for item in items if _is_video(item)})
        self.rng.shuffle(videos)
        while self.written < count and videos:
            for video in list(videos):
                if self.written >= count:
                    break
                if not self._take(video):
                    videos.remove(video)

    def _take(self, item: Path) -> bool:
        """Write one picture from the item; False when it gave none worth keeping."""
        if _is_video(item):
            return self._take_frame(item)
        picture = self._image(item)
        if picture is None:
            return False
        self._used_images.add(item)
        self._write(picture, Pick(item))
        return True

    def _image(self, path: Path) -> Image.Image | None:
        try:
            with Image.open(path) as image:
                if min(image.size) < self.min_size:
                    log.debug("skipped %s: smaller than %d px", path, self.min_size)
                    return None
                picture = _flatten(ImageOps.exif_transpose(image))
        except Exception as error:  # noqa: BLE001 - one corrupt or unsupported file must not stop a run
            log.warning("cannot read %s: %s", path, error)
            return None
        reason = self._rejection(picture)
        if reason:
            log.debug("skipped %s: %s", path, reason)
            return None
        return picture

    def _take_frame(self, video: Path) -> bool:
        info = self._video_info(video)
        if info is None:
            return False
        for _ in range(FRAME_TRIES):
            moment = self._free_moment(video, info)
            if moment is None:
                return False
            frame = frame_at(video, moment)
            if frame is None:
                log.debug("no frame at %.1fs in %s", moment, video)
                continue
            if min(frame.size) < self.min_size:
                log.debug("skipped %s: smaller than %d px", video, self.min_size)
                self._videos[video] = None
                return False
            reason = self._rejection(frame)
            if reason:
                log.debug("skipped %s at %.1fs: %s", video, moment, reason)
                continue
            self._moments.setdefault(video, []).append(moment)
            self._write(frame, Pick(video, moment))
            return True
        log.debug("gave up on %s after %d tries", video, FRAME_TRIES)
        self._videos[video] = None
        return False

    def _video_info(self, video: Path) -> VideoInfo | None:
        """The video's info, or None when it is too short, too small or already given up."""
        if video not in self._videos:
            probed = probe_video(video)
            info: VideoInfo | None = probed
            if probed.frames is not None and probed.frames < MIN_VIDEO_FRAMES:
                log.debug("skipped %s: fewer than %d frames", video, MIN_VIDEO_FRAMES)
                info = None
            elif probed.width and probed.height and min(probed.width, probed.height) < self.min_size:
                log.debug("skipped %s: smaller than %d px", video, self.min_size)
                info = None
            self._videos[video] = info
        return self._videos[video]

    def _free_moment(self, video: Path, info: VideoInfo) -> float | None:
        """A random moment in the middle of the video, `frame_gap` from frames already taken; None when full."""
        taken = self._moments.get(video, [])
        if len(taken) >= self.max_frames:
            return None
        if not info.duration:  # length unknown: only the first frame
            return None if taken else 0.0
        start, end = (share * info.duration for share in VIDEO_WINDOW)
        free = free_stretches(start, end, taken, self.frame_gap)
        if not free:
            return None
        total = sum(high - low for low, high in free)
        if total <= 0:  # only single moments are left
            low, _ = self.rng.choice(free)
            return low
        at = self.rng.uniform(0, total)
        for low, high in free:
            if at <= high - low:
                return _inside(low + at, low, high)
            at -= high - low
        low, high = free[-1]
        return _inside(high, low, high)

    def _rejection(self, picture: Image.Image) -> str | None:
        reason = checks.blank_reason(picture)
        if reason is None and self.filter_blur is not None:
            score = checks.blur_score(picture)
            if score < self.filter_blur:
                reason = f"blurry (score {score:.0f}, below {self.filter_blur:g})"
        return reason

    def _write(self, picture: Image.Image, pick: Pick) -> None:
        if self.recorded_source is not None:
            pick = Pick(Path(self.recorded_source), pick.seconds)
        name = f"{self._number:04d}.jpg"
        save_jpeg(picture, self.pool / name, quality=JPEG_QUALITY)
        assert self.manifest is not None
        self.manifest.add(name, pick)
        log.debug("%s <- %s", name, pick)
        self._number += 1
        self.written += 1


def free_stretches(start: float, end: float, taken: list[float], gap: float) -> list[tuple[float, float]]:
    """The stretches of [start, end] at least `gap` from every moment in `taken`, in order.

    A stretch can be a single moment (low == high) when two taken moments are exactly 2 x gap apart.
    """
    stretches = [(start, end)]
    for moment in sorted(taken):
        low_cut, high_cut = moment - gap, moment + gap
        kept = []
        for low, high in stretches:
            if high <= low_cut or low >= high_cut:  # touching the cut is allowed: exactly gap apart
                kept.append((low, high))
                continue
            if low <= low_cut:
                kept.append((low, low_cut))
            if high >= high_cut:
                kept.append((high_cut, high))
        stretches = kept
    return stretches


def _inside(moment: float, low: float, high: float) -> float:
    """`moment` to the millisecond, as the Manifest keeps it, without leaving [low, high]."""
    rounded = round(moment, 3)
    if rounded < low:
        rounded = math.ceil(low * 1000) / 1000
    if rounded > high:
        rounded = math.floor(high * 1000) / 1000
    return rounded if low <= rounded <= high else moment


def _flatten(image: Image.Image) -> Image.Image:
    """RGB, with any transparent areas turned white."""
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")

"""A pool and its Metadata file (see GLOSSARY.md)."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, TypeGuard

from jdas.atomic import atomic_replace
from jdas.box import Box
from jdas.errors import JdasError
from jdas.image_formats import IMAGE_EXTENSIONS

METADATA_FILENAME = "jdas_metadata.json"
# 2 added the Test reserve, 3 its Reserve draws (ADR 0035), 4 the proportional Background ratio (ADR 0037),
# 5 renamed `negative_ratio` to `background_ratio` (ADR 0042); 1 to 4 are still read
FORMAT_VERSION = 5
DEFAULT_RESERVE_FRACTION = 0.1
# No enforced Background ratio: the reserve takes `fraction` of the Background images, as of the images with Boxes,
# so it holds the Pool's own mix (ADR 0037).
PROPORTIONAL: Literal["proportional"] = "proportional"
# PROPORTIONAL, the default, or a share the reserve itself must hold, enforced, set only with --reserve-backgrounds R
BackgroundRatio = float | Literal["proportional"]
DEFAULT_RESERVE_BACKGROUND_RATIO: BackgroundRatio = PROPORTIONAL


@dataclass
class TestReserve:
    """Which images are decided for the Test reserve (ADR 0008), and how much to reserve.

    `fraction` is the share of images to reserve. By default the Background images
    are reserved at that same share, PROPORTIONAL, with no ratio of their own
    (ADR 0037); only a share set with --reserve-backgrounds makes `background_ratio`
    the share of Background images the reserve itself must hold, and is checked.
    """

    __test__ = False  # not a pytest test class, despite the name

    fraction: float = DEFAULT_RESERVE_FRACTION
    background_ratio: BackgroundRatio = DEFAULT_RESERVE_BACKGROUND_RATIO
    reserved: set[str] = field(default_factory=set)
    not_reserved: set[str] = field(default_factory=set)
    draw: int = 1  # the Reserve draw: 1 until the first Reshuffle (ADR 0035)
    drawn: str | None = None  # when this draw was made; None for draw 1, which grew with the Pool
    earlier: list[EarlierDraw] = field(default_factory=list)  # oldest first


@dataclass
class EarlierDraw:
    """A Reserve draw a Reshuffle ended: kept in the Metadata file, though nothing reads it yet (ADR 0035)."""

    draw: int
    drawn: str | None
    fraction: float
    background_ratio: BackgroundRatio
    reserved: list[str]


@dataclass
class ReshufflePlan:
    """What a Reshuffle would draw (ADR 0035); `Pool.reshuffle` carries it out."""

    draw: int  # the new Reserve draw's number
    fraction: float
    background_ratio: BackgroundRatio
    reserved: set[str]  # the new Test reserve
    moved_out: int  # annotated images of the current reserve, that go to train and val
    label_gaps: list[str]  # Labels without a Box in the new reserve
    warnings: list[str] = field(default_factory=list)

    @property
    def moved_in(self) -> int:
        return len(self.reserved)


class Pool:
    def __init__(
        self,
        folder: Path,
        labels: list[str],
        annotations: dict[str, list[Box]],
        discarded: set[str],
        checked: dict[str, list[str]] | None = None,
        reserve: TestReserve | None = None,
        rng: random.Random | None = None,
    ):
        self.folder = folder
        self.labels = labels
        self._annotations = annotations
        self._discarded = discarded
        self._reserve = reserve or TestReserve()
        self._rng = rng or random.Random()  # decides the Test reserve; seeded in tests
        # Checked Labels per annotated image; missing means the whole Label set.
        self._checked = {name: list((checked or {}).get(name, labels)) for name in annotations}

    @property
    def metadata_path(self) -> Path:
        return self.folder / METADATA_FILENAME

    @classmethod
    def open(
        cls, folder: Path | str, labels: list[str] | None = None, rng: random.Random | None = None
    ) -> Pool:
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
            return cls(folder, list(labels), {}, set(), rng=rng)
        stored_labels, annotations, discarded, checked, reserve = _parse_metadata(path)
        return cls(folder, _merge_labels(stored_labels, labels), annotations, discarded, checked, reserve, rng)

    @classmethod
    def create(
        cls,
        folder: Path,
        labels: list[str],
        annotations: dict[str, list[Box]],
        checked: dict[str, list[str]] | None = None,
        reserve: TestReserve | None = None,
        rng: random.Random | None = None,
    ) -> Pool:
        """Write a new Metadata file in `folder` in one go.

        `checked` gives Checked Labels per image; an image not in it is checked for all Labels.
        """
        _check_labels(labels)
        pool = cls(folder, list(labels), dict(annotations), set(), checked, reserve, rng)
        pool._write()
        return pool

    def images(self) -> list[str]:
        return sorted(
            p.name
            for p in self.folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    def queue(self, redo: list[str] | None = None, only: list[str] | None = None) -> list[str]:
        """Images to show: the Unannotated and Incomplete images, or exactly `redo` if given.

        With `only`, the images not yet checked for one of those Labels (ADR 0034).
        """
        images = self.images()
        if redo:
            unknown = [name for name in redo if name not in images]
            if unknown:
                raise JdasError(f"--redo names images not in {self.folder}: {', '.join(unknown)}")
            return list(dict.fromkeys(redo))
        wanted = self.labels if only is None else only
        return [
            name
            for name in images
            if name not in self._discarded
            and (name not in self._annotations or any(label not in self._checked[name] for label in wanted))
        ]

    def missing_images(self, images: list[str] | None = None) -> list[str]:
        """Annotated or Discarded images whose file is no longer in the folder (or not in `images`, its listing)."""
        present = set(self.images() if images is None else images)
        return sorted((self._annotations.keys() | self._discarded) - present)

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

    def is_discarded(self, name: str) -> bool:
        return name in self._discarded

    @property
    def reserve_fraction(self) -> float:
        """The share of images with Boxes reserved for Test."""
        return self._reserve.fraction

    @property
    def reserve_background_ratio(self) -> BackgroundRatio:
        """The share of Background images the Test reserve should hold, or PROPORTIONAL (ADR 0037)."""
        return self._reserve.background_ratio

    def is_reserved(self, name: str) -> bool:
        """Reserved for Test: `name` only ever goes into the test Split."""
        return name in self._reserve.reserved

    def is_decided(self, name: str) -> bool:
        """Whether `name` has been decided for the Test reserve, either way."""
        return name in self._reserve.reserved or name in self._reserve.not_reserved

    def reserved(self) -> set[str]:
        return set(self._reserve.reserved)

    @property
    def reserve_draw(self) -> int:
        """The current Reserve draw: 1 until the first Reshuffle (ADR 0035)."""
        return self._reserve.draw

    @property
    def reserve_drawn(self) -> str | None:
        """When the current Reserve draw was drawn; None for draw 1, which grew with the Pool."""
        return self._reserve.drawn

    def plan_reshuffle(
        self, fraction: float | None = None, background_ratio: BackgroundRatio | None = None
    ) -> ReshufflePlan:
        """Draw a new Test reserve from the annotated images not reserved now, without writing it (ADR 0035).

        Exactly `fraction` of the images with Boxes, and of the Background images
        when `background_ratio` is PROPORTIONAL (ADR 0037), else the ones that
        ratio asks for; the current settings when they are None. Too few
        Background images are refused only for a share given here, an enforced
        ratio asked for now; otherwise the reserve takes them all, with a warning.
        """
        fraction = self._reserve.fraction if fraction is None else fraction
        ratio_given = background_ratio is not None
        background_ratio = self._reserve.background_ratio if background_ratio is None else background_ratio
        check_reserve_settings(fraction, background_ratio)
        positives = sorted(n for n, boxes in self._annotations.items() if boxes)
        backgrounds = sorted(n for n, boxes in self._annotations.items() if not boxes)
        if not positives:
            raise JdasError(f"{self.folder} has no annotated images with Boxes to draw a Test reserve from")
        current = self._reserve.reserved
        free_positives = [n for n in positives if n not in current]
        free_backgrounds = [n for n in backgrounds if n not in current]

        take = round(fraction * len(positives))
        if take > len(free_positives):
            highest = _highest(lambda f: round(f * len(positives)) <= len(free_positives))
            raise JdasError(f"--reserve {fraction:g} needs {take} images with Boxes for the Test reserve, but only "
                            f"{len(free_positives)} are not reserved now; at most {highest:g}")
        warnings = []
        if background_ratio == PROPORTIONAL:  # the default: no ratio of their own
            take_backgrounds = round(fraction * len(backgrounds))
            asks = f"the Pool's own share of Background images asks for {take_backgrounds} of them"
        else:
            take_backgrounds = _backgrounds_for(background_ratio, take)
            asks = (f"the Test reserve's Background ratio of {background_ratio:g} asks for {take_backgrounds} "
                    "Background images")
        if take_backgrounds > len(free_backgrounds):
            if ratio_given and background_ratio != PROPORTIONAL:  # an enforced ratio, asked for now
                highest = _highest(lambda r: _backgrounds_for(r, take) <= len(free_backgrounds))
                raise JdasError(f"--reserve-backgrounds {background_ratio:g} needs {take_backgrounds} Background "
                                f"images for the Test reserve, but only {len(free_backgrounds)} are not reserved now; "
                                f"at most {highest:g}")
            warnings.append(f"{asks}, but only {len(free_backgrounds)} are not reserved now; it takes those")
            take_backgrounds = len(free_backgrounds)

        reserved = set(self._rng.sample(free_positives, take))
        reserved |= set(self._rng.sample(free_backgrounds, take_backgrounds))
        drawn_labels = {box.label for name in reserved for box in self._annotations[name]}
        return ReshufflePlan(
            draw=self._reserve.draw + 1, fraction=fraction, background_ratio=background_ratio, reserved=reserved,
            moved_out=len(current & self._annotations.keys()),
            label_gaps=[label for label in self.labels if label not in drawn_labels], warnings=warnings,
        )

    def reshuffle(self, plan: ReshufflePlan, drawn: str) -> None:
        """Make `plan`'s Test reserve the Pool's, as Reserve draw `plan.draw`, drawn at `drawn` (ADR 0035).

        The current reserve is kept as an earlier draw; its images become not reserved.
        """
        old = self._reserve
        if plan.draw != old.draw + 1:
            raise ValueError(f"the plan is for Reserve draw {plan.draw}, but the Pool is on draw {old.draw}")
        draw = EarlierDraw(old.draw, old.drawn, old.fraction, old.background_ratio, sorted(old.reserved))
        earlier = [*old.earlier, draw]
        decided = old.reserved | old.not_reserved | self._annotations.keys()
        self._reserve = TestReserve(plan.fraction, plan.background_ratio, set(plan.reserved), decided - plan.reserved,
                                    draw=plan.draw, drawn=drawn, earlier=earlier)
        self._write()

    def set_reserve_settings(self, fraction: float, background_ratio: BackgroundRatio) -> None:
        """Change how much is reserved for Test; only while no image is decided yet."""
        check_reserve_settings(fraction, background_ratio)
        decided = len(self._reserve.reserved) + len(self._reserve.not_reserved)
        if decided:
            raise JdasError(
                f"{decided} images in {self.folder} are already decided for the Test reserve; "
                "its settings can only be chosen before the first image is"
            )
        self._reserve.fraction, self._reserve.background_ratio = fraction, background_ratio
        self._write()

    def undecided(self) -> list[str]:
        """Annotated images not decided for the Test reserve yet, such as those of an older Pool."""
        return sorted(n for n in self._annotations if not self.is_decided(n))

    def decide_undecided(self) -> tuple[int, int]:
        """Decide every annotated image not decided yet; returns (decided, reserved).

        Images with Boxes go first, so the Background images' target counts them.
        """
        names = self.undecided()
        if not names:
            return 0, 0
        self._rng.shuffle(names)
        names.sort(key=lambda n: not self._annotations[n])  # stable: images with Boxes first
        tally = _ReserveTally(self)
        for name in names:
            self._decide(name, tally)
        self._write()
        return len(names), sum(1 for n in names if self.is_reserved(n))

    def _decide(self, name: str, tally: _ReserveTally) -> None:
        """Reserve `name` for Test or not, for good (ADR 0008).

        Random with chance `fraction`, but forced so that afterwards the reserve
        is never 2 or more behind its target nor more than 1 ahead of it, so the
        counts never drift; a target of 0 reserves nothing. The target is `fraction`
        of the images with Boxes, and by default (PROPORTIONAL, ADR 0037) of the
        Background images too. Only an enforced `background_ratio` makes the Background
        images' target that share of the reserve the images with Boxes are
        expected to give, and at least 1, so Background images annotated before
        any image with Boxes can still be reserved.
        """
        reserve = self._reserve
        if self._annotations[name]:
            target = reserve.fraction * (tally.positives + 1)
            have = tally.reserved_positives
        elif reserve.background_ratio == PROPORTIONAL:  # the default: no ratio of their own
            target = reserve.fraction * (tally.backgrounds + 1)
            have = tally.reserved_backgrounds
        else:  # an enforced ratio, set with --reserve-backgrounds R
            ratio = reserve.background_ratio
            target = ratio / (1 - ratio) * reserve.fraction * tally.positives
            if ratio > 0:
                target = max(1.0, target)
            have = tally.reserved_backgrounds
        if target == 0 or have + 1 - target > 1:
            reserved = False
        elif have - target <= -2:
            reserved = True
        else:
            reserved = self._rng.random() < reserve.fraction
        (reserve.reserved if reserved else reserve.not_reserved).add(name)
        tally.add(bool(self._annotations[name]), reserved)

    def save_annotation(self, name: str, boxes: list[Box], checked: list[str] | None = None) -> None:
        """Record `name`'s Annotation, checked for the whole Label set; recovers a Discarded image.

        With `checked`, it is checked for those Labels only, on top of the ones it was checked
        for before (ADR 0034). The first time, `name` is also decided for the Test reserve, by
        whether it has any Box; that never changes.
        """
        if checked is not None and (unknown := [label for label in checked if label not in self.labels]):
            raise ValueError(f"not in the Label set: {', '.join(unknown)}")
        before = self._checked.get(name, []) if name in self._annotations else []
        self._discarded.discard(name)
        self._annotations[name] = list(boxes)
        now = set(self.labels if checked is None else [*before, *checked])
        self._checked[name] = [label for label in self.labels if label in now]
        if not self.is_decided(name):
            self._decide(name, _ReserveTally(self))
        self._write()

    def discard(self, name: str) -> None:
        """Mark `name` as a Discarded image, dropping any Annotation."""
        self._annotations.pop(name, None)
        self._checked.pop(name, None)
        self._discarded.add(name)
        self._write()

    def _write(self) -> None:
        reserve = self._reserve
        test_reserve = {
            "fraction": reserve.fraction,
            "background_ratio": reserve.background_ratio,
            "reserved": sorted(reserve.reserved),
            "not_reserved": sorted(reserve.not_reserved),
            "draw": reserve.draw,
            "drawn": reserve.drawn,
            "earlier_draws": [asdict(earlier) for earlier in reserve.earlier],
        }
        data = {
            # Always the latest version: no older one has `background_ratio` (ADR 0042).
            "version": FORMAT_VERSION,
            "labels": self.labels,
            "annotations": {
                name: {
                    "checked": self.checked_labels(name),
                    "boxes": [asdict(box) for box in boxes],
                }
                for name, boxes in sorted(self._annotations.items())
            },
            "discarded": sorted(self._discarded),
            "test_reserve": test_reserve,
        }
        # A crash mid-write can never leave a truncated Metadata file behind.
        with atomic_replace(self.metadata_path) as tmp:
            tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


class _ReserveTally:
    """How many decided, annotated images have Boxes or not, and how many of each are reserved."""

    def __init__(self, pool: Pool):
        self.positives = self.backgrounds = self.reserved_positives = self.reserved_backgrounds = 0
        for name, boxes in pool._annotations.items():
            if pool.is_decided(name):
                self.add(bool(boxes), pool.is_reserved(name))

    def add(self, has_boxes: bool, reserved: bool) -> None:
        if has_boxes:
            self.positives += 1
            self.reserved_positives += reserved
        else:
            self.backgrounds += 1
            self.reserved_backgrounds += reserved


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
    for old in ("lost", "excluded"):
        if "discarded" not in data and old in data:
            # Discarded images were called "lost", and before that "excluded"; the next
            # write stores them under "discarded".
            data["discarded"] = data.pop(old)
    missing = {"version", "labels", "annotations", "discarded"} - data.keys()
    if missing:
        raise damaged(f"missing keys: {', '.join(sorted(missing))}")
    if data["version"] not in (1, 2, 3, 4, FORMAT_VERSION):
        raise damaged(f"unsupported version {data['version']!r}, expected {FORMAT_VERSION}")
    if (data["version"] == 1) == ("test_reserve" in data):
        raise damaged("'test_reserve' belongs in version 2, and only there")

    labels = data["labels"]
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise damaged("'labels' must be a list of strings")
    discarded = data["discarded"]
    if not isinstance(discarded, list) or not all(isinstance(x, str) for x in discarded):
        raise damaged("'discarded' must be a list of filenames")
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

    both = sorted(set(discarded) & annotations.keys())
    if both:
        raise damaged(f"images both annotated and discarded: {', '.join(both)}")
    reserve = _parse_reserve(data.get("test_reserve"), damaged, version=data["version"])
    return list(labels), annotations, set(discarded), checked, reserve


def _is_share(value: object) -> TypeGuard[float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and 0 <= value < 1


def check_reserve_settings(fraction: float, background_ratio: BackgroundRatio) -> None:
    """Refuse a Test reserve fraction, or an enforced Background ratio, outside 0 to below 1."""
    if not _is_share(fraction):
        raise JdasError(f"--reserve must be at least 0 and below 1, got {fraction}")
    if background_ratio == PROPORTIONAL:  # the default: no ratio to check
        return
    if not _is_share(background_ratio):
        raise JdasError(
            f"--reserve-backgrounds must be at least 0 and below 1, or {PROPORTIONAL}, got {background_ratio}")


def describe_background_ratio(background_ratio: BackgroundRatio) -> str:
    """How the Test reserve's Background images are counted, to follow "N% of the images with Boxes, "."""
    if background_ratio == PROPORTIONAL:
        return "the same share of the Background images"
    return f"{background_ratio:.0%} of it Background images"


def _ratio(value: object, proportional: bool) -> BackgroundRatio | None:
    """`value` as a Background ratio; None when it is not one. PROPORTIONAL only when `proportional`."""
    if proportional and value == PROPORTIONAL:
        return PROPORTIONAL
    return float(value) if _is_share(value) else None


def _highest(fits) -> float:
    """The highest share in hundredths, below 1, for which `fits(share)` holds; 0 when none above it does."""
    return next((h / 100 for h in range(99, 0, -1) if fits(h / 100)), 0.0)


def _backgrounds_for(background_ratio: float, positives: int) -> int:
    """The Background images a Test reserve with `positives` images with Boxes holds at `background_ratio`."""
    return round(background_ratio / (1 - background_ratio) * positives)


def _parse_reserve(raw: object, damaged, version: int = 2) -> TestReserve:
    if raw is None:
        return TestReserve()
    with_draws, proportional = version >= 3, version >= 4
    ratio_key = _ratio_key(version)
    keys = {"fraction", ratio_key, "reserved", "not_reserved"} | (
        {"draw", "drawn", "earlier_draws"} if with_draws else set())
    if not isinstance(raw, dict) or not keys <= raw.keys():
        raise damaged(f"'test_reserve' must be an object with {', '.join(sorted(keys))}")
    if not _is_share(raw["fraction"]):
        raise damaged("the Test reserve 'fraction' must be at least 0 and below 1")
    background_ratio = _ratio(raw[ratio_key], proportional)
    if background_ratio is None:
        raise damaged(f"the Test reserve '{ratio_key}' must be at least 0 and below 1"
                      + (f", or {PROPORTIONAL!r}" if proportional else ""))
    lists = {}
    for key in ("reserved", "not_reserved"):
        value = raw[key]
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            raise damaged(f"'{key}' in 'test_reserve' must be a list of filenames")
        lists[key] = set(value)
    both = sorted(lists["reserved"] & lists["not_reserved"])
    if both:
        raise damaged(f"images both reserved and not reserved for Test: {', '.join(both)}")
    reserve = TestReserve(float(raw["fraction"]), background_ratio, lists["reserved"], lists["not_reserved"])
    if with_draws:
        reserve.draw, reserve.drawn = _parse_draw(raw, "the Test reserve", damaged)
        earlier = raw["earlier_draws"]
        if not isinstance(earlier, list):
            raise damaged("'earlier_draws' in 'test_reserve' must be a list")
        reserve.earlier = [_parse_earlier_draw(entry, damaged, version) for entry in earlier]
    return reserve


def _ratio_key(version: int) -> str:
    """The Background ratio's key in a Metadata file of `version`: `negative_ratio` before 5 (ADR 0042)."""
    return "background_ratio" if version >= 5 else "negative_ratio"


def _parse_draw(raw: dict, what: str, damaged) -> tuple[int, str | None]:
    draw, drawn = raw["draw"], raw["drawn"]
    if isinstance(draw, bool) or not isinstance(draw, int) or draw < 1:
        raise damaged(f"the Reserve draw of {what} must be a whole number from 1")
    if drawn is not None and not isinstance(drawn, str):
        raise damaged(f"'drawn' of {what} must be a date or null")
    return draw, drawn


def _parse_earlier_draw(raw: object, damaged, version: int) -> EarlierDraw:
    proportional, ratio_key = version >= 4, _ratio_key(version)
    keys = {"draw", "drawn", "fraction", ratio_key, "reserved"}
    if not isinstance(raw, dict) or not keys <= raw.keys():
        raise damaged(f"each of 'earlier_draws' must be an object with {', '.join(sorted(keys))}")
    draw, drawn = _parse_draw(raw, "an earlier draw", damaged)
    background_ratio = _ratio(raw[ratio_key], proportional)
    if not _is_share(raw["fraction"]) or background_ratio is None:
        raise damaged(f"Reserve draw {draw}'s 'fraction' and '{ratio_key}' must be at least 0 and below 1"
                      + (f", or '{ratio_key}' {PROPORTIONAL!r}" if proportional else ""))
    reserved = raw["reserved"]
    if not isinstance(reserved, list) or not all(isinstance(x, str) for x in reserved):
        raise damaged(f"'reserved' of Reserve draw {draw} must be a list of filenames")
    return EarlierDraw(draw, drawn, float(raw["fraction"]), background_ratio, list(reserved))

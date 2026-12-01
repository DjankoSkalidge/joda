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
FORMAT_VERSION = 1  # restarted at 1 for the first public release (ADR 0043)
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


MIN_SPLIT_INTO, MAX_SPLIT_INTO = 2, 6  # a Label split makes this many new Labels (ADR 0046)


@dataclass(frozen=True)
class LabelSplit:
    """A Label split in progress (ADR 0046): the Boxes of `old` are being sorted into the `new` Labels.

    While it runs, the Label set holds both, the new ones right after `old`. A Box that still
    has `old` is undecided; the split finishes when none is left.
    """

    old: str
    new: tuple[str, ...]

    @property
    def labels(self) -> tuple[str, ...]:
        """Every Label the split is about, the old one first."""
        return (self.old, *self.new)


@dataclass
class SplitEnd:
    """What happened to the Label split when the Metadata file was last written."""

    finished: bool = False  # the last Box of the old Label was decided, and the old Label left the Label set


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
        label_split: LabelSplit | None = None,
    ):
        self.folder = folder
        self.labels = labels
        self._annotations = annotations
        self._discarded = discarded
        self._reserve = reserve or TestReserve()
        self._rng = rng or random.Random()  # decides the Test reserve; seeded in tests
        # Checked Labels per annotated image; missing means the whole Label set.
        self._checked = {name: list((checked or {}).get(name, labels)) for name in annotations}
        self._split = label_split
        self.split_end = SplitEnd()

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
        stored_labels, annotations, discarded, checked, reserve, label_split = _parse_metadata(path)
        return cls(folder, _merge_labels(stored_labels, labels), annotations, discarded, checked, reserve, rng,
                   label_split)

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

        With `only`, the images not yet checked for one of those Labels (ADR 0034). During a
        Label split, the new Labels of an image still holding Boxes of the old one are left
        to the split, and the old Label is never annotated for (ADR 0046).
        """
        images = self.images()
        if redo:
            unknown = [name for name in redo if name not in images]
            if unknown:
                raise JdasError(f"--redo names images not in {self.folder}: {', '.join(unknown)}")
            return list(dict.fromkeys(redo))
        wanted = self.annotated_labels() if only is None else only
        return [
            name
            for name in images
            if name not in self._discarded
            and (name not in self._annotations or bool(self.still_to_check(name, wanted)))
        ]

    def annotated_labels(self) -> list[str]:
        """The Labels annotate draws and checks for: the Label set, but a Label split's old Label (ADR 0046)."""
        return [label for label in self.labels if self._split is None or label != self._split.old]

    def still_to_check(self, name: str, wanted: list[str]) -> list[str]:
        """Of `wanted`, the Labels annotated image `name` is still to be checked for by annotate.

        During a Label split, an image's new Labels wait for its Boxes of the old Label to be
        sorted, so they are not annotate's to check while any is left (ADR 0046).
        """
        excused = set(self._split.new) if self._split is not None and self.to_split(name) else set()
        return [label for label in wanted if label not in self._checked[name] and label not in excused]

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
        """Annotated, but not yet checked for every Label in the Label set.

        During a Label split, only for the Labels annotate checks: an image whose new Labels
        wait for its Boxes of the old Label to be sorted is to split, not Incomplete (ADR 0046).
        """
        if name not in self._annotations:
            return False
        if self._split is None:
            return len(self.checked_labels(name) or []) < len(self.labels)
        return bool(self.still_to_check(name, self.annotated_labels()))

    # --- the Label split (ADR 0046) -------------------------------------------------------------

    @property
    def label_split(self) -> LabelSplit | None:
        """The Label split in progress, or None."""
        return self._split

    def to_split(self, name: str) -> bool:
        """Whether annotated image `name` still has Boxes of the old Label of a Label split in progress."""
        if self._split is None:
            return False
        return any(box.label == self._split.old for box in self._annotations.get(name, ()))

    def split_queue(self) -> list[tuple[str, Box]]:
        """Every Box of the old Label still to sort, in annotate's image order, an image's Boxes together.

        Images no longer in the folder are in it too: their Boxes keep the split from finishing,
        so they can be deleted.
        """
        if self._split is None:
            return []
        old = self._split.old
        return [(name, box) for name in sorted(self._annotations) for box in self._annotations[name]
                if box.label == old]

    def start_label_split(self, old: str, new: list[str]) -> LabelSplit:
        """Start sorting the Boxes of `old` into the `new` Labels, which join the Label set right after it."""
        check_label_split(self.labels, old, new, self._split)
        if not any(box.label == old for boxes in self._annotations.values() for box in boxes):
            raise JdasError(f"no Box has the Label {old!r}, so there is nothing to split")
        at = self.labels.index(old) + 1
        self.labels = [*self.labels[:at], *new, *self.labels[at:]]
        self._split = LabelSplit(old, tuple(new))
        self._write()
        return self._split

    def sort_box(self, name: str, box: Box, label: str | None, at: int | None = None) -> Box | None:
        """Give `box`, of `name`, the new Label `label`, or delete it with None; the Box it became, or None.

        `box` is the old Label's Box to sort, or, to undo, a Box this split gave a new Label,
        which `label` then turns back into the old Label. `at` puts a deleted Box back at that
        place in the image's Boxes, to undo a deletion: `box` is then that Box. Saved at once;
        the split finishes when the last Box of the old Label is sorted (`split_end`).
        """
        split = self._split
        if split is None:
            raise JdasError("no Label split is in progress")
        boxes = self._annotations.get(name)
        if boxes is None:
            raise JdasError(f"{name} has no Annotation")
        if at is not None:
            if box.label != split.old:
                raise ValueError(f"only a Box of {split.old!r} can be put back")
            boxes.insert(min(at, len(boxes)), box)
            self._write()
            return box
        if box not in boxes:
            raise JdasError(f"{name} has no such Box any more")
        if label is not None and label not in split.labels:
            raise ValueError(f"{label!r} is not one of the Label split's Labels")
        index = boxes.index(box)
        if label is None:
            del boxes[index]
            result = None
        else:
            result = Box(label, box.cx, box.cy, box.w, box.h)
            boxes[index] = result
        self._write()
        return result

    def cancel_label_split(self) -> LabelSplit:
        """Turn every Box of the new Labels back into the old Label and drop the new Labels (ADR 0046).

        Boxes deleted during the split stay deleted.
        """
        split = self._split
        if split is None:
            raise JdasError("no Label split is in progress")
        new = set(split.new)
        for name, boxes in self._annotations.items():
            self._annotations[name] = [Box(split.old, b.cx, b.cy, b.w, b.h) if b.label in new else b for b in boxes]
            self._checked[name] = [label for label in self._checked[name] if label not in new]
        self.labels = [label for label in self.labels if label not in new]
        self._split = None
        self._write()
        return split

    def _settle_split(self) -> None:
        """Keep the Checked Labels of a Label split's new Labels true, and finish the split when it is done.

        An image checked for the old Label with none of its Boxes left is checked for the new ones;
        one that still has such a Box is not, whatever saved it. Once no Box of the old Label is
        left, the old Label leaves the Label set and every image's Checked Labels.
        """
        split = self._split
        if split is None:
            return
        new = set(split.new)
        left = False
        for name, boxes in self._annotations.items():
            checked = self._checked[name]
            if any(box.label == split.old for box in boxes):
                left = True
                self._checked[name] = [label for label in checked if label not in new]
            elif split.old in checked:
                self._checked[name] = [*checked, *(label for label in split.new if label not in checked)]
        if left:
            return
        self.labels = [label for label in self.labels if label != split.old]
        for name, checked in self._checked.items():
            self._checked[name] = [label for label in checked if label != split.old]
        self._split = None
        self.split_end.finished = True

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
        """Annotated images not decided for the Test reserve yet, such as those of an imported dataset."""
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
        self._settle_split()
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
            "label_split": None if self._split is None else {"old": self._split.old, "new": list(self._split.new)},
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


def check_label_split(labels: list[str], old: str, new: list[str], running: LabelSplit | None = None) -> None:
    """Refuse a Label split the Pool cannot start: one is running, or the Labels are wrong (ADR 0046)."""
    if running is not None:
        raise JdasError(f"a Label split of {running.old!r} into {', '.join(running.new)} is in progress already; "
                        "finish or cancel it first")
    if old not in labels:
        raise JdasError(f"{old!r} is not in the Label set ({', '.join(labels)})")
    if not MIN_SPLIT_INTO <= len(new) <= MAX_SPLIT_INTO:
        raise JdasError(f"a Label is split into {MIN_SPLIT_INTO} to {MAX_SPLIT_INTO} new Labels, not {len(new)}")
    if any(not label.strip() or "," in label for label in new):
        raise JdasError("the new Labels must be names, without commas")
    duplicates = sorted({label for label in new if new.count(label) > 1})
    if duplicates:
        raise JdasError(f"the same new Label is given twice: {', '.join(duplicates)}")
    if old in new:
        raise JdasError(f"{old!r} is the Label being split, so it cannot be one of the new Labels too; "
                        "give the new ones names of their own")
    if taken := [label for label in new if label in labels]:
        raise JdasError(f"already in the Label set: {', '.join(taken)}; the new Labels must be new names")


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
) -> tuple[list[str], dict[str, list[Box]], set[str], dict[str, list[str]], TestReserve, LabelSplit | None]:
    """Read and validate the Metadata file; never modifies it."""

    def damaged(reason: str) -> JdasError:
        return JdasError(f"{path} is damaged ({reason}); fix or move it, jdas will not overwrite it")

    try:
        data = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise damaged(f"unreadable: {e}") from e
    if not isinstance(data, dict):
        raise damaged("not a JSON object")
    if data.get("version") != FORMAT_VERSION:
        raise damaged(f"unsupported version {data.get('version')!r}, expected {FORMAT_VERSION}")
    missing = {"labels", "annotations", "discarded", "test_reserve"} - data.keys()
    if missing:
        raise damaged(f"missing keys: {', '.join(sorted(missing))}")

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
    reserve = _parse_reserve(data["test_reserve"], damaged)
    return list(labels), annotations, set(discarded), checked, reserve, _parse_split(data.get("label_split"),
                                                                                   labels, damaged)


def _parse_split(raw: object, labels: list[str], damaged) -> LabelSplit | None:
    """The Label split in progress; a Metadata file from before ADR 0046 has none."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or not {"old", "new"} <= raw.keys():
        raise damaged("'label_split' must be null or an object with 'old' and 'new'")
    old, new = raw["old"], raw["new"]
    if not isinstance(old, str) or not isinstance(new, list) or not all(isinstance(x, str) for x in new):
        raise damaged("'label_split' must name its old Label and list its new ones")
    if old not in labels or not all(x in labels for x in new) or old in new or len(set(new)) != len(new):
        raise damaged("the Label split's old and new Labels must be different Labels of the Label set")
    return LabelSplit(old, tuple(new))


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


def _ratio(value: object) -> BackgroundRatio | None:
    """`value` as a Background ratio; None when it is not one."""
    if value == PROPORTIONAL:
        return PROPORTIONAL
    return float(value) if _is_share(value) else None


def _highest(fits) -> float:
    """The highest share in hundredths, below 1, for which `fits(share)` holds; 0 when none above it does."""
    return next((h / 100 for h in range(99, 0, -1) if fits(h / 100)), 0.0)


def _backgrounds_for(background_ratio: float, positives: int) -> int:
    """The Background images a Test reserve with `positives` images with Boxes holds at `background_ratio`."""
    return round(background_ratio / (1 - background_ratio) * positives)


def _parse_reserve(raw: object, damaged) -> TestReserve:
    keys = {"fraction", "background_ratio", "reserved", "not_reserved", "draw", "drawn", "earlier_draws"}
    if not isinstance(raw, dict) or not keys <= raw.keys():
        raise damaged(f"'test_reserve' must be an object with {', '.join(sorted(keys))}")
    if not _is_share(raw["fraction"]):
        raise damaged("the Test reserve 'fraction' must be at least 0 and below 1")
    background_ratio = _ratio(raw["background_ratio"])
    if background_ratio is None:
        raise damaged(f"the Test reserve 'background_ratio' must be at least 0 and below 1, or {PROPORTIONAL!r}")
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
    reserve.draw, reserve.drawn = _parse_draw(raw, "the Test reserve", damaged)
    earlier = raw["earlier_draws"]
    if not isinstance(earlier, list):
        raise damaged("'earlier_draws' in 'test_reserve' must be a list")
    reserve.earlier = [_parse_earlier_draw(entry, damaged) for entry in earlier]
    return reserve


def _parse_draw(raw: dict, what: str, damaged) -> tuple[int, str | None]:
    draw, drawn = raw["draw"], raw["drawn"]
    if isinstance(draw, bool) or not isinstance(draw, int) or draw < 1:
        raise damaged(f"the Reserve draw of {what} must be a whole number from 1")
    if drawn is not None and not isinstance(drawn, str):
        raise damaged(f"'drawn' of {what} must be a date or null")
    return draw, drawn


def _parse_earlier_draw(raw: object, damaged) -> EarlierDraw:
    keys = {"draw", "drawn", "fraction", "background_ratio", "reserved"}
    if not isinstance(raw, dict) or not keys <= raw.keys():
        raise damaged(f"each of 'earlier_draws' must be an object with {', '.join(sorted(keys))}")
    draw, drawn = _parse_draw(raw, "an earlier draw", damaged)
    background_ratio = _ratio(raw["background_ratio"])
    if not _is_share(raw["fraction"]) or background_ratio is None:
        raise damaged(f"Reserve draw {draw}'s 'fraction' and 'background_ratio' must be at least 0 and below 1, "
                      f"or 'background_ratio' {PROPORTIONAL!r}")
    reserved = raw["reserved"]
    if not isinstance(reserved, list) or not all(isinstance(x, str) for x in reserved):
        raise damaged(f"'reserved' of Reserve draw {draw} must be a list of filenames")
    return EarlierDraw(draw, drawn, float(raw["fraction"]), background_ratio, list(reserved))

"""The classes a Training run trains on: each a Label's Boxes, or those with some values (ADRs 0050, 0051).

A run trains on each Label plainly, as its own class, or by one of its Attributes: then each
Choice is a class of its own, named `label_choice` (hand by orientation: hand_left, hand_right).
A Class map names each class instead, with the Label and the values its Boxes have (ADR 0051).
The run records the mapping, so its scores, `jdas test` and inspect read the Pool's Boxes as
the classes it learned, with the values as they are now. Its Suggestions are Boxes of the Label,
unset (ADR 0050).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from jdas.box import Box
from jdas.errors import JdasError
from jdas.pool import Pool
from jdas.training_run import read_record, run_of_model


@dataclass(frozen=True)
class TrainedClass:
    """One class: a Label's Boxes that have all of `values`, Attribute to Choice; with none, all of them."""

    name: str
    label: str
    values: tuple[tuple[str, str], ...] = ()

    @classmethod
    def of_values(cls, name: str, label: str, values: Mapping[str, str]) -> TrainedClass:
        return cls(name, label, tuple(values.items()))

    @property
    def by_values(self) -> bool:
        """Whether it holds only some of its Label's Boxes."""
        return bool(self.values)

    def holds(self, box: Box) -> bool:
        return box.label == self.label and all(box.value(a) == choice for a, choice in self.values)

    def overlaps(self, other: TrainedClass) -> bool:
        """Whether one Box could be in both: same Label, and no Attribute they ask different Choices of."""
        mine = dict(self.values)
        return self.label == other.label and all(mine.get(a, choice) == choice for a, choice in other.values)

    def describe(self) -> str:
        return " ".join([self.label, *(f"{a}={choice}" for a, choice in self.values)])

    def record(self) -> dict:
        record: dict = {"name": self.name, "label": self.label}
        if self.values:
            record["values"] = dict(self.values)
        return record


def class_name(label: str, choice: str) -> str:
    return f"{label}_{choice}"


@dataclass(frozen=True)
class Classes:
    """A run's classes, in class-ID order."""

    classes: tuple[TrainedClass, ...]

    @classmethod
    def plain(cls, labels: list[str]) -> Classes:
        """Each Label its own class: what every run trained on before ADR 0050."""
        return cls(tuple(TrainedClass(label, label) for label in labels))

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.classes]

    @property
    def labels(self) -> list[str]:
        """The Labels the classes come from, in order: what an image must be checked for."""
        return list(dict.fromkeys(c.label for c in self.classes))

    @property
    def is_plain(self) -> bool:
        """Each class a whole Label under its own name: what a run records as no classes."""
        return all(not c.by_values and c.name == c.label for c in self.classes)

    def named(self, name: str) -> TrainedClass | None:
        return next((c for c in self.classes if c.name == name), None)

    def of(self, box: Box) -> str | None:
        """The class `box` is in; None when its Label is not trained on, or its value is unset."""
        return next((c.name for c in self.classes if c.holds(box)), None)

    def boxes(self, boxes: list[Box]) -> list[Box]:
        """The Boxes of the Labels trained on, each named by its class, as the run learned them."""
        named = []
        for box in boxes:
            if (name := self.of(box)) is not None:
                named.append(Box(name, box.cx, box.cy, box.w, box.h))
        return named

    def record(self) -> list[dict]:
        return [c.record() for c in self.classes]

    def missing(self, pool: Pool) -> list[str]:
        """What the Pool no longer has of these classes: a Label, an Attribute or a Choice since renamed or removed."""
        gone = []
        for c in self.classes:
            if c.label not in pool.labels:
                gone.append(f"the Label {c.label}")
            else:
                defined = {a.name: a.choices for a in pool.attributes(c.label)}
                for attribute, choice in c.values:
                    if attribute not in defined:
                        gone.append(f"{c.label}'s Attribute {attribute}")
                    elif choice not in defined[attribute]:
                        gone.append(f"the Choice {choice} of {c.label}'s {attribute}")
        return list(dict.fromkeys(gone))

    def check_resolves(self, pool: Pool, what: str) -> None:
        """Refuse a run whose classes the Pool no longer has (ADR 0050)."""
        if gone := self.missing(pool):
            raise JdasError(f"{what} trained on classes the Pool no longer has: {', '.join(gone)} was renamed or "
                            "removed since")

    def check_sorted(self, pool: Pool, images: list[str], what: str) -> None:
        """Refuse while a Box of a Label trained on is in no class: unset, or values no class holds (ADR 0051).

        Left out, such a Box would be an object the model learns as background.
        """
        asked: dict[str, list[str]] = {}  # per Label, the Attributes its classes ask for, in order
        for c in self.classes:
            asked.setdefault(c.label, [])
            asked[c.label] += [a for a, _ in c.values if a not in asked[c.label]]
        unset: dict[tuple[str, str], int] = {}
        unheld: dict[str, int] = {}
        for name in images:
            for box in pool.annotation(name) or []:
                if box.label not in asked or self.of(box) is not None:
                    continue
                missing = next((a for a in asked[box.label] if box.value(a) is None), None)
                if missing is not None:
                    unset[(box.label, missing)] = unset.get((box.label, missing), 0) + 1
                else:
                    held = " ".join([box.label, *(f"{a}={box.value(a)}" for a in asked[box.label])])
                    unheld[held] = unheld.get(held, 0) + 1
        for (label, attribute), count in unset.items():
            raise JdasError(f"{count} {label} {'Box has' if count == 1 else 'Boxes have'} no {attribute}, so "
                            f"no class: set it with 'jdas sort-boxes POOL --label {label} --attribute "
                            f"{attribute}' (deleting the ones that are not {label}s, or adding a Choice such as "
                            f"unknown) before you {what}")
        if unheld:
            listed = ", ".join(f"{count} {held}" for held, count in unheld.items())
            raise JdasError(f"Boxes in no class: {listed}; add a class for them to the Class map, or widen one, "
                            f"before you {what}")


def choose_classes(pool: Pool, labels: list[str], by: dict[str, str] | None) -> Classes:
    """The classes for `labels`, each Label in `by` by that Attribute; refused when names collide."""
    by = by or {}
    if unknown := [label for label in by if label not in labels]:
        raise JdasError(f"--classes names {', '.join(unknown)}, which this run does not train on "
                        f"({', '.join(labels)})")
    classes = []
    for label in labels:
        if label in by:
            attribute = pool.attribute(label, by[label])
            classes += [TrainedClass.of_values(class_name(label, choice), label, {attribute.name: choice})
                        for choice in attribute.choices]
        else:
            classes.append(TrainedClass(label, label))
    return _checked(pool, Classes(tuple(classes)))


def _checked(pool: Pool, chosen: Classes) -> Classes:
    """`chosen`, refused when two classes share a name, or a class has the name of another Label."""
    names = chosen.names
    if clash := [c.name for c in chosen.classes if c.name != c.label and c.name in pool.labels]:
        raise JdasError(f"the class {clash[0]} would have the name of a Label in the Label set; rename the Choice")
    if twice := sorted({name for name in names if names.count(name) > 1}):
        raise JdasError(f"two classes would be named {', '.join(twice)}; rename a Choice or a Label")
    return chosen


CLASS_KEYS = frozenset({"label", "values"})


def read_class_map(path: Path, pool: Pool) -> Classes:
    """The classes of the Class map at `path`, checked against `pool` (ADR 0051)."""
    try:
        text = path.expanduser().read_text()
    except OSError as e:
        raise JdasError(f"cannot read the Class map {path}: {e.strerror or e}") from None
    try:
        raw = json.loads(text, object_pairs_hook=_refuse_twice)
    except ValueError as e:
        raise JdasError(f"the Class map {path} is not valid JSON: {e}") from None
    return class_map(raw, pool)


def _refuse_twice(pairs: list[tuple[str, object]]) -> dict:
    keys = [key for key, _ in pairs]
    if twice := sorted({key for key in keys if keys.count(key) > 1}):
        raise ValueError(f"{', '.join(twice)} is named twice")
    return dict(pairs)


def class_map(raw: object, pool: Pool) -> Classes:
    """The classes a Class map names, in its order, checked against `pool` (ADR 0051)."""
    if not isinstance(raw, dict) or not raw:
        raise JdasError('a Class map is a JSON object of classes, such as {"hand_left": {"label": "hand", '
                        '"values": {"orientation": "left"}}}')
    classes = []
    for name, spec in raw.items():
        if not name.strip() or "," in name:
            raise JdasError(f"the class name {name!r} must not be blank or have a comma")
        if not isinstance(spec, dict) or not isinstance(spec.get("label"), str):
            raise JdasError(f"the class {name} needs a Label: {{\"label\": \"...\"}}")
        if unknown := sorted(set(spec) - CLASS_KEYS):
            raise JdasError(f"the class {name} has {', '.join(unknown)}; a class has only label and values")
        label, values = spec["label"], spec.get("values") or {}
        if not isinstance(values, dict) or not all(isinstance(v, str) for v in values.values()):
            raise JdasError(f"the values of the class {name} must map each Attribute to a Choice")
        if label not in pool.labels:
            raise JdasError(f"the class {name} names {label!r}, not in the Label set ({', '.join(pool.labels)})")
        for attribute, choice in values.items():
            choices = pool.attribute(label, attribute).choices
            if choice not in choices:
                raise JdasError(f"the class {name}: {label}'s {attribute} has no Choice {choice!r} "
                                f"(it has: {', '.join(choices)})")
        classes.append(TrainedClass.of_values(name, label, values))
    for i, one in enumerate(classes):
        if other := next((c for c in classes[i + 1:] if one.overlaps(c)), None):
            raise JdasError(f"the classes {one.name} and {other.name} could both hold one {one.label} Box; give "
                            "them different Choices of some Attribute")
    return _checked(pool, Classes(tuple(classes)))


def parse_by(values: list[str]) -> dict[str, str]:
    """`--classes hand:orientation,...` as {Label: Attribute}."""
    by: dict[str, str] = {}
    for value in values:
        label, colon, attribute = value.partition(":")
        if not colon or not label.strip() or not attribute.strip():
            raise JdasError(f"--classes takes LABEL:ATTRIBUTE, such as hand:orientation; got {value!r}")
        if label.strip() in by:
            raise JdasError(f"--classes names {label.strip()} twice: a Label is trained by one Attribute at most")
        by[label.strip()] = attribute.strip()
    return by


def classes_of(record: dict) -> Classes | None:
    """A run's classes from its record (or its Training set's structure record); None when it names none.

    A run from before ADR 0050 records only its Labels: each is its own class.
    """
    raw = record.get("classes")
    if isinstance(raw, list) and raw and all(isinstance(c, dict) for c in raw):
        try:
            return Classes(tuple(_recorded_class(c) for c in raw))
        except (KeyError, AttributeError):
            return None
    labels = record.get("labels")
    if isinstance(labels, list) and labels and all(isinstance(label, str) for label in labels):
        return Classes.plain(labels)
    return None


def _recorded_class(c: dict) -> TrainedClass:
    values = c.get("values") or {}
    if c.get("attribute") is not None:  # recorded as ADR 0050 did: one Attribute
        values = {c["attribute"]: c["choice"]}
    return TrainedClass.of_values(str(c["name"]), str(c["label"]), {str(a): str(v) for a, v in values.items()})


def classes_of_model(model: Path, names: list[str]) -> Classes:
    """A model file's classes: as the run it belongs to recorded them, or else each of `names` its own class.

    `names` are the class names the model file itself carries, by class ID; a record that
    names other classes, or none, is not the model's, so it is not believed.
    """
    recorded = classes_of(read_record(run_of_model(model)) or {})
    return recorded if recorded is not None and recorded.names == list(names) else Classes.plain(list(names))

"""The classes a Training run trains on: Labels, or a Label by one of its Attributes (ADR 0050).

A run trains on each Label plainly, as its own class, or by one of its Attributes: then each
Choice is a class of its own, named `label_choice` (hand by orientation: hand_left, hand_right).
The run records the mapping, so its scores, `jdas test` and inspect read the Pool's Boxes as
the classes it learned, with the values as they are now. Its Suggestions are Boxes of the Label,
unset (ADR 0050).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from jdas.box import Box
from jdas.errors import JdasError
from jdas.pool import Pool
from jdas.training_run import read_record, run_of_model


@dataclass(frozen=True)
class TrainedClass:
    """One class: a Label, or one Choice of a Label's Attribute."""

    name: str
    label: str
    attribute: str | None = None
    choice: str | None = None

    def record(self) -> dict:
        record: dict = {"name": self.name, "label": self.label}
        if self.attribute is not None:
            record.update(attribute=self.attribute, choice=self.choice)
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
    def by(self) -> dict[str, str]:
        """The Labels trained by an Attribute, and that Attribute."""
        return {c.label: c.attribute for c in self.classes if c.attribute is not None}

    @property
    def is_plain(self) -> bool:
        return not self.by

    def named(self, name: str) -> TrainedClass | None:
        return next((c for c in self.classes if c.name == name), None)

    def of(self, box: Box) -> str | None:
        """The class `box` is in; None when its Label is not trained on, or its value is unset."""
        attribute = self.by.get(box.label)
        for c in self.classes:
            if c.label == box.label and (attribute is None or box.value(attribute) == c.choice):
                return c.name
        return None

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
            elif c.attribute is not None:
                defined = {a.name: a.choices for a in pool.attributes(c.label)}
                if c.attribute not in defined:
                    gone.append(f"{c.label}'s Attribute {c.attribute}")
                elif c.choice not in defined[c.attribute]:
                    gone.append(f"the Choice {c.choice} of {c.label}'s {c.attribute}")
        return list(dict.fromkeys(gone))

    def check_resolves(self, pool: Pool, what: str) -> None:
        """Refuse a run whose classes the Pool no longer has (ADR 0050)."""
        if gone := self.missing(pool):
            raise JdasError(f"{what} trained on classes the Pool no longer has: {', '.join(gone)} was renamed or "
                            "removed since")

    def check_sorted(self, pool: Pool, images: list[str], what: str) -> None:
        """Refuse while a Box of a Label trained by an Attribute has it unset: it has no class (ADR 0050)."""
        for label, attribute in self.by.items():
            unset = sum(1 for name in images for box in pool.annotation(name) or []
                        if box.label == label and box.value(attribute) is None)
            if unset:
                raise JdasError(f"{unset} {label} {'Box has' if unset == 1 else 'Boxes have'} no {attribute}, so "
                                f"no class: set it with 'jdas sort-boxes POOL --label {label} --attribute "
                                f"{attribute}' (deleting the ones that are not {label}s, or adding a Choice such as "
                                f"unknown) before you {what}")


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
            classes += [TrainedClass(class_name(label, choice), label, attribute.name, choice)
                        for choice in attribute.choices]
        else:
            classes.append(TrainedClass(label, label))
    chosen = Classes(tuple(classes))
    names = chosen.names
    if clash := [c.name for c in classes if c.attribute is not None and c.name in pool.labels]:
        raise JdasError(f"the class {clash[0]} would have the name of a Label in the Label set; rename the Choice")
    if twice := sorted({name for name in names if names.count(name) > 1}):
        raise JdasError(f"two classes would be named {', '.join(twice)}; rename a Choice or a Label")
    return chosen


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
            return Classes(tuple(TrainedClass(str(c["name"]), str(c["label"]),
                                              None if c.get("attribute") is None else str(c["attribute"]),
                                              None if c.get("choice") is None else str(c["choice"]))
                                 for c in raw))
        except KeyError:
            return None
    labels = record.get("labels")
    if isinstance(labels, list) and labels and all(isinstance(label, str) for label in labels):
        return Classes.plain(labels)
    return None


def classes_of_model(model: Path, names: list[str]) -> Classes:
    """A model file's classes: as the run it belongs to recorded them, or else each of `names` its own class.

    `names` are the class names the model file itself carries, by class ID; a record that
    names other classes, or none, is not the model's, so it is not believed.
    """
    recorded = classes_of(read_record(run_of_model(model)) or {})
    return recorded if recorded is not None and recorded.names == list(names) else Classes.plain(list(names))

"""Attributes: named properties of a Label's Boxes, each with 2 to 6 Choices (ADR 0050, see GLOSSARY.md)."""

from __future__ import annotations

from dataclasses import dataclass

from joda.errors import JodaError

MIN_CHOICES, MAX_CHOICES = 2, 6  # one key per Choice in Sort Boxes, 1 to 6


@dataclass(frozen=True)
class Attribute:
    """An Attribute of one Label: its name and its Choices, in the order they were given."""

    name: str
    choices: tuple[str, ...]

    def record(self) -> dict:
        return {"name": self.name, "choices": list(self.choices)}


def check_name(name: str, what: str) -> None:
    """Refuse a name an Attribute or a Choice cannot have: blank, or with a comma (they are listed with commas)."""
    if not name.strip() or name != name.strip():
        raise JodaError(f"{what} must not be blank or start or end with a space, got {name!r}")
    if "," in name:
        raise JodaError(f"{what} must not hold a comma, got {name!r}")


def check_choices(choices: list[str]) -> None:
    """Refuse Choices an Attribute cannot have: too few or many, blank, or the same one twice."""
    if not MIN_CHOICES <= len(choices) <= MAX_CHOICES:
        raise JodaError(f"an Attribute has {MIN_CHOICES} to {MAX_CHOICES} Choices, not {len(choices)}")
    for choice in choices:
        check_name(choice, "a Choice")
    if duplicates := sorted({choice for choice in choices if choices.count(choice) > 1}):
        raise JodaError(f"the same Choice is given twice: {', '.join(duplicates)}")


def check_new_attribute(defined: list[Attribute], name: str, choices: list[str]) -> None:
    """Refuse an Attribute a Label cannot get: a bad name, one it has already, or bad Choices."""
    check_name(name, "an Attribute's name")
    if any(attribute.name == name for attribute in defined):
        raise JodaError(f"the Label already has an Attribute {name!r}")
    check_choices(choices)

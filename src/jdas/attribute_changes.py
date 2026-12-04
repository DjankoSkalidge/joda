"""Changing a Label's Attributes: `jdas attribute` and the Dashboard's dialogs (ADR 0050)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from jdas.errors import JdasError
from jdas.pool import Pool
from jdas.project_log import append_event
from jdas.project_log import now as log_now

Action = Literal["add", "rename", "add-choice", "rename-choice", "remove-choice", "delete"]
ACTIONS: tuple[Action, ...] = ("add", "rename", "add-choice", "rename-choice", "remove-choice", "delete")
# The changes that take values off Boxes, and so are asked about first.
ASKS: tuple[Action, ...] = ("remove-choice", "delete")


@dataclass(frozen=True)
class AttributeChange:
    """One change to `label`'s Attribute `attribute`.

    add: with `choices`. rename: to `to`. add-choice: `choice`. rename-choice: `choice` to `to`.
    remove-choice: `choice`. delete: nothing more.
    """

    action: Action
    label: str
    attribute: str
    choices: list[str] = field(default_factory=list)
    choice: str | None = None
    to: str | None = None

    def check_complete(self) -> None:
        """Refuse a change missing what its action needs, or given what it does not take."""
        needs = {"add": {"choices"}, "rename": {"to"}, "add-choice": {"choice"}, "rename-choice": {"choice", "to"},
                 "remove-choice": {"choice"}, "delete": set()}[self.action]
        given = {key for key, value in (("choices", self.choices), ("choice", self.choice), ("to", self.to))
                 if value}
        if missing := sorted(needs - given):
            raise JdasError(f"attribute {self.action} needs {' and '.join('--' + m for m in missing)}")
        if extra := sorted(given - needs):
            raise JdasError(f"attribute {self.action} takes no {' or '.join('--' + e for e in extra)}")

    def affected(self, pool: Pool) -> int:
        """The Boxes whose values the change would take away: those with the Choice, or with any value."""
        attribute = pool.attribute(self.label, self.attribute)
        if self.action == "remove-choice":
            if self.choice not in attribute.choices:
                raise JdasError(f"{self.label}'s {self.attribute} has no Choice {self.choice!r} "
                                f"({', '.join(attribute.choices)})")
            wanted = lambda box: box.value(self.attribute) == self.choice  # noqa: E731
        else:
            wanted = lambda box: box.value(self.attribute) is not None  # noqa: E731
        return sum(1 for name in pool.images() + pool.missing_images() for box in pool.annotation(name) or []
                   if box.label == self.label and wanted(box))

    def apply(self, pool: Pool) -> int:
        """Make the change, saved at once; the Boxes whose values it changed."""
        self.check_complete()
        if self.action == "add":
            pool.add_attribute(self.label, self.attribute, list(self.choices))
            return 0
        if self.action == "rename":
            assert self.to is not None
            return pool.rename_attribute(self.label, self.attribute, self.to)
        if self.action == "add-choice":
            assert self.choice is not None
            pool.add_choice(self.label, self.attribute, self.choice)
            return 0
        if self.action == "rename-choice":
            assert self.choice is not None and self.to is not None
            return pool.rename_choice(self.label, self.attribute, self.choice, self.to)
        if self.action == "remove-choice":
            assert self.choice is not None
            return pool.remove_choice(self.label, self.attribute, self.choice)
        return pool.delete_attribute(self.label, self.attribute)

    def question(self, boxes: int) -> str:
        """What to ask before a change that takes values away."""
        what = (f"Remove the Choice {self.choice} from {self.label}'s {self.attribute}"
                if self.action == "remove-choice" else f"Delete {self.label}'s Attribute {self.attribute}")
        then = (f"; {boxes} {self.label} {'Box loses' if boxes == 1 else 'Boxes lose'} "
                f"{'it' if self.action == 'remove-choice' else 'their value'}" if boxes else "")
        return f"{what}{then}. Go ahead? [y/N] "

    def args(self) -> list[str]:
        """`jdas attribute`'s arguments for this change, without the folder."""
        args = [self.action, f"--label={self.label}", f"--name={self.attribute}"]
        if self.choices:
            args.append(f"--choices={','.join(self.choices)}")
        if self.choice is not None:
            args.append(f"--choice={self.choice}")
        if self.to is not None:
            args.append(f"--to={self.to}")
        return args


def log_attribute(folder, started: str, command_line: str, change: AttributeChange, boxes: int,
                  dashboard: bool = False) -> None:
    """One line in the Project log for a change to an Attribute (ADR 0050); `boxes`: the Boxes it changed."""
    append_event(folder, {
        "event": "attribute", "action": change.action, "started": started, "ended": log_now(),
        "command": command_line, **({"dashboard": True} if dashboard else {}),
        "label": change.label, "attribute": change.attribute,
        **({"choices": list(change.choices)} if change.choices else {}),
        **({"choice": change.choice} if change.choice is not None else {}),
        **({"to": change.to} if change.to is not None else {}),
        "boxes": boxes,
    })

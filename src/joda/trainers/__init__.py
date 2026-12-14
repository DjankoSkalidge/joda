"""The training tools joda trains with, each a `joda.trainers.base.Trainer`."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from joda.trainers.base import Trainer
    from joda.training_run import Family


def trainer_for(family: Family) -> Trainer:
    """The Trainer that trains `family`, by the name it gives (ADR 0031)."""
    if family.trainer == "rfdetr":
        from joda.trainers.rfdetr import RFDETR

        return RFDETR()
    from joda.trainers.ultralytics import Ultralytics

    return Ultralytics()

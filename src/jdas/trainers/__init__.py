"""The training tools jdas trains with, each a `jdas.trainers.base.Trainer`."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jdas.trainers.base import Trainer
    from jdas.training_run import Family


def trainer_for(family: Family) -> Trainer:
    """The Trainer that trains `family`, by the name it gives (ADR 0031)."""
    if family.trainer == "rfdetr":
        from jdas.trainers.rfdetr import RFDETR

        return RFDETR()
    from jdas.trainers.ultralytics import Ultralytics

    return Ultralytics()

"""A Training run as its folder records it: the files in it, its settings, its Model family and its state.

What a run is, apart from training one (that is `train.py`): the Dashboard and `jdas test`
read and check runs with this, and never import the training itself (ADR 0013, 0021, 0024).
"""

from __future__ import annotations

import enum
import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from jdas.errors import JdasError
from jdas.lock import Holder, holder_of

RECORD_FILENAME = "jdas_train.json"
LOCK_FILENAME = "jdas_train.lock"  # locked while the run is running (ADR 0013)
TEST_LOCK_FILENAME = "jdas_test.lock"  # locked while `jdas test` tests the run (ADR 0023)
LOG_FILENAME = "jdas_train.log"  # the run's output, when it has no terminal
TRAINING_SET_NAME = "training_set"  # a run's own Training set, inside its folder
_NUMBERED = re.compile(r"^(\d+)-")

# Every family trains with these (see training101.md for why), plus its own (ADR 0021).
SETTINGS = {"epochs": 150, "patience": 30, "imgsz": 640, "batch": 0.85, "cache": "ram"}

IMGSZ_STEP = 32  # the largest stride of every YOLO and RT-DETR model; Ultralytics rounds other sizes
ADAM_OPTIMIZERS = ("AdamW", "Adam")  # biases warm up from 0 with these, as optimizer=auto does


@dataclass(frozen=True)
class Option:
    """A setting one run may change (ADR 0024, 0026). The CLI's --flags, the Dashboard's
    request and its Train dialog's fields are all made from this table, and `check_option`
    checks a value against it, so adding a setting is one more `Option`."""

    key: str  # Ultralytics' name; the flag is --key, with - for _
    label: str  # its name in the Train dialog
    kind: Literal["int", "float", "batch", "choice"]  # batch: a whole number, or a share between 0 and 1
    help: str  # what it does, for --help and the Train dialog
    metavar: str = "N"
    low: float | None = None  # the least value, allowed unless `above`
    above: bool = False
    high: float | None = None  # the largest value, allowed
    step: int | None = None  # the value must be a multiple of this
    choices: tuple[str, ...] = ()
    default: int | float | str | None = None  # Ultralytics' own, for when no family sets it; None: it picks one


OPTIONS = (
    Option("epochs", "Epochs", "int", "train at most N epochs", low=1),
    Option("patience", "Patience", "int", "stop early after N epochs in a row without improving on val", low=1),
    Option("imgsz", "Image size", "int",
           f"the size images are scaled to, a multiple of {IMGSZ_STEP}; larger finds smaller objects but needs more "
           "GPU memory and time. The run is tested and exported at this size too",
           metavar="PIXELS", low=IMGSZ_STEP, step=IMGSZ_STEP),
    Option("batch", "Batch", "batch", "images per batch, or below 1 the share of GPU memory to fill, e.g. 0.7",
           metavar="B"),
    Option("optimizer", "Optimizer", "choice",
           "auto picks SGD or AdamW and its own learning rate from the Pool's size, ignoring lr0; "
           "name one to choose lr0 yourself", metavar="NAME", choices=("auto", "SGD", "AdamW", "Adam"), default="auto"),
    Option("lr0", "Learning rate (lr0)", "float",
           "the learning rate at the start, after warmup; needs an optimizer other than auto. "
           "Typical: 0.01 for SGD, 0.001 or less for AdamW",
           metavar="LR", low=0, above=True, high=1),
    Option("lrf", "Final learning rate (lrf)", "float",
           "the learning rate at the last epoch, as a share of lr0", metavar="F", low=0, above=True, high=1,
           default=0.01),
    Option("warmup_epochs", "Warmup epochs", "float",
           "the epochs over which the learning rate climbs from near 0 to lr0 at the start, a fraction too; "
           "longer steadies a run that blows up early. 0 for none; above 0, at least 100 batches",
           metavar="E", low=0, high=50, default=3.0),
    Option("weight_decay", "Weight decay", "float",
           "how hard large weights are pulled back towards 0; more fights overfitting on a small Pool",
           metavar="W", low=0, high=0.1, default=0.0005),
)
_OPTION = {option.key: option for option in OPTIONS}


def check_option(key: str, value: object) -> int | float | str:
    """`value` as `key` trains with it, or ValueError saying why it cannot be (see OPTIONS)."""
    option = _OPTION.get(key)
    if option is None:
        raise ValueError(f"{key} is not a setting a run can change; one of: {', '.join(_OPTION)}")
    if option.kind == "choice":
        if value not in option.choices:
            raise ValueError(f"{key} must be one of {', '.join(option.choices)}, not {value!r}")
        return str(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key} must be a number, not {value!r}")
    if option.kind == "batch":
        if 0 < value < 1:
            return float(value)
        if value >= 1 and float(value).is_integer():
            return int(value)
        raise ValueError(f"batch must be a whole number of images, or a share of GPU memory between 0 and 1, not {value:g}")
    number: int | float
    if option.kind == "int":
        if not float(value).is_integer():
            raise ValueError(f"{key} must be a whole number, not {value:g}")
        number = int(value)
    else:
        number = float(value)
    if option.step and (number % option.step or (option.low is not None and number < option.low)):
        raise ValueError(f"{key} must be a multiple of {option.step}, at least {option.low:g}, not {number:g}")
    if option.low is not None and (number <= option.low if option.above else number < option.low):
        raise ValueError(f"{key} must be {'above' if option.above else 'at least'} {option.low:g}, not {number:g}")
    if option.high is not None and number > option.high:
        raise ValueError(f"{key} must be at most {option.high:g}, not {number:g}")
    return number


def option_default(key: str, settings: dict) -> int | float | str | None:
    """What `key` is when a run does not change it: the family's setting, else Ultralytics' own."""
    return settings.get(key, _OPTION[key].default)


def run_settings(family: Family, options: dict[str, object] | None = None) -> dict:
    """What a run of `family` trains with: the family's settings, with the given `options` over them.

    Raises ValueError for a value it cannot train with, and for lr0 with optimizer auto, which
    Ultralytics would ignore. Choosing auto drops a family's own lr0 for the same reason; choosing
    an Adam optimizer warms the biases up from 0, as auto does (ADR 0021).
    """
    chosen = {key: check_option(key, value) for key, value in (options or {}).items() if value is not None}
    settings = {**family.settings, **chosen}
    if settings.get("optimizer", "auto") == "auto":
        if "lr0" in chosen:
            raise ValueError("lr0 needs an optimizer other than auto, e.g. --optimizer AdamW: with optimizer auto, "
                             "Ultralytics picks its own learning rate and ignores lr0")
        settings.pop("lr0", None)
    elif chosen.get("optimizer") in ADAM_OPTIMIZERS:
        settings.setdefault("warmup_bias_lr", 0.0)
    return settings


def imgsz_of(record: dict | None) -> int:
    """The image size a run trained at, so it is tested and exported at that size too; 640 for old records."""
    settings = (record or {}).get("settings")
    try:
        return int(check_option("imgsz", settings["imgsz"]))  # type: ignore[index]
    except (TypeError, KeyError, ValueError):
        return int(SETTINGS["imgsz"])


@dataclass(frozen=True)
class Family:
    """A model family `jdas train` knows: its command name, default model and trainer."""

    name: str
    title: str
    default_model: str
    rtdetr: bool  # Ultralytics loads RT-DETR weights with its own class
    own_settings: tuple[tuple[str, object], ...] = ()  # on top of SETTINGS, and before them in a clash
    models: tuple[str, ...] = ()  # the pretrained models to offer, smallest first; any other name or .pt works too

    @property
    def settings(self) -> dict:
        """Everything this family trains with."""
        return {**SETTINGS, **dict(self.own_settings)}


FAMILIES = {
    # Newest version first, each smallest first: the versions Ultralytics has pretrained detection
    # weights for that are still worth training (v10, v9 and v5u are superseded by 26 and 11).
    "yolo": Family("yolo", "YOLO", "yolo26m", rtdetr=False, models=tuple(
        f"yolo{version}{size}" for version in ("26", "12", "11", "v8") for size in "nsmlx")),
    # A transformer: Ultralytics' optimizer=auto picks AdamW at about 20x the learning rate the
    # RT-DETR paper trains with, and training can blow up to NaN part-way through (ADR 0021).
    # Naming the optimizer loses what auto also sets: warmup_bias_lr=0, or the biases warm up at 0.1.
    "rt-detr": Family("rt-detr", "RT-DETR", "rtdetr-l", rtdetr=True,
                      own_settings=(("optimizer", "AdamW"), ("lr0", 0.0001), ("warmup_bias_lr", 0.0)),
                      models=("rtdetr-l", "rtdetr-x")),  # the two Ultralytics has pretrained weights for
}


def resolve_model(model: str) -> str:
    """An existing file becomes an absolute path; a bare name gets `.pt` added (see `pretrained_weights`)."""
    path = Path(model).expanduser()
    if path.is_file():
        return str(path.resolve())
    if path.parent != Path(".") or model.startswith("~"):
        raise JdasError(f"no model file at {model}")
    return model if model.endswith(".pt") else f"{model}.pt"


def next_run_name(runs: Path, model: str) -> str:
    """`NNN-<model>`, numbered on from the highest numbered run in `runs`, e.g. `008-yolo26m`."""
    numbers = [int(m[1]) for p in runs.iterdir() if (m := _NUMBERED.match(p.name))] if runs.is_dir() else []
    return f"{max(numbers, default=0) + 1:03d}-{Path(model).stem}"


def running_in(runs: Path, but: Path | None = None) -> Holder | None:
    """Who is training or testing a run in `runs` (other than `but`), or None.

    Both use the GPU, so only one of them at a time (ADR 0023).
    """
    if not runs.is_dir():
        return None
    for run in sorted(runs.iterdir()):
        if run == but or not run.is_dir():
            continue
        if holder := holder_of(run / LOCK_FILENAME) or holder_of(run / TEST_LOCK_FILENAME):
            return holder
    return None


class RunState(enum.Enum):
    """What a Training run's folder says about it (ADR 0013)."""

    RUNNING = "running"
    FINISHED = "finished"  # trained and tested
    STOPPED = "stopped"  # stopped during training; the weights so far are kept
    FAILED = "failed"  # ended with an error, before a model or before its test scores
    CRASHED = "crashed"  # killed, or the machine went down, while it ran


_NO_RECORD: dict = {}


def run_state(run_dir: Path, record: dict | None = _NO_RECORD) -> RunState:
    """The state of the Training run in `run_dir`, read from its lock and its record.

    Pass the record when it has been read already (None for none), so it is not read twice.
    """
    lock = run_dir / LOCK_FILENAME
    if holder_of(lock):
        return RunState.RUNNING
    if lock.exists():
        return RunState.CRASHED  # nobody holds it, and nobody cleaned it up
    if record is _NO_RECORD:
        record = read_record(run_dir)
    if record is None:
        return RunState.FAILED
    if record.get("interrupted") is True or record.get("stopped_during") == "test":
        return RunState.STOPPED
    metrics = record.get("metrics")
    tested = isinstance(metrics, dict) and isinstance(metrics.get("overall"), dict)
    return RunState.FINISHED if tested else RunState.FAILED


def best_confidence(model: Path) -> float | None:
    """The Confidence threshold where F1 was best, when `model` is a Training run's ONNX export (ADR 0022).

    A run keeps its export in weights/, so its record is two folders up; it must name this file.
    The newest test that has one wins: a later `jdas test` on a bigger Test reserve (ADR 0023).
    """
    model = model.resolve()
    record = read_record(model.parent.parent) or {}
    onnx = record.get("onnx")
    if not isinstance(onnx, str) or Path(onnx).resolve() != model:
        return None
    tests = record.get("tests")
    newest_first = [*reversed(tests if isinstance(tests, list) else []), record.get("metrics")]
    for test in newest_first:
        confidence = finite(test.get("confidence")) if isinstance(test, dict) else None
        if confidence is not None and 0 < confidence < 1:
            return confidence
    return None


def read_record(run_dir: Path) -> dict | None:
    """The run's `jdas_train.json`, or None when there is none or it cannot be read."""
    try:
        record = json.loads((run_dir / RECORD_FILENAME).read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def finite(value: object) -> float | None:
    """`value` as a float when it is a finite number, else None: a record's numbers are read with this."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def tests_of(record: dict) -> Iterator[dict]:
    """The tests `jdas test` added to a run's record, oldest first; anything malformed is left out."""
    tests = record.get("tests")
    for test in tests if isinstance(tests, list) else []:
        if isinstance(test, dict):
            yield test


def testing(run_dir: Path) -> Holder | None:
    """Who is testing the run now, if anyone."""
    return holder_of(run_dir / TEST_LOCK_FILENAME)

"""A Training run as its folder records it: the files in it, its settings, its Model family and its state.

What a run is, apart from training one (that is `train.py`): the Dashboard and `joda test`
read and check runs with this, and never import the training itself (ADR 0013, 0021, 0024).
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from joda.atomic import atomic_replace
from joda.errors import JodaError
from joda.lock import Holder, holder_of

RECORD_FILENAME = "joda_train.json"
MODELS_DIR = "models"  # in a run's folder: one folder per Quantized model, named by its precision (ADR 0048)
MODEL_FILENAME = "model.onnx"  # a Quantized model, in its folder
MODEL_RECORD_FILENAME = "joda_model.json"  # beside it: how it was made, its test and its thresholds
LOCK_FILENAME = "joda_train.lock"  # locked while the run is running (ADR 0013)
TEST_LOCK_FILENAME = "joda_test.lock"  # locked while `joda test` tests the run (ADR 0023)
PROGRESS_FILENAME = "joda_progress.json"  # how far the test lock's holder has got (ADR 0054)
LOG_FILENAME = "joda_train.log"  # the run's output, when it has no terminal
TRAINING_SET_NAME = "training_set"  # a run's own Training set, inside its folder
_NUMBERED = re.compile(r"^(\d+)-")

# Every family trains with these (see training101.md for why), plus its own (ADR 0021).
SETTINGS: dict[str, str | int | float | bool] = {
    "epochs": 150, "patience": 30, "imgsz": 640, "batch": 0.85, "cache": "ram",
}

IMGSZ_STEP = 32  # the largest stride of every YOLO and RT-DETR model; Ultralytics rounds other sizes
ADAM_OPTIMIZERS = ("AdamW", "Adam")  # biases warm up from 0 with these, as optimizer=auto does


@dataclass(frozen=True)
class Option:
    """A setting one run may change (ADR 0024, 0026). The CLI's --flags, the Dashboard's
    request and its Train dialog's fields are all made from this table, and `check_option`
    checks a value against it, so adding a setting is one more `Option`."""

    key: str  # Ultralytics' name; the flag is --key, with - for _
    label: str  # its name in the Train dialog
    kind: Literal["int", "float", "batch", "choice"]  # batch: a whole number, a share between 0 and 1, or auto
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
    Option("batch", "Batch", "batch",
           "images per batch; for Ultralytics also below 1 the share of GPU memory to fill, e.g. 0.7, and for "
           "RF-DETR also auto, the largest batch that fits in the GPU's memory",
           metavar="B"),
    Option("optimizer", "Optimizer", "choice",
           "auto picks SGD or AdamW and its own learning rate from the Pool's size, ignoring lr0; "
           "name one to choose lr0 yourself", metavar="NAME", choices=("auto", "SGD", "AdamW", "Adam"), default="auto"),
    Option("lr0", "Learning rate (lr0)", "float",
           "the learning rate at the start, after warmup; for Ultralytics it needs an optimizer other than auto. "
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
    if option.kind == "batch":
        if value == "auto":
            return "auto"
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"batch must be a whole number of images, a share of GPU memory or auto, not {value!r}")
        if 0 < value < 1:
            return float(value)
        if value >= 1 and float(value).is_integer():
            return int(value)
        raise ValueError(
            f"batch must be a whole number of images, or a share of GPU memory between 0 and 1, not {value:g}"
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key} must be a number, not {value!r}")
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


def family_options(family: Family) -> tuple[Option, ...]:
    """The settings a run of `family` may change, in the table's order."""
    return tuple(option for option in OPTIONS if option.key in family.options) if family.options else OPTIONS


def run_settings(family: Family, options: Mapping[str, object] | None = None, model: str | None = None) -> dict:
    """What a run of `family` from `model` trains with: the family's settings, with the given `options` over them.

    Raises ValueError for a setting the family does not take, a value it cannot train with, and
    for lr0 with optimizer auto, which Ultralytics would ignore. Choosing auto drops a family's own
    lr0 for the same reason; choosing an Adam optimizer warms the biases up from 0, as auto does
    (ADR 0021). A family whose models each have their own size trains at the model's (ADR 0031).
    """
    chosen = {key: check_option(key, value) for key, value in (options or {}).items() if value is not None}
    taken = {option.key for option in family_options(family)}
    if refused := [key for key in chosen if key not in taken]:
        raise ValueError(f"{family.title} does not take {', '.join(refused)}; it takes {', '.join(sorted(taken))}")
    batch = chosen.get("batch")
    if batch == "auto" and family.batch_share:
        raise ValueError("batch auto is RF-DETR's; for this family, give a number of images or a share of GPU memory")
    if isinstance(batch, float) and not family.batch_share:
        raise ValueError(f"{family.title} takes batch as a number of images or auto, not a share of GPU memory")
    settings = {**family.settings, **chosen}
    if "imgsz" not in settings and family.sizes:
        settings["imgsz"] = family.size_of(base_model(model or family.default_model, family))
    if family.trainer != "ultralytics":
        return settings
    if settings.get("optimizer", "auto") == "auto":
        if "lr0" in chosen:
            raise ValueError("lr0 needs an optimizer other than auto, e.g. --optimizer AdamW: with optimizer auto, "
                             "Ultralytics picks its own learning rate and ignores lr0")
        settings.pop("lr0", None)
    elif chosen.get("optimizer") in ADAM_OPTIMIZERS:
        settings.setdefault("warmup_bias_lr", 0.0)
    return settings


def imgsz_of(record: dict | None) -> int:
    """The image size a run trained at, so it is tested and exported at that size too.

    640 when the record does not say.
    """
    settings = (record or {}).get("settings")
    try:
        return int(check_option("imgsz", settings["imgsz"]))  # type: ignore[index]
    except (TypeError, KeyError, ValueError):
        return int(SETTINGS["imgsz"])


@dataclass(frozen=True)
class Family:
    """A model family `joda train` knows: its command name, default model, settings and Trainer.

    How its Trainer trains it is that Trainer's business (`joda.trainers`); everything else in
    joda knows a run's family only from this (ADR 0031).
    """

    name: str
    title: str
    default_model: str
    own_settings: tuple[tuple[str, object], ...] = ()  # on top of SETTINGS, and before them in a clash
    models: tuple[str, ...] = ()  # the pretrained models to offer, smallest first; any other name or .pt works too
    trainer: str = "ultralytics"  # which Trainer trains it (joda.trainers.trainer_for)
    shared_settings: bool = True  # trains with SETTINGS under its own; False: its own settings only
    options: tuple[str, ...] = ()  # the OPTIONS a run may change; empty: all of them
    batch_share: bool = True  # batch may be a share of GPU memory; False: a number or auto instead
    suffix: str = ".pt"  # of its weights files: a bare model name gets it added
    best_files: tuple[str, ...] = ("best.pt",)  # a run's best weights in weights/, the first one there wins
    sizes: tuple[tuple[str, int], ...] = ()  # each model's own imgsz, when they differ (otherwise SETTINGS')

    @property
    def settings(self) -> dict:
        """Everything this family trains with, before the size of its model (`run_settings`)."""
        return {**(SETTINGS if self.shared_settings else {}), **dict(self.own_settings)}

    def size_of(self, model: str | None) -> int:
        """The imgsz `model` (a name of this family's) trains at by default; the default model's for others."""
        sizes = dict(self.sizes)
        return sizes.get(model or "", sizes.get(self.default_model, int(SETTINGS["imgsz"])))


FAMILIES = {
    # Newest version first, each smallest first: the versions Ultralytics has pretrained detection
    # weights for that are still worth training (v10, v9 and v5u are superseded by 26 and 11).
    "yolo": Family("yolo", "YOLO", "yolo26m", models=tuple(
        f"yolo{version}{size}" for version in ("26", "12", "11", "v8") for size in "nsmlx")),
    # A transformer: Ultralytics' optimizer=auto picks AdamW at about 20x the learning rate the
    # RT-DETR paper trains with, and training can blow up to NaN part-way through (ADR 0021).
    # Naming the optimizer loses what auto also sets: warmup_bias_lr=0, or the biases warm up at 0.1.
    "rt-detr": Family("rt-detr", "RT-DETR", "rtdetr-l",
                      own_settings=(("optimizer", "AdamW"), ("lr0", 0.0001), ("warmup_bias_lr", 0.0)),
                      models=("rtdetr-l", "rtdetr-x")),  # the two Ultralytics has pretrained weights for
    # Roboflow's rfdetr, its own Trainer (ADR 0031): the sizes with an Apache 2.0 licence, by the names
    # of rfdetr's pretrained weights. Large is the 2026 one; rfdetr's plain rf-detr-large is older.
    "rf-detr": Family(
        "rf-detr", "RF-DETR", "rf-detr-medium",
        own_settings=(("epochs", 100), ("patience", 20), ("batch", "auto"), ("lr0", 0.0001),
                      ("weight_decay", 0.0001), ("warmup_epochs", 0.0)),
        models=("rf-detr-nano", "rf-detr-small", "rf-detr-medium", "rf-detr-large-2026"),
        trainer="rfdetr", shared_settings=False,
        options=("epochs", "patience", "imgsz", "batch", "lr0", "weight_decay", "warmup_epochs"),
        batch_share=False, suffix=".pth",
        # rfdetr writes checkpoint_best_total.pth only as training ends; EMA's best is kept after every epoch.
        best_files=("checkpoint_best_total.pth", "checkpoint_best_ema.pth"),
        sizes=(("rf-detr-nano", 384), ("rf-detr-small", 512), ("rf-detr-medium", 576), ("rf-detr-large-2026", 704)),
    ),
}


def resolve_model(model: str, family: Family | None = None) -> str:
    """An existing file becomes an absolute path; a bare name gets the family's suffix, `.pt` or `.pth`, added.

    For a family whose weights hold no architecture (RF-DETR), a file must lead back to one of its
    pretrained models (`base_model`), so it can be built before its weights are loaded.
    """
    suffix = family.suffix if family else ".pt"
    path = Path(model).expanduser()
    if path.is_file():
        resolved = str(path.resolve())
        if family and family.sizes and base_model(resolved, family) is None:
            raise JodaError(
                f"{model} is not from a {family.title} Training run joda knows, so its size cannot be told: "
                f"continue from the weights of a run whose joda_train.json is two folders up, or start from "
                f"one of {', '.join(family.models)}")
        return resolved
    if path.parent != Path(".") or model.startswith("~"):
        raise JodaError(f"no model file at {model}")
    return model if model.endswith(suffix) else f"{model}{suffix}"


def base_model(model: str, family: Family) -> str | None:
    """The pretrained model of `family` that `model` (a name, or a run's weights) was trained from.

    A run's weights lie in its weights/, so its record is two folders up; a run trained from
    another run's weights leads back to that one (ADR 0031, provisional). None when it cannot be told.
    """
    for _ in range(64):  # a chain of runs; a cycle cannot be, but a broken record must not hang
        name = Path(model).name.removesuffix(family.suffix)
        if name in family.models:
            return name
        path = Path(model)
        if not path.is_absolute():
            return None
        record = read_record(path.parent.parent)
        if not record or record.get("family") != family.name or not isinstance(record.get("model"), str):
            return None
        model = record["model"]
    return None


def best_weights(run_dir: Path, family: Family | str | None) -> Path:
    """A run's best weights: in weights/, the first of the family's `best_files` there (ADR 0031).

    For an unknown family, Ultralytics' best.pt. The first name when none is there yet.
    """
    if isinstance(family, str) or family is None:
        family = FAMILIES.get(family or "")
    names = family.best_files if family else ("best.pt",)
    weights = run_dir / "weights"
    return next((weights / name for name in names if (weights / name).is_file()), weights / names[0])


def next_run_name(runs: Path, model: str) -> str:
    """`NNN-<model>`, numbered on from the highest numbered run in `runs`, e.g. `008-yolo26m`.

    A run that waits has its folder already, so its name counts (ADR 0055).
    """
    names = [p.name for p in runs.iterdir()] if runs.is_dir() else []
    numbers = [int(m[1]) for name in names if (m := _NUMBERED.match(name))]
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

    WAITING = "waiting"  # created, not started yet; refused when its record says why (ADR 0055)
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
    return RunState.WAITING if is_waiting(record) else ended_state(record)


def is_waiting(record: dict | None) -> bool:
    """Whether a run's record says it was asked for and has not started (ADR 0055).

    A run from before requests were recorded has none, so it is never taken for a waiting one.
    """
    return record is not None and isinstance(record.get("request"), dict) and record.get("date") is None


def waiting_runs(runs: Path) -> list[tuple[Path, dict]]:
    """The runs in `runs` that wait to be started, with their records, in the order they were created."""
    waiting = []
    for run_dir in sorted(runs.iterdir()) if runs.is_dir() else []:
        if run_dir.name.startswith(".") or not run_dir.is_dir():
            continue
        record = read_record(run_dir)
        if record is not None and is_waiting(record) and run_state(run_dir, record) is RunState.WAITING:
            waiting.append((run_dir, record))
    return sorted(waiting, key=lambda run: str(run[1].get("queued")))


def ended_state(record: dict | None) -> RunState:
    """How a run that is no longer running ended, from its record alone (None for none)."""
    if record is None:
        return RunState.FAILED
    if record.get("interrupted") is True or record.get("stopped_during") == "test":
        return RunState.STOPPED
    metrics = record.get("metrics")
    tested = isinstance(metrics, dict) and isinstance(metrics.get("overall"), dict)
    return RunState.FINISHED if tested else RunState.FAILED


def best_confidence(model: Path) -> float | None:
    """The Confidence threshold where F1 was best, for a run's ONNX export or a Quantized model (ADR 0022, 0048).

    The newest test that has one wins: a later `joda test` on a bigger Test reserve (ADR 0023).
    """
    for test in _tests_newest_first(model):
        confidence = finite(test.get("confidence"))
        if confidence is not None and 0 < confidence < 1:
            return confidence
    return None


def label_thresholds(model: Path) -> dict[str, float]:
    """Each Label's own Confidence threshold (ADR 0033), for a run's ONNX export or a Quantized model.

    For each Label the newest test that chose one wins; a Label no test chose one for is left out.
    """
    thresholds: dict[str, float] = {}
    for test in _tests_newest_first(model):
        rows = test.get("labels")
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict) or not isinstance(label := row.get("label"), str) or label in thresholds:
                continue
            own = row.get("own")
            confidence = finite(own.get("confidence")) if isinstance(own, dict) else None
            if confidence is not None and 0 < confidence < 1:
                thresholds[label] = confidence
    return thresholds


def _tests_newest_first(model: Path) -> list[dict]:
    """The tests of `model`, newest first: a run's ONNX export's, or a Quantized model's one test (ADR 0048).

    A run keeps its export in weights/, so its record is two folders up; it must name this file.
    None when `model` is neither.
    """
    model = model.resolve()
    if is_quantized_model(model):
        test = (read_model_record(model.parent) or {}).get("test")
        return [test] if isinstance(test, dict) else []
    record = read_record(model.parent.parent) or {}
    onnx = record.get("onnx")
    if not isinstance(onnx, str) or Path(onnx).resolve() != model:
        return []
    metrics = record.get("metrics")
    return [*reversed(list(tests_of(record))), *([metrics] if isinstance(metrics, dict) else [])]


def is_quantized_model(model: Path) -> bool:
    """Whether `model` is where a run keeps a Quantized model: `models/<precision>/model.onnx`."""
    return model.name == MODEL_FILENAME and model.parent.parent.name == MODELS_DIR


def run_of_model(model: Path) -> Path:
    """The run folder a model file belongs to: two folders up from its export, three from a Quantized model."""
    model = model.resolve()
    return model.parent.parent.parent if is_quantized_model(model) else model.parent.parent


def read_model_record(folder: Path) -> dict | None:
    """A Quantized model's `joda_model.json`, or None when there is none or it cannot be read."""
    try:
        record = json.loads((folder / MODEL_RECORD_FILENAME).read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def read_record(run_dir: Path) -> dict | None:
    """The run's `joda_train.json`, or None when there is none or it cannot be read."""
    try:
        record = json.loads((run_dir / RECORD_FILENAME).read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def reserve_draw_of(record: dict | None) -> int:
    """The Reserve draw a run trained under (ADR 0035); 1 when its record does not say (not trained from the Pool)."""
    draw = (record or {}).get("reserve_draw")
    return draw if isinstance(draw, int) and not isinstance(draw, bool) and draw >= 1 else 1


def finite(value: object) -> float | None:
    """`value` as a float when it is a finite number, else None: a record's numbers are read with this."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def tests_of(record: dict) -> Iterator[dict]:
    """The tests `joda test` added to a run's record, oldest first; anything malformed is left out."""
    tests = record.get("tests")
    for test in tests if isinstance(tests, list) else []:
        if isinstance(test, dict):
            yield test


def family_of(record: dict | None) -> str | None:
    """The Model family a run's record names, such as yolo; None when it names none."""
    family = (record or {}).get("family")
    return family if isinstance(family, str) else None


def testing(run_dir: Path) -> Holder | None:
    """Who is testing the run now, if anyone."""
    return holder_of(run_dir / TEST_LOCK_FILENAME)


def write_record(run_dir: Path, record: dict) -> None:
    """Replace the run's record in one step: the Dashboard may read it at any moment."""
    with atomic_replace(run_dir / RECORD_FILENAME) as tmp:
        tmp.write_text(json.dumps(record, indent=2) + "\n")


def sha256_of(path: Path) -> str:
    """Which file this is, by content: a run records it for its pretrained weights and models (ADR 0018)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

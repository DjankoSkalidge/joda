"""Training runs: train a model family on a Pool or a YOLO Training set, test it, and export it (ADR 0007).

From a Pool, each Training run gets its own Training set, written inside the
run's folder with hard links to the Pool's images.

Ultralytics runs as a separate program through `uvx`, so PyTorch never becomes
a jdas dependency. Training output goes straight to the terminal, or into the
run's log when there is none; the test and export steps hand their results back
as a JSON file.

While a run trains, tests and exports, it holds a lock on `jdas_train.lock` in its
folder, which tells anyone looking (the Dashboard) that it is running (ADR 0013).

Pretrained weights named by a bare model name are kept in one Weights cache per
machine, shared by every Project (ADR 0018).
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Literal, Protocol

from jdas.atomic import atomic_replace
from jdas.errors import JdasError
from jdas.lock import Holder, LockHeld, hold, holder_of
from jdas.project import RUNS_DIR
from jdas.structure import STRUCTURE_RECORD, Plan, write_yolo
from jdas.yolo_folder import YoloFolder, check_yolo_folder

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

# One cached environment for every step. The export needs onnx and onnxslim, and
# checks its result with onnxruntime (which it would otherwise install itself, slowly).
ULTRALYTICS = [
    "uvx", "--from", "ultralytics@latest", "--with", "onnx", "--with", "onnxslim", "--with", "onnxruntime",
]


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


@dataclass(frozen=True)
class Scores:
    """Test or val scores for one Label, or for all of them together (label "all")."""

    label: str
    images: int | None
    instances: int | None
    precision: float
    recall: float
    map50: float
    map50_95: float
    f1: float | None = None  # at `confidence`, like precision and recall; None from Ultralytics without it


@dataclass(frozen=True)
class Evaluation:
    split: str
    version: str
    overall: Scores
    labels: list[Scores]
    # The Confidence threshold with the best mean F1 over the Labels: precision, recall and F1 are
    # measured there (one threshold for every Label). None when Ultralytics does not show it (ADR 0022).
    confidence: float | None = None


class StopWithoutTesting(KeyboardInterrupt):
    """SIGTERM: stop training, keep the weights, and skip testing and exporting (ADR 0013)."""


@dataclass(frozen=True)
class Attach:
    """How the trainer's processes hang on to this one."""

    output: IO[str] | None = None  # where their output goes; None for the terminal
    pass_fds: tuple[int, ...] = ()  # kept open in them: the run's lock lasts until they end


class Trainer(Protocol):
    """The program that does the work; Ultralytics, or a fake in the tests."""

    def has_gpu(self) -> bool: ...

    def download(self, name: str, folder: Path, attach: Attach = Attach()) -> Path:
        """Download the pretrained weights `name` into `folder`; returns where they ended up."""
        ...

    def train(self, model: str, data: Path, run_dir: Path, device: str, settings: dict,
              attach: Attach = Attach()) -> int:
        """Train with `settings` (a family's settings); returns the exit code. Raises KeyboardInterrupt on Ctrl+C, StopWithoutTesting on SIGTERM."""
        ...

    def evaluate(self, weights: Path, data: Path, split: str, run_dir: Path, device: str, rtdetr: bool,
                 imgsz: int, attach: Attach = Attach()) -> dict:
        """Test `weights` on `split` at `imgsz`, the size it trained at."""
        ...

    def export(self, weights: Path, rtdetr: bool, imgsz: int, attach: Attach = Attach()) -> dict:
        """Export `weights` to ONNX with an input of `imgsz` × `imgsz`."""
        ...


def weights_cache() -> Path:
    """The Weights cache: pretrained weights by name, shared by every Project on this machine (ADR 0018).

    `$JDAS_CACHE/weights`, else `$XDG_CACHE_HOME/jdas/weights`, else `~/.cache/jdas/weights`.
    """
    root = os.environ.get("JDAS_CACHE")
    if not root:
        xdg = os.environ.get("XDG_CACHE_HOME")
        base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".cache"
        root = base / "jdas"
    return Path(root).expanduser() / "weights"


def resolve_model(model: str) -> str:
    """An existing file becomes an absolute path; a bare name gets `.pt` added (see `pretrained_weights`)."""
    path = Path(model).expanduser()
    if path.is_file():
        return str(path.resolve())
    if path.parent != Path(".") or model.startswith("~"):
        raise JdasError(f"no model file at {model}")
    return model if model.endswith(".pt") else f"{model}.pt"


def pretrained_weights(model: str, trainer: Trainer, say: Callable[[str], None], attach: Attach = Attach()) -> Path:
    """The weights file a run starts from: `model` itself when it is a file, else from the Weights cache.

    A name not in the cache yet is downloaded into a temporary folder inside it and
    then renamed into place, so the cache never holds a half-downloaded file, and two
    runs downloading the same name at once both end with a whole one.
    """
    if Path(model).is_absolute():
        return Path(model)
    cache = weights_cache()
    cached = cache / model
    if cached.is_file():
        say(f"Using {model} from the Weights cache, {cache}")
        return cached
    cache.mkdir(parents=True, exist_ok=True)
    say(f"Downloading {model} into the Weights cache, {cache} ...")
    failed = f"could not download {model}; is it a model name Ultralytics knows? (see the output above)"
    with tempfile.TemporaryDirectory(dir=cache, prefix=".download-") as tmp:
        try:
            got = trainer.download(model, Path(tmp), attach=attach)
        except JdasError as e:
            raise JdasError(failed) from e
        except KeyboardInterrupt:
            raise JdasError(f"stopped while downloading {model}; there is no model") from None
        if not got.is_file():
            raise JdasError(failed)
        if got.parent != Path(tmp):  # Ultralytics found it elsewhere (its own weights_dir): copy it in
            got = Path(shutil.copy2(got, Path(tmp) / model))
        os.replace(got, cached)
    return cached


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_command(model: str, data: Path, run_dir: Path, device: str, settings: dict) -> list[str]:
    arguments = [f"{key}={value}" for key, value in settings.items()]
    return [
        *ULTRALYTICS, "yolo", "detect", "train", f"model={model}", f"data={data}", *arguments,
        f"device={device}", f"project={run_dir.parent}", f"name={run_dir.name}", "exist_ok=True",
    ]


# Runs inside the Ultralytics environment: download, test or export, then write the result as JSON.
_SNIPPET = r'''
import json, sys
from pathlib import Path
args = json.loads(sys.argv[1])
import ultralytics
from ultralytics import RTDETR, YOLO
if args["action"] == "download":
    from ultralytics.utils.downloads import attempt_download_asset
    result = {"version": ultralytics.__version__,
              "path": str(Path(attempt_download_asset(args["name"])).resolve())}
elif args["action"] == "evaluate":
    model = (RTDETR if args["rtdetr"] else YOLO)(args["weights"])
    r = model.val(data=args["data"], split=args["split"], imgsz=args["imgsz"], device=args["device"],
                  project=args["project"], name=args["name"], exist_ok=True)
    nt, ni = r.nt_per_class, r.nt_per_image
    # Precision and recall are measured at the Confidence threshold with the best mean F1 (smoothed),
    # read off the F1 curve; any of it missing in this Ultralytics version leaves it out (ADR 0022).
    f1 = getattr(r.box, "f1", None)
    confidence = None
    try:
        px, curve = r.box.px, r.box.f1_curve
        if len(curve):
            mean = curve.mean(0)
            try:
                from ultralytics.utils.metrics import smooth
                mean = smooth(mean, 0.1)
            except ImportError:
                pass
            confidence = float(px[int(mean.argmax())])
    except (AttributeError, TypeError, ValueError, IndexError):
        confidence = None
    def scores(label, p, rc, m50, m, images, instances, f):
        return {"label": label, "images": images, "instances": instances, "precision": float(p),
                "recall": float(rc), "map50": float(m50), "map50_95": float(m),
                "f1": None if f is None else float(f)}
    labels = []
    for i, c in enumerate(r.ap_class_index):
        c = int(c)
        labels.append(scores(r.names[c], *r.class_result(i),
                             None if ni is None else int(ni[c]), None if nt is None else int(nt[c]),
                             None if f1 is None or len(f1) <= i else f1[i]))
    overall = scores("all", r.box.mp, r.box.mr, r.box.map50, r.box.map, None,
                     None if nt is None else int(nt.sum()), None if f1 is None or not len(f1) else f1.mean())
    result = {"version": ultralytics.__version__, "overall": overall, "labels": labels, "confidence": confidence}
else:
    model = (RTDETR if args["rtdetr"] else YOLO)(args["weights"])
    result = {"version": ultralytics.__version__,
              "onnx": str(model.export(format="onnx", imgsz=args["imgsz"]))}
with open(args["out"], "w") as f:
    json.dump(result, f)
'''


class Ultralytics:
    """Runs Ultralytics through uvx."""

    def has_gpu(self) -> bool:
        if shutil.which("nvidia-smi") is None:
            return False
        try:
            listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return listed.returncode == 0 and "GPU 0" in listed.stdout

    def download(self, name: str, folder: Path, attach: Attach = Attach()) -> Path:
        # Ultralytics downloads a bare name into its working folder.
        return Path(self._snippet({"action": "download", "name": name}, cwd=folder, attach=attach)["path"])

    def train(self, model: str, data: Path, run_dir: Path, device: str, settings: dict,
              attach: Attach = Attach()) -> int:
        # Every path is absolute; the working folder only decides where Ultralytics puts what it
        # downloads by itself (the small model of its AMP check). A folder of the Weights cache, so
        # that is kept once per machine, but not the cache itself: a download stopped halfway
        # must never pass for a cached model (ADR 0018).
        workdir = weights_cache() / ".ultralytics"
        workdir.mkdir(parents=True, exist_ok=True)
        return _run(train_command(model, data, run_dir, device, settings), cwd=workdir, attach=attach)

    def evaluate(self, weights: Path, data: Path, split: str, run_dir: Path, device: str, rtdetr: bool,
                 imgsz: int, attach: Attach = Attach()) -> dict:
        return self._snippet({
            "action": "evaluate", "weights": str(weights), "data": str(data), "split": split,
            "imgsz": imgsz, "device": device, "project": str(run_dir), "name": split,
            "rtdetr": rtdetr,
        }, cwd=run_dir, attach=attach)

    def export(self, weights: Path, rtdetr: bool, imgsz: int, attach: Attach = Attach()) -> dict:
        return self._snippet(
            {"action": "export", "weights": str(weights), "imgsz": imgsz, "rtdetr": rtdetr},
            cwd=weights.parent, attach=attach,
        )

    def _snippet(self, args: dict, cwd: Path, attach: Attach) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            code = _run([*ULTRALYTICS, "python", "-c", _SNIPPET, json.dumps({**args, "out": str(out)})],
                        cwd=cwd, attach=attach)
            if code != 0 or not out.is_file():
                raise JdasError(f"Ultralytics failed (exit code {code}); see its output above")
            return json.loads(out.read_text())


def _run(command: list[str], cwd: Path, attach: Attach = Attach()) -> int:
    """Run a command and return its exit code.

    On Ctrl+C, wait for it to stop, then re-raise. On SIGTERM, pass it Ctrl+C
    (SIGINT, which uvx hands on to Ultralytics), wait the same way, and raise
    StopWithoutTesting.
    """
    try:
        process = subprocess.Popen(
            command, cwd=cwd, stdout=attach.output,
            stderr=None if attach.output is None else subprocess.STDOUT, pass_fds=attach.pass_fds,
        )
    except FileNotFoundError as e:
        raise JdasError("jdas train needs uv (uvx); see https://docs.astral.sh/uv/") from e
    with _sigterm_stops(process):
        try:
            return process.wait()
        except KeyboardInterrupt as stop:
            # Ctrl+C reached Ultralytics too; let it save its weights and finish.
            while True:
                try:
                    process.wait()
                    break
                except KeyboardInterrupt as again:
                    if isinstance(again, StopWithoutTesting):
                        stop = again  # asked to skip testing as well
            raise stop


@contextmanager
def _sigterm_stops(process: subprocess.Popen) -> Iterator[None]:
    """While `process` runs, SIGTERM stops it as Ctrl+C would and raises StopWithoutTesting."""
    if threading.current_thread() is not threading.main_thread():
        yield  # signal handlers can only be set from the main thread
        return

    def stop(signum, frame):
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        raise StopWithoutTesting

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


# --- the Training run -----------------------------------------------------------------


@dataclass
class Outcome:
    run_dir: Path
    evaluation: Evaluation | None
    onnx: Path | None
    interrupted: bool


def default_runs(folder: Path) -> Path:
    return folder.resolve().parent / RUNS_DIR


def next_run_name(runs: Path, model: str) -> str:
    """`NNN-<model>`, numbered on from the highest numbered run in `runs`, e.g. `008-yolo26m`."""
    numbers = [int(m[1]) for p in runs.iterdir() if (m := _NUMBERED.match(p.name))] if runs.is_dir() else []
    return f"{max(numbers, default=0) + 1:03d}-{Path(model).stem}"


def run_training(
    family: Family,
    folder: Path,
    runs: Path | None,
    model: str | None,
    name: str | None,
    yes: bool,
    ask: Callable[[str], bool | None],
    trainer: Trainer,
    command_line: str,
    say: Callable[[str], None] = lambda message: print(message, file=sys.stderr),
    plan: Plan | None = None,
    note: str | None = None,
    log: bool = False,
    options: dict[str, object] | None = None,
) -> Outcome:
    """Train, test and (when wanted) export; returns what happened.

    `folder` is a Training set, or the Pool `plan` divides; then the run's own
    Training set is written into its folder first. `ask` puts a yes/no question
    to the user and returns None when nobody can answer. With `log`, everything
    the run prints, Ultralytics' output included, goes to its `jdas_train.log` too.
    `options` change some of the family's settings for this run (OPTIONS; ADR 0024, 0026).

    Only one run trains at a time in a runs folder; the run holds its lock for as
    long as it trains, tests and exports (ADR 0013).
    """
    try:
        settings = run_settings(family, options)
    except ValueError as e:
        raise JdasError(str(e)) from None
    training_set = None if plan else check_yolo_folder(folder)
    model = resolve_model(model or family.default_model)
    runs = (runs or default_runs(folder)).expanduser().resolve()
    name = name or next_run_name(runs, model)
    if "/" in name or name in ("", ".", ".."):
        raise JdasError(f"--name {name!r} must be a plain folder name")
    run_dir = runs / name
    taken = f"{run_dir} already exists; choose another --name, or delete it"
    if run_dir.exists():
        raise JdasError(taken)
    if other := running_in(runs):
        raise _busy(runs, other)

    runs.mkdir(parents=True, exist_ok=True)
    try:
        run_dir.mkdir()
    except FileExistsError:
        raise JdasError(taken) from None
    try:
        with hold(run_dir / LOCK_FILENAME, command_line, "{holder}") as lock, _sigterm_requests_stop() as stop:
            # Looked at again now this run holds its lock: two runs started at once both stop here.
            other = running_in(runs, but=run_dir)
            if other is None:
                with _output(run_dir if log else None, command_line, say) as (say, output):
                    return _train_test_export(
                        family, plan, training_set, model, run_dir, yes, ask, trainer, command_line, say, note,
                        Attach(output, (lock,)), stop, settings,
                    )
    except LockHeld as refused:  # cannot happen in a new folder, but leave nothing behind if it does
        run_dir.rmdir()
        raise _busy(runs, refused.holder) from None
    run_dir.rmdir()
    raise _busy(runs, other)


class _StopRequest:
    """Set when SIGTERM arrives while no trainer process runs; checked between the steps."""

    requested = False


@contextmanager
def _sigterm_requests_stop() -> Iterator[_StopRequest]:
    """For the whole run, SIGTERM means "stop without testing" (ADR 0013).

    While a trainer process runs, `_run` handles SIGTERM itself; between the
    steps, it only sets the request, so no file is left half written.
    """
    request = _StopRequest()
    if threading.current_thread() is not threading.main_thread():
        yield request  # signal handlers can only be set from the main thread
        return

    def note(signum, frame):
        request.requested = True

    previous = signal.signal(signal.SIGTERM, note)
    try:
        yield request
    finally:
        signal.signal(signal.SIGTERM, previous)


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
        confidence = _finite(test.get("confidence")) if isinstance(test, dict) else None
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


def _busy(runs: Path, holder: Holder) -> JdasError:
    return JdasError(f"another Training run is training or being tested in {runs}: {holder.describe()}; "
                     "wait for it to finish, or stop it")


@contextmanager
def _output(run_dir: Path | None, command_line: str, say: Callable[[str], None]) -> Iterator[tuple]:
    """`say`, and where the trainer's output goes: the terminal, or the run's log."""
    if run_dir is None:
        yield say, None
        return
    with open(run_dir / LOG_FILENAME, "a", encoding="utf-8") as log:
        def say_and_log(message: str) -> None:
            say(message)
            log.write(message + "\n")
            log.flush()  # before the trainer's processes write to the same file

        log.write(f"$ {command_line}\n")
        try:
            yield say_and_log, log
        except JdasError as e:
            log.write(f"jdas: error: {e}\n")
            raise


def _train_test_export(
    family: Family,
    plan: Plan | None,
    training_set: YoloFolder | None,
    model: str,
    run_dir: Path,
    yes: bool,
    ask: Callable[[str], bool | None],
    trainer: Trainer,
    command_line: str,
    say: Callable[[str], None],
    note: str | None,
    attach: Attach,
    stop: _StopRequest,
    settings: dict,
) -> Outcome:
    if plan:
        write_yolo(plan, run_dir / TRAINING_SET_NAME)
        training_set = check_yolo_folder(run_dir / TRAINING_SET_NAME)
    for warning in training_set.warnings:
        say(f"jdas: warning: {warning}")

    device = "0" if trainer.has_gpu() else "cpu"
    if device == "cpu":
        say("jdas: warning: no NVIDIA GPU found; training on the CPU, which can take many hours")
    counts = ", ".join(f"{s.name} {s.image_count}" for s in training_set.splits.values())
    # Written now, so a run in progress shows what it is; updated after every step (ADR 0013).
    record = _record(family, model, training_set, device, command_line, note, settings)
    _write_record(run_dir, record)
    try:
        if stop.requested:
            raise JdasError("stopped before training started; there is no model")
        weights = pretrained_weights(model, trainer, say, attach)
        record["pretrained"], record["pretrained_sha256"] = str(weights), sha256_of(weights)
        _write_record(run_dir, record)
        if stop.requested:
            raise JdasError("stopped before training started; there is no model")
        say(f"Training {Path(model).name} on {training_set.root} ({counts} images) "
            f"on the {'GPU' if device == '0' else 'CPU'}, into {run_dir}")

        interrupted = skip_testing = False
        try:
            code = trainer.train(str(weights), training_set.data_yaml, run_dir, device, settings,
                                 attach=attach)
        except KeyboardInterrupt as stopped:
            interrupted, code = True, None
            skip_testing = isinstance(stopped, StopWithoutTesting)

        best = run_dir / "weights" / "best.pt"
        if not best.is_file():
            if interrupted:
                raise JdasError("training was stopped before the first epoch finished; there is no model")
            raise JdasError(f"training failed (exit code {code}); see the output above")
        if code not in (0, None):
            raise JdasError(f"training failed (exit code {code}); see the output above. {best} is kept")

        record["interrupted"] = interrupted
        if not interrupted and stop.requested:  # SIGTERM came as training ended
            record["stopped_during"] = "test"
        _write_record(run_dir, record)
        if skip_testing or stop.requested:
            say("Training was stopped; not tested or exported, as asked.")
            say(f"Training run: {run_dir}")
            return Outcome(run_dir, None, None, True)
        if interrupted:
            say("Training was stopped.")
            answer = True if yes else ask(f"Test the best model so far ({best.name})? [Y/n] ")
            if not answer:
                if answer is None:
                    say("Not tested: no terminal to ask (pass -y to test and export without asking).")
                say(f"Training run: {run_dir}")
                return Outcome(run_dir, None, None, interrupted)

        split = "test" if training_set.has_test else "val"
        say(f"\nTesting {best} on the {split} Split ...")
        try:
            evaluation = _evaluation(
                split,
                trainer.evaluate(best, training_set.data_yaml, split, run_dir, device, family.rtdetr,
                                 settings["imgsz"], attach=attach),
                training_set,
            )
        except KeyboardInterrupt:  # Ctrl+C or SIGTERM while testing
            return _stopped_during("test", run_dir, record, None, say)
        record["ultralytics_version"] = evaluation.version
        record["metrics"] = {"split": split, "overall": asdict(evaluation.overall),
                             "labels": [asdict(s) for s in evaluation.labels], "confidence": evaluation.confidence}
        _write_record(run_dir, record)
        say("")
        say(format_evaluation(evaluation, best))

        if stop.requested:
            return _stopped_during("export", run_dir, record, evaluation, say)
        onnx = None
        answer = True if yes else ask(f"Export {best.name} to ONNX? [Y/n] ")
        if answer:
            try:
                onnx = Path(trainer.export(best, family.rtdetr, settings["imgsz"], attach=attach)["onnx"])
            except KeyboardInterrupt:  # Ctrl+C or SIGTERM while exporting
                return _stopped_during("export", run_dir, record, evaluation, say)
            record["onnx"] = str(onnx)
            _write_record(run_dir, record)
            say(f"ONNX model: {onnx}")
        elif answer is None:
            say("Not exported: no terminal to ask (pass -y to export without asking).")
        say(f"Training run: {run_dir}")
        return Outcome(run_dir, evaluation, onnx, interrupted)
    except JdasError as e:
        record["error"] = str(e)
        raise
    finally:
        record["ended"] = datetime.now().isoformat(timespec="seconds")
        _write_record(run_dir, record)


def _stopped_during(step: str, run_dir: Path, record: dict, evaluation: Evaluation | None,
                    say: Callable[[str], None]) -> Outcome:
    """Record that the run was stopped while testing or exporting, and say so."""
    record["stopped_during"] = step
    _write_record(run_dir, record)
    say(f"Stopped while {'testing' if step == 'test' else 'exporting'}; "
        f"{'not tested or exported' if step == 'test' else 'not exported'}.")
    say(f"Training run: {run_dir}")
    return Outcome(run_dir, evaluation, None, True)


def _record(family, model, training_set: YoloFolder, device, command_line, note, settings: dict) -> dict:
    """The run's record as it starts; the steps fill in the rest."""
    pool = seed = fingerprint = without_folders = None
    structure = training_set.root / STRUCTURE_RECORD
    if structure.is_file():
        try:
            structured = json.loads(structure.read_text())
            pool, seed = structured.get("source"), structured.get("seed")
            fingerprint = structured.get("test_fingerprint")
            without_folders = (structured.get("options") or {}).get("without_folders")
        except (OSError, ValueError, AttributeError):
            pass
    return {
        "date": datetime.now().isoformat(timespec="seconds"),  # when training started
        "ended": None,  # when train ended, however it ended
        "command": command_line,
        "note": note,  # why the run was made; no other file knows
        "family": family.name,
        "trainer": "ultralytics",
        "model": model,  # as asked for: a name such as yolo26m.pt, or a file
        "pretrained": None,  # the weights file it started from (for a name, in the Weights cache)
        "pretrained_sha256": None,  # which weights those were: a name can be re-released (ADR 0018)
        "pool": pool,
        "training_set": str(training_set.root),
        "labels": [training_set.names[i] for i in sorted(training_set.names)],  # what it trains on, by class ID
        "without_folders": without_folders,  # the Source folders left out of train and val (ADR 0028)
        "structure_seed": seed,
        "test_fingerprint": fingerprint,  # compare test scores only when this matches (ADR 0008)
        "settings": {**settings, "device": device},  # what it trained with; imgsz is also what it is tested at
        "interrupted": False,  # stopped while training
        "stopped_during": None,  # or "test", "export": stopped after training, before that step was done
        "ultralytics_version": None,
        "metrics": None,
        "onnx": None,
        "error": None,  # why the run failed, when it did
    }


def _write_record(run_dir: Path, record: dict) -> None:
    # Atomic: the Dashboard may read the record at any moment.
    with atomic_replace(run_dir / RECORD_FILENAME) as tmp:
        tmp.write_text(json.dumps(record, indent=2) + "\n")


def _evaluation(split: str, raw: dict, training_set: YoloFolder) -> Evaluation:
    def scores(d: dict) -> Scores:
        return Scores(d["label"], d.get("images"), d.get("instances"), d["precision"], d["recall"],
                      d["map50"], d["map50_95"], _finite(d.get("f1")))

    overall = scores(raw["overall"])
    if overall.images is None:
        overall = Scores(**{**asdict(overall), "images": training_set.splits[split].image_count})
    confidence = _finite(raw.get("confidence"))
    return Evaluation(split, raw.get("version", "?"), overall, [scores(d) for d in raw["labels"]],
                      confidence if confidence is not None and 0 < confidence < 1 else None)


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def format_evaluation(evaluation: Evaluation, weights: Path) -> str:
    """The scores as a table, with a note on what they mean."""
    if evaluation.split == "test":
        title = f"{weights.name} on the test Split:"
    else:
        title = (f"{weights.name} on the val Split (no test Split; val picked the best epoch, "
                 "so these scores flatter the model):")
    header = ["Label", "Images", "Boxes", "P", "R", "F1", "mAP50", "mAP50-95"]
    rows = [header]
    for s in [evaluation.overall, *evaluation.labels]:
        rows.append([
            s.label,
            "" if s.images is None else str(s.images),
            "" if s.instances is None else str(s.instances),
            *("" if v is None else f"{v:.3f}" for v in (s.precision, s.recall, s.f1, s.map50, s.map50_95)),
        ])
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = [
        "  ".join(cell.ljust(w) if i == 0 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths)))
        for row in rows
    ]
    notes = []
    if evaluation.confidence is not None:
        notes.append(f"P, R and F1 at Confidence threshold {evaluation.confidence:.2f}, where F1 is best; "
                     "inspect starts there")
    return "\n".join([title, *lines, *notes])


def ask_in_terminal(question: str) -> bool | None:
    """Ask a yes/no question, default yes; None when stdin is not a terminal."""
    if not sys.stdin.isatty():
        return None
    while True:
        try:
            answer = input(question).strip().lower()
        except EOFError:
            return None
        if answer in ("", "y", "yes"):
            return True
        if answer in ("n", "no"):
            return False

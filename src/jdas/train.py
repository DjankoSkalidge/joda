"""Training runs: train a model family on a Pool or a YOLO Training set, test it, and export it (ADR 0007).

From a Pool, each Training run gets its own Training set, written inside the
run's folder with hard links to the Pool's images.

The training tool itself is a Trainer (`jdas.trainers`: Ultralytics, or rfdetr
for RF-DETR; ADR 0031), run as separate processes, so PyTorch never becomes a jdas
dependency. Their output goes straight to the terminal, or into the run's log when
there is none. A Trainer trains, predicts and exports; jdas scores what it predicts
(`jdas.scoring`), the same way for every family (ADR 0032).

While a run trains, tests and exports, it holds a lock on `jdas_train.lock` in its
folder, which tells anyone looking (the Dashboard) that it is running (ADR 0013).

Pretrained weights named by a bare model name are kept in one Weights cache per
machine, shared by every Project (ADR 0018).

What a run is, its folder's files, settings, Model families and state, is
`training_run.py`; this module is the training itself.
"""

from __future__ import annotations

import hashlib
import json
import os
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
from typing import IO, Protocol

from jdas.atomic import atomic_replace
from jdas.box import Box
from jdas.detector import Prediction
from jdas.errors import JdasError
from jdas.lock import Holder, LockHeld, hold
from jdas.project import RUNS_DIR
from jdas.project_log import append_run_event
from jdas.scoring import MIN_CONFIDENCE, SCORER, label_boxes, own_thresholds, score
from jdas.stored_predictions import VAL_PREDICTIONS, read_val_predictions, write_val_predictions
from jdas.structure import STRUCTURE_RECORD, Plan, write_yolo
from jdas.training_run import (
    LOCK_FILENAME,
    LOG_FILENAME,
    RECORD_FILENAME,
    TRAINING_SET_NAME,
    Family,
    best_weights,
    ended_state,
    next_run_name,
    resolve_model,
    run_settings,
    running_in,
)
from jdas.yolo_folder import YoloFolder, check_yolo_folder, images_of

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
    f1: float | None = None  # at `confidence`, like precision and recall; None when the record has none
    # A Label's precision, recall and F1 at its own threshold, chosen on val (ADR 0033): `Own`, or None
    # when it has none. Not for "all", which has only the threshold every Label shares.
    own: Own | None = None


@dataclass(frozen=True)
class Own:
    """A Label's scores at the Confidence threshold where its own F1 was best on val (ADR 0033)."""

    confidence: float
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class Evaluation:
    split: str
    version: str
    overall: Scores
    labels: list[Scores]
    # The Confidence threshold with the best mean F1 over the Labels: precision, recall and F1 are
    # measured there (one threshold for every Label, ADR 0022). None when there was nothing to find.
    confidence: float | None = None
    note: str | None = None  # why the Labels have no thresholds of their own, when they have none


@dataclass(frozen=True)
class Predicted:
    """What a Trainer's model found on a Split's images."""

    version: str  # of the training tool
    predictions: dict[str, list[Prediction]]  # image path → Predictions, down to MIN_CONFIDENCE


class StopWithoutTesting(KeyboardInterrupt):
    """SIGTERM: stop training, keep the weights, and skip testing and exporting (ADR 0013)."""


@dataclass(frozen=True)
class Attach:
    """How the trainer's processes hang on to this one."""

    output: IO[str] | None = None  # where their output goes; None for the terminal
    pass_fds: tuple[int, ...] = ()  # kept open in them: the run's lock lasts until they end


class Trainer(Protocol):
    """The program that does the work: one per training tool (see `jdas.trainers`), or a fake in the tests."""

    def has_gpu(self) -> bool: ...

    def download(self, name: str, folder: Path, attach: Attach = Attach()) -> Path:
        """Download the pretrained weights `name` into `folder`; returns where they ended up."""
        ...

    def train(self, model: str, data: Path, run_dir: Path, device: str, family: Family, settings: dict,
              attach: Attach = Attach()) -> int:
        """Train with `settings` (a family's settings); returns the exit code.

        Raises KeyboardInterrupt on Ctrl+C, StopWithoutTesting on SIGTERM.
        """
        ...

    def predict(self, weights: Path, images: list[Path], labels: list[str], family: Family, imgsz: int,
                device: str, cwd: Path, attach: Attach = Attach()) -> Predicted:
        """What `weights` finds on `images` at `imgsz`, the size it trained at, down to MIN_CONFIDENCE.

        `labels` are the run's, by class ID. jdas scores the Predictions itself (`evaluate`, ADR 0032).
        """
        ...

    def export(self, weights: Path, family: Family, imgsz: int, attach: Attach = Attach()) -> dict:
        """Export `weights` to ONNX with an input of `imgsz` × `imgsz`."""
        ...


def weights_cache() -> Path:
    """The Weights cache: pretrained weights by name, shared by every Project on this machine (ADR 0018).

    `$JDAS_CACHE/weights`, else `$XDG_CACHE_HOME/jdas/weights`, else `~/.cache/jdas/weights`.
    """
    if root := os.environ.get("JDAS_CACHE"):
        return Path(root).expanduser() / "weights"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".cache"
    return base / "jdas" / "weights"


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
    failed = f"could not download {model}; is it a model name its training tool knows? (see the output above)"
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


def nvidia_gpu() -> bool:
    """Whether this machine has an NVIDIA GPU that nvidia-smi can see."""
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return listed.returncode == 0 and "GPU 0" in listed.stdout


def run_process(command: list[str], cwd: Path, attach: Attach = Attach()) -> int:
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
        except KeyboardInterrupt as stop:  # noqa: F841  raised below; ruff loses it past the nested except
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
    model = resolve_model(model or family.default_model, family)
    try:
        settings = run_settings(family, options, model)
    except ValueError as e:
        raise JdasError(str(e)) from None
    training_set = None if plan else check_yolo_folder(folder)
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

    While a trainer process runs, `run_process` handles SIGTERM itself; between the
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
    assert training_set is not None, "run_training passes a Training set or a plan to make one"
    for warning in training_set.warnings:
        say(f"jdas: warning: {warning}")

    device = "0" if trainer.has_gpu() else "cpu"
    if device == "cpu":
        say("jdas: warning: no NVIDIA GPU found; training on the CPU, which can take many hours")
        if settings.get("batch") == "auto":  # rfdetr finds the batch that fits on CUDA only
            settings = {**settings, "batch": 4}
            say("jdas: batch auto needs a GPU; training with batch 4")
    counts = ", ".join(f"{s.name} {s.image_count}" for s in training_set.splits.values())
    # Written now, so a run in progress shows what it is; updated after every step (ADR 0013).
    record = _record(family, model, training_set, device, command_line, note, settings)
    _write_record(run_dir, record)
    append_run_event(run_dir, {"event": "train-started", **_logged(record)})  # the Project log (ADR 0038)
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
            code = trainer.train(str(weights), training_set.data_yaml, run_dir, device, family, settings,
                                 attach=attach)
        except KeyboardInterrupt as stopped:
            interrupted, code = True, None
            skip_testing = isinstance(stopped, StopWithoutTesting)

        best = best_weights(run_dir, family)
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
            evaluation = evaluate(trainer, best, training_set, split, family, settings["imgsz"], device,
                                  run_dir, attach, run_dir=run_dir, val_set=training_set)
        except KeyboardInterrupt:  # Ctrl+C or SIGTERM while testing
            return _stopped_during("test", run_dir, record, None, say)
        record["trainer_version"] = evaluation.version
        record["metrics"] = {"split": split, "scorer": SCORER, **evaluation_record(evaluation)}
        _write_record(run_dir, record)
        say("")
        say(format_evaluation(evaluation, best))

        if stop.requested:
            return _stopped_during("export", run_dir, record, evaluation, say)
        onnx = None
        answer = True if yes else ask(f"Export {best.name} to ONNX? [Y/n] ")
        if answer:
            try:
                onnx = Path(trainer.export(best, family, settings["imgsz"], attach=attach)["onnx"])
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
        append_run_event(run_dir, _end_event(record))


def _logged(record: dict) -> dict:
    """What the Project log says about a run from its record, in both of its lines (ADR 0038)."""
    return {"started": record["date"], "command": record["command"], "family": record["family"],
            "model": record["model"], "note": record["note"]}


def _end_event(record: dict) -> dict:
    """The Project log's line for a run that has ended, however it ended; the score is its own test's."""
    metrics = record.get("metrics") or {}
    overall = metrics.get("overall") or {}
    return {
        "event": "train", **_logged(record), "ended": record["ended"],
        "state": ended_state(record).value, "stopped_during": record.get("stopped_during"),
        "split": metrics.get("split"), "map50_95": overall.get("map50_95"), "error": record.get("error"),
    }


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
    pool = seed = fingerprint = without_folders = reserve_draw = None
    structure = training_set.root / STRUCTURE_RECORD
    if structure.is_file():
        try:
            structured = json.loads(structure.read_text())
            pool, seed = structured.get("source"), structured.get("seed")
            fingerprint = structured.get("test_fingerprint")
            reserve_draw = structured.get("reserve_draw")
            without_folders = (structured.get("options") or {}).get("without_folders")
        except (OSError, ValueError, AttributeError):
            pass
    return {
        "date": datetime.now().isoformat(timespec="seconds"),  # when training started
        "ended": None,  # when train ended, however it ended
        "command": command_line,
        "note": note,  # why the run was made; no other file knows
        "family": family.name,
        "trainer": family.trainer,
        "model": model,  # as asked for: a name such as yolo26m.pt, or a file
        "pretrained": None,  # the weights file it started from (for a name, in the Weights cache)
        "pretrained_sha256": None,  # which weights those were: a name can be re-released (ADR 0018)
        "pool": pool,
        "training_set": str(training_set.root),
        "labels": [training_set.names[i] for i in sorted(training_set.names)],  # what it trains on, by class ID
        "without_folders": without_folders,  # the Source folders left out of train and val (ADR 0028)
        "structure_seed": seed,
        "test_fingerprint": fingerprint,  # compare test scores only when this matches (ADR 0008)
        "reserve_draw": reserve_draw,  # the Reserve draw it trains under; None: not recorded, so draw 1 (ADR 0035)
        "settings": {**settings, "device": device},  # what it trained with; imgsz is also what it is tested at
        "interrupted": False,  # stopped while training
        "stopped_during": None,  # or "test", "export": stopped after training, before that step was done
        "trainer_version": None,  # the training tool's
        "metrics": None,
        "onnx": None,
        "error": None,  # why the run failed, when it did
    }


def _write_record(run_dir: Path, record: dict) -> None:
    # Atomic: the Dashboard may read the record at any moment.
    with atomic_replace(run_dir / RECORD_FILENAME) as tmp:
        tmp.write_text(json.dumps(record, indent=2) + "\n")


def evaluate(trainer: Trainer, weights: Path, training_set: YoloFolder, split: str, family: Family, imgsz: int,
             device: str, cwd: Path, attach: Attach = Attach(), *, run_dir: Path,
             val_set: YoloFolder | None) -> Evaluation:
    """Test `weights` on `split`: its Trainer predicts, and jdas scores, for every family alike (ADR 0032).

    Each Label is also measured at a threshold of its own, chosen on the run's val Split
    (`val_set`, None when it is gone), whose Predictions are kept in `run_dir` (ADR 0033).
    """
    labels = [training_set.names[i] for i in sorted(training_set.names)]
    images = images_of(training_set.splits[split])
    version, predictions = _predict(trainer, weights, images, labels, family, imgsz, device, cwd, attach)
    own, note = None, None
    if val_set is None or "val" not in val_set.splits:
        note = "the run's val Split is gone"
    elif [val_set.names[i] for i in sorted(val_set.names)] != labels:
        note = "the run's val Split has other Labels"
    else:
        reuse = predictions if split == "val" and val_set.root == training_set.root else None
        val_predictions = _val_predictions(trainer, weights, val_set, labels, family, imgsz, device, cwd, attach,
                                           run_dir, reuse)
        own = own_thresholds(val_predictions, split_boxes(val_set, "val"), labels)
    scored = score(predictions, split_boxes(training_set, split), labels, own)
    return evaluation_of(split, version, scored, note)


def evaluation_of(split: str, version: str, scored: dict, note: str | None = None) -> Evaluation:
    """An Evaluation from what `scoring.score` gave for `split`; `version` names what made the Predictions."""

    def scores(d: dict) -> Scores:
        own = d.get("own")
        return Scores(d["label"], d["images"], d["instances"], d["precision"], d["recall"],
                      d["map50"], d["map50_95"], d["f1"], None if own is None else Own(**own))

    return Evaluation(split, version, scores(scored["overall"]), [scores(d) for d in scored["labels"]],
                      scored["confidence"], note)


def _predict(trainer: Trainer, weights: Path, images: list[Path], labels: list[str], family: Family, imgsz: int,
             device: str, cwd: Path, attach: Attach) -> tuple[str, dict[str, list[Prediction]]]:
    predicted = trainer.predict(weights, images, labels, family, imgsz, device, cwd, attach)
    # An image left out would be scored as one without Predictions: every Box on it missed, and no error.
    if missing := {str(p) for p in images} - set(predicted.predictions):
        raise JdasError(f"the training tool gave no result for {len(missing)} of {len(images)} images "
                        f"(such as {min(missing)}); not scored, as its scores would be too low")
    # Only the Labels trained on: rfdetr also names some Predictions __background__.
    return predicted.version, {image: [p for p in found if p.box.label in labels]
                               for image, found in predicted.predictions.items()}


def split_boxes(training_set: YoloFolder, split: str) -> dict[str, list[Box]]:
    """The Ground Truth of a Split: each of its images, by path, with its Boxes (none for a Background image)."""
    return {str(image): label_boxes(image, training_set.names) for image in images_of(training_set.splits[split])}


def _val_predictions(trainer: Trainer, weights: Path, val_set: YoloFolder, labels: list[str], family: Family,
                     imgsz: int, device: str, cwd: Path, attach: Attach, run_dir: Path,
                     reuse: dict[str, list[Prediction]] | None) -> dict[str, list[Prediction]]:
    """The val Predictions kept in the run's folder, made (again) when there are none that fit `weights`."""
    images = images_of(val_set.splits["val"])
    store = run_dir / VAL_PREDICTIONS
    fits = (sha256_of(weights), imgsz, MIN_CONFIDENCE, labels)
    if reuse is None and (kept := read_val_predictions(store, val_set.root, images, *fits)) is not None:
        return kept
    predictions = reuse if reuse is not None else _predict(trainer, weights, images, labels, family, imgsz,
                                                           device, cwd, attach)[1]
    write_val_predictions(store, val_set.root, predictions, images, *fits)
    return predictions


def evaluation_record(evaluation: Evaluation) -> dict:
    """The scores as a record keeps them, in `metrics` and each of `tests`."""
    overall = asdict(evaluation.overall)
    del overall["own"]  # only the Labels have thresholds of their own
    return {"overall": overall, "labels": [asdict(s) for s in evaluation.labels], "confidence": evaluation.confidence}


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
        "  ".join(cell.ljust(w) if i == 0 else cell.rjust(w)
                  for i, (cell, w) in enumerate(zip(row, widths, strict=True)))
        for row in rows
    ]
    notes = []
    if evaluation.confidence is not None:
        notes.append(f"P, R and F1 at Confidence threshold {evaluation.confidence:.2f}, where F1 is best; "
                     "inspect starts there")
    owns = [(s.label, s.own) for s in evaluation.labels if s.own is not None]
    if owns:
        notes.append("Each Label at its own threshold, chosen on val: " + ", ".join(
            f"{label} {own.confidence:.2f} (P {own.precision:.3f}, R {own.recall:.3f}, F1 {own.f1:.3f})"
            for label, own in owns))
    elif evaluation.note:
        notes.append(f"No Confidence thresholds per Label: {evaluation.note}")
    return "\n".join([title, *lines, *notes])


def ask_in_terminal(question: str, default: bool = True) -> bool | None:
    """Ask a yes/no question, `default` on Enter; None when stdin is not a terminal."""
    if not sys.stdin.isatty():
        return None
    while True:
        try:
            answer = input(question).strip().lower()
        except EOFError:
            return None
        if answer == "":
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False

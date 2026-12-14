"""Training runs: train a model family on a Pool or a YOLO Training set, test it, and export it (ADR 0007).

From a Pool, each Training run gets its own Training set, written inside the
run's folder with hard links to the Pool's images.

The training tool itself is a Trainer (`joda.trainers`: Ultralytics, or rfdetr
for RF-DETR; ADR 0031), run as separate processes, so PyTorch never becomes a joda
dependency. Their output goes straight to the terminal, or into the run's log when
there is none. A Trainer trains, predicts and exports; joda scores what it predicts
(`joda.scoring`), the same way for every family (ADR 0032).

While a run trains, tests and exports, it holds a lock on `joda_train.lock` in its
folder, which tells anyone looking (the Dashboard) that it is running (ADR 0013).

Pretrained weights named by a bare model name are kept in one Weights cache per
machine, shared by every Project (ADR 0018).

What a run is, its folder's files, settings, Model families and state, is
`training_run.py`; what a training tool does, `trainers/base.py`; testing a model,
`evaluation.py`. This module is the training itself.
"""

from __future__ import annotations

import json
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from joda.errors import JodaError
from joda.lock import Holder, LockHeld, hold
from joda.project_layout import RUNS_DIR
from joda.project_log import append_run_event
from joda.scoring import SCORER
from joda.structure import STRUCTURE_RECORD, Plan, write_yolo
from joda.evaluation import Evaluation, evaluate, evaluation_record, format_evaluation
from joda.trainers.base import Attach, StopWithoutTesting, Trainer, pretrained_weights
from joda.training_run import (
    LOCK_FILENAME,
    LOG_FILENAME,
    TRAINING_SET_NAME,
    Family,
    best_weights,
    ended_state,
    next_run_name,
    resolve_model,
    run_settings,
    running_in,
    sha256_of,
    write_record,
)
from joda.yolo_folder import YoloFolder, check_yolo_folder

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
    the run prints, Ultralytics' output included, goes to its `joda_train.log` too.
    `options` change some of the family's settings for this run (OPTIONS; ADR 0024, 0026).

    Only one run trains at a time in a runs folder; the run holds its lock for as
    long as it trains, tests and exports (ADR 0013).
    """
    model = resolve_model(model or family.default_model, family)
    try:
        settings = run_settings(family, options, model)
    except ValueError as e:
        raise JodaError(str(e)) from None
    training_set = None if plan else check_yolo_folder(folder)
    runs = (runs or default_runs(folder)).expanduser().resolve()
    name = name or next_run_name(runs, model)
    if "/" in name or name in ("", ".", ".."):
        raise JodaError(f"--name {name!r} must be a plain folder name")
    run_dir = runs / name
    taken = f"{run_dir} already exists; choose another --name, or delete it"
    if run_dir.exists():
        raise JodaError(taken)
    if other := running_in(runs):
        raise _busy(runs, other)

    runs.mkdir(parents=True, exist_ok=True)
    try:
        run_dir.mkdir()
    except FileExistsError:
        raise JodaError(taken) from None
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


def _busy(runs: Path, holder: Holder) -> JodaError:
    return JodaError(f"another Training run is training or being tested in {runs}: {holder.describe()}; "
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
        except JodaError as e:
            log.write(f"joda: error: {e}\n")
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
        say(f"joda: warning: {warning}")

    device = "0" if trainer.has_gpu() else "cpu"
    if device == "cpu":
        say("joda: warning: no NVIDIA GPU found; training on the CPU, which can take many hours")
        if settings.get("batch") == "auto":  # rfdetr finds the batch that fits on CUDA only
            settings = {**settings, "batch": 4}
            say("joda: batch auto needs a GPU; training with batch 4")
    counts = ", ".join(f"{s.name} {s.image_count}" for s in training_set.splits.values())
    # Written now, so a run in progress shows what it is; updated after every step (ADR 0013).
    record = _record(family, model, training_set, device, command_line, note, settings)
    write_record(run_dir, record)
    append_run_event(run_dir, {"event": "train-started", **_logged(record)})  # the Project log (ADR 0038)
    try:
        if stop.requested:
            raise JodaError("stopped before training started; there is no model")
        weights = pretrained_weights(model, trainer, say, attach)
        record["pretrained"], record["pretrained_sha256"] = str(weights), sha256_of(weights)
        write_record(run_dir, record)
        if stop.requested:
            raise JodaError("stopped before training started; there is no model")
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
                raise JodaError("training was stopped before the first epoch finished; there is no model")
            raise JodaError(f"training failed (exit code {code}); see the output above")
        if code not in (0, None):
            raise JodaError(f"training failed (exit code {code}); see the output above. {best} is kept")

        record["interrupted"] = interrupted
        if not interrupted and stop.requested:  # SIGTERM came as training ended
            record["stopped_during"] = "test"
        write_record(run_dir, record)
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
        write_record(run_dir, record)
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
            write_record(run_dir, record)
            say(f"ONNX model: {onnx}")
        elif answer is None:
            say("Not exported: no terminal to ask (pass -y to export without asking).")
        say(f"Training run: {run_dir}")
        return Outcome(run_dir, evaluation, onnx, interrupted)
    except JodaError as e:
        record["error"] = str(e)
        raise
    finally:
        record["ended"] = datetime.now().isoformat(timespec="seconds")
        write_record(run_dir, record)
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
    write_record(run_dir, record)
    say(f"Stopped while {'testing' if step == 'test' else 'exporting'}; "
        f"{'not tested or exported' if step == 'test' else 'not exported'}.")
    say(f"Training run: {run_dir}")
    return Outcome(run_dir, evaluation, None, True)


def _record(family, model, training_set: YoloFolder, device, command_line, note, settings: dict) -> dict:
    """The run's record as it starts; the steps fill in the rest."""
    pool = seed = fingerprint = without_folders = reserve_draw = classes = None
    structure = training_set.root / STRUCTURE_RECORD
    if structure.is_file():
        try:
            structured = json.loads(structure.read_text())
            pool, seed = structured.get("source"), structured.get("seed")
            fingerprint = structured.get("test_fingerprint")
            reserve_draw = structured.get("reserve_draw")
            without_folders = (structured.get("options") or {}).get("without_folders")
            classes = (structured.get("options") or {}).get("classes")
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
        # What each class is, when some Label is trained by an Attribute (ADR 0050); None: each is a Label.
        "classes": classes,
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

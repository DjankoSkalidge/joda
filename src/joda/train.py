"""Training runs: train a model family on a Pool or a YOLO Training set, test it, and export it (ADR 0007).

From a Pool, each Training run gets its own Training set, written inside the
run's folder with hard links to the Pool's images.

The training tool itself is a Trainer (`joda.trainers`: Ultralytics, or rfdetr
for RF-DETR; ADR 0031), run as separate processes, so PyTorch never becomes a joda
dependency. Their output goes straight to the terminal, or into the run's log when
there is none. A Trainer trains, predicts and exports; joda scores what it predicts
(`joda.scoring`), the same way for every family (ADR 0032).

A run is created first, as a folder whose record holds its request, and started second (`start_run`, ADR
0055). `run_training` does both at once, for a run from a terminal.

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
import shutil
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from joda.errors import JodaError
from joda.lock import Holder, LockHeld, hold
from joda.pool import Pool
from joda.project_layout import POOL_DIR, RUNS_DIR
from joda.project_log import append_run_event
from joda.run_request import (
    RunRequest,
    claim_folder,
    family_named,
    is_pool,
    model_of,
    new_record,
    plan_of,
    run_folder,
    settings_of,
)
from joda.scoring import SCORER
from joda.structure import STRUCTURE_RECORD, Plan, summary_table, write_yolo
from joda.evaluation import Evaluation, evaluate, evaluation_record, format_evaluation
from joda.trainers.base import Attach, StopWithoutTesting, Trainer, pretrained_weights
from joda.training_run import (
    LOCK_FILENAME,
    LOG_FILENAME,
    RECORD_FILENAME,
    TRAINING_SET_NAME,
    Family,
    best_weights,
    ended_state,
    is_waiting,
    read_record,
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


class Busy(JodaError):
    """Another Training run trains or is tested in the runs folder, so this one was not started."""


def run_training(
    request: RunRequest,
    folder: Path,
    runs: Path | None,
    name: str | None,
    yes: bool,
    ask: Callable[[str], bool | None],
    trainers: Callable[[Family], Trainer],
    command_line: str,
    say: Callable[[str], None] = lambda message: print(message, file=sys.stderr),
    plan: Plan | None = None,
    note: str | None = None,
    log: bool = False,
) -> Outcome:
    """Create a run and start it at once: train, test and (when wanted) export; returns what happened.

    `folder` is a Training set, or the Pool `plan` divides; then the run's own
    Training set is written into its folder first. `ask` puts a yes/no question
    to the user and returns None when nobody can answer. With `log`, everything
    the run prints, Ultralytics' output included, goes to its `joda_train.log` too.

    Only one run trains at a time in a runs folder; the run holds its lock for as
    long as it trains, tests and exports (ADR 0013). The lock is taken before the record
    is there, so the Dashboard's queue never sees a run that waits; a run that does not
    start leaves no folder behind (ADR 0055).
    """
    request = request.tidied()
    model = model_of(request)
    settings_of(request, model)
    source = plan or check_yolo_folder(folder)
    runs = (runs or default_runs(folder)).expanduser().resolve()
    if folder.resolve() != runs.parent / POOL_DIR:
        request = replace(request, folder=str(folder.resolve()))
    run_dir = run_folder(runs, name, model)
    if other := running_in(runs):
        raise _busy(runs, other)

    record = new_record(request, note)
    claim_folder(run_dir)
    with _starting(run_dir, command_line) as (lock, stop):
        try:
            write_record(run_dir, record)
            # Looked at again now this run holds its lock: two runs started at once both stop here.
            if other := running_in(runs, but=run_dir):
                raise _busy(runs, other)
            with _output(run_dir if log else None, command_line, say) as (say, output):
                return _train_test_export(
                    request, record, source, run_dir, yes, ask, trainers, command_line, say,
                    Attach(output, (lock,)), stop,
                )
        except BaseException:
            if record["date"] is None:  # it never started; deleted holding its lock, so nobody sees it wait
                shutil.rmtree(run_dir, ignore_errors=True)
            raise


def start_run(
    run_dir: Path,
    yes: bool,
    ask: Callable[[str], bool | None],
    trainers: Callable[[Family], Trainer],
    command_line: str,
    say: Callable[[str], None] = lambda message: print(message, file=sys.stderr),
    log: bool = False,
) -> Outcome:
    """Start a run that waits, on the Pool as it is now; returns what happened (ADR 0055).

    Busy when another run trains, or this one is being started: then nothing has changed, and it still
    waits. When it cannot start for another reason, that is recorded as `refused`.
    """
    run_dir = run_dir.expanduser().resolve()
    if read_record(run_dir) is None:
        raise JodaError(f"{run_dir} is not a Training run that waits: it has no readable {RECORD_FILENAME}")
    with _starting(run_dir, command_line) as (lock, stop):
        record = read_record(run_dir)  # again: it may have been started before the lock was ours
        if record is None or not is_waiting(record):
            raise JodaError(f"Training run {run_dir.name} has started already; only a run that waits can be started")
        if other := running_in(run_dir.parent, but=run_dir):
            raise _busy(run_dir.parent, other)
        with _output(run_dir if log else None, command_line, say) as (say, output):
            try:
                request = RunRequest.from_json(record["request"])
                settings_of(request, model_of(request))
                folder = Path(request.folder) if request.folder else run_dir.parent.parent / POOL_DIR
                source: Plan | YoloFolder
                if is_pool(folder):
                    source = plan_of(request, Pool.open(folder))
                    show_plan(source, say)
                else:
                    source = check_yolo_folder(folder)
            except (JodaError, OSError) as e:
                record["refused"] = str(e)
                write_record(run_dir, record)
                raise
            return _train_test_export(
                request, record, source, run_dir, yes, ask, trainers, command_line, say,
                Attach(output, (lock,)), stop,
            )


def show_plan(plan: Plan, say: Callable[[str], None]) -> None:
    """The division into Splits, with what is wrong or missing in it."""
    for warning in plan.warnings:
        say(f"joda: warning: {warning}")
    say(summary_table(plan))
    for gap in plan.label_gaps():
        say(f"joda: warning: {gap}")


@contextmanager
def _starting(run_dir: Path, command_line: str) -> Iterator[tuple[int, _StopRequest]]:
    """Hold the run's lock, with SIGTERM asking it to stop; Busy when somebody else is starting the run."""
    try:
        with hold(run_dir / LOCK_FILENAME, command_line, "{holder}") as lock, _sigterm_requests_stop() as stop:
            yield lock, stop
    except LockHeld as refused:
        raise _busy(run_dir.parent, refused.holder) from None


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


def _busy(runs: Path, holder: Holder) -> Busy:
    return Busy(f"another Training run is training or being tested in {runs}: {holder.describe()}; "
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
    request: RunRequest,
    record: dict,
    source: Plan | YoloFolder,
    run_dir: Path,
    yes: bool,
    ask: Callable[[str], bool | None],
    trainers: Callable[[Family], Trainer],
    command_line: str,
    say: Callable[[str], None],
    attach: Attach,
    stop: _StopRequest,
) -> Outcome:
    """Start the run, whose lock is held: from the `date` in its record on, it has started (ADR 0055).

    `source` is the Training set, or the division of the Pool that is written into the run's folder.
    """
    family = family_named(request.family)
    trainer = trainers(family)
    model = model_of(request)
    settings = settings_of(request, model)
    device = "0" if trainer.has_gpu() else "cpu"
    if device == "cpu":
        say("joda: warning: no NVIDIA GPU found; training on the CPU, which can take many hours")
        if settings.get("batch") == "auto":  # rfdetr finds the batch that fits on CUDA only
            settings = {**settings, "batch": 4}
            say("joda: batch auto needs a GPU; training with batch 4")
    started = {
        "date": datetime.now().isoformat(timespec="seconds"), "command": command_line, "refused": None,
        "model": model, "settings": {**settings, "device": device},
    }
    # Written now, so a run in progress shows what it is; updated after every step (ADR 0013).
    write_record(run_dir, {**record, **started})
    record.update(started)
    append_run_event(run_dir, {"event": "train-started", **_logged(record)})  # the Project log (ADR 0038)
    try:
        if isinstance(source, Plan):
            write_yolo(source, run_dir / TRAINING_SET_NAME)
            training_set = check_yolo_folder(run_dir / TRAINING_SET_NAME)
        else:
            training_set = source
        for warning in training_set.warnings:
            say(f"joda: warning: {warning}")
        counts = ", ".join(f"{s.name} {s.image_count}" for s in training_set.splits.values())
        record.update(_trained_on(training_set))
        write_record(run_dir, record)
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
    except (JodaError, OSError) as e:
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


def _trained_on(training_set: YoloFolder) -> dict:
    """What the run's record says of the Training set it trains on."""
    try:
        structured = json.loads((training_set.root / STRUCTURE_RECORD).read_text())
        options = structured.get("options") or {}
        without_folders, classes = options.get("without_folders"), options.get("classes")
    except (OSError, ValueError, AttributeError):  # a Training set made elsewhere has none
        structured, without_folders, classes = {}, None, None
    return {
        "pool": structured.get("source"),
        "training_set": str(training_set.root),
        "labels": [training_set.names[i] for i in sorted(training_set.names)],
        "classes": classes,
        "without_folders": without_folders,
        "structure_seed": structured.get("seed"),
        "test_fingerprint": structured.get("test_fingerprint"),
        "reserve_draw": structured.get("reserve_draw"),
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

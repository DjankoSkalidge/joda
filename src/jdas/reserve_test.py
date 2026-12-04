"""`jdas test`: score Training runs again on the current Test reserve (ADR 0023).

A run is tested once when it is trained, on the Test reserve of that moment. The
reserve grows as images are annotated, so a later run's scores are measured on a
different test Split (ADR 0008). Testing an older run again on the current reserve
makes the two comparable. Each test is added to the run's record under `tests`;
the run's own test, in `metrics`, is never changed. A run trained under an earlier
Reserve draw learned from some of the images reserved now, so it is not tested
(ADR 0035).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from jdas.errors import JdasError
from jdas.lock import Holder, LockHeld, hold, holder_of
from jdas.pool import Pool
from jdas.project_layout import POOL_DIR, PROJECT_FILENAME, RUNS_DIR
from jdas.classes import classes_of
from jdas.structure import Plan, test_fingerprint, test_split, write_yolo
from jdas.scoring import SCORER
from jdas.evaluation import Evaluation, evaluate, evaluation_record, format_evaluation
from jdas.trainers.base import Attach, Trainer
from jdas.training_run import (
    FAMILIES,
    LOCK_FILENAME,
    Family,
    best_weights,
    TEST_LOCK_FILENAME,
    imgsz_of,
    read_record,
    reserve_draw_of,
    running_in,
    tests_of,
    write_record,
)
from jdas.yolo_folder import DATA_YAML, YoloFolder, check_yolo_folder

ALREADY_TESTED = "already tested on this Test reserve"  # why a run was skipped
EARLIER_DRAW = "trained under an earlier Reserve draw"
TESTS_DIR = "tests"  # in a run's folder: one folder per test, with its Training set and its training tool's output


@dataclass
class Tested:
    run: str
    evaluation: Evaluation | None  # None when it was skipped
    skipped: str | None = None  # why


def test_runs(
    project: Path,
    names: list[str],
    all_runs: bool,
    trainers: Callable[[Family], Trainer],
    command_line: str,
    say: Callable[[str], None] = lambda message: print(message, file=sys.stderr),
) -> list[Tested]:
    """Test each run in `names` (or every run, with `all_runs`) on the Project's current Test reserve.

    Each run is tested by the Trainer of its family, `trainers(family)` (ADR 0031).
    """
    if not (project / PROJECT_FILENAME).is_file():
        raise JdasError(f"{project} is not a Project (it has no {PROJECT_FILENAME})")
    runs = project / RUNS_DIR
    pool = Pool.open(project / POOL_DIR)
    if undecided := [n for n in pool.undecided() if not pool.is_discarded(n)]:
        raise JdasError(f"{len(undecided)} annotated images are not decided for the Test reserve yet; "
                        "run 'jdas annotate' once to decide them")
    if busy := running_in(runs):
        raise _busy(busy)
    chosen = _chosen(runs, names, all_runs)
    results = []
    for run_dir in list(chosen):
        draw = reserve_draw_of(read_record(run_dir))
        if draw >= pool.reserve_draw:
            continue
        if not all_runs:
            raise JdasError(f"Training run {run_dir.name} was trained under Reserve draw {draw}, before the Test "
                            "reserve was reshuffled: it learned from some of the images reserved now, so testing it "
                            "on them would flatter it (ADR 0035)")
        chosen.remove(run_dir)
        say(f"{run_dir.name}: trained under Reserve draw {draw}; not tested on draw {pool.reserve_draw}")
        results.append(Tested(run_dir.name, None, EARLIER_DRAW))
    devices: list[str] = []  # found by the first run's Trainer, and warned about once

    def device_of(trainer: Trainer) -> str:
        if not devices:
            devices.append("0" if trainer.has_gpu() else "cpu")
            if devices[0] == "cpu":
                say("jdas: warning: no NVIDIA GPU found; testing on the CPU, which is slower")
        return devices[0]

    for run_dir in chosen:
        if busy := running_in(runs):  # a train started meanwhile
            raise _busy(busy)
        results.append(_test_one(run_dir, pool, trainers, device_of, command_line, say))
    return results


def _chosen(runs: Path, names: list[str], all_runs: bool) -> list[Path]:
    if all_runs:
        if names:
            raise JdasError("name runs, or pass --all, not both")
        folders = sorted(runs.iterdir()) if runs.is_dir() else []
        chosen = [r for r in folders if r.is_dir() and not r.name.startswith(".")]
        chosen = [r for r in chosen if _best(r).is_file()]
        if not chosen:
            raise JdasError(f"no Training run in {runs} has best weights to test")
        return chosen
    if not names:
        raise JdasError("name the runs to test, or pass --all")
    chosen = []
    for name in dict.fromkeys(names):
        if "/" in name or name in ("", ".", "..") or not (runs / name).is_dir():
            raise JdasError(f"no Training run {name!r} in {runs}")
        if not (best := _best(runs / name)).is_file():
            raise JdasError(f"Training run {name} has no weights/{best.name} to test")
        chosen.append(runs / name)
    return chosen


def _best(run_dir: Path) -> Path:
    """The run's best weights, by the family its record names (ADR 0031)."""
    return best_weights(run_dir, (read_record(run_dir) or {}).get("family"))


def _test_one(run_dir: Path, pool: Pool, trainers: Callable[[Family], Trainer], device_of: Callable[[Trainer], str],
              command_line: str, say: Callable[[str], None]) -> Tested:
    name = run_dir.name
    record = read_record(run_dir)
    if record is None:
        raise JdasError(f"Training run {name} has no readable jdas_train.json")
    family = FAMILIES.get(record.get("family"))  # type: ignore[arg-type]
    if family is None:
        raise JdasError(f"Training run {name} names no Model family jdas knows ({record.get('family')!r})")
    trainer, best = trainers(family), best_weights(run_dir, family)
    classes = classes_of(record)
    if classes is None:
        raise JdasError(f"Training run {name}'s record does not say which Labels it trained on")
    if missing := [label for label in classes.labels if label not in pool.labels]:
        raise JdasError(f"Training run {name} trained on {', '.join(missing)}, which the Pool's Label set "
                        f"({', '.join(pool.labels)}) does not have")
    classes.check_resolves(pool, f"Training run {name}")  # a Choice renamed or removed since (ADR 0050)
    tested = test_split(pool, classes.labels)
    classes.check_sorted(pool, tested, f"test Training run {name}")
    labels = classes.names

    # The classes keep the run's order: they are its class IDs.
    plan = Plan(pool, {"train": [], "val": [], "test": tested}, 0, {}, classes)
    fingerprint = test_fingerprint(plan)
    if fingerprint is None:
        raise JdasError(f"the Test reserve has no usable images for {', '.join(labels)}; annotate more first")
    # A test scored by Ultralytics, before jdas scored every run (ADR 0032), or before each Label had a
    # threshold of its own (ADR 0033), is done again.
    if any(_done(t, fingerprint) for t in tests_of(record)):
        say(f"{name}: already tested on this Test reserve ({fingerprint})")
        return Tested(name, None, ALREADY_TESTED)

    try:
        with hold(run_dir / TEST_LOCK_FILENAME, command_line, "{holder}"):
            if holder_of(run_dir / LOCK_FILENAME):
                raise JdasError(f"Training run {name} is running; test it when it has finished")
            started = datetime.now()
            folder = run_dir / TESTS_DIR / f"{started:%Y%m%d-%H%M%S}-{fingerprint}"
            for n in range(2, 100):  # tested again on the same reserve within the same second
                if not folder.exists():
                    break
                folder = folder.with_name(f"{started:%Y%m%d-%H%M%S}-{fingerprint}-{n}")
            training_set = _write_test_set(plan, folder / "training_set")
            say(f"\nTesting {name} on the current Test reserve "
                f"({training_set.splits['test'].image_count} images) ...")
            evaluation = evaluate(trainer, best, training_set, "test", family, imgsz_of(record),  # as trained
                                  device_of(trainer), folder, Attach(), run_dir=run_dir, val_set=_val_set(record))
            record = read_record(run_dir) or record  # the latest, in case it changed meanwhile
            record.setdefault("tests", []).append({
                "date": started.isoformat(timespec="seconds"),
                "ended": datetime.now().isoformat(timespec="seconds"),
                "command": command_line,
                "split": "test",
                "test_fingerprint": fingerprint,
                "images": training_set.splits["test"].image_count,
                "trainer_version": evaluation.version,
                "scorer": SCORER,
                **evaluation_record(evaluation),
                "folder": str(folder),
            })
            write_record(run_dir, record)
    except LockHeld as held:
        raise JdasError(f"Training run {name} is being tested already: {held.holder.describe()}") from None
    say(format_evaluation(evaluation, best).replace(
        "on the test Split:", f"({name}) on the current Test reserve:", 1))
    return Tested(name, evaluation)


def _done(test: dict, fingerprint: str) -> bool:
    """Whether `test` is a test on the Test reserve of `fingerprint` as jdas tests now."""
    labels = test.get("labels")
    return (test.get("test_fingerprint") == fingerprint and test.get("scorer") == SCORER
            and isinstance(labels, list) and all(isinstance(row, dict) and "own" in row for row in labels))


def _val_set(record: dict) -> YoloFolder | None:
    """The run's own Training set, for its val Split; None when it is gone or unreadable."""
    folder = record.get("training_set")
    if not isinstance(folder, str):
        return None
    try:
        return check_yolo_folder(Path(folder))
    except JdasError:
        return None


def _write_test_set(plan: Plan, output: Path):
    """`plan`'s test Split as a YOLO Training set.

    Its data.yaml names the test images as train and val too, so that it is a whole
    Training set a training tool could read; nothing trains on them.
    """
    write_yolo(plan, output)
    data = output / DATA_YAML
    data.write_text("train: images/test\nval: images/test\n" + data.read_text())
    return check_yolo_folder(output)


def _busy(holder: Holder) -> JdasError:
    return JdasError(f"{holder.describe()} is training or testing, and uses the GPU; "
                     "try again when it has finished")

"""`jdas test`: score Training runs again on the current Test reserve (ADR 0023).

A run is tested once when it is trained, on the Test reserve of that moment. The
reserve grows as images are annotated, so a later run's scores are measured on a
different test Split (ADR 0008). Testing an older run again on the current reserve
makes the two comparable. Each test is added to the run's record under `tests`;
the run's own test, in `metrics`, is never changed.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from jdas.errors import JdasError
from jdas.lock import Holder, LockHeld, hold, holder_of
from jdas.pool import Pool
from jdas.project import POOL_DIR, PROJECT_FILENAME, RUNS_DIR
from jdas.structure import Plan, test_fingerprint, test_split, write_yolo
from jdas.train import (
    FAMILIES,
    LOCK_FILENAME,
    TEST_LOCK_FILENAME,
    Attach,
    Evaluation,
    Trainer,
    _evaluation,
    _write_record,
    format_evaluation,
    imgsz_of,
    read_record,
    running_in,
)
from jdas.yolo_folder import DATA_YAML, check_yolo_folder

TESTS_DIR = "tests"  # in a run's folder: one folder per test, with its Training set and Ultralytics' output


@dataclass
class Tested:
    run: str
    evaluation: Evaluation | None  # None when it was skipped
    skipped: str | None = None  # why


def test_runs(
    project: Path,
    names: list[str],
    all_runs: bool,
    trainer: Trainer,
    command_line: str,
    say: Callable[[str], None] = lambda message: print(message, file=sys.stderr),
) -> list[Tested]:
    """Test each run in `names` (or every run, with `all_runs`) on the Project's current Test reserve."""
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
    device = "0" if trainer.has_gpu() else "cpu"
    if device == "cpu":
        say("jdas: warning: no NVIDIA GPU found; testing on the CPU, which is slower")

    results = []
    for run_dir in chosen:
        if busy := running_in(runs):  # a train started meanwhile
            raise _busy(busy)
        results.append(_test_one(run_dir, pool, trainer, device, command_line, say))
    return results


def _chosen(runs: Path, names: list[str], all_runs: bool) -> list[Path]:
    if all_runs:
        if names:
            raise JdasError("name runs, or pass --all, not both")
        chosen = [r for r in sorted(runs.iterdir()) if r.is_dir() and not r.name.startswith(".")] if runs.is_dir() else []
        chosen = [r for r in chosen if (r / "weights" / "best.pt").is_file()]
        if not chosen:
            raise JdasError(f"no Training run in {runs} has a best.pt to test")
        return chosen
    if not names:
        raise JdasError("name the runs to test, or pass --all")
    chosen = []
    for name in dict.fromkeys(names):
        if "/" in name or name in ("", ".", "..") or not (runs / name).is_dir():
            raise JdasError(f"no Training run {name!r} in {runs}")
        if not (runs / name / "weights" / "best.pt").is_file():
            raise JdasError(f"Training run {name} has no weights/best.pt to test")
        chosen.append(runs / name)
    return chosen


def _test_one(run_dir: Path, pool: Pool, trainer: Trainer, device: str, command_line: str,
              say: Callable[[str], None]) -> Tested:
    name = run_dir.name
    record = read_record(run_dir)
    if record is None:
        raise JdasError(f"Training run {name} has no readable jdas_train.json")
    family = FAMILIES.get(record.get("family"))  # type: ignore[arg-type]
    if family is None:
        raise JdasError(f"Training run {name} names no Model family jdas knows ({record.get('family')!r})")
    labels = record.get("labels")
    if not isinstance(labels, list) or not labels or not all(isinstance(label, str) for label in labels):
        raise JdasError(f"Training run {name}'s record does not say which Labels it trained on")
    if missing := [label for label in labels if label not in pool.labels]:
        raise JdasError(f"Training run {name} trained on {', '.join(missing)}, which the Pool's Label set "
                        f"({', '.join(pool.labels)}) does not have")

    # The Labels keep the run's order: they are its class IDs.
    plan = Plan(pool, {"train": [], "val": [], "test": test_split(pool, labels)}, 0, {}, labels=list(labels))
    fingerprint = test_fingerprint(plan)
    if fingerprint is None:
        raise JdasError(f"the Test reserve has no usable images for {', '.join(labels)}; annotate more first")
    if any(t.get("test_fingerprint") == fingerprint and t.get("confidence") is not None for t in tests_of(record)):
        say(f"{name}: already tested on this Test reserve ({fingerprint})")
        return Tested(name, None, "already tested on this Test reserve")

    try:
        with hold(run_dir / TEST_LOCK_FILENAME, command_line, "{holder}"):
            if holder_of(run_dir / LOCK_FILENAME):
                raise JdasError(f"Training run {name} is running; test it when it has finished")
            started = datetime.now()
            folder = run_dir / TESTS_DIR / f"{started:%Y%m%d-%H%M%S}-{fingerprint}"
            training_set = _write_test_set(plan, folder / "training_set")
            say(f"\nTesting {name} on the current Test reserve "
                f"({training_set.splits['test'].image_count} images) ...")
            evaluation = _evaluation(
                "test",
                trainer.evaluate(run_dir / "weights" / "best.pt", training_set.data_yaml, "test", folder, device,
                                 family.rtdetr, imgsz_of(record), attach=Attach()),  # at the size it trained at
                training_set,
            )
            record = read_record(run_dir) or record  # the latest, in case it changed meanwhile
            record.setdefault("tests", []).append({
                "date": started.isoformat(timespec="seconds"),
                "ended": datetime.now().isoformat(timespec="seconds"),
                "command": command_line,
                "split": "test",
                "test_fingerprint": fingerprint,
                "images": training_set.splits["test"].image_count,
                "ultralytics_version": evaluation.version,
                "overall": asdict(evaluation.overall),
                "labels": [asdict(s) for s in evaluation.labels],
                "confidence": evaluation.confidence,
                "folder": str(folder),
            })
            _write_record(run_dir, record)
    except LockHeld as held:
        raise JdasError(f"Training run {name} is being tested already: {held.holder.describe()}") from None
    say(format_evaluation(evaluation, run_dir / "weights" / "best.pt").replace(
        "on the test Split:", f"({name}) on the current Test reserve:", 1))
    return Tested(name, evaluation)


def _write_test_set(plan: Plan, output: Path):
    """`plan`'s test Split as a YOLO Training set.

    Ultralytics will not read a data.yaml without train and val, so both name the test
    images too; nothing trains on them.
    """
    write_yolo(plan, output)
    data = output / DATA_YAML
    data.write_text("train: images/test\nval: images/test\n" + data.read_text())
    return check_yolo_folder(output)


def tests_of(record: dict) -> Iterator[dict]:
    """The tests `jdas test` added to a run's record, oldest first; anything malformed is left out."""
    tests = record.get("tests")
    for test in tests if isinstance(tests, list) else []:
        if isinstance(test, dict):
            yield test


def testing(run_dir: Path) -> Holder | None:
    """Who is testing the run now, if anyone."""
    return holder_of(run_dir / TEST_LOCK_FILENAME)


def _busy(holder: Holder) -> JdasError:
    return JdasError(f"{holder.describe()} is training or testing, and uses the GPU; "
                     "try again when it has finished")

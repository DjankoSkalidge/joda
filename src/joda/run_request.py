"""A Training run's request: what was asked of it, kept in its folder before it trains (ADR 0055).

A run is created as a folder whose `joda_train.json` holds its request and no `date`: it waits. Starting it
(`joda.train.start_run`) is a second step, which fills in the rest of the record. A terminal's flags and the
Dashboard's Train dialog both become a `RunRequest`, so a run is asked for in one way.
"""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from joda.classes import choose_classes, class_map
from joda.errors import JodaError
from joda.lock import hold
from joda.pool import METADATA_FILENAME, Pool
from joda.project_log import now
from joda.source_folders import BY_HAND
from joda.structure import DEFAULT_VAL, Plan, plan_training_set
from joda.training_run import (
    FAMILIES,
    LOCK_FILENAME,
    Family,
    is_waiting,
    next_run_name,
    read_record,
    resolve_model,
    run_settings,
    write_record,
)
from joda.yolo_folder import DATA_YAML

EXIT_BUSY = 75  # `joda train --run` did not start its run because another trains; the run still waits


class InvalidRequest(JodaError):
    """The request itself is wrong, whatever the Pool's images are now."""


@dataclass(frozen=True)
class RunRequest:
    """What a Training run was asked to do. None is "the default", as it is when the run starts."""

    family: str
    folder: str | None = None  # None: the Pool beside the runs folder; else a Pool or a Training set, absolute
    model: str | None = None
    val: float | None = None
    backgrounds: float | None = None
    count: int | None = None
    seed: int | None = None
    only_labels: list[str] | None = None
    without_folders: list[str] | None = None
    by_attribute: dict[str, str] = field(default_factory=dict)  # {Label: Attribute} (ADR 0050)
    class_map: dict[str, dict] | None = None  # in class-ID order (ADR 0051)
    options: dict[str, object] = field(default_factory=dict)  # the training settings it changes (ADR 0024)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, raw: object) -> RunRequest:
        """The request a record holds; InvalidRequest when it is not one this joda reads."""
        if not isinstance(raw, dict) or not isinstance(raw.get("family"), str):
            raise InvalidRequest("the run's request cannot be read: it names no Model family")
        if unknown := sorted(set(raw) - {f.name for f in fields(cls)}):
            raise InvalidRequest(f"the run's request has {', '.join(unknown)}, which this joda does not know")
        return cls(**raw)

    def tidied(self) -> RunRequest:
        """With Labels stripped, Source folders and a model file made absolute, and unset options left out.

        A request is read again later, by a process in another folder, so no path in it may be relative.
        """
        return replace(
            self,
            model=resolve_model(self.model, family_named(self.family)) if self.model else None,
            only_labels=None if self.only_labels is None else [label.strip() for label in self.only_labels],
            without_folders=None if self.without_folders is None else absolute_folders(self.without_folders),
            options={key: value for key, value in self.options.items() if value is not None},
        )


def absolute_folders(folders: list[str]) -> list[str]:
    """Source folders as typed: `by-hand` as it is, any other folder made absolute like add-to-pool's."""
    stripped = [folder.strip() for folder in folders if folder.strip()]
    return [f if f == BY_HAND else str(Path(f).expanduser().resolve()) for f in stripped]


def family_named(name: str) -> Family:
    if (family := FAMILIES.get(name)) is None:
        raise InvalidRequest(f"no Model family {name!r}; one of: {', '.join(FAMILIES)}")
    return family


def model_of(request: RunRequest) -> str:
    """The model it trains from: the one asked for, or its family's default."""
    family = family_named(request.family)
    return resolve_model(request.model or family.default_model, family)


def settings_of(request: RunRequest, model: str) -> dict:
    """What it trains with: its family's settings with its options over them."""
    try:
        return run_settings(family_named(request.family), request.options, model)
    except ValueError as e:
        raise InvalidRequest(str(e)) from None


def check_request(request: RunRequest, pool_dir: Path) -> RunRequest:
    """`request` tidied, refused as starting it would be when that can be told before dividing the Pool.

    InvalidRequest when the request is wrong; another JodaError when the Pool's Boxes do not allow it now.
    """
    only, without = request.only_labels, request.without_folders
    if only is not None and (not only or any(not label.strip() or "," in label for label in only)):
        raise InvalidRequest("--only-labels needs one or more Label names, without commas")
    if without is not None and (not without or any(not f.strip() or "," in f for f in without)):
        raise InvalidRequest("--without-folders needs one or more Source folders, without commas")
    if request.class_map is not None and (only is not None or request.by_attribute):
        raise InvalidRequest("a Class map names the classes and their Labels; send it without only_labels or "
                             "by_attribute")
    try:
        request = request.tidied()
        settings_of(request, model_of(request))
    except InvalidRequest:
        raise
    except JodaError as e:  # no such model file
        raise InvalidRequest(str(e)) from None
    if request.by_attribute or request.class_map is not None:
        pool = Pool.open(pool_dir)
        trained = [label for label in pool.labels if request.only_labels is None or label in request.only_labels]
        try:
            if request.class_map is not None:
                classes = class_map(request.class_map, pool)
                request = replace(request, class_map=classes.as_map())
            else:
                classes = choose_classes(pool, trained, request.by_attribute)
        except JodaError as e:
            raise InvalidRequest(str(e)) from None
        classes.check_sorted(pool, pool.images(), "train by it")
    return request


def is_pool(folder: Path) -> bool:
    """Whether `folder` is a Pool; False for a Training set, refused when it is neither or both."""
    pool, training_set = (folder / METADATA_FILENAME).is_file(), (folder / DATA_YAML).is_file()
    if pool and training_set:
        raise JodaError(f"{folder} holds both {METADATA_FILENAME} and {DATA_YAML}; "
                        "is it a Pool or a Training set? Keep one of them")
    if folder.is_dir() and not pool and not training_set:
        raise JodaError(f"{folder} is neither a Pool (it has no {METADATA_FILENAME}; run 'joda annotate' "
                        f"on it first) nor a Training set (it has no {DATA_YAML})")
    return pool


def plan_of(request: RunRequest, pool: Pool) -> Plan:
    """The division of `pool` into Splits the request asks for, with the Pool as it is now."""
    return plan_training_set(
        pool,
        val=DEFAULT_VAL if request.val is None else request.val,
        backgrounds=request.backgrounds,
        seed=request.seed,
        count=request.count,
        only_labels=request.only_labels,
        without_folders=request.without_folders,
        by=request.by_attribute or None,
        classes=class_map(request.class_map, pool) if request.class_map is not None else None,
    )


# --- the run's folder, before it trains -------------------------------------------------------------


def new_record(request: RunRequest, note: str | None) -> dict:
    """The record of a run that has not started: every key is there, for starting and training to fill in."""
    return {
        "request": request.to_json(),  # what was asked; never changed once the run has started (ADR 0055)
        "queued": now(),  # when the run was created
        "refused": None,  # why it could not start, when its turn came; None while it waits
        "date": None,  # when it started: None says that it waits
        "ended": None,  # when train ended, however it ended
        "command": None,  # what ran it
        "note": note,  # why the run was made; no other file knows
        "family": request.family,
        "trainer": family_named(request.family).trainer,
        "model": model_of(request),  # a name such as yolo26m.pt, or a file
        "pretrained": None,  # the weights file it started from (for a name, in the Weights cache)
        "pretrained_sha256": None,  # which weights those were: a name can be re-released (ADR 0018)
        "pool": None,
        "training_set": None,
        "labels": None,  # what it trains on, by class ID
        # What each class is, when some Label is trained by an Attribute (ADR 0050); None: each is a Label.
        "classes": None,
        "without_folders": None,  # the Source folders left out of train and val (ADR 0028)
        "structure_seed": None,
        "test_fingerprint": None,  # compare test scores only when this matches (ADR 0008)
        "reserve_draw": None,  # the Reserve draw it trains under; None: not recorded, so draw 1 (ADR 0035)
        "settings": None,  # what it trained with; imgsz is also what it is tested at
        "interrupted": False,  # stopped while training
        "stopped_during": None,  # or "test", "export": stopped after training, before that step was done
        "trainer_version": None,  # the training tool's
        "metrics": None,
        "onnx": None,
        "error": None,  # why the run failed, when it did
    }


def run_folder(runs: Path, name: str | None, model: str) -> Path:
    """Where a new run goes: `name`, or the next numbered name; refused when it is taken or no folder name."""
    name = name or next_run_name(runs, model)
    if "/" in name or name in ("", ".", ".."):
        raise InvalidRequest(f"--name {name!r} must be a plain folder name")
    if (runs / name).exists():
        raise _taken(runs / name)
    return runs / name


def claim_folder(run_dir: Path) -> None:
    """Make the run's folder, which is what takes its name."""
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        run_dir.mkdir()
    except FileExistsError:
        raise _taken(run_dir) from None


def _taken(run_dir: Path) -> JodaError:
    return InvalidRequest(f"{run_dir} already exists; choose another --name, or delete it")


def create_run(runs: Path, name: str | None, request: RunRequest, note: str | None) -> Path:
    """Make a run that waits: its folder, and the record that says what was asked. Returns the folder."""
    run_dir = run_folder(runs, name, model_of(request))
    record = new_record(request, note)
    claim_folder(run_dir)
    try:
        write_record(run_dir, record)
    except OSError:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    return run_dir


@contextmanager
def _held_waiting(run_dir: Path, command: str) -> Iterator[dict]:
    """Hold a waiting run's lock, with its record as it is under the lock; refused when it waits no more."""
    gone = f"Training run {run_dir.name} does not wait any more; it may have started already"
    if not run_dir.is_dir():
        raise JodaError(gone)
    with hold(run_dir / LOCK_FILENAME, command, f"Training run {run_dir.name} is being started ({{holder}})"):
        record = read_record(run_dir)
        if record is None or not is_waiting(record):
            raise JodaError(gone)
        yield record


def set_refused(run_dir: Path, reason: str | None) -> None:
    """Record why a waiting run could not start, or None to let it wait again.

    The run's lock is held, so a run started just then keeps the record it writes. LockHeld when it is.
    """
    with _held_waiting(run_dir, "joda serve: queue") as record:
        write_record(run_dir, {**record, "refused": reason})


def discard_waiting(run_dir: Path) -> None:
    """Delete a run that never started, folder and all. LockHeld when it is being started."""
    with _held_waiting(run_dir, "joda serve: remove"):
        hidden = hide_run(run_dir)
    shutil.rmtree(hidden)


def hide_run(run_dir: Path) -> Path:
    """Rename a run's folder to a hidden name, which no reader lists, so nobody sees half a run being deleted.

    Called holding the run's lock, so train cannot be running in it.
    """
    hidden = run_dir.with_name(f".deleting-{run_dir.name}-{uuid.uuid4().hex[:8]}")
    run_dir.rename(hidden)
    return hidden

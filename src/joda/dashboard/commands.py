"""Starting joda commands from the Dashboard, stopping Training runs, and the folder dialog (ADR 0015).

The page sends typed fields; this module turns them into an argument list for
`python -m joda`, never a shell line. Options are passed as `--name=value` and
positionals after `--`, so no value can be read as another option. Each command
runs in a session of its own, with its output in files, and is kept track of in
memory only: everything that lasts is in the Project's files.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from joda.dashboard.models import (
    AddToPoolRequest,
    AnnotateRequest,
    AnnotatingRequest,
    Command,
    CommandDetail,
    CommandName,
    InspectRequest,
    QuantizeRequest,
    ReshufflePreview,
    ReshuffleRequest,
    AttributeRequest,
    ClassBoxes,
    ClassMap,
    ClassMapPreview,
    SortBoxesCommandRequest,
    TrainRequest,
    UnheldBoxes,
    class_map_json,
)
from joda.dashboard.reading import run_tests, trained_from_pool
from joda.errors import JodaError
from joda.annotate_setup import AnnotateOptions
from joda.annotate_setup import annotate_args as annotate_command_args
from joda.inspect_setup import InspectOptions
from joda.lock import POOL_LOCK_FILENAME, LockHeld, hold, hold_pool, holder_of
from joda.media import SOURCE_IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from joda.pool import Pool
from joda.project_layout import POOL_DIR, RUNS_DIR
from joda.project_log import append_run_event, now
from joda.quantize import int8_refusal
from joda.sorting import sort_boxes_args as sort_command_args
from joda.attribute_changes import ASKS, AttributeChange, log_attribute
from joda.atomic import atomic_replace
from joda.classes import choose_classes, class_map
from joda.device.serve import LINK_PREFIX
from joda.reshuffle import scored_runs
from joda.training_run import (
    FAMILIES,
    LOCK_FILENAME,
    MODEL_FILENAME,
    MODELS_DIR,
    OPTIONS,
    TEST_LOCK_FILENAME,
    best_weights,
    check_option,
    next_run_name,
    read_record,
    family_of,
    reserve_draw_of,
    resolve_model,
    run_settings,
    run_state,
    running_in,
)
from joda.yolo_folder import check_yolo_folder

JODA = [sys.executable, "-m", "joda"]
PICK_FOLDER = [sys.executable, "-m", "joda.dashboard.pick_folder"]
_TAIL_BYTES = 64 * 1024
CLASS_MAPS_DIR = "class_maps"  # in the Project: the Class map each run started here trains on (ADR 0051)


class Refused(JodaError):
    """The request is fine, but the Project's state does not allow it now (409)."""


class BadRequest(JodaError):
    """The request itself is wrong, e.g. a path that is not a folder (422)."""


def windows_unavailable() -> str | None:
    """Why annotate, inspect and the folder dialog cannot open here, or None when they can."""
    if sys.platform == "darwin":
        return None
    if sys.platform.startswith(("linux", "freebsd", "openbsd", "netbsd")):
        if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
            return None
        return ("no display: joda serve was started without DISPLAY or WAYLAND_DISPLAY (over SSH, or as "
                "a service), so annotate, inspect and the folder dialog cannot open; start it from a desktop terminal")
    return f"windows cannot open on {sys.platform}"


_CHECK = object()


@dataclass
class _Started:
    record: Command
    process: subprocess.Popen
    stdout: Path
    stderr: Path
    cleanup: Path | None = None  # a folder removed once the command has ended (an upload)


class Commands:
    """The commands this server started. `program` is what `joda` is run as (a fake in the tests)."""

    def __init__(self, program: list[str] = JODA, picker: list[str] = PICK_FOLDER, windows: object = _CHECK):
        self._program = list(program)
        self._picker = list(picker)
        self.windows_reason: str | None = windows_unavailable() if windows is _CHECK else windows  # type: ignore[assignment]
        self._folder = tempfile.TemporaryDirectory(prefix="joda-serve-")
        self._lock = threading.Lock()
        self._picking = threading.Lock()
        self._numbers = itertools.count(1)
        self._uploads = itertools.count(1)  # apart from the commands' ids, so those run 1, 2, 3, ...
        self._started: dict[str, _Started] = {}

    def start(self, command: CommandName, args: list[str], run: str | None = None,
              window: bool = False, cleanup: Path | None = None) -> Command:
        """Start `joda COMMAND ARGS`; `window` when it opens one, so it needs a display.

        `cleanup` is a folder to remove once the command has ended, such as an upload's.
        """
        if window and self.windows_reason:
            raise Refused(self.windows_reason)
        with self._lock:
            id = f"{next(self._numbers)}"
        folder = Path(self._folder.name)
        stdout, stderr = folder / f"{id}.out", folder / f"{id}.err"
        with open(stdout, "wb") as out, open(stderr, "wb") as err:
            process = subprocess.Popen(
                [*self._program, command, *args],
                stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                start_new_session=True,  # its own process group: Ctrl+C on joda serve does not reach it
                env={**os.environ, "PYTHONUNBUFFERED": "1"},  # its output reaches the files as it is printed
            )
        record = Command(id=id, command=command, args=args, started=_now(), ended=None, exit_code=None,
                         run=run, marked=None)
        started = _Started(record, process, stdout, stderr, cleanup)
        with self._lock:
            self._started[id] = started
        threading.Thread(target=self._wait, args=(started,), daemon=True, name=f"joda-command-{id}").start()
        return record

    def _wait(self, started: _Started) -> None:
        code = started.process.wait()
        if started.cleanup is not None:
            shutil.rmtree(started.cleanup, ignore_errors=True)
        marked = None
        if started.record.command == "inspect" and code == 0:
            marked = [line for line in _read(started.stdout).splitlines() if line.strip()]
        with self._lock:
            started.record = started.record.model_copy(update={"ended": _now(), "exit_code": code, "marked": marked})

    def list(self) -> list[Command]:
        with self._lock:
            return [s.record for s in self._started.values()]

    def record(self, id: str) -> Command | None:
        """A command's record without its output, or None when it was not started here."""
        with self._lock:
            started = self._started.get(id)
            return started.record if started else None

    def last_error(self, id: str) -> str | None:
        """The last line a command printed on stderr, such as train's reason for refusing; None for none."""
        with self._lock:
            started = self._started.get(id)
        lines = _read(started.stderr).strip().splitlines() if started else []
        return lines[-1].strip() if lines else None

    def get(self, id: str) -> CommandDetail | None:
        with self._lock:
            started = self._started.get(id)
        if started is None:
            return None
        link = None
        if serves_a_page(started.record) and started.record.exit_code is None:
            link = remote_link(_read(started.stdout))
        return CommandDetail(**started.record.model_dump(), stdout=_tail(started.stdout), stderr=_tail(started.stderr),
                             link=link, link_qr=qr_data_uri(link) if link else None)

    def stop(self, id: str) -> None:
        """End a running annotate --remote or sort-boxes, as Ctrl+C does in a terminal (ADR 0036, 0050).

        Annotate drops unsaved Boxes; sort-boxes has saved every decision already.
        """
        with self._lock:
            started = self._started.get(id)
        if started is None:
            raise Refused(f"no command {id} was started here")
        if not serves_a_page(started.record):
            raise Refused("only annotate on another device, and sort-boxes, can be stopped here; close the window "
                          "to end annotate")
        what = started.record.command
        if started.record.exit_code is not None or started.process.poll() is not None:
            raise Refused(f"{what} has ended already")
        try:
            os.killpg(started.process.pid, signal.SIGINT)  # its own group (start_new_session)
        except ProcessLookupError:
            raise Refused(f"{what} has ended already") from None

    def wait(self, id: str, timeout: float | None = None) -> Command:
        """Wait for a command to end (for the tests)."""
        with self._lock:
            started = self._started[id]
        started.process.wait(timeout)
        while True:
            with self._lock:
                if started.record.exit_code is not None:
                    return started.record
            threading.Event().wait(0.01)

    def upload_folder(self) -> Path:
        """A new, empty folder for one upload, among the server's own files (ADR 0019)."""
        with self._lock:
            number = next(self._uploads)
        folder = Path(self._folder.name) / f"upload-{number}"
        folder.mkdir()
        return folder

    def pick_folder(self, title: str | None, start: str | None) -> str | None:
        """Open the system's folder dialog; the chosen folder's absolute path, or None when cancelled."""
        if self.windows_reason:
            raise Refused(self.windows_reason)
        if not self._picking.acquire(blocking=False):
            raise Refused("a folder dialog is open already; choose a folder there first")
        try:
            args = [f"--title={title}"] if title else []
            if start:
                args.append(f"--start={start}")
            result = subprocess.run([*self._picker, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True)
        finally:
            self._picking.release()
        if result.returncode != 0:
            raise JodaError(f"the folder dialog failed: {result.stderr.strip() or f'exit code {result.returncode}'}")
        return result.stdout.strip() or None

    def close(self) -> None:
        """Remove the output files; commands still running keep running."""
        self._folder.cleanup()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _tail(path: Path) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - _TAIL_BYTES))
            data = f.read()
    except OSError:
        return ""
    text = data.decode("utf-8", errors="replace")
    if size > _TAIL_BYTES:
        text = text[text.find("\n") + 1:]  # from the first whole line
    return text


# --- the argument lists -----------------------------------------------------------------


def _opt(name: str, value: object) -> list[str]:
    return [] if value is None else [f"--{name}={value}"]


def _folder(path: str, what: str) -> Path:
    folder = Path(path).expanduser()
    if not folder.is_absolute():
        raise BadRequest(f"{what} {path!r} must be an absolute path")
    if not folder.is_dir():
        raise BadRequest(f"{what} {folder} is not a folder")
    return folder


def check_pool_free(project: Path) -> None:
    """Refuse at once when another command has the Pool open; the command itself would too (ADR 0014)."""
    holder = holder_of(project / POOL_DIR / POOL_LOCK_FILENAME)
    if holder:
        raise Refused(f"the Pool is open in {holder.describe()}; wait for it to finish, or close it")


def add_to_pool_args(project: Path, request: AddToPoolRequest) -> list[str]:
    source = _folder(request.source, "the source folder")
    args = [
        f"--count={request.count}",
        *_opt("types", request.types.value if request.types else None),
        *_opt("share-type", request.share_type.value if request.share_type else None),
        *_opt("seed", request.seed),
        *_opt("min-size", request.min_size),
        *_opt("filter-blur", request.filter_blur),
        *_opt("frame-gap", request.frame_gap),
        *_opt("max-frames-per-video", request.max_frames_per_video),
    ]
    args += [f"--ignore={pattern}" for pattern in request.ignore]
    args += [f"--ignore-folder={pattern}" for pattern in request.ignore_folder]
    return [*args, "--", str(source), str(project / POOL_DIR)]


UPLOAD_EXTENSIONS = SOURCE_IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def upload_name(filename: str) -> str:
    """The name an uploaded file is saved under: its own, if it is a plain photo or video name."""
    name = filename.strip()
    if (not name or name in (".", "..") or name.startswith(".") or "/" in name or "\\" in name
            or any(ord(c) < 32 or ord(c) == 127 for c in name)):
        raise BadRequest(f"not a file name: {filename!r}")
    if Path(name).suffix.lower() not in UPLOAD_EXTENSIONS:
        raise BadRequest(f"{name} is not a photo or video joda can read ({', '.join(sorted(UPLOAD_EXTENSIONS))})")
    return name


def upload_args(project: Path, file: Path) -> list[str]:
    """add-to-pool of one uploaded file: one picture, with `upload:<name>` in the Manifest (ADR 0019)."""
    return ["--count=1", f"--recorded-source=upload:{file.name}", "--", str(file), str(project / POOL_DIR)]


def annotate_options(labels: list[str], request: AnnotatingRequest,
                     suggest_from: Path | None = None) -> AnnotateOptions:
    """What `joda annotate` would be given; refused at once as it would refuse it.

    `labels` is the Pool's Label set now; Add Label passes it with the new Labels at the end.
    `suggest_from` is the folder of the Training run `request.suggest_from` names (ADR 0045).
    """
    new = [label.strip() for label in request.add_labels]
    for label in new:
        if not label or "," in label:
            raise BadRequest(f"a Label must be a non-empty name without commas, not {label!r}")
        if label in labels:
            raise BadRequest(f"{label!r} is in the Label set already")
    if len(set(new)) != len(new):
        raise BadRequest("the same new Label is given twice")
    if bad := [name for name in request.redo if not name or name.startswith("-")]:
        raise BadRequest(f"not an image name: {bad[0]!r}")
    if unknown := [label for label in request.only_labels if label not in [*labels, *new]]:
        raise BadRequest(f"not in the Label set: {', '.join(map(repr, unknown))}")
    return AnnotateOptions(
        labels=[*labels, *new] if new else None, redo=request.redo or None, only=request.only_labels or None,
        suggest_from=None if suggest_from is None else run_onnx(suggest_from, "suggest Boxes"),
    )


def annotate_args(project: Path, labels: list[str], request: AnnotateRequest,
                  suggest_from: Path | None = None) -> list[str]:
    """`joda annotate`: with `remote`, on another device (ADR 0036); without, its Tk window on this
    computer, for those who prefer windows (ADR 0047). Refused at once as it would be.

    Annotating over the Dashboard is held by joda serve itself (joda.dashboard.annotating), not a command.
    """
    options = annotate_options(labels, request, suggest_from)
    return annotate_command_args(project / POOL_DIR, options, remote=request.remote)


def serves_a_page(record: Command) -> bool:
    """annotate --remote or sort-boxes --remote: a command that prints a link to its page and stops on SIGINT."""
    return record.command in ("annotate", "sort-boxes") and "--remote" in record.args


def sort_boxes_args(project: Path, request: SortBoxesCommandRequest) -> list[str]:
    """`joda sort-boxes`: on another device (`remote`) or in its Tk window (ADR 0050, ADR 0047); refused at once
    as it would be.

    Sorting over the Dashboard is held by joda serve itself (joda.dashboard.sorting), not a command.
    """
    pool = Pool.open(project / POOL_DIR)
    try:
        pool.attribute(request.label, request.attribute)
    except JodaError as e:
        raise BadRequest(str(e)) from None
    if not pool.unset(request.label, request.attribute):
        raise Refused(f"every {request.label} Box has its {request.attribute} set already; nothing to sort")
    return sort_command_args(project / POOL_DIR, request.label, request.attribute, remote=request.remote)


# Who holds the Pool's lock while the Dashboard changes an Attribute, as other commands show it.
ATTRIBUTE_HOLDER = "an Attribute change in the Dashboard (joda serve)"


def change_attribute(project: Path, request: AttributeRequest) -> int:
    """Change a Label's Attribute as `joda attribute` would, held by joda serve itself; the Boxes it changed.

    The page asks before removing a Choice or deleting an Attribute, with the counts it shows (ADR 0050).
    """
    change = AttributeChange(request.action, request.label, request.attribute, [c.strip() for c in request.choices],
                             request.choice, request.to)
    folder = project / POOL_DIR
    try:
        with hold_pool(folder, ATTRIBUTE_HOLDER):
            started = now()
            try:
                boxes = change.apply(Pool.open(folder))
            except JodaError as e:
                raise BadRequest(str(e)) from None
            asks = ["-y"] if change.action in ASKS else []
            command = shlex.join(["joda", "attribute", *change.args(), *asks, "--", str(folder)])
            log_attribute(folder, started, command, change, boxes, dashboard=True)
    except LockHeld as e:
        raise Refused(str(e)) from None
    return boxes


def remote_link(stdout: str) -> str | None:
    """The link annotate --remote printed (ADR 0036), or None before it has."""
    for line in stdout.splitlines():
        if line.startswith(LINK_PREFIX):
            return line[len(LINK_PREFIX):].strip() or None
    return None


def qr_data_uri(text: str) -> str | None:
    """`text` as a QR code, an SVG data URI; None without segno."""
    try:
        import segno
    except ImportError:
        return None
    return segno.make(text, error="m").svg_data_uri(scale=6, border=2, dark="#000", light="#fff")


def train_args(project: Path, request: TrainRequest, taken: Collection[str] = (),
               wait: bool = False) -> tuple[list[str], str]:
    """The arguments and the run's name: chosen here when not given, so the run is known before it starts.

    `taken` are the queued runs' names, which no other run may have; `wait` is for a run that is queued,
    so another run training now does not refuse it (ADR 0052).
    """
    family = FAMILIES.get(request.family)
    if family is None:
        raise BadRequest(f"no Model family {request.family!r}; one of: {', '.join(FAMILIES)}")
    runs = project / RUNS_DIR
    if not wait and (holder := running_in(runs)):
        raise Refused(f"another Training run is training or being tested in {runs}: {holder.describe()}; "
                      "wait for it to finish, or stop it")
    try:
        model = resolve_model(request.model or family.default_model, family)
    except JodaError as e:
        raise BadRequest(str(e)) from None
    name = request.name or next_run_name(runs, model, taken)
    if "/" in name or name in ("", ".", ".."):
        raise BadRequest(f"the run's name {name!r} must be a plain folder name")
    if (runs / name).exists():
        raise BadRequest(f"there is a Training run {name!r} already; choose another name")
    if name in taken:
        raise BadRequest(f"a queued Training run is named {name!r} already; choose another name")
    only = request.only_labels
    if only is not None and (not only or any(not label or "," in label for label in only)):
        raise BadRequest("--only-labels needs one or more Label names, without commas")
    without = request.without_folders
    if without is not None and (not without or any(not f.strip() or "," in f for f in without)):
        raise BadRequest("--without-folders needs one or more Source folders, without commas")
    if request.by_attribute:  # as train --classes checks them, before anything starts (ADR 0050)
        pool = Pool.open(project / POOL_DIR)
        trained = [label for label in pool.labels if only is None or label in only]
        try:
            classes = choose_classes(pool, trained, request.by_attribute)
        except JodaError as e:
            raise BadRequest(str(e)) from None
        try:
            classes.check_sorted(pool, pool.images(), "train by it")
        except JodaError as e:
            raise Refused(str(e)) from None
    map_file = None
    if request.class_map is not None:
        if only is not None or request.by_attribute:
            raise BadRequest("a Class map names the classes and their Labels; send it without only_labels or "
                             "by_attribute")
        _check_class_map(project, request.class_map)
        map_file = project / CLASS_MAPS_DIR / f"{name}.json"
    try:  # checked as train will, so a bad value is refused before anything starts
        run_settings(family, request.options, model)
    except ValueError as e:
        raise BadRequest(str(e)) from None
    options = [  # in the table's order, with the flag train takes
        arg for option in OPTIONS if option.key in request.options
        for arg in _opt(option.key.replace("_", "-"), check_option(option.key, request.options[option.key]))
    ]
    args = [
        family.name,
        *_opt("model", request.model),
        f"--name={name}",
        *_opt("note", request.note),
        *_opt("val", request.val),
        *_opt("backgrounds", request.backgrounds),
        *_opt("count", request.count),
        *_opt("seed", request.seed),
        *_opt("only-labels", ",".join(only) if only is not None else None),
        *_opt("without-folders", ",".join(without) if without is not None else None),
        *_opt("classes", ",".join(f"{label}:{attribute}" for label, attribute in request.by_attribute.items())
              if request.by_attribute else None),
        *_opt("classes-file", str(map_file) if map_file else None),
        *options,
        "-y",  # nobody is at a terminal to answer (ADR 0013)
        "--", str(project),
    ]
    if map_file is not None and request.class_map is not None:  # last: nothing is written for a refused run
        map_file.parent.mkdir(exist_ok=True)
        with atomic_replace(map_file) as tmp:
            tmp.write_text(json.dumps(class_map_json(request.class_map), indent=2) + "\n")
    return args, name


def _check_class_map(project: Path, classes: ClassMap) -> None:
    """Refuse a Class map as train would, before anything starts: 400 for the map, 409 for the Pool's Boxes."""
    pool = Pool.open(project / POOL_DIR)
    try:
        chosen = class_map(class_map_json(classes), pool)
    except JodaError as e:
        raise BadRequest(str(e)) from None
    try:
        chosen.check_sorted(pool, pool.images(), "train by it")
    except JodaError as e:
        raise Refused(str(e)) from None


def class_map_preview(project: Path, classes: ClassMap) -> ClassMapPreview:
    """What `classes` makes of the Pool's Boxes now: each class's Boxes, and those in no class (ADR 0051)."""
    pool = Pool.open(project / POOL_DIR)
    try:
        chosen = class_map(class_map_json(classes), pool)
    except JodaError as e:
        return ClassMapPreview(problem=str(e), classes=[], unheld=[])
    counts, unheld = chosen.held(pool, pool.images())
    return ClassMapPreview(
        problem=None,
        classes=[ClassBoxes(name=c.name, label=c.label, boxes=counts[c.name]) for c in chosen.classes],
        unheld=[UnheldBoxes(label=group.label, values=dict(group.values), boxes=group.boxes) for group in unheld],
    )


def test_args(project: Path, run_dirs: list[Path]) -> list[str]:
    """`joda test PROJECT RUN ...`; refused at once while anything trains or tests, as the command would."""
    runs = project / RUNS_DIR
    if holder := running_in(runs):
        raise Refused(f"{holder.describe()} is training or testing, and uses the GPU; try again when it has finished")
    draw = Pool.open(project / POOL_DIR).reserve_draw
    for run_dir in run_dirs:
        if (trained := reserve_draw_of(read_record(run_dir))) < draw:
            raise Refused(f"Training run {run_dir.name} was trained under Reserve draw {trained}, before the Test "
                          "reserve was reshuffled: it learned from some of the images reserved now (ADR 0035)")
    bests = {r: best_weights(r, (read_record(r) or {}).get("family")) for r in run_dirs}
    if missing := [f"no weights/{best.name} to test in {r.name}" for r, best in bests.items() if not best.is_file()]:
        raise BadRequest("; ".join(missing))
    return ["--", str(project), *dict.fromkeys(r.name for r in run_dirs)]


def reshuffle_preview(project: Path, request: ReshuffleRequest) -> ReshufflePreview:
    """What `joda reshuffle` would do now with `request`'s settings, without drawing it (ADR 0035)."""
    _check_reshuffle_allowed(project)
    pool = Pool.open(project / POOL_DIR)
    try:
        plan = pool.plan_reshuffle(request.fraction, request.background_ratio)
    except JodaError as e:
        raise Refused(str(e)) from None
    return ReshufflePreview(
        draw=plan.draw, fraction=plan.fraction, background_ratio=plan.background_ratio, into=plan.moved_in,
        into_with_boxes=sum(1 for name in plan.reserved if pool.annotation(name)), out_of=plan.moved_out,
        scored_runs=scored_runs(project / RUNS_DIR, pool.reserve_draw), warnings=plan.warnings,
    )


def reshuffle_args(project: Path, request: ReshuffleRequest) -> list[str]:
    """`joda reshuffle -y PROJECT`: the page has asked twice already, so the command does not ask (ADR 0035)."""
    _check_reshuffle_allowed(project)
    settings = [*_opt("reserve", request.fraction), *_opt("reserve-backgrounds", request.background_ratio)]
    return [*settings, "-y", "--", str(project)]


def _check_reshuffle_allowed(project: Path) -> None:
    """Refuse at once what `joda reshuffle` would refuse: the Pool open elsewhere, or a run training or testing."""
    check_pool_free(project)
    if holder := running_in(project / RUNS_DIR):
        raise Refused(f"{holder.describe()} is training or testing, with a Training set built from the Test reserve "
                      "a Reshuffle replaces; reshuffle when it has finished")


def quantize_args(project: Path, run_dir: Path, request: QuantizeRequest) -> list[str]:
    """`joda quantize PROJECT RUN`; refused at once while anything trains or tests, and INT8 for a run that is not
    YOLO, as the command would (ADR 0048, 0054)."""
    if holder := running_in(project / RUNS_DIR):
        raise Refused(f"{holder.describe()} is training, testing or quantizing, and uses the GPU; "
                      "try again when it has finished")
    run_onnx(run_dir, "quantize")
    if request.precision == "int8":
        if refusal := int8_refusal(run_dir.name, family_of(read_record(run_dir))):
            raise Refused(refusal)
    return ["--precision", request.precision, "--", str(project), run_dir.name]


def quantized_onnx(run_dir: Path, precision: str) -> Path:
    """The run's Quantized model of `precision` (ADR 0048); refused when it has none."""
    model = run_dir / MODELS_DIR / precision / MODEL_FILENAME
    if not model.is_file():
        raise Refused(f"Training run {run_dir.name} has no {precision.upper()} model; quantize it first")
    return model


def inspect_options(project: Path, run_dir: Path, request: InspectRequest) -> InspectOptions:
    """What to inspect with a Training run's model, as `joda inspect` would be given it."""
    onnx = quantized_onnx(run_dir, request.precision) if request.precision else run_onnx(run_dir, "inspect")
    record = read_record(run_dir) or {}
    status: list[str] = []
    if request.on == "test":
        folder = _test_images(run_dir.name, record)
    elif request.on == "test_reserve":
        folder = project / POOL_DIR
        if not trained_from_pool(record, folder):
            raise Refused(f"Training run {run_dir.name} was not trained from this Project's Pool, so it has no "
                          "Test reserve to inspect now; inspect its test Split instead")
    elif request.on == "pool":
        folder = project / POOL_DIR
        status = list(request.status)
    else:
        if not request.folder:
            raise BadRequest("inspecting a folder needs the folder")
        folder = _folder(request.folder, "the folder")
    return InspectOptions(model=onnx, folder=folder, min_confidence=request.min_confidence, status=status,
                          test_reserve=request.on == "test_reserve", mistakes=request.mistakes,
                          start_from=(request.start_from or "").strip() or None)


def run_onnx(run_dir: Path, to: str) -> Path:
    """The run's ONNX model, which inspect and annotate's Suggestions need; refused when it has none."""
    onnx = (read_record(run_dir) or {}).get("onnx")
    if not isinstance(onnx, str) or not Path(onnx).is_file():
        raise Refused(f"Training run {run_dir.name} has no ONNX model to {to} with; "
                      "only runs exported to ONNX have one")
    return Path(onnx)


def inspect_args(project: Path, run_dir: Path, request: InspectRequest) -> list[str]:
    """`joda inspect`'s arguments for the window."""
    options = inspect_options(project, run_dir, request)
    args = [*_opt("min-confidence", options.min_confidence)]
    if options.test_reserve:
        args.append("--test-reserve")
    if options.status:
        args += ["--status", *options.status]
    if options.mistakes:
        args.append("--mistakes")
    if options.start_from:
        args += ["--start-from", options.start_from]
    return [*args, "--", str(options.model), str(options.folder)]


def _test_images(run: str, record: dict) -> Path:
    """The images of the run's test Split, or of val when its Training set has no test Split."""
    training_set = record.get("training_set")
    if not isinstance(training_set, str):
        raise Refused(f"Training run {run} does not record its Training set")
    try:
        folder = check_yolo_folder(Path(training_set))
    except JodaError as e:
        raise Refused(f"the Training set of run {run} cannot be read: {e}") from None
    split = folder.splits.get("test") or folder.splits.get("val")
    if split is None:
        raise Refused(f"the Training set of run {run} has neither a test nor a val Split")
    return split.images


# --- stopping a Training run (ADR 0013, 0015) ---------------------------------------------


def stop_run(run_dir: Path, mode: str) -> None:
    """Stop a running Training run: `test` (SIGINT to its group) or `skip-test` (SIGTERM to train)."""
    holder = holder_of(run_dir / LOCK_FILENAME)
    if holder is None or holder.pid is None:
        raise Refused(f"Training run {run_dir.name} is not running")
    pid = holder.pid
    if not is_joda_train(command_line_of(pid)):
        # A pid in a lock file can be stale: the train process died while Ultralytics runs on, and
        # the pid was given to another process since.
        raise Refused(f"the process holding run {run_dir.name}'s lock (pid {pid}) is no longer a joda train; "
                      "stop its Ultralytics process where it runs")
    try:
        if mode == "test":
            if os.getpgid(pid) != pid:
                raise Refused(f"Training run {run_dir.name} was started in a terminal: stop and test it with "
                              "Ctrl+C there, or stop it without testing here")
            os.killpg(pid, signal.SIGINT)
        else:
            os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        raise Refused(f"Training run {run_dir.name} has just ended") from None


# --- deleting a Training run (ADR 0020) ----------------------------------------------------


def delete_run(run_dir: Path) -> None:
    """Delete a Training run's folder for good, unless it is running (ADR 0020).

    The run's own lock is held while the folder is renamed to a hidden name, which
    no reader lists, so train cannot be running in it and no reader sees half a run;
    the hidden folder is then deleted. A Training set outside the folder is left alone.
    The Project log keeps a line saying what the run was (ADR 0038).
    """
    hidden = run_dir.with_name(f".deleting-{run_dir.name}-{uuid.uuid4().hex[:8]}")
    started = now()
    record = read_record(run_dir)
    event = _deleted_event(record, run_state(run_dir, record).value)  # before the lock below is ours
    try:
        with hold(run_dir / LOCK_FILENAME, "joda serve: delete",
                  f"Training run {run_dir.name} is running ({{holder}}); stop it first"), \
                hold(run_dir / TEST_LOCK_FILENAME, "joda serve: delete",
                     f"Training run {run_dir.name} is being tested ({{holder}}); wait for it to finish"):
            run_dir.rename(hidden)
    except LockHeld as held:
        raise Refused(str(held)) from None
    append_run_event(run_dir, {**event, "started": started, "ended": now()})  # it is gone from the list now
    try:
        shutil.rmtree(hidden)
    except OSError as error:
        raise JodaError(f"Training run {run_dir.name} is gone from the list, but {hidden} could not be "
                        f"deleted entirely: {error}") from None


def _deleted_event(record: dict | None, state: str) -> dict:
    """What the Project log keeps of a deleted run: what it was, when it trained, and its newest score."""
    record = record or {}
    tests = run_tests(record)
    text = {key: value if isinstance(value, str) else None
            for key in ("family", "model", "note", "date") for value in [record.get(key)]}
    return {"event": "delete-run", "command": None, "family": text["family"], "model": text["model"],
            "note": text["note"], "trained": text["date"], "state": state,
            "map50_95": tests[-1].scores.map50_95 if tests else None}


def command_line_of(pid: int) -> list[str]:
    """A process's arguments, or [] when it is gone or cannot be read."""
    proc = Path(f"/proc/{pid}/cmdline")
    if proc.parent.is_dir():
        try:
            return [arg.decode(errors="replace") for arg in proc.read_bytes().split(b"\0") if arg]
        except OSError:
            return []
    try:  # macOS: no /proc. ps does not quote, but splitting on spaces keeps "joda" and "train" apart.
        result = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True)
    except OSError:
        return []
    return result.stdout.split() if result.returncode == 0 else []


def is_joda_train(args: list[str]) -> bool:
    """Whether a command line is `joda train ...`: the joda script, or `python -m joda`, then train."""
    for i, arg in enumerate(args):
        if Path(arg).name == "joda":
            return i + 1 < len(args) and args[i + 1] == "train"
    return False

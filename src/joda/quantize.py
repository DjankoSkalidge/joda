"""`joda quantize`: a Quantized model of a Training run's ONNX export (ADR 0048, INT8: ADR 0054).

The copy is made in a hidden folder in the run's `models/` and renamed into place as
`models/<precision>/`, holding `model.onnx` and `joda_model.json`. It is scored once, as it is
made, next to the export it came from: both run by ONNX Runtime through `joda.detector` and
scored by joda, on the run's own test Split, with each Label's threshold chosen on its val Split.
While it works it keeps `joda_progress.json` in the run's folder, for the Dashboard's progress bar.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import sys
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from joda.atomic import atomic_replace
from joda.detector import Prediction, letterbox, load_detector
from joda.errors import JodaError
from joda.lock import LockHeld, hold, holder_of
from joda.project_layout import PROJECT_FILENAME, RUNS_DIR
from joda.scoring import MIN_CONFIDENCE, SCORER, own_thresholds, score
from joda.evaluation import Evaluation, evaluation_of, evaluation_record, split_boxes
from joda.training_run import (
    LOCK_FILENAME,
    MODEL_FILENAME,
    MODEL_RECORD_FILENAME,
    MODELS_DIR,
    PROGRESS_FILENAME,
    TEST_LOCK_FILENAME,
    family_of,
    imgsz_of,
    read_record,
    running_in,
    sha256_of,
)
from joda.yolo_folder import YoloFolder, check_yolo_folder, images_of

PRECISIONS = ("fp16", "int8")
INT8_FAMILIES = ("yolo",)  # the families whose rule for what stays FP32 has been tried on a real run (ADR 0054)
CALIBRATION_IMAGES = 200  # of the val Split, sampled with CALIBRATION_SEED (ADR 0054)
CALIBRATION_SEED = 0
PROGRESS_EVERY = 20  # images between two writes of joda_progress.json
FORMAT_VERSION = 1  # of joda_model.json (ADR 0043)
NEEDS = "joda quantize needs ONNX Runtime and onnx; install them with './install.sh --extra quantize'"


@dataclass(frozen=True)
class Quantized:
    folder: Path  # models/<precision>/ in the run
    evaluation: Evaluation  # the Quantized model's scores
    baseline: Evaluation  # the export's, measured the same way
    size: int  # the Quantized model's file size in bytes
    baseline_size: int


def precisions_for(family: str | None) -> tuple[str, ...]:
    """The precisions a run of `family` can be quantized to: FP16 for every family, INT8 for YOLO (ADR 0054)."""
    return PRECISIONS if family in INT8_FAMILIES else tuple(p for p in PRECISIONS if p != "int8")


def int8_refusal(name: str, family: str | None) -> str | None:
    """Why run `name` of `family` cannot be quantized to INT8 (ADR 0054); None when it can."""
    if family in INT8_FAMILIES:
        return None
    return (f"INT8 is made for YOLO runs only, and Training run {name} is {family or 'of no known family'}: "
            "which of its nodes must stay FP32 is not known yet; FP16 works for every family")


class Progress:
    """How far quantizing has got, in the run's joda_progress.json (ADR 0054); read while the test lock is held."""

    def __init__(self, run_dir: Path, total: int) -> None:
        self._path = run_dir / PROGRESS_FILENAME
        self._total = total
        self._done = 0
        self._step = ""

    def step(self, name: str) -> None:
        self._step = name
        self._write()

    def tick(self) -> None:
        self._done += 1
        if self._done % PROGRESS_EVERY == 0 or self._done == self._total:
            self._write()

    def remove(self) -> None:
        self._path.unlink(missing_ok=True)

    def _write(self) -> None:
        with atomic_replace(self._path) as tmp:
            tmp.write_text(json.dumps({"step": self._step, "done": self._done, "total": self._total}) + "\n")


def quantize_run(
    project: Path,
    name: str,
    precision: str,
    command_line: str,
    say: Callable[[str], None] = lambda message: print(message, file=sys.stderr),
) -> Quantized:
    """Make the Quantized model of run `name` at `precision`, replacing one made before, and score it."""
    if precision not in PRECISIONS:
        raise JodaError(f"--precision {precision!r} is not one joda makes; it makes {', '.join(PRECISIONS)}")
    if not (project / PROJECT_FILENAME).is_file():
        raise JodaError(f"{project} is not a Project (it has no {PROJECT_FILENAME})")
    onnx, onnxruntime = _needed()
    runs = project / RUNS_DIR
    run_dir = runs / name
    if "/" in name or name.startswith(".") or not run_dir.is_dir():
        raise JodaError(f"there is no Training run {name!r} in {runs}")
    record = read_record(run_dir)
    if record is None:
        raise JodaError(f"Training run {name} has no readable joda_train.json")
    if precision == "int8" and (refusal := int8_refusal(name, family_of(record))):
        raise JodaError(refusal)
    source = Path(record["onnx"]) if isinstance(record.get("onnx"), str) else None
    if source is None or not source.is_file():
        raise JodaError(f"Training run {name} has no ONNX export to quantize; export it first "
                        "(joda train asks to, after testing)")
    training_set = _training_set(record, name)
    split = "test" if training_set.has_test else "val"
    if busy := running_in(runs):
        raise JodaError(f"{busy.describe()} is training, testing or quantizing, and uses the GPU; "
                        "try again when it has finished")

    try:
        with hold(run_dir / TEST_LOCK_FILENAME, command_line, "{holder}"):
            if holder_of(run_dir / LOCK_FILENAME):
                raise JodaError(f"Training run {name} is running; quantize it when it has finished")
            models = run_dir / MODELS_DIR
            models.mkdir(exist_ok=True)
            val = images_of(training_set.splits["val"])
            calibration = (random.Random(CALIBRATION_SEED).sample(val, min(CALIBRATION_IMAGES, len(val)))
                           if precision == "int8" else [])
            scored = len(val) + (len(images_of(training_set.splits[split])) if split != "val" else 0)
            progress = Progress(run_dir, len(calibration) + 2 * scored)
            # Hidden, so no reader lists a model being made (ADR 0020's rule for runs).
            making = Path(tempfile.mkdtemp(dir=models, prefix=f".making-{precision}-"))
            try:
                made = making / MODEL_FILENAME
                say(f"Converting {source.name} of {name} to {precision.upper()} ...")
                if precision == "int8":
                    progress.step("calibrating")
                    method = _to_int8(onnx, onnxruntime, source, made, calibration, making, progress.tick, say)
                else:
                    method = _to_fp16(onnx, onnxruntime, source, made)
                _keep_metadata(onnx, source, made)
                labels = [training_set.names[i] for i in sorted(training_set.names)]
                progress.step("scoring the export")
                say(f"Scoring {source.name} on the {split} Split, as the baseline ...")
                baseline = onnx_evaluation(source, training_set, split, labels, say, progress.tick)
                progress.step(f"scoring the {precision.upper()} model")
                say(f"Scoring the {precision.upper()} model the same way ...")
                evaluation = onnx_evaluation(made, training_set, split, labels, say, progress.tick)
                when = datetime.now().isoformat(timespec="seconds")
                _write_model_record(making, {
                    "version": FORMAT_VERSION,
                    "made": when,
                    "command": command_line,
                    "precision": precision,
                    "from": str(source.relative_to(run_dir)) if source.is_relative_to(run_dir) else str(source),
                    "from_sha256": sha256_of(source),
                    "sha256": sha256_of(made),
                    "size_bytes": made.stat().st_size,
                    "method": method,
                    "labels": labels,
                    "imgsz": imgsz_of(record),
                    "test": {
                        "date": when,
                        "split": split,
                        "test_fingerprint": record.get("test_fingerprint") if split == "test" else None,
                        "images": len(images_of(training_set.splits[split])),
                        "runtime": evaluation.version,
                        "scorer": SCORER,
                        **evaluation_record(evaluation),
                    },
                    "baseline": evaluation_record(baseline),
                })
                folder = _into_place(making, models / precision)
            finally:
                shutil.rmtree(making, ignore_errors=True)  # gone already when it was renamed into place
                progress.remove()
    except LockHeld as held:
        raise JodaError(f"Training run {name} is being tested or quantized already: "
                        f"{held.holder.describe()}") from None
    return Quantized(folder, evaluation, baseline, (folder / MODEL_FILENAME).stat().st_size, source.stat().st_size)


def onnx_evaluation(model: Path, training_set: YoloFolder, split: str, labels: list[str],
                    say: Callable[[str], None], tick: Callable[[], None] = lambda: None) -> Evaluation:
    """Score an ONNX model on `split`, each Label at a threshold of its own chosen on val (ADR 0033).

    Run by ONNX Runtime through `joda.detector`, as inspect and Suggestions run it.
    """
    detector = load_detector(model, MIN_CONFIDENCE)
    if missing := [label for label in labels if label not in detector.labels]:
        raise JodaError(f"{model} does not know the Labels {', '.join(missing)} its run trained on")
    val = _predict(detector, images_of(training_set.splits["val"]), labels, say, tick)
    own = own_thresholds(val, split_boxes(training_set, "val"), labels)
    tested = val if split == "val" else _predict(detector, images_of(training_set.splits[split]), labels, say, tick)
    scored = score(tested, split_boxes(training_set, split), labels, own)
    return evaluation_of(split, f"onnxruntime {_needed()[1].__version__} on the {detector.device}", scored)


def _predict(detector: Any, images: list[Path], labels: list[str],
             say: Callable[[str], None], tick: Callable[[], None]) -> dict[str, list[Prediction]]:
    predictions = {}
    for n, image in enumerate(images, 1):
        predictions[str(image)] = [p for p in detector.predict(_upright(image)) if p.box.label in labels]
        tick()
        if n % 200 == 0:
            say(f"  {n}/{len(images)} images")
    return predictions


def _upright(image: Path) -> Image.Image:
    try:
        with Image.open(image) as raw:
            return ImageOps.exif_transpose(raw).convert("RGB")
    except (OSError, Image.DecompressionBombError) as e:
        raise JodaError(f"cannot read {image}: {e}") from None


def _training_set(record: dict, name: str) -> YoloFolder:
    """The run's own Training set, whose val and test Splits it is scored on."""
    folder = record.get("training_set")
    if not isinstance(folder, str) or not Path(folder).is_dir():
        raise JodaError(f"Training run {name}'s Training set is gone, so there is nothing to score its "
                        "Quantized model on")
    training_set = check_yolo_folder(Path(folder))
    labels = [training_set.names[i] for i in sorted(training_set.names)]
    if record.get("labels") != labels:
        raise JodaError(f"Training run {name}'s Training set no longer has the Labels it trained on")
    return training_set


def _needed() -> tuple[Any, Any]:
    try:
        import onnx
        import onnxruntime
    except ImportError:
        raise JodaError(NEEDS) from None
    return onnx, onnxruntime


def _to_fp16(onnx: Any, onnxruntime: Any, source: Path, out: Path) -> dict:
    """FP16 by ONNX Runtime's own converter; input and output stay FP32 (ADR 0048)."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    with warnings.catch_warnings():  # one per weight too small for FP16, which is rounded: expected
        warnings.filterwarnings("ignore", message="the float32 number")
        model = convert_float_to_float16(onnx.load(str(source)), keep_io_types=True)
    onnx.save(model, str(out))
    return {"tool": "onnxruntime.transformers.float16", "tool_version": onnxruntime.__version__,
            "keep_io_types": True}


def _to_int8(onnx: Any, onnxruntime: Any, source: Path, out: Path, calibration: list[Path], work: Path,
             tick: Callable[[], None], say: Callable[[str], None]) -> dict:
    """Static INT8 (QDQ) by ONNX Runtime, calibrated on `calibration`; the Detect head's decoding stays FP32
    (ADR 0054)."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    session = onnxruntime.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    height, width = model_input.shape[2], model_input.shape[3]
    del session
    if not (isinstance(width, int) and isinstance(height, int)):
        raise JodaError(f"{source.name} has a dynamic input size, and INT8 is calibrated at a fixed one; "
                        "export the run without dynamic=True")
    prepared = work / "prepared.onnx"
    # Symbolic shape inference needs sympy, and is for dynamic shapes; ONNX's own still runs.
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    kept = _head_decoding(onnx.load(str(prepared)))
    say(f"Keeping {len(kept)} nodes of the Detect head's decoding in FP32; calibrating on "
        f"{len(calibration)} val images ...")

    class Images(CalibrationDataReader):  # type: ignore[misc]
        def __init__(self) -> None:
            self._left = iter(calibration)

        def get_next(self) -> dict | None:
            image = next(self._left, None)
            if image is None:
                return None
            boxed, _ = letterbox(np.asarray(_upright(image)), width, height)
            tick()
            return {model_input.name: (boxed.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)}

    # ONNX Runtime makes its calibration copy of the model in the temporary folder: put it in the hidden folder
    # the model is built in, so even a killed process leaves nothing outside the run (ADR 0054).
    system_temp, tempfile.tempdir = tempfile.tempdir, str(work)
    try:
        quantize_static(
            str(prepared), str(out), Images(),
            quant_format=QuantFormat.QDQ, per_channel=True,
            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=kept,
        )
    finally:
        tempfile.tempdir = system_temp
    prepared.unlink()
    onnxruntime.InferenceSession(str(out), providers=["CPUExecutionProvider"])  # it must load before it is kept
    return {"tool": "onnxruntime.quantization", "tool_version": onnxruntime.__version__, "mode": "static",
            "format": "QDQ", "per_channel": True, "weights": "int8", "activations": "uint8", "calibrate": "minmax",
            "calibration": {"split": "val", "images": len(calibration), "seed": CALIBRATION_SEED},
            "kept_fp32": "detect-head-decoding", "kept_fp32_nodes": len(kept)}


_MODULE = re.compile(r"^/model\.(\d+)/")


def _head_decoding(model: Any) -> list[str]:
    """The nodes of an Ultralytics export that decode the Detect head, to keep in FP32 (ADR 0054).

    The last /model.N/ module is the Detect head: all of it but its Convs, and whatever comes after
    it outside any module (the anchors, the box decoding, the class sigmoid).
    """
    numbers = [int(m[1]) for node in model.graph.node if (m := _MODULE.match(node.name))]
    if not numbers:
        raise JodaError("cannot find the Detect head in the export: no node is named /model.N/..., as in an "
                        "Ultralytics export; INT8 needs to know which nodes to keep in FP32")
    head = f"/model.{max(numbers)}/"
    return [node.name for node in model.graph.node
            if node.name and ((node.name.startswith(head) and node.op_type != "Conv")
                              or not node.name.startswith("/model."))]


def _keep_metadata(onnx: Any, source: Path, made: Path) -> None:
    """Give `made` the export's metadata back, if the converter dropped any: `joda.detector` reads it."""
    kept = {p.key: p.value for p in onnx.load(str(source), load_external_data=False).metadata_props}
    model = onnx.load(str(made))
    present = {p.key: p.value for p in model.metadata_props}
    if any(key not in present for key in kept):
        onnx.helper.set_model_props(model, {**present, **kept})
        onnx.save(model, str(made))


def _write_model_record(folder: Path, record: dict) -> None:
    with atomic_replace(folder / MODEL_RECORD_FILENAME) as tmp:
        tmp.write_text(json.dumps(record, indent=2) + "\n")


def _into_place(making: Path, folder: Path) -> Path:
    """Rename the finished model's folder to `folder`, replacing the one there; the old one goes hidden first."""
    old = None
    if folder.exists():
        old = folder.with_name(f".replaced-{folder.name}-{making.name.rsplit('-', 1)[-1]}")
        folder.rename(old)
    making.rename(folder)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)
    return folder

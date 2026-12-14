"""`joda quantize`: a Quantized model of a Training run's ONNX export (ADR 0048).

The copy is made in a hidden folder in the run's `models/` and renamed into place as
`models/<precision>/`, holding `model.onnx` and `joda_model.json`. It is scored once, as it is
made, next to the export it came from: both run by ONNX Runtime through `joda.detector` and
scored by joda, on the run's own test Split, with each Label's threshold chosen on its val Split.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from joda.atomic import atomic_replace
from joda.detector import Prediction, load_detector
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
    TEST_LOCK_FILENAME,
    imgsz_of,
    read_record,
    running_in,
    sha256_of,
)
from joda.yolo_folder import YoloFolder, check_yolo_folder, images_of

PRECISIONS = ("fp16",)  # INT8 is to follow, in an ADR of its own
FORMAT_VERSION = 1  # of joda_model.json (ADR 0043)
NEEDS = "joda quantize needs ONNX Runtime and onnx; install them with './install.sh --extra quantize'"


@dataclass(frozen=True)
class Quantized:
    folder: Path  # models/<precision>/ in the run
    evaluation: Evaluation  # the Quantized model's scores
    baseline: Evaluation  # the export's, measured the same way
    size: int  # the Quantized model's file size in bytes
    baseline_size: int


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
            # Hidden, so no reader lists a model being made (ADR 0020's rule for runs).
            making = Path(tempfile.mkdtemp(dir=models, prefix=f".making-{precision}-"))
            try:
                made = making / MODEL_FILENAME
                say(f"Converting {source.name} of {name} to {precision.upper()} ...")
                method = _to_fp16(onnx, onnxruntime, source, made)
                _keep_metadata(onnx, source, made)
                labels = [training_set.names[i] for i in sorted(training_set.names)]
                say(f"Scoring {source.name} on the {split} Split, as the baseline ...")
                baseline = onnx_evaluation(source, training_set, split, labels, say)
                say(f"Scoring the {precision.upper()} model the same way ...")
                evaluation = onnx_evaluation(made, training_set, split, labels, say)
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
    except LockHeld as held:
        raise JodaError(f"Training run {name} is being tested or quantized already: "
                        f"{held.holder.describe()}") from None
    return Quantized(folder, evaluation, baseline, (folder / MODEL_FILENAME).stat().st_size, source.stat().st_size)


def onnx_evaluation(model: Path, training_set: YoloFolder, split: str, labels: list[str],
                    say: Callable[[str], None]) -> Evaluation:
    """Score an ONNX model on `split`, each Label at a threshold of its own chosen on val (ADR 0033).

    Run by ONNX Runtime through `joda.detector`, as inspect and Suggestions run it.
    """
    detector = load_detector(model, MIN_CONFIDENCE)
    if missing := [label for label in labels if label not in detector.labels]:
        raise JodaError(f"{model} does not know the Labels {', '.join(missing)} its run trained on")
    val = _predict(detector, images_of(training_set.splits["val"]), labels, say)
    own = own_thresholds(val, split_boxes(training_set, "val"), labels)
    tested = val if split == "val" else _predict(detector, images_of(training_set.splits[split]), labels, say)
    scored = score(tested, split_boxes(training_set, split), labels, own)
    return evaluation_of(split, f"onnxruntime {_needed()[1].__version__} on the {detector.device}", scored)


def _predict(detector: Any, images: list[Path], labels: list[str],
             say: Callable[[str], None]) -> dict[str, list[Prediction]]:
    predictions = {}
    for n, image in enumerate(images, 1):
        try:
            with Image.open(image) as raw:
                upright = ImageOps.exif_transpose(raw).convert("RGB")
        except (OSError, Image.DecompressionBombError) as e:
            raise JodaError(f"cannot read {image}: {e}") from None
        predictions[str(image)] = [p for p in detector.predict(upright) if p.box.label in labels]
        if n % 200 == 0:
            say(f"  {n}/{len(images)} images")
    return predictions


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

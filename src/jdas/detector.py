"""Running a YOLO detection model, exported to ONNX by Ultralytics, on ONNX Runtime (ADR 0006).

Copied from another tool; the two copies
are independent, so a fix in one should be made in the other.

Ultralytics' export writes the label names and input size into the file's
metadata, so the model file is all that is needed. Two output layouts are
understood:

- the standard export, shape (1, 4 + labels, N): a centre-x, centre-y, width,
  height box plus one score per label for each of N candidate boxes, before
  duplicates are removed;
- an already-filtered export (`nms=True`, or an end-to-end export), shape
  (1, N, 6): left, top, right, bottom in pixels, score, label number;
- an RT-DETR export, also shape (1, N, 6) but centre-x, centre-y, width, height
  as fractions of the model input, score, label number. It is told apart by the
  model's description ("Ultralytics rt-detr-l model ...").
"""

from __future__ import annotations

import ast
import contextlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from jdas.box import Box
from jdas.errors import JdasError

DEFAULT_INPUT_SIZE = 640  # used when the model accepts any size and does not name one
IOU_THRESHOLD = 0.45  # overlap above which two boxes of one label count as the same object
MAX_BOXES = 3000  # most boxes considered for duplicate removal, best first
_PAD_VALUE = 114  # grey that fills the padding around a letterboxed image, as in Ultralytics
_PRECISION = 6  # decimals of normalised coordinates, as for drawn Boxes

INSTALL_HINT = (
    "jdas inspect needs ONNX Runtime; install it with './install.sh --extra inspect' "
    "(or 'uv sync --extra inspect', or pip install 'jdas[inspect]')"
)


class ModelUnavailable(JdasError):
    """The model file cannot be used; the message says why."""


class UnsupportedOutput(ValueError):
    """The model's output is not one of the layouts this module understands."""


@dataclass(frozen=True)
class Prediction:
    """A rectangle the model proposes: `box` holds the Label and normalised geometry."""

    box: Box
    confidence: float


@dataclass(frozen=True)
class Letterbox:
    """How an image was scaled and padded to fit the model's input."""

    scale: float
    left: int
    top: int

    def to_image(self, boxes: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
        """Boxes in model-input pixels -> boxes in original-image pixels, clipped to the image."""
        result = boxes.astype(np.float64)
        result[:, [0, 2]] = (result[:, [0, 2]] - self.left) / self.scale
        result[:, [1, 3]] = (result[:, [1, 3]] - self.top) / self.scale
        result[:, [0, 2]] = result[:, [0, 2]].clip(0, image_width)
        result[:, [1, 3]] = result[:, [1, 3]].clip(0, image_height)
        return result


def letterbox(image: np.ndarray, width: int, height: int) -> tuple[np.ndarray, Letterbox]:
    """Scale an RGB image to fit width x height without distortion, padding the rest with grey."""
    image_height, image_width = image.shape[:2]
    scale = min(width / image_width, height / image_height)
    new_width = max(1, round(image_width * scale))
    new_height = max(1, round(image_height * scale))
    resized = Image.fromarray(image).resize((new_width, new_height), Image.Resampling.BILINEAR)
    canvas = np.full((height, width, 3), _PAD_VALUE, dtype=np.uint8)
    left = (width - new_width) // 2
    top = (height - new_height) // 2
    canvas[top : top + new_height, left : left + new_width] = np.asarray(resized)
    return canvas, Letterbox(scale=scale, left=left, top=top)


def decode(
    output: np.ndarray, label_count: int, min_score: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn a model output into (boxes as left/top/right/bottom, scores, label numbers).

    Duplicates are removed when the output still contains them.
    """
    if output.ndim != 3 or output.shape[0] != 1:
        raise UnsupportedOutput(f"output of shape {list(output.shape)}")
    rows = output[0].astype(np.float32)

    if rows.shape[0] == 4 + label_count:
        rows = rows.T
        label_scores = rows[:, 4:]
        labels = label_scores.argmax(axis=1)
        scores = label_scores[np.arange(len(rows)), labels]
        keep = scores >= min_score
        rows, scores, labels = rows[keep], scores[keep], labels[keep]
        centre_x, centre_y, width, height = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        boxes = np.stack(
            [centre_x - width / 2, centre_y - height / 2, centre_x + width / 2, centre_y + height / 2],
            axis=1,
        )
        kept = non_max_suppression(boxes, scores, labels)
        return boxes[kept], scores[kept], labels[kept]

    if rows.shape[1] == 6:
        keep = rows[:, 4] >= min_score
        return rows[keep, :4], rows[keep, 4], rows[keep, 5].astype(np.int64)

    raise UnsupportedOutput(
        f"output of shape {list(output.shape)} for a model with {label_count} labels"
    )


def decode_rtdetr(
    output: np.ndarray, width: int, height: int, min_score: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn an RT-DETR output into (boxes as left/top/right/bottom in model-input pixels, scores, labels).

    In theory RT-DETR proposes no duplicates, but Ultralytics' ONNX export was seen
    to list one box twice, so duplicates are removed as for YOLO.
    """
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 6:
        raise UnsupportedOutput(f"RT-DETR output of shape {list(output.shape)}")
    rows = output[0].astype(np.float32)
    rows = rows[rows[:, 4] >= min_score]
    centre_x, centre_y = rows[:, 0] * width, rows[:, 1] * height
    box_width, box_height = rows[:, 2] * width, rows[:, 3] * height
    boxes = np.stack(
        [centre_x - box_width / 2, centre_y - box_height / 2,
         centre_x + box_width / 2, centre_y + box_height / 2],
        axis=1,
    )
    scores, labels = rows[:, 4], rows[:, 5].astype(np.int64)
    kept = non_max_suppression(boxes, scores, labels)
    return boxes[kept], scores[kept], labels[kept]


def is_rtdetr(description: str) -> bool:
    """Whether an Ultralytics model description names an RT-DETR model."""
    return re.search(r"rt-?detr", description, re.IGNORECASE) is not None


def non_max_suppression(
    boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_threshold: float = IOU_THRESHOLD
) -> np.ndarray:
    """Indices of the boxes to keep: of overlapping boxes with one label, only the best survives."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    # Shift each label's boxes far apart, so boxes of different labels never overlap.
    shifted = boxes + (labels[:, None] * (float(boxes.max()) + 1.0))
    order = scores.argsort()[::-1][:MAX_BOXES]
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        order = rest[_iou(shifted[best], shifted[rest]) <= iou_threshold]
    return np.array(keep, dtype=np.int64)


def _iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    left = np.maximum(box[0], others[:, 0])
    top = np.maximum(box[1], others[:, 1])
    right = np.minimum(box[2], others[:, 2])
    bottom = np.minimum(box[3], others[:, 3])
    overlap = (right - left).clip(0) * (bottom - top).clip(0)
    area = (box[2] - box[0]) * (box[3] - box[1])
    other_areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return overlap / np.maximum(area + other_areas - overlap, 1e-9)


def parse_names(text: str) -> dict[int, str]:
    """Read the label names Ultralytics stores, such as "{0: 'car', 1: 'truck'}"."""
    try:
        names = ast.literal_eval(text)
    except (ValueError, SyntaxError) as error:
        raise ValueError(f"cannot read the label names {text!r}") from error
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:
        raise ValueError(f"cannot read the label names {text!r}")
    return {int(number): str(name) for number, name in names.items()}


def input_size(shape: list, imgsz: str | None) -> tuple[int, int]:
    """(width, height) the model wants, from its input shape [batch, 3, height, width]."""
    height, width = shape[2], shape[3]
    if isinstance(height, int) and isinstance(width, int):
        return width, height
    if imgsz:
        try:
            size = ast.literal_eval(imgsz)
            if isinstance(size, int):
                return size, size
            return int(size[1]), int(size[0])
        except (ValueError, SyntaxError, TypeError, IndexError):
            pass
    return DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE


def to_prediction(box: np.ndarray, score: float, label: str, width: int, height: int) -> Prediction:
    """A Prediction from a left/top/right/bottom box in pixels of a width x height image."""
    left, top, right, bottom = (float(v) for v in box)
    return Prediction(
        Box(
            label,
            round((left + right) / 2 / width, _PRECISION),
            round((top + bottom) / 2 / height, _PRECISION),
            round((right - left) / width, _PRECISION),
            round((bottom - top) / height, _PRECISION),
        ),
        round(float(score), 4),
    )


def _onnxruntime() -> Any:
    try:
        import onnxruntime
    except ImportError as error:
        raise JdasError(INSTALL_HINT) from error
    return onnxruntime


def _create_session(model: Path) -> Any:
    """An inference session for a model file, on the GPU when one is available."""
    onnxruntime = _onnxruntime()
    # Load the CUDA libraries that were installed as Python packages (onnxruntime-gpu only).
    if hasattr(onnxruntime, "preload_dlls"):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            onnxruntime.preload_dlls()
    onnxruntime.set_default_logger_severity(3)
    has_gpu = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    providers = (["CUDAExecutionProvider"] if has_gpu else []) + ["CPUExecutionProvider"]
    return onnxruntime.InferenceSession(str(model), providers=providers)


class Detector:
    """A loaded model that turns an image into Predictions."""

    def __init__(self, model: Path, min_score: float) -> None:
        self._session = _create_session(model)
        metadata = self._session.get_modelmeta().custom_metadata_map
        if "names" not in metadata:
            raise ModelUnavailable(
                f"{model} has no label names; export it with Ultralytics "
                "(yolo export model=... format=onnx)"
            )
        task = metadata.get("task", "detect")
        if task != "detect":
            raise ModelUnavailable(f"{model} is a {task} model; jdas inspect needs a detect model")
        try:
            self._names = parse_names(metadata["names"])
        except ValueError as error:
            raise ModelUnavailable(f"{model}: {error}") from error
        self.labels = [self._names[number] for number in sorted(self._names)]

        model_input = self._session.get_inputs()[0]
        self._input_name = model_input.name
        self._width, self._height = input_size(model_input.shape, metadata.get("imgsz"))
        self.input_size = (self._width, self._height)  # jdas only: the tile size of a Tiled inspection
        self._dtype = np.float16 if model_input.type == "tensor(float16)" else np.float32
        self._min_score = min_score
        self.rtdetr = is_rtdetr(metadata.get("description", ""))
        self.device = "GPU" if self._session.get_providers()[0] == "CUDAExecutionProvider" else "CPU"

        try:  # one run on a blank image checks the output layout before any real work
            self._run(np.zeros((self._height, self._width, 3), dtype=np.uint8))
        except UnsupportedOutput as error:
            raise ModelUnavailable(
                f"{model} gives an {error}, which jdas cannot read; "
                "export a YOLO detect model with Ultralytics (format=onnx, optionally nms=True)"
            ) from error

    def predict(self, image: Image.Image) -> list[Prediction]:
        """The Predictions for an upright RGB image, best first, normalised to the image."""
        pixels = np.asarray(image.convert("RGB"))
        boxes, scores, labels = self._run(pixels)
        height, width = pixels.shape[:2]
        predictions = [
            to_prediction(box, score, self._names.get(int(label), str(int(label))), width, height)
            for box, score, label in zip(boxes, scores, labels)
        ]
        return sorted(predictions, key=lambda p: p.confidence, reverse=True)

    def _run(self, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        boxed, transform = letterbox(pixels, self._width, self._height)
        tensor = (boxed.transpose(2, 0, 1)[None] / 255.0).astype(self._dtype)
        output = np.asarray(self._session.run(None, {self._input_name: tensor})[0])
        if self.rtdetr:
            boxes, scores, labels = decode_rtdetr(output, self._width, self._height, self._min_score)
        else:
            boxes, scores, labels = decode(output, len(self._names), self._min_score)
        return transform.to_image(boxes, pixels.shape[1], pixels.shape[0]), scores, labels


def load_detector(model: Path, min_score: float) -> Detector:
    """Load a model, raising ModelUnavailable (or JdasError without ONNX Runtime) when it cannot be used."""
    if not model.is_file():
        raise ModelUnavailable(f"no model file at {model}")
    try:
        return Detector(model, min_score)
    except JdasError:
        raise
    except Exception as error:  # ONNX Runtime fails in many ways; all mean "unusable"
        raise ModelUnavailable(f"cannot load the model {model}: {error}") from error

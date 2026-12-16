"""Ultralytics as a Trainer: YOLO and RT-DETR, run through `uvx` (ADR 0007, 0032).

Ultralytics runs as a separate program, so PyTorch never becomes a joda
dependency: `ultralytics_side.py` runs in its own environment and downloads,
trains, predicts and exports there, the same way the RF-DETR Trainer runs
`rfdetr_side.py` (`joda.trainers.sides`). The scores are joda's own, from what it
predicts (`joda.scoring`).
"""

from __future__ import annotations

from pathlib import Path

from joda.errors import JodaError
from joda.scoring import MIN_CONFIDENCE
from joda.trainers.base import Attach, Predicted, Trainer, nvidia_gpu, weights_cache
from joda.trainers.sides import UVX, predicted, run_side, side_result
from joda.training_run import Family

# The Ultralytics class that loads each family's weights: RT-DETR has its own.
MODEL_CLASSES = {"yolo": "YOLO", "rt-detr": "RTDETR"}

# One cached environment for every step. The export needs onnx and onnxslim, and
# checks its result with onnxruntime (which it would otherwise install itself, slowly).
ULTRALYTICS = [
    *UVX, "--from", "ultralytics@latest", "--with", "onnx", "--with", "onnxslim", "--with", "onnxruntime",
    "python",
]
SIDE = Path(__file__).with_name("ultralytics_side.py")  # runs in that environment, never imported here


def model_class(family: Family) -> str:
    """The Ultralytics class that loads `family`'s weights, by name."""
    try:
        return MODEL_CLASSES[family.name]
    except KeyError:
        raise JodaError(f"Ultralytics does not train the {family.title} family") from None


def train_args(model: str, data: Path, run_dir: Path, device: str, family: Family, settings: dict) -> dict:
    """The side program's `train` action: `settings` are Ultralytics' own names (ADR 0024)."""
    return {
        "action": "train", "model_class": model_class(family), "model": model, "data": str(data),
        "settings": settings, "device": device, "project": str(run_dir.parent), "name": run_dir.name,
    }


class Ultralytics(Trainer):
    """Runs Ultralytics through uvx."""

    def has_gpu(self) -> bool:
        return nvidia_gpu()

    def download(self, name: str, folder: Path, attach: Attach = Attach()) -> Path:
        # Ultralytics downloads a bare name into its working folder.
        return Path(self._side({"action": "download", "name": name}, cwd=folder, attach=attach)["path"])

    def train(self, model: str, data: Path, run_dir: Path, device: str, family: Family, settings: dict,
              attach: Attach = Attach()) -> int:
        # Every path is absolute; the working folder only decides where Ultralytics puts what it
        # downloads by itself (the small model of its AMP check). A folder of the Weights cache, so
        # that is kept once per machine, but not the cache itself: a download stopped halfway
        # must never pass for a cached model (ADR 0018).
        workdir = weights_cache() / ".ultralytics"
        workdir.mkdir(parents=True, exist_ok=True)
        return run_side(ULTRALYTICS, SIDE, train_args(model, data, run_dir, device, family, settings),
                        cwd=workdir, attach=attach)

    def predict(self, weights: Path, images: list[Path], labels: list[str], family: Family, imgsz: int,
                device: str, cwd: Path, attach: Attach = Attach()) -> Predicted:
        return predicted(self._side({
            "action": "predict", "model_class": model_class(family), "weights": str(weights), "imgsz": imgsz,
            "device": device, "images": [str(p) for p in images], "threshold": MIN_CONFIDENCE,
        }, cwd=cwd, attach=attach))

    def export(self, weights: Path, family: Family, imgsz: int, attach: Attach = Attach()) -> dict:
        return self._side(
            {"action": "export", "weights": str(weights), "imgsz": imgsz, "model_class": model_class(family)},
            cwd=weights.parent, attach=attach,
        )

    def _side(self, args: dict, cwd: Path, attach: Attach) -> dict:
        return side_result(ULTRALYTICS, SIDE, args, cwd, attach, "Ultralytics")

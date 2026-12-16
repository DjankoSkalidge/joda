"""Roboflow's rfdetr as a Trainer: the RF-DETR family, run through `uvx` (ADR 0031).

Like Ultralytics, rfdetr runs as a separate program, so PyTorch never becomes a joda
dependency: `rfdetr_side.py` runs in its own environment, pinned to one release, and
downloads, trains, predicts and exports there (`joda.trainers.sides`). The scores are
joda's own, from what it predicts (`joda.scoring`).
"""

from __future__ import annotations

import math
from pathlib import Path

from joda.errors import JodaError
from joda.scoring import MIN_CONFIDENCE
from joda.trainers.base import Attach, Predicted, Trainer, nvidia_gpu
from joda.trainers.sides import UVX, predicted, run_side, side_result
from joda.training_run import FAMILIES, Family, base_model
from joda.yolo_folder import read_data_yaml

RFDETR_VERSION = "1.12.1"  # taken on purpose: rfdetr's interface still changes between releases (ADR 0031)
RFDETR_COMMAND = [*UVX, "--from", f"rfdetr[train,onnx]=={RFDETR_VERSION}", "python"]
SIDE = Path(__file__).with_name("rfdetr_side.py")  # runs in rfdetr's environment, never imported here

# The class that builds each pretrained model of the family.
MODEL_CLASSES = {
    "rf-detr-nano": "RFDETRNano", "rf-detr-small": "RFDETRSmall",
    "rf-detr-medium": "RFDETRMedium", "rf-detr-large-2026": "RFDETRLarge",
}
IMAGES_PER_STEP = 16  # what batch=auto aims for; a number of images gets gradient accumulation to match
# What rfdetr writes to resume training from, which joda never does: 670 MB a run for RF-DETR Medium.
RESUME_ONLY = ("last.ckpt", "last_ema.pth")


def model_class(model: str | Path) -> str:
    """The rfdetr class that builds `model`: a pretrained name, or a run's weights that lead back to one."""
    base = base_model(str(model), FAMILIES["rf-detr"])
    if base is None:
        raise JodaError(f"cannot tell which RF-DETR size {model} is; start from one of {', '.join(MODEL_CLASSES)}")
    return MODEL_CLASSES[base]


def train_settings(settings: dict) -> dict:
    """A run's settings (joda's names, ADR 0031) as rfdetr's `train` takes them."""
    batch = settings["batch"]
    return {
        "epochs": settings["epochs"],
        "resolution": settings["imgsz"],
        "batch_size": batch,
        **({} if batch == "auto" else {"grad_accum_steps": max(1, math.ceil(IMAGES_PER_STEP / batch))}),
        "lr": settings["lr0"],
        "weight_decay": settings["weight_decay"],
        "warmup_epochs": settings["warmup_epochs"],
        "early_stopping": True,
        "early_stopping_patience": settings["patience"],
        # rfdetr keeps a 0.5 GB checkpoint every 10 epochs by default, to resume from (see RESUME_ONLY).
        "checkpoint_interval": settings["epochs"] + 1,
    }


def _device(device: str) -> str:
    return "cpu" if device == "cpu" else "cuda"


class RFDETR(Trainer):
    """Runs rfdetr through uvx."""

    def has_gpu(self) -> bool:
        return nvidia_gpu()

    def download(self, name: str, folder: Path, attach: Attach = Attach()) -> Path:
        # rfdetr downloads a name it knows to the path it is given, and checks its MD5.
        weights = folder / name
        self._side({"action": "download", "model_class": model_class(name), "weights": str(weights)},
                   cwd=folder, attach=attach)
        return weights

    def train(self, model: str, data: Path, run_dir: Path, device: str, family: Family, settings: dict,
              attach: Attach = Attach()) -> int:
        entries, _ = read_data_yaml(data)
        if "val" not in entries:
            raise JodaError("RF-DETR needs a val Split to choose its best weights; train with --val above 0")
        weights = run_dir / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        args = {
            "action": "train", "model_class": model_class(model), "weights": model, "device": _device(device),
            "dataset_dir": str(data.parent), "output_dir": str(weights), "train": train_settings(settings),
        }
        try:
            return run_side(RFDETR_COMMAND, SIDE, args, cwd=run_dir, attach=attach)
        finally:  # rfdetr has ended by now, however it ended (run_process waits for it)
            for name in RESUME_ONLY:
                (weights / name).unlink(missing_ok=True)

    def predict(self, weights: Path, images: list[Path], labels: list[str], family: Family, imgsz: int,
                device: str, cwd: Path, attach: Attach = Attach()) -> Predicted:
        return predicted(self._side({
            "action": "predict", "model_class": model_class(weights), "weights": str(weights),
            "resolution": imgsz, "device": _device(device), "images": [str(p) for p in images],
            "labels": labels, "threshold": MIN_CONFIDENCE,
        }, cwd=cwd, attach=attach))

    def export(self, weights: Path, family: Family, imgsz: int, attach: Attach = Attach()) -> dict:
        return self._side({
            "action": "export", "model_class": model_class(weights), "weights": str(weights),
            "resolution": imgsz, "output_dir": str(weights.parent),
        }, cwd=weights.parent, attach=attach)

    def _side(self, args: dict, cwd: Path, attach: Attach) -> dict:
        return side_result(RFDETR_COMMAND, SIDE, args, cwd, attach, "rfdetr")

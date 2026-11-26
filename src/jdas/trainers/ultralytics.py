"""Ultralytics as a Trainer: YOLO and RT-DETR, run through `uvx` (ADR 0007).

Ultralytics runs as a separate program, so PyTorch never becomes a jdas
dependency. Training is its `yolo detect train` command; download, test and
export run a short Python snippet inside its environment, which hands its
result back as a JSON file.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from jdas.errors import JdasError
from jdas.train import Attach, nvidia_gpu, run_process, weights_cache
from jdas.training_run import Family

# The Ultralytics class that loads each family's weights: RT-DETR has its own.
MODEL_CLASSES = {"yolo": "YOLO", "rt-detr": "RTDETR"}

# One cached environment for every step. The export needs onnx and onnxslim, and
# checks its result with onnxruntime (which it would otherwise install itself, slowly).
ULTRALYTICS = [
    "uvx", "--from", "ultralytics@latest", "--with", "onnx", "--with", "onnxslim", "--with", "onnxruntime",
]


def train_command(model: str, data: Path, run_dir: Path, device: str, settings: dict) -> list[str]:
    arguments = [f"{key}={value}" for key, value in settings.items()]
    return [
        *ULTRALYTICS, "yolo", "detect", "train", f"model={model}", f"data={data}", *arguments,
        f"device={device}", f"project={run_dir.parent}", f"name={run_dir.name}", "exist_ok=True",
    ]


# Runs inside the Ultralytics environment: download, test or export, then write the result as JSON.
_SNIPPET = r'''
import json, sys
from pathlib import Path
args = json.loads(sys.argv[1])
import ultralytics
if args["action"] == "download":
    from ultralytics.utils.downloads import attempt_download_asset
    result = {"version": ultralytics.__version__,
              "path": str(Path(attempt_download_asset(args["name"])).resolve())}
elif args["action"] == "evaluate":
    model = getattr(ultralytics, args["model_class"])(args["weights"])
    r = model.val(data=args["data"], split=args["split"], imgsz=args["imgsz"], device=args["device"],
                  project=args["project"], name=args["name"], exist_ok=True)
    nt, ni = r.nt_per_class, r.nt_per_image
    # Precision and recall are measured at the Confidence threshold with the best mean F1 (smoothed),
    # read off the F1 curve; any of it missing in this Ultralytics version leaves it out (ADR 0022).
    f1 = getattr(r.box, "f1", None)
    confidence = None
    try:
        px, curve = r.box.px, r.box.f1_curve
        if len(curve):
            mean = curve.mean(0)
            try:
                from ultralytics.utils.metrics import smooth
                mean = smooth(mean, 0.1)
            except ImportError:
                pass
            confidence = float(px[int(mean.argmax())])
    except (AttributeError, TypeError, ValueError, IndexError):
        confidence = None
    def scores(label, p, rc, m50, m, images, instances, f):
        return {"label": label, "images": images, "instances": instances, "precision": float(p),
                "recall": float(rc), "map50": float(m50), "map50_95": float(m),
                "f1": None if f is None else float(f)}
    labels = []
    for i, c in enumerate(r.ap_class_index):
        c = int(c)
        labels.append(scores(r.names[c], *r.class_result(i),
                             None if ni is None else int(ni[c]), None if nt is None else int(nt[c]),
                             None if f1 is None or len(f1) <= i else f1[i]))
    overall = scores("all", r.box.mp, r.box.mr, r.box.map50, r.box.map, None,
                     None if nt is None else int(nt.sum()), None if f1 is None or not len(f1) else f1.mean())
    result = {"version": ultralytics.__version__, "overall": overall, "labels": labels, "confidence": confidence}
else:
    model = getattr(ultralytics, args["model_class"])(args["weights"])
    result = {"version": ultralytics.__version__,
              "onnx": str(model.export(format="onnx", imgsz=args["imgsz"]))}
with open(args["out"], "w") as f:
    json.dump(result, f)
'''


def model_class(family: Family) -> str:
    """The Ultralytics class that loads `family`'s weights, by name."""
    try:
        return MODEL_CLASSES[family.name]
    except KeyError:
        raise JdasError(f"Ultralytics does not train the {family.title} family") from None


class Ultralytics:
    """Runs Ultralytics through uvx."""

    def has_gpu(self) -> bool:
        return nvidia_gpu()

    def download(self, name: str, folder: Path, attach: Attach = Attach()) -> Path:
        # Ultralytics downloads a bare name into its working folder.
        return Path(self._snippet({"action": "download", "name": name}, cwd=folder, attach=attach)["path"])

    def train(self, model: str, data: Path, run_dir: Path, device: str, settings: dict,
              attach: Attach = Attach()) -> int:
        # Every path is absolute; the working folder only decides where Ultralytics puts what it
        # downloads by itself (the small model of its AMP check). A folder of the Weights cache, so
        # that is kept once per machine, but not the cache itself: a download stopped halfway
        # must never pass for a cached model (ADR 0018).
        workdir = weights_cache() / ".ultralytics"
        workdir.mkdir(parents=True, exist_ok=True)
        return run_process(train_command(model, data, run_dir, device, settings), cwd=workdir, attach=attach)

    def evaluate(self, weights: Path, data: Path, split: str, run_dir: Path, device: str, family: Family,
                 imgsz: int, attach: Attach = Attach()) -> dict:
        return self._snippet({
            "action": "evaluate", "weights": str(weights), "data": str(data), "split": split,
            "imgsz": imgsz, "device": device, "project": str(run_dir), "name": split,
            "model_class": model_class(family),
        }, cwd=run_dir, attach=attach)

    def export(self, weights: Path, family: Family, imgsz: int, attach: Attach = Attach()) -> dict:
        return self._snippet(
            {"action": "export", "weights": str(weights), "imgsz": imgsz, "model_class": model_class(family)},
            cwd=weights.parent, attach=attach,
        )

    def _snippet(self, args: dict, cwd: Path, attach: Attach) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            code = run_process([*ULTRALYTICS, "python", "-c", _SNIPPET, json.dumps({**args, "out": str(out)})],
                        cwd=cwd, attach=attach)
            if code != 0 or not out.is_file():
                raise JdasError(f"Ultralytics failed (exit code {code}); see its output above")
            return json.loads(out.read_text())

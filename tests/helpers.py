"""Stand-ins and builders shared by the training tests: Training sets, Pools, Trainers and runs."""

import json

from conftest import make_image

from joda.box import Box
from joda.cli import main
from joda.detector import Prediction
from joda.pool import Pool, TestReserve
from joda.scoring import label_boxes
from joda.trainers.base import Predicted, StopWithoutTesting

DATA_YAML = 'train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: "cat"\n  1: "dog"\n'


def training_set(root, data_yaml=DATA_YAML, splits=("train", "val", "test")):
    """A YOLO Training set with one image per Split, holding one dog Box at 0.5 0.5 0.2 0.2."""
    for split in splits:
        make_image(root / "images" / split, "a.jpg")
        labels = root / "labels" / split
        labels.mkdir(parents=True, exist_ok=True)
        (labels / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    if data_yaml is not None:
        (root / "data.yaml").write_text(data_yaml)
    return root


def a_pool(tmp_path):
    """90 images with one cat Box each and 10 Background images; 9 and 1 of them reserved for Test."""
    folder = tmp_path / "pool"
    folder.mkdir()
    annotations = {f"p{i:03d}.jpg": [Box("cat", 0.5, 0.5, 0.2, 0.2)] for i in range(90)}
    annotations |= {f"n{i:03d}.jpg": [] for i in range(10)}
    for name in annotations:
        make_image(folder, name)
    reserved = {f"p{i:03d}.jpg" for i in range(9, 90, 10)} | {"n000.jpg"}
    Pool.create(folder, ["cat", "dog"], annotations,
                reserve=TestReserve(reserved=reserved, not_reserved=set(annotations) - reserved))
    return folder


def a_run(runs, name, model, family="rf-detr", imgsz=576):
    """A finished RF-DETR run's folder with its record and weights, as an earlier run to continue from."""
    weights = runs / name / "weights"
    weights.mkdir(parents=True)
    (weights / "checkpoint_best_total.pth").write_bytes(b"total")
    (runs / name / "joda_train.json").write_text(json.dumps(
        {"family": family, "model": model, "settings": {"imgsz": imgsz}}))
    return weights / "checkpoint_best_total.pth"


class FakeTrainer:
    """Stands in for Ultralytics: writes best.pt and records what it was asked.

    It predicts every Box of the label files at 0.9, and one extra Box at just below
    `confidence`, so joda scores 1.0 everywhere at the Confidence threshold `confidence`.
    """

    def __init__(self, gpu=True, interrupt=None, exit_code=0, confidence=0.18):
        self.confidence = confidence
        self.gpu = gpu
        self.interrupt = interrupt  # None, "before" or "after" the first best.pt, or "term" (SIGTERM) after it
        self.exit_code = exit_code
        self.calls = []
        self.downloads = []  # the names downloaded, apart from `calls`
        self.attached = []  # the Attach each step was given
        self.during = None  # called while training, with the run folder
        self.sizes = []  # (step, imgsz) of every test and export

    def has_gpu(self):
        return self.gpu

    def download(self, name, folder, attach):
        """Writes the weights into `folder`, as Ultralytics does from its working folder."""
        self.downloads.append(name)
        (folder / name).write_bytes(b"pretrained " + name.encode())
        return folder / name

    def train(self, model, data, run_dir, device, family, settings, attach):
        self.calls.append(("train", model, data, run_dir, device))
        self.settings = settings
        self.attached.append(attach)
        if self.during:
            self.during(run_dir)
        if self.interrupt == "before":
            raise KeyboardInterrupt
        (run_dir / "weights").mkdir(parents=True)
        (run_dir / "weights" / "best.pt").write_bytes(b"weights")
        if self.interrupt == "after":
            raise KeyboardInterrupt
        if self.interrupt == "term":
            raise StopWithoutTesting
        return self.exit_code

    def predict(self, weights, images, labels, family, imgsz, device, cwd, attach):
        self.attached.append(attach)
        self.sizes.append(("predict", imgsz))
        self.calls.append(("predict", weights.name, images[0].parent.name, device, family.name))
        predictions = {}
        for image in images:
            boxes = label_boxes(image, dict(enumerate(labels)))
            found = [Prediction(box, 0.9) for box in boxes]
            if boxes:
                found.append(Prediction(Box(boxes[0].label, 0.05, 0.05, 0.05, 0.05), round(self.confidence - 0.01, 2)))
            predictions[str(image)] = found
        return Predicted("8.4.215", predictions)

    def export(self, weights, family, imgsz, attach):
        self.attached.append(attach)
        self.sizes.append(("export", imgsz))
        self.calls.append(("export", weights.name, family.name))
        onnx = weights.with_suffix(".onnx")
        onnx.write_bytes(b"onnx")
        return {"version": "8.4.215", "onnx": str(onnx)}


class FakeRFDETR(FakeTrainer):
    """Writes the checkpoints rfdetr writes, the best total one only when training ends."""

    def train(self, model, data, run_dir, device, family, settings, attach):
        self.calls.append(("train", model, data, run_dir, device))
        self.settings = settings
        weights = run_dir / "weights"
        weights.mkdir(parents=True)
        (weights / "checkpoint_best_ema.pth").write_bytes(b"ema")
        if self.interrupt == "after":
            raise KeyboardInterrupt
        (weights / "checkpoint_best_total.pth").write_bytes(b"total")
        return self.exit_code


def run(argv, trainer=None, answers=()):
    """`joda train ARGV` with `trainer`, answering its questions with `answers` in turn."""
    trainer = trainer or FakeTrainer()
    questions = []
    answers = list(answers)

    def ask(question):
        questions.append(question)
        return answers.pop(0)

    code = main(["train", *argv], trainer=trainer, ask=ask)
    return code, trainer, questions


def actions(trainer):
    return [call[0] for call in trainer.calls]

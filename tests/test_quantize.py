"""`joda quantize`: a Quantized model of a run's ONNX export, scored as it is made (ADR 0048, 0054)."""

import json

import numpy as np
import pytest

from conftest import make_image
from joda.cli import main
from joda.errors import JodaError
from joda.lock import hold
from joda.training_run import best_confidence, label_thresholds, run_of_model

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from joda.quantize import quantize_run  # noqa: E402

NAMES = {"names": "{0: 'cat', 1: 'dog'}", "task": "detect", "imgsz": "[64, 64]"}
RUN = "001-yolo26n"


def a_model(path, metadata=NAMES):
    """A YOLO-shaped detect model with a Conv to convert: one dog Box at 0.5 0.5 0.2 0.2 on every image, at 0.9."""
    bias = np.array([32, 32, 12.8, 12.8, 0.05, 0.9], np.float32)  # cx, cy, w, h in pixels of 64x64; cat, dog
    weights = np.zeros((6, 3, 1, 1), np.float32)
    nodes = [
        helper.make_node("Conv", ["images", "W", "B"], ["conv"], name="/model.0/conv/Conv"),
        helper.make_node("AveragePool", ["conv"], ["pooled"], kernel_shape=[8, 8], strides=[8, 8],
                         name="/model.0/pool"),
        helper.make_node("Reshape", ["pooled", "shape"], ["output0"], name="/model.1/Reshape"),
    ]
    graph = helper.make_graph(
        nodes, "fake",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, 64])],
        [numpy_helper.from_array(weights, "W"), numpy_helper.from_array(bias, "B"),
         numpy_helper.from_array(np.array([1, 6, 64], np.int64), "shape")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    for key, value in metadata.items():
        model.metadata_props.add(key=key, value=value)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def a_project(tmp_path, exported=True, family="yolo"):
    """A Project with one finished run: its own Training set (3 images per Split, one dog Box each) and its export."""
    project = tmp_path / "birds"
    project.mkdir()
    (project / "joda_project.json").write_text(json.dumps({"version": 1}))
    run = project / "runs" / RUN
    training_set = run / "training_set"
    for split in ("train", "val", "test"):
        for n in range(3):
            make_image(training_set / "images" / split, f"{n}.jpg", size=(64, 64))
            labels = training_set / "labels" / split
            labels.mkdir(parents=True, exist_ok=True)
            (labels / f"{n}.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    (training_set / "data.yaml").write_text(
        'train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: "cat"\n  1: "dog"\n')
    export = a_model(run / "weights" / "best.onnx") if exported else None
    (run / "joda_train.json").write_text(json.dumps({
        "family": family, "trainer": "ultralytics", "labels": ["cat", "dog"], "settings": {"imgsz": 64},
        "training_set": str(training_set), "test_fingerprint": "abc123", "onnx": str(export) if export else None,
    }))
    return project


def quantized(project, said=None, precision="fp16"):
    return quantize_run(project, RUN, precision, "joda quantize birds 001-yolo26n",
                        say=(said.append if said is not None else lambda _: None))


def test_the_fp16_model_is_kept_in_the_runs_models_folder_with_its_record(tmp_path):
    project = a_project(tmp_path)
    made = quantized(project)

    folder = project / "runs" / RUN / "models" / "fp16"
    assert made.folder == folder
    assert sorted(p.name for p in folder.iterdir()) == ["joda_model.json", "model.onnx"]
    record = json.loads((folder / "joda_model.json").read_text())
    assert record["version"] == 1
    assert record["precision"] == "fp16"
    assert record["from"] == "weights/best.onnx"
    assert record["method"]["tool"] == "onnxruntime.transformers.float16"
    assert record["labels"] == ["cat", "dog"]
    assert record["imgsz"] == 64
    assert record["test"]["split"] == "test"
    assert record["test"]["test_fingerprint"] == "abc123"
    assert record["test"]["images"] == 3
    assert record["test"]["scorer"] == "joda"
    assert record["test"]["overall"]["map50"] == pytest.approx(1.0)
    assert record["baseline"]["overall"]["map50"] == pytest.approx(1.0)
    # Nothing half made is left behind.
    assert [p.name for p in (project / "runs" / RUN / "models").iterdir()] == ["fp16"]


def test_the_weights_are_fp16_but_the_input_and_output_stay_fp32_and_the_metadata_is_kept(tmp_path):
    made = quantized(a_project(tmp_path))

    model = onnx.load(str(made.folder / "model.onnx"))
    assert TensorProto.FLOAT16 in {t.data_type for t in model.graph.initializer}
    assert model.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert {p.key: p.value for p in model.metadata_props} == NAMES


def test_inspect_and_suggestions_find_the_quantized_models_own_thresholds_and_its_run(tmp_path):
    project = a_project(tmp_path)
    made = quantized(project)
    model = made.folder / "model.onnx"
    record = json.loads((made.folder / "joda_model.json").read_text())

    dog = next(row for row in record["test"]["labels"] if row["label"] == "dog")
    assert label_thresholds(model) == {"dog": dog["own"]["confidence"]}
    assert best_confidence(model) == record["test"]["confidence"]
    assert run_of_model(model) == project / "runs" / RUN
    assert run_of_model(project / "runs" / RUN / "weights" / "best.onnx") == project / "runs" / RUN


def test_making_it_again_replaces_the_one_before(tmp_path):
    project = a_project(tmp_path)
    first = json.loads((quantized(project).folder / "joda_model.json").read_text())
    (project / "runs" / RUN / "models" / "fp16" / "stale.txt").write_text("from before")

    second = json.loads((quantized(project).folder / "joda_model.json").read_text())

    folder = project / "runs" / RUN / "models" / "fp16"
    assert not (folder / "stale.txt").exists()
    assert second["sha256"] == first["sha256"]
    assert [p.name for p in folder.parent.iterdir()] == ["fp16"]


def test_a_run_without_an_onnx_export_is_refused(tmp_path):
    project = a_project(tmp_path, exported=False)
    with pytest.raises(JodaError, match="no ONNX export"):
        quantized(project)
    assert not (project / "runs" / RUN / "models").exists()


def test_a_run_whose_training_set_is_gone_is_refused(tmp_path):
    import shutil

    project = a_project(tmp_path)
    shutil.rmtree(project / "runs" / RUN / "training_set")
    with pytest.raises(JodaError, match="Training set is gone"):
        quantized(project)


def test_it_waits_while_a_run_trains(tmp_path):
    project = a_project(tmp_path)
    other = project / "runs" / "002-yolo26m"
    other.mkdir()
    with hold(other / "joda_train.lock", "joda train yolo birds", "{holder}"):
        with pytest.raises(JodaError, match="training, testing or quantizing"):
            quantized(project)


def test_it_waits_while_a_run_is_tested_or_quantized(tmp_path):
    project = a_project(tmp_path)
    with hold(project / "runs" / RUN / "joda_test.lock", "joda test birds 001-yolo26n", "{holder}"):
        with pytest.raises(JodaError, match="joda test birds 001-yolo26n.*training, testing or quantizing"):
            quantized(project)


def test_an_unknown_run_is_refused(tmp_path):
    with pytest.raises(JodaError, match="no Training run '009-yolo26x'"):
        quantize_run(a_project(tmp_path), "009-yolo26x", "fp16", "joda quantize")


def test_the_command_says_what_quantizing_cost(tmp_path, capsys):
    project = a_project(tmp_path)

    assert main(["quantize", str(project), RUN]) == 0

    err = capsys.readouterr().err
    assert f"{RUN}'s FP16 model on the test Split" in err
    assert "Against the export, scored the same way: mAP50-95 1.000 -> 1.000 (+0.000)" in err
    assert f"Quantized model: {project / 'runs' / RUN / 'models' / 'fp16' / 'model.onnx'}" in err


# --- INT8 (ADR 0054) -------------------------------------------------------------------------


def test_the_int8_model_is_kept_with_how_it_was_calibrated(tmp_path):
    project = a_project(tmp_path)
    made = quantized(project, precision="int8")

    assert made.folder == project / "runs" / RUN / "models" / "int8"
    record = json.loads((made.folder / "joda_model.json").read_text())
    assert record["precision"] == "int8"
    method = record["method"]
    assert (method["tool"], method["format"], method["weights"], method["activations"]) == (
        "onnxruntime.quantization", "QDQ", "int8", "uint8")
    assert method["calibration"] == {"split": "val", "images": 3, "seed": 0}
    assert (method["kept_fp32"], method["kept_fp32_nodes"]) == ("detect-head-decoding", 1)
    assert record["test"]["overall"]["map50"] == pytest.approx(1.0)
    assert [p.name for p in (project / "runs" / RUN / "models").iterdir()] == ["int8"]


def test_int8_quantizes_the_convs_but_keeps_the_heads_decoding_in_fp32(tmp_path):
    made = quantized(a_project(tmp_path), precision="int8")

    model = onnx.load(str(made.folder / "model.onnx"))
    made_by = {output: node for node in model.graph.node for output in node.output}
    conv = next(node for node in model.graph.node if node.op_type == "Conv")
    head = next(node for node in model.graph.node if node.name == "/model.1/Reshape")
    assert made_by[conv.input[1]].op_type == "DequantizeLinear"  # its weights are INT8
    quantized_tensors = {node.input[0] for node in model.graph.node if node.op_type == "QuantizeLinear"}
    assert "conv" in quantized_tensors  # the Conv's output too
    assert head.output[0] not in quantized_tensors  # the head's decoding is not
    assert model.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert NAMES.items() <= {p.key: p.value for p in model.metadata_props}.items()  # ONNX Runtime adds its own


def test_int8_is_refused_for_a_run_that_is_not_yolo_but_fp16_is_not(tmp_path):
    project = a_project(tmp_path, family="rf-detr")
    with pytest.raises(JodaError, match="INT8 is made for YOLO runs only.*rf-detr"):
        quantized(project, precision="int8")
    assert not (project / "runs" / RUN / "models").exists()
    assert quantized(project).folder.name == "fp16"


def test_int8_is_refused_for_an_export_whose_detect_head_cannot_be_found(tmp_path):
    project = a_project(tmp_path)
    export = project / "runs" / RUN / "weights" / "best.onnx"
    model = onnx.load(str(export))
    for node in model.graph.node:
        node.name = node.name.replace("/model.", "/net.")
    onnx.save(model, str(export))

    with pytest.raises(JodaError, match="cannot find the Detect head"):
        quantized(project, precision="int8")
    assert list((project / "runs" / RUN / "models").iterdir()) == []


def test_int8_is_refused_for_an_export_with_a_dynamic_input_size(tmp_path):
    project = a_project(tmp_path)
    export = project / "runs" / RUN / "weights" / "best.onnx"
    model = onnx.load(str(export))
    for dim, name in zip(model.graph.input[0].type.tensor_type.shape.dim[2:], ("height", "width"), strict=True):
        dim.dim_param = name
    onnx.save(model, str(export))

    with pytest.raises(JodaError, match="dynamic input size"):
        quantized(project, precision="int8")
    assert list((project / "runs" / RUN / "models").iterdir()) == []


def test_quantizing_keeps_its_progress_in_the_run_and_removes_it_when_done(tmp_path):
    project = a_project(tmp_path)
    progress = project / "runs" / RUN / "joda_progress.json"
    seen = []

    def say(message):
        if progress.exists():
            seen.append(json.loads(progress.read_text()))

    quantize_run(project, RUN, "int8", "joda quantize", say=say)

    # 3 calibration images, then the export and the INT8 model each on 3 val and 3 test images.
    assert {s["total"] for s in seen} == {15}
    steps = [s["step"] for s in seen]
    assert steps[0] == "calibrating" and "scoring the INT8 model" in steps
    assert seen[-1]["done"] == 9  # calibrated, and the export scored, when the INT8 model's scoring is announced
    assert not progress.exists()


def test_the_progress_is_removed_when_quantizing_fails(tmp_path):
    project = a_project(tmp_path)

    def fail(message):
        if message.startswith("Scoring"):
            raise RuntimeError("stopped")

    with pytest.raises(RuntimeError):
        quantize_run(project, RUN, "fp16", "joda quantize", say=fail)
    assert not (project / "runs" / RUN / "joda_progress.json").exists()

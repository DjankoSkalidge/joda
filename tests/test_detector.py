"""Reading YOLO ONNX exports: the maths in numpy, then a tiny real model through ONNX Runtime."""

import numpy as np
import pytest
from PIL import Image

from joda import detector
from joda.box import Box
from joda.errors import JodaError


def test_letterbox_keeps_the_shape_and_centres_the_image():
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    boxed, transform = detector.letterbox(image, 64, 64)
    assert boxed.shape == (64, 64, 3)
    assert transform.scale == pytest.approx(0.32)
    assert (transform.left, transform.top) == (0, 16)
    assert boxed[0, 0, 0] == 114 and boxed[32, 32, 0] == 255


def test_boxes_map_back_to_the_original_image():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    _, transform = detector.letterbox(image, 64, 64)
    original = np.array([[20.0, 10.0, 120.0, 90.0]])
    in_model = original * transform.scale + [transform.left, transform.top] * 2
    assert transform.to_image(in_model, 200, 100) == pytest.approx(original)


def test_boxes_are_clipped_to_the_image():
    transform = detector.Letterbox(scale=1.0, left=0, top=0)
    assert transform.to_image(np.array([[-5.0, -5.0, 300.0, 300.0]]), 200, 100).tolist() == [
        [0, 0, 200, 100]
    ]


def test_non_max_suppression_keeps_the_best_of_overlapping_boxes_per_label():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10], [50, 50, 60, 60]], dtype=float)
    scores = np.array([0.8, 0.9, 0.7, 0.6])
    labels = np.array([0, 0, 1, 0])
    kept = detector.non_max_suppression(boxes, scores, labels)
    assert sorted(kept.tolist()) == [1, 2, 3]


def standard_output(rows):
    """Build a (1, 4 + labels, N) output from (cx, cy, w, h, score per label) rows."""
    return np.array(rows, dtype=np.float32).T[None]


def test_standard_output_is_decoded_and_deduplicated():
    output = standard_output([
        [50, 50, 20, 20, 0.9, 0.1],
        [51, 51, 20, 20, 0.8, 0.1],  # duplicate of the first
        [10, 10, 4, 4, 0.1, 0.7],
        [90, 90, 4, 4, 0.1, 0.1],  # below the minimum score
    ])
    boxes, scores, labels = detector.decode(output, label_count=2, min_score=0.25)
    assert boxes.tolist() == [[40, 40, 60, 60], [8, 8, 12, 12]]
    assert scores == pytest.approx([0.9, 0.7])
    assert labels.tolist() == [0, 1]


def test_filtered_output_gives_the_same_boxes():
    output = np.array([[[40, 40, 60, 60, 0.9, 0], [8, 8, 12, 12, 0.7, 1], [0, 0, 0, 0, 0.0, 0]]],
                      dtype=np.float32)
    boxes, scores, labels = detector.decode(output, label_count=2, min_score=0.25)
    assert boxes.tolist() == [[40, 40, 60, 60], [8, 8, 12, 12]]
    assert labels.tolist() == [0, 1]


def test_rtdetr_output_is_scaled_from_fractions_of_the_model_input():
    # As measured on a real export: centre-x, centre-y, width, height as fractions, score, label.
    output = np.array([[[0.5, 0.25, 0.5, 0.25, 0.9, 1], [0.1, 0.1, 0.1, 0.1, 0.1, 0]]], dtype=np.float32)
    boxes, scores, labels = detector.decode_rtdetr(output, width=64, height=32, min_score=0.25)
    assert boxes.tolist() == [[16, 4, 48, 12]]
    assert scores == pytest.approx([0.9])
    assert labels.tolist() == [1]


def test_rtdetr_duplicates_are_removed():
    row = [0.5, 0.5, 0.2, 0.2, 0.9, 0]
    boxes, _, _ = detector.decode_rtdetr(np.array([[row, row]], dtype=np.float32), 64, 64, 0.25)
    assert len(boxes) == 1


def test_rtdetr_models_are_recognised_by_their_description():
    assert detector.is_rtdetr("Ultralytics rt-detr-l model ")
    assert detector.is_rtdetr("Ultralytics RTDETR-x model trained on data.yaml")
    assert not detector.is_rtdetr("Ultralytics YOLO26n model trained on data.yaml")
    assert not detector.is_rtdetr("")


def test_an_unknown_output_layout_is_an_error():
    with pytest.raises(detector.UnsupportedOutput):
        detector.decode(np.zeros((1, 40, 100), dtype=np.float32), label_count=2, min_score=0.25)


def test_label_names_are_read_from_the_metadata():
    assert detector.parse_names("{0: 'car', 1: 'traffic light'}") == {0: "car", 1: "traffic light"}
    assert detector.parse_names("['car', 'truck']") == {0: "car", 1: "truck"}
    with pytest.raises(ValueError):
        detector.parse_names("not names")


def test_input_size_comes_from_the_shape_then_the_metadata():
    assert detector.input_size([1, 3, 480, 640], None) == (640, 480)
    assert detector.input_size([1, 3, "height", "width"], "[320, 416]") == (416, 320)
    assert detector.input_size([1, 3, "height", "width"], None) == (640, 640)


def test_a_pixel_box_becomes_a_normalised_prediction():
    prediction = detector.to_prediction(np.array([50.0, 25.0, 150.0, 75.0]), 0.876543, "car", 200, 100)
    assert prediction == detector.Prediction(Box("car", 0.5, 0.5, 0.5, 0.5), 0.8765)


# A tiny real ONNX model whose output is a fixed constant, with Ultralytics-style metadata.

def tiny_model(path, output, metadata):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    output = np.asarray(output, dtype=np.float32)
    nodes = [
        helper.make_node("ReduceSum", ["images"], ["total"], keepdims=0),
        helper.make_node("Constant", [], ["zero"], value=numpy_helper.from_array(np.float32(0))),
        helper.make_node("Mul", ["total", "zero"], ["nothing"]),
        helper.make_node("Constant", [], ["fixed"], value=numpy_helper.from_array(output)),
        helper.make_node("Add", ["fixed", "nothing"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(output.shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    for key, value in metadata.items():
        model.metadata_props.add(key=key, value=value)
    onnx.save(model, path)
    return path


NAMES = {"names": "{0: 'car', 1: 'truck'}", "task": "detect", "imgsz": "[64, 64]"}


def test_a_real_model_gives_predictions_normalised_to_the_original_image(tmp_path):
    # In the 64 x 64 model input, a car box at 16..48 x 24..40.
    model = tiny_model(tmp_path / "m.onnx", standard_output([[32, 32, 32, 16, 0.9, 0.0]]), NAMES)
    loaded = detector.load_detector(model, min_score=0.05)
    assert loaded.labels == ["car", "truck"]
    # A 256 x 128 image is scaled by 0.25 and padded 16 px above and below:
    # the box is 64..192 x 32..96 in its pixels.
    [found] = loaded.predict(Image.new("RGB", (256, 128)))
    assert found.box.label == "car"
    assert found.confidence == pytest.approx(0.9)
    assert (found.box.cx, found.box.cy, found.box.w, found.box.h) == pytest.approx((0.5, 0.5, 0.5, 0.5))


def test_a_real_rtdetr_model_gives_predictions_normalised_to_the_original_image(tmp_path):
    # A car centred in the 64 x 64 input, half its width and a quarter of its height.
    output = [[[0.5, 0.5, 0.5, 0.25, 0.9, 0], [0.5, 0.5, 0.1, 0.1, 0.01, 1]]]
    model = tiny_model(tmp_path / "m.onnx", output,
                       {**NAMES, "description": "Ultralytics rt-detr-l model trained on data.yaml"})
    loaded = detector.load_detector(model, min_score=0.05)
    # A 256 x 128 image is scaled by 0.25 and padded 16 px above and below, so the
    # 32 x 16 px box in the input is 128 x 64 px in the image.
    [found] = loaded.predict(Image.new("RGB", (256, 128)))
    assert found.box.label == "car"
    assert (found.box.cx, found.box.cy, found.box.w, found.box.h) == pytest.approx((0.5, 0.5, 0.5, 0.5))


def test_a_model_without_label_names_is_refused(tmp_path):
    model = tiny_model(tmp_path / "m.onnx", standard_output([[32, 32, 32, 16, 0.9, 0.0]]), {})
    with pytest.raises(detector.ModelUnavailable, match="no label names"):
        detector.load_detector(model, 0.05)


def test_a_segmentation_model_is_refused(tmp_path):
    model = tiny_model(tmp_path / "m.onnx", standard_output([[32, 32, 32, 16, 0.9, 0.0]]),
                       {**NAMES, "task": "segment"})
    with pytest.raises(detector.ModelUnavailable, match="segment model"):
        detector.load_detector(model, 0.05)


def test_a_model_with_an_unreadable_output_is_refused_when_loaded(tmp_path):
    model = tiny_model(tmp_path / "m.onnx", np.zeros((1, 40, 10)), NAMES)
    with pytest.raises(detector.ModelUnavailable, match="cannot read"):
        detector.load_detector(model, 0.05)


def test_a_file_that_is_not_a_model_is_refused(tmp_path):
    pytest.importorskip("onnxruntime")
    model = tmp_path / "m.onnx"
    model.write_bytes(b"not a model")
    with pytest.raises(detector.ModelUnavailable, match="cannot load"):
        detector.load_detector(model, 0.05)


def test_a_missing_model_file_is_refused(tmp_path):
    with pytest.raises(detector.ModelUnavailable, match="no model file"):
        detector.load_detector(tmp_path / "missing.onnx", 0.05)


def test_without_onnxruntime_the_error_says_how_to_install_it(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_onnxruntime(name, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError("No module named 'onnxruntime'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_onnxruntime)
    model = tmp_path / "m.onnx"
    model.write_bytes(b"anything")
    with pytest.raises(JodaError, match="--extra inspect"):
        detector.load_detector(model, 0.05)


# --- RF-DETR exports (ADR 0031) ------------------------------------------------------------------

RFDETR_META = {
    "schema_version": 1, "producer_version": "1.12.1", "task": "detect", "input_shape": [1, 3, 64, 64],
    "outputs": {"pred_boxes": "dets", "pred_logits": "labels"}, "means": [0.485, 0.456, 0.406],
    "stds": [0.229, 0.224, 0.225], "pixel_scale": 1 / 255, "channel_order": "RGB",
    "resize_interpolation": "bilinear", "resize_antialias": False, "class_names": ["car", "truck"],
    "num_classes": 2, "num_select": 300, "box_format": "cxcywh_normalized",
}


def logit(p):
    return float(np.log(p / (1 - p)))


def test_rfdetr_scores_are_a_sigmoid_per_label_without_the_background_slot():
    boxes = np.array([[[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]], np.float32)
    logits = np.array([[[logit(0.9), logit(0.6), logit(0.99)],  # car and truck at once; background ignored
                        [logit(0.01), logit(0.02), logit(0.9)],  # only background: nothing
                        [logit(0.3), logit(0.04), 5.0]]], np.float32)

    found, scores, labels = detector.decode_rfdetr(boxes, logits, 2, min_score=0.05, top_k=300)

    assert scores == pytest.approx([0.9, 0.6, 0.3])
    assert labels.tolist() == [0, 1, 0]
    assert found == pytest.approx(np.array([[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2], [0.8, 0.8, 0.1, 0.1]]))
    _, scores, _ = detector.decode_rfdetr(boxes, logits, 2, min_score=0.05, top_k=2)
    assert scores == pytest.approx([0.9, 0.6])  # the most confident (query, label) pairs only


def test_rfdetr_output_with_the_wrong_number_of_label_slots_is_an_error():
    with pytest.raises(detector.UnsupportedOutput):
        detector.decode_rfdetr(np.zeros((1, 3, 4)), np.zeros((1, 3, 5)), 2, 0.05, 300)


def test_rfdetr_images_are_stretched_bilinearly_without_antialiasing():
    ramp = np.array([[[0, 0, 0], [100, 100, 100]]], np.uint8)  # 1 x 2

    assert detector.stretch(ramp, 4, 1)[0, :, 0].tolist() == pytest.approx([0, 25, 75, 100])
    assert detector.stretch(np.zeros((30, 50, 3), np.uint8), 64, 64).shape == (64, 64, 3)


def test_rfdetr_metadata_it_cannot_read_is_refused():
    import json

    with pytest.raises(ValueError, match="box_format 'xyxy'"):
        detector.rfdetr_layout(json.dumps({**RFDETR_META, "box_format": "xyxy"}))
    with pytest.raises(ValueError, match="without label names"):
        detector.rfdetr_layout(json.dumps({**RFDETR_META, "class_names": []}))
    with pytest.raises(ValueError, match="cannot read"):
        detector.rfdetr_layout("{not json")


def tiny_rfdetr_model(path, boxes, logits, meta=RFDETR_META):
    """A tiny real ONNX model with rfdetr's two outputs, fixed, and its metadata."""
    import json

    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    boxes, logits = np.asarray(boxes, np.float32), np.asarray(logits, np.float32)
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["total"], keepdims=0),
        helper.make_node("Constant", [], ["zero"], value=numpy_helper.from_array(np.float32(0))),
        helper.make_node("Mul", ["total", "zero"], ["nothing"]),
        helper.make_node("Constant", [], ["b"], value=numpy_helper.from_array(boxes)),
        helper.make_node("Constant", [], ["l"], value=numpy_helper.from_array(logits)),
        helper.make_node("Add", ["b", "nothing"], ["dets"]),
        helper.make_node("Add", ["l", "nothing"], ["labels"]),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("dets", TensorProto.FLOAT, list(boxes.shape)),
         helper.make_tensor_value_info("labels", TensorProto.FLOAT, list(logits.shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    model.metadata_props.add(key="rfdetr_inference", value=json.dumps(meta))
    onnx.save(model, path)
    return path


def test_a_real_rfdetr_model_gives_predictions_as_fractions_of_the_original_image(tmp_path):
    # A truck centred, half the input's width and a quarter of its height; and a query only background.
    model = tiny_rfdetr_model(tmp_path / "m.onnx", [[[0.5, 0.5, 0.5, 0.25], [0.1, 0.1, 0.1, 0.1]]],
                              [[[logit(0.01), logit(0.8), logit(0.5)], [logit(0.01), logit(0.01), 9.0]]])
    loaded = detector.load_detector(model, min_score=0.05)

    assert loaded.labels == ["car", "truck"] and loaded.input_size == (64, 64) and not loaded.rtdetr
    # Stretched, not letterboxed: the fractions of the input are the fractions of a 256 x 128 image.
    [found] = loaded.predict(Image.new("RGB", (256, 128)))
    assert found.box.label == "truck" and found.confidence == pytest.approx(0.8)
    assert (found.box.cx, found.box.cy, found.box.w, found.box.h) == pytest.approx((0.5, 0.5, 0.5, 0.25))


def test_an_rfdetr_model_with_metadata_it_cannot_read_is_refused_when_loaded(tmp_path):
    model = tiny_rfdetr_model(tmp_path / "m.onnx", np.zeros((1, 1, 4)), np.zeros((1, 1, 3)),
                              {**RFDETR_META, "channel_order": "BGR"})
    with pytest.raises(detector.ModelUnavailable, match="channel_order 'BGR'"):
        detector.load_detector(model, 0.05)

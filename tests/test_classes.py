"""Training a Label by one of its Attributes: a class per Choice (ADR 0050)."""

import json

import pytest
from helpers import FakeTrainer, a_pool
from helpers import run as train
from PIL import Image

from jdas.box import Box
from jdas.classes import Classes, TrainedClass, choose_classes, classes_of, parse_by
from jdas.cli import main
from jdas.detector import Prediction
from jdas.errors import JdasError
from jdas.inspection import GroundTruthStatus, PoolBoxes
from jdas.pool import Pool
from jdas.project_layout import PROJECT_FILENAME
from jdas.structure import current_test_fingerprint, plan_training_set
from jdas.suggestions import open_suggester

CAT = Box("cat", 0.5, 0.5, 0.2, 0.2)
BY_SIZE = Classes((TrainedClass("cat_big", "cat", "size", "big"), TrainedClass("cat_small", "cat", "size", "small"),
                   TrainedClass("dog", "dog")))


def sized(folder, leave_unset=()):
    """a_pool's cats given a size: the even ones big, the odd ones small."""
    pool = Pool.open(folder)
    pool.add_attribute("cat", "size", ["big", "small"])
    for i in range(90):
        name = f"p{i:03d}.jpg"
        if name not in leave_unset:
            pool.replace_box(name, CAT, CAT.with_value("size", "big" if i % 2 == 0 else "small"))
    return Pool.open(folder)


def project(tmp_path, *leave_unset):
    sized(a_pool(tmp_path), leave_unset)
    (tmp_path / PROJECT_FILENAME).write_text("{}\n")
    return tmp_path


def record(project, run="001-yolo26m"):
    return json.loads((project / "runs" / run / "jdas_train.json").read_text())


# --- the classes ----------------------------------------------------------------------------------

def test_a_label_by_an_attribute_has_a_class_per_choice_in_the_labels_place(tmp_path):
    pool = sized(a_pool(tmp_path))

    classes = choose_classes(pool, ["cat", "dog"], {"cat": "size"})

    assert classes == BY_SIZE
    assert classes.names == ["cat_big", "cat_small", "dog"]
    assert classes.labels == ["cat", "dog"]
    assert classes.boxes([CAT.with_value("size", "small"), Box("bird", 0.1, 0.1, 0.1, 0.1)]) == [
        Box("cat_small", 0.5, 0.5, 0.2, 0.2)]
    assert classes.of(CAT) is None  # unset: no class


def test_a_class_named_as_a_label_is_refused(tmp_path):
    pool = Pool.open(a_pool(tmp_path), labels=["cat", "dog", "cat_big"])
    pool.add_attribute("cat", "size", ["big", "small"])

    with pytest.raises(JdasError, match="cat_big would have the name of a Label"):
        choose_classes(pool, ["cat", "dog", "cat_big"], {"cat": "size"})


def test_classes_are_given_as_label_colon_attribute(tmp_path):
    assert parse_by(["cat:size", " dog : pose "]) == {"cat": "size", "dog": "pose"}
    with pytest.raises(JdasError, match="LABEL:ATTRIBUTE"):
        parse_by(["cat"])
    with pytest.raises(JdasError, match="twice"):
        parse_by(["cat:size", "cat:pose"])


def test_a_run_from_before_attributes_has_its_labels_as_classes():
    assert classes_of({"labels": ["cat", "dog"]}) == Classes.plain(["cat", "dog"])
    assert classes_of({"labels": ["cat_big", "cat_small", "dog"], "classes": BY_SIZE.record()}) == BY_SIZE


def test_renaming_a_choice_leaves_the_classes_unresolved(tmp_path):
    pool = sized(a_pool(tmp_path))
    pool.rename_choice("cat", "size", "big", "large")

    assert BY_SIZE.missing(pool) == ["the Choice big of cat's size"]
    with pytest.raises(JdasError, match="no longer has: the Choice big"):
        BY_SIZE.check_resolves(pool, "run 001")


# --- planning and training ------------------------------------------------------------------------

def test_a_training_set_names_each_box_by_its_class(tmp_path):
    pool = sized(a_pool(tmp_path))

    plan = plan_training_set(pool, seed=1, by={"cat": "size"})

    assert plan.labels == ["cat_big", "cat_small", "dog"]
    assert plan.boxes("p000.jpg") == [Box("cat_big", 0.5, 0.5, 0.2, 0.2)]
    assert plan.boxes("p001.jpg") == [Box("cat_small", 0.5, 0.5, 0.2, 0.2)]
    assert plan.options["classes"] == BY_SIZE.record()


def test_a_box_without_the_attribute_set_stops_training(tmp_path):
    pool = sized(a_pool(tmp_path), leave_unset=("p003.jpg", "p009.jpg"))

    with pytest.raises(JdasError, match="2 cat Boxes have no size.*sort-boxes POOL --label cat --attribute size"):
        plan_training_set(pool, seed=1, by={"cat": "size"})
    plan_training_set(pool, seed=1)  # trained plainly, a cat is a cat


def test_train_records_the_classes_it_trained_on(tmp_path):
    folder = project(tmp_path)

    code, _, _ = train(["yolo", str(folder / "pool"), "-y", "--classes", "cat:size"])

    assert code == 0

    run = record(folder)
    assert run["labels"] == ["cat_big", "cat_small", "dog"]
    assert run["classes"] == BY_SIZE.record()
    assert run["test_fingerprint"] == current_test_fingerprint(Pool.open(folder / "pool"), BY_SIZE)


def test_a_plain_run_records_no_classes(tmp_path):
    folder = project(tmp_path)

    train(["yolo", str(folder / "pool"), "-y"])

    assert record(folder)["classes"] is None


# --- testing, inspecting and suggesting with the run ----------------------------------------------

def test_jdas_test_reads_the_test_reserve_as_the_runs_classes(tmp_path):
    folder = project(tmp_path)
    train(["yolo", str(folder / "pool"), "-y", "--classes", "cat:size"])
    pool = Pool.open(folder / "pool")
    pool.replace_box("p009.jpg", CAT.with_value("size", "small"), CAT.with_value("size", "big"))  # reserved

    assert main(["test", str(folder), "001-yolo26m"], trainer=FakeTrainer()) == 0

    tests = next((folder / "runs" / "001-yolo26m" / "tests").iterdir()) / "training_set"
    assert '0: "cat_big"' in (tests / "data.yaml").read_text()
    assert (tests / "labels" / "test" / "p009.txt").read_text().startswith("0 ")  # big now: class 0


def test_jdas_test_refuses_a_run_whose_choice_is_gone(tmp_path, capsys):
    folder = project(tmp_path)
    train(["yolo", str(folder / "pool"), "-y", "--classes", "cat:size"])
    Pool.open(folder / "pool").rename_choice("cat", "size", "small", "little")

    assert main(["test", str(folder), "001-yolo26m"], trainer=FakeTrainer()) != 0

    assert "the Choice small of cat's size was renamed or removed" in capsys.readouterr().err


def test_inspect_reads_ground_truth_as_the_runs_classes(tmp_path):
    pool = sized(a_pool(tmp_path))

    status, boxes = PoolBoxes(pool, BY_SIZE).lookup("p001.jpg")

    assert status == GroundTruthStatus.ANNOTATED
    assert boxes == [Box("cat_small", 0.5, 0.5, 0.2, 0.2)]


def a_sized_run(tmp_path):
    onnx = tmp_path / "runs" / "001-yolo26m" / "weights" / "best.onnx"
    onnx.parent.mkdir(parents=True)
    onnx.write_bytes(b"onnx")
    (onnx.parent.parent / "jdas_train.json").write_text(json.dumps({
        "onnx": str(onnx), "labels": BY_SIZE.names, "classes": BY_SIZE.record(),
        "metrics": {"confidence": 0.5, "labels": []}}))
    return onnx


class SizedDetector:
    device, labels = "CPU", BY_SIZE.names

    def __init__(self, *predictions):
        self.predictions = list(predictions)

    def predict(self, image):
        return self.predictions


def suggested(onnx, detector, said=None):
    suggester = open_suggester(onnx, ["cat"], lambda model, score: detector, (said if said is not None else []).append)
    return suggester(Image.new("RGB", (10, 10)))


def test_a_class_is_suggested_as_its_label_unset(tmp_path):
    said = []
    detector = SizedDetector(Prediction(Box("cat_small", 0.5, 0.5, 0.2, 0.2), 0.9))

    assert suggested(a_sized_run(tmp_path), detector, said) == [CAT]  # nobody would see the size before it is saved
    assert CAT.values == {}
    assert said[0] == "Suggestions from 001-yolo26m on the CPU: cat_big ≥ 0.50 (the run's shared threshold), " \
                      "cat_small ≥ 0.50 (the run's shared threshold)"


def test_two_classes_on_one_object_are_one_suggestion_where_the_surer_put_it(tmp_path):
    detector = SizedDetector(
        Prediction(Box("cat_big", 0.5, 0.5, 0.2, 0.2), 0.6),
        Prediction(Box("cat_small", 0.51, 0.5, 0.2, 0.2), 0.8),  # the same cat
        Prediction(Box("cat_big", 0.1, 0.1, 0.1, 0.1), 0.7),  # another cat
    )

    assert suggested(a_sized_run(tmp_path), detector) == [
        Box("cat", 0.51, 0.5, 0.2, 0.2), Box("cat", 0.1, 0.1, 0.1, 0.1)]


def test_a_model_believes_only_a_record_naming_its_own_classes(tmp_path):
    from jdas.classes import classes_of_model

    model = tmp_path / "runs" / "001-yolo26m" / "weights" / "best.onnx"
    model.parent.mkdir(parents=True)
    (model.parent.parent / "jdas_train.json").write_text(json.dumps({"labels": BY_SIZE.names,
                                                                    "classes": BY_SIZE.record()}))

    assert classes_of_model(model, BY_SIZE.names) == BY_SIZE
    assert classes_of_model(model, ["cat", "dog"]) == Classes.plain(["cat", "dog"])  # not this run's export
    assert classes_of_model(tmp_path / "loose.onnx", ["cat"]) == Classes.plain(["cat"])  # no run at all

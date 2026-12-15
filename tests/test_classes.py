"""Training a Label by its Attributes: a class per Choice (ADR 0050), or as a Class map names them (ADR 0051)."""

import json

import pytest
from helpers import FakeTrainer, a_pool
from helpers import run as train
from PIL import Image

from joda.box import Box
from joda.classes import Classes, TrainedClass, choose_classes, class_map, classes_of, parse_by
from joda.cli import main
from joda.detector import Prediction
from joda.errors import JodaError
from joda.inspection import GroundTruthStatus, PoolBoxes
from joda.pool import Pool
from joda.project_layout import PROJECT_FILENAME
from joda.structure import current_test_fingerprint, plan_training_set
from joda.suggestions import open_suggester

CAT = Box("cat", 0.5, 0.5, 0.2, 0.2)
BY_SIZE = Classes((TrainedClass.of_values("cat_big", "cat", {"size": "big"}),
                   TrainedClass.of_values("cat_small", "cat", {"size": "small"}), TrainedClass("dog", "dog")))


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
    return json.loads((project / "runs" / run / "joda_train.json").read_text())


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

    with pytest.raises(JodaError, match="cat_big would have the name of a Label"):
        choose_classes(pool, ["cat", "dog", "cat_big"], {"cat": "size"})


def test_classes_are_given_as_label_colon_attribute(tmp_path):
    assert parse_by(["cat:size", " dog : pose "]) == {"cat": "size", "dog": "pose"}
    with pytest.raises(JodaError, match="LABEL:ATTRIBUTE"):
        parse_by(["cat"])
    with pytest.raises(JodaError, match="twice"):
        parse_by(["cat:size", "cat:pose"])


def test_a_run_from_before_attributes_has_its_labels_as_classes():
    assert classes_of({"labels": ["cat", "dog"]}) == Classes.plain(["cat", "dog"])
    assert classes_of({"labels": ["cat_big", "cat_small", "dog"], "classes": BY_SIZE.record()}) == BY_SIZE


def test_a_run_from_adr_0050_records_its_attribute_and_choice():
    recorded = [{"name": "cat_big", "label": "cat", "attribute": "size", "choice": "big"},
                {"name": "cat_small", "label": "cat", "attribute": "size", "choice": "small"},
                {"name": "dog", "label": "dog"}]

    assert classes_of({"classes": recorded}) == BY_SIZE


def test_renaming_a_choice_leaves_the_classes_unresolved(tmp_path):
    pool = sized(a_pool(tmp_path))
    pool.rename_choice("cat", "size", "big", "large")

    assert BY_SIZE.missing(pool) == ["the Choice big of cat's size"]
    with pytest.raises(JodaError, match="no longer has: the Choice big"):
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

    with pytest.raises(JodaError, match="2 cat Boxes have no size.*sort-boxes POOL --label cat --attribute size"):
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

def test_joda_test_reads_the_test_reserve_as_the_runs_classes(tmp_path):
    folder = project(tmp_path)
    train(["yolo", str(folder / "pool"), "-y", "--classes", "cat:size"])
    pool = Pool.open(folder / "pool")
    pool.replace_box("p009.jpg", CAT.with_value("size", "small"), CAT.with_value("size", "big"))  # reserved

    assert main(["test", str(folder), "001-yolo26m"], trainer=FakeTrainer()) == 0

    tests = next((folder / "runs" / "001-yolo26m" / "tests").iterdir()) / "training_set"
    assert '0: "cat_big"' in (tests / "data.yaml").read_text()
    assert (tests / "labels" / "test" / "p009.txt").read_text().startswith("0 ")  # big now: class 0


def test_joda_test_refuses_a_run_whose_choice_is_gone(tmp_path, capsys):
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
    (onnx.parent.parent / "joda_train.json").write_text(json.dumps({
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
    from joda.classes import classes_of_model

    model = tmp_path / "runs" / "001-yolo26m" / "weights" / "best.onnx"
    model.parent.mkdir(parents=True)
    (model.parent.parent / "joda_train.json").write_text(json.dumps({"labels": BY_SIZE.names,
                                                                    "classes": BY_SIZE.record()}))

    assert classes_of_model(model, BY_SIZE.names) == BY_SIZE
    assert classes_of_model(model, ["cat", "dog"]) == Classes.plain(["cat", "dog"])  # not this run's export
    assert classes_of_model(tmp_path / "loose.onnx", ["cat"]) == Classes.plain(["cat"])  # no run at all


# --- the Class map (ADR 0051) ---------------------------------------------------------------------

def aged(folder, leave=(), pool=None):
    """sized cats given an age too: every third one young, the rest old."""
    pool = pool or sized(folder)
    pool.add_attribute("cat", "age", ["young", "old"])
    for i in range(90):
        name = f"p{i:03d}.jpg"
        if name in leave:
            continue
        box = pool.annotation(name)[0]
        pool.replace_box(name, box, box.with_value("age", "young" if i % 3 == 0 else "old"))
    return Pool.open(folder)


BY_SIZE_AND_AGE = {
    "kitten": {"label": "cat", "values": {"age": "young"}},
    "big_cat": {"label": "cat", "values": {"age": "old", "size": "big"}},
    "small_cat": {"label": "cat", "values": {"age": "old", "size": "small"}},
}


def test_a_class_map_names_each_class_by_its_label_and_values(tmp_path):
    pool = aged(a_pool(tmp_path))

    classes = class_map(BY_SIZE_AND_AGE, pool)

    assert classes.names == ["kitten", "big_cat", "small_cat"]
    assert classes.labels == ["cat"]
    young_big = CAT.with_value("size", "big").with_value("age", "young")
    old_small = CAT.with_value("size", "small").with_value("age", "old")
    assert classes.boxes([young_big, old_small, Box("dog", 0.1, 0.1, 0.1, 0.1)]) == [
        Box("kitten", 0.5, 0.5, 0.2, 0.2), Box("small_cat", 0.5, 0.5, 0.2, 0.2)]  # dog is not in the map
    assert classes_of({"classes": classes.record()}) == classes
    assert classes.record()[0] == {"name": "kitten", "label": "cat", "values": {"age": "young"}}


def test_a_class_without_values_is_its_whole_label_under_any_name(tmp_path):
    pool = sized(a_pool(tmp_path))

    classes = class_map({"feline": {"label": "cat"}}, pool)

    assert classes.of(CAT) == "feline"
    assert not classes.is_plain
    assert class_map({"cat": {"label": "cat", "values": {}}}, pool).is_plain


@pytest.mark.parametrize(("raw", "message"), [
    ([], "a Class map is a JSON object"),
    ({"a,b": {"label": "cat"}}, "must not be blank or have a comma"),
    ({"x": {"values": {}}}, "needs a Label"),
    ({"x": {"label": "cat", "colour": "red"}}, "has colour; a class has only label and values"),
    ({"x": {"label": "bird"}}, "names 'bird', not in the Label set"),
    ({"x": {"label": "cat", "values": {"colour": "red"}}}, "cat has no Attribute 'colour'"),
    ({"x": {"label": "cat", "values": {"size": "huge"}}}, "has no Choice 'huge'"),
    ({"dog": {"label": "cat"}}, "the class dog would have the name of a Label"),
    ({"a": {"label": "cat", "values": {"size": "big"}}, "b": {"label": "cat", "values": {"age": "old"}}},
     "a and b could both hold one cat Box"),
    ({"a": {"label": "cat"}, "b": {"label": "cat", "values": {"age": "old"}}}, "a and b could both hold"),
])
def test_a_class_map_is_refused_when(tmp_path, raw, message):
    pool = aged(a_pool(tmp_path))

    with pytest.raises(JodaError, match=message):
        class_map(raw, pool)


def test_a_class_map_naming_a_class_twice_is_refused(tmp_path):
    from joda.classes import read_class_map

    path = tmp_path / "map.json"
    path.write_text('{"a": {"label": "cat"}, "a": {"label": "dog"}}')

    with pytest.raises(JodaError, match="a is named twice"):
        read_class_map(path, sized(a_pool(tmp_path)))


def test_a_training_set_from_a_class_map_trains_its_labels_only(tmp_path):
    pool = aged(a_pool(tmp_path))

    plan = plan_training_set(pool, seed=1, classes=class_map(BY_SIZE_AND_AGE, pool))

    assert plan.labels == ["kitten", "big_cat", "small_cat"]
    assert plan.boxes("p000.jpg") == [Box("kitten", 0.5, 0.5, 0.2, 0.2)]
    assert plan.boxes("p004.jpg") == [Box("big_cat", 0.5, 0.5, 0.2, 0.2)]
    assert plan.options["only_labels"] == ["cat"]
    assert plan.options["classes"][1] == {"name": "big_cat", "label": "cat", "values": {"age": "old", "size": "big"}}


def bred(folder):
    """sized cats given a breed too: by their number, tabby, siamese and persian in turn."""
    pool = sized(folder)
    pool.add_attribute("cat", "breed", ["tabby", "siamese", "persian"])
    for i in range(90):
        name = f"p{i:03d}.jpg"
        box = pool.annotation(name)[0]
        pool.replace_box(name, box, box.with_value("breed", ["tabby", "siamese", "persian"][i % 3]))
    return Pool.open(folder)


BY_BREED = {
    "tabby": {"label": "cat", "values": {"breed": "tabby"}},
    "pedigree": {"label": "cat", "values": {"breed": ["siamese", "persian"]}},
}


def test_a_class_can_hold_several_choices_of_an_attribute(tmp_path):
    pool = bred(a_pool(tmp_path))

    classes = class_map(BY_BREED, pool)

    assert classes.of(CAT.with_value("breed", "persian")) == "pedigree"
    assert classes.of(CAT.with_value("breed", "siamese")) == "pedigree"
    assert classes.of(CAT.with_value("breed", "tabby")) == "tabby"
    assert classes.record()[1] == {"name": "pedigree", "label": "cat", "values": {"breed": ["siamese", "persian"]}}
    assert classes.record()[0]["values"] == {"breed": "tabby"}  # one Choice is recorded as before
    assert classes_of({"classes": classes.record()}) == classes
    plan = plan_training_set(pool, seed=1, classes=classes)
    assert plan.boxes("p001.jpg") == [Box("pedigree", 0.5, 0.5, 0.2, 0.2)]


@pytest.mark.parametrize(("values", "message"), [
    ({"breed": []}, "must map each Attribute to a Choice or a list of Choices"),
    ({"breed": ["siamese", 3]}, "must map each Attribute to a Choice or a list of Choices"),
    ({"breed": ["siamese", "siamese"]}, "asks for siamese twice"),
    ({"breed": ["siamese", "sphynx"]}, "has no Choice 'sphynx'"),
])
def test_a_class_with_a_bad_list_of_choices_is_refused(tmp_path, values, message):
    pool = bred(a_pool(tmp_path))

    with pytest.raises(JodaError, match=message):
        class_map({"x": {"label": "cat", "values": values}}, pool)


def test_classes_overlap_when_their_choices_share_one(tmp_path):
    pool = bred(a_pool(tmp_path))
    raw = {"a": {"label": "cat", "values": {"breed": ["tabby", "siamese"]}},
           "b": {"label": "cat", "values": {"breed": ["siamese", "persian"]}}}

    with pytest.raises(JodaError, match="a and b could both hold one cat Box"):
        class_map(raw, pool)
    apart = {**raw, "a": {"label": "cat", "values": {"breed": ["tabby"], "size": "big"}}}
    apart["c"] = {"label": "cat", "values": {"breed": "tabby", "size": "small"}}
    assert class_map(apart, pool).names == ["a", "b", "c"]


def test_a_choice_removed_from_a_list_leaves_the_classes_unresolved(tmp_path):
    pool = bred(a_pool(tmp_path))
    classes = class_map(BY_BREED, pool)

    pool.rename_choice("cat", "breed", "persian", "longhair")

    assert classes.missing(pool) == ["the Choice persian of cat's breed"]


def test_a_box_in_no_class_stops_training(tmp_path):
    pool = aged(a_pool(tmp_path))
    no_small = {name: spec for name, spec in BY_SIZE_AND_AGE.items() if name != "small_cat"}

    with pytest.raises(JodaError, match=r"Boxes in no class: \d+ cat age=old size=small; add a class"):
        plan_training_set(pool, seed=1, classes=class_map(no_small, pool))


def test_a_box_with_a_value_a_class_asks_for_unset_points_at_sort_boxes(tmp_path):
    pool = aged(a_pool(tmp_path), leave=("p004.jpg",))

    with pytest.raises(JodaError, match="1 cat Box has no age.*--attribute age"):
        plan_training_set(pool, seed=1, classes=class_map(BY_SIZE_AND_AGE, pool))


def test_a_class_map_cannot_go_with_only_labels_or_classes(tmp_path):
    pool = aged(a_pool(tmp_path))

    with pytest.raises(JodaError, match="without --only-labels or --classes"):
        plan_training_set(pool, seed=1, only_labels=["cat"], classes=class_map(BY_SIZE_AND_AGE, pool))


def test_train_takes_a_class_map_on_the_command_line(tmp_path, capsys):
    folder = project(tmp_path)
    aged(folder / "pool", pool=Pool.open(folder / "pool"))
    given = json.dumps(BY_SIZE_AND_AGE)

    code, _, _ = train(["yolo", str(folder / "pool"), "-y", "--class-map", given])

    assert code == 0
    assert record(folder)["labels"] == ["kitten", "big_cat", "small_cat"]
    assert given in record(folder)["command"]  # so the run can be trained again from its record

    code, _, _ = train(["yolo", str(folder / "pool"), "-y", "--class-map", "{"])
    assert code != 0
    assert "the --class-map is not valid JSON" in capsys.readouterr().err


def test_train_and_test_with_a_class_map(tmp_path):
    folder = project(tmp_path)
    aged(folder / "pool", pool=Pool.open(folder / "pool"))
    path = tmp_path / "map.json"
    path.write_text(json.dumps(BY_SIZE_AND_AGE))

    code, _, _ = train(["yolo", str(folder / "pool"), "-y", "--classes-file", str(path)])

    assert code == 0
    run = record(folder)
    assert run["labels"] == ["kitten", "big_cat", "small_cat"]
    classes = classes_of(run)
    assert run["test_fingerprint"] == current_test_fingerprint(Pool.open(folder / "pool"), classes)

    pool = Pool.open(folder / "pool")  # p019 is reserved: old and small, made young
    box = pool.annotation("p019.jpg")[0]
    pool.replace_box("p019.jpg", box, box.with_value("age", "young"))
    assert main(["test", str(folder), "001-yolo26m"], trainer=FakeTrainer()) == 0

    tests = next((folder / "runs" / "001-yolo26m" / "tests").iterdir()) / "training_set"
    assert '0: "kitten"' in (tests / "data.yaml").read_text()
    assert (tests / "labels" / "test" / "p019.txt").read_text().startswith("0 ")  # a kitten now: class 0

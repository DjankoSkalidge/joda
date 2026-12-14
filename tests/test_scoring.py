import pytest

from joda.box import Box
from joda.detector import Prediction
from joda.scoring import average_precision, matches, own_thresholds, score

CAT = Box("cat", 0.3, 0.3, 0.2, 0.2)
DOG = Box("dog", 0.7, 0.7, 0.2, 0.2)
BIG_CAT = Box("cat", 0.5, 0.5, 0.4, 0.4)
BOXES = {"a.jpg": [CAT, DOG], "b.jpg": [], "c.jpg": [BIG_CAT]}


def found(*pairs):
    return [Prediction(box, confidence) for box, confidence in pairs]


def test_perfect_predictions_score_one_everywhere():
    result = score({n: found(*[(b, 0.9) for b in bs]) for n, bs in BOXES.items()}, BOXES, ["cat", "dog"])

    for key in ("precision", "recall", "f1", "map50", "map50_95"):
        assert result["overall"][key] == pytest.approx(1.0)
    assert result["overall"]["images"] == 3 and result["overall"]["instances"] == 3
    assert [(r["label"], r["images"], r["instances"]) for r in result["labels"]] == [("cat", 2, 2), ("dog", 1, 1)]


def test_the_threshold_leaves_out_a_less_confident_extra_prediction():
    predictions = {"a.jpg": found((CAT, 0.9), (DOG, 0.9)), "b.jpg": found((Box("cat", 0.5, 0.5, 0.1, 0.1), 0.2)),
                   "c.jpg": found((BIG_CAT, 0.8))}

    result = score(predictions, BOXES, ["cat", "dog"])

    assert result["confidence"] > 0.2
    assert result["overall"]["f1"] == 1.0
    assert result["overall"]["map50"] == pytest.approx(1.0)  # ranked below every true one: AP is not hurt


def test_a_missed_box_halves_recall_and_ap_counts_the_recall_points_reached():
    result = score({"a.jpg": found((CAT, 0.9), (DOG, 0.9))}, BOXES, ["cat", "dog"])

    cat = result["labels"][0]
    assert (cat["precision"], cat["recall"]) == (1.0, 0.5)
    assert cat["map50"] == pytest.approx(51 / 101)  # recall points 0 to 0.5 reached, of 101


def test_a_prediction_of_the_wrong_label_is_a_miss_and_an_extra():
    result = score({"a.jpg": found((Box("dog", *[0.3, 0.3, 0.2, 0.2]), 0.9))}, {"a.jpg": [CAT]}, ["cat", "dog"])

    assert [r["label"] for r in result["labels"]] == ["cat"]  # no dog Box: dog is not scored
    assert result["labels"][0]["recall"] == 0.0


def test_a_label_without_boxes_is_left_out_of_all():
    result = score({"a.jpg": found((CAT, 0.9))}, {"a.jpg": [CAT]}, ["cat", "dog", "bird"])

    assert [r["label"] for r in result["labels"]] == ["cat"]
    assert result["overall"]["map50"] == pytest.approx(1.0)


def test_without_any_box_nothing_is_scored():
    result = score({}, {"a.jpg": []}, ["cat"])

    assert result["labels"] == [] and result["confidence"] is None


def test_boxes_are_matched_the_most_confident_first_once_each():
    hits = matches(found((CAT, 0.4), (CAT, 0.9)), [CAT], "cat", 0.5)

    assert hits == [(0.9, True), (0.4, False)]


def test_a_loose_box_counts_at_iou_50_but_not_at_95():
    loose = Box("cat", 0.31, 0.3, 0.2, 0.2)

    assert matches(found((loose, 0.9)), [CAT], "cat", 0.5) == [(0.9, True)]
    assert matches(found((loose, 0.9)), [CAT], "cat", 0.95) == [(0.9, False)]
    result = score({"a.jpg": found((loose, 0.9))}, {"a.jpg": [CAT]}, ["cat"])
    assert result["overall"]["map50"] == pytest.approx(1.0) and result["overall"]["map50_95"] < 1.0


def test_unconfident_but_well_ranked_predictions_still_have_full_ap():
    # As RF-DETR after two epochs: every hotdog found, all below the lowest threshold inspect shows.
    result = score({"a.jpg": found((CAT, 0.03))}, {"a.jpg": [CAT]}, ["cat"])

    assert result["overall"]["map50"] == pytest.approx(1.0)
    assert result["overall"]["recall"] == 0.0 and result["confidence"] == 0.05


def test_average_precision_of_nothing_is_zero():
    assert average_precision([], 3) == 0.0
    assert average_precision([(0.9, False)], 3) == 0.0


# --- A Confidence threshold per Label, chosen on val (ADR 0033)

def test_each_label_gets_the_threshold_where_its_own_f1_is_best():
    # cat's true Predictions are at 0.9, with a false one at 0.4; dog's only one is at 0.3.
    val = {"a.jpg": found((CAT, 0.9), (DOG, 0.3)), "b.jpg": found((Box("cat", 0.5, 0.5, 0.1, 0.1), 0.4)),
           "c.jpg": found((BIG_CAT, 0.9))}

    assert own_thresholds(val, BOXES, ["cat", "dog"]) == {"cat": 0.41, "dog": 0.05}


def test_a_label_without_val_boxes_gets_no_threshold_of_its_own():
    assert own_thresholds({"a.jpg": found((CAT, 0.9))}, {"a.jpg": [CAT]}, ["cat", "dog"]) == {"cat": 0.05,
                                                                                              "dog": None}


def test_a_label_below_the_lowest_threshold_gets_the_lowest():
    assert own_thresholds({"a.jpg": found((CAT, 0.02))}, {"a.jpg": [CAT]}, ["cat"]) == {"cat": 0.05}


def test_each_label_is_measured_on_test_at_its_own_threshold_beside_the_shared_one():
    test = {"a.jpg": found((CAT, 0.9), (DOG, 0.3)), "c.jpg": found((BIG_CAT, 0.9))}

    result = score(test, BOXES, ["cat", "dog"], own={"cat": 0.41, "dog": 0.31})

    cat, dog = result["labels"]
    assert cat["own"] == {"confidence": 0.41, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert dog["own"] == {"confidence": 0.31, "precision": 0.0, "recall": 0.0, "f1": 0.0}  # 0.3 is below it
    assert dog["recall"] == 1.0  # at the shared threshold, as before
    assert "own" not in result["overall"]


def test_without_val_every_label_has_no_threshold_of_its_own():
    result = score({"a.jpg": found((CAT, 0.9))}, {"a.jpg": [CAT]}, ["cat"], own=None)

    assert result["labels"][0]["own"] is None


def test_a_label_without_a_threshold_of_its_own_has_no_own_scores():
    result = score({"a.jpg": found((CAT, 0.9))}, {"a.jpg": [CAT]}, ["cat"], own={"cat": None})

    assert result["labels"][0]["own"] is None

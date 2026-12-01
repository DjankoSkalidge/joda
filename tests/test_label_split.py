"""The Label split in the Pool (ADR 0046): sorting the Boxes of one Label into new ones."""

import json

import pytest
from conftest import make_image

from jdas.annotation import AnnotationSession
from jdas.box import Box
from jdas.errors import JdasError
from jdas.pool import Pool
from jdas.structure import check_not_splitting, plan_training_set

HAND = Box("hand", 0.3, 0.3, 0.1, 0.1)
HAND2 = Box("hand", 0.7, 0.7, 0.1, 0.1)
CAT = Box("cat", 0.5, 0.5, 0.2, 0.2)


def a_pool(tmp_path):
    """a: two hands and a cat; b: a Background image; c: one hand; d: Unannotated; e: checked for cat only."""
    for name in "abcde":
        make_image(tmp_path, f"{name}.jpg")
    pool = Pool.open(tmp_path, labels=["cat", "hand", "dog"])
    pool.save_annotation("a.jpg", [HAND, CAT, HAND2])
    pool.save_annotation("b.jpg", [])
    pool.save_annotation("c.jpg", [HAND])
    pool.save_annotation("e.jpg", [], checked=["cat"])
    return pool


def test_starting_puts_the_new_labels_after_the_old_one_and_saves_the_split(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])

    data = json.loads(pool.metadata_path.read_text())
    assert data["labels"] == ["cat", "hand", "left", "right", "dog"]
    assert data["label_split"] == {"old": "hand", "new": ["left", "right"]}
    reopened = Pool.open(tmp_path)
    assert reopened.label_split.old == "hand" and reopened.label_split.new == ("left", "right")


def test_images_without_old_boxes_are_checked_for_the_new_labels_at_once(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])

    assert pool.checked_labels("b.jpg") == ["cat", "hand", "left", "right", "dog"]
    assert pool.checked_labels("a.jpg") == ["cat", "hand", "dog"]  # its hands are still to sort
    assert pool.checked_labels("e.jpg") == ["cat"]  # never checked for hand, so not for left or right
    assert not pool.is_incomplete("a.jpg") and not pool.is_incomplete("b.jpg")
    assert pool.to_split("a.jpg") and not pool.to_split("b.jpg")
    assert pool.is_incomplete("e.jpg")


def test_the_queue_is_every_old_box_in_image_order(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])

    assert pool.split_queue() == [("a.jpg", HAND), ("a.jpg", HAND2), ("c.jpg", HAND)]


def test_annotate_leaves_images_to_split_alone_and_never_draws_the_old_label(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])

    assert pool.queue() == ["d.jpg", "e.jpg"]
    session = AnnotationSession(pool, ["d.jpg"])
    assert session.checking == ["cat", "left", "right", "dog"]
    with pytest.raises(ValueError):
        AnnotationSession(pool, ["d.jpg"], only=["hand"])


def test_saving_an_image_with_old_boxes_in_annotate_does_not_check_it_for_the_new_labels(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])
    session = AnnotationSession(pool, ["a.jpg"])
    assert session.locked == [HAND, HAND2]
    session.save_next()

    assert pool.annotation("a.jpg") == [HAND, HAND2, CAT]
    assert pool.checked_labels("a.jpg") == ["cat", "hand", "dog"]


def test_sorting_relabels_at_once_and_the_last_box_checks_the_image(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])
    left = pool.sort_box("a.jpg", HAND, "left")
    assert left == Box("left", HAND.cx, HAND.cy, HAND.w, HAND.h)
    assert Pool.open(tmp_path).annotation("a.jpg") == [left, CAT, HAND2]
    assert pool.checked_labels("a.jpg") == ["cat", "hand", "dog"]

    assert pool.sort_box("a.jpg", HAND2, None) is None  # deleted
    assert pool.annotation("a.jpg") == [left, CAT]
    assert pool.checked_labels("a.jpg") == ["cat", "hand", "left", "right", "dog"]


def test_the_split_finishes_when_the_last_box_is_sorted(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])
    pool.sort_box("a.jpg", HAND, "left")
    pool.sort_box("a.jpg", HAND2, "right")
    assert not pool.split_end.finished
    pool.sort_box("c.jpg", HAND, "right")

    assert pool.split_end.finished
    reopened = Pool.open(tmp_path)
    assert reopened.label_split is None
    assert reopened.labels == ["cat", "left", "right", "dog"]
    assert reopened.checked_labels("a.jpg") == ["cat", "left", "right", "dog"]
    assert reopened.checked_labels("e.jpg") == ["cat"]
    assert json.loads(reopened.metadata_path.read_text())["label_split"] is None


def test_undoing_a_sort_and_a_delete(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])
    left = pool.sort_box("a.jpg", HAND, "left")
    pool.sort_box("a.jpg", HAND2, None)

    pool.sort_box("a.jpg", HAND2, None, at=2)
    pool.sort_box("a.jpg", left, "hand")
    assert pool.annotation("a.jpg") == [HAND, CAT, HAND2]
    assert pool.checked_labels("a.jpg") == ["cat", "hand", "dog"]


def test_cancelling_turns_the_new_labels_back_into_the_old_one(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])
    pool.sort_box("a.jpg", HAND, "left")
    pool.sort_box("a.jpg", HAND2, None)

    pool.cancel_label_split()
    reopened = Pool.open(tmp_path)
    assert reopened.label_split is None
    assert reopened.labels == ["cat", "hand", "dog"]
    assert reopened.annotation("a.jpg") == [HAND, CAT]  # the deleted Box stays deleted
    assert reopened.checked_labels("a.jpg") == ["cat", "hand", "dog"]
    assert reopened.checked_labels("b.jpg") == ["cat", "hand", "dog"]


@pytest.mark.parametrize("old, new, says", [
    ("hand", ["left"], "2 to 6"),
    ("hand", list("abcdefg"), "2 to 6"),
    ("hand", ["hand", "other"], "cannot be one of the new"),
    ("hand", ["cat", "other"], "already in the Label set"),
    ("hand", ["x", "x"], "twice"),
    ("bird", ["x", "y"], "not in the Label set"),
    ("dog", ["x", "y"], "no Box"),
])
def test_a_split_that_cannot_start_is_refused(tmp_path, old, new, says):
    pool = a_pool(tmp_path)
    with pytest.raises(JdasError, match=says):
        pool.start_label_split(old, new)
    assert Pool.open(tmp_path).labels == ["cat", "hand", "dog"]


def test_only_one_split_at_a_time(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])
    with pytest.raises(JdasError, match="in progress already"):
        pool.start_label_split("cat", ["big", "small"])


def test_training_on_the_split_labels_is_refused_while_it_runs(tmp_path):
    pool = a_pool(tmp_path)
    pool.decide_undecided()
    pool.start_label_split("hand", ["left", "right"])
    with pytest.raises(JdasError, match="in progress"):
        plan_training_set(pool)
    with pytest.raises(JdasError, match="left"):
        plan_training_set(pool, only_labels=["cat", "left"])
    check_not_splitting(pool, ["cat", "dog"], "train on")  # the other Labels can be trained on


def test_a_damaged_split_is_refused(tmp_path):
    pool = a_pool(tmp_path)
    data = json.loads(pool.metadata_path.read_text())
    data["label_split"] = {"old": "hand", "new": ["nope"]}
    pool.metadata_path.write_text(json.dumps(data))
    with pytest.raises(JdasError, match="damaged"):
        Pool.open(tmp_path)


def test_a_metadata_file_without_the_key_has_no_split(tmp_path):
    pool = a_pool(tmp_path)
    data = json.loads(pool.metadata_path.read_text())
    del data["label_split"]
    pool.metadata_path.write_text(json.dumps(data))
    assert Pool.open(tmp_path).label_split is None


# --- the session ---------------------------------------------------------------------------

from jdas.label_split import SplitSession  # noqa: E402


def a_session(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])
    return SplitSession(pool)


def test_the_session_shows_each_box_with_the_other_boxes_of_its_image(tmp_path):
    session = a_session(tmp_path)

    assert session.position == (1, 3)
    assert (session.image_name, session.box) == ("a.jpg", HAND)
    assert session.others == [CAT, HAND2]
    assert session.options == ["left", "right"]
    assert not session.can_go_back


def test_the_session_sorts_deletes_and_skips(tmp_path):
    session = a_session(tmp_path)
    session.sort(2)
    session.delete()
    session.skip()

    assert session.done and not session.finished
    assert session.summary.sorted == {"left": 0, "right": 1}
    assert (session.summary.deleted, session.summary.skipped) == (1, 1)
    assert session.boxes_left == 1
    assert Pool.open(tmp_path).annotation("a.jpg") == [Box("right", HAND.cx, HAND.cy, HAND.w, HAND.h), CAT]


def test_back_undoes_each_kind_of_step(tmp_path):
    session = a_session(tmp_path)
    session.sort(1)
    session.delete()
    session.skip()
    for _ in range(3):
        session.back()

    assert session.position == (1, 3) and session.box == HAND
    assert session.summary == type(session.summary)(sorted={"left": 0, "right": 0})
    assert Pool.open(tmp_path).annotation("a.jpg") == [HAND, CAT, HAND2]


def test_the_last_box_finishes_the_split_and_there_is_no_going_back(tmp_path):
    session = a_session(tmp_path)
    for option in (1, 2, 1):
        session.sort(option)

    assert session.finished and session.done and not session.can_go_back
    assert session.boxes_left == 0
    assert Pool.open(tmp_path).labels == ["cat", "left", "right", "dog"]


def test_an_option_out_of_range_is_refused(tmp_path):
    session = a_session(tmp_path)
    with pytest.raises(ValueError):
        session.sort(3)
    assert session.position == (1, 3)


# --- the command ---------------------------------------------------------------------------

from jdas.cli import main  # noqa: E402
from jdas.project import init_project  # noqa: E402
from jdas.project_log import read_events  # noqa: E402


def a_project(tmp_path):
    project = tmp_path / "hands"
    init_project(project, ["cat", "hand", "dog"])
    a_pool(project / "pool")
    return project


def test_split_label_starts_a_split_and_opens_its_window(tmp_path):
    project = a_project(tmp_path)

    def ui(session):
        session.sort(1)

    assert main(["split-label", str(project), "--label", "hand", "--into", "left,right"], label_split_ui=ui,
                label_split_remote_ui=lambda *a: pytest.fail()) == 0
    pool = Pool.open(project / "pool")
    assert pool.label_split.new == ("left", "right")
    event = read_events(project)[-1]
    assert {k: event[k] for k in ("event", "action", "old", "new", "sorted", "deleted", "skipped", "finished")} == {
        "event": "split-label", "action": "start", "old": "hand", "new": ["left", "right"], "sorted": 1,
        "deleted": 0, "skipped": 0, "finished": False}


def test_split_label_continues_and_finishes(tmp_path):
    project = a_project(tmp_path)
    main(["split-label", str(project), "--label", "hand", "--into", "left,right"], label_split_ui=lambda *a: None)

    seen = {}

    def ui(session, host, port, name):
        seen.update(host=host, port=port, name=name)
        while not session.done:
            session.sort(2)

    assert main(["split-label", str(project), "--remote", "--host", "192.168.1.20"], label_split_remote_ui=ui,
                label_split_ui=lambda s: pytest.fail()) == 0
    assert seen == {"host": "192.168.1.20", "port": None, "name": "hands"}
    assert Pool.open(project / "pool").labels == ["cat", "left", "right", "dog"]
    assert read_events(project)[-1]["finished"] is True
    assert main(["split-label", str(project)], label_split_ui=lambda *a: pytest.fail()) == 1  # nothing to continue


def test_split_label_cancels(tmp_path, capsys):
    project = a_project(tmp_path)
    main(["split-label", str(project), "--label", "hand", "--into", "left,right"], label_split_ui=lambda s: s.sort(1))

    assert main(["split-label", str(project), "--cancel"], label_split_ui=lambda *a: pytest.fail()) == 0
    pool = Pool.open(project / "pool")
    assert pool.labels == ["cat", "hand", "dog"] and pool.label_split is None
    assert pool.annotation("a.jpg") == [HAND, CAT, HAND2]
    assert read_events(project)[-1]["action"] == "cancel"


@pytest.mark.parametrize("args, says", [
    (["--label", "hand"], "go together"),
    (["--cancel", "--label", "hand", "--into", "a,b"], "takes no --label"),
    (["--host", "192.168.1.20"], "--remote"),
    (["--port", "8400"], "--remote"),
    (["--cancel", "--remote"], "opens no window"),
    (["--remote", "--host", "8.8.8.8"], "public address"),
    (["--label", "hand", "--into", "hand,b"], "cannot be one of the new"),
])
def test_split_label_refuses_wrong_options(tmp_path, capsys, args, says):
    project = a_project(tmp_path)
    fail = lambda *a: pytest.fail()  # noqa: E731
    assert main(["split-label", str(project), *args], label_split_ui=fail, label_split_remote_ui=fail) == 1
    assert says in capsys.readouterr().err
    assert Pool.open(project / "pool").label_split is None


def test_annotate_refuses_the_old_label_during_a_split(tmp_path, capsys):
    project = a_project(tmp_path)
    main(["split-label", str(project), "--label", "hand", "--into", "left,right"], label_split_ui=lambda *a: None)
    assert main(["annotate", str(project), "--only-labels", "hand"], ui=lambda s: pytest.fail()) == 1
    assert "split-label" in capsys.readouterr().err



# --- the crop the window and the page show ------------------------------------------------------

from jdas.label_split import crop_around  # noqa: E402


def test_the_crop_is_the_box_with_a_margin_inside_the_image():
    assert crop_around(Box("hand", 0.5, 0.5, 0.2, 0.2)) == pytest.approx((0.3, 0.3, 0.4, 0.4))
    assert crop_around(Box("hand", 0.05, 0.95, 0.2, 0.1)) == pytest.approx((0.0, 0.8, 0.4, 0.2))  # moved inside
    assert crop_around(Box("hand", 0.5, 0.5, 0.01, 0.01)) == pytest.approx((0.44, 0.44, 0.12, 0.12))  # at least 12%
    assert crop_around(Box("hand", 0.5, 0.5, 0.9, 0.9)) == (0.0, 0.0, 1.0, 1.0)

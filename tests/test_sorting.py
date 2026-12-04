"""Attributes in the Pool, and Sort Boxes setting them a Box at a time (ADR 0050)."""

import json

import pytest
from conftest import make_image

from jdas.annotation import AnnotationSession
from jdas.attributes import Attribute
from jdas.box import Box
from jdas.errors import JdasError
from jdas.pool import Pool
from jdas.sorting import SortSession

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


def with_orientation(tmp_path):
    pool = a_pool(tmp_path)
    pool.add_attribute("hand", "orientation", ["left", "right"])
    return pool


# --- the Metadata file ----------------------------------------------------------------------------

def test_an_attribute_is_saved_per_label_and_a_box_keeps_only_its_set_values(tmp_path):
    pool = with_orientation(tmp_path)
    pool.add_attribute("hand", "maturity", ["baby", "kid", "adult"])
    pool.replace_box("a.jpg", HAND, HAND.with_value("orientation", "left"))

    data = json.loads(pool.metadata_path.read_text())
    assert data["attributes"] == {"hand": [{"name": "orientation", "choices": ["left", "right"]},
                                           {"name": "maturity", "choices": ["baby", "kid", "adult"]}]}
    assert data["annotations"]["a.jpg"]["boxes"][0]["attributes"] == {"orientation": "left"}
    assert "attributes" not in data["annotations"]["a.jpg"]["boxes"][1]  # the cat: no values, no key
    reopened = Pool.open(tmp_path)
    assert reopened.attributes("hand") == [Attribute("orientation", ("left", "right")),
                                           Attribute("maturity", ("baby", "kid", "adult"))]
    assert reopened.annotation("a.jpg")[0].values == {"orientation": "left"}


def test_a_metadata_file_without_attributes_has_none(tmp_path):
    pool = a_pool(tmp_path)
    data = json.loads(pool.metadata_path.read_text())
    del data["attributes"]
    pool.metadata_path.write_text(json.dumps(data))
    assert Pool.open(tmp_path).attributes("hand") == []


@pytest.mark.parametrize("change, says", [
    (lambda d: d["attributes"].update({"bird": []}), "not in the Label set"),
    (lambda d: d["attributes"]["hand"][0].update({"choices": ["left"]}), "2 to 6"),
    (lambda d: d["annotations"]["a.jpg"]["boxes"][0].update({"attributes": {"orientation": "up"}}), "'up'"),
    (lambda d: d["annotations"]["a.jpg"]["boxes"][1].update({"attributes": {"orientation": "left"}}), "cat box"),
])
def test_a_damaged_attribute_is_refused(tmp_path, change, says):
    pool = with_orientation(tmp_path)
    data = json.loads(pool.metadata_path.read_text())
    change(data)
    pool.metadata_path.write_text(json.dumps(data))
    with pytest.raises(JdasError, match=says):
        Pool.open(tmp_path)


def test_a_label_split_still_in_progress_is_refused(tmp_path):
    pool = a_pool(tmp_path)
    data = json.loads(pool.metadata_path.read_text())
    data["label_split"] = {"old": "hand", "new": ["left", "right"]}
    pool.metadata_path.write_text(json.dumps(data))
    with pytest.raises(JdasError, match="Label split of 'hand'"):
        Pool.open(tmp_path)
    data["label_split"] = None  # a finished one, or none, is fine
    pool.metadata_path.write_text(json.dumps(data))
    assert Pool.open(tmp_path).labels == ["cat", "hand", "dog"]


def test_unset_values_leave_an_image_complete(tmp_path):
    pool = with_orientation(tmp_path)
    assert not pool.is_incomplete("a.jpg")
    assert pool.queue() == ["d.jpg", "e.jpg"]


# --- changing Attributes ---------------------------------------------------------------------------

@pytest.mark.parametrize("label, name, choices, says", [
    ("bird", "x", ["a", "b"], "not in the Label set"),
    ("hand", "orientation", ["a", "b"], "already has"),
    ("hand", "size", ["big"], "2 to 6"),
    ("hand", "size", list("abcdefg"), "2 to 6"),
    ("hand", "size", ["big", "big"], "twice"),
    ("hand", "a,b", ["x", "y"], "comma"),
    ("hand", " ", ["x", "y"], "blank"),
])
def test_an_attribute_that_cannot_be_added_is_refused(tmp_path, label, name, choices, says):
    pool = with_orientation(tmp_path)
    with pytest.raises(JdasError, match=says):
        pool.add_attribute(label, name, choices)


def sorted_pool(tmp_path):
    """a's hands are left and right, c's is left."""
    pool = with_orientation(tmp_path)
    pool.replace_box("a.jpg", HAND, HAND.with_value("orientation", "left"))
    pool.replace_box("a.jpg", HAND2, HAND2.with_value("orientation", "right"))
    pool.replace_box("c.jpg", HAND, HAND.with_value("orientation", "left"))
    return pool


def test_renaming_moves_the_values_along(tmp_path):
    pool = sorted_pool(tmp_path)
    assert pool.rename_attribute("hand", "orientation", "side") == 3
    assert pool.rename_choice("hand", "side", "left", "links") == 2
    reopened = Pool.open(tmp_path)
    assert reopened.attributes("hand") == [Attribute("side", ("links", "right"))]
    assert [b.values for b in reopened.annotation("a.jpg")] == [{"side": "links"}, {}, {"side": "right"}]


def test_removing_a_choice_unsets_the_boxes_that_had_it(tmp_path):
    pool = sorted_pool(tmp_path)
    pool.add_choice("hand", "orientation", "unknown")
    assert pool.remove_choice("hand", "orientation", "left") == 2
    assert pool.attribute("hand", "orientation").choices == ("right", "unknown")
    assert [box for _, box in pool.unset("hand", "orientation")] == [HAND, HAND]
    with pytest.raises(JdasError, match="2 to 6"):
        pool.remove_choice("hand", "orientation", "right")  # one would be left


def test_deleting_an_attribute_takes_its_values_off_every_box(tmp_path):
    pool = sorted_pool(tmp_path)
    assert pool.delete_attribute("hand", "orientation") == 3
    reopened = Pool.open(tmp_path)
    assert reopened.attributes("hand") == []
    assert reopened.annotation("a.jpg") == [HAND, CAT, HAND2]
    assert "hand" not in json.loads(pool.metadata_path.read_text())["attributes"]


def test_a_box_with_a_value_its_label_does_not_define_is_refused(tmp_path):
    pool = with_orientation(tmp_path)
    with pytest.raises(ValueError, match="no Attribute"):
        pool.save_annotation("d.jpg", [CAT.with_value("orientation", "left")])
    with pytest.raises(ValueError, match="not one of its Choices"):
        pool.save_annotation("d.jpg", [HAND.with_value("orientation", "up")])


# --- annotate keeps the values ----------------------------------------------------------------------

def test_annotate_keeps_values_when_a_box_is_moved_and_drops_them_with_a_new_label(tmp_path):
    pool = sorted_pool(tmp_path)
    session = AnnotationSession(pool, ["a.jpg"])
    left = session.boxes[0]
    assert left.values == {"orientation": "left"}
    session.set_boxes([left.moved_to(0.31, 0.31, 0.1, 0.1),
                       Box("cat", 0.7, 0.7, 0.1, 0.1).with_value("orientation", "right")])  # relabelled
    session.save_next()
    assert pool.annotation("a.jpg") == [Box("hand", 0.31, 0.31, 0.1, 0.1, (("orientation", "left"),)),
                                        Box("cat", 0.7, 0.7, 0.1, 0.1)]


def test_a_box_drawn_in_annotate_starts_unset(tmp_path):
    pool = sorted_pool(tmp_path)
    session = AnnotationSession(pool, ["d.jpg"])
    session.select_label("hand")
    session.add_box(0.1, 0.1, 0.2, 0.2)
    session.save_next()
    assert [name for name, _ in pool.unset("hand", "orientation")] == ["d.jpg"]


# --- the session ----------------------------------------------------------------------------------

def test_the_queue_is_every_unset_box_of_the_label_in_image_order(tmp_path):
    pool = with_orientation(tmp_path)
    pool.replace_box("a.jpg", HAND2, HAND2.with_value("orientation", "right"))
    assert pool.unset("hand", "orientation") == [("a.jpg", HAND), ("c.jpg", HAND)]


def test_the_session_shows_each_box_with_the_other_boxes_of_its_image(tmp_path):
    session = SortSession(with_orientation(tmp_path), "hand", "orientation")
    assert session.options == ["left", "right"]
    assert session.position == (1, 3) and session.image_name == "a.jpg" and session.next_image_name == "a.jpg"
    assert session.box == HAND and session.others == [CAT, HAND2]
    assert session.boxes_left == 3


def test_the_session_sorts_deletes_and_skips(tmp_path):
    pool = with_orientation(tmp_path)
    session = SortSession(pool, "hand", "orientation")
    session.sort(2)
    session.delete()
    session.skip()

    assert session.done
    assert pool.annotation("a.jpg") == [HAND.with_value("orientation", "right"), CAT]
    assert session.summary.sorted == {"left": 0, "right": 1}
    assert (session.summary.deleted, session.summary.skipped) == (0 + 1, 1)
    assert session.boxes_left == 1  # the skipped one


def test_a_box_keeps_its_other_values_when_sorted(tmp_path):
    pool = with_orientation(tmp_path)
    pool.add_attribute("hand", "maturity", ["kid", "adult"])
    pool.replace_box("c.jpg", HAND, HAND.with_value("maturity", "adult"))
    session = SortSession(pool, "hand", "orientation")
    session.skip()
    session.skip()
    assert session.box.values == {"maturity": "adult"}
    session.sort(1)
    assert pool.annotation("c.jpg")[0].values == {"maturity": "adult", "orientation": "left"}


def test_back_undoes_each_kind_of_step(tmp_path):
    pool = with_orientation(tmp_path)
    session = SortSession(pool, "hand", "orientation")
    session.sort(1)
    session.delete()
    session.skip()
    for _ in range(3):
        session.back()
    assert pool.annotation("a.jpg") == [HAND, CAT, HAND2]
    assert session.position == (1, 3) and not session.can_go_back
    assert session.summary.sorted == {"left": 0, "right": 0} and session.summary.deleted == 0


def test_a_session_with_nothing_to_sort_or_an_unknown_attribute_is_refused(tmp_path):
    pool = with_orientation(tmp_path)
    with pytest.raises(JdasError, match="no Attribute"):
        SortSession(pool, "hand", "maturity")
    session = SortSession(pool, "hand", "orientation")
    while not session.done:
        session.sort(1)
    with pytest.raises(JdasError, match="nothing to sort"):
        SortSession(pool, "hand", "orientation")


def test_an_option_out_of_range_is_refused(tmp_path):
    session = SortSession(with_orientation(tmp_path), "hand", "orientation")
    with pytest.raises(ValueError):
        session.sort(3)


# --- the commands ---------------------------------------------------------------------------

from jdas.cli import main  # noqa: E402
from jdas.project import init_project  # noqa: E402
from jdas.project_log import read_events  # noqa: E402


def a_project(tmp_path):
    project = tmp_path / "hands"
    init_project(project, ["cat", "hand", "dog"])
    a_pool(project / "pool")
    return project


def test_attribute_adds_and_logs(tmp_path, capsys):
    project = a_project(tmp_path)
    assert main(["attribute", "add", str(project), "--label", "hand", "--name", "orientation",
                 "--choices", "left,right"]) == 0
    assert Pool.open(project / "pool").attributes("hand") == [Attribute("orientation", ("left", "right"))]
    assert "3 hand Boxes without orientation" in capsys.readouterr().out
    event = read_events(project)[-1]
    assert {k: event[k] for k in ("event", "action", "label", "attribute", "choices", "boxes")} == {
        "event": "attribute", "action": "add", "label": "hand", "attribute": "orientation",
        "choices": ["left", "right"], "boxes": 0}


def test_attribute_asks_before_deleting(tmp_path, capsys):
    project = a_project(tmp_path)
    sorted_pool(project / "pool")
    asked = []

    def no(question):
        asked.append(question)
        return False

    args = ["attribute", "delete", str(project), "--label", "hand", "--name", "orientation"]
    assert main(args, ask=no) == 0
    assert "3 hand Boxes lose their value" in asked[0]
    assert Pool.open(project / "pool").attributes("hand")
    assert main([*args, "-y"], ask=lambda q: pytest.fail()) == 0
    assert Pool.open(project / "pool").attributes("hand") == []
    assert read_events(project)[-1]["boxes"] == 3


@pytest.mark.parametrize("args, says", [
    (["add", "--name", "size"], "needs --choices"),
    (["rename", "--name", "orientation", "--choices", "a,b"], "needs --to"),
    (["delete", "--name", "orientation", "--to", "x"], "takes no --to"),
    (["rename-choice", "--name", "orientation", "--choice", "up", "--to", "down"], "no Choice 'up'"),
])
def test_attribute_refuses_wrong_options(tmp_path, capsys, args, says):
    project = a_project(tmp_path)
    with_orientation(project / "pool")
    action, *rest = args
    assert main(["attribute", action, str(project), "--label", "hand", *rest, "-y"]) == 1
    assert says in capsys.readouterr().err


def test_sort_boxes_opens_its_window_and_logs(tmp_path, capsys):
    project = a_project(tmp_path)
    with_orientation(project / "pool")

    def ui(session):
        session.sort(1)
        session.skip()

    assert main(["sort-boxes", str(project), "--label", "hand", "--attribute", "orientation"], sort_ui=ui,
                sort_remote_ui=lambda *a: pytest.fail()) == 0
    event = read_events(project)[-1]
    assert {k: event[k] for k in ("event", "label", "attribute", "sorted", "deleted", "skipped", "left")} == {
        "event": "sort-boxes", "label": "hand", "attribute": "orientation", "sorted": 1, "deleted": 0,
        "skipped": 1, "left": 2}
    assert "2 Boxes of hand without orientation left" in capsys.readouterr().out


def test_sort_boxes_on_a_device(tmp_path):
    project = a_project(tmp_path)
    with_orientation(project / "pool")
    seen = {}

    def ui(session, host, port, name):
        seen.update(host=host, port=port, name=name)
        while not session.done:
            session.sort(2)

    assert main(["sort-boxes", str(project), "--label", "hand", "--attribute", "orientation", "--remote",
                 "--host", "192.168.1.20"], sort_remote_ui=ui, sort_ui=lambda s: pytest.fail()) == 0
    assert seen == {"host": "192.168.1.20", "port": None, "name": "hands"}
    assert Pool.open(project / "pool").unset("hand", "orientation") == []


@pytest.mark.parametrize("args, says", [
    (["--attribute", "size"], "no Attribute 'size'"),
    (["--attribute", "orientation", "--host", "192.168.1.20"], "--remote"),
    (["--attribute", "orientation", "--remote", "--host", "8.8.8.8"], "public address"),
])
def test_sort_boxes_refuses_wrong_options(tmp_path, capsys, args, says):
    project = a_project(tmp_path)
    with_orientation(project / "pool")
    fail = lambda *a: pytest.fail()  # noqa: E731
    assert main(["sort-boxes", str(project), "--label", "hand", *args], sort_ui=fail, sort_remote_ui=fail) == 1
    assert says in capsys.readouterr().err


# --- the crop the window and the page show ------------------------------------------------------

from jdas.sorting import crop_around  # noqa: E402


def test_the_crop_is_the_box_with_a_margin_inside_the_image():
    assert crop_around(Box("hand", 0.5, 0.5, 0.2, 0.2)) == pytest.approx((0.3, 0.3, 0.4, 0.4))
    assert crop_around(Box("hand", 0.05, 0.95, 0.2, 0.1)) == pytest.approx((0.0, 0.8, 0.4, 0.2))  # moved inside
    assert crop_around(Box("hand", 0.5, 0.5, 0.01, 0.01)) == pytest.approx((0.44, 0.44, 0.12, 0.12))  # at least 12%
    assert crop_around(Box("hand", 0.5, 0.5, 0.9, 0.9)) == (0.0, 0.0, 1.0, 1.0)

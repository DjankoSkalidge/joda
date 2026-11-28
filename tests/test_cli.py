import json

import pytest
from conftest import make_image

from jdas.cli import main
from jdas.pool import Pool


class FakeUI:
    """Stands in for the Tkinter window: records the session it was given."""

    def __init__(self):
        self.session = None

    def __call__(self, session):
        self.session = session


def run(argv):
    ui = FakeUI()
    code = main(argv, ui=ui)
    return code, ui.session


def test_annotate_opens_the_ui_on_the_unannotated_images_of_a_projects_pool(tmp_path):
    main(["init", str(tmp_path / "cats"), "--labels", "cat, dog"])
    make_image(tmp_path / "cats" / "pool", "a.jpg")
    make_image(tmp_path / "cats" / "pool", "b.jpg")

    code, session = run(["annotate", str(tmp_path / "cats")])

    assert code == 0
    assert session.pool.folder == tmp_path / "cats" / "pool"
    assert session.pool.labels == ["cat", "dog"]
    assert session.image_name == "a.jpg"
    assert session.position == (1, 2)


@pytest.mark.parametrize("argv", [[], ["--labels", "cat"]], ids=["plain", "with-labels"])
def test_annotate_never_starts_a_pool_and_points_to_init(tmp_path, capsys, argv):
    make_image(tmp_path, "a.jpg")

    code, session = run(["annotate", str(tmp_path), *argv])

    assert code == 1
    assert session is None
    assert "jdas init" in capsys.readouterr().err
    assert not (tmp_path / "jdas_metadata.json").exists()


def test_annotate_labels_adds_labels_to_an_existing_pool(tmp_path):
    make_image(tmp_path, "a.jpg")
    Pool.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [])

    code, session = run(["annotate", str(tmp_path), "--labels", "cat,dog"])

    assert code == 0
    assert session.pool.labels == ["cat", "dog"]
    assert session.image_name == "a.jpg"  # Incomplete now: not checked for dog


def test_leaving_out_a_stored_label_is_an_error(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    Pool.open(tmp_path, labels=["cat", "dog"]).save_annotation("a.jpg", [])

    code, session = run(["annotate", str(tmp_path), "--labels", "cat"])

    assert code == 1
    assert session is None
    assert "dog" in capsys.readouterr().err


def test_folder_that_does_not_exist_is_an_error(tmp_path, capsys):
    code, session = run(["annotate", str(tmp_path / "nope")])

    assert code == 1
    assert "nope" in capsys.readouterr().err


def test_nothing_to_annotate_exits_without_opening_the_ui(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    Pool.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [])

    code, session = run(["annotate", str(tmp_path)])

    assert code == 0
    assert session is None
    assert "nothing to annotate" in capsys.readouterr().out.lower()


def test_redo_opens_only_the_named_images(tmp_path):
    for name in ["a.jpg", "b.jpg", "c.jpg"]:
        make_image(tmp_path, name)
    Pool.open(tmp_path, labels=["cat"]).save_annotation("b.jpg", [])

    code, session = run(["annotate", str(tmp_path), "--redo", "b.jpg", "c.jpg"])

    assert code == 0
    assert session.image_name == "b.jpg"
    assert session.position == (1, 2)


def test_missing_images_are_warned_about_but_annotation_continues(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    Pool.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [])
    (tmp_path / "a.jpg").unlink()

    code, session = run(["annotate", str(tmp_path)])

    assert code == 0
    assert session.image_name == "b.jpg"
    assert "a.jpg" in capsys.readouterr().err


def test_annotate_first_decides_annotated_images_in_neither_reserve_list(tmp_path, capsys):
    annotated = {f"{i:03d}.jpg": {"checked": ["cat"], "boxes": []} for i in range(20)}
    for name in annotated:
        make_image(tmp_path, name)
    (tmp_path / "jdas_metadata.json").write_text(
        json.dumps({"version": 1, "labels": ["cat"], "annotations": annotated, "discarded": [],
                    "test_reserve": {"fraction": 0.1, "background_ratio": "proportional", "reserved": [],
                                     "not_reserved": [], "draw": 1, "drawn": None, "earlier_draws": []}})
    )

    code, session = run(["annotate", str(tmp_path)])

    assert code == 0
    assert session is None  # nothing left to annotate, so no window
    assert Pool.open(tmp_path).undecided() == []
    out = capsys.readouterr().out
    assert "Decided 20 annotated images for the Test reserve" in out
    assert "nothing to annotate" in out.lower()

    run(["annotate", str(tmp_path)])
    assert "Decided" not in capsys.readouterr().out  # only once


def test_init_starts_a_project_and_says_what_to_do_next(tmp_path, capsys):
    code = main(["init", str(tmp_path / "cats"), "--labels", "cat, dog", "--reserve", "0.15"])

    assert code == 0
    assert Pool.open(tmp_path / "cats" / "pool").labels == ["cat", "dog"]
    out = capsys.readouterr().out
    assert f"Started a Project in {tmp_path / 'cats'}" in out
    assert "Test reserve: 15% of the images with Boxes, the same share of the Background images" in out
    assert "jdas add-to-pool SOURCE" in out


def test_init_refuses_with_a_message_instead_of_a_traceback(tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("mine")

    assert main(["init", str(tmp_path), "--labels", "cat"]) == 1
    assert "holds no pool/" in capsys.readouterr().err


def test_annotate_refuses_a_pool_another_command_has_open(tmp_path, capsys):
    from jdas.lock import hold_pool

    main(["init", str(tmp_path / "cats"), "--labels", "cat"])
    make_image(tmp_path / "cats" / "pool", "a.jpg")

    with hold_pool(tmp_path / "cats" / "pool", "jdas add-to-pool photos cats"):
        code, session = run(["annotate", str(tmp_path / "cats")])

    assert code == 1
    assert session is None
    assert "is open in jdas add-to-pool photos cats (pid " in capsys.readouterr().err


def test_annotate_holds_the_pool_while_its_window_is_open_and_lets_go_after(tmp_path):
    from jdas.lock import POOL_LOCK_FILENAME, holder_of

    main(["init", str(tmp_path / "cats"), "--labels", "cat"])
    make_image(tmp_path / "cats" / "pool", "a.jpg")
    lock = tmp_path / "cats" / "pool" / POOL_LOCK_FILENAME
    seen = []

    main(["annotate", str(tmp_path / "cats")], ui=lambda session: seen.append(holder_of(lock)))

    assert seen[0].command == f"jdas annotate {tmp_path / 'cats'}"
    assert not lock.exists()


# --- annotate --only-labels (ADR 0034) ----------------------------------------------------


def a_pool_of_three_labels(tmp_path):
    main(["init", str(tmp_path / "cats"), "--labels", "cat,dog,bird"])
    for name in ("a.jpg", "b.jpg"):
        make_image(tmp_path / "cats" / "pool", name)
    return tmp_path / "cats"


def test_annotate_only_labels_checks_those_labels_only(tmp_path):
    project = a_pool_of_three_labels(tmp_path)
    Pool.open(project / "pool").save_annotation("a.jpg", [], checked=["dog"])

    code, session = run(["annotate", str(project), "--only-labels", "dog"])

    assert code == 0
    assert session.checking == ["dog"] and session.image_name == "b.jpg"  # a.jpg is checked for dog


def test_annotate_only_labels_can_check_a_label_added_in_the_same_command(tmp_path):
    project = a_pool_of_three_labels(tmp_path)

    _, session = run(["annotate", str(project), "--labels", "cat,dog,bird,fish", "--only-labels", "fish"])

    assert session.checking == ["fish"]


def test_annotate_only_labels_must_be_in_the_label_set(tmp_path, capsys):
    project = a_pool_of_three_labels(tmp_path)

    code, session = run(["annotate", str(project), "--only-labels", "fish"])

    assert code != 0 and session is None
    assert "--only-labels names fish, which the Label set (cat, dog, bird) does not have" in capsys.readouterr().err


def test_annotate_only_labels_says_when_nothing_is_left_to_check(tmp_path, capsys):
    project = a_pool_of_three_labels(tmp_path)
    pool = Pool.open(project / "pool")
    for name in ("a.jpg", "b.jpg"):
        pool.save_annotation(name, [], checked=["dog"])

    code, session = run(["annotate", str(project), "--only-labels", "dog"])

    assert code == 0 and session is None
    assert "Nothing to annotate: every image is checked for dog, or Discarded." in capsys.readouterr().out

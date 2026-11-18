import pytest

from conftest import make_image
from jdas.cli import main
from jdas.dataset import Dataset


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


def test_annotate_opens_the_ui_on_the_unannotated_images(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")

    code, session = run(["annotate", str(tmp_path), "--labels", "cat, dog"])

    assert code == 0
    assert session.dataset.labels == ["cat", "dog"]
    assert session.image_name == "a.jpg"
    assert session.position == (1, 2)


def test_first_run_without_labels_is_an_error(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")

    code, session = run(["annotate", str(tmp_path)])

    assert code == 1
    assert session is None
    assert "--labels" in capsys.readouterr().err


def test_leaving_out_a_stored_label_is_an_error(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    Dataset.open(tmp_path, labels=["cat", "dog"]).save_annotation("a.jpg", [])

    code, session = run(["annotate", str(tmp_path), "--labels", "cat"])

    assert code == 1
    assert session is None
    assert "dog" in capsys.readouterr().err


def test_folder_that_does_not_exist_is_an_error(tmp_path, capsys):
    code, session = run(["annotate", str(tmp_path / "nope"), "--labels", "cat"])

    assert code == 1
    assert "nope" in capsys.readouterr().err


def test_nothing_to_annotate_exits_without_opening_the_ui(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    Dataset.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [])

    code, session = run(["annotate", str(tmp_path)])

    assert code == 0
    assert session is None
    assert "nothing to annotate" in capsys.readouterr().out.lower()


def test_redo_opens_only_the_named_images(tmp_path):
    for name in ["a.jpg", "b.jpg", "c.jpg"]:
        make_image(tmp_path, name)
    Dataset.open(tmp_path, labels=["cat"]).save_annotation("b.jpg", [])

    code, session = run(["annotate", str(tmp_path), "--redo", "b.jpg", "c.jpg"])

    assert code == 0
    assert session.image_name == "b.jpg"
    assert session.position == (1, 2)


def test_missing_images_are_warned_about_but_annotation_continues(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    Dataset.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [])
    (tmp_path / "a.jpg").unlink()

    code, session = run(["annotate", str(tmp_path)])

    assert code == 0
    assert session.image_name == "b.jpg"
    assert "a.jpg" in capsys.readouterr().err

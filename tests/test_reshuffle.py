"""joda reshuffle: a new Test reserve, drawn from the images not reserved now (ADR 0035)."""

import json

import pytest
from helpers import a_pool
from helpers import run as train

from joda.cli import main
from joda.lock import hold, hold_pool
from joda.pool import Pool
from joda.project_layout import PROJECT_FILENAME
from joda.project_log import read_events
from joda.training_run import LOCK_FILENAME, TEST_LOCK_FILENAME


def a_project(tmp_path):
    """A Project around a_pool: 90 images with a cat Box, 10 Background images; p009, p019, ... and n000 reserved."""
    a_pool(tmp_path)
    (tmp_path / PROJECT_FILENAME).write_text("{}\n")
    (tmp_path / "runs").mkdir()
    return tmp_path


def reshuffle(project, *options, answers=()):
    questions = []
    answers = list(answers)

    def ask(question):
        questions.append(question)
        return answers.pop(0)

    code = main(["reshuffle", str(project), *options], ask=ask)
    return code, questions


def test_yes_draws_a_new_test_reserve_from_the_images_not_reserved_now(tmp_path, capsys):
    project = a_project(tmp_path)
    old = Pool.open(project / "pool").reserved()

    code, questions = reshuffle(project, "-y")

    assert code == 0 and questions == []
    pool = Pool.open(project / "pool")
    assert pool.reserve_draw == 2
    assert len(pool.reserved()) == 10 and not pool.reserved() & old  # 9 with Boxes and 1 Background image
    out = capsys.readouterr().out
    assert "Reshuffle the Test reserve of" in out and "into Reserve draw 2" in out
    assert "Into the Test reserve: 10 images (9 with Boxes, 1 Background image), none of them reserved now" in out
    assert "Out of it, to train and val: 10 images" in out
    assert "Reshuffled: the Test reserve is Reserve draw 2" in out


def test_the_question_is_asked_and_no_changes_nothing(tmp_path, capsys):
    project = a_project(tmp_path)
    before = (project / "pool" / "joda_metadata.json").read_text()

    code, questions = reshuffle(project, answers=[False])

    assert code == 0
    assert questions == ["Reshuffle the Test reserve? This cannot be undone. [y/N] "]
    assert (project / "pool" / "joda_metadata.json").read_text() == before
    assert "Nothing changed" in capsys.readouterr().out


def test_without_a_terminal_it_changes_nothing_and_says_to_pass_yes(tmp_path, capsys):
    project = a_project(tmp_path)
    before = (project / "pool" / "joda_metadata.json").read_text()

    code, _ = reshuffle(project, answers=[None])

    assert code == 1
    assert "no terminal to ask; pass -y to reshuffle" in capsys.readouterr().err
    assert (project / "pool" / "joda_metadata.json").read_text() == before


def test_new_settings_are_shown_and_taken(tmp_path, capsys):
    project = a_project(tmp_path)

    reshuffle(project, "--reserve", "0.2", "--reserve-backgrounds", "0.2", "-y")

    pool = Pool.open(project / "pool")
    assert (pool.reserve_fraction, pool.reserve_background_ratio) == (0.2, 0.2)
    assert "Settings: 20% of the images with Boxes, 20% of it Background images" in capsys.readouterr().out


def test_a_proportional_background_ratio_is_shown_and_taken(tmp_path, capsys):
    project = a_project(tmp_path)

    reshuffle(project, "--reserve-backgrounds", "proportional", "-y")

    assert Pool.open(project / "pool").reserve_background_ratio == "proportional"
    out = capsys.readouterr().out
    assert "Settings: 10% of the images with Boxes, the same share of the Background images" in out
    assert "(9 with Boxes, 1 Background image)" in out  # 10% of the 10 Background images


def test_a_background_ratio_neither_a_number_nor_proportional_is_refused(tmp_path, capsys):
    project = a_project(tmp_path)

    with pytest.raises(SystemExit):
        reshuffle(project, "--reserve-backgrounds", "half", "-y")

    assert "must be a number or 'proportional', got 'half'" in capsys.readouterr().err
    assert Pool.open(project / "pool").reserve_draw == 1


def test_it_says_how_many_runs_joda_test_will_no_longer_score(tmp_path, capsys):
    project = a_project(tmp_path)
    train(["yolo", str(project / "pool"), "-y"])
    train(["yolo", str(project / "pool"), "-y"])
    (project / "runs" / "003-empty").mkdir()  # no weights: nothing to score anyway
    capsys.readouterr()

    reshuffle(project, "-y")

    assert ("2 Training runs (001-yolo26m, 002-yolo26m) were trained under Reserve draw 1; "
            "joda test will no longer score them") in capsys.readouterr().out


def test_labels_without_a_box_in_the_new_reserve_are_named(tmp_path, capsys):
    reshuffle(a_project(tmp_path), "-y")  # every Box is a cat

    assert "No Box in the new Test reserve: dog" in capsys.readouterr().out


def test_a_setting_it_cannot_draw_with_is_refused_before_asking(tmp_path, capsys):
    project = a_project(tmp_path)

    code, questions = reshuffle(project, "--reserve", "0.95")

    assert code == 1 and questions == []
    assert "at most 0.9" in capsys.readouterr().err


def test_the_project_log_records_the_reshuffle(tmp_path):
    project = a_project(tmp_path)

    reshuffle(project, "-y")

    [event] = read_events(project)
    assert event["event"] == "reshuffle" and event["draw"] == 2
    assert (event["into"], event["out_of"], event["fraction"]) == (10, 10, 0.1)
    assert event["background_ratio"] == "proportional"
    assert event["command"].startswith("joda reshuffle") and event["started"] and event["ended"]


@pytest.mark.parametrize("lock", [LOCK_FILENAME, TEST_LOCK_FILENAME])
def test_it_is_refused_while_a_run_trains_or_is_tested(tmp_path, capsys, lock):
    project = a_project(tmp_path)
    (project / "runs" / "001-yolo26m").mkdir()
    before = (project / "pool" / "joda_metadata.json").read_text()

    with hold(project / "runs" / "001-yolo26m" / lock, "joda train yolo pool", "{holder}"):
        code, _ = reshuffle(project, "-y")

    assert code == 1
    assert "joda train yolo pool" in capsys.readouterr().err
    assert (project / "pool" / "joda_metadata.json").read_text() == before


def test_it_is_refused_while_another_command_has_the_pool_open(tmp_path, capsys):
    project = a_project(tmp_path)

    with hold_pool(project / "pool", "joda add-to-pool photos cats"):
        code, _ = reshuffle(project, "-y")

    assert code == 1
    assert "is open in joda add-to-pool photos cats" in capsys.readouterr().err
    assert Pool.open(project / "pool").reserve_draw == 1


def test_it_holds_the_pool_while_it_reshuffles(tmp_path):
    from joda.lock import POOL_LOCK_FILENAME, holder_of

    project = a_project(tmp_path)
    seen = []

    main(["reshuffle", str(project)], ask=lambda q: seen.append(holder_of(project / "pool" / POOL_LOCK_FILENAME)))

    assert seen[0].command == f"joda reshuffle {project}"


def test_a_folder_that_is_not_a_project_is_refused(tmp_path, capsys):
    a_pool(tmp_path)

    code, _ = reshuffle(tmp_path / "pool", "-y")

    assert code == 1
    assert "is not a Project" in capsys.readouterr().err


def test_a_run_trained_after_the_reshuffle_is_tested_again_as_usual(tmp_path):
    project = a_project(tmp_path)
    reshuffle(project, "-y")
    train(["yolo", str(project / "pool"), "-y"])

    record = json.loads((project / "runs" / "001-yolo26m" / "joda_train.json").read_text())

    assert record["reserve_draw"] == 2


def test_in_a_terminal_enter_alone_answers_no(tmp_path, monkeypatch, capsys):
    import sys

    class Terminal:
        def isatty(self):
            return True

    project = a_project(tmp_path)
    monkeypatch.setattr(sys, "stdin", Terminal())
    monkeypatch.setattr("builtins.input", lambda question: "")

    assert main(["reshuffle", str(project)]) == 0

    assert Pool.open(project / "pool").reserve_draw == 1
    assert "Nothing changed" in capsys.readouterr().out

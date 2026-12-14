"""A Project's name: set on the Dashboard, kept in joda_project.json, the folder's name until then (ADR 0039)."""

import json

import pytest

from joda.errors import JodaError
from joda.project import MAX_NAME_LENGTH, init_project, project_name, set_project_name
from joda.project_layout import PROJECT_FILENAME


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "cats"
    init_project(folder, ["cat", "dog"])
    return folder


def record(folder):
    return json.loads((folder / PROJECT_FILENAME).read_text(encoding="utf-8"))


def test_a_project_is_named_after_its_folder_until_it_is_given_a_name(folder):
    assert project_name(folder) == "cats"


def test_setting_a_name_changes_only_the_name_in_the_record(folder):
    before = record(folder)

    assert set_project_name(folder, "  Garden cats ") == "Garden cats"

    assert project_name(folder) == "Garden cats"
    assert record(folder) == {**before, "name": "Garden cats"}


def test_an_empty_name_goes_back_to_the_folders(folder):
    set_project_name(folder, "Garden cats")

    assert set_project_name(folder, " ") == "cats"

    assert project_name(folder) == "cats" and "name" not in record(folder)


def test_a_name_keeps_any_letters_it_is_written_in(folder):
    set_project_name(folder, "Katzen im Garten · ü")

    assert project_name(folder) == "Katzen im Garten · ü"


@pytest.mark.parametrize("name", ["two\nlines", "a\ttab", "x" * (MAX_NAME_LENGTH + 1)])
def test_a_name_that_is_not_one_short_line_is_refused_and_nothing_changes(folder, name):
    before = (folder / PROJECT_FILENAME).read_text()

    with pytest.raises(ValueError):
        set_project_name(folder, name)

    assert (folder / PROJECT_FILENAME).read_text() == before


def test_a_record_it_cannot_read_is_not_overwritten(folder):
    (folder / PROJECT_FILENAME).write_text("[1, 2]\n")

    with pytest.raises(JodaError):
        set_project_name(folder, "Garden cats")

    assert (folder / PROJECT_FILENAME).read_text() == "[1, 2]\n"
    assert project_name(folder) == "cats"


def test_a_name_edited_by_hand_that_is_not_a_short_line_is_not_shown(folder):
    (folder / PROJECT_FILENAME).write_text(json.dumps({**record(folder), "name": "x" * 200}))

    assert project_name(folder) == "cats"


# --- the Dashboard ----------------------------------------------------------------------------


def dashboard(folder):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from joda.dashboard.app import create_app

    c = TestClient(create_app(folder, "t", 8359, page=folder / "no-page"), base_url="http://127.0.0.1:8359")
    c.cookies.set("joda_token_8359", "t")
    return c


CHANGE = {"Origin": "http://127.0.0.1:8359", "X-Joda": "1"}


def test_the_dashboard_sets_the_name_and_shows_it_at_once(folder):
    c = dashboard(folder)
    first = c.get("/api/project")
    assert (first.json()["name"], first.json()["folder"]) == ("cats", "cats")

    assert c.put("/api/project/name", json={"name": "Garden cats"}, headers=CHANGE).status_code == 204

    again = c.get("/api/project", headers={"If-None-Match": first.headers["ETag"]})
    assert again.status_code == 200  # not "unchanged": only the name changed
    assert (again.json()["name"], again.json()["folder"]) == ("Garden cats", "cats")


def test_the_dashboard_refuses_a_name_that_is_not_one_short_line(folder):
    response = dashboard(folder).put("/api/project/name", json={"name": "two\nlines"}, headers=CHANGE)

    assert response.status_code == 400 and "one line" in response.json()["detail"]
    assert project_name(folder) == "cats"


def test_only_the_dashboards_own_page_can_rename(folder):
    c = dashboard(folder)

    assert c.put("/api/project/name", json={"name": "x"}, headers={"X-Joda": "1"}).status_code == 403
    assert c.put("/api/project/name", json={"name": "x"}, headers={"Origin": CHANGE["Origin"]}).status_code == 403
    assert project_name(folder) == "cats"

import json

import pytest
from conftest import make_image

from jdas.box import Box
from jdas.errors import JdasError
from jdas.pool import Pool, TestReserve
from jdas.project import init_project, resolve_pool

CAT = Box("cat", 0.5, 0.5, 0.1, 0.1)


def test_a_new_project_holds_a_pool_a_runs_folder_and_its_record(tmp_path):
    project = tmp_path / "cats"

    report = init_project(project, ["cat", "dog"], fraction=0.15, background_ratio=0.2)

    assert not report.adopted
    assert sorted(p.name for p in project.iterdir()) == ["jdas_project.json", "pool", "runs"]
    assert list((project / "runs").iterdir()) == []
    pool = Pool.open(project / "pool")
    assert pool.labels == ["cat", "dog"]
    assert (pool.reserve_fraction, pool.reserve_background_ratio) == (0.15, 0.2)
    record = json.loads((project / "jdas_project.json").read_text())
    assert record.keys() == {"version", "created"}
    assert record["version"] == 1


def test_an_existing_empty_folder_becomes_a_project(tmp_path):
    init_project(tmp_path, ["cat"])

    assert (tmp_path / "jdas_project.json").is_file()
    assert Pool.open(tmp_path / "pool").reserve_fraction == 0.1


def test_a_new_project_needs_labels(tmp_path):
    with pytest.raises(JdasError, match="--labels"):
        init_project(tmp_path / "cats", None)
    assert not (tmp_path / "cats").exists()


@pytest.mark.parametrize("fraction, ratio", [(1.0, 0.1), (0.1, -0.1)])
def test_reserve_settings_out_of_range_are_refused(tmp_path, fraction, ratio):
    with pytest.raises(JdasError, match="at least 0 and below 1"):
        init_project(tmp_path / "cats", ["cat"], fraction=fraction, background_ratio=ratio)
    assert not (tmp_path / "cats").exists()


def test_a_folder_holding_other_things_but_no_pool_is_refused_and_left_alone(tmp_path):
    (tmp_path / "notes.txt").write_text("mine")

    with pytest.raises(JdasError, match="not empty and holds no pool"):
        init_project(tmp_path, ["cat"])
    assert [p.name for p in tmp_path.iterdir()] == ["notes.txt"]


def test_a_project_is_not_made_twice(tmp_path):
    init_project(tmp_path, ["cat"])

    with pytest.raises(JdasError, match="already a Project"):
        init_project(tmp_path, ["cat"])


def old_layout(tmp_path, decided=False):
    """A Pool with a Metadata file, a runs/ and a Training set next to it, as before Projects."""
    pool = tmp_path / "pool"
    pool.mkdir()
    make_image(pool, "0001.jpg")
    reserve = TestReserve(not_reserved={"0001.jpg"}) if decided else None
    Pool.create(pool, ["cat", "dog"], {"0001.jpg": [CAT]}, reserve=reserve)
    (tmp_path / "runs" / "yolo26m-old").mkdir(parents=True)
    (tmp_path / "training_set").mkdir()
    return tmp_path


def test_a_pool_already_there_is_adopted_without_changing_anything_around_it(tmp_path):
    folder = old_layout(tmp_path)
    before = (folder / "pool" / "jdas_metadata.json").read_text()

    report = init_project(folder, None)

    assert report.adopted
    assert sorted(p.name for p in folder.iterdir()) == ["jdas_project.json", "pool", "runs", "training_set"]
    assert (folder / "runs" / "yolo26m-old").is_dir()
    assert (folder / "pool" / "jdas_metadata.json").read_text() == before
    assert report.pool.labels == ["cat", "dog"]


def test_an_adopted_pool_keeps_its_labels_and_refuses_others(tmp_path):
    folder = old_layout(tmp_path)

    with pytest.raises(JdasError, match="annotate --labels"):
        init_project(folder, ["cat", "dog", "bird"])
    assert not (folder / "jdas_project.json").exists()

    init_project(folder, ["cat", "dog"])  # the same Label set is fine
    assert (folder / "jdas_project.json").is_file()


def test_an_adopted_pool_takes_reserve_settings_while_nothing_is_decided(tmp_path):
    folder = old_layout(tmp_path)

    init_project(folder, None, fraction=0.2, background_ratio=0.3)

    pool = Pool.open(folder / "pool")
    assert (pool.reserve_fraction, pool.reserve_background_ratio) == (0.2, 0.3)


def test_an_adopted_pool_refuses_reserve_settings_once_an_image_is_decided(tmp_path):
    folder = old_layout(tmp_path, decided=True)

    with pytest.raises(JdasError, match="already decided"):
        init_project(folder, None, fraction=0.2)
    assert not (folder / "jdas_project.json").exists()


def test_a_pool_folder_without_metadata_is_adopted_with_the_labels_given(tmp_path):
    (tmp_path / "pool").mkdir()
    make_image(tmp_path / "pool", "0001.jpg")

    with pytest.raises(JdasError, match="--labels"):
        init_project(tmp_path, None)

    report = init_project(tmp_path, ["cat"])
    assert report.adopted
    assert report.pool.labels == ["cat"]
    assert report.pool.queue() == ["0001.jpg"]
    assert (tmp_path / "runs").is_dir()


def test_a_project_folder_stands_for_its_pool(tmp_path):
    init_project(tmp_path / "cats", ["cat"])

    assert resolve_pool(tmp_path / "cats") == tmp_path / "cats" / "pool"
    assert resolve_pool(tmp_path / "cats" / "pool") == tmp_path / "cats" / "pool"
    assert resolve_pool(tmp_path / "elsewhere") == tmp_path / "elsewhere"


def test_adopting_refuses_a_pool_another_command_has_open(tmp_path):
    from jdas.lock import hold_pool

    folder = old_layout(tmp_path)

    with hold_pool(folder / "pool", "jdas annotate pool"):
        with pytest.raises(JdasError, match="is open in jdas annotate pool"):
            init_project(folder, None)

    assert not (folder / "jdas_project.json").exists()

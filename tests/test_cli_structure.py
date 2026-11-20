import json

import pytest
from conftest import make_image

from jdas.cli import main
from jdas.pool import Box, Pool, TestReserve


@pytest.fixture
def folder(tmp_path):
    """90 images with one cat Box each and 10 Negative samples; 9 and 1 of them reserved for Test."""
    folder = tmp_path / "images"
    folder.mkdir()
    annotations = {f"p{i:03d}.jpg": [Box("cat", 0.5, 0.5, 0.2, 0.2)] for i in range(90)}
    annotations |= {f"n{i:03d}.jpg": [] for i in range(10)}
    for name in annotations:
        make_image(folder, name)
    reserved = {f"p{i:03d}.jpg" for i in range(9, 90, 10)} | {"n000.jpg"}
    Pool.create(folder, ["cat", "dog"], annotations,
                reserve=TestReserve(reserved=reserved, not_reserved=set(annotations) - reserved))
    return folder


def test_structure_writes_training_set_next_to_the_pool_folder_by_default(folder):
    code = main(["structure", str(folder), "--seed", "1"])

    out = folder.parent / "training_set"
    assert code == 0
    assert (out / "data.yaml").is_file()
    record = json.loads((out / "jdas_structure.json").read_text())
    assert record["counts"]["test"] == 10  # 9 with Boxes and 1 Negative sample
    assert 70 <= record["counts"]["train"] <= 73  # a surplus Negative sample may be trimmed
    assert 16 <= record["counts"]["val"] <= 18


def test_structure_writes_to_an_explicit_output_folder_with_the_given_options(folder, tmp_path):
    out = tmp_path / "elsewhere"

    code = main(["structure", str(folder), str(out), "--val", "0.1", "--negatives", "0.0", "--seed", "1"])

    assert code == 0
    record = json.loads((out / "jdas_structure.json").read_text())
    assert record["options"] == {
        "val": 0.1, "negatives": 0.0, "count": None, "reserve_fraction": 0.1, "reserve_negative_ratio": 0.1,
        "format": "yolo",
    }
    assert sum(record["counts"].values()) == 91  # the reserved Negative sample is never left out


def test_structure_copies_the_test_reserve_and_leaves_the_pool_alone(folder):
    before = (folder / "jdas_metadata.json").read_text()

    assert main(["structure", str(folder), "--seed", "1"]) == 0

    assert (folder / "jdas_metadata.json").read_text() == before
    test_images = sorted(p.name for p in (folder.parent / "training_set" / "images" / "test").iterdir())
    assert test_images == sorted(Pool.open(folder).reserved())


def test_test_option_is_gone(folder):
    with pytest.raises(SystemExit) as exit_info:
        main(["structure", str(folder), "--test", "0.1"])
    assert exit_info.value.code == 2


def test_summary_table_shows_images_negatives_and_boxes_per_label(folder, tmp_path, capsys):
    main(["structure", str(folder), str(tmp_path / "o"), "--negatives", "0", "--seed", "1"])

    out = capsys.readouterr().out
    rows = {line.split()[0]: line.split() for line in out.splitlines() if line.split()}
    assert rows["Split"][:3] == ["Split", "Images", "Negatives"]
    assert rows["Split"][-2:] == ["cat", "dog"]
    assert rows["train"][1:4] == ["65", "0", "(0%)"]
    assert rows["val"][1:4] == ["16", "0", "(0%)"]
    assert rows["test"][1:4] == ["10", "1", "(10%)"]
    assert rows["train"][-2:] == ["65", "0"]  # one cat Box per image, no dogs


def test_label_gaps_are_printed_as_short_warnings(folder, capsys):
    main(["structure", str(folder), "--seed", "1"])

    assert "val: no dog" in capsys.readouterr().err


def test_non_empty_output_folder_is_refused(folder, tmp_path, capsys):
    out = tmp_path / "busy"
    out.mkdir()
    (out / "x").write_text("x")

    assert main(["structure", str(folder), str(out)]) == 1
    assert "not empty" in capsys.readouterr().err


def test_explicit_negative_ratio_that_cannot_be_reached_is_an_error(folder, tmp_path, capsys):
    assert main(["structure", str(folder), str(tmp_path / "o"), "--negatives", "0.5"]) == 1
    assert "Negative samples" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_folder_that_was_never_annotated_is_an_error(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")

    assert main(["structure", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "jdas annotate" in err
    assert "--labels" not in err


def test_only_the_yolo_format_is_accepted(folder):
    with pytest.raises(SystemExit) as exit_info:
        main(["structure", str(folder), "--format", "coco"])
    assert exit_info.value.code == 2


def test_count_option_caps_the_training_set_and_is_recorded(folder, tmp_path):
    out = tmp_path / "small"

    assert main(["structure", str(folder), str(out), "--count", "50", "--seed", "1"]) == 0

    record = json.loads((out / "jdas_structure.json").read_text())
    assert record["options"]["count"] == 50
    assert record["counts"]["train"] + record["counts"]["val"] == 50
    assert record["counts"]["test"] == 10

import pytest
from conftest import make_image

from jdas.errors import JdasError
from jdas.yolo_folder import check_yolo_folder, read_data_yaml

DATA_YAML = 'train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: "cat"\n  1: "dog"\n'


def training_set(root, data_yaml=DATA_YAML, splits=("train", "val", "test")):
    for split in splits:
        make_image(root / "images" / split, "a.jpg")
        labels = root / "labels" / split
        labels.mkdir(parents=True, exist_ok=True)
        (labels / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    if data_yaml is not None:
        (root / "data.yaml").write_text(data_yaml)
    return root


def test_a_jdas_training_set_passes(tmp_path):
    result = check_yolo_folder(training_set(tmp_path))

    assert result.names == {0: "cat", 1: "dog"}
    assert list(result.splits) == ["train", "val", "test"]
    assert result.splits["train"].image_count == 1
    assert result.has_test
    assert result.warnings == []


def test_without_a_test_split_there_is_nothing_to_test(tmp_path):
    root = training_set(tmp_path, DATA_YAML.replace("test: images/test\n", ""), splits=("train", "val"))

    assert not check_yolo_folder(root).has_test


def test_a_folder_without_data_yaml_is_refused(tmp_path):
    with pytest.raises(JdasError, match="no data.yaml"):
        check_yolo_folder(training_set(tmp_path, data_yaml=None))


def test_a_missing_folder_is_refused(tmp_path):
    with pytest.raises(JdasError, match="not a folder"):
        check_yolo_folder(tmp_path / "nope")


@pytest.mark.parametrize("data_yaml, message", [
    ("train: images/train\nval: images/val\n", "no readable 'names'"),
    ("train: images/train\nval: images/val\nnames:\n  - cat\n", "no readable 'names'"),
    ("train: images/train\nval: images/val\nnames:\n  0: cat\n  2: dog\n", "without gaps"),
    ("val: images/val\nnames: [cat]\n", "no 'train:'"),
    ("train: images/train\nval: images/nope\nnames: [cat]\n", "is not a folder"),
    ("train: images/train\nval: labels/val\nnames: [cat]\n", "inside"),
])
def test_a_data_yaml_ultralytics_cannot_use_is_refused(tmp_path, data_yaml, message):
    root = training_set(tmp_path, data_yaml, splits=("train", "val"))
    with pytest.raises(JdasError, match=message):
        check_yolo_folder(root)


def test_a_path_pointing_elsewhere_is_refused_but_this_folder_is_fine(tmp_path):
    root = training_set(tmp_path / "set", DATA_YAML)
    (root / "data.yaml").write_text(f'path: "{root}"\n' + DATA_YAML)
    assert check_yolo_folder(root).root == root

    (root / "data.yaml").write_text('path: "/somewhere/else"\n' + DATA_YAML)
    with pytest.raises(JdasError, match="delete the 'path:' line"):
        check_yolo_folder(root)


def test_a_test_folder_missing_from_data_yaml_is_refused(tmp_path):
    root = training_set(tmp_path, DATA_YAML.replace("test: images/test\n", ""))
    with pytest.raises(JdasError, match="add the line 'test: images/test'"):
        check_yolo_folder(root)


def test_an_empty_train_split_is_refused(tmp_path):
    root = training_set(tmp_path)
    (root / "images" / "train" / "a.jpg").unlink()
    with pytest.raises(JdasError, match="train Split .* has no images"):
        check_yolo_folder(root)


@pytest.mark.parametrize("line, message", [
    ("1 0.5 0.5\n", "expected 'label x y width height'"),
    ("cat 0.5 0.5 0.2 0.2\n", "expected 'label x y width height'"),
    ("5 0.5 0.5 0.2 0.2\n", "label number 5 is not in the names"),
])
def test_a_bad_label_line_is_refused_with_its_place(tmp_path, line, message):
    root = training_set(tmp_path)
    (root / "labels" / "val" / "a.txt").write_text("0 0.1 0.1 0.1 0.1\n" + line)
    with pytest.raises(JdasError, match=f"a.txt, line 2: {message}"):
        check_yolo_folder(root)


def test_an_image_without_a_label_file_is_only_a_warning(tmp_path):
    root = training_set(tmp_path)
    (root / "labels" / "train" / "a.txt").unlink()

    result = check_yolo_folder(root)

    assert result.warnings == [
        "1 image(s) in the train Split have no label file; they are trained as Negative samples"
    ]


def test_data_yaml_entries_and_names_are_read(tmp_path):
    (tmp_path / "data.yaml").write_text(
        '# a comment\npath: "/x"\ntrain: images/train\nnames:\n  0: cat\n  1: "dog"\nnc: 2\n'
    )
    entries, names = read_data_yaml(tmp_path / "data.yaml")
    assert entries == {"path": "/x", "train": "images/train", "nc": "2"}
    assert names == {0: "cat", 1: "dog"}

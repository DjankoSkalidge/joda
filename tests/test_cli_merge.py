import pytest

from jdas.cli import main
from jdas.dataset import Dataset
from test_merge import CAT, DOG, dataset_folder, same_picture


def test_merge_combines_inputs_into_the_last_argument_and_reports_per_input(tmp_path, capsys):
    a = dataset_folder(tmp_path / "a", {"1.jpg": [CAT], "2.jpg": "lost", "3.jpg": []})
    b = dataset_folder(tmp_path / "b", {"1.jpg": [DOG]})
    same_picture(a, "1.jpg", b, "9.jpg", [CAT])
    c = dataset_folder(tmp_path / "c", {"1.jpg": None})
    out = tmp_path / "merged"

    code = main(["merge", str(a), str(b), str(c), str(out)])

    assert code == 0
    assert len(Dataset.open(out).images()) == 4
    lines = capsys.readouterr().out.splitlines()
    line_a = next(line for line in lines if str(a) in line)
    line_b = next(line for line in lines if str(b) in line)
    assert "2 copied" in line_a and "1 Lost" in line_a
    assert "1 copied" in line_b and "1 duplicate" in line_b
    assert any("4 images" in line and str(out) in line for line in lines)


def test_merge_needs_at_least_two_inputs(tmp_path, capsys):
    a = dataset_folder(tmp_path / "a", {"1.jpg": [CAT]})

    with pytest.raises(SystemExit) as exit_info:
        main(["merge", str(a), str(tmp_path / "merged")])

    assert exit_info.value.code == 2
    assert "two" in capsys.readouterr().err
    assert not (tmp_path / "merged").exists()


def test_merge_refusal_is_an_error_exit(tmp_path, capsys):
    a = dataset_folder(tmp_path / "a", {"1.jpg": [CAT]}, labels=("cat", "dog"))
    b = dataset_folder(tmp_path / "b", {"1.jpg": []}, labels=("cat",))

    assert main(["merge", str(a), str(b), str(tmp_path / "merged")]) == 1
    assert "Label sets differ" in capsys.readouterr().err


def test_merge_warnings_go_to_stderr(tmp_path, capsys):
    a = dataset_folder(tmp_path / "a", {"1.jpg": [CAT]})
    b = dataset_folder(tmp_path / "b", {})
    same_picture(a, "1.jpg", b, "1.jpg", [DOG])

    assert main(["merge", str(a), str(b), str(tmp_path / "merged")]) == 0
    assert "different Boxes" in capsys.readouterr().err

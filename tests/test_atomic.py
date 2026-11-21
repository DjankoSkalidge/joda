import os
import stat

import pytest

from jdas.atomic import atomic_replace


@pytest.fixture
def umask_022():
    old = os.umask(0o022)
    yield
    os.umask(old)


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def test_a_new_file_gets_the_umask_default_not_0600(tmp_path, umask_022):
    path = tmp_path / "new.txt"

    with atomic_replace(path) as tmp:
        tmp.write_text("hello")

    assert path.read_text() == "hello"
    assert mode(path) == 0o644


def test_a_replaced_file_keeps_its_permissions(tmp_path, umask_022):
    path = tmp_path / "shared.txt"
    path.write_text("old")
    path.chmod(0o664)

    with atomic_replace(path) as tmp:
        tmp.write_text("new")

    assert path.read_text() == "new"
    assert mode(path) == 0o664


def test_a_failed_write_leaves_the_file_as_it_was_and_no_temporary_file(tmp_path):
    path = tmp_path / "keep.txt"
    path.write_text("old")

    with pytest.raises(RuntimeError), atomic_replace(path) as tmp:
        tmp.write_text("half")
        raise RuntimeError("crash")

    assert path.read_text() == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep.txt"]

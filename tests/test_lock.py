import os
import signal
import subprocess
import sys

import pytest

from joda.lock import POOL_LOCK_FILENAME, Holder, LockHeld, hold, hold_pool, holder_of


def test_a_lock_records_its_holder_while_held_and_is_deleted_after(tmp_path):
    path = tmp_path / "x.lock"

    with hold(path, "joda annotate cats", "busy: {holder}"):
        holder = holder_of(path)
        assert holder.pid == os.getpid()
        assert holder.command == "joda annotate cats"
        assert holder.started

    assert not path.exists()
    assert holder_of(path) is None


def test_a_second_holder_is_refused_with_who_holds_it(tmp_path):
    path = tmp_path / "x.lock"

    with hold(path, "joda annotate cats", "first"):
        with pytest.raises(LockHeld) as refused:
            with hold(path, "joda add-to-pool", "the Pool is open in {holder}; close it"):
                pass

    message = str(refused.value)
    assert message.startswith("the Pool is open in joda annotate cats (pid ")
    assert message.endswith("; close it")
    assert refused.value.holder.pid == os.getpid()


def test_the_lock_is_free_again_after_the_block_even_when_it_raises(tmp_path):
    path = tmp_path / "x.lock"
    with pytest.raises(RuntimeError):
        with hold(path, None, "busy"):
            raise RuntimeError

    with hold(path, None, "busy"):
        pass


def test_a_lock_file_left_by_a_killed_process_blocks_nobody(tmp_path):
    path = tmp_path / "x.lock"
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import sys, time; from pathlib import Path; from joda.lock import hold\n"
         "with hold(Path(sys.argv[1]), 'joda train yolo cats', 'busy'):\n"
         "    print('held', flush=True); time.sleep(60)",
         str(path)],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout.readline() == "held\n"
        assert holder_of(path).pid == child.pid
        assert holder_of(path).command == "joda train yolo cats"
        with pytest.raises(LockHeld):
            with hold(path, None, "busy"):
                pass
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait()

    assert path.exists()  # nobody cleaned up...
    assert holder_of(path) is None  # ...but nobody holds it
    with hold(path, None, "busy"):
        pass


def test_an_unreadable_lock_file_still_refuses(tmp_path):
    path = tmp_path / "x.lock"
    with hold(path, None, "first") as fd:
        os.ftruncate(fd, 0)
        os.pwrite(fd, b"not json", 0)
        with pytest.raises(LockHeld) as refused:
            with hold(path, None, "open in {holder}"):
                pass

    assert refused.value.holder == Holder(None, None, None)
    assert str(refused.value) == "open in another joda command"


def test_the_pool_lock_lives_in_the_pool(tmp_path):
    with hold_pool(tmp_path, "joda annotate cats"):
        assert (tmp_path / POOL_LOCK_FILENAME).is_file()
        with pytest.raises(LockHeld, match=f"the Pool {tmp_path} is open in joda annotate cats"):
            with hold_pool(tmp_path, "joda annotate cats"):
                pass


@pytest.mark.parametrize("left_behind", [True, False], ids=["stale-file", "no-file"])
def test_someone_asking_who_holds_the_lock_does_not_make_a_command_refuse(tmp_path, left_behind):
    path = tmp_path / "x.lock"
    if left_behind:
        path.write_text('{"pid": 1}\n')
    else:
        path.write_text("")
    # holder_of takes the lock shared for a moment; here a child keeps it shared for 0.1 s
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import fcntl, os, sys, time\n"
         "fd = os.open(sys.argv[1], os.O_RDONLY); fcntl.flock(fd, fcntl.LOCK_SH)\n"
         "print('probing', flush=True); time.sleep(0.1)",
         str(path)],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout.readline() == "probing\n"
        with hold(path, "joda annotate cats", "busy"):
            assert holder_of(path).command == "joda annotate cats"
    finally:
        child.wait()


def test_a_new_lock_file_leaves_no_temporary_file_behind(tmp_path):
    path = tmp_path / "x.lock"

    with hold(path, None, "first"):
        with pytest.raises(LockHeld):
            with hold(path, None, "busy"):
                pass
        assert [p.name for p in tmp_path.iterdir()] == ["x.lock"]

    assert list(tmp_path.iterdir()) == []

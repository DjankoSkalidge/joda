"""Lock files: a file that is `flock`ed for as long as a command runs (ADR 0013, 0014).

The operating system drops a `flock` when its process ends, however it ends, so a
lock file left behind by a crash never blocks anyone. The file holds who holds it
(pid, start time, command line), for messages and for the Dashboard to show. Needs
`fcntl` (Linux, macOS) and a local disk: on SMB/CIFS shares a `flock` may lock nothing.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from jdas.atomic import file_mode
from jdas.errors import JdasError


@dataclass(frozen=True)
class Holder:
    """Who holds a lock; fields are None when the file could not be read."""

    pid: int | None
    started: str | None
    command: str | None

    def describe(self) -> str:
        """E.g. `jdas annotate cats (pid 1234, since 2026-11-21T14:02:11)`."""
        details = ", ".join(part for part in (
            f"pid {self.pid}" if self.pid is not None else None,
            f"since {self.started}" if self.started else None,
        ) if part)
        what = self.command or "another jdas command"
        return f"{what} ({details})" if details else what


class LockHeld(JdasError):
    """The lock is held by another process."""

    def __init__(self, message: str, holder: Holder):
        super().__init__(message)
        self.holder = holder


@contextmanager
def hold(path: Path, command: str | None, refusal: str) -> Iterator[int]:
    """Hold an exclusive lock on `path` for the block; yields the locked file descriptor.

    Raises LockHeld when another process holds it, with `refusal` as the message,
    its `{holder}` filled in with who that is. The file is deleted when the block
    ends. Pass the yielded descriptor to a child process (`pass_fds`) to keep the
    lock until the child has exited too.
    """
    record = {"pid": os.getpid(), "started": datetime.now().isoformat(timespec="seconds"), "command": command}
    fd = _acquire(path, (json.dumps(record) + "\n").encode())
    if fd is None:
        holder = holder_of(path) or Holder(None, None, None)
        raise LockHeld(refusal.format(holder=holder.describe()), holder)
    try:
        yield fd
    finally:
        # Deleted while still locked, so nobody can lock this file after us and then
        # find it gone; a newcomer makes a fresh one.
        path.unlink(missing_ok=True)
        os.close(fd)


POOL_LOCK_FILENAME = "jdas_pool.lock"


def hold_pool(pool_dir: Path, command: str | None) -> AbstractContextManager[int]:
    """Hold the Pool's lock: only one command changes a Pool at a time (ADR 0014)."""
    return hold(
        pool_dir / POOL_LOCK_FILENAME, command,
        f"the Pool {pool_dir} is open in {{holder}}; wait for it to finish, or close it",
    )


def holder_of(path: Path) -> Holder | None:
    """Who holds the lock on `path`, or None when nobody does (or there is no file)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return _read_holder(fd)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None  # left behind by a process that has ended
    finally:
        os.close(fd)


def _acquire(path: Path, contents: bytes) -> int | None:
    """Lock `path` and write `contents` into it; None when another process holds it."""
    while True:
        fd = _create_locked(path, contents)
        if fd is not None:
            return fd
        # The name is taken: by a holder, or by a file one left behind when it ended.
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError:
            continue  # deleted just now; make it again
        try:
            if not _lock_exclusive(fd):
                os.close(fd)
                return None
            # The holder before us may have deleted the file between our open and our
            # lock; then we locked a file nobody else will find. Start again.
            try:
                same = os.stat(path).st_ino == os.fstat(fd).st_ino
            except FileNotFoundError:
                same = False
            if same:
                os.ftruncate(fd, 0)
                os.pwrite(fd, contents, 0)
                return fd
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)


def _create_locked(path: Path, contents: bytes) -> int | None:
    """Make `path` as a file that is locked and filled in from the moment it appears; None if it exists.

    It is made under a temporary name first and then linked into place, so nobody
    ever sees a new lock file that is not locked yet (and takes it for one left behind).
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)  # nobody else knows this file yet
        os.pwrite(fd, contents, 0)
        os.fchmod(fd, file_mode(path))  # readable by whoever may read the folder, like other files
        try:
            os.link(tmp, path)
        except FileExistsError:
            os.close(fd)
            return None
        return fd
    except BaseException:
        os.close(fd)
        raise
    finally:
        os.unlink(tmp)


def _lock_exclusive(fd: int) -> bool:
    """Lock `fd`; False when another process holds it.

    Tried a few times over 0.2 s first: someone only asking who holds the lock
    (`holder_of`) has it shared for a moment, and must not make us give up.
    """
    for attempt in range(_ATTEMPTS):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if attempt < _ATTEMPTS - 1:
                time.sleep(0.02)
    return False


_ATTEMPTS = 10


def _read_holder(fd: int) -> Holder:
    try:
        data = json.loads(os.pread(fd, 4096, 0) or b"{}")
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    pid = data.get("pid")
    return Holder(
        pid if isinstance(pid, int) else None,
        data.get("started") if isinstance(data.get("started"), str) else None,
        data.get("command") if isinstance(data.get("command"), str) else None,
    )

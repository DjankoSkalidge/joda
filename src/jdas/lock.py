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
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from jdas.pool import JdasError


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
    its `{holder}` filled in with who that is. The file is deleted when the block ends. Pass the yielded descriptor to a
    child process (`pass_fds`) to keep the lock until the child has exited too.
    """
    fd = _acquire(path)
    if fd is None:
        holder = holder_of(path) or Holder(None, None, None)
        raise LockHeld(refusal.format(holder=holder.describe()), holder)
    try:
        record = {"pid": os.getpid(), "started": datetime.now().isoformat(timespec="seconds"),
                  "command": command}
        os.ftruncate(fd, 0)
        os.pwrite(fd, (json.dumps(record) + "\n").encode(), 0)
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


def _acquire(path: Path) -> int | None:
    """Open and lock `path`; None when another process holds it."""
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        except BaseException:
            os.close(fd)
            raise
        # The holder before us may have deleted the file between our open and our
        # lock; then we locked a file nobody else will find. Start again.
        try:
            same = os.stat(path).st_ino == os.fstat(fd).st_ino
        except FileNotFoundError:
            same = False
        if same:
            return fd
        os.close(fd)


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

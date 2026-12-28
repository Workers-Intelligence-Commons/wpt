"""A lock between processes on a file, which the operating system releases
when the process that holds it ends, however it ends."""

import errno
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def held(path: Path):
    """Whether this process holds the lock of the file at path (made when absent) while the block runs: False when
    another process holds it."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        yield _take(descriptor)
    finally:
        os.close(descriptor)  # which releases it


def _take(descriptor: int) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return False
        raise
    return True

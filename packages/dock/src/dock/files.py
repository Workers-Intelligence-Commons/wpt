"""The sha256 of a local file, and a lock the operating system holds on a file
for one process."""

import errno
import hashlib
import os


def sha256_file(path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def lock_file(path, wait=True) -> int | None:
    """An open descriptor of path (created when missing), locked for this
    process. While another process holds it: waits, or None without wait.
    The system releases it when the process ends, crash included. Threads of
    one process need their own lock."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if not wait or error.errno != errno.EDEADLOCK:  # LK_LOCK gives up after 10 seconds: try again
                        raise
        else:
            import fcntl
            fcntl.flock(descriptor, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except OSError as error:
        os.close(descriptor)
        if not wait and error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLOCK):
            return None
        raise
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def unlock_file(descriptor: int):
    """Release a lock_file lock and close its descriptor."""
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)

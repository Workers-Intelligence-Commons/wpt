"""The form of every line the depot prints for people:

    2026-11-05 15:27:29 INFO snapshot depot-1: 2,273 texts

its UTC time to the second, its level, then its text. A text of several
lines gets this start on each of them."""

import sys
from datetime import UTC, datetime

INFO, WARNING, ERROR = "INFO", "WARNING", "ERROR"


def say(text, level=INFO):
    """Print text, at once and in one write, so that the lines of two
    threads do not mix: on standard output for INFO, on standard error for
    the other levels."""
    start = f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S} {level}"
    stream = sys.stdout if level == INFO else sys.stderr
    stream.write("".join(f"{start} {part}\n" if part else f"{start}\n" for part in str(text).split("\n")))
    stream.flush()

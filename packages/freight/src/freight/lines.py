"""The lines the freight prints for the people who run it: each with its UTC
time and its level.

    say(text, level)   print text: to standard output, or to standard error for a WARNING or an ERROR
"""

import sys
from datetime import UTC, datetime

INFO, WARNING, ERROR = "INFO", "WARNING", "ERROR"


def say(text, level: str = INFO):
    """Print text at once and in one write, so the lines of two threads do not mix; each line of a text of several
    gets its time and level."""
    start = f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S} {level}"
    stream = sys.stderr if level in (WARNING, ERROR) else sys.stdout
    stream.write("".join(f"{start} {part}".rstrip() + "\n" for part in str(text).split("\n")))
    stream.flush()

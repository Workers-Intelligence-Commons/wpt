"""The names a dock allows for the stages and results of its cache, the
things it holds, and run records and their files."""

import re
from dataclasses import dataclass

NAME_CHARACTERS = "A-Za-z0-9._-"  # what a name may hold, as a regular expression class
NAME = re.compile(f"[{NAME_CHARACTERS}]+")
PLAIN_NAME = "[A-Za-z0-9_-][A-Za-z0-9._-]*"  # a name as openapi.yaml gives it: NAME, not starting with '.'
KEY = re.compile(f"{PLAIN_NAME}(/{PLAIN_NAME})*")
SHA256 = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class File:
    """One stored file, as whatever names it knows it: its key, without the
    .zst the dock adds when it keeps the file compressed, and the sha256
    of its bytes, which every read checks."""

    key: str
    sha256: str

    @classmethod
    def of(cls, reference) -> "File":
        """The File a record's reference to a file names: {"key", "sha256"}."""
        return cls(reference["key"], reference["sha256"])

    def reference(self) -> dict:
        """The one shape a record refers to a file by: {"key", "sha256"}."""
        return {"key": self.key, "sha256": self.sha256}


def check_name(part):
    """ValueError unless part can name a stage, a result or something a
    dock holds: letters, digits, '.', '_' and '-' only, not starting
    with '.'."""
    if not NAME.fullmatch(part) or part.startswith("."):
        raise ValueError(f"names use letters, digits, '.', '_' and '-' only, and do not start with '.': {part!r}")


def check_record_name(part):
    """ValueError unless part can name a record file: what check_name allows."""
    check_name(part)


def as_record_name(text) -> str:
    """text made into a part of a run's or record file's name that
    check_record_name accepts: '-' for each character it does not allow,
    without the leading '.'s, and '-' for nothing left."""
    return re.sub(f"[^{NAME_CHARACTERS}]", "-", str(text)).lstrip(".") or "-"

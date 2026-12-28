"""The names the dock allows (packages/wpt-services' copy of its
description, `Name`), for what WPT names there: runs and their files,
models, stages and results."""

import re

CHARACTERS = "A-Za-z0-9._-"  # what a name may hold, as a regular expression class
NAME = re.compile(f"[A-Za-z0-9_-][{CHARACTERS}]*")


def check_name(part):
    """ValueError unless part can name something the dock holds: letters, digits, '.', '_' and '-' only, not
    starting with '.'."""
    if not isinstance(part, str) or not NAME.fullmatch(part):
        raise ValueError(f"names use letters, digits, '.', '_' and '-' only, and do not start with '.': {part!r}")


def as_record_name(text) -> str:
    """text made into a part of a run's or a run's file's name that check_name accepts: '-' for each character it
    does not allow, without the leading '.'s, and '-' for nothing left."""
    return re.sub(f"[^{CHARACTERS}]", "-", str(text)).lstrip(".") or "-"

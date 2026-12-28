import re


def bare(printed: str) -> str:
    """What a command printed for people, without the time and level each line begins with."""
    return re.sub(r"(?m)^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d (?:INFO|WARNING|ERROR) ?", "", printed)

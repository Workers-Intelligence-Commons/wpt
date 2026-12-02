"""What the vocabulary job and the measure job share: the sample of the
plain texts each reads, chosen by WPT's rule (wpt_corpus.parts.shares) from
its settings {shares, alpha, bytes}, and the check of a job's settings.

    checked(settings, allowed, what)   ValueError for a setting not allowed
    sample(freight, settings)          (the plain texts the sample takes, in order, what the rule said of itself)
    texts(freight, chosen)             the content of each text chosen, in order
"""

from .parts import shares
from .parts.balance import ALPHA
from .parts.part import Part

PLAIN = "plain"
SAMPLE = {"shares", "alpha", "bytes"}
BATCH = 4096  # texts read at a time


def checked(settings: dict, allowed: set, what: str):
    """ValueError when settings name one not in allowed; what names the settings' owner in the error."""
    if set(settings) - allowed:
        raise ValueError(f"no setting {', '.join(sorted(set(settings) - allowed))}: {what} takes "
                         f"{', '.join(sorted(allowed))}")


def sample(freight, settings: dict) -> tuple[list[dict], dict]:
    """(the plain texts the sample takes, in order, what the rule said of itself)."""
    if settings.get("bytes") is None:
        raise ValueError("a sample has a size in bytes")
    chosen = []
    part = Part(freight, "sample", [], [PLAIN], chosen.extend)
    said = shares.take(part, [PLAIN], settings.get("shares"), settings["bytes"], settings.get("alpha", ALPHA))
    return chosen, said


def texts(freight, chosen: list[dict]):
    """The content of each item chosen, in order, read BATCH at a time."""
    for start in range(0, len(chosen), BATCH):
        yield from freight.contents([[one["id"], one["revision"], one["piece"]] for one in chosen[start:start + BATCH]])

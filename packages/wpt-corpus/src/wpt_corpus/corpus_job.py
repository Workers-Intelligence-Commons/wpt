"""The corpus job (wpt_corpus.jobs): the parts of a corpus, one after the
other, each written as texts (wpt_corpus.writing). Its module imports only
what the job needs, so the code a request sends for it, and the delivery
key, covers that code alone (wpt_corpus.code).

    corpus       the program's entry
    corpus_job   what the job answers
"""

import re
import sys

from . import exchange
from .parts import shares
from .parts.balance import ALPHA
from .parts.part import Part
from .sampling import checked
from .writing import KINDS, SHARD_BYTES, Credits, PartWriter

NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")  # a part's name, which names its folder
PART = {"name", "kinds", "shares", "alpha", "bytes", "tokens"}


def corpus():
    """The corpus job."""
    sys.exit(exchange.run(corpus_job))


def corpus_job(freight) -> dict:
    """Fill each part of the settings, in order, and write it: what the job answers."""
    settings = freight.settings
    checked(settings, {"parts", "shard_bytes"}, "a corpus")
    shard_bytes = settings.get("shard_bytes", SHARD_BYTES)
    if not isinstance(shard_bytes, int) or isinstance(shard_bytes, bool) or shard_bytes < 1:
        raise ValueError(f"shard_bytes is a whole number above 0: {shard_bytes!r}")
    parts = settings.get("parts") or []
    names = [one.get("name") for one in parts]
    if not parts or any(not isinstance(one, str) or not NAME.fullmatch(one) for one in names):
        raise ValueError(f"a corpus has parts, each named by 1 to 64 letters, digits, _ or -: {names!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"a corpus names a part twice: {', '.join(names)}")
    credits, made = Credits(), []
    for at, one in enumerate(parts):
        checked(one, PART, "a part")
        writer = PartWriter(freight, one["name"], credits, shard_bytes)
        part = Part(freight, one["name"], names[:at], KINDS, writer.take)
        said = shares.take(part, one.get("kinds"), one.get("shares"), one.get("bytes"), one.get("alpha", ALPHA))
        made.append(writer.finish(said))
        if at < len(parts) - 1:
            part.keep()
        freight.log(f"{one['name']}: {made[-1]['items']['texts']:,} texts, {made[-1]['plain_bytes']:,} bytes of plain "
                    f"text, {made[-1]['items_bytes']:,} of conversations and tasks")
    return {"parts": made, "tables": credits.write(freight)}

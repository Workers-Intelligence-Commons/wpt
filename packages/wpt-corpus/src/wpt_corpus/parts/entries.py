"""The selections of WPT's parts, each the entry of a part's selection code
the freight runs (docs/data-selection.md, "The parts of a corpus"): each
reads its settings from the freight's start and chooses by the rule of
wpt_corpus.parts.shares, every size in bytes, alpha the exponent of the
balancing by tag (ALPHA when the settings name none).

    held_out    plain texts no training reads: settings {shares, alpha, bytes}
    pretrain    plain texts: settings {shares, alpha, bytes (None: no limit)}
    finetune    conversations and tasks: settings {bytes (None: every one)}
    sample      the plain texts a vocabulary learns from: settings {shares, alpha, bytes}
    select      any choice the rule makes: settings {kinds, shares, alpha, bytes}

Each leaves out what an earlier part of the delivery took.
"""

from . import link, shares
from .balance import ALPHA

PLAIN, CONVERSATION, TASK = "plain", "conversation", "task"


def _plain(found):
    settings = found.settings
    return shares.take(found, [PLAIN], settings.get("shares"), settings.get("bytes"), settings.get("alpha", ALPHA))


def held_out():
    link.run(_plain)


def pretrain():
    link.run(_plain)


def finetune():
    link.run(lambda found: shares.take(found, [CONVERSATION, TASK], None, found.settings.get("bytes")))


def select():
    """Any choice the rule makes: settings {kinds (None: every kind), shares, alpha, bytes (None: no limit)}."""
    link.run(lambda found: shares.take(found, found.settings.get("kinds"), found.settings.get("shares"),
                                       found.settings.get("bytes"), found.settings.get("alpha", ALPHA)))


def sample():
    link.run(_plain)

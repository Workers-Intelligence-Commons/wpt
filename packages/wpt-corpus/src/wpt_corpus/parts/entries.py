"""The selections of WPT's parts, each the entry of a part's selection code
the freight runs (docs/data-selection.md, "The parts of a corpus"): each
reads its settings from the freight's start and chooses by the rule of
wpt_corpus.parts.shares.

    held_out    plain texts no training reads: settings {shares, bytes}
    pretrain    plain texts: settings {shares, bytes (None: no limit)}
    finetune    conversations and tasks: settings {bytes (None: every one)}
    sample      the plain texts a vocabulary learns from: settings {shares, bytes}
    select      any choice the rule makes: settings {kinds, shares, tokens or bytes}

Each leaves out what an earlier part of the delivery took.
"""

from . import link, shares

PLAIN, CONVERSATION, TASK = "plain", "conversation", "task"


def held_out():
    link.run(lambda found: shares.take(found, [PLAIN], found.settings.get("shares"), found.settings["bytes"],
                                       by_bytes=True))


def pretrain():
    link.run(lambda found: shares.take(found, [PLAIN], found.settings.get("shares"), found.settings.get("bytes"),
                                       by_bytes=True))


def finetune():
    link.run(lambda found: shares.take(found, [CONVERSATION, TASK], None, found.settings.get("bytes"), by_bytes=True))


def select():
    """Any choice the rule makes: settings {kinds (None: every kind), shares, tokens or bytes (None: no limit)}."""
    def chosen(found):
        settings = found.settings
        by_bytes = settings.get("bytes") is not None
        return shares.take(found, settings.get("kinds"), settings.get("shares"),
                           settings["bytes"] if by_bytes else settings.get("tokens"), by_bytes=by_bytes)
    link.run(chosen)


def sample():
    link.run(lambda found: shares.take(found, [PLAIN], found.settings.get("shares"), found.settings.get("bytes"),
                                       by_bytes=True))

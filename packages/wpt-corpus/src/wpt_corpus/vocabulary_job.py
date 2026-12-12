"""The vocabulary job (wpt_corpus.jobs): a vocabulary learned from a
sample of the plain texts (wpt_corpus.vocabulary). Its module imports only
what the job needs, so the code a request sends for it, and the delivery
key, covers that code alone (wpt_corpus.code).

    vocabulary       the program's entry
    vocabulary_job   what the job answers
"""

import sys

from . import exchange
from .sampling import SAMPLE, checked, sample, texts
from .vocabulary import FILE, learn


def vocabulary():
    """The vocabulary job."""
    sys.exit(exchange.run(vocabulary_job))


def vocabulary_job(freight) -> dict:
    """Learn a vocabulary from the sample and write vocabulary.json: what the job answers."""
    settings = freight.settings
    checked(settings, SAMPLE | {"vocab_size", "chunking"}, "a vocabulary")
    if settings.get("vocab_size") is None:
        raise ValueError("a vocabulary has a vocab_size")
    chosen, said = sample(freight, settings)
    data, result = learn(texts(freight, chosen), settings["vocab_size"], settings.get("chunking", "words"))
    freight.write(FILE, data)
    return {**result, "selection": said}

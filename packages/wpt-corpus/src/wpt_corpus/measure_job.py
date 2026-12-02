"""The measure job (wpt_corpus.jobs): the bytes per token of the
vocabulary of the input INPUT, on a sample of the plain texts
(wpt_corpus.measure). Its module imports only what the job needs, so the
code a request sends for it, and the delivery key, covers that code alone
(wpt_corpus.code).

    measure       the program's entry
    measure_job   what the job answers
"""

import hashlib
import sys

from wpt_tokenizer import Tokenizer

from . import exchange
from .measure import Sample
from .sampling import SAMPLE, checked, sample, texts
from .vocabulary import FILE

INPUT = "vocabulary"  # the measure's one input


def measure():
    """The measure job."""
    sys.exit(exchange.run(measure_job))


def measure_job(freight) -> dict:
    """Measure the bytes per token of the vocabulary of the input INPUT on the sample: what the job answers."""
    settings = freight.settings
    checked(settings, SAMPLE, "a measure")
    if INPUT not in freight.inputs:
        raise ValueError(f"a measure measures the vocabulary of its input {INPUT}, which the request names none of")
    data = freight.input(INPUT, FILE)
    tokenizer = Tokenizer.from_bytes(data)
    chosen, said = sample(freight, settings)
    found = Sample()
    for content in texts(freight, chosen):
        found.add(content)
    return {"sha256": hashlib.sha256(data).hexdigest(), **found.measure(tokenizer), "selection": said}

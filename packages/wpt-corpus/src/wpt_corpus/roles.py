"""The parts of a WPT corpus: what each part of a corpus is for, and the
request that makes it (docs/data-selection.md, "The parts of a corpus").
The freight runs the code each part sends and knows nothing of what a part
means (docs/api/freight.md); what each one means is set here and in the
part code of wpt_corpus.parts, never by an order. The order schemas of
wpt-orders, which cannot import this module, repeat the part names in
their order, that pretrain is always one and the default, and its check
refuses finetune_tokens without finetune and held_out with a total_tokens
under HELD_OUT_MIN_TOKENS; apps/wpt/tests/freight/test_parts.py holds
them to this module.

    held_out   plain texts no training reads, to measure a model on; always
               the first part, with the shares and alpha of the
               pretraining part, its size HELD_OUT_BYTES bytes
    pretrain   plain texts, what the steps that read text windows learn
               from; its size the data section's total_tokens, as bytes
    finetune   conversations and tasks, what the steps that read them learn
               from; its size the data section's finetune_tokens, as
               bytes (none: every conversation and task left)

A part is delivered as texts and sized in bytes (wpt-texts): an order's
sizes in tokens become bytes at the bytes per token measured for the
order's vocabulary (wpt_corpus.measure; docs/tokenizer.md, "Bytes per
token"), MARGIN more. The measure is the bytes of plain text a token
stands for, on a sample of the snapshot's plain texts with the section's
shares and alpha, which is what the pretraining part holds; the margin covers the
part's texts differing from the sample, and its cost is only the bytes a
step leaves unread. The fine-tuning part is sized at the same measure: the
JSON of a conversation holds more bytes per token than plain text, so that
part holds fewer tokens than its size asks, which training reports, as it
does for any part. The tokens a part holds are known once training makes
them (wpt_corpus.tokens), and a step reads what the part holds.

A data section names the parts its corpus has (`roles`, DEFAULT when it
names none); pretrain is always one of them. The parts fill in the order of
ROLES, and each part's code leaves out what an earlier part took, so the
held-out part comes first: it reads nothing of the parts after it, and two
corpora of one snapshot, one set of shares and one alpha hold exactly the
same held-out texts, whatever their sizes. A training step
reads the part it names (wpt_training.plugins.Step.part), never a part
found by the kind of its texts.

HELD_OUT_BYTES is 64 MiB: a measure of bits per byte on 2 MiB is known to
about 1.7 percent, too coarse beside the gaps between the variants it
compares, and its error shrinks as the square root of the text measured,
so 32 times the text brings it to about 0.3 percent. 64 MiB is some 16
million tokens at about four bytes a token, and about a seventieth of the
text of the orders of a billion tokens.

A data section whose parts hold held_out asks for a total_tokens of at
least HELD_OUT_MIN_TOKENS, which is HELD_OUT_BYTES: the pretraining part
is then sized at the bytes per token times the bytes of the held-out part,
some four times as much, so the held-out part is at most about a fifth of
the plain text when the snapshot holds enough. A smaller one is refused: its order names its parts
without held_out, as the small test orders do, and its models are measured
on nothing held out.

A corpus without parts (one of the corpora under the dock's corpora/) is
all of it its pretraining part, read as it always was, and has no held-out
part.

    names(data)                   the parts a data section's corpus has, in the order they fill
    alpha_of(data)                the exponent of the balancing by tag its plain parts take
    corpus_parts(data, bytes_per_token)   those parts as a request to the freight names them, wpt-texts writing each
    part_bytes(tokens, bytes_per_token)   an order's size in tokens as the bytes a part is sized by
    vocabulary_parts(data)        the one part of the request of a vocabulary the data section learns
    VOCABULARY                    the name of that part
    measure_parts(data, vocabulary)   the one part of the request that measures a vocabulary holding no measure
    MEASURE                       the name of that part
    TRAINING                      the parts training reads
"""

import math

from . import parts as code
from .parts.balance import ALPHA

HELD_OUT, PRETRAIN, FINETUNE = "held_out", "pretrain", "finetune"
ROLES = (HELD_OUT, PRETRAIN, FINETUNE)  # every part, in the order they fill
DEFAULT = (HELD_OUT, PRETRAIN)  # the parts of a data section that names none
TRAINING = (PRETRAIN, FINETUNE)  # the parts training reads; never HELD_OUT
VOCABULARY = "vocabulary"  # the part of a vocabulary's delivery
HELD_OUT_BYTES = 64 * 1024 * 1024  # the size of the held-out part, in bytes, the same for every corpus
HELD_OUT_MIN_TOKENS = HELD_OUT_BYTES  # the least total_tokens of a data section whose parts hold held_out
MARGIN = 0.02  # the share more bytes than the measure gives a size in tokens
MEASURE = "measure"  # the part of a measure's delivery
MEASURE_BYTES = 64 * 1024 * 1024  # the plain text a vocabulary that holds no measure is measured on


class Refused(ValueError):
    """A data section whose parts no corpus can have."""


def names(data: dict) -> list[str]:
    """The roles the corpus of a data section has, in the order its parts
    fill: its `roles`, else DEFAULT. Refused for a role that is none of
    ROLES, a role named twice, roles without pretrain, finetune_tokens
    without finetune, and held_out with a total_tokens under
    HELD_OUT_MIN_TOKENS."""
    given = data.get("roles")
    given = list(DEFAULT) if given is None else given
    if not isinstance(given, list) or not all(isinstance(one, str) for one in given):
        raise Refused(f"a data section's roles are a list of names among {', '.join(ROLES)}: {given!r}")
    unknown = [one for one in given if one not in ROLES]
    if unknown:
        raise Refused(f"no role {', '.join(unknown)}: the roles are {', '.join(ROLES)}")
    if len(set(given)) != len(given):
        raise Refused(f"a data section names a role twice: {', '.join(given)}")
    if PRETRAIN not in given:
        raise Refused(f"a data section's roles hold {PRETRAIN}, the part its total_tokens sizes: {given!r}")
    if data.get("finetune_tokens") is not None and FINETUNE not in given:
        raise Refused(f"finetune_tokens sizes the {FINETUNE} part, which the data section's roles do not hold")
    total = data.get("total_tokens")
    if HELD_OUT in given and total is not None and total < HELD_OUT_MIN_TOKENS:
        raise Refused(f"a corpus of {total:,} tokens of pretraining is too small for a held-out part of "
                      f"{HELD_OUT_BYTES:,} bytes, which needs a total_tokens of at least {HELD_OUT_MIN_TOKENS:,}: "
                      f"name the roles without {HELD_OUT}, such as [\"{PRETRAIN}\"], or ask for more tokens")
    return [one for one in ROLES if one in given]


def alpha_of(data: dict) -> float:
    """The exponent of the balancing by tag a data section asks for (wpt_corpus.parts.balance): its alpha, else
    ALPHA."""
    alpha = data.get("alpha")
    return ALPHA if alpha is None else float(alpha)


def part_bytes(tokens: int | None, bytes_per_token: float) -> int | None:
    """An order's size in tokens as the bytes a part is sized by, at bytes_per_token and MARGIN more (None: no
    size)."""
    return None if tokens is None else math.ceil(tokens * bytes_per_token * (1 + MARGIN))


def corpus_parts(data: dict, bytes_per_token: float) -> list[dict]:
    """The parts of a data section's corpus, in order, as a request to the freight names them: each part's
    selection the code of wpt_corpus.parts.entries of its name, held_out on HELD_OUT_BYTES bytes of plain text
    with the section's shares and alpha (alpha_of), pretrain on the bytes of total_tokens of plain text with them,
    finetune on the bytes of finetune_tokens of conversations and tasks (None: all of them), each size in tokens
    kept beside its bytes (part_bytes, at bytes_per_token, the measure of the order's vocabulary); each written by
    wpt-texts, with no input. Refused as names is."""
    shares, alpha = data.get("shares") or [], alpha_of(data)
    settings = {HELD_OUT: {"shares": shares, "alpha": alpha, "bytes": HELD_OUT_BYTES},
                PRETRAIN: {"shares": shares, "alpha": alpha,
                           "bytes": part_bytes(data.get("total_tokens"), bytes_per_token),
                           "tokens": data.get("total_tokens")},
                FINETUNE: {"bytes": part_bytes(data.get("finetune_tokens"), bytes_per_token),
                           "tokens": data.get("finetune_tokens")}}
    preparation = code.preparation("wpt-texts")
    return [{"name": role, "selection": {"code": code.selection(role), "settings": settings[role]},
             "preparation": {"code": preparation, "settings": {}, "inputs": {}}}
            for role in names(data)]


def vocabulary_parts(data: dict) -> list[dict]:
    """The one part, VOCABULARY, of the request of the vocabulary a data section learns: wpt-vocabulary on
    sample_bytes bytes of the plain texts of its snapshot, with its shares and alpha."""
    return [{"name": VOCABULARY,
             "selection": {"code": code.selection("sample"),
                           "settings": {"shares": data.get("shares") or [], "alpha": alpha_of(data),
                                        "bytes": data["vocabulary"]["sample_bytes"]}},
             "preparation": {"code": code.preparation("wpt-vocabulary"),
                             "settings": {"vocab_size": data["vocabulary"]["size"]}, "inputs": {}}}]


def measure_parts(data: dict, vocabulary: dict) -> list[dict]:
    """The one part, MEASURE, of the request that measures the bytes per token of a vocabulary that holds no
    measure: wpt-measure on MEASURE_BYTES bytes of the plain texts of the section's snapshot, with its shares and
    alpha;
    vocabulary, the input that names the vocabulary's delivery ({delivery, part})."""
    return [{"name": MEASURE,
             "selection": {"code": code.selection("sample"),
                           "settings": {"shares": data.get("shares") or [], "alpha": alpha_of(data),
                                        "bytes": MEASURE_BYTES}},
             "preparation": {"code": code.preparation("wpt-measure"), "settings": {},
                             "inputs": {"vocabulary": vocabulary}}}]

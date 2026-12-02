"""The held-out text a model is measured on: the held-out part of its own
corpus, or of its start's, the nearest along its chain of starts that has
one; with --held-out-from KEY, the held-out part of the corpus delivery
KEY instead (docs/evaluation.md, "The held-out text").

    held_out_part(context)   (the corpus delivery's key, its held-out part, the tokenizer its tokens
                             are made with, the start model whose corpus it is or None); NotMeasured
                             when no corpus of the chain has one, EvalError for a delivery not to be read
    learned_plain(provenance)   whether the steps of that model learned plain text

A corpus delivery holds texts, turned into tokens with the model's own
vocabulary (wpt_corpus.tokens).

A start's held-out part stays out of reach only while no model after that
start learned plain text: one whose steps did (provenance.json's
`learned`, else a step that reads text windows), the model or any model
between it and that start, read plain texts of another corpus, which may
be held-out texts of the start's. Such a model is not measured on it. A
corpus named by --held-out-from is read as named: nothing checks what the
model learned of it. A corpus delivery made before the freight's current
contract is read as it is, read only (wpt.old_deliveries), so a model
trained from one is still measured on it. A held-out part whose delivery
an erasure reached is refused: the freight deleted its files, or, for one
made before the contract, marked it stale, and its texts are not to be
read again.
"""

import hashlib

from freight import api as freight
from wpt_corpus import roles
from wpt_corpus import tokens as tokenized
from wpt_model.provenance import corpus_label, deliveries, lineage
from wpt_tokenizer import Tokenizer
from wpt import old_deliveries, resources

from . import EvalError, NotMeasured


def held_out_part(context) -> tuple[str, dict, Tokenizer, dict | None]:
    """(the key of the corpus delivery measured on, its held-out part as resources.held_out gives it, the
    tokenizer its tokens are made with, the start model whose corpus it is, {"model", "sha256"}, None for the
    model's own and for one --held-out-from names). NotMeasured when no corpus along the chain of starts has
    one; EvalError for a delivery the dock does not hold, one named that has no held-out part, or one an erasure
    reached."""
    if context.held_out_from is not None:
        key = context.held_out_from
        note = freight.delivery(key, dock=context.dock)
        if note is None:
            raise EvalError(f"the dock holds no corpus delivery {key}, the one --held-out-from names")
        if not _has_held_out(note):
            raise EvalError(f"the corpus delivery {key}, the one --held-out-from names, has no held-out part")
        return (*_part(context, note, f"the corpus delivery {key}, the one --held-out-from names,"), None)
    passed = []  # why each model of the chain gave no held-out part, for the reason
    readers = []  # the models passed over that learned plain text
    for start, provenance in lineage(context.provenance):
        whose = "the model" if start is None else f"its start model {start['model']}"
        corpus = deliveries(provenance).get("corpus")
        if corpus is None:
            passed.append(f"{whose} learned from {corpus_label(provenance)}, a corpus the freight did not deliver, "
                          "which has no held-out part")
            readers += [whose] if learned_plain(provenance) else []
            continue
        note = freight.delivery(corpus["key"], dock=context.dock)
        if note is None:
            raise EvalError(f"{context.folder}: the dock holds no corpus delivery {corpus['key']}, the one {whose} "
                            "learned from")
        if not _has_held_out(note):
            passed.append(f"{whose}'s corpus delivery {corpus['key']} has no held-out part (made for an order whose "
                          "roles leave it out)")
            readers += [whose] if learned_plain(provenance) else []
            continue
        if readers:
            raise NotMeasured(f"{' and '.join(readers)} learned plain text of a corpus other than the one of "
                              f"{whose}, whose held-out part, corpus delivery {corpus['key']}, it would be measured "
                              "on: those texts may be among what it read, so nothing held out is known to be unread")
        whose_start = None if start is None else {"model": start["model"], "sha256": start["sha256"]}
        return (*_part(context, note, f"{context.folder}: the corpus delivery {corpus['key']}, the one {whose} "
                                      "learned from,"), whose_start)
    raise NotMeasured("; ".join(passed) + ": nothing held out to measure it on")


def learned_plain(provenance) -> bool:
    """Whether the steps of the model of that provenance learned plain text: its `learned` holds plain tokens, or,
    in a folder that records no `learned`, one of its steps reads text windows."""
    if "learned" in provenance:
        return bool((provenance["learned"] or {}).get("plain"))
    return any(step.get("reads") == "windows" for step in provenance.get("steps") or [])


def _has_held_out(note) -> bool:
    """Whether a corpus delivery has a held-out part, one made before the contract included."""
    return old_deliveries.has_held_out(note) if old_deliveries.old_corpus(note) else resources.has_held_out(note)


def _part(context, note, which) -> tuple[str, dict, Tokenizer]:
    """(the delivery's key, its held-out part, the tokenizer its tokens are made with); EvalError when an erasure
    reached it. which names the delivery in the error."""
    if old_deliveries.old_corpus(note):
        if (why := old_deliveries.refused(note)) is not None:
            raise EvalError(f"{which} made before the freight's current contract, {why}")
        try:
            return (note["key"], *old_deliveries.held_out(context.dock, note, context.tokenizer))
        except LookupError as error:
            raise EvalError(f"{which} made before the freight's current contract: {error}") from None
    if resources.reached(note):
        resources.forget_reached(context.dock, [note])
        raise EvalError(f"{which} was reached by the erasures {', '.join(resources.reached(note))}, which deleted "
                        "its files")
    vocabulary = hashlib.sha256(context.tokenizer.to_bytes()).hexdigest()
    made = tokenized.tokenized(context.dock, note, context.tokenizer, vocabulary, [roles.HELD_OUT])
    return note["key"], resources.held_out(note, made[roles.HELD_OUT]), context.tokenizer

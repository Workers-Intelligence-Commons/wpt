"""The held-out text a model is measured on: by default the held-out part
of one corpus delivery, HELD_OUT, named here and the same for every model,
whatever corpus it learned from (docs/evaluation.md, "The held-out text");
with --own-held-out, the held-out part of the model's own corpus, or of
its start's, the nearest along its chain of starts that has one.

    held_out_part(context)   (the corpus delivery's key, its held-out part, the tokenizer its tokens
                             are made with, the start model whose corpus it is or None); NotMeasured
                             when no corpus of the chain has one, EvalError for a delivery not to be read
    learned_plain(provenance)   whether the steps of that model learned plain text

HELD_OUT is the corpus of the loop45 runs, made from change 32195 of the
public depot. A corpus delivered as tokens (the preparation wpt-tokens)
holds its held-out part as tokens of the vocabulary delivery its note
names; a corpus delivered as texts is turned into tokens with the model's
own vocabulary (wpt_corpus.tokens).

A start's held-out part stays out of reach only while no model after that
start learned plain text: one whose steps did (provenance.json's
`learned`, else a step that reads text windows), the model or any model
between it and that start, read plain texts of another corpus, which may
be held-out texts of the start's. Such a model is not measured on it. A
held-out part whose delivery an erasure reached (stale) or that was
deleted is refused: its texts are not to be read again.
"""

import hashlib

from dock import api as dock_api
from freight import api as freight
from wpt_corpus import roles
from wpt_corpus import vocabulary as learning
from wpt_corpus import tokens as tokenized
from wpt_model.provenance import corpus_label, deliveries, lineage
from wpt_tokenizer import Tokenizer
from wpt import resources

from . import EvalError, NotMeasured

# the corpus delivery whose held-out part every model is measured on, unless --own-held-out
HELD_OUT = "c20e08aa407ba9a8d8840fbbe89fea84de57b995475d0a569fc5be2f4641d034"


def held_out_part(context) -> tuple[str, dict, Tokenizer, dict | None]:
    """(the key of the corpus delivery measured on, its held-out part as resources.held_out gives it, the
    tokenizer its tokens are made with, the start model whose corpus it is, {"model", "sha256"}, None for
    HELD_OUT and the model's own). NotMeasured when the model's own is asked and no corpus along the chain of
    starts has one; EvalError for a delivery the dock does not hold, or stale or deleted."""
    if not context.own_held_out:
        note = freight.delivery(HELD_OUT, dock=context.dock)
        if note is None:
            raise EvalError(f"the dock holds no corpus delivery {HELD_OUT}, whose held-out part wpt eval measures "
                            "every model on")
        if not resources.has_held_out(note) and not _tokens_held_out(note):
            raise EvalError(f"the corpus delivery {HELD_OUT}, which wpt eval measures every model on, has no "
                            "held-out part")
        return (*_part(context, note, f"the corpus delivery {HELD_OUT}, whose held-out part wpt eval measures "
                                       "every model on,"), None)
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
        if not resources.has_held_out(note) and not _tokens_held_out(note):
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


def _part(context, note, which) -> tuple[str, dict, Tokenizer]:
    """(the delivery's key, its held-out part, the tokenizer its tokens are made with); EvalError when it is
    stale or deleted. which names the delivery in the error."""
    for mark in ("stale", "deleted"):
        if mark in note:
            raise EvalError(f"{which} is {mark}: {note[mark]}")
    if _tokens_held_out(note):
        return note["key"], _delivered_tokens(note), _vocabulary_of(context, note)
    vocabulary = hashlib.sha256(context.tokenizer.to_bytes()).hexdigest()
    made = tokenized.tokenized(context.dock, note, context.tokenizer, vocabulary, [roles.HELD_OUT])
    return note["key"], resources.held_out(note, made[roles.HELD_OUT]), context.tokenizer


def _tokens_held_out(note) -> dict | None:
    """The held-out portion of a corpus delivered as tokens (wpt-tokens), from its note's result; None otherwise."""
    if (note.get("preparation") or {}).get("name") != "wpt-tokens":
        return None
    return ((note.get("result") or {}).get("portions") or {}).get(roles.HELD_OUT)


def _vocabulary_of(context, note) -> Tokenizer:
    """The tokenizer of the vocabulary delivery a corpus delivered as tokens was made with: the model's when its
    vocabulary is the same file."""
    key = ((note.get("preparation") or {}).get("inputs") or {}).get("vocabulary")
    vocabulary = freight.delivery(key, dock=context.dock) if key else None
    if vocabulary is None:
        raise EvalError(f"the dock holds no vocabulary delivery {key}, the one the corpus delivery {note['key']} "
                        "was made with")
    (file,) = [one for one in vocabulary.get("files") or [] if one.get("path") == learning.FILE]
    if file["sha256"] == hashlib.sha256(context.tokenizer.to_bytes()).hexdigest():
        return context.tokenizer
    return Tokenizer.from_bytes(dock_api.fetch(context.dock, file["key"], file["sha256"]))  # checked by the dock


def _delivered_tokens(note) -> dict:
    """The held-out part of a corpus delivered as tokens, in the shape resources.held_out gives: its token files
    of plain text named by their dock key and sha256, as the note's files list them."""
    portion = _tokens_held_out(note)
    files = {one["path"]: one for one in note.get("files") or [] if "path" in one}
    shards = [{"key": files[one["path"]]["key"], "sha256": files[one["path"]]["sha256"],
               "token_sha256": one["token_sha256"], "tokens": one["tokens"]}
              for one in portion["shards"].get("plain") or []]
    (counted,) = [one for one in note.get("portions") or [] if one["name"] == roles.HELD_OUT]
    return {"shards": shards, "total_tokens": portion["total_tokens"], "texts": counted["items"]["texts"],
            "bytes": counted["bytes"]}

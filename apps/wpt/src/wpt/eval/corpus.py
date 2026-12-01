"""The held-out part a model is measured on: of its own corpus, or of its
start's, the nearest along its chain of starts that has one
(docs/evaluation.md, "The held-out text").

    held_out_part(context)   (the corpus delivery's key, its held-out part, the start model whose
                             corpus it is or None); NotMeasured when no corpus of the chain has one,
                             EvalError for a delivery not to be read
    learned_plain(provenance)   whether the steps of that model learned plain text

A corpus delivered as tokens (the preparation wpt-tokens, whose note
names portions, not parts) holds its held-out part's token files already,
made with the vocabulary delivery its note names, which must be the
model's.

A start's held-out part stays out of reach only while no model after that
start learned plain text: one whose steps did (provenance.json's
`learned`, else a step that reads text windows), the model or any model
between it and that start, read plain texts of another corpus, which may
be held-out texts of the start's. Such a model is not measured. A corpus
delivery of the chain the dock no longer holds, and a held-out part whose
delivery an erasure reached (stale) or that was deleted, are refused.
"""

import hashlib

from freight import api as freight
from wpt_corpus import roles
from wpt_corpus import tokens as tokenized
from wpt_model.provenance import corpus_label, deliveries, lineage
from wpt import resources

from . import EvalError, NotMeasured


def held_out_part(context) -> tuple[str, dict, dict | None]:
    """(the key of the corpus delivery measured on, its held-out part, the
    start model whose corpus it is, {"model", "sha256"}, None for the
    model's own); NotMeasured when no corpus along the chain of starts has
    one, EvalError for a delivery not to be read."""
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
                              f"{whose}, whose held-out part, corpus delivery {corpus['key']}, it would be measured on: "
                              "those texts may be among what it read, so nothing held out is known to be unread")
        for mark in ("stale", "deleted"):
            if mark in note:
                raise EvalError(f"{context.folder}: the corpus delivery {corpus['key']}, the one {whose} learned "
                                f"from, is {mark}: {note[mark]}")
        whose_start = None if start is None else {"model": start["model"], "sha256": start["sha256"]}
        if _tokens_held_out(note):
            return corpus["key"], _delivered_tokens(context, note, provenance, whose), whose_start
        vocabulary = hashlib.sha256(context.tokenizer.to_bytes()).hexdigest()
        made = tokenized.tokenized(context.dock, note, context.tokenizer, vocabulary, [roles.HELD_OUT])
        return corpus["key"], resources.held_out(note, made[roles.HELD_OUT]), whose_start
    raise NotMeasured("; ".join(passed) + ": nothing held out to measure it on")


def learned_plain(provenance) -> bool:
    """Whether the steps of the model of that provenance learned plain text: its `learned` holds plain tokens, or,
    in a folder that records no `learned`, one of its steps reads text windows."""
    if "learned" in provenance:
        return bool((provenance["learned"] or {}).get("plain"))
    return any(step.get("reads") == "windows" for step in provenance.get("steps") or [])


def _tokens_held_out(note) -> dict | None:
    """The held-out portion of a corpus delivered as tokens (wpt-tokens), from its note's result; None otherwise."""
    if (note.get("preparation") or {}).get("name") != "wpt-tokens":
        return None
    return ((note.get("result") or {}).get("portions") or {}).get(roles.HELD_OUT)


def _delivered_tokens(context, note, provenance, whose) -> dict:
    """The held-out part of a corpus delivered as tokens, in the shape resources.held_out gives: its token files
    of plain text named by their dock key and sha256, as the note's files list them. EvalError when the note's
    vocabulary is not the model's."""
    made_with = ((note.get("preparation") or {}).get("inputs") or {}).get("vocabulary")
    own = (deliveries(provenance).get("vocabulary") or {}).get("key")
    if made_with != own:
        raise EvalError(f"{context.folder}: the corpus delivery {note['key']}, the one {whose} learned from, holds "
                        f"tokens of the vocabulary delivery {made_with}, not of the model's ({own})")
    portion = _tokens_held_out(note)
    files = {one["path"]: one for one in note.get("files") or [] if "path" in one}
    shards = [{"key": files[one["path"]]["key"], "sha256": files[one["path"]]["sha256"],
               "token_sha256": one["token_sha256"], "tokens": one["tokens"]}
              for one in portion["shards"].get("plain") or []]
    (counted,) = [one for one in note.get("portions") or [] if one["name"] == roles.HELD_OUT]
    return {"shards": shards, "total_tokens": portion["total_tokens"], "texts": counted["items"]["texts"],
            "bytes": counted["bytes"]}

"""The held-out text every model is measured on: the held-out part of one
corpus delivery, HELD_OUT, named here and the same for every model,
whatever corpus it learned from (docs/evaluation.md, "The held-out
text"). Nothing of the model folder chooses it.

    held_out_part(context)   (HELD_OUT, its held-out part, the tokenizer its tokens are made with);
                             EvalError when the dock holds no such delivery or it is not to be read

HELD_OUT is the corpus of the loop45 runs, made from change 32195 of the
public depot: a corpus delivered as tokens (the preparation wpt-tokens),
whose held-out part holds its texts as tokens of the vocabulary delivery
its note names. A corpus delivered as texts is turned into tokens with the
model's own vocabulary (wpt_corpus.tokens).

A held-out part whose delivery an erasure reached (stale) or that was
deleted is refused: its texts are not to be read again.
"""

import hashlib

from dock import api as dock_api
from freight import api as freight
from wpt_corpus import roles
from wpt_corpus import vocabulary as learning
from wpt_corpus import tokens as tokenized
from wpt_tokenizer import Tokenizer
from wpt import resources

from . import EvalError

# the corpus delivery whose held-out part every model is measured on
HELD_OUT = "c20e08aa407ba9a8d8840fbbe89fea84de57b995475d0a569fc5be2f4641d034"


def held_out_part(context) -> tuple[str, dict, Tokenizer]:
    """(HELD_OUT, its held-out part as resources.held_out gives it, the tokenizer its tokens are made with: the
    model's for a corpus delivered as texts). EvalError when the dock holds no such delivery, or it has no
    held-out part, or it is stale or deleted."""
    note = freight.delivery(HELD_OUT, dock=context.dock)
    if note is None:
        raise EvalError(f"the dock holds no corpus delivery {HELD_OUT}, whose held-out part wpt eval measures "
                        "every model on")
    for mark in ("stale", "deleted"):
        if mark in note:
            raise EvalError(f"the corpus delivery {HELD_OUT}, whose held-out part wpt eval measures every model on, "
                            f"is {mark}: {note[mark]}")
    if _tokens_held_out(note):
        return HELD_OUT, _delivered_tokens(note), _vocabulary_of(context, note)
    if not resources.has_held_out(note):
        raise EvalError(f"the corpus delivery {HELD_OUT}, which wpt eval measures every model on, has no "
                        "held-out part")
    vocabulary = hashlib.sha256(context.tokenizer.to_bytes()).hexdigest()
    made = tokenized.tokenized(context.dock, note, context.tokenizer, vocabulary, [roles.HELD_OUT])
    return HELD_OUT, resources.held_out(note, made[roles.HELD_OUT]), context.tokenizer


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
        raise EvalError(f"the dock holds no vocabulary delivery {key}, the one the corpus delivery {HELD_OUT} was "
                        "made with")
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

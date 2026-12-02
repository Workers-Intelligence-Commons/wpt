"""WPT's read-only reading of the corpus deliveries the freight made before
its current contract (wpt.resources.before_contract). They have no read
log: the freight refuses them as inputs and leaves them out of its erasure
check (docs/api/freight.md, "A delivery on the dock"), so nothing new is
built on them through the freight. WPT still reads what they hold, so the
models trained from them are found and measured: wpt eval reads the
held-out part of such a corpus, and wpt train reads such a corpus named by
--corpus. Nothing here writes to a delivery.

Two shapes of corpus were made then:

- delivered as texts: its parts in the note's `parts`, each with its
  selection, its preparation, its items, its bytes and its preparation's
  result (its text files by kind, its tasks, its fingerprints); its files
  named by part and path; one items table for every part in `tables`,
  each row naming its part. current gives it in the shape of a note of the
  corpus job, which wpt_corpus.tokens and wpt.resources read;
- delivered as tokens (the preparation wpt-tokens): its parts in
  `portions`, their token files in `result.portions`, made with the
  vocabulary delivery its preparation names as its input. Only wpt eval
  reads it, its held-out part as it is.

A note the freight of then marked `stale` or `deleted` (an erasure reached
a text it held) is not read: wpt.resources.reached names those erasures.

    old_corpus(note)                     whether a note was made before the contract, in one of those shapes
    as_tokens(note)                      whether it is a corpus delivered as tokens
    part_names(note)                     the names of its parts, in order
    has_held_out(note)                   whether it has a held-out part
    refused(note)                        why it is not read (the erasures that reached it), None when it is
    current(note)                        a corpus delivered as texts in the shape of the corpus job's note
    held_out(dock, note, tokenizer)      (its held-out part as wpt.resources.held_out gives it, the tokenizer of its
                                         tokens)
    corpus_record(dock, note, vocabulary, log)   a corpus delivered as texts, as training reads it
"""

import hashlib

from dock import api as dock_api
from freight import api as freight
from wpt_corpus import jobs, roles
from wpt_corpus import tokens as tokenized
from wpt_corpus import vocabulary as learning
from wpt_tokenizer import Tokenizer

from . import resources

TOKENS = "wpt-tokens"  # the preparation of a corpus delivered as tokens
ITEMS = "items"  # the folder current names an old corpus's items tables in


def as_tokens(note: dict) -> bool:
    """Whether the note is a corpus delivered as tokens."""
    return (note.get("preparation") or {}).get("name") == TOKENS


def old_corpus(note: dict) -> bool:
    """Whether a note was made before the freight's current contract, in one of the two shapes of a corpus (a
    vocabulary of then may share the first: it has no held-out part, and no pretraining part)."""
    return resources.before_contract(note) and (isinstance(note.get("parts"), list) or as_tokens(note))


def part_names(note: dict) -> list[str]:
    """The names of the parts of an old corpus, in order."""
    return [one.get("name") for one in (note.get("portions") if as_tokens(note) else note.get("parts")) or []]


def has_held_out(note: dict) -> bool:
    return roles.HELD_OUT in part_names(note)


def refused(note: dict) -> str | None:
    """Why an old corpus is not read, None when it is: the erasures that reached it, as the freight of then
    marked it."""
    reached = resources.reached(note)
    return f"was reached by the erasures {', '.join(reached)}, as its note marks it" if reached else None


def current(note: dict) -> dict:
    """A corpus delivered as texts, in the shape of a note of the corpus job (wpt_corpus.writing.PartWriter.finish,
    wpt_corpus.jobs): each file's path under its part's folder; its items tables named as files under items/, all
    given to the first part training reads (wpt_corpus.corpora.rows keeps each row by its part); its licenses and
    notices tables as files; its parts' sizes in the request's settings, and the corpus job's entry as its code's,
    so wpt.resources reads it as a corpus. A view in memory: nothing on the dock changes."""
    parts = note["parts"]
    files = [{**one, "path": f"{one['part']}/{one['path']}"} if one.get("part") else one for one in note["files"]]
    tables = note.get("tables") or {}
    items = [{**one, "path": f"{ITEMS}/{one['key'].rpartition('/')[2]}"} for one in tables.get("items") or []]
    named = {name: {**tables[name], "path": f"{name}.parquet"} for name in ("licenses", "notices") if name in tables}
    first = next((name for name in roles.TRAINING if name in [one["name"] for one in parts]), None)

    def made(part: dict) -> dict:
        name, result = part["name"], part.get("result") or {}
        tasks = result.get("tasks")
        return {"name": name, "selection": (part.get("selection") or {}).get("result"),
                "items": part["items"], "bytes": part["bytes"], "weight": part.get("weight"),
                "plain_bytes": result.get("plain_bytes"), "items_bytes": result.get("items_bytes"),
                "files": {kind: [{**one, "path": f"{name}/{one['path']}"} for one in found]
                          for kind, found in (result.get("files") or {}).items()},
                "tasks": {**tasks, "path": f"{name}/{tasks['path']}"} if tasks else None,
                "items_files": [one["path"] for one in items] if name == first else [],
                "fingerprints": result.get("fingerprints") or {}}

    settings = [{"name": one["name"], **((one.get("selection") or {}).get("settings") or {})} for one in parts]
    return {**note, "files": files + items + list(named.values()),
            "request": {"depot": (note.get("request") or {}).get("depot"), "code": {"entry": jobs.CORPUS},
                        "settings": {"parts": settings}},
            "result": {"parts": [made(one) for one in parts],
                       "tables": {name: one["path"] for name, one in named.items()}}}


def held_out(dock: str, note: dict, tokenizer: Tokenizer) -> tuple[dict, Tokenizer]:
    """The held-out part of an old corpus, as wpt.resources.held_out gives it, and the tokenizer its tokens are
    made with: for a corpus delivered as texts, its texts made into tokens of tokenizer (wpt_corpus.tokens); for
    one delivered as tokens, its token files as they are, made with the vocabulary its preparation names
    (tokenizer when it is the same file)."""
    if not as_tokens(note):
        now = current(note)
        made = tokenized.tokenized(dock, now, tokenizer, _sha256(tokenizer), [roles.HELD_OUT])
        return resources.held_out(now, made[roles.HELD_OUT]), tokenizer
    portion = (note.get("result") or {}).get("portions", {}).get(roles.HELD_OUT)
    files = {one["path"]: one for one in note.get("files") or [] if "path" in one}
    shards = [{"key": files[one["path"]]["key"], "sha256": files[one["path"]]["sha256"],
               "token_sha256": one["token_sha256"], "tokens": one["tokens"]}
              for one in portion["shards"].get("plain") or []]
    (counted,) = [one for one in note["portions"] if one["name"] == roles.HELD_OUT]
    return ({"shards": shards, "total_tokens": portion["total_tokens"], "texts": counted["items"]["texts"],
             "bytes": counted["bytes"]}, _vocabulary_of(dock, note, tokenizer))


def _sha256(tokenizer: Tokenizer) -> str:
    return hashlib.sha256(tokenizer.to_bytes()).hexdigest()


def _vocabulary_of(dock: str, note: dict, tokenizer: Tokenizer) -> Tokenizer:
    """The tokenizer of the vocabulary delivery a corpus delivered as tokens was made with: tokenizer when it is
    the same file. LookupError when the dock holds no such delivery."""
    key = ((note.get("preparation") or {}).get("inputs") or {}).get("vocabulary")
    vocabulary = freight.delivery(key, dock=dock) if key else None
    if vocabulary is None:
        raise LookupError(f"the dock holds no vocabulary delivery {key}, the one the corpus delivery {note['key']} "
                          "was made with")
    (file,) = [one for one in vocabulary.get("files") or [] if one.get("path") == learning.FILE]
    if file["sha256"] == _sha256(tokenizer):
        return tokenizer
    return Tokenizer.from_bytes(dock_api.fetch(dock, file["key"], file["sha256"]))  # checked by the dock


def corpus_record(dock: str, note: dict, vocabulary: dict, log=lambda _: None) -> dict:
    """A corpus delivered as texts, as training reads a corpus (wpt.resources.corpus_record), its texts made into
    tokens of the vocabulary delivery's file; its provenance names the code of each of its parts as its note
    does."""
    now = current(note)
    record = resources.corpus_record(now, vocabulary, resources.corpus_tokens(dock, now, vocabulary, log=log))
    record["deliveries"]["corpus"] = {
        "key": note["key"], "id": note["id"],
        "parts": [{"name": one["name"], "selection": {"code": (one.get("selection") or {}).get("code")},
                   "preparation": {key: (one.get("preparation") or {}).get(key)
                                   for key in ("code", "version", "settings")}}
                  for one in note["parts"]]}
    return record

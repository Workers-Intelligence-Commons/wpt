"""wpt build-resources: what an order's data section asks of the freight,
sent to it, and found again on the dock.

    wpt build-resources ORDER    send the order's requests to the freight in order and print their delivery notes

ORDER is FAMILY:SIZE, a size of a family file of data/orders/: the corpus
it shares with the family's sizes of the same data part, of the most tokens
any of them reads, as bytes at the bytes per token of its vocabulary
(wpt_corpus.roles.part_bytes). Its data section names a snapshot of a depot.

The data section makes two requests, three for a vocabulary that holds no
measure of its bytes per token (docs/api/freight.md, "A request"), each the
code of one job of wpt_corpus.jobs with its settings:

- the vocabulary, when its `vocabulary` is `{"size", "sample_bytes"}`: the
  vocabulary job, which takes `sample_bytes` bytes of the plain texts of
  the section's snapshot with its shares and learns `size` entries from
  them (wpt_corpus.roles.vocabulary_settings). A `vocabulary` named
  `{"sha256", "size"}` makes no request: the dock must hold a delivery of
  that vocabulary already (vocabulary_key).
- the measure, for a vocabulary whose delivery holds no `bytes_per_token`:
  the measure job, whose input `vocabulary` is the vocabulary's delivery,
  and which measures its bytes per token on wpt_corpus.roles.MEASURE_BYTES
  bytes of the plain texts of the snapshot with the section's shares
  (wpt_corpus.roles.measure_settings). A vocabulary the freight learns
  measures itself on its sample.
- the corpus: the corpus job, its parts those of the section
  (wpt_corpus.roles.corpus_parts), in order: the held-out part first, on a
  size in bytes fixed in WPT's code, then the pretraining part at the
  bytes of `total_tokens`, then the fine-tuning one at the bytes of
  `finetune_tokens`, each size in tokens turned into bytes at the
  vocabulary's bytes per token (bytes_per_token), each part written as
  texts. The corpus's texts depend on the vocabulary through its sizes
  alone: training turns them into tokens with the order's vocabulary
  (corpus_tokens, wpt_corpus.tokens).

Each delivery key is worked out from the order, the code of this checkout
and the vocabulary's delivery on the dock (freight.api.key), with no depot
and no freight at hand, which is how `wpt train` finds its corpus: a
vocabulary named by its sha256 is a delivery of that vocabulary the dock
holds, found by its note, and the corpus's key covers the bytes per token
that delivery, or its measure's, gives.
The command sends the requests one after the other, waits for each job
(running the freight's queue here while no other process does; a job of
the same delivery already queued or running, such as one a stopped run
left, is waited for, and the freight resumes it), and prints the notes,
`{"vocabulary": ..., "corpus": ...}`, as JSON (with `"measure"` when one
was asked for). Settings (environment or .env): FREIGHT_HOME, DEPOT and
DOCK, as the freight reads them. Exit codes: 0 done, 1 refused or failed.

A delivery an erasure reached has its files deleted from the dock
(docs/api/freight.md, "Erasures"): none is read here, and the request on a
newer snapshot makes it again. The token files WPT made of a corpus
delivery an erasure reached are deleted too (forget_reached): by the
command once its requests are answered, and by training and wpt eval when
they find such a delivery. A delivery made before the freight's current
contract (before_contract) is read only for what it is: a vocabulary that
holds its measure, or a corpus that wpt eval and wpt train read through
wpt.old_deliveries. No request is made of one: the freight refuses it as
an input.

    vocabulary_request(data)            the vocabulary's request, None for a vocabulary named by its sha256
    measure_request(data, vocabulary)   the request that measures a vocabulary delivery's bytes per token
    corpus_request(data, bytes_per_token)   the corpus's request, its sizes at that measure
    vocabulary_key(data, dock)          the key of the vocabulary's delivery; None when the dock holds none of a sha256
    bytes_per_token(data, dock)         the measure of the vocabulary's bytes per token; None when the dock holds none
    corpus_key(data, dock)              the key of the corpus's delivery; None without that measure
    vocabulary_named(data)              whether the section names its vocabulary by its sha256
    vocabulary_result(note)             what the vocabulary job answered for a vocabulary delivery
    reached(note)                       the ids of the erasures that reached a delivery, whose files are deleted
    before_contract(note)               whether a delivery was made before the freight's current contract
    forget_reached(dock, notes)         the token files of the corpus deliveries an erasure reached deleted
    label(note)                         a delivery shown by what made it
    corpus_tokens(dock, corpus, vocabulary)   each part of a corpus delivery as tokens of the vocabulary's
    corpus_record(corpus, vocabulary, tokens)  a corpus delivery as training reads a corpus, part by part
    held_out(corpus, tokens)            the held-out part of a corpus delivery, None without one
    asked(request, key, what)           the delivery note of a request, its job run to its end (wpt purity too)
"""

import argparse
import hashlib
import json
import sys

from dock import api as dock_api
from freight import api
from wpt_corpus import jobs, roles
from wpt_corpus import tokens as tokenized
from wpt_corpus import vocabulary as learning
from wpt_corpus.code import code
from wpt_tokenizer import Tokenizer
from wpt_orders import Orders
from wic_utils.lines import ERROR, say
from wic_utils.programs import repository


class Unanswered(Exception):
    """The freight did not deliver what the order asks: the reason."""


def vocabulary_named(data: dict) -> bool:
    """Whether the data section names its vocabulary by its sha256 (else: learned for it)."""
    return "sha256" in data["vocabulary"]


def _request(data: dict, entry: str, settings: dict, inputs: dict | None = None) -> dict:
    """The request of the job of that entry, with its settings and inputs, on the data section's snapshot."""
    return {"depot": data["depot"],
            "snapshot": {"name": data["snapshot"], "change": data["change"], "digest": data["digest"]},
            "code": code(entry), "settings": settings, "inputs": inputs or {}}


def vocabulary_request(data: dict) -> dict | None:
    """The request of the vocabulary a data section learns (wpt_corpus.roles.vocabulary_settings). None for a
    vocabulary named by its sha256, which no request makes."""
    if vocabulary_named(data):
        return None
    return _request(data, jobs.VOCABULARY, roles.vocabulary_settings(data))


def corpus_request(data: dict, bytes_per_token: float) -> dict:
    """The request of a data section's corpus: its parts, in order (wpt_corpus.roles.corpus_parts: the held-out
    one first), each size in tokens as bytes at bytes_per_token. roles.Refused for parts no corpus can have."""
    return _request(data, jobs.CORPUS, {"parts": roles.corpus_parts(data, bytes_per_token)})


def measure_request(data: dict, vocabulary: dict) -> dict:
    """The request that measures the bytes per token of the vocabulary of a delivery's note
    (wpt_corpus.roles.measure_settings), on the plain texts of the data section's snapshot with its shares and
    alpha, the vocabulary's delivery its input."""
    return _request(data, jobs.MEASURE, roles.measure_settings(data), {jobs.INPUT: vocabulary["key"]})


def measured(note: dict) -> float:
    """The bytes per token a measure's delivery note gives."""
    return note["result"]["bytes_per_token"]


def before_contract(note: dict) -> bool:
    """Whether a delivery was made before the freight's current contract: its note has no read log, and its
    `erasures` and `parts` mean what the freight of then wrote there (docs/api/freight.md, "A delivery on the
    dock")."""
    return not isinstance(note.get("reads"), dict)


def reached(note: dict) -> list[str]:
    """The ids of the erasures that reached a delivery, whose files the freight deleted ([]: none). A delivery made
    before the contract (before_contract) was reached when its note is marked `stale` or `deleted`: the ids of the
    erasures that mark names, else the mark's name; its `erasures` were those carried out before it was made."""
    if before_contract(note):
        return [str(one) for mark in ("stale", "deleted") if mark in note
                for one in ((note[mark] or {}).get("erasures") if isinstance(note[mark], dict) else None) or [mark]]
    return [one["id"] for one in note.get("erasures") or []]


def bytes_per_token(data: dict, dock: str | None = None, key: str | None = None) -> float | None:
    """How many bytes of plain text a token of the data section's vocabulary stands for: what its delivery
    measured, else the delivery of its measure_request on the dock, when no erasure reached it. None when the dock
    holds neither, or not the vocabulary. key: the vocabulary's, when vocabulary_key already found it."""
    key = key or vocabulary_key(data, dock)
    vocabulary = None if key is None else api.delivery(key, dock=dock)
    if vocabulary is None:
        return None
    own = vocabulary_result(vocabulary).get("bytes_per_token")
    if own is not None or before_contract(vocabulary):  # one made before the contract is no measure's input
        return own
    note = api.delivery(api.key(measure_request(data, vocabulary)), dock=dock)
    return measured(note) if note is not None and not reached(note) else None


def vocabulary_result(note: dict) -> dict:
    """{sha256, size, ...}: what the vocabulary job answered for the vocabulary of a delivery."""
    return note["result"]


def _is_vocabulary(note: dict) -> bool:
    """Whether a delivery holds a vocabulary: the file vocabulary.json, and its sha256 in the result."""
    return (any(one.get("path") == learning.FILE for one in note.get("files") or [])
            and isinstance((note.get("result") or {}).get("sha256"), str))


def vocabulary_key(data: dict, dock: str | None = None, notes: list[dict] | None = None) -> str | None:
    """The key of the delivery of a data section's vocabulary. A learned
    one's is worked out from the section alone. One named by its sha256 is
    a delivery of that vocabulary the dock holds that no erasure reached:
    one with a read log first, which a measure can take as its input, then
    the one whose key comes first; None when the dock holds none. notes: the
    dock's deliveries, when the caller has listed them (None: listed here)."""
    if not vocabulary_named(data):
        return api.key(vocabulary_request(data))
    sha256 = data["vocabulary"]["sha256"]
    found = sorted((("reads" not in note), note["key"])
                   for note in (api.deliveries_on(dock=dock) if notes is None else notes)
                   if not reached(note) and _is_vocabulary(note) and vocabulary_result(note)["sha256"] == sha256)
    return found[0][1] if found else None


def corpus_key(data: dict, dock: str | None = None, vocabulary: str | None = None) -> str | None:
    """The key of the delivery of a data section's corpus, its sizes at the bytes per token of its vocabulary
    (bytes_per_token); None when the dock holds no such measure. vocabulary:
    that vocabulary's key, when vocabulary_key already found it."""
    found = bytes_per_token(data, dock, vocabulary)
    return None if found is None else api.key(corpus_request(data, found))


def _entry(note: dict) -> str | None:
    """The entry of the code that made a delivery, None for one that names none."""
    return ((note.get("request") or {}).get("code") or {}).get("entry")


def is_corpus(note: dict) -> bool:
    """Whether a delivery is a corpus the corpus job made."""
    return _entry(note) == jobs.CORPUS


def parts_of(note: dict) -> list[dict]:
    """What the corpus job said of each part of a corpus delivery, in order ([] for another delivery)."""
    return (note.get("result") or {}).get("parts") or [] if is_corpus(note) else []


def label(note: dict) -> str:
    """A delivery shown by what made it (docs/tokenizer.md, "A vocabulary in
    an order"): for a vocabulary its size, for a measure its bytes per
    token, then the snapshot and the settings of each part, or of its
    sample."""
    entry, settings = _entry(note), (note.get("request") or {}).get("settings") or {}
    if entry == jobs.CORPUS:
        head, sizes = "corpus", [f"{one['name']} {_said(one)}" for one in settings.get("parts") or []]
    elif entry == jobs.MEASURE:
        head, sizes = f"measure {measured(note)} bytes per token", [_said(settings)]
    elif _is_vocabulary(note):
        head, sizes = f"vocabulary {vocabulary_result(note).get('size', 0):,}", [_said(settings)] if settings else []
    else:
        head, sizes = f"delivery {note['key']}", []
    snapshot = note.get("snapshot") or {}
    return " · ".join([head, *([f"snapshot {snapshot['name']}"] if snapshot.get("name") else []), *sizes])


def _said(settings: dict) -> str:
    """A part's or a sample's settings, as label shows them: its shares, its alpha and its size."""
    shares = " / ".join(f"{one['tag']} {one['share'] * 100:g}" for one in settings.get("shares") or [])
    alpha = [f"alpha {settings['alpha']:g}"] if settings.get("alpha") is not None else []
    sizes = [f"{settings[unit]:,} {unit}" for unit in ("bytes", "tokens") if settings.get(unit) is not None]
    return " · ".join([shares or "no shares", *alpha, *(sizes or ["every text"])])


def _vocabulary_file(vocabulary: dict) -> dict:
    (file,) = [one for one in vocabulary["files"] if one["path"] == learning.FILE]
    return file


def corpus_tokens(dock: str, corpus: dict, vocabulary: dict, log=lambda _: None) -> dict:
    """{part: what it holds as tokens} of every part of a corpus delivery,
    with the vocabulary of a vocabulary delivery's note, read from the
    dock's cache or made into it (wpt_corpus.tokens.tokenized)."""
    file = _vocabulary_file(vocabulary)
    tokenizer = Tokenizer.from_bytes(dock_api.fetch(dock, file["key"], file["sha256"]))
    return tokenized.tokenized(dock, corpus, tokenizer, file["sha256"], [one["name"] for one in parts_of(corpus)],
                               log=log)


def corpus_record(corpus: dict, vocabulary: dict, tokens: dict) -> dict:
    """A corpus delivery's note, with the note of the order's vocabulary and
    the tokens of each of its parts (corpus_tokens), in the shape training
    reads a corpus by: its `id`, `delivery` (its key),
    `vocabulary_delivery`, its tables (`texts`: the items tables of the
    parts training reads, in order; `licenses`, `notices`), `tokenizer` (the vocabulary's
    file and size, named by label), `max_tokens` (the pretraining part's
    size in tokens, the order's total_tokens it was sized from, which its
    request keeps beside its bytes), and `stale` ({erasures}) when an
    erasure reached it.

    `parts` gives each part training reads (wpt_corpus.roles.TRAINING) by its
    name: its token files by kind (`shards`, each the dock's reference with
    what making it said of it), `starts` (each row's first token, by kind),
    `tasks`, `fingerprints` (of its texts, the vocabulary and the formats),
    `total_tokens`,
    `items_tokens`, `texts`, `pieces` and `conversations`. A training step
    reads the part it names (wpt_training.plugins.part_view). The same
    fields at the top hold every part training reads together, the token
    files of a kind in the parts' order, and `trains_on` their names, the
    only parts whose rows of the items tables training reads
    (wpt_corpus.corpora.rows), and `starts` their `starts`. Of the held-out
    part it names only the token
    files (`held_out`: {"shards", "total_tokens"}), which the steps that read
    text windows measure their validation loss on and never train on; no
    row of its texts is read. `sizes` counts each part's texts and
    tokens."""
    by_path = {one["path"]: one for one in corpus["files"]}

    def placed(path: str, **more) -> dict:
        file = by_path[path]
        return {"key": file["key"], "sha256": file["sha256"], "bytes": file["bytes"], "path": path, **more}

    vocabulary_file = _vocabulary_file(vocabulary)
    vocabulary_made = vocabulary_result(vocabulary)
    made = {one["name"]: one for one in parts_of(corpus)}
    settings = {one["name"]: one for one in corpus["request"]["settings"]["parts"]}
    trains_on = [name for name in roles.TRAINING if name in made]

    def view(name: str) -> dict:
        part, held = made[name], tokens[name]
        tasks = part.get("tasks")
        return {"shards": held["shards"], "starts": held["starts"],
                "fingerprints": tokenized.fingerprints(corpus, name, vocabulary_file["sha256"]),
                "total_tokens": held["total_tokens"], "items_tokens": held["items_tokens"],
                "texts": part["items"]["texts"],
                "pieces": part["items"]["pieces"], "conversations": part["items"]["kinds"].get("conversation", 0),
                **({"tasks": {"file": placed(tasks["path"]), "count": tasks["count"]}} if tasks else {})}

    parts = {name: view(name) for name in trains_on}
    kinds = list(dict.fromkeys(kind for one in parts.values() for kind in one["shards"]))
    tasks = [one["tasks"] for one in parts.values() if "tasks" in one]
    tables = corpus["result"]["tables"]
    record = {
        "id": corpus["id"], "delivery": corpus["key"], "vocabulary_delivery": vocabulary["key"],
        "depot": corpus["request"].get("depot"), "snapshot": corpus["snapshot"], "request": corpus["request"],
        "made_at": corpus["made_at"],
        "tokenizer": {"recipe": label(vocabulary), "sha256": vocabulary_file["sha256"],
                      "vocab_size": vocabulary_made["size"],
                      "vocabulary": {"key": vocabulary_file["key"], "sha256": vocabulary_file["sha256"],
                                     "bytes": vocabulary_file["bytes"]}},
        "vocabulary": {"sha256": vocabulary_file["sha256"], "size": vocabulary_made["size"]},
        "tables": {"texts": [placed(path) for name in trains_on for path in made[name]["items_files"]],
                   "licenses": placed(tables["licenses"]), "notices": placed(tables["notices"])},
        "deliveries": {"vocabulary": _named(vocabulary), "corpus": _named(corpus)},
        "parts": parts, "trains_on": trains_on,
        "max_tokens": settings[roles.PRETRAIN].get("tokens") if roles.PRETRAIN in settings else None,
        "starts": {name: one["starts"] for name, one in parts.items()},
        "shards": {kind: [shard for one in parts.values() for shard in one["shards"].get(kind, [])] for kind in kinds},
        "fingerprints": {kind: _together([one["fingerprints"][kind] for one in parts.values()
                                          if kind in one["fingerprints"]])
                         for kind in dict.fromkeys(kind for one in parts.values() for kind in one["fingerprints"])},
        **{field: sum(one[field] for one in parts.values())
           for field in ("total_tokens", "items_tokens", "texts", "pieces", "conversations")},
        "sizes": {name: {"texts": one["items"]["texts"],
                         "tokens": tokens[name]["total_tokens"] + tokens[name]["items_tokens"]}
                  for name, one in made.items()},
    }
    if len(tasks) == 1:
        record["tasks"] = tasks[0]
    if roles.HELD_OUT in made:
        record["held_out"] = {"shards": tokens[roles.HELD_OUT]["shards"].get("plain", []),
                              "total_tokens": tokens[roles.HELD_OUT]["total_tokens"]}
    if reached(corpus):
        record["stale"] = {"erasures": reached(corpus)}
    return record


def _together(fingerprints: list[str]) -> str:
    """One fingerprint for the texts of a kind several parts hold: a part's own when one holds it."""
    return fingerprints[0] if len(fingerprints) == 1 else hashlib.sha256(json.dumps(fingerprints).encode()).hexdigest()


def forget_reached(dock: str | None = None, notes: list[dict] | None = None) -> list[str]:
    """Delete the token files made of every corpus delivery an erasure reached (wpt_corpus.tokens.forget): the
    freight deleted the delivery's files, and its tokens hold the same texts. notes: the deliveries looked at (None:
    every one on the dock). The cache folders emptied."""
    dock = api.settings_dock(dock)
    return [folder for note in (api.deliveries_on(dock=dock) if notes is None else notes)
            if is_corpus(note) and reached(note) for folder in tokenized.forget(dock, note)]


def has_held_out(corpus: dict) -> bool:
    """Whether a corpus delivery's note has a held-out part (wpt_corpus.roles.HELD_OUT)."""
    return any(one["name"] == roles.HELD_OUT for one in parts_of(corpus))


def held_out(corpus: dict, tokens: dict) -> dict | None:
    """The held-out part of a corpus delivery's note (wpt_corpus.roles.HELD_OUT), what wpt eval's bits_per_byte
    measures a model on and no training reads, with its tokens (wpt_corpus.tokens.tokenized gives tokens for the
    part): {"shards": its token files of plain text, each the dock's reference with what making it said of it,
    "total_tokens", "texts", "bytes" (what the depot's listing gives its texts)}. None for a delivery without
    one."""
    found = [one for one in parts_of(corpus) if one["name"] == roles.HELD_OUT]
    if not found:
        return None
    (part,) = found
    return {"shards": tokens["shards"].get("plain", []), "total_tokens": tokens["total_tokens"],
            "texts": part["items"]["texts"], "bytes": part["bytes"]}


def _named(note: dict) -> dict:
    """What a model folder keeps of a delivery: its key, id, the code that made it (its sha256 and entry, as the
    note names it) and its settings."""
    request = note.get("request") or {}
    return {"key": note["key"], "id": note["id"], "code": request.get("code"), "settings": request.get("settings")}


def asked(request: dict, key: str, what: str) -> dict:
    """The delivery note of the request, whose delivery key is key, its job
    run to its end. A job of that key already queued or running, such as
    one a stopped run of this command left, is the one waited for. The
    request goes with its origin, the commit of this checkout and whether
    it has uncommitted changes (wic_utils.programs.repository), which the
    note of a delivery it makes records and the key leaves out. Unanswered
    when the job did not end done."""
    request = {**request, "origin": repository()}
    try:
        state = api.request(request)
    except api.Busy:
        state = next((job for job in api.jobs() if job["key"] == key and job["state"] in ("queued", "running")),
                     None)
        if state is None:  # it ended meanwhile: ask again, which answers its delivery at once
            state = api.request(request)
    if state["state"] not in ("queued", "running", "done"):
        raise Unanswered(f"the {what}'s request was {state['state']}: {state.get('problem')}")
    say(f"{what}: job {state['id']} {state['state']}")
    if state["state"] != "done":
        state = api.wait(state["id"])
    if state["state"] != "done":
        raise Unanswered(f"the {what}'s job {state['id']} ended {state['state']}: {state.get('problem')}")
    return state["answer"]


def build(data: dict) -> dict:
    """Send a data section's requests to the freight, the vocabulary first
    when it is learned, then its measure when it holds none, then the
    corpus: {"vocabulary": its note, "measure": its note (when asked for),
    "corpus": its note}. roles.Refused, before any request, for parts no
    corpus of the section can have; Unanswered when the dock holds no
    vocabulary of a sha256 named, or a job does not end done."""
    roles.names(data)
    asking = vocabulary_request(data)
    if asking is None:
        key = vocabulary_key(data)
        if key is None:
            raise Unanswered(f"the dock holds no vocabulary {data['vocabulary']['sha256']}: name one the dock holds, "
                             "or let the order learn its vocabulary, {\"size\", \"sample_bytes\"}")
        vocabulary = api.delivery(key)
        say(f"vocabulary: delivery {key}, already on the dock")
    else:
        vocabulary = asked(asking, vocabulary_key(data), "vocabulary")
    say(f"vocabulary {vocabulary_result(vocabulary)['sha256']}: {label(vocabulary)}")
    notes = {"vocabulary": vocabulary}
    ratio = vocabulary_result(vocabulary).get("bytes_per_token")
    if ratio is None and before_contract(vocabulary):
        raise Unanswered(f"this order cannot be built until its vocabulary is learned again under the freight's "
                         f"current contract: the dock holds the vocabulary {vocabulary_result(vocabulary)['sha256']} "
                         f"only in delivery {vocabulary['key']}, made before that contract, which holds no measure "
                         "of its bytes per token, and the freight takes no such delivery as the input of a measure. "
                         "Learn it again with an order whose vocabulary is {\"size\", \"sample_bytes\"}, then name "
                         "the new vocabulary by its sha256")
    if ratio is None:
        asking = measure_request(data, vocabulary)
        notes["measure"] = asked(asking, api.key(asking), "measure")
        ratio = measured(notes["measure"])
    say(f"bytes per token of the vocabulary: {ratio}")
    asking = corpus_request(data, ratio)
    corpus = notes["corpus"] = asked(asking, api.key(asking), "corpus")
    for folder in forget_reached():  # the requests looked for erasures first
        say(f"{folder}: token files of a corpus delivery an erasure reached, deleted")
    say(f"corpus {corpus['id']} (delivery {corpus['key']}): {label(corpus)}; "
        + ", ".join(f"{one['name']}: {one['plain_bytes']:,} bytes of plain text, "
                    f"{one['items_bytes']:,} of conversations and tasks, {one['items']['texts']:,} texts"
                    for one in parts_of(corpus)))
    return notes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="wpt build-resources", description=__doc__.split("\n\n")[0])
    parser.add_argument("order", help="FAMILY:SIZE, a size of a family file of data/orders/")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        data = Orders.find().data_part(args.order)
        notes = build(data)
    except Exception as error:  # noqa: BLE001 a refusal of the order, the freight or the dock, said once
        say(f"wpt build-resources {args.order}: {type(error).__name__}: {error}", ERROR)
        return 1
    print(json.dumps(notes, indent=2, ensure_ascii=False))
    return 0

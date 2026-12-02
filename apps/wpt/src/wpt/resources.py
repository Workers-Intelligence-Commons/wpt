"""wpt build-resources: what an order's data section asks of the freight,
sent to it, and found again on the dock.

    wpt build-resources ORDER    send the order's requests to the freight in order and print their delivery notes

ORDER is FAMILY:SIZE, a size of a family file of data/orders/: the corpus
it shares with the family's sizes of the same data part, of the most tokens
any of them reads, as bytes at the bytes per token of its vocabulary
(wpt_corpus.roles.part_bytes). Its data section names a snapshot of a depot.

The data section makes two requests, three for a vocabulary that holds no
measure of its bytes per token (docs/api/freight.md, "A request"), each
part of them code of wpt_corpus.parts the request sends:

- the vocabulary, when its `vocabulary` is `{"size", "sample_bytes"}`: one
  part, `vocabulary`, whose selection takes `sample_bytes` bytes of the
  plain texts of the section's snapshot with its shares, and whose
  preparation, wpt-vocabulary, learns `size` entries from them
  (wpt_corpus.roles.vocabulary_parts). A `vocabulary` named `{"sha256",
  "size"}` makes no request: the dock must hold a delivery of that
  vocabulary already (vocabulary_key).
- the measure, for a vocabulary whose delivery holds no `bytes_per_token`
  (one adopted, or learned by a wpt-vocabulary that measured none): one
  part, `measure`, whose selection takes wpt_corpus.roles.MEASURE_BYTES
  bytes of the plain texts of the snapshot with the section's shares, and
  whose preparation, wpt-measure, measures the vocabulary's bytes per token
  on them (wpt_corpus.roles.measure_parts). A vocabulary the freight
  learns measures itself on its sample.
- the corpus: the parts of the section (wpt_corpus.roles.corpus_parts), in
  order: the held-out part first, on a size in bytes fixed in WPT's code,
  then the pretraining part at the bytes of `total_tokens`, then the
  fine-tuning one at the bytes of `finetune_tokens`, each size in tokens
  turned into bytes at the vocabulary's bytes per token (bytes_per_token),
  each part written as texts by wpt-texts. The corpus's texts depend on
  the vocabulary through its sizes alone: training turns them into tokens
  with the order's vocabulary (corpus_tokens, wpt_corpus.tokens).

Each delivery key is worked out from the order, the code of this checkout
and the vocabulary's delivery on the dock (freight.api.key), with no depot
and no freight at hand, which is how `wpt train` finds its corpus: a
vocabulary named by its sha256 is the one delivery of that vocabulary the
dock holds, found by its note, and the corpus's key covers the bytes per
token that delivery, or its measure's, gives.
The command sends the requests one after the other, waits for each job
(running the freight's queue here while no other process does; a job of
the same delivery already queued or running, such as one a stopped run
left, is waited for, and goes on from its checkpoint), and prints the two
notes, `{"vocabulary": ..., "corpus": ...}`, as JSON (with `"measure"`
when one was asked for). Settings
(environment or .env): FREIGHT_HOME, DEPOT and DOCK, as the freight reads
them. Exit codes: 0 done, 1 refused or failed.

    vocabulary_request(data)            the vocabulary's request, None for a vocabulary named by its sha256
    measure_request(data, vocabulary)   the request that measures a vocabulary delivery's bytes per token
    corpus_request(data, bytes_per_token)   the corpus's request, its sizes at that measure
    vocabulary_key(data, dock)          the key of the vocabulary's delivery; None when the dock holds none of a sha256
    bytes_per_token(data, dock)         the measure of the vocabulary's bytes per token; None when the dock holds none
    corpus_key(data, dock)              the key of the corpus's delivery; None without that measure
    vocabulary_named(data)              whether the section names its vocabulary by its sha256
    vocabulary_result(note)             what wpt-vocabulary answered for a vocabulary delivery, adopted or made
    label(note)                         a delivery shown by what made it
    corpus_tokens(dock, corpus, vocabulary)   each part of a corpus delivery as tokens of the vocabulary's
    corpus_record(corpus, vocabulary, tokens)  a corpus delivery as training reads a corpus, part by part
    held_out(corpus, tokens)            the held-out part of a corpus delivery, None without one
"""

import argparse
import hashlib
import json
import sys

from dock import api as dock_api
from freight import api
from wpt_corpus import roles
from wpt_corpus import tokens as tokenized
from wpt_corpus import vocabulary as learning
from wpt_tokenizer import Tokenizer
from wpt_orders import Orders
from wic_utils.lines import ERROR, say
from wic_utils.programs import repository


class Unanswered(Exception):
    """The freight did not deliver what the order asks: the reason."""


def vocabulary_named(data: dict) -> bool:
    """Whether the data section names its vocabulary by its sha256 (else: learned for it)."""
    return "sha256" in data["vocabulary"]


def _snapshot(data: dict) -> dict:
    return {"name": data["snapshot"], "change": data["change"], "digest": data["digest"]}


def vocabulary_request(data: dict) -> dict | None:
    """The request of the vocabulary a data section learns (wpt_corpus.roles.vocabulary_parts). None for a
    vocabulary named by its sha256, which no request makes."""
    if vocabulary_named(data):
        return None
    return {"depot": data["depot"], "snapshot": _snapshot(data), "parts": roles.vocabulary_parts(data)}


def corpus_request(data: dict, bytes_per_token: float) -> dict:
    """The request of a data section's corpus: its parts, in order (wpt_corpus.roles.corpus_parts: the held-out
    one first), each size in tokens as bytes at bytes_per_token. roles.Refused for parts no corpus can have."""
    return {"depot": data["depot"], "snapshot": _snapshot(data), "parts": roles.corpus_parts(data, bytes_per_token)}


def measure_request(data: dict, vocabulary: dict) -> dict:
    """The request that measures the bytes per token of the vocabulary of a delivery's note
    (wpt_corpus.roles.measure_parts), on the plain texts of the data section's snapshot with its shares and alpha."""
    part = None if "adopted" in vocabulary or "parts" not in vocabulary else roles.VOCABULARY
    return {"depot": data["depot"], "snapshot": _snapshot(data),
            "parts": roles.measure_parts(data, {"delivery": vocabulary["key"], "part": part})}


def measured(note: dict) -> float:
    """The bytes per token a measure's delivery note gives."""
    (part,) = [one for one in note["parts"] if one["name"] == roles.MEASURE]
    return part["result"]["bytes_per_token"]


def bytes_per_token(data: dict, dock: str | None = None) -> float | None:
    """How many bytes of plain text a token of the data section's vocabulary stands for: what its delivery
    measured (wpt-vocabulary's bytes_per_token), else the fresh delivery of its measure_request on the dock. None
    when the dock holds neither, or not the vocabulary."""
    key = vocabulary_key(data, dock)
    vocabulary = None if key is None else api.delivery(key, dock=dock)
    if vocabulary is None:
        return None
    own = vocabulary_result(vocabulary).get("bytes_per_token")
    if own is not None:
        return own
    note = api.delivery(api.key(measure_request(data, vocabulary)), dock=dock)
    return measured(note) if note is not None and _fresh(note) else None


def vocabulary_result(note: dict) -> dict:
    """{sha256, size, ...}: what wpt-vocabulary answered for the vocabulary of a delivery, made by the freight (its
    part `vocabulary`) or adopted."""
    if "adopted" in note or "parts" not in note:
        return note["result"]
    (part,) = [one for one in note["parts"] if one["name"] == roles.VOCABULARY]
    return part["result"]


def vocabulary_key(data: dict, dock: str | None = None) -> str | None:
    """The key of the delivery of a data section's vocabulary. A learned
    one's is worked out from the section alone. One named by its sha256 is
    the delivery of that vocabulary the dock holds, fresh: the adopted one
    (`adopted-<sha256>`) when there is one, else the vocabulary delivery
    of that sha256 whose key comes first; None when the dock holds none."""
    if not vocabulary_named(data):
        return api.key(vocabulary_request(data))
    sha256 = data["vocabulary"]["sha256"]
    adopted = api.delivery(f"{api.ADOPTED}{sha256}", dock=dock)
    if adopted is not None and _fresh(adopted):
        return adopted["key"]
    found = sorted(note["key"] for note in api.deliveries_on(dock=dock)
                   if _fresh(note) and _is_vocabulary(note) and vocabulary_result(note).get("sha256") == sha256)
    return found[0] if found else None


def _is_vocabulary(note: dict) -> bool:
    """Whether a delivery holds a vocabulary: its part `vocabulary`, or, made before deliveries had parts, by
    wpt-vocabulary alone."""
    if "parts" not in note:
        return (note.get("preparation") or {}).get("name") == learning.NAME
    return any(one["name"] == roles.VOCABULARY for one in note["parts"])


def corpus_key(data: dict, dock: str | None = None) -> str | None:
    """The key of the delivery of a data section's corpus, its sizes at the bytes per token of its vocabulary
    (bytes_per_token); None when the dock holds no such measure."""
    found = bytes_per_token(data, dock)
    return None if found is None else api.key(corpus_request(data, found))


def _fresh(note: dict) -> bool:
    return "stale" not in note and "deleted" not in note


def label(note: dict) -> str:
    """A delivery shown by what made it (docs/tokenizer.md, "A vocabulary in
    an order"): for a vocabulary its size, for an adopted one where it comes
    from, then the snapshot and each part with its selection's settings."""
    if "adopted" in note:
        about = note["adopted"]
        named = about.get("recipe")
        return (f"vocabulary {note['result'].get('size', 0):,} · adopted"
                + (f" · tokenizer recipe {named} version {about.get('version')}" if named else ""))
    parts = note.get("parts") or []
    names = [one["name"] for one in parts]
    head = (f"vocabulary {vocabulary_result(note)['size']:,}" if roles.VOCABULARY in names
            else f"measure {measured(note)} bytes per token" if roles.MEASURE in names else "corpus")
    return " · ".join([head, f"snapshot {note['snapshot']['name']}",
                       *(f"{one['name']} {_said(one['selection']['settings'])}" for one in parts)])


def _said(settings: dict) -> str:
    """A part's selection settings, as label shows them: its shares, its alpha and its size."""
    shares = " / ".join(f"{one['tag']} {one['share'] * 100:g}" for one in settings.get("shares") or [])
    alpha = [f"alpha {settings['alpha']:g}"] if settings.get("alpha") is not None else []
    sizes = [f"{settings[unit]:,} {unit}" for unit in ("bytes", "tokens") if settings.get(unit) is not None]
    return " · ".join([shares or "no shares", *alpha, *(sizes or ["every text"])])


def corpus_tokens(dock: str, corpus: dict, vocabulary: dict, log=lambda _: None) -> dict:
    """{part: what it holds as tokens} of every part of a corpus delivery,
    with the vocabulary of a vocabulary delivery's note, read from the
    dock's cache or made into it (wpt_corpus.tokens.tokenized)."""
    (file,) = [one for one in vocabulary["files"] if one["path"] == learning.FILE]
    tokenizer = Tokenizer.from_bytes(dock_api.fetch(dock, file["key"], file["sha256"]))
    return tokenized.tokenized(dock, corpus, tokenizer, file["sha256"], [one["name"] for one in corpus["parts"]],
                               log=log)


def corpus_record(corpus: dict, vocabulary: dict, tokens: dict) -> dict:
    """A corpus delivery's note, with the note of the order's vocabulary and
    the tokens of each of its parts (corpus_tokens), in the shape training
    reads a corpus by: its `id`, `delivery` (its key),
    `vocabulary_delivery`, its tables (`texts`: the items tables),
    `tokenizer` (the vocabulary's file and size, named "RECIPE version N"
    for one adopted from a depot's tokenizer recipe, else by label),
    `max_tokens` (the pretraining part's size in tokens, the order's
    total_tokens it was sized from, which its request keeps beside its
    bytes), and `stale` or `deleted` as its note says.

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
    by_path = {(one.get("part"), one["path"]): one for one in corpus["files"]}

    def placed(part: str, one: dict) -> dict:
        file = by_path[(part, one["path"])]
        return {"key": file["key"], "sha256": file["sha256"], "bytes": file["bytes"], **one}

    (vocabulary_file,) = [one for one in vocabulary["files"] if one["path"] == learning.FILE]
    vocabulary_made = vocabulary_result(vocabulary)
    about = vocabulary.get("adopted") or {}
    made = {one["name"]: one for one in corpus["parts"]}
    trains_on = [name for name in roles.TRAINING if name in made]

    def view(name: str) -> dict:
        part, result, held = made[name], made[name]["result"], tokens[name]
        tasks = result.get("tasks")
        return {"shards": held["shards"], "starts": held["starts"],
                "fingerprints": tokenized.fingerprints(corpus, name, vocabulary_file["sha256"]),
                "total_tokens": held["total_tokens"], "items_tokens": held["items_tokens"],
                "texts": part["items"]["texts"],
                "pieces": part["items"]["pieces"], "conversations": part["items"]["kinds"].get("conversation", 0),
                **({"tasks": {"file": placed(name, tasks), "count": tasks["count"]}} if tasks else {})}

    parts = {name: view(name) for name in trains_on}
    kinds = list(dict.fromkeys(kind for one in parts.values() for kind in one["shards"]))
    tasks = [one["tasks"] for one in parts.values() if "tasks" in one]
    size = made[roles.PRETRAIN]["selection"]["settings"].get("tokens") if roles.PRETRAIN in made else None
    record = {
        "id": corpus["id"], "delivery": corpus["key"], "vocabulary_delivery": vocabulary["key"],
        "depot": corpus["request"].get("depot"), "snapshot": corpus["snapshot"], "request": corpus["request"],
        "made_at": corpus["made_at"],
        "tokenizer": {"recipe": f"{about['recipe']} version {about['version']}" if about.get("recipe")
                      else label(vocabulary), "sha256": vocabulary_file["sha256"],
                      "vocab_size": vocabulary_made["size"],
                      "vocabulary": {"key": vocabulary_file["key"], "sha256": vocabulary_file["sha256"],
                                     "bytes": vocabulary_file["bytes"]}},
        "vocabulary": {"sha256": vocabulary_file["sha256"], "size": vocabulary_made["size"]},
        "tables": {"texts": corpus["tables"]["items"], "licenses": corpus["tables"]["licenses"],
                   "notices": corpus["tables"]["notices"]},
        "deliveries": {"vocabulary": _named(vocabulary), "corpus": _named(corpus)},
        "parts": parts, "trains_on": trains_on, "max_tokens": size,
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
    for mark in ("stale", "deleted"):
        if mark in corpus:
            record[mark] = corpus[mark]
    return record


def _together(fingerprints: list[str]) -> str:
    """One fingerprint for the texts of a kind several parts hold: a part's own when one holds it."""
    return fingerprints[0] if len(fingerprints) == 1 else hashlib.sha256(json.dumps(fingerprints).encode()).hexdigest()


def has_held_out(corpus: dict) -> bool:
    """Whether a corpus delivery's note has a held-out part (wpt_corpus.roles.HELD_OUT)."""
    return any(one["name"] == roles.HELD_OUT for one in corpus.get("parts") or [])


def held_out(corpus: dict, tokens: dict) -> dict | None:
    """The held-out part of a corpus delivery's note (wpt_corpus.roles.HELD_OUT), what wpt eval's bits_per_byte
    measures a model on and no training reads, with its tokens (wpt_corpus.tokens.tokenized gives tokens for the
    part): {"shards": its token files of plain text, each the dock's reference with what making it said of it,
    "total_tokens", "texts", "bytes" (what the depot's listing gives its texts)}. None for a delivery without
    one."""
    found = [one for one in corpus.get("parts") or [] if one["name"] == roles.HELD_OUT]
    if not found:
        return None
    (part,) = found
    return {"shards": tokens["shards"].get("plain", []), "total_tokens": tokens["total_tokens"],
            "texts": part["items"]["texts"], "bytes": part["bytes"]}


def _named(note: dict) -> dict:
    """What a model folder keeps of a delivery: its key, id and the code of its parts (for an adopted one, where
    it comes from; for one made before deliveries had parts, its preparation)."""
    if "adopted" in note:
        made = {"adopted": note["adopted"]}
    elif "parts" not in note:
        made = {"preparation": {key: value for key, value in (note.get("preparation") or {}).items()
                                if key in ("name", "code", "version", "settings")}}
    else:
        made = {"parts": [{"name": one["name"], "selection": {"code": one["selection"]["code"]},
                           "preparation": {key: one["preparation"][key] for key in ("code", "version", "settings")}}
                          for one in note["parts"]]}
    return {"key": note["key"], "id": note["id"], **made}


def _asked(request: dict, key: str, what: str) -> dict:
    """The delivery note of the request, whose delivery key is key, its job
    run to its end. A job of that key already queued or running, such as
    one a stopped run of this command left, is the one waited for: a job
    cut short goes on from its checkpoint. The request goes with its origin,
    the commit of this checkout and whether it has uncommitted changes
    (wic_utils.programs.repository), which the note of a delivery it makes
    records and the key leaves out. Unanswered when the job did not end
    done."""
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
        vocabulary = _asked(asking, vocabulary_key(data), "vocabulary")
    say(f"vocabulary {vocabulary_result(vocabulary)['sha256']}: {label(vocabulary)}")
    notes = {"vocabulary": vocabulary}
    ratio = vocabulary_result(vocabulary).get("bytes_per_token")
    if ratio is None:
        asking = measure_request(data, vocabulary)
        notes["measure"] = _asked(asking, api.key(asking), "measure")
        ratio = measured(notes["measure"])
    say(f"bytes per token of the vocabulary: {ratio}")
    asking = corpus_request(data, ratio)
    corpus = notes["corpus"] = _asked(asking, api.key(asking), "corpus")
    say(f"corpus {corpus['id']} (delivery {corpus['key']}): {label(corpus)}; "
        + ", ".join(f"{one['name']}: {one['result']['plain_bytes']:,} bytes of plain text, "
                    f"{one['result']['items_bytes']:,} of conversations and tasks, {one['items']['texts']:,} texts"
                    for one in corpus["parts"]))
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

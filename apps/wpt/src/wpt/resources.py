"""wpt build-resources: what an order's data section asks of the freight,
sent to it, and found again on the dock.

    wpt build-resources ORDER    send the order's requests to the freight in order and print both delivery notes

ORDER is FAMILY:SIZE, a size of a family file of data/orders/: the corpus
it shares with the family's sizes of the same data part, of the most tokens
any of them reads. Its data section names a snapshot of a depot.

The data section makes two requests (docs/api/freight.md, "A request"),
each part of them code of wpt_corpus.parts the request sends:

- the vocabulary, when its `vocabulary` is `{"size", "sample_bytes"}`: one
  part, `vocabulary`, whose selection takes `sample_bytes` bytes of the
  plain texts of the section's snapshot with its shares, and whose
  preparation, wpt-vocabulary, learns `size` entries from them
  (wpt_corpus.roles.vocabulary_parts). A `vocabulary` named `{"sha256",
  "size"}` makes no request: the dock must hold a delivery of that
  vocabulary already (vocabulary_key).
- the corpus: the parts of the section (wpt_corpus.roles.corpus_parts), in
  order: the held-out part first, on a size in bytes fixed in WPT's code,
  then the pretraining part at the size `total_tokens` in tokens, then the
  fine-tuning one at `finetune_tokens`, each written by wpt-tokens, its
  input `vocabulary` the vocabulary's part (or the whole of an adopted
  vocabulary's delivery).

Each delivery key is worked out from the order and the code of this
checkout alone (freight.api.key), with no depot and no freight at hand,
which is how `wpt train` finds its corpus; a vocabulary named by its sha256
is the one delivery of that vocabulary the dock holds, found by its note.
The command sends the requests one after the other, waits for each job
(running the freight's queue here while no other process does; a job of
the same delivery already queued or running, such as one a stopped run
left, is waited for, and goes on from its checkpoint), and prints the two
notes, `{"vocabulary": ..., "corpus": ...}`, as JSON. Settings
(environment or .env): FREIGHT_HOME, DEPOT and DOCK, as the freight reads
them. Exit codes: 0 done, 1 refused or failed.

    vocabulary_request(data)            the vocabulary's request, None for a vocabulary named by its sha256
    corpus_request(data, vocabulary)    the corpus's request, its input the vocabulary's delivery key
    vocabulary_key(data, dock)          the key of the vocabulary's delivery; None when the dock holds none of a sha256
    corpus_key(data, vocabulary)        the key of the corpus's delivery
    vocabulary_named(data)              whether the section names its vocabulary by its sha256
    vocabulary_result(note)             what wpt-vocabulary answered for a vocabulary delivery, adopted or made
    label(note)                         a delivery shown by what made it
    corpus_record(corpus, vocabulary)   a corpus delivery as training reads a corpus, part by part
    held_out(corpus)                    the held-out part of a corpus delivery, None without one
"""

import argparse
import hashlib
import json
import sys

from freight import api
from wpt_corpus import roles
from wpt_corpus import vocabulary as learning
from wpt_orders import Orders
from wic_utils.lines import ERROR, say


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


def _vocabulary_input(vocabulary: str) -> dict:
    """The input that names the vocabulary of the delivery of that key: its part, or an adopted delivery whole."""
    return {"delivery": vocabulary, "part": None if vocabulary.startswith(api.ADOPTED) else roles.VOCABULARY}


def corpus_request(data: dict, vocabulary: str) -> dict:
    """The request of a data section's corpus: its parts, in order (wpt_corpus.roles.corpus_parts: the held-out
    one first), their input `vocabulary` the delivery of that key. roles.Refused for parts no corpus can have."""
    return {"depot": data["depot"], "snapshot": _snapshot(data),
            "parts": roles.corpus_parts(data, _vocabulary_input(vocabulary))}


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
                   if _fresh(note) and any(one["name"] == roles.VOCABULARY for one in note.get("parts") or [])
                   and vocabulary_result(note).get("sha256") == sha256)
    return found[0] if found else None


def corpus_key(data: dict, vocabulary: str) -> str:
    """The key of the delivery of a data section's corpus, its vocabulary the delivery of that key."""
    return api.key(corpus_request(data, vocabulary))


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
    head = (f"vocabulary {vocabulary_result(note)['size']:,}" if any(one["name"] == roles.VOCABULARY for one in parts)
            else "corpus")
    return " · ".join([head, f"snapshot {note['snapshot']['name']}",
                       *(f"{one['name']} {_said(one['selection']['settings'])}" for one in parts)])


def _said(settings: dict) -> str:
    """A part's selection settings, as label shows them: its shares and its size."""
    shares = " / ".join(f"{one['tag']} {one['share'] * 100:g}" for one in settings.get("shares") or [])
    sizes = [f"{settings[unit]:,} {unit}" for unit in ("bytes", "tokens") if settings.get(unit) is not None]
    return " · ".join([shares or "no shares", *(sizes or ["every text"])])


def corpus_record(corpus: dict, vocabulary: dict) -> dict:
    """A corpus delivery's note, with the note of the vocabulary it names,
    in the shape training reads a corpus by: its `id`, `delivery` (its key),
    `vocabulary_delivery`, its tables (`texts`: the items tables),
    `tokenizer` (the vocabulary's file and size, named "RECIPE version N"
    for one adopted from a depot's tokenizer recipe, else by label),
    `max_tokens` (the pretraining part's size in tokens), and `stale` or
    `deleted` as its note says.

    `parts` gives each part training reads (wpt_corpus.roles.TRAINING) by its
    name: its token files by kind (`shards`, each the dock's reference with
    what the program said of it), `tasks`, `fingerprints`, `total_tokens`,
    `items_tokens`, `texts`, `pieces` and `conversations`. A training step
    reads the part it names (wpt_training.plugins.part_view). The same
    fields at the top hold every part training reads together, the token
    files of a kind in the parts' order, and `trains_on` their names, the
    only parts whose rows of the items tables training reads
    (wpt_corpus.corpora.rows). Of the held-out part it names only the token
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
        part, result = made[name], made[name]["result"]
        tasks = result.get("tasks")
        return {"shards": {kind: [placed(name, one) for one in kept] for kind, kept in result["shards"].items()},
                "fingerprints": result["fingerprints"], "total_tokens": result["total_tokens"],
                "items_tokens": result["items_tokens"], "texts": part["items"]["texts"],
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
        "shards": {kind: [shard for one in parts.values() for shard in one["shards"].get(kind, [])] for kind in kinds},
        "fingerprints": {kind: _together([one["fingerprints"][kind] for one in parts.values()
                                          if kind in one["fingerprints"]])
                         for kind in dict.fromkeys(kind for one in parts.values() for kind in one["fingerprints"])},
        **{field: sum(one[field] for one in parts.values())
           for field in ("total_tokens", "items_tokens", "texts", "pieces", "conversations")},
        "sizes": {name: {"texts": one["items"]["texts"],
                         "tokens": one["result"]["total_tokens"] + one["result"]["items_tokens"]}
                  for name, one in made.items()},
    }
    if len(tasks) == 1:
        record["tasks"] = tasks[0]
    if roles.HELD_OUT in made:
        record["held_out"] = {"shards": [placed(roles.HELD_OUT, one)
                                         for one in made[roles.HELD_OUT]["result"]["shards"]["plain"]],
                              "total_tokens": made[roles.HELD_OUT]["result"]["total_tokens"]}
    for mark in ("stale", "deleted"):
        if mark in corpus:
            record[mark] = corpus[mark]
    return record


def _together(fingerprints: list[str]) -> str:
    """One fingerprint for the texts of a kind several parts hold: a part's own when one holds it."""
    return fingerprints[0] if len(fingerprints) == 1 else hashlib.sha256(json.dumps(fingerprints).encode()).hexdigest()


def held_out(corpus: dict) -> dict | None:
    """The held-out part of a corpus delivery's note (wpt_corpus.roles.HELD_OUT), what wpt eval's bits_per_byte
    measures a model on and no training reads: {"shards": its token files of plain text, each the dock's reference
    with what the program said of it, "total_tokens", "texts", "bytes" (what the depot's listing gives its texts)}.
    None for a delivery without one."""
    found = [one for one in corpus.get("parts") or [] if one["name"] == roles.HELD_OUT]
    if not found:
        return None
    (part,) = found
    by_path = {(one.get("part"), one["path"]): one for one in corpus["files"]}
    return {"shards": [{"key": by_path[(roles.HELD_OUT, one["path"])]["key"],
                        "sha256": by_path[(roles.HELD_OUT, one["path"])]["sha256"],
                        "bytes": by_path[(roles.HELD_OUT, one["path"])]["bytes"], **one}
                       for one in part["result"]["shards"]["plain"]],
            "total_tokens": part["result"]["total_tokens"], "texts": part["items"]["texts"], "bytes": part["bytes"]}


def _named(note: dict) -> dict:
    """What a model folder keeps of a delivery: its key, id and the code of its parts (for an adopted one, where
    it comes from)."""
    made = ({"adopted": note["adopted"]} if "adopted" in note
            else {"parts": [{"name": one["name"], "selection": {"code": one["selection"]["code"]},
                             "preparation": {key: one["preparation"][key] for key in ("code", "version", "settings")}}
                            for one in note["parts"]]})
    return {"key": note["key"], "id": note["id"], **made}


def _asked(request: dict, key: str, what: str) -> dict:
    """The delivery note of the request, whose delivery key is key, its job
    run to its end. A job of that key already queued or running, such as
    one a stopped run of this command left, is the one waited for: a job
    cut short goes on from its checkpoint. Unanswered when the job did not
    end done."""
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
    when it is learned, then the corpus: {"vocabulary": its note, "corpus":
    its note}. roles.Refused, before any request, for parts no corpus of
    the section can have; Unanswered when the dock holds no vocabulary of a
    sha256 named, or a job does not end done."""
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
    corpus = _asked(corpus_request(data, vocabulary["key"]), corpus_key(data, vocabulary["key"]), "corpus")
    say(f"corpus {corpus['id']} (delivery {corpus['key']}): {label(corpus)}; "
        + ", ".join(f"{one['name']}: {one['result']['total_tokens']:,} tokens of plain text, "
                    f"{one['result']['items_tokens']:,} of conversations and tasks, {one['items']['texts']:,} texts"
                    for one in corpus["parts"]))
    return {"vocabulary": vocabulary, "corpus": corpus}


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

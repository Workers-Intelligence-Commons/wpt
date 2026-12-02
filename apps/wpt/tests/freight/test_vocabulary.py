"""A vocabulary asked of the freight, the vocabulary job learning it from
a sample given in bytes: each share holds its proportion of the sample's
bytes within a thousandth; the vocabulary is the one the tokenizer learns
from the texts in the order the job reads them; the same request gives
the same vocabulary again; and without shares the
sample balances every plain text by tag, each tag set taking the plain
texts of the listing in order, each that fits what is left of its part,
until a thousandth of it is left or a thousand texts in a row did not fit."""

import hashlib
import re
import json

import pytest

from freight import api
from wpt_corpus import jobs
from wpt_corpus.code import code
from wpt_corpus.parts import shares as rule
from depot import NewText
from depot import api as depot_api
import dock_files
import freight_stand_in
from wpt_tokenizer import Tokenizer

SAMPLE = 60_000  # bytes
SHARES = [("en", 0.5), ("de", 0.3), ("fr", 0.2)]
VOCAB_SIZE = 600
WORDS = {"en": "the fox ran over the hill and", "de": "der Fuchs lief über den Hügel und",
         "fr": "le renard courut sur la colline et"}


def texts() -> list[NewText]:
    """About 1.5 times each share's part of SAMPLE in plain texts of 10 to 400 bytes, the English ones in groups (a
    second tag, or none), and texts of a tag no share names."""
    made = []
    for tag, share in SHARES:
        words, held, n = WORDS[tag], 0, 0
        while held < 1.5 * share * SAMPLE:
            size = 10 + (n * 37) % 390
            text = f"{n} " + (words + " ") * (size // len(words) + 1)
            text = text[:size]
            group = ("fable", "news", None)[n % 3] if tag == "en" else None
            made.append(NewText(text=text, licenses=("MIT",), tags=(tag, group) if group else (tag,)))
            held += len(text.encode())
            n += 1
    made += [NewText(text=f"nobody's text {n}", licenses=("MIT",), tags=("xx",)) for n in range(20)]
    return made


def settings_of(shares, size=SAMPLE, **more) -> dict:
    return {"shares": [{"tag": tag, "share": share} for tag, share in shares], "bytes": size,
            "vocab_size": VOCAB_SIZE, **more}


def request(built, name, shares, size=SAMPLE) -> dict:
    name = built.names.get(name, name)  # a test's label of a snapshot, the depot's name of it
    snapshot = built.depot.snapshot(name)
    return {"depot": built.depot.name(),
            "snapshot": {"name": name, "change": snapshot["at_change"], "digest": snapshot["digest"]},
            "code": code(jobs.VOCABULARY), "settings": settings_of(shares, size), "inputs": {}}


def asked(built, folder, asking) -> dict:
    """The delivery note of the request, run by a freight whose dock is in folder."""
    where = {"depot": built.depot.address, "dock": (folder / "dock").as_uri()}
    done = api.wait(api.request(asking, **where)["id"])
    assert done["state"] == "done", done["problem"]
    return done["answer"]


def vocabulary_of(folder, note) -> bytes:
    (file,) = note["files"]
    assert file["path"] == "vocabulary.json"
    return dock_files.fetch((folder / "dock").as_uri(), file)


def sample(built, name, settings) -> tuple[dict, list[dict]]:
    """(what the vocabulary job of those settings did on the snapshot, run in a thread, the entries of the listing
    its sample took, in the order it read them)."""
    snapshot = freight_stand_in.DepotSnapshot.of(built.depot.address, built.names.get(name, name))
    done = freight_stand_in.run(jobs.vocabulary_job, snapshot, settings)
    listed = {(one["id"], one["piece"]): one for one in depot_api.listing(built.depot.address, snapshot.id)}
    read = [listed[(text, piece)] for one in done["calls"] if one["type"] == "depot" and one["call"] == "contents"
            for text, _, piece in one["args"]["asked"]]
    return done, read


def test_each_share_holds_its_proportion_of_the_samples_bytes_and_the_same_request_gives_the_same_vocabulary(
        built, tmp_path):
    built.snapshot("v", texts())
    asking = request(built, "v", SHARES)
    note = asked(built, tmp_path / "a", asking)
    done, rows = sample(built, "v", asking["settings"])
    assert done["result"] == note["result"] and done["files"]["vocabulary.json"] == vocabulary_of(tmp_path / "a", note)
    tags = [tag for tag, _ in SHARES]
    held = dict.fromkeys(tags, 0)
    for row in rows:
        assert row["kind"] == "plain"
        held[next(tag for tag in tags if tag in row["tags"])] += row["bytes"]
    for tag, share in SHARES:
        assert abs(held[tag] / SAMPLE - share) <= 0.001, (tag, held[tag])
    result = dict(note["result"])
    assert result.pop("selection")["texts"] == len(rows)

    # the vocabulary the tokenizer learns from the texts, read once in the order the job reads them
    data = vocabulary_of(tmp_path / "a", note)
    contents = list(depot_api.contents(built.depot.address,
                                       [(row["id"], row["revision"], row["piece"]) for row in rows]))
    assert Tokenizer.train(contents, VOCAB_SIZE).to_bytes() == data
    # and the bytes per token of the vocabulary on those items, each block of them kept while they fit the budget
    total = sum(map(len, contents))
    tokens = sum(len(Tokenizer.from_bytes(data).encode(one)) for one in contents)
    assert result == {"sha256": hashlib.sha256(data).hexdigest(), "size": Tokenizer.from_bytes(data).vocab_size,
                              "tokenizer_version": json.loads(data)["tokenizer_version"],
                              "bytes_per_token": round(total / (tokens + len(contents)), 4),
                              "measure": {"texts": len(contents), "bytes": total,
                                          "measured": {"bytes": total, "tokens": tokens}}}

    # the same request, run again on another dock
    again = asked(built, tmp_path / "b", asking)
    assert (again["key"], again["id"], again["result"]) == (note["key"], note["id"], note["result"])
    assert vocabulary_of(tmp_path / "b", again) == data


def test_without_shares_each_tag_set_takes_the_first_plain_texts_of_the_listing_that_fit_its_part(built, tmp_path):
    built.snapshot("v", texts())
    size = SAMPLE // 3
    _, rows = sample(built, "v", settings_of([], size))
    snapshot = built.depot.snapshot(built.names["v"])
    sets = {tuple(joined.split("\0")) if joined else (): held[2]
            for joined, held in snapshot["summary"]["plain_tagsets"].items()}
    parts_of = {tagset: most for (_, tagset), most in rule._balanced({0: sets}, {0: size}, 0.7).items()}
    assert sum(parts_of.values()) == size and len(parts_of) == 6  # en fable, en news, en, de, fr, xx
    expected, used, missed = [], dict.fromkeys(parts_of, 0), dict.fromkeys(parts_of, 0)
    for entry in depot_api.listing(built.depot.address, snapshot["id"]):
        tagset = tuple(sorted(entry["tags"]))
        if entry["kind"] != "plain":
            continue
        most = parts_of[tagset]
        if most - used[tagset] <= most // 1000 or missed[tagset] >= 1000:
            continue
        if used[tagset] + entry["bytes"] > most:
            missed[tagset] += 1
            continue
        expected.append((entry["id"], entry["piece"]))
        used[tagset], missed[tagset] = used[tagset] + entry["bytes"], 0
    assert [(row["id"], row["piece"]) for row in rows] == expected
    assert size * 0.99 <= sum(row["bytes"] for row in rows) <= size


def test_the_alpha_a_request_names_balances_the_languages_closer_the_smaller_it_is(built, tmp_path):
    built.snapshot("v", texts())
    held = {}
    for alpha in (1.0, 0.0):
        _, rows = sample(built, "v", settings_of([], SAMPLE // 3, alpha=alpha))
        held[alpha] = {tag: sum(row["bytes"] for row in rows if tag in row["tags"]) for tag in WORDS}
    # alpha 1: each language its natural share, en the most; alpha 0: en, de, fr and xx (the root's four
    # children) a quarter each, xx giving all it has and the others sharing the rest
    assert held[1.0]["en"] > held[1.0]["de"] > held[1.0]["fr"]
    assert held[0.0]["en"] < held[1.0]["en"] and held[0.0]["fr"] > held[1.0]["fr"]
    assert held[0.0]["de"] == pytest.approx(held[0.0]["en"], rel=0.05)
    assert held[0.0]["fr"] == pytest.approx(held[0.0]["en"], rel=0.05)


@pytest.mark.parametrize("settings, why", [({"vocab_size": None}, "has a vocab_size"),
                                           ({"merges": 3}, "no setting merges")])
def test_a_request_without_the_vocabularys_size_or_with_a_setting_it_does_not_take_fails(built, tmp_path, settings, why):
    asking = request(built, "d", [("en", 1.0)])
    asking["settings"] = {**asking["settings"], **settings}
    where = {"depot": built.depot.address, "dock": (tmp_path / "dock").as_uri()}
    done = api.wait(api.request(asking, **where)["id"])  # the job refuses its settings
    assert done["state"] == "failed" and re.search(f"ValueError: .*{why}", done["problem"]), done["problem"]

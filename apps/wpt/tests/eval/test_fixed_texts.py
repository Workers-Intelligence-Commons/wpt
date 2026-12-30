import json

import pytest

from wpt_services import dock as dock_api
from wpt_model import load_tokenizer
from wpt_tokenizer import Tokenizer
from wpt.eval import NotMeasured, held_out, main, open_context
from wpt.eval.evals.fixed_depot_texts import CLEAN_FROM, PUBLIC_DEPOT, check_unread


def result(folder, name) -> dict:
    return json.loads((folder / "evals" / f"{name}.json").read_text())


def rows_of(trained, name) -> list[dict]:
    """The rows of the test repository's fixed texts name, file by file in name order."""
    folder = trained.folder.parent / "data" / "eval-texts" / name
    return [json.loads(line) for path in sorted(folder.glob("*.jsonl"))
            for line in path.read_text(encoding="utf-8").split("\n") if line]


def on_public_depot(change):
    def change_data(provenance):
        provenance["data"] |= {"depot": PUBLIC_DEPOT, "change": change}
    return change_data


def changed(trained, change):
    path = trained.folder / "provenance.json"
    provenance = json.loads(path.read_text())
    change(provenance)
    path.write_text(json.dumps(provenance))


def test_the_written_fixed_texts_are_read_whole_each_text_from_its_start(trained, fixed_texts):
    main(["--battery", "pretraining", str(trained.folder), "fixed_written_texts"])
    record = result(trained.folder, "fixed_written_texts")
    rows = rows_of(trained, "written")
    tokenizer = Tokenizer.from_bytes(load_tokenizer(trained.folder))
    data, scores = record["data"], {one["name"]: one for one in record["scores"]}
    # every byte of every text, and each text's tokens with the END that closes it
    assert data["texts"] == 3 and data["bytes"] == sum(len(one["text"].encode()) for one in rows)
    # the report compares it between models of other corpora and other vocabularies (test_report)
    assert record["across_corpora"] is True and record["across_vocabularies"] is True
    assert data["tokens"] == sum(len(tokenizer.encode(one["text"].encode())) + 1 for one in rows)
    whole = scores["bits_per_byte"]
    assert {key: bytes_ for key, (_, bytes_) in whole["items"].items()} == {
        f"text:{one['id']}": len(one["text"].encode()) for one in rows}
    assert whole["value"] > 0 and whole["error"] is not None and not whole["diagnostic"]
    assert whole["chance"] == pytest.approx(data["tokens"] * 9.119 / data["bytes"], rel=1e-3)  # log2(556)
    # the language is the file's, beside the kind; a diagnostic of one text is that text's figure
    assert {name for name in scores if name != "bits_per_byte"} == {
        "bits_per_byte.language.en", "bits_per_byte.language.zh", "bits_per_byte.kind.letter",
        "bits_per_byte.kind.story"}
    assert scores["bits_per_byte.language.zh"]["items"] == {"text:zh-0001": whole["items"]["text:zh-0001"]}
    assert all(one["diagnostic"] for name, one in scores.items() if name != "bits_per_byte")
    # each text is read from its start: alone in its set, it gives the same figure
    zh = next(one for one in rows if one["id"] == "zh-0001")
    fixed_texts(trained.folder.parent, {"written": {"zh.jsonl": [zh]}})
    main(["--battery", "pretraining", str(trained.folder), "fixed_written_texts"])
    alone = {one["name"]: one for one in result(trained.folder, "fixed_written_texts")["scores"]}["bits_per_byte"]
    assert alone["items"]["text:zh-0001"] == pytest.approx(whole["items"]["text:zh-0001"])


def test_the_fixed_texts_count_bits_per_byte_as_bits_per_byte_does(trained, fixed_texts):
    # the held-out part's texts written as a set of fixed texts: the same texts read the same way give the figure
    # bits_per_byte gives on them (all of them lie in its one chunk)
    found = held_out.texts(open_context(trained.folder, dock_api.url()))
    tokenizer = Tokenizer.from_bytes(load_tokenizer(trained.folder))
    written = [{"id": f"en-{number:04}", "language": "English", "kind": "story", "title": "",
                "text": tokenizer.decode([int(one) for one in text.tokens[:-1]]).decode("utf-8")}
               for number, text in enumerate(found.texts, start=1)]
    fixed_texts(trained.folder.parent, {"written": {"en.jsonl": written}})
    main(["--battery", "pretraining", str(trained.folder), "bits_per_byte", "fixed_written_texts"])
    expected = result(trained.folder, "bits_per_byte")["data"]
    data = result(trained.folder, "fixed_written_texts")["data"]
    assert (data["texts"], data["bytes"], data["tokens"]) == (expected["texts"], expected["bytes"], expected["tokens"])
    assert data["figures"]["bits_per_byte"] == pytest.approx(expected["figures"]["bits_per_byte"], rel=1e-6)


def test_the_depot_s_fixed_texts_are_read_unless_the_model_s_snapshot_may_hold_them(trained):
    changed(trained, on_public_depot(CLEAN_FROM - 1))
    # named with another test, the one that cannot measure the model does not keep the other from running nor the
    # report from being written; the run still ends in an error that names it
    with pytest.raises(SystemExit, match=f"EvalError: .*named but not measured: fixed_depot_texts: the model learned "
                                         f"plain text from a snapshot at change {CLEAN_FROM - 1} of {PUBLIC_DEPOT}"):
        main(["--battery", "pretraining", str(trained.folder), "fixed_depot_texts", "fixed_written_texts"])
    assert result(trained.folder, "fixed_depot_texts")["data"]["measured"] is False
    assert result(trained.folder, "fixed_written_texts")["scores"]
    assert (trained.folder / "evals" / "report" / "report.md").exists()
    changed(trained, on_public_depot(CLEAN_FROM))
    main(["--battery", "pretraining", str(trained.folder), "fixed_depot_texts"])
    record = result(trained.folder, "fixed_depot_texts")
    rows = rows_of(trained, "depot")
    texts = [one for one in rows if "text" in one and "domain" in one]  # licenses.jsonl holds no text to read
    scores = {one["name"]: one for one in record["scores"]}
    assert record["data"]["texts"] == 3 and record["data"]["bytes"] == sum(len(one["text"].encode()) for one in texts)
    assert set(scores["bits_per_byte"]["items"]) == {f"text:{one['id']}" for one in texts}
    assert set(scores["bits_per_byte.domain.books"]["items"]) == {"text:wic-1", "text:wic-3"}
    assert set(scores["bits_per_byte.language.fr"]["items"]) == {"text:wic-3"}


def provenance(depot=PUBLIC_DEPOT, change=CLEAN_FROM, plain=100, start=None) -> dict:
    """A provenance whose order's data section names that depot and change, that learned plain tokens, from the
    start model start's provenance when given."""
    found = {"data": {"depot": depot, "snapshot": "s", "change": change, "digest": "d"}, "learned": {"plain": plain},
             "steps": []}
    if start is not None:
        found["start"] = {"model": "pocket", "sha256": "p" * 64, "provenance": start}
    return found


@pytest.mark.parametrize("given, reason", [
    (provenance(change=CLEAN_FROM - 1), f"the model learned plain text from a snapshot at change {CLEAN_FROM - 1}"),
    ({"corpus": {"id": "c", "dataset": "t", "depot": "fox"}, "learned": {"plain": 1}, "steps": []},
     "a corpus made before snapshots"),
    # a fine-tuning on a recent snapshot of a start that read an old one
    (provenance(start=provenance(change=1)), "its start model pocket learned plain text from a snapshot at change 1"),
])
def test_a_model_that_may_have_read_the_depot_s_fixed_texts_is_not_measured_on_them(given, reason):
    with pytest.raises(NotMeasured, match=reason):
        check_unread(given)


@pytest.mark.parametrize("given", [
    provenance(),
    provenance(change=CLEAN_FROM + 1000),
    # another depot's changes say nothing of the public depot's refusals: measured without a check
    provenance(depot="fox", change=1),
    # a fine-tuning on conversations of an old snapshot, from a start that read a recent one: it read no plain text
    provenance(change=1, plain=0, start=provenance()),
])
def test_a_model_whose_snapshots_are_not_known_to_hold_the_depot_s_fixed_texts_is_measured(given):
    check_unread(given)

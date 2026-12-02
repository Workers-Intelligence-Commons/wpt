"""The noise jobs (wpt_corpus.noise_job) run over the exchange, against a
stand-in of the freight's side (freight_stand_in): what the delivery holds,
and the summary of several deliveries."""

import json

import pytest
from freight_stand_in import Failed, Snapshot, run

from wpt_corpus import jobs
from wpt_corpus.noise_job import COUNTS, PASSAGES, SUMMARY, TABLE, bounds

PMC = "Cells grow \\[[@B5],[@B6]\\] fast.\n\n1. Introduction {#sec1}\n\nCO~2~ rises.\n"
WIKI = "| a |  |\n|  |  |\n\nRead [the facts](<https://www.example.org/x>).\n"
CLEAN = "The river runs north and the hills stand still.\n"


def snapshot() -> Snapshot:
    """Three plain texts, a long one in two pieces whose second holds an IRC nick change, and a conversation."""
    long_text = CLEAN * 2 + "=== a is now known as b\n"
    return Snapshot([
        {"id": "d-0", "kind": "plain", "tags": ["research-paper"], "content": PMC},
        {"id": "d-1", "kind": "plain", "tags": ["encyclopedia", "en"], "content": WIKI},
        {"id": "d-2", "kind": "plain", "tags": ["en"], "content": CLEAN},
        {"id": "d-3", "kind": "plain", "tags": ["ubuntu-irc"], "content": long_text,
         "pieces": [len(CLEAN), len(long_text) - len(CLEAN)]},
        {"id": "d-4", "kind": "conversation", "content": json.dumps({"messages": []})}])


def lines(data: bytes) -> list[dict]:
    return [json.loads(one) for one in data.decode("utf-8").splitlines()]


def test_the_noise_job_counts_each_plain_text_and_piece_and_writes_the_passages_to_cut():
    done = run(jobs.noise_job, snapshot(), {})
    files, result = done["files"], done["result"]
    assert sorted(files) == sorted([COUNTS, PASSAGES, SUMMARY, TABLE])
    counted = lines(files[COUNTS])
    assert [(one["id"], one["piece"]) for one in counted] == [("d-0", None), ("d-1", None), ("d-2", None),
                                                               ("d-3", 0), ("d-3", 1)]
    by = {(one["id"], one["piece"]): one for one in counted}
    assert by["d-2", None]["noise"] == by["d-2", None]["cut"] == 0
    assert set(by["d-0", None]["rules"]) >= {"pmc-citation", "pandoc-anchor", "pandoc-subscript"}
    assert by["d-0", None]["rules"]["pmc-citation"] == [1, len(" \\[[@B5],[@B6]\\]")]
    assert by["d-3", 1]["rules"]["irc-nick-change"] == [1, len("=== a is now known as b\n")]
    # a passage is named by its text, revision and piece, its places counted from that piece's start
    cut = lines(files[PASSAGES])
    assert {(one["id"], one["piece"]) for one in cut} == {("d-0", None), ("d-1", None), ("d-3", 1)}
    contents = {(one["id"], one["piece"]): snapshot().content(one["id"], one["piece"]).decode() for one in cut}
    for one in cut:
        assert one["revision"] == 1
        for rule, start, end in one["passages"]:
            assert by[one["id"], one["piece"]]["rules"][rule][0] >= 1
            assert contents[one["id"], one["piece"]][start:end]
    pandoc = [contents["d-0", None][start:end] for rule, start, end in cut[0]["passages"] if rule == "pandoc-anchor"]
    assert pandoc == [" {#sec1}"]
    assert not any(rule == "pandoc-subscript" for line in cut for rule, _, _ in line["passages"])  # counted only
    assert result["texts"] == 3 and result["long_texts"] == 1 and result["items"] == 1
    assert result["characters"] == sum(one["characters"] for one in counted)


def test_the_summary_counts_a_long_text_once_and_says_each_rule_by_tag():
    done = run(jobs.noise_job, snapshot(), {})
    summary = json.loads(done["files"][SUMMARY])
    every = summary["summary"]["(all)"]
    assert (every["texts"], every["pieced"]) == (3, ["d-3"])
    assert every["rules"]["irc-nick-change"]["pieced"] == ["d-3"]
    assert summary["summary"]["research-paper"]["rules"]["pmc-citation"]["texts"] == 1
    table = done["files"][TABLE].decode()
    assert "| pmc-citation | cut | 1 | 4 |" in table
    assert "| research-paper | pmc-citation | cut | 1 | 1 |" in table


def test_the_summary_job_adds_up_slices_as_one_run_would():
    whole = run(jobs.noise_job, snapshot(), {})["files"][SUMMARY]
    first, second = (Snapshot([one for one in snapshot().texts.values() if one["id"] in chosen])
                     for chosen in ({"d-0", "d-3"}, {"d-1", "d-2", "d-3", "d-4"}))
    halves = {name: {SUMMARY: run(jobs.noise_job, held, {})["files"][SUMMARY]}
              for name, held in (("a", first), ("b", second))}
    added = run(jobs.summary_job, Snapshot([]), {}, halves)
    merged = json.loads(added["files"][SUMMARY])["summary"]["(all)"]
    one = json.loads(whole)["summary"]["(all)"]
    # d-3's two pieces were read in both halves: the long text counts once, its characters twice
    assert (merged["texts"], merged["pieced"]) == (one["texts"], one["pieced"])
    assert merged["rules"]["pmc-citation"] == one["rules"]["pmc-citation"]
    assert added["result"]["inputs"] == ["a", "b"]


def test_the_summary_job_refuses_no_input_and_an_input_of_other_rules():
    with pytest.raises(Failed, match="names none"):
        run(jobs.summary_job, Snapshot([]), {})
    other = {"x": {SUMMARY: json.dumps({"rules": [{"name": "old", "action": "cut"}], "summary": {}}).encode()}}
    with pytest.raises(Failed, match="other rules"):
        run(jobs.summary_job, Snapshot([]), {}, other)


@pytest.mark.parametrize("chosen", [[0.5, 0.5], [-0.1, 1], [0, 2], "all", [0, True]])
def test_a_slice_is_a_part_of_zero_to_one(chosen):
    with pytest.raises(ValueError, match="a slice is"):
        bounds(chosen)
    with pytest.raises(Failed, match="a slice is"):
        run(jobs.noise_job, snapshot(), {"slice": chosen})


def test_slices_cut_the_keys_into_parts_that_touch():
    assert bounds([0, 1]) == (-(1 << 63), 1 << 63)
    assert bounds([0, 0.5])[1] == bounds([0.5, 1])[0] == 0

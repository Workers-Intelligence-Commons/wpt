"""wpt noise run by the real freight (its queue, its sandbox and the jobs
of wpt_corpus.noise_job) on a small depot: slices that read every plain
text once between them, the summary of them all, and the same command run
again finding every delivery on the dock."""

import json

import pytest

from depot import NewText
from dock import api as dock_api
from freight import api
from freight import sandbox as sandboxes
from wpt.noise import main as noise
from wpt_corpus.noise_job import COUNTS, PASSAGES, SUMMARY

TEXTS = [
    "Cells grow \\[[@B5],[@B6]\\] fast.\n\n1. Introduction {#sec1}\n\nCO~2~ rises.\n",
    "| a |  |\n|  |  |\n\nRead [the facts](<https://www.example.org/x>).\n",
    "[22:01] <ann> hi\n=== ann is now known as ann_away\n",
    "[Federal Register Volume 85, Number 158 (Friday, August 14, 2020)]\n[Rules and Regulations]\n\nText.\n",
    "The rose\\\nis red\\\n\n```\nx  =   1   \n```\n",
] + [f"Plain words, number {n}, and nothing else.\n" for n in range(7)]


def _file(dock: str, note: dict, path: str) -> bytes:
    (one,) = [one for one in note["files"] if one["path"] == path]
    return dock_api.fetch(dock, one["key"], one["sha256"])


@pytest.fixture
def depot(make_depot, me, tmp_path, monkeypatch):
    """A depot whose one snapshot holds TEXTS and a conversation, and the settings DEPOT, DOCK and FREIGHT_HOME."""
    try:
        sandboxes.check(sandboxes.chosen(sandboxes.BWRAP))
        monkeypatch.setenv("FREIGHT_SANDBOX", sandboxes.BWRAP)
    except sandboxes.SandboxUnavailable:
        monkeypatch.setenv("FREIGHT_SANDBOX", sandboxes.NONE)
    made = make_depot()
    conversation = json.dumps({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]},
                                            {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}]})
    added = made.add([NewText(text=one, licenses=("CC0-1.0",), tags=("en",)) for one in TEXTS]
                     + [NewText(kind="conversation", content=conversation, licenses=("CC0-1.0",))], me)
    made.decide("admitted", f"id IN ({', '.join(repr(one) for one in added)})", me)
    snapshot = made.create_snapshot()
    monkeypatch.setenv("DEPOT", made.address)
    monkeypatch.setenv("DOCK", (tmp_path / "dock").as_uri())
    monkeypatch.setenv("FREIGHT_HOME", str(tmp_path / "freight"))
    return snapshot["name"], (tmp_path / "dock").as_uri()


def test_wpt_noise_reads_every_plain_text_once_in_its_slices_and_sums_them_up(depot, capsys):
    name, dock = depot
    assert noise([name, "--slices", "3"]) == 0
    table = capsys.readouterr().out
    assert "# Noise found" in table and "| pmc-citation | cut | 1 | 12 |" in table
    notes = api.deliveries_on(dock=dock)
    slices = [one for one in notes if "slice" in one["result"]]
    (summary,) = [one for one in notes if "inputs" in one["result"]]
    assert sorted(one["result"]["slice"] for one in slices) == [[0, 1 / 3], [1 / 3, 2 / 3], [2 / 3, 1]]
    counted = [line for one in slices for line in _file(dock, one, COUNTS).decode().splitlines()]
    assert len(counted) == len({json.loads(line)["id"] for line in counted}) == len(TEXTS)
    assert sum(one["result"]["items"] for one in slices) == 1
    cut = [json.loads(line) for one in slices
           for line in _file(dock, one, PASSAGES).decode().splitlines()]
    rules = {rule for line in cut for rule, _, _ in line["passages"]}
    assert {"pmc-citation", "pandoc-anchor", "empty-table-row", "link-target", "irc-nick-change",
            "federal-register-header", "line-end-backslash"} <= rules
    assert "trailing-space" not in rules and "table-padding" not in rules  # the code block is left whole
    assert summary["inputs"] == {f"slice-{at:05d}": one["key"] for at, one in
                                 enumerate(sorted(slices, key=lambda one: one["result"]["slice"]))}
    every = json.loads(_file(dock, summary, SUMMARY))["summary"]["(all)"]
    assert every["texts"] == len(TEXTS)
    # the same command again finds every delivery on the dock and makes none
    assert noise([name, "--slices", "3"]) == 0
    again = capsys.readouterr().out
    assert again[again.index("# Noise found"):] == table[table.index("# Noise found"):]
    assert len(api.deliveries_on(dock=dock)) == len(notes)


def test_wpt_noise_on_a_part_reads_a_sample(depot, capsys):
    name, dock = depot
    assert noise([name, "--part", "0.5"]) == 0
    (note,) = api.deliveries_on(dock=dock)
    assert note["result"]["slice"] == [0, 0.5]
    assert note["result"]["texts"] < len(TEXTS)

"""wpt noise run by the real freight (its queue, its sandbox and the jobs
of wpt_corpus.noise_job) on a snapshot named by its name, or the depot's
latest: slices that read every plain text once between them, the summary
of them all, and the same command run again finding every delivery on the
dock."""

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
]
STORIES = 16  # the plain texts of the built fixture's snapshot


def _file(dock: str, note: dict, path: str) -> bytes:
    (one,) = [one for one in note["files"] if one["path"] == path]
    return dock_api.fetch(dock, one["key"], one["sha256"])


@pytest.fixture
def noisy(built, tmp_path, monkeypatch):
    """The name of a snapshot, the depot's latest, that holds the fixture's stories, TEXTS and a conversation, and
    the dock; the freight's home and sandbox set."""
    try:
        sandboxes.check(sandboxes.chosen(sandboxes.BWRAP))
        monkeypatch.setenv("FREIGHT_SANDBOX", sandboxes.BWRAP)
    except sandboxes.SandboxUnavailable:
        monkeypatch.setenv("FREIGHT_SANDBOX", sandboxes.NONE)
    monkeypatch.setenv("FREIGHT_HOME", str(tmp_path / "freight"))
    conversation = json.dumps({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]},
                                            {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}]})
    built.snapshot("noisy", [NewText(text=one) for one in TEXTS] + [NewText(kind="conversation", content=conversation)])
    return built.names["noisy"], built.dock


def test_wpt_noise_reads_every_plain_text_once_in_its_slices_and_sums_them_up(noisy, capsys):
    name, dock = noisy
    texts = STORIES + len(TEXTS)
    before = len(api.deliveries_on(dock=dock))
    assert noise([name, "--slices", "3"]) == 0
    table = capsys.readouterr().out
    assert "# Noise found" in table and f"| pmc-citation | cut | 1 | {texts} |" in table
    notes = api.deliveries_on(dock=dock)
    slices = [one for one in notes if "slice" in one["result"]]
    (summary,) = [one for one in notes if "inputs" in one["result"]]
    assert sorted(one["result"]["slice"] for one in slices) == [[0, 1 / 3], [1 / 3, 2 / 3], [2 / 3, 1]]
    counted = [line for one in slices for line in _file(dock, one, COUNTS).decode().splitlines()]
    assert len(counted) == len({json.loads(line)["id"] for line in counted}) == texts
    assert sum(one["result"]["items"] for one in slices) == 1
    cut = [json.loads(line) for one in slices for line in _file(dock, one, PASSAGES).decode().splitlines()]
    rules = {rule for line in cut for rule, _, _ in line["passages"]}
    assert {"pmc-citation", "pandoc-anchor", "empty-table-row", "link-target", "irc-nick-change",
            "federal-register-header", "line-end-backslash"} <= rules
    (verse,) = [{rule for rule, _, _ in line["passages"]} for line in cut
                if any(rule == "line-end-backslash" for rule, _, _ in line["passages"])]
    assert "trailing-space" not in verse and "table-padding" not in verse  # its code block is left whole
    assert summary["inputs"] == {f"slice-{at:05d}": one["key"] for at, one in
                                 enumerate(sorted(slices, key=lambda one: one["result"]["slice"]))}
    every = json.loads(_file(dock, summary, SUMMARY))["summary"]["(all)"]
    assert every["texts"] == texts
    # the same command again finds every delivery on the dock and makes none
    assert noise([name, "--slices", "3"]) == 0
    again = capsys.readouterr().out
    assert again[again.index("# Noise found"):] == table[table.index("# Noise found"):]
    assert len(api.deliveries_on(dock=dock)) == len(notes) == before + 4


def test_wpt_noise_without_a_name_reads_a_sample_of_the_latest_snapshot(noisy):
    name, dock = noisy
    before = {one["key"] for one in api.deliveries_on(dock=dock)}
    assert noise(["--part", "0.5"]) == 0  # no name: the depot's latest snapshot
    (note,) = [one for one in api.deliveries_on(dock=dock) if one["key"] not in before]
    assert note["snapshot"]["name"] == name
    assert note["result"]["slice"] == [0, 0.5]
    assert note["result"]["texts"] < STORIES + len(TEXTS)

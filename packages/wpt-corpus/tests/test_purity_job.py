"""The purity job (wpt_corpus.purity_job) run over the exchange, against a
stand-in of the freight's side (freight_stand_in): what the delivery holds."""

import json

import freight_stand_in
import pytest
from freight_stand_in import Failed, Snapshot, run

from wpt_corpus import jobs, purity_job, slices
from wpt_corpus.purity.samples import PER, Samples
from wpt_corpus.purity.slice import genre
from wpt_corpus.purity_job import BACK, COUNTS, HISTORY, LOCATIONS, PASSAGES, SAMPLES, SIGNATURES, SUMMARY, bounds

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


def test_the_purity_job_counts_each_plain_text_and_piece_and_writes_the_passages_to_cut():
    done = run(jobs.purity_job, snapshot(), {})
    files, result = done["files"], done["result"]
    assert sorted(files) == sorted([COUNTS, PASSAGES, HISTORY, LOCATIONS, SIGNATURES, SUMMARY, SAMPLES])
    counted = lines(files[COUNTS])
    assert [(one["id"], one["piece"]) for one in counted] == [("d-0", None), ("d-1", None), ("d-2", None),
                                                               ("d-3", 0), ("d-3", 1)]
    by = {(one["id"], one["piece"]): one for one in counted}
    assert by["d-2", None]["noise"] == by["d-2", None]["cut"] == 0
    assert set(by["d-0", None]["rules"]) >= {"pmc-citation", "pandoc-anchor"}
    assert "pandoc-subscript" not in by["d-0", None]["rules"]  # a measure cuts nothing: purity does not read it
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
    assert result["texts"] == 3 and result["long_texts"] == 1 and result["items"] == 1
    assert result["characters"] == sum(one["characters"] for one in counted)


def test_the_summary_counts_a_long_text_once_and_says_each_rule_by_tag():
    done = run(jobs.purity_job, snapshot(), {})
    summary = json.loads(done["files"][SUMMARY])
    every = summary["noise"]["(all)"]
    assert (every["texts"], every["pieced"]) == (3, ["d-3"])
    assert every["rules"]["irc-nick-change"]["pieced"] == ["d-3"]
    assert summary["noise"]["research-paper"]["rules"]["pmc-citation"]["texts"] == 1


@pytest.mark.parametrize("chosen", [[0.5, 0.5], [-0.1, 1], [0, 2], "all", [0, True]])
def test_a_slice_is_a_part_of_zero_to_one(chosen):
    with pytest.raises(ValueError, match="a slice is"):
        bounds(chosen)
    with pytest.raises(Failed, match="a slice is"):
        run(jobs.purity_job, snapshot(), {"slice": chosen})


def test_slices_cut_the_keys_into_parts_that_touch():
    assert bounds([0, 1]) == (-(1 << 63), 1 << 63)
    assert bounds([0, 0.5])[1] == bounds([0.5, 1])[0] == 0


class Spread(Snapshot):
    """Texts whose export keys spread evenly over the whole range, the listing going on after a place as the
    depot's does; listed counts the entries its answers gave."""

    def __init__(self, count: int):
        super().__init__([{"id": f"d-{n}", "kind": "plain", "content": CLEAN} for n in range(count)])
        for n, entry in enumerate(self.entries):
            entry["key"] = str(-(1 << 63) + (2 * n + 1) * (1 << 63) // count)
        self.listed = 0

    def answer(self, call: str, args: dict) -> tuple:
        if call != "listing":
            return super().answer(call, args)
        place = args["after"]
        start = 0 if place is None else sum((int(one["key"]), one["owner"], one["number"], -1)
                                            <= (int(place[0]), *place[1:]) for one in self.entries)
        page = self.entries[start:start + args["limit"]]
        self.listed += len(page)
        last = page[-1] if start + len(page) < len(self.entries) else None
        return {"entries": page,
                "after": None if last is None else [last["key"], last["owner"], last["number"], -1]}, None


def test_a_slice_lists_few_entries_past_its_end():
    """The listing goes on page after page from the slice's start: its pages ask for about the entries the slice
    holds, not for as many as a page may hold."""
    held = Spread(2000)
    result = run(jobs.purity_job, held, {"slice": [0.25, 0.5]})["result"]
    assert result["texts"] == 500
    assert held.listed <= 500 + 100

# A repository held as one long text, cut into pieces where no file begins: in the shape of the pieces of the run on
# a sample of the depot that began in the middle of a `.git/history/<sha>` file.
HEAD = ("=== README.md\nA parser.\n=== .git/history/0a1b2c3d\n"
        "From 0a1b2c3daaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa Mon Sep 17 00:00:00 2001\n"
        "From: A Writer <writer@example.org>\nDate: Mon, 6 Jan 2020 10:00:00 +0100\n"
        "Subject: [PATCH] Grow the table\n\n")
MESSAGE = "The table grows by one.\n"
PATCH = ("---\n src/parser.c | 2 +-\n 1 file changed\n\ndiff --git a/src/parser.c b/src/parser.c\n"
         "@@ -10,3 +10,3 @@\n")
IN_PATCH = "-    [anon_sym_use_BANG] = ACTIONS(4595),\n+    [anon_sym_use_BANG] = ACTIONS(4596),\n"
MORE_PATCH = "+          {\"s\": [100, 100], \"t\": 120}   \n+ a \\* b  \n"
IN_MESSAGE = "It   needed   room  \n"
REST = "---\n x | 1 +\n\ndiff --git a/x b/x\n+y   =   1\n"


def _repository(pieces: list[str]) -> Snapshot:
    return Snapshot([{"id": "r-0", "kind": "plain", "tags": ["repository"], "content": "".join(pieces),
                      "pieces": [len(one) for one in pieces]}])


def test_a_piece_that_begins_in_a_git_patch_is_read_as_that_patch():
    """Pieces 1 and 2 hold diff lines alone, the `=== .git/history/<sha>` line one or two pieces before: each is
    patch whole, and the rules that leave code alone find nothing in it."""
    done = run(jobs.purity_job, _repository([HEAD + MESSAGE + PATCH, IN_PATCH, MORE_PATCH]), {})
    by = {one["piece"]: one for one in lines(done["files"][COUNTS])}
    assert by[1]["rules"]["git-patch"] == [1, len(IN_PATCH)]
    assert by[2]["rules"]["git-patch"] == [1, len(MORE_PATCH)]
    assert not {"table-padding", "trailing-space", "markdown-escape"} & (set(by[1]["rules"]) | set(by[2]["rules"]))


def test_a_piece_that_begins_in_a_commit_message_keeps_the_message_and_cuts_the_patch():
    done = run(jobs.purity_job, _repository([HEAD + MESSAGE, IN_MESSAGE + REST]), {})
    by = {one["piece"]: one for one in lines(done["files"][COUNTS])}
    assert by[1]["rules"]["git-patch"] == [1, len(REST)]
    assert "table-padding" not in by[1]["rules"]  # the message is a repository's file: code


def test_a_piece_whose_file_begins_too_far_back_is_read_as_code_and_a_book_piece_as_writing():
    far = run(jobs.purity_job, _repository([HEAD + MESSAGE + PATCH] + [IN_PATCH] * (BACK + 1)), {})
    last = max(lines(far["files"][COUNTS]), key=lambda one: one["piece"])
    assert last["piece"] == BACK + 1 and not {"git-patch", "table-padding"} & set(last["rules"])
    heads = [one for one in far["calls"]
             if one.get("call") == "content" and one["args"]["span"] == [0, purity_job.HEAD]]
    assert len(heads) == 1  # whether the text is a repository is asked once, whatever how many of its pieces are read
    book = Snapshot([{"id": "b-0", "kind": "plain", "content": CLEAN + IN_MESSAGE,
                      "pieces": [len(CLEAN), len(IN_MESSAGE)]}])
    done = run(jobs.purity_job, book, {})
    assert "table-padding" in lines(done["files"][COUNTS])[1]["rules"]
    assert [one["call"] for one in done["calls"] if one["type"] == "depot"].count("contents") == 1


def test_the_job_asks_the_same_calls_in_the_same_order_on_workers_as_alone(monkeypatch):
    """What a resume needs: the calls do not depend on how many workers there are nor on their pace."""
    monkeypatch.setattr(purity_job, "WORK_BYTES", 100)  # an item a text
    monkeypatch.setattr(slices, "HELD", 2)
    held = Snapshot([{"id": f"d-{n}", "kind": "plain", "content": (PMC, WIKI, CLEAN)[n % 3] * (1 + n)}
                     for n in range(12)])
    alone = run(jobs.purity_job, held, {})
    start = freight_stand_in._start
    monkeypatch.setattr(freight_stand_in, "_start", lambda *given: {**start(*given), "threads": 3})
    workers = run(jobs.purity_job, held, {})
    assert workers["calls"] == alone["calls"] and workers["files"] == alone["files"]
    appended = [one["path"] for one in alone["calls"] if one["type"] == "append"]
    # each text's counts, the passages of 8, and where the paragraphs of the 3 long enough lie, with their signatures
    assert [appended.count(name) for name in (COUNTS, PASSAGES, HISTORY, LOCATIONS, SIGNATURES)] == [12, 8, 0, 3, 3]


def test_the_contents_asked_ahead_are_those_asked_one_batch_at_a_time(monkeypatch):
    monkeypatch.setattr(purity_job, "BATCH_TEXTS", 2)
    held = Snapshot([{"id": f"d-{n}", "kind": "plain", "content": (PMC, WIKI, CLEAN)[n % 3] * (1 + n)}
                     for n in range(12)])
    monkeypatch.setattr(purity_job, "BATCHES_AHEAD", 0)
    alone = run(jobs.purity_job, held, {})
    monkeypatch.setattr(purity_job, "BATCHES_AHEAD", 3)
    ahead = run(jobs.purity_job, held, {})
    assert ahead["files"] == alone["files"]
    asked = [one for one in ahead["calls"] if one.get("call") == "contents"]
    assert asked == [one for one in alone["calls"] if one.get("call") == "contents"] and len(asked) == 6


class Sized(Snapshot):
    """A snapshot whose listing says about how many characters a piece holds."""

    def __init__(self, texts: list[dict], length: int | None):
        super().__init__(texts)
        self.length = length

    def answer(self, call: str, args: dict) -> tuple:
        answer, data = super().answer(call, args)
        if call == "listing_size":
            answer = {**answer, "piece_characters": self.length}
        return answer, data


def test_the_openings_read_as_one_span_are_those_the_pieces_read_one_at_a_time_give():
    """A repository cut as the depot cuts one, each piece from the first line that begins at or past a multiple of
    its length: a piece inside a patch, one inside a message, one whose file began too far back. Read as one span
    around each piece, its openings are those of the pieces read one at a time, with no piece read back."""
    length = 200
    big = "=== data/table.csv\n" + "1,2,3,4,5,6,7,8,9,10,11,12,13\n" * (length * (BACK + 2) // 30)
    text = (HEAD + MESSAGE + PATCH + IN_PATCH * 12 + "=== .git/history/1b2c3d4e\nSubject: [PATCH] Grow\n\n"
            + IN_MESSAGE * 30 + REST + big + "=== src/after.c\nint main;\n")
    cuts = [0]
    while (n := len(cuts)) * length < len(text):
        cuts.append(text.find("\n", n * length - 1) + 1 or len(text))
    pieces = [end - start for start, end in zip(cuts, [*cuts[1:], len(text)]) if end > start]
    texts = [{"id": "r-0", "kind": "plain", "tags": ["repository"], "content": text, "pieces": pieces}]
    walked, spanned = (run(jobs.purity_job, Sized(texts, given), {}) for given in (None, length))
    assert spanned["files"] == walked["files"]
    asked = [one["args"].get("span") is not None for one in spanned["calls"] if one.get("call") == "content"]
    assert [one["call"] for one in spanned["calls"] if one["type"] == "depot"].count("contents") == 1
    by = {one["piece"]: one for one in lines(spanned["files"][COUNTS])}
    starts = {n: sum(pieces[:n]) for n in by}
    whole = [n for n, one in by.items() if n and one["rules"].get("git-patch") == [1, one["characters"]]]
    kept = [n for n, one in by.items() if text[starts[n]:].startswith(IN_MESSAGE) and one["rules"].get(
        "git-patch", [0, 0])[1] < one["characters"]]
    far = [n for n in by if text[starts[n]:].startswith("1,2,3") and starts[n] - text.index(big) > (BACK + 1) * length]
    assert whole and kept and far and all(asked)


WORDS = " ".join(f"word{n}" for n in range(40))  # a paragraph long enough to be signed
REPOSITORY = ("=== README.md\n" + WORDS + "\n\n" + WORDS.upper() + "\n"
              "=== .git/history/aaaa\nFrom aaaa Mon Sep 17 00:00:00 2001\nFrom: A <a@example.org>\n"
              "Date: Mon, 6 Jan 2020 10:00:00 +0100\nSubject: [PATCH] Write the readme\n\n" + WORDS + "\n"
              "---\n README.md | 1 +\n\ndiff --git a/README.md b/README.md\n+" + WORDS + "\n"
              "=== .git/history/bbbb\nFrom bbbb Mon Sep 17 00:00:00 2001\n"
              "Date: Tue, 7 Jan 2020 10:00:00 +0100\nSubject: [PATCH] Move\n\n"
              "---\ndiff --git a/old.txt b/new.txt\n-x\n+y\n")


def test_a_repository_says_its_files_and_each_commit_with_its_date_its_files_and_its_patch():
    done = run(jobs.purity_job, Snapshot([{"id": "r-1", "kind": "plain", "tags": ["code"], "content": REPOSITORY}]),
               {})
    (history,) = lines(done["files"][HISTORY])
    assert history["files"] == ["README.md"]
    (first, second) = history["commits"]
    assert first[:3] == ["aaaa", 1578301200, ["README.md"]] and second[:3] == ["bbbb", 1578387600, ["new.txt"]]
    assert REPOSITORY[first[3]:first[4]].startswith("---\n README.md") and REPOSITORY[second[3]:].startswith("---")


def test_the_paragraphs_are_those_left_once_the_rules_cut_and_a_patch_holds_none():
    done = run(jobs.purity_job, Snapshot([{"id": "r-1", "kind": "plain", "tags": ["code"], "content": REPOSITORY}]),
               {})
    (located,) = lines(done["files"][LOCATIONS])
    found = [REPOSITORY[start:end] for start, end in located["spans"]]
    # the readme's two paragraphs, then the first commit's message: none in a patch
    assert found == [WORDS, WORDS.upper(), WORDS] and located["genre"] == "repository"
    assert located["files"] == [[0, 1]]  # the readme's: the repository's last state
    assert len(done["files"][SIGNATURES]) == 3 * 18 * 8
    genres = json.loads(done["files"][SUMMARY])["genres"]
    patches = sum(one[4] - one[3] for one in lines(done["files"][HISTORY])[0]["commits"])
    assert genres["repository"][0] == len(REPOSITORY) and genres["repository"][2] == patches


def test_a_passage_a_rule_cuts_ends_a_paragraph_and_never_lies_in_one():
    text = WORDS + " [[File:x.png|thumb]] " + WORDS.replace("word", "term") + "\n"
    held = Snapshot([{"id": "w-1", "kind": "plain", "tags": ["encyclopedia"], "content": text}])
    done = run(jobs.purity_job, held, {})
    cut = [(start, end) for one in lines(done["files"][PASSAGES]) for _, start, end in one["passages"]]
    spans = [span for one in lines(done["files"][LOCATIONS]) for span in one["spans"]]
    assert all(end <= low or start >= high for start, end in spans for low, high in cut)


def test_the_rules_read_without_the_patches_find_what_they_find_on_the_whole_text_outside_the_patches():
    """Every rule that cuts, read on the whole text, then each passage kept outside the patches: the same passages."""
    from wpt_corpus.noise.regions import Text, merged
    from wpt_corpus.noise.rules import BY_NAME, RULES
    from wpt_corpus.purity.slice import PATCH, WHOLE, found

    noisy = "Line with a trailing space   \n\n\n\n\nAn {#anchor} here.\n"
    commit = ("=== .git/history/c1\nFrom c1 Mon Sep 17 00:00:00 2001\nFrom: A <a@example.org>\n"
              "Date: Mon, 6 Jan 2020 10:00:00 +0000\nSubject: [PATCH] Fix   \n\n" + noisy +
              "---\ndiff --git a/a.txt b/a.txt\n+" + noisy + "\n\n\n\n+more   \n")
    for text in ["=== README.md\n" + noisy + commit + "=== b.txt\n" + noisy, commit + commit, noisy]:
        held = Text(text)
        patches = merged(BY_NAME[PATCH].find(held))
        expected = {}
        for rule in RULES:
            if not rule.cut or rule.genres is not None and "repository" not in rule.genres:
                continue
            spans = rule.find(Text(text))
            if rule.name not in WHOLE:
                spans = [(low, high) for start, end in spans for low, high in _outside(start, end, patches)]
            if spans:
                expected[rule.name] = spans
        assert found(held, "repository") == expected


def test_a_rule_reads_only_the_texts_of_its_genres():
    """A citation's key goes from a paper; the same mark in an encyclopedia's text, an account's name, stays."""
    text = WORDS + " as shown before [@B12].\n"
    held = Snapshot([{"id": "p-1", "kind": "plain", "tags": ["research-paper"], "content": text},
                     {"id": "w-1", "kind": "plain", "tags": ["encyclopedia"], "content": text}])
    done = run(jobs.purity_job, held, {})
    cut = {one["id"]: {name for name, _, _ in one["passages"]} for one in lines(done["files"][PASSAGES])}
    assert "pmc-citation" in cut["p-1"]
    assert "pmc-citation" not in cut.get("w-1", set())


def test_the_genres_a_rule_names_are_genres():
    from wpt_corpus.noise.rules import RULES
    from wpt_corpus.purity.slice import GENRES

    assert {name for rule in RULES for name in rule.genres or ()} <= set(GENRES)


def _outside(start: int, end: int, patches: list) -> list:
    parts = []
    for low, high in patches:
        if low > start:
            parts.append((start, min(end, low)))
        start = max(start, high)
        if start >= end:
            return [part for part in parts if part[0] < part[1]]
    return [part for part in [*parts, (start, end)] if part[0] < part[1]]


def test_a_diff_line_says_its_file_when_the_path_holds_spaces_or_git_quotes_it():
    from wpt_corpus.purity.history import diffs
    text = ("diff --git a/src/x.py b/src/x.py\n"
            "diff --git a/Program Files/a b.js b/Program Files/a b.js\n"
            'diff --git "a/caf\\303\\251.md" "b/caf\\303\\251.md"\n'
            "diff --git a/old.py b/new.py\n"
            " diff --git a/not/a/line b/not/a/line\n")
    assert [path for path, _ in diffs(text, 0, len(text))] == ["src/x.py", "Program Files/a b.js", "café.md", "new.py"]


def test_the_samples_draw_of_each_rule_and_genre_passages_it_found_with_the_text_around_them():
    files = run(jobs.purity_job, snapshot(), {})["files"]
    drawn = {(one["rule"], one["genre"]): one for one in lines(files[SAMPLES])}
    counted = lines(files[COUNTS])
    by_genre = {}
    for one in counted:
        for rule, (passages, _) in one["rules"].items():
            by_genre[rule, genre(one["tags"])] = by_genre.get((rule, genre(one["tags"])), 0) + passages
    assert {key: one["passages"] for key, one in drawn.items()} == {key: count for key, count in by_genre.items()
                                                                    if key in drawn}
    assert ("pmc-citation", "research-paper") in drawn and ("irc-nick-change", "other") in drawn
    for one in drawn.values():
        for sample in one["samples"]:
            content = snapshot().content(sample["id"], sample["piece"]).decode()
            assert content[sample["start"]:sample["end"]] == sample["passage"]
            assert content[:sample["start"]].endswith(sample["before"])
            assert content[sample["end"]:].startswith(sample["after"])


def _passages(count: int) -> list:
    return [({"id": f"d-{at}", "revision": 1, "piece": None}, "x . y , z", {"tokenised-punctuation": [(1, 2), (5, 6)]})
            for at in range(count)]


def test_a_draw_keeps_the_least_keys_so_draws_merged_in_any_order_are_the_draw_of_the_whole():
    every = _passages(40)
    whole = Samples()
    for entry, text, spans in every:
        whole.add(entry, "other", text, spans, [])
    parts = []
    for half in (every[25:], every[:25]):
        part = Samples()
        for entry, text, spans in half:
            part.add(entry, "other", text, spans, [])
        parts.append(part.state())
    merged = Samples()
    for one in parts:
        merged.merge(one)
    assert merged.state() == whole.state()
    (line,) = whole.state()
    assert line["passages"] == 80 and len(line["samples"]) == PER
    assert [one["key"] for one in line["samples"]] == sorted(one["key"] for one in line["samples"])
    assert "## tokenised-punctuation / other: 80 passages" in whole.markdown()

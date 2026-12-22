"""The purity jobs (wpt_corpus.purity_job, purity_groups_job) run over the
exchange, against a stand-in of the freight's side (freight_stand_in):
the paragraphs of each slice, the groups their deliveries make, the
commits each repository keeps whole, and what each text loses. Every
text is made up here. The expected similarities are measured by this
file's own reading of the rule (words, shingles, Jaccard), never by the
job's code."""

import json
import random
import re

import pytest
from freight_stand_in import Failed, Snapshot, run

from wpt_corpus import purity_groups_job, purity_job, jobs
from wpt_corpus.duplicates import groups as grouping
from wpt_corpus.purity import commits as kept_commits
from wpt_corpus.purity.openings import Openings
from wpt_corpus.duplicates.paragraphs import MIN_WORDS, RUN_WORDS, SHINGLE, THRESHOLD
from wpt_corpus.purity_groups_job import MEMBERS, PAIRS, REMOVE, SAMPLES_TABLE, TABLE
from wpt_corpus.purity_job import LOCATIONS, SIGNATURES, SUMMARY

WORDS = [f"{a}{b}" for a in ("ka", "lo", "mi", "nu", "po", "ra", "si", "tu") for b in
         ("bel", "cor", "dan", "fin", "gal", "hem", "jor", "kel", "lum", "mor")]


def _paragraph(seed: int, words: int = 60) -> str:
    chosen = random.Random(seed)
    return " ".join(chosen.choice(WORDS) for _ in range(words)) + "."


def _changed(text: str, seed: int, count: int) -> str:
    """text with count of its words replaced."""
    words, chosen = text.split(" "), random.Random(seed)
    for at in chosen.sample(range(len(words) - 1), count):
        words[at] = "zz" + chosen.choice(WORDS)
    return " ".join(words)


def _shingles(text: str) -> set:
    words = [one.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"))
             for one in re.findall(r"[0-9A-Za-z\u0080-\U0010ffff]+", text)]
    return {tuple(words[at:at + SHINGLE]) for at in range(len(words) - SHINGLE + 1)}


def _jaccard(first: str, second: str) -> float:
    one, two = _shingles(first), _shingles(second)
    return len(one & two) / len(one | two)


def lines(data: bytes) -> list[dict]:
    return [json.loads(one) for one in data.decode("utf-8").splitlines()]


BASE = _paragraph(1)
NEAR = _changed(BASE, 2, 1)  # one word of sixty changed: about 0.85
FAR = _changed(BASE, 3, 6)  # six changed: well below the threshold
OTHER = _paragraph(4)
SHORT = "A Title Of Few Words"


def _texts() -> list[dict]:
    """Paragraphs with their copies: across texts (BASE, NEAR, and an exact copy in other case and spacing), within
    a text (OTHER twice), one too far (FAR), and short lines."""
    loud = "  ".join(word.upper() for word in BASE.split(" "))
    return [
        {"id": "d-0", "kind": "plain", "content": f"{SHORT}\n\n{BASE}\n\n{OTHER}\n \n{OTHER}\n"},
        {"id": "d-1", "kind": "plain", "content": f"{SHORT}\n\n{NEAR}\n"},
        {"id": "d-2", "kind": "plain", "content": f"{loud}\n\n{FAR}\n"},
        {"id": "d-3", "kind": "plain", "content": _paragraph(5) + "\n\n" + _paragraph(6) + "\n"},
        {"id": "d-4", "kind": "conversation", "content": json.dumps({"messages": []})}]


def _groups(snapshots: list, settings: dict | None = None) -> dict:
    """The groups job's delivery over the paragraphs jobs' deliveries of each snapshot."""
    made = {f"slice-{at}": run(jobs.purity_job, one, settings or {})["files"] for at, one in enumerate(snapshots)}
    return run(jobs.groups_job, Snapshot([one for held in snapshots for one in held.texts.values()]), {}, made)


def _by_group(files: dict, contents: dict) -> dict:
    """{group: [the members' texts, in order of index]}, each member's text cut from its content by its span."""
    found = {}
    for one in lines(files[MEMBERS]):
        found.setdefault(one["group"], []).append(contents[one["id"]][one["start"]:one["end"]])
    return found


def test_a_slice_writes_where_each_kept_paragraph_lies_and_its_signature():
    held = Snapshot(_texts())
    done = run(jobs.purity_job, held, {})
    files = done["files"]
    assert {LOCATIONS, SIGNATURES, SUMMARY} <= set(files)
    located = lines(files[LOCATIONS])
    texts = {one["id"]: one["content"] for one in _texts()}
    spans = [texts[one["id"]][start:end] for one in located for start, end in one["spans"]]
    loud = "  ".join(word.upper() for word in BASE.split(" "))
    assert spans == [BASE, OTHER, OTHER, NEAR, loud, FAR, _paragraph(5), _paragraph(6)]  # no short line
    assert len(files[SIGNATURES]) == len(spans) * 18 * 8
    counts = json.loads(files[SUMMARY])["paragraphs"]
    assert (counts["entries"], counts["paragraphs"], counts["kept"]) == (4, 10, 8)
    assert done["result"]["items"] == 1


def test_the_groups_hold_exact_and_near_copies_across_slices_and_within_a_text_each_pair_checked():
    texts = _texts()
    files = _groups([Snapshot(texts[:2]), Snapshot(texts[2:])])["files"]
    contents = {one["id"]: one["content"] for one in texts}
    groups = sorted(_by_group(files, contents).values())
    loud = "  ".join(word.upper() for word in BASE.split(" "))
    assert groups == sorted([[BASE, NEAR, loud], [OTHER, OTHER]])  # FAR and the others alone
    members = {one["index"]: contents[one["id"]][one["start"]:one["end"]] for one in lines(files[MEMBERS])}
    pairs = lines(files[PAIRS])
    for one in pairs:  # every pair kept is one whose real similarity reaches the threshold
        expected = _jaccard(members[one["first"]], members[one["second"]])
        assert one["similarity"] == pytest.approx(expected, abs=1e-4) and expected >= THRESHOLD
        assert one["exact"] == (expected == 1.0)
    assert sorted((one["exact"], one["similarity"] == 1.0) for one in pairs).count((True, True)) == 2
    counts = json.loads(files[SUMMARY])["counts"]
    assert (counts["groups"], counts["exact_copies"], counts["pairs_within_a_text"]) == (2, 2, 1)
    assert "| groups | 2 |" in files[TABLE].decode()
    assert files[SAMPLES_TABLE].decode().startswith("# Samples")


def test_a_paragraph_of_a_long_text_is_placed_in_its_piece():
    first, second = f"{_paragraph(7)}\n\n", f"{BASE}\n\n{_paragraph(8)}\n"
    long_text = {"id": "d-9", "kind": "plain", "content": first + second, "pieces": [len(first), len(second)]}
    texts = [long_text, {"id": "d-1", "kind": "plain", "content": NEAR + "\n"}]
    files = _groups([Snapshot(texts)])["files"]
    (group,) = {one["group"] for one in lines(files[MEMBERS])}
    found = {(one["id"], one["piece"]): second[one["start"]:one["end"]] if one["piece"] == 1 else NEAR
             for one in lines(files[MEMBERS]) if one["group"] == group}
    assert found == {("d-9", 1): BASE, ("d-1", None): NEAR}


def _words(text: str) -> int:
    return len(re.findall(r"[0-9A-Za-z\u0080-\U0010ffff]+", text))


def test_a_repository_is_cut_at_its_files_and_a_long_block_into_runs_at_line_ends():
    lines = [_paragraph(200 + at, words=10) for at in range(100)]  # a block of 1,000 words, ten a line
    one_line = _paragraph(300, words=1000)  # a line far longer than a run
    content = ("=== src/a.py\n" + "\n".join(lines[:5]) + "\n=== src/b.py\n" + "\n".join(lines[5:10])
               + "\n\n=== ann is now known as ann_away\n" + "\n".join(lines[10:13]) + "\n\n" + "\n".join(lines)
               + "\n\n" + one_line + "\n")
    files = run(jobs.purity_job, Snapshot([{"id": "r", "kind": "plain", "content": content}]), {})["files"]
    spans = [content[start:end] for start, end in lines_of(files)]
    assert spans[0] == "\n".join(lines[:5]) and spans[1] == "\n".join(lines[5:10])  # no file line in either
    # an IRC line is no file's: the rule of nick changes cuts it, and the paragraph after it begins past it
    assert spans[2] == "\n".join(lines[10:13])
    block = [one for one in spans[3:] if "\n" in one or one in lines]
    long_line = spans[3 + len(block):]
    assert len(block) >= 2 and "\n".join(block) == "\n".join(lines)  # runs, each cut at a line end
    assert all(RUN_WORDS // 4 <= _words(one) <= 3 * RUN_WORDS for one in block)
    assert "".join(long_line) == one_line and all(RUN_WORDS // 4 <= _words(one) <= 3 * RUN_WORDS for one in long_line)


def lines_of(files: dict) -> list:
    return [span for one in lines(files[LOCATIONS]) for span in one["spans"]]


def _cut(content: str, settings: dict | None = None) -> list[str]:
    files = run(jobs.purity_job, Snapshot([{"id": "r", "kind": "plain", "content": content}]),
                settings or {})["files"]
    return [content[start:end] for start, end in lines_of(files)]


def test_a_line_added_to_a_long_block_moves_only_the_runs_around_it():
    """The cut is chosen by the lines' words, not by counting: a copy with one line added cuts the same runs,
    but the one or two around the added line."""
    lines = [_paragraph(5000 + at, words=random.Random(at).randint(3, 14)) for at in range(1200)]
    added = lines[:600] + [_paragraph(9999, words=8)] + lines[600:]
    runs, copy_runs = _cut("\n".join(lines) + "\n"), _cut("\n".join(added) + "\n")
    assert len(runs) > 20 and 120 <= sum(map(_words, runs)) / len(runs) <= 280  # about RUN_WORDS on average
    changed = set(copy_runs) - set(runs)
    assert 1 <= len(changed) <= 2 and len(set(runs) - set(copy_runs)) <= 2
    assert _paragraph(9999, words=8) in "\n".join(changed)  # what changed holds the added line


def test_a_word_added_to_a_line_far_longer_than_a_run_moves_only_the_runs_around_it():
    line = _paragraph(8000, words=5000).split(" ")
    added = line[:2500] + ["inserted"] + line[2500:]
    runs, copy_runs = _cut(" ".join(line) + "\n"), _cut(" ".join(added) + "\n")
    assert len(runs) > 10 and all(RUN_WORDS // 4 <= _words(one) <= 3 * RUN_WORDS for one in runs)
    assert 1 <= len(set(copy_runs) - set(runs)) <= 2


def test_a_block_of_one_line_again_and_again_still_gets_runs_of_sane_size():
    for seed in range(6):  # a line that qualifies everywhere, or nowhere
        line = _paragraph(7000 + seed, words=6)
        runs = _cut("\n".join([line] * 500) + "\n")
        assert sum(map(_words, runs)) == 3000 and all(RUN_WORDS // 4 <= _words(one) <= 3 * RUN_WORDS for one in runs)


def test_runs_take_the_words_the_settings_say_and_the_groups_job_compares_only_alike_runs():
    content = "\n".join(_paragraph(400 + at, words=10) for at in range(40)) + "\n"  # 400 words
    held = Snapshot([{"id": "r", "kind": "plain", "content": content}])
    files = run(jobs.purity_job, held, {"run_words": 100})["files"]
    sizes = [_words(content[start:end]) for start, end in lines_of(files)]
    assert len(sizes) >= 2 and sum(sizes) == 400 and all(25 <= one <= 300 for one in sizes)
    with pytest.raises(Failed, match="run_words"):
        run(jobs.purity_job, held, {"run_words": 5})
    other = run(jobs.purity_job, held, {})["files"]
    with pytest.raises(Failed, match="inputs before it"):
        run(jobs.groups_job, held, {}, {"a": files, "b": other})


def _swapped(text: str, place: int, word: str) -> str:
    words = text.split(" ")
    words[place] = word
    return " ".join(words)


def test_a_chain_of_pairs_makes_groups_around_a_centre_not_one_group():
    """A-B-C-D, each near the next, A far from C and D: B, the first of the most partners, is a centre and takes A
    and C, each near it; D's only partner went to B's group, so D is left alone. B's exact copy is at 1 with it."""
    a = _paragraph(60)
    b = _swapped(a, 10, "zzb")
    c = _swapped(b, 30, "zzc")
    d = _swapped(c, 50, "zzd")
    assert min(_jaccard(a, b), _jaccard(b, c), _jaccard(c, d)) >= THRESHOLD > max(_jaccard(a, c), _jaccard(b, d))
    texts = [{"id": f"d-{at}", "kind": "plain", "content": one + "\n"} for at, one in enumerate([a, b, c, d, b])]
    files = _groups([Snapshot(texts)])["files"]
    contents = {one["id"]: one["content"] for one in texts}
    members = lines(files[MEMBERS])
    text_of = {one["index"]: contents[one["id"]][one["start"]:one["end"]] for one in members}
    assert list(_by_group(files, contents).values()) == [[a, b, c, b]]  # in order of index; D alone
    for one in members:  # every member near its centre, at the similarity it says
        assert text_of[one["group"]] == b
        expected = _jaccard(text_of[one["index"]], b)
        assert one["similarity"] == pytest.approx(expected, abs=1e-4) and expected >= THRESHOLD
    counts = json.loads(files[SUMMARY])["counts"]
    assert (counts["groups"], counts["left_alone"], counts["left_alone_characters"]) == (1, 1, len(d))
    assert counts["pairs_across_groups"] == 1  # C-D


def test_centred_groups_are_the_same_whatever_the_pairs_order():
    first = grouping.np.array([1, 2, 3, 3, 7], dtype=grouping.np.uint64)
    second = grouping.np.array([2, 3, 4, 5, 8], dtype=grouping.np.uint64)
    similarity = grouping.np.array([0.9, 0.85, 0.8, 0.95, 0.99])
    copy, head = grouping.np.array([9], dtype=grouping.np.uint64), grouping.np.array([1], dtype=grouping.np.uint64)
    found = grouping.centred(first, second, similarity, copy, head)
    flipped = grouping.centred(second[::-1].copy(), first[::-1].copy(), similarity[::-1].copy(), copy, head)
    assert all(grouping.np.array_equal(one, two) for one, two in zip(found, flipped))
    nodes, centres, near, alone = found
    # 1 (a copy and a partner) and 3 (three partners) weigh 2 and 3: 3 first takes 2, 4, 5; then 1 takes its copy;
    # 7 and 8 tie, 7 the least
    assert dict(zip(nodes.tolist(), centres.tolist())) == {1: 1, 9: 1, 2: 3, 3: 3, 4: 3, 5: 3, 7: 7, 8: 7}
    assert near[nodes.tolist().index(9)] == 1.0 and alone.tolist() == []


def test_generated_copies_are_found_and_no_pair_below_the_threshold_is_kept():
    """Paragraphs and copies with a few words changed, made from a seed: every kept pair, and every member with its
    centre, has the similarity this file measures, at the threshold or above, and of every pair at 0.95 or above
    one at least is in a group (the bands miss one with a chance below one in a million)."""
    chosen = random.Random(11)
    paragraphs = []
    for at in range(40):
        base = _paragraph(100 + at, words=chosen.randint(MIN_WORDS, 290))  # one run each
        paragraphs.append(base)
        for copy in range(chosen.randint(0, 3)):
            paragraphs.append(_changed(base, 1000 * at + copy, chosen.randint(0, 4)))
    chosen.shuffle(paragraphs)
    texts = [{"id": f"d-{at}", "kind": "plain", "content": "\n\n".join(paragraphs[at:at + 3]) + "\n"}
             for at in range(0, len(paragraphs), 3)]
    files = _groups([Snapshot(texts[:len(texts) // 2]), Snapshot(texts[len(texts) // 2:])])["files"]
    contents = {one["id"]: one["content"] for one in texts}
    members = {one["index"]: one for one in lines(files[MEMBERS])}
    for one in lines(files[PAIRS]):
        first, second = (contents[members[at]["id"]][members[at]["start"]:members[at]["end"]]
                         for at in (one["first"], one["second"]))
        expected = _jaccard(first, second)
        assert one["similarity"] == pytest.approx(expected, abs=1e-4) and expected >= THRESHOLD
    text_of = {index: contents[one["id"]][one["start"]:one["end"]] for index, one in members.items()}
    for index, one in members.items():  # every member near its centre
        expected = _jaccard(text_of[index], text_of[one["group"]])
        assert one["similarity"] == pytest.approx(expected, abs=1e-4) and expected >= THRESHOLD
    grouped = set(text_of.values())
    close = [(one, two) for at, one in enumerate(paragraphs) for two in paragraphs[at + 1:]
             if one != two and _jaccard(one, two) >= 0.95]
    assert close
    assert all(one in grouped or two in grouped for one, two in close)


def test_the_groups_are_the_same_sorted_in_many_partitions_and_checked_a_few_pairs_at_a_time(monkeypatch):
    """The partitions, the check's chunks, the copies merged at once and the writing's bound the memory only: cut
    finer, they find the same groups, and write the same files and counts."""
    texts = _texts() + [{"id": f"e-{at}", "kind": "plain", "content": _changed(BASE, 50 + at, 1) + "\n"}
                        for at in range(grouping.ALL_PAIRS + 4)]  # a bucket past ALL_PAIRS
    texts += [{"id": f"f-{at}", "kind": "plain", "content": _changed(OTHER, 80 + at, 1) + "\n"} for at in range(3)]
    whole = _groups([Snapshot(texts)])["files"]
    monkeypatch.setattr(purity_groups_job, "PARTITION_BYTES", 64)
    monkeypatch.setattr(purity_groups_job, "CHECK_PAIRS", 3)
    monkeypatch.setattr(purity_groups_job, "WRITE_PAIRS", 2)
    monkeypatch.setattr(purity_groups_job, "SET_BYTES", 100)
    monkeypatch.setattr(grouping, "SPILL_BYTES", 100)
    monkeypatch.setattr(grouping, "COPIES", 1)
    done = _groups([Snapshot(texts)])
    cut = done["files"]
    assert any(re.search(r"in (\d+) partitions", one) and int(re.search(r"in (\d+) partitions", one)[1]) > 1
               for one in done["log"])
    assert {path: cut[path] for path in (MEMBERS, PAIRS)} == {path: whole[path] for path in (MEMBERS, PAIRS)}
    assert json.loads(cut[SUMMARY])["counts"] == json.loads(whole[SUMMARY])["counts"]
    assert len({one["group"] for one in lines(whole[MEMBERS])}) == 2


def test_the_groups_job_refuses_no_input_and_an_input_of_other_parameters():
    with pytest.raises(Failed, match="names none"):
        run(jobs.groups_job, Snapshot([]), {})
    other = {"x": {SUMMARY: json.dumps({"parameters": {"shingle": 3}, "counts": {}}).encode()}}
    with pytest.raises(Failed, match="other parameters"):
        run(jobs.groups_job, Snapshot([]), {}, other)


def test_buckets_make_every_pair_of_a_small_one_and_a_star_of_a_big_one():
    members = grouping.np.arange(30, dtype=grouping.np.uint64)
    small_first, small_second = grouping.bucket_pairs(members, grouping.np.array([0]), grouping.np.array([4]))
    assert sorted(zip(small_first.tolist(), small_second.tolist())) == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3),
                                                                       (2, 3)]
    size = grouping.ALL_PAIRS + 3
    big_first, big_second = grouping.bucket_pairs(members, grouping.np.array([5]), grouping.np.array([5 + size]))
    assert big_first.tolist() == [5] * (size - 1) and big_second.tolist() == list(range(6, 5 + size))


def test_paragraphs_read_back_with_no_shingle_share_nothing_and_are_counted_and_named():
    """Two paragraphs of a near pair signed with their words, then read back as punctuation alone: the pair is
    measured at 0, and the summary counts them and the log names them."""
    texts = _texts()
    made = {"slice-0": run(jobs.purity_job, Snapshot(texts), {})["files"]}
    blank = [dict(one, content=one["content"].replace(BASE, "." * len(BASE)).replace(NEAR, "." * len(NEAR)))
             for one in texts]
    done = run(jobs.groups_job, Snapshot(blank), {}, made)
    assert json.loads(done["files"][SUMMARY])["counts"]["shingleless"] == 2
    (named,) = [one for one in done["log"] if "no shingle" in one]
    assert "d-0 revision" in named and "d-1 revision" in named
    pairs = lines(done["files"][PAIRS])
    assert all(one["similarity"] > 0 for one in pairs)


def test_the_check_measures_a_paragraph_as_its_slice_signed_it_the_rules_cuts_blanked():
    """Words a zero-width space alone separates (as Khmer writes them): the slice cuts the spaces, then signs the
    words; the check blanks them too, so two near copies are measured near, not as one word each."""
    first, other = _paragraph(11), _paragraph(13)
    near = [(first, other), (_changed(first, 12, 1), _changed(other, 14, 1))]
    whole = [{"id": f"z-{at}", "kind": "plain", "content": "\n\n".join(one.replace(" ", "\u200b") for one in two)}
             for at, two in enumerate(near)]  # each text read whole: two of its paragraphs are wanted
    alone = [{"id": f"y-{at}", "kind": "plain", "content": two[0].replace(" ", "\u200b")}
             for at, two in enumerate(near)]  # each text read as its one paragraph's span
    for texts, wanted in ((whole, 2), (alone, 1)):
        done = _groups([Snapshot(texts)])
        pairs = lines(done["files"][PAIRS])
        assert [(one["exact"], one["similarity"] >= THRESHOLD) for one in pairs] == [(False, True)] * wanted
        assert json.loads(done["files"][SUMMARY])["counts"]["shingleless"] == 0


def test_the_clock_tells_the_log_how_far_a_step_is_and_decides_no_call(monkeypatch):
    """Lines of progress each time a step goes on, or none: the same calls of the job, and the same files."""
    texts = _texts()
    quiet = _groups([Snapshot(texts)])
    monkeypatch.setattr(purity_groups_job, "LOG_SECONDS", 0.0)
    told = _groups([Snapshot(texts)])
    assert told["files"] == quiet["files"]
    assert ([one for one in told["calls"] if one["type"] != "log"]
            == [one for one in quiet["calls"] if one["type"] != "log"])
    assert any(re.fullmatch(r"check: texts read: \d+ of \d+ texts .*MB/s on average", one) for one in told["log"])
    assert any(re.fullmatch(r"check: pairs measured: \d+ of \d+ pairs \(100\.0%\), in .*", one) for one in told["log"])


def _parts_by_hand(first: list, second: list, count: int) -> list:
    """The least place joined to each place by a chain of pairs, found by walking the graph."""
    near = {place: set() for place in range(count)}
    for one, two in zip(first, second):
        near[one].add(two)
        near[two].add(one)
    found = [None] * count
    for place in range(count):
        if found[place] is None:
            seen, waiting = {place}, [place]
            while waiting:
                for other in near[waiting.pop()] - seen:
                    seen.add(other)
                    waiting.append(other)
            for one in seen:
                found[one] = min(seen)
    return found


def test_components_name_each_part_of_the_pairs_by_its_least_place():
    np = grouping.np
    first, second = np.array([5, 1, 2, 7], dtype=np.int32), np.array([9, 2, 9, 8], dtype=np.int32)
    assert grouping.components(first, second, 10).tolist() == [0, 1, 1, 3, 4, 1, 6, 7, 7, 1]
    chosen = random.Random(3)
    for count in (1, 50, 400):
        pairs = [(chosen.randrange(count), chosen.randrange(count)) for _ in range(count * 2 // 3)]
        first, second = (np.array([pair[side] for pair in pairs], dtype=np.int32) for side in (0, 1))
        assert grouping.components(first, second, count).tolist() == _parts_by_hand(first.tolist(), second.tolist(),
                                                                                    count)


def test_parts_are_packed_in_order_one_partition_at_most_past_the_size_asked():
    np = grouping.np
    assert grouping.packed(np.array([3, 3, 3, 10, 1, 1]), 5).tolist() == [0, 0, 1, 1, 3, 4]  # 2 left empty
    assert grouping.packed(np.array([], dtype=np.int64), 5).tolist() == []


def test_sets_give_back_each_paragraphs_shingles_by_place_and_their_pairs_similarities(monkeypatch):
    np = grouping.np
    monkeypatch.setattr(grouping, "SPILL_BYTES", 40)  # put in the store a few at a time
    store = {}
    sets = grouping.Sets(lambda name, data: store.__setitem__(name, data), store.__getitem__, "sets", 3)
    chosen = random.Random(5)
    held = {}
    for place in chosen.sample(range(100), 30):
        held[place] = np.unique(np.array([chosen.randrange(20) for _ in range(chosen.randint(0, 8))], dtype=np.uint64))
        sets.add(place % 3, place, held[place])
    assert store
    for partition in range(3):
        places, starts, ends, values = sets.read(partition)
        assert places.tolist() == sorted(place for place in held if place % 3 == partition)
        for at, place in enumerate(places.tolist()):
            assert values[starts[at]:ends[at]].tolist() == held[place].tolist()
        if len(places) >= 2:  # an item's shingles laid out in order of place, as the check lays them
            laid = np.concatenate([values[start:end] for start, end in zip(starts.tolist(), ends.tolist())])
            offsets = np.concatenate([[0], np.cumsum(ends - starts)])
            first, second = np.array([0, 1, 0]), np.array([1, len(places) - 1, 0])
            measured = grouping.similarities((first, second, offsets, laid)).tolist()
            for (one, two), found in zip(zip(first.tolist(), second.tolist()), measured):
                a, b = set(held[int(places[one])].tolist()), set(held[int(places[two])].tolist())
                assert found == (len(a & b) / len(a | b) if a | b else 0.0)


def test_two_paragraphs_with_no_shingle_are_measured_as_sharing_nothing():
    np = grouping.np
    offsets = np.array([0, 0, 0, 2])  # places 0 and 1 hold no shingle, place 2 holds two
    values = np.array([3, 7], dtype=np.uint64)
    measured = grouping.similarities((np.array([0, 0, 2]), np.array([1, 2, 2]), offsets, values)).tolist()
    assert measured == [0.0, 0.0, 1.0]


def _commit(sha: str, day: int, message: str, diffs: dict) -> str:
    """A history file of a repository: a commit of the day of January 2020, changing each path of diffs."""
    patch = "".join(f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n{body}"
                    for path, body in diffs.items())
    return (f"=== .git/history/{sha}\nFrom {sha} Mon Sep 17 00:00:00 2001\nFrom: A <a@example.org>\n"
            f"Date: Mon, {day} Jan 2020 10:00:00 +0000\nSubject: [PATCH] {message}\n\n{message}\n"
            f"---\n{patch}")


def _repository() -> tuple[str, dict]:
    """A repository of two files, a.txt and b.txt, whose history holds three commits: the first changed both, the
    second a.txt again, the third c.txt, which is no longer there. Its readme is BASE."""
    commits = {"c1": _commit("c1", 6, "Write both", {"a.txt": "+one\n", "b.txt": "+two\n"}),
               "c2": _commit("c2", 7, "Grow a", {"a.txt": "-one\n+one more\n"}),
               "c3": _commit("c3", 8, "Write c", {"c.txt": "+three\n"})}
    text = ("=== README.md\n" + BASE + "\n=== a.txt\none more\n=== b.txt\ntwo\n" + "".join(commits.values()))
    return text, commits


def test_a_repository_keeps_of_each_file_the_change_of_the_commit_that_changed_it_last_and_loses_the_rest():
    text, commits = _repository()
    held = Snapshot([{"id": "w-9", "kind": "plain", "tags": ["code"], "content": text}])
    files = _groups([held])["files"]
    (entry,) = lines(files[REMOVE])
    gone = [(text[start:end], reason) for start, end, reason in entry["remove"]]
    history = [part for part, reason in gone if reason == "history"]
    c1 = commits["c1"]
    # c1's change of a.txt, which c2 changed again, and c3's patch, whose c.txt is gone
    assert history == [c1[c1.index("diff --git a/a.txt"):c1.index("diff --git a/b.txt")],
                       commits["c3"][commits["c3"].index("---\n"):]]
    kept = text
    for start, end, _ in sorted(entry["remove"], reverse=True):
        kept = kept[:start] + kept[end:]
    assert "+two\n" in kept and "+one more\n" in kept  # c1's b.txt and c2's a.txt stay
    assert all(message in kept for message in ("Write both", "Grow a", "Write c"))  # every message stays
    counts = json.loads(files[SUMMARY])["counts"]
    patches = [commits[sha][commits[sha].index("---\n"):] for sha in commits]
    assert counts["patches"] == sum(len(one) for one in patches)
    assert counts["kept_patches"] == len(patches[0]) + len(patches[1]) - len(history[0])


def test_a_group_keeps_the_copy_in_a_repository_s_last_state_then_the_oldest_text_then_the_longest():
    text, _ = _repository()
    held = Snapshot([
        {"id": "w-1", "kind": "plain", "tags": ["encyclopedia"], "content": BASE + "\n"},  # oldest, but no file
        {"id": "w-9", "kind": "plain", "tags": ["code"], "content": text},
        {"id": "w-2", "kind": "plain", "tags": ["encyclopedia"], "content": OTHER + "\n"},
        {"id": "w-5", "kind": "plain", "tags": ["encyclopedia"], "content": OTHER + "\n"}])
    files = _groups([held])["files"]
    removed = {(one["id"], text_start) for one in lines(files[REMOVE])
               for text_start, _, reason in one["remove"] if reason == "duplicate"}
    assert removed == {("w-1", 0), ("w-5", 0)}  # BASE stays in the readme, OTHER in w-2, the older of the two
    genres = json.loads(files[SUMMARY])["genres"]
    assert genres["encyclopedia"]["removed"]["duplicate"] == len(BASE) + len(OTHER)
    assert genres["encyclopedia"]["kept"] == genres["encyclopedia"]["characters"] - len(BASE) - len(OTHER)
    assert "| encyclopedia |" in files[TABLE].decode()


def test_the_commits_kept_are_the_same_with_the_repositories_in_many_partitions(monkeypatch):
    text, _ = _repository()
    texts = [{"id": f"w-{at}", "kind": "plain", "tags": ["code"], "content": text.replace("c1", f"c1{at}")}
             for at in range(6)]
    whole = _groups([Snapshot(texts)])["files"]
    monkeypatch.setattr(kept_commits, "PARTITION_ROWS", 1)
    cut = _groups([Snapshot(texts[:3]), Snapshot(texts[3:])])["files"]
    assert lines(cut[REMOVE]) == lines(whole[REMOVE]) and len(lines(whole[REMOVE])) == 6
    assert json.loads(cut[SUMMARY])["counts"]["kept_patches"] == json.loads(whole[SUMMARY])["counts"]["kept_patches"]


def _removed_by_entry(files: dict) -> dict:
    """{(id, piece): [(start, end, reason), ...]}, the spans of one reason that touch made one."""
    found = {}
    for one in lines(files[REMOVE]):
        spans = []
        for start, end, reason in one["remove"]:
            if spans and spans[-1][1] == start and spans[-1][2] == reason:
                spans[-1] = (spans[-1][0], end, reason)
            else:
                spans.append((start, end, reason))
        found[(one["id"], one["piece"])] = spans
    return found


def test_a_file_of_code_goes_whole_when_most_of_it_is_copies_kept_elsewhere_and_stays_whole_otherwise():
    """A file of code cut in places no longer works: the one whose copies kept elsewhere hold more than half of its
    paragraphs goes with its short lines, its own paragraph and its `=== path` line; the one mostly of its own keeps
    its copy too, and so does the one that holds the copy its group keeps, so that copy is never lost. A file of
    prose still loses its copied paragraph alone."""
    shared = _paragraph(7, 40)
    library = "=== lib.py\nimport x\n\n" + BASE + "\n\n" + OTHER + "\n"
    application = "=== app.py\n" + BASE + "\n\n" + _paragraph(5, 120) + "\n"
    mixed = "=== mix.py\n" + OTHER + "\n\n" + BASE + "\n\n" + _paragraph(6, 40) + "\n"
    core = "=== core.py\n" + BASE + "\n\n" + OTHER + "\n\n" + shared + "\n"
    readme = "=== README.md\n" + OTHER + "\n"
    held = Snapshot([{"id": "w-1", "kind": "plain", "tags": ["code"], "content": "=== lib.py\n" + BASE + "\n\n"
                      + OTHER + "\n"},
                     {"id": "w-2", "kind": "plain", "tags": ["code"],
                      "content": library + application + mixed + core + readme},
                     {"id": "w-3", "kind": "plain", "tags": ["code"], "content": "=== notes.md\n" + shared + "\n"}])
    files = _groups([held])["files"]
    removed = _removed_by_entry(files)
    assert ("w-1", None) not in removed  # the oldest text keeps each paragraph
    at = len(library) + len(application)
    readme_at = at + len(mixed) + len(core) + len("=== README.md\n")
    assert removed[("w-2", None)] == [(0, len(library), "duplicate"), (at, at + len(mixed), "duplicate"),
                                      (readme_at, readme_at + len(OTHER), "duplicate")]
    notes_at = len("=== notes.md\n")
    assert removed[("w-3", None)] == [(notes_at, notes_at + len(shared), "duplicate")]
    counts = json.loads(files[SUMMARY])["counts"]
    assert (counts["code_files_removed"], counts["code_files_kept"], counts["code_copies_kept"]) == (
        2, 2, 2 * len(BASE) + len(OTHER))
    assert "| files of code removed whole, most of them copies | 2 |" in files[TABLE].decode()


@pytest.mark.parametrize("own", [False, True])
def test_a_file_of_code_over_two_pieces_is_decided_on_both(own):
    """A long repository comes in pieces: a file that goes on in the next piece goes whole, in both, when each of its
    paragraphs is a copy; it stays whole in both when the second piece holds a paragraph of its own longer than
    the copy."""
    first = "=== lib.py\n" + BASE + "\n\n"
    second = (_paragraph(5, 120) if own else OTHER) + "\n"
    texts = [{"id": "w-1", "kind": "plain", "tags": ["code"], "content": "=== lib.py\n" + BASE + "\n\n" + OTHER
              + "\n"},
             {"id": "w-2", "kind": "plain", "tags": ["code"], "content": first + second,
              "pieces": [len(first), len(second)]}]
    files = _groups([Snapshot(texts)])["files"]
    removed = _removed_by_entry(files)
    if own:
        assert ("w-2", 0) not in removed and ("w-2", 1) not in removed
        assert json.loads(files[SUMMARY])["counts"]["code_files_kept"] == 1
    else:
        assert removed[("w-2", 0)] == [(0, len(first), "duplicate")]
        assert removed[("w-2", 1)] == [(0, len(second), "duplicate")]
        assert json.loads(files[SUMMARY])["counts"]["code_files_removed"] == 1


def _in_pieces(text: str, size: int) -> list[int]:
    """The lengths of the pieces of text, each of about size characters, cut at line ends."""
    lengths, held = [], 0
    for line in text.splitlines(keepends=True):
        held += len(line)
        if held >= size:
            lengths.append(held)
            held = 0
    return [*lengths, held] if held else lengths


def _mixed(texts: list[dict]) -> Snapshot:
    """The snapshot of texts, its entries in no order, as the depot lists the pieces of a long text."""
    held = Snapshot(texts)
    random.Random(3).shuffle(held.entries)
    return held


def _long_repository() -> tuple[str, dict]:
    """A repository whose files and commits each go on over many small pieces: library.py, all copies of w-1's;
    own.py, mostly its own; guide.md, one paragraph of it a copy; and three commits, `first` the last to change
    own.py (in its last lines alone), `second` one that a later one follows on library.py, `third` that later one."""
    lone = [_paragraph(seed) for seed in range(100, 130)]
    files = {"library.py": "\n\n".join([BASE, OTHER, *lone[:8]]) + "\n",
             "own.py": "\n\n".join([BASE, *lone[8:18]]) + "\n",
             "guide.md": "\n\n".join([*lone[18:26], OTHER]) + "\n"}
    added = "".join(f"+{_paragraph(seed)}\n" for seed in range(200, 212))
    again = "".join(f"+{one}\n+\n" for one in (BASE, OTHER)) * 4
    commits = {"first": _commit("first", 8, "Write own", {"gone.py": added, "guide.md": added, "own.py": "+y = 1\n"}),
               "second": _commit("second", 6, "Write the library", {"library.py": again + added}),
               "third": _commit("third", 7, "Write it again", {"gone.py": added, "library.py": "+x = 1\n"})}
    return "".join(f"=== {path}\n{body}" for path, body in files.items()) + "".join(commits.values()), files


def _long_texts() -> tuple[list[dict], str, dict]:
    text, files = _long_repository()
    return [{"id": "w-1", "kind": "plain", "tags": ["code"], "content": "=== lib.py\n" + files["library.py"]},
            {"id": "w-2", "kind": "plain", "tags": ["code"], "content": text,
             "pieces": _in_pieces(text, 500)}], text, files


def _lost(files: dict, pieces: list[int]) -> list[tuple]:
    """The spans w-2 loses, as places of the whole text, those of one reason that touch made one."""
    found = []
    for one in sorted((one for one in lines(files[REMOVE]) if one["id"] == "w-2"), key=lambda one: one["piece"]):
        for start, end, reason in one["remove"]:
            start, end = (sum(pieces[:one["piece"]]) + at for at in (start, end))
            if found and found[-1][1:] == (start, reason):
                found[-1] = (found[-1][0], end, reason)
            else:
                found.append((start, end, reason))
    return found


def test_a_piece_whose_file_begins_far_back_loses_what_it_would_had_its_slice_found_the_file(monkeypatch):
    """The pieces come in no order, each of a file begun up to a dozen pieces before. Whether a slice reads one
    piece back or every one, the text loses the same: the patch of `second`, whole; library.py, whole; the copied
    paragraph of guide.md; the changes of gone.py of `first` and `third`, which stay for own.py, guide.md and
    library.py, whose changes they keep, `first` for a file named only in its last piece."""
    texts, text, _ = _long_texts()
    found = {}
    for back in (1, 100):
        monkeypatch.setattr(purity_job, "BACK", back)
        files = _groups([_mixed(texts)])["files"]
        found[back] = _lost(files, texts[1]["pieces"]), json.loads(files[SUMMARY])
    near, far = found[1], found[100]
    assert near[1]["counts"]["pieces_opened"] > 20 and far[1]["counts"]["pieces_opened"] == 0
    assert near[1]["counts"]["pieces_unknown"] == 0 and near[1]["counts"]["set_apart"] > 0
    assert near[0] == far[0] and near[1]["genres"] == far[1]["genres"]
    for name in ("kept_patches", "patches", "code_files_removed", "code_files_kept", "code_copies_kept", "groups"):
        assert near[1]["counts"][name] == far[1]["counts"][name], name
    library = text[:text.index("=== own.py")]
    copied = text.index(OTHER, text.index("=== guide.md"))
    second = text.index("---\n", text.index("=== .git/history/second"))
    first = text.index("=== .git/history/first")
    third = text.index("=== .git/history/third")
    gone_in = [(text.index("diff --git a/gone.py", at), text.index("diff --git a/", text.index("diff --git a/gone.py", at) + 1))
               for at in (first, third)]
    assert [(start, end, reason) for start, end, reason in near[0] if reason in ("history", "duplicate")] == [
        (0, len(library), "duplicate"), (copied, copied + len(OTHER), "duplicate"),
        (*gone_in[0], "history"), (second, third, "history"), (*gone_in[1], "history")]


def test_a_piece_with_no_piece_before_it_to_say_its_file_is_counted_and_kept(monkeypatch):
    monkeypatch.setattr(purity_job, "BACK", 1)
    texts, _, _ = _long_texts()
    held = _mixed(texts)
    held.entries = [one for one in held.entries if one["id"] == "w-1" or one["piece"] >= 4]
    files = _groups([held])["files"]
    counts = json.loads(files[SUMMARY])["counts"]
    assert counts["pieces_unknown"] > 0
    assert not any(one["id"] == "w-2" and one["piece"] == 4 for one in lines(files[REMOVE]))


def _said(piece: int, ends: list | None, lost: list | None = None) -> dict:
    """A history line of a piece of w-2 (purity.history.joins)."""
    return {"id": "w-2", "revision": 1, "piece": piece, "files": [], "commits": [], "ends": ends, "lost": lost}


def _opened(said: list[dict]) -> Openings:
    found = Openings()
    for line in said:
        found.add(line)
    found.settle()
    return found


def test_a_piece_lost_in_a_commit_s_message_keeps_it_and_one_past_a_missing_piece_takes_no_file():
    """Piece 1 begins in the message of c1, whose patch begins at its character 40: piece 2 is patch whole. Piece 4
    follows a piece that is not there, so nothing says its file."""
    said = [_said(4, None, [90, 10, [], []]), _said(2, None, [100, 30, ["b.py"], [["b.py", 60, 100]]]),
            _said(1, None, [100, 40, ["a.py"], [["a.py", 50, 100]]]), _said(0, [".git/history/c1", False, None])]
    found = _opened(said)
    assert found.patch(said[3]) is None and found.history(said[3]) == said[3]
    assert found.history(said[2])["commits"] == [["c1", None, ["a.py"], 40, 100, [["a.py", 50, 100]]]]
    # piece 2 begins in the change of a.py that piece 1 ends in
    assert found.history(said[1])["commits"] == [["c1", None, ["b.py"], 0, 100, [["a.py", 0, 60], ["b.py", 60, 100]]]]
    assert found.patch(said[0]) is None and (len(found), found.unknown) == (2, 1)
    passages = {**said[2], "passages": [["rule", 5, 9], ["rule", 35, 50], ["rule", 95, 120]]}
    assert found.passages(passages)["passages"] == [["rule", 5, 9], ["rule", 35, 40], ["git-patch", 40, 100],
                                                    ["rule", 100, 120]]


@pytest.mark.parametrize("path", ["a.py", "a.md"])
def test_the_paragraphs_of_a_lost_piece_are_those_of_a_repository_s_last_state(path):
    said = [_said(0, [path, False, None]), _said(1, ["b.py", False, None], [100, None, [], []])]
    found = _opened(said)
    line = {"id": "w-2", "revision": 1, "piece": 1, "genre": "repository", "spans": [[0, 50], [60, 90], [120, 200]],
            "files": [[2, 2]], "code": [[0, 100, 0, 1, None, False, False], [100, 210, 2, 2, "b.py", False, True]]}
    located = found.locations(line)
    assert located["files"] == [[0, 1], [2, 2]]
    assert [part[4] for part in located["code"]] == (["a.py", "b.py"] if path == "a.py" else ["b.py"])

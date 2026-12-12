"""The paragraphs of a plain text, and what finds their near-duplicates:
the MinHash signature of each one's shingles, cut into LSH bands, and the
shingles themselves, which the real similarity of two paragraphs is
measured on.

A paragraph is cut in three steps. A block is the text between blank
lines (a line of spaces, tabs or carriage returns alone counts as blank),
a line that begins a repository's file (`=== path`, as the depot writes
it) ending a block too and belonging to none. A block of more words than
1.5 times the run length (run_words, RUN_WORDS by default) is then cut
into runs at line ends its lines' own words choose, so that a copy of the
block with a line added or changed is cut at the same line ends except
near that line. A line of w words qualifies when the hash of its words
falls below w / (run_words - run_words // 4) of the hash's range. From
the block's start, each qualifying line end is a cut when it leaves at
least run_words // 4 words since the last cut and before the block's end;
so runs hold about run_words words on average, whatever the lines'
lengths. Where no qualifying line end comes within 3 run_words words of
the last cut, the cut goes to the farthest line end within that reach
(at least run_words // 4 words from the last cut), or, with none (a line
far longer than a run), inside the line, before its first qualifying word
at least run_words // 4 words past the last cut: a word qualifies with
the chance 1 / (run_words - run_words // 4), drawn from its hash and
those of the two words before it, so a long line too is cut by its
content. With no qualifying word within reach either, the cut goes before
the word 3 run_words past the last cut. A paragraph runs from the start of its
first line (or word) to the end of its last line (or the start of the
next run's first word), its line end excluded, and its places are counted
in characters (Python's str) from the start of the entry, a piece's from
the piece's own start, as the noise job counts them.

Its words are the runs of letters and digits, any byte of a character
outside ASCII counting as a letter, with ASCII capitals made small: so
two paragraphs that differ only in spacing, punctuation or ASCII case have
the same words. Its shingles are the runs of SHINGLE words that follow
each other, each hashed to 64 bits; a paragraph of fewer than MIN_WORDS
words is left out, its words still counted in the sizes.

The signature of a kept paragraph is, for each of HASHES hash functions,
the least hash of its shingles, each function a 32-bit one (a multiply,
an add and a shift on the shingle's high 32 bits: as close to the
theory's spread as 64-bit ones, at half the work); BANDS bands of ROWS rows each are hashed
to one 64-bit value per band, the band's number mixed in, so that two
paragraphs whose signatures agree on a whole band share that band's
value. The chance that two paragraphs share at least one band, for a
Jaccard similarity s of their shingles, is 1 - (1 - s**ROWS)**BANDS: 0.06
at 0.5, 0.95 at THRESHOLD (0.8), 0.999 at 0.9. The exact key (two 64-bit
values) is the same for two paragraphs whose words are the same, in the
same order.

Every value is computed with numpy on whole arrays, the same on every
machine: the same text gives the same bytes.

    signed(item, run_words)       (the locations lines, the signature rows, the sizes) of a worker's item of entries
    span_shingles(text)           the shingles of one paragraph's text, sorted and unique
    wanted_shingles(item, run_words)   the shingles of the paragraphs wanted of each entry of a worker's item
    similarity(a, b)              the Jaccard similarity of two paragraphs' shingles
    parameters(run_words)         what decides the signatures, which every delivery records
"""

import json
import re

import numpy as np

SHINGLE = 5  # words a shingle holds
HASHES = 128  # hash functions of a signature
BANDS, ROWS = 16, 8  # an LSH band is ROWS rows of the signature; BANDS * ROWS = HASHES
THRESHOLD = 0.8  # the least Jaccard similarity of two paragraphs' shingles that makes them near-duplicates
MIN_WORDS = 30  # the fewest words a kept paragraph holds: shorter ones (titles, list items, short lines) are many,
# hold little of the text, and are the noise job's to find
RUN_WORDS = 200  # about the words of each run a long block is cut into
SIZES = (0, 1, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 10_000)  # the least words of each row of the sizes' table
COLUMNS = 2 + BANDS  # a signature row: the exact key's two values, then each band's
CHUNK = 1 << 15  # shingles whose hashes are computed at once: CHUNK x HASHES x 4 bytes of memory

_U = np.uint64
_P = 0x100000001B3  # the multiplier of the words' polynomial hash, odd so that it has an inverse modulo 2**64
_P_INVERSE = pow(_P, -1, 1 << 64)
_SPACE = np.zeros(256, dtype=bool)
_SPACE[[9, 10, 11, 12, 13, 32]] = True
_WORD = np.zeros(256, dtype=bool)
_WORD[[*range(48, 58), *range(65, 91), *range(97, 123), *range(128, 256)]] = True
_LOWER = np.arange(256, dtype=np.uint8)
_LOWER[65:91] += 32
_FILE = re.compile(rb"=== \S+[ \t\r]*")  # a line that begins a repository's file, whole (noise.regions.FILE)


def _constants(count: int, seed: int) -> np.ndarray:
    """count odd 64-bit constants drawn from splitmix64 with seed: the same on every machine."""
    found, state = [], seed
    for _ in range(count):
        state = (state + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        value = state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
        found.append((value ^ (value >> 31)) | 1)
    return np.array(found, dtype=_U)


_SHINGLED = _constants(SHINGLE, 1)  # each place of a shingle's words
_MULTIPLIED = (_constants(HASHES, 2) >> _U(32)).astype(np.uint32) | np.uint32(1)  # the hash functions of a signature
_ADDED = (_constants(HASHES, 3) >> _U(32)).astype(np.uint32)
_BANDED = _constants(ROWS, 4)  # each row of a band
_BAND_SALT = _constants(BANDS, 5)  # each band
_EXACT = _constants(4, 6)


def _mixed(value: np.ndarray) -> np.ndarray:
    """splitmix64's finalizer on each value: every bit of the input reaches every bit of the output."""
    with np.errstate(over="ignore"):
        value = (value ^ (value >> _U(30))) * _U(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> _U(27))) * _U(0x94D049BB133111EB)
        return value ^ (value >> _U(31))


def parameters(run_words: int = RUN_WORDS) -> dict:
    """What decides the signatures: two deliveries made with other parameters are not compared."""
    return {"shingle": SHINGLE, "hashes": HASHES, "bands": BANDS, "rows": ROWS, "min_words": MIN_WORDS,
            "paragraph": "blank-line-file-line-content-runs", "run_words": run_words,
            "words": "ascii-alnum-or-non-ascii-lowered", "version": 5}


class _Cut:
    """The paragraphs of one content (UTF-8 bytes), as the module says: for every paragraph its first and last
    character (end excluded) and its words; its words' hashes and where each paragraph's begin among them."""

    def __init__(self, content: bytes, run_words: int):
        data = np.frombuffer(content, dtype=np.uint8)
        size = len(data)
        characters = np.zeros(size + 1, dtype=np.int64)  # the character each byte begins, from its place
        np.cumsum((data & 0xC0) != 0x80, out=characters[1:])
        lines = np.flatnonzero(data == 10)
        line_starts = np.concatenate([[0], lines + 1])
        line_ends = np.concatenate([lines, [size]])
        filled = np.zeros(size + 1, dtype=np.int64)
        np.cumsum(~_SPACE[data], out=filled[1:])
        full = filled[line_ends] > filled[line_starts]
        marked = np.flatnonzero(full & (line_ends - line_starts >= 5))
        marked = marked[(data[line_starts[marked]] == 61) & (data[line_starts[marked] + 1] == 61)
                        & (data[line_starts[marked] + 2] == 61) & (data[line_starts[marked] + 3] == 32)]
        for at in marked:  # a file's line is no paragraph's
            if _FILE.fullmatch(content, line_starts[at], line_ends[at]):
                full[at] = False
        before = np.concatenate([[False], full[:-1]])
        after = np.concatenate([full[1:], [False]])
        starts = line_starts[full & ~before]  # bytes: each block's
        ends = line_ends[full & ~after]
        word = _WORD[data]
        edge = np.diff(np.concatenate([[False], word, [False]]).astype(np.int8))
        word_starts, word_ends = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
        self.hashes = _word_hashes(_LOWER[data], word_starts, word_ends)
        starts, ends = _runs(starts, ends, line_starts, line_ends, word_starts, self.hashes, run_words)
        self.first_word = np.searchsorted(word_starts, starts)  # each paragraph's first word, among all
        self.words = np.searchsorted(word_starts, ends) - self.first_word
        self.starts, self.ends = characters[starts], characters[ends]
        self.length = int(characters[-1])


def _runs(starts, ends, line_starts, line_ends, word_starts, hashes, run_words: int) -> tuple[np.ndarray, np.ndarray]:
    """(starts, ends) in bytes of the paragraphs of the blocks starts[n] to ends[n], each block of more than 1.5
    run_words words cut into runs at line ends chosen by their lines' words, as the module says."""
    first = np.searchsorted(word_starts, starts)
    words = np.searchsorted(word_starts, ends) - first
    long = np.flatnonzero(2 * words > 3 * run_words)
    if not len(long):
        return starts, ends
    least, most = run_words // 4, 3 * run_words
    through = np.searchsorted(word_starts, line_ends)  # the words up to each line's end
    before = np.searchsorted(word_starts, line_starts)  # the words before each line
    summed = np.zeros(len(hashes) + 1, dtype=_U)
    with np.errstate(over="ignore"):
        np.cumsum(hashes, out=summed[1:], dtype=_U)
    drawn = _mixed(summed[through] - summed[before]) >> _U(32)  # each line's words drawn to 32 bits
    # a line of w words qualifies with the chance w / (run_words - least): a word's chance of ending a run, past
    # the least words, so that runs hold about run_words words whatever the lines' lengths
    qualifies = (drawn * _U(run_words - least)) < ((through - before).astype(_U) << _U(32))
    # inside a line far longer than a run, a word qualifies with the chance 1 / (run_words - least), drawn from it
    # and the two words before it
    with np.errstate(over="ignore"):
        windowed = hashes.copy()
        windowed[1:] += hashes[:-1] * _BANDED[0]
        windowed[2:] += hashes[:-2] * _BANDED[1]
    qualifying_words = np.flatnonzero((_mixed(windowed) >> _U(32)) * _U(run_words - least) < _U(1 << 32))
    cut_ends, cut_begins = [], []
    for block in long.tolist():
        low = int(np.searchsorted(line_starts, starts[block], side="right")) - 1
        high = int(np.searchsorted(line_starts, ends[block], side="right")) - 1  # the block's last line
        last, stop = int(first[block]), int(first[block] + words[block])
        reach = through[low:high]  # the words up to each line end inside the block (not its last)

        def cut(line: int, word: int):
            if line >= 0:
                cut_ends.append(line_ends[low + line])
                cut_begins.append(line_starts[low + line + 1])
            else:
                cut_ends.append(word_starts[word])
                cut_begins.append(word_starts[word])

        def forced(last: int) -> int:
            """Cut at the farthest line end within most words of last; with none, inside the line, at its first
            qualifying word at least least words past last, or else at most words."""
            line = int(np.searchsorted(reach, last + most, side="right")) - 1
            if line >= 0 and reach[line] >= last + least:
                cut(line, 0)
                return int(reach[line])
            at = int(np.searchsorted(qualifying_words, last + least))
            word = int(qualifying_words[at]) if at < len(qualifying_words) else stop
            word = word if word <= last + most and stop - word >= least else last + most
            cut(-1, word)
            return word

        for line in np.flatnonzero(qualifies[low:high]).tolist():
            at = int(reach[line])
            while at - last > most and stop - last > most:
                last = forced(last)
            if at - last >= least and stop - at >= least:
                cut(line, 0)
                last = at
        while stop - last > most:
            last = forced(last)
    if not cut_ends:
        return starts, ends
    return (np.sort(np.concatenate([starts, np.array(cut_begins, dtype=starts.dtype)])),
            np.sort(np.concatenate([np.array(cut_ends, dtype=ends.dtype), ends])))


def _word_hashes(data: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """The 64-bit hash of each word data[start:end]: the sum of its bytes times powers of _P, from the word's own
    start, then mixed."""
    if not len(starts):
        return np.zeros(0, dtype=_U)
    with np.errstate(over="ignore"):
        powers = np.empty(len(data) + 1, dtype=_U)
        powers[0] = 1
        powers[1:] = _P
        powers = np.cumprod(powers, dtype=_U)  # _P**k, k from 0
        inverses = np.empty(len(data) + 1, dtype=_U)
        inverses[0] = 1
        inverses[1:] = _P_INVERSE
        inverses = np.cumprod(inverses, dtype=_U)
        prefix = np.zeros(len(data) + 1, dtype=_U)
        np.cumsum((data.astype(_U) + _U(1)) * powers[:-1], out=prefix[1:], dtype=_U)
        return _mixed((prefix[ends] - prefix[starts]) * inverses[starts])


def _shingled(cut: _Cut, kept: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the hash of every shingle of the kept paragraphs, paragraph after paragraph, where each kept paragraph's
    begin among them)."""
    hashes = cut.hashes
    count = max(len(hashes) - SHINGLE + 1, 0)
    with np.errstate(over="ignore"):
        every = np.zeros(count, dtype=_U)
        for at in range(SHINGLE):
            every += hashes[at:at + count] * _SHINGLED[at]
    every = _mixed(every)
    firsts, sizes = cut.first_word[kept], cut.words[kept] - SHINGLE + 1
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    places = np.repeat(firsts - offsets[:-1], sizes) + np.arange(offsets[-1])
    return every[places], offsets


def _signatures(shingled: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """The signature of each paragraph whose shingles run from offsets[n] to offsets[n + 1]: its least hash for each
    hash function, computed CHUNK shingles at a time."""
    count = len(offsets) - 1
    found = np.full((HASHES, count), np.iinfo(np.uint32).max, dtype=np.uint32)
    owner = np.repeat(np.arange(count), np.diff(offsets))
    high = (shingled >> _U(32)).astype(np.uint32)
    whole = np.empty((HASHES, min(CHUNK, len(shingled))), dtype=np.uint32)
    shifted = np.empty_like(whole)
    with np.errstate(over="ignore"):
        for start in range(0, len(shingled), CHUNK):
            given = high[start:start + CHUNK]
            part, moved = whole[:, :len(given)], shifted[:, :len(given)]
            np.multiply(_MULTIPLIED[:, None], given[None, :], out=part)
            np.add(part, _ADDED[:, None], out=part)
            np.right_shift(part, np.uint32(15), out=moved)
            np.bitwise_xor(part, moved, out=part)
            owners = owner[start:start + CHUNK]
            begins = np.flatnonzero(np.concatenate([[True], owners[1:] != owners[:-1]]))
            held = owners[begins]
            found[:, held] = np.minimum(found[:, held], np.minimum.reduceat(part, begins, axis=1))
    return found.T


def _bands(signatures: np.ndarray) -> np.ndarray:
    """The value of each band of each signature, the band's number mixed in."""
    rows = signatures.astype(_U).reshape(len(signatures), BANDS, ROWS)
    with np.errstate(over="ignore"):
        summed = (rows * _BANDED[None, None, :]).sum(axis=2, dtype=_U)
        return _mixed(summed ^ _BAND_SALT[None, :])


def _exact(cut: _Cut, kept: np.ndarray) -> np.ndarray:
    """The exact key of each kept paragraph: two 64-bit values, each a sum of its words' hashes mixed with their
    places in it."""
    firsts, sizes = cut.first_word[kept], cut.words[kept]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    places = np.repeat(firsts - offsets[:-1], sizes) + np.arange(offsets[-1])
    within = (np.arange(offsets[-1]) - np.repeat(offsets[:-1], sizes)).astype(_U)
    words = cut.hashes[places]
    found = np.zeros((len(sizes), 2), dtype=_U)
    if not len(sizes):
        return found
    with np.errstate(over="ignore"):
        for column in range(2):
            mixed = _mixed(words * _EXACT[2 * column] + within * _EXACT[2 * column + 1])
            found[:, column] = np.add.reduceat(mixed, offsets[:-1], dtype=_U) ^ sizes.astype(_U)
    return found


def sizes_table() -> list[list[int]]:
    """An empty table of sizes: for each row of SIZES, [paragraphs, characters]."""
    return [[0, 0] for _ in SIZES]


def signed(item: list[tuple[dict, bytes]], run_words: int = RUN_WORDS) -> tuple[bytes, bytes, dict]:
    """(the locations lines, the signature rows, the counts) of the entries of an item, each with its content. A
    locations line is {id, revision, piece, spans [[start, end], ...]}, for an entry with a kept paragraph; the
    signature rows are COLUMNS 64-bit values each (little-endian), one a kept paragraph, in the order of the lines'
    spans. The counts: empty_counts()."""
    lines, rows = [], []
    counts = empty_counts()
    for entry, content in item:
        starts, ends, made = signed_one(content, run_words, counts)
        if not len(starts):
            continue
        rows.append(made)
        lines.append({"id": entry["id"], "revision": entry["revision"], "piece": entry["piece"],
                      "spans": [[int(start), int(end)] for start, end in zip(starts, ends)]})
    text = "".join(json.dumps(one, ensure_ascii=False, separators=(",", ":")) + "\n" for one in lines)
    return text.encode("utf-8"), b"".join(rows), counts


def empty_counts() -> dict:
    """{entries, characters, paragraphs, kept, kept_characters, sizes}, all nought."""
    return {"entries": 0, "characters": 0, "paragraphs": 0, "kept": 0, "kept_characters": 0, "sizes": sizes_table()}


def signed_one(content: bytes, run_words: int, counts: dict) -> tuple[np.ndarray, np.ndarray, bytes]:
    """(the starts, the ends, the signature rows) of the kept paragraphs of one content (UTF-8 bytes), places in
    characters; counts (empty_counts) gets the content's."""
    cut = _Cut(content, run_words)
    counts["entries"] += 1
    counts["characters"] += cut.length
    lengths = cut.ends - cut.starts
    rows_of = np.searchsorted(SIZES, cut.words, side="right") - 1
    paragraphs = np.bincount(rows_of, minlength=len(SIZES))
    characters = np.bincount(rows_of, weights=lengths, minlength=len(SIZES))
    for row in np.flatnonzero(paragraphs):
        counts["sizes"][row][0] += int(paragraphs[row])
        counts["sizes"][row][1] += int(characters[row])
    counts["paragraphs"] += len(cut.starts)
    kept = np.flatnonzero(cut.words >= MIN_WORDS)
    if not len(kept):
        return kept, kept, b""
    counts["kept"] += len(kept)
    counts["kept_characters"] += int(lengths[kept].sum())
    shingled, offsets = _shingled(cut, kept)
    made = np.empty((len(kept), COLUMNS), dtype="<u8")
    made[:, :2] = _exact(cut, kept)
    made[:, 2:] = _bands(_signatures(shingled, offsets))
    return cut.starts[kept], cut.ends[kept], made.tobytes()


def span_shingles(data: bytes) -> np.ndarray:
    """The shingles' hashes of one paragraph's text (UTF-8 bytes), sorted and unique: the same as the cut gives
    them, since a paragraph begins and ends where no word goes on past it."""
    array = np.frombuffer(data, dtype=np.uint8)
    edge = np.diff(np.concatenate([[False], _WORD[array], [False]]).astype(np.int8))
    hashes = _word_hashes(_LOWER[array], np.flatnonzero(edge == 1), np.flatnonzero(edge == -1))
    count = max(len(hashes) - SHINGLE + 1, 0)
    with np.errstate(over="ignore"):
        every = np.zeros(count, dtype=_U)
        for at in range(SHINGLE):
            every += hashes[at:at + count] * _SHINGLED[at]
    return np.unique(_mixed(every))


def wanted_shingles(item: list[tuple]) -> list[tuple]:
    """[(key, [the shingles of each span])] of each (key, content, spans) of item, a span [start, end] in characters
    of the content: what a worker process of the check gives back."""
    found = []
    for key, content, spans in item:
        text = content.decode("utf-8")
        found.append((key, [span_shingles(text[start:end].encode("utf-8")) for start, end in spans]))
    return found


def similarity(first: np.ndarray, second: np.ndarray) -> float:
    """The Jaccard similarity of two sets of shingles, each sorted and unique."""
    shared = len(np.intersect1d(first, second, assume_unique=True))
    return shared / (len(first) + len(second) - shared)

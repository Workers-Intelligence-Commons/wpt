"""The paragraphs of a plain text, and what finds their near-duplicates:
the MinHash signature of each one's shingles, cut into LSH bands, and the
shingles themselves, which the real similarity of two paragraphs is
measured on.

A paragraph is the text between blank lines (a line of spaces, tabs or
carriage returns alone counts as blank): it runs from the start of its
first line to the end of its last, its line end excluded, and its places
are counted in characters (Python's str) from the start of the entry, a
piece's from the piece's own start, as the noise job counts them.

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

    signed(item)          (the locations lines, the signature rows, the sizes) of a worker's item of entries
    shingles(content)     {the character where a kept paragraph begins: its shingles, sorted and unique}
    wanted_shingles(item)     the shingles of the paragraphs wanted of each entry of a worker's item
    similarity(a, b)      the Jaccard similarity of two paragraphs' shingles
    PARAMETERS            what decides the signatures, which every delivery records
"""

import json

import numpy as np

SHINGLE = 5  # words a shingle holds
HASHES = 128  # hash functions of a signature
BANDS, ROWS = 16, 8  # an LSH band is ROWS rows of the signature; BANDS * ROWS = HASHES
THRESHOLD = 0.8  # the least Jaccard similarity of two paragraphs' shingles that makes them near-duplicates
MIN_WORDS = 30  # the fewest words a kept paragraph holds: shorter ones (titles, list items, short lines) are many,
# hold little of the text, and are the noise job's to find
SIZES = (0, 1, 5, 10, 20, 30, 50, 100, 200, 500, 1000, 10_000)  # the least words of each row of the sizes' table
COLUMNS = 2 + BANDS  # a signature row: the exact key's two values, then each band's
PARAMETERS = {"shingle": SHINGLE, "hashes": HASHES, "bands": BANDS, "rows": ROWS, "min_words": MIN_WORDS,
              "paragraph": "blank-line", "words": "ascii-alnum-or-non-ascii-lowered", "version": 2}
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


class _Cut:
    """The paragraphs of one content (UTF-8 bytes), as the module says: for every paragraph its first and last
    character (end excluded) and its words; its words' hashes and where each paragraph's begin among them."""

    def __init__(self, content: bytes):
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
        before = np.concatenate([[False], full[:-1]])
        after = np.concatenate([full[1:], [False]])
        starts = line_starts[full & ~before]  # bytes
        ends = line_ends[full & ~after]
        word = _WORD[data]
        edge = np.diff(np.concatenate([[False], word, [False]]).astype(np.int8))
        word_starts, word_ends = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
        self.first_word = np.searchsorted(word_starts, starts)  # each paragraph's first word, among all
        self.words = np.searchsorted(word_starts, ends) - self.first_word
        self.starts, self.ends = characters[starts], characters[ends]
        self.length = int(characters[-1])
        self.hashes = _word_hashes(_LOWER[data], word_starts, word_ends)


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


def signed(item: list[tuple[dict, bytes]]) -> tuple[bytes, bytes, dict]:
    """(the locations lines, the signature rows, the counts) of the entries of an item, each with its content. A
    locations line is {id, revision, piece, spans [[start, end], ...]}, for an entry with a kept paragraph; the
    signature rows are COLUMNS 64-bit values each (little-endian), one a kept paragraph, in the order of the lines'
    spans. The counts: {entries, characters, paragraphs, kept, kept_characters, sizes}."""
    lines, rows = [], []
    counts = {"entries": 0, "characters": 0, "paragraphs": 0, "kept": 0, "kept_characters": 0,
              "sizes": sizes_table()}
    for entry, content in item:
        cut = _Cut(content)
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
            continue
        counts["kept"] += len(kept)
        counts["kept_characters"] += int(lengths[kept].sum())
        shingled, offsets = _shingled(cut, kept)
        made = np.empty((len(kept), COLUMNS), dtype="<u8")
        made[:, :2] = _exact(cut, kept)
        made[:, 2:] = _bands(_signatures(shingled, offsets))
        rows.append(made.tobytes())
        lines.append({"id": entry["id"], "revision": entry["revision"], "piece": entry["piece"],
                      "spans": [[int(start), int(end)] for start, end in zip(cut.starts[kept], cut.ends[kept])]})
    text = "".join(json.dumps(one, ensure_ascii=False, separators=(",", ":")) + "\n" for one in lines)
    return text.encode("utf-8"), b"".join(rows), counts


def shingles(content: bytes) -> dict[int, np.ndarray]:
    """{the character where a kept paragraph of content begins: its shingles' hashes, sorted and unique}."""
    cut = _Cut(content)
    kept = np.flatnonzero(cut.words >= MIN_WORDS)
    shingled, offsets = _shingled(cut, kept)
    return {int(cut.starts[at]): np.unique(shingled[offsets[n]:offsets[n + 1]]) for n, at in enumerate(kept)}


def wanted_shingles(item: list[tuple]) -> list[tuple]:
    """[(entry, {start: its shingles})] of each (entry, content, starts) of item, for the kept paragraphs that begin
    at those starts: what a worker process of the check gives back."""
    found = []
    for entry, content, starts in item:
        held = shingles(content)
        found.append((entry, {start: held[start] for start in starts}))
    return found


def similarity(first: np.ndarray, second: np.ndarray) -> float:
    """The Jaccard similarity of two sets of shingles, each sorted and unique."""
    shared = len(np.intersect1d(first, second, assume_unique=True))
    return shared / (len(first) + len(second) - shared)

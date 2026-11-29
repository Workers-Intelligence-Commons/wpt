"""The pages of the Texts page's filters on a depot shaped like the server's:
how long the first page of each filter takes, and how long the page takes to
fill (50 rows, or the end of the texts matched), reading on after each
partial page as the web app does. It prints a Markdown report, and writes it
to --out when given.

The depot is made by this code from a seed, never from a real depot, in
plain SQL at the code's format, then counted (depot.counts.recount, which
also fills the listings and the title index): `texts` texts in the shares
the server holds, each text's id its number, so its key order is the order
it came in. Texts come in runs of RUN consecutive ids, as a source is added
in one go. Each run has one language tag (en 65%, fr 10%, de 5%, none for
the rest), one license, and one status: admitted in ADMITTED of the runs,
fr runs almost never, under review otherwise. HANSARD of the runs also
have the tag hansard, and are under review but SPECIAL of them, admitted.
NOISE of the texts outside the hansard runs take another status of their
own, and REFUSED of every text is refused, one by one. Texts come as
conversations in batches of BATCH ids, CONVERSATIONS of the batches, else
plain. A text in RARE has the tag rare. A plain text has the score symbols
(a value in [0, 1)) in SYMBOLS of the cases, and QUALITY of the texts the
score quality (a grade 1 to 5). Every text has a title, and no parts.

    uv run python packages/depot/bench/filters.py --texts 5000000 --root .bench-depots --runs 3

The base is made once per size under ROOT/filters-<texts>/base.sqlite and
kept; each run measures a copy (work.sqlite), which `--upgrade` first brings
up to the code's format with `depot upgrade`, reporting the time each step
took. A score filter is a free SQL condition for code whose filter has no
scores.
"""

import argparse
import dataclasses
import shutil
import sys
import time
from pathlib import Path

import apsw

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from common import Bench, say  # noqa: E402

from depot import About, Depot, counts  # noqa: E402
from depot.filters import Filter  # noqa: E402
from depot.schema import FORMAT  # noqa: E402

NAME = "bench"
SEED = 20261129
RUN = 2000  # texts a source adds in one go: consecutive ids
BATCH = 100  # conversations come in batches of this many consecutive ids
CONVERSATIONS = 0.0005  # share of the batches of conversations (the server: 82,513 of 166,988,720 texts)
ADMITTED = 0.137  # share of the runs admitted (the server: 22.8 M of 167 M)
REFUSED = 0.0002  # share of the texts refused, one by one (the server: about 30,000)
NOISE = 0.02  # share of the texts whose status is not their run's
HANSARD, SPECIAL = 0.2, 0.0005  # share of the runs with the tag hansard, and of those admitted
RARE = 0.0001  # share of the texts with the tag rare
SYMBOLS, QUALITY = 0.9, 0.01
LIMIT = 50  # rows of a page
FILL_SECONDS = 120.0  # a page that has not filled after this long is reported as not filled


def _mix(i: int, salt: int) -> float:
    """A number in [0, 1) that depends on i and salt alone (splitmix64)."""
    x = (i * 0x9E3779B97F4A7C15 + salt * 0xBF58476D1CE4E5B9 + SEED) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return ((x ^ (x >> 31)) >> 11) / float(1 << 53)


# each text's fields, from its number i (gen) and its run (i / RUN); h(i, salt) is _mix
_FIELDS = f"""
SELECT i, run,
  CASE WHEN h(run, 1) < 0.65 THEN 'en' WHEN h(run, 1) < 0.75 THEN 'fr' WHEN h(run, 1) < 0.80 THEN 'de' END AS lang,
  CASE WHEN h(run, 2) < 0.95 THEN 'CC0-1.0' ELSE 'CC-BY-4.0' END AS license,
  CASE WHEN h(i / {BATCH}, 3) < {CONVERSATIONS} THEN 'conversation' ELSE 'plain' END AS kind,
  h(run, 15) < {HANSARD} AS hansard,
  CASE WHEN h(i, 4) < {REFUSED} THEN 'refused'
       WHEN h(run, 15) < {HANSARD} THEN (CASE WHEN h(run, 16) < {SPECIAL} THEN 'admitted' ELSE 'under review' END)
       WHEN h(i, 5) < {NOISE} THEN (CASE WHEN h(i, 6) < 0.5 THEN 'admitted' ELSE 'under review' END)
       WHEN h(run, 7) < {ADMITTED} AND NOT (h(run, 1) >= 0.65 AND h(run, 1) < 0.75 AND h(run, 8) > 0.01)
         THEN 'admitted'
       ELSE 'under review' END AS status,
  h(i, 9) < {RARE} AS rare,
  h(i, 10) AS symbols, h(i, 11) < {SYMBOLS} AS scored, h(i, 12) < {QUALITY} AS graded,
  1 + CAST(h(i, 13) * 5 AS INTEGER) AS grade,
  200 + CAST(h(i, 14) * 4000 AS INTEGER) AS length
FROM (SELECT value AS i, value / {RUN} AS run FROM generate_series(:low, :high))
"""


def make(path: Path, texts: int):
    """The base depot of texts texts at path, as the module says."""
    if path.exists():
        path.unlink()
    depot = Depot.new(str(path), About(NAME, "Bench Person", "bench@example.org"))
    depot.db.backup_off()
    depot.db.close()
    con = apsw.Connection(str(path))
    con.create_scalar_function("h", _mix, 2, deterministic=True)
    con.execute("PRAGMA synchronous = OFF; PRAGMA cache_size = -2000000")
    try:
        con.execute("SELECT 1 FROM generate_series(1, 1)").fetchall()
        series = True
    except apsw.SQLError:
        series = False
    if not series:  # an SQLite built without the series extension: the numbers from a recursive query
        fields = _FIELDS.replace("generate_series(:low, :high)",
                                 "(WITH RECURSIVE n(value) AS (SELECT :low UNION ALL SELECT value + 1 FROM n "
                                 "WHERE value < :high) SELECT value FROM n)")
    else:
        fields = _FIELDS
    with con:
        con.execute("INSERT INTO changes (id, kind, made_at) VALUES (2, 'add', '2026-01-01T00:00:00Z')")
        con.execute("INSERT INTO licenses (id, name, text) VALUES ('CC0-1.0', 'CC0 1.0', 'cc0'), "
                    "('CC-BY-4.0', 'CC BY 4.0', 'by')")
        con.execute("INSERT INTO decisions (id, change, status, name, email, accepted, made_at) VALUES "
                    "('bench-1', 2, 'under review', 'Bench Person', 'bench@example.org', 1, "
                    "'2026-01-01T00:00:00Z')")
        con.execute("INSERT INTO numbers (name, last) VALUES ('texts', ?), ('decisions', 1)", (texts,))
    step = 500_000
    began = time.monotonic()
    for low in range(1, texts + 1, step):
        high = min(texts, low + step - 1)
        with con:
            con.execute(f"CREATE TEMP TABLE g AS {fields}", {"low": low, "high": high})
            con.execute(
                "INSERT INTO texts_revisions (id, revision, change, latest, licenses, notice, title, authors, tags, "
                "address, decisions, content_version, scores, status, content_kind, content_length, content_bytes) "
                "SELECT 'bench-' || i, 1, 2, 1, json_array(license), NULL, 'Text ' || i || ' of run ' || run, NULL, "
                "'[]', NULL, '[]', 1, "
                "CASE WHEN (scored AND kind = 'plain') OR graded THEN (SELECT json_group_array(json(s)) FROM ("
                "SELECT json_object('name', 'quality', 'value', grade, 'content_version', 1) AS s WHERE graded "
                "UNION ALL SELECT json_object('name', 'symbols', 'value', symbols, 'content_version', 1) "
                "WHERE scored AND kind = 'plain')) END, "
                "status, kind, length, length FROM temp.g")
            con.execute("INSERT INTO content_lists (id, version, change, kind, parts, length, bytes) "
                        "SELECT 'bench-' || i, 1, 2, kind, '[]', length, length FROM temp.g")
            con.execute("INSERT INTO text_decisions (text, decision, change) SELECT 'bench-' || i, 'bench-1', 2 "
                        "FROM temp.g")
            con.execute("INSERT INTO taggings (text, tag, joined_change, left_change, change) "
                        "SELECT 'bench-' || i, lang, 2, NULL, 2 FROM temp.g WHERE lang IS NOT NULL "
                        "UNION ALL SELECT 'bench-' || i, 'rare', 2, NULL, 2 FROM temp.g WHERE rare "
                        "UNION ALL SELECT 'bench-' || i, 'hansard', 2, NULL, 2 FROM temp.g WHERE hansard")
            con.execute("DROP TABLE temp.g")
        say(f"  {high:,} texts written, {time.monotonic() - began:,.0f} s")
    con.close()
    depot = Depot.open(str(path))
    began = time.monotonic()
    with depot.db.bulk() as write:
        counts.recount(write)
    say(f"  counted, {time.monotonic() - began:,.0f} s")
    depot.db.checkpoint()
    depot.db.close()


def page_cases() -> list[tuple[str, Filter]]:
    """The filters measured: (label, filter)."""
    scored = "scores" in {one.name for one in dataclasses.fields(Filter)}

    def score(name: str, low=None, high=None, where: str = "") -> Filter:
        if scored:
            from depot.filters import Score
            return Filter(scores=(Score(name, low, high),))
        return Filter(where=where)

    return [
        ("every text", Filter()),
        ("kind = conversation", Filter(kinds=("conversation",))),
        ("kind = plain", Filter(kinds=("plain",))),
        ("tag rare", Filter(tags=("rare",))),
        ("score symbols >= 0.999", score("symbols", 0.999, None, "EXISTS (SELECT 1 FROM json_each(scores) s "
                                         "WHERE s.value ->> 'name' = 'symbols' AND s.value ->> 'value' >= 0.999)")),
        ("score quality = 5", score("quality", 5, 5, "EXISTS (SELECT 1 FROM json_each(scores) s "
                                    "WHERE s.value ->> 'name' = 'quality' AND s.value ->> 'value' = 5)")),
        ("score quality (any value)", score("quality", where="EXISTS (SELECT 1 FROM json_each(scores) s "
                                            "WHERE s.value ->> 'name' = 'quality')")),
        ("tag en and under review (both large, much in common)", Filter(tags=("en",), statuses=("under review",))),
        ("tag fr and admitted (both large, little in common)", Filter(tags=("fr",), statuses=("admitted",))),
        ("tag hansard and admitted (both large, very little in common)",
         Filter(tags=("hansard",), statuses=("admitted",))),
        ("tag en and admitted and CC-BY-4.0", Filter(tags=("en",), statuses=("admitted",),
                                                     licenses=("CC-BY-4.0",))),
        ("kind = conversation and admitted", Filter(kinds=("conversation",), statuses=("admitted",))),
        ("tag en and kind = conversation", Filter(tags=("en",), kinds=("conversation",))),
    ]


def fill(depot: Depot, selection: Filter) -> tuple[int, int, bool]:
    """(rows, pages read, whether it ended) of reading pages on after each
    partial one until LIMIT rows or the end, as the web app reads on, cut
    at FILL_SECONDS."""
    rows, pages, after = 0, 0, None
    began = time.perf_counter()
    while True:
        page = depot.search(selection, after=after, limit=LIMIT - rows)
        rows += len(page["rows"])
        pages += 1
        if rows >= LIMIT or page["next"] is None:
            return rows, pages, page["next"] is None
        if time.perf_counter() - began > FILL_SECONDS:
            return rows, pages, False
        after = page["next"]


def measure(bench: Bench):
    for label, selection in page_cases():
        def first(d, _, selection=selection):
            page = d.search(selection, limit=LIMIT)
            return f"{len(page['rows'])} rows{', partial' if page['partial'] else ''}"

        def filled(d, _, selection=selection):
            rows, pages, ended = fill(d, selection)
            return f"{rows} rows in {pages} pages{', the end' if ended else ''}"

        bench.time(f"first page: {label}", first)
        bench.time(f"page filled: {label}", filled, cold=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--texts", type=int, default=5_000_000)
    parser.add_argument("--root", type=Path, default=common.DEFAULT_ROOT)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--upgrade", action="store_true", help="bring the copy up to the code's format first")
    parser.add_argument("--keep", action="store_true", help="measure the work copy as it is, no new copy")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    common.self_ignoring(root)
    folder = root / f"filters-{args.texts}"
    folder.mkdir(parents=True, exist_ok=True)
    base, work = folder / "base.sqlite", folder / "work.sqlite"
    if not base.exists():
        say(f"making the base of {args.texts:,} texts at format {FORMAT}: {base}")
        began = time.monotonic()
        make(base, args.texts)
        say(f"made in {time.monotonic() - began:,.0f} s, {base.stat().st_size / 1e9:,.2f} GB")
    header = [f"Machine: {common.machine()}", f"Depot: {args.texts:,} texts, code's format {FORMAT}"]
    if not args.keep:
        for one in folder.glob("work.sqlite*"):
            if one.is_dir():
                shutil.rmtree(one)
            else:
                one.unlink()
        shutil.copyfile(base, work)
        if args.upgrade:
            say("upgrading the copy")
            common.drop_cache(work)
            began = time.monotonic()
            Depot.upgrade(str(work))[0].db.close()
            took = time.monotonic() - began
            header.append(f"Upgrade of the copy: {took:,.1f} s, the file {base.stat().st_size / 1e9:,.2f} GB -> "
                          f"{work.stat().st_size / 1e9:,.2f} GB")
    bench = Bench(work, args.runs)
    header.append(f"File: {work.stat().st_size / 1e9:,.2f} GB; cold runs drop the file from the page cache"
                  + (" (tmpfs: cold equals warm)" if common.on_tmpfs(work) else ""))
    try:
        measure(bench)
    finally:
        bench.close()
    text = common.report("Filter pages", bench, header)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

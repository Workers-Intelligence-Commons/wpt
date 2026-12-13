"""The report of a model folder: one table of every score its tests left in
evals/, and, beside a reference folder, the paired gaps and the end note
of what differs without being controlled (docs/evaluation.md, "Results"
and "Comparing two models").

    write(folder, reference=None, seeds=())   the report in the folder's evals/report/: report.md and report.json,
                                              whose "verdict" is wpt.eval.verdict's, None without a reference
    rows(folder, reference=None, seeds=())    the report's rows, as write puts them in the JSON
    adjusted(folder, reference, rows)         the cost-adjusted scores and their difference, as the JSON holds them
    unmeasured(folder)                        the tests the folder's results say were not measured, by reason

The report opens with the tests not measured and why (a corpus with no
held-out part leaves every test of the held-out text unmeasured). Each row
is one score: its test, name, value and error, mark (against its
chance and ceiling), human reference, its
seed spread: the standard deviation of its value across the reference
and the folders of seeds (the reference's order trained with other
seeds), else the published figure the test gave it (not measured), else
unknown; and how many items its fixed set holds, out of how many the test
could read (wpt.eval.sets). With a reference: the reference's value, the
gap paired on the items both hold (wpt.eval.scores.paired), its error, its
two-sided p-value (wpt.eval.sets.p_value), the gap in seed spreads (the gap over
the spread of a difference of two runs, the spread times the square root
of 2) when the spread is known, and whether the gap stays significant
after the Benjamini-Hochberg correction over every score that is no
diagnostic. A
score whose test file or held-out text differs between the two, or whose
models learned from other corpora, is shown and not compared, unless its
test reads the same texts whatever the corpus (its results'
across_corpora); so is one whose models have other vocabularies, unless
its test counts bytes rather than tokens (across_vocabularies); the end
note says why (wpt.eval.differences).

After the scores comes the cost-adjusted score (wpt.eval.cost_adjusted) of
the folder, and of the reference with their difference, its error the
paired gap of fixed_written_texts' bits per byte; each with its three
terms, or the reason it has none.

With a reference, the report ends with the verdict (wpt.eval.verdict):
whether the folder's model is better than the reference over every score
compared, and the scores it gains and loses on.
"""

import json
import math
import statistics
from pathlib import Path

from wpt_model.notice import EVALS_NAME

from . import cost_adjusted
from . import verdict as verdicts
from .differences import corpus_of, differences, held_key, records, vocabulary_of
from .scores import AT_FLOOR, benjamini_hochberg, paired
from .sets import p_value

FOLDER = "report"  # under the model folder's evals/


def _scores(folder: Path) -> dict:
    """{(test, score name): (score record, test record)} of the folder's results."""
    found = {}
    for name, record in records(folder).items():
        for one in record.get("scores") or []:
            found[(name, one["name"])] = (one, record)
    return found


def _spread(key, folders: list) -> float | None:
    values = [scores[key][0]["value"] for scores in folders if key in scores and scores[key][0]["value"] is not None]
    return statistics.stdev(values) if len(values) > 1 else None


def rows(folder, reference=None, seeds=()) -> list[dict]:
    """The report's rows (module docstring), in the order of the tests and of their scores."""
    folder = Path(folder)
    mine = _scores(folder)
    theirs = _scores(Path(reference)) if reference else {}
    runs = [theirs] + [_scores(Path(one)) for one in seeds]
    one_corpus = not reference or corpus_of(folder) == corpus_of(reference)
    one_vocabulary = not reference or vocabulary_of(folder) == vocabulary_of(reference)
    found = []
    for key, (one, record) in mine.items():
        spread, spread_from = (_spread(key, runs), "seeds") if seeds else (one.get("spread"), "published")
        if spread is None:
            spread_from = None
        row = {"test": key[0], "name": key[1], "value": one["value"], "error": one["error"], "mark": one["mark"],
               "chance": one["chance"], "ceiling": one["ceiling"], "human": one["human"], "better": one["better"],
               "unit": one["unit"], "diagnostic": one["diagnostic"], "about": one["about"],
               "seed_spread": spread, "spread_from": spread_from, "read": one.get("read"), "of": one.get("of")}
        if reference:
            other = theirs.get(key)
            row["reference"] = None if other is None else other[0]["value"]
            row["reference_mark"] = None if other is None else other[0]["mark"]
            row["compared"], row["why_not"] = _comparable(record, None if other is None else other[1], one_corpus,
                                                          one_vocabulary)
            if row["compared"] and one.get("items") and other[0].get("items"):
                gap = paired(one["items"], other[0]["items"])
                if gap is not None:
                    row |= {"gap": gap["gap"], "gap_error": gap["error"], "paired_items": gap["items"],
                            "p": p_value(gap["gap"], gap["error"])}
                    if spread:
                        row["z_seeds"] = gap["gap"] / (spread * math.sqrt(2))
            elif row["compared"] and one["value"] is not None and other[0]["value"] is not None:
                row["gap"] = one["value"] - other[0]["value"]
        found.append(row)
    if reference:
        tested = [row for row in found if not row["diagnostic"] and row.get("p") is not None]
        for row, kept in zip(tested, benjamini_hochberg([row["p"] for row in tested])):
            row["significant"] = kept
    return found


def adjusted(folder, reference, found: list) -> dict:
    """The cost-adjusted scores: {"model"} (cost_adjusted.of_folder), and with a reference {"reference",
    "difference"}: cost_adjusted.gap with its p-value, or {"gap": None, "why_not"}; found: rows' rows."""
    mine = cost_adjusted.of_folder(folder)
    if not reference:
        return {"model": mine}
    theirs = cost_adjusted.of_folder(reference)
    row = next((one for one in found if (one["test"], one["name"]) == (cost_adjusted.TEST, cost_adjusted.SCORE)),
               None)
    if mine["score"] is None or theirs["score"] is None:
        difference = {"gap": None, "why_not": "both models need a score"}
    elif not row["compared"]:
        difference = {"gap": None, "why_not": f"{cost_adjusted.TEST} is not compared: {row['why_not']}"}
    elif row.get("gap") is None:
        difference = {"gap": None, "why_not": f"{cost_adjusted.TEST} has no gap"}
    else:
        difference = cost_adjusted.gap(mine, theirs, row["gap"], row.get("gap_error"))
        difference["p"] = p_value(difference["gap"], difference["error"])
    return {"model": mine, "reference": theirs, "difference": difference}


def _adjusted_lines(folder, reference, scores: dict) -> list:
    lines = ["## Cost-adjusted score", "",
             f"Bits per byte on the written fixed texts + {cost_adjusted.FOOTPRINT_WEIGHT} × log2(usage footprint, "
             f"in bytes) + {cost_adjusted.COMPUTE_WEIGHT} × log2(training compute, in FLOPs); lower is better. "
             "Only the difference between two models means something; its error is that of the paired bits per "
             "byte. The weights are provisional (wpt.eval.cost_adjusted).", "",
             "| model | score ± error | bits per byte | footprint term | compute term | footprint: held, active "
             "| training FLOPs |", "| --- | --- | --- | --- | --- | --- | --- |"]
    named = [(Path(folder).name, scores["model"])] + ([(Path(reference).name, scores["reference"])]
                                                       if reference else [])
    missing = []
    for name, one in named:
        if one["score"] is None:
            missing.append(f"- {name}: no cost-adjusted score: {one['reason']}.")
            continue
        error = "" if one["error"] is None else f" ± {one['error']:.4f}"
        footprint = one["footprint"]
        lines.append(f"| {name} | {one['score']:.4f}{error} | {one['bits_per_byte']:.4f} | "
                     f"{one['footprint_term']:.4f} | {one['compute_term']:.4f} | {footprint['footprint']:,.0f}: "
                     f"{footprint['held']:,.0f}, {footprint['active']:,.0f} | {one['compute']:.4g} |")
    difference = scores.get("difference")
    if difference and difference["gap"] is not None:
        error = "" if difference["error"] is None else f" ± {difference['error']:.4f}"
        p = "" if difference["p"] is None else f", p {difference['p']:.2g}"
        lines.append(f"| difference{p} | {difference['gap']:+.4f}{error} | {difference['bits_per_byte']:+.4f} | "
                     f"{difference['footprint_term']:+.4f} | {difference['compute_term']:+.4f} | | |")
    elif difference:
        missing.append(f"- The difference is not given: {difference['why_not']}.")
    return lines + ([""] + missing if missing else [])


def unmeasured(folder) -> dict:
    """{reason: [result names]} of the folder's results that say they were not measured."""
    found = {}
    for name, record in records(Path(folder)).items():
        data = record.get("data") or {}
        if data.get("measured") is False:
            found.setdefault(data.get("reason", "no reason given"), []).append(name)
    return found


def _unmeasured_lines(folder, label) -> list:
    lines = []
    for reason, names in unmeasured(folder).items():
        lines.append(f"- {label}: **{', '.join(names)} not measured**: {reason}.")
    return lines


def _comparable(record, other, one_corpus, one_vocabulary) -> tuple[bool, str | None]:
    if other is None:
        return False, "the reference has no such score"
    if record.get("file_sha256") != other.get("file_sha256"):
        return False, "another test file"
    if not one_corpus and not (record.get("across_corpora") and other.get("across_corpora")):
        return False, "another corpus"
    if not one_vocabulary and not (record.get("across_vocabularies") and other.get("across_vocabularies")):
        return False, "another vocabulary"
    if held_key(record.get("held_out")) != held_key(other.get("held_out")):
        return False, "other held-out texts"
    seeds = [((one.get("data") or {}).get("reading") or {}).get("seed") for one in (record, other)]
    if seeds[0] != seeds[1]:
        return False, "another set of items"
    return True, None


def _number(value) -> str:
    if value is None:
        return ""
    return f"{value:,.0f}" if abs(value) >= 1e4 else f"{value:.4g}"


def _value(row) -> str:
    if row["value"] is None:
        return ""
    error = "" if row["error"] is None else f" ± {_number(row['error'])}"
    return f"{_number(row['value'])}{error}"


def markdown(folder, reference, found: list, note: list, seeds, scores: dict, judged: dict | None = None) -> str:
    folder = Path(folder)
    lines = [f"# Report: {folder.name}", ""]
    missing = _unmeasured_lines(folder, folder.name) + (
        _unmeasured_lines(Path(reference), Path(reference).name) if reference else [])
    if missing:
        lines += ["## Not measured", ""] + missing + [""]
    if reference:
        invalid = [entry for entry in note if entry["invalid"]]
        lines += [f"Compared with **{Path(reference).name}**. "
                  + ("**The comparison is not valid: " + " ".join(entry["text"] for entry in invalid) + "** "
                     if invalid else "")
                  + f"Read the end note, *What differs without being controlled*: {len(note)} entries.", ""]
    lines += ["Seed spread: "
              + (f"measured from {len(seeds) + 1} runs." if seeds else
                 "not measured: the published figures of docs/knowledge/run-to-run-spread.md where one fits, "
                 "unknown otherwise.")
              + " Read: the items of each test's fixed set, out of how many it could read (wpt.eval.sets); "
                "every model reads the same set, picked once in the order drawn from one seed."
              + " Mark: at floor or at ceiling within 2 errors of chance or of the ceiling; a score at floor tells "
                "nothing of the model.", ""]
    criteria = [row for row in found if not row["diagnostic"]]
    diagnostics = [row for row in found if row["diagnostic"]]
    head = "| test | score | value ± error | mark | chance | ceiling | human | seed spread | read |"
    rule = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    if reference:
        head += " reference | gap ± error | p | z in spreads | significant |"
        rule += " --- | --- | --- | --- | --- |"
    lines += ["## Scores", ""]
    lines += [head, rule] + [_line(row, reference) for row in criteria] if criteria else ["No test left a score."]
    if diagnostics:
        lines += ["", "## Diagnostics", "", "Shown to explain the scores, never a criterion of a decision.", "",
                  head, rule] + [_line(row, reference) for row in diagnostics]
    floor = [row for row in criteria if row["mark"] == AT_FLOOR]
    lines += ["", f"{len(criteria)} scores, {len(floor)} at floor, "
                  f"{sum(row['mark'] == 'at ceiling' for row in criteria)} at ceiling; {len(diagnostics)} "
                  "diagnostics."]
    lines += [""] + _adjusted_lines(folder, reference, scores)
    if reference:
        lines += ["", "## What differs without being controlled", ""]
        lines += [f"- {'**' if entry['invalid'] else ''}{entry['text']}{'**' if entry['invalid'] else ''}"
                  for entry in note] or ["- Nothing found."]
    if judged:
        lines += ["", "## Verdict", "", verdicts.line(judged, folder.name, Path(reference).name)]
    return "\n".join(lines) + "\n"


def _line(row, reference) -> str:
    spread = "unknown" if row["seed_spread"] is None else _number(row["seed_spread"]) + (
        " (published)" if row.get("spread_from") == "published" else "")
    read = "" if row.get("read") is None else f"{row['read']:,} of {row['of']:,}"
    cells = [row["test"], row["name"] + (f" ({row['unit']})" if row["unit"] else ""), _value(row), row["mark"],
             _number(row["chance"]), _number(row["ceiling"]), _number(row["human"]), spread, read]
    if reference:
        if not row.get("compared"):
            cells += [_number(row.get("reference")), f"not compared: {row.get('why_not')}", "", "", ""]
        else:
            gap = "" if row.get("gap") is None else _number(row["gap"]) + (
                "" if row.get("gap_error") is None else f" ± {_number(row['gap_error'])}")
            cells += [_number(row.get("reference")), gap, "" if row.get("p") is None else f"{row['p']:.2g}",
                      "" if row.get("z_seeds") is None else f"{row['z_seeds']:.2f}",
                      {True: "yes", False: "no"}.get(row.get("significant"), "")]
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def write(folder, reference=None, seeds=()) -> tuple[Path, Path]:
    """The report as Markdown and as JSON in the folder's evals/report/: (both paths)."""
    folder = Path(folder)
    file = folder / EVALS_NAME / FOLDER / "report.md"
    found = rows(folder, reference, seeds)
    note = differences(folder, Path(reference), seeds_known=bool(seeds)) if reference else []
    scores = adjusted(folder, reference, found)
    invalid = any(entry["invalid"] for entry in note)
    judged = verdicts.verdict(found, scores, invalid) if reference else None
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(markdown(folder, reference, found, note, seeds, scores, judged), encoding="utf-8",
                    newline="\n")
    data = {"model": folder.name, "reference": None if reference is None else Path(reference).name,
            "seeds": [Path(one).name for one in seeds], "rows": found, "cost_adjusted": scores, "differences": note,
            "not_measured": unmeasured(folder), "invalid": invalid, "verdict": judged}
    path = file.with_suffix(".json")
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    return file, path


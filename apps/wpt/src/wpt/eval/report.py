"""The report of a model folder: one table of every score its tests left in
evals/, and, beside a reference folder, the paired gaps and the end note
of what differs without being controlled (docs/evaluation.md, "The
report").

    write(folder, reference=None, seeds=())   the report in the folder's evals/report/: report.md and report.json
    rows(folder, reference=None, seeds=())    the report's rows, as write puts them in the JSON
    unmeasured(folder)                        the tests the folder's results say were not measured, by reason

The report opens with the tests not measured and why (a corpus with no
held-out part leaves every test of the held-out text unmeasured). Each row
is one score: its test (with its split, dev or test, for a test run once a
split), name, value and error, mark (against its
chance and ceiling), human reference, the split it was measured on, its
seed spread: the standard deviation of its value across the reference
and the folders of seeds (the reference's order trained with other
seeds), else the published figure the test gave it (not measured), else
unknown; and how many items it read, out of how many, and why it stopped
(wpt.eval.sequential). With a reference: the reference's value, the gap
paired on the items both hold (wpt.eval.scores.paired), its error, a
p-value valid however often the gap was looked at while reading
(wpt.eval.sequential.anytime_p), the gap in seed spreads (the gap over
the spread of a difference of two runs, the spread times the square root
of 2) when the spread is known, and whether the gap stays significant
after the Benjamini-Hochberg correction over every score that is no
diagnostic. A
score whose test file, split or held-out text differs between the two is
shown and not compared; the end note says why (wpt.eval.differences).
"""

import json
import math
import statistics
from pathlib import Path

from wpt_model.notice import EVALS_NAME

from .differences import differences, held_key, records
from .scores import AT_FLOOR, benjamini_hochberg, paired
from .sequential import anytime_p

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
    found = []
    for key, (one, record) in mine.items():
        spread, spread_from = (_spread(key, runs), "seeds") if seeds else (one.get("spread"), "published")
        if spread is None:
            spread_from = None
        row = {"test": key[0], "name": key[1], "value": one["value"], "error": one["error"], "mark": one["mark"],
               "chance": one["chance"], "ceiling": one["ceiling"], "human": one["human"], "better": one["better"],
               "unit": one["unit"], "diagnostic": one["diagnostic"], "about": one["about"], "split": record["split"],
               "seed_spread": spread, "spread_from": spread_from, "read": one.get("read"), "of": one.get("of"),
               "stop": one.get("stop")}
        if reference:
            other = theirs.get(key)
            row["reference"] = None if other is None else other[0]["value"]
            row["reference_mark"] = None if other is None else other[0]["mark"]
            row["compared"], row["why_not"] = _comparable(record, None if other is None else other[1])
            if row["compared"] and one.get("items") and other[0].get("items"):
                gap = paired(one["items"], other[0]["items"])
                if gap is not None:
                    row |= {"gap": gap["gap"], "gap_error": gap["error"], "paired_items": gap["items"],
                            "p": anytime_p(gap["gap"], gap["error"], gap["items"])}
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


def _comparable(record, other) -> tuple[bool, str | None]:
    if other is None:
        return False, "the reference has no such score"
    if record.get("file_sha256") != other.get("file_sha256"):
        return False, "another test file"
    if record.get("split") != other.get("split"):
        return False, "another split"
    if held_key(record.get("held_out")) != held_key(other.get("held_out")):
        return False, "other held-out texts"
    seeds = [((one.get("data") or {}).get("reading") or {}).get("seed") for one in (record, other)]
    if seeds[0] != seeds[1]:
        return False, "another order of the items"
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


def markdown(folder, reference, found: list, note: list, seeds) -> str:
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
    lines += ["Splits: a test of the held-out text or of the probes is measured on each split, its rows named "
              "test.dev and test.test; the dev split is what trials iterate on, the test split what confirms. "
              "Seed spread: "
              + (f"measured from {len(seeds) + 1} runs." if seeds else
                 "not measured: the published figures of docs/knowledge/run-to-run-spread.md where one fits, "
                 "unknown otherwise.")
              + " Read: the items each score read, out of how many, and why the reading stopped "
                "(wpt.eval.sequential); every test reads its items in the order drawn from one seed, the same for "
                "a model and its reference."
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
    if reference:
        lines += ["", "## What differs without being controlled", ""]
        lines += [f"- {'**' if entry['invalid'] else ''}{entry['text']}{'**' if entry['invalid'] else ''}"
                  for entry in note] or ["- Nothing found."]
    return "\n".join(lines) + "\n"


def _line(row, reference) -> str:
    spread = "unknown" if row["seed_spread"] is None else _number(row["seed_spread"]) + (
        " (published)" if row.get("spread_from") == "published" else "")
    read = "" if row.get("read") is None else f"{row['read']:,} of {row['of']:,}: {row['stop']}"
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
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(markdown(folder, reference, found, note, seeds), encoding="utf-8", newline="\n")
    data = {"model": folder.name, "reference": None if reference is None else Path(reference).name,
            "seeds": [Path(one).name for one in seeds], "rows": found, "differences": note,
            "not_measured": unmeasured(folder),
            "invalid": any(entry["invalid"] for entry in note)}
    path = file.with_suffix(".json")
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    return file, path


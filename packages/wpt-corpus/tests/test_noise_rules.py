"""Each noise rule (wpt_corpus.noise.rules) on what it must catch and on
the near misses it must leave, written by hand in the shape of the noise
catalogs' examples."""

import random
import signal
import time

import pytest

from wpt_corpus.noise.detect import found
from wpt_corpus.noise.regions import MATH, Text, _math, last_file
from wpt_corpus.noise.rules import BY_NAME, RULES

REPOSITORY = ("=== src/main.py\nx = [1,   2]  \nprint('a . b')\n"
              "=== package-lock.json\n{\"lockfileVersion\": 3}\n"
              "=== .github/ISSUE_TEMPLATE.md\n<!-- Thanks for helping! -->\nWhat happened?\n"
              "=== LICENSE\nPermission is hereby granted.\n"
              "=== .git/history/071217b7\n"
              "From 071217b7aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa Mon Sep 17 00:00:00 2001\n"
              "From: A Writer <writer@example.org>\nDate: Mon, 6 Jan 2020 10:00:00 +0100\n"
              "Subject: [PATCH] fix: include the ignore files\n\nThey were left out of the archive.\n"
              "---\n src/main.py | 2 +-\n 1 file changed\n\n"
              "diff --git a/src/main.py b/src/main.py\n@@ -1 +1 @@\n-x = 1\n+x = [1,   2]\n")

# rule: (a text, the passages the rule must find in it, a near miss it must leave whole)
CASES = {
    "git-patch": (REPOSITORY,
                  ["---\n src/main.py | 2 +-\n 1 file changed\n\ndiff --git a/src/main.py b/src/main.py\n"
                   "@@ -1 +1 @@\n-x = 1\n+x = [1,   2]\n"],
                  "=== patches/fix.patch\nSubject: a fix\n---\ndiff --git a/a b/a\n"),
    "git-header": (REPOSITORY,
                   ["From 071217b7aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa Mon Sep 17 00:00:00 2001\n",
                    "From: A Writer <writer@example.org>\n", "Date: Mon, 6 Jan 2020 10:00:00 +0100\n"],
                   "=== docs/mail.txt\nFrom: the desk of the editor\nDate: a Monday\n"),
    "generated-file": (REPOSITORY, ["=== package-lock.json\n{\"lockfileVersion\": 3}\n"],
                       "=== data/poems.json\n[{\"title\": \"Night\", \"lines\": [\"The moon\"]}]\n"),
    "machine-line": ("static const int table[] = {\n" + ", ".join(str(n % 256) for n in range(400)) + ",\n};\n",
                     [", ".join(str(n % 256) for n in range(400)) + ",\n"],
                     "| 1 | 2 | 3 |\n" + "the quick brown fox, " * 100 + "\n"),
    "license-file": (REPOSITORY, ["=== LICENSE\nPermission is hereby granted.\n"],
                     "=== docs/licensing.md\nWhich license to choose.\n"),
    "link-target": ("Read [the facts](<https://www.example.org/facts>) today.",
                    ["[", "](<https://www.example.org/facts>)"],
                    "```\n[x](https://example.org)\n```\nSee [note 1] and https://example.org."),
    "internal-link": ("As [Table 1](#T1) shows.", ["[", "](#T1)"], "As Table 1 [above] shows (#1)."),
    "reference-arrow": ("Text.\n\n7. ↑ *\"Twenty Facts\"*. *www.example.org*. Retrieved 2021-09-06.\n- ↑ Ibid.\n\n↑\n",
                        ["↑ ", "↑ ", "↑"],
                        "7. The seventh point.\n- An arrow ↑ inside a line.\n            ↑ AMPAR current\n"
                        "  ↑ NO content\n↑ Significantly higher\n- ↑ / ↓: previous / next PR\n3. ↑ ↓, or move\n"
                        "*↑ and ↓ indicate increases or decreases*\n"),
    "url": ("See https://www.example.org/a and www.example.org.", ["https://www.example.org/a", "www.example.org."],
            "No address here, only words."),
    "navbox-line": ("Towns\n| Alba · Bera · Cora · Dena · Ella · Fara · Gina |\n",
                    ["| Alba · Bera · Cora · Dena · Ella · Fara · Gina |\n"],
                    "- Alba\n- Bera\n| A · B · C |\n**COLOMBIA •** 1♀; Caquetá • Florencia • river • 385 m • gravel • "
                    "G. Rúa legs\n[English](./README.md) · **Português** · [简体中文](./README_CN.md) · [日本語](a) · "
                    "[Site](b) · [Feedback](c)\n"),
    "navbox-links": ("| - v - t - e Ariana Grande songs |  |\n|---|---|\n| - п - о - р Города |  |\n",
                     ["- v - t - e ", "- п - о - р "],
                     "| - 1 - 2 - 3 |\n| - Jan - Feb - Mar |\n| - ۱ - ۲ - ۳ |\nA - b - c - d\n"),
    "template-residue": ("[image] [image] v • d • r\nGminaSHORTDESC:Gmina\n"
                         "Unincorporated community in Ohioشابلون:SHORTDESC:Unincorporated community in Ohio\n",
                         ["v • d • r", "SHORTDESC:Gmina", "شابلون:SHORTDESC:Unincorporated community in Ohio"],
                         "Dev • dr • rest\n"),
    "wikidata-pencil": ("| born | 1900 [[image: Edit this at Wikidata]](<https://www.wikidata.org/wiki/Q1#P569>) |",
                        ["[[image: Edit this at Wikidata]](<https://www.wikidata.org/wiki/Q1#P569>)"],
                        "[[image: A map]](<https://maps.example.org/1>)"),
    "image-placeholder": ("[image]\n\nKronik\n", ["[image]"],
                          "[image: {\\displaystyle x+1}] and [image: A cat]\n!" + "[image](https://example.org/a.png)\n"),
    "invisible-char": ("54.333°N\ufeff / 18.200°E\u200b ខ\u200b", ["\ufeff", "\u200b", "\u200b"],
                       "می\u200cخواهم\u200d ភាសា\u200bខ្មែរ ภาษา\u200bไทย"),
    "empty-table-row": ("| Taxon |  |\n|  |  |\n|---|---|\n| Genus | Apodemus |\n|  |  |\n\n"
                        "| [image] |  |\n|---|---|\n|  |  |\n",
                        ["|  |  |\n", "|  |  |\n", "| [image] |  |\n|---|---|\n|  |  |\n"],
                        "| 3 | 14 | .. | 6 |\n|---|---|---|---|\n| 1 |  |  |  |\n\n|  |  |\n|---|---|\n| a | b |\n\n"
                        "Name|Type\n|---|---|\nmodel|string\n\n         +======+\n         |      |\n"),
    "maintenance-banner": ("Intro.\nThis article **needs additional citations for verification**. Please help.\n"
                           "Body.\n",
                           ["This article **needs additional citations for verification**. Please help.\n"],
                           "The article needs a citation, said the editor.\n\n**CTD** may refer to:\n\n- A thing\n"),
    "mediawiki-markup": ("<span typeof=\"mw:Transclusion\">x</span> {{Infobox town|name=Alba}} "
                         "[[Category:Towns]]\nBorn in 1990.{{Citation needed}}\n| {{Logo}} |\n| {{{Adreza}}} |\n",
                         ["<span typeof=\"mw:Transclusion\">", "{{Infobox town|name=Alba}}", "[[Category:Towns]]",
                          "{{Citation needed}}", "{{Logo}}", "{{{Adreza}}}"],
                         "```\n{{ name }} {{Name}}\n```\n<span class=\"x\">y</span> {{ value }}\n"
                         "ou le modèle {{Référence nécessaire}} sur les passages, `{{Kilde |titel=x}}` et "
                         "`[[Kategori:DBL]]`; insert [[Category:Towns]] instead.\n"
                         "$${\\text{yield (}{{Y}}}_{{i}}$$\n" "c = \\frac{{Cu}}{2} \\mathrm{{Cu}}\n"
                         "$\\documentclass[12pt]{minimal}\n  \\begin{document}$${\\mu }_{{SOLAR}}$$\\end{document}$\n"
                         "# Milestone v{{VERSION}}\n{{PHASE_DETAILS}}\n<rye_> use --format={{Name}} and ${{ x }}\n"),
    "pmc-citation": ("pathology \\[[@CR5],[@CR6]\\] and cytokines. Smith et al. ([@B7]) said, as before^[@R8]^ "
                     "(Ellis et al., [@B9]; Tallon, [@B10]).",
                     [" \\[[@CR5],[@CR6]\\]", " ([@B7])", "^[@R8]^", ", [@B9]", ", [@B10]"],
                     "Write to editor@example.org [^1] or use @decorator.\n\n[^1]: A footnote.\n"
                     "Thanks [@ajsmth](https://github.com/ajsmth) and count(//node[@id='core'])\n"
                     "Comey [@rachel_comey] (10 March 2017), Iro [@iro1151] (4 May 2021), ([#6194] by [@duailibe])\n"
                     "[@duailibe]: https://github.com/duailibe\nfirefox crash [@NP_Shutdown] [@_dl_fini]\n"),
    "pandoc-anchor": ("1. Introduction {#sec1-jcm-09-01995}\nSee [Fig. 2](#f2){ref-type=\"fig\"} and "
                      "[Small]{.smallcaps}.\n",
                      [" {#sec1-jcm-09-01995}", "{ref-type=\"fig\"}", "[", "]{.smallcaps}"],
                      "\\newcommand{\\x}[1]{#1} and $a^{#b}$ and {1, 2}.\n<a> a=${b:${#TEST}+2} and {{.ID}} and "
                      "Xorg.0.log{.old} and total{cluster=\"use\"} 0.0\n"),
    "pandoc-div": ("::: {#F1 .fig}\nA figure.\n:::\n", ["::: {#F1 .fig}\n", ":::\n"],
                   "::: note\nA note.\n:::\n:::tip\nA tip.\n:::\n:::{option} -X\nAn option.\n:::\n"
                   ":::{note}\nA MyST note.\n:::\n"),
    "pandoc-subscript": ("CO~2~ supply and CD4^+^ cells", ["~2~", "^+^"], "~ alone ~ and a^b in $x^2^$"),
    "editorial-footnote": ("Text.\n[^1]: Edited by: An Editor, A University\n[^2]: Reviewed by: A Reviewer\n"
                           "Click here for additional data file.\n",
                           ["[^1]: Edited by: An Editor, A University\n[^2]: Reviewed by: A Reviewer\n"
                            "Click here for additional data file.\n"],
                           "[^1]: The author edited by hand the third chapter.\n[^61]: Edited by C. S. Burne.\n"),
    "end-matter-statement": ("Results.\n\nThe authors declare that they have no competing interests.\n",
                             ["The authors declare that they have no competing interests.\n"],
                             "The interests of the parties compete.\n"),
    "empty-heading": ("# Article\n\n## Conflict of interest {#conf1}\n\n## Publisher's note {#s8}\n\nText.\n",
                      ["## Conflict of interest {#conf1}\n"],
                      "# BOOK I\n\n## Chapter 1\n\nText.\n\n# THE\n\n# HISTORY\n\n# OF ROME\n\nText.\n"
                      "::: {#f7 .fig}\n###### I-131 scan of a patient\n\n###### Figure 8\n\nText.\n"
                      "###### Figure S1. (A) The mRNA level of asprosin.\n\n###### Table 1 Primers\n\nText.\n"
                      "### CHAPTER XVII\n\n### GERMINATING OF SEED\n\nText.\n##### XXI\n\n#### Prima Justina.\n\nText.\n"
                      "## 12\n\n## The next\n\nText.\n## LIVRE III\\[p.135\\]\n\n## Chapitre\n\nTexte.\n"),
    "table-padding": ("  JVS-100      N/A (PAD)       SDF-1\n", ["    ", "     "],
                      "    indented line\n```\nx  =   1\n```\na  b\n>           - Human coronavirus HKU1\n"),
    "irc-nick-change": ("=== Zed18 is now known as Sup_Zero\n[22:01] <ann> bbl\n",
                        ["=== Zed18 is now known as Sup_Zero\n"],
                        "[22:01] <ann> she is now known as the best\n"),
    "irc-status": ("[22:01]  * crack05 is away (Gone)\n[22:02] * bob waves\n",
                   ["[22:01]  * crack05 is away (Gone)\n"],
                   "[22:02] * bob waves\n[22:03] <bob> I am back\n=== .git/history/ab12\nSubject: [PATCH] Fix\n\n"
                   "* parser is back to strict mode\n"),
    "federal-register-header": ("[Federal Register Volume 85, Number 158 (Friday, August 14, 2020)]\n"
                                "[Rules and Regulations]\n[Pages 49596-49600]\n[FR Doc No: 2020-15668]\n\n"
                                "[Docket No. FAA-2020-0001]\nPART 39--[AMENDED]\n0\n1. The authority.\n"
                                "[FR Doc. 2020-15668 Filed 8-13-20; 8:45 am]\nBILLING CODE 6560-50-P\n",
                                ["[Federal Register Volume 85, Number 158 (Friday, August 14, 2020)]\n"
                                 "[Rules and Regulations]\n[Pages 49596-49600]\n[FR Doc No: 2020-15668]\n",
                                 "0\n", "[FR Doc. 2020-15668 Filed 8-13-20; 8:45 am]\nBILLING CODE 6560-50-P\n"],
                                "Scores\n0\n1\n[Docket No. 1]\n"),
    "dot-leader": ("4. Independent Entity Variations............. 139\nPreface....... vii\n",
                   [".............", "......."],
                   "And then.... nothing. Wait...\nI use: ............\n> ..........\nq900.....  it may be\n"
                   "Seibal.......889\n"),
    "rule-line": ("[FR Doc No: 1]\n\n----------------------------------------\n\n  ---- ----- ---\n",
                  ["----------------------------------------\n", "  ---- ----- ---\n"],
                  "A Title\n==========\n\n* * * * *\n```\n----------\n```\n"),
    "trailing-space": ("A line   \nNext\t\n", ["   ", "\t"], "```\ncode   \n```\nclean line\n"),
    "producer-credit": ("```\n\nProduced by A Volunteer and the Online Distributed\nProofreading Team at "
                        "http://www.pgdp.net\n```\n\nText.\n\nProduced by A Volunteer\nfrom page images.\n\nMore.\n",
                        ["```\n\nProduced by A Volunteer and the Online Distributed\nProofreading Team at "
                         "http://www.pgdp.net\n```\n", "Produced by A Volunteer\nfrom page images.\n"],
                        "The play was produced by a small company.\n## Production\n\nProduced by Rick Rubin, each "
                        "release holds two songs.\n\nProduced by Melcot Music:[31]\n```\n[WARNING] Build cache entries "
                        "produced by this build may be incorrect\n```\n```\n    En2: Percentage of En1 produced by "
                        "the organisation\n```\n"),
    "empty-fence": ("Text.\n```\n\n\n\n```\nMore.\n", ["```\n\n\n\n```\n"],
                    "```\nx = 1\n```\n```{image} ../images/x.png\n```\n```release-note NONE\n```\n"),
    "transcriber-note": ("## Transcriber's Note\n\nTypos were fixed.\n\n## Chapter I\n\nIt began.[^1]\n\n"
                         "Transcriber's note: a typo.\n\n[^1]: The author's own note.\n",
                         ["## Transcriber's Note\n\nTypos were fixed.\n\n", "Transcriber's note: a typo.\n\n"],
                         "## Preface\n\nThe author's note on the transcription of names.\n"),
    "page-marker": ("the impracticability \\[Pg 64\\] of it.", [" \\[Pg 64\\]"],
                    "see p. 192 and $x^{945}y$ and \\frac{1}{2}x, Carpenter, p.147n, Kasparov, p. 14D-15D, c.2039 G "
                    "(p.680Ser), {111}A planes, Funding {4}The trial\n"
                    "C~ant~ inventory \\[PgC\\] and uptake \\[Pg C\\]\n"),
    "orphan-footnote-anchor": ("Text.\n\\[335\\]\n\\[336\\]\n", ["\\[335\\]\n\\[336\\]\n"],
                               "\\[722\\] But three ways remain.\n[^1]: A note.\n- Preserve the order\n    [2]\n"),
    "line-end-backslash": ("The rose\\\nis red\\\n", ["\\", "\\"],
                           "```\na \\\nb\n```\n$x \\\\$\n  --name gel \\\n  --image gel\n{X_{0} = A,} \\\\\n"),
    "markdown-escape": ("In 1886\\. the \\* sign and Publisher\\'s note, \\|log2FC\\|", ["\\", "\\", "\\", "\\", "\\"],
                        "```\nprint('\\.')\n```\n$\\{x\\}$ and C:\\\\path | `\\\\` | the sign `\\` |\n"
                        "| a | `A` \\| `B` |\n"),
    "carriage-return": ("one\r\ntwo\r\n", ["\r", "\r"], "one\ntwo\n"),
    "blank-line-run": ("One.\n\n\n\n\nTwo.\n", ["\n\n\n"], "One.\n\nTwo.\n"),
    "tokenised-punctuation": ("PERSON 1: hey . how are you today ?\nwell , fine .\n", [" ", " ", " "],
                              "Comment allez-vous ? Bien ; merci : oui !\n"),
    "anonymiser-placeholder": ("telephone<PHONE_NUMBER>. Mail<EMAIL_ADDRESS>and EC <IP_ADDRESS>",
                               ["<PHONE_NUMBER>", "<EMAIL_ADDRESS>", "<IP_ADDRESS>"],
                               "#include <STDIO_H> and <a_b>"),
    "nul-char": ("Rule\x00 text\x00", ["\x00", "\x00"], "Rule text"),
    "symbols": ("a+b, c_d", ["+", ",", "_"], "Vietnamese ở and Hindi किताब 42"),
    "outside-running-text": ("# Title\nA line of words.\n| a | b |\n", ["# Title\n", "\n| a | b |\n"],
                             "A line of words."),
}


def test_every_rule_has_a_case_and_a_name_used_once():
    assert set(CASES) == set(BY_NAME)
    assert len(BY_NAME) == len(RULES)


@pytest.mark.parametrize("name", list(CASES))
def test_a_rule_finds_its_passages_and_leaves_its_near_misses(name):
    text, wanted, near = CASES[name]
    rule = BY_NAME[name]
    spans = rule.find(Text(text))
    assert [text[start:end] for start, end in spans] == wanted
    assert all(spans[at][1] <= spans[at + 1][0] for at in range(len(spans) - 1))  # in order, none overlapping
    assert rule.find(Text(near)) == []


def test_a_commit_message_that_holds_a_dash_line_keeps_it_and_the_patch_begins_at_the_diffstat():
    """In the shape of the sample's history files: a message's `---` line (before a YAML block, a sign-off, notes)
    is the message's; the patch begins at the `---` line that its diffstat or its first diff follows."""
    message = ("=== .git/history/9f8e7d6c\nSubject: [PATCH] Bump the parser\n\nBumps the parser.\n---\n"
               "updated-dependencies:\n- dependency-name: parser\n  dependency-version: 1.2.3\n...\n\n")
    patch = "---\n parser.lock | 2 +-\n 1 file changed\n\ndiff --git a/parser.lock b/parser.lock\n+x\n"
    no_stat = "---\n\ndiff --git a/parser.lock b/parser.lock\n+x\n"
    for tail in (patch, no_stat):
        text = message + tail
        assert [text[start:end] for start, end in BY_NAME["git-patch"].find(Text(text))] == [tail]


def test_a_table_whose_rows_fill_every_column_is_closed_up_and_one_with_an_empty_cell_is_left_whole():
    """In the shape of the research papers' tables: a full table reads the same once its spaces are closed up and its
    dash line gone; in one whose row leaves a column empty, only the alignment says where each value belongs."""
    full = ("Mean values.\n  Language     Original      SEI\n  ------------ ------------- -----\n"
            "  C            35.9 (36.7)   10.5\n  Rust         43.0 (43.3)   15.8\nThe index.\n")
    gapped = ("Effects.\n                     Patients   Controls   Statistics\n"
              "  ------------------ ---------- ---------- ------------\n"
              "  Old/new hits       CR         34.21      0.057\n  PDW                34.90      10.13\n\n"
              "  False alarms       CR         6.21       0.202\nThe effect.\n")
    for rule in ("table-padding", "rule-line"):
        assert BY_NAME[rule].find(Text(full)) != []
        assert BY_NAME[rule].find(Text(gapped)) == []
    assert BY_NAME["rule-line"].find(Text(full + gapped)) == [(full.index("  ---"), full.index("  C "))]


def test_the_rules_that_are_counted_only_are_those_the_decisions_name():
    counted = {one.name for one in RULES if not one.cut}
    assert counted == {"anonymiser-placeholder", "pandoc-subscript", "license-file", "url", "end-matter-statement",
                       "symbols", "outside-running-text"}
    assert {one.name for one in RULES if not one.noise} == {"symbols", "outside-running-text"}


def test_the_two_measures_give_what_depot_measure_gave():
    """symbols, the share of characters that are neither letters, marks, digits nor white space; running text,
    one less the share outside it (what `depot measure` wrote as its scores)."""
    text = "# Title\nThe river runs north, [image] and [here](<https://example.org>).\n| a | b |\n---\n"
    held = Text(text)
    outside = sum(end - start for start, end in BY_NAME["outside-running-text"].find(held))
    symbols = sum(end - start for start, end in BY_NAME["symbols"].find(held))
    assert text.count("|") + text.count("#") + text.count("-") + 8 <= symbols
    running = len("The river runs north,  and [here.")
    assert len(text) - outside == running


@pytest.mark.parametrize("text", [
    "", "\n\n", "--", "a_b, c!", "!a", "a!", "# Title\nThe river [image] runs.\n| a | b |\n---\nend",
    "[image]\n[here](<https://example.org>) only\n", "Tiếng Việt — l’été é किताब: 東京都!\ń́x\n",
    "  | not a row? \n#\n\n42 43\nwords\n"])
def test_a_measure_tallies_what_it_finds(text):
    for rule in RULES:
        if rule.tally is not None:
            spans = rule.find(Text(text))
            assert rule.tally(Text(text)) == (len(spans), sum(end - start for start, end in spans)), rule.name


# Long runs that no rule may read again from each place in them, in the shapes of the texts that held a slice of
# the noise job for hours: rules that did took from about 25 s to hours on these, and take well under a second now.
LONG_RUNS = {
    "a line of blanks": " \t" * 100_000 + "\n↑ -----\n",
    "blanks before a word": " " * 200_000 + "x \n",
    "dots before a word": "." * 200_000 + "x\n",
    "escaped brackets and no TeX": "\\[" * 100_000 + "\n",
    "comments never closed": "=== .github/ISSUE_TEMPLATE.md\n" + "<!--" * 50_000 + "\n",
}
LONG_RUN_SECONDS = 5


@pytest.mark.parametrize("name", list(LONG_RUNS))
def test_every_rule_reads_a_long_run_in_a_time_that_grows_with_its_length_not_its_square(name):
    def stop(*_):
        raise TimeoutError(f"the rules took more than {LONG_RUN_SECONDS} s on {name}")

    alarm = hasattr(signal, "SIGALRM")  # elsewhere the time is measured once they end
    if alarm:
        before = signal.signal(signal.SIGALRM, stop)
        signal.setitimer(signal.ITIMER_REAL, LONG_RUN_SECONDS)
    start = time.perf_counter()
    try:
        found(LONG_RUNS[name])
    finally:
        if alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, before)
    assert time.perf_counter() - start < LONG_RUN_SECONDS


def test_the_math_found_line_by_line_is_what_the_math_pattern_finds_from_every_place():
    pieces = ["\\[", "\\]", "\\alpha", "\\x", "$", "$$", "a", " ", "\n", "[", "\\"]
    chosen = random.Random(0)
    for _ in range(3000):
        text = "".join(chosen.choice(pieces) for _ in range(chosen.randint(0, 40)))
        assert _math(text) == [one.span() for one in MATH.finditer(text)], text


def test_the_last_file_of_a_text_is_its_last_line_that_begins_one_in_text_or_bytes():
    text = "=== a.md\nx === b.md\n==== c.md\n=== d e\n=== é.md  \nend\n=== f.md"
    assert last_file(text) == (text.index("=== f.md"), "f.md")
    assert last_file(text, 0, text.index("end")) == (text.index("=== é"), "é.md")
    held = text.encode()
    assert last_file(held, 0, held.index(b"end")) == (held.index("=== é".encode()), "é.md")
    assert last_file(text, 0, text.index("=== é")) == (0, "a.md")  # not `x === `, `==== ` nor a path with a space
    assert last_file(text, 1, text.index("=== é")) is None


def test_a_file_line_may_hold_a_path_with_spaces_and_never_a_heading_a_test_log_or_a_nick_change():
    """In the shapes the audit of the snapshot met: paths with spaces (`public/Program Files/...`, a folder whose
    name begins with spaces) begin files; an AsciiDoc or plain heading, a Go test's log and an IRC nick's change do
    not."""
    files = ["=== public/Program Files/EmulatorJs/extractzip.js", "=== notes/my file.md", "=== README.md",
             "=== Program Files.txt", "===       training/README.md", "===  leading.md"]
    others = ["=== Usage ===", "=== Tools and setup", "=== RUN   TestParse/empty", "=== a is now known as b.away",
              "=== rubdos_ is now known as rubdos", "===   Usage", "=== two  spaces/a.md"]
    text = "\n".join(files + others) + "\n"
    assert [path for _, _, path in Text(text).sections] == [one[4:] for one in files]


def test_a_repository_reads_its_markdown_files_as_prose_and_every_other_file_as_code():
    text = "=== README.md\nWords   here\n=== CMakeLists.txt\n# zlib\n\n=== docs/guide.rst\nTitle\n=====\n"
    held = Text(text)
    assert [text[start:end] for start, end in held.code] == [text[text.index("=== CMakeLists"):]]


def test_the_tex_of_a_formula_written_as_a_whole_document_is_math():
    formula = "$\\documentclass[12pt]{minimal}\n  \\begin{document}$${\\mu }_{{SOLAR}}$$\\end{document}$"
    text = "We use " + formula + " to constrain [image: {\\displaystyle {T}_{1}}] it."
    held = Text(text)
    assert [text[start:end] for start, end in held.math] == [formula, "{\\displaystyle {T}_{1}}"]


def test_the_fences_of_a_repository_pair_inside_each_file_so_one_left_open_turns_no_other_inside_out():
    text = Text("=== a.md\nAn example:\n```\nleft open\n=== b.md\nWords , here.\n```bash\ngit add .\n```\n")
    assert BY_NAME["tokenised-punctuation"].find(text) == [(text.text.index(" , "), text.text.index(" , ") + 1)]

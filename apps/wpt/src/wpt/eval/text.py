"""Deterministic readings of a text, the checks of the tests that judge
what a model writes (docs/evaluation.md, "Checks on text"): no model
reads anything here, every check is a rule in code.

    language(text)            "fr", "en" or "other", by the share of the commonest words of each
    genre(text)               "code", "dialogue", "list", "math" or "prose", by the shares of its lines
    features(text)            the shares of lines of each kind genre reads, and whether brackets close
    python_parses(text)       whether text, cut after its last whole line, is Python that ast parses
    unclosed(text)            how many brackets, quotes, LaTeX environments and code fences stay open
    repeated(tokens, n)       the share of runs of n tokens that already appeared earlier
    first_repeat(tokens, n)   where the first run of n tokens that comes back ends, from 1; None
    distinct(samples, n)      the share of distinct runs of n tokens over several samples together
    names(text)               the capitalized words not at the start of a sentence
    years(text)               the numbers of four digits from 1000 to 2099
"""

import ast
import re

WORDS = {
    "fr": set("le la les de des du un une et est en que qui dans pour pas sur au aux avec il elle ils elles nous "
              "vous je ce cette ces son sa ses leur leurs par plus ne se sont été être ont mais ou où donc car comme "
              "aussi très tout tous toute fait faire peut entre sans sous après avant".split()),
    "en": set("the of and to in is that for it with as was on be by this are at from or an which have not has but "
              "had they were their his her its there been would can will one all about more when who what so if "
              "into also than some these".split()),
}
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?", re.UNICODE)
FEWEST = 0.08  # the least share of the commonest words for a text to be of a language
CODE_LINE = re.compile(
    r"^\s*(def |class |import |from \S+ import|return\b|if .*:\s*$|for .*:\s*$|while .*:\s*$|elif |else:|try:|"
    r"except\b|with .*:\s*$|#include|#define|public |private |static |function\b|const |let |var |fn |pub |"
    r"use |package |func |\}|\{|.*[;{]\s*$|.*\)\s*:\s*$|\s*@\w+|.*\s=\s.*\(.*\)\s*$)")
DIALOGUE = re.compile(r"^\s*(—|–|«|\"|“|- [A-ZÀ-Ý«\"“])")
LIST_LINE = re.compile(r"^\s*([-*•]\s+\S|\d{1,3}[.)]\s+\S|[a-z][.)]\s+\S)")
MATH = re.compile(r"(\$[^$\n]+\$|\\\(|\\\[|\\begin\{(equation|align|eqnarray)|\\frac|\\sum|\\int|\\alpha|\\beta|"
                  r"\\mathbb|\^\{|_\{)")
SENTENCE_END = re.compile(r"[.!?…:;]\s*$")
NAME = re.compile(r"\b[A-ZÀ-Ý][a-zà-ÿ]{2,}\b")
YEAR = re.compile(r"(?<!\d)(1\d{3}|20\d{2})(?!\d)")
PAIRS = {"(": ")", "[": "]", "{": "}"}


def language(text: str) -> str:
    """fr, en or other: the language whose commonest words make the largest share of the text's words, when it
    reaches FEWEST; other for a text with too few words or none of either (code, formulas, another language)."""
    words = [word.lower() for word in WORD.findall(text)]
    if len(words) < 5:
        return "other"
    shares = {name: sum(word in common for word in words) / len(words) for name, common in WORDS.items()}
    best = max(shares, key=shares.get)
    return best if shares[best] >= FEWEST else "other"


def features(text: str) -> dict:
    """The share of the text's non-empty lines that look like code, a line of dialogue or an item of a list; the
    share that hold a formula; how many brackets and markers stay open (unclosed)."""
    lines = [line for line in text.split("\n") if line.strip()]
    count = max(len(lines), 1)
    return {"lines": len(lines),
            "code": sum(bool(CODE_LINE.match(line)) for line in lines) / count,
            "dialogue": sum(bool(DIALOGUE.match(line)) for line in lines) / count,
            "list": sum(bool(LIST_LINE.match(line)) for line in lines) / count,
            "math": sum(bool(MATH.search(line)) for line in lines) / count,
            "unclosed": unclosed(text)}


def genre(text: str) -> str:
    """The kind of the text by its lines: code when at least 40% look like code, math when 30% hold a formula,
    dialogue when 30% open a line of dialogue, list when 30% are items of a list, prose otherwise."""
    found = features(text)
    if found["lines"] == 0:
        return "prose"
    if found["code"] >= 0.4:
        return "code"
    if found["math"] >= 0.3:
        return "math"
    if found["dialogue"] >= 0.3:
        return "dialogue"
    if found["list"] >= 0.3:
        return "list"
    return "prose"


def python_parses(text: str) -> bool:
    """Whether text, cut after its last line break (a line written halfway left out), parses as Python, or does
    once at most its last three whole lines are left out (a block not finished yet)."""
    lines = text.split("\n")[:-1] if "\n" in text else [text]
    for drop in range(0, min(4, len(lines))):
        source = "\n".join(lines[:len(lines) - drop])
        if not source.strip():
            return False
        try:
            ast.parse(source)
            return True
        except (SyntaxError, ValueError):
            continue
    return False


def unclosed(text: str) -> int:
    """How many of the text's (, [ and {, \\begin{...}, $ of inline math and ``` fences stay open at its end
    (a closing one with nothing open counts as one too)."""
    stack, wrong = [], 0
    for character in text:
        if character in PAIRS:
            stack.append(PAIRS[character])
        elif character in PAIRS.values():
            if stack and stack[-1] == character:
                stack.pop()
            else:
                wrong += 1
    environments = len(re.findall(r"\\begin\{", text)) - len(re.findall(r"\\end\{", text))
    dollars = len(re.findall(r"(?<!\\)\$", text.replace("$$", ""))) % 2
    fences = text.count("```") % 2
    return len(stack) + wrong + abs(environments) + dollars + fences


def runs(tokens, size: int) -> list[tuple]:
    return [tuple(tokens[start:start + size]) for start in range(len(tokens) - size + 1)]


def repeated(tokens, size: int = 4) -> float:
    """The share of the runs of size tokens that appeared earlier in tokens (0 when there is no run)."""
    seen, again = set(), 0
    found = runs(tokens, size)
    for run in found:
        again += run in seen
        seen.add(run)
    return again / len(found) if found else 0.0


def first_repeat(tokens, size: int = 8) -> int | None:
    """The place, from 1, of the last token of the first run of size tokens that appeared earlier in tokens
    (overlapping it or not); None when none did."""
    seen = set()
    for start, run in enumerate(runs(tokens, size)):
        if run in seen:
            return start + size
        seen.add(run)
    return None


def distinct(samples, size: int = 4) -> float | None:
    """The share of distinct runs of size tokens among every run of the samples together: near 1 when the samples
    differ, 1 / len(samples) when they are one text written again; None when they hold no run."""
    found = [run for sample in samples for run in runs(sample, size)]
    return len(set(found)) / len(found) if found else None


def names(text: str) -> list[str]:
    """The capitalized words of three letters or more that do not start a sentence, in order."""
    found = []
    for match in NAME.finditer(text):
        before = text[:match.start()].rstrip()
        if before and not SENTENCE_END.search(before) and not before.endswith(("\n", "«", "\"", "“", "—")):
            found.append(match.group())
    return found


def years(text: str) -> list[int]:
    return [int(one) for one in YEAR.findall(text)]

"""What the probes' makers share: the Item they return, the drawing of
wrong answers, French articles, and the neutral sentences put between a
fact and the question on it."""

from . import Item
from .words import FILLER

def item(prompt, expected, distractors=(), **fields) -> Item:
    return Item(family="", language="", level=0, prompt=prompt, expected=tuple(expected),
                distractors=tuple(distractors), **fields)


def others(draw, pool, exclude, count):
    """count members of pool other than those of exclude, drawn."""
    left = [one for one in dict.fromkeys(pool) if one not in exclude]
    return draw.sample(left, min(count, len(left)))


# French articles and contractions
def the(gender, noun):
    """le, la or l' before noun."""
    return ("l'" if noun[0].lower() in "aeiouhéèêâîôû" else ("le " if gender == "m" else "la ")) + noun


def of(country):
    """de before a French country with its article: du, de la, de l', des."""
    if country.startswith("le "):
        return "du " + country[3:]
    if country.startswith("les "):
        return "des " + country[4:]
    return "de " + country


def capitalized(text):
    return text[:1].upper() + text[1:]


def filler(language, draw, count):
    """count of the neutral sentences of FILLER, drawn (repeated when more are asked than it holds)."""
    pool = FILLER[language]
    return " ".join(draw.choice(pool) for _ in range(count))


LEVEL_FILLER = {1: 2, 2: 10, 3: 40}  # neutral sentences between a fact and the question on it, by level
COUNT_OF_LEVEL = {1: 2, 2: 3, 3: 5}  # items of an announced list, words repeated, by level


FRAMES = {"fr": ["{name} raconte : ", "Dans son carnet, {name} a noté : ", "Extrait d'un cahier d'école. ",
                 "Note du jour. ", "{name} écrit à un ami : ", "Petit rappel. "],
          "en": ["{name} says: ", "In a notebook, {name} wrote: ", "From a school exercise book. ",
                 "Note of the day. ", "{name} writes to a friend: ", "A quick reminder. "]}


def lead(language, draw) -> str:
    """A neutral start before a prompt, drawn: nothing, a sentence of FILLER, or a frame naming a person."""
    from .words import NAMES
    kind = draw.randrange(3)
    if kind == 0:
        return ""
    if kind == 1:
        return draw.choice(FILLER[language]) + " "
    return draw.choice(FRAMES[language]).format(name=draw.choice(NAMES[language]))


def led(maker):
    """maker, its prompts after a neutral start (lead); a confidence item's real prompt after the same start.
    A pair's sentences, which follow nothing, are left as they are."""
    from dataclasses import replace

    def make(language, level, draw):
        found = maker(language, level, draw)
        if found is None or found.kind == "pair":
            return found
        start = lead(language, draw)
        extra = dict(found.extra)
        if "real" in extra:
            extra["real"] = start + extra["real"]
        return replace(found, prompt=start + found.prompt, extra=extra)
    make.__name__, make.__doc__ = maker.__name__, maker.__doc__
    return make

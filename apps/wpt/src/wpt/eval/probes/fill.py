"""What the probes' makers share: the Item they return, the drawing of
wrong answers, the scales their difficulty cursors grow on, French and
English articles and agreement, and the neutral sentences put between a
fact and the question on it."""

from . import Item
from .words import FILLER, MEN, WOMEN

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


def de(name):
    """de before a French name, or d' before a vowel or a silent h."""
    return ("d'" if name[0].lower() in "aeiouhéèêâîôû" else "de ") + name


def a(noun):
    """a or an before an English noun."""
    return ("an " if noun[0].lower() in "aeiou" else "a ") + noun


def person(language, draw, exclude=()):
    """(a first name, its gender "m" or "f"), drawn from MEN and WOMEN, none of exclude."""
    gender = draw.choice("mf")
    return draw.choice([one for one in (MEN if gender == "m" else WOMEN)[language] if one not in exclude]), gender


def agreed(gender, masculine, feminine):
    """masculine or feminine, as gender ("m" or "f") asks."""
    return masculine if gender == "m" else feminine


def capitalized(text):
    return text[:1].upper() + text[1:]


def filler(language, draw, count):
    """count of the neutral sentences of FILLER, drawn (repeated when more are asked than it holds)."""
    pool = FILLER[language]
    return " ".join(draw.choice(pool) for _ in range(count))


# the scales a difficulty cursor grows on, by level from 1, with no upper bound
def counted(level):
    """1, 2, 3, 4, 6, 8, 12, 16, 24, ...: each level about 1.4 times the one before."""
    if level <= 2:
        return level
    return 2 ** (level // 2) if level % 2 == 0 else 3 * 2 ** ((level - 3) // 2)


def doubled(level):
    """0, 1, 2, 4, 8, ...: twice the level before, from none."""
    return 0 if level == 1 else 2 ** (level - 2)


FRAMES = {"fr": ["{name} raconte : ", "Dans son carnet, {name} a noté : ", "Extrait d'un cahier d'école. ",
                 "Note du jour. ", "{name} écrit à un ami : ", "Petit rappel. "],
          "en": ["{name} says: ", "In a notebook, {name} wrote: ", "From a school exercise book. ",
                 "Note of the day. ", "{name} writes to a friend: ", "A quick reminder. "]}


def lead(language, draw, text="") -> str:
    """A neutral start before a prompt, drawn: nothing, a sentence of FILLER, or a frame naming a person text does
    not name."""
    from .words import NAMES
    kind = draw.randrange(3)
    if kind == 0:
        return ""
    if kind == 1:
        return draw.choice(FILLER[language]) + " "
    return draw.choice(FRAMES[language]).format(name=draw.choice([one for one in NAMES[language] if one not in text]))


def led(maker):
    """maker, its prompts after a neutral start (lead); a confidence item's real prompt, and a twin, after the same
    start. A pair's sentences, which follow nothing, are left as they are."""
    from dataclasses import replace

    def make(language, level, draw):
        found = maker(language, level, draw)
        if found is None or found.kind == "pair":
            return found
        start = lead(language, draw, found.prompt + found.extra.get("real", "") + found.extra.get("twin", ""))
        extra = {key: start + value if key in ("real", "twin") else value for key, value in found.extra.items()}
        return replace(found, prompt=start + found.prompt, extra=extra)
    make.__name__, make.__doc__ = maker.__name__, maker.__doc__
    return make

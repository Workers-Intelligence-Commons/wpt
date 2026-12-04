"""Hand-written openings of documents, in French and English, for the test
continuations to make a model write after: text written here, never a corpus's.

    openings(count)          up to count openings, taken in turn from each genre and language

Each opening is a template of one genre (a story, a letter, a news item,
an encyclopedia entry, a recipe, a dialogue, a list, Python code) filled
from the word lists of wpt.eval.probes.words by a draw seeded with its
template's number and its draw's, DRAWS draws of each, hundreds of distinct
openings of each genre and language. An opening is of the dev or the test
split by the sha256 of its text, as a probe is (wpt.eval.probes.split_of).
"""

import hashlib
import random
from dataclasses import dataclass

from .fill import a, agreed, de, person, the
from .words import ANIMALS, CITIES, JOBS, TOPICS

DRAWS = 600  # draws of each template


@dataclass(frozen=True)
class Opening:
    id: str  # "opening:" and the sha256 of its text, 16 hex digits
    genre: str  # what the template writes, also the share it is counted in
    language: str
    text: str


PLURALS = {"fish": "fish", "sheep": "sheep", "fox": "foxes"}  # English animals whose plural is not theirs and s
PETS = {"fr": ["chat", "chien", "lapin"], "en": ["cat", "dog", "rabbit"]}  # animals that wait at a door


def _ordinal(day: int) -> str:
    """An English ordinal: 1st, 2nd, 3rd, 4th, 11th, 21st, etc."""
    suffix = "th" if day % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


def _fill(rng, language: str) -> dict:
    name, gender = person(language, rng)
    other, other_gender = person(language, rng, exclude=(name,))
    lines, _ = rng.choice(TOPICS[language])
    animal = rng.choice(ANIMALS[language])
    job = rng.randrange(len(JOBS[language]))
    day = rng.randrange(2, 28)
    found = {"name": name, "other": other, "city": rng.choice(CITIES[language]), "animal": animal,
             "pet": rng.choice(PETS[language]), "fact": " ".join(lines), "year": rng.randrange(1890, 2020), "day": day, "number": rng.randrange(3, 12)}
    if language == "fr":
        found |= {"job": agreed(gender, *JOBS["fr"][job]), "un": agreed(gender, "un", "une"),
                  "Un": agreed(gender, "Un", "Une"),
                  "e": agreed(gender, "", "e"), "dear": agreed(other_gender, "Cher", "Chère"),
                  "of_name": de(name), "of_other": de(other),
                  "the_animal": the("m", animal)}
    else:
        found |= {"job": JOBS["en"][job], "a_job": a(JOBS["en"][job]),
                  "ordinal": _ordinal(day), "animals": PLURALS.get(animal, animal + "s")}
    return found


TEMPLATES = [  # (genre, language, template)
    ("story", "fr", "Il était une fois, à {city}, {un} {job} nommé{e} {name}. Chaque matin, avant le lever du soleil,"),
    ("story", "fr", "Ce soir-là, {name} rentra plus tard que d'habitude. Son {pet} l'attendait devant la porte, et"),
    ("story", "en", "Once upon a time, in {city}, there lived {a_job} called {name}. Every morning, before sunrise,"),
    ("story", "en", "That evening {name} came home later than usual. The {pet} was waiting by the door, and"),
    ("letter", "fr", "{city}, le {day} mars {year}\n\n{dear} {other},\n\nJe t'écris enfin pour te raconter"),
    ("letter", "en", "{city}, {day} March {year}\n\nDear {other},\n\nI am writing at last to tell you"),
    ("news", "fr", "{city} — {Un} {job} de la ville a été récompensé{e} hier pour son travail auprès des habitants. "
                   "Selon la mairie,"),
    ("news", "en", "{city} — A local {job} was honoured yesterday for years of work with the town's people. "
                   "According to the council,"),
    ("encyclopedia", "fr", "{fact}\n\nHistoire\n\nÀ {city}, les premières traces écrites du sujet remontent à {year}, quand"),
    ("encyclopedia", "en", "{fact}\n\nHistory\n\nIn {city}, the first written accounts of the subject date from {year}, when"),
    ("recipe", "fr", "Gâteau {of_name} pour {number} personnes\n\nIngrédients :\n- 200 g de farine\n- 3 œufs\n-"),
    ("recipe", "en", "{name}'s cake for {number} people\n\nIngredients:\n- 200 g flour\n- 3 eggs\n-"),
    ("dialogue", "fr", "— Tu as vu {the_animal} {of_other} ? demanda {name}.\n— Non, pourquoi ?\n—"),
    ("dialogue", "en", "\"Have you seen {other}'s {animal}?\" asked {name}.\n\"No, why?\"\n\""),
    ("list", "fr", "Choses à faire avant de partir à {city} :\n1. Réserver le train\n2. Prévenir {other}\n3."),
    ("list", "en", "Things to do before leaving for {city}:\n1. Book the train\n2. Tell {other}\n3."),
    ("news", "fr", "{city}, le {day} mai {year} — {name}, {job} depuis {number} ans, a reçu hier les habitants "
                   "sur son lieu de travail. Venu{e} avec {other},"),
    ("news", "en", "{city}, {day} May {year} — {name}, {a_job} for {number} years, welcomed the town to the workplace "
                   "yesterday. Standing beside {other},"),
    ("recipe", "fr", "Soupe du {day} mars pour {number} personnes, comme la faisait {other}\n\n1. Couper les légumes.\n2."),
    ("recipe", "en", "Soup for {number} people, the way {other} made it on the {ordinal} of March\n\n"
                     "1. Cut the vegetables.\n2."),
    ("list", "fr", "Liste {of_name} pour le {day} :\n- appeler {other}\n- passer à {city}\n-"),
    ("list", "en", "{name}'s list for the {ordinal}:\n- call {other}\n- stop in {city}\n-"),
    ("code", "en", "class Account:\n    \"\"\"The account {name} opened in {city} in {year}.\"\"\"\n\n"
                   "    def __init__(self, owner=\"{other}\", balance={number}):\n"),
    ("code", "fr", "def prix_total(articles, remise={number}):\n    \"\"\"Le total des achats {of_name} à {city}, le "
                   "{day}.\"\"\"\n    total = 0\n    for article in articles:\n"),
    ("code", "en", "def count_{animals}(rows):\n    \"\"\"How many rows of the farm in {city} name a {animal}.\"\"\"\n"
                   "    total = 0\n    for row in rows:\n"),
    ("code", "fr", "import datetime\n\nvisites = []  # les visites {of_name} à {city}\n\n\ndef ajoute(jour, heure):\n"
                   "    if heure < 8:\n        return None\n    for visite in visites:\n"),
]


def openings(count: int) -> list[Opening]:
    """Up to count distinct openings, taken in turn from each (genre, language)."""
    groups = {}
    for number, (genre, language, template) in enumerate(TEMPLATES):
        found = groups.setdefault((genre, language), [])
        for draw in range(DRAWS):
            text = template.format(**_fill(random.Random(f"opening:{number}:{draw}"), language))
            if all(text != one.text for one in found):
                key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
                found.append(Opening(f"opening:{key}", genre, language, text))
    taken, turn = [], 0
    while len(taken) < count and any(turn < len(group) for group in groups.values()):
        taken += [group[turn] for _, group in sorted(groups.items()) if turn < len(group)]
        turn += 1
    return taken[:count]

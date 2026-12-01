"""Hand-written openings of documents, in French and English, for the test
continuations to make a model write after (docs/evaluation.md,
"Continuations"): text written here, never a corpus's.

    openings(split, count)   up to count openings of the split, taken in turn from each genre and language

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

from .words import ANIMALS, CITIES, JOBS, NAMES, TOPICS

DRAWS = 600  # draws of each template, before the split keeps its share


@dataclass(frozen=True)
class Opening:
    id: str  # "opening:" and the sha256 of its text, 16 hex digits
    genre: str  # what the template writes, also the share it is counted in
    language: str
    text: str


def _fill(rng, language: str) -> dict:
    first, second = rng.sample(NAMES[language], 2)
    lines, topic = rng.choice(TOPICS[language])
    return {"name": first, "other": second, "city": rng.choice(CITIES[language]), "job": rng.choice(JOBS[language]),
            "animal": rng.choice(ANIMALS[language]), "topic": topic, "fact": " ".join(lines),
            "year": rng.randrange(1890, 2020), "day": rng.randrange(2, 28), "number": rng.randrange(3, 12)}


TEMPLATES = [  # (genre, language, template)
    ("story", "fr", "Il était une fois, à {city}, un {job} nommé {name}. Chaque matin, avant le lever du soleil,"),
    ("story", "fr", "Ce soir-là, {name} rentra plus tard que d'habitude. Son {animal} l'attendait devant la porte, et"),
    ("story", "en", "Once upon a time, in {city}, there lived a {job} called {name}. Every morning, before sunrise,"),
    ("story", "en", "That evening {name} came home later than usual. The {animal} was waiting by the door, and"),
    ("letter", "fr", "{city}, le {day} mars {year}\n\nCher {other},\n\nJe t'écris enfin pour te raconter"),
    ("letter", "en", "{city}, {day} March {year}\n\nDear {other},\n\nI am writing at last to tell you"),
    ("news", "fr", "{city} — Un {job} de la ville a été récompensé hier pour son travail auprès des habitants. "
                   "Selon la mairie,"),
    ("news", "en", "{city} — A local {job} was honoured yesterday for years of work with the town's people. "
                   "According to the council,"),
    ("encyclopedia", "fr", "{fact} Histoire\n\nÀ {city}, les premières traces écrites remontent à {year}, quand"),
    ("encyclopedia", "en", "{fact} History\n\nIn {city}, the first written accounts date from {year}, when"),
    ("recipe", "fr", "Gâteau de {name} pour {number} personnes\n\nIngrédients :\n- 200 g de farine\n- 3 œufs\n-"),
    ("recipe", "en", "{name}'s cake for {number} people\n\nIngredients:\n- 200 g flour\n- 3 eggs\n-"),
    ("dialogue", "fr", "— Tu as vu le {animal} de {other} ? demanda {name}.\n— Non, pourquoi ?\n—"),
    ("dialogue", "en", "\"Have you seen {other}'s {animal}?\" asked {name}.\n\"No, why?\"\n\""),
    ("list", "fr", "Choses à faire avant de partir à {city} :\n1. Réserver le train\n2. Prévenir {other}\n3."),
    ("list", "en", "Things to do before leaving for {city}:\n1. Book the train\n2. Tell {other}\n3."),
    ("news", "fr", "{city}, le {day} mai {year} — {name}, {job} depuis {number} ans, a ouvert hier les portes de "
                   "son atelier aux habitants. Venue avec {other},"),
    ("news", "en", "{city}, {day} May {year} — {name}, a {job} for {number} years, opened the workshop to the town "
                   "yesterday. Standing beside {other},"),
    ("recipe", "fr", "Soupe du {day} pour {number} personnes, comme la faisait {other}\n\n1. Couper les légumes.\n2."),
    ("recipe", "en", "Soup for {number} people, the way {other} made it on the {day}th\n\n1. Cut the vegetables.\n2."),
    ("list", "fr", "Liste de {name} pour le {day} :\n- appeler {other}\n- passer à {city}\n-"),
    ("list", "en", "{name}'s list for the {day}th:\n- call {other}\n- stop in {city}\n-"),
    ("code", "en", "class Account:\n    \"\"\"The account {name} opened in {city} in {year}.\"\"\"\n\n"
                   "    def __init__(self, owner=\"{other}\", balance={number}):\n"),
    ("code", "fr", "def prix_total(articles, remise={number}):\n    \"\"\"Le total des achats de {name} à {city}, le "
                   "{day}.\"\"\"\n    total = 0\n    for article in articles:\n"),
    ("code", "en", "def count_{animal}s(rows):\n    \"\"\"How many rows of the farm in {city} name a {animal}.\"\"\"\n"
                   "    total = 0\n    for row in rows:\n"),
    ("code", "fr", "import datetime\n\nvisites = []  # les visites de {name} à {city}\n\n\ndef ajoute(jour, heure):\n"
                   "    if heure < 8:\n        return None\n    for visite in visites:\n"),
]


def split_of(text: str) -> str:
    return "dev" if hashlib.sha256(text.encode("utf-8")).digest()[0] % 2 == 0 else "test"


def openings(split: str, count: int) -> list[Opening]:
    """Up to count distinct openings of the split, taken in turn from each (genre, language)."""
    groups = {}
    for number, (genre, language, template) in enumerate(TEMPLATES):
        found = groups.setdefault((genre, language), [])
        for draw in range(DRAWS):
            text = template.format(**_fill(random.Random(f"opening:{number}:{draw}"), language))
            if split_of(text) == split and all(text != one.text for one in found):
                key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
                found.append(Opening(f"opening:{key}", genre, language, text))
    taken, turn = [], 0
    while len(taken) < count and any(turn < len(group) for group in groups.values()):
        taken += [group[turn] for _, group in sorted(groups.items()) if turn < len(group)]
        turn += 1
    return taken[:count]

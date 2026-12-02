"""Answer from the context: does the model answer a question with what a
short text just told it?

Every item is made here from a seed, so no item is in the corpus: a
template of TEMPLATES, filled with names, places, years, numbers and words
drawn from the pools of its language, states one fact, or two of the same
kind, in a short text; a question then asks for one of them in other
words, in one of the FORMATS of its language ("Question : … / Réponse :",
"Question: … / Answer:", "Utilisateur : … / Assistant :", "User: … /
Assistant:"). A document starts before the text (Tokenizer.END), as wpt
chat starts one. Measures, for each format:

- margin: what the cheapest of WRONG other values of the answer's kind
  (the other fact first, when the text states two) costs the model right
  after the prompt, after a space, less what the answer costs, in nats;
  choice: the share of items where the answer costs least; the chance of
  both is what a model that learned nothing gives, which prefers the
  value of fewest tokens (wpt.eval.scores.uniform_choice);
- greedy and sampled: the share of items
  whose answer is in what the model writes after the prompt, up to its
  first line break, at most WRITTEN
  tokens, through its generation cache (wpt_inference.Writer, one row an
  item, stopped at the first token that holds a line break): greedy takes
  the likeliest token each time (top_k 1), sampled draws as wpt chat does
  (wpt_inference.TEMPERATURE and TOP_K, a generator seeded with SEED). The
  answer counts as a whole word, case aside, and when the text states two
  facts the line must not name the other one;
- rank and probability: the median rank (1: the likeliest) and the mean
  probability of the answer's first token, the answer read after a space
  right after the prompt.

The same figures are given for each format and each kind of answer, as
diagnostics. Every score's items are the items, by number. Every item is
read (wpt.eval.sets); choice, greedy and sampled, shares of right
answers, have the published seed spread; each item's sampled line is
drawn from a generator seeded with SEED and the item's number.

Why PROMPTS of each format: a share varies by at most 0.5 from one item to
the next, so the 200 items give each share an error of at most 0.035
(measured on a 32M model: choice 0.56 ± 0.035 against a chance of 0.24),
and each format's, from 50, one of at most 0.07, its figures being
diagnostics.
"""

import math
import random
import re
import statistics

from wpt_inference import TEMPERATURE, TOP_K
from wpt_tokenizer import Tokenizer
from wpt.eval import Result
from wpt.eval.scores import from_values, uniform_choice
from wpt.eval.sets import described, published_spread, read

SEED = 0
PROMPTS = 50  # of each format
WRITTEN = 12  # the most tokens written after a prompt
WRONG = 3  # other values of the answer's kind each item is judged against

FORMATS = {
    "fr": {"question": "Question : {}\nRéponse :", "chat": "Utilisateur : {}\nAssistant :"},
    "en": {"question": "Question: {}\nAnswer:", "chat": "User: {}\nAssistant:"},
}
# (kind of answer, the text, the question, the slot the answer is in, the slot of the other fact or None)
TEMPLATES = {
    "fr": [
        ("city", "{name} habite à {city} depuis {small} ans. Chaque matin, {name} prend le bus pour aller au travail.",
         "Où habite {name} ?", "city", None),
        ("year", "Le pont a été construit en {year} par une entreprise de la région.",
         "En quelle année le pont a-t-il été construit ?", "year", None),
        ("job", "{name} travaille comme {job} dans un quartier tranquille.", "Quel est le métier de {name} ?",
         "job", None),
        ("pet", "{name} a un chien qui s'appelle {pet}. Ils se promènent tous les soirs.",
         "Comment s'appelle le chien de {name} ?", "pet", None),
        ("number", "La réunion aura lieu demain dans la salle {room}, au deuxième étage.",
         "Dans quelle salle aura lieu la réunion ?", "room", None),
        ("color", "La voiture de {name} est {color}. Elle est garée devant la maison.",
         "De quelle couleur est la voiture de {name} ?", "color", None),
        ("number", "Le train pour {city} part du quai {small}.", "De quel quai part le train pour {city} ?",
         "small", None),
        ("city", "{name} habite à {city} et {other_name} habite à {other_city}.", "Où habite {other_name} ?",
         "other_city", "city"),
        ("year", "La première école a ouvert en {year}, et la bibliothèque en {other_year}.",
         "En quelle année la bibliothèque a-t-elle ouvert ?", "other_year", "year"),
    ],
    "en": [
        ("city", "{name} has lived in {city} for {small} years. Every morning, {name} takes the bus to work.",
         "Where does {name} live?", "city", None),
        ("year", "The bridge was built in {year} by a local company.", "When was the bridge built?", "year", None),
        ("job", "{name} works as a {job} in a quiet part of town.", "What is {name}'s job?", "job", None),
        ("pet", "{name} has a dog called {pet}. They go for a walk every evening.",
         "What is the name of {name}'s dog?", "pet", None),
        ("number", "The meeting will take place tomorrow in room {room}, on the second floor.",
         "In which room will the meeting take place?", "room", None),
        ("color", "{name}'s car is {color}. It is parked in front of the house.", "What color is {name}'s car?",
         "color", None),
        ("number", "The train to {city} leaves from platform {small}.",
         "Which platform does the train to {city} leave from?", "small", None),
        ("city", "{name} lives in {city} and {other_name} lives in {other_city}.", "Where does {other_name} live?",
         "other_city", "city"),
        ("year", "The first school opened in {year}, and the library in {other_year}.",
         "When did the library open?", "other_year", "year"),
    ],
}
POOLS = {
    "fr": {
        "name": ["Marie", "Paul", "Julie", "Thomas", "Camille", "Lucas", "Sophie", "Hugo", "Léa", "Louis", "Emma",
                 "Nicolas", "Claire", "Antoine", "Chloé", "Pierre", "Sarah", "Julien", "Laura", "Mathieu"],
        "city": ["Lyon", "Nantes", "Lille", "Bordeaux", "Toulouse", "Marseille", "Strasbourg", "Rennes", "Nice",
                 "Grenoble", "Dijon", "Rouen", "Genève", "Bruxelles", "Montréal", "Tours"],
        "job": ["médecin", "architecte", "journaliste", "dentiste", "pilote", "photographe", "libraire", "juge",
                "peintre", "notaire", "pharmacien", "vétérinaire"],
        "pet": ["Max", "Rocky", "Filou", "Caramel", "Oscar", "Milo", "Biscuit", "Pirate", "Noisette", "Tigre",
                "Plume", "Volt"],
        "color": ["rouge", "bleue", "verte", "noire", "blanche", "jaune", "grise", "rose"],
    },
    "en": {
        "name": ["Mary", "John", "Emma", "James", "Sarah", "David", "Laura", "Peter", "Anna", "Thomas", "Emily",
                 "Daniel", "Kate", "Robert", "Lucy", "Michael", "Alice", "George", "Helen", "Mark"],
        "city": ["London", "Paris", "Berlin", "Madrid", "Rome", "Dublin", "Boston", "Chicago", "Sydney", "Toronto",
                 "Vienna", "Lisbon", "Denver", "Glasgow", "Seattle", "Oxford"],
        "job": ["doctor", "teacher", "baker", "nurse", "pilot", "lawyer", "farmer", "painter", "dentist",
                "journalist", "cook", "driver"],
        "pet": ["Max", "Buddy", "Rocky", "Charlie", "Oscar", "Milo", "Biscuit", "Daisy", "Pepper", "Shadow",
                "Rusty", "Bella"],
        "color": ["red", "blue", "green", "black", "white", "yellow", "grey", "pink"],
    },
}


def slots(language: str, draw) -> dict:
    """One value for every slot a template of language may name: two
    different ones for a kind that a text may state twice."""
    pools = POOLS[language]
    names, cities = draw.sample(pools["name"], 2), draw.sample(pools["city"], 2)
    years = draw.sample(range(1800, 2021), 2)
    return {"name": names[0], "other_name": names[1], "city": cities[0], "other_city": cities[1],
            "year": str(years[0]), "other_year": str(years[1]), "small": str(draw.randint(2, 30)),
            "room": str(draw.randint(100, 999)), "job": draw.choice(pools["job"]), "pet": draw.choice(pools["pet"]),
            "color": draw.choice(pools["color"])}


def others(slot: str, values: dict, other: str | None, language: str, draw) -> list[str]:
    """WRONG values of the kind of the slot, none of them the answer: the text's other fact first, when it states
    two."""
    base = slot.removeprefix("other_")
    pools = POOLS[language]
    pool = {"year": lambda: str(draw.randint(1800, 2020)), "small": lambda: str(draw.randint(2, 30)),
            "room": lambda: str(draw.randint(100, 999))}
    found = [values[other]] if other else []
    while len(found) < WRONG:
        value = pool[base]() if base in pool else draw.choice(pools[base])
        if value != values[slot] and value not in found:
            found.append(value)
    return found


def items(draw) -> list[dict]:
    """PROMPTS items for each format of each language, each its own template and values."""
    found = []
    for language, formats in FORMATS.items():
        for name, form in formats.items():
            for _ in range(PROMPTS):
                kind, text, question, answer, other = draw.choice(TEMPLATES[language])
                values = slots(language, draw)
                found.append({"language": language, "format": f"{language}, {name}", "kind": kind,
                              "prompt": text.format(**values) + "\n\n" + form.format(question.format(**values)),
                              "answer": values[answer], "other": values[other] if other else None,
                              "wrong": others(answer, values, other, language, draw)})
    return found


def named(line: str, value: str) -> bool:
    """Whether line holds value as a whole word, case aside."""
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", line, re.IGNORECASE) is not None


def answers(line: str, item: dict) -> bool:
    """Whether the line the model wrote gives the item's answer: it names
    the answer and not the other fact the text states."""
    return named(line, item["answer"]) and not (item["other"] and named(line, item["other"]))


def line_breaks(tokenizer) -> list[int]:
    """The tokens whose text holds a line break, and the end of a document:
    where a written answer stops."""
    return [Tokenizer.END] + [token for token in range(tokenizer.vocab_size)
                              if token != Tokenizer.END and b"\n" in tokenizer.decode([token])]


def first_line(tokenizer, tokens: list[int]) -> str:
    """The text of tokens up to the first line break or end of a document."""
    if Tokenizer.END in tokens:
        tokens = tokens[:tokens.index(Tokenizer.END)]
    return tokenizer.decode(tokens).decode("utf-8", "replace").split("\n")[0]


def written(context, prompts: list[list[int]], stops: list[int], seeds: list[int], *, temperature,
            top_k) -> list[str]:
    """The first line the model writes after each prompt, through a writer
    of one row that stops at a line break or after WRITTEN tokens, its draws from a generator of its seed."""
    found = []
    for prompt, seed in zip(prompts, seeds):
        writer = context.model.writer(prompt, 1, temperature=temperature, top_k=top_k, stops=stops,
                                      generator=context.model.generator(seed))
        found.append(first_line(context.tokenizer, writer.write({}, {0: WRITTEN})[0]))
    return found


def figures(found: list[dict]) -> dict:
    written = [one for one in found if one.get("greedy") is not None]
    return {"prompts": len(found), "margin": statistics.fmean(one["margin"] for one in found),
            "choice": statistics.fmean(one["chosen"] for one in found),
            "greedy": statistics.fmean(one["greedy"] for one in written) if written else None,
            "sampled": statistics.fmean(one["sampled"] for one in written) if written else None,
            "rank": statistics.median(one["rank"] for one in found),
            "probability": statistics.fmean(one["probability"] for one in found)}


def scores_of(found: list[dict]) -> list:
    groups = {"answer_from_context": found}
    groups |= {f"answer_from_context.{key}": [one for one in found if one["format"].replace(", ", "_") == key]
               for key in dict.fromkeys(one["format"].replace(", ", "_") for one in found)}
    groups |= {f"answer_from_context.{kind}": [one for one in found if one["kind"] == kind]
               for kind in dict.fromkeys(one["kind"] for one in found)}
    scores = []
    right = published_spread("", "right")
    for name, rows in groups.items():
        if not rows:
            continue
        part = name != "answer_from_context"
        keyed = {str(one["number"]): one for one in rows}
        scores += [from_values(f"{name}.margin", {key: one["margin"] for key, one in keyed.items()},
                               chance=statistics.fmean(one["chance"]["margin"] for one in keyed.values()),
                               better="higher", unit="nats", diagnostic=part,
                               about="cheapest wrong value's cost less the answer's"),
                   from_values(f"{name}.choice", {key: float(one["chosen"]) for key, one in keyed.items()},
                               chance=statistics.fmean(one["chance"]["chosen"] for one in keyed.values()),
                               ceiling=1.0, better="higher", diagnostic=part, spread=right,
                               about="share of items where the answer costs least")]
        if name == "answer_from_context":
            scores += [from_values(f"{name}.first_rank", {key: math.log2(one["rank"]) for key, one in keyed.items()},
                                   ceiling=0.0, better="lower", unit="log2 rank",
                                   about="log2 of the rank of the answer's first token"),
                       from_values(f"{name}.first_probability",
                                   {key: one["probability"] for key, one in keyed.items()}, ceiling=1.0,
                                   better="higher", about="probability of the answer's first token")]
        for kind in ("greedy", "sampled"):
            values = {key: float(one[kind]) for key, one in keyed.items() if one.get(kind) is not None}
            if len(values) > 1:
                scores.append(from_values(f"{name}.{kind}", values, ceiling=1.0, better="higher", diagnostic=part,
                                          spread=right, about=f"share of items whose {kind} line gives the answer"))
    return scores


def measure(context, found: list[dict], numbers: list[int], stops: list[int]) -> None:
    """Judge the items numbers of found, each item's figures added to it."""
    tokenizer, model = context.tokenizer, context.model
    batch = [found[number] for number in numbers]
    prompts = [[Tokenizer.END] + tokenizer.encode(one["prompt"].encode()) for one in batch]
    windows = [prompt + tokenizer.encode(f" {value}".encode()) for prompt, one in zip(prompts, batch)
               for value in [one["answer"]] + one["wrong"]]
    every = WRONG + 1
    costs, ranks = model.losses(windows), model.ranks(windows[::every])
    likeliest = written(context, prompts, stops, [SEED] * len(prompts), temperature=1.0, top_k=1)  # the likeliest
    drawn = written(context, prompts, stops, [SEED + number for number in numbers], temperature=TEMPERATURE,
                    top_k=TOP_K)
    for at, (number, prompt, one) in enumerate(zip(numbers, prompts, batch)):
        # the loss and the rank at index len(prompt) - 1 are those of the answer's first token
        cost = [float(costs[every * at + choice][len(prompt) - 1:].sum()) for choice in range(every)]
        chance = uniform_choice([len(windows[every * at + choice]) - len(prompt) for choice in range(every)], 1,
                                math.log(model.config.vocab_size))
        one.update(number=number, margin=min(cost[1:]) - cost[0], chosen=cost[0] < min(cost[1:]), chance=chance,
                   rank=int(ranks[at][len(prompt) - 1]),
                   probability=math.exp(-float(costs[every * at][len(prompt) - 1])))
        one.update(greedy_line=likeliest[at], sampled_line=drawn[at],
                   greedy=answers(likeliest[at], one), sampled=answers(drawn[at], one))


def run(context) -> Result:
    every = items(random.Random(SEED))
    stops = line_breaks(context.tokenizer)
    scores, summary = read(context, [(str(number), one["format"]) for number, one in enumerate(every)],
                           lambda ids: measure(context, every, [int(one) for one in ids], stops),
                           lambda ids: scores_of([every[int(one)] for one in ids]))
    found = [one for one in every if "number" in one]
    formats = {name: figures([one for one in found if one["format"] == name])
               for name in dict.fromkeys(one["format"] for one in found)}
    kinds = {kind: figures([one for one in found if one["kind"] == kind])
             for kind in dict.fromkeys(one["kind"] for one in found)}
    data = {"seed": SEED, "temperature": TEMPERATURE, "top_k": TOP_K, "written": WRITTEN, "formats": formats,
            "kinds": kinds, "items": found, "reading": summary}
    lines = [f"A short text states a fact, or two of one kind, and a question asks for one in other words; "
             f"{PROMPTS} items made from templates for each format, {described(summary)} greedy and sampled: the share of items whose "
             "answer the model writes on the line after the prompt, taking the likeliest token or sampling as wpt "
             f"chat does (temperature {TEMPERATURE}, the {TOP_K} likeliest tokens); rank and probability: the median "
             "rank (1: the likeliest) and the mean probability of the answer's first token right after the prompt.",
             f"margin: the cheapest of {WRONG} wrong values' cost less the answer's, in nats; choice: the share "
             "where the answer costs least.",
             "", "| | margin | choice | greedy | sampled | first token's rank | first token's probability |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, one in list(formats.items()) + [(f"*{kind}*", one) for kind, one in kinds.items()]:
        greedy = "" if one["greedy"] is None else f"{one['greedy']:.0%}"
        sampled = "" if one["sampled"] is None else f"{one['sampled']:.0%}"
        lines.append(f"| {name} | {one['margin']:.2f} | {one['choice']:.0%} | {greedy} | {sampled} | "
                     f"{one['rank']:g} | {one['probability']:.3f} |")
    return Result(data, "\n".join(lines), tuple(scores))

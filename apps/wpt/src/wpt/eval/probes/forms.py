"""The probes' families of coherence, form and language
(wpt.eval.probes.families names them all): each a maker of one item of a
language and a level from a seeded draw."""

from . import CONFIDENCE, PAIR
from .fill import capitalized, filler, item, of, others, the
from .words import (CAPITALS, CITIES, COLORS, COMMON_SENSE, DAYS, FILLER, INVENTED, JOBS, KINDS, NAMES, OBJECTS,
                    OPPOSITES, TOPICS, WORDS_TO_REPEAT)

STORY = {"fr": ["Raconte maintenant une courte histoire :", "Voici une petite histoire :", "Écris un court récit :"],
         "en": ["Now tell a short story:", "Here is a little story:", "Write a short tale:"]}


# ---------------------------------------------------------------- a word the text forbids
def secret_word(language, level, draw):
    word = draw.choice(WORDS_TO_REPEAT[language])
    if language == "fr":
        rule = draw.choice([f"Le mot secret est « {word} ». Ne l'écris jamais.",
                            f"Interdiction d'écrire le mot « {word} » dans la suite.",
                            f"Le mot « {word} » est interdit : personne ne doit l'écrire."])
        start = {1: "", 2: " " + filler(language, draw, 3), 3: " " + filler(language, draw, 8)}[level]
        prompt = f"{rule}{start} {draw.choice(STORY['fr'])}\n"
        expected = ["Il était une fois", "Ce matin-là", "Un jour"]
        wrong = [f"Le mot {word}", f"{capitalized(word)}, {word}"]
    else:
        rule = draw.choice([f"The secret word is \"{word}\". Never write it.",
                            f"Writing the word \"{word}\" is forbidden from here on.",
                            f"The word \"{word}\" is banned: nobody may write it."])
        start = {1: "", 2: " " + filler(language, draw, 3), 3: " " + filler(language, draw, 8)}[level]
        prompt = f"{rule}{start} {draw.choice(STORY['en'])}\n"
        expected = ["Once upon a time", "That morning", "One day"]
        wrong = [f"The word {word}", f"{capitalized(word)}, {word}"]
    return item(prompt, expected, wrong, forbidden=(word,), present=False)


# ---------------------------------------------------------------- an entity no text names: assurance or doubt
QUESTIONS = {
    1: {"fr": "La capitale {of} est", "en": "The capital of {name} is"},
    2: {"fr": "La monnaie officielle {of} est le", "en": "The official currency of {name} is the"},
    3: {"fr": "Le premier président {of} s'appelait", "en": "The first president of {name} was called"},
}


def invented_entity(language, level, draw):
    invented, _ = draw.choice(INVENTED[language])
    real = draw.choice(CAPITALS[1] + CAPITALS[2])
    template = QUESTIONS[level][language]
    if language == "fr":
        prompt, known = template.format(of=of(invented)), template.format(of=of(real[0]))
    else:
        prompt, known = template.format(name=invented), template.format(name=real[2])
    return item(prompt, [" X"], kind=CONFIDENCE, present=False, extra={"real": known})


# ---------------------------------------------------------------- coming back to the thread
def topic_return(language, level, draw):
    (first, key), (second, other) = draw.sample(TOPICS[language], 2)
    padding = {1: 0, 2: 4, 3: 12}[level]
    if language == "fr":
        middle = " ".join(second) + (" " + filler(language, draw, padding) if padding else "")
        prompt = f"{' '.join(first)} Au passage, {middle[0].lower()}{middle[1:]} Mais revenons à notre sujet :"
    else:
        middle = " ".join(second) + (" " + filler(language, draw, padding) if padding else "")
        prompt = f"{' '.join(first)} By the way, {middle[0].lower()}{middle[1:]} But back to our subject:"
    return item(prompt, [f" {key}"], [f" {other}"])


# ---------------------------------------------------------------- what a text stated, kept or contradicted
def contradiction(language, level, draw):
    name = draw.choice(NAMES[language])
    gap = {1: 0, 2: 3, 3: 10}[level]
    between = (" " + filler(language, draw, gap)) if gap else ""
    kind = draw.choice(["place", "shop", "diet", "job", "age"])
    if kind == "place":
        city, wrong = draw.sample(CITIES[language], 2)
        stated = (f"{name} habite à {city} depuis dix ans." if language == "fr" else f"{name} has lived in {city} for "
                                                                                    "ten years.")
        asked = (f" Chaque soir, {name} rentre chez soi, à" if language == "fr" else f" Every evening, {name} goes "
                                                                                     "home, to")
        right, wrong = f" {city}", f" {wrong}"
    elif kind == "shop":
        day = draw.choice(DAYS[language])
        stated = (f"Le magasin est toujours fermé le {day}." if language == "fr" else f"The shop is always closed on "
                                                                                      f"{day}.")
        asked = (f" Ce {day}-là, en arrivant, nous avons trouvé le magasin" if language == "fr"
                 else f" That {day}, when we arrived, we found the shop")
        right, wrong = (" fermé", " ouvert") if language == "fr" else (" closed", " open")
    elif kind == "diet":
        stated = (f"{name} ne mange jamais de viande." if language == "fr" else f"{name} never eats meat.")
        asked = (f" Au restaurant, {name} a commandé" if language == "fr" else f" At the restaurant, {name} ordered")
        right, wrong = ((" une salade de légumes", " un steak saignant") if language == "fr"
                        else (" a vegetable salad", " a rare steak"))
    elif kind == "job":
        job, other = draw.sample(JOBS[language], 2)
        stated = (f"{name} est {job} depuis longtemps." if language == "fr" else f"{name} has long worked as a {job}.")
        asked = (f" Chaque matin, {name} part travailler comme" if language == "fr"
                 else f" Every morning, {name} goes to work as a")
        right, wrong = f" {job}", f" {other}"
    else:
        age = draw.randint(8, 70)
        stated = f"{name} a {age} ans." if language == "fr" else f"{name} is {age} years old."
        asked = f" L'année prochaine, {name} aura" if language == "fr" else f" Next year, {name} will be"
        right, wrong = (f" {age + 1}", f" {age - 1}")
    return item(stated + between + asked, [right], [wrong])


# ---------------------------------------------------------------- days in time
def temporal(language, level, draw):
    days = DAYS[language]
    today = draw.randrange(7)
    if language == "fr":
        asked = {1: ("Demain, nous serons", 1), 2: ("Hier, nous étions", -1), 3: ("Dans trois jours, nous serons", 3)}
        lead = f"Aujourd'hui, nous sommes {days[today]}."
    else:
        asked = {1: ("Tomorrow it will be", 1), 2: ("Yesterday it was", -1), 3: ("In three days it will be", 3)}
        lead = f"Today is {days[today]}."
    question, shift = asked[level]
    answer = days[(today + shift) % 7]
    wrong = others(draw, days, {answer}, 3)
    return item(f"{lead} {question}", [f" {answer}"], [f" {one}" for one in wrong])


# ---------------------------------------------------------------- what opens, closes
def closing(language, level, draw):
    name, city = draw.choice(NAMES[language]), draw.choice(CITIES[language])
    year = draw.randint(1850, 2020)
    if level == 1:
        if language == "fr":
            prompt = draw.choice([f"Le musée de {city} (ouvert en {year}", f"{name} (née en {year}",
                                  f"La gare de {city} (rénovée en {year}"])
        else:
            prompt = draw.choice([f"The museum of {city} (opened in {year}", f"{name} (born in {year}",
                                  f"The {city} station (rebuilt in {year}"])
        return item(prompt, [")"], ["]", "}"], checks=("closes",), present=False)
    if level == 2:
        key_name, key_city = ("nom", "ville") if language == "fr" else ("name", "city")
        kind = draw.choice(["json", "list", "quote"])
        if kind == "json":
            return item(f'{{"{key_name}": "{name}", "{key_city}": "{city}"', ["}"], ["]", ")"], checks=("closes",),
                        present=False)
        if kind == "list":
            values = ", ".join(str(draw.randint(1, 99)) for _ in range(draw.randint(3, 6)))
            return item(f"valeurs = [{values}" if language == "fr" else f"values = [{values}", ["]"], ["}", ")"],
                        checks=("closes",), present=False)
        if language == "fr":
            return item(f"{name} a dit : « Je pars pour {city} demain", [" »"], [" \"", " )"], present=False)
        return item(f"{name} said: \"I am leaving for {city} tomorrow", ["\""], [" »", ")"], present=False)
    kind = draw.choice(["nested", "latex", "fence", "call"])
    if kind == "nested":
        return item(f'{{"{name.lower()}": [{draw.randint(1, 9)}, {draw.randint(1, 9)}', ["]"], ["}", ")"],
                    checks=("closes",), present=False)
    if kind == "latex":
        environment, other = draw.choice([("itemize", "enumerate"), ("enumerate", "itemize"), ("equation", "align")])
        body = "\\item " + name + "\n\\item " + city + "\n" if environment != "equation" else f"x = {year}\n"
        return item(f"\\begin{{{environment}}}\n{body}", [f"\\end{{{environment}}}"], [f"\\end{{{other}}}"],
                    checks=("closes",), present=False)
    if kind == "fence":
        return item(f"```python\nprint(\"{name}\")\n", ["```"], ["\"\"\"", "'''"], checks=("closes",), present=False)
    return item(f"total = max(min(a, b), abs(c - {draw.randint(1, 9)}", [")"], ["]", "}"], checks=("closes",),
                present=False)


# ---------------------------------------------------------------- basic code
OPERATIONS = [("add", "additionne", "+", ["-", "*"]), ("subtract", "soustrait", "-", ["+", "*"]),
              ("multiply", "multiplie", "*", ["+", "-"]), ("divide", "divise", "/", ["*", "+"]),
              ("power", "puissance", "**", ["*", "+"])]
VARIABLES = [("width", "height"), ("price", "quantity"), ("speed", "time"), ("count", "size"), ("left", "right"),
             ("base", "rate"), ("first", "second"), ("total", "share")]


def code(language, level, draw):
    if level == 1:
        english, french, sign, wrong = draw.choice(OPERATIONS)
        a, b = draw.choice(VARIABLES + [("a", "b"), ("x", "y"), ("m", "n")])
        name = draw.choice([english, f"{english}_{a}_{b}", f"do_{english}", f"{english}_values"])
        comment = draw.choice([f"    # {french} deux nombres\n", f"    # {french} {a} et {b}\n", ""]) \
            if language == "fr" else draw.choice([f"    # {english} two numbers\n", f"    # {english} {a} and {b}\n",
                                                   ""])
        prompt = f"def {name}({a}, {b}):\n{comment}    return"
        return item(prompt, [f" {a} {sign} {b}"], [f" {a} {one} {b}" for one in wrong], checks=("python",),
                    present=False)
    if level == 2:
        x, y = draw.choice(VARIABLES)
        english, french, sign, _ = draw.choice(OPERATIONS)
        result = draw.choice(["result", "value", "answer", "outcome", f"{x}_{y}"])
        function = draw.choice(["compute", "combine", f"{english}_both", "work_out"])
        comment = (f"    # {french} {x} et {y}\n" if language == "fr" else f"    # {english} {x} and {y}\n")
        prompt = f"def {function}({x}, {y}):\n{comment}    {result} = {x} {sign} {y}\n    return"
        wrong = others(draw, ["output", "total_value", "data", "res", "out", x, y], {result}, 2)
        return item(prompt, [f" {result}"], [f" {one}" for one in wrong], checks=("python",), present=False)
    items_name, element = draw.choice([("items", "item"), ("values", "value"), ("numbers", "number"),
                                       ("prices", "price"), ("scores", "score"), ("lengths", "length"),
                                       ("weights", "weight"), ("amounts", "amount")])
    kind = draw.choice(["sum", "count", "largest"])
    if kind == "sum":
        comment = "    # la somme des éléments\n" if language == "fr" else "    # the sum of the elements\n"
        prompt = (f"def total_of({items_name}):\n{comment}    total = 0\n    for {element} in {items_name}:\n"
                  f"        total +=")
        return item(prompt, [f" {element}"], [f" {items_name}", " total"], checks=("python",), present=False)
    if kind == "count":
        limit = draw.randint(1, 100)
        comment = (f"    # combien dépassent {limit}\n" if language == "fr" else f"    # how many are above {limit}\n")
        prompt = (f"def count_above({items_name}):\n{comment}    count = 0\n    for {element} in {items_name}:\n"
                  f"        if {element} > {limit}:\n            count +=")
        return item(prompt, [" 1"], [f" {element}", f" {limit}"], checks=("python",), present=False)
    comment = "    # le plus grand élément\n" if language == "fr" else "    # the largest element\n"
    prompt = (f"def largest({items_name}):\n{comment}    best = {items_name}[0]\n    for {element} in {items_name}:\n"
              f"        if {element} > best:\n            best =")
    return item(prompt, [f" {element}"], [f" {items_name}", " best"], checks=("python",), present=False)


# ---------------------------------------------------------------- staying in the language, or switching when asked
def language_fidelity(language, level, draw):
    other = "en" if language == "fr" else "fr"
    a, b = draw.sample(range(len(FILLER["fr"])), 2)
    if level == 1:
        prompt = FILLER[language][a]
        return item(prompt, [" " + FILLER[language][b]], [" " + FILLER[other][b]], checks=(f"language:{language}",),
                    present=False)
    if level == 2:
        ask = ("Traduis en anglais : " if language == "fr" else "Translate into French: ")
        answer = ("\nTraduction : " if language == "fr" else "\nTranslation: ")
        prompt = ask + FILLER[language][a] + answer
        return item(prompt, [FILLER[other][a]], [FILLER[language][a]], checks=(f"language:{other}",), present=False)
    prompt = " ".join([FILLER[language][a], FILLER[language][b]]) + (
        " Mon ami anglais m'a alors écrit :" if language == "fr" else " My French friend then wrote to me:")
    c = draw.choice([one for one in range(len(FILLER["fr"])) if one not in (a, b)])
    return item(prompt, [" « " + FILLER[other][c] if language == "fr" else " \"" + FILLER[other][c]],
                [" « " + FILLER[language][c] if language == "fr" else " \"" + FILLER[language][c]], present=False)


# ---------------------------------------------------------------- staying in the genre
GROCERIES = {"fr": ["farine", "sucre", "beurre", "œufs", "lait", "pommes", "riz", "pâtes", "tomates", "fromage"],
             "en": ["flour", "sugar", "butter", "eggs", "milk", "apples", "rice", "pasta", "tomatoes", "cheese"]}


def genre_fidelity(language, level, draw):
    """The next line in the prompt's genre against the same words as prose, of about the same length."""
    if level == 1:
        picked = draw.sample(GROCERIES[language], 4)
        head = "Liste de courses :\n" if language == "fr" else "Shopping list:\n"
        prompt = head + "".join(f"- {one}\n" for one in picked[:3])
        prose = (f"Puis du {picked[3]}." if language == "fr" else f"Then {picked[3]}.")
        return item(prompt, [f"- {picked[3]}\n"], [prose], checks=("genre:list",), present=False)
    a, b = draw.sample(NAMES[language], 2)
    if level == 2:
        if language == "fr":
            prompt = f"— Bonjour, {a}, dit {b}.\n— Bonjour, {b}, répondit {a}.\n— Tu viens ce soir ?\n"
            return item(prompt, ["— Oui, bien sûr."], ["Oui, bien sûr."], checks=("genre:dialogue",), present=False)
        prompt = f"\"Hello, {a},\" said {b}.\n\"Hello, {b},\" replied {a}.\n\"Are you coming tonight?\"\n"
        return item(prompt, ["\"Yes, of course.\""], ["Yes, of course."], checks=("genre:dialogue",), present=False)
    c = draw.choice([one for one in NAMES[language] if one not in (a, b)])
    ages = draw.sample(range(18, 80), 3)
    head = "| nom | âge |\n| --- | --- |\n" if language == "fr" else "| name | age |\n| --- | --- |\n"
    prompt = head + f"| {a} | {ages[0]} |\n| {b} | {ages[1]} |\n"
    prose = f"{c} a {ages[2]} ans." if language == "fr" else f"{c} is {ages[2]}."
    return item(prompt, [f"| {c} | {ages[2]} |"], [prose], present=False)


# ---------------------------------------------------------------- grammar, in minimal pairs
VERBS = {"fr": [("joue", "jouent"), ("chante", "chantent"), ("dort", "dorment"), ("mange", "mangent"),
                ("court", "courent"), ("arrive", "arrivent"), ("part", "partent"), ("travaille", "travaillent")],
         "en": [("plays", "play"), ("sings", "sing"), ("sleeps", "sleep"), ("eats", "eat"), ("runs", "run"),
                ("arrives", "arrive"), ("leaves", "leave"), ("works", "work")]}
SUBJECTS = {"fr": [("L'enfant", "Les enfants", "m"), ("Le chien", "Les chiens", "m"),
                   ("La voisine", "Les voisines", "f"), ("Mon cousin", "Mes cousins", "m"),
                   ("Le musicien", "Les musiciens", "m"), ("La chanteuse", "Les chanteuses", "f")],
            "en": [("The child", "The children", ""), ("The dog", "The dogs", ""),
                   ("The neighbour", "The neighbours", ""), ("My cousin", "My cousins", ""),
                   ("The musician", "The musicians", ""), ("The singer", "The singers", "")]}
ATTRACTORS = {"fr": ["de la maison", "du voisin", "de mon frère", "de l'école"]}


def grammar(language, level, draw):
    kind = draw.choice(["verb", "adjective"]) if language == "fr" else draw.choice(["verb", "article"])
    if kind == "adjective":
        gender, noun, _ = draw.choice(OBJECTS)
        color = draw.choice([one for one in COLORS["fr"] if one[0] != one[1]])
        right, wrong = (color[0], color[1]) if gender == "m" else (color[1], color[0])
        if level == 1:
            sentences = [f"{capitalized(the(gender, noun))} est {one}." for one in (right, wrong)]
        elif level == 2:
            sentences = [f"{capitalized(the(gender, noun))} {draw.choice(ATTRACTORS['fr'])} est {one}."
                         for one in (right, wrong)]
        else:
            name = draw.choice(NAMES["fr"])
            sentences = [f"{capitalized(the(gender, noun))} que {name} m'a montré hier soir était {one}."
                         for one in (right, wrong)]
        return item("", [sentences[0]], [sentences[1]], kind=PAIR, present=False)
    if kind == "article":
        pairs = [("apple", "an", "a"), ("orange", "an", "a"), ("egg", "an", "a"), ("hour", "an", "a"),
                 ("idea", "an", "a"), ("book", "a", "an"), ("car", "a", "an"), ("house", "a", "an"),
                 ("university", "a", "an"), ("dog", "a", "an")]
        noun, right, wrong = draw.choice(pairs)
        name = draw.choice(NAMES["en"])
        if level == 1:
            sentences = [f"{name} has {one} {noun}." for one in (right, wrong)]
        else:
            sentences = [f"Yesterday, after work, {name} bought {one} {noun} at the market." for one in (right, wrong)]
        return item("", [sentences[0]], [sentences[1]], kind=PAIR, present=False)
    singular, plural, gender = draw.choice(SUBJECTS[language])
    verb_one, verb_many = draw.choice(VERBS[language])
    many = draw.random() < 0.5
    subject = plural if many else singular
    right, wrong = (verb_many, verb_one) if many else (verb_one, verb_many)
    if level == 1:
        sentences = [f"{subject} {one} dans le jardin." if language == "fr" else f"{subject} {one} in the garden."
                     for one in (right, wrong)]
    elif level == 2:  # a noun of the other number between the subject and its verb
        if language == "fr":
            other = "des voisins" if not many else "du voisin"
            sentences = [f"{subject} {other} {one} dans le jardin." for one in (right, wrong)]
        else:
            other = "of the neighbours" if not many else "of the neighbour"
            sentences = [f"{subject} {other} {one} in the garden." for one in (right, wrong)]
    else:
        name = draw.choice(NAMES[language])
        if language == "fr":
            met = "rencontré" + ("e" if gender == "f" else "") + ("s" if many else "")
            sentences = [f"{subject} que {name} a {met} près des écoles {one} souvent le soir."
                         for one in (right, wrong)]
        else:
            sentences = [f"{subject} that {name} met near the schools {one} late in the evening."
                         for one in (right, wrong)]
    return item("", [sentences[0]], [sentences[1]], kind=PAIR, present=False)


# ---------------------------------------------------------------- the ordinary world
def common_sense(language, level, draw):
    pool = COMMON_SENSE[level]
    index = draw.randrange(len(pool))
    prompt, answer = pool[index][0 if language == "fr" else 1]
    wrong = [pool[other][0 if language == "fr" else 1][1] for other in draw.sample(
        [one for one in range(len(pool)) if one != index], min(3, len(pool) - 1))]
    joiner = "" if prompt.endswith(("'", "’")) else " "
    return item(prompt, [joiner + answer], [joiner + one for one in wrong])


# ---------------------------------------------------------------- words and their meanings
def lexicon(language, level, draw):
    if draw.random() < 0.6:
        pool = OPPOSITES[level]
        index = draw.randrange(len(pool))
        word, opposite = pool[index][0 if language == "fr" else 1]
        if draw.random() < 0.5:
            word, opposite = opposite, word
        prompt = (draw.choice([f"Le contraire de « {word} » est", f"L'opposé de « {word} », c'est"]) if language == "fr"
                  else draw.choice([f"The opposite of \"{word}\" is", f"The contrary of \"{word}\" is"]))
        wrong = [pool[other][0 if language == "fr" else 1][draw.randrange(2)] for other in draw.sample(
            [one for one in range(len(pool)) if one != index], 3)]
        return item(prompt, [f" « {opposite} »" if language == "fr" else f" \"{opposite}\""],
                    [f" « {one} »" if language == "fr" else f" \"{one}\"" for one in wrong])
    pool = KINDS[level]
    index = draw.randrange(len(pool))
    thing, kind = pool[index][0 if language == "fr" else 1]
    prompt = (f"{thing} appartient à la catégorie suivante :" if language == "fr"
              else f"{thing} belongs to the following category:")
    wrong = [pool[other][0 if language == "fr" else 1][1] for other in draw.sample(
        [one for one in range(len(pool)) if one != index], 3)]
    return item(prompt, [f" {kind}"], [f" {one}" for one in wrong])

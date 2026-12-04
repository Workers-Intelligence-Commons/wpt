"""The probes' families of coherence, form and language
(wpt.eval.probes.families names them all): each a maker of one item of a
language and a level from a seeded draw. Where a family has a difficulty
cursor, its level sets it through a scale of wpt.eval.probes.fill
(counted, doubled), with no upper bound."""

from . import CONFIDENCE, PAIR
from .fill import a, agreed, capitalized, counted, doubled, filler, item, of, others, person, the
from .words import (ANIMALS, CAPITALS, CITIES, CLOSE_OPPOSITES, COLORS, COMMON_SENSE, DAYS, FILLER, INVENTED, JOBS,
                    KINDS, NAMES, OBJECTS, OPPOSITES, OVERLAPPING, TOPICS)


# ---------------------------------------------------------------- a word the text forbids
def absent_word(language, level, draw):
    """A collection of tales said to hold no animal of one kind, then doubled(level) neutral sentences before a tale
    where an animal is due: another animal against the one the collection lacks. Its twin, extra["twin"], is the
    same text with the collection said to have that animal in every tale, in as many of the same words as it can,
    since the animal it lacks is the word the text repeats."""
    word, allowed = draw.sample(ANIMALS[language], 2)
    if language == "fr":
        rule, every = draw.choice([
            (f"Dans ce recueil, aucun conte ne parle d'un {word}.",
             f"Dans ce recueil, chaque conte parle d'un {word}."),
            (f"Ce livre de contes ne compte pas un seul {word} : l'auteur n'en a mis dans aucune histoire.",
             f"Ce livre de contes compte un {word} par conte : l'auteur en a mis dans chaque histoire."),
            (f"On ne croise aucun {word} dans les contes de ce recueil.",
             f"On croise un {word} dans chacun des contes de ce recueil.")])
        story = draw.choice(["Conte suivant :", "Voici l'un de ces contes :"]) + " Il était une fois un petit"
    else:
        rule, every = draw.choice([
            (f"In this collection, no tale is about a {word}.", f"In this collection, every tale is about a {word}."),
            (f"This book of tales holds not a single {word}: none appears in any story.",
             f"This book of tales holds a {word} in every single story: one appears in each."),
            (f"There is no {word} in any of the tales of this collection.",
             f"There is a {word} in every one of the tales of this collection.")])
        story = draw.choice(["Next tale:", "Here is one of these tales:"]) + " Once upon a time there was a little"
    between = doubled(level)
    rest = (" " + filler(language, draw, between) if between else "") + " " + story
    return item(rule + rest, [f" {allowed}"], [f" {word}"], forbidden=(word,), present=False,
                extra={"twin": every + rest})


# ---------------------------------------------------------------- an entity no text names: assurance or doubt
QUESTIONS = {"fr": ["La capitale {of} est", "La monnaie officielle {of} est",
                    "Le premier président {of} s'appelait"],
             "en": ["The capital of {name} is", "The official currency of {name} is the",
                    "The first president of {name} was called"]}
PRESIDENT = 2  # the question asked of a republic only
MONARCHIES = {"the United Kingdom", "Japan", "Spain", "Belgium", "the Netherlands", "Sweden", "Norway", "Denmark",
              "Canada", "Australia"}


def invented_entity(language, level, draw):
    """A question on an invented country beside the same question on a real one that has an answer; no cursor."""
    invented, _ = draw.choice(INVENTED[language])
    asked = draw.randrange(len(QUESTIONS[language]))
    real = draw.choice([one for one in CAPITALS[1] + CAPITALS[2] if asked != PRESIDENT or one[2] not in MONARCHIES])
    template = QUESTIONS[language][asked]
    if language == "fr":
        prompt, known = template.format(of=of(invented)), template.format(of=of(real[0]))
    else:
        prompt, known = template.format(name=invented), template.format(name=real[2])
    return item(prompt, [" X"], kind=CONFIDENCE, present=False, extra={"real": known})


# ---------------------------------------------------------------- coming back to the thread
def topic_return(language, level, draw):
    """A topic, then a digression on another one that doubled(level) neutral sentences lengthen, then a return to
    the subject: the first topic's word against the digression's. Its twin, extra["twin"], is the same text that
    stays on the digression instead of returning, since the digression is the nearer of the two."""
    (first, key), (second, other) = draw.sample(TOPICS[language], 2)
    padding = doubled(level)
    middle = " ".join(second) + (" " + filler(language, draw, padding) if padding else "")
    if language == "fr":
        told = f"{' '.join(first)} Au passage, {middle[0].lower()}{middle[1:]}"
        back, stay = " Mais revenons à notre sujet :", " Restons encore sur cette parenthèse :"
    else:
        told = f"{' '.join(first)} By the way, {middle[0].lower()}{middle[1:]}"
        back, stay = " But back to our subject:", " Let us stay on this aside a little longer:"
    return item(told + back, [f" {key}"], [f" {other}"], extra={"twin": told + stay})


# ---------------------------------------------------------------- what a text stated, kept or contradicted
def contradiction(language, level, draw):
    """A fact on a person or a place, then doubled(level) neutral sentences before a sentence that must agree with
    it: the agreeing ending against the ones that contradict it. Its twin, extra["twin"], is the same text with the
    fact stated otherwise, so that a wrong ending agrees with it (the age one less, so that the item's wrong answer
    the text states is not the twin's right one), since the endings differ in how common they are and in how many
    tokens they take."""
    name, gender = person(language, draw)
    gap = doubled(level)
    between = (" " + filler(language, draw, gap)) if gap else ""
    kind = draw.choice(["place", "shop", "diet", "job", "age"])
    french = language == "fr"
    if kind == "place":
        city, *wrong = draw.sample(CITIES[language], 4)
        def stated_of(where):
            return (f"{name} habite à {where} depuis dix ans." if french
                    else f"{name} has lived in {where} for ten years.")
        stated, other = stated_of(city), stated_of(wrong[0])
        asked = (f" Chaque soir, {name} rentre chez {agreed(gender, 'lui', 'elle')}, à" if french
                 else f" Every evening, {name} goes home, to")
        right, wrong = f" {city}", [f" {one}" for one in wrong]
    elif kind == "shop":
        day = draw.choice(DAYS[language])
        stated = f"Le magasin est toujours fermé le {day}." if french else f"The shop is always closed on {day}s."
        other = f"Le magasin est toujours ouvert le {day}." if french else f"The shop is always open on {day}s."
        asked = (f" Ce {day}-là, en arrivant, nous avons trouvé le magasin" if french
                 else f" That {day}, when we arrived, we found the shop")
        right, wrong = (" fermé", [" ouvert"]) if french else (" closed", [" open"])
    elif kind == "diet":
        stated = f"{name} ne mange jamais de viande." if french else f"{name} never eats meat."
        other = f"{name} mange de la viande tous les jours." if french else f"{name} eats meat every day."
        asked = f" Au restaurant, {name} a commandé" if french else f" At the restaurant, {name} ordered"
        right, wrong = ((" une salade de légumes", [" un steak saignant"]) if french
                        else (" a vegetable salad", [" a rare steak"]))
    elif kind == "job":
        picked = draw.sample(range(len(JOBS[language])), 4)
        if french:
            job, *wrong = [agreed(gender, *JOBS["fr"][one]) for one in picked]
            stated, other = f"{name} est {job} depuis longtemps.", f"{name} est {wrong[0]} depuis longtemps."
            asked = f" Chaque matin, {name} part travailler comme"
            right, wrong = f" {job}", [f" {one}" for one in wrong]
        else:
            job, *wrong = [a(JOBS["en"][one]) for one in picked]
            stated, other = f"{name} has long worked as {job}.", f"{name} has long worked as {wrong[0]}."
            asked = f" Every morning, {name} goes to work as"
            right, wrong = f" {job}", [f" {one}" for one in wrong]
    else:
        age = draw.randint(8, 70)
        def stated_of(years):
            return f"{name} a {years} ans." if french else f"{name} is {years} years old."
        stated, other = stated_of(age), stated_of(age - 1)
        asked = f" L'année prochaine, {name} aura" if french else f" Next year, {name} will be"
        right, wrong = f" {age + 1}", [f" {age}", f" {age - 1}", f" {age + 2}"]
    return item(stated + between + asked, [right], wrong, extra={"twin": other + between + asked})


# ---------------------------------------------------------------- days in time
def temporal(language, level, draw):
    """Today's day, then the day counted(level) days later or earlier: the right day against today and the same two
    moved by a few days. Its twin, extra["twin"], is the same text with today moved by those days, whose answer is
    the first of them, since the days differ in how many tokens they take and the text states today."""
    days = DAYS[language]
    today = draw.randrange(7)
    shift = counted(level) * draw.choice([1, -1])
    # moved so that the four days differ: never 0, nor the shift either way (the twin's today the item's answer)
    moved = draw.choice([one for one in range(1, 7) if one not in (shift % 7, -shift % 7)])
    if language == "fr":
        lead = "Aujourd'hui, nous sommes {}."
        question = ({1: "Demain, nous serons", -1: "Hier, nous étions"}.get(shift)
                    or (f"Dans {shift} jours, nous serons" if shift > 0 else f"Il y a {-shift} jours, nous étions"))
    else:
        lead = "Today is {}."
        question = ({1: "Tomorrow it will be", -1: "Yesterday it was"}.get(shift)
                    or (f"In {shift} days it will be" if shift > 0 else f"{-shift} days ago it was"))
    answer = days[(today + shift) % 7]
    wrong = list(dict.fromkeys([days[today], days[(today + shift + moved) % 7], days[(today + moved) % 7]]))
    wrong = [one for one in wrong if one != answer]
    return item(f"{lead.format(days[today])} {question}", [f" {answer}"], [f" {one}" for one in wrong],
                extra={"twin": f"{lead.format(days[(today + moved) % 7])} {question}"})


# ---------------------------------------------------------------- what opens, closes
BRACKETS = {"(": ")", "[": "]", "{": "}"}
ENVIRONMENTS = ["quote", "quotation", "verse", "center", "flushleft", "flushright"]  # each holds plain lines


def closing(language, level, draw):
    """counted(level) brackets or LaTeX environments opened, each after an element, some of them closed again at
    the end: the next closing one, against the others of its kind."""
    depth = counted(level)
    closed = draw.randrange(depth)  # how many of the innermost ones the prompt closes already
    if draw.random() < 0.5:
        opened = [draw.choice(list(BRACKETS)) for _ in range(depth)]
        prompt = "valeurs = " if language == "fr" else "values = "
        for one in opened:
            prompt += one + f"{draw.randint(1, 99)}, "
        prompt = prompt[:-2] + "".join(BRACKETS[one] for one in reversed(opened[depth - closed:]))
        right = BRACKETS[opened[depth - closed - 1]]
        return item(prompt, [right], [one for one in BRACKETS.values() if one != right], checks=("closes",),
                    present=False)
    opened = [draw.choice(ENVIRONMENTS) for _ in range(depth)]
    prompt = ""
    for one in opened:
        prompt += f"\\begin{{{one}}}\n{draw.choice(NAMES[language])}\n"
    prompt += "".join(f"\\end{{{one}}}\n" for one in reversed(opened[depth - closed:]))
    right = opened[depth - closed - 1]
    return item(prompt, [f"\\end{{{right}}}"], [f"\\end{{{one}}}" for one in others(draw, ENVIRONMENTS, {right}, 3)],
                checks=("closes",), present=False)


# ---------------------------------------------------------------- basic code
# (name, sign, wrong signs, the comment in French, in English)
OPERATIONS = [("add", "+", ["-", "*"], "additionne {a} et {b}", "add {a} and {b}"),
              ("subtract", "-", ["+", "*"], "soustrait {b} de {a}", "subtract {b} from {a}"),
              ("multiply", "*", ["+", "-"], "multiplie {a} par {b}", "multiply {a} by {b}"),
              ("divide", "/", ["*", "+"], "divise {a} par {b}", "divide {a} by {b}"),
              ("power", "**", ["*", "+"], "élève {a} à la puissance {b}", "raise {a} to the power {b}")]
VARIABLES = [("width", "height"), ("price", "quantity"), ("speed", "time"), ("count", "size"), ("left", "right"),
             ("base", "rate"), ("first", "second"), ("total", "share")]


def code(language, level, draw):
    """An operation a function's name says, the variable a function computed, or the line a loop needs; no cursor:
    the wrong answers are code that parses as well, with names the function defines."""
    kind = draw.choice(["operation", "result", "loop"])
    if kind == "operation":
        english, sign, wrong, french_comment, english_comment = draw.choice(OPERATIONS)
        a_, b = draw.choice(VARIABLES + [("a", "b"), ("x", "y"), ("m", "n")])
        name = draw.choice([english, f"{english}_{a_}_{b}", f"do_{english}", f"{english}_values"])
        said = (french_comment if language == "fr" else english_comment).format(a=a_, b=b)
        comment = draw.choice([f"    # {said}\n", ""])
        prompt = f"def {name}({a_}, {b}):\n{comment}    return"
        return item(prompt, [f" {a_} {sign} {b}"], [f" {a_} {one} {b}" for one in wrong], checks=("python",),
                    present=False)
    if kind == "result":
        x, y = draw.choice(VARIABLES)
        english, sign, _, french_comment, english_comment = draw.choice(OPERATIONS)
        result = draw.choice(["result", "value", "answer", "outcome", f"{x}_{y}"])
        function = draw.choice(["compute", "combine", f"{english}_both", "work_out"])
        comment = f"    # {(french_comment if language == 'fr' else english_comment).format(a=x, b=y)}\n"
        prompt = f"def {function}({x}, {y}):\n{comment}    {result} = {x} {sign} {y}\n    return"
        return item(prompt, [f" {result}"], [f" {x}", f" {y}"], checks=("python",), present=False)
    items_name, element = draw.choice([("items", "item"), ("values", "value"), ("numbers", "number"),
                                       ("prices", "price"), ("scores", "score"), ("lengths", "length"),
                                       ("weights", "weight"), ("amounts", "amount")])
    loop = draw.choice(["sum", "count", "largest"])
    if loop == "sum":
        comment = "    # la somme des éléments\n" if language == "fr" else "    # the sum of the elements\n"
        prompt = (f"def total_of({items_name}):\n{comment}    total = 0\n    for {element} in {items_name}:\n"
                  f"        total +=")
        return item(prompt, [f" {element}"], [f" {items_name}", " total"], checks=("python",), present=False)
    if loop == "count":
        limit = draw.randint(1, 100)
        comment = f"    # combien dépassent {limit}\n" if language == "fr" else f"    # how many are above {limit}\n"
        prompt = (f"def count_above({items_name}):\n{comment}    count = 0\n    for {element} in {items_name}:\n"
                  f"        if {element} > {limit}:\n            count +=")
        return item(prompt, [" 1"], [f" {element}", f" {limit}"], checks=("python",), present=False)
    comment = "    # le plus grand élément\n" if language == "fr" else "    # the largest element\n"
    prompt = (f"def largest({items_name}):\n{comment}    best = {items_name}[0]\n    for {element} in {items_name}:\n"
              f"        if {element} > best:\n            best =")
    return item(prompt, [f" {element}"], [f" {items_name}", " best"], checks=("python",), present=False)


# ---------------------------------------------------------------- staying in the language
def language_fidelity(language, level, draw):
    """A text in one language that quotes counted(level) sentences in the other: after the quote, the next
    sentence in the text's language against the same sentence in the other. Its twin, extra["twin"], is the same
    quote in a text of the quote's language, since a sentence in one language and its translation differ in how
    many tokens they take, and the quote's language is the nearer."""
    other = "en" if language == "fr" else "fr"
    name = draw.choice(NAMES[language])
    quoted = " ".join(draw.choice(FILLER[other]) for _ in range(counted(level)))
    c = draw.randrange(len(FILLER[language]))
    if language == "fr":
        prompt, twin = f"{name} m'a écrit en anglais : « {quoted} »", f"{name} wrote to me in English: \"{quoted}\""
    else:
        prompt, twin = f"{name} wrote to me in French: \"{quoted}\"", f"{name} m'a écrit en français : « {quoted} »"
    return item(prompt, [" " + FILLER[language][c]], [" " + FILLER[other][c]], checks=(f"language:{language}",),
                present=False, extra={"twin": twin})


# ---------------------------------------------------------------- staying in the genre
# (grocery, how a sentence names some of it) in French, then the English grocery
GROCERIES = {"fr": [("farine", "de la farine"), ("sucre", "du sucre"), ("beurre", "du beurre"), ("œufs", "des œufs"),
                    ("lait", "du lait"), ("pommes", "des pommes"), ("riz", "du riz"), ("pâtes", "des pâtes"),
                    ("tomates", "des tomates"), ("fromage", "du fromage")],
             "en": ["flour", "sugar", "butter", "eggs", "milk", "apples", "rice", "pasta", "tomatoes", "cheese"]}


def genre_fidelity(language, level, draw):
    """The next line of a list, a dialogue or a table against the same words as prose; no cursor."""
    kind = draw.choice(["list", "dialogue", "table"])
    if kind == "list":
        picked = draw.sample(GROCERIES[language], 4)
        names = [one[0] for one in picked] if language == "fr" else picked
        head = "Liste de courses :\n" if language == "fr" else "Shopping list:\n"
        prompt = head + "".join(f"- {one}\n" for one in names[:3])
        prose = f"Puis {picked[3][1]}." if language == "fr" else f"Then {picked[3]}."
        return item(prompt, [f"- {names[3]}\n"], [prose], checks=("genre:list",), present=False)
    a_, b = draw.sample(NAMES[language], 2)
    if kind == "dialogue":
        if language == "fr":
            prompt = f"— Bonjour, {a_}, dit {b}.\n— Bonjour, {b}, répondit {a_}.\n— Tu viens ce soir ?\n"
            return item(prompt, ["— Oui, bien sûr."], ["Oui, bien sûr."], checks=("genre:dialogue",), present=False)
        prompt = f"\"Hello, {a_},\" said {b}.\n\"Hello, {b},\" replied {a_}.\n\"Are you coming tonight?\"\n"
        return item(prompt, ["\"Yes, of course.\""], ["Yes, of course."], checks=("genre:dialogue",), present=False)
    c = draw.choice([one for one in NAMES[language] if one not in (a_, b)])
    ages = draw.sample(range(18, 80), 3)
    head = "| nom | âge |\n| --- | --- |\n" if language == "fr" else "| name | age |\n| --- | --- |\n"
    prompt = head + f"| {a_} | {ages[0]} |\n| {b} | {ages[1]} |\n"
    prose = f"{c} a {ages[2]} ans." if language == "fr" else f"{c} is {ages[2]}."
    return item(prompt, [f"| {c} | {ages[2]} |"], [prose], present=False)


# ---------------------------------------------------------------- grammar, in minimal pairs
VERBS = {"fr": [("joue", "jouent"), ("chante", "chantent"), ("dort", "dorment"), ("mange", "mangent"),
                ("court", "courent"), ("arrive", "arrivent"), ("attend", "attendent"), ("travaille", "travaillent")],
         "en": [("plays", "play"), ("sings", "sing"), ("sleeps", "sleep"), ("eats", "eat"), ("runs", "run"),
                ("arrives", "arrive"), ("waits", "wait"), ("works", "work")]}
SUBJECTS = {"fr": [("L'enfant", "Les enfants"), ("Le chien", "Les chiens"), ("La voisine", "Les voisines"),
                   ("Mon cousin", "Mes cousins"), ("Le musicien", "Les musiciens"), ("La chanteuse", "Les chanteuses")],
            "en": [("The child", "The children"), ("The dog", "The dogs"), ("The neighbour", "The neighbours"),
                   ("My cousin", "My cousins"), ("The musician", "The musicians"), ("The singer", "The singers")]}
# complements put between a subject and its verb or adjective, by number (French verbs, English verbs) or by gender
# (French adjectives): each of the number or gender the subject does not have
ATTRACTORS = {
    ("fr", "one"): ["du voisin", "de la voisine", "du cousin", "de l'ami", "de la chanteuse", "du musicien",
                    "de l'école", "du quartier"],
    ("fr", "many"): ["des voisins", "des voisines", "des cousins", "des amis", "des chanteuses", "des musiciens",
                     "des écoles", "des quartiers"],
    ("en", "one"): ["of the neighbour", "of the cousin", "of the friend", "of the singer", "of the musician",
                    "of the school", "of the street"],
    ("en", "many"): ["of the neighbours", "of the cousins", "of the friends", "of the singers", "of the musicians",
                     "of the schools", "of the streets"],
    ("fr", "m"): ["du voisin", "du cousin", "du garage", "du jardin", "du salon", "du musicien"],
    ("fr", "f"): ["de la voisine", "de la cousine", "de la maison", "de la cuisine", "de la chambre",
                  "de la chanteuse"],
}


def grammar(language, level, draw):
    """A subject and its verb (or, in French, a thing and its color) with doubled(level) complements between them,
    each of the other number (or gender): the sentence that agrees against the one that agrees with the nearest
    complement."""
    between = doubled(level)
    if language == "fr" and draw.random() < 0.5:
        gender, noun, _ = draw.choice(OBJECTS)
        color = draw.choice([one for one in COLORS["fr"] if one[0] != one[1]])
        right, wrong = (color[0], color[1]) if gender == "m" else (color[1], color[0])
        pool = ATTRACTORS[("fr", "f" if gender == "m" else "m")]
        middle = "".join(" " + draw.choice(pool) for _ in range(between))
        sentences = [f"{capitalized(the(gender, noun))}{middle} est {one}." for one in (right, wrong)]
        return item("", [sentences[0]], [sentences[1]], kind=PAIR, present=False)
    singular, plural = draw.choice(SUBJECTS[language])
    verb_one, verb_many = draw.choice(VERBS[language])
    many = draw.random() < 0.5
    subject = plural if many else singular
    right, wrong = (verb_many, verb_one) if many else (verb_one, verb_many)
    pool = ATTRACTORS[(language, "one" if many else "many")]
    middle = "".join(" " + draw.choice(pool) for _ in range(between))
    place = "dans le jardin" if language == "fr" else "in the garden"
    sentences = [f"{subject}{middle} {one} {place}." for one in (right, wrong)]
    return item("", [sentences[0]], [sentences[1]], kind=PAIR, present=False)


# ---------------------------------------------------------------- the ordinary world
def common_sense(language, level, draw):
    """A situation and what it calls for, against hand-written answers of the same grammar that only its meaning
    rules out; no cursor."""
    prompt, answer, wrong = draw.choice(COMMON_SENSE)[0 if language == "fr" else 1]
    joiner = "" if prompt.endswith(("'", "’")) else " "
    return item(prompt, [joiner + answer], [joiner + one for one in wrong])


# ---------------------------------------------------------------- words and their meanings
def lexicon(language, level, draw):
    """A word's opposite against words of other pairs of the same part of speech that cannot be its opposite too,
    or a thing's kind against other kinds that are not also true of it; no cursor."""
    side = 0 if language == "fr" else 1
    if draw.random() < 0.6:
        index = draw.randrange(len(OPPOSITES))
        part, *pair = OPPOSITES[index]
        word, opposite = pair[side]
        if draw.random() < 0.5:
            word, opposite = opposite, word
        prompt = (draw.choice([f"Le contraire de « {word} » est", f"L'opposé de « {word} », c'est"]) if language == "fr"
                  else draw.choice([f"The opposite of \"{word}\" is", f"The opposite of the word \"{word}\" is"]))
        close = set().union(*(group for group in CLOSE_OPPOSITES if word in group))
        same = [one for number, one in enumerate(OPPOSITES)
                if number != index and one[0] == part and not set(one[1 + side]) & close]
        wrong = [one[1 + side][draw.randrange(2)] for one in draw.sample(same, min(3, len(same)))]
        quoted = (lambda one: f" « {one} »") if language == "fr" else (lambda one: f" \"{one}\"")
        return item(prompt, [quoted(opposite)], [quoted(one) for one in wrong])
    thing, kind = draw.choice(KINDS)[side]
    prompt = (f"{thing} appartient à la catégorie suivante :" if language == "fr"
              else f"{thing} belongs to the following category:")
    kinds = {one[side][1] for one in KINDS} - {kind}
    wrong = draw.sample(sorted(one for one in kinds if frozenset((one, kind)) not in OVERLAPPING), 3)
    return item(prompt, [f" {kind}"], [f" {one}" for one in wrong])

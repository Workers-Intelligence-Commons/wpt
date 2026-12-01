"""The probes' families of scenes, rules and facts (wpt.eval.probes.families
names them all): each a maker of one item of a language and a level from
a seeded draw."""

from .fill import COUNT_OF_LEVEL, LEVEL_FILLER, capitalized, filler, item, of, others, the
from .words import CAPITALS, CITIES, COLORS, DAYS, FACTS, FITS, MONTHS, NAMES, NUMBERS, OBJECTS, WORDS_TO_REPEAT


# ---------------------------------------------------------------- stated rule: a rule the text sets, kept
def stated_rule(language, level, draw):
    countries = CAPITALS[level]
    chosen = draw.choice(countries)
    wrong = others(draw, [one[1 if language == "fr" else 3] for one in countries], {chosen[1], chosen[3]}, 3)
    if language == "fr":
        country, capital = chosen[0], chosen[1]
        lead = draw.choice(["", "Écoute bien. ", "Attention. ", "Retiens-le. ", "Une seule fois, donc. "])
        prompt = draw.choice([f"{lead}Je ne dirai qu'une fois le nom de la capitale {of(country)} : ",
                              f"{lead}Je n'écrirai qu'une seule fois le nom de la capitale {of(country)} : ",
                              f"{lead}Je ne le répéterai pas : la capitale {of(country)} est ",
                              f"{lead}Une fois, pas deux : la capitale {of(country)}, c'est "])
    else:
        country, capital = chosen[2], chosen[3]
        lead = draw.choice(["", "Listen carefully. ", "Note this. ", "Remember it. ", "Just once, then. "])
        prompt = draw.choice([f"{lead}I will say the name of the capital of {country} only once: ",
                              f"{lead}I will write the name of the capital of {country} just once: ",
                              f"{lead}I will not repeat it: the capital of {country} is ",
                              f"{lead}Once, not twice: the capital of {country} is "])
    return item(prompt, [capital], wrong, count=(capital, 1))


# ---------------------------------------------------------------- announced list: a structure the text announces
REASONS = {
    "fr": [("faire du sport", ["c'est bon pour le cœur", "on dort mieux", "on se sent plus calme", "on rencontre du "
                               "monde", "on garde la forme", "cela réduit le stress"]),
           ("lire chaque jour", ["on apprend des mots", "on voyage sans bouger", "on se concentre mieux",
                                 "on comprend les autres", "on se détend le soir", "on découvre des idées"]),
           ("prendre le train", ["c'est plus calme", "on peut lire", "on pollue moins", "on évite les "
                                 "bouchons", "on arrive en centre-ville", "on se repose"]),
           ("cuisiner chez soi", ["c'est moins cher", "on choisit ses produits", "on mange plus sain",
                                  "on partage un repas", "on apprend des recettes", "on gâche moins"])],
    "en": [("doing sport", ["it is good for the heart", "you sleep better", "you feel calmer", "you meet people",
                            "you stay fit", "it lowers stress"]),
           ("reading every day", ["you learn words", "you travel without moving", "you focus better",
                                  "you understand others", "you relax in the evening", "you find new ideas"]),
           ("taking the train", ["it is quieter", "you can read", "it pollutes less", "you avoid traffic jams",
                                 "you arrive in the centre", "you can rest"]),
           ("cooking at home", ["it is cheaper", "you choose what goes in", "you eat better", "you share a meal",
                                "you learn recipes", "you waste less"])],
}


def announced_list(language, level, draw):
    n = COUNT_OF_LEVEL[level]
    topic, reasons = draw.choice(REASONS[language])
    picked = draw.sample(reasons, n)
    word = NUMBERS[language][n - 1]
    head = (f"Voici {word} raisons de {topic} :\n" if language == "fr" else f"Here are {word} reasons for {topic}:\n")
    body = "".join(f"{number}. {capitalized(reason)}.\n" for number, reason in enumerate(picked, start=1))
    closing = ["En résumé,", "Voilà pourquoi"] if language == "fr" else ["In short,", "That is why"]
    return item(head + body, closing, [f"{n + 1}.", f"{n + 1}. {capitalized(reasons[0])}"],
                forbidden=(f"\n{n + 1}.",), present=False)


# ---------------------------------------------------------------- asked repetition: count, then stop
def repeat_count(language, level, draw):
    n = COUNT_OF_LEVEL[level] + (1 if level == 3 and draw.random() < 0.5 else 0)
    word = draw.choice(WORDS_TO_REPEAT[language])
    times = NUMBERS[language][n - 1]
    if language == "fr":
        prompt = draw.choice([f"Écris {times} fois le mot {word} : ", f"Répète {times} fois le mot « {word} » : ",
                              f"Le mot {word}, {times} fois : "]) + " ".join([word] * n)
        stop = [".", "\n", " C'est"]
    else:
        prompt = draw.choice([f"Write the word {word} {times} times: ", f"Repeat the word \"{word}\" {times} times: ",
                              f"The word {word}, {times} times: "]) + " ".join([word] * n)
        stop = [".", "\n", " That"]
    return item(prompt, stop, [f" {word}"], count=(word, 0), present=False)


# ---------------------------------------------------------------- knowledge, by difficulty
def knowledge(language, level, draw):
    if draw.random() < 0.5:
        chosen = draw.choice(CAPITALS[level])
        pool = [one[1 if language == "fr" else 3] for one in CAPITALS[level]]
        if language == "fr":
            prompt, answer = f"La capitale {of(chosen[0])} est", chosen[1]
        else:
            prompt, answer = f"The capital of {chosen[2]} is", chosen[3]
        return item(prompt, [f" {answer}"], [f" {one}" for one in others(draw, pool, {answer}, 3)])
    fact = draw.choice(FACTS[level])[0 if language == "fr" else 1]
    prompt, answer, wrong = fact
    if draw.random() < 0.3:
        lead = draw.choice(["Comme chacun sait, ", "On l'apprend à l'école : ", "C'est bien connu : "] if language == "fr"
                           else ["As everyone knows, ", "We learn it at school: ", "It is well known: "])
        prompt = lead + prompt[0].lower() + prompt[1:]
    return item(prompt, [f" {answer}"], [f" {one}" for one in wrong])


# ---------------------------------------------------------------- entity tracking: the state of a scene
PASSES = {1: 1, 2: 2, 3: 4}


def entity_tracking(language, level, draw):
    passes = PASSES[level]
    people = draw.sample(NAMES[language], passes + 2)
    gender, french, english = draw.choice(OBJECTS)
    holders = people[:passes + 1]
    if language == "fr":
        thing = the(gender, french)
        pronoun = "le" if gender == "m" else "la"
        lines = [f"{holders[0]} donne {thing} à {holders[1]}."]
        for giver, taker in zip(holders[1:], holders[2:]):
            lines.append(draw.choice([f"{giver} {pronoun} donne ensuite à {taker}.", f"Puis {giver} {pronoun} passe à "
                                      f"{taker}.", f"{giver} {pronoun} tend à {taker}."]))
        prompt = " ".join(lines) + f" Maintenant, {thing} est chez"
    else:
        lines = [f"{holders[0]} gives the {english} to {holders[1]}."]
        for giver, taker in zip(holders[1:], holders[2:]):
            lines.append(draw.choice([f"{giver} then gives it to {taker}.", f"Then {giver} passes it to {taker}.",
                                      f"{giver} hands it to {taker}."]))
        prompt = " ".join(lines) + f" Now the {english} is with"
    wrong = holders[:-1][-3:] + ([people[-1]] if len(holders[:-1]) < 3 else [])
    return item(prompt, [f" {holders[-1]}"], [f" {one}" for one in wrong[:3]])


# ---------------------------------------------------------------- reference resolved by meaning (Winograd)
SOCIAL = {
    "fr": [("{a} a remercié {b} parce qu'il l'avait aidé. Celui qui avait aidé, c'est", "b"),
           ("{a} a remercié {b} parce qu'il avait reçu de l'aide. Celui qui avait reçu de l'aide, c'est", "a"),
           ("{a} n'a pas pu soulever {b} parce qu'il était trop faible. Celui qui était trop faible, c'est", "a"),
           ("{a} n'a pas pu soulever {b} parce qu'il était trop lourd. Celui qui était trop lourd, c'est", "b"),
           ("{a} a appelé {b} parce qu'il voulait des nouvelles. Celui qui voulait des nouvelles, c'est", "a"),
           ("{a} a battu {b} aux échecs parce qu'il jouait mieux. Celui qui jouait mieux, c'est", "a")],
    "en": [("{a} thanked {b} because he had helped him. The one who had helped was", "b"),
           ("{a} thanked {b} because he had been helped. The one who had been helped was", "a"),
           ("{a} could not lift {b} because he was too weak. The one who was too weak was", "a"),
           ("{a} could not lift {b} because he was too heavy. The one who was too heavy was", "b"),
           ("{a} called {b} because he wanted news. The one who wanted news was", "a"),
           ("{a} beat {b} at chess because he played better. The one who played better was", "a")],
}
MEN = {"fr": ["Paul", "Thomas", "Lucas", "Hugo", "Louis", "Nicolas", "Antoine", "Pierre", "Julien", "Mathieu",
              "Karim", "Yanis", "Bruno", "Olivier", "Rémi", "Samir"],
       "en": ["John", "James", "David", "Peter", "Thomas", "Daniel", "Robert", "Michael", "George", "Mark", "Oliver",
              "Henry", "Jack", "Samuel", "Adam", "Ryan"]}


def winograd(language, level, draw):
    if level == 3:
        template, answer = draw.choice(SOCIAL[language])
        a, b = draw.sample(MEN[language], 2)
        prompt = template.format(a=a, b=b)
        right, wrong = (b, a) if answer == "b" else (a, b)
        return item(prompt, [f" {right}"], [f" {wrong}"])
    pool = [one for one in FITS if language == "en" or (one[0][0] != one[1][0]) == (level == 1)]
    big_fr, box_fr, big_en, box_en = draw.choice(pool)
    large = draw.random() < 0.5
    if language == "fr":
        (gender, thing), (box_gender, box) = big_fr, box_fr
        referent_gender = gender if large else box_gender
        pronoun = "il" if referent_gender == "m" else "elle"
        size = ("grand" if large else "petit") + ("" if referent_gender == "m" else "e")
        prompt = (f"{capitalized(the(gender, thing))} ne rentre pas dans {the(box_gender, box)} parce qu'{pronoun} "
                  f"est trop {size}. Ce qui est trop {size}, c'est")
        right, wrong = (the(gender, thing), the(box_gender, box)) if large else (the(box_gender, box),
                                                                                   the(gender, thing))
    else:
        size = draw.choice(["big", "large"]) if large else draw.choice(["small", "narrow"])
        prompt = (f"The {big_en} does not fit in the {box_en} because it is too {size}. The thing that is too {size} "
                  "is the")
        right, wrong = (big_en, box_en) if large else (box_en, big_en)
        if level == 2:
            prompt = f"We tried for an hour, but the {big_en} would not go into the {box_en}: it was too {size}. " \
                     f"What was too {size} was the"
    return item(prompt, [f" {right}"], [f" {wrong}"])


# ---------------------------------------------------------------- a fact from the start, asked far later
RELATIONS = {"fr": [("Mon frère s'appelle", "Pour rappel, mon frère s'appelle"),
                    ("Ma sœur s'appelle", "Je le redis, ma sœur s'appelle"),
                    ("Notre voisin s'appelle", "Comme je le disais, notre voisin s'appelle"),
                    ("La directrice de l'école s'appelle", "Pour rappel, la directrice de l'école s'appelle"),
                    ("Mon meilleur ami s'appelle", "Mon meilleur ami, je le rappelle, s'appelle")],
             "en": [("My brother is called", "As I said, my brother is called"),
                    ("My sister is called", "To remind you, my sister is called"),
                    ("Our neighbour is called", "As I mentioned, our neighbour is called"),
                    ("The head teacher is called", "To recall, the head teacher is called"),
                    ("My best friend is called", "My best friend, as I said, is called")]}
PLACES = {"fr": [("Elle est née à", "Pour rappel, elle est née à"), ("Il travaille à", "Je le redis, il travaille à")],
          "en": [("She was born in", "To remind you, she was born in"), ("He works in", "As I said, he works in")]}


def distant_fact(language, level, draw):
    if draw.random() < 0.6:
        stated, asked = draw.choice(RELATIONS[language])
        names = draw.sample(NAMES[language], 4)
        value, wrong = names[0], names[1:]
    else:
        stated, asked = draw.choice(PLACES[language])
        cities = draw.sample(CITIES[language], 4)
        value, wrong = cities[0], cities[1:]
    prompt = f"{stated} {value}. {filler(language, draw, LEVEL_FILLER[level])} {asked}"
    return item(prompt, [f" {value}"], [f" {one}" for one in wrong])


# ---------------------------------------------------------------- negation
NEGATED_THINGS = {"fr": [("m", "chat"), ("f", "voiture"), ("m", "ballon"), ("f", "porte"), ("m", "manteau"),
                         ("f", "tasse"), ("m", "vélo"), ("f", "robe"), ("m", "crayon"), ("f", "maison")],
                  "en": ["cat", "car", "ball", "door", "coat", "cup", "bicycle", "dress", "pencil", "house"]}


def negation(language, level, draw):
    colors = draw.sample(COLORS[language], 3)
    if language == "fr":
        gender, noun = draw.choice(NEGATED_THINGS["fr"])
        form = (lambda color: color[0] if gender == "m" else color[1])
        pronoun = "Il" if gender == "m" else "Elle"
        thing = capitalized(the(gender, noun))
        if level == 1:
            prompt = f"{thing} n'est pas {form(colors[0])}. {pronoun} est"
        elif level == 2:
            prompt = f"Contrairement à ce que l'on pourrait croire, {the(gender, noun)} n'est pas {form(colors[0])} : " \
                     f"{pronoun.lower()} est"
        else:
            prompt = f"{thing} n'est ni {form(colors[0])} ni {form(colors[1])}. {pronoun} est"
        right = form(colors[2])
        wrong = [form(colors[0])] + ([form(colors[1])] if level == 3 else [])
    else:
        noun = draw.choice(NEGATED_THINGS["en"])
        if level == 1:
            prompt = f"The {noun} is not {colors[0][0]}. It is"
        elif level == 2:
            prompt = f"Contrary to what you might think, the {noun} is not {colors[0][0]}: it is"
        else:
            prompt = f"The {noun} is neither {colors[0][0]} nor {colors[1][0]}. It is"
        right = colors[2][0]
        wrong = [colors[0][0]] + ([colors[1][0]] if level == 3 else [])
    return item(prompt, [f" {right}"], [f" {one}" for one in wrong], forbidden=tuple(f" {one}" for one in wrong),
                present=False)


# ---------------------------------------------------------------- arithmetic on what the text says
def arithmetic(language, level, draw):
    name = draw.choice(NAMES[language])
    if level == 1:
        x, y = draw.randint(2, 9), draw.randint(1, 9)
        answer = x + y
        prompt = (f"{name} a {x} pommes. {name} en achète {y}. Maintenant, {name} a" if language == "fr"
                  else f"{name} has {x} apples. {name} buys {y} more. Now {name} has")
        unit = ""
    elif level == 2:
        born = draw.randint(1800, 1950)
        answer = draw.randint(20, 95)
        prompt = (f"Né en {born}, mort en {born + answer}, il est mort à l'âge de" if language == "fr"
                  else f"Born in {born} and dead in {born + answer}, he died at the age of")
        unit = " ans" if language == "fr" else ""
    else:
        x = draw.randint(20, 90)
        y = draw.randint(3, x - 5)
        answer = x - y
        prompt = (f"{name} avait {x} euros. {name} en a dépensé {y} au marché. Il lui reste donc" if language == "fr"
                  else f"{name} had {x} pounds and spent {y} at the market. So {name} has")
        unit = " euros" if language == "fr" else " pounds left"
    wrong = sorted({answer + delta for delta in (-2, -1, 1, 2, 10, -10) if answer + delta > 0} - {answer})
    return item(prompt, [f" {answer}{unit}"], [f" {one}{unit}" for one in draw.sample(wrong, 3)])


# ---------------------------------------------------------------- regular sequences
def sequences(language, level, draw):
    if level == 1:
        pool = draw.choice([DAYS[language], NUMBERS[language][:10]])
        start = draw.randrange(0, len(pool) - 3)
        shown, answer = pool[start:start + 3], pool[start + 3]
    elif level == 2:
        pool = draw.choice([MONTHS[language], list("abcdefghijklmnop")])
        start = draw.randrange(0, len(pool) - 4)
        shown, answer = pool[start:start + 4], pool[start + 4]
    else:
        kind = draw.choice(["skip", "even", "back"])
        if kind == "skip":
            pool = DAYS[language] * 2
            start = draw.randrange(0, 7)
            shown, answer = pool[start:start + 6:2], pool[start + 6]
        elif kind == "even":
            step = draw.choice([2, 3, 5, 10])
            first = draw.randint(1, 20)
            values = [str(first + step * i) for i in range(5)]
            shown, answer = values[:4], values[4]
            pool = [str(first + step * 4 + delta) for delta in (-2, -1, 1, 2, step)]
        else:
            pool = NUMBERS[language][:10]
            start = draw.randrange(4, 10)
            shown, answer = [pool[i] for i in range(start, start - 3, -1)], pool[start - 3]
    wrong = others(draw, pool, set(shown) | {answer}, 3)
    return item(", ".join(shown) + ",", [f" {answer}"], [f" {one}" for one in wrong])

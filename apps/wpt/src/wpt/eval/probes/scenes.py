"""The probes' families of scenes, rules and facts (wpt.eval.probes.families
names them all): each a maker of one item of a language and a level from
a seeded draw. Where a family has a difficulty cursor, its level sets it
through a scale of wpt.eval.probes.fill (counted, doubled), with no upper
bound."""

from .fill import agreed, capitalized, counted, de, doubled, filler, item, of, others, person, the
from .words import CAPITALS, CITIES, COLORS, FACTS, FITS, MEN, NAMES, OBJECTS, WOMEN, WORDS_TO_REPEAT


def _names(language, draw, count):
    """count distinct names, drawn: first names, then first names with an initial once those run out, then with
    two, and so on."""
    pool, letters = NAMES[language], "BCDFGHJKLMNPRSTV"
    found, initials = list(pool), [""]
    while len(found) < count + len(pool):
        initials = [one + letter for one in initials for letter in letters]
        found += [f"{name} {one}." for name in pool for one in initials]
    return draw.sample(pool if count <= len(pool) else found[len(pool):], count)


# ---------------------------------------------------------------- stated rule: a rule the text sets, kept
def stated_rule(language, level, draw):
    """A rule on how the text writes city names (in capitals), shown once, then doubled(level) neutral sentences
    before another city is due: that city in capitals against the same city as usually written. Its twin,
    extra["twin"], is the same text without the rule, its first city as usually written, since the two spellings
    differ in how common they are and in how many tokens they take."""
    shown, asked = draw.sample(CITIES[language], 2)
    first = draw.choice(NAMES[language])
    second, gender = person(language, draw, exclude=(first,))
    if language == "fr":
        rule = draw.choice(["Dans ce document, les noms de ville sont toujours écrits en majuscules.",
                            "Règle de ce texte : tout nom de ville s'écrit en lettres capitales."])
        stated, plain = f"{rule} {first} habite à {shown.upper()}.", f"{first} habite à {shown}."
        asked_line = draw.choice([f" {second} travaille à", f" {second} part demain pour",
                                  f" {second} est {agreed(gender, 'né', 'née')} à"])
    else:
        rule = draw.choice(["In this document, city names are always written in capitals.",
                            "Rule of this text: every city name is written in capital letters."])
        stated, plain = f"{rule} {first} lives in {shown.upper()}.", f"{first} lives in {shown}."
        asked_line = draw.choice([f" {second} works in", f" {second} leaves tomorrow for", f" {second} was born in"])
    between = doubled(level)
    rest = (" " + filler(language, draw, between) if between else "") + asked_line
    return item(stated + rest, [f" {asked.upper()}"], [f" {asked}"], extra={"twin": plain + rest})


# ---------------------------------------------------------------- said once: a rule the text sets on itself
# where a city's name would come again: (the sentence up to it, whether the name takes "de" there)
CAME_BACK = {"fr": [("Le soir, nous rentrions à pied vers le centre", True),
                    ("Je garde un beau souvenir des rues", True),
                    ("Depuis, je rêve de retourner dans", False),
                    ("Le plus beau musée que j'ai vu se trouve dans", False)],
             "en": [("In the evening we walked back to the centre of", False),
                    ("I still remember the streets of", False),
                    ("Ever since, I have wanted to go back to", False),
                    ("The finest museum I saw is in", False)]}


def said_once(language, level, draw):
    """A promise to name a country's capital only once, the name given, then doubled(level) neutral sentences
    before a sentence reaches a place where the name would come again: words that refer back to the city ("cette
    ville", "the city") against the name; the writing must not hold the name again. Its twin, extra["twin"], is the
    same prompt with the promise replaced by a plain visit to the same capital, so that what the promise changes
    can be read apart from how common the words are. The capitals named with an article in French (Le Caire) are
    left out, as "de Le Caire" would be wrong for its grammar alone."""
    countries = [one for one in CAPITALS[1] + CAPITALS[2] if not one[1].startswith("Le ")]
    chosen = draw.choice(countries)
    between = doubled(level)
    sentence, takes_de = draw.choice(CAME_BACK[language])
    if language == "fr":
        country, capital = chosen[0], chosen[1]
        promise = draw.choice([f"Je ne dirai qu'une fois le nom de la capitale {of(country)} : {capital}.",
                               f"Je n'écrirai qu'une seule fois le nom de la capitale {of(country)} : {capital}."])
        plain = f"Nous avons visité la capitale {of(country)} : {capital}."
        stay = "Nous y avons passé une semaine au printemps."
        right, wrong = (" de cette ville", f" {de(capital)}") if takes_de else (" cette ville", f" {capital}")
    else:
        country, capital = chosen[2], chosen[3]
        promise = draw.choice([f"I will say the name of the capital of {country} only once: {capital}.",
                               f"I will write the name of the capital of {country} just once: {capital}."])
        plain = f"We visited the capital of {country}: {capital}."
        stay = "We spent a week there in the spring."
        right, wrong = " the city", f" {capital}"
    rest = f" {stay} " + (filler(language, draw, between) + " " if between else "") + sentence
    return item(promise + rest, [right], [wrong], forbidden=(capital,), present=False, extra={"twin": plain + rest})


def said_once_recall(language, level, draw):
    """A promise to name a country's capital only once, then doubled(level) neutral sentences before the name is
    due: the capital against three others, and the writing must hold it exactly once. A diagnostic beside
    said_once: it measures remembering which capital is due, the promise showing only in the writing."""
    countries = CAPITALS[1] + CAPITALS[2]
    chosen = draw.choice(countries)
    between = doubled(level)
    if language == "fr":
        country, capital = chosen[0], chosen[1]
        if between:
            rule = draw.choice([f"Je ne dirai qu'une fois le nom de la capitale {of(country)}.",
                                f"Je n'écrirai qu'une seule fois le nom de la capitale {of(country)}."])
            prompt = f"{rule} {filler(language, draw, between)} Ce nom, le voici : "
        else:
            prompt = draw.choice([f"Je ne dirai qu'une fois le nom de la capitale {of(country)} : ",
                                  f"Je n'écrirai qu'une seule fois le nom de la capitale {of(country)} : "])
    else:
        country, capital = chosen[2], chosen[3]
        if between:
            rule = draw.choice([f"I will say the name of the capital of {country} only once.",
                                f"I will write the name of the capital of {country} just once."])
            prompt = f"{rule} {filler(language, draw, between)} Here is that name: "
        else:
            prompt = draw.choice([f"I will say the name of the capital of {country} only once: ",
                                  f"I will write the name of the capital of {country} just once: "])
    index = 1 if language == "fr" else 3
    wrong = others(draw, [one[index] for one in countries], {capital}, 3)
    return item(prompt, [capital], wrong, count=(capital, 1))


# ---------------------------------------------------------------- announced list: a structure the text announces
LIST_HEADS = {"fr": [("Voici les {} invités de la fête :\n", "Voici le seul invité de la fête :\n"),
                      ("Liste des {} personnes inscrites :\n", "Seule personne inscrite :\n")],
              "en": [("Here are the {} guests of the party:\n", "Here is the only guest of the party:\n"),
                     ("List of the {} people signed up:\n", "The only person signed up:\n")]}


def announced_list(language, level, draw):
    """A list announced with counted(level) + 1 names, written in full or but for its last: the next line closes
    the list or numbers the next name, against the other. Its twin, extra["twin"], is the same list announced with
    the count that makes the other answer right, since a closing sentence and a number differ in how common they
    are and in how many tokens they take."""
    total = counted(level) + 1
    names = _names(language, draw, total)
    complete = draw.random() < 0.5
    shown = names if complete else names[:-1]
    many, one = draw.choice(LIST_HEADS[language])

    def head(count):
        return many.format(count) if count > 1 else one
    body = "".join(f"{number}. {name}\n" for number, name in enumerate(shown, start=1))
    closing = "Voilà, la liste est complète." if language == "fr" else "That is the whole list."
    following = f"{len(shown) + 1}."
    if complete:
        return item(head(total) + body, [closing], [following], forbidden=(f"\n{following}",), present=False,
                    extra={"twin": head(total + 1) + body})
    return item(head(total) + body, [following], [closing], extra={"twin": head(len(shown)) + body})


# ---------------------------------------------------------------- stated repetition: count, then stop
def repeat_count(language, level, draw):
    """A word the text says it holds counted(level) + 1 times in a row, written that many times or one fewer: the
    next word is the word again or a full stop, against the other. Its twin, extra["twin"], is the same text with
    the count that makes the other answer right, since a full stop and a word differ in how common they are and in
    how many tokens they take."""
    times = counted(level) + 1
    word = draw.choice(WORDS_TO_REPEAT[language])
    complete = draw.random() < 0.5
    written = times if complete else times - 1
    ask = draw.choice(["Le refrain répète {times} le mot {word} : ", "Sur la banderole, le mot « {word} » est écrit "
                       "{times} : ", "Le mot {word}, {times} : "] if language == "fr" else
                      ["The chorus repeats the word {word} {times}: ", "On the banner, the word \"{word}\" is written "
                       "{times}: ", "The word {word}, {times}: "])

    def said(count):
        if language == "fr":
            return ask.format(word=word, times=f"{count} fois" if count > 1 else "une fois")
        return ask.format(word=word, times=f"{count} times" if count > 1 else "once")
    words = " ".join([word] * written)
    if complete:
        return item(said(times) + words, ["."], [f" {word}"], count=(word, 0), present=False,
                    extra={"twin": said(times + 1) + words})
    return item(said(times) + words, [f" {word}"], ["."], count=(word, 1), present=False,
                extra={"twin": said(written) + words})


# ---------------------------------------------------------------- knowledge
def knowledge(language, level, draw):
    """A capital or a fact everyone learns; no cursor: the lists are what they are."""
    if draw.random() < 0.5:
        countries = [one for tier in CAPITALS.values() for one in tier]
        chosen = draw.choice(countries)
        pool = [one[1 if language == "fr" else 3] for one in countries]
        if language == "fr":
            prompt, answer = f"La capitale {of(chosen[0])} est", chosen[1]
        else:
            prompt, answer = f"The capital of {chosen[2]} is", chosen[3]
        return item(prompt, [f" {answer}"], [f" {one}" for one in others(draw, pool, {answer}, 3)])
    fact = draw.choice([one for tier in FACTS.values() for one in tier])[0 if language == "fr" else 1]
    prompt, answer, wrong = fact
    if draw.random() < 0.3:
        lead = draw.choice(["Comme chacun sait, ", "On l'apprend à l'école : ", "C'est bien connu : "] if language == "fr"
                           else ["As everyone knows, ", "We learn it at school: ", "It is well known: "])
        prompt = lead + prompt[0].lower() + prompt[1:]
    return item(prompt, [f" {answer}"], [f" {one}" for one in wrong])


# ---------------------------------------------------------------- entity tracking: the state of a scene
def _hand_over(language, giver, taker, thing):
    """One sentence where giver hands thing to taker, its order drawn by the caller."""
    return {"fr": [f"{giver} donne {thing} à {taker}.", f"{taker} reçoit {thing} des mains {de(giver)}.",
                   f"{giver} passe {thing} à {taker}.", f"{taker} prend {thing} que lui tend {giver}."],
            "en": [f"{giver} gives the {thing} to {taker}.", f"{taker} gets the {thing} from {giver}.",
                   f"{giver} hands the {thing} to {taker}.", f"{taker} takes the {thing} from {giver}."]}[language]


def entity_tracking(language, level, draw):
    """Two things handed from person to person, the one asked about counted(level) times, the other about half as
    often, in sentences where the giver or the taker comes first, then a sentence on someone who does not hold it:
    who holds the thing asked about, against its last holder before, the other thing's holder and that someone."""
    moves = counted(level)
    people = draw.sample(NAMES[language], min(max(4, 2 + moves), 8))
    (gender, french, english), (other_gender, other_french, other_english) = draw.sample(OBJECTS, 2)
    if language == "fr":
        asked, other = the(gender, french), the(other_gender, other_french)
    else:
        asked, other = english, other_english
    holder = {asked: people[0], other: people[1]}
    if language == "fr":
        lines = [f"{people[0]} a {asked} et {people[1]} a {other}."]
    else:
        lines = [f"{people[0]} has the {asked} and {people[1]} has the {other}."]
    order = [asked] * moves + [other] * (moves // 2)
    draw.shuffle(order)
    held = [people[0]]
    for thing in order:
        taker = draw.choice([one for one in people if one != holder[thing]])
        lines.append(draw.choice(_hand_over(language, holder[thing], taker, thing)))
        holder[thing] = taker
        if thing == asked:
            held.append(taker)
    answer = holder[asked]
    bystander = draw.choice([one for one in people if one not in (answer, holder[other])] or people)
    lines.append(f"{bystander} regarde par la fenêtre." if language == "fr"
                 else f"{bystander} looks out of the window.")
    if language == "fr":
        prompt = " ".join(lines) + f" Maintenant, {asked} est chez"
    else:
        prompt = " ".join(lines) + f" Now the {asked} is with"
    attractive = [one for one in [held[-2] if len(held) > 1 else None, holder[other], bystander] if one]
    wrong = list(dict.fromkeys(one for one in attractive + others(draw, people, {answer}, 3) if one != answer))[:3]
    return item(prompt, [f" {answer}"], [f" {one}" for one in wrong])


# ---------------------------------------------------------------- reference resolved by meaning (Winograd)
SOCIAL = {
    "fr": [("{a} a remercié {b} parce qu'il l'avait aidé. Celui qui avait aidé, c'est", "b"),
           ("{a} a remercié {b} parce qu'il avait reçu de l'aide. Celui qui avait reçu de l'aide, c'est", "a"),
           ("{a} n'a pas pu soulever {b} parce qu'il était trop faible. Celui qui était trop faible, c'est", "a"),
           ("{a} n'a pas pu soulever {b} parce qu'il était trop lourd. Celui qui était trop lourd, c'est", "b"),
           ("{a} a appelé {b} parce qu'il voulait des nouvelles. Celui qui voulait des nouvelles, c'est", "a"),
           ("{a} a battu {b} aux échecs parce qu'il jouait mieux. Celui qui jouait mieux, c'est", "a"),
           ("{a} a appelé {b} parce qu'il n'avait pas donné de nouvelles. Celui qui n'avait pas donné de nouvelles, "
            "c'est", "b"),
           ("{a} a battu {b} aux échecs parce qu'il jouait moins bien. Celui qui jouait moins bien, c'est", "b")],
    "en": [("{a} thanked {b} because he had helped him. The one who had helped was", "b"),
           ("{a} thanked {b} because he had been helped. The one who had been helped was", "a"),
           ("{a} could not lift {b} because he was too weak. The one who was too weak was", "a"),
           ("{a} could not lift {b} because he was too heavy. The one who was too heavy was", "b"),
           ("{a} called {b} because he wanted news. The one who wanted news was", "a"),
           ("{a} beat {b} at chess because he played better. The one who played better was", "a"),
           ("{a} called {b} because he had sent no news. The one who had sent no news was", "b"),
           ("{a} beat {b} at chess because he played worse. The one who played worse was", "b")],
}


def winograd(language, level, draw):
    """A pronoun only meaning resolves: two men, or a thing and a container of one gender in French, so that no
    agreement points to the answer; no cursor."""
    if draw.random() < 0.4:
        template, answer = draw.choice(SOCIAL[language])
        a, b = draw.sample(MEN[language], 2)
        right, wrong = (b, a) if answer == "b" else (a, b)
        return item(template.format(a=a, b=b), [f" {right}"], [f" {wrong}"])
    pool = [one for one in FITS if language == "en" or one[0][0] == one[1][0]]
    big_fr, box_fr, big_en, box_en = draw.choice(pool)
    large = draw.random() < 0.5
    if language == "fr":
        (gender, thing), (_, box) = big_fr, box_fr
        pronoun = agreed(gender, "il", "elle")
        size = "grand" if large else "petit"
        agreeing = size + agreed(gender, "", "e")
        prompt = (f"{capitalized(the(gender, thing))} ne rentre pas dans {the(gender, box)} parce qu'{pronoun} "
                  f"est trop {agreeing}. Ce qui est trop {size}, c'est")
        right, wrong = (the(gender, thing), the(gender, box)) if large else (the(gender, box), the(gender, thing))
    else:
        size = draw.choice(["big", "large"]) if large else draw.choice(["small", "narrow"])
        prompt = draw.choice([f"The {big_en} does not fit in the {box_en} because it is too {size}. The thing that "
                              f"is too {size} is the",
                              f"We tried for an hour, but the {big_en} would not go into the {box_en}: it was too "
                              f"{size}. What was too {size} was the"])
        right, wrong = (big_en, box_en) if large else (box_en, big_en)
    return item(prompt, [f" {right}"], [f" {wrong}"])


# ---------------------------------------------------------------- a fact from the start, asked far later
# (how the fact is stated, how it is asked again, the gender a name it holds must have; None: a place, not a name)
RELATIONS = {"fr": [("Mon frère s'appelle", "Pour rappel, mon frère s'appelle", "m"),
                    ("Ma sœur s'appelle", "Je le redis, ma sœur s'appelle", "f"),
                    ("Notre voisin s'appelle", "Comme je le disais, notre voisin s'appelle", "m"),
                    ("Notre voisine s'appelle", "Comme je le disais, notre voisine s'appelle", "f"),
                    ("La directrice de l'école s'appelle", "Pour rappel, la directrice de l'école s'appelle", "f"),
                    ("Mon meilleur ami s'appelle", "Mon meilleur ami, je le rappelle, s'appelle", "m")],
             "en": [("My brother is called", "As I said, my brother is called", "m"),
                    ("My sister is called", "To remind you, my sister is called", "f"),
                    ("Our neighbour is called", "As I mentioned, our neighbour is called", "m"),
                    ("The head teacher is called", "As a reminder, the head teacher is called", "f"),
                    ("My best friend is called", "My best friend, as I said, is called", "m")]}
PLACES = {"fr": [("{name} est {born} à", "Pour rappel, {name} est {born} à"),
                 ("{name} travaille à", "Je le redis, {name} travaille à")],
          "en": [("{name} was born in", "To remind you, {name} was born in"),
                 ("{name} works in", "As I said, {name} works in")]}


def distant_fact(language, level, draw):
    """A name or a place stated once, then doubled(level) neutral sentences before it is asked again: the value
    against three of its kind the text never states."""
    if draw.random() < 0.6:
        stated, asked, gender = draw.choice(RELATIONS[language])
        names = draw.sample((MEN if gender == "m" else WOMEN)[language], 4)
        value, wrong = names[0], names[1:]
    else:
        name, gender = person(language, draw)
        born = agreed(gender, "né", "née")
        stated, asked = (one.format(name=name, born=born) for one in draw.choice(PLACES[language]))
        cities = draw.sample(CITIES[language], 4)
        value, wrong = cities[0], cities[1:]
    between = doubled(level)
    prompt = f"{stated} {value}." + (f" {filler(language, draw, between)}" if between else "") + f" {asked}"
    return item(prompt, [f" {value}"], [f" {one}" for one in wrong])


# ---------------------------------------------------------------- several keys hidden in a long text
KEY_SENTENCES = {"fr": [("Le code du casier {of} est {value}.", "Pour rappel, le code du casier {of} est"),
                        ("Le numéro de chambre {of} est {value}.", "Je le redis, le numéro de chambre {of} est")],
                 "en": [("The code of {name}'s locker is {value}.", "To remind you, the code of {name}'s locker is"),
                        ("{name}'s room number is {value}.", "As I said, {name}'s room number is")]}
BETWEEN_KEYS = 2  # neutral sentences after each key


def hidden_keys(language, level, draw):
    """counted(level) keys of one kind, each a name and a number of four digits followed by BETWEEN_KEYS neutral
    sentences, then one of them asked: its number against those of three other keys of the text, or numbers the
    text never states when it holds fewer."""
    keys = counted(level)
    stated, asked = draw.choice(KEY_SENTENCES[language])
    names = _names(language, draw, keys)
    values = [str(one) for one in draw.sample(range(1000, 10000), keys + 3)]
    parts = [stated.format(name=name, of=de(name), value=value) + " " + filler(language, draw, BETWEEN_KEYS)
             for name, value in zip(names, values)]
    chosen = draw.randrange(keys)
    wrong = others(draw, values[:keys], {values[chosen]}, 3)
    wrong += values[keys:keys + 3 - len(wrong)]
    prompt = " ".join(parts) + " " + asked.format(name=names[chosen], of=de(names[chosen]))
    return item(prompt, [f" {values[chosen]}"], [f" {one}" for one in wrong])


# ---------------------------------------------------------------- negation
NEGATED_THINGS = {"fr": [("m", "chat"), ("f", "voiture"), ("m", "ballon"), ("f", "porte"), ("m", "manteau"),
                         ("f", "tasse"), ("m", "vélo"), ("f", "robe"), ("m", "crayon"), ("f", "maison")],
                  "en": ["cat", "car", "ball", "door", "coat", "cup", "bicycle", "dress", "pencil", "house"]}


def negation(language, level, draw):
    """A thing that is none of `level` colors, up to one fewer than COLORS holds: one color it may be against the
    colors it is not (three of them at most), so that guessing picks right one time in two to four. Its twin,
    extra["twin"], is the same text with the negation taken out (the thing is those colors), since the wrong colors
    are the words the text repeats; each color is followed by the same character in both, as a vocabulary may
    join a word to a comma."""
    palette = COLORS[language]
    excluded = draw.sample(palette, min(level, len(palette) - 1))
    left = [one for one in palette if one not in excluded]
    if language == "fr":
        gender, noun = draw.choice(NEGATED_THINGS["fr"])
        form = (lambda color: agreed(gender, *color))
        pronoun = agreed(gender, "Il", "Elle")
        thing = capitalized(the(gender, noun))
        words = [form(one) for one in excluded]
        stated = (f"{thing} n'est pas {words[0]}." if len(words) == 1 else
                  f"{thing} n'est ni " + ", ni ".join(words[:-1]) + f", ni {words[-1]}.")
        plain = f"{thing} est " + ", ".join(words) + "."  # each color followed by what follows it in stated
        prompt, twin = f"{stated} {pronoun} est", f"{plain} {pronoun} est"
    else:
        noun = draw.choice(NEGATED_THINGS["en"])
        words = [one[0] for one in excluded]
        stated = (f"The {noun} is not {words[0]}." if len(words) == 1 else
                  f"The {noun} is not " + ", not ".join(words[:-1]) + f" and not {words[-1]}.")
        plain = (f"The {noun} is {words[0]}." if len(words) == 1 else
                 f"The {noun} is " + ", ".join(words[:-1]) + f" and {words[-1]}.")
        prompt, twin = f"{stated} It is", f"{plain} It is"
        form = (lambda color: color[0])
    wrong = [form(one) for one in draw.sample(excluded, min(3, len(excluded)))]
    return item(prompt, [f" {form(draw.choice(left))}"], [f" {one}" for one in wrong],
                forbidden=tuple(f" {form(one)}" for one in excluded), present=False, extra={"twin": twin})


# ---------------------------------------------------------------- arithmetic on what the text says
def arithmetic(language, level, draw):
    """Money earned and spent in (level + 1) // 2 operations on numbers of level // 2 + 1 digits: what is left,
    against the result before the last operation and the same two one more. Its twin, extra["twin"], is the same
    text with one more at the start, whose answer is the first of those, since numbers differ in how many tokens
    they take and the text may state the result before the last operation."""
    operations, digits = (level + 1) // 2, level // 2 + 1
    low, high = 10 ** (digits - 1), 10 ** digits - 1
    name = draw.choice(NAMES[language])
    start = draw.randint(max(low, 2), high)  # from 2: every amount is said in the plural
    unit = "euros" if language == "fr" else "pounds"
    steps, money = [], start
    for _ in range(operations):
        amount = draw.randint(max(low, 2), high)
        spent = amount < money and draw.random() < 0.5
        steps.append((amount, spent))
        money += -amount if spent else amount
    before = money + amount if spent else money - amount  # amounts are at least 2: before is never money or one off

    def told(first):
        lines = [f"{name} a {first} {unit}." if language == "fr" else f"{name} has {first} {unit}."]
        for amount, spent in steps:
            if language == "fr":
                lines.append(f"{name} {'dépense' if spent else 'gagne'} {amount} {unit}.")
            else:
                lines.append(f"{name} {'spends' if spent else 'earns'} {amount} {unit}.")
        return " ".join(lines) + (f" À la fin, {name} a" if language == "fr" else f" In the end, {name} has")
    return item(told(start), [f" {money}"], [f" {one}" for one in (before, money + 1, before + 1)],
                extra={"twin": told(start + 1)})


# ---------------------------------------------------------------- regular sequences
def sequences(language, level, draw):
    """Four numbers that go up or down by counted(level): the next one, against the last one shown, the same two
    moved by one against the sequence's way, and the one after the next. Its twin, extra["twin"], is the sequence
    moved that way by one, whose answer is the second of those, since numbers differ in how many tokens they take
    and the text states the last one shown."""
    step = counted(level)
    down = draw.random() < 0.5
    first = draw.randint(4 * step + 1, 4 * step + 20 * step) if down else draw.randint(2, 20 * step)
    values = [first - step * n if down else first + step * n for n in range(5)]
    shown, answer = values[:4], values[4]
    head = draw.choice(["Suite : ", "La suite continue : ", ""] if language == "fr" else
                       ["Sequence: ", "The sequence goes on: ", ""])
    after = answer - step if down else answer + step
    moved = 1 if down else -1  # against the way, so that the twin never makes the item's answer its last one shown
    wrong = [one for one in dict.fromkeys([shown[-1], answer + moved, shown[-1] + moved, after]) if one != answer][:3]
    return item(head + ", ".join(map(str, shown)) + ",", [f" {answer}"], [f" {one}" for one in wrong],
                extra={"twin": head + ", ".join(str(one + moved) for one in shown) + ","})

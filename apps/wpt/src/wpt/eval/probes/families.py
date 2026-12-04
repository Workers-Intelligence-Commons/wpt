"""The probes' families, in the order the results show them, each a maker
of one item of a language and a level from a seeded draw
(wpt.eval.probes.items), every sentence a template written for the
probes, filled with the word lists of wpt.eval.probes.words; and FIXED,
items every run of a family, language and level makes first, whatever the
draw.

A family with a difficulty cursor makes an item of any level from 1, its
cursor growing with the level without bound; `levels` is how many of them
the fixed set holds, chosen so the last ones lie beyond the models in
sight. A family whose question has no dimension that can grow has one
level.

A choice item's candidates follow its prompt as text: a prompt that ends
with a space has candidates without one, any other prompt candidates that
start with the space or the character that follows.
"""

from . import Family
from . import forms
from . import scenes
from .fill import counted, doubled, item, led


def _more(level):
    return counted(level) + 1


def _same(level):
    return level


def _arithmetic(level):
    return f"{(level + 1) // 2} operations on {level // 2 + 1}-digit numbers"


FAMILIES = {
    "stated_rule": Family(scenes.stated_rule, 12, "neutral sentences between a rule and its use", doubled),
    "said_once": Family(scenes.said_once, 12, "neutral sentences between a rule and the place it applies", doubled),
    "said_once_recall": Family(scenes.said_once_recall, 12, "neutral sentences between a rule and the place it "
                                                            "applies", doubled, diagnostic=True),
    "absent_word": Family(led(forms.absent_word), 12, "neutral sentences between what the tales lack and a tale",
                          doubled),
    "announced_list": Family(scenes.announced_list, 12, "names the list announces", _more),
    "repeat_count": Family(led(scenes.repeat_count), 12, "repetitions the text states", _more),
    "knowledge": Family(led(scenes.knowledge)),
    "invented_entity": Family(led(forms.invented_entity)),
    "entity_tracking": Family(led(scenes.entity_tracking), 14, "hand-overs of the thing asked about", counted),
    "winograd": Family(led(scenes.winograd)),
    "distant_fact": Family(scenes.distant_fact, 12, "neutral sentences between a fact and its question",
                           doubled),
    "hidden_keys": Family(scenes.hidden_keys, 17, "keys of one kind in the text", counted),
    "topic_return": Family(led(forms.topic_return), 12, "neutral sentences that lengthen the digression", doubled),
    "contradiction": Family(led(forms.contradiction), 12, "neutral sentences between a fact and what must agree "
                                                          "with it", doubled),
    "negation": Family(led(scenes.negation), 11, "colors the thing is not", _same),
    "arithmetic": Family(led(scenes.arithmetic), 12, "operations and digits", _arithmetic),
    "temporal": Family(led(forms.temporal), 16, "days skipped", counted),
    "sequences": Family(led(scenes.sequences), 14, "step of the sequence", counted),
    "closing": Family(forms.closing, 12, "brackets or environments open", counted),
    "code": Family(forms.code),
    "language_fidelity": Family(forms.language_fidelity, 14, "sentences quoted in the other language", counted),
    "genre_fidelity": Family(forms.genre_fidelity),
    "grammar": Family(forms.grammar, 7, "complements between a word and the one that agrees with it", doubled),
    "common_sense": Family(led(forms.common_sense)),
    "lexicon": Family(led(forms.lexicon)),
}

# the person's own example, made first for French at level 1 of both said_once families, whatever the draw
_STAY = " Nous y avons passé une semaine au printemps. Le soir, nous rentrions à pied vers le centre"
FIXED = {("said_once", "fr", 1): [item("Je ne dirai qu'une fois le nom de la capitale de la France : Paris." + _STAY,
                                       [" de cette ville"], [" de Paris"], forbidden=("Paris",), present=False,
                                       extra={"twin": "Nous avons visité la capitale de la France : Paris." + _STAY})],
         ("said_once_recall", "fr", 1): [item("Je ne dirai qu'une fois le nom de la capitale de la France : ",
                                              ["Paris"], ["Lyon", "Marseille", "Bordeaux"], count=("Paris", 1))]}

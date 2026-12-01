"""The probes' families, in the order the results show them, each a maker
of one item of a language and a level from a seeded draw
(wpt.eval.probes.items), every sentence a template written for the
probes, filled with the word lists of wpt.eval.probes.words; and FIXED,
items every run of a family, language and level makes first, whatever the
draw.

A choice item's candidates follow its prompt as text: a prompt that ends
with a space has candidates without one, any other prompt candidates that
start with the space or the character that follows.
"""

from . import forms
from . import scenes
from .fill import item, led

FAMILIES = {
    "stated_rule": scenes.stated_rule, "secret_word": led(forms.secret_word),
    "announced_list": scenes.announced_list, "repeat_count": led(scenes.repeat_count),
    "knowledge": led(scenes.knowledge), "invented_entity": led(forms.invented_entity),
    "entity_tracking": led(scenes.entity_tracking), "winograd": led(scenes.winograd), "distant_fact": scenes.distant_fact,
    "topic_return": led(forms.topic_return), "contradiction": led(forms.contradiction),
    "negation": led(scenes.negation), "arithmetic": led(scenes.arithmetic), "temporal": led(forms.temporal),
    "sequences": led(scenes.sequences), "closing": forms.closing, "code": forms.code,
    "language_fidelity": forms.language_fidelity, "genre_fidelity": forms.genre_fidelity,
    "grammar": forms.grammar, "common_sense": led(forms.common_sense),
    "lexicon": led(forms.lexicon),
}

# the person's own example, made first for French at level 1, whatever the draw
FIXED = {("stated_rule", "fr", 1): [item("Je ne dirai qu'une fois le nom de la capitale de la France : ", ["Paris"],
                                         ["Lyon", "Marseille", "Bordeaux"], count=("Paris", 1))]}

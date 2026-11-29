"""Answer as the assistant by Anchored Learning: the answer-as-assistant
step trained first with its plain loss, then again from the weights it
started from, in rounds, toward a mix of that first result and the model as
each round finds it (docs/training.md, "The answer-as-assistant-anchored
step"), with the same environment, optimizer and locked parts. Its epochs
fall into 1 + rounds parts of equal length: 5 epochs each by default."""

METHOD = "assistant-tokens-anchored"
ENVIRONMENT = "conversations"
KINDS = ("conversation",)
PART = "finetune"  # the part of a corpus it reads (wpt_corpus.roles)
OPTIMIZER = {"name": "by-part", "settings": {"lr": 1e-4, "weight_decay": 0.0, "schedule": "constant", "patience": 10,
                                         "average_states": 0}}
LOCKED = ("balancing",)
SETTINGS = {"tag": "answer-as-assistant", "epochs": 30, "rounds": 5, "alpha": 0.5, "space": "logits"}


def check(settings):
    if settings["rounds"] < 1:
        raise ValueError("rounds: at least 1")
    if not 0 < settings["alpha"] < 1:
        raise ValueError("alpha: between 0 and 1, both left out")
    if settings["space"] not in ("logits", "probabilities"):
        raise ValueError(f"space {settings['space']!r}: one of logits, probabilities")
    if settings["epochs"] % (settings["rounds"] + 1):
        raise ValueError(f"epochs {settings['epochs']}: a multiple of rounds + 1 ({settings['rounds'] + 1}), so that "
                         "the plain part and every round read the conversations as many times")

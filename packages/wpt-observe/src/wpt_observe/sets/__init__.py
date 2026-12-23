"""The observation sets, one file each. A set is a module with

    TAPS                       the patterns of the tap names it reads (wpt_model.taps)
    summary(heard, reading)    its summary of what the taps heard in one pass (reading.py): a
                               dict of numbers, lists and tensors, small whatever the windows'
                               size

A summary is a pure reduction on the device the values are on: no I/O, and
nothing of where it runs (training, evaluation or inference). Each module
the taps came from is one entry, under its name in the model.
"""

from . import attention, engram, experts, gates, lens, loops, pass_lens, residual

SETS = {"attention": attention, "gates": gates, "residual": residual, "experts": experts, "engram": engram,
        "lens": lens, "loops": loops, "pass_lens": pass_lens}

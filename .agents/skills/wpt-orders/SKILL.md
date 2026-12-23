---
name: wpt-orders
description: Use before adding or changing a model family or order (data/orders/), a size or an experiment, when deciding whether a value belongs in an order or in the code, and before changing the code that reads anything under data/.
---

# Model orders

## An order is a configuration

A model order is the configuration of one model: what it takes from the
depot, the values of its architecture's settings, and how it is trained.
The architecture itself, and how training works, live in the code.

A value belongs in an order when it can differ from one model to another:
a size, an experiment, another mix of data. Anything that is the same for
every model belongs in the code.

Whatever changes what a model learns is written in its order, never given
as an option of the training command, and an order names no file of a
machine. A new setting is left out of the resolved order while off: a
default written into every order changes every fingerprint, and the dock
then reuses no earlier step.

## A family writes each value once

A family holds the sizes of one model: what they share is written once,
then a table gives what varies, one row per size. A value is in one place
only, and no value is computed from another: each size's values are
written in full.

A family's corpus is built for its largest size, and smaller sizes read a
prefix of it, which may not mix the sources as the whole does. A longer
training needs a new corpus, unless the order reads the text more than
once (`readings`).

## data/ has one door

Only the service layer (`wpt_orders/orders.py`) reads or writes `data/`.
Other code asks it for documents and bytes, never for a path.

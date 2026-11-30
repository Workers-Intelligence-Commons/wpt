---
name: wpt-freight
description: Use before changing the freight, a request to it, or how a corpus is chosen or written from the depot (its parts, held-out, pretraining, fine-tuning, safety or any other part, balancing by tag, the form a part is written in), and when deciding where a selection or preparation rule belongs.
---

# The freight is an executor

The freight (packages/freight) is a program tied to a depot that runs the
code a request sends it. It holds no rule about what a corpus takes. Every
rule lives in the code of a request's parts, written on the WPT side
(packages/wpt-corpus, `wpt_corpus.parts`).

## A request

```json
{"depot": "...", "snapshot": {"name": "...", "change": 0, "digest": "..."},
 "parts": [{"name": "held_out",
            "selection": {"code": {"files": {"path": "text"}, "entry": "module:function"},
                          "settings": {}},
            "preparation": {"code": {"files": {}, "entry": "module:function"},
                            "settings": {},
                            "inputs": {"vocabulary": {"delivery": "key", "part": "vocabulary"}}}}]}
```

`freight.requests` checks this shape. `wpt.resources` builds it from an
order: `wpt_corpus.roles.corpus_parts` and `vocabulary_parts` give the
parts, and `wpt_corpus.parts.code(entry)` bundles the files of `wpt_corpus`
that the entry imports.

## What the freight does

- reads a snapshot of its depot and checks its change and digest;
- runs each part's selection, then its preparation, in a sandbox
  (`freight.sandbox`: bwrap, no network, read-only system, venv and
  inputs, limits on memory and CPU time). `FREIGHT_SANDBOX` picks `bwrap`
  (the default) or `none`. `FREIGHT_MEMORY` and `FREIGHT_CPU_SECONDS` set
  the limits. `freight sandbox` says whether the sandbox confines on this
  machine;
- answers the selection's questions (`freight.selecting`): the snapshot's
  rows, what earlier parts took, the contents of texts, their weights,
  quote matches. It keeps the list the selection chooses, with its sha256,
  so a resumed job takes the same texts;
- writes what the preparation produces on the dock, resumes a job cut
  short, and marks a delivery stale when an erasure reaches it;
- keys a delivery by the snapshot and by the hash of every part's code,
  settings and inputs (`freight.api.key`), so the same code on the same
  snapshot gives the same delivery;
- takes requests only from the local queue under `FREIGHT_HOME`. There is
  no network route. The queue creates that folder with mode 0700 and
  refuses (`Unsafe`) a home or queue file owned by another user or
  writable by others. A network route would need authentication first.

## What the freight never does

- choose texts: no shares, tag groups, weighting, filling rule, held-out
  rule or rule on quoted texts of its own;
- know what a part is for: a part is a name and its code;
- decide the form of what a part writes.

## A part is code

Each part of a delivery is free Python sent in the request: which texts it
takes, how much, and in what form it writes them. Constants are allowed,
nothing forces a structure. Two parts may hold the same kind of text
(fine-tuning and safety conversations). A training step reads a part by
its name, given by `PART` in its step file
(packages/wpt-training/src/wpt_training/steps), never by the kind of its
texts.

WPT's parts today: `wpt_corpus.parts.entries` has `held_out`, `pretrain`,
`finetune`, `sample` (the vocabulary's) and `select`. They share the rules
of `wpt_corpus.parts.shares` (shares by tag, the balancing by tag of
`wpt_corpus.parts.balance`, filling, the quote
check). `wpt_corpus.parts.link` is the selection's side of the protocol.
The preparations are `wpt_corpus.programs` (wpt-texts) and
`wpt_corpus.vocabulary` (wpt-vocabulary).

A link between parts exists only when a part's code asks for it, such as
taking nothing an earlier part took, which keeps held-out texts out of
training. The freight gives the mechanism (what earlier parts took), the
part's code the policy.

## Where a change goes

| Change | Goes in |
| --- | --- |
| which texts a part takes, how many, balancing by tag | that part's code (`wpt_corpus.parts`) |
| the form a part is written in (texts, task lines) | that part's preparation (`wpt_corpus.programs`) |
| a new part (held-out rule, safety, ...) | new part code, its name in `wpt_corpus.roles` and in the `roles` of the order schema (packages/wpt-orders), `PART` in the steps that read it |
| reading the depot, the sandbox, the dock, resumes, erasures, keys | the freight |

A rule that would make the freight know a tag, a kind's meaning or a
part's purpose belongs in a part's code instead. The documents are
docs/api/freight.md, docs/api/preparation.md and docs/data-selection.md.

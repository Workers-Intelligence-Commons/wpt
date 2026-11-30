# Tokenizer

WPT has its own byte-level BPE tokenizer (`packages/wpt-tokenizer`), with its
hot loops in Rust (PyO3, built by maturin when the workspace is installed).
It turns bytes into token ids and back, and knows no format: what a
conversation or a document becomes in tokens is `wpt_formats`'s
([chat-format.md](chat-format.md)).

- **Every byte has a token** (ids 0-255), so encoding never drops anything.
- Id 256 is the end-of-document token.
- Ids 257 to 512 are reserved. Encoding text never produces them, and
  decoding gives them no bytes. The tokenizer gives them no meaning: the
  model's formats name the ones they use (`wpt_formats`;
  [chat-format.md](chat-format.md), "Tokens").
- Each learned merge adds the next id from 513 on.
- Text is first cut into chunks by ASCII whitespace only (a chunk is a word
  with at most one leading space, or a run of whitespace), so results never
  depend on a Unicode version.
- Each thread that encodes keeps its own cache of encoded chunks (up to
  about a million, then it starts again empty), so threads encoding at
  once never wait for each other, and the tokens never depend on the cache.
  A thread's cache goes when the thread ends.
- Training reads every document, but counts the chunks in a table of a
  fixed number of slots (Space-Saving: Metwally, Agrawal and El Abbadi,
  2005), so the memory does not grow with the corpus. A chunk already in
  the table has its count raised; a new chunk takes a free slot with count 1;
  when the table is full, the slot with the smallest count is evicted and
  the new chunk takes it with the evicted count plus 1, recording the evicted
  count as its error. A chunk's true count is then between its count less
  its error and its count, and every chunk more frequent than the smallest
  count is in the table. Equal counts are told apart by the chunk's bytes,
  so the same documents in the same order always give the same table and
  the same vocabulary. The merges are learned from the table's chunks and
  counts. While the documents have no more distinct chunks than the slots,
  no chunk is evicted, every count is exact and the order of the documents
  does not matter. The number of slots (50,000,000) is fixed in the
  tokenizer's code, never measured from the machine, so a vocabulary never
  depends on the machine that trained it; it keeps reading and learning
  together within about 25 GB.
- The learning step uses every core of the machine: the merges come one
  after the other, and the work inside each one is shared between threads.
  It gives the same vocabulary as on one core, whatever the number of cores.

## Vocabularies

A vocabulary (the list of merges) is learned once and shared by every
order and model that names it, by its sha256.

The freight learns a vocabulary outside the depot: a request names a
snapshot, its shares and a sample in bytes, and the program
`wpt-vocabulary` learns from the plain texts the freight chooses, read once
in the order of the snapshot's listing. Each share fills its proportion of
the sample's bytes, balanced by tag with the section's `alpha`, as a
corpus fills its shares ([data-selection.md](data-selection.md), "Shares",
"Balancing by tag" and "Filling a part").
The delivery on the dock holds `vocabulary.json`, and its items tables
list the texts it read, in that order ([api/freight.md](api/freight.md),
[api/preparation.md](api/preparation.md), "wpt-vocabulary"). An erasure is
written into its delivery note and does not make it stale.

A depot may also hold tokenizer recipes and the vocabularies they trained,
which it keeps and never writes: no command or page of the depot
makes, edits, trains or imports one, and a clone and a pull carry them
with the rest of its rows ([architecture.md](architecture.md), "Following
an upstream"). A tokenizer recipe is a revised row (`tokenizers_revisions`):
its name, its sample (the snapshot whose plain texts trained its
vocabulary, and the kinds it read) or, for a revision written before
snapshots, a dataset, `sample_bytes`, `vocab_size` and a note, its
`version` raised by each change of what trains it. `vocabularies` holds at
most one vocabulary for each version of a tokenizer recipe, and `vocabulary_texts`
every text it trained on, in the order they were read, by its depot (empty
for the depot that holds the recipe, the web address for another depot)
and its id there. Some docks hold some of those vocabularies as adopted
deliveries (below); the web app serves none of them.

### A vocabulary in an order

The data section of a model family's size names its vocabulary in one of two forms
([data-selection.md](data-selection.md), "The data section of a model
order"):

- `{"size": N, "sample_bytes": B}`: a vocabulary of N entries learned on B
  bytes of the plain texts of the section's own snapshot, chosen with its
  shares. The order never holds its sha256: the vocabulary's delivery note
  gives it.
- `{"sha256": S, "size": N}`: the vocabulary of that sha256, which the dock
  must hold. This is how an order keeps the vocabulary of an earlier model.

`wpt build-resources FAMILY:SIZE` sends the order of that size's
requests to the freight in order: the vocabulary first when the order
learns one, then the measure of its bytes per token when its delivery
holds none ("Bytes per token", below), then the corpus, which holds texts
and names no vocabulary but is sized at that measure. It waits for the
jobs and prints their delivery notes (`wpt.resources`). Run again after it was stopped, it waits for the job of
the same delivery that is still queued or running, which goes on from its
checkpoint. A vocabulary named by its sha256 makes no request: training
reads the delivery of that vocabulary the dock holds, the adopted one
(`adopted-<sha256>`) when there is one, else the vocabulary delivery of
that sha256 whose key comes first. The key of each delivery comes from the
order, the code `wpt-corpus` holds and the vocabulary's delivery on the
dock (with its measure), so `wpt train ORDER` finds both on the dock with
no depot and no freight at hand ([training.md](training.md), "Training").

A delivery is shown by what made it, never by a free name: `vocabulary
16,384 · snapshot 2026-11-23T02-27-38Z · research-paper 35 / books 15 /
government 5 / code 5 / encyclopedia 40 · 10,000,000,000 bytes`. That is
the `tokenizer` a model's weight files name for a vocabulary the freight
learned (`wpt.resources.label`).

Some docks hold vocabularies a depot's tokenizer recipes trained, and an
order naming one by its sha256 finds it there: the delivery
`adopted-<sha256>`, its file `vocabulary.json`, the result a
`wpt-vocabulary` delivery gives (`sha256`, `size`, `tokenizer_version`),
what the depot recorded of it (`adopted`: its tokenizer recipe's name and version,
the dataset it named, its sample and sample bytes, its count of texts and
their bytes), and as its items table the texts it trained on, in the order
it read them (`depot`, `id`, `change`). Nothing makes such a delivery
any more, so a dock that lacks one, or a vocabulary a depot gets later
through a pull, is refused by an order that names it: a new vocabulary is
one the freight learns. The weight
files of a model trained on it name it by its tokenizer recipe and version
(`classics version 1`).

An erasure never makes a vocabulary delivery stale, adopted or learned: the
freight writes it into the delivery's `erasures_since` and the delivery
stays fresh, so every order and model that names the vocabulary keeps
working and the merges learned from the erased text stay
([erasure.md](erasure.md)). The corpus that holds the text is stale, and
`wpt build-resources` makes it again with the same vocabulary.

### Bytes per token

An order sizes its corpus in tokens (`total_tokens`, `finetune_tokens`),
but the freight selects texts by their bytes, before any tokens are made.
A part's size in bytes is its size in tokens times the bytes of plain
text a token of the order's vocabulary stands for, 2 percent more
(`wpt_corpus.roles.part_bytes`, `MARGIN`): a vocabulary of 4,096 entries
and one of 65,536 cut the same text into very different counts of tokens.

- A vocabulary the freight learns measures itself: `wpt-vocabulary` keeps
  a bounded, evenly spread part of the texts it learns from
  (`wpt_corpus.measure.Sample`, 64 MiB at most, in blocks of 64 KiB that
  each end where the tokenizer's chunks always break), and its result
  gives `bytes_per_token`, the bytes it read over the tokens they make as
  plain texts (each text's tokens and the end of a document after it,
  the tokens of the blocks kept scaled to every byte), and `measure`, what
  it was measured on (`texts`, `bytes`, and the `bytes` and `tokens` of
  the blocks kept).
- A vocabulary named by its sha256 whose delivery holds no
  `bytes_per_token`, an adopted one, is measured once by a request of its
  own: one part, `measure`, that samples 64 MiB of the plain texts of the
  order's snapshot with its shares (`wpt_corpus.roles.MEASURE_BYTES`, the
  selection `sample`), and `wpt-measure`, which reads the vocabulary
  delivery as its input and answers the same measure, with the sha256 of
  the vocabulary file. Its key comes from the request, so every order of
  that snapshot, shares and vocabulary finds the same measure on the dock,
  and `wpt train` reads it there.

The margin covers the texts of a part differing from those the ratio was
measured on; a few more bytes cost only text a step leaves unread. One
ratio serves every part: it is measured on plain text, which the
pretraining part holds. The JSON of a conversation or a task holds more
bytes a token, so the fine-tuning part holds fewer tokens than its size
asks, which training reports, as for any part that holds fewer tokens than
asked. The pretraining part's settings keep its size in tokens (`tokens`)
beside its bytes, and the corpus's key covers both, so a corpus is made
again when the measure changes.

### One vocabulary, for good

A vocabulary never changes once learned. Every order that names it by its
sha256 uses it:

- **Adding or changing texts never retrains it.** Many orders and
  models, whatever their training settings, share one vocabulary, so a
  model can keep training on new data. A text the vocabulary was not
  trained on still encodes exactly, since every byte has a token, only less
  compactly.
- **A new vocabulary takes a new request.** For a big change (much more
  data, another size), an order asks for another one to learn. A change of
  the tokenizer's code asks for none: the vocabulary stays.
- **Erasure does not reach a vocabulary**: merges learned from text that
  was erased later stay in it (see [erasure.md](erasure.md)).

The tokenizer's version is in `packages/wpt-tokenizer/rust/Cargo.toml`; a
vocabulary file names it (see below). Bump it when a change makes the ids
mean other tokens.

### Where the vocabulary is checked

- A corpus the depot built onto the dock's `corpora/` names in its
  record its vocabulary's tokenizer recipe, version and sha256 and the
  vocabulary's file (`{"key", "sha256"}`, in the corpus's folder), and its
  id covers its sha256.
- A corpus delivery holds texts and names no vocabulary: training makes
  its tokens with the order's vocabulary, kept in the dock's cache under a
  key that covers the vocabulary's sha256 ([data-selection.md](data-selection.md),
  "Tokens at training time").
- Training reads the vocabulary of the order's vocabulary delivery (for a
  corpus of `corpora/`, the corpus's own), checked against its sha256, and
  writes it into the model folder as `vocabulary.json`, the name of the
  vocabulary deliveries' file. Every weight file's header names it:
  `tokenizer` (such as `classics version 1`) and `tokenizer_sha256`. The
  folder holds no `tokenizer.json`: that name is the one Hugging Face tools
  open as a tokenizer of their own format, and stays for an export in it.
- `wpt chat` and `wpt eval` load `vocabulary.json` only when its sha256
  is the one in the weights' headers (`TokenizerMismatch` otherwise), so a
  model never runs with another vocabulary. A folder that holds its
  vocabulary as `tokenizer.json` and no `vocabulary.json` loads that file,
  under the same check.

A vocabulary file is canonical JSON:

```json
{"format":"wpt-bpe","merges":[[a,b],...],"tokenizer_version":"0.3.0"}
```

A vocabulary file written by another tokenizer version is refused, since
its ids would mean other tokens: tokenizer 0.3.0 reserved ids 257 to 512,
so vocabularies of 0.2.0, and the models trained on them, need a new
vocabulary version and a new model.

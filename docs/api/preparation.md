# A preparation and its messages

A preparation is the program that writes one part of a delivery, from
the code the request sends ([freight.md](freight.md), "A request"). The
freight runs it in its sandbox ([freight.md](freight.md), "The sandbox"),
one program for one part, and talks to it through the program's standard
input and output. The program never reads the depot and never writes the
dock: it reads what the freight sends, writes files into the local folder
the freight names, and says what it wrote. The freight knows nothing of
what a preparation makes, and puts its files under the folder of its part.

WPT's preparations, `wpt-vocabulary`, `wpt-measure` and `wpt-texts`, are
modules of the package `wpt-corpus` (`wpt_corpus.vocabulary`,
`wpt_corpus.programs`), which WPT sends as code (`wpt_corpus.parts`). A
change to these messages changes this document in the same commit.

## The format

Each message is one line of JSON in UTF-8, ended by a line feed. Only the
freight's `weigh` and `take` (and a selection's `contents`) carry content:
each names its length in `bytes`, and exactly that many bytes follow the
line. No message of the
program carries content, so in its messages `bytes` is a field like any
other. The format does not depend on the channel (`freight.messages`,
`wpt_corpus.channel`).

## From the freight

| Message | Meaning |
| --- | --- |
| `{"type": "start", "settings": {...}, "inputs": {"<name>": "<local folder>"}, "out": "<local folder>", "threads": N}` | the first message; `inputs`: the folder of each delivery the request names, holding its files; `threads`: how many the program may use; `resume`, when the job goes on (below) |
| `{"type": "weigh", "ref": R, "kind": K, "bytes": B}` + content | how much does this item weigh in your unit? |
| `{"type": "take", "ref": R, "depot": D, "id": I, "name": N, "piece": P, "kind": K, "pool": T, "bytes": B}` + content | prepare this item; the items come in the order of the delivery. `depot`: the depot that owns the item; `name`: the item's id, or `<id>#<n>` for the piece `n` of a long text; `piece`: `n`, or null; `pool`: the label the part's selection chose it with |
| `{"type": "end"}` | no more items |

The content of a plain text is its UTF-8 text, a piece's the piece. An
item's content is its JSON, and a conversation's excerpts each come
written as the passage it quotes.

## From the program

| Message | Meaning |
| --- | --- |
| `{"type": "ready", "name": "...", "version": "...", "unit": "bytes", "kinds": [...], "weighs": true, "on_erasure": "stale"}` | the answer to `start`; `version` changes whenever the same messages give other files or weights, and the delivery note records it (the delivery key covers the code itself); `unit`: what its weights count, `null` for a program that gives none; `kinds`: the kinds it prepares; `weighs`: whether it answers `weigh`, which needs a unit; `on_erasure`, optional: what an erasure that reaches one of the delivery's items does, `stale` (the default) or `note` (the erasure written into the delivery note, which stays fresh; [freight.md](freight.md), "Erasures") |
| `{"type": "weight", "ref": R, "weight": N}` | the answer to `weigh` |
| `{"type": "taken", "ref": R, "weight": N, "at": {...}}` | the answer to `take`, in the order of the `take` messages; `weight`: a whole number in its unit, absent or `null` for a program with no unit; `at`: where the item lies in the files, each field a whole number copied into its row of the items table, and named as none of the fields the freight gives that row (`depot`, `id`, `revision`, `kind`, `title`, `authors`, `address`, `licenses`, `tags`, `notice`, `scores`, `piece`, `quotes`, `bytes`, `part`, `weight`; [freight.md](freight.md), "A delivery on the dock"): such a name fails the job |
| `{"type": "file", "path": "...", "items": N, "hash": "...", ...}` | a file under `out` is complete; `items`: the items it holds; `hash`, optional: the hash of its content the delivery id covers in place of the file's sha256, for a file whose bytes may differ where its content does not; any other field is the program's own. The delivery note keeps the whole message apart from the file's place on the dock, and the freight sends it back on a resume |
| `{"type": "log", "level": "...", "text": "..."}` | a line for the job's log; `level` one of `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `{"type": "done", "result": {...}}` | the answer to `end`, after its last `file` |
| `{"type": "failed", "reason": "..."}` | the program cannot do its part; the job fails with that reason |

## Rules of the exchange

- The same messages in the same order give the same files, byte for byte
  where the format allows, and always the same content hashes, on any
  machine and with any number of threads.
- A `weight` never depends on the other items, and a `taken` gives the
  item the weight its `weigh` gave.
- The freight may send many messages before it reads an answer: the
  program reads them while it works and answers in order. The freight
  sends from a thread of its own, so neither side waits on a full pipe.
- A program that exits without `done` or `failed`, or writes a line that
  is no message, fails the job.
- A file is uploaded once the next `taken` or the `done` after its `file`
  message arrives: the freight then uploads every file said, writes the
  items rows taken so far, and keeps a checkpoint. The program does not
  touch a file after it said it.
- To go on after a job was cut short, the freight starts the program again
  with the same `out` folder and sends `start` with `"resume": {"files":
  [...], "after": R}`: the `file` messages already uploaded, as the program
  sent them, and the `ref` of the last item they hold. The freight then
  sends the items after that one. The program goes on from what those
  messages say and writes the same files a run that never stopped writes.
  A `file` message therefore carries whatever the program needs to go on.

## The cost of `weigh`

A selection that sizes its part in the preparation's unit asks for the
weight of every text it may take. WPT's parts size theirs in the bytes the
snapshot's rows give each text, which the freight knows already, so they
ask for no weight. The freight sends one `weigh` message an item, the
items a selection names at once, and does not put several items in one
message.

## wpt-vocabulary

`wpt-vocabulary` learns a vocabulary. Its one setting, `vocab_size`, is
the size of the vocabulary, at least 513. It prepares plain texts only and
takes no input. It has no unit and weighs nothing (`unit: null`,
`weighs: false`): its sample is a size in bytes, which WPT's selection
measures on the bytes the snapshot's rows give each text. Each `taken`
carries no weight and no `at`.

- The texts go to the tokenizer's training as they come, read once in the
  order sent, as `wpt_tokenizer.Tokenizer.train` reads a stream, so the
  same texts in the same order give the same vocabulary
  ([tokenizer.md](../tokenizer.md)).
- At `end` it writes `vocabulary.json`, the canonical vocabulary file,
  says it, and answers `{"sha256", "size", "tokenizer_version",
  "bytes_per_token", "measure"}`: how many bytes of the texts it read a
  token of the vocabulary stands for, measured on a bounded, evenly spread
  part of them, and what that part held (`texts`, `bytes`, `measured`:
  the `bytes` and `tokens` of the blocks kept;
  [tokenizer.md](../tokenizer.md), "Bytes per token").
- Its version names the tokenizer's version.
- It learns from every text at once and cannot go on after a stop: it
  answers a `start` that resumes with `failed`. Since it says its one file
  at the end, the freight keeps no checkpoint before it, and a job cut
  short starts over.
- `on_erasure` is `note`: an erasure that reaches a text it read is
  written into its delivery note, which stays fresh, and the merges
  learned from that text stay.

## wpt-measure

`wpt-measure` measures the bytes per token of a vocabulary that holds no
measure of its own, on plain texts ([tokenizer.md](../tokenizer.md),
"Bytes per token"). It takes no setting and one input, `vocabulary`, the
folder of a vocabulary delivery, whose `vocabulary.json` it reads. It
prepares plain texts only, has no unit, weighs nothing and writes no
file; each `taken` carries no weight and no `at`.

- It keeps a bounded, evenly spread part of the texts sent, as
  `wpt-vocabulary` does, and at `end` answers `{"sha256" (of the
  vocabulary file), "bytes_per_token", "texts", "bytes", "measured"}`.
- It measures every text at once and cannot go on after a stop: it
  answers a `start` that resumes with `failed`, and a job cut short starts
  over.
- `on_erasure` is `note`: an erasure that reaches a text it read is
  written into its delivery note, which stays fresh.

## wpt-texts

`wpt-texts` writes a corpus as the texts its part's selection chose. It
takes no input: a corpus depends on no vocabulary, and training turns its
texts into tokens ([data-selection.md](../data-selection.md), "Tokens at
training time"). Its one setting, `shard_bytes`, is how many bytes of
content a text file holds before it closes (256 MiB by default). Its unit
is bytes: an item weighs the bytes of its content. It prepares
conversations, plain texts and tasks.

- A plain text, a piece or a conversation goes as its content into a text
  file of its kind (`plain-NNNNN.parquet`, `conversation-NNNNN.parquet`;
  the format: `wpt_corpus.texts`), one row per item: its `content`, its
  `source` the item's depot, its `document` the item's `name`, its `pool`
  the share's tag.
- A task becomes one line of `tasks.jsonl`, `{"content", "depot", "id"}`
  as JSON text with its keys sorted.
- Once a text file holds `shard_bytes` bytes, the text file of each kind
  closes, and each is said as it closes; `tasks.jsonl` is said at the
  end. Its `file` messages carry `kind`, `bytes`, `text_sha256`, `rows`,
  `sources`, `hash` (its `text_sha256`) and `so_far` (what was taken up
  to then), which a resume reads back.
- An item's `at` is `{"row": N}`: its row among the rows of its kind over
  the text files in order, a task's line in `tasks.jsonl`.
- Its result: `plain_bytes`, `items_bytes` (conversations and tasks),
  `files` (by kind, each file's `path`, `text_sha256`, `rows`, `bytes`,
  `sources`), `tasks` (`path`, `count`, or null) and `fingerprints` (by
  kind, of the texts a training step reading that kind reads).
- A `tasks.jsonl` file message carries `so_far` and `tasks_sha256` (the
  file's SHA-256), which a resume reads back.

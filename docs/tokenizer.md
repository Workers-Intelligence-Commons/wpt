# Tokenizer

WPT has its own byte-level BPE tokenizer (`packages/wpt-tokenizer`). It
turns bytes into token ids and back, and knows no format: what a
conversation or a document becomes in tokens belongs to the chat format
([chat-format.md](chat-format.md)).

- Every byte has a token, ids 0 to 255, so encoding never drops anything.
- Id 256 ends a document.
- Ids 257 to 512 are reserved. Encoding text never produces them, and the
  tokenizer gives them no meaning: the model's formats name the ones they
  use ([chat-format.md](chat-format.md), "Tokens").
- Each learned merge adds the next id from 513 on.
- Text is cut into chunks by ASCII whitespace only, so the tokens never
  depend on a Unicode version. A vocabulary may name the finer rule
  `classes` instead (`"chunking": "classes"` in its file and in the
  order's learned vocabulary): runs of letters, each digit alone, runs of
  punctuation, runs of line ends and runs of other whitespace, a single
  space joining the letters or punctuation after it. A non-ASCII
  character counts as a letter, except the no-break space, `¡ § « ¶ · » ¿`,
  the General Punctuation block (U+2000 to U+206F, so `’ “ ” — …`) and the
  CJK punctuation (U+3000 to U+303F), read as punctuation or spaces. These
  are fixed byte sequences, so the rule still holds in every Unicode
  version. A
  vocabulary file without the key cuts by whitespace, so every vocabulary
  learned before the rule keeps its bytes and its sha256.
- Learning a vocabulary counts chunks in a table of a fixed size, so its
  memory does not grow with the data. The table's size is set in the
  code, never measured from the machine, and ties are broken by the
  chunk's bytes: the same texts in the same order give the same
  vocabulary on any machine and with any number of cores.

## One vocabulary, for good

A vocabulary, the list of merges, is learned once and named by its
sha256. It never changes:

- Adding or changing data never retrains it. Many orders and models share
  one vocabulary, so a model can keep training on new data. A text the
  vocabulary was not trained on still encodes exactly, only less
  compactly.
- A new vocabulary is asked for by an order, for a big change such as much
  more data or another size.
- An erasure that removes a text a vocabulary learned from reaches the
  vocabulary's delivery: the freight deletes its files
  ([api/freight.md](api/freight.md), "Erasures"), and an order then names
  another vocabulary or learns one again. A model folder keeps its own
  copy of its vocabulary.
- A model never runs with another vocabulary than the one its weights
  name.

A vocabulary file names the tokenizer's version. A change that makes the
ids mean other tokens raises that version, and a vocabulary of another
version is refused.

An order sizes its corpus in tokens, but data is chosen by its bytes,
before any tokens are made. The bytes a token stands for are measured on
the vocabulary, so that a part holds about the tokens its order asks for.

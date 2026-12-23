# Where in a text does a small model lose, and what does a size step buy?

This file asks one question: on which tokens a small language model's
loss sits, which of them a step of width improves, and which parts of a
trained model carry its predictions. The answer says where a change can
gain, before any trial of it.

## Answer

All statements here come from models of 2.4M to 4.7M parameters of usage
footprint, widths 64 and 96, a vocabulary of 16,384 (171 to 256 entries
per dimension of width), read on hand-written texts in nine languages of
up to 1,023 tokens. They hold in that regime; how they move with the
width past it is in Open.

- **A size step buys the rest of a word more than the next word.** From a
  width of 64 to 96, the tokens inside a word (whose text does not start
  with whitespace) are 59% of the tokens and take 71% of the gain, 0.534
  nats each, while the tokens that start a word hold 49% of the loss and
  take 29% of the gain, 0.308 nats each. **measured here**, the mean of
  three seeds at each width. Completing a word is lexical memory, which
  grows with the parameters; choosing the next word grows far less.
  **hypothesis**. It is the same split a hashed N-gram table's gain
  falls on ([lookup-memory.md](lookup-memory.md)).
- **The context rarely dictates the token.** With three tokens of
  context, a token the earlier text dictates (those three tokens always
  followed by it earlier in the text) is 4.9% of the tokens and 0.7% of
  the loss; a token whose context appeared earlier followed by something
  else is 5.4% of the tokens and 6.4% of the loss; tokens whose context
  never appeared earlier are 88.6% of the tokens and 92.4% of the loss,
  at a width of 64. **measured here**, on the same references as above,
  the mean of three seeds. So in this regime the
  loss sits in knowledge held in the weights, not in reading the context,
  and a change that improves copying or long reading has under a tenth
  of the loss to act on.
- **Size helps copying less than it helps the rest.** A token whose pair
  with the token before it already appeared in the text gains 0.227 nats
  from 64 to 96 (2.057 to 1.830), under half the 0.556 gained by tokens
  never seen before. The three-token split says the same: a dictated
  token costs 0.632 nats at 64 and 0.508 at 96, a gain of 0.12, and a
  token whose context never appeared 4.884 and 4.421, a gain of 0.46.
  **measured here**, three seeds at each width.
- **A size step does not buy a longer use of the context.** The gain per
  token is 0.44 to 0.46 nats at every position from 8 to past 512: the
  narrower model uses its context, relative to its start, no worse than
  the wider one. **measured here**, three seeds at each width.
- **Rare tokens lose most and gain most.** Tokens with ids above 4,096
  (the later, rarer three quarters of a byte-pair vocabulary) cost 6.121
  nats at 64 and gain 0.514 from the size step. **measured here**, three
  seeds at each width.
- **A size step does not buy every language the same.** Of nine
  languages, French gains most from 64 to 96, 0.596 nats per token
  against 0.44 over all of them. **measured here**, three seeds at each
  width; why it differs is not measured.
- **What a trained model leans on, part by part.** Setting one part's
  output to zero after training raises the loss most for window
  attention (+2.73 nats at 64, +2.51 at 96), then the shared experts
  (+0.93, +1.18), then the routed experts (+0.34, +0.45), though the
  routed experts hold most of the expert parameters. As the width grows
  from 64 to 96, exact attention weighs less (+0.56 to +0.17) and the
  sparse layers that read chosen far tokens more (+0.59 to +1.16); the
  exact layer of the second half weighs least (+0.02 and +0.06). At 64
  the first three layers carry most (+1.50, +1.40, +0.85 removed whole);
  at 96 the weight spreads to later layers. **measured here**, one model
  per width. Doubt, a confound of the method: a part removed after
  training measures what the model learned to lean on, not what the part
  would be worth had the model trained without it; a retrained removal
  of the routed or shared experts costs far less (0.033 to 0.045 bits per
  byte at about 1M parameters, [experts-and-loops.md](experts-and-loops.md)).
- **So the routed experts earn little for what they hold.** Per parameter
  held, they carry least of every part; their routing is mostly keyed by
  the current token ([lookup-memory.md](lookup-memory.md)). **measured
  here**, with the reading a **hypothesis**. Moving their parameters into
  token-keyed tables, giving them the full width, or giving them a
  router that reads the context did not change the loss beyond the
  spread between seeds (same file and [experts-and-loops.md](experts-and-loops.md)).
- **Moving layers between near and far reading does not move the loss.**
  Window attention weighs most and the far-reading exact layer least, yet
  turning 3 or 4 of 5 far-reading layers into window layers changes the
  bits per byte by under 0.006 ([layer-changes.md](layer-changes.md)).
  What a part carries after training does not say what more of it would
  buy. **measured here**, one run each.
- **Numbers and names hold their share of the bytes, not more.** In
  English, French, Spanish, Portuguese and German hand-written texts,
  tokens with a digit and tokens inside a capitalised word that does not
  open a sentence carry 8.6% of the bits on 7.3% of the bytes; numbers
  alone 0.9% of the bits on 0.6% of the bytes. Without German, whose
  nouns are capitalised, the class holds 4.9% of the bits on 3.9% of the
  bytes. **measured here**, one model of 2.9M parameters at 37 tokens
  per parameter. So facts of this kind cost a small model about as much
  per byte as the rest of the text, and a lookup that halved their loss
  would gain about 0.04 bits per byte: a change aimed at them has under
  a tenth of the loss to act on, as a change aimed at copying does. The
  capital is a poor test of a name in a language that capitalises its
  nouns; a test of the part of speech would serve there.

## Evidence

- Our measures (cobaye family, with a window's first token not read as
  a start mark): references at width 64
  (`cobaye-0032`, `0034`, `0035`) and 96 (`0036`, `0082`, `0083`), three
  seeds each, each pair's mean; 688,490 tokens of the hand-written texts,
  each text read from its start over at most 1,023 tokens. Mean losses
  4.685 nats per token at 64 and 4.243 at 96; a size step from 64 to 96
  is about 0.22 bits per byte on those texts. The three-token context
  split is counted over the earlier tokens of the same text.
- The removals: `cobaye-0032` at 64 (4.718 nats with every part) and
  `0036` at 96 (4.246), one part's output set to zero at a time, the
  same texts.
- The share of numbers and names: the saved reference `cobaye-0260`
  (width 64, rate 0.004), every token's
  loss on the 707 hand-written texts (4.17M bytes), each text read in
  one window, on a processor; a token is classed by the text it spells.
  The texts in scripts without capitals are left out of the share. One
  model. Predicted: 10% to 25% of the bits; found 8.6%.

## Open

- Why a size step buys some languages more than others: the split of each
  language's gain by word start and by rare token would show whether it
  is the lexical memory again.
- How the split by word start moves with the width past 96, and with
  the tokens per parameter: if lexical memory is what a size step buys,
  the share of the gain inside words should fall once the model holds
  most of its vocabulary's words.
- The same split on a model of a larger width over vocabulary, where the
  output's rank no longer sits near the width
  ([width-and-vocabulary.md](width-and-vocabulary.md)).
- Why the far-reading exact layer weighs least when removed (+0.02 nats
  at 64, +0.06 at 96): the context may rarely dictate the token, or a
  long reach may be too costly to learn through. **hypothesis**, neither
  tested. A model trained without the far-reading layers' long reach,
  against the reference over several seeds, would say what far reading
  is worth when it cannot be leaned on: a loss within the spread of the
  seeds would say the reach is not used or not learned.
- A retrained removal of each attention kind at one width, to tell what
  a part is worth from what a trained model leans on.

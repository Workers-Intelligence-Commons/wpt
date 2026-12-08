# How are tokens kept evenly spread over the experts of a mixture?

This file asks one question: in a mixture of experts whose router chooses
a few experts for each token, what keeps every expert receiving its share
of tokens, and how fast after a shift in the routing.

## Answer

- A bias added to each expert's routing score, moved by a fixed step
  toward balance after each batch, follows a shift in the routing only at
  the speed of its step. Early in training the routing shifts faster than
  that, and some experts stay overloaded. **published, one source**,
  **unchecked**
- Setting each expert's bias directly to the value that would have
  spread the previous batch evenly, a quantile of that batch's scores,
  corrects a shift in one batch instead of many. The busiest expert's
  load early in training falls about 5 times, the loads settle within
  100 updates, and over training the busiest expert of each layer holds
  about 1.1 times an even share, against 1.5 to 2 times in some layers
  with fixed steps. **published, one source**, **unchecked**. Doubt: the
  two models compared differ in everything else as well, so the gap is
  not given to the balancing alone.
- The quantile can be exact or read from a histogram of the scores. A
  histogram's error is at most the width of one bin, so its imbalance is
  bounded by the share of tokens whose score falls in the bin that holds
  the quantile. **proved**, by counting. Where every score of a batch is
  on one machine, a sort gives the exact quantile, and the choice matters
  only when the batch is spread over machines.
- That balanced loads lower the loss is not shown by this source, which
  reports the loads and not the loss they give. **hypothesis** that it
  does: an overloaded expert serves tokens the others were sized for, and
  an idle one is parameters that train on nothing.

## Evidence

- *Pretraining Beam 2* (2026, https://reflection.ai/blog/pretraining-beam2),
  a laboratory's account, read through a summary and not word for word.
  256 experts in each layer, 8 chosen for a token, 57 layers of experts.
  No loss term balances the experts across batches; a loss on each
  sequence keeps them balanced within one. The quantiles are computed
  exactly, by four rounds of histograms of 256 bins across the machines.
  The loads early in training are measured on a 5.6B model.
- *Kimi K3* (2026, arXiv 2607.24653), as the source above reports it:
  quantile balancing from a histogram of 1,000 bins. Not read.

## Open

- **Whether the loss follows the balance.** One model trained with
  fixed-step biases and with quantile biases, twice each: the loss, and
  the busiest expert's load over training. A gap in load with no gap in
  loss beyond the spread between runs says balance is worth its cost
  only for speed.
- **How the imbalance left moves with the experts chosen over the
  experts there are.** The source measures one ratio, 8 of 256. With
  fewer experts each one's share is larger and its count less noisy, so
  the same method should balance better; nothing read measures it.

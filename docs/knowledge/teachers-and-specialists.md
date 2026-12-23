# Does a small model learn more from other models than from the text alone?

This file asks one question in two forms: whether a small model gains from
imitating a larger model trained on the same corpus, and whether several
small models, each trained on one domain, can be brought together into one
general model of the same size. Every teacher is trained from scratch on
the student's corpus: no model from outside is used.

## Answer

The question is open between 1B and 5B training tokens under 500M
parameters: published work has 10M words on one side and hundreds of
billions of tokens on the other.

### A student and its teachers

- On a very small corpus, 10M words, a student that imitates teachers
  trained on the same data beats the same model trained alone on most
  tests. **published, agreed**. Doubt: one source on 10M words finds the
  opposite, a student of a plain teacher below the model alone (arXiv
  2411.16487 in the Evidence). What its teacher or its tests do
  differently is not known here; its setup beside *Baby Llama*'s would
  say whether the sources disagree or measure different things.
- With billions of tokens, and the teacher's training counted in the cost,
  imitation does not pay: it wins only under a threshold of tokens and when
  the teacher already exists. **published, one source**. Set beside the
  statement above, the gain of imitation falls as the student's tokens
  grow, but the two differ in a second way: the small-corpus sources do
  not count the teacher's training, and this one does, so the comparison
  confounds the tokens with the cost counted.
- Why imitation helps most with few tokens: at each position the
  teacher's distribution gives the student a probability for every token
  of the vocabulary, where the text gives one observed token, so each
  token read carries more of what the student must learn. That matters
  while the text is too short to show the distribution, and less as the
  tokens grow. **hypothesis**. It predicts that, at one size, the gain of
  a student over the model alone falls steadily as its tokens grow, and
  that a teacher helps most when it has read text the student has not.
  The second agrees with two models that teach each other: they gain much
  on separate data and little on the same data (**published, one
  source**, **unchecked**).
- A teacher of the student's own size, or the student's own earlier
  self, can still make a better student. **published, agreed**. In the
  one source that tests it, the gain holds only when the student keeps
  the loss on the text beside the teacher's. **published, one source**
- A larger teacher is not always a better one. **published, agreed**. In
  one source the gain of imitation rises with the student's size against
  the teacher's: a student under a tenth of its teacher's size loses, and
  one of a fifth or more gains (**published, one source**,
  **unchecked**). That source changes the student's size along with the
  ratio, so the gain may follow the student's size rather than the
  ratio: a confound. A mechanism the figures suggest: a student too small
  to represent its teacher's distribution spends its capacity on what it
  cannot reach. **hypothesis**, tested by students of one size under
  teachers of several sizes.
- More teachers are not better: two teachers made a better student than
  four or six, on 10M words. **published, one source**
- Imitating for the whole run can harm a student that imitating only at
  the start helps: in one source the first sixth of the run gained and the
  whole run lost. **published, one source**, **unchecked**. Doubt: the
  gain is 0.005 in loss, which may lie within the spread between two runs
  of one model ([run-to-run-spread.md](run-to-run-spread.md)); whether
  the source trained several seeds is not known here.
- Imitation can harm what the student does with its context, copying
  included. **published, one source**

### Specialists brought together

- Averaging the weights of models that never shared a start fails: the
  result is no model at all. A shared first phase, or frequent averaging
  during training, repairs it. **published, agreed**
- One cause is a symmetry: swapping two hidden units of a layer, with the
  weights that read them in the next layer, leaves the function the same,
  so two models trained from different starts can hold the same features
  in different orders, and averaging them adds unrelated units together.
  **proved**, for the symmetry. That it is the whole cause is not: matching
  the units before averaging repairs wide image models and leaves a
  barrier in text models. **published, agreed**, **unchecked**
- How long the shared start must be differs by what it is for: for two
  copies of an image model to average without loss, 1.5% to 20% of
  training, depending on the task; for averaged text specialists to do
  best, 60% to 70%. **published, one source** for each, **unchecked**.
  The two measure different things, the least shared start that averages
  and the best one, so the gap between them is not a relation between images and
  text.
- Averaging often keeps models averageable: image models pulled toward
  their average every 10 updates beat each of them, and text models
  trained on skewed domains and averaged every 500 updates come within 2%
  of the perplexity of one model given as many updates. **published, one
  source** for each, **unchecked**. How the loss grows with the interval
  between averages is not measured in one setting.
- An average of domain specialists that shared the first half of training
  beats one model of equal compute on the domains seen, and loses on unseen
  domains at 125M parameters. **published, one source**. In that source
  the average's advantage changes with size: on the domains seen it
  shrinks from 10% lower perplexity at 125M to 6% at 1.3B, and on the
  unseen ones a 13% loss at 125M turns into an 8% gain at 1.3B.
  **published, one source**, **unchecked**, two sizes. Doubt: the turn on
  unseen domains rests on the 1.3B figures of the Evidence; comparing
  them with the paper's own table would say whether both are the average
  of the specialists against one model of equal compute.
- The working assumption: the form of specialists with a chance to pay is
  a common model trained first, then branches by domain, then one average.
  When a series of sizes is trained anyway, a larger model already exists
  beside each small one, and its training is spent whatever the small one
  does; imitation is then judged without the teacher's cost, the case
  where the published sources find it can pay. **hypothesis**

## Evidence

All figures from published sources in this section are **unchecked**: they
were read through an automatic reader of the papers' pages. Each source
exists under the id or address given.

### A student and its teachers

- *Baby Llama* (2023, arXiv 2308.02019). A student of 58M and teachers of
  705M and 360M, all trained on the same 10M words. The student beats the
  same model trained alone on most grammar tests and loses on some. Two
  teachers beat 4 or 6.
- *BabyLlama-2* (2024, arXiv 2409.17312). A student of 345M with two
  teachers of its size, 9.5M words: 64.0 against 61.3 to 63.6 for the
  teachers. The authors do not know where the gain comes from.
- *Born Again Neural Networks* (2018, arXiv 1805.04770). The same model
  taught by itself: perplexity 71.87 to 68.56 at 52M, only when the loss on
  the text is kept beside the teacher's.
- *Distillation Scaling Laws* (2025, arXiv 2502.08606). 143M to 12.6B. With
  the teacher's training counted, the best student is always worse than a
  model trained on the text; a stronger teacher can make a worse student.
- *Pre-training Distillation: A Design Space Exploration* (2024, arXiv
  2410.16215). Teachers of 9B and 32B. A student of 330M loses, 32.1
  against 32.6; one of 6.8B gains, 49.8 against 44.9. It pays when the
  student has a tenth of the teacher's size or more. The 330M student is
  a thirtieth to a hundredth of the teachers, the 6.8B one a fifth to
  three quarters.
- *Distilled Pretraining* (2025, arXiv 2509.01649). Teacher of 8B, student
  of 1B, the same data. Imitation harms learning from the context and the
  heads that copy; leaving it out on the tokens the teacher is surest of
  repairs part of it.
- arXiv 2410.18779 (2024). Imitating for the whole run hurts, 2.071 against
  1.868; for the first sixth of the run it gives 1.863 and 28% less time.
- *Large scale distributed neural network training through online
  distillation* (2018, arXiv 1804.03235). Two models that teach each other
  reach the same error in half the updates on separate data, and gain
  little on the same data.
- Against: arXiv 2411.16487 (2024). On 10M words a plain teacher gives
  47.65 against 49.62 for the model alone.

### Specialists brought together

- *Branch-Train-Merge* (2022, arXiv 2208.03306). 8 domains, specialists of
  125M to 1.3B after a shared phase of half the updates. Without a shared
  phase the average has a perplexity in the thousands. With it, against one
  model of equal compute: 18.0 against 19.9 on seen domains and 28.5
  against 25.2 on unseen ones at 125M; 13.4 against 14.2 and 17.0 against
  18.4 at 1.3B. The best shared phase is 60% to 70% of training. The
  relative gaps of the Answer come from these figures: 18.0 / 19.9 = 0.90,
  13.4 / 14.2 = 0.94, 28.5 / 25.2 = 1.13 and 17.0 / 18.4 = 0.92.
- *Linear Mode Connectivity and the Lottery Ticket Hypothesis* (2019, arXiv
  1912.05671). Two copies can be averaged after a shared start of 1.5% to
  20% of training, by task. Images only.
- *PAPA* (2023, arXiv 2304.03094). Models averaged once at the end: 9.26%
  against 79.35% for each. Pulled toward their average every 10 updates:
  82.1 against 80.2. Images only.
- *DiLoCo* (2023, arXiv 2311.08105). 60M to 400M, 8 workers on data skewed
  by domain, averaged every 500 updates: perplexity 15.02, against 14.72
  for one model given as many updates in all.
- *Git Re-Basin* (2022, arXiv 2209.04836) and arXiv 2403.00986 (2024).
  Matching the units of two models before averaging works for wide image
  models and leaves a barrier for text models.
- *Branch-Train-MiX* (2024, arXiv 2403.07816). Specialists become the
  experts of one larger model; the result is larger than a specialist.
- *Distilling the Knowledge in a Neural Network* (2015, arXiv 1503.02531).
  61 specialists; putting them back into one model is left undone.
- The symmetry of hidden units: a layer computes f(W₁x) and the next
  reads it through W₂. Permuting the rows of W₁ and the columns of W₂ by
  one permutation gives the same output for every input, so a network of
  n hidden units has n! orderings of one function in each layer.

## Open

- **A teacher counted in the cost, on 1B to 5B tokens, under 500M
  parameters.** A measure trains a small model alone and the same model
  with the next larger model of its series as teacher, and compares the
  loss, a copying test (the model repeats a span of its context) and the
  time.
- **The gain of imitation against the tokens.** One student and one
  teacher at three or more token counts, the teacher's cost left out,
  would test whether the gain falls steadily as the tokens grow, as the
  hypothesis on the teacher's distribution predicts, and give the token
  count where it reaches zero.
- **The student's size against the teacher's.** Students of one size
  under teachers of two to four sizes would separate the ratio from the
  student's own size.
- Whether imitation delays or brings forward copying at these sizes.
- **Specialists of one small size against one model.** A measure trains a
  common model for half the updates, branches by domain, averages, and
  compares with one model of equal compute on seen and unseen
  domains. No source does it under 125M. With the 125M and 1.3B figures of
  *Branch-Train-Merge*, it would give a third point of how the gap on
  unseen domains changes with size.
- Putting specialists trained from scratch back into one model of the same
  size by imitation, against one model of equal compute: not measured.
- Whether routed experts, a layer that sends each token to a few of many
  sub-networks, already do inside one model what domain specialists
  would do.

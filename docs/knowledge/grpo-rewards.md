# How should a group's rewards become each attempt's advantage?

This file asks one question: when a model learns from groups of its own
attempts at a task, each scored, how the scores of a group should become
the weight each attempt gets in the update, and how parts of a reward
should be weighed so that none can be gamed.

## Answer

- An advantage taken as the reward minus the group's mean ignores any
  part of the reward that every attempt of the group receives alike:
  adding the same amount to every reward of a group leaves every
  advantage unchanged. A penalty or a bonus therefore teaches only
  through the attempts of a group that it separates. **proved**, from the
  definition of the mean
- Dividing that advantage by the group's standard deviation gives every
  group's advantages a root mean square of 1, whatever the spread of its
  rewards (√((G − 1)/G) when the standard deviation divides by G − 1, G
  the group's size; a group of equal rewards has none, and is left at 0
  or guarded by a small constant). A group whose rewards barely differ then weighs as much in the
  update as one whose rewards differ widely, for differences that may be
  noise. **proved**, by the definition of the standard deviation
- With rewards of 0 or 1 and a share s of the group's attempts right, the
  advantages without division are 1 − s and −s, of root mean square
  √(s(1 − s)); dividing by the standard deviation multiplies them by
  1 / √(s(1 − s)). That factor is 2 at s = ½ and grows without bound as s
  nears 0 or 1, so the tasks the model almost always passes, or almost
  always fails, gain the most weight from the division. In a group of G
  attempts s lies between 1/G and 1 − 1/G when the rewards differ, so the
  factor is at most G / √(G − 1), about √G. **proved**, from the two
  definitions
- A group whose attempts all earn the same reward has every advantage
  equal to 0 and adds nothing to the update. With rewards of 0 or 1, a
  task the model passes with probability π gives such a group with
  probability π^G + (1 − π)^G, which falls as the group grows. **proved**
- Normalizing by the group can erase a penalty the reward was designed to
  give, when few distinct answers appear in a group. **published, one
  source**, **unchecked**. The first statement above gives a mechanism
  for it: a penalty that every attempt of a group receives is removed
  with the mean.
- An action that ends an attempt with a safe score, such as declining to
  answer, can make the training collapse into taking it every time.
  **published, one source**, **unchecked**. Once every attempt of a group
  takes it, the group earns one reward, its advantages are 0, and the
  reward gives no gradient that could lead the model back to answering.
  That the collapse then stays is **proved** for the reward's part of the
  update; what the paper finds of the penalty that keeps the model near
  its start was not read
- With a reward of `w_correct × correct + w_cal × (1 − (confidence −
  correct)²)`, every right answer earns more than every wrong one only
  when `w_correct > w_cal`: a wrong answer earns at most `w_cal`, with a
  confidence of 0, and a right answer at least `w_correct`, with a
  confidence of 0. **proved**, by computing the two rewards
- In the same reward, an answer right with probability π earns on
  average the most when the stated confidence equals π, whatever the
  two weights, as long as `w_cal` is above 0: the calibration term is
  the Brier score, a proper scoring rule. The weights set how much a
  wrong confidence costs, w_cal × (confidence − π)², and not where the
  best confidence lies. **proved**, by minimizing the expected square
- The working assumption: an advantage taken as the reward minus the
  group's mean, not divided by its spread, and a group size chosen with the
  weights of the reward, since normalizing by the group interacts with
  them. **hypothesis**

## Evidence

- *Abstention as an Action Can Kill Both the Reward Gradient and the KL
  Anchor* (2026, arXiv 2608.00301). Read through the plan of the project
  that wrote this file (issues #7 and #40 of
  https://github.com/Workers-Intelligence-Commons/wpt), not in the paper:
  an action that declines to answer can make training collapse into
  refusing everything, and group normalization can erase a designed
  penalty when few answers appear in a group. The sizes, the tasks and
  the figures were not read.
- *Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty*
  (RLCR, 2025, arXiv 2507.16806). It rewards correctness plus the Brier
  score of a stated confidence, the reward the statements on the weights
  above compute with. Read through the plan only.
- The advantages of rewards of 0 or 1: a group with a share s right has
  mean s, so a right attempt gets 1 − s and a wrong one −s. Their mean
  square is s(1 − s)² + (1 − s)s² = s(1 − s), which is also the group's
  variance, so dividing by the standard deviation multiplies each by
  1 / √(s(1 − s)) and brings their root mean square to 1.
- The best confidence: for an answer right with probability π and a
  stated confidence c, the expected calibration term is w_cal × (1 −
  π(1 − c)² − (1 − π)c²). Its derivative in c is 2 w_cal (π − c), zero
  at c = π, and the loss against c = π is w_cal × (c − π)².
- The other **proved** statements follow from the formulas they state.

## Open

- **The group's size.** A measure trains one model on the same tasks with
  groups of 4, 8 and 16 attempts, the advantage as the reward minus the
  group's mean, and gives the share of groups whose rewards are all equal
  (which teach nothing), the mean reward on held-out tasks and the
  calibration of the stated confidence. The share of equal groups should
  follow π^G + (1 − π)^G from each task's pass rate π; a gap from it would
  show the attempts of a group are not independent.
- **Dividing by the spread or not.** The same measure with the advantage
  divided by the group's standard deviation, to see whether the tasks
  almost always passed or failed take the larger weight the factor
  1 / √(s(1 − s)) predicts, and whether that helps or harms the held-out
  reward.
- **The weights of the parts.** No measure sets them: whether a weight of
  the calibration at half that of correctness keeps the confidence honest
  without slowing what the model learns of the task. The best confidence
  does not depend on the weights; how fast training reaches it may.
- The figures of the two sources, to be compared with their texts.

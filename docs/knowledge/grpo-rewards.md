# How should a group's rewards become each attempt's advantage?

This file asks one question: when a model learns from groups of its own
attempts at a task, each scored, how the scores of a group should become
the weight each attempt gets in the update, and how parts of a reward
should be weighed so that none can be gamed.

## Answer

- An advantage divided by the group's standard deviation gives a group
  whose rewards barely differ as large a step as a group whose rewards
  differ widely. Tasks the model almost always passes, or almost always
  fails, then get the largest steps, for differences that may be noise.
  **proved**, by the definition of the standard deviation
- Normalizing by the group can erase a penalty the reward was designed to
  give, when few distinct answers appear in a group. **published, one
  source**, **unchecked**
- An action that ends an attempt with a safe score, such as declining to
  answer, can make the training collapse into taking it every time.
  **published, one source**, **unchecked**
- With a reward of `w_correct × correct + w_cal × (1 − (confidence −
  correct)²)`, stating a low confidence never pays more than being right
  only when `w_correct > w_cal`: a wrong answer with a confidence of 0
  earns `w_cal`, a right answer with a confidence of 0 earns `w_correct`.
  **proved**, by computing the two rewards
- The working assumption: an advantage taken as the reward minus the
  group's mean, not divided by its spread, and a group size chosen with the
  weights of the reward, since normalizing by the group interacts with
  them. **hypothesis**

## Evidence

- *Abstention as an Action Can Kill Both the Reward Gradient and the KL
  Anchor* (2026, arXiv 2608.00301). Read through the project's plan (its
  GitHub issues #7 and #40), not in the paper: an action that declines to
  answer can make training collapse into refusing everything, and group
  normalization can erase a designed penalty when few answers appear in a
  group. The sizes, the tasks and the figures were not read.
- *Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty*
  (RLCR, 2025, arXiv 2507.16806). It rewards correctness plus the Brier
  score of a stated confidence, the reward the statement on the weights
  above computes with. Read through the plan only.
- The two **proved** statements follow from the formulas they state.

## Open

- **The group's size.** A measure trains one model on the same tasks with
  groups of 4, 8 and 16 attempts, the advantage as the reward minus the
  group's mean, and gives the share of groups whose rewards are all equal
  (which teach nothing), the mean reward on held-out tasks and the
  calibration of the stated confidence.
- **Dividing by the spread or not.** The same measure with the advantage
  divided by the group's standard deviation, to see whether the tasks
  almost always passed or failed take the steps the statement above
  predicts.
- **The weights of the parts.** No measure sets them: whether a weight of
  the calibration at half that of correctness keeps the confidence honest
  without slowing what the model learns of the task.
- The figures of the two sources, to be compared with their texts.

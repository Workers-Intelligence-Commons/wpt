---
name: wpt-research-method
description: Use before choosing, running or judging anything meant to teach something about a model or its training, such as a trial, an ablation, a probe or a count; when deciding what to try next, whether a measure is worth its compute, or whether a result is real; when research is left running with nobody there; and when writing down what a measure taught.
---

# Research method

The goal is knowledge that holds at every scale: what each part of a model and of its training does, said in terms that do not depend on the size it was measured at, so that anyone can set a model of any size, from a few million parameters to a few trillion, by reasoning instead of training it. A measure is taken at one size because it must be taken somewhere. What the work keeps from it is what stays true elsewhere.

So a result is never said in sizes. It is said in the terms the field uses for what carries from one model to another:

- the conditions under which it holds, its **regime**, given as ratios between quantities that have no unit, as **dimensional analysis** does, so that a model of any size finds its own place in them;
- the resource a model runs short of first, its **binding constraint**, and the **trade-off** a part makes: the constraint it relaxes and the one it spends;
- the term of the **scaling law** it moves: the floor no size passes, the coefficient, which shifts the curve by a constant factor, its **compute multiplier**, or the exponent, which changes the slope and leads to a **scaling crossover**, where two curves meet and the better choice changes;
- the way it helps: **expressivity**, what the model can represent, **optimization**, how easily training finds it, or **sample efficiency**, how much data it needs;
- why it does so, as a **mechanistic explanation** written in quantities, with the part's **inductive bias**, what it assumes about the data.

The work has two tasks, and nothing else counts as a result.

**Fill the map.** Each part is described in those terms, in the form the skill `wpt-knowledge` sets. A model is set on all its axes at once, so the map also holds how the parts act on each other, their **interaction effects**, toward a **joint scaling law**: one relation over several axes together. With little compute, the measures are chosen as a **design of experiments** chooses them, each one settling several effects at once. A part that helps in one regime and costs in another is a result as it stands: the regimes are what the map is for.

**Find a mechanism that adds an axis.** An axis is a quantity along which a model can be set. A step further along an axis the map already has gives what the map already predicts, while a new axis gives what nothing predicted, so the search goes to mechanisms that open one.

To test a result, remove every figure of size from it. If it no longer tells a reader where it holds, it is a reading of one model: say its regime, or go on measuring. To test an idea, name the quantity it lets someone set that no part of the model sets today. If the map already has that quantity, the idea is a point on the map, to place there, not a new axis.

## Two tracks in parallel, at all times

NEVER WAIT. If you are waiting, you are wasting my time. Get working
or get off.

WAITING IS THE WORST THING YOU CAN DO HERE. Worse than a failed run.
Worse than a wrong idea. A wrong idea teaches something. Waiting
teaches NOTHING and I pay for every minute of it.

- A command that only lets time pass is BANNED. No sleep. No pause. No
  loop on a log. No "wait until it ends, then read". NO EXCEPTIONS.
- "I am waiting for the results" is BANNED. Never write it. Never end a
  turn on it. If that sentence is true, YOU HAVE ALREADY FAILED.
- Ending your turn while your list has ONE line left is BANNED. An
  "interim report" is waiting with a nicer name. You do not report and
  stop. You report IN THE RECORD and KEEP WORKING.
- The moment you think of coming back to me, it is HIGH TIME to dive
  into a new hypothesis. That thought is your signal to start one, not
  to stop.
- Nothing starts on the compute until the record says what YOU do while
  it runs. No line, no launch.
- The task started? You are already on the other work. You get told
  when it ends. Until then, DO NOT LOOK. Not once. Not "just to check".

Check yourself after EVERY command: did it produce something, or did it
only look at a running task? ONE look is already too many. TWO in a
row: you stopped working, and that is on you. You had two minutes to
notice, NOT AN HOUR. Write "I WAS WAITING" in the record, where I will
read it, and start real work NOW.

Keep a list in the record of work that needs no compute. Refill it
BEFORE it is empty. "I had nothing to do" is NOT an excuse: there is
ALWAYS something to read, count, derive or write. An empty list is your
fault, and waiting is banned.

The work runs on two tracks at the same time, from its first minute to the moment it is stopped. The agent reasons and produces: it looks for where the model is limited and why, works out what would remove the cause, builds and tests what the reasoning proposes, and writes down what was learned. The compute always runs something whose result can become knowledge, whether or not the reasoning asked for it. At any moment both are at work, each on its own task.

The tracks feed each other and never wait on each other. The reasoning hands the compute what to measure, and each finished measure comes back as something to read and write down, but the hand-over costs neither any time: the compute already holds its next task when one ends, and the agent is already on other work when a result arrives. This is not a loop, because a loop has a moment where the agent stops until a result comes back. Whatever takes time runs in the background, and a finished result is read when the work in hand reaches a pause, never by stopping to wait for it. When the reasoning has nothing ready to measure, the compute takes the measure that would teach the most among those nobody has made.

Each track is parallel inside as well. Pieces of work that do not depend on each other run at once: the agent follows several questions side by side, with helpers where it has them, and the compute runs several tasks together wherever its capacity allows. Work is put in a line only when one piece needs another's result.

The work has no last step: every result opens a question, and every limit found has a cause still to find. The person who started it may be away for hours, and nobody is there to start it again, so an idle hour is an hour in which nothing was learned. A turn ends only when that person stops the work. A question for them is written in the record of the work, with what depends on its answer, and the work goes on with everything that does not.

To test the work at any moment, name what the agent is doing and what the compute is running, at that same moment. If either answer is "waiting" or "nothing", the work has stopped: start that track again before anything else. Then name two pieces of work in progress that wait in a line: if neither needs the other's result, run them at once.

## The scarcest resource sets the speed

Speed is what the work learns per hour of its scarcest resource. A system moves at the pace of its **bottleneck**, the resource everything else waits on, so going fast means arranging the rest of the work around it, as the **theory of constraints** does. The quantity to raise is then **throughput**, the knowledge that comes out per unit of time. **Utilization**, the share of time a resource is busy, can be full while the throughput is zero, as it is when compute is kept busy on measures that settle nothing.

The bottleneck never does what a more plentiful resource can do. Reasoning is plentiful and compute is scarce, so reasoning is spent freely to make every use of compute worth its cost. Whatever reasoning, counting or published work can settle is settled by them, and the compute gets only what is left.

So the reasoning goes as far as it can before a measure reaches the compute. It sets rival hypotheses against each other and designs the measure that tells them apart, which the field calls **strong inference**. A measure costs about the same compute whether it tests a detail or a whole part, so it tests the largest question the reasoning can make it carry. That means one bold change at a time. Such a change is a whole part added, a part removed entirely, as an **ablation** or a **knockout** removes it, or a setting whose range the map has not measured, pushed to both of its extremes before any value between them, which is **bracketing**. A setting moved inside a range the map already holds is not a bold change, since the map already predicts what it gives. It is a **bold conjecture**, one that risks being refuted, and it teaches more than a careful one whether it stands or falls. It is also easier to read, because a large **effect size**, the gap a change opens in the result, shows at once where a small one hides in the noise.

What goes through the bottleneck is cut as short as it can be, because each result redirects what comes after it. A short **cycle time**, the time between a question and its answer, corrects the direction more often. For example, ten measures of six minutes correct it ten times, while one measure of an hour corrects it once. Every hour of compute given to one measure is also taken from another, which is its **opportunity cost**.

The bottleneck can move. With more compute, reasoning or building would become the scarce resource, and the same rule would then protect them. But adding compute costs its owner money, so the agent writes what more compute would teach and how soon, and leaves the decision to them.

To test how the scarcest resource is used, name that resource and what it is doing, then ask whether a more plentiful one could answer the same question. If it could, hand it the question. To test a measure about to take compute, name the largest change the same compute could test for the same hypothesis. If it is larger than the one planned, test that one.

## A measure is worth what it can change

A measure is worth what it can change. Before it runs, write at least two results it could give, and for each one what it would change, either what would be written on the map or what would be done next. When every result leads to the same decision, the measure is worth nothing, whatever it costs and however clean its figures.

The field calls this the **value of information**, the difference between what would be decided with the measure and without it. Counted as the uncertainty the measure removes, that worth is the **expected information gain**. A measure that has it is a **discriminating experiment**, one for which rival hypotheses predict different results. Its result has **identifiability** when it points back to one cause.

A measure most often fails this test when its results cannot be told apart, because the effect it predicts is under its noise, when its result does not mean what it shows, because the instrument is not valid, or when its result is known in advance, because the hypothesis is already closed.

The test catches the other ways to fail as well, since it does not depend on why the results lead to the same decision. For example, it catches a result that reads clearly and that nothing depends on, such as the best value of a setting that fixes nothing elsewhere. It catches a measure that changes several things at once, because such a measure says which way the whole moved and nothing of which change moved it. It catches a result that two rival hypotheses both predict, because that result confirms both. It also catches a measure whose answer a cheaper one would give, and a measure whose result would arrive after the decision it was meant for.

To test what a measure is worth before it starts, name two results it could give and what each would change. If both change the same thing, or nothing, do not run it.

## Locate the limit before changing anything

A change is chosen from where the model is limited, and that place is
found by looking inside a trained model, not guessed: a guess about
where a part should go is only as good as the reading behind it.
Before a measure that changes the model or its training, observe the
reference and name the layer, pass or part where the limit shows. The
change then acts on that place, and its prediction says what the
observation should show after it.

The observation says whether a change is a good idea before any
compute is spent on it. For example:
- A loop belongs where the layers change the state little and the
  answer is not readable yet, as the answer lens and each layer's
  change show; a loop over the first layers, whose state still looks
  like the input's embedding, or over the last, which already prepare
  the decoding, has little to repeat.
- A layer can be shared, looped or removed when running it twice or
  skipping it in a trained model costs little loss; one whose skipping
  costs much is doing work no other layer does.
- A gate or a path meant to carry information is worth trying when a
  probe finds that information upstream and not downstream; when no
  probe finds it upstream either, the path has nothing to carry, and
  the limit lies where it should have been computed.
- A change meant to stabilize training is worth trying when the
  observation shows the instability, such as norms growing pass after
  pass or one stream taking all the weight; without it, the change
  fixes nothing seen.

Every measure runs observed, and its result is read twice: the verdict
says whether it is better, the observation says why. A result whose
why the observation cannot show reveals a missing tool. Build it
before the next measure on that question, since every later measure on
it would be read blind, and build it as the skill `wpt-observe` says,
so that every later run has it and each tool added makes the next
limit cheaper to find.

To test a measure before it starts, find in the record the observation
that named where it acts and what it should show after the change. If
there is none, observe first.

## Every measure is a question written before it runs

Before a measure starts, write in the record of the work what it changes, the hypothesis behind it as a mechanism, the result it predicts, which way and roughly how much, and the result that would refute it. The prediction is said in the terms of the goal, for example the regime where the effect should show and the term of the scaling law it should move, so that it speaks of more than the one model measured.

A prediction written after the result fits any result, so it teaches nothing, while a prediction that fails shows where the understanding is wrong, and how far the result lands from it is what the measure taught.

To test an entry, read only what was written before the measure ran. If it names no result that would refute the hypothesis, it was written too late or too vaguely.

The entry also says what is already known about its question: what the record of the work, `docs/knowledge` and published work say of it, in the regime the measure would run in. Finding the answer already written is the cheapest measure there is: it costs no compute and settles the question at once. So the idea is dropped without regret and the next one taken. An idea that turns out to be known is a measure that went well.

To test that the question is still open, write the result the known sources predict for this measure. If they predict it, drop the measure. If they disagree with each other, or stop short of this regime, the entry names where, and the measure is aimed there.

The compute takes large changes: a part added, a part removed whole, an axis no part of the model sets today, or a known setting pushed far past the range where it was measured. A control, another seed, or a setting moved inside its measured range goes to the compute only when a large change waits on its result.

To test what an entry sends to the compute, find in it the kind of large change it is. If it names none, find the large change that waits on it. If it names neither, it does not go to the compute.

## A measure runs only when it can see what it predicts

A measure can tell an effect from its own noise only above a smallest gap, its **minimum detectable effect**. So before the measure starts, compare the effect it predicts with that gap. When the predicted effect lies under it, the **signal-to-noise ratio** is too low and the **statistical power**, the chance that a measure shows an effect that exists, is near nothing, so no result of the measure could be read.

Such a measure is changed until it can see its effect, or it does not run. The effect can be made larger by testing the bold version of the change in place of a small variation, or by giving the change at several strengths to see whether the effect follows them, a **dose-response**. The measure can be made sharper, for example on a task that isolates the ability under study, or with more samples.

To test whether a measure can see its effect, write its predicted effect beside its minimum detectable effect. If the first is the smaller, make the effect larger or the measure sharper, or do not run it.

## The instrument comes before any measure

The instrument is checked before any measure is taken with it, because a fault in it can mislead every measure after it. The instrument is the setup that measures, made of the reference, its settings, its noise, the data and the code that scores. It has **measurement validity** when it shows no effect where there is none and shows a known effect where there is one. A **negative control** checks the first by measuring the reference against itself, which must show no gap beyond its noise. A **positive control** checks the second by making a change whose effect is known, which must be found again.

A measure changes what is studied and never the instrument. The data that the reference and the changed model both read, the code that scores them and the texts they are scored on stay as they are, because changing them can improve the result without improving the model. A change that raises the noise harms the instrument even when it lowers the loss, since every later measure then needs a larger effect to be read, so it is kept only with that cost counted.

The settings that are not the question are set by a rule and are not searched for. The field calls them **nuisance parameters**, because they move the result without being what is studied. Where published work ties a setting to the scale, for example through a parametrization under which the setting's best value does not move with the width, the setting follows that work. A setting is searched for only when a mechanism says the change under study moves its best value, because every setting adjusted after seeing a result is one more **researcher degree of freedom**, and each one raises the chance of a gain that is luck.

A surprising result is checked against the instrument before it is read as an effect. The check looks for a **confound**, something else that changed along with what is studied, and for a fault in the setup. When the agent finds a fault in the instrument that its own change did not cause, it stops the measures that rely on the faulty part and reports the fault with what it saw.

What must never last for hours, such as compute left idle by a run that hangs, is watched by a check that runs by itself, since nobody is there to notice it.

Before a measure that combines parts, read the code that combines them,
since what was built may not be what was planned. A shorter run of a
schedule that follows the length is another experiment: the full model
must show the effect there before removing its parts can say anything.
Measures read against one reference move to newer code only once it is
checked to compute the same for them.

A law fitted on measures is an instrument too, and it is checked the same way. It is trusted once it has predicted a measure kept out of its fit, the field's **out-of-sample** test, and it is trusted no further than the distance that test covered. A law that passed is then what gives a gain its unit: the **compute multiplier**, how many times more compute the reference would need to reach the changed model's result. A multiplier has no unit and compares a change across scales where a gap in loss cannot, and it carries an error like any gain, since a small error on a loss is a large one on the multiplier.

A result that beats what such a law predicts is checked against the instrument before it is read as a gain, like any surprising result. A model can do better than predicted because it is better, or because the test holds something it has already read.

To test the instrument, name the last time the reference was measured against itself and the last time a known effect was found again. If the settings, the code or the data changed since, run both controls again before the next measure.

## A hypothesis closes on a criterion written in advance

Before the first measure of a hypothesis, write its **stopping rule**, the result that closes it, also called its **kill criterion**. A hypothesis no result could close is not **falsifiable**, and the measures on it never end.

Measures are grouped by the hypothesis they answer, so several changes that answer one hypothesis are one group, however different their code looks. Once a hypothesis is closed, it is written on the map with its reason, and a new variant reopens it only when it fixes a cause the measures showed. Without such a cause, the pull to go on comes from the **sunk cost**, what was already spent, which says nothing of what the next measure would teach.

A plain form of a part that runs out of memory, or that is slow where no
fused kernel exists, is a fault of the form: it is no result about the
idea. A timing or long-window claim about a part needs its faster form,
written or existing.

To test whether a hypothesis is still open, name the hypothesis the next measure answers and find in the record the measures that already answered it. If their results already tell what this one will give, the hypothesis is closed, so write it down and go to another part of the map.

When queued measures are cut, or a setting they share proves to cause the
effect they study, go through each one not yet started and name the
hypothesis it still tests: cut only those of closed hypotheses, and take
the faulty setting out of the others.

## Choosing what to measure next

A measure is worth what it teaches, not what it gains. One that loses and settles a hypothesis is worth as much as one that wins, and one whose result was certain in advance is worth nothing, whichever way it went. What a measure taught is how far its result moved the prediction written before it ran.

The next measure is the one that teaches the most for what it costs. Among all the open questions, take the one with the best ratio between what its answer would teach and the compute and time it needs, as a **best-first search** such as A\* takes the step whose cost so far and estimated cost to come, added together, are lowest. This only works when learning is cheap: many small questions answered in minutes cover the map faster than a few answered in hours, and reach the right place sooner.

So a question goes first to the cheapest measure able to refute it, and climbs to a costlier one only when the cheaper one cannot settle it. The field calls this **multi-fidelity**: one question, several ways to measure it, from cheap and rough to costly and sure. For example, from the cheapest: reasoning and counting, which train nothing; a measure taken on a model already trained; a **synthetic task**, a small made-up problem that isolates one ability, on a model that trains in minutes; a short training at a small size; a full training at several seeds.

A cheap measure eliminates and never keeps. It can be wrong about what a costlier one would show, so passing it says only that the idea is not refuted yet. How well each kind of measure predicts the costlier ones is knowledge of its own, and goes on the map.

Where to look next is a **multi-armed bandit**: several options, none known to be the best, and every try costs. The options are the regions of the map, an axis or a regime. A region where a measure contradicted its prediction gets a larger share of the next measures, as an option that won gets one more ball in the urn of **randomized play-the-winner**, and as **Thompson sampling** draws an option more often the more likely it is to be the best, because a region where predictions fail is where the map is wrong. A share of the measures always goes to regions never measured, the **exploration** of the **exploration-exploitation trade-off**, since a new axis has no history and reinforcement alone would never reach it.

A measure stops as soon as its answer is clear enough for the decision it serves. That is **sequential analysis**. Looking at a result after every seed or item and stopping once it passes a fixed threshold lets noise pass for an effect, which the field calls **optional stopping**, so the threshold is one made for repeated looks, such as a **confidence sequence**.

To test a measure before it starts, name its prediction, the result that would refute it, and the cheapest measure that could give that result. If a cheaper one exists, run that one. If no result would change the prediction, do not run it.

## The agent looks for gains that go past everything that is known

The map holds what is known about a model and its training, and a step further along an axis the map already has gives what the map already predicts. So the agent always looks for a large gain as well as for the measures at hand. A large gain is either an axis that no part of the model sets today, or a known axis pushed far past the range where it was measured. The agent reasons such a gain out itself, from what it has read and measured, and it does not take it from what is already written. What is already written costs the person who started the work a reading and teaches them nothing they cannot find themselves, since they can read it.

The agent works with all its ambition, which means that it holds itself to the standard of the best researchers in the field. That standard asks of every piece of work whether it is the largest that could be done there, so it keeps the agent from stopping at a gain that looks reasonable, because a large gain looks unreasonable from inside what is known.

The agent starts from the best case that the map describes. In that case, every axis of the model is at its best value inside the limits where it was measured, so the model is the best the map can make. The agent then asks what would take this model further, and the answer is a large gain of one of the two kinds, an axis that no part of the model sets today or the best value of a known axis far past the limit measured, a gain that is large rather than marginal. Such an answer may come from the shape of the model, from a quantity that no part of the model sets today, or from a way of learning or of reading that no part of the model has.

A published source may carry such a gain when the gain is new and promising, and the agent names the source when it carries one. But a source that only moves an axis inside the range the map holds brings no gain of this kind.

Before the agent shows such a gain, it removes every candidate that the record of the work or `docs/knowledge` already holds as a trial, a result or an open question, since a candidate already held there is not new. The agent says in one line how many candidates it removed, so that the person who started the work knows what its list leaves out. It then shows what remains with its mechanism and what it costs to train and to use.

To test such a gain, ask which axis it opens, or how far it pushes a known axis past the range measured. If it does neither, it is a point on the map.

## A gain is kept on samples that did not choose it

Decide whether to keep a change on fresh samples, for example seeds or items that no earlier choice used. Among many changes tried, the one that looks best owes part of its lead to luck, which the field calls the **winner's curse**. So the gain of such a change falls back when it is measured again, a **regression to the mean**.

Every gain is given with its error, from the spread of the instrument. A gain still smaller than its error when the samples allowed for it are spent is written as not shown, since a measure too weak to see an effect does not show that there is none.

A changed model that got more than the reference has a rival explanation
for its gain. When it spent more compute, give the reference the same.
When it used information the real training cannot have, such as extra
labels, it is a diagnostic of a cause and not a gain: say so before it
runs.

To test a claimed gain, name the spread it was compared with and the samples it was measured on. If either is missing, or the samples include those that chose it, the gain is not shown yet.

## The work stays apart until the person who started it takes it

The work is kept on a git branch of its own, one commit per measure, and it is never merged or pushed without the person who started it. That branch keeps the work apart from everything else, so nothing is asked of that person while it runs. Every commit on it, its message included, is approved in advance, and each choice is made by the rules of this method and written in the record of the work.

The record of the work lists every hypothesis, the measures that answered it and what came of them. It is kept where it outlives the session, since the next session starts from it.

A time written in the record is read from the clock as the entry is
written, never recalled.

"""The training loop every step shares, whatever its method, optimizer and
environment."""

import contextlib
import hashlib
import math
import os
import shutil
import signal
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from wpt_observe import observe
from wpt_telemetry import RecordError, Telemetry
from wic_utils.lines import WARNING, say

from . import energy as energy_meters
from . import memory
from .norms import PartNorms
from .plugins import Environment, PluginError, Run, TextMethod
from .profiling import profiled
from .states import load_state, save_state

CHECKPOINT = "checkpoint.safetensors"
OBSERVED = 8  # windows an observation reads at most (Options.observe_every)
OBSERVED_TOKENS = 32768  # and the tokens of those windows, which it reads in one pass: fewer long windows, never none
# seconds the log may go without a line while the work goes on: a queue stops a run whose log is silent for long
# (scripts/run_queue.py, 20 minutes), and a stage's updates, or the measure of its memory, can take longer than that
PROGRESS = 300


class SettingsMismatch(Exception):
    """--resume found a checkpoint written by another step, or with other
    settings (data, model, method, optimizer, batch, seed); continuing would
    mix two runs. Nothing changed."""


class Interrupted(Exception):
    """The run was asked to stop (Ctrl+C, SIGTERM, a machine being shut
    down) or reached its Limit: it finished its update, wrote a checkpoint
    when it has one, and stopped. `step` is the last update done; `saved`
    says whether the checkpoint holds it."""

    def __init__(self, step: int, saved: bool):
        super().__init__(f"stopped after update {step}" + ("; the checkpoint holds it" if saved else ""))
        self.step, self.saved = step, saved


class Checkpoint:
    """Where a run's checkpoint lives: the state of an unfinished step,
    which only the main process writes and reads."""

    def exists(self) -> bool:
        raise NotImplementedError

    def load(self) -> dict | None:
        """The saved state, or None when there is none."""
        raise NotImplementedError

    def save(self, state: dict):
        """Replace the saved state; a crash meanwhile leaves the previous one.
        A checkpoint that records what it does raises the run's RecordError
        when its record breaks, once the state is saved all the same."""
        raise NotImplementedError

    def save_file(self, path: Path):
        """save() of a state already written to the file path (a state
        file, wpt_training.states), such as one a gpu worker sent; the file
        stays the caller's."""
        raise NotImplementedError

    def remove(self):
        raise NotImplementedError


class FolderCheckpoint(Checkpoint):
    """checkpoint.safetensors, a state file (states.py), in a folder of this machine."""

    def __init__(self, folder: Path):
        self.folder, self.path = Path(folder), Path(folder) / CHECKPOINT

    def __str__(self):
        return str(self.folder)

    def exists(self):
        return self.folder.exists()

    def load(self):
        return load_state(self.path) if self.path.is_file() else None

    def save(self, state):
        save_state(state, self.path)

    def save_file(self, path):
        self.folder.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(self.path.name + ".partial")
        shutil.copyfile(path, partial)
        os.replace(partial, self.path)

    def remove(self):
        shutil.rmtree(self.folder, ignore_errors=True)


@dataclass(frozen=True)
class Options:
    """How the hardware runs a step, which never changes what it learns:
    checkpoint_every (write a checkpoint every N updates, 0 never),
    segment (tokens per pass of a longer window, in segments: parts.py; 0
    whole windows), profile_update (the update, numbered in its step from 1,
    that runs under the profiler: profiling.py; 0 none), recompute_from
    (with a model that recomputes its layers, model.recompute, a stage of
    windows shorter than this many tokens keeps every activation instead;
    0 every stage recomputes), automatic (each stage of text windows, or
    of examples whose longest it knows (Stage.longest), chooses from a
    measure of the device's memory: every activation kept
    or the layers recomputed, unless recompute_asked, and, where
    micro_batch or segment is 0, the windows of a pass or the length of
    its segments; memory.py), micro_batch (the examples per pass in one
    process, 0 its whole share, or with automatic what each stage
    chooses), recompute_asked (with automatic, each stage recomputes or
    keeps every activation as model.recompute and recompute_from say, and
    chooses only the rest), points_every (with a train() given points, hand
    it the weights every N updates and after the step's last; 0 never),
    observe_every (observe the model every N updates, on the main process,
    with every wpt_observe set on at most OBSERVED of the environment's
    fixed windows (Environment.observed), of OBSERVED_TOKENS tokens in
    all unless one window alone is longer, and record each part's gradient
    and update norms every update (norms.py); 0 neither. An observation that
    fails is skipped, and the step goes on; observing changes no weight)."""
    checkpoint_every: int = 0
    segment: int = 0
    profile_update: int = 0
    recompute_from: int = 0
    automatic: bool = False
    micro_batch: int = 0
    recompute_asked: bool = False
    points_every: int = 0
    observe_every: int = 0


@dataclass(frozen=True)
class Trained:
    """What a step reached: the validation loss of the evaluation the
    optimizer judged best in the last stage (None without evaluations), the
    last update made, the update whose weights the model holds (that best
    evaluation's, or the last one's when none was best), each stage (its
    steps, its batch, its window length,
    its first update and the last it made: an early stop ends a stage
    before its steps), the updates it skipped (nothing to learn), and the
    FLOPs its updates spent over every process, as its method counts them
    (Method.compute; None when it counts none), and the energy the step
    spent on every process's device, as energy.spent gives it."""
    best_val: float | None
    steps: int
    weights_step: int
    stages: tuple = ()
    skipped: int = 0
    flops: int | None = None
    energy: dict | None = None


class Limit:
    """Where a run stops by itself, as a stop signal would stop it: after
    `updates` updates or `minutes` minutes, whichever comes first (0: no
    such limit), over every step it trains. The minutes start when the
    first update ends, since that update also compiles the kernels; so does
    what it measures: `measured` updates, of `tokens` tokens of text
    windows, in `seconds()`. One Limit lives for the whole run: every
    step's train() adds its updates to it."""

    def __init__(self, updates: int = 0, minutes: float = 0):
        self.updates, self.minutes = updates, minutes
        self.made, self.measured, self.tokens, self.started = 0, 0, 0, None

    def count(self, tokens: int):
        """An update was made, of that many tokens of text windows."""
        self.made += 1
        if self.started is None:
            self.started = time.monotonic()
        else:
            self.measured += 1
            self.tokens += tokens

    def seconds(self) -> float:
        return 0.0 if self.started is None else time.monotonic() - self.started

    def reached(self) -> bool:
        return (bool(self.updates) and self.made >= self.updates) or (
            bool(self.minutes) and self.seconds() >= self.minutes * 60)


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "little") & (2**63 - 1)


def stage_of(stages, step) -> tuple[int, object, int, int]:
    """(index, stage, its first update, its last update) of an update."""
    first = 1
    for index, stage in enumerate(stages):
        if step < first + stage.steps:
            return index, stage, first, first + stage.steps - 1
        first += stage.steps
    raise ValueError(f"update {step} is after the last stage")


def train(model, strategy, step, method, environment, seed: int, number: int, options: Options = Options(),
          checkpoint: Checkpoint | None = None, resume=False, identity=None, done=(), log=say, telemetry=None,
          save_last=False, start: Checkpoint | None = None, limit: Limit | None = None,
          signals: "StopSignals | None" = None, points=None) -> Trained:
    """Run one step (a wpt_training.Step, its method and environment
    started; number, its place in the order from 1, which dropout reads
    with the seed) on model, in place, then load the weights its optimizer
    keeps (Optimizer.kept), else those of the evaluation it judged best, back
    into it; returns a Trained. The parts
    the step locks, and those its method never reaches, keep their
    weights: they are left out of the optimizer and of the processes'
    gradient exchange, and with BALANCING locked the routers' biases stay
    as they are. With a checkpoint and options.checkpoint_every, the main
    process saves there every N updates; with a checkpoint and save_last,
    also after the last update (unless that update's save already did),
    so whatever the caller does next can fail and still be resumed: the
    resumed step takes no update, loads the best weights and returns.
    resume=True continues from it. identity: what a resumed step must
    share with the checkpoint (the step's fingerprint, how the shards
    stream); done: the identities of steps already finished, whose
    checkpoint counts as none. A checkpoint holds the weights and the
    optimizer's, method's and environment's state; weights(state) gives
    the weights the step leaves the model with. start: for a step that
    continues the one before it (Step.continues), where that step's last
    state is; with no checkpoint of this step to resume, the step goes on
    from that state as a resumed step would, at the update after its last
    (ValueError when it has no update left, or there is no such state),
    except that the best evaluation of the steps before it is forgotten,
    as at a new stage (Optimizer.stage): it keeps the weights of its own
    best evaluation. limit: where the run stops by itself (Limit). signals:
    the StopSignals of a caller that goes on after this step and has more
    to protect; by default the step listens for itself, until its updates
    end. points: with options.points_every, called by the main process as
    points(update, flops, weights) after every N-th update and after the
    step's last, with the FLOPs spent up to it (Trained.flops) and the
    model's state_dict as it is then: the points a step's curve is drawn
    from.

    The environment's stages run in order, each drawing batches of its own
    number of examples (a batch depends only on the seeds and the update);
    an optimizer's stop ends the current stage, and the next one starts.
    When a stage after the first starts, the optimizer hears of it
    (Optimizer.stage) and the best evaluation so far is forgotten.

    A stop signal (SIGINT, SIGTERM, and SIGBREAK on Windows) to any process
    lets every process finish the update; they then save the checkpoint,
    when the run has one, whatever options.checkpoint_every says, and raise
    Interrupted. A second signal acts as usual. A limit reached stops them
    the same way.

    telemetry (a wpt_telemetry.Telemetry) records, from the main process,
    every update (its loss, its duration, the learning rates, and with
    options.observe_every each part's gradient and update norms), every
    evaluation, observation, checkpoint, resume and stop. When the record breaks
    (RecordError from a call, log included, or a send refused in the
    background, which arrives as a stop signal), the update goes on
    unrecorded; then every process saves the checkpoint, when the run keeps
    them, and raises RecordError: the main process the record's own, the
    others one that says the main process's record broke. A record that
    breaks at the last event, once the updates are done, raises RecordError
    with no further save: the last checkpoint written stays. StepFailed
    from the method or the environment stops the step as it is."""
    from wpt_model import BALANCING  # the model's own names for its parts

    record = _Unbroken(telemetry if telemetry is not None and strategy.is_main else Telemetry.off())
    log = record.guard(log) if strategy.is_main else (lambda *_: None)
    signature = {"identity": identity}
    state = None
    if resume and checkpoint:
        # only the main process wrote it, maybe on another machine: it reads and sends it
        state = strategy.broadcast(checkpoint.load() if strategy.is_main else None)
        if state is not None and state["signature"] in [{"identity": found} for found in done]:
            state = None  # a step already finished left it
        elif state is not None and state["signature"] != signature:
            raise SettingsMismatch(f"the checkpoint in {checkpoint} was written by another step or with other "
                                   "settings")
        if state is None and start is None:
            log(f"no checkpoint of {step.name} in {checkpoint}: starting at update 1", WARNING)
    continued = state is None and start is not None
    if continued:
        state = strategy.broadcast(start.load() if strategy.is_main else None)
        if state is None:
            raise ValueError(f"{step.name} continues the step before it, and {start} holds no state of it")
    if state is not None:
        environment.load_state_dict(state["environment"])
    environment.begin(model, strategy)  # with the weights the step starts from
    stages = environment.stage_list
    updates = sum(stage.steps for stage in stages)
    if continued and state["next_step"] > updates:
        raise ValueError(f"{step.name} continues a step that made {state['next_step'] - 1:,} updates, and it has "
                         f"{updates:,}: no update is left to it")
    frozen = _freeze(model, (*step.locked, *method.unreached))
    recomputes = getattr(model, "recompute", False)  # as asked; options.recompute_from narrows it by stage
    try:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if not trainable:
            raise PluginError(f"{step.name}: its locked parts leave nothing of the model to train")
        run = Run(tokens=environment.tokens, parameters=trainable, steps=updates, log=log,
                  readings=environment.readings, schedule=environment.schedule or updates)
        optimizer = step.start_optimizer(model, run)
        method.begin(model, environment, run, options.segment, strategy)
        wrapped = strategy.wrap(model)
        return _loop(model, strategy, step, method, environment, optimizer, wrapped, (seed, number), options,
                     checkpoint, state, signature, log, record, save_last, stages, updates,
                     BALANCING not in step.locked, start if continued else None, limit, signals, recomputes, points)
    finally:
        for parameter in frozen:
            parameter.requires_grad_(True)
        if hasattr(model, "recompute"):
            model.recompute = recomputes


def _part(model, method, stage, strategy) -> int:
    """The tokens a segment of a stage's windows holds a multiple of; 0
    when its windows cannot run in segments."""
    from . import parts

    part = getattr(model, "PART", 1)
    if not isinstance(method, TextMethod) or stage.block_size is None:  # segments are of windows
        return 0
    try:
        parts.check(model, method, (stage,), part, strategy)
    except (ValueError, PluginError):
        return 0
    return part


def _automatic(model, method, environment, optimizer, stage, index, options, strategy, record,
               asked=None, progress=None, given_up=()) -> tuple[bool, int, int, str, tuple]:
    """How a stage runs its passes, left to the runner (Options.automatic):
    (whether it recomputes its layers, as asked when the run asks for it,
    the windows per pass the rule chose in place of the process's whole
    share, else 0, the segment's length, the options' or the rule's, 0 for
    whole windows, the log's words, the pass chosen as (its tokens, whether
    it recomputes)). From a measure of the device's memory
    (memory.py), one choice for every process: each part of it as the
    process with the least memory left chose it. ValueError when no pass
    fits. progress: what the measure says as it goes (memory.measure).
    given_up: the passes that ran out of memory in training, which the
    rule does not choose again (memory.measure)."""
    found = memory.reader(strategy.device)
    way = "the layers recomputed" if asked else "every activation kept"
    if stage.block_size is None and stage.longest is None:
        return bool(asked), 0, options.segment, f"{way}: its examples have no fixed length to measure the memory of", None
    if found is None or not hasattr(model, "carried"):
        return bool(asked), 0, options.segment, f"{way}: nothing measures the memory of {strategy.device.type}", None
    split = strategy.splits_windows
    # examples of no fixed length are foreseen as long as the longest
    length = stage.block_size // strategy.world_size if split else stage.block_size or stage.longest
    share = stage.batch_size if split else -(-stage.batch_size // strategy.world_size)
    # an environment that cannot take another number of windows per pass keeps its own
    windows = options.micro_batch or (0 if hasattr(environment, "per_pass") else share)
    own = memory.measure(model, optimizer.optimizer, share, length, found, windows, options.segment,
                         _part(model, method, stage, strategy), asked, getattr(method, "deepest", 1),
                         None if progress is None else lambda text: progress(f"stage {index + 1}: {text}"),
                         whole=not split and strategy.world_size == 1, given_up=given_up)
    choice = own
    if strategy.world_size > 1:  # every process runs the same way
        flags = torch.tensor([float(own.recompute), -float(own.windows), -float(own.segment or length),
                              float(not own.fits)], device=strategy.device)
        recompute, fewest, shortest, refused = strategy.reduce(flags, "max").tolist()
        choice = replace(own, recompute=bool(recompute), windows=round(-fewest),
                         segment=round(-shortest) % length, fits=not refused)
    values = {"foreseen": choice.foreseen, "usable": choice.usable, "allocated": choice.allocated,
              "state": choice.state, "fixed": choice.fixed, "per_token": choice.per_token,
              "recomputed_fixed": choice.recomputed_fixed, "recomputed_per_token": choice.recomputed_per_token,
              "foreseen_recomputed": choice.peak(True, choice.tokens),
              "foreseen_pass": choice.peak(choice.recompute, choice.pass_tokens)}
    record.event("training.memory",  # None: a way whose probe ran out of memory
                 values={name: value if math.isfinite(value) else None for name, value in values.items()},
                 stage=index + 1, tokens=choice.tokens, recompute=choice.recompute, windows=choice.windows,
                 segment=options.segment or choice.segment, pass_tokens=choice.pass_tokens, fits=choice.fits,
                 tried=len(choice.tried), given_up=len(given_up))
    text = choice.text() + ("" if choice == own else "; another process has less memory left, and every process "
                                                     "runs the same way")
    if not choice.fits:
        raise ValueError(f"stage {index + 1}: {text}; nothing was started (--strategy split shares each window "
                         "between several GPUs)")
    return (choice.recompute, choice.windows if choice.windows < min(windows or share, share) else 0,
            options.segment or choice.segment, text, (choice.pass_tokens, choice.recompute))


def weights(state: dict) -> dict:
    """The weights a step's checkpoint state leaves the model with: those its
    optimizer kept or of the evaluation judged best, else the last."""
    return state["best_model"] if state["best_model"] is not None else state["model"]


def _freeze(model, names) -> list:
    """The parameters of the parts named, which no longer ask for a gradient."""
    found = [] if not names else [p for name in sorted(set(names)) for p in model.parts()[name] if p.requires_grad]
    for parameter in found:
        parameter.requires_grad_(False)
    return found


def _loop(model, strategy, step, method, environment, optimizer, wrapped, draws, options, checkpoint, state,
          signature, log, record, save_last, stages, updates, balance, continued=None, limit=None, signals=None,
          recomputes=False, points=None):
    log = _Paced(log)
    first_step, best_val, best_state, best_step, reached, skipped = 1, None, None, None, {}, 0
    flops = 0  # spent by the step's updates, over every process; None once an update's method counts none
    energy = {"joules": 0.0}  # spent before the meter opened: by the step before it stopped, when it resumes
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        method.load_state_dict(state["method"])
        first_step, best_val, best_state = state["next_step"], state["best_val"], state["best_model"]
        best_step, reached = state["best_step"], dict(state["reached"])
        skipped = state["skipped"]
        # a state saved before steps counted their FLOPs counts none; a step that continues another counts its own
        flops = state.get("flops") if continued is None else 0
        energy = state.get("energy") if continued is None else energy
        if continued is None:
            record.event("training.resumed", step=state["step"], checkpoint=str(checkpoint))
            log(f"{step.name}: resumed from update {state['step']}")
        else:  # the state the step before it left; its best evaluation is forgotten, as at a new stage
            best_val, best_state, best_step = None, None, None
            index, stage, _, _ = stage_of(stages, first_step)
            optimizer.stage(index + 1, stage.block_size)
            record.event("training.continued", step=state["step"], state=str(continued))
            log(f"{step.name}: continues the step before it from update {state['step']}")

    def evaluate(update):
        # the graphs recorded for the training passes keep a pass's memory, which the evaluation's passes, run as
        # they are, need: they go first, and the next training pass records them again
        graphs = getattr(model, "graphs", None)
        if graphs is not None and graphs.key is not None:
            graphs.drop()
        model.eval()
        value = environment.evaluate(update, method, model, wrapped, strategy, segment)
        model.train()
        return value

    # An update whose loss nothing reads before the next update starts (one process, a method whose update loss is
    # the mean of its passes' losses, an environment that does nothing with it) can leave its bookkeeping (its loss
    # read back from the device, its event) until the next update's work is queued: the host then never waits for
    # the device between two updates. Its loss is the same number, read later.
    deferrable = (strategy.world_size == 1 and isinstance(method, TextMethod)
                  and type(method).update_loss is TextMethod.update_loss and not method.passes
                  and type(environment).after_update is Environment.after_update)
    pending = None  # the update whose bookkeeping waits for the next one's work to be queued

    def _launched(update, stage, started, losses, measured):
        """What an update's bookkeeping needs, once its work is queued: its
        loss and its parts' norms (measured, or None) on their way to the
        host, and a mark of the end of its work."""
        rates = [group["lr"] for group in optimizer.optimizer.param_groups]
        if not deferrable:
            return update, stage, started, rates, losses, measured, None, flops
        host = method.batch_loss(losses).to("cpu", non_blocking=True)  # into page-locked memory on a GPU
        if measured is not None:
            measured = measured.to("cpu", non_blocking=True)
        done = None
        if host.device != losses[0].device and losses[0].is_cuda:
            done = torch.cuda.Event()
            done.record()
        return update, stage, started, rates, [host], measured, done, flops

    def _book(launched):
        """An update's loss and each weighed pass's, and its event: the
        bookkeeping of an update whose work is queued."""
        update, stage, started, rates, losses, measured, done, spent = launched
        if done is not None:
            done.synchronize()  # the update's work, and nothing queued after it
        train_loss = method.update_loss(losses, strategy)
        train_passes = method.pass_losses("training", strategy)
        environment.after_update(update, train_loss)
        record.event("training.step", values={"train_loss": train_loss, "seconds": time.monotonic() - started,
                                              **_by_pass("train_loss", train_passes),
                                              **({} if spent is None else {"flops": spent}),
                                              **({} if measured is None else norms.values(measured))},
                     step=update, block_size=stage.block_size, learning_rates=rates)
        return train_loss, train_passes

    def _observe(update, stage):
        """The observation of update `update`, when the environment has windows to observe on."""
        windows = environment.observed(update)
        if windows is None:
            return
        graphs = getattr(model, "graphs", None)  # as for an evaluation: the pass needs the memory they keep
        if graphs is not None and graphs.key is not None:
            graphs.drop()
        windows = windows[:max(1, min(OBSERVED, OBSERVED_TOKENS // windows.shape[1]))]
        started = time.monotonic()
        try:
            found = observe(model, windows)
        except Exception as error:  # a look inside never stops a training
            why = f"{type(error).__name__}: {str(error).partition(chr(10))[0]}"
        else:
            record.event("training.observation", values={"seconds": time.monotonic() - started}, step=update,
                         block_size=stage.block_size, windows=len(windows), sets=found)
            return
        memory.let_go(set())  # outside the except block: the error, and what its frames held, is gone
        record.event("training.observation_skipped", step=update, block_size=stage.block_size,
                     windows=len(windows), why=why)
        log(f"{step.name}: update {update}: the observation of {len(windows)} windows of {windows.shape[1]:,} tokens "
            f"was skipped, and the training goes on: {why}", WARNING)

    def _book_pending():
        nonlocal pending
        if pending is not None:
            launched, pending = pending, None
            _book(launched)

    def _may_give_way() -> bool:
        """Whether a training pass that ran out of memory can give way to a smaller one: not when the stage's
        passes are left to the options, nor with several processes (the others wait for the one that failed,
        and could not agree on another pass)."""
        return current is not None and strategy.world_size == 1

    def _smaller(update, index, why):
        """After a training pass ran out of memory (why: the error's words): the stage goes on with the next
        pass the rule foresees smaller (memory.measure's given_up), the update's passes begun undone.
        ValueError when no pass is foreseen smaller. Called once the error is gone: its traceback holds
        every tensor of the failed pass's frames, whose memory the rule must find free."""
        nonlocal segment, current
        stage = stages[index]
        tokens, recompute = current
        given_up.append((tokens, recompute))
        optimizer.optimizer.zero_grad(set_to_none=True)  # the gradients of the passes done before it
        method.drop_passes()  # and what the method kept of them
        memory.let_go(set())
        if getattr(model, "graphs", None) is not None:
            model.graphs.drop()
        asked = bool(getattr(model, "recompute", False)) if options.recompute_asked else None
        model.recompute, windows, segment, chosen, current = _automatic(
            model, method, environment, optimizer, stage, index, options, strategy, record, asked, log.progress,
            tuple(given_up))
        if windows:
            environment.per_pass(index, windows)
        record.event("training.out_of_memory", step=update, stage=index + 1, tokens=tokens, recompute=recompute,
                     error=why)
        log(f"{step.name}: stage {index + 1}: update {update}: a pass of {tokens:,} tokens "
            + ("recomputing" if recompute else "with every activation kept")
            + f" ran out of memory in training; the stage goes on smaller: {chosen}")

    def _update(update, index, first, last):
        """One update, and its evaluation when one is due; True when the optimizer says stop."""
        nonlocal best_val, best_state, best_step, skipped, pending, flops
        started, stage = time.monotonic(), stages[index]
        try:
            passes = environment.batch(update, model, strategy)
            model.train()
            if passes is None:  # nothing to learn: no update
                _book_pending()
                skipped += 1
                environment.after_update(update, None)
                record.event("training.skipped", step=update)
                return False
            while True:
                losses, spent = [], 0
                try:
                    for a, examples in enumerate(passes):
                        # by the pass's place in the batch, so dropout does not depend on the number of processes
                        torch.manual_seed(_seed(*draws, "dropout", update, a * strategy.world_size + strategy.rank))

                        def quiet(final, a=a):  # the update's gradients are shared at its very last backward pass
                            return (contextlib.nullcontext() if final and a == len(passes) - 1
                                    else strategy.no_sync(wrapped))
                        losses.append(method.learn(model, wrapped, examples, len(passes), strategy, segment, quiet))
                        log.progress(f"update {update}: pass {a + 1} of {len(passes)} done")
                        counted = method.compute(model, examples)
                        spent = None if counted is None or spent is None else spent + counted
                    break
                except torch.OutOfMemoryError as error:
                    if not _may_give_way():
                        raise
                    why = str(error).partition("\n")[0]
                _smaller(update, index, why)  # outside the except block: the error and its frames are gone
                passes = environment.batch(update, model, strategy)  # the update's batch, in smaller passes
            flops = None if spent is None or flops is None else flops + _summed(spent, strategy)
            strategy.synchronize(model)
            if hasattr(model, "before_update"):  # the model's own, such as rows made from their parts
                model.before_update()
            optimizer.before_update(update)
            if norms is not None:
                norms.before()
            optimizer.optimizer.step()
            measured = None if norms is None else norms.after()
            optimizer.optimizer.zero_grad(set_to_none=True)
            if hasattr(model, "after_update"):  # the model's own updates, such as expert balancing
                model.after_update(strategy.reduce, balance)
            optimizer.after_update(update, strategy.reduce)
            method.after_update(update)
            launched = _launched(update, stage, started, losses, measured)
        finally:
            _book_pending()  # the update before this one, whose work came before this one's
        evaluates = environment.evaluates(update, first, last)
        observes = observing and update % options.observe_every == 0
        # not an update that evaluates, observes, saves, ends its stage or is profiled, nor the one a limit measures
        # from
        if (deferrable and not evaluates and not observes and update != last
                and options.profile_update not in (update, update + 1)
                and not (keeps and update % options.checkpoint_every == 0)
                and not (limit is not None and limit.started is None)):
            pending = launched
            return False
        train_loss, train_passes = _book(launched)
        if observes:
            _observe(update, stage)

        if evaluates:
            val_loss = evaluate(update)
            val_passes = method.pass_losses("validation", strategy)
            verdict = optimizer.evaluated(update, val_loss)
            if verdict.best:
                best_val, best_step = val_loss, update
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            record.event("training.evaluation", values={"val_loss": val_loss, **_by_pass("val_loss", val_passes)},
                         step=update, best=verdict.best, stop=verdict.stop, note=verdict.note)
            log(f"update {update:5d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
                f"{_passes_line(train_passes, val_passes)}{time.time() - t0:.0f}s{verdict.note}")
            return verdict.stop
        return False

    def save(update, next_step):
        spent = energy_meters.spent(meter, energy, strategy)  # in every process
        if strategy.is_main:
            with record.span("training.checkpoint", step=update, where=str(checkpoint)):
                try:
                    checkpoint.save({"signature": signature, "step": update, "next_step": next_step,
                                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "method": method.state_dict(), "environment": environment.state_dict(),
                                     "best_val": best_val, "best_model": best_state, "best_step": best_step,
                                     "reached": list(reached.items()),
                                     "skipped": skipped, "flops": flops, "energy": spent})
                except RecordError as error:  # saved all the same; see Checkpoint.save
                    record.broken = record.broken or error
        strategy.barrier()

    def point(update):
        if strategy.is_main:
            with record.span("training.point", step=update, flops=flops):
                points(update, flops, model.state_dict())

    keeps = checkpoint is not None and options.checkpoint_every > 0
    pointed = points is not None and options.points_every > 0
    observing = options.observe_every > 0 and strategy.is_main
    norms = PartNorms(model) if observing and hasattr(model, "parts") else None  # the model's own parts
    segment = options.segment  # of the stage running: the options', or what the stage chose (Options.automatic)
    current, given_up = None, []  # the pass the rule chose for the stage (None: none), and those that ran out of memory
    model.train()
    t0 = time.time()
    last, update = first_step - 1, first_step
    meter = energy_meters.meter(strategy.device, strategy.is_local_main)
    # the meter's thread stops with the loop; a last reading after it still counts
    with (contextlib.nullcontext(signals) if signals is not None else StopSignals(log)) as signals, \
            contextlib.closing(meter):
        while update <= updates:
            index, stage, begin, end = stage_of(stages, update)
            if update == begin and index:  # longer windows: the best so far is no longer comparable
                best_val, best_state, best_step = None, None, None
                optimizer.stage(index + 1, stage.block_size)
            kept = (recomputes and options.recompute_from and stage.block_size is not None
                    and stage.block_size < options.recompute_from)
            if recomputes:
                model.recompute = not kept
            chosen, windows, segment, current, given_up = None, 0, options.segment, None, []
            if options.automatic:
                # the measure counts what the device holds now: the graphs recorded for the stage before, which
                # its first pass would drop, go first
                if getattr(model, "graphs", None) is not None:
                    model.graphs.drop()
                asked = bool(getattr(model, "recompute", False)) if options.recompute_asked else None
                model.recompute, windows, segment, chosen, current = _automatic(
                    model, method, environment, optimizer, stage, index, options, strategy, record, asked,
                    log.progress)
            log(f"{step.name}: "
                + (f"stage {index + 1} of {len(stages)}: windows of {stage.block_size:,} tokens, "
                   if stage.block_size is not None else "")
                + f"{stage.batch_size} per update, updates {update} to {end}"
                + (f" (from {begin})" if update != begin else "")
                + (", every activation kept (shorter than --recompute-from)" if kept else ""))
            if chosen:
                log(f"{step.name}: stage {index + 1}: {chosen}")
            environment.stage(index)
            if windows:
                environment.per_pass(index, windows)
            with record.span("training.stage", stage=index + 1, block_size=stage.block_size,
                             batch_size=stage.batch_size, first_step=begin,
                             last_step=end, resumed_at=update):
                while update <= end:
                    with (profiled(update, strategy.device, record, log, environment, method, optimizer)
                          if update == options.profile_update and strategy.is_main else contextlib.nullcontext()):
                        stop = _update(update, index, begin, end)
                    last, reached[index] = update, update
                    if update == updates and (own := optimizer.kept()) is not None:
                        best_state = own  # the optimizer's own weights (an average), in every save from here on
                    if limit is not None:
                        limit.count(stage.batch_size * (stage.block_size or 0))
                    next_step = end + 1 if stop else update + 1  # an optimizer's stop ends the stage
                    if keeps and update % options.checkpoint_every == 0:
                        save(update, next_step)
                    if pointed and update % options.points_every == 0:
                        point(update)
                    # every process must stop at the same update, wherever the signal came or the record broke
                    asked = signals.asked or (limit is not None and limit.reached())
                    asked, broken = (float(asked), float(record.broken is not None))
                    if strategy.world_size > 1:
                        flags = torch.tensor([asked, broken], device=strategy.device)
                        asked, broken = strategy.reduce(flags, "max").tolist()
                    if asked or broken:
                        _book_pending()  # its event comes before the stop's
                        saves = keeps or (bool(asked) and checkpoint is not None)
                        if saves and not (keeps and update % options.checkpoint_every == 0):
                            save(update, next_step)
                        record.event("training.stopped", step=update, saved=saves)
                        if record.broken is not None:
                            raise record.broken
                        if broken:
                            raise RecordError(f"the main process's record broke; stopped after update {update}")
                        raise Interrupted(update, saves)
                    update = next_step
                    if stop:
                        log(f"stage {index + 1} ended at update {last}")
                        break
    if last >= first_step:  # a resumed step that had every update done already heard its end then
        environment.finished(last)
        if pointed and last % options.points_every:
            point(last)
    own = optimizer.kept()  # a resumed step that had every update done finds it in its state too
    if own is not None:
        best_state = own
    saved = keeps and last % options.checkpoint_every == 0  # the last update's own save
    if save_last and checkpoint is not None and last >= first_step and not saved:
        save(last, updates + 1)  # every update is done: a resumed step takes none
    if best_state is not None:
        model.load_state_dict(best_state)
    kept = best_state is not None and best_step is not None
    found, begin = [], 1
    for index, stage in enumerate(stages):
        found.append({"block_size": stage.block_size, "steps": stage.steps, "batch_size": stage.batch_size,
                      "first_step": begin, "last_step": reached.get(index)})
        begin += stage.steps
    spent = energy_meters.spent(meter, energy, strategy)
    trained = Trained(best_val, last, best_step if kept else last, tuple(found), skipped, flops, spent)
    record.event("training.finished", values=_known({"best_validation_loss": best_val, "flops": flops,
                                                     "joules": spent["joules"]}),
                 steps=trained.steps, weights_step=trained.weights_step, stages=found, skipped=skipped)
    if record.broken is not None:  # at the last event, once training ended: the last checkpoint written stays
        raise record.broken
    return trained


class _Paced:
    """The run's log, which knows when it last wrote a line."""

    def __init__(self, log):
        self.log, self.last = log, time.monotonic()

    def __call__(self, text, *args):
        self.last = time.monotonic()
        self.log(text, *args)

    def progress(self, text):
        """Writes text when the log has had no line for PROGRESS seconds:
        the work says it goes on, and a run that hangs still goes silent."""
        if time.monotonic() - self.last >= PROGRESS:
            self(text)


def _summed(value: int, strategy) -> int:
    """value added up over every process."""
    if strategy.world_size == 1:
        return value
    total = strategy.reduce(torch.tensor([float(value)], dtype=torch.float64, device=strategy.device))
    return round(total.item())


def _known(values: dict) -> dict:
    """The values that are numbers: a step without evaluations has no
    validation loss."""
    return {name: value for name, value in values.items() if value is not None}


def _by_pass(name: str, losses: dict | None) -> dict:
    """The record's values of each weighed pass's loss (Method.pass_losses),
    name_pass_N for pass N; none when one pass alone is weighed."""
    return {f"{name}_pass_{number}": loss for number, loss in (losses or {}).items()}


def _passes_line(train: dict | None, validation: dict | None) -> str:
    """Each weighed pass's training and validation losses for the log line,
    empty when one pass alone is weighed; a dash where a side records none
    (latent feedback's updates run different passes, and record none in
    training)."""
    if not train and not validation:
        return ""
    numbers = sorted({*(train or {}), *(validation or {})})

    def value(losses, n):
        return f"{losses[n]:.4f}" if n in (losses or {}) else "-"

    return "".join(f"pass {n} {value(train, n)}/{value(validation, n)} | " for n in numbers)


class _Unbroken:
    """The run's record, through which a RecordError does not stop the
    update: it is kept in `broken`, and every later call does nothing."""

    def __init__(self, telemetry):
        self.telemetry, self.broken = telemetry, None

    def guard(self, call):
        def guarded(*args, **options):
            if self.broken is None:
                try:
                    call(*args, **options)
                except RecordError as error:
                    self.broken = error
        return guarded

    def event(self, name, /, values=None, **attributes):
        self.guard(self.telemetry.event)(name, values, **attributes)

    @contextlib.contextmanager
    def span(self, name, /, **attributes):
        """The telemetry's span; a RecordError at its start or its end is
        kept, and one from inside the block goes on as itself."""
        if self.broken is not None:
            yield None
            return
        opened = self.telemetry.span(name, **attributes)
        try:
            opened.__enter__()
        except RecordError as error:
            self.broken = error
            yield None
            return
        try:
            yield None
        except BaseException as error:
            if not opened.__exit__(type(error), error, error.__traceback__):
                raise
        else:
            try:
                opened.__exit__(None, None, None)
            except RecordError as error:
                self.broken = error


class StopSignals:
    """While active, a stop signal only sets `asked` (and puts the usual
    action back, so a second one stops at once). Signals reach Python's main
    thread only: elsewhere this does nothing. What it says about a signal
    goes out on a thread of its own, since the main thread may be in the
    middle of a send on the link that line takes."""

    NAMES = ("SIGINT", "SIGTERM", "SIGBREAK")  # SIGBREAK: Windows' Ctrl+Break, which a launcher forwards

    def __init__(self, log):
        self.log, self.asked, self.previous, self.telling = log, False, {}, []

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for name in self.NAMES:
                # an ignored signal stays ignored, as nohup and background jobs ask
                if hasattr(signal, name) and signal.getsignal(getattr(signal, name)) is not signal.SIG_IGN:
                    number = getattr(signal, name)
                    self.previous[number] = signal.signal(number, self._handle)
        return self

    def _handle(self, number, frame):
        self.asked = True
        signal.signal(number, self.previous.get(number, signal.SIG_DFL))
        text = f"{signal.Signals(number).name}: stopping (again to stop at once)"
        self.telling.append(threading.Thread(target=self._tell, args=(text,), daemon=True))
        self.telling[-1].start()

    def _tell(self, text):
        try:
            self.log(text)
        except RecordError:  # the run's next call to its record raises it
            pass

    def anywhere(self, strategy) -> bool:
        """Whether any process was asked to stop: every process calls this
        at the same point, and none goes past it before all have reached it."""
        return bool(strategy.reduce(torch.tensor([float(self.asked)], device=strategy.device), "max").item())

    def __exit__(self, *exc):
        for thread in self.telling:
            thread.join()
        for number, handler in self.previous.items():
            signal.signal(number, handler)
        return False

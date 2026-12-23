"""How a stage of text windows runs its passes, when the run leaves it to
the runner: every activation kept
or the layers recomputed, how many windows in one pass, and whole windows
or segments. A stage of examples of no fixed length whose longest it
knows (Stage.longest) chooses the same way, each example foreseen as a
window of that length, and never in segments.

The choice is made from a measure, then tried. Two probe passes, forward
and backward without recomputation, of PROBE_TOKENS tokens and of half as
many, in windows of
the stage's length when it is shorter (more windows, never fewer tokens:
below about a thousand tokens, a peak set by what does not grow with the
tokens hides how much grows), each after an unmeasured pass of its shape
(a kernel's first pass at a shape may tune it, Triton's autotuner, whose
trials take memory no later pass takes), give the memory a pass takes per
token and the part that does not grow with the tokens (the head's
gradient, the loss's buffers); two more, with recomputation, give the
same two numbers for a pass that recomputes its layers. A pass is extrapolated
from them, its activations given MARGIN more (the memory of a pass follows
its tokens, whether they come as more windows or longer ones, and for the
orders' shapes the extrapolation without recomputation alone stood 4 % to
27 % above the peak of a pass of 32,768 tokens), the optimizer's state
added while it does not exist yet (two FP32 numbers per trained weight, as
AdamW keeps), and the whole compared with the memory the device has left,
free or held by PyTorch, less HEADROOM of the device's whole memory (the
CUDA context, fragments of the allocator). A probe that runs out of
memory leaves its way out, and lets go of what it held (let_go). The pass chosen is then tried once, forward and
backward, run as training will run it when the stage takes whole windows
in one process (measure's `whole`): through the compiled pass and, where
the model records them, the CUDA graphs of wpt_model's graphs.py, which
hold a pass's memory between windows and take more than an uncompiled
pass does, so that what the try measures is what training's pass holds
(the graphs are let go again once measured). When it runs out of memory, or its peak with the optimizer's
state to come passes what is usable (measured again once, since its first
pass may tune a kernel), the rule chooses again among the passes foreseen
smaller. The runner asks the same of a pass that ran out of memory in
training after it was chosen (measure's `given_up`): the passes foreseen
at no less than the one that failed are not tried again, and the pass that
failed is in the choice's `tried` as one that ran out of memory. An out-of-memory error comes only because the allocator's cap
(wpt_utils.device.keep_to_gpu_memory) stops it at the GPU's own memory:
without it, the NVIDIA driver on Windows spills into the machine's memory
and raises nothing.

The first of these that is foreseen to fit is chosen: the whole pass with
every activation kept; fewer windows per pass with every activation kept,
the largest number that divides the process's share of the batch, while
the pass still holds at least FULL_PASS tokens; the whole pass with the
layers recomputed; fewer windows per pass, the largest number that divides
the share, with the layers recomputed; one window per pass in segments
(parts.py), the longest that fits, with the layers recomputed. Recomputing
runs the layers twice and, compiled, without the recorded CUDA graphs
(wpt_model's graphs.py), while a pass of FULL_PASS tokens already keeps
the GPU busy: fewer windows kept whole cost less time than more windows
recomputed. The number
of windows per pass and the segment's length are chosen only where the
options name none, and the way only where the run asks for none (with
--recompute, the ways that recompute; with --no-recompute, those that keep
every activation, with fewer windows per pass down to one). When nothing
fits, the choice says so (Choice.fits) and the stage does not start. A
segment is foreseen as a pass of its tokens: what the segments hand on,
which grows with the window, is not counted.

A probe leaves the run as it was: it reads no weight's gradient into
.grad, changes no weight and no optimizer state, collects no statistic
(expert balancing; the histograms a whole pass fills are put back), runs
uncompiled (a segment's place, never the recorded graphs) except the try
of whole windows, which lets its graphs go, and puts back every random
stream it may draw from.

choose is the rule on numbers; measure gives it a device's. Off a CUDA
device, nothing measures memory, and a stage runs as the run asks, every
activation kept when it asks nothing.
"""

import gc
import math
from dataclasses import dataclass, replace

import torch
import torch.utils.checkpoint

PROBE_TOKENS = 2048  # the tokens of the longer probe; the other holds half as many
MARGIN = 0.05  # more memory per token than the probes measured
HEADROOM = 0.1  # of the device's whole memory, never planned for
FULL_PASS = 16384  # the fewest tokens of a pass with fewer windows that keeps every activation
GIB = 2 ** 30


@dataclass(frozen=True)
class Choice:
    """A stage's choice and the numbers it was made from, in bytes: whether
    it recomputes its layers, the windows of one pass in one process, the
    length of the segments the rule chose (0: none, the windows run as the
    options say), whether that pass is foreseen to fit; the memory PyTorch
    holds for tensors now, the optimizer's state to come, the probes' part
    that does not grow with the tokens and their bytes per token, without
    recomputation then with it, the tokens of the pass the options ask for
    (the process's share of the batch, or the option's windows, each whole
    or a segment of the option's length), the tokens each of its windows
    brings, the memory a pass may reach, and the passes tried before
    this one that did not fit, each (its tokens, whether it recomputed,
    its peak above what was held, None when it ran out of memory)."""
    recompute: bool
    windows: int
    segment: int
    fits: bool
    allocated: int
    state: int
    fixed: float
    per_token: float
    recomputed_fixed: float
    recomputed_per_token: float
    tokens: int
    length: int
    usable: float
    tried: tuple = ()

    def peak(self, recompute: bool, tokens: int) -> float:
        """The peak foreseen for a pass of `tokens` tokens."""
        fixed, per_token = ((self.recomputed_fixed, self.recomputed_per_token) if recompute
                            else (self.fixed, self.per_token))
        return self.allocated + self.state + fixed + per_token * tokens * (1 + MARGIN)

    @property
    def foreseen(self) -> float:
        """The peak foreseen for the pass the options ask for, without recomputation."""
        return self.peak(False, self.tokens)

    @property
    def pass_tokens(self) -> int:
        """The tokens of the chosen pass."""
        return self.windows * (self.segment or self.length)

    def text(self) -> str:
        """The log line's words: what was chosen and why."""
        fewer = self.pass_tokens < self.tokens
        way = ("no pass fits the device's memory" if not self.fits
               else "recompute the layers" if self.recompute else "every activation kept")
        if fewer:
            way += ((", down to " if not self.fits else ", ")
                    + f"{self.windows} window{'' if self.windows == 1 else 's'} per pass"
                    + (f" in segments of {self.segment:,} tokens" if self.segment else ""))
        text = (f"{way}: a pass of {self.tokens:,} tokens foreseen at {self.foreseen / GIB:.1f} GiB without "
                f"recomputing ({self.allocated / GIB:.1f} GiB held now, {self.state / GIB:.1f} GiB of optimizer "
                f"state to come, {self.fixed / GIB:.2f} GiB plus {self.per_token / 2 ** 10:.0f} KiB per token "
                f"measured, {MARGIN:.0%} more per token)")
        if not math.isfinite(self.per_token):
            text = (f"{way}: a pass of {self.tokens:,} tokens without recomputing, whose probes ran out of memory "
                    f"({self.allocated / GIB:.1f} GiB held now, {self.state / GIB:.1f} GiB of optimizer state to "
                    "come)")
        if self.recompute:
            text += (f" and at {self.peak(True, self.tokens) / GIB:.1f} GiB recomputing "
                     f"({self.recomputed_fixed / GIB:.2f} GiB plus {self.recomputed_per_token / 2 ** 10:.0f} KiB per "
                     "token measured)")
        text += f", against {self.usable / GIB:.1f} GiB usable"
        if fewer:
            text += (f"; a pass of {self.pass_tokens:,} tokens foreseen at "
                     f"{self.peak(self.recompute, self.pass_tokens) / GIB:.1f} GiB "
                     + ("recomputing" if self.recompute else "with every activation kept"))
        for tokens, recompute, found in self.tried:
            text += (f"; tried before: a pass of {tokens:,} tokens "
                     + ("recomputing" if recompute else "with every activation kept") + ", which "
                     + ("ran out of memory" if found is None
                        else f"reached {(self.allocated + self.state + found) / GIB:.1f} GiB with the optimizer's "
                             "state"))
        return text


def choose(allocated, state, kept, recomputed, share, length, free, reserved, total, windows=0, segment=0,
           part=0, recompute=None, ceiling=math.inf) -> Choice:
    """The choice for a stage whose batch gives this process `share`
    windows of `length` tokens each, from the first that is foreseen to fit
    what the device has left (free: not held by any process, or what the
    allocator's cap leaves; reserved: held by this process's allocator, of
    which `allocated` holds tensors) less HEADROOM of its total, and no
    more than `ceiling`: the whole pass with every activation kept, fewer
    windows per pass with every activation kept (the largest number that
    divides the share, a pass of at least FULL_PASS tokens), the whole pass
    recomputing, fewer windows per pass recomputing (the largest number
    that divides the share), one window per pass in segments
    recomputing (the longest multiple of `part` tokens shorter than a
    window). kept and recomputed: (the part that does not grow with the
    tokens, the bytes per token) of a pass without recomputation and with
    it. windows and segment: the options', which the rule keeps; 0 leaves
    each to the rule. part: 0 when the stage cannot run in segments.
    recompute: the way the run asks for, which the rule keeps (True: only
    the ways that recompute; False: only those that keep every activation,
    fewer windows per pass down to one, then segments); None leaves it to
    the rule. When nothing fits, fits is False and the choice holds the
    smallest pass."""
    asked = min(windows or share, share)
    whole = min(length, segment) if segment else length
    usable = min(free + reserved - HEADROOM * total, ceiling)
    choice = Choice(False, asked, 0, True, allocated, state, max(0.0, kept[0]), kept[1], max(0.0, recomputed[0]),
                    recomputed[1], asked * whole, whole, usable)
    divisors = () if windows else [count for count in range(asked - 1, 0, -1) if asked % count == 0]
    if recompute is not True:
        if choice.foreseen <= usable:
            return choice
        for fewer in divisors:
            if ((fewer * whole >= FULL_PASS or recompute is False)
                    and choice.peak(False, fewer * whole) <= usable):
                return replace(choice, windows=fewer)
    choice = replace(choice, recompute=recompute is not False)
    if choice.recompute:
        if choice.peak(True, choice.tokens) <= usable:
            return choice
        for fewer in divisors:
            if choice.peak(True, fewer * whole) <= usable:
                return replace(choice, windows=fewer)
    count = asked if windows else 1
    lengths = range((whole - 1) // part * part, 0, -part) if part and not segment else ()
    for tokens in lengths:
        if choice.peak(choice.recompute, count * tokens) <= usable:
            return replace(choice, windows=count, segment=tokens)
    return replace(choice, windows=count, segment=min(lengths, default=0), fits=False)


def state_to_come(optimizer) -> int:
    """The bytes of the state a torch optimizer has yet to make: two FP32
    numbers per trained weight that has none."""
    return sum(8 * p.numel() for group in optimizer.param_groups for p in group["params"]
               if p.requires_grad and not optimizer.state.get(p))


def reader(device):
    """What measures device's memory: a DeviceMemory for a CUDA device, else None."""
    return DeviceMemory(device) if device.type == "cuda" else None


class DeviceMemory:
    """A CUDA device's memory, as PyTorch's allocator and the driver count it."""

    def __init__(self, device):
        self.device = device

    def allocated(self) -> int:
        return torch.cuda.memory_allocated(self.device)

    def start(self):
        """Peaks count from here."""
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

    def peak(self) -> int:
        torch.cuda.synchronize(self.device)
        return torch.cuda.max_memory_allocated(self.device)

    def left(self) -> tuple[int, int, int]:
        """(free, reserved, total): the memory no process holds, at most
        what the allocator's cap (wpt_utils.device.keep_to_gpu_memory)
        leaves it, this process's allocator holds, and the device has."""
        free, total = torch.cuda.mem_get_info(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        fraction = torch.cuda.get_per_process_memory_fraction(self.device)
        if fraction < 1:  # 1: no cap
            free = max(0, min(free, round(fraction * total) - reserved))
        return free, reserved, total


def probe(model, tokens, memory, generator, recompute=False, windows=1, passes=1, whole=False) -> int:
    """The peak bytes above what is held now of one training pass, forward
    and backward, with its layers recomputed or not, over `tokens`
    synthetic tokens in `windows` windows of equal length; leaves no trace
    (the module's docstring). passes: above 1, the model's latent feedback
    passes (its feedback_passes), each holding its own activations. whole: the pass
    runs as training runs whole windows (compiled, and through recorded CUDA
    graphs where the model has them), and its graphs are let go after."""
    from .future_summary import targets as summary_targets
    device = next(model.parameters()).device
    trained = [p for p in model.parameters() if p.requires_grad]
    ids = torch.randint(model.config.vocab_size, (windows, tokens // windows + 2), generator=generator).to(device)
    x, y, after = ids[:, :-2], ids[:, 1:-1], ids[:, 2:]
    cpu, gpus = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    recomputes, replayed = model.recompute, model.replayed
    histograms = {layer.experts: layer.experts.histogram for layer in model.every_layer()
                  if not layer.experts.hashed} if whole else {}
    try:
        model.recompute = recompute
        base = memory.allocated()
        memory.start()
        place = None if whole else model.carried(0, {}, collect=False)  # uncompiled, and no statistic collected
        fed = {"feedback_passes": passes} if passes > 1 else {}
        sums = model(x, next_tokens=y, targets=(y, after) + summary_targets(model.config, y), sequence=place, **fed)
        grads = torch.autograd.grad(sum(sums), trained, allow_unused=True)
        found = memory.peak() - base
        del sums, grads
        return found
    finally:
        model.recompute, model.replayed = recomputes, replayed
        for experts, histogram in histograms.items():  # a whole pass adds to them, and a replay leaves its own
            experts.histogram = histogram
        if whole and getattr(model, "graphs", None) is not None:
            model.graphs.drop()
        torch.set_rng_state(cpu)
        if gpus is not None:
            torch.cuda.set_rng_state_all(gpus)


def _per_token(peaks) -> tuple[float, float]:
    """(the part that does not grow with the tokens, the bytes per token)
    of probe passes' peaks by their tokens; a probe that ran out of memory
    (None) makes both infinite, a way no pass of it fits."""
    if None in peaks.values():
        return math.inf, math.inf
    shorter, longer = min(peaks), max(peaks)
    per_token = (peaks[longer] - peaks[shorter]) / (longer - shorter) if shorter != longer else 0.0
    if per_token <= 0:  # one probe, or two the allocator's rounding put out of order: all of it grows
        return 0.0, peaks[longer] / longer
    return peaks[shorter] - per_token * shorter, per_token


def _peak(model, tokens, memory, generator, recompute, windows, passes=1, whole=False) -> int | None:
    """probe's peak, None when the pass ran out of the device's memory."""
    earlier = {id(frame) for frame in _frames()}
    try:
        fed = {"passes": passes} if passes > 1 else {}
        return probe(model, tokens, memory, generator, recompute, windows=windows, **fed,
                     **({"whole": True} if whole else {}))
    except torch.OutOfMemoryError:
        pass
    let_go(earlier)  # outside the except block, once the error's traceback, and what its frames held, is gone
    return None


def _frames():
    """The frames of the layers recomputed in a backward pass
    (torch.utils.checkpoint) that are alive now. The test is on the exact
    type: isinstance asks a weak proxy for the class of what it points to,
    and a proxy whose object is gone raises instead of answering."""
    kind = getattr(torch.utils.checkpoint, "_CheckpointFrame", None)
    return [] if kind is None else [found for found in gc.get_objects() if type(found) is kind]


def let_go(earlier):
    """Frees what a pass that ran out of memory still holds, the frames
    alive before it (their ids in earlier) aside, and gives the allocator's
    cached memory back to the device. Call it outside the except block of
    the error: until then the error's traceback holds every tensor of the
    pass's frames. A layer recomputed in
    the backward pass keeps its inputs in a frame that the graph's saved
    tensors point to, and that points back to the graph through them: a
    cycle through PyTorch's C++ side, which the collector does not see. A
    pass that stops halfway, forward or backward, never frees it, and
    every pass tried after it would run out of memory too. Emptying the
    frame breaks the cycle."""
    for frame in _frames():
        if id(frame) not in earlier:
            frame.saved_args, frame.recompute_fn = [], None
            frame.recomputed.clear()
    gc.collect()
    torch.cuda.empty_cache()  # does nothing without a CUDA device in use


def measure(model, optimizer, share, length, memory, windows=0, segment=0, part=0, recompute=None,
            passes=1, progress=None, whole=False, given_up=()) -> Choice:
    """The choice for a stage that gives this process `share` windows of
    `length` tokens, of model on memory's device, from probe passes in
    windows no longer than the stage's or the options' segment, then tried:
    windows, segment, part and recompute as choose reads them (the
    module's docstring). passes: the most passes of latent feedback a
    training pass runs (the method's deepest), which every probe runs.
    progress: given a line for the log after the probes and after each
    pass tried, which may take long. whole: the stage's passes are whole
    windows in one process, so the pass tried runs as training runs it
    (probe's `whole`) when it is not in segments. given_up: the passes
    (their tokens, whether they recompute) that ran out of memory in
    training after an earlier choice: none foreseen at their peak or more is
    chosen, and each is in the choice's `tried`."""
    said = progress or (lambda text: None)
    window = min(PROBE_TOKENS, length, segment or length)
    count = max(1, PROBE_TOKENS // window)  # windows of the longer probe
    shapes = {(count, window), (count // 2, window)} if count > 1 else {(1, window), (1, max(1, window // 2))}
    shapes = sorted(shapes, key=lambda shape: shape[0] * shape[1])  # (windows, their length), the shorter first
    generator = torch.Generator().manual_seed(0)
    for n, w in shapes:  # unmeasured: a kernel's first pass at a shape may tune it, whose trials take memory
        _peak(model, n * w, memory, generator, False, n, passes)
    kept, recomputed = (_per_token({n * w: _peak(model, n * w, memory, generator, way, n, passes) for n, w in shapes})
                        for way in (False, True))
    said("memory measured by the probe passes")
    state, ceiling, tried = state_to_come(optimizer), math.inf, [(tokens, way, None) for tokens, way in given_up]
    if given_up:
        free, reserved, total = memory.left()
        first = choose(memory.allocated(), state, kept, recomputed, share, length, free, reserved, total)
        ceiling = min(first.peak(way, tokens) for tokens, way in given_up) - 1
    while True:
        free, reserved, total = memory.left()
        choice = choose(memory.allocated(), state, kept, recomputed, share, length, free, reserved, total, windows,
                        segment, part, recompute, ceiling)
        if not choice.fits:
            break
        tokens = choice.pass_tokens
        found = None
        for _ in range(2):  # a second time when the first is over: its first pass at a shape may tune a kernel
            found = _peak(model, tokens, memory, generator, choice.recompute, choice.windows, passes,
                          whole and not choice.segment)
            if found is None or choice.allocated + state + found <= choice.usable:
                break
        if found is not None and choice.allocated + state + found <= choice.usable:
            break
        tried.append((tokens, choice.recompute, found))
        said(f"a pass of {tokens:,} tokens " + ("recomputing" if choice.recompute else "with every activation kept")
             + " did not fit")
        ceiling = choice.peak(choice.recompute, tokens) - 1  # only a pass foreseen smaller is tried next
    return replace(choice, tried=tuple(tried))

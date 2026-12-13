"""Readings through the generation cache recorded as CUDA graphs: WPT.extend replays them on a CUDA device, so that the CPU no
longer launches each of a pass's many small kernels. A reading of one token
per row costs the GPU a few milliseconds and the CPU ten times that.

A pass's work is recorded in pieces. Most of it keeps its shapes from one
call to the next as long as the rows and the tokens each reads stay the same:
the window layers and their tails, the routed experts, Attention Residuals,
the output head. The work whose shapes follow the number of tokens read so
far, an exact layer's entries and the attention over them, a sparse layer's
attention and In-Place TTT's chunks (sequence.Place.outside), runs between
the pieces, as it comes, every time, in the pass's precision. So each
kernel runs on the same shapes as in a pass that is not recorded, and gives
the same numbers: a replayed reading writes the same tokens. Autocast's
weight cache is off while recording and replaying, so that no piece reads
a weight cast that is freed after the call; a cast gives the same numbers
either way.

A recording is made for one key: the rows, the tokens each reads, whether
the reading is undoable, the features asked for, the carried values, the
shapes of the tails its pieces read (a tail grows while its rows have read
fewer tokens than its length) and where the weights are. It is made the second time a key comes, through the
pass that call needs (so the first call warms every kernel up, and a key that
comes once costs nothing more); later calls with that key replay it. A
recording's inputs are the tensors it was recorded with: the token ids, the
counts, the rows' lengths and each tail before the pass that the pieces
read, which every replay first copies the call's into; the work between the
pieces reads its own values (In-Place TTT's) from the cache itself. What it
leaves (the tails after the pass, the scores, the hidden states) is copied
out, so a cache never holds memory that the next replay writes over.

Readings that record routes, a cache that holds nothing yet, a model in
training mode, a loop KV model, a model with a window memory and any device
but CUDA read as they come.

Calls records any call of tensors whose shapes stay the same, the same
way: the drafter's backbone, whose sampling then runs as it comes.

Open to review: every key keeps its recording and its memory (one pass's)
until the model goes back to training (WPT.train).
"""

import torch

from .cache import Reading, reading_precision


def _uncached():
    """No autocast weight cache within: a weight cast while recording one
    piece, or between two, is cast again where it is used, so no piece reads
    a cast that a later call frees (the cast gives the same numbers)."""
    return torch.autocast("cuda", enabled=False, cache_enabled=False)


class ReadGraphs:
    """The recorded readings of one model, by key."""

    def __init__(self):
        self.plans = {}  # key -> [_Plan], one per shape of the tails its pieces read
        self.seen = set()  # keys read once, as they come
        self.stream = None  # the side stream recordings are made on

    def takes(self, model, ids, cache):
        """Whether extend's reading of ids through cache goes through here."""
        return (ids.is_cuda and torch.version.hip is None and not model.training and cache.routes is None
                and bool(cache.text.values) and cache.text.pending is None and not model.config.loop_kv
                and not model.config.latent_steps and model.memory_head is None and model.store is None
                and model.feedback is None and not model.config.window_memory)

    def extend(self, model, ids, cache, counts, undoable, features):
        """WPT.extend's result, through a recording of its key, recorded
        first when the key comes a second time."""
        key = (tuple(ids.shape), ids.device, undoable, features, tuple(sorted(cache.text.values, key=str)),
               tuple(t.data_ptr() for t in model.parameters()), tuple(t.data_ptr() for t in model.buffers()))
        plans = self.plans.get(key, [])
        # the shapes of the tails the pieces read: a tail grows while its rows have read fewer tokens than it
        # holds (carry.Tail.left), and a recording reads tails of its own shapes; every plan of a key reads
        # the same carried values
        shapes = plans[0].shapes(cache.text) if plans else None
        plan = next((plan for plan in plans if plan.held == shapes), None)
        if plan is not None:
            return plan.replay(model, ids, cache, counts, undoable)
        if (key, shapes) not in self.seen:
            self.seen.add((key, shapes))
            reading = cache.text.reading(counts, undoable)
            found = model._read(ids, reading, None, features)
            reading.finish()
            return found
        if self.stream is None:
            self.stream = torch.cuda.Stream(ids.device)
        plan, found = _Plan.record(model, ids, cache, counts, undoable, features, self.stream)
        self.plans.setdefault(key, []).append(plan)
        return found


class Calls:
    """Calls of a function of tensors whose work keeps its shapes, recorded
    as CUDA graphs by key, as readings are: the second call of a key records
    it, later ones replay it, each reading its inputs from the tensors it
    was recorded with, into which the call's are copied first, and giving
    copies of its outputs. The drafter's backbone goes through here
    (drafter.Drafter.draft)."""

    def __init__(self):
        self.graphs = {}  # key -> (graph, its inputs, its outputs)
        self.seen = set()

    def __call__(self, function, key, *inputs):
        """function(*inputs), a tuple of tensors, through the recording of
        key and the inputs' shapes."""
        if torch.version.hip:  # recording aborts the process on an AMD GPU
            return function(*inputs)
        key = (key, tuple((t.shape, t.dtype, t.device) for t in inputs))
        found = self.graphs.get(key)
        if found is None:
            if key not in self.seen:
                self.seen.add(key)
                return function(*inputs)
            graph, held = torch.cuda.CUDAGraph(), tuple(t.clone() for t in inputs)
            with torch.cuda.graph(graph):
                outputs = function(*held)
            found = self.graphs[key] = (graph, held, outputs)
        graph, held, outputs = found
        for place, given in zip(held, inputs):
            place.copy_(given)
        graph.replay()
        return tuple(t.clone() for t in outputs)


class _Recording(Reading):
    """The reading of the pass a recording is made through: a cache's own
    reading (it writes the real entries and leaves the real tails), whose
    pass is captured piece by piece, each piece replayed at once so that the
    work between pieces runs on its real inputs."""

    def __init__(self, rows, counts, undoable, plan):
        super().__init__(rows, counts, undoable)
        self.plan = plan

    def before(self, module, name, x):
        earlier = super().before(module, name, x)
        if self.plan.graph is None:  # read by work between the pieces, at every replay as it comes
            self.plan.apart.add(self.key(module, name))
        return earlier

    def joined(self, module, name, x):
        table = super().joined(module, name, x)
        if self.plan.graph is None:
            self.plan.apart.add(self.key(module, name))
        return table

    def outside(self, work, *inputs):
        plan = self.plan
        plan.close()
        out, passed = work(self, *inputs)
        # an input that an earlier step handed on is that step's at every replay
        given = [next((i for i, handed in enumerate(plan.passed) if handed is not None and handed is found), None)
                 for found in inputs]
        static = out.clone()
        plan.steps.append((work, inputs, given, static, self.loop))
        plan.passed.append(passed)
        plan.open()
        return static, passed


class _Replaying(Reading):
    """The place the work between a recording's pieces runs in at a replay:
    the cache's rows, at the recording's lengths and counts, which hold the
    call's."""

    def __init__(self, rows, start, counts, undoable):
        self.rows, self.start, self.counts = rows, start, counts
        self.saved, self.began = {} if undoable else None, {}


class _Plan:
    """One recording: its pieces (CUDA graphs) and the work between them."""

    def __init__(self, pool):
        self.pool = pool
        self.graphs, self.steps, self.passed = [], [], []  # passed: what each step handed on, while recording
        self.apart = set()  # the carried values the work between the pieces reads and leaves
        self.graph = None

    def open(self):
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin(pool=self.pool)

    def close(self):
        self.graph.capture_end()
        self.graphs.append(self.graph)
        self.graph.replay()
        self.graph = None

    @classmethod
    def record(cls, model, ids, cache, counts, undoable, features, stream):
        """(the recording of this call's key, the call's result)."""
        plan = cls(torch.cuda.graph_pool_handle())
        text = cache.text
        ids = ids.clone()  # the recording's own inputs: a replay writes over them, never over the caller's
        text.lengths = lengths = text.lengths.clone()
        reading = _Recording(text, counts, undoable, plan)
        current = torch.cuda.current_stream(ids.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream), _uncached():
            plan.open()
            found = model._read(ids, reading, None, features)
            plan.close()
        current.wait_stream(stream)
        plan.passed = None
        plan.ids, plan.counts, plan.start = ids, counts, reading.start
        inside = [key for key in reading.began if key not in plan.apart]
        plan.ins = {key: reading.began[key] for key in inside}  # each carried value before the pass, as read
        plan.outs = {key: text.values[key] for key in inside}  # and after it
        plan.held = tuple(tuple(held.shape) for held in plan.ins.values())
        saved = reading.saved or {}
        plan.saved = {key: saved[key] for key in inside if key in saved}
        plan.found = found
        return plan, plan._leave(text, lengths, counts, undoable, {key: saved[key] for key in plan.apart if key in saved})

    def shapes(self, text):
        """The shapes of the carried values of text (cache.Rows) the pieces
        read, as held gives those it was recorded with."""
        return tuple(tuple(text.values[key].shape) if key in text.values else None for key in self.ins)

    def replay(self, model, ids, cache, counts, undoable):
        """The call's result, as extend gives it."""
        text = cache.text
        self.ids.copy_(ids)
        self.counts.copy_(counts)
        self.start.copy_(text.lengths)
        for key, held in self.ins.items():
            held.copy_(text.values[key])
        place = _Replaying(text, self.start, self.counts, undoable)
        passed = []
        with _uncached(), reading_precision(ids):  # the work between the pieces in the pass's precision
            for graph, step in zip(self.graphs, self.steps + [None]):
                graph.replay()
                if step is None:
                    break
                work, inputs, given, static, loop = step
                out, handed = work(place.at(loop) if loop else place,
                                   *[found if j is None else passed[j] for found, j in zip(inputs, given)])
                static.copy_(out)
                passed.append(handed)
        return self._leave(text, text.lengths, counts, undoable, place.saved)

    def _leave(self, text, lengths, counts, undoable, apart):
        """What Reading.finish does, with copies of what the pieces leave
        (the tails, what undo needs, the result extend returns), so that
        nothing outside holds memory the next replay writes over. apart:
        what undo needs of the carried values the work between the pieces
        read."""
        for key, value in self.outs.items():
            text.values[key] = value.clone()
        text.pending = (lengths, {**{key: (item, before.clone(), new.clone())
                                     for key, (item, before, new) in self.saved.items()}, **(apart or {})}
                        ) if undoable else None
        text.lengths = lengths + counts
        return tuple(t.clone() for t in self.found)

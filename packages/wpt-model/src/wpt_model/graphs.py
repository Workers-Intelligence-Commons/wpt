"""A compiled training pass over whole windows as two recorded CUDA graphs: the forward pass up to the two
summed losses, and its backward pass. Recorded once per shape of the
windows, they replay the pass's GPU work, its many small kernels launched
by the GPU itself, so the CPU's time per window no longer grows with them.
torch.cuda.make_graphed_callables records them, after a few passes that
it runs as they are; the pass is the model's own (WPT.losses).

Everything a replay must redo is GPU work with no wait on the host: the
attention's choice of tokens, the routed experts' grouped products
(grouped.py), the fused head and loss (head_loss.py). What lives on past
a replay is kept apart from the graph's memory, which the next replay
writes over:

    losses     the two sums (three with Future Summary Prediction's bags),
               and each weighted pass's when asked, come back as copies
    gradients  a parameter takes a copy of its first gradient of an update
               (model.py's _kept), and adds the later windows' to it
    counts     each routed layer's balancing histogram is one tensor kept
               here, which every replay adds to; before a replay it takes
               over the histogram the layer holds, or starts at zero when
               balancing took it (Experts.balance)

Recording runs the pass several times on the window it is given; the
counts they add are taken back, so balancing counts that window once.
Recording again, for another shape or another set of parameters that
train, drops the graphs of the shape before and their memory, and so does
drop, which training calls before it measures the memory a new stage's
passes may take, and before an evaluation, whose passes run as they are.

Open to review: the graphs' memory is held between windows, as large as
one pass's peak; a pass whose shape changes every window (none in
training's whole windows) would record every time.
"""

import gc

import torch
import torch.nn as nn

from .experts import BINS


class _Pass(nn.Module):
    """The model's pass to its two summed losses, as a module whose
    parameters are the model's (what make_graphed_callables records)."""

    def __init__(self, model, by_pass):
        super().__init__()
        self.model, self.by_pass = model, by_pass

    def forward(self, idx, next_tokens, *targets):
        return self.model.losses(idx, next_tokens, targets, by_pass=self.by_pass)


class WindowGraphs:
    """The recorded passes of one model, the last shape's."""

    def __init__(self, model):
        self.model = model
        self.key = None
        self.graphed = None
        self.counts = {}  # each routed layer's Experts -> the histogram the replays add to

    def losses(self, idx, next_tokens, targets, by_pass=False):
        """The model's summed losses over windows idx (two, or three with
        bags of coming tokens in targets), and with by_pass
        each weighted pass's next-token one (as WPT.losses), through the
        graphs of their shape, recorded first if needed."""
        inputs = (idx, next_tokens, *targets)
        key = (tuple(t.shape for t in inputs), idx.device,
               tuple(p.requires_grad for p in self.model.parameters()), by_pass)
        if key != self.key:
            self._record(inputs, by_pass)
            self.key = key
        self._hand_over_counts()
        return tuple(found.clone() for found in self.graphed(*inputs))

    def drop(self):
        """Lets the recorded graphs go, with the memory they hold, as
        recording another shape does: the next pass records again. Whether the
        graphs' private memory pools all come back to the GPU is not verified."""
        self.key, self.graphed, self.counts = None, None, {}
        gc.collect()  # the recorded callables hold themselves in cycles: only the collector frees them
        torch.cuda.empty_cache()  # the graphs before and the memory the passes before kept go back to the GPU

    def _record(self, inputs, by_pass):
        self.drop()
        held = {}
        for layer in self.model.every_layer():
            experts = layer.experts
            if not experts.hashed:
                held[experts] = experts.histogram
                shape = ((len(experts.routers), experts.groups * experts.slots, BINS)
                         if experts.own_router else (experts.groups * experts.slots, BINS))
                self.counts[experts] = torch.zeros(shape, dtype=torch.long, device=inputs[0].device)
                experts.histogram = self.counts[experts]
        # the parameters' gradient nodes last ran on the default stream, and the recording runs on its own
        torch.autograd.graph.set_override_stale_capture_stream(True)
        try:
            # copies of the inputs: the graphs read their inputs from these, and each replay copies new ones in
            self.graphed = torch.cuda.make_graphed_callables(_Pass(self.model, by_pass),
                                                             tuple(t.clone() for t in inputs),
                                                             allow_unused_input=True)
        finally:
            torch.autograd.graph.set_override_stale_capture_stream(False)
        for experts, histogram in held.items():  # the recording's own counts taken back
            experts.histogram = histogram

    def _hand_over_counts(self):
        for experts, kept in self.counts.items():
            if experts.histogram is None:
                kept.zero_()
            elif experts.histogram is not kept:
                kept.copy_(experts.histogram)
            experts.histogram = kept

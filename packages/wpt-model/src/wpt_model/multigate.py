"""Multi-Gate Residuals (arXiv 2605.23259), the competitive variant: the
links between sublayers when ModelConfig.residual_streams is set, in place
of Attention Residuals (residuals.py).

The pass keeps n streams s_1 .. s_n instead of one residual sum. Each
sublayer (each layer's attention and its experts, which the paper calls
layers) reads them pooled by a learned query of its own (the paper's
Eq. 1):

    alpha_i = softmax_i(q . RMSNorm(s_i) / sqrt(d)),   h = sum_i alpha_i s_i

and its output y = F(h) goes into every stream through a gate (Eqs. 3 to 5):

    phi_i = w . RMSNorm(s_i) / sqrt(d) + b_i
    beta = softmax over (b_0, phi_1 .. phi_n), the forget slot's score b_0 alone
    s_i' = (1 - beta_i) s_i + beta_i y

so the streams' weights in y sum below 1, and each update is a convex
mix (the paper's bound on the activations' size). The RMSNorms have no
weight, as in the paper's code (its Listing 1). The output head reads one
more pool, with its own query.

The streams fill before any gate: the first source (the embedding) is the
first stream, and the outputs of the first n - 1 sublayers each become a
stream of their own, the paper's "direct concatenation" until the streams
reach n; the sublayer after them is the first that gates. Each sublayer
pools the streams there are, the first sublayer the embedding alone (a
pool of one has nothing to learn). The paper's code shows the pools of the
gated sublayers only; giving the filling ones a query each is this
module's choice, open to review.

The queries and the gates' w start at zero (the paper's Listing 1): the
first pools are plain averages, and every gate's scores are its biases.
The streams' b_i start at 0 and the forget slot's b_0 at the paper's
Eq. 14, with L the number of gated sublayers:

    b_0 = ln( sqrt(L / 21) (exp(3) + 1) - n )

21 and -3 are the paper's reference: 12 layers of 2 sublayers each and 4
streams, 24 - 3 = 21 gated sublayers, where a sigmoid gate of bias -3 did
well. At the reference each stream's beta then starts at sigmoid(-3),
about 0.047, and as the gated depth grows the start shrinks as
1 / sqrt(L). The paper counts L in its "lerping depth" without saying
whether a layer is one or two; 21 = 24 - 3 reads it as gated sublayers.

How it runs: the streams of one pass sit side by side in one tensor
(n, B, T, D) of the compute dtype (BF16 on a GPU), as the sources of
Attention Residuals do; the scores, the softmaxes and the gates are FP32.
Autograd keeps each sublayer's streams for its backward pass: n times the
hidden states per sublayer, where the paper's own runs keep the last
streams only and solve the earlier ones back from the gates (its Eq. 16).
In a compiled pass the math of each pool and each gate runs through
torch.compile.

A run of the layers can also start from the n streams of the run before
it, already full, and hand its own on (ModelConfig.loop_streams, the
segments of a loop: model.py). A run that is given streams fills none:
every sublayer pools and gates, so it has a pool and a gate per sublayer
and Eq. 14 counts every sublayer as gated. A run that hands its streams
on has no pool for the output head: the run after it reads its streams.

Taps (taps.py), under each gate: gate (B, T, n), the beta of each stream
at each token.
"""

import math

import torch
import torch.nn as nn

from .layers import compute_dtype
from .residuals import _inverse_rms, _through_compile
from .taps import tap, wanted

BASE_GATED, BASE_BIAS = 21, -3.0  # Eq. 14's reference: 21 gated sublayers, a sigmoid gate's bias of -3 there


def forget_bias(sublayers, streams, given=False):
    """The forget slot's starting bias b_0 (the paper's Eq. 14) for `streams`
    streams over `sublayers` sublayers, the last `sublayers - streams + 1`
    of them gated, or with given (streams given full) every one. Raises
    ValueError where the formula has no value: too many streams for so few
    gated sublayers."""
    gated = sublayers if given else sublayers - streams + 1
    value = math.sqrt(max(gated, 0) / BASE_GATED) * (math.exp(-BASE_BIAS) + 1) - streams
    if gated < 1 or value <= 0:
        raise ValueError(f"multi-gate residuals: {streams} streams over {sublayers} sublayers leave Eq. 14 no "
                         "starting bias: fewer streams, or more layers")
    return math.log(value)


class Pool(nn.Module):
    """One sublayer's pool of the streams: its query q."""

    def __init__(self, width):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(width))


class Gate(nn.Module):
    """One sublayer's gate into the streams: its vector w and its biases,
    bias[0] the forget slot's, bias[i] stream i's."""

    def __init__(self, width, streams, forget):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        bias = torch.zeros(streams + 1)
        bias[0] = forget
        self.bias = nn.Parameter(bias)


class MultiGate(nn.Module):
    """The pools and gates of `sublayers` sublayers over `streams` streams:
    pools[j - 1] is sublayer j's (from 1; the first reads the first source),
    pools[sublayers - 1] the output head's, and gates[j - streams + 1]
    sublayer j's, from sublayer streams - 1 on. given: the run starts from
    full streams, so pools[j] and gates[j] are sublayer j's, from 0, and
    pools[sublayers] the output head's. hands: the run hands its streams
    on, with no pool for the output head."""

    def __init__(self, width, sublayers, streams, given=False, hands=False):
        super().__init__()
        if streams < 2 or (streams > sublayers and not given):  # given streams need no sublayer to fill them
            raise ValueError(f"multi-gate residuals: between 2 streams and the {sublayers} sublayers, not {streams}")
        self.streams, self.given, self.hands = streams, given, hands
        self.filled = 0 if given else streams - 1  # the sublayers whose outputs become streams, before any gate
        pools = sublayers + (1 if given else 0) - (1 if hands else 0)
        self.pools = nn.ModuleList(Pool(width) for _ in range(pools))
        forget = forget_bias(sublayers, streams, given)
        self.gates = nn.ModuleList(Gate(width, streams, forget) for _ in range(sublayers - self.filled))

    def start(self, first, compiled=False):
        """The streams of one pass, as residuals.Residuals.start gives its
        sources: first (B, T, D) the first of them, or with given the n
        streams (n, B, T, D) of the run before. compiled: the math runs
        through torch.compile."""
        shape = "(n, B, T, D), the streams of the run before" if self.given else "(B, T, D), the first source"
        if first.dim() != (4 if self.given else 3) or (self.given and first.shape[0] != self.streams):
            raise ValueError(f"multi-gate residuals: this run starts from {shape}, not {tuple(first.shape)}")
        return Streams(self, first, compiled)


class Streams:
    """The streams of one pass through MultiGate, read as residuals.Sources
    is: the input of sublayer j (input), then its output (output), for each
    sublayer in turn, then the output head's input (end), or with hands the
    streams themselves."""

    def __init__(self, multigate, first, compiled=False):
        self.multigate, self.compiled = multigate, compiled
        self.dtype = compute_dtype(first)
        self.first = None if multigate.given else first.to(self.dtype)
        # (streams so far, B, T, D)
        self.values = first.to(self.dtype) if multigate.given else self.first[None]

    def _run(self, function):
        return _through_compile(function) if self.compiled else function

    def input(self, j):
        """The input of sublayer j (B, T, D), in the compute dtype."""
        if self.first is not None and j == 0:
            return self.first
        pool = self.multigate.pools[j if self.multigate.given else j - 1]
        with torch.autocast(self.values.device.type, enabled=False):
            return self._run(_pool)(self.values, pool.query)

    def output(self, j, out):
        """Sublayer j's output becomes a stream while there are fewer than
        n, else goes into every stream through j's gate."""
        out = out.to(self.dtype)
        filled = self.multigate.filled
        if j < filled:
            self.values = torch.cat([self.values, out[None]])
            return
        gate = self.multigate.gates[j - filled]
        with torch.autocast(self.values.device.type, enabled=False):
            if wanted(gate, "gate"):
                tap(gate, "gate", _betas(self.values, gate.weight, gate.bias).permute(1, 2, 0))
            self.values = self._run(_gated)(self.values, out, gate.weight, gate.bias)

    def skip(self, j, h):
        """Sublayer j, whose input was h, is skipped (edits.SKIP): a gated
        sublayer's output goes into no stream, which stay as they were; a
        filling sublayer's stream is h, its input, in place of its output,
        so that the streams still reach n for the gates after it."""
        if j < self.multigate.filled:
            self.values = torch.cat([self.values, h.to(self.dtype)[None]])

    def again(self, j, out, opening=1.0):
        """Sublayer j's output of a second run (edits.TWICE), taken at
        opening: a gated sublayer's goes into every stream through j's gate
        again, its betas scaled by opening; a filling sublayer's, scaled by
        opening, is added to the stream it made, which stays one, so that
        the streams stay n. An opening of 0 changes nothing."""
        if j < self.multigate.filled:
            self.values = self.values.clone()
            self.values[j + 1] += out.to(self.dtype) * opening if opening != 1.0 else out.to(self.dtype)
            return
        if opening == 1.0:
            self.output(j, out)
            return
        gate = self.multigate.gates[j - self.multigate.filled]
        with torch.autocast(self.values.device.type, enabled=False):
            beta = _betas(self.values, gate.weight, gate.bias) * opening
            self.values = torch.lerp(self.values, out.to(self.dtype)[None].expand_as(self.values),
                                     beta[..., None].to(self.values.dtype))

    def end(self):
        """The output head's input, a pool of the last streams; with hands,
        the streams (n, B, T, D) the next run starts from."""
        if self.multigate.hands:
            return self.values
        with torch.autocast(self.values.device.type, enabled=False):
            return self._run(_pool)(self.values, self.multigate.pools[-1].query)


def _scores(values, vector):
    """vector . RMSNorm(s_i) / sqrt(d) for each stream s_i of values (n, B, T, D): (n, B, T), FP32."""
    dot = torch.einsum("nbtd,d->nbt", values, vector.to(values.dtype)).float()
    return dot * _inverse_rms(values) / math.sqrt(values.shape[-1])


def _pool(values, query):
    """h = sum_i alpha_i s_i, alpha the softmax over the streams of their scores (Eq. 1)."""
    weights = _scores(values, query).softmax(0)
    return torch.einsum("nbt,nbtd->btd", weights.to(values.dtype), values)


def _betas(values, weight, bias):
    """beta (n, B, T), FP32: the softmax over the forget slot's bias and the
    streams' scores (Eqs. 3 and 4), the forget slot's share dropped."""
    scores = _scores(values, weight) + bias[1:, None, None].float()
    forget = bias[0].float().expand(1, *scores.shape[1:])
    return torch.cat([forget, scores]).softmax(0)[1:]


def _gated(values, out, weight, bias):
    """The streams after one gate (Eq. 5): s_i + beta_i (out - s_i)."""
    beta = _betas(values, weight, bias)
    return torch.lerp(values, out[None].expand_as(values), beta[..., None].to(values.dtype))

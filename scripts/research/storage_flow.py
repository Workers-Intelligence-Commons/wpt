"""Train one small WPT model on one of two synthetic tasks, one that needs storage and one that needs flow, and
write what it learned as JSON: whether Multi-Gate Residuals (ModelConfig.residual_streams) act on how each token
is routed through what a model holds (flow) and not on how much it holds (storage). The frame and its predictions
are in docs/knowledge/storage-and-flow.md.

usage: uv run scripts/research/storage_flow.py {storage,flow} --width 64 --streams 4 --seed 0 --steps 400
           [--out runs/research/storage-flow] [--rows 1024] [--micro 256] [--compile]
           [--people 50000] [--nodes 64 --length 32 --queries 4 --hops 6]
           [--loops 2 --loop-from 2 --loop-layers 3 [--residual-groups 6] [--loop-message 16] [--loop-reads 16]
            [--loop-blocks] [--loop-normed] [--loop-history] [--loop-anchor] [--loop-own-mix] [--loop-draw 1,1,4,1,1]
            [--loop-losses 1,1,2] [--loop-halt [--loop-halt-weight W --loop-halt-prior P]] [--pass-schedule 1:0.5,3:0.5]
            [--step-targets] [--eval-loops 1,2,4,6] [--tag NAME]] [--observe-every N]
           [--curriculum U] [--window-layers N] [--sparse-layers N]

storage: synthetic biographies as in Allen-Zhu and Li, "Physics of Language Models: Part 3.3" (arXiv
2404.05405), bioS: --people people, each with a first and a last name (512 of each, every pair distinct) and 7
attributes drawn uniformly and independently: birth month (12), day (28) and year (100), birth city (200),
university (300), major (100) and employer (263), 45.6 bits a person. A biography is 16 tokens: a start, the
two names, five clauses (the date's relation word and its three values, then a relation word and its value for
each other attribute) in an order drawn anew for each biography, each relation word one of 3 wordings drawn
anew, and an end. Training reads windows of 8 biographies of people drawn at random, the next-token loss on
every token, as the paper pretrains. The measure reads each person's biography once, in a fixed order and the
first wordings, alone in its window, and takes the cross-entropy in bits of each attribute's value given what
comes before it. Bits stored are the paper's estimate for each attribute, people x log2(domain) less the summed
cross-entropy (at least 0), summed over the attributes. The names' own bits (the paper counts them too) are left
out, the same in both arms, so the figure is a lower bound of what the paper would count. The task measures capacity only when the facts far
exceed about 2 bits per trained parameter and each is seen about 1,000 times: at about 100 exposures or fewer,
as the paper also finds, the architecture moves the bits stored through the speed of learning.

Bits per parameter are given over two counts. `trained`, every parameter the loss reaches, the vocabulary table
included, is the one to compare with the paper, which counts every parameter. `body`, without the vocabulary
table, is given beside it, since the table's size follows this task's vocabulary and not the model's width. Both
leave out the multi-token prediction block, which no loss here reaches. With the family's 32 routed experts,
every expert counts, chosen or not: the paper counts a mixture of experts' total parameters.

flow: chains of pointers. Each sequence draws --length of --nodes node tokens and links them into one cycle in
a random order, lists the links ("a b ,") in a random order, then asks --queries questions "? k s" whose answer
is the node k hops after s, k drawn from 1 to --hops. One cycle longer than the hops makes every answer another
node than s and leaves no shortcut. The start comes last, right before its answer, as the key does before its
value in the links: one hop is then the copy an induction head makes. Written "? s k", the answer was read at
the hops' token, which first had to fetch s from the place before it, a step more that the answer's loss alone
did not teach: models at every width stayed at chance for every k. The loss is the answers' alone; the measure
is the accuracy of the most likely token at each answer on 4,096 fresh sequences, by k. Nothing carries from one
sequence to another, so the task needs almost no storage. Chance is 1 / (length - 1).

Reading a flow run of 6 hop counts and 32 nodes: a model exact on h of the hop counts and at chance on the others
has the answers' loss (6 - h) / 6 x ln 31 (derived), so a lower loss means one more hop and nothing finer. With
loops, read each pass's loss beside its accuracy: an accuracy below chance after a pass training never scores
alone is a confident wrong token, not an unreadable state. And the share of answers whose token changed between
passes means nothing where the model is at chance, where it counts flips among near-equal scores.

The model is WPT with the layout and settings of the cobaye family's 64-c20-lr008 row (data/orders/cobaye.json):
11 layers (2 window layers on each side of an exact one, then an exact layer and 5 sparse ones), one attention
head of 128, 32 routed experts (4 per token) of width/2 in a latent of width/2, shared experts of the width, hash
routing in the first 3 layers, In-Place TTT, one tied vocabulary table, no Engram, the complete parametrization.
The widths follow the family's rule (expert and latent width/2, shared width), and the learning rate is the
row's 0.008 under that parametrization, which carries it to any width without a search. The optimizer is
by-part (NorMuon and AdamW) with the row's settings: its "steps" schedule, warm-up of 4%, decay 0.1, the average
of its last 10 states, which the model keeps at the end, as wpt train does. Each update reads --rows windows (1,024 by
default: windows of 128 tokens would make the row's 131,072 tokens per update; a biographies' window reads
127, a pointers' sequence 112). Unlike wpt train: no multi-token
prediction loss (the flow task scores its answers alone, so both tasks take the next-token loss alone), one
window length, the windows built here, and the passes uncompiled unless --compile. --streams 0 is the reference's
links between sublayers, Attention Residuals in their full form; 4 is Multi-Gate Residuals over 4 streams, every
other setting the same.

--loops and the --loop-* flags make the model loop (ModelConfig's loops and its rules of the loop, wpt_model.loop_reads):
--loop-from layers once, the --loop-layers after them on every pass, the rest once after the last pass; with the
family's layout, --loop-from 2 --loop-layers 3 loops the first half's exact layer and the two window layers after it,
the middle, as Inkling 2 Mini does. --residual-groups sets the groups of Attention Residuals, which --loop-blocks reads
as the pass before's blocks (the full form, 2 x the layers, by default, which --streams needs). --eval-loops measures
the trained model again with each of these numbers of extra passes (the same weights; a model whose parts differ by
pass, --loop-own-mix or a gate per pass without --loop-anchor, cannot take another number and is measured at its own).
--loop-history (ModelConfig.loop_history; needs --loop-blocks) lets each reader mix the block sums of every earlier pass,
not the pass before's alone (InfiLoop, https://arxiv.org/abs/2610.11570).
--loop-losses W1,W2,... puts a loss on every pass's output (ModelConfig.loop_losses, one weight per pass, so
--loops + 1 of them; ModelConfig refuses it with --loop-draw, and the parser says so).
--loop-halt (ModelConfig.loop_halt, wpt_model.loop_halt: a router after each pass gives each token the probability of
going on, the layers after the loop read the passes' mixture, PonderNet's KL to a geometric prior is added to the
loss) with --loop-halt-weight (the KL's weight, summed over tokens) and --loop-halt-prior (the prior's probability of
stopping after each pass); ModelConfig refuses it with --loop-draw and --loop-losses. A look then also says
"loop_halt": at the answers' places, the expected number of passes (sum over passes p of p x p_exit(p)) and each
pass's mean exit probability, overall and by hops asked, and the expected number of passes over every place of the
sequences ("everywhere"): whether a 3-hop question takes more passes than a 1-hop one.
--pass-schedule P1:S1,P2:S2,... (with --loops) sets the passes of each update of training: P1 passes for the first
share S1 of the --steps updates, P2 for the next share S2, and so on, in this order, the shares summing to 1 (for
example 1:0.2,2:0.2,3:0.2,4:0.2,5:0.2 with --loops 4, or 5:0.5,4:0.125,3:0.125,2:0.125,1:0.125), each P at most
--loops + 1. A share's updates are those between the rounded cumulative shares of --steps (a share under half an
update is dropped). It is ModelConfig.loop_schedule, (passes, updates) pairs (wpt_model.loop_reads.scheduled); the
parser refuses it with --loop-draw, --loop-losses and --step-targets, each of which needs a fixed or drawn number.
The final measure, the looks and the run's weights average run at --loops + 1 passes, and --eval-loops still measures
other numbers. The run's JSON records "pass_schedule": the shares as given and the (passes, updates) pairs they became.
--curriculum U (flow) limits the hops a training question may ask: at update u (from 1) the limit is
min(--hops, 1 + floor((u - 1) x --hops / U)), 1 at the first update and --hops from update 1 + U x (hops - 1) / hops
on, and each question's hops are drawn uniformly from 1 up to it. The final measure and the looks always use
every hop count from 1 to --hops. Without it every question draws from 1 to --hops, as before.
--window-layers N and --sparse-layers N replace LAYOUT's (the layers on each side of the first exact layer, and
those after the second half's exact layer: wpt_model.config.layer_kinds), for a run with fewer layers than the
family's 11; the JSON's "layout" records the layers used (window, sparse and their total) beside the parameter
counts.
--step-targets (flow, with --loops N and no --loop-draw: the passes are P = N + 1, fixed) asks each pass for one
step: the next-token loss is taken after every pass, at the weights of --loop-losses, or equal weights
(ModelConfig.loop_losses of ones) without it, and pass t is scored at each answer's place against node min(t, k) of
the chain, k the hops the question asks, the last pass against the answer, node k. Every other place stays ignored (Pointers.steps,
forward's pass_targets). The run's JSON records it as step_targets.
--tag names the run's file apart from the others of the same width, streams and seed.

--observe-every N looks inside the model every N updates and once more at the end, on the averaged weights, with
the model's taps (wpt_observe) on the first OBSERVED sequences of the measure's seed, and writes one JSON line per
look to OUT/TASK-wWIDTH-rSTREAMS-sSEED[-TAG]-observe.jsonl: the update, whether the weights are the averaged ones,
the seconds the look took, and the summaries of wpt_observe's sets loops (per pass of the loop: the norm of what it
gives, what it changes of what it starts from and of the pass before, the opening of its gates), lens, residual and
gates, and for storage pass_lens (per pass: the next-token loss and accuracy the output head would give after it).
Flow reads that lens on its answers alone, as answers_by_pass: per pass, the accuracy and the mean cross-entropy
(nats) of the answers, overall and by hops, and from the second pass on the share of answers whose top-1 token
changed from the pass before (changed). A model that does not loop has one pass. Each pass also says which node of
the chain its answers name (node_share, node_share_by_hops): for each j from 0 to --hops, the share of answers equal
to n_j, the chain's j-th node (Pointers.chains), overall and by hops asked, so a pass that answers wrongly is told
apart: it names an earlier node of the chain (a step not yet taken, j below the hops asked) or something else (the
shares fall short of 1). At j = the hops asked, the share is the accuracy.

Flow's looks also say why the later passes do or do not chain hops. The chain of a question is the nodes its
answer goes through: n0 the start, then n1, n2, ... up to --hops after it (Pointers.chains), whatever hops it asks.
chain_probe asks whether the state the answer is read from holds them: on PROBED fresh sequences, at each answer's
place, the state before the loop's first pass (pass_in) and after each pass (pass_out; with --loop-streams every
stream side by side), a linear probe of each n_j (ridge regression on one-hot codes, the ridge chosen by two folds),
fit on the first half of the sequences and scored on the other: per state, its accuracy by j over every question
and over those whose hops reach j ("needed"), beside chance, 1 / --nodes. A node the probe finds after a pass but
the output head does not answer is computed but not read out; one it never finds is not computed.
chain_attention says where each attention layer looks from the answers' places, on the OBSERVED sequences: per
layer and per call (a looped layer's calls are its passes), the mean weight on the link of each hop of the chain
(hop h's link is "n(h-1) n(h) ,", its three places), on every link, on hop 1's link ("first") and on the link
whose source is n_p at call p ("next", the hop a pass p would add if the passes before it had added one each).
Two more read each layer, its input (the one its attention reads) and the output, at the answers' places, per call
(a looped layer's are its passes): answer_lens, what the output head would answer reading it (read_answers: the
accuracy and cross-entropy of the answers alone, where the lens set's every next token is mostly random links the
loss never reaches), and likeness, its mean cosine with the start's embedding and with the head's row of the answer:
whether the first layers turn the token into something else and the last ones make the answer's row.
layer_effect (wpt_observe.layer_effect, Transformer Layers as Painters, https://arxiv.org/abs/2407.09298) says which
layers a loop, shared weights or a cut could take: on the OBSERVED sequences, the answers' cross-entropy and accuracy,
overall and by hops ("by_group"), of the model unchanged and with each layer skipped and run twice (a looped layer
in every pass), and with its second run taken at the openings 0.25, 0.5 and 1 ("opened"), as a loop's gate takes a
part of it, with the best opening ("best"). It runs 1 + 4 x the layers passes, about 145 s on a CPU at width 64 with
11 layers where the rest of a look takes 4 to 20 s, so only the last look, on the averaged weights, reads it.

Writes OUT/TASK-wWIDTH-rSTREAMS-sSEED[-TAG].json: the settings, the parameter counts, the updates, tokens and wall
time, the final training loss, and the task's result. A line goes out every 10 updates, so the queue's silence
guard (scripts/run_queue.py) never mistakes a run for a hang.
"""

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import torch

from wic_utils.lines import say
from wpt_model import PARTS, WPT, ModelConfig
from wpt_model.config import LOOP_RULES, layer_kinds
from wpt_model.loop_halt import exits
from wpt_model.model import IGNORED
from wpt_model.taps import listening
from wpt_observe import layer_effect, observe
from wpt_training import Run, Strategy, load_step

WINDOW = 128  # tokens a training window holds: the family's first stage
# the cobaye family's 64-c20-lr008 row, its widths at d_model = width by the family's rule
OPTIMIZER = {"lr": 0.008, "beta2": 0.95, "momentum": 0.95, "weight_decay": 0.1, "schedule": "steps",
             "decay_from": 0.0, "warmup": 0.04, "vector_lr_factor": 1.0, "table_lr_factor": 5.0,
             "average_states": 10, "average_beta": 0.8, "neurons": True, "cautious": True, "radial": "keep"}
LAYOUT = {"window_layers": 2, "sparse_groups": 1, "sparse_layers": 5, "attention_heads": 1, "attention_head_dim": 128,
          "n_experts": 32, "top_k": 4, "hash_layers": 3, "engram_layers": (), "engram_order": 3, "engram_heads": 8,
          "engram_dim": 16, "engram_table_size": 50021, "tied_tables": True, "ttt": True,
          "parametrization": "complete"}
EVALUATED = 4096  # flow: the fresh sequences of the measure
EVALUATION_SEED = 2**31 - 1  # flow: their draw, which no run's seed reaches
OBSERVED = 256  # the sequences each look inside the model reads (--observe-every)
PROBED = 1024  # flow: the sequences of each look's chain probe, half to fit it, half to score it
PROBE_RIDGES = (1e-4, 1e-3, 1e-2, 1e-1)  # the chain probe's ridge strengths, per row and standardized feature
# the wpt_observe sets each look reads; flow reads the passes' output head on its answers instead of pass_lens,
# which runs the coda again for each pass the same way, on next tokens that are mostly random links
OBSERVED_SETS = {"storage": ("loops", "pass_lens", "lens", "residual", "gates"),
                 "flow": ("loops", "lens", "residual", "gates")}


def config(width, streams, vocab_size, layout=None, loop=None, groups=None):
    """The model: the family's layout (or `layout`) at this width, with Multi-Gate Residuals over `streams`
    streams, 0 for the reference's Attention Residuals, looping by `loop`, ModelConfig's loops and rules of the
    loop ({} or None: no loop), its Attention Residuals in `groups` groups (None: the full form)."""
    layout = dict(LAYOUT if layout is None else layout)
    shape = {"d_model": width, "expert_width": width // 2, "latent_width": width // 2, "shared_width": width}
    layers = len(layer_kinds(layout["window_layers"], layout["sparse_groups"], layout["sparse_layers"]))
    # every sublayer its own source by default: Attention Residuals' full form, which Multi-Gate Residuals require
    return ModelConfig(vocab_size=vocab_size, block_size=WINDOW, residual_groups=groups or 2 * layers,
                       residual_streams=streams, **{**shape, **layout, **(loop or {})})


def schedule_updates(schedule, steps):
    """The (passes, updates) pairs of the shares schedule = ((passes, share), ...) of steps updates: each pair's
    updates are those between the rounded cumulative shares; a pair left with none is dropped. ValueError when the
    shares do not sum to 1 or a number is out of range."""
    if not schedule or any(passes < 1 or share <= 0 for passes, share in schedule):
        raise ValueError("a pass schedule is passes (at least 1) and share (above 0) pairs, at least one")
    if abs(sum(share for _, share in schedule) - 1) > 1e-9:
        raise ValueError(f"the shares of a pass schedule sum to 1, not {sum(share for _, share in schedule)}")
    pairs, done, total = [], 0, 0.0
    for passes, share in schedule:
        total += share
        until = steps if total > 1 - 1e-9 else round(total * steps)
        if until > done:
            pairs.append((passes, until - done))
        done = until
    return tuple(pairs)


def measure_flow_at(model, task, device, loops):
    """measure_flow at each number of extra passes in loops (each at least 1), the model's weights unchanged:
    {loops: result}, or {loops: None} for a number the model's parts cannot take (a part of its own per pass)."""
    found = {}
    for n in loops:
        try:
            other = WPT(dataclasses.replace(model.config, loops=n)).to(device)
            other.load_state_dict(model.state_dict())
        except (ValueError, RuntimeError) as error:
            say(f"--eval-loops {n}: " + str(error).splitlines()[0])
            found[str(n)] = None
            continue
        found[str(n)] = measure_flow(other.eval(), task, device)
    return found


class Biographies:
    """The storage task (the module's docstring). Token ids: 0 start, 1 end, then the 3 wordings of each
    clause's relation word, the first names, the last names, and each attribute's values."""

    ATTRIBUTES = (("birth_month", 12), ("birth_day", 28), ("birth_year", 100), ("birth_city", 200),
                  ("university", 300), ("major", 100), ("employer", 263))
    CLAUSES = ((0, 1, 2), (3,), (4,), (5,), (6,))  # the attributes each clause states, after its relation word
    WORDINGS, FIRST, LAST = 3, 512, 512
    START, END, RELATIONS = 0, 1, 2
    LENGTH = 3 + sum(1 + len(c) for c in CLAUSES) + 1  # 16 tokens a biography
    PER_WINDOW = WINDOW // LENGTH

    def __init__(self, people, seed=0):
        if not 0 < people <= self.FIRST * self.LAST:
            raise ValueError(f"--people {people}: from 1 to {self.FIRST * self.LAST:,}, one distinct name each")
        self.people = people
        self.first_names = self.RELATIONS + len(self.CLAUSES) * self.WORDINGS
        self.last_names = self.first_names + self.FIRST
        sizes = [size for _, size in self.ATTRIBUTES]
        self.value_ids = torch.tensor([self.last_names + self.LAST + sum(sizes[:a]) for a in range(len(sizes))])
        self.vocab_size = self.last_names + self.LAST + sum(sizes)
        draw = torch.Generator().manual_seed(seed)
        names = torch.randperm(self.FIRST * self.LAST, generator=draw)[:people]
        self.first, self.last = names // self.LAST, names % self.LAST
        self.values = torch.stack([torch.randint(size, (people,), generator=draw) for size in sizes], 1)

    @property
    def bits_per_person(self):
        return sum(math.log2(size) for _, size in self.ATTRIBUTES)

    def bios(self, who, wordings, orders):
        """(n, LENGTH) biographies of the people `who` (n,), each clause c in wording wordings[:, c] and at the
        place of c in orders (n, clauses), a permutation of the clauses; and (n, attributes) the place of each
        attribute's value."""
        n, lengths = len(who), torch.tensor([1 + len(c) for c in self.CLAUSES])
        out = torch.empty(n, self.LENGTH, dtype=torch.long)
        out[:, 0], out[:, -1] = self.START, self.END
        out[:, 1], out[:, 2] = self.first_names + self.first[who], self.last_names + self.last[who]
        slotted = lengths[orders]  # (n, clauses): the length of the clause in each slot
        starts = 3 + slotted.cumsum(1) - slotted
        start_of = torch.empty_like(starts).scatter_(1, orders, starts)  # (n, clauses): where each clause starts
        rows, places = torch.arange(n), torch.empty(n, len(self.ATTRIBUTES), dtype=torch.long)
        for c, attributes in enumerate(self.CLAUSES):
            out[rows, start_of[:, c]] = self.RELATIONS + c * self.WORDINGS + wordings[:, c]
            for i, a in enumerate(attributes):
                places[:, a] = start_of[:, c] + 1 + i
                out[rows, places[:, a]] = self.value_ids[a] + self.values[who, a]
        return out, places

    def batch(self, rows, draw):
        """Training windows (rows, WINDOW) of PER_WINDOW biographies of people drawn at random, each in an order
        and wordings of its own, and their targets: the next token everywhere."""
        n, clauses = rows * self.PER_WINDOW, len(self.CLAUSES)
        who = torch.randint(self.people, (n,), generator=draw)
        wordings = torch.randint(self.WORDINGS, (n, clauses), generator=draw)
        orders = torch.rand(n, clauses, generator=draw).argsort(1)
        windows = self.bios(who, wordings, orders)[0].view(rows, -1)
        return windows[:, :-1], windows[:, 1:]

    def canonical(self):
        """Every person's biography once, in the clauses' own order and their first wordings, and the places
        of the values."""
        n, clauses = self.people, len(self.CLAUSES)
        return self.bios(torch.arange(n), torch.zeros(n, clauses, dtype=torch.long),
                         torch.arange(clauses).expand(n, clauses))


def bits_stored(cross_entropy, people, domains):
    """The paper's estimate of the bits a model holds of each attribute: people x log2(domain) less the
    attribute's cross-entropy in bits summed over the people, at least 0."""
    return [max(0.0, people * math.log2(size) - summed) for summed, size in zip(cross_entropy, domains)]


class Pointers:
    """The flow task (the module's docstring). Token ids: 0 start, 1 the links' separator, 2 the question
    mark, then a token for each number of hops from 1, then the nodes."""

    START, SEPARATOR, QUESTION, HOPS = 0, 1, 2, 3

    def __init__(self, nodes=64, length=32, queries=4, hops=6):
        if not hops < length <= nodes:
            raise ValueError(f"--hops {hops}, --length {length}, --nodes {nodes}: hops below the cycle's length, "
                             "which takes at most the nodes")
        self.nodes, self.length, self.queries, self.hops = nodes, length, queries, hops
        self.node_ids = self.HOPS + hops
        self.vocab_size = self.node_ids + nodes
        self.sequence = 1 + 3 * length + 4 * queries
        self.answers = torch.tensor([1 + 3 * length + 4 * q + 3 for q in range(queries)])  # the answers' places

    def draw(self, rows, draw, limit=None):
        """(rows, sequence) sequences, and (rows, queries) the hops each question asks, drawn from 1 to limit (the
        curriculum's; default every hop count, --hops)."""
        L, Q = self.length, self.queries
        cycle = torch.rand(rows, self.nodes, generator=draw).argsort(1)[:, :L]  # the cycle's nodes, in its order
        listed = torch.rand(rows, L, generator=draw).argsort(1)  # the order the links are listed in
        source, target = cycle.gather(1, listed), cycle.gather(1, (listed + 1) % L)
        links = torch.stack([self.node_ids + source, self.node_ids + target,
                             torch.full_like(source, self.SEPARATOR)], 2).view(rows, -1)
        start = torch.randint(L, (rows, Q), generator=draw)
        hops = torch.randint(1, (limit or self.hops) + 1, (rows, Q), generator=draw)
        questions = torch.stack([torch.full_like(start, self.QUESTION), self.HOPS + hops - 1,
                                 self.node_ids + cycle.gather(1, start),
                                 self.node_ids + cycle.gather(1, (start + hops) % L)], 2).view(rows, -1)
        return torch.cat([torch.full((rows, 1), self.START), links, questions], 1), hops

    def chains(self, sequences):
        """What each question's answer goes through, read from its sequence's links: (rows, queries, hops + 1)
        the nodes' tokens, the start then the node 1, 2, ..., hops after it, and (rows, queries, hops) the place
        of the link each hop follows (its source's; its target and separator are the two places after)."""
        rows, places = len(sequences), 1 + 3 * torch.arange(self.length)
        sources, targets = sequences[:, places], sequences[:, places + 1]
        following = torch.zeros(rows, self.vocab_size, dtype=torch.long).scatter_(1, sources, targets)
        listed = torch.zeros(rows, self.vocab_size, dtype=torch.long).scatter_(1, sources, places.expand(rows, -1))
        nodes = [sequences[:, self.answers - 1]]
        for _ in range(self.hops):
            nodes.append(following.gather(1, nodes[-1]))
        chain = torch.stack(nodes, 2)
        return chain, listed.gather(1, chain[..., :-1].flatten(1)).view(rows, self.queries, self.hops)

    def batch(self, rows, draw, limit=None):
        """Training sequences and their targets: the answers alone, asking at most limit hops (default --hops)."""
        sequences, _ = self.draw(rows, draw, limit)
        x, y = sequences[:, :-1], torch.full((rows, self.sequence - 1), IGNORED)
        y[:, self.answers - 1] = sequences[:, self.answers]
        return x, y

    def steps(self, x, passes):
        """The step targets of the windows x (batch's): (passes, rows, sequence - 1), each pass's targets at the
        answers' places, the others IGNORED. A question asking k hops has pass t (from 1) read node min(t, k) of its
        chain (chains), the pass before the last asking for the first hops one by one, and the last pass the answer,
        node k."""
        chain, _ = self.chains(x)
        asked = x[:, self.answers - 2] - self.HOPS + 1  # the question's hops, (rows, queries)
        found = torch.full((passes,) + x.shape, IGNORED)
        for t in range(1, passes + 1):
            node = asked if t == passes else asked.clamp(max=t)
            found[t - 1][:, self.answers - 1] = chain.gather(2, node[..., None])[..., 0]
        return found


def hops_limit(update, hops, curriculum):
    """The most hops a training question may ask at this update (from 1) under --curriculum (the module's
    docstring); 0 or None: every hop count, hops."""
    return hops if not curriculum else min(hops, 1 + (update - 1) * hops // curriculum)


def counts(model, reached):
    """Parameter counts: every one, those the loss reaches, the vocabulary table, and the body (reached, less
    the table)."""
    table = model._head_table()
    every = sum(p.numel() for p in model.parameters())
    trained = sum(p.numel() for p in model.parameters() if id(p) in reached)
    return {"all": every, "trained": trained, "table": table.numel(), "body": trained - table.numel()}


@torch.no_grad()
def measure_storage(model, task, device, batch=4096):
    bios, places = task.canonical()
    summed = torch.zeros(len(task.ATTRIBUTES), dtype=torch.float64)
    right = torch.zeros(len(task.ATTRIBUTES), dtype=torch.long)
    for at in range(0, task.people, batch):
        tokens, where = bios[at:at + batch].to(device), places[at:at + batch].to(device)
        scores = model(tokens[:, :-1]).float().log_softmax(-1)  # place p scores the token at p + 1
        rows = torch.arange(len(tokens), device=device)[:, None]
        values = tokens.gather(1, where)
        summed += -scores[rows, where - 1].gather(2, values[..., None])[..., 0].double().sum(0).cpu() / math.log(2)
        right += (scores[rows, where - 1].argmax(-1) == values).sum(0).cpu()
    domains = [size for _, size in task.ATTRIBUTES]
    stored = bits_stored(summed.tolist(), task.people, domains)
    attributes = {name: {"domain": size, "accuracy": right[a].item() / task.people,
                         "cross_entropy_bits": summed[a].item() / task.people, "bits_stored": stored[a]}
                  for a, (name, size) in enumerate(task.ATTRIBUTES)}
    return {"bits_stored": sum(stored), "bits_present": task.people * task.bits_per_person, "attributes": attributes}


@torch.no_grad()
def measure_flow(model, task, device, batch=1024):
    sequences, hops = task.draw(EVALUATED, torch.Generator().manual_seed(EVALUATION_SEED))
    right = torch.zeros(task.hops, dtype=torch.long)
    asked = torch.bincount(hops.flatten() - 1, minlength=task.hops)
    for at in range(0, EVALUATED, batch):
        tokens = sequences[at:at + batch].to(device)
        guessed = model(tokens[:, :-1])[:, task.answers.to(device) - 1].argmax(-1).cpu()
        hit = guessed == sequences[at:at + batch, task.answers]
        right += torch.bincount((hops[at:at + batch] - 1)[hit], minlength=task.hops)
    return {"accuracy_by_hops": {str(k + 1): right[k].item() / max(1, asked[k].item()) for k in range(task.hops)},
            "questions_by_hops": {str(k + 1): asked[k].item() for k in range(task.hops)},
            "chance": 1 / (task.length - 1)}


@torch.no_grad()
def heard_in(model, sequences, device, *patterns):
    """The model's taps that match patterns (taps.listening) on sequences less their last token, in eval mode."""
    was = model.training
    model.eval()
    try:
        with listening(model, *patterns) as heard:
            model(sequences[:, :-1].to(device))
    finally:
        model.train(was)
    return heard


@torch.no_grad()
def answer_scores(model, task, state):
    """The output head's scores (B, questions, vocab), in float, reading state (B, T, D) through the final norm at
    the answers' places."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=state.is_cuda):
        return model.scores(model.final_norm(state[:, task.answers.to(state.device) - 1])).float()


def by_hops(task, hops, values):
    """The mean of values (one per question, flattened) over every question asked k hops, {str(k): mean}."""
    asked = (hops - 1).flatten().to(values.device)
    counted = torch.bincount(asked, minlength=task.hops).clamp(min=1)
    means = torch.bincount(asked, values, task.hops) / counted
    return {str(k + 1): mean for k, mean in enumerate(means.tolist())}


@torch.no_grad()
def read_answers(model, task, state, sequences, hops, scores=None):
    """What the output head would answer reading state (B, T, D) through the final norm at the answers' places:
    the accuracy and the mean cross-entropy (nats) of the answers, over every question and by hops. scores:
    answer_scores of state, when already computed."""
    answers = sequences[:, task.answers].to(state.device)
    scores = answer_scores(model, task, state) if scores is None else scores
    losses = torch.nn.functional.cross_entropy(scores.flatten(0, 1), answers.flatten(), reduction="none").double()
    hit = (scores.argmax(-1) == answers).flatten().double()
    return {"accuracy": hit.mean().item(), "loss": losses.mean().item(), "accuracy_by_hops": by_hops(task, hops, hit),
            "loss_by_hops": by_hops(task, hops, losses)}


def chain_nodes(task, guesses, chain, hops):
    """Which node of each question's chain the answers name: (guesses, chain) the top-1 tokens (B, questions) and
    the chains' tokens (B, questions, hops + 1) of Pointers.chains. node_share: {str(j): the share of answers equal
    to n_j}, and node_share_by_hops: {str(j): {str(k): that share over the questions asking k hops}}, for j = 0 to
    --hops. The nodes of a chain are distinct, so the shares add to at most 1; at j = k, the accuracy."""
    named = (guesses.cpu()[..., None] == chain).double().flatten(0, 1)  # (questions, hops + 1)
    return {"node_share": {str(j): named[:, j].mean().item() for j in range(task.hops + 1)},
            "node_share_by_hops": {str(j): by_hops(task, hops, named[:, j]) for j in range(task.hops + 1)}}


def answers_by_pass(model, task, heard, sequences, hops):
    """Per pass of the loop, in order, what the output head would answer after it (the model's tap pass_read,
    heard on sequences): read_answers of each, and from the second pass on, changed: the share of answers whose
    top-1 token differs from the pass before's, over every question and by hops (changed_by_hops). A pass that
    lowers the loss and changes no top-1 refines what the pass before chose; one that changes neither is idle. Each
    also says which node of the chain its answers name (chain_nodes)."""
    chain = task.chains(sequences)[0]
    found, before = [], None
    for read in heard["pass_read"]:
        scores = answer_scores(model, task, read)
        answered = read_answers(model, task, read, sequences, hops, scores)
        guesses = scores.argmax(-1)
        answered.update(chain_nodes(task, guesses, chain, hops))
        if before is not None:
            changed = (guesses != before).flatten().double()
            answered["changed"] = changed.mean().item()
            answered["changed_by_hops"] = by_hops(task, hops, changed)
        found.append(answered)
        before = guesses
    return found


def answers_by_layer_effect(model, task, sequences, hops, device):
    """wpt_observe.layer_effect on sequences less their last token, read at the answers alone, grouped by hops."""
    windows = sequences[:, :-1]
    places = task.answers - 1
    targets = torch.full_like(windows, IGNORED)
    targets[:, places] = sequences[:, task.answers]
    groups = torch.zeros_like(windows)
    groups[:, places] = hops
    return layer_effect(model, windows.to(device), targets, groups)


def by_layer(model, task, heard, sequences, hops):
    """(answer_lens, likeness) of each layer's input (its tap hidden, the input its attention reads) and of the
    output (the model's tap hidden, what the final norm reads), at the answers' places, each {name: one per call,
    in order}: a looped layer's calls are its passes. answer_lens: read_answers of the state. likeness: the mean
    cosine of the state with the embedding of the token at its place (the start) and with the output head's row
    of the right answer. heard: the taps hidden, heard on sequences."""
    places = task.answers - 1
    device = model.head.weight.device
    with torch.no_grad():
        embedded = model._embed(sequences[:, places].to(device)).float()
        rows = model.head.weight[sequences[:, task.answers].to(device)].float()
    lens, likeness = {}, {}
    for full, calls in heard.items():
        if full.rpartition(".")[2] != "hidden":
            continue
        name = full.removesuffix(".hidden") if full != "hidden" else "output"
        lens[name] = [read_answers(model, task, state, sequences, hops) for state in calls]
        likeness[name] = [{"embedding": torch.cosine_similarity(state[:, places].float(), embedded, -1).mean().item(),
                           "answer": torch.cosine_similarity(state[:, places].float(), rows, -1).mean().item()}
                          for state in calls]
    return lens, likeness


def probe_guesses(x, labels, classes, scored):
    """A linear probe's guesses (an index for each row of scored) of each column of labels (rows, columns),
    integers below classes: ridge regression of their one-hot codes on x (rows, features) standardized, the
    ridge's strength chosen for each column among PROBE_RIDGES by two folds of the rows."""
    mean, spread = x.mean(0), x.std(0).clamp(min=1e-6)
    x, scored = (x - mean) / spread, (scored - mean) / spread
    x, scored = torch.cat([x, torch.ones(len(x), 1)], 1).double(), torch.cat([scored, torch.ones(len(scored), 1)], 1)
    codes = torch.nn.functional.one_hot(labels, classes).double().flatten(1)  # (rows, columns x classes)

    def fit(rows, ridge):
        a = x[rows].T @ x[rows]
        a.diagonal().add_(ridge * len(rows))
        return torch.linalg.solve(a, x[rows].T @ codes[rows])

    def guessed(weights, at):
        return (at @ weights).view(len(at), labels.shape[1], classes).argmax(-1)

    folds = torch.arange(len(x)) % 2 == 0
    right = torch.stack([sum((guessed(fit(rows, ridge), x[~rows]) == labels[~rows]).sum(0)
                             for rows in (folds, ~folds)) for ridge in PROBE_RIDGES])  # (ridges, columns)
    best = right.argmax(0)
    every = torch.arange(len(x))
    found = torch.stack([guessed(fit(every, ridge), scored.double()) for ridge in PROBE_RIDGES])
    return found.gather(0, best.expand(len(scored), -1)[None])[0]


@torch.no_grad()
def chain_probe(model, task, sequences, hops, device):
    """Whether the state the answer is read from holds each node of its chain (the module's docstring): per
    state, before the loop's first pass then after each pass, the accuracy of a linear probe of node j at the
    answers' places, fit on the first half of sequences and scored on the other half, over every question and
    over those whose hops reach j."""
    heard = heard_in(model, sequences, device, "pass_in", "pass_out")
    chain, _ = task.chains(sequences)
    labels = (chain - task.node_ids).flatten(0, 1)  # (questions, hops + 1)
    reach = hops.flatten()
    fitted = len(sequences) // 2 * task.queries
    states = heard["pass_in"][:1] + heard["pass_out"]
    found = []
    for state in states:
        at = state[..., task.answers.to(state.device) - 1, :].float().cpu()
        if at.dim() == 4:  # loop_streams: every stream side by side, which holds whatever a pool reads of them
            at = at.permute(1, 2, 0, 3).flatten(2)
        at = at.flatten(0, 1)
        guesses = probe_guesses(at[:fitted], labels[:fitted], task.nodes, at[fitted:])
        hit = guesses == labels[fitted:]
        needed = reach[fitted:, None] >= torch.arange(task.hops + 1)
        found.append({"accuracy": {str(j): hit[:, j].double().mean().item() for j in range(task.hops + 1)},
                      "needed": {str(j): (hit[:, j] & needed[:, j]).sum().item() / max(1, needed[:, j].sum().item())
                                 for j in range(task.hops + 1)}})
    return {"sequences": len(sequences), "scored": len(labels) - fitted, "features": at.shape[1],
            "chance": 1 / task.nodes, "states": found}


def halting_by_hops(task, heard, hops):
    """What the loop's router decided (the model's tap pass_halt, heard on sequences): at the answers' places,
    "passes", the expected number of passes sum_p p x p_exit(p) overall and by hops asked, and "exit", each pass's
    mean exit probability by hops (a list over the passes of {hops: mean}); "everywhere", the expected number of
    passes over every place of the sequences."""
    exit_at = exits(heard["pass_halt"]).cpu()  # (passes, B, T)
    expected = (torch.arange(1, len(exit_at) + 1)[:, None, None] * exit_at).sum(0)  # (B, T)
    at = expected[:, task.answers - 1]  # (B, questions)
    return {"passes": {"overall": at.mean().item(), "by_hops": by_hops(task, hops, at.flatten())},
            "exit": [by_hops(task, hops, one[:, task.answers - 1].flatten()) for one in exit_at],
            "everywhere": expected.mean().item()}


def chain_attention(task, heard, sequences):
    """Where each attention layer looks from the answers' places (the module's docstring): per
    layer, per call in order (a looped layer's are its passes), the mean weight, over its heads and the
    questions, on the links of each hop of the chain (its three places), on every link, on the first hop's link
    and, at call p from 1, on the link whose source is n_p (None past the chain). heard: the attention layers'
    taps weights, heard on sequences."""
    _, places = task.chains(sequences)
    links = (places[..., None] + torch.arange(3)).flatten(2)  # (rows, queries, hops x 3)
    every = 1 + torch.arange(3 * task.length)
    found = {}
    for full, calls in heard.items():
        if not full.endswith(".attention.weights"):
            continue
        layer = []
        for number, weights in enumerate(calls):
            at = weights[:, task.answers.to(weights.device) - 1, :, -weights.shape[1]:]  # the pass's tokens' rows
            at = at.float().mean(2).cpu()  # (rows, queries, tokens)
            by_hop = at.gather(2, links).view(*links.shape[:2], task.hops, 3).sum(-1).mean((0, 1))
            layer.append({"hops": {str(h + 1): mass for h, mass in enumerate(by_hop.tolist())},
                          "links": at[..., every].sum(-1).mean().item(), "first": by_hop[0].item(),
                          "next": by_hop[number + 1].item() if number + 1 < task.hops else None})
        found[full.removesuffix(".weights")] = layer
    return {"sequences": len(sequences), "layers": found}


def look(model, task, device, update, averaged):
    """One look inside the model (--observe-every, the module's docstring): its JSON line, as a dict."""
    started = time.monotonic()
    draw = torch.Generator().manual_seed(EVALUATION_SEED)
    if isinstance(task, Pointers):
        sequences, hops = task.draw(OBSERVED, draw)
        windows = sequences[:, :-1]
    else:
        windows = task.batch(OBSERVED, draw)[0]
    sets = OBSERVED_SETS["flow" if isinstance(task, Pointers) else "storage"]
    found = {"update": update, "averaged": averaged, "sets": observe(model, windows.to(device), sets)}
    if isinstance(task, Pointers):
        heard = heard_in(model, sequences, device, "pass_read", "*hidden", "*.attention.weights", "pass_halt")
        found["answers_by_pass"] = answers_by_pass(model, task, heard, sequences, hops)
        found["chain_attention"] = chain_attention(task, heard, sequences)
        if model.config.loop_halt:
            found["loop_halt"] = halting_by_hops(task, heard, hops)
        found["answer_lens"], found["likeness"] = by_layer(model, task, heard, sequences, hops)
        del heard
        if averaged:  # 1 + 4 x the layers passes, several times the rest of a look: the last look alone
            found["layer_effect"] = answers_by_layer_effect(model, task, sequences, hops, device)
        probed, reached = task.draw(PROBED, torch.Generator().manual_seed(EVALUATION_SEED))
        found["chain_probe"] = chain_probe(model, task, probed, reached, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    found["seconds"] = time.monotonic() - started
    say(f"observed at update {update}{' (averaged)' if averaged else ''} in {found['seconds']:.2f} s")
    return found


def train(task_name, width, streams, seed, steps, out, rows=1024, micro=256, people=50000, nodes=64, length=32,
          queries=4, hops=6, compile=False, layout=None, device=None, loop=None, groups=None, eval_loops=(), tag="",
          observe_every=0, curriculum=0, step_targets=False, pass_schedule=None):
    """Train one model and write its JSON (the module's docstring); returns what it wrote. step_targets: flow's,
    each pass of the loop scored against its own target (Pointers.steps); the loop's passes are fixed and weigh
    alike (or as the loop's loop_losses say). pass_schedule: ((passes, share), ...), the module's docstring."""
    if step_targets and (task_name != "flow" or not (loop or {}).get("loops") or (loop or {}).get("loop_draw")):
        raise ValueError("step targets are flow's, with a loop of a fixed number of passes (--loops, no --loop-draw)")
    pairs = None
    if pass_schedule:
        loop = dict(loop or {})
        if step_targets or loop.get("loop_draw") or loop.get("loop_losses"):
            raise ValueError("a pass schedule goes with no --loop-draw, --loop-losses or --step-targets: each needs "
                             "a fixed or drawn number of passes")
        if not loop.get("loops") or any(passes > loop["loops"] + 1 for passes, _ in pass_schedule):
            raise ValueError("a pass schedule needs --loops, and each of its passes is at most --loops + 1")
        pairs = schedule_updates(pass_schedule, steps)
        loop["loop_schedule"] = pairs
    started = time.monotonic()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    task = (Biographies(people) if task_name == "storage" else Pointers(nodes, length, queries, hops))
    torch.manual_seed(seed)
    model = WPT(config(width, streams, task.vocab_size, layout, loop, groups)).to(device)
    layout = {key: model.config.__dict__[key] for key in ("window_layers", "sparse_groups", "sparse_layers")}
    layout["layers"] = model.config.n_layer
    if compile:
        model.compile_training(True)
    strategy, draw = Strategy(device), torch.Generator().manual_seed(seed)
    tokens_per_update = rows * task.batch(1, torch.Generator())[0].shape[1]
    # read-text's step only for its optimizer: its windows and loss are this script's
    step = load_step({"step": "read-text", "optimizer": {"name": "by-part", "settings": OPTIMIZER},
                      "settings": {"stages": [{"block_size": WINDOW, "share": 1}], "tokens_per_update": rows * WINDOW,
                                   "prefix_tokens": steps * tokens_per_update}}, PARTS)
    optimizer = step.start_optimizer(model, Run(tokens=steps * tokens_per_update, parameters=1, steps=steps,
                                                log=say))
    say(f"{task_name}: width {width}, residual_streams {streams}, loop {loop or {}}, seed {seed}, {steps} updates "
        f"of {rows} rows ({tokens_per_update:,} tokens), on {device}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{task_name}-w{width}-r{streams}-s{seed}{'-' + tag if tag else ''}"
    looks = (out / f"{stem}-observe.jsonl").open("w", encoding="utf-8", newline="\n") if observe_every else None

    def write_look(update, averaged):
        looks.write(json.dumps(look(model, task, device, update, averaged)) + "\n")
        looks.flush()

    reached, loss, trained_from = set(), float("nan"), time.monotonic()
    model.train()
    for update in range(1, steps + 1):
        x, y = task.batch(rows, draw, hops_limit(update, hops, curriculum)) if curriculum else task.batch(rows, draw)
        targets = (y != IGNORED).sum().item()
        loss = 0.0
        per_pass = task.steps(x, model.config.loops + 1) if step_targets else None
        for at in range(0, rows, micro):
            summed = model(x[at:at + micro].to(device), targets=(y[at:at + micro].to(device),),
                           pass_targets=None if per_pass is None else per_pass[:, at:at + micro].to(device))  # summed
            (summed / targets).backward()
            loss += summed.item() / targets
        if not reached:
            reached = {id(p) for p in model.parameters() if p.grad is not None}
        if hasattr(model, "before_update"):
            model.before_update()
        optimizer.before_update(update)
        optimizer.optimizer.step()
        optimizer.optimizer.zero_grad(set_to_none=True)
        model.after_update(strategy.reduce)
        optimizer.after_update(update, strategy.reduce)
        if observe_every and update % observe_every == 0:
            write_look(update, False)
        if update % 10 == 0 or update == steps:
            spent = time.monotonic() - trained_from
            say(f"update {update}/{steps}: loss {loss:.4f}, {update * tokens_per_update / spent:,.0f} tokens/s, "
                f"{spent:.0f} s, about {spent / update * (steps - update):.0f} s left")
    train_seconds = time.monotonic() - trained_from
    kept = optimizer.kept()
    if kept is not None:  # the average of the last states, as wpt train keeps it
        model.load_state_dict(kept)
    if looks is not None:
        write_look(steps, kept is not None)
        looks.close()
    model.eval()
    if task_name == "storage":
        result = measure_storage(model, task, device)
        parameters = counts(model, reached)
        result["bits_per_parameter"] = {key: result["bits_stored"] / parameters[key] for key in ("trained", "body")}
        result["exposures_per_person"] = steps * rows * task.PER_WINDOW / people
        settings = {"people": people}
    else:
        result = measure_flow(model, task, device)
        if eval_loops:
            result["by_loops"] = measure_flow_at(model, task, device, eval_loops)
        parameters = counts(model, reached)
        settings = {"nodes": nodes, "length": length, "queries": queries, "hops": hops}
    found = {"task": task_name, "width": width, "residual_streams": streams, "seed": seed, "steps": steps,
             "layout": layout, "curriculum": curriculum,
             "loop": {key: list(value) if isinstance(value, tuple) else value for key, value in (loop or {}).items()},
             "residual_groups": model.config.residual_groups, "step_targets": step_targets, "tag": tag,
             "pass_schedule": None if pairs is None else {"shares": [list(pair) for pair in pass_schedule],
                                                          "updates": [list(pair) for pair in pairs]},
             "rows": rows, "tokens_per_update": tokens_per_update, "tokens": steps * tokens_per_update,
             "task_settings": settings, "vocab_size": task.vocab_size, "parameters": parameters,
             "optimizer": OPTIMIZER, "compiled": compile, "device": str(device),
             "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
             "torch": torch.__version__, "final_train_loss": loss, "train_seconds": train_seconds,
             "tokens_per_second": steps * tokens_per_update / train_seconds,
             "wall_seconds": time.monotonic() - started, "result": result}
    path = out / f"{stem}.json"
    path.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8", newline="\n")
    say(f"wrote {path}: {json.dumps(result)}")
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", choices=("storage", "flow"))
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--streams", type=int, required=True,
                        help="0: Attention Residuals, the reference; 2 or more: Multi-Gate Residuals' streams")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True, help="updates")
    parser.add_argument("--out", default="runs/research/storage-flow")
    parser.add_argument("--rows", type=int, default=1024, help="windows per update")
    parser.add_argument("--micro", type=int, default=256, help="windows per forward and backward pass")
    parser.add_argument("--people", type=int, default=50000)
    parser.add_argument("--nodes", type=int, default=64)
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--queries", type=int, default=4)
    parser.add_argument("--hops", type=int, default=6)
    parser.add_argument("--compile", action="store_true", help="the training passes through torch.compile")
    parser.add_argument("--device", help="cuda when there is one, else cpu")
    parser.add_argument("--loops", type=int, default=0, help="extra passes of the loop; 0: no loop")
    parser.add_argument("--loop-from", type=int, default=0, help="layers run once before the loop")
    parser.add_argument("--loop-layers", type=int, default=0, help="layers the loop runs; 0: every layer")
    parser.add_argument("--residual-groups", type=int, help="groups of Attention Residuals; default the full form")
    parser.add_argument("--loop-message", type=int, default=0, help="the pass message's gate bottleneck; 0: none")
    parser.add_argument("--loop-reads", type=int, default=0, help="each looped sublayer's gate bottleneck; 0: none")
    parser.add_argument("--loop-blocks", action="store_true", help="the readers read the pass before's block sums")
    parser.add_argument("--loop-normed", action="store_true", help="what a gate reads RMS-normalized")
    parser.add_argument("--loop-history", action="store_true", help="the readers mix the block sums of every earlier "
                        "pass, not the pass before's alone (needs --loop-blocks; InfiLoop)")
    parser.add_argument("--loop-anchor", action="store_true", help="every pass from h0 normalized, one gate (FERN)")
    parser.add_argument("--loop-own-mix", action="store_true", help="each later pass its own residual sums")
    parser.add_argument("--loop-streams", action="store_true",
                        help="multi-gate streams handed whole from the prelude to each pass and to the coda")
    parser.add_argument("--loop-draw", help="weights of 1, 2, ... passes drawn per update in training, e.g. 1,1,4,1,1")
    parser.add_argument("--loop-losses", help="a loss on every pass's output, one weight per pass, e.g. 1,1,2")
    parser.add_argument("--loop-halt", action="store_true", help="each token's router decides after each pass whether "
                        "it goes on; the layers after the loop read the passes' mixture (needs --loops)")
    parser.add_argument("--loop-halt-weight", type=float, default=LOOP_RULES["loop_halt_weight"],
                        help="the weight of the halting's KL to its prior, summed over tokens")
    parser.add_argument("--loop-halt-prior", type=float, default=LOOP_RULES["loop_halt_prior"],
                        help="the prior's probability of stopping after each pass")
    parser.add_argument("--curriculum", type=int, default=0,
                        help="flow: the updates over which the most hops a training question asks rises to --hops")
    parser.add_argument("--window-layers", type=int, help="window layers on each side of the first exact layer")
    parser.add_argument("--sparse-layers", type=int, help="sparse layers after the second half's exact layer")
    parser.add_argument("--pass-schedule", help="P1:S1,P2:S2,...: P passes for a share S of the updates, in order, "
                        "the shares summing to 1, e.g. 1:0.5,3:0.5")
    parser.add_argument("--step-targets", action="store_true",
                        help="flow: with --loops, each pass scored against its own target, the node min(pass, hops) "
                        "of the chain and the last pass the answer; the loss of every pass weighs the same")
    parser.add_argument("--eval-loops", default="", help="flow: extra passes (from 1) to measure again at, e.g. 1,2,4,6")
    parser.add_argument("--tag", default="", help="a name the output file adds")
    parser.add_argument("--observe-every", type=int, default=0,
                        help="look inside the model every N updates and at the end (OUT/...-observe.jsonl); 0: never")
    a = parser.parse_args(argv)
    loop = loop_settings(a)
    if a.step_targets:
        if a.task != "flow" or not a.loops or a.loop_draw:
            parser.error("--step-targets scores each pass of a flow loop: it needs --loops and a fixed number of "
                         "passes, so no --loop-draw")
        loop.setdefault("loop_losses", (1.0,) * (a.loops + 1))  # equal weights unless --loop-losses gives them
    if a.step_targets and a.loop_halt:
        parser.error("--step-targets scores each pass of the loop apart, and --loop-halt mixes them into one output")
    schedule = None
    if a.pass_schedule:
        if a.loop_draw or a.loop_losses or a.step_targets:
            parser.error("--pass-schedule gives the passes of each update: leave out --loop-draw, --loop-losses and "
                         "--step-targets, each of which needs a fixed or drawn number")
        try:
            schedule = tuple((int(p), float(s)) for p, s in (pair.split(":") for pair in a.pass_schedule.split(",")))
            schedule_updates(schedule, a.steps)
        except ValueError as error:
            parser.error(f"--pass-schedule P1:S1,P2:S2,...: {error}")
        if not a.loops or any(passes > a.loops + 1 for passes, _ in schedule):
            parser.error("--pass-schedule needs --loops, and each of its passes is at most --loops + 1")
    eval_loops = tuple(int(n) for n in a.eval_loops.split(",") if n)
    if any(n < 1 for n in eval_loops) or (eval_loops and not a.loops):
        parser.error("--eval-loops measures a looping model at other numbers of extra passes, each at least 1")
    if a.curriculum < 0 or (a.curriculum and a.task != "flow"):
        parser.error("--curriculum is the updates, at least 1, over which a flow task's hops rise")
    layout = {**LAYOUT, **{key: value for key, value in (("window_layers", a.window_layers),
                                                         ("sparse_layers", a.sparse_layers)) if value is not None}}
    try:
        config(a.width, a.streams, 1, layout, {**loop, **({"loop_schedule": schedule_updates(schedule, a.steps)}
                                                          if schedule else {})}, a.residual_groups)  # the config's own refusals, as parser errors
    except ValueError as error:
        parser.error(str(error))
    train(a.task, a.width, a.streams, a.seed, a.steps, a.out, a.rows, a.micro, a.people, a.nodes, a.length,
          a.queries, a.hops, a.compile, layout=layout, device=a.device, loop=loop, groups=a.residual_groups,
          eval_loops=eval_loops, tag=a.tag, observe_every=a.observe_every, curriculum=a.curriculum,
          step_targets=a.step_targets, pass_schedule=schedule)


def loop_settings(a):
    """ModelConfig's loops and rules of the loop the flags set, those left at their value off left out."""
    found = {"loops": a.loops, "loop_from": a.loop_from, "loop_layers": a.loop_layers or None,
             "loop_message": a.loop_message, "loop_reads": a.loop_reads, "loop_blocks": a.loop_blocks,
             "loop_normed": a.loop_normed, "loop_history": a.loop_history,
             "loop_anchor": a.loop_anchor, "loop_own_mix": a.loop_own_mix,
             "loop_streams": a.loop_streams, "loop_halt": a.loop_halt, "loop_halt_weight": a.loop_halt_weight,
             "loop_halt_prior": a.loop_halt_prior,
             "loop_losses": tuple(float(w) for w in a.loop_losses.split(",")) if a.loop_losses else None,
             "loop_draw": tuple(float(w) for w in a.loop_draw.split(",")) if a.loop_draw else None}
    return {key: value for key, value in found.items() if value != {"loops": 0, **LOOP_RULES}[key]}


if __name__ == "__main__":
    main()

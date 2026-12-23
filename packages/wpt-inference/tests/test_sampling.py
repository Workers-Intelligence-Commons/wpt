import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from wpt_inference import DRAFT, Writer, sample_tokens, schedule
from wpt_model import WPT, Drafter, DrafterConfig, ModelConfig
from wpt_model import attention, carry, ttt
from wpt_model.drafter import training_blocks

CONFIG = ModelConfig(vocab_size=50, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1, d_model=16,
                     attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
                     shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4,
                     engram_table_size=31, residual_groups=3)


def test_a_seeded_generator_draws_the_same_tokens_again():
    # training runs repeat their attempts: the same seed gives the same
    # tokens, whatever else drew from torch's global generator in between
    torch.manual_seed(0)
    model = torch.nn.Embedding(50, 50)  # next-token scores from the last token alone

    def draw(seed):
        generator = torch.Generator().manual_seed(seed)
        torch.rand(100)  # other randomness, from the global generator
        return list(sample_tokens(model, [1, 2, 3], max_new_tokens=12, temperature=1.0, top_k=None,
                                  generator=generator))

    assert draw(7) == draw(7)
    assert draw(7) != draw(8)


class Uncached(torch.nn.Module):
    """The model without its cache: it reads each row's whole text again."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, idx):
        return self.model(idx)


def wpt():
    torch.manual_seed(0)
    return WPT(CONFIG).eval()


def test_rows_written_through_the_cache_get_the_tokens_the_whole_text_gives(routing):
    # 3 attempts from one prompt, written together past block_size (16),
    # one of them reading a tool result midway: the same seed draws the
    # same tokens as reading each row's whole text again for every token.
    # The cache's routes may differ from the whole text's at near ties only
    #: a row's tokens are then the
    # same up to the token drawn from the first position that went to other
    # experts, and the same everywhere when no position did
    model = wpt()

    def written(model, **options):
        writer = Writer(model, [0, 5, 7, 9], 3, temperature=1.0, top_k=None, generator=torch.Generator().manual_seed(3),
                        **options)
        for step in range(60):
            inputs = {1: [11, 12, 13, 14, 15]} if step == 20 else {}
            writer.write(inputs, {0: 1, 1: 1, 2: 1} if step % 7 else {0: 1, 2: 1})
        return writer

    cached, whole = written(model, routes=True), written(Uncached(model))
    for row, (history, history_whole) in enumerate(zip(cached.histories, whole.histories, strict=True)):
        assert len(history) == len(history_whole)
        differ = next((i for i, (a, b) in enumerate(zip(history, history_whole)) if a != b), None)
        read = len(history) - 1 if differ is None else differ  # the tokens read before the first one that differs
        first = routing.first_difference(model, history[:read], cached.routes[row])
        assert differ is None or first is not None, "a token differs although every route is the whole text's"


def test_a_model_with_table_bands_writes_from_the_whole_vocabulary():
    # wpt_model.bands: the rarer half of the ids has rows of its own band; at temperature 1 a random model draws
    # from both halves, the same tokens again from the same seed
    torch.manual_seed(0)
    model = WPT(dataclasses.replace(CONFIG, tied_tables=True, table_bands=(0.5,), table_factor=4)).eval()

    def draw(seed):
        return list(sample_tokens(model, [1, 2, 3], max_new_tokens=40, temperature=1.0, top_k=None,
                                  generator=torch.Generator().manual_seed(seed)))

    tokens = draw(7)
    assert tokens == draw(7) and len(tokens) == 40
    assert min(tokens) < 25 <= max(tokens) < 50


class Recorded(Writer):
    """A writer that keeps the scores each row's tokens are drawn from, by
    the place in the row's text of the token drawn."""

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.drawn = [{} for _ in self.histories]

    def _scores(self, rows):
        scores = super()._scores(rows)
        for row, found in zip(rows, scores):
            self.drawn[row][len(self.histories[row])] = found.float()
        return scores


def hold_rows(setattr):
    """Sets, through setattr(owner, name, value), each exact layer's chosen
    rows by the query's position: K rows spread evenly over those at least
    `window` tokens before it, all of them when fewer, -1 after. What the
    layer computes stays its own. The cache's passes and the whole text's
    pass then choose the same rows, whatever their arithmetic; the exact
    layers' rule of hold_choices in packages/wpt-training/tests/test_parts.py."""
    exact_attention = attention.exact_attention

    def exact(q, k, v, positions, scale, top_k, window, own=None):
        out, chosen = exact_attention(q, k, v, positions, scale, top_k, window, own)
        K = chosen.shape[-1]
        far = (positions.expand(chosen.shape[:2]) - window + 1).clamp(min=0)[..., None]  # rows far enough back
        j = torch.arange(K, device=chosen.device)
        return out, torch.where(j < far, torch.where(far >= K, j * far // K, j), -1)

    setattr(attention, "exact_attention", exact)


@pytest.mark.parametrize("loops", [0, 2])
def test_rows_written_through_the_cache_get_the_whole_text_s_probabilities_past_the_window(loops, monkeypatch,
                                                                                          routing):
    # 3 rows from one prompt, each at its own pace (one skips every third
    # call, one every fifth and reads a tool result midway), so they end at
    # different lengths, all past block_size (16) and the window layers'
    # window (128), with exact layers that pick 16 tokens and TTT chunks of
    # 32 so that both matter: every token is drawn from the probabilities
    # the forward pass over the row's whole text gives at its place, for a
    # plain model and for one that loops. The exact layers' rows are held
    # by position (hold_rows): in the model that loops, the scores that
    # decide a query's last chosen row lie 1.9e-6 to 4.8e-6 apart, about
    # what the cache's arithmetic and the whole text's move them, and the
    # two can choose other rows. The
    # cache's routes may differ from the whole text's at near ties only: a
    # row is compared before the first position that went to other experts
    monkeypatch.setattr(attention, "TOP_K", 16)
    monkeypatch.setattr(ttt, "CHUNK", 32)
    hold_rows(monkeypatch.setattr)
    torch.manual_seed(0)
    model = WPT(dataclasses.replace(CONFIG, loops=loops)).eval()
    with torch.no_grad():  # the parameters that start at zero (sinks, convolutions, queries) made to count
        for p in model.parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.3)
    prompt = torch.randint(50, (30,), generator=torch.Generator().manual_seed(1)).tolist()
    writer = Recorded(model, prompt, 3, temperature=1.0, top_k=None, generator=torch.Generator().manual_seed(2),
                      routes=True)
    for step in range(190):
        limits = {row: 1 for row, every in enumerate((None, 5, 3)) if every is None or step % every}
        writer.write({1: list(range(20, 45))} if step == 60 else {}, limits)
    lengths = [len(history) for history in writer.histories]
    assert len(set(lengths)) == 3 and min(lengths) > attention.WINDOW + 16
    for row, history in enumerate(writer.histories):
        with torch.no_grad():
            whole = model(torch.tensor([history]))[0].float().softmax(-1)
        first = routing.first_difference(model, history[:-1], writer.routes[row])
        compared = [place for place in writer.drawn[row] if first is None or place <= first]
        assert max(compared) > attention.WINDOW + 16
        for place in compared:  # the token at place is drawn from the scores of the text before it
            assert torch.allclose(writer.drawn[row][place].softmax(-1), whole[place - 1], atol=1e-4), (row, place)


class Uniform:
    """A drafter proposing tokens drawn uniformly, whatever came before."""
    features, window = (), 0

    def draft(self, model, histories, context, count, probabilities, generator):
        tokens = torch.randint(CONFIG.vocab_size, (len(histories), count), generator=generator)
        return tokens, torch.full((len(histories), count, CONFIG.vocab_size), 1 / CONFIG.vocab_size), None


class Itself:
    """The model as its own drafter: its drafts are always kept."""
    features, window = (), 0

    def draft(self, model, histories, context, count, probabilities, generator):
        tokens, distributions = [], []
        for history in histories:
            history = list(history)
            for _ in range(count):
                p = model(torch.tensor([history]))[0, -1].softmax(-1)
                history.append(int(torch.multinomial(p, 1, generator=generator)))
                distributions.append(p)
            tokens.append(history[-count:])
        return torch.tensor(tokens), torch.stack(distributions).view(len(histories), count, -1), None


def test_speculative_decoding_keeps_the_model_s_own_distribution():
    # with drafts drawn uniformly, most are rejected: the first written
    # token of 4000 rows from one prompt still follows the model's own
    # probabilities, and the cache holds what each row's text gives
    model = wpt()
    prompt = [0, 5, 7, 9]
    rows = 4000
    writer = Writer(model, prompt, rows, temperature=1.0, top_k=None, generator=torch.Generator().manual_seed(0),
                    drafter=Uniform())
    first = writer.write({}, {row: 5 for row in range(rows)})
    counts = torch.bincount(torch.tensor([tokens[0] for tokens in first.values()]), minlength=CONFIG.vocab_size)
    with torch.no_grad():
        expected = model(torch.tensor([prompt]))[0, -1].softmax(-1)
    assert (counts / rows - expected).abs().sum() / 2 < 0.05  # total variation distance
    # the cache, on 3 rows of their own: every pass reads every row of the cache, and 4000 rows take a minute
    rows = 3
    writer = Writer(model, prompt, rows, temperature=1.0, top_k=None, generator=torch.Generator().manual_seed(0),
                    drafter=Uniform())
    for _ in range(6):
        writer.write({}, {row: 5 for row in range(rows)})
    for row in range(rows):
        history = writer.histories[row]
        assert writer.cache.lengths[row] == len(history) - 1  # every token but the last written one is read
        with torch.no_grad():
            scores, _ = model.extend(torch.tensor([[history[-1]]] * rows), writer.cache, [1 if r == row else 0
                                                                                       for r in range(rows)])
            whole = model(torch.tensor([history]))[0, -1]
        assert torch.allclose(scores[row, 0], whole, atol=1e-3)


def test_drafts_drawn_from_the_model_itself_are_all_kept():
    # each step writes every draft and one more token, up to the limit, and
    # stops after a stop token
    model = wpt()
    writer = Writer(model, [0, 5, 7], 2, temperature=1.0, top_k=None, generator=torch.Generator().manual_seed(0),
                    drafter=Itself())
    with torch.no_grad():
        written = writer.write({}, {0: 100, 1: 3})
    assert len(written[0]) == DRAFT + 1 and len(written[1]) == 3
    stop = written[0][1]
    writer = Writer(model, [0, 5, 7], 2, temperature=1.0, top_k=None, generator=torch.Generator().manual_seed(0),
                    drafter=Itself(), stops=[stop])
    with torch.no_grad():
        assert writer.write({}, {0: 100, 1: 3})[0] == written[0][:written[0].index(stop) + 1]


def dspark(model):
    torch.manual_seed(1)
    return Drafter(CONFIG, DrafterConfig.for_model(CONFIG)).eval()


def test_the_dspark_drafter_keeps_the_model_s_own_distribution():
    # 8000 rows from one prompt, the drafts' confidences scheduling how many
    # are verified under passes that cost more the wider they are: the first
    # and second written tokens still follow the model's own probabilities
    model = wpt()
    prompt = [0, 5, 7, 9]
    rows = 8000
    writer = Writer(model, prompt, rows, temperature=1.0, top_k=None, generator=torch.Generator().manual_seed(0),
                    drafter=dspark(model), costs=[1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
    while needed := {row: 2 - (len(history) - len(prompt)) for row, history in enumerate(writer.histories)
                     if len(history) < len(prompt) + 2}:
        writer.write({}, needed)
    assert 0 < writer.accepted < writer.verified < 5 * writer.rounds * rows  # some drafts kept, some cut
    first = torch.tensor([history[len(prompt)] for history in writer.histories])
    second = torch.tensor([history[len(prompt) + 1] for history in writer.histories])
    with torch.no_grad():
        p_first = model(torch.tensor([prompt]))[0, -1].softmax(-1)
        after = model(torch.tensor([prompt + [token] for token in range(CONFIG.vocab_size)]))[:, -1].softmax(-1)
    p_second = p_first @ after  # the second token's probability, whatever the first
    for drawn, expected in ((first, p_first), (second, p_second)):
        counts = torch.bincount(drawn, minlength=CONFIG.vocab_size)
        assert (counts / rows - expected).abs().sum() / 2 < 0.05  # total variation distance


# a process that prints how much its peak memory grows, in bytes, while a writer of argv[1] rows with the
# DSpark drafter writes three drafted rounds from a short prompt; argv[2]: this folder, to import from
PEAK_GROWTH = """
import resource, sys
import torch
sys.path.insert(0, sys.argv[2])
from test_sampling import dspark, wpt
from wpt_inference import Writer

rows = int(sys.argv[1])
model = wpt()
drafter = dspark(model)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
writer = Writer(model, [0, 5, 7, 9], rows, temperature=1.0, top_k=None, generator=torch.Generator().manual_seed(0),
                drafter=drafter, costs=[1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
for _ in range(3):
    writer.write({}, {row: 6 for row in range(rows)})
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * 1024)
"""


def test_rows_that_read_a_few_tokens_each_hold_less_than_one_row_s_whole_tails():
    # generation's memory per row follows what the rows have read: rows
    # that read a few tokens, drafted and undone, peak at less per row
    # than one row's tails at their whole length (In-Place TTT's 1,023
    # steps, a window layer's 127) take, with no copy of them per pass.
    # Each batch runs in a process of its own, whose peak is its own (a
    # worker's holds every test before it); the growth from 200 to 800
    # rows is the cost per row, the process's own cost left out
    pytest.importorskip("resource")  # a process's peak, which Windows does not give this way
    model = wpt()
    modules = {id(module): module for module in model.modules()}
    cache = model.new_cache(1)
    with torch.no_grad():
        model.extend(torch.zeros(1, 1100, dtype=torch.long), cache)  # longer than every tail
    whole = sum(value.numel() * value.element_size() for (module, name, _), value in cache.text.values.items()
                if isinstance(modules[module].passes_on()[name], carry.Tail))
    assert whole > 300_000  # the test model's tails: In-Place TTT's and two window layers', in FP32

    batches = {rows: subprocess.Popen([sys.executable, "-c", PEAK_GROWTH, str(rows), str(Path(__file__).parent)],
                                      stdout=subprocess.PIPE, text=True) for rows in (200, 800)}  # side by side
    growth = {}
    for rows, process in batches.items():
        out, _ = process.communicate()
        assert process.returncode == 0
        growth[rows] = int(out.split()[-1])
    per_row = (growth[800] - growth[200]) / 600
    assert per_row < whole, f"{per_row:.0f} bytes per row, one row's whole tails {whole}"


@pytest.mark.parametrize("prompt", [[0, 5, 7, 9], [0]])  # [0]: nothing read before the first draft
def test_the_dspark_drafter_reads_what_the_whole_text_gives(prompt):
    # rows at different places, one reading a tool result midway: the
    # drafter's context is the hidden states of each row's last tokens read,
    # as the model gives them over the whole text
    model = wpt()
    drafter = dspark(model)
    writer = Writer(model, prompt, 3, temperature=1.0, top_k=None, generator=torch.Generator().manual_seed(3),
                    drafter=drafter, costs=[1.0] * (DRAFT + 1))
    for step in range(40):
        writer.write({1: [11, 12, 13, 14]} if step == 10 else {}, {0: 3, 2: 5} if step % 3 else {0: 2, 1: 4, 2: 1})
    for row, history in enumerate(writer.histories):
        read = len(history) - 1
        assert writer.cache.lengths[row] == read
        with torch.no_grad():
            _, features = model(torch.tensor([history[:-1]]), features=drafter.features)
        shown = min(read, drafter.window)
        assert torch.allclose(writer.context[row, -shown:], features[0, -shown:], atol=1e-4)
        assert not writer.context[row, :-shown].any()  # before the text


def test_a_dspark_drafter_trains_and_its_drafts_are_verified():
    # a short training on answers the model wrote itself (DSpark's losses)
    # gives finite losses and changes every weight it reaches, and the
    # writer verifies the trained drafter's drafts; how often they are kept
    # is not asked: this random model is nearly uniform, so no drafter
    # beats uniform drafts on it
    model, prompt = wpt(), [0, 5, 7, 9]
    teacher = Writer(model, prompt, 8, temperature=1.0, top_k=None, generator=torch.Generator().manual_seed(1))
    for _ in range(48):
        teacher.write({}, {row: 1 for row in range(8)})
    drafter = dspark(model).train()
    with torch.no_grad():
        reads = [model(torch.tensor([history]), features=drafter.features) for history in teacher.histories]
    optimizer = torch.optim.AdamW(drafter.parameters(), lr=3e-3)
    anchors = torch.Generator().manual_seed(2)
    before = {name: p.detach().clone() for name, p in drafter.named_parameters()}
    reached = set()
    for _ in range(5):
        blocks = [training_blocks(features[0], torch.tensor(history), scores[0],
                                  torch.randperm(len(history) - len(prompt) + 1, generator=anchors)[:16]
                                  + len(prompt) - 1, drafter.block)
                  for history, (scores, features) in zip(teacher.histories, reads)]
        loss, _ = drafter.losses(model, *[torch.cat(part) for part in zip(*blocks)])
        assert torch.isfinite(loss)
        optimizer.zero_grad()
        loss.backward()
        reached |= {name for name, p in drafter.named_parameters() if p.grad is not None}
        optimizer.step()
        drafter.after_update(lambda tensor, op: tensor)
    drafter.eval()
    assert reached and all(not torch.equal(p, before[name]) for name, p in drafter.named_parameters() if name in reached)

    writer = Writer(model, prompt, 4, temperature=1.0, top_k=None, generator=torch.Generator().manual_seed(4),
                    drafter=drafter, costs=[1.0] * (DRAFT + 1))
    for _ in range(4):
        writer.write({}, {row: DRAFT + 1 for row in range(4)})
    assert all(len(history) > len(prompt) for history in writer.histories)
    assert 0 < writer.verified and 0 <= writer.accepted <= writer.verified


def test_the_scheduler_verifies_drafts_while_they_pay_for_their_pass():
    # passes cost the same up to 3 tokens per row, then 20% more: every draft
    # that fits the paid width is verified, and the wider pass is paid only
    # when the drafts it adds are likely enough to be kept; a row never
    # verifies more drafts than its cap
    costs = [1.0, 1.0, 1.0, 1.2, 1.2, 1.2]
    assert schedule([[0.9, 0.9, 0.9, 0.1, 0.1], [0.5, 0.5, 0.5, 0.5, 0.5]], [5, 1], costs) == [2, 1]
    assert schedule([[0.99] * 5, [0.99] * 5], [5, 5], costs) == [5, 5]
    assert schedule([[0.9] * 5], [0], costs) == [0]


@pytest.mark.parametrize("feedback", ["off", "soft", "fused", None])
def test_a_model_with_latent_feedback_reads_each_written_token_from_the_state_of_the_one_before(feedback):
    # the prompt but its last token read plain ("soft") or twice ("fused"), then each token from the cache's top
    # state of the token before it; "off" reads every token plain; None is "fused" for a model with feedback
    torch.manual_seed(0)
    model = WPT(dataclasses.replace(CONFIG, feedback=True)).eval()
    prompt = [3, 14, 15, 9, 26, 5]

    def greedy(prompt_reading, token_reading):
        cache, written = model.new_cache(1), []
        model.extend(torch.tensor([prompt[:-1]]), cache, **prompt_reading)
        token = prompt[-1]
        for _ in range(8):
            scores, _ = model.extend(torch.tensor([[token]]), cache, **token_reading)
            token = int(scores[0, -1].argmax())
            written.append(token)
        return written

    fed = {"feedback": "token"}
    expected = {"off": greedy({}, {}), "soft": greedy({}, fed), "fused": greedy({"feedback": "prompt"}, fed)}
    expected[None] = expected["fused"]
    assert expected["off"] != expected["soft"] != expected["fused"]
    writer = Writer(model, prompt, top_k=1, feedback=feedback)
    assert [writer.write({}, {0: 1})[0][0] for _ in range(8)] == expected[feedback]
    with pytest.raises(ValueError, match="no latent feedback"):
        Writer(wpt(), prompt, feedback="soft")

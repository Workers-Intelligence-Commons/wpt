"""Readings through the generation cache recorded as CUDA graphs
and the drafter's backbone recorded the same way (read_graphs.py): on a
GPU, they give the same numbers, bit for bit, as the work run as it
comes, and leave the cache in the same state."""

import pytest
import torch

from wpt_model import WPT, Drafter, DrafterConfig, ModelConfig
from wpt_model.read_graphs import Calls, ReadGraphs
from wpt_utils.device import select_device

# a window layer, an exact layer, sparse layers, Engram and In-Place TTT (layer 1), whose chunk of 1,024 tokens
# ends within the texts read here
CONFIG = ModelConfig(vocab_size=300, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=2, d_model=32,
                     attention_heads=4, attention_head_dim=64, n_experts=4, top_k=2, expert_width=8, latent_width=8,
                     shared_width=16, engram_layers=[2], engram_order=3, engram_heads=2, engram_dim=4,
                     engram_table_size=31, residual_groups=3)

pytestmark = pytest.mark.skipif(select_device().type != "cuda" or bool(torch.version.hip),
                                reason="readings are recorded on an NVIDIA GPU only")


def read(wpt, texts):
    """Every result of a scripted series of readings of texts (3 rows): a
    prompt of its own length per row, then single tokens, undone drafts,
    rows of their own counts; and the cache at the end."""
    device = select_device()
    cache, found, place = wpt.new_cache(3), [], [1000, 990, 995]

    def extend(counts, undoable=False, features=()):
        width = max(counts)
        ids = torch.zeros(3, width, dtype=torch.long)
        for row, count in enumerate(counts):
            ids[row, :count] = torch.tensor(texts[row][place[row]:place[row] + count])
        got = wpt.extend(ids.to(device), cache, counts, undoable, features)
        found.extend(got)
        return got

    with torch.no_grad():
        prompt = torch.tensor([text[:1000] for text in texts], device=device)
        found.extend(wpt.extend(prompt, cache, place))
        for _ in range(12):
            extend([1, 1, 1], features=(1, 3))
            place = [p + 1 for p in place]
        for kept in ([4, 0, 2], [1, 4, 4], [0, 2, 3], [3, 3, 1], [2, 1, 0], [4, 4, 4]) * 2:
            extend([5, 5, 5], undoable=True)
            wpt.undo(cache, kept)
            place = [p + k for p, k in zip(place, kept)]
        for counts in ([3, 1, 2], [2, 3, 1], [3, 1, 2], [1, 2, 3], [3, 1, 2]):
            extend(counts)
            place = [p + c for p, c in zip(place, counts)]
    assert min(place) > 1024  # In-Place TTT's first chunk ended for every row
    return found, cache


def test_recorded_readings_give_the_numbers_of_readings_as_they_come():
    torch.manual_seed(0)
    wpt = WPT(CONFIG).to(select_device()).eval()
    with torch.no_grad():
        for p in wpt.parameters():  # the zero-started ones (sinks, convolutions) made to count
            if p.abs().max() == 0:
                p.normal_(std=0.5)
    generator = torch.Generator().manual_seed(0)
    texts = [torch.randint(300, (1100,), generator=generator).tolist() for _ in range(3)]
    wpt.read_graphs = None
    expected, plain = read(wpt, texts)
    wpt.read_graphs = ReadGraphs()
    got, recorded = read(wpt, texts)
    assert len(wpt.read_graphs.plans) == 3  # the single tokens, the drafts, the rows' own counts (3 at most)
    assert len(got) == len(expected) and all(torch.equal(a, b) for a, b in zip(got, expected))
    assert torch.equal(recorded.lengths, plain.lengths)
    assert recorded.text.values.keys() == plain.text.values.keys()
    assert all(torch.equal(recorded.text.values[key], value) for key, value in plain.text.values.items())


def test_a_recorded_backbone_drafts_what_the_backbone_drafts():
    # the same tokens, distributions and confidences, bit for bit, the generator drawing the same numbers, for
    # rows at the start of a text and past the window
    torch.manual_seed(0)
    device = select_device()
    model = WPT(CONFIG).to(device).eval()
    drafter = Drafter(CONFIG, DrafterConfig.for_model(CONFIG)).to(device).eval()
    with torch.no_grad():
        for p in drafter.parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.5)
    context = torch.randn(3, 128, len(drafter.features) * CONFIG.d_model, device=device)
    context[0, :125] = 0
    histories = [[4], [7, 8], [9, 10, 11]]

    def drafts(graphs):
        drafter.graphs = graphs
        generator, found = torch.Generator(device).manual_seed(0), []
        for step in range(4):
            lengths = torch.tensor([3, 200, 1000], device=device) + step
            found.extend(drafter.draft(model, histories, (context, lengths), drafter.block,
                                       lambda scores: torch.softmax(scores, -1), generator))
        return found

    expected = drafts(None)
    got = drafts(Calls())
    assert len(drafter.graphs.graphs) == 1
    assert all(torch.equal(a, b) for a, b in zip(got, expected))


def test_going_back_to_training_drops_the_recordings():
    # and the memory they hold, which training then has
    wpt = WPT(CONFIG).to(select_device()).eval()
    cache = wpt.new_cache(1)
    with torch.no_grad():
        wpt.extend(torch.tensor([[1, 2, 3]], device=select_device()), cache)
        for token in range(3):
            wpt.extend(torch.tensor([[token]], device=select_device()), cache)
    assert len(wpt.read_graphs.plans) == 1
    wpt.train()
    assert not wpt.read_graphs.plans

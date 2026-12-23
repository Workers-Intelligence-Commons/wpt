"""The vocabulary's rows made from the rows of the tokens each merge joins (wpt_model.table_parts)."""

import torch

from wpt_model.table_parts import FIRST_MERGE, Parts, compose, matrix, start_from_parts

VOCAB, FREE, WIDTH = 540, 520, 8


def merges():
    """Merge i joins two earlier tokens, some of them merges, some of them past FREE."""
    generator = torch.Generator().manual_seed(0)
    found = []
    for token in range(FIRST_MERGE, VOCAB):
        left, right = torch.randint(0, token, (2,), generator=generator).tolist()
        found.append((left, right))
    found[-1] = (VOCAB - 2, VOCAB - 3)  # a merge of two merges past FREE
    return found


def made(table, pairs, free):
    """The rows from free on, each composed of its parts' rows in merge order, one by one."""
    rows = table.clone()
    for token in range(free, table.shape[0]):
        left, right = pairs[token - FIRST_MERGE]
        rows[token] = compose(rows[left], rows[right])
    return rows


def test_a_row_made_from_its_parts_is_the_rule_s_combination_of_their_rows():
    pairs = merges()
    table = torch.randn(VOCAB, WIDTH, dtype=torch.float64)
    as_matrix = matrix(pairs, VOCAB, FREE).double() @ table[:FREE]
    assert torch.allclose(as_matrix, made(table, pairs, FREE)[FREE:])
    assert not torch.allclose(compose(table[1], table[2]), compose(table[2], table[1]))  # "ab" and "ba" apart


def test_tied_rows_are_made_from_the_free_ones_and_their_gradient_is_the_chain_rule_s():
    pairs = merges()
    table = torch.nn.Parameter(torch.randn(VOCAB, WIDTH))
    parts = Parts([table], pairs, FREE)
    assert torch.allclose(table[FREE:], made(table.detach(), pairs, FREE)[FREE:], atol=1e-5)
    target = torch.randn(VOCAB, WIDTH)
    (table * target).square().sum().backward()  # any loss of the whole table
    parts.fold()
    free = table.detach()[:FREE].clone().requires_grad_()
    whole = torch.cat([free, matrix(pairs, VOCAB, FREE) @ free])
    (whole * target).square().sum().backward()  # the same loss, the later rows a function of the free ones
    assert torch.allclose(table.grad[:FREE], free.grad, rtol=1e-4, atol=1e-4)
    assert not table.grad[FREE:].any()


def test_a_row_started_from_its_parts_keeps_its_norm_and_turns_halfway_toward_them():
    pairs = merges()
    table = torch.randn(VOCAB, WIDTH, dtype=torch.float64)
    drawn = table.clone()
    start_from_parts(table, pairs)
    assert torch.equal(table[:FIRST_MERGE], drawn[:FIRST_MERGE])
    for token in range(FIRST_MERGE, VOCAB):
        left, right = pairs[token - FIRST_MERGE]
        parts = compose(table[left], table[right])
        unit = lambda row: row / row.norm()  # noqa: E731
        assert torch.allclose(table[token].norm(), drawn[token].norm())
        assert torch.allclose(unit(table[token]), unit(unit(parts) + unit(drawn[token])))


def test_the_model_ties_and_frees_its_shared_table():
    from wpt_model import WPT, ModelConfig
    model = WPT(ModelConfig(vocab_size=VOCAB, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1,
                            d_model=16, attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2,
                            expert_width=8, latent_width=8, shared_width=16, engram_layers=[2], engram_order=3,
                            engram_heads=2, engram_dim=4, engram_table_size=31, residual_groups=3, tied_tables=True))
    model.set_merges(merges())
    [table] = model.tables()
    model.tie_table(FREE)
    assert torch.allclose(table[FREE:], made(table.detach(), merges(), FREE)[FREE:], atol=1e-5)
    with torch.no_grad():
        table.add_(1)  # an update
    model.after_update(lambda value: value)
    assert torch.allclose(table[FREE:], made(table.detach(), merges(), FREE)[FREE:], atol=1e-5)
    model.free_table()
    assert model.tied_rows is None

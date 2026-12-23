"""Check by hand, without a GPU, that the Triton kernels compute what
changes the attention's scores and weights as their PyTorch forms do: the
forget gate (pytorch_kernels.py's forget), Softpick (softpick.py) and
Parallax (pytorch_kernels.py's probe), each alone and together, and the
plain softmax beside them. Run it after a change of the attention kernels
or of Triton:

    uv run --with triton packages/wpt-model/tests/check_score_kernels.py

It runs the kernels in Triton's interpreter on the CPU (TRITON_INTERPRET),
which needs Triton installed but no GPU, so it reads the kernels' logic,
not their compilation or speed on a GPU: tests/test_triton_kernels.py
checks those there. The interpreter computes in FP32 (NumPy has no BF16),
so every output and gradient must be within 1e-5 of its largest value of
the PyTorch form's: both sum the same FP32 terms in another order, and the
kernels' scores are in base 2. Each query must choose rows of the
reference's weights: the same rows, or, where Softpick gives several rows a
weight of 0 that ties them, rows of the same weights.

Each autotuned kernel takes its first config that fits, since the
interpreter cannot time configs, and each sparse path (by rows, by tiles)
is made the only one in turn, with ordered sums too. Shapes: 2 heads, where each chosen row
gathers its queries in the backward pass, and 3 and 4, where each query
scatters its share; a pass over the table's last queries (N > T); a
generation pass whose rows sit at different places, one past the table;
then all again with ordered sums (torch.use_deterministic_algorithms),
whose passes take other kernels. The sink logits are drawn on both sides
of 0, where Softpick's slope changes sign. A few minutes. Exit code 1 when
something does not match. pytest does not collect it.
"""

import os
import sys

os.environ["TRITON_INTERPRET"] = "1"  # read when the kernels are defined, at their module's import

import torch
import triton.runtime.autotuner as autotuner

_pruned = autotuner.Autotuner.prune_configs
autotuner.Autotuner.prune_configs = lambda self, *args, **kwargs: _pruned(self, *args, **kwargs)[:1]

from wic_utils.lines import say  # noqa: E402
from wpt_model import pytorch_kernels, softpick, triton_kernels  # noqa: E402

TOLERANCE = 1e-5
CASES = ("softmax", "forget", "softpick", "softpick+forget", "parallax", "parallax+forget", "softpick+parallax",
         "softpick+parallax+forget")


def relative(got, expected):
    got, expected = got.detach().float(), expected.detach().float()
    return float((got - expected).abs().max() / expected.abs().max().clamp(min=1e-12))


def forget_sums(B, N, H, generator):
    """A forget gate's c (B, N, H): running sums of log sigmoid of gates, some near 0, some far below."""
    gates = torch.randn(B, N, H, generator=generator) * 2 + 2
    return torch.nn.functional.logsigmoid(gates).cumsum(1).requires_grad_()


def row_weights(q, k, positions, scale, forget, pick):
    """Each row's largest weight over the heads for each query (B, T, N),
    softmax or Softpick, as the exact layer chooses by them."""
    z = torch.einsum("bthc,bnc->bthn", q.float(), k.float()) * scale
    if forget is not None:
        at = positions.clamp(max=k.shape[1] - 1)[..., None].expand(-1, -1, forget.shape[-1])
        z = z + (torch.gather(forget, 1, at)[..., None] - forget.transpose(1, 2)[:, None])
    z = z.masked_fill(torch.arange(k.shape[1]) > positions[..., None, None], float("-inf"))
    weights = softpick.parts(z)[0] if pick else z.softmax(-1)
    return weights.amax(2).detach()


def chosen_alike(chosen, expected, weights):
    """The same rows, or rows of the same weights in the same places (-1 where none)."""
    if torch.equal(chosen.sort(-1).values, expected.sort(-1).values):
        return True
    if not torch.equal(chosen < 0, expected < 0) or chosen.unique(dim=-1).shape != chosen.shape:
        return False
    got, want = (weights.gather(-1, x.clamp(min=0)).masked_fill(x < 0, -1).sort(-1).values for x in (chosen, expected))
    return relative(got, want) < TOLERANCE


def compare(B, T, N, H, top_k, window, positions, case, generator):
    """The largest relative error of any output or gradient of both
    operations, Triton against PyTorch, and whether each query chose rows
    of the reference's weights."""
    c, scale, pick = 16, 0.25, "softpick" in case

    def leaf(*shape):
        return torch.randn(*shape, generator=generator).requires_grad_()

    q, k, v, sink = leaf(B, T, H, c), leaf(B, N, c), leaf(B, N, c), leaf(H)
    forget = forget_sums(B, N, H, generator) if "forget" in case else None
    probe = (torch.randn(B, T, H, c, generator=generator) * 0.5).requires_grad_() if "parallax" in case else None
    gated = {} if forget is None else {"forget": forget}
    if probe is not None:
        gated["probe"] = probe
    leaves = (q, k, v) + tuple(x for x in (forget, probe) if x is not None)
    weights = torch.randn(B, T, H, c, generator=generator)
    forms = ((triton_kernels, {**gated, "softpick": pick}), (softpick if pick else pytorch_kernels, gated))
    results = []
    for form, options in forms:
        out, chosen = form.exact_attention(q, k, v, positions, scale, top_k, window, **options)
        results.append(([out, *torch.autograd.grad((out * weights).sum(), leaves)], chosen))
    (got, chosen), (expected, expected_chosen) = results
    for (form, options), found in zip(forms, (got, expected)):  # over the reference's rows, whatever ties broke
        out = form.sparse_attention(q, k, v, sink, expected_chosen, positions, scale, window, **options)
        found.extend([out, *torch.autograd.grad((out * weights).sum(), leaves + (sink,))])
    alike = chosen_alike(chosen, expected_chosen, row_weights(q, k, positions, scale, forget, pick))
    return max(relative(a, b) for a, b in zip(got, expected)), alike


def main():
    generator = torch.Generator().manual_seed(0)
    gen_positions = torch.tensor([[56, 57, 58, 59], [20, 21, 22, 23], [58, 59, 60, 61]])
    shapes = [(2, 40, 40, 2, 6, 8, None), (1, 24, 50, 3, 6, 8, None), (1, 33, 33, 4, 4, 8, None),
              (3, 4, 60, 3, 6, 8, gen_positions)]
    problems = []
    for case in CASES:
        for ordered in (False, True):
            torch.use_deterministic_algorithms(ordered)
            for index, name in enumerate(("rows", "tiles")):
                triton_kernels._faster = lambda paths, q, k, idx, inputs, i=index: paths[i if idx.shape[-1] else 0]
                for B, T, N, H, top_k, window, positions in shapes:
                    if positions is None:
                        positions = (N - T + torch.arange(T)).expand(B, T)
                    error, same = compare(B, T, N, H, top_k, window, positions, case, generator)
                    label = f"{case}, {'ordered' if ordered else 'atomic'} sums, {name}, B {B} T {T} N {N} H {H}"
                    say(f"{label}: largest error {error:.1e}, rows of the reference's weights "
                        f"{'chosen' if same else 'NOT chosen'}")
                    if error > TOLERANCE or not same:
                        problems.append(label)
    for problem in problems:
        say(f"does not match: {problem}", "ERROR")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

"""Check by hand, without a GPU, that the Triton kernels compute the
forget gate's attention (pytorch_kernels.py's forget) as the PyTorch form
does. Run it after a change of the attention kernels or of Triton:

    uv run --with triton packages/wpt-model/tests/check_forget_kernels.py

It runs the kernels in Triton's interpreter on the CPU (TRITON_INTERPRET),
which needs Triton installed but no GPU, so it reads the kernels' logic,
not their compilation or speed on a GPU: tests/test_triton_kernels.py
checks those there. The interpreter computes in FP32 (NumPy has no BF16),
so every output and gradient must be within 1e-5 of its largest value of
the PyTorch form's, and each query must choose the reference's rows.

Each autotuned kernel takes its first config that fits, since the
interpreter cannot time configs, and each sparse path (by rows, by tiles)
is made the only one in turn, with ordered sums too. Shapes: 2 heads, where each chosen row
gathers its queries in the backward pass, and 3 and 4, where each query
scatters its share; a pass over the table's last queries (N > T); a
generation pass whose rows sit at different places, one past the table;
then all again with ordered sums (torch.use_deterministic_algorithms),
whose passes take other kernels. A few seconds. Exit code 1 when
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
from wpt_model import pytorch_kernels, triton_kernels  # noqa: E402

TOLERANCE = 1e-5


def relative(got, expected):
    got, expected = got.detach().float(), expected.detach().float()
    return float((got - expected).abs().max() / expected.abs().max().clamp(min=1e-12))


def forget_sums(B, N, H, generator):
    """A forget gate's c (B, N, H): running sums of log sigmoid of gates, some near 0, some far below."""
    gates = torch.randn(B, N, H, generator=generator) * 2 + 2
    return torch.nn.functional.logsigmoid(gates).cumsum(1).requires_grad_()


def compare(B, T, N, H, top_k, window, positions, generator):
    """The largest relative error of any output or gradient of both
    operations with the gate, Triton against PyTorch, and whether each
    query chose the reference's rows."""
    c = 16

    def leaf(*shape):
        return torch.randn(*shape, generator=generator).requires_grad_()

    q, k, v, sink = leaf(B, T, H, c), leaf(B, N, c), leaf(B, N, c), leaf(H)
    forget = forget_sums(B, N, H, generator)
    weights = torch.randn(B, T, H, c, generator=generator)
    results = []
    for form in (triton_kernels, pytorch_kernels):
        out, chosen = form.exact_attention(q, k, v, positions, c ** -0.5, top_k, window, forget=forget)
        exact = torch.autograd.grad((out * weights).sum(), (q, k, v, forget))
        sparse = form.sparse_attention(q, k, v, sink, chosen, positions, c ** -0.5, window, forget=forget)
        grads = torch.autograd.grad((sparse * weights).sum(), (q, k, v, sink, forget))
        results.append(((out, *exact, sparse, *grads), chosen.sort(-1).values))
    (got, chosen), (expected, expected_chosen) = results
    return max(relative(a, b) for a, b in zip(got, expected)), torch.equal(chosen, expected_chosen)


def main():
    generator = torch.Generator().manual_seed(0)
    gen_positions = torch.tensor([[56, 57, 58, 59], [20, 21, 22, 23], [58, 59, 60, 61]])
    shapes = [(2, 40, 40, 2, 6, 8, None), (1, 24, 50, 3, 6, 8, None), (1, 33, 33, 4, 4, 8, None),
              (3, 4, 60, 3, 6, 8, gen_positions)]
    problems = []
    for ordered in (False, True):
        torch.use_deterministic_algorithms(ordered)
        for index, name in enumerate(("rows", "tiles")):
            triton_kernels._faster = lambda paths, q, k, idx, inputs, i=index: paths[i if idx.shape[-1] else 0]
            for B, T, N, H, top_k, window, positions in shapes:
                if positions is None:
                    positions = (N - T + torch.arange(T)).expand(B, T)
                error, same = compare(B, T, N, H, top_k, window, positions, generator)
                label = f"{'ordered' if ordered else 'atomic'} sums, {name}, B {B} T {T} N {N} H {H}"
                say(f"{label}: largest error {error:.1e}, the reference's rows {'chosen' if same else 'NOT chosen'}")
                if error > TOLERANCE or not same:
                    problems.append(label)
    for problem in problems:
        say(f"does not match: {problem}", "ERROR")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

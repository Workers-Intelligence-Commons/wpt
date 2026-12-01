"""Check by hand, on a GPU, that a loop KV model's attention computes
through the Triton kernels what it computes through the PyTorch form, at
the lengths it trains on, and how fast a loop KV model trains through each
form (docs/model.md, "Loop KV"). Run it after a change of the attention
kernels or of Triton, on the GPU that trains loop KV models.

    uv run packages/wpt-model/tests/check_loop_kv_kernels.py [--forms triton pytorch] [--windows 1024 8192]
                                                             [--tokens 32768] [--updates 3]

First, for each window length, the three attentions of a pass after the
first (pytorch_kernels.py's own column): an exact layer's over every
earlier token with its 1,024 chosen rows, a sparse layer's over those rows
and its window, and a window layer's, at pocket:256's 4 heads of 128, from
BF16 inputs. Each Triton output and gradient must be within 1e-2 of its
largest value of the PyTorch form's, the sink's gradient (a sum over
every query) within 3e-2, as the tests ask at shorter lengths.

Then each form, in a process of its own (a process decides its form once,
kernels.py), times `--updates` updates of `--tokens` tokens, after one
untimed one, of pocket:256's model (width 256, 11 layers, 32 experts with
top 4, a vocabulary of 16,384) with 2 loops of loop KV and a loss on every
pass, and of the same model with 2 plain loops (3 passes too, each reading
its own keys and values): a loop KV update should cost about what the
plain one costs. Each form's loss of the loop KV model must be within
1e-2 of the first form's; its gradients are not compared, since the
experts' routing of a model at its first update flips on rounding. It
prints tokens per second for each. Exit code 1 when something does not
match. It holds the GPU for a minute or more on a fast GPU, far longer for
the PyTorch form at long windows. pytest does not collect it.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

MODEL = dict(vocab_size=16384, window_layers=2, sparse_groups=1, sparse_layers=5, d_model=256, attention_heads=4,
             attention_head_dim=128, n_experts=32, top_k=4, expert_width=128, latent_width=128, shared_width=256,
             engram_layers=[], engram_order=3, engram_heads=8, engram_dim=16, engram_table_size=50021,
             residual_groups=22, tied_tables=True)
LOOP_KV = dict(loops=2, loop_kv=True, loop_losses=[1, 1, 1])
PLAIN = dict(loops=2)


def relative(got, expected):
    return float((got.float() - expected.float()).abs().max() / expected.float().abs().max().clamp(min=1e-12))


def attentions(window):
    """{name: the largest relative error of the Triton form's output or gradients against the PyTorch form's}
    for the exact, sparse and window attentions of a loop KV pass after the first over one window."""
    from wpt_model import pytorch_kernels, triton_kernels
    from wpt_model.attention import TOP_K, WINDOW
    from wpt_utils.device import select_device

    device = select_device()
    H, c = MODEL["attention_heads"], MODEL["attention_head_dim"]
    generator = torch.Generator().manual_seed(2)

    def leaf(*shape):
        return torch.randn(*shape, generator=generator).to(device, torch.bfloat16).requires_grad_()

    q, k, v, own_k, own_v = leaf(1, window, H, c), leaf(1, window, c), leaf(1, window, c), leaf(1, window, c), \
        leaf(1, window, c)
    sink = torch.randn(H, generator=generator).to(device).requires_grad_()
    positions = torch.arange(window, device=device)[None]
    weights = torch.randn(1, window, H, c, generator=generator).to(device)
    with torch.no_grad():
        _, idx = pytorch_kernels.exact_attention(q, k, v, positions, c ** -0.5, TOP_K, WINDOW, (own_k, own_v))
    none = idx.new_empty((1, window, 0))
    runs = {"exact": lambda form: form.exact_attention(q, k, v, positions, c ** -0.5, TOP_K, WINDOW,
                                                       (own_k, own_v))[0],
            "sparse": lambda form: form.sparse_attention(q, k, v, sink, idx, positions, c ** -0.5, WINDOW,
                                                         (own_k, own_v)),
            "window": lambda form: form.sparse_attention(q, k, v, sink, none, positions, c ** -0.5, WINDOW,
                                                         (own_k, own_v))}
    errors = {}
    for name, run in runs.items():
        leaves = (q, k, v, own_k, own_v) + (() if name == "exact" else (sink,))
        found = []
        for form in (triton_kernels, pytorch_kernels):
            out = run(form)
            found.append((out, *torch.autograd.grad((out.float() * weights).sum(), leaves)))
        each = [relative(a, b) for a, b in zip(*found)]
        errors[name] = max(each[:6])
        if name != "exact":
            errors[f"{name} sink"] = each[6]
    return errors


def model(rules, window, device):
    from wpt_model import WPT, ModelConfig

    torch.manual_seed(0)
    found = WPT(ModelConfig(**MODEL, block_size=window, **rules)).to(device).train()
    found.set_canonical_ids(torch.arange(MODEL["vocab_size"]))
    return found


def update(found, ids):
    """One update's loss, its backward pass run: the next-token loss of every weighted pass, per token."""
    loss = found(ids[:, :-1], targets=(ids[:, 1:],)) / ids[:, 1:].numel()
    loss.backward()
    return loss.detach()


def child(form, windows, tokens, updates, out):
    """This process's form: each window's loss of the loop KV model and the timings of both models, into out."""
    from wpt_model.kernels import kernels
    from wpt_utils.device import select_device

    device = select_device()
    chosen = kernels(device, form, loop_kv=True)
    found = {"name": chosen.NAME if chosen else "PyTorch", "windows": {}}
    for window in windows:
        rows = max(1, tokens // window)
        ids = torch.randint(MODEL["vocab_size"], (rows, window + 1), generator=torch.Generator().manual_seed(1))
        ids = ids.to(device)
        speeds, loss = {}, None
        for name, rules in (("loop KV", LOOP_KV), ("plain loop", PLAIN)):
            timed = model(rules, window, device)
            first = update(timed, ids)  # compiled and autotuned before it is timed
            loss = first.item() if loss is None else loss
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(updates):
                timed.zero_grad(set_to_none=True)
                update(timed, ids)
            torch.cuda.synchronize(device)
            speeds[name] = rows * window * updates / (time.perf_counter() - start)
            del timed
            torch.cuda.empty_cache()
        found["windows"][str(window)] = {"loss": loss, "tokens_per_second": speeds}
    Path(out).write_text(json.dumps(found), encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forms", nargs="+", default=["triton", "pytorch"], help="the forms timed, in order")
    parser.add_argument("--windows", nargs="+", type=int, default=[1024, 8192], help="window lengths in tokens")
    parser.add_argument("--tokens", type=int, default=32768, help="tokens per timed update")
    parser.add_argument("--updates", type=int, default=3, help="timed updates of each model")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args.child, args.windows, args.tokens, args.updates, args.out)
        return 0
    from wic_utils.lines import say

    failed = []
    for window in args.windows:
        errors = attentions(window)
        say(f"windows of {window}, Triton against PyTorch, the largest error of an output or gradient: "
            + ", ".join(f"{name} {error:.2e}" for name, error in errors.items()))
        failed += [f"windows of {window}: the {name} attention's Triton result {error:.2e} away from PyTorch's"
                   for name, error in errors.items() if error > (3e-2 if name.endswith("sink") else 1e-2)]
    torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory() as folder:
        results = []
        for form in args.forms:
            out = Path(folder) / f"{form}.json"
            subprocess.run([sys.executable, __file__, "--child", form, "--out", str(out), "--windows",
                            *map(str, args.windows), "--tokens", str(args.tokens), "--updates", str(args.updates)],
                           check=True)
            results.append(json.loads(out.read_text(encoding="utf-8")))
    for window in map(str, args.windows):
        want = results[0]["windows"][window]["loss"]
        for found in results:
            speeds, loss = found["windows"][window]["tokens_per_second"], found["windows"][window]["loss"]
            say(f"windows of {window}, {found['name']}: loss {loss:.5f}; "
                + ", ".join(f"{name} {speed:,.0f} tokens/s" for name, speed in speeds.items())
                + f" (loop KV at {speeds['loop KV'] / speeds['plain loop']:.2f} of the plain loop)")
            if abs(loss - want) > 1e-2 * abs(want):
                failed.append(f"windows of {window}: {found['name']}'s loss {loss} against {want}")
    for problem in failed:
        say(problem, "ERROR")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

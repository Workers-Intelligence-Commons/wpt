"""Forward and backward numerical parity tests for the fused Triton kernels
of DeltaLoop, HelixLoop Local, Linear Depth Memory (delta and RLS), and
Latent Feedback against their PyTorch reference paths.

Runs on CUDA when WPT_TEST_GPU=1 is set and a CUDA device is available;
on CPU, verifies that all four kernel modules import cleanly without
breaking the PyTorch fallback paths.
"""

import copy
import os

import pytest
import torch

from wpt_model.delta_loop import DeltaLoop
from wpt_model.depth_memory import DepthMemory
from wpt_model.feedback import Feedback
from wpt_model.helix_loop import HelixLocal

CUDA_OK = os.environ.get("WPT_TEST_GPU") == "1" and torch.cuda.is_available()
NEED_CUDA = pytest.mark.skipif(not CUDA_OK, reason="needs a CUDA GPU and WPT_TEST_GPU=1")


def test_triton_kernel_modules_syntax_and_cpu_fallback():
    """All four modules run their PyTorch fallback on CPU without requiring CUDA."""
    torch.manual_seed(0)
    dl = DeltaLoop(heads=4, head_dim=32, rank=8)
    c = torch.randn(2, 8, 4, 32, requires_grad=True)
    out1, p1 = dl(c, None)
    out2, _ = dl(c, p1)
    (out1.sum() + out2.sum()).backward()
    assert c.grad is not None

    hx = HelixLocal(width=64)
    s, d = torch.randn(2, 8, 64, requires_grad=True), torch.randn(2, 8, 64, requires_grad=True)
    sn, gr, ur = hx(s, d)
    (sn.sum() + gr.sum() + ur.sum()).backward()
    assert s.grad is not None and d.grad is not None

    for mode in ("delta", "rls"):
        dm = DepthMemory(width=32, sublayers=2, mode=mode, groups=4, key_dim=4, hidden=16, forget=True, weight=True)
        e = torch.randn(2, 8, 32, requires_grad=True)
        src = dm.start(e)
        h0 = src.input(0)
        src.output(0, h0 * 0.5)
        src.end().sum().backward()
        assert e.grad is not None

    for mode in ("single", "asymmetric"):
        fb = Feedback(width=32, mode=mode)
        b = torch.randn(2, 8, 32, requires_grad=True)
        e = torch.randn(2, 8, 32, requires_grad=True)
        plain = torch.tensor([True] + [False] * 7)
        out = fb(b, e, plain)
        (out[1].sum() if mode == "asymmetric" else out.sum()).backward()
        assert b.grad is not None and e.grad is not None


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_delta_loop_triton_matches_pytorch_forward_and_backward(monkeypatch, dtype):
    import wpt_model.delta_loop as mod

    torch.manual_seed(1)
    ref = DeltaLoop(heads=4, head_dim=64, rank=16).cuda()
    with torch.no_grad():
        ref.erase.weight.normal_(0, 0.1)
        ref.up.weight.normal_(0, 0.1)
        ref.scale.fill_(1.2)
    tri = copy.deepcopy(ref)

    c_ref = torch.randn(2, 16, 4, 64, device="cuda", dtype=dtype, requires_grad=True)
    c_tri = c_ref.detach().clone().requires_grad_(True)
    p_ref = torch.randn(2, 16, 4, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    p_tri = p_ref.detach().clone().requires_grad_(True)
    w_out = torch.randn(2, 16, 256, device="cuda", dtype=torch.float32)
    w_p = torch.randn(2, 16, 4, 64, device="cuda", dtype=torch.float32)

    out_tri, np_tri = tri(c_tri, p_tri)
    ((out_tri.float() * w_out).sum() + (np_tri * w_p).sum()).backward()

    monkeypatch.setattr(mod, "_triton_kernels", lambda: None)
    out_ref, np_ref = ref(c_ref, p_ref)
    ((out_ref.float() * w_out).sum() + (np_ref * w_p).sum()).backward()

    tol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    assert torch.allclose(out_tri.float(), out_ref.float(), rtol=tol[0], atol=tol[1])
    assert torch.allclose(np_tri, np_ref, rtol=tol[0], atol=tol[1])
    assert torch.allclose(c_tri.grad.float(), c_ref.grad.float(), rtol=tol[0], atol=tol[1])
    assert torch.allclose(p_tri.grad, p_ref.grad, rtol=tol[0], atol=tol[1])
    for (n, pt), (_, pr) in zip(tri.named_parameters(), ref.named_parameters()):
        assert torch.allclose(pt.grad.float(), pr.grad.float(), rtol=tol[0], atol=tol[1]), n


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_helix_local_triton_matches_pytorch_forward_and_backward(monkeypatch, dtype):
    import wpt_model.helix_loop as mod

    torch.manual_seed(2)
    ref = HelixLocal(width=256).to(device="cuda", dtype=dtype)
    with torch.no_grad():
        ref.w_u.weight.normal_(0, 0.05)
        ref.w_g.weight.normal_(0, 0.05)
    tri = copy.deepcopy(ref)

    s_ref = torch.randn(2, 16, 256, device="cuda", dtype=dtype, requires_grad=True)
    d_ref = torch.randn(2, 16, 256, device="cuda", dtype=dtype, requires_grad=True)
    s_tri = s_ref.detach().clone().requires_grad_(True)
    d_tri = d_ref.detach().clone().requires_grad_(True)
    w = torch.randn(2, 16, 256, device="cuda", dtype=torch.float32)

    sn_tri, gr_tri, ur_tri = tri(s_tri, d_tri)
    ((sn_tri.float() + 0.3 * gr_tri.float() + 0.5 * ur_tri.float()) * w).sum().backward()

    monkeypatch.setattr(mod, "_triton_kernels", lambda: None)
    sn_ref, gr_ref, ur_ref = ref(s_ref, d_ref)
    ((sn_ref.float() + 0.3 * gr_ref.float() + 0.5 * ur_ref.float()) * w).sum().backward()

    tol = (3e-2, 3e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    for a, b in ((sn_tri, sn_ref), (gr_tri, gr_ref), (ur_tri, ur_ref),
                 (s_tri.grad, s_ref.grad), (d_tri.grad, d_ref.grad)):
        assert torch.allclose(a.float(), b.float(), rtol=tol[0], atol=tol[1])


@NEED_CUDA
@pytest.mark.parametrize("mode", ["delta", "rls"])
@pytest.mark.parametrize("forget,weight", [(False, False), (True, True)])
def test_depth_memory_triton_matches_pytorch_forward_and_backward(monkeypatch, mode, forget, weight):
    import wpt_model.depth_memory as mod

    torch.manual_seed(3)
    ref = DepthMemory(width=64, sublayers=2, mode=mode, groups=4, key_dim=8, hidden=16,
                      forget=forget, weight=weight).cuda()
    tri = copy.deepcopy(ref)

    e_ref = torch.randn(2, 16, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    e_tri = e_ref.detach().clone().requires_grad_(True)
    o0 = torch.randn(2, 16, 64, device="cuda", dtype=torch.float32)
    o1 = torch.randn(2, 16, 64, device="cuda", dtype=torch.float32)
    w = torch.randn(2, 16, 64, device="cuda", dtype=torch.float32)

    def run(dm, emb):
        src = dm.start(emb)
        h0 = src.input(0)
        src.output(0, h0 * 0.2 + o0)
        h1 = src.input(1)
        src.output(1, h1 * 0.2 + o1)
        return src.end()

    out_tri = run(tri, e_tri)
    (out_tri * w).sum().backward()

    monkeypatch.setattr(mod, "_triton_kernels", lambda: None)
    out_ref = run(ref, e_ref)
    (out_ref * w).sum().backward()

    assert torch.allclose(out_tri, out_ref, rtol=1e-4, atol=1e-4)
    assert torch.allclose(e_tri.grad, e_ref.grad, rtol=1e-4, atol=1e-4)
    for (n, pt), (_, pr) in zip(tri.named_parameters(), ref.named_parameters()):
        assert torch.allclose(pt.grad, pr.grad, rtol=1e-4, atol=1e-4), n


@NEED_CUDA
@pytest.mark.parametrize("mode", ["single", "asymmetric"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_feedback_triton_matches_pytorch_forward_and_backward(monkeypatch, mode, dtype):
    import wpt_model.feedback as mod

    torch.manual_seed(4)
    ref = Feedback(width=256, mode=mode).to(device="cuda", dtype=dtype)
    tri = copy.deepcopy(ref)

    b_ref = torch.randn(2, 16, 256, device="cuda", dtype=dtype, requires_grad=True)
    e_ref = torch.randn(2, 16, 256, device="cuda", dtype=dtype, requires_grad=True)
    b_tri = b_ref.detach().clone().requires_grad_(True)
    e_tri = e_ref.detach().clone().requires_grad_(True)
    plain = torch.tensor([[True] + [False] * 15, [True, True] + [False] * 14], device="cuda")
    w = torch.randn(2, 16, 256, device="cuda", dtype=torch.float32)

    out_tri = tri(b_tri, e_tri, plain)
    t_tri = out_tri[1] if mode == "asymmetric" else out_tri
    (t_tri.float() * w).sum().backward()

    monkeypatch.setattr(mod, "_triton_kernels", lambda: None)
    out_ref = ref(b_ref, e_ref, plain)
    t_ref = out_ref[1] if mode == "asymmetric" else out_ref
    (t_ref.float() * w).sum().backward()

    tol = (3e-2, 3e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    w_tol = (5e-2, 5e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    assert torch.allclose(t_tri.float(), t_ref.float(), rtol=tol[0], atol=tol[1])
    assert torch.allclose(b_tri.grad.float(), b_ref.grad.float(), rtol=tol[0], atol=tol[1])
    assert torch.allclose(e_tri.grad.float(), e_ref.grad.float(), rtol=tol[0], atol=tol[1])
    for (n, pt), (_, pr) in zip(tri.named_parameters(), ref.named_parameters()):
        assert torch.allclose(pt.grad.float(), pr.grad.float(), rtol=w_tol[0], atol=w_tol[1]), n


@NEED_CUDA
@pytest.mark.parametrize("chunk", [16, 32, 48, 64])
def test_delta_solve_unit_lower_triton_matches_pytorch_forward_and_backward(chunk):
    from wpt_model.delta_kernels import solve_unit_lower

    torch.manual_seed(5)
    raw = torch.randn(2, 4, 3, chunk, chunk, device="cuda", dtype=torch.float32) * 0.25
    lower_ref = raw.tril(-1).detach().clone().requires_grad_(True)
    lower_tri = lower_ref.detach().clone().requires_grad_(True)
    rhs_ref = torch.randn(2, 4, 3, chunk, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    rhs_tri = rhs_ref.detach().clone().requires_grad_(True)
    w = torch.randn(2, 4, 3, chunk, 128, device="cuda", dtype=torch.float32)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_ref = torch.linalg.solve_triangular(lower_ref, rhs_ref, upper=False, unitriangular=True)
        (out_ref * w).sum().backward()

        out_tri = solve_unit_lower(lower_tri, rhs_tri)
        (out_tri * w).sum().backward()

    assert out_tri.dtype == torch.float32
    assert torch.allclose(out_tri, out_ref, rtol=1e-4, atol=1e-4)
    assert torch.allclose(rhs_tri.grad, rhs_ref.grad, rtol=1e-4, atol=1e-4)
    assert torch.allclose(lower_tri.grad, lower_ref.grad, rtol=1e-4, atol=1e-4)


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_loop_mixture_fused_head_matches_pytorch_forward_and_backward(monkeypatch, dtype):
    import wpt_model.model as mod
    from wpt_model import ModelConfig, WPT

    torch.manual_seed(6)
    cfg = ModelConfig(
        vocab_size=128, block_size=16, window_layers=1, sparse_groups=1, sparse_layers=1,
        d_model=32, attention_heads=2, attention_head_dim=64, n_experts=4, top_k=2,
        expert_width=16, latent_width=16, shared_width=16, engram_layers=(), engram_order=2,
        engram_heads=2, engram_dim=8, engram_table_size=17, residual_groups=10, hash_layers=0,
        loops=1, loop_from=1, loop_layers=2, loop_mixture=2,
    )
    ref = WPT(cfg).cuda()
    tri = copy.deepcopy(ref)
    idx = torch.randint(0, 128, (2, 16), device="cuda")
    tgt = torch.randint(0, 128, (2, 16), device="cuda")

    with torch.autocast("cuda", dtype=dtype, enabled=(dtype == torch.bfloat16)):
        loss_tri = tri(idx, targets=(tgt,))
    loss_tri.backward()

    monkeypatch.setattr(mod, "_fused_mixture", lambda: None)
    with torch.autocast("cuda", dtype=dtype, enabled=(dtype == torch.bfloat16)):
        loss_ref = ref(idx, targets=(tgt,))
    loss_ref.backward()

    tol = (3e-2, 3e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    assert torch.allclose(loss_tri.float(), loss_ref.float(), rtol=tol[0], atol=tol[1])
    assert torch.allclose(tri.head.weight.grad.float(), ref.head.weight.grad.float(), rtol=tol[0], atol=tol[1])

"""The update rule: NorMuon for matrices, AdamW
for vectors, both with cautious weight decay, Adam for tables. Each test
writes the papers' formulas one tensor at a time, and the optimizer, which
batches them, must give the same weights."""

import math

import pytest
import torch

from wpt_model import NorMuonAdamW, orthogonalize
from wpt_utils.device import select_device


def agreeing(update, weight):
    """IMU-1's Eq. 7: the weight decays only where sign(u) = sign(w)."""
    return (torch.sign(update) == torch.sign(weight)).float()


def test_the_newton_schulz_steps_are_deepseek_v4_s_within_fp32_rounding():
    # X <- a X + (b A + c A A) X with A = X X^T, after X / |X|, a wide matrix as it is and a tall one transposed:
    # written out in FP64, the FP32 steps (each sum taken inside its matrix product) stay within their rounding,
    # about 1e-6 for entries near 0.1 (the same distance as each operation rounded on its own)
    from wpt_model.optimizer import NEWTON_SCHULZ
    torch.manual_seed(0)
    for shape in [(8, 32, 64), (5, 64, 32), (2, 48, 48)]:
        G = torch.randn(shape)
        X = G.double()
        tall = X.shape[-2] > X.shape[-1]
        X = X.mT if tall else X
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        for a, b, c in NEWTON_SCHULZ:
            A = X @ X.mT
            X = a * X + (b * A + c * A @ A) @ X
        expected = X.mT if tall else X
        found = orthogonalize(G)
        assert found.dtype == torch.float32
        assert (found.double() - expected).abs().max() < 4e-6


def test_normuon_moves_each_matrix_of_a_batch_as_its_algorithm_moves_it_alone():
    # NorMuon's Algorithm 1 for each matrix of each view on its own, with the Nesterov momentum and the RMS of
    # 0.18 WPT keeps, and cautious decay: grouping matrices of the same rows and columns changes nothing but speed
    torch.manual_seed(0)
    views = [(1, 6, 4), (1, 6, 4), (3, 6, 4), (2, 4, 6), (1, 8, 8), (1, 3, 8), (2, 3, 8)]
    parameters = [torch.nn.Parameter(torch.randn(view[0] * view[1], view[2])) for view in views]
    lr, wd, mu = 0.1, 0.1, 0.95
    rule = NorMuonAdamW([(str(i), p, "matrix", view) for i, (p, view) in enumerate(zip(parameters, views))], lr, wd, mu)
    weights = [p.detach().clone().view(view) for p, view in zip(parameters, views)]
    momenta = [torch.zeros_like(w) for w in weights]
    neurons = [torch.zeros(view[:2]) for view in views]
    for _ in range(3):
        for i, (p, view) in enumerate(zip(parameters, views)):
            p.grad = torch.randn_like(p)
            grad = p.grad.view(view)
            momenta[i] = mu * momenta[i] + grad
            for j in range(view[0]):
                O = orthogonalize((grad[j] + mu * momenta[i][j])[None])[0]
                neurons[i][j] = 0.95 * neurons[i][j] + 0.05 * (O * O).mean(dim=1)
                O = O / (neurons[i][j].sqrt() + 1e-8)[:, None]
                u = 0.18 * math.sqrt(O.numel()) * O / O.norm()
                weights[i][j] = weights[i][j] - lr * (u + wd * agreeing(u, weights[i][j]) * weights[i][j])
        rule.step()
    for p, w in zip(parameters, weights):
        assert torch.allclose(p.detach(), w.view(p.shape), atol=1e-5)


def test_adamw_decays_only_where_its_update_agrees_and_tables_never_and_a_weight_without_gradient_waits():
    # AdamW with bias correction and cautious decay; Adam for a table at table_lr_factor times the rate, without
    # decay; a weight the loss did not reach in an update keeps its value and its count
    torch.manual_seed(0)
    vector, table, idle = (torch.nn.Parameter(torch.randn(16)) for _ in range(3))
    lr, wd, eps, (beta1, beta2) = 0.01, 0.5, 1e-8, (0.9, 0.95)
    rule = NorMuonAdamW([("vector", vector, "vector", None), ("idle", idle, "vector", None),
                         ("table", table, "table", None)], lr, wd, table_lr_factor=5.0)
    expected = {"vector": vector.detach().clone(), "table": table.detach().clone()}
    moments = {name: [torch.zeros(16), torch.zeros(16)] for name in expected}
    idle_before = idle.detach().clone()
    for step in (1, 2, 3):
        for name, p in (("vector", vector), ("table", table)):
            p.grad = torch.randn(16)
            mean, square = moments[name]
            mean.mul_(beta1).add_((1 - beta1) * p.grad)
            square.mul_(beta2).add_((1 - beta2) * p.grad ** 2)
            u = (mean / (1 - beta1 ** step)) / ((square / (1 - beta2 ** step)).sqrt() + eps)
            w = expected[name]
            if name == "vector":
                expected[name] = w - lr * (u + wd * agreeing(u, w) * w)
            else:
                expected[name] = w - 5.0 * lr * u
        idle.grad = torch.randn(16) if step == 3 else None
        rule.step()
    assert torch.allclose(vector.detach(), expected["vector"], atol=1e-6)
    assert torch.allclose(table.detach(), expected["table"], atol=1e-6)
    assert rule.state[vector]["step"] == 3 and rule.state[idle]["step"] == 1
    assert not torch.equal(idle.detach(), idle_before)  # it moved once, at its one gradient
    assert type(rule.state[vector]["step"]) is int  # a number, so a checkpoint reads on any device


@pytest.mark.skipif(select_device().type == "cpu", reason="needs a GPU")
def test_a_state_moves_between_the_cpu_and_a_gpu_and_the_update_stays_the_same():
    # the same update on every device within rounding, and a run resumes on another
    device = select_device()

    def made(on):
        torch.manual_seed(0)
        matrix = torch.nn.Parameter(torch.randn(12, 8, device=on))
        vector = torch.nn.Parameter(torch.randn(8, device=on))
        return [matrix, vector], NorMuonAdamW([("m", matrix, "matrix", (2, 6, 8)), ("v", vector, "vector", None)],
                                               0.01, 0.1)

    grads = [[torch.randn(12, 8), torch.randn(8)] for _ in range(2)]
    cpu, cpu_rule = made("cpu")
    gpu, gpu_rule = made(device)
    for p, g in zip(cpu, grads[0]):
        p.grad = g.clone()
    cpu_rule.step()
    gpu_rule.load_state_dict(cpu_rule.state_dict())  # the first update's state, continued on the GPU
    with torch.no_grad():
        for p, q in zip(gpu, cpu):
            p.copy_(q)
    for parameters, step in ((cpu, cpu_rule.step), (gpu, gpu_rule.step)):
        for p, g in zip(parameters, grads[1]):
            p.grad = g.to(p.device)
        step()
    for p, q in zip(cpu, gpu):
        assert torch.allclose(p.detach(), q.detach().cpu(), atol=1e-4)


def test_each_role_runs_at_its_own_share_of_the_rate():
    matrix, vector, table = (torch.nn.Parameter(torch.randn(*shape)) for shape in ((6, 8), (8,), (5, 4)))
    rule = NorMuonAdamW([("m", matrix, "matrix", (1, 6, 8)), ("v", vector, "vector", None),
                         ("t", table, "table", None)], 0.01, 0.1, table_lr_factor=5.0, vector_lr_factor=0.25)
    assert [group["lr"] for group in rule.param_groups] == [0.01, 0.01 * 0.25, 0.01 * 5.0]


@pytest.mark.parametrize("neurons, cautious", [(False, True), (True, False)])
def test_muon_s_update_and_the_decay_everywhere_follow_their_algorithms(neurons, cautious):
    # neurons=False: Muon, each matrix to the RMS of 0.18 with no row normalized; cautious=False: decay everywhere
    torch.manual_seed(0)
    view = (2, 6, 4)
    p = torch.nn.Parameter(torch.randn(12, 4))
    lr, wd, mu = 0.1, 0.1, 0.95
    rule = NorMuonAdamW([("w", p, "matrix", view)], lr, wd, mu, neurons=neurons, cautious=cautious)
    weight, momentum, rows = p.detach().clone().view(view), torch.zeros(view), torch.zeros(view[:2])
    for _ in range(3):
        p.grad = torch.randn_like(p)
        grad = p.grad.view(view)
        momentum = mu * momentum + grad
        for j in range(view[0]):
            O = orthogonalize((grad[j] + mu * momentum[j])[None])[0]
            rows[j] = 0.95 * rows[j] + 0.05 * (O * O).mean(dim=1)
            if neurons:
                O = O / (rows[j].sqrt() + 1e-8)[:, None]
            u = 0.18 * math.sqrt(O.numel()) * O / O.norm()
            kept = agreeing(u, weight[j]) if cautious else torch.ones_like(u)
            weight[j] = weight[j] - lr * (u + wd * kept * weight[j])
        rule.step()
    assert torch.allclose(p.detach(), weight.view(p.shape), atol=1e-5)


@pytest.mark.parametrize("radial_decay", [False, True])
def test_muongs_takes_each_matrix_s_part_along_itself_out_of_its_update(radial_decay):
    # MuonGS's Algorithm 1 on NorMuon's update, each head on its own: U - (<W, U>_F / |W|_F^2) W, no scaling back,
    # no decay on the matrix unless radial_decay (then the cautious decay after the step); a head at 0 stays as
    # NorMuon moves it. Each head's step is tangent to it, so without decay its norm grows
    torch.manual_seed(0)
    view = (3, 6, 4)
    p = torch.nn.Parameter(torch.randn(18, 4))
    with torch.no_grad():
        p[12:] = 0  # the third head at 0
    lr, wd, mu = 0.1, 0.1, 0.95
    rule = NorMuonAdamW([("w", p, "matrix", view)], lr, wd, mu, radial="remove", radial_decay=radial_decay)
    weight, momentum, rows = p.detach().clone().view(view), torch.zeros(view), torch.zeros(view[:2])
    for _ in range(3):
        p.grad = torch.randn_like(p)
        grad = p.grad.view(view)
        momentum = mu * momentum + grad
        for j in range(view[0]):
            O = orthogonalize((grad[j] + mu * momentum[j])[None])[0]
            rows[j] = 0.95 * rows[j] + 0.05 * (O * O).mean(dim=1)
            O = O / (rows[j].sqrt() + 1e-8)[:, None]
            u = 0.18 * math.sqrt(O.numel()) * O / O.norm()
            if weight[j].any():
                u = u - (weight[j] * u).sum() / weight[j].square().sum() * weight[j]
                assert abs((weight[j] * u).sum()) < 1e-5
            if radial_decay:
                u = u + wd * agreeing(u, weight[j]) * weight[j]
            before = weight[j].norm()
            weight[j] = weight[j] - lr * u
            if not radial_decay:
                assert weight[j].norm() >= before
        rule.step()
    assert torch.allclose(p.detach(), weight.view(p.shape), atol=1e-5)


def test_each_matrix_accumulates_the_rate_over_its_norm_and_its_weights_do_not_change():
    # accumulate: C += lr 0.18 sqrt(rows columns) / |W|_F, W before the update, a head at 0 adding nothing; the
    # weights move as without it
    torch.manual_seed(0)
    view = (2, 6, 4)
    p, q = (torch.nn.Parameter(torch.randn(12, 4)) for _ in range(2))
    with torch.no_grad():
        p[6:] = 0
        q.copy_(p)
    counting = NorMuonAdamW([("w", p, "matrix", view)], 0.1, 0.1, accumulate=True)
    plain = NorMuonAdamW([("w", q, "matrix", view)], 0.1, 0.1)
    assert counting.accumulated() is None and plain.accumulated() is None
    expected = torch.zeros(2)
    for _ in range(3):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
        norms = p.detach().view(view).norm(dim=(1, 2))
        expected += torch.where(norms > 0, 0.1 * 0.18 * math.sqrt(24) / norms.clamp_min(1e-30), 0.0)
        counting.step()
        plain.step()
    assert torch.equal(p, q)
    found = counting.accumulated()
    assert found["mean"] == pytest.approx(expected.mean().item(), rel=1e-5)
    assert found["min"] == pytest.approx(expected.min().item(), rel=1e-5)  # the head at 0 from its second update
    assert found["max"] == pytest.approx(expected.max().item(), rel=1e-5)
    assert found["weight_rms"] == pytest.approx(p.detach().square().mean().sqrt().item(), rel=1e-5)


def test_muonh_keeps_each_matrix_on_its_initial_frobenius_sphere_and_resumes():
    # MuonH (arXiv 2603.28743, Eq. 2): W+ = c_W (W - lr G_hat) / ||W - lr G_hat||_F with G_hat = c_W O / ||O||_F,
    # preserving c_W = ||W_0||_F across steps and across state_dict checkpoint resume; zero matrices stay unfrozen
    torch.manual_seed(0)
    view = (3, 6, 4)
    p = torch.nn.Parameter(torch.randn(18, 4))
    with torch.no_grad():
        p[12:] = 0  # third head starts at 0: must still move, not freeze
    init_radii = p.detach().view(view).norm(dim=(1, 2))
    lr, wd, mu = 0.05, 0.1, 0.95
    rule = NorMuonAdamW([("w", p, "matrix", view)], lr, wd, mu, radial="sphere")
    assert rule.param_groups[0]["weight_decay"] == 0.0  # no decay by default on the sphere
    # Match exact Eq. 2 for 2 steps, then resume into a fresh optimizer for step 3
    weight = p.detach().clone().view(view)
    momentum, rows = torch.zeros(view), torch.zeros(view[:2])
    grads = [torch.randn_like(p) for _ in range(3)]
    for step, g in enumerate(grads):
        p.grad = g.clone()
        grad = g.view(view)
        momentum = mu * momentum + grad
        for j in range(view[0]):
            O = orthogonalize((grad[j] + mu * momentum[j])[None])[0]
            rows[j] = 0.95 * rows[j] + 0.05 * (O * O).mean(dim=1)
            O = O / (rows[j].sqrt() + 1e-8)[:, None]
            if init_radii[j] > 0:
                g_hat = init_radii[j] * O / O.norm()
                tilde = weight[j] - lr * g_hat
                weight[j] = init_radii[j] * tilde / tilde.norm()
            else:
                u = 0.18 * math.sqrt(O.numel()) * O / O.norm()
                weight[j] = weight[j] - lr * u
        rule.step()
        if step == 1:
            saved = rule.state_dict()
            rule = NorMuonAdamW([("w", p, "matrix", view)], lr, wd, mu, radial="sphere")
            rule.load_state_dict(saved)
    torch.testing.assert_close(p.detach(), weight.view(p.shape), atol=1e-5, rtol=1e-5)
    final_radii = p.detach().view(view).norm(dim=(1, 2))
    torch.testing.assert_close(final_radii[:2], init_radii[:2], atol=1e-5, rtol=1e-5)
    assert final_radii[2] > 0  # zero-init matrix moved


def test_radial_takes_keep_remove_or_sphere_and_its_decay_not_with_keep():
    p = torch.nn.Parameter(torch.randn(4, 4))
    with pytest.raises(ValueError, match=r"radial 'tangent': one of keep, remove, sphere"):
        NorMuonAdamW([("w", p, "matrix", (1, 4, 4))], 0.1, 0.1, radial="tangent")
    with pytest.raises(ValueError, match=r"radial_decay: only with radial \"remove\" or \"sphere\""):
        NorMuonAdamW([("w", p, "matrix", (1, 4, 4))], 0.1, 0.1, radial_decay=True)

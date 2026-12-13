"""Mandatory Level 4A temporal invariant tests (`test_L4A_01` through `test_L4A_07`, Spec v4.1.0-locked)."""

from __future__ import annotations

import math

import numpy as np

from spring_cell import CellState, NetworkConfig, PredictiveSpringNetwork
from spring_cell.layer import activation_exact_deriv_vec
from spring_cell.temporal_config import TemporalConfig
from spring_cell.temporal_network import TemporalSpringNetwork


def test_L4A_01_static_parity_zero_lambda() -> None:
    """At lambda_bank=(0.0,), TemporalSpringNetwork matches PredictiveSpringNetwork (v2.5.0) < 1e-12 over 50 steps."""
    for layer_sizes, init_active in (([3, 8, 2], [5]), ([3, 6, 5, 2], [4, 3])):
        cfg_l2 = NetworkConfig(auto_wake=True, t_confirm=5, t_stagnate=10, t_grace=20, t_ramp=3, t_cooldown=20, b_wake=2)
        cfg_l4 = TemporalConfig(
            lambda_bank=(0.0,),
            auto_wake=True,
            t_confirm=5,
            t_stagnate=10,
            t_grace=20,
            t_ramp=3,
            t_cooldown=20,
            b_wake=2,
        )
        net_l2 = PredictiveSpringNetwork(layer_sizes, init_active, config=cfg_l2, seed=2026401)
        net_l4 = TemporalSpringNetwork(layer_sizes, init_active, config=cfg_l4, seed=2026401)

        rng = np.random.default_rng(20264010)
        max_diff = 0.0
        for step_idx in range(50):
            x = rng.uniform(-1.0, 1.0, size=3)
            y = rng.uniform(-0.75, 0.75, size=2)
            mask = np.array([1.0, 0.0]) if step_idx % 2 == 0 else np.array([0.0, 1.0])
            d2 = net_l2.step(x, y, output_mask=mask)
            d4 = net_l4.step(x, y, output_mask=mask)

            max_diff = max(
                max_diff,
                float(np.max(np.abs(d2.y_pred - d4.y_pred))),
                abs(d2.output_error_ema - d4.output_error_ema),
                abs(d2.final_energy - d4.final_energy),
            )
            assert d2.active_counts == d4.active_counts
            assert d2.maturing_counts == d4.maturing_counts
            assert d2.dormant_counts == d4.dormant_counts

        for l2, l4 in zip(net_l2.layers, net_l4.layers, strict=True):
            max_diff = max(
                max_diff,
                float(np.max(np.abs(l2.W - l4.W))),
                float(np.max(np.abs(l2.W0 - l4.W0))),
                float(np.max(np.abs(l2.K - l4.K))),
                float(np.max(np.abs(l2.U - l4.U))),
                float(np.max(np.abs(l2.b - l4.b))),
                float(np.max(np.abs(l2.b0 - l4.b0))),
                float(np.max(np.abs(l2.kb - l4.kb))),
                float(np.max(np.abs(l2.error_ema - l4.error_ema))),
            )

        assert max_diff < 1e-12


def test_L4A_02_eligibility_trace_exact_gradient() -> None:
    """Verify a_j * f'(Theta_{t,j}) * psi_{t,ji} == d(mu_hat_{t,j})/d(W_{ji}) < 1e-7 across 6 steps for all lambdas."""
    bank = (0.00, 0.60, 0.85, -0.80)
    cfg = TemporalConfig(lambda_bank=bank, auto_wake=False)
    net = TemporalSpringNetwork([3, 8, 1], [8], config=cfg, seed=2026402)
    rng = np.random.default_rng(20264020)
    seq = [rng.uniform(-1.0, 1.0, size=3) for _ in range(6)]

    hid = net.layers[0]
    w_base = hid.W.copy()

    # Forward sequence of 6 steps and extract exact eligibility-trace gradient at t = 5.
    net.reset_state()
    theta_last = np.zeros(8, dtype=np.float64)
    for x_t in seq:
        _, theta_last = hid.forward_temporal(x_t)
    a_vec = hid.gates()
    f_prime = activation_exact_deriv_vec(theta_last, cfg.activation)
    grad_elig = (a_vec * f_prime)[:, None] * hid.psi

    # Central finite differences of true multi-step rollout d(mu_hat_5)/d(W_{j,i}) (without BPTT).
    eps = 1e-6
    max_err = 0.0
    for j in range(8):
        for i in range(3):
            hid.W = w_base.copy()
            hid.W[j, i] += eps
            hid.reset_state()
            y_plus = np.zeros(8, dtype=np.float64)
            for x_t in seq:
                y_plus, _ = hid.forward_temporal(x_t)

            hid.W = w_base.copy()
            hid.W[j, i] -= eps
            hid.reset_state()
            y_minus = np.zeros(8, dtype=np.float64)
            for x_t in seq:
                y_minus, _ = hid.forward_temporal(x_t)

            fd_val = float((y_plus[j] - y_minus[j]) / (2.0 * eps))
            err = abs(float(grad_elig[j, i]) - fd_val)
            max_err = max(max_err, err)

    assert max_err < 1e-7


def test_L4A_03_dormant_isolation_and_reset_state() -> None:
    """DORMANT cells stay bitwise 0.0 across (v, psi, x_bar) and springs; reset_state() clears ONLY working memory."""
    cfg = TemporalConfig(auto_wake=False)
    net = TemporalSpringNetwork([3, 8, 2], [4], config=cfg, seed=2026403)
    rng = np.random.default_rng(20264030)

    for _ in range(15):
        net.observe(rng.normal(0.0, 1.0, size=3))
        net.step(rng.normal(0.0, 1.0, size=3), rng.uniform(-0.75, 0.75, size=2))

    hid = net.layers[0]
    out = net.layers[1]
    dorm = slice(4, 8)
    assert all(s is CellState.DORMANT for s in hid.cell_states()[dorm])

    # Dormant working memory & springs strictly bitwise 0.0.
    for arr in (
        hid.v[dorm],
        hid.psi[dorm],
        hid.x_bar[dorm],
        hid.W[dorm],
        hid.W0[dorm],
        hid.K[dorm],
        hid.U[dorm],
        hid.b[dorm],
        hid.b0[dorm],
        hid.kb[dorm],
        hid.error_ema[dorm],
        out.W[:, dorm],
        out.W0[:, dorm],
        out.K[:, dorm],
        out.U[:, dorm],
        out.psi[:, dorm],
        out.x_bar[:, dorm],
    ):
        assert np.array_equal(arr, np.zeros_like(arr))

    # Active working memory is non-zero before reset_state().
    assert float(np.max(np.abs(hid.v[:4]))) > 0.0
    assert float(np.max(np.abs(hid.psi[:4]))) > 0.0
    assert float(np.max(np.abs(hid.x_bar[:4]))) > 0.0

    # Snapshot all persistent state before reset_state().
    w_snap = [l.W.copy() for l in net.layers]
    k_snap = [l.K.copy() for l in net.layers]
    b_snap = [l.b.copy() for l in net.layers]
    ema_snap = [l.error_ema.copy() for l in net.layers]
    tau_snap = [l.tau.copy() for l in net.layers]
    out_ema_snap = net.output_error_ema
    streak_snap = net.controller.high_error_streak

    net.reset_state()

    for l_idx, layer in enumerate(net.layers):
        assert np.array_equal(layer.v, np.zeros_like(layer.v))
        assert np.array_equal(layer.psi, np.zeros_like(layer.psi))
        assert np.array_equal(layer.x_bar, np.zeros_like(layer.x_bar))
        assert np.array_equal(layer.W, w_snap[l_idx])
        assert np.array_equal(layer.K, k_snap[l_idx])
        assert np.array_equal(layer.b, b_snap[l_idx])
        assert np.array_equal(layer.error_ema, ema_snap[l_idx])
        assert np.array_equal(layer.tau, tau_snap[l_idx])
    assert net.output_error_ema == out_ema_snap
    assert net.controller.high_error_streak == streak_snap


def test_L4A_04_observe_freeze_and_energy_descent() -> None:
    """observe(x) freezes all springs/counters bitwise; temporal PC inference monotonically lowers F by >50%."""
    # Part 1: Full freeze of springs & counters during observe(x).
    cfg = TemporalConfig(t_infer=20, auto_wake=True)
    net_obs = TemporalSpringNetwork([4, 6, 6, 2], [4, 4], config=cfg, seed=2026404)
    net_obs.wake_layer_batch(0, 2)

    w_before = [l.W.copy() for l in net_obs.layers]
    k_before = [l.K.copy() for l in net_obs.layers]
    ema_before = [l.error_ema.copy() for l in net_obs.layers]
    tau_before = [l.tau.copy() for l in net_obs.layers]
    out_ema_before = net_obs.output_error_ema
    cd_before = net_obs.controller.cooldown_remaining
    streak_before = net_obs.controller.high_error_streak

    rng = np.random.default_rng(20264040)
    for _ in range(10):
        y_hat = net_obs.observe(rng.uniform(-1.0, 1.0, size=4))
        assert y_hat.shape == (2,) and np.all(np.isfinite(y_hat))

    for l_idx, layer in enumerate(net_obs.layers):
        assert np.array_equal(layer.W, w_before[l_idx])
        assert np.array_equal(layer.K, k_before[l_idx])
        assert np.array_equal(layer.error_ema, ema_before[l_idx])
        assert np.array_equal(layer.tau, tau_before[l_idx])
    assert net_obs.output_error_ema == out_ema_before
    assert net_obs.controller.cooldown_remaining == cd_before
    assert net_obs.controller.high_error_streak == streak_before
    assert float(np.max(np.abs(net_obs.layers[0].v))) > 0.0

    # Part 2: Monotonic free-energy descent under large stress weights with active temporal memory v_{t-1} != 0.
    cfg_stress = TemporalConfig(t_infer=20, auto_wake=False)
    net_s = TemporalSpringNetwork([4, 6, 6, 2], [6, 6], config=cfg_stress, seed=20264041)
    rng_s = np.random.default_rng(20264042)
    for layer in net_s.layers:
        layer.W = rng_s.normal(0.0, 2.0, size=layer.W.shape).astype(np.float64)
        layer.b[:] = 0.0

    # Build non-zero temporal working memory v_{t-1} before the target step.
    net_s.observe(rng_s.uniform(-0.008, 0.008, size=4))
    net_s.observe(rng_s.uniform(-0.008, 0.008, size=4))
    assert float(np.max(np.abs(net_s.layers[0].v))) > 0.0

    x_t = rng_s.uniform(-0.008, 0.008, size=4)
    y_pred_init = net_s.predict(x_t)
    assert float(np.max(np.abs(y_pred_init))) < 0.85

    target = np.where(y_pred_init >= 0.0, -0.75, 0.75)
    diag = net_s.step(x_t, target)

    energies = np.asarray(diag.energy_trace, dtype=np.float64)
    assert energies.size >= 2
    assert np.all(np.isfinite(energies))
    for s in range(energies.size - 1):
        assert energies[s + 1] <= energies[s] + 1e-12
    assert diag.final_energy < diag.initial_energy * 0.5


def test_L4A_05_silent_wake_and_temporal_noise_recycling() -> None:
    """Silent wake causes bitwise 0.0 perturbation; 100% (9/9) temporal pure-noise cells recycle atomically."""
    # Part 1: Silent wake with active non-zero membrane potentials.
    cfg_sw = TemporalConfig(auto_wake=False)
    net_sw = TemporalSpringNetwork([3, 8, 2], [3], config=cfg_sw, seed=2026405)
    rng_sw = np.random.default_rng(20264050)
    for _ in range(15):
        net_sw.observe(rng_sw.normal(0.0, 1.0, size=3))
        net_sw.step(rng_sw.normal(0.0, 1.0, size=3), rng_sw.uniform(-0.75, 0.75, size=2))

    x_batch = rng_sw.normal(0.0, 1.0, size=(32, 3))
    preds_before = np.array([net_sw.predict(x) for x in x_batch], dtype=np.float64)

    woken = net_sw.wake_layer_batch(layer_idx=0, count=3)
    assert woken == [3, 4, 5]
    # Woken working memory and outgoing weights/traces strictly bitwise 0.0.
    assert np.array_equal(net_sw.layers[0].v[woken], np.zeros(3, dtype=np.float64))
    assert np.array_equal(net_sw.layers[0].psi[woken], np.zeros((3, 3), dtype=np.float64))
    assert np.array_equal(net_sw.layers[0].x_bar[woken], np.zeros((3, 3), dtype=np.float64))
    assert np.array_equal(net_sw.layers[1].W[:, woken], np.zeros((2, 3), dtype=np.float64))
    assert np.array_equal(net_sw.layers[1].psi[:, woken], np.zeros((2, 3), dtype=np.float64))

    # Non-vacuous check: woken cells produce non-zero hidden activations on peek_forward.
    h_after, _, _ = net_sw.layers[0].peek_forward(x_batch[0])
    assert float(np.max(np.abs(h_after[woken]))) > 0.0

    preds_after = np.array([net_sw.predict(x) for x in x_batch], dtype=np.float64)
    assert float(np.max(np.abs(preds_after - preds_before))) == 0.0

    # Part 2: Multi-seed temporal pure-noise recycling (3 seeds x 3 woken cells = 9/9).
    cfg_rec = TemporalConfig(auto_wake=False)
    for seed_idx in range(3):
        net_n = TemporalSpringNetwork([3, 6, 1], [3], config=cfg_rec, seed=20264051 + seed_idx)
        woken_n = net_n.wake_layer_batch(layer_idx=0, count=3)
        assert woken_n == [3, 4, 5]
        rng_n = np.random.default_rng(20264052 + seed_idx * 10)
        for ep in range(cfg_rec.t_grace):
            net_n.reset_state()
            net_n.observe(rng_n.normal(0.0, 1.0, size=3))
            net_n.observe(rng_n.normal(0.0, 1.0, size=3))
            y_noise = np.array([float(rng_n.uniform(-0.85, 0.85))], dtype=np.float64)
            net_n.step(rng_n.normal(0.0, 1.0, size=3), y_noise)
            if ep < cfg_rec.t_grace - 1:
                assert net_n.maturing_counts()[0] == 3

        hid_n = net_n.layers[0]
        out_n = net_n.layers[1]
        assert net_n.dormant_counts()[0] == 3
        assert net_n.maturing_counts()[0] == 0
        assert all(hid_n.cell_states()[idx] is CellState.DORMANT for idx in woken_n)
        for arr in (
            hid_n.W[woken_n],
            hid_n.W0[woken_n],
            hid_n.K[woken_n],
            hid_n.U[woken_n],
            hid_n.b[woken_n],
            hid_n.b0[woken_n],
            hid_n.kb[woken_n],
            hid_n.v[woken_n],
            hid_n.psi[woken_n],
            hid_n.x_bar[woken_n],
            hid_n.error_ema[woken_n],
            hid_n.benefit_count[woken_n],
            hid_n.skill_count[woken_n],
            out_n.W[:, woken_n],
            out_n.W0[:, woken_n],
            out_n.K[:, woken_n],
            out_n.U[:, woken_n],
            out_n.psi[:, woken_n],
            out_n.x_bar[:, woken_n],
        ):
            assert np.array_equal(arr, np.zeros_like(arr))


def test_L4A_06_delayed_nonlinear_recall() -> None:
    """Learn 2-step delayed nonlinear XOR recall (x0 at t=0, zeros at t=1,2, target at t=2) to MSE < 0.02."""
    cfg = TemporalConfig(auto_wake=False)
    net = TemporalSpringNetwork([2, 12, 1], [12], config=cfg, seed=2026406)
    rng = np.random.default_rng(20264060)
    zero_in = np.zeros(2, dtype=np.float64)

    for _ in range(5000):
        x0 = rng.uniform(-1.0, 1.0, size=2)
        y = np.array([0.75 * math.tanh(3.0 * float(x0[0] * x0[1]))], dtype=np.float64)
        net.reset_state()
        net.observe(x0)
        net.observe(zero_in)
        net.step(zero_in, y)

    net.relax(steps=20)
    sq_errs = []
    sign_matches = []
    for _ in range(300):
        x0 = rng.uniform(-1.0, 1.0, size=2)
        y_true = 0.75 * math.tanh(3.0 * float(x0[0] * x0[1]))
        net.reset_state()
        net.observe(x0)
        net.observe(zero_in)
        y_pred = float(net.observe(zero_in)[0])
        sq_errs.append((y_pred - y_true) ** 2)
        if abs(y_true) > 0.1:
            sign_matches.append((y_pred > 0.0) == (y_true > 0.0))

    eval_mse = float(np.mean(sq_errs))
    sign_acc = float(np.mean(sign_matches))
    mean_k_eff = float(np.mean(net.layers[0].effective_stiffness()))
    assert eval_mse < 0.02
    assert sign_acc > 0.90
    assert mean_k_eff > 0.25


def test_L4A_07_cross_time_xor() -> None:
    """Learn single-channel cross-time XOR (s1 at t=0, 0 at t=1, s2 at t=2, y=-0.75*s1*s2) to MSE < 0.02 and 100% acc."""
    cfg = TemporalConfig(auto_wake=False)
    net = TemporalSpringNetwork([1, 8, 1], [8], config=cfg, seed=2026407)
    rng = np.random.default_rng(20264070)
    zero_in = np.zeros(1, dtype=np.float64)
    pairs = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]

    for _ in range(3000):
        s1, s2 = pairs[int(rng.integers(0, 4))]
        y = np.array([-0.75 * s1 * s2], dtype=np.float64)
        net.reset_state()
        net.observe(np.array([s1], dtype=np.float64))
        net.observe(zero_in)
        net.step(np.array([s2], dtype=np.float64), y)

    net.relax(steps=20)
    sq_errs = []
    correct = 0
    for s1, s2 in pairs:
        y_true = -0.75 * s1 * s2
        net.reset_state()
        net.observe(np.array([s1], dtype=np.float64))
        net.observe(zero_in)
        y_pred = float(net.observe(np.array([s2], dtype=np.float64))[0])
        sq_errs.append((y_pred - y_true) ** 2)
        if (y_pred > 0.0) == (y_true > 0.0):
            correct += 1

    eval_mse = float(np.mean(sq_errs))
    sign_acc = correct / float(len(pairs))
    assert eval_mse < 0.02
    assert sign_acc == 1.0

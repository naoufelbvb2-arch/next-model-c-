"""Mandatory Level 4B invariant tests (`test_L4B_01` through `test_L4B_05`, Spec v4.3.1-locked)."""

from __future__ import annotations

import numpy as np

from spring_cell import CellState
from spring_cell.temporal_config import TemporalConfig
from spring_cell.temporal_network import TemporalSpringNetwork
from spring_cell.temporal_topk_config import TemporalTopKConfig
from spring_cell.temporal_topk_network import TemporalTopKSpringNetwork


def test_L4B_01_parity_with_level4a_when_topk_disabled() -> None:
    """When top_k=None and freeze_output_bias=False, TemporalTopKSpringNetwork matches Level 4A < 1e-12."""
    for layer_sizes, init_active in (([3, 8, 2], [5]), ([3, 6, 5, 2], [4, 3])):
        cfg_4a = TemporalConfig(
            auto_wake=True,
            t_confirm=5,
            t_stagnate=10,
            t_grace=20,
            t_ramp=3,
            t_cooldown=20,
            b_wake=2,
        )
        cfg_4b = TemporalTopKConfig(
            top_k=None,
            freeze_output_bias=False,
            auto_wake=True,
            t_confirm=5,
            t_stagnate=10,
            t_grace=20,
            t_ramp=3,
            t_cooldown=20,
            b_wake=2,
        )
        net_4a = TemporalSpringNetwork(layer_sizes, init_active, config=cfg_4a, seed=20264201)
        net_4b = TemporalTopKSpringNetwork(layer_sizes, init_active, config=cfg_4b, seed=20264201)

        rng = np.random.default_rng(202642010)
        max_diff = 0.0
        for step_idx in range(30):
            if step_idx % 6 == 0:
                net_4a.reset_state()
                net_4b.reset_state()
            x = rng.uniform(-1.0, 1.0, size=3)
            if step_idx % 3 != 2:
                y4a = net_4a.observe(x)
                y4b = net_4b.observe(x)
                max_diff = max(max_diff, float(np.max(np.abs(y4a - y4b))))
            else:
                y = rng.uniform(-0.75, 0.75, size=2)
                d4a = net_4a.step(x, y)
                d4b = net_4b.step(x, y)
                max_diff = max(
                    max_diff,
                    float(np.max(np.abs(d4a.y_pred - d4b.y_pred))),
                    abs(d4a.output_error_ema - d4b.output_error_ema),
                    abs(d4a.final_energy - d4b.final_energy),
                )
                assert d4a.active_counts == d4b.active_counts
                assert d4a.maturing_counts == d4b.maturing_counts
                assert d4a.dormant_counts == d4b.dormant_counts

        for la, lb in zip(net_4a.layers, net_4b.layers, strict=True):
            max_diff = max(
                max_diff,
                float(np.max(np.abs(la.W - lb.W))),
                float(np.max(np.abs(la.W0 - lb.W0))),
                float(np.max(np.abs(la.K - lb.K))),
                float(np.max(np.abs(la.U - lb.U))),
                float(np.max(np.abs(la.b - lb.b))),
                float(np.max(np.abs(la.b0 - lb.b0))),
                float(np.max(np.abs(la.kb - lb.kb))),
                float(np.max(np.abs(la.v - lb.v))),
                float(np.max(np.abs(la.psi - lb.psi))),
                float(np.max(np.abs(la.x_bar - lb.x_bar))),
                float(np.max(np.abs(la.error_ema - lb.error_ema))),
            )

        assert max_diff < 1e-12


def test_L4B_02_dormant_isolation_and_silent_wake_under_topk() -> None:
    """DORMANT prototypes stay 0.0; wake_cells() under top_k=4 gives bitwise 0.0 perturbation and never displaces ACTIVE."""
    cfg = TemporalTopKConfig(top_k=4, sim_threshold=0.30, proto_warmup_steps=5, auto_wake=False)
    net = TemporalTopKSpringNetwork([5, 10, 1], [6], config=cfg, seed=20264202)
    rng = np.random.default_rng(202642020)

    # Train briefly so ACTIVE cells 0..5 build distinct non-zero prototypes and working memory.
    for _ in range(30):
        net.reset_state()
        x0 = np.array([float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)), 1.0, 0.0, 0.0])
        net.observe(x0)
        net.step(np.zeros(5), np.array([float(rng.uniform(-0.7, 0.7))]))

    hid = net.layers[0]
    out = net.layers[1]
    dorm = slice(6, 10)
    assert all(s is CellState.DORMANT for s in hid.cell_states()[dorm])
    assert np.array_equal(hid.prototypes[dorm], np.zeros((4, 5), dtype=np.float64))
    assert np.array_equal(hid.proto_steps[dorm], np.zeros(4, dtype=np.int64))
    assert np.array_equal(hid.v[dorm], np.zeros(4, dtype=np.float64))

    # Build a 32-input probe batch and capture predictions + ACTIVE winners before wake.
    x_batch = np.zeros((32, 5), dtype=np.float64)
    x_batch[:, :2] = rng.uniform(-1.0, 1.0, size=(32, 2))
    x_batch[:, 2] = 1.0

    preds_before = []
    active_winners_before = []
    for x in x_batch:
        preds_before.append(net.predict(x))
        active_winners_before.append(net.last_route_masks[0][:6].copy())
    preds_before_arr = np.array(preds_before, dtype=np.float64)

    woken = net.wake_layer_batch(layer_idx=0, count=3)
    # Dormant indices are [6(0.85), 7(-0.80), 8(0.00), 9(0.60)]; balanced non-zero-first selects [6, 7, 9].
    assert woken == [6, 7, 9]
    # Woken prototypes, working memory, and outgoing columns strictly bitwise 0.0.
    assert np.array_equal(hid.prototypes[woken], np.zeros((3, 5), dtype=np.float64))
    assert np.array_equal(hid.proto_steps[woken], np.zeros(3, dtype=np.int64))
    assert np.array_equal(hid.v[woken], np.zeros(3, dtype=np.float64))
    assert np.array_equal(out.W[:, woken], np.zeros((1, 3), dtype=np.float64))

    # Non-vacuous check: woken MATURING cells bypass competition (r=1) and have non-zero hidden output.
    h_after, _, _, route_after, _, _ = hid.peek_forward(x_batch[0])
    assert all(bool(route_after[idx]) for idx in woken)
    assert float(np.max(np.abs(h_after[woken]))) > 0.0

    preds_after = []
    for i, x in enumerate(x_batch):
        preds_after.append(net.predict(x))
        # Exact same ACTIVE winners — MATURING cells never displaced any ACTIVE cell.
        assert np.array_equal(net.last_route_masks[0][:6], active_winners_before[i])
    preds_after_arr = np.array(preds_after, dtype=np.float64)

    assert float(np.max(np.abs(preds_after_arr - preds_before_arr))) == 0.0


def test_L4B_03_observe_freeze_reset_state_and_energy_descent() -> None:
    """observe() freezes P/W/K/proto_steps; reset_state() clears ctx_trace without touching P; PC lowers F >50%."""
    cfg = TemporalTopKConfig(top_k=4, t_infer=20, auto_wake=True)
    net = TemporalTopKSpringNetwork([4, 6, 6, 1], [4, 4], config=cfg, seed=20264203)
    net.wake_layer_batch(0, 2)
    rng = np.random.default_rng(202642030)

    # Run a few learning steps so prototypes & proto_steps become non-zero.
    for _ in range(5):
        net.reset_state()
        net.observe(rng.uniform(-1.0, 1.0, size=4))
        net.step(rng.uniform(-1.0, 1.0, size=4), np.array([0.5]))

    w_snap = [l.W.copy() for l in net.layers]
    k_snap = [l.K.copy() for l in net.layers]
    p_snap = [l.prototypes.copy() for l in net.layers]
    ps_snap = [l.proto_steps.copy() for l in net.layers]
    ema_snap = [l.error_ema.copy() for l in net.layers]
    tau_snap = [l.tau.copy() for l in net.layers]
    out_ema_snap = net.output_error_ema
    cd_snap = net.controller.cooldown_remaining

    # observe() advances ctx_trace and v while freezing all persistent state bitwise.
    for _ in range(8):
        y_hat = net.observe(rng.uniform(-1.0, 1.0, size=4))
        assert y_hat.shape == (1,) and np.all(np.isfinite(y_hat))

    assert float(np.max(np.abs(net.layers[0].ctx_trace))) > 0.0
    assert float(np.max(np.abs(net.layers[0].v))) > 0.0
    for l_idx, layer in enumerate(net.layers):
        assert np.array_equal(layer.W, w_snap[l_idx])
        assert np.array_equal(layer.K, k_snap[l_idx])
        assert np.array_equal(layer.prototypes, p_snap[l_idx])
        assert np.array_equal(layer.proto_steps, ps_snap[l_idx])
        assert np.array_equal(layer.error_ema, ema_snap[l_idx])
        assert np.array_equal(layer.tau, tau_snap[l_idx])
    assert net.output_error_ema == out_ema_snap
    assert net.controller.cooldown_remaining == cd_snap

    # reset_state() clears working memory (v, psi, x_bar, ctx_trace) ONLY — prototypes preserved bitwise.
    net.reset_state()
    for l_idx, layer in enumerate(net.layers):
        assert np.array_equal(layer.v, np.zeros_like(layer.v))
        assert np.array_equal(layer.psi, np.zeros_like(layer.psi))
        assert np.array_equal(layer.x_bar, np.zeros_like(layer.x_bar))
        assert np.array_equal(layer.ctx_trace, np.zeros_like(layer.ctx_trace))
        assert np.array_equal(layer.prototypes, p_snap[l_idx])
        assert np.array_equal(layer.proto_steps, ps_snap[l_idx])

    # Monotonic free-energy descent under large stress weights with active Top-K mask & temporal memory.
    cfg_stress = TemporalTopKConfig(top_k=4, sim_threshold=-1.0, t_infer=20, auto_wake=False)
    net_s = TemporalTopKSpringNetwork([4, 6, 6, 1], [6, 6], config=cfg_stress, seed=202642031)
    rng_s = np.random.default_rng(202642032)
    for layer in net_s.layers:
        layer.W = rng_s.normal(0.0, 2.0, size=layer.W.shape).astype(np.float64)
        layer.b[:] = 0.0

    net_s.observe(rng_s.uniform(-0.008, 0.008, size=4))
    net_s.observe(rng_s.uniform(-0.008, 0.008, size=4))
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


def test_L4B_04_temporal_noise_recycling_under_topk() -> None:
    """9 / 9 temporal pure-noise maturing cells recycle atomically under Top-K, zeroing prototypes & proto_steps."""
    cfg = TemporalTopKConfig(top_k=3, auto_wake=False)
    for seed_idx in range(3):
        net = TemporalTopKSpringNetwork([5, 6, 1], [3], config=cfg, seed=20264204 + seed_idx)
        woken = net.wake_layer_batch(layer_idx=0, count=3)
        assert woken == [3, 4, 5]
        rng = np.random.default_rng(202642040 + seed_idx * 10)
        for ep in range(cfg.t_grace):
            net.reset_state()
            net.observe(rng.normal(0.0, 1.0, size=5))
            net.observe(rng.normal(0.0, 1.0, size=5))
            y_noise = np.array([float(rng.uniform(-0.85, 0.85))], dtype=np.float64)
            net.step(rng.normal(0.0, 1.0, size=5), y_noise)
            if ep < cfg.t_grace - 1:
                assert net.maturing_counts()[0] == 3

        hid = net.layers[0]
        out = net.layers[1]
        assert net.dormant_counts()[0] == 3
        assert net.maturing_counts()[0] == 0
        assert all(hid.cell_states()[idx] is CellState.DORMANT for idx in woken)
        for arr in (
            hid.W[woken],
            hid.W0[woken],
            hid.K[woken],
            hid.U[woken],
            hid.b[woken],
            hid.b0[woken],
            hid.kb[woken],
            hid.v[woken],
            hid.psi[woken],
            hid.x_bar[woken],
            hid.prototypes[woken],
            hid.proto_steps[woken],
            hid.error_ema[woken],
            hid.benefit_count[woken],
            hid.skill_count[woken],
            out.W[:, woken],
            out.W0[:, woken],
            out.K[:, woken],
            out.U[:, woken],
            out.psi[:, woken],
            out.x_bar[:, woken],
        ):
            assert np.array_equal(arr, np.zeros_like(arr))


def test_L4B_05_prompt_prefix_context_separation() -> None:
    """ctx_trace retains the t=0 prompt prefix across t=1,2; orthogonal task prefixes silence 100% of T1 cells."""
    cfg = TemporalTopKConfig(top_k=8, sim_threshold=0.30, lambda_ctx=0.85, auto_wake=False)
    net = TemporalTopKSpringNetwork([5, 8, 1], [8], config=cfg, seed=20264205)
    rng = np.random.default_rng(202642050)
    zero_in = np.zeros(5, dtype=np.float64)

    # Train 120 episodes on Task 1 prompt prefix c=[1,0,0] shown at t=0 ONLY.
    for _ in range(120):
        a, b = rng.uniform(-1.0, 1.0, size=2)
        x0 = np.array([a, b, 1.0, 0.0, 0.0], dtype=np.float64)
        y1 = np.array([0.75 * float(np.tanh(3.0 * a * b))], dtype=np.float64)
        net.reset_state()
        net.observe(x0)
        net.observe(zero_in)
        net.step(zero_in, y1)

    assert all(int(s) >= cfg.proto_warmup_steps for s in net.layers[0].proto_steps)

    # Verify across 50 fresh episodes: T1 routes 100% of T1 cells; orthogonal T2 and T3 silence 100% of T1 cells!
    t1_routed_frac = []
    t2_routed_frac = []
    t3_routed_frac = []
    for _ in range(50):
        a, b = rng.uniform(-1.0, 1.0, size=2)

        # Task 1 episode (c=[1,0,0] at t=0 only)
        net.reset_state()
        net.observe(np.array([a, b, 1.0, 0.0, 0.0]))
        net.observe(zero_in)
        net.observe(zero_in)
        assert float(net.layers[0].ctx_trace[2]) > 0.05  # prompt prefix preserved at t=2
        t1_routed_frac.append(float(np.mean(net.last_route_masks[0])))

        # Task 2 episode (c=[0,1,0] at t=0 only)
        net.reset_state()
        net.observe(np.array([a, 0.0, 0.0, 1.0, 0.0]))
        net.observe(zero_in)
        y_t2 = net.observe(np.array([0.0, b, 0.0, 0.0, 0.0]))
        t2_routed_frac.append(float(np.mean(net.last_route_masks[0])))
        assert float(y_t2[0]) == 0.0  # all T1 cells silenced -> exact 0.0 output

        # Task 3 episode (c=[0,0,1] at t=0 only)
        net.reset_state()
        net.observe(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
        net.observe(np.array([0.0, a, 0.0, 0.0, 0.0]))
        y_t3 = net.observe(np.array([b, 0.0, 0.0, 0.0, 0.0]))
        t3_routed_frac.append(float(np.mean(net.last_route_masks[0])))
        assert float(y_t3[0]) == 0.0  # all T1 cells silenced -> exact 0.0 output

    assert float(np.mean(t1_routed_frac)) == 1.0
    assert float(np.mean(t2_routed_frac)) == 0.0
    assert float(np.mean(t3_routed_frac)) == 0.0

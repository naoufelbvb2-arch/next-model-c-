"""Contract, validation, routing, and gradient tests for Level 4B Thresholded Top-K (v4.3.1-locked)."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from spring_cell.layer import activation_exact_deriv_vec
from spring_cell.temporal_config import TemporalConfig
from spring_cell.temporal_topk_config import TemporalTopKConfig
from spring_cell.temporal_topk_network import TemporalTopKSpringNetwork


def test_temporal_topk_config_defaults_and_immutability() -> None:
    """TemporalTopKConfig sets v4.3.1-locked defaults, resolves w_init_gain, and is strictly frozen."""
    cfg = TemporalTopKConfig()
    assert isinstance(cfg, TemporalConfig)
    assert cfg.top_k == 12
    assert cfg.b_wake == 8
    assert cfg.t_grace == 800
    assert cfg.t_cooldown == 800
    assert cfg.sim_threshold == 0.30
    assert cfg.lambda_ctx == 0.85
    assert cfg.eta_proto == 0.05
    assert cfg.proto_warmup_steps == 20
    assert cfg.freeze_output_bias is True
    assert cfg.w_init_gain == 2.0
    assert cfg.lambda_bank == (0.00, 0.60, 0.85, -0.80)

    cfg_disabled = TemporalTopKConfig(top_k=None)
    assert cfg_disabled.w_init_gain == 1.0

    with pytest.raises(FrozenInstanceError):
        cfg.top_k = 4  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_k": 0},
        {"top_k": -3},
        {"top_k": True},
        {"sim_threshold": -1.01},
        {"sim_threshold": 1.0},
        {"sim_threshold": float("nan")},
        {"sim_threshold": False},
        {"lambda_ctx": -0.1},
        {"lambda_ctx": 1.0},
        {"lambda_ctx": float("inf")},
        {"eta_proto": 0.0},
        {"eta_proto": 1.1},
        {"eta_proto": True},
        {"proto_warmup_steps": -1},
        {"proto_warmup_steps": True},
        {"freeze_output_bias": 1},
        {"w_init_gain": 0.0},
        {"w_init_gain": -1.0},
        {"w_init_gain": float("nan")},
        {"w_init_gain": float("inf")},
        {"w_init_gain": True},
    ],
)
def test_temporal_topk_config_rejects_invalid_bounds(kwargs: dict[str, object]) -> None:
    """Invalid bounds, non-finite scalars, and wrong types are rejected loudly."""
    with pytest.raises((ValueError, TypeError)):
        TemporalTopKConfig(**kwargs)  # type: ignore[arg-type]


def test_thresholded_topk_active_competition_and_maturing_bypass() -> None:
    """ACTIVE cells compete under sim >= theta_sim; MATURING cells always bypass; DORMANT stay 0."""
    cfg = TemporalTopKConfig(
        top_k=2,
        sim_threshold=0.30,
        lambda_ctx=0.0,
        proto_warmup_steps=10,
        auto_wake=False,
    )
    net = TemporalTopKSpringNetwork([3, 7, 1], [4], config=cfg, seed=4201)
    woken = net.wake_layer_batch(0, 2)
    # Dormant indices are [4 (lam=0.0), 5 (lam=0.60), 6 (lam=0.85)]; balanced non-zero-first picks [5, 6].
    assert woken == [5, 6]  # cells 0..3 ACTIVE, 4 DORMANT, 5..6 MATURING

    hid = net.layers[0]
    # Assign settled prototypes (proto_steps >= 10) to ACTIVE cells 0..3:
    # cell 0 -> [1, 0, 0] (sim=1.0), cell 1 -> [0.8, 0.6, 0] (sim=0.8),
    # cell 2 -> [0.5, 0.866, 0] (sim=0.5), cell 3 -> [0, 1, 0] (sim=0.0 < 0.30).
    hid.proto_steps[:4] = 25
    hid.prototypes[0] = np.array([1.0, 0.0, 0.0])
    hid.prototypes[1] = np.array([0.8, 0.6, 0.0])
    hid.prototypes[2] = np.array([0.5, math.sqrt(0.75), 0.0])
    hid.prototypes[3] = np.array([0.0, 1.0, 0.0])

    # Query along [1, 0, 0]: top-2 ACTIVE winners MUST be cells [0, 1]; DORMANT [4] = 0; MATURING [5, 6] bypass.
    _, _, _, route_1 = hid.compute_context_and_routing(np.array([1.0, 0.0, 0.0]))
    assert route_1.tolist() == [True, True, False, False, False, True, True]

    # Query along [0, 0, 1]: NO ACTIVE cell passes theta_sim=0.30 (all sim=0.0); ONLY MATURING [5, 6] route!
    _, _, _, route_2 = hid.compute_context_and_routing(np.array([0.0, 0.0, 1.0]))
    assert route_2.tolist() == [False, False, False, False, False, True, True]

    # Warmup override: ACTIVE cell 3 with proto_steps < warmup gets sim=1.0 and wins even on [0, 0, 1].
    hid.proto_steps[3] = 5
    _, _, sims_3, route_3 = hid.compute_context_and_routing(np.array([0.0, 0.0, 1.0]))
    assert float(sims_3[3]) == 1.0
    assert route_3.tolist() == [False, False, False, True, False, True, True]


def test_silenced_cells_and_outgoing_columns_frozen_and_output_bias_frozen() -> None:
    """Silenced cells (r=0) and their outgoing columns stay bitwise unchanged; shared output bias stays 0.0."""
    cfg = TemporalTopKConfig(
        top_k=2,
        sim_threshold=0.30,
        lambda_ctx=0.0,
        proto_warmup_steps=10,
        freeze_output_bias=True,
        auto_wake=False,
    )
    net = TemporalTopKSpringNetwork([3, 4, 1], [4], config=cfg, seed=4202)
    hid = net.layers[0]
    out = net.layers[1]

    # Cells 0,1 tuned to [1,0,0]; cells 2,3 tuned to [0,1,0].
    hid.proto_steps[:] = 25
    hid.prototypes[0] = np.array([1.0, 0.0, 0.0])
    hid.prototypes[1] = np.array([1.0, 0.0, 0.0])
    hid.prototypes[2] = np.array([0.0, 1.0, 0.0])
    hid.prototypes[3] = np.array([0.0, 1.0, 0.0])

    # Snapshot silenced cells [2, 3] and their outgoing columns [:, 2:4].
    h_W_before = hid.W[2:].copy()
    h_W0_before = hid.W0[2:].copy()
    h_K_before = hid.K[2:].copy()
    h_U_before = hid.U[2:].copy()
    h_b_before = hid.b[2:].copy()
    h_ema_before = hid.error_ema[2:].copy()
    h_P_before = hid.prototypes[2:].copy()
    h_ps_before = hid.proto_steps[2:].copy()

    o_W_before = out.W[:, 2:].copy()
    o_W0_before = out.W0[:, 2:].copy()
    o_K_before = out.K[:, 2:].copy()
    o_U_before = out.U[:, 2:].copy()

    # Step 15 times on context [1, 0, 0] (cells 2, 3 silenced r=0 on every step).
    for _ in range(15):
        net.reset_state()
        net.step(np.array([1.0, 0.0, 0.0]), np.array([0.75]))
        assert net.last_route_masks[0].tolist() == [True, True, False, False]

    # Silenced rows and outgoing columns remain bitwise identical.
    assert np.array_equal(hid.W[2:], h_W_before)
    assert np.array_equal(hid.W0[2:], h_W0_before)
    assert np.array_equal(hid.K[2:], h_K_before)
    assert np.array_equal(hid.U[2:], h_U_before)
    assert np.array_equal(hid.b[2:], h_b_before)
    assert np.array_equal(hid.error_ema[2:], h_ema_before)
    assert np.array_equal(hid.prototypes[2:], h_P_before)
    assert np.array_equal(hid.proto_steps[2:], h_ps_before)
    assert np.array_equal(out.W[:, 2:], o_W_before)
    assert np.array_equal(out.W0[:, 2:], o_W0_before)
    assert np.array_equal(out.K[:, 2:], o_K_before)
    assert np.array_equal(out.U[:, 2:], o_U_before)

    # Routed cells [0, 1] DID update their weights and proto_steps.
    assert int(hid.proto_steps[0]) == 40
    assert int(hid.proto_steps[1]) == 40

    # Output bias strictly frozen at 0.0 when top_k is not None and freeze_output_bias=True.
    assert np.array_equal(out.b, np.zeros(1))
    assert np.array_equal(out.b0, np.zeros(1))
    assert np.array_equal(out.kb, np.zeros(1))
    net.relax(steps=5)
    assert np.array_equal(out.b, np.zeros(1))


def test_prototype_freezes_when_cell_locked_at_k_one() -> None:
    """When k_eff == 1.0, prototype update factor (1 - k_eff) == 0.0 freezes p_j bitwise."""
    cfg = TemporalTopKConfig(top_k=2, sim_threshold=-0.5, lambda_ctx=0.0, auto_wake=False)
    net = TemporalTopKSpringNetwork([3, 2, 1], [2], config=cfg, seed=4203)
    hid = net.layers[0]
    hid.proto_steps[:] = 30
    hid.prototypes[0] = np.array([1.0, 0.0, 0.0])
    hid.prototypes[1] = np.array([1.0, 0.0, 0.0])
    hid.K[0, :] = 1.0  # locked
    hid.K[1, :] = 0.0  # plastic

    p0_before = hid.prototypes[0].copy()
    p1_before = hid.prototypes[1].copy()
    net.step(np.array([0.6, 0.8, 0.0]), np.array([0.5]))

    assert np.array_equal(hid.prototypes[0], p0_before)
    assert not np.array_equal(hid.prototypes[1], p1_before)


def test_topk_pc_inference_gradient_matches_finite_differences() -> None:
    """With fixed route masks r_t and g_eff = a * r_t, exact PC negative gradient matches finite differences."""
    cfg = TemporalTopKConfig(top_k=2, sim_threshold=-1.0, auto_wake=False)
    net = TemporalTopKSpringNetwork([3, 5, 5, 1], [4, 4], config=cfg, seed=4204)
    rng = np.random.default_rng(42040)

    net.observe(rng.uniform(-1.0, 1.0, size=3))
    net.observe(rng.uniform(-1.0, 1.0, size=3))
    v_prev_list = [layer.v.copy() for layer in net.layers]

    route_masks = [
        np.array([True, False, True, False, False], dtype=np.bool_),
        np.array([False, True, True, False, False], dtype=np.bool_),
        np.array([True], dtype=np.bool_),
    ]
    x = rng.uniform(-1.0, 1.0, size=3)
    y_target = np.array([0.65], dtype=np.float64)
    m_out_f = np.ones(1, dtype=np.float64)

    mus = [
        x.copy(),
        np.where(route_masks[0], rng.uniform(-0.6, 0.6, size=5), 0.0),
        np.where(route_masks[1], rng.uniform(-0.6, 0.6, size=5), 0.0),
        y_target.copy(),
    ]
    errors, thetas, _ = net._evaluate_errors_and_energy(mus, v_prev_list, route_masks, y_target, m_out_f)
    g_eff_list = [np.where(route_masks[i], net.layers[i].gates(), 0.0) for i in range(3)]
    betas_list = [layer.betas for layer in net.layers]

    eps = 1e-6
    for l_idx in range(2):
        next_layer = net.layers[l_idx + 1]
        f_prime_next = activation_exact_deriv_vec(thetas[l_idx + 1], cfg.activation)
        weighted_err = (
            errors[l_idx + 1] * g_eff_list[l_idx + 1] * betas_list[l_idx + 1] * f_prime_next
        )
        delta_mu_analytic = -errors[l_idx] + next_layer.W.T @ weighted_err

        for j in np.flatnonzero(route_masks[l_idx]):
            mus_p = [m.copy() for m in mus]
            mus_m = [m.copy() for m in mus]
            mus_p[l_idx + 1][j] += eps
            mus_m[l_idx + 1][j] -= eps
            _, _, e_p = net._evaluate_errors_and_energy(mus_p, v_prev_list, route_masks, y_target, m_out_f)
            _, _, e_m = net._evaluate_errors_and_energy(mus_m, v_prev_list, route_masks, y_target, m_out_f)
            neg_grad_fd = -(e_p - e_m) / (2.0 * eps)
            assert math.isclose(float(delta_mu_analytic[j]), neg_grad_fd, abs_tol=1e-7, rel_tol=1e-6)


def test_w_init_gain_defaults_and_hidden_weight_scaling() -> None:
    """w_init_gain resolves to 1.0 when top_k is None and 2.0 when top_k is not None, scaling hidden W only."""
    cfg_off = TemporalTopKConfig(top_k=None, auto_wake=False)
    cfg_on = TemporalTopKConfig(top_k=12, auto_wake=False)
    assert cfg_off.w_init_gain == 1.0
    assert cfg_on.w_init_gain == 2.0

    net_off = TemporalTopKSpringNetwork([5, 24, 1], [16], config=cfg_off, seed=4301)
    net_on = TemporalTopKSpringNetwork([5, 24, 1], [16], config=cfg_on, seed=4301)

    # Identical RNG seed: initial ACTIVE hidden W scales by exact 2.0 while output W is unscaled (1.0).
    assert np.allclose(net_on.layers[0].W[:16], 2.0 * net_off.layers[0].W[:16], atol=1e-12, rtol=1e-12)
    assert np.array_equal(net_on.layers[0].W[16:], np.zeros((8, 5), dtype=np.float64))
    assert np.allclose(net_on.layers[1].W[:, :16], net_off.layers[1].W[:, :16], atol=1e-12, rtol=1e-12)

    # Woken hidden cells also receive w_init_gain scaling with bitwise 0.0 outgoing columns.
    woken_off = net_off.wake_layer_batch(0, 4)
    woken_on = net_on.wake_layer_batch(0, 4)
    assert len(woken_off) == 4 and len(woken_on) == 4
    # Compare empirical beta-compensated std on large hidden layer for both initial and woken cells.
    net_large = TemporalTopKSpringNetwork([5, 800, 1], [400], config=cfg_on, seed=4302)
    hid = net_large.layers[0]
    scaled_init = hid.betas[:400, None] * hid.W[:400]
    expected_std = 2.0 / math.sqrt(5.0)
    assert abs(float(np.std(scaled_init)) - expected_std) < 0.05

    woken_large = net_large.wake_layer_batch(0, 400)
    scaled_woken = hid.betas[woken_large, None] * hid.W[woken_large]
    assert abs(float(np.std(scaled_woken)) - expected_std) < 0.05
    assert np.array_equal(net_large.layers[1].W[:, woken_large], np.zeros((1, 400), dtype=np.float64))


def test_balanced_nonzero_first_dormant_slot_selection() -> None:
    """wake_layer_batch selects dormant cells round-robin across non-zero lambda slots before lambda==0."""
    cfg = TemporalTopKConfig(top_k=12, auto_wake=False)
    net = TemporalTopKSpringNetwork([5, 20, 1], [8], config=cfg, seed=4303)
    hid = net.layers[0]
    # Simulate earlier tasks graduating temporal cells 9, 10, 11, 14, 16(no: keep 16 dorm) -> leave
    # dormant set = {8(0.0), 12(0.0), 13(0.6), 15(-0.8), 16(0.0), 17(0.6), 18(0.85), 19(-0.8)}.
    for j in (9, 10, 11, 14):
        hid.states[j] = 2  # ACTIVE

    # First wake of 4 MUST pick non-zero slots round-robin: slot1->13, slot2->18, slot3->15, slot1->17 (skipping 8,12,16).
    w1 = net.wake_layer_batch(0, 4)
    assert w1 == [13, 15, 17, 18]
    assert all(float(hid.lambdas[j]) != 0.0 for j in w1)

    # Next wake of 3 picks remaining non-zero cell 19 first, then falls back to lambda==0 cells 8 and 12.
    w2 = net.wake_layer_batch(0, 3)
    assert w2 == [8, 12, 19]


def test_per_context_topk_auto_wake_budget_cap() -> None:
    """auto_wake caps batch size to min(b_wake, top_k - routed_active_count) and skips when full."""
    cfg = TemporalTopKConfig(
        top_k=6,
        b_wake=4,
        sim_threshold=0.30,
        lambda_ctx=0.0,
        proto_warmup_steps=5,
        auto_wake=True,
        t_confirm=3,
        t_stagnate=4,
        t_grace=20,
        t_ramp=3,
        t_cooldown=20,
    )
    net = TemporalTopKSpringNetwork([3, 16, 1], [4], config=cfg, seed=4304)
    hid = net.layers[0]
    hid.proto_steps[:4] = 20
    hid.prototypes[:4] = np.array([1.0, 0.0, 0.0])

    # Context [1,0,0] has routed_active_count = 4, remaining_budget = 6 - 4 = 2 < b_wake = 4.
    wake_ev = None
    for _ in range(15):
        net.reset_state()
        diag = net.step(np.array([1.0, 0.0, 0.0]), np.array([0.75]))
        if diag.wake_event is not None:
            wake_ev = diag.wake_event
            break
    assert wake_ev is not None
    assert len(wake_ev.cell_indices) == 2

    # Now set 6 ACTIVE cells matching [1,0,0] (routed_active == top_k == 6): auto_wake MUST skip cleanly!
    net_full = TemporalTopKSpringNetwork([3, 16, 1], [6], config=cfg, seed=4305)
    hid_f = net_full.layers[0]
    hid_f.proto_steps[:6] = 20
    hid_f.prototypes[:6] = np.array([1.0, 0.0, 0.0])

    for _ in range(20):
        net_full.reset_state()
        diag_f = net_full.step(np.array([1.0, 0.0, 0.0]), np.array([0.75]))
        assert diag_f.wake_event is None
    assert net_full.maturing_counts()[0] == 0
    assert net_full.controller.cooldown_remaining == 0

    # Switching to an orthogonal brand-new context [0,1,0] (routed_active == 0) immediately wakes full b_wake=4!
    wake_new = None
    for _ in range(10):
        net_full.reset_state()
        diag_new = net_full.step(np.array([0.0, 1.0, 0.0]), np.array([0.75]))
        if diag_new.wake_event is not None:
            wake_new = diag_new.wake_event
            break
    assert wake_new is not None
    assert len(wake_new.cell_indices) == 4


def test_peek_forward_fixed_route_mask_short_circuit_bitwise_parity() -> None:
    """peek_forward(..., fixed_route_mask=computed_route) matches full routing bitwise on (y_hat, theta, v_next)."""
    cfg = TemporalTopKConfig(top_k=4, sim_threshold=0.20, auto_wake=False)
    net = TemporalTopKSpringNetwork([5, 10, 1], [8], config=cfg, seed=4306)
    rng = np.random.default_rng(43060)
    net.observe(rng.uniform(-1.0, 1.0, size=5))
    net.step(rng.uniform(-1.0, 1.0, size=5), np.array([0.5]))

    hid = net.layers[0]
    x_probe = rng.uniform(-1.0, 1.0, size=5)
    v_prev = hid.v.copy()

    y_full, theta_full, v_full, route_full, _, _ = hid.peek_forward(x_probe, v_prev=v_prev)
    y_fast, theta_fast, v_fast, route_fast, _, _ = hid.peek_forward(
        x_probe,
        v_prev=v_prev,
        fixed_route_mask=route_full,
    )
    assert np.array_equal(y_fast, y_full)
    assert np.array_equal(theta_fast, theta_full)
    assert np.array_equal(v_fast, v_full)
    assert np.array_equal(route_fast, route_full)


def test_maturing_post_warmup_context_gating_and_zero_eval_leakage() -> None:
    """Post-warmup MATURING cells fire on birth context, silence on orthogonal context, never displace ACTIVE, and wake silently."""
    cfg = TemporalTopKConfig(
        top_k=2,
        sim_threshold=0.30,
        lambda_ctx=0.0,
        proto_warmup_steps=10,
        auto_wake=False,
    )
    net = TemporalTopKSpringNetwork([3, 6, 1], [4], config=cfg, seed=4307)
    hid = net.layers[0]
    out = net.layers[1]

    # Configure ACTIVE cells [0, 1] on context A = [1, 0, 0], and ACTIVE cells [2, 3] on context B = [0, 1, 0].
    hid.proto_steps[:4] = 30
    hid.prototypes[0] = np.array([1.0, 0.0, 0.0])
    hid.prototypes[1] = np.array([1.0, 0.0, 0.0])
    hid.prototypes[2] = np.array([0.0, 1.0, 0.0])
    hid.prototypes[3] = np.array([0.0, 1.0, 0.0])

    x_a = np.array([1.0, 0.0, 0.0])
    x_b = np.array([0.0, 1.0, 0.0])
    x_c = np.array([0.0, 0.0, 1.0])

    pred_a_before = net.predict(x_a)
    active_a_before = net.last_route_masks[0][:4].copy()
    assert active_a_before.tolist() == [True, True, False, False]

    # 4. Silent wake: waking dormant cells [4, 5] causes exact bitwise 0.0 perturbation and zero ACTIVE displacement.
    woken = net.wake_layer_batch(0, 2)
    assert woken == [4, 5]
    pred_a_after_wake = net.predict(x_a)
    assert float(np.max(np.abs(pred_a_after_wake - pred_a_before))) == 0.0
    assert np.array_equal(net.last_route_masks[0][:4], active_a_before)
    # During warmup (proto_steps == 0 < 10), maturing cells [4, 5] fire unconditionally (r = 1).
    assert net.last_route_masks[0][woken].tolist() == [True, True]

    # Train maturing cells [4, 5] past warmup on birth context C = [0, 0, 1] so they acquire non-zero W_out and prototype C.
    for _ in range(25):
        net.reset_state()
        net.step(x_c, np.array([0.65]))
    assert all(int(hid.proto_steps[j]) >= cfg.proto_warmup_steps for j in woken)
    assert float(np.max(np.abs(out.W[0, woken]))) > 0.0

    # 1. On birth context C, post-warmup MATURING cells [4, 5] fire (r = 1).
    net.reset_state()
    y_c = net.predict(x_c)
    assert net.last_route_masks[0][woken].tolist() == [True, True]
    assert abs(float(y_c[0])) > 0.0

    # 2. On orthogonal contexts A and B, post-warmup MATURING cells [4, 5] are silenced (r = 0) -> ZERO eval leakage!
    net.reset_state()
    pred_a_post = net.predict(x_a)
    assert net.last_route_masks[0][woken].tolist() == [False, False]
    assert np.array_equal(net.last_route_masks[0][:4], active_a_before)
    assert float(np.max(np.abs(pred_a_post - pred_a_before))) == 0.0

    net.reset_state()
    net.predict(x_b)
    assert net.last_route_masks[0][woken].tolist() == [False, False]
    assert net.last_route_masks[0][:4].tolist() == [False, False, True, True]

    # 3. Even if a post-warmup MATURING cell matches context A with sim = 1.0, it NEVER displaces the 2 ACTIVE winners [0, 1].
    hid.prototypes[4] = np.array([1.0, 0.0, 0.0])
    net.reset_state()
    net.predict(x_a)
    assert net.last_route_masks[0].tolist() == [True, True, False, False, True, False]

"""Contract, validation, and invariance tests for Level 2 Predictive Spring Network (v2.5.0-locked)."""

from __future__ import annotations

import numpy as np
import pytest

from spring_cell import (
    CellState,
    NetworkConfig,
    PredictiveSpringLayer,
    PredictiveSpringNetwork,
)


def test_network_config_defaults_and_immutability() -> None:
    """Default NetworkConfig matches v2.3.0-locked defaults and is strictly frozen."""
    cfg = NetworkConfig()
    # Inherited v1.1.0 defaults (with NetworkConfig-only sigma_e = 0.07)
    assert cfg.eta_act == 0.05
    assert cfg.eta_mat == 0.10
    assert cfg.eta_rel == 0.10
    assert cfg.gamma == 25.0
    assert cfg.beta == 0.20
    assert cfg.p == 4.0
    assert cfg.alpha_k == 0.005
    assert cfg.alpha_b == 0.05
    assert cfg.rho_u == 0.05
    assert cfg.rho_e == 0.06
    assert cfg.error_ema_init == 0.50
    assert cfg.sigma_e == 0.07
    assert cfg.sigma_a == 0.10
    assert cfg.theta_z == 0.25
    assert cfg.eps_f == 0.05
    assert cfg.eps_z == 1e-6
    assert cfg.delta_max == 1.0
    assert cfg.k_min == 0.20
    assert cfg.activation == "tanh"

    # Level 2 v2.3.0 defaults
    assert cfg.t_infer == 15
    assert cfg.eta_mu == 0.25
    assert cfg.eps_mu == 1e-4
    assert cfg.max_backtracks == 4
    assert cfg.selectivity_mode == "contribution"
    assert cfg.u_floor == 0.05
    assert cfg.u_scale == 0.15
    assert cfg.t_grace == 600
    assert cfg.t_ramp == 25
    assert cfg.theta_wake == 0.028
    assert cfg.t_confirm == 25
    assert cfg.k_sat_cell == 0.50
    assert cfg.theta_sat_frac == 0.75
    assert cfg.t_stagnate == 300
    assert cfg.delta_imp == 0.05
    assert cfg.b_wake == 3
    assert cfg.t_cooldown == 600
    assert cfg.b_min == 0.001
    assert cfg.z_benefit == 2.0
    assert cfg.sigma_b_init == 0.5
    assert cfg.auto_wake is True

    # Closed boundary checks for z_benefit and sigma_b_init.
    assert NetworkConfig(z_benefit=0.0).z_benefit == 0.0
    assert NetworkConfig(sigma_b_init=0.0).sigma_b_init == 0.0
    assert NetworkConfig(sigma_b_init=2.0).sigma_b_init == 2.0

    with pytest.raises(AttributeError):
        cfg.t_infer = 20  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"t_infer": 0},
        {"eta_mu": 0.0},
        {"eta_mu": 1.1},
        {"eps_mu": 0.0},
        {"eps_mu": 0.2},
        {"max_backtracks": -1},
        {"max_backtracks": 11},
        {"selectivity_mode": "invalid"},
        {"u_floor": -0.01},
        {"u_floor": 0.15, "u_scale": 0.15},
        {"u_floor": 0.20, "u_scale": 0.15},
        {"u_scale": 5.1},
        {"t_grace": 19, "t_ramp": 1, "t_cooldown": 20},
        {"t_grace": 600, "t_ramp": 91},  # (3 * 600) // 20 = 90
        {"t_grace": 600, "t_ramp": 0},
        {"theta_wake": 0.0},
        {"theta_wake": 1.0},
        {"t_confirm": 0},
        {"k_sat_cell": 0.0},
        {"k_sat_cell": 1.1},
        {"theta_sat_frac": 0.0},
        {"theta_sat_frac": 1.1},
        {"t_confirm": 50, "t_stagnate": 49},
        {"delta_imp": 0.0},
        {"delta_imp": 1.0},
        {"b_wake": 0},
        {"t_grace": 600, "t_cooldown": 599},
        {"b_min": 0.0},
        {"b_min": -0.001},
        {"b_min": float("nan")},
        {"b_min": float("inf")},
        {"z_benefit": -0.01},
        {"z_benefit": float("nan")},
        {"z_benefit": float("inf")},
        {"sigma_b_init": -0.01},
        {"sigma_b_init": 2.01},
        {"sigma_b_init": float("nan")},
        {"sigma_b_init": float("inf")},
        {"gamma": -1.0},
        {"alpha_k": -0.001},
        {"eta_mu": float("nan")},
        {"u_scale": float("inf")},
    ],
)
def test_network_config_rejects_invalid_bounds(kwargs: dict[str, object]) -> None:
    """NetworkConfig rejects out-of-range, non-finite, and cross-constraint violations."""
    with pytest.raises(ValueError):
        NetworkConfig(**kwargs)  # type: ignore[arg-type]


def test_network_config_rejects_booleans_for_numeric_fields() -> None:
    """Booleans are rejected for numeric fields while auto_wake requires bool."""
    with pytest.raises(TypeError):
        NetworkConfig(t_infer=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NetworkConfig(b_wake=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NetworkConfig(b_min=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NetworkConfig(z_benefit=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NetworkConfig(sigma_b_init=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NetworkConfig(auto_wake=1)  # type: ignore[arg-type]


def test_network_input_and_mask_validation() -> None:
    """Network validates NaN/Inf inputs, bad shapes, invalid output_mask, and layer guards."""
    with pytest.raises(ValueError):
        PredictiveSpringNetwork([4], [], seed=0)
    with pytest.raises(ValueError):
        PredictiveSpringNetwork([4, 6, 2], [3, 3], seed=0)
    with pytest.raises(ValueError):
        PredictiveSpringNetwork([4, 6, 2], [7], seed=0)

    net = PredictiveSpringNetwork([4, 6, 3], [3], seed=42)
    x_ok = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float64)
    y_ok = np.array([0.2, -0.3, 0.4], dtype=np.float64)

    with pytest.raises(ValueError):
        net.predict(np.array([0.1, float("nan"), 0.3, 0.4]))
    with pytest.raises(ValueError):
        net.step(np.array([0.1, float("inf"), 0.3, 0.4]), y_ok)
    with pytest.raises(ValueError):
        net.step(x_ok, np.array([0.1, float("nan"), 0.2]))
    with pytest.raises(ValueError):
        net.step(x_ok, y_ok, output_mask=np.array([0, 0, 0]))
    with pytest.raises(ValueError):
        net.step(x_ok, y_ok, output_mask=np.array([1.0, 0.5, 0.0]))
    with pytest.raises(ValueError):
        net.step(x_ok, y_ok, output_mask=np.array([1.0, float("nan"), 0.0]))
    with pytest.raises(ValueError):
        net.wake_layer_batch(layer_idx=1, count=1)
    with pytest.raises(RuntimeError):
        net.layers[-1].sleep_cells([0])


def test_network_relax_preserves_ema_welford_tau_state_and_controller_timers() -> None:
    """network.relax() pulls (W, b) toward (W0, b0) without touching EMAs, Welford, tau, state, or timers."""
    cfg = NetworkConfig(t_grace=40, t_ramp=4, t_cooldown=40, auto_wake=False)
    net = PredictiveSpringNetwork([3, 6, 2], [3], config=cfg, seed=101)
    net.wake_layer_batch(0, 2)
    rng = np.random.default_rng(102)

    # Advance past T_grace // 2 so Welford accumulators become non-zero.
    for _ in range(25):
        net.step(rng.uniform(-1, 1, size=3), rng.uniform(-0.7, 0.7, size=2))

    assert int(net.layers[0].benefit_count[3]) == 5
    assert int(net.layers[0].skill_count[3]) == 5

    net.layers[0].K[:3, :] = 0.8
    net.layers[0].W[:3, :] = net.layers[0].W0[:3, :] + 0.25
    net.layers[0].kb[:3] = 0.8
    net.layers[0].b[:3] = net.layers[0].b0[:3] + 0.20

    ema_before = [layer.error_ema.copy() for layer in net.layers]
    out_ema_before = net.output_error_ema
    tau_before = [layer.tau.copy() for layer in net.layers]
    states_before = [layer.states.copy() for layer in net.layers]
    welford_before = [
        (
            layer.benefit_count.copy(),
            layer.benefit_mean.copy(),
            layer.benefit_m2.copy(),
            layer.skill_count.copy(),
            layer.skill_mean.copy(),
            layer.skill_m2.copy(),
        )
        for layer in net.layers
    ]
    ctrl_before = (
        net.controller.cooldown_remaining,
        net.controller.high_error_streak,
        net.controller.stagnation_counter,
        net.controller.best_error_window,
    )
    w_dist_before = float(np.max(np.abs(net.layers[0].W[:3] - net.layers[0].W0[:3])))

    net.relax(steps=10)

    w_dist_after = float(np.max(np.abs(net.layers[0].W[:3] - net.layers[0].W0[:3])))
    assert w_dist_after < w_dist_before * 0.01
    assert net.output_error_ema == out_ema_before

    for idx, layer in enumerate(net.layers):
        assert np.array_equal(layer.error_ema, ema_before[idx])
        assert np.array_equal(layer.tau, tau_before[idx])
        assert np.array_equal(layer.states, states_before[idx])
        assert np.array_equal(layer.benefit_count, welford_before[idx][0])
        assert np.array_equal(layer.benefit_mean, welford_before[idx][1])
        assert np.array_equal(layer.benefit_m2, welford_before[idx][2])
        assert np.array_equal(layer.skill_count, welford_before[idx][3])
        assert np.array_equal(layer.skill_mean, welford_before[idx][4])
        assert np.array_equal(layer.skill_m2, welford_before[idx][5])

    ctrl_after = (
        net.controller.cooldown_remaining,
        net.controller.high_error_streak,
        net.controller.stagnation_counter,
        net.controller.best_error_window,
    )
    assert ctrl_after == ctrl_before


def test_active_head_forward_mse_normalization_and_masked_ema_freeze() -> None:
    """E_fwd normalizes by active head count (1, not 3), and masked heads stay frozen."""
    cfg = NetworkConfig(auto_wake=False)
    net = PredictiveSpringNetwork([3, 5, 3], [5], config=cfg, seed=77)
    out = net.layers[-1]

    w_snap = out.W[1:].copy()
    w0_snap = out.W0[1:].copy()
    k_snap = out.K[1:].copy()
    u_snap = out.U[1:].copy()
    b_snap = out.b[1:].copy()
    b0_snap = out.b0[1:].copy()
    kb_snap = out.kb[1:].copy()
    ema_snap = out.error_ema[1:].copy()

    x = np.array([0.4, -0.7, 0.2], dtype=np.float64)
    # Give large bogus targets on masked heads [1, 2] to prove they do not enter E_fwd.
    target = np.array([0.65, -0.85, 0.85], dtype=np.float64)
    mask = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    y_pred_pre = net.predict(x)
    prev_global_ema = net.output_error_ema
    prev_head0_ema = float(out.error_ema[0])
    expected_e_fwd_0 = float(target[0] - y_pred_pre[0])
    expected_forward_mse = expected_e_fwd_0 * expected_e_fwd_0  # divided by 1 active head, not 3

    diag = net.step(x, target, output_mask=mask)

    assert diag.forward_mse == pytest.approx(expected_forward_mse, rel=1e-14, abs=1e-15)
    expected_global_ema = (1.0 - cfg.rho_e) * prev_global_ema + cfg.rho_e * expected_forward_mse
    assert diag.output_error_ema == pytest.approx(expected_global_ema, rel=1e-14, abs=1e-15)
    expected_head0_ema = (1.0 - cfg.rho_e) * prev_head0_ema + cfg.rho_e * expected_forward_mse
    assert float(out.error_ema[0]) == pytest.approx(expected_head0_ema, rel=1e-14, abs=1e-15)
    assert diag.output_error[1] == 0.0
    assert diag.output_error[2] == 0.0

    # Masked output heads [1, 2] are strictly untouched.
    assert np.array_equal(out.W[1:], w_snap)
    assert np.array_equal(out.W0[1:], w0_snap)
    assert np.array_equal(out.K[1:], k_snap)
    assert np.array_equal(out.U[1:], u_snap)
    assert np.array_equal(out.b[1:], b_snap)
    assert np.array_equal(out.b0[1:], b0_snap)
    assert np.array_equal(out.kb[1:], kb_snap)
    assert np.array_equal(out.error_ema[1:], ema_snap)


def test_welford_causal_benefit_lifecycle_invariants() -> None:
    """Both benefit and skill Welford triplets reset on wake/sleep/graduation and freeze elsewhere."""
    cfg = NetworkConfig(t_grace=40, t_ramp=4, t_cooldown=40, auto_wake=False)
    net = PredictiveSpringNetwork([2, 4, 1], [2], config=cfg, seed=88)
    hid = net.layers[0]

    # Initially both Welford triplets are zero.
    assert np.array_equal(hid.benefit_count, np.zeros(4, dtype=np.int64))
    assert np.array_equal(hid.benefit_mean, np.zeros(4, dtype=np.float64))
    assert np.array_equal(hid.benefit_m2, np.zeros(4, dtype=np.float64))
    assert np.array_equal(hid.skill_count, np.zeros(4, dtype=np.int64))
    assert np.array_equal(hid.skill_mean, np.zeros(4, dtype=np.float64))
    assert np.array_equal(hid.skill_m2, np.zeros(4, dtype=np.float64))

    woken = net.wake_layer_batch(layer_idx=0, count=1)
    assert woken == [2]

    rng = np.random.default_rng(89)
    # First half of maturation: tau = 0..19 (< T_grace // 2 = 20) -> both triplets stay zero.
    for _ in range(cfg.t_grace // 2):
        net.step(rng.uniform(-1, 1, 2), rng.uniform(-0.7, 0.7, 1))
        assert int(hid.benefit_count[2]) == 0
        assert float(hid.benefit_mean[2]) == 0.0
        assert float(hid.benefit_m2[2]) == 0.0
        assert int(hid.skill_count[2]) == 0
        assert float(hid.skill_mean[2]) == 0.0
        assert float(hid.skill_m2[2]) == 0.0

    # Second half (steps 20..38): both triplets increment by 1 per step ONLY for MATURING cell 2.
    for idx_step in range(1, cfg.t_grace // 2):
        net.step(rng.uniform(-1, 1, 2), rng.uniform(-0.7, 0.7, 1))
        assert int(hid.benefit_count[2]) == idx_step
        assert int(hid.skill_count[2]) == idx_step
        assert int(hid.benefit_count[0]) == 0 and int(hid.skill_count[0]) == 0
        assert int(hid.benefit_count[1]) == 0 and int(hid.skill_count[1]) == 0
        assert int(hid.benefit_count[3]) == 0 and int(hid.skill_count[3]) == 0

    # Inject strong positive values into BOTH triplets so cell 2 graduates by Dual Welford Gate.
    hid.benefit_count[2] = 20
    hid.benefit_mean[2] = 0.05
    hid.benefit_m2[2] = 1e-6
    hid.skill_count[2] = 20
    hid.skill_mean[2] = 0.05
    hid.skill_m2[2] = 1e-6
    hid.K[2, :] = 0.0
    diag_grad = net.step(np.array([0.5, -0.5]), np.array([0.5]))

    assert hid.cell_states()[2] is CellState.ACTIVE
    assert 2 in diag_grad.layer_diagnostics[0].graduated_by_benefit
    assert 2 not in diag_grad.layer_diagnostics[0].graduated_by_stiffness
    # Both triplets reset upon graduation to ACTIVE.
    assert int(hid.benefit_count[2]) == 0 and float(hid.benefit_mean[2]) == 0.0 and float(hid.benefit_m2[2]) == 0.0
    assert int(hid.skill_count[2]) == 0 and float(hid.skill_mean[2]) == 0.0 and float(hid.skill_m2[2]) == 0.0

    # Subsequent ACTIVE step leaves both triplets untouched.
    net.step(np.array([0.5, -0.5]), np.array([0.5]))
    assert int(hid.benefit_count[2]) == 0 and int(hid.skill_count[2]) == 0

    # sleep_cells resets both triplets to zero.
    hid.record_causal_benefit(2, 0.02)
    hid.record_zero_skill(2, 0.03)
    assert int(hid.benefit_count[2]) == 1 and int(hid.skill_count[2]) == 1
    hid.sleep_cells([2])
    assert int(hid.benefit_count[2]) == 0 and float(hid.benefit_mean[2]) == 0.0 and float(hid.benefit_m2[2]) == 0.0
    assert int(hid.skill_count[2]) == 0 and float(hid.skill_mean[2]) == 0.0 and float(hid.skill_m2[2]) == 0.0


def test_layer_step_with_error_alias_and_error_for_ema() -> None:
    """PredictiveSpringLayer.step_with_error defaults error_for_ema to error when None."""
    cfg = NetworkConfig(auto_wake=False)
    rng = np.random.default_rng(123)
    layer = PredictiveSpringLayer(3, 2, cfg, init_active=2, rng=rng, is_output=True)
    x = np.array([0.5, -0.2, 0.3], dtype=np.float64)
    err_post = np.array([0.1, -0.1], dtype=np.float64)
    err_fwd = np.array([0.6, -0.4], dtype=np.float64)

    prev_ema = layer.error_ema.copy()
    layer.step_with_error(x, err_post, error_for_ema=err_fwd)
    expected = (1.0 - cfg.rho_e) * prev_ema + cfg.rho_e * (err_fwd ** 2)
    assert np.allclose(layer.error_ema, expected, rtol=1e-14, atol=1e-15)


def test_hidden_bias_symmetry_breaking_and_silent_wake_preservation() -> None:
    """ACTIVE and woken hidden cells get non-zero b (b0=kb=0), DORMANT/output stay 0, wake diff=0."""
    cfg = NetworkConfig(sigma_b_init=0.5, auto_wake=False)
    net = PredictiveSpringNetwork([3, 8, 2], [3], config=cfg, seed=2201)
    hid = net.layers[0]
    out = net.layers[1]

    # Initial ACTIVE hidden cells have non-zero fast bias, zero anchor/stiffness.
    assert bool(np.all(hid.b[:3] != 0.0))
    assert np.array_equal(hid.b0[:3], np.zeros(3, dtype=np.float64))
    assert np.array_equal(hid.kb[:3], np.zeros(3, dtype=np.float64))
    # DORMANT hidden cells remain bitwise 0.0 across b, b0, kb.
    assert np.array_equal(hid.b[3:], np.zeros(5, dtype=np.float64))
    assert np.array_equal(hid.b0[3:], np.zeros(5, dtype=np.float64))
    assert np.array_equal(hid.kb[3:], np.zeros(5, dtype=np.float64))
    # Output layer biases remain strictly 0.0 at init.
    assert np.array_equal(out.b, np.zeros(2, dtype=np.float64))
    assert np.array_equal(out.b0, np.zeros(2, dtype=np.float64))

    rng = np.random.default_rng(2202)
    x_batch = rng.uniform(-1.0, 1.0, size=(16, 3))
    preds_before = np.array([net.predict(x) for x in x_batch], dtype=np.float64)

    woken = net.wake_layer_batch(layer_idx=0, count=3)
    assert woken == [3, 4, 5]
    # Woken hidden cells receive non-zero b while b0=kb=0 and still-dormant cells stay 0.0.
    assert bool(np.all(hid.b[woken] != 0.0))
    assert np.array_equal(hid.b0[woken], np.zeros(3, dtype=np.float64))
    assert np.array_equal(hid.kb[woken], np.zeros(3, dtype=np.float64))
    assert np.array_equal(hid.b[6:], np.zeros(2, dtype=np.float64))

    # Silent wake preserves bitwise 0.0 prediction perturbation.
    preds_after = np.array([net.predict(x) for x in x_batch], dtype=np.float64)
    assert float(np.max(np.abs(preds_after - preds_before))) == 0.0


def test_dual_welford_gate_requires_both_benefit_and_skill() -> None:
    """Dual Welford Gate requires BOTH benefit AND zero-baseline skill to graduate."""
    cfg = NetworkConfig(t_grace=20, t_ramp=2, t_cooldown=20, sigma_b_init=0.0, auto_wake=False)

    # Case 1: Benefit passes (noise cancellation), Skill fails -> MUST NOT graduate (recycles).
    net_b_only = PredictiveSpringNetwork([1, 2, 1], [1], config=cfg, seed=2301)
    net_b_only.wake_layer_batch(0, 1)
    h1 = net_b_only.layers[0]
    o1 = net_b_only.layers[1]
    h1.tau[1] = cfg.t_grace - 1
    h1.K[1, :] = 0.0
    # Preload 25 steps of high benefit (cancellation) but negative skill (worse than 0-baseline).
    h1.benefit_count[1] = 25
    h1.benefit_mean[1] = 0.15
    h1.benefit_m2[1] = 1e-4
    h1.skill_count[1] = 25
    h1.skill_mean[1] = -0.05
    h1.skill_m2[1] = 1e-4
    # Keep last step consistent with noise cancellation (y_pred=0, y=0.1 -> skill=0, benefit>0).
    h1.W[:] = np.array([[1.0], [1.0]], dtype=np.float64)
    o1.W[:] = np.array([[2.0, -2.0]], dtype=np.float64)
    diag1 = net_b_only.step(np.array([1.0]), np.array([0.1]))
    assert h1.cell_states()[1] is CellState.DORMANT
    assert 1 in diag1.layer_diagnostics[0].recycled_indices
    assert int(h1.benefit_count[1]) == 0 and int(h1.skill_count[1]) == 0

    # Case 2: Skill passes (task already solved by cell 0), Benefit fails (useless cell 1) -> MUST NOT graduate.
    net_s_only = PredictiveSpringNetwork([1, 2, 1], [1], config=cfg, seed=2302)
    net_s_only.wake_layer_batch(0, 1)
    h2 = net_s_only.layers[0]
    o2 = net_s_only.layers[1]
    h2.tau[1] = cfg.t_grace - 1
    h2.K[1, :] = 0.0
    h2.benefit_count[1] = 25
    h2.benefit_mean[1] = 0.0
    h2.benefit_m2[1] = 1e-4
    h2.skill_count[1] = 25
    h2.skill_mean[1] = 0.25
    h2.skill_m2[1] = 1e-4
    o2.W[0, 1] = 0.0  # Cell 1 has zero marginal effect.
    diag2 = net_s_only.step(np.array([1.0]), np.array([0.5]))
    assert h2.cell_states()[1] is CellState.DORMANT
    assert 1 in diag2.layer_diagnostics[0].recycled_indices
    assert int(h2.benefit_count[1]) == 0 and int(h2.skill_count[1]) == 0

    # Case 3: BOTH Benefit AND Skill pass -> MUST graduate via graduated_by_benefit with stats reset.
    net_both = PredictiveSpringNetwork([1, 2, 1], [1], config=cfg, seed=2303)
    net_both.wake_layer_batch(0, 1)
    h3 = net_both.layers[0]
    o3 = net_both.layers[1]
    h3.tau[1] = cfg.t_grace - 1
    h3.K[1, :] = 0.0
    # Configure cell 1 to actively help predict y = 0.5 on the final step as well.
    h3.W[:] = np.array([[1.0], [1.0]], dtype=np.float64)
    o3.W[:] = np.array([[0.2, 0.5]], dtype=np.float64)
    h3.benefit_count[1] = 25
    h3.benefit_mean[1] = 0.05
    h3.benefit_m2[1] = 1e-4
    h3.skill_count[1] = 25
    h3.skill_mean[1] = 0.05
    h3.skill_m2[1] = 1e-4
    diag3 = net_both.step(np.array([1.0]), np.array([0.5]))
    assert h3.cell_states()[1] is CellState.ACTIVE
    assert 1 in diag3.layer_diagnostics[0].graduated_by_benefit
    assert 1 not in diag3.layer_diagnostics[0].graduated_by_stiffness
    assert int(h3.benefit_count[1]) == 0 and float(h3.benefit_mean[1]) == 0.0
    assert int(h3.skill_count[1]) == 0 and float(h3.skill_mean[1]) == 0.0


def test_softsign_network_runs_cleanly_without_warnings() -> None:
    """Softsign activation works end-to-end across forward, inference, update, and relax."""
    cfg = NetworkConfig(activation="softsign", auto_wake=False)
    net = PredictiveSpringNetwork([3, 5, 2], [3], config=cfg, seed=55)
    rng = np.random.default_rng(56)
    for _ in range(25):
        diag = net.step(rng.uniform(-2.0, 2.0, 3), rng.uniform(-0.7, 0.7, 2))
        assert np.all(np.isfinite(diag.y_pred))
        assert diag.final_energy <= diag.initial_energy + 1e-12
    net.relax(steps=5)


def test_stiffness_coupled_inference_mobility_freezes_locked_cell() -> None:
    """Locked hidden cell (k_eff=1) stays bitwise fixed during PC inference while plastic cell moves."""
    cfg = NetworkConfig(t_infer=15, auto_wake=False, sigma_b_init=0.0)
    x = np.array([0.7, -0.5], dtype=np.float64)
    target = np.array([0.85], dtype=np.float64)

    # Reference network with cell 0 unlocked to verify non-vacuous gradient drive on cell 0.
    net_unlocked = PredictiveSpringNetwork([2, 2, 1], [2], config=cfg, seed=2401)
    h_u = net_unlocked.layers[0]
    o_u = net_unlocked.layers[1]
    h_u.W = np.array([[0.6, -0.4], [-0.5, 0.7]], dtype=np.float64)
    h_u.W0 = h_u.W.copy()
    h_u.b = np.array([0.1, -0.1], dtype=np.float64)
    h_u.b0 = h_u.b.copy()
    h_u.K[:] = 0.0
    h_u.error_ema[:] = 0.0
    o_u.W = np.array([[1.4, 1.4]], dtype=np.float64)
    o_u.b[:] = 0.0
    net_unlocked.step(x, target)
    assert float(h_u.error_ema[0]) > 1e-4

    # Locked vs plastic hidden cell network (identical weights, cell 0 locked with K=1.0).
    net = PredictiveSpringNetwork([2, 2, 1], [2], config=cfg, seed=2401)
    hidden = net.layers[0]
    output = net.layers[1]
    hidden.W = np.array([[0.6, -0.4], [-0.5, 0.7]], dtype=np.float64)
    hidden.W0 = hidden.W.copy()
    hidden.b = np.array([0.1, -0.1], dtype=np.float64)
    hidden.b0 = hidden.b.copy()
    hidden.K[0, :] = 1.0  # k_eff[0] = 1.0 -> m_infer[0] = 0.0
    hidden.K[1, :] = 0.0  # k_eff[1] = 0.0 -> m_infer[1] = 1.0
    hidden.error_ema[:] = 0.0
    output.W = np.array([[1.4, 1.4]], dtype=np.float64)
    output.b[:] = 0.0

    w0_before = hidden.W[0].copy()
    b0_before = float(hidden.b[0])

    # Spy on _evaluate_errors_and_energy to assert bitwise mu_0 == mu_fwd_0 on every inference call.
    h_fwd, _ = hidden.forward(x)
    observed_locked_states: list[float] = []
    orig_eval = net._evaluate_errors_and_energy

    def _spy_eval(
        mus: list[np.ndarray],
        y_t: np.ndarray,
        m_out_f: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        observed_locked_states.append(float(mus[1][0]))
        return orig_eval(mus, y_t, m_out_f)

    net._evaluate_errors_and_energy = _spy_eval  # type: ignore[method-assign]
    diag = net.step(x, target)

    # Locked cell state stayed bitwise identical to forward warm-start throughout inference.
    assert len(observed_locked_states) >= 2
    assert all(val == float(h_fwd[0]) for val in observed_locked_states)
    assert float(hidden.error_ema[0]) == 0.0
    assert np.allclose(hidden.W[0], w0_before, atol=1e-15, rtol=0.0)
    assert abs(float(hidden.b[0]) - b0_before) <= 1e-15

    # Plastic cell moved and free energy decreased monotonically.
    assert float(hidden.error_ema[1]) > 1e-4
    energies = np.asarray(diag.energy_trace, dtype=np.float64)
    assert energies.size >= 2
    for s in range(energies.size - 1):
        assert energies[s + 1] <= energies[s] + 1e-12
    assert diag.final_energy < diag.initial_energy


def test_unified_output_forward_drive_and_intermediate_post_inference() -> None:
    """Output layer updates uniformly from (mu_fwd, e_fwd) across active & maturing cols; hidden layers use e_post."""
    cfg = NetworkConfig(t_infer=15, t_ramp=5, auto_wake=False, sigma_b_init=0.0)
    net = PredictiveSpringNetwork([2, 4, 4, 2], [2, 2], config=cfg, seed=2402)

    # Wake one maturing cell (index 2) in layer 0 and one (index 2) in layer 1.
    woken_0 = net.wake_layer_batch(0, 1)
    woken_1 = net.wake_layer_batch(1, 1)
    assert woken_0 == [2]
    assert woken_1 == [2]

    l0, l1, l2 = net.layers[0], net.layers[1], net.layers[2]
    l0.tau[2] = cfg.t_ramp
    l1.tau[2] = cfg.t_ramp

    # Configure deterministic non-zero active and maturing incoming weights; keep silent-wake columns at 0.
    l0.W[:3, :] = np.array(
        [[0.7, -0.4], [-0.5, 0.8], [0.9, 0.6]],
        dtype=np.float64,
    )
    l0.b[:] = 0.0
    l1.W[:3, :2] = np.array(
        [[0.8, -0.6], [-0.5, 0.7], [0.85, -0.45]],
        dtype=np.float64,
    )
    l1.W[:, 2:] = 0.0
    l1.b[:] = 0.0
    # Large active output weights so PC inference substantially shrinks e_post^{(3)} relative to e_fwd^{(3)}.
    l2.W[:, :2] = np.array(
        [[2.2, -1.8], [-1.5, 2.0]],
        dtype=np.float64,
    )
    l2.W[:, 2:] = 0.0
    l2.W0[:] = 0.0
    l2.K[:] = 0.0
    l2.b[:] = 0.0
    l2.b0[:] = 0.0
    l2.kb[:] = 0.0

    x = np.array([0.8, 0.6], dtype=np.float64)
    target = np.array([0.85, -0.85], dtype=np.float64)
    output_mask = np.array([1.0, 0.0], dtype=np.float64)

    # Precompute exact forward activations & expected output updates on active head 0.
    h1_fwd, _ = l0.forward(x)
    h2_fwd, _ = l1.forward(h1_fwd)
    y_fwd, theta_out_fwd = l2.forward(h2_fwd)
    assert abs(float(h1_fwd[2])) > 0.1
    assert abs(float(h2_fwd[0])) > 0.1
    assert abs(float(h2_fwd[2])) > 0.1

    e_fwd_0 = float(target[0] - y_fwd[0])
    tanh_out_0 = float(np.tanh(theta_out_fwd[0]))
    f_prime_tilde_0 = max(1.0 - tanh_out_0 * tanh_out_0, cfg.eps_f)

    # Active source column 0 uses eta_act with (mu_fwd, e_fwd).
    w_out_00_before = float(l2.W[0, 0])
    expected_delta_out_00 = float(
        np.clip(e_fwd_0 * 1.0 * f_prime_tilde_0 * float(h2_fwd[0]), -cfg.delta_max, cfg.delta_max)
    )
    expected_w_out_00 = w_out_00_before + cfg.eta_act * expected_delta_out_00

    # Maturing source column 2 uses eta_mat boost with (mu_fwd, e_fwd).
    expected_delta_out_02 = float(
        np.clip(e_fwd_0 * 1.0 * f_prime_tilde_0 * float(h2_fwd[2]), -cfg.delta_max, cfg.delta_max)
    )
    expected_w_out_02 = cfg.eta_mat * expected_delta_out_02

    # Output bias on active head 0 also uses exact forward drive with eta_act.
    expected_delta_b_0 = float(np.clip(e_fwd_0 * 1.0 * f_prime_tilde_0, -cfg.delta_max, cfg.delta_max))
    expected_b_0 = cfg.eta_act * expected_delta_b_0

    l2_row1_W_before = l2.W[1].copy()
    l2_row1_W0_before = l2.W0[1].copy()
    l2_row1_K_before = l2.K[1].copy()
    l2_row1_U_before = l2.U[1].copy()
    l2_row1_b_before = float(l2.b[1])
    l2_row1_ema_before = float(l2.error_ema[1])

    diag = net.step(x, target, output_mask=output_mask)

    # Confirm PC inference genuinely shrunk post-inference output error (non-vacuous separation).
    assert abs(float(diag.output_error[0])) < abs(e_fwd_0) * 0.5

    # Output layer (l=L), active head 0: ACTIVE column 0, MATURING column 2 (eta_mat boost), and bias match exact forward drive.
    assert abs(float(l2.W[0, 0]) - expected_w_out_00) < 1e-12
    assert abs(float(l2.W[0, 2]) - expected_w_out_02) < 1e-12
    assert abs(float(l2.b[0]) - expected_b_0) < 1e-12
    assert abs(float(l2.W[0, 2])) > 1e-4

    # Output layer (l=L), masked head 1 remained strictly bitwise frozen (active + maturing cols + bias + EMA).
    assert float(l2.W[1, 2]) == 0.0
    assert np.array_equal(l2.W[1], l2_row1_W_before)
    assert np.array_equal(l2.W0[1], l2_row1_W0_before)
    assert np.array_equal(l2.K[1], l2_row1_K_before)
    assert np.array_equal(l2.U[1], l2_row1_U_before)
    assert float(l2.b[1]) == l2_row1_b_before
    assert float(l2.error_ema[1]) == l2_row1_ema_before

    # Intermediate layer (l=2 < L), maturing column 2 updated via post-inference e_post^{(2)} (non-zero!).
    assert float(np.max(np.abs(l1.W[:2, 2]))) > 1e-5

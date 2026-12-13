"""Additional unit tests for configuration bounds, activations, edge cases, and Level 2 hooks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spring_cell import (
    CellConfig,
    CellState,
    PredictiveSpringCell,
    SoftsignActivation,
    TanhActivation,
    compute_effective_stiffness,
    compute_error_gate,
    compute_selectivity_gate,
    get_activation,
    update_error_ema,
)


def test_config_defaults_and_immutability() -> None:
    """Default CellConfig matches v1.1.0-locked defaults and is strictly immutable."""
    cfg = CellConfig()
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
    assert cfg.sigma_e == 0.08
    assert cfg.sigma_a == 0.10
    assert cfg.theta_z == 0.25
    assert cfg.eps_f == 0.05
    assert cfg.eps_z == 1e-6
    assert cfg.delta_max == 1.0
    assert cfg.t_grace == 200
    assert cfg.t_ramp == 20
    assert cfg.k_min == 0.20
    assert cfg.sigma_init == 0.05
    assert cfg.activation == "tanh"
    assert cfg.beta / (cfg.gamma * cfg.alpha_k) == pytest.approx(1.60)

    with pytest.raises(AttributeError):
        cfg.gamma = 30.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"eta_act": 0.0},
        {"eta_act": 0.6, "eta_mat": 0.6},
        {"eta_act": 0.2, "eta_mat": 0.1},
        {"eta_rel": 0.0},
        {"eta_rel": 1.1},
        {"gamma": 4.9},
        {"gamma": 200.1},
        {"beta": 0.0},
        {"beta": 0.21},
        {"p": 1.9},
        {"p": 6.1},
        {"alpha_k": 0.0},
        {"alpha_b": 0.25},
        {"rho_u": 0.0},
        {"rho_e": 0.0},
        {"rho_e": -0.05},
        {"rho_e": 1.01},
        {"rho_e": float("nan")},
        {"rho_e": float("inf")},
        {"error_ema_init": 0.0},
        {"error_ema_init": -0.1},
        {"error_ema_init": float("nan")},
        {"error_ema_init": float("inf")},
        {"sigma_e": 0.01},
        {"sigma_a": 0.01},
        {"theta_z": -0.1},
        {"eps_f": 0.005},
        {"eps_z": 0.0},
        {"delta_max": 0.1},
        {"t_grace": 19, "t_ramp": 1},
        {"t_grace": 200, "t_ramp": 31},  # (3 * 200) // 20 = 30
        {"t_grace": 200, "t_ramp": 0},
        {"k_min": 0.05},
        {"sigma_init": 0.001},
        {"activation": "relu"},
        {"gamma": float("nan")},
        {"gamma": float("inf")},
    ],
)
def test_config_rejects_invalid_bounds(kwargs: dict[str, object]) -> None:
    """CellConfig rejects out-of-range, non-finite, and timing-violating hyperparameters."""
    with pytest.raises(ValueError):
        CellConfig(**kwargs)  # type: ignore[arg-type]


def test_config_rejects_booleans_for_numeric_fields() -> None:
    """Booleans are rejected even though bool subclasses int in Python."""
    with pytest.raises(TypeError):
        CellConfig(t_ramp=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CellConfig(theta_z=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CellConfig(rho_e=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CellConfig(error_ema_init=True)  # type: ignore[arg-type]


def test_error_ema_lifecycle_and_relax_invariance() -> None:
    """Verify error_ema initialization, step/step_with_error updates, relax invariance, and sleep reset."""
    cfg = CellConfig(rho_e=0.1, error_ema_init=0.75, sigma_e=0.08)

    # 1. DORMANT init -> 0.0, untouched by step() and step_with_error().
    dormant = PredictiveSpringCell(n_inputs=3, config=cfg, initial_state=CellState.DORMANT)
    assert dormant.error_ema == 0.0
    x = np.array([0.5, -0.3, 0.2], dtype=np.float64)
    d1 = dormant.step(x, target=0.7)
    d2 = dormant.step_with_error(x, error=-0.9)
    assert d1.error_ema == 0.0
    assert d2.error_ema == 0.0
    assert dormant.error_ema == 0.0

    # 2. wake() initializes error_ema = config.error_ema_init.
    dormant.wake(np.random.default_rng(1234))
    assert dormant.state is CellState.MATURING
    assert dormant.error_ema == cfg.error_ema_init

    # 3. MATURING and ACTIVE direct construction initialize error_ema = config.error_ema_init.
    mat_cell = PredictiveSpringCell(n_inputs=3, config=cfg, initial_state=CellState.MATURING)
    act_cell = PredictiveSpringCell(n_inputs=3, config=cfg, initial_state=CellState.ACTIVE)
    assert mat_cell.error_ema == cfg.error_ema_init
    assert act_cell.error_ema == cfg.error_ema_init

    # 4. Exact per-step update equation in both step() and step_with_error().
    y_hat = act_cell.forward(x)
    target = 0.5
    expected_e1 = target - y_hat
    expected_ema1 = update_error_ema(cfg.error_ema_init, expected_e1, cfg.rho_e)
    diag_step = act_cell.step(x, target=target)
    assert diag_step.error_ema == pytest.approx(expected_ema1, rel=1e-15, abs=1e-15)
    assert act_cell.error_ema == diag_step.error_ema

    ext_err = -0.4
    expected_ema2 = update_error_ema(expected_ema1, ext_err, cfg.rho_e)
    diag_ext = act_cell.step_with_error(x, error=ext_err)
    assert diag_ext.error_ema == pytest.approx(expected_ema2, rel=1e-15, abs=1e-15)
    assert act_cell.error_ema == diag_ext.error_ema

    # Verify g_err formula uses E_bar directly without re-squaring.
    assert compute_error_gate(0.0128, 0.08) == pytest.approx(math.exp(-1.0), rel=1e-15)

    # 5. relax() must NOT modify error_ema (bitwise unchanged).
    ema_before_relax = act_cell.error_ema
    act_cell.k = np.array([1.0, 0.5, 0.8], dtype=np.float64)
    act_cell.relax(steps=10)
    assert act_cell.error_ema == ema_before_relax

    # 6. sleep() resets error_ema to exact 0.0.
    act_cell.sleep()
    assert act_cell.state is CellState.DORMANT
    assert act_cell.error_ema == 0.0

    # 7. Setter rejects negative and non-finite error_ema.
    with pytest.raises(ValueError):
        act_cell.error_ema = -1e-6
    with pytest.raises(ValueError):
        act_cell.error_ema = float("nan")
    with pytest.raises(ValueError):
        act_cell.error_ema = float("inf")


def test_activations_and_derivative_floor_saturation() -> None:
    """Both tanh and softsign enforce derivative floor and handle extreme theta without overflow."""
    tanh_act = get_activation("tanh")
    softsign_act = get_activation("softsign")
    assert isinstance(tanh_act, TanhActivation)
    assert isinstance(softsign_act, SoftsignActivation)

    eps_f = 0.05
    for theta in (-1e12, -50.0, 50.0, 1e12):
        assert math.isfinite(tanh_act.forward(theta))
        assert tanh_act.floored_derivative(theta, eps_f) == pytest.approx(eps_f)

        assert math.isfinite(softsign_act.forward(theta))
        assert softsign_act.floored_derivative(theta, eps_f) == pytest.approx(eps_f)

    assert tanh_act.derivative(0.0) == 1.0
    assert softsign_act.derivative(0.0) == 1.0
    assert softsign_act.forward(3.0) == pytest.approx(0.75)
    assert softsign_act.derivative(3.0) == pytest.approx(1.0 / 16.0)


def test_single_input_selectivity_branch() -> None:
    """N=1 uses the explicit threshold rule S_sel,1 = 1 if u_1 > eps_z else 0."""
    eps_z = 1e-6
    s_inactive = compute_selectivity_gate(
        np.array([eps_z], dtype=np.float64), theta_z=0.25, eps_z=eps_z
    )
    s_active = compute_selectivity_gate(
        np.array([2e-6], dtype=np.float64), theta_z=0.25, eps_z=eps_z
    )
    assert float(s_inactive[0]) == 0.0
    assert float(s_active[0]) == 1.0


def test_top_decile_effective_stiffness_exact_ceiling() -> None:
    """k_eff uses exact (N + 9) // 10 without float rounding drift."""
    k = np.zeros(290, dtype=np.float64)
    k[:29] = 1.0
    assert compute_effective_stiffness(k) == pytest.approx(1.0, abs=1e-15)
    assert compute_effective_stiffness(np.array([0.42], dtype=np.float64)) == pytest.approx(0.42)


def test_lifecycle_guards_and_level2_external_error_contract() -> None:
    """Verify wake() guard, ACTIVE persistence, explicit sleep(), and step_with_error()."""
    cfg = CellConfig(activation="softsign")
    cell = PredictiveSpringCell(n_inputs=3, config=cfg, initial_state=CellState.DORMANT)

    rng = np.random.default_rng(999)
    cell.wake(rng)
    assert cell.state is CellState.MATURING
    assert cell.gate() == pytest.approx(1.0 / cfg.t_ramp)

    with pytest.raises(RuntimeError):
        cell.wake(rng)

    active_cell = PredictiveSpringCell(n_inputs=3, config=cfg, initial_state=CellState.ACTIVE)
    for _ in range(cfg.t_grace + 50):
        diag = active_cell.step_with_error(rng.normal(size=3), error=0.5)
        assert diag.state is CellState.ACTIVE

    active_cell.sleep()
    assert active_cell.state is CellState.DORMANT
    assert active_cell.error_ema == 0.0
    assert active_cell.mechanical_frustration() == 0.0
    assert active_cell.effective_stiffness() == 0.0

    with pytest.raises(ValueError):
        active_cell.forward(np.array([1.0, float("nan"), 0.0], dtype=np.float64))
    with pytest.raises(ValueError):
        active_cell.step(np.array([1.0, 0.0, 0.0], dtype=np.float64), target=float("inf"))

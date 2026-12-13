"""Mandatory eight mathematical invariant tests for Level 1 Predictive Spring Cell (v1.1.0-locked).

Spec reference: Section 7 (`tests/test_invariants.py`).
All tests use deterministic RNG seeds and zero mocked core math.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from spring_cell import (
    CellConfig,
    CellState,
    PredictiveSpringCell,
    quartic_anchor_update_vector,
)


def test_01_unconditional_stability_no_oscillation() -> None:
    """Implicit Euler remains unconditionally stable and non-oscillatory at high gamma."""
    # Spec Section 5 requires eta_mat >= eta_act; explicitly set eta_mat = 0.25 for eta_act = 0.2.
    cfg = CellConfig(gamma=100.0, eta_act=0.2, eta_mat=0.25)
    max_equilibrium_displacement = cfg.delta_max / cfg.gamma

    # Part A: Pure elastic relaxation from w(0) = 1.0 toward w0 = 0.0 with k = 1.0.
    cell_rel = PredictiveSpringCell(n_inputs=1, config=cfg, initial_state=CellState.ACTIVE)
    cell_rel.w = np.array([1.0], dtype=np.float64)
    cell_rel.w0 = np.array([0.0], dtype=np.float64)
    cell_rel.k = np.array([1.0], dtype=np.float64)
    cell_rel.b = 1.0
    cell_rel.b0 = 0.0
    cell_rel.kb = 1.0

    rel_trace = [float(cell_rel.w[0])]
    for _ in range(200):
        cell_rel.relax(steps=1)
        val = float(cell_rel.w[0])
        assert math.isfinite(val)
        rel_trace.append(val)

    rel_arr = np.asarray(rel_trace, dtype=np.float64)
    assert np.all(np.isfinite(rel_arr))
    assert np.all(rel_arr >= 0.0)
    assert np.all(np.diff(rel_arr) <= 0.0)
    assert abs(rel_arr[-1] - 0.0) <= max_equilibrium_displacement + 1e-6

    # Part B: Constant saturated drive (+Delta_max) via external error hook.
    cell_drv = PredictiveSpringCell(n_inputs=1, config=cfg, initial_state=CellState.ACTIVE)
    cell_drv.w = np.array([1.0], dtype=np.float64)
    cell_drv.w0 = np.array([0.0], dtype=np.float64)
    cell_drv.k = np.array([1.0], dtype=np.float64)
    cell_drv.kb = 1.0

    w_star_exact = 0.0 + cfg.delta_max / cfg.gamma
    drv_trace = [float(cell_drv.w[0])]
    for _ in range(200):
        diag = cell_drv.step_with_error(np.array([10.0], dtype=np.float64), error=10.0)
        assert math.isfinite(diag.y_hat)
        assert math.isfinite(float(cell_drv.w[0]))
        drv_trace.append(float(cell_drv.w[0]))

    drv_arr = np.asarray(drv_trace, dtype=np.float64)
    assert np.all(np.isfinite(drv_arr))
    residuals = drv_arr - w_star_exact
    assert np.all(residuals >= -1e-15)
    assert np.all(np.diff(drv_arr) <= 1e-15)
    assert abs(drv_arr[-1] - 0.0) <= max_equilibrium_displacement + 1e-6
    assert drv_arr[-1] == pytest.approx(w_star_exact, abs=1e-12)

    # Part C: Full step() with fixed input and target in safe range.
    cell_step = PredictiveSpringCell(n_inputs=1, config=cfg, initial_state=CellState.ACTIVE)
    cell_step.w = np.array([1.0], dtype=np.float64)
    cell_step.w0 = np.array([0.0], dtype=np.float64)
    cell_step.k = np.array([1.0], dtype=np.float64)
    cell_step.kb = 1.0

    step_trace = [float(cell_step.w[0])]
    for _ in range(200):
        cell_step.step(np.array([1.0], dtype=np.float64), target=0.85)
        step_trace.append(float(cell_step.w[0]))

    step_arr = np.asarray(step_trace, dtype=np.float64)
    assert np.all(np.isfinite(step_arr))
    w_star_step = step_arr[-1]
    assert np.all(step_arr - w_star_step >= -1e-15)
    assert np.all(np.diff(step_arr) <= 1e-15)
    assert abs(w_star_step - 0.0) <= max_equilibrium_displacement + 1e-6


def test_02_zero_anchor_drift_when_fully_locked() -> None:
    """A fully locked synapse (k_i = 1.0) suffers exactly 0.0 anchor drift over 1,000 steps."""
    cfg = CellConfig()
    cell = PredictiveSpringCell(n_inputs=2, config=cfg, initial_state=CellState.ACTIVE)
    initial_anchor = np.array([0.65, -0.35], dtype=np.float64)
    cell.w = initial_anchor.copy()
    cell.w0 = initial_anchor.copy()
    cell.k = np.array([1.0, 1.0], dtype=np.float64)
    cell.kb = 1.0

    rng = np.random.default_rng(202602)
    for _ in range(1000):
        x = rng.uniform(0.5, 1.5, size=2)
        cell.step(x, target=-0.85)

    assert cell.w0[0] == 0.65
    assert cell.w0[1] == -0.35
    assert float(np.max(np.abs(cell.w0 - initial_anchor))) == 0.0


def test_03_quartic_shield_attenuation() -> None:
    """Verify exact (1 - k)^4 = 1e-4 attenuation and full-step Euler-contracted ratio."""
    cfg = CellConfig()
    expected_quartic_ratio = (1.0 - 0.9) ** cfg.p  # 1e-4
    stretch = 0.5

    # Part A: Pure quartic shield equation with identical stretch (w_next - w0).
    w0 = np.array([0.0, 0.0], dtype=np.float64)
    w_next = np.array([stretch, stretch], dtype=np.float64)
    k = np.array([0.0, 0.9], dtype=np.float64)
    w0_next = quartic_anchor_update_vector(w_next=w_next, w0=w0, k=k, beta=cfg.beta, p=cfg.p)
    delta_w0 = np.abs(w0_next - w0)
    ratio_pure = float(delta_w0[1] / delta_w0[0])
    assert abs(ratio_pure - expected_quartic_ratio) / expected_quartic_ratio < 1e-6

    # Part B: Full step() with post-Euler matched stretch w(t+1) - w0(t) == stretch.
    cell_matched = PredictiveSpringCell(n_inputs=2, config=cfg, initial_state=CellState.ACTIVE)
    cell_matched.w0 = np.array([0.0, 0.0], dtype=np.float64)
    cell_matched.k = np.array([0.0, 0.9], dtype=np.float64)
    cell_matched.w = np.array(
        [stretch, stretch * (1.0 + cfg.eta_act * cfg.gamma * 0.9)],
        dtype=np.float64,
    )
    cell_matched.step(np.array([0.0, 0.0], dtype=np.float64), target=0.0)
    assert cell_matched.w[0] == pytest.approx(stretch, rel=1e-12)
    assert cell_matched.w[1] == pytest.approx(stretch, rel=1e-12)
    ratio_matched = float(abs(cell_matched.w0[1]) / abs(cell_matched.w0[0]))
    assert abs(ratio_matched - expected_quartic_ratio) / expected_quartic_ratio < 1e-6

    # Part C: Full step() with identical initial stretch w(0) - w0(0) == stretch.
    # Implicit Euler contracts w[1] by 1 / (1 + 0.9 * eta_act * gamma) prior to the quartic shield.
    cell_full = PredictiveSpringCell(n_inputs=2, config=cfg, initial_state=CellState.ACTIVE)
    cell_full.w0 = np.array([0.0, 0.0], dtype=np.float64)
    cell_full.k = np.array([0.0, 0.9], dtype=np.float64)
    cell_full.w = np.array([stretch, stretch], dtype=np.float64)
    cell_full.step(np.array([0.0, 0.0], dtype=np.float64), target=0.0)
    expected_full_step_ratio = expected_quartic_ratio / (1.0 + 0.9 * cfg.eta_act * cfg.gamma)
    ratio_full_step = float(abs(cell_full.w0[1]) / abs(cell_full.w0[0]))
    assert abs(ratio_full_step - expected_full_step_ratio) / expected_full_step_ratio < 1e-6


def test_04_no_empty_lock_under_high_error_or_misalignment() -> None:
    """Stiffness growth is blocked (< 1e-6) when error is high OR anchor is misaligned."""
    cfg = CellConfig()

    # Scenario (a): High error |e| = 1.2 with aligned weights (w == w0) and active selectivity.
    cell_err = PredictiveSpringCell(n_inputs=2, config=cfg, initial_state=CellState.ACTIVE)
    cell_err.w = np.array([0.5, 0.0], dtype=np.float64)
    cell_err.w0 = np.array([0.5, 0.0], dtype=np.float64)
    cell_err.k = np.array([0.0, 0.0], dtype=np.float64)
    cell_err.u = np.array([0.5, 0.0], dtype=np.float64)

    x = np.array([1.0, 0.0], dtype=np.float64)
    y_hat_err = cell_err.forward(x)
    diag_err = cell_err.step(x, target=y_hat_err - 1.2)
    assert abs(diag_err.error) == pytest.approx(1.2, abs=1e-12)
    assert float(cell_err.k[0]) < 1e-6
    assert float(cell_err.k[1]) < 1e-6

    # Scenario (b): Zero error e = 0.0 and error_ema = 0.0 (so g_err == 1.0) with |w - w0| = 1.0.
    cell_mis = PredictiveSpringCell(n_inputs=2, config=cfg, initial_state=CellState.ACTIVE)
    cell_mis.w = np.array([1.0, 0.0], dtype=np.float64)
    cell_mis.w0 = np.array([0.0, 0.0], dtype=np.float64)
    cell_mis.k = np.array([0.0, 0.0], dtype=np.float64)
    cell_mis.u = np.array([0.5, 0.0], dtype=np.float64)
    cell_mis.error_ema = 0.0

    y_hat_mis = cell_mis.forward(x)
    diag_mis = cell_mis.step(x, target=y_hat_mis)
    assert abs(diag_mis.error) < 1e-15
    assert diag_mis.error_ema == 0.0
    assert float(cell_mis.k[0]) < 1e-6
    assert float(cell_mis.k[1]) < 1e-6


def test_05_synaptic_selectivity_signal_vs_noise() -> None:
    """Signal synapses stiffen and genuinely learn the signal (MSE < 0.02); noise stays soft."""
    cfg = CellConfig()
    cell = PredictiveSpringCell(n_inputs=10, config=cfg, initial_state=CellState.ACTIVE)
    rng = np.random.default_rng(202605)

    true_signal_weights = np.array([0.6, -0.5], dtype=np.float64)
    for _ in range(800):
        x = np.empty(10, dtype=np.float64)
        x[:2] = rng.uniform(-1.0, 1.0, size=2)
        x[2:] = rng.normal(0.0, 0.05, size=8)
        target = float(math.tanh(float(np.dot(true_signal_weights, x[:2]))))
        cell.step(x, target=target)

    # Evaluate genuine learning on a deterministic held-out set (guards against premature lock).
    eval_errors = []
    for _ in range(200):
        x_eval = np.empty(10, dtype=np.float64)
        x_eval[:2] = rng.uniform(-1.0, 1.0, size=2)
        x_eval[2:] = rng.normal(0.0, 0.05, size=8)
        y_eval = float(math.tanh(float(np.dot(true_signal_weights, x_eval[:2]))))
        eval_errors.append((cell.forward(x_eval) - y_eval) ** 2)
    eval_mse = float(np.mean(eval_errors))

    mean_k_signal = float(np.mean(cell.k[:2]))
    mean_k_noise = float(np.mean(cell.k[2:]))
    assert mean_k_signal > 0.5
    assert mean_k_noise < 0.05
    assert eval_mse < 0.02


def test_06_protected_bias_resistance() -> None:
    """Locked bias anchor (kb = 1.0, b0 = 0.4) has zero drift and relaxes back to 0.4."""
    cfg = CellConfig()
    cell = PredictiveSpringCell(n_inputs=4, config=cfg, initial_state=CellState.ACTIVE)
    cell.b0 = 0.4
    cell.b = 0.4
    cell.kb = 1.0
    cell.k = np.ones(4, dtype=np.float64)

    rng = np.random.default_rng(202606)
    for _ in range(500):
        x = rng.uniform(-0.5, 0.5, size=4)
        cell.step(x, target=-0.85)

    assert cell.b0 == 0.4
    assert cell.kb == 1.0

    cell.relax(steps=20)
    assert cell.b == pytest.approx(0.4, abs=1e-9)
    assert cell.b0 == 0.4


def test_07_strict_dormant_isolation() -> None:
    """A DORMANT cell outputs 0.0 and keeps all state tensors, tau, and error_ema bitwise 0.0."""
    cfg = CellConfig()
    cell = PredictiveSpringCell(n_inputs=6, config=cfg, initial_state=CellState.DORMANT)
    rng = np.random.default_rng(202607)

    assert cell.error_ema == 0.0

    for i in range(100):
        x = rng.uniform(-2.0, 2.0, size=6)
        x = np.where(np.abs(x) < 0.1, 0.5, x)
        target = float(rng.choice([-0.8, 0.8]))

        assert cell.gate() == 0.0
        assert cell.forward(x) == 0.0
        diag = cell.step(x, target=target) if i % 2 == 0 else cell.step_with_error(x, error=target)

        assert diag.y_hat == 0.0
        assert diag.error == 0.0
        assert diag.error_ema == 0.0
        assert diag.gate == 0.0
        assert diag.k_eff == 0.0
        assert diag.frustration == 0.0
        assert diag.state is CellState.DORMANT

    assert np.array_equal(cell.w, np.zeros(6, dtype=np.float64))
    assert np.array_equal(cell.w0, np.zeros(6, dtype=np.float64))
    assert np.array_equal(cell.k, np.zeros(6, dtype=np.float64))
    assert np.array_equal(cell.u, np.zeros(6, dtype=np.float64))
    assert cell.b == 0.0
    assert cell.b0 == 0.0
    assert cell.kb == 0.0
    assert cell.tau == 0
    assert cell.error_ema == 0.0
    assert cell.state is CellState.DORMANT


def test_08_lifecycle_sparse_survival_and_recycling() -> None:
    """Sparse 2/20 cell graduates ACTIVE and learns (MSE < 0.05); noise cells recycle DORMANT."""
    cfg = CellConfig()
    n_inputs = 20

    # Cell A: sparse signal on 2 of 20 inputs (10%), remaining 18 are zero.
    cell_sparse = PredictiveSpringCell(n_inputs=n_inputs, config=cfg, initial_state=CellState.DORMANT)
    cell_sparse.wake(np.random.default_rng(2026081))
    assert cell_sparse.state is CellState.MATURING
    assert cell_sparse.error_ema == cfg.error_ema_init

    rng_sparse = np.random.default_rng(2026083)
    for step_idx in range(cfg.t_grace):
        x_a = np.zeros(n_inputs, dtype=np.float64)
        x_a[0] = float(rng_sparse.uniform(-1.0, 1.0))
        x_a[1] = float(rng_sparse.uniform(-1.0, 1.0))
        y_a = float(math.tanh(0.6 * x_a[0] - 0.6 * x_a[1]))
        diag_a = cell_sparse.step(x_a, target=y_a)
        if step_idx < cfg.t_grace - 1:
            assert diag_a.state is CellState.MATURING

    assert cell_sparse.state is CellState.ACTIVE
    assert cell_sparse.gate() == 1.0
    assert cell_sparse.effective_stiffness() >= cfg.k_min

    # Verify Cell A genuinely learned the sparse signal (no silent premature lock).
    eval_sq_errors = []
    for _ in range(200):
        x_eval = np.zeros(n_inputs, dtype=np.float64)
        x_eval[0] = float(rng_sparse.uniform(-1.0, 1.0))
        x_eval[1] = float(rng_sparse.uniform(-1.0, 1.0))
        y_eval = float(math.tanh(0.6 * x_eval[0] - 0.6 * x_eval[1]))
        eval_sq_errors.append((cell_sparse.forward(x_eval) - y_eval) ** 2)
    cell_a_eval_mse = float(np.mean(eval_sq_errors))
    assert cell_a_eval_mse < 0.05

    # Cell B: pure unpredictable noise verified across multiple seeds and noise distributions.
    noise_generators = [
        lambda r: (r.normal(0.0, 1.0, size=n_inputs), float(r.uniform(-0.85, 0.85))),
        lambda r: (r.uniform(-1.0, 1.0, size=n_inputs), float(r.uniform(-0.85, 0.85))),
        lambda r: (r.normal(0.0, 1.0, size=n_inputs), float(r.choice([-0.85, 0.85]))),
        lambda r: (
            r.normal(0.0, 1.0, size=n_inputs),
            float(np.clip(r.normal(0.0, 0.5), -0.85, 0.85)),
        ),
    ]

    for dist_idx, gen in enumerate(noise_generators):
        for seed_offset in range(5):
            cell_noise = PredictiveSpringCell(
                n_inputs=n_inputs, config=cfg, initial_state=CellState.DORMANT
            )
            cell_noise.wake(np.random.default_rng(2026082 + dist_idx * 100 + seed_offset))
            rng_noise = np.random.default_rng(2026084 + dist_idx * 100 + seed_offset)

            for step_idx in range(cfg.t_grace):
                x_b, y_b = gen(rng_noise)
                diag_b = cell_noise.step(x_b, target=y_b)
                if step_idx < cfg.t_grace - 1:
                    assert diag_b.state is CellState.MATURING

            assert cell_noise.state is CellState.DORMANT
            assert cell_noise.gate() == 0.0
            assert cell_noise.tau == 0
            assert cell_noise.error_ema == 0.0
            assert np.array_equal(cell_noise.w, np.zeros(n_inputs, dtype=np.float64))
            assert np.array_equal(cell_noise.w0, np.zeros(n_inputs, dtype=np.float64))
            assert np.array_equal(cell_noise.k, np.zeros(n_inputs, dtype=np.float64))
            assert np.array_equal(cell_noise.u, np.zeros(n_inputs, dtype=np.float64))
            assert cell_noise.b == 0.0
            assert cell_noise.b0 == 0.0
            assert cell_noise.kb == 0.0

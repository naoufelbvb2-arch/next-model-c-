"""Contract, validation, and mathematical-gradient tests for Level 4A Temporal Spring Network (v4.1.0-locked)."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from spring_cell import NetworkConfig
from spring_cell.layer import activation_exact_deriv_vec
from spring_cell.temporal_config import DEFAULT_LAMBDA_BANK, TemporalConfig
from spring_cell.temporal_network import TemporalSpringNetwork


def test_temporal_config_defaults_and_immutability() -> None:
    """TemporalConfig inherits v2.5.0-locked defaults, adds cyclic LRU bank, and is frozen."""
    cfg = TemporalConfig()
    assert isinstance(cfg, NetworkConfig)
    assert cfg.lambda_bank == (0.00, 0.60, 0.85, -0.80)
    assert cfg.lambda_bank == DEFAULT_LAMBDA_BANK
    # Inherited v2.5.0-locked defaults untouched.
    assert cfg.sigma_e == 0.07
    assert cfg.theta_wake == 0.028
    assert cfg.eta_act == 0.05
    assert cfg.eta_mat == 0.10
    assert cfg.alpha_k == 0.005

    with pytest.raises(FrozenInstanceError):
        cfg.lambda_bank = (0.0,)  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_bank",
    [
        (),
        [0.0, 0.5],
        (-1.0,),
        (1.0,),
        (0.5, 1.2),
        (-1.05, 0.0),
        (float("nan"),),
        (float("inf"),),
        (True,),
        ("0.5",),
    ],
)
def test_temporal_config_rejects_invalid_lambda_bank(bad_bank: object) -> None:
    """Invalid, non-finite, out-of-range, non-tuple, or boolean lambda_bank entries raise loudly."""
    with pytest.raises((ValueError, TypeError)):
        TemporalConfig(lambda_bank=bad_bank)  # type: ignore[arg-type]


def test_cyclic_lru_bank_and_instantaneous_output_layer() -> None:
    """Hidden layers assign cyclic lambda_bank with beta=sqrt(1-lambda^2); output is pinned to (0, 1)."""
    cfg = TemporalConfig(lambda_bank=(0.0, 0.6, 0.85, -0.8))
    net = TemporalSpringNetwork([2, 10, 3], [6], config=cfg, seed=4001)
    hid = net.layers[0]
    out = net.layers[1]

    expected_lams = np.array([0.0, 0.6, 0.85, -0.8, 0.0, 0.6, 0.85, -0.8, 0.0, 0.6], dtype=np.float64)
    expected_betas = np.sqrt(1.0 - expected_lams * expected_lams)
    assert np.allclose(hid.lambdas, expected_lams, atol=1e-15, rtol=0.0)
    assert np.allclose(hid.betas, expected_betas, atol=1e-15, rtol=0.0)
    # Energy-preserving identity: lambda^2 + beta^2 == 1.0
    assert np.allclose(hid.lambdas**2 + hid.betas**2, np.ones(10), atol=1e-15, rtol=0.0)

    # Output layer strictly instantaneous regardless of lambda_bank.
    assert np.array_equal(out.lambdas, np.zeros(3, dtype=np.float64))
    assert np.array_equal(out.betas, np.ones(3, dtype=np.float64))


def test_zero_target_leakage_into_working_memory() -> None:
    """Stored working memory (v, psi, x_bar) after step(x, target) equals observe(x) bitwise (zero target leakage)."""
    cfg = TemporalConfig(auto_wake=False)
    net_obs = TemporalSpringNetwork([3, 8, 2], [6], config=cfg, seed=4002)
    net_pos = TemporalSpringNetwork([3, 8, 2], [6], config=cfg, seed=4002)
    net_neg = TemporalSpringNetwork([3, 8, 2], [6], config=cfg, seed=4002)

    x0 = np.array([0.5, -0.7, 0.3], dtype=np.float64)
    x1 = np.array([-0.4, 0.6, -0.2], dtype=np.float64)
    for net in (net_obs, net_pos, net_neg):
        net.observe(x0)

    y_obs = net_obs.observe(x1)
    y_none = net_obs.step(x0, target=None)
    assert isinstance(y_none, np.ndarray)

    # Re-sync net_obs to same step t=1 for exact comparison.
    net_ref = TemporalSpringNetwork([3, 8, 2], [6], config=cfg, seed=4002)
    net_ref.observe(x0)
    y_ref = net_ref.step(x1, target=None)
    assert np.array_equal(y_ref, y_obs)

    d_pos = net_pos.step(x1, target=np.array([0.85, -0.85], dtype=np.float64))
    d_neg = net_neg.step(x1, target=np.array([-0.85, 0.85], dtype=np.float64))
    assert np.array_equal(d_pos.y_pred, y_ref)
    assert np.array_equal(d_neg.y_pred, y_ref)

    # Working memory (v, psi, x_bar) MUST be bitwise identical across observe(), +target, and -target!
    for l_idx in range(net_ref.num_layers):
        assert np.array_equal(net_pos.layers[l_idx].v, net_ref.layers[l_idx].v)
        assert np.array_equal(net_neg.layers[l_idx].v, net_ref.layers[l_idx].v)
        assert np.array_equal(net_pos.layers[l_idx].psi, net_ref.layers[l_idx].psi)
        assert np.array_equal(net_neg.layers[l_idx].psi, net_ref.layers[l_idx].psi)
        assert np.array_equal(net_pos.layers[l_idx].x_bar, net_ref.layers[l_idx].x_bar)
        assert np.array_equal(net_neg.layers[l_idx].x_bar, net_ref.layers[l_idx].x_bar)


def test_predict_and_relax_working_memory_invariance() -> None:
    """predict() is purely read-only; relax() pulls springs without mutating (v, psi, x_bar) or timers."""
    cfg = TemporalConfig(auto_wake=False)
    net = TemporalSpringNetwork([2, 6, 1], [4], config=cfg, seed=4003)
    net.wake_layer_batch(0, 2)
    net.observe(np.array([0.7, -0.5]))
    net.observe(np.array([-0.2, 0.8]))

    hid = net.layers[0]
    hid.K[0, :] = 0.8
    hid.W0[0, :] = 0.2
    hid.W[0, :] = 0.9

    v_before = hid.v.copy()
    psi_before = hid.psi.copy()
    xbar_before = hid.x_bar.copy()
    ema_before = hid.error_ema.copy()
    tau_before = hid.tau.copy()
    cd_before = net.controller.cooldown_remaining

    p1 = net.predict(np.array([0.1, -0.3]))
    p2 = net.predict(np.array([0.1, -0.3]))
    assert np.array_equal(p1, p2)
    assert np.array_equal(hid.v, v_before)
    assert np.array_equal(hid.psi, psi_before)
    assert np.array_equal(hid.x_bar, xbar_before)

    dist_before = float(np.linalg.norm(hid.W[0] - hid.W0[0]))
    net.relax(steps=10)
    assert float(np.linalg.norm(hid.W[0] - hid.W0[0])) < dist_before * 0.2
    assert np.array_equal(hid.v, v_before)
    assert np.array_equal(hid.psi, psi_before)
    assert np.array_equal(hid.x_bar, xbar_before)
    assert np.array_equal(hid.error_ema, ema_before)
    assert np.array_equal(hid.tau, tau_before)
    assert net.controller.cooldown_remaining == cd_before


def test_temporal_pc_inference_gradient_matches_finite_differences() -> None:
    """Verify exact -dF/dmu^(l) = -e^(l) + W^(l+1)^T (e^(l+1) * a^(l+1) * beta^(l+1) * f'(Theta^(l+1)))."""
    cfg = TemporalConfig(auto_wake=False)
    net = TemporalSpringNetwork([3, 5, 5, 2], [4, 4], config=cfg, seed=4004)
    rng = np.random.default_rng(40040)

    # Advance 2 steps so v_{t-1} is non-zero across both hidden layers.
    net.observe(rng.uniform(-1.0, 1.0, size=3))
    net.observe(rng.uniform(-1.0, 1.0, size=3))
    v_prev_list = [layer.v.copy() for layer in net.layers]

    x = rng.uniform(-1.0, 1.0, size=3)
    y_target = np.array([0.6, -0.5], dtype=np.float64)
    m_out_f = np.ones(2, dtype=np.float64)

    # Perturbed latent states mus (dormant cells stay 0.0).
    mus = [
        x.copy(),
        np.where(net.layers[0].non_dormant_mask(), rng.uniform(-0.6, 0.6, size=5), 0.0),
        np.where(net.layers[1].non_dormant_mask(), rng.uniform(-0.6, 0.6, size=5), 0.0),
        y_target.copy(),
    ]
    errors, thetas, _ = net._evaluate_errors_and_energy(mus, v_prev_list, y_target, m_out_f)
    gates_list = [layer.gates() for layer in net.layers]
    betas_list = [layer.betas for layer in net.layers]

    eps = 1e-6
    for l_idx in range(2):
        next_layer = net.layers[l_idx + 1]
        f_prime_next = activation_exact_deriv_vec(thetas[l_idx + 1], cfg.activation)
        weighted_err = (
            errors[l_idx + 1] * gates_list[l_idx + 1] * betas_list[l_idx + 1] * f_prime_next
        )
        delta_mu_analytic = -errors[l_idx] + next_layer.W.T @ weighted_err

        # Finite-difference -dF/dmu^(l) on all non-dormant cells of hidden layer l_idx.
        for j in np.flatnonzero(net.layers[l_idx].non_dormant_mask()):
            mus_p = [m.copy() for m in mus]
            mus_m = [m.copy() for m in mus]
            mus_p[l_idx + 1][j] += eps
            mus_m[l_idx + 1][j] -= eps
            _, _, e_p = net._evaluate_errors_and_energy(mus_p, v_prev_list, y_target, m_out_f)
            _, _, e_m = net._evaluate_errors_and_energy(mus_m, v_prev_list, y_target, m_out_f)
            neg_grad_fd = -(e_p - e_m) / (2.0 * eps)
            assert math.isclose(float(delta_mu_analytic[j]), neg_grad_fd, abs_tol=1e-7, rel_tol=1e-6)


def test_beta_compensated_hidden_weight_initialization() -> None:
    """Hidden ACTIVE and woken weights scale by 1 / (beta_j * sqrt(N_act)) so Var(beta_j * W_ji) == 1/N_act."""
    bank = (0.00, 0.60, 0.85, -0.80)
    cfg = TemporalConfig(lambda_bank=bank, auto_wake=False)
    n_inputs = 8
    n_cells = 4000
    init_active = 2000
    net = TemporalSpringNetwork([n_inputs, n_cells, 1], [init_active], config=cfg, seed=4101)
    hid = net.layers[0]

    expected_scaled_var = 1.0 / float(n_inputs)

    # Check initial ACTIVE cells across all 4 cyclic bank lambdas.
    for slot, lam in enumerate(bank):
        beta = math.sqrt(1.0 - lam * lam)
        idx = np.arange(slot, init_active, len(bank))
        w_slot = hid.W[idx, :]
        raw_var = float(np.var(w_slot))
        eff_var = float(np.var(beta * w_slot))
        assert math.isclose(eff_var, expected_scaled_var, rel_tol=0.08)
        assert math.isclose(raw_var, expected_scaled_var / (beta * beta), rel_tol=0.08)
        if lam == 0.0:
            assert math.isclose(raw_var, expected_scaled_var, rel_tol=0.08)

    # DORMANT rows remain strictly bitwise 0.0.
    assert np.array_equal(hid.W[init_active:], np.zeros((n_cells - init_active, n_inputs)))

    # Wake remaining 2000 dormant cells and verify identical beta-compensated scaling and zero anchors.
    woken = net.wake_layer_batch(layer_idx=0, count=n_cells - init_active)
    assert len(woken) == n_cells - init_active
    for slot, lam in enumerate(bank):
        beta = math.sqrt(1.0 - lam * lam)
        idx = np.arange(init_active + slot, n_cells, len(bank))
        w_slot = hid.W[idx, :]
        eff_var = float(np.var(beta * w_slot))
        assert math.isclose(eff_var, expected_scaled_var, rel_tol=0.08)

    assert np.array_equal(hid.W0[init_active:], np.zeros((n_cells - init_active, n_inputs)))
    assert np.array_equal(hid.K[init_active:], np.zeros((n_cells - init_active, n_inputs)))
    assert np.array_equal(hid.U[init_active:], np.zeros((n_cells - init_active, n_inputs)))
    assert np.array_equal(net.layers[1].W[:, init_active:], np.zeros((1, n_cells - init_active)))

"""Mandatory eight Level 2 invariant tests (`test_L2_01` through `test_L2_08`).

Spec reference: Level 2 Specification v2.0.0-locked, Section 7.
All tests use deterministic RNG seeds and zero mocked core math.
"""

from __future__ import annotations

import math

import numpy as np

from spring_cell import (
    CellConfig,
    CellState,
    NetworkConfig,
    PredictiveSpringCell,
    PredictiveSpringLayer,
    PredictiveSpringNetwork,
)


def test_L2_01_vectorized_parity() -> None:
    """PredictiveSpringLayer (zscore) matches independent PredictiveSpringCell rows within 1e-12."""
    n_inputs = 5
    n_cells = 6

    cell_cfg = CellConfig()
    layer_cfg = NetworkConfig(
        selectivity_mode="zscore",
        sigma_e=cell_cfg.sigma_e,
        t_grace=cell_cfg.t_grace,
        t_ramp=cell_cfg.t_ramp,
        t_cooldown=cell_cfg.t_grace,
        auto_wake=False,
    )

    rng_init = np.random.default_rng(2026201)
    layer = PredictiveSpringLayer(
        n_inputs=n_inputs,
        n_cells=n_cells,
        config=layer_cfg,
        init_active=2,
        rng=rng_init,
        is_output=False,
    )

    # Build 6 independent Level 1 cells: 2 ACTIVE, 2 MATURING, 2 DORMANT.
    cells: list[PredictiveSpringCell] = []
    for j in range(n_cells):
        if j < 2:
            c = PredictiveSpringCell(n_inputs, cell_cfg, initial_state=CellState.ACTIVE)
            c.w = layer.W[j].copy()
            c.b = float(layer.b[j])
        elif j < 4:
            c = PredictiveSpringCell(n_inputs, cell_cfg, initial_state=CellState.DORMANT)
            c.wake(np.random.default_rng(2026201 + j))
            # Mirror exact cell state into layer row j.
            layer.W[j] = c.w.copy()
            layer.W0[j] = c.w0.copy()
            layer.K[j] = c.k.copy()
            layer.U[j] = c.u.copy()
            layer.b[j] = c.b
            layer.b0[j] = c.b0
            layer.kb[j] = c.kb
            layer.error_ema[j] = c.error_ema
            layer.tau[j] = c.tau
            layer.set_cell_state(j, CellState.MATURING)
        else:
            c = PredictiveSpringCell(n_inputs, cell_cfg, initial_state=CellState.DORMANT)
        cells.append(c)

    rng_steps = np.random.default_rng(2026299)
    max_diff = 0.0
    for _ in range(100):
        x = rng_steps.uniform(-1.0, 1.0, size=n_inputs)
        err = rng_steps.uniform(-0.8, 0.8, size=n_cells)

        y_layer, _ = layer.forward(x)
        y_cells = np.array([c.forward(x) for c in cells], dtype=np.float64)
        max_diff = max(max_diff, float(np.max(np.abs(y_layer - y_cells))))

        layer.update_local(
            x_in=x,
            error=err,
            global_error_ema=None,
            active_input_mask=np.ones(n_inputs, dtype=np.bool_),
            source_maturing_mask=np.zeros(n_inputs, dtype=np.bool_),
            cell_update_mask=None,
        )
        for j, c in enumerate(cells):
            c.step_with_error(x, float(err[j]))

        for j, c in enumerate(cells):
            max_diff = max(
                max_diff,
                float(np.max(np.abs(layer.W[j] - c.w))),
                float(np.max(np.abs(layer.W0[j] - c.w0))),
                float(np.max(np.abs(layer.K[j] - c.k))),
                float(np.max(np.abs(layer.U[j] - c.u))),
                abs(float(layer.b[j]) - c.b),
                abs(float(layer.b0[j]) - c.b0),
                abs(float(layer.kb[j]) - c.kb),
                abs(float(layer.error_ema[j]) - c.error_ema),
            )
            assert int(layer.tau[j]) == c.tau
            assert layer.cell_states()[j] is c.state

    assert max_diff < 1e-12


def test_L2_02_strict_dormant_layer_isolation() -> None:
    """Dormant cells remain bitwise 0.0 across incoming rows, outgoing columns, states, and EMAs."""
    cfg = NetworkConfig(auto_wake=False)
    net = PredictiveSpringNetwork([4, 8, 2], [4], config=cfg, seed=2026202)
    rng = np.random.default_rng(20262020)

    hidden = net.layers[0]
    output = net.layers[1]

    for _ in range(100):
        x = rng.uniform(-1.5, 1.5, size=4)
        target = rng.uniform(-0.8, 0.8, size=2)
        h_out, _ = hidden.forward(x)
        assert np.array_equal(h_out[4:], np.zeros(4, dtype=np.float64))
        net.step(x, target)

    # Incoming rows of dormant cells [4..7]
    assert np.array_equal(hidden.W[4:], np.zeros((4, 4), dtype=np.float64))
    assert np.array_equal(hidden.W0[4:], np.zeros((4, 4), dtype=np.float64))
    assert np.array_equal(hidden.K[4:], np.zeros((4, 4), dtype=np.float64))
    assert np.array_equal(hidden.U[4:], np.zeros((4, 4), dtype=np.float64))
    assert np.array_equal(hidden.b[4:], np.zeros(4, dtype=np.float64))
    assert np.array_equal(hidden.b0[4:], np.zeros(4, dtype=np.float64))
    assert np.array_equal(hidden.kb[4:], np.zeros(4, dtype=np.float64))
    assert np.array_equal(hidden.error_ema[4:], np.zeros(4, dtype=np.float64))
    assert np.array_equal(hidden.tau[4:], np.zeros(4, dtype=np.int64))
    assert np.array_equal(hidden.benefit_count[4:], np.zeros(4, dtype=np.int64))
    assert np.array_equal(hidden.benefit_mean[4:], np.zeros(4, dtype=np.float64))
    assert np.array_equal(hidden.benefit_m2[4:], np.zeros(4, dtype=np.float64))
    assert np.array_equal(hidden.skill_count[4:], np.zeros(4, dtype=np.int64))
    assert np.array_equal(hidden.skill_mean[4:], np.zeros(4, dtype=np.float64))
    assert np.array_equal(hidden.skill_m2[4:], np.zeros(4, dtype=np.float64))
    assert all(s is CellState.DORMANT for s in hidden.cell_states()[4:])

    # Outgoing columns in next layer for dormant cells [4..7]
    assert np.array_equal(output.W[:, 4:], np.zeros((2, 4), dtype=np.float64))
    assert np.array_equal(output.W0[:, 4:], np.zeros((2, 4), dtype=np.float64))
    assert np.array_equal(output.K[:, 4:], np.zeros((2, 4), dtype=np.float64))
    assert np.array_equal(output.U[:, 4:], np.zeros((2, 4), dtype=np.float64))


def test_L2_03_silent_wake_zero_perturbation() -> None:
    """Waking dormant cells via wake_layer_batch causes exactly 0.0 prediction perturbation."""
    cfg = NetworkConfig(auto_wake=False)
    net = PredictiveSpringNetwork([4, 8, 2], [3], config=cfg, seed=2026203)
    rng = np.random.default_rng(20262030)

    # Partially train the network so active weights and biases are non-trivial.
    for _ in range(50):
        x_tr = rng.uniform(-1.0, 1.0, size=4)
        y_tr = np.array([math.tanh(x_tr[0] - x_tr[1]), math.tanh(x_tr[2] + x_tr[3])]) * 0.7
        net.step(x_tr, y_tr)

    x_batch = rng.uniform(-1.0, 1.0, size=(32, 4))
    preds_before = np.array([net.predict(x) for x in x_batch], dtype=np.float64)

    woken = net.wake_layer_batch(layer_idx=0, count=3)
    assert woken == [3, 4, 5]
    assert np.array_equal(net.layers[1].W[:, woken], np.zeros((2, 3), dtype=np.float64))

    # Confirm newly woken hidden cells produce non-zero hidden activations (non-vacuous test).
    h_after, _ = net.layers[0].forward(x_batch[0])
    assert float(np.max(np.abs(h_after[woken]))) > 0.0

    preds_after = np.array([net.predict(x) for x in x_batch], dtype=np.float64)
    max_abs_diff = float(np.max(np.abs(preds_after - preds_before)))
    assert max_abs_diff == 0.0


def test_L2_04_inference_energy_monotonic_descent() -> None:
    """Backtracking energy guard enforces F(s+1) <= F(s) + 1e-12 under large stress weights."""
    cfg = NetworkConfig(t_infer=20, auto_wake=False)
    net = PredictiveSpringNetwork([4, 6, 6, 2], [6, 6], config=cfg, seed=2026204)
    rng = np.random.default_rng(20262040)

    # Stress-test with large weights W ~ N(0, 2.0^2) and zeroed biases across all 3 layers.
    for layer in net.layers:
        layer.W = rng.normal(0.0, 2.0, size=layer.W.shape).astype(np.float64)
        layer.b[:] = 0.0

    # Scaled deterministic input keeps initial output outside the flat tanh(+-4) plateau.
    x = rng.uniform(-0.02, 0.02, size=4)
    y_pred_init = net.predict(x)
    assert float(np.max(np.abs(y_pred_init))) < 0.85

    target = np.where(y_pred_init >= 0.0, -0.75, 0.75)
    diag = net.step(x, target)

    energies = np.asarray(diag.energy_trace, dtype=np.float64)
    assert energies.size >= 2
    assert np.all(np.isfinite(energies))
    for s in range(energies.size - 1):
        assert energies[s + 1] <= energies[s] + 1e-12

    assert diag.final_energy < diag.initial_energy * 0.5


def test_L2_05_contribution_selectivity_dense_and_sparse() -> None:
    """Contribution selectivity locks all dense signal weights AND suppresses noise weights."""
    cfg = NetworkConfig(selectivity_mode="contribution", auto_wake=False)
    rng = np.random.default_rng(2026205)

    # Case (a): Dense 100%-useful layer (2 equally useful inputs — solves Z-score collapse).
    net_dense = PredictiveSpringNetwork([2, 1], [], config=cfg, seed=20262051)
    w_true_dense = np.array([0.6, -0.6], dtype=np.float64)
    for _ in range(1000):
        x = rng.uniform(-1.0, 1.0, size=2)
        y = np.array([math.tanh(float(np.dot(w_true_dense, x)))], dtype=np.float64)
        net_dense.step(x, y)

    eval_sq_dense = []
    for _ in range(200):
        x = rng.uniform(-1.0, 1.0, size=2)
        y = math.tanh(float(np.dot(w_true_dense, x)))
        eval_sq_dense.append((float(net_dense.predict(x)[0]) - y) ** 2)
    eval_mse_dense = float(np.mean(eval_sq_dense))
    k_dense = net_dense.layers[0].K[0]
    assert float(np.min(k_dense)) > 0.5
    assert eval_mse_dense < 0.02

    # Case (b): Mixed layer (2 signal inputs + 6 small noise inputs).
    net_mixed = PredictiveSpringNetwork([8, 1], [], config=cfg, seed=20262052)
    w_true_mixed = np.array([0.65, -0.65], dtype=np.float64)
    for _ in range(1000):
        x = np.empty(8, dtype=np.float64)
        x[:2] = rng.uniform(-1.0, 1.0, size=2)
        x[2:] = rng.normal(0.0, 0.05, size=6)
        y = np.array([math.tanh(float(np.dot(w_true_mixed, x[:2])))], dtype=np.float64)
        net_mixed.step(x, y)

    eval_sq_mixed = []
    for _ in range(200):
        x = np.empty(8, dtype=np.float64)
        x[:2] = rng.uniform(-1.0, 1.0, size=2)
        x[2:] = rng.normal(0.0, 0.05, size=6)
        y = math.tanh(float(np.dot(w_true_mixed, x[:2])))
        eval_sq_mixed.append((float(net_mixed.predict(x)[0]) - y) ** 2)
    eval_mse_mixed = float(np.mean(eval_sq_mixed))

    k_mixed = net_mixed.layers[0].K[0]
    assert float(np.mean(k_mixed[:2])) > 0.5
    assert float(np.mean(k_mixed[2:])) < 0.05
    assert eval_mse_mixed < 0.02


def test_L2_06_hidden_layer_no_premature_lock() -> None:
    """Unified output error EMA prevents hidden stiffening even when hidden local error is ~0."""
    cfg = NetworkConfig(auto_wake=False)
    net = PredictiveSpringNetwork([4, 4, 1], [4], config=cfg, seed=2026206)

    hidden = net.layers[0]
    output = net.layers[1]

    # Set hidden state as aligned and active with zero local EMA, and tiny outgoing weights so e^(1) ~ 0.
    hidden.W0 = hidden.W.copy()
    hidden.U[:] = 0.5
    hidden.error_ema[:] = 0.0
    output.W[:] = 1e-6
    output.W0[:] = 1e-6
    output.error_ema[:] = 0.30
    net.output_error_ema = 0.30

    k_before = hidden.K.copy()
    x = np.array([0.8, -0.7, 0.6, -0.5], dtype=np.float64)
    # Target chosen so |e_out| ~ 0.75 keeps E_out high (~0.30+).
    for _ in range(5):
        diag = net.step(x, np.array([0.75], dtype=np.float64))
        assert diag.output_error_ema >= 0.25

    max_delta_k = float(np.max(hidden.K - k_before))
    assert max_delta_k < 1e-6


def test_L2_07_atomic_recycling_and_serialization() -> None:
    """Verify (a) multi-seed atomic recycling under pure noise and (b) strict single-layer serialization."""
    # Part (a): Multi-seed atomic recycling under pure unpredictable noise over t_grace steps.
    # Verifies neither stiffness nor Welford causal benefit allows pure noise to graduate.
    cfg_a = NetworkConfig(auto_wake=False)
    for seed_idx in range(3):
        net_a = PredictiveSpringNetwork([4, 6, 1], [3], config=cfg_a, seed=20262071 + seed_idx)
        woken = net_a.wake_layer_batch(layer_idx=0, count=3)
        assert woken == [3, 4, 5]

        rng_noise = np.random.default_rng(20262072 + seed_idx * 10)
        for step_idx in range(cfg_a.t_grace):
            x = rng_noise.normal(0.0, 1.0, size=4)
            y = np.array([float(rng_noise.uniform(-0.85, 0.85))], dtype=np.float64)
            net_a.step(x, y)
            if step_idx < cfg_a.t_grace - 1:
                assert net_a.maturing_counts()[0] == 3

        hidden_a = net_a.layers[0]
        output_a = net_a.layers[1]
        assert net_a.dormant_counts()[0] == 3
        assert net_a.maturing_counts()[0] == 0
        assert all(hidden_a.cell_states()[idx] is CellState.DORMANT for idx in woken)
        # Incoming rows & Welford stats zeroed
        assert np.array_equal(hidden_a.W[woken, :], np.zeros((3, 4), dtype=np.float64))
        assert np.array_equal(hidden_a.W0[woken, :], np.zeros((3, 4), dtype=np.float64))
        assert np.array_equal(hidden_a.K[woken, :], np.zeros((3, 4), dtype=np.float64))
        assert np.array_equal(hidden_a.U[woken, :], np.zeros((3, 4), dtype=np.float64))
        assert np.array_equal(hidden_a.b[woken], np.zeros(3, dtype=np.float64))
        assert np.array_equal(hidden_a.b0[woken], np.zeros(3, dtype=np.float64))
        assert np.array_equal(hidden_a.kb[woken], np.zeros(3, dtype=np.float64))
        assert np.array_equal(hidden_a.error_ema[woken], np.zeros(3, dtype=np.float64))
        assert np.array_equal(hidden_a.tau[woken], np.zeros(3, dtype=np.int64))
        assert np.array_equal(hidden_a.benefit_count[woken], np.zeros(3, dtype=np.int64))
        assert np.array_equal(hidden_a.benefit_mean[woken], np.zeros(3, dtype=np.float64))
        assert np.array_equal(hidden_a.benefit_m2[woken], np.zeros(3, dtype=np.float64))
        assert np.array_equal(hidden_a.skill_count[woken], np.zeros(3, dtype=np.int64))
        assert np.array_equal(hidden_a.skill_mean[woken], np.zeros(3, dtype=np.float64))
        assert np.array_equal(hidden_a.skill_m2[woken], np.zeros(3, dtype=np.float64))
        # Outgoing columns in next layer atomically zeroed (no ghost weights)
        assert np.array_equal(output_a.W[:, woken], np.zeros((1, 3), dtype=np.float64))
        assert np.array_equal(output_a.W0[:, woken], np.zeros((1, 3), dtype=np.float64))
        assert np.array_equal(output_a.K[:, woken], np.zeros((1, 3), dtype=np.float64))
        assert np.array_equal(output_a.U[:, woken], np.zeros((1, 3), dtype=np.float64))

    # Part (b): Layer serialization — 2 hidden layers both saturated; only ONE layer wakes.
    cfg_b = NetworkConfig(auto_wake=True)
    net_b = PredictiveSpringNetwork([2, 6, 6, 1], [3, 3], config=cfg_b, seed=20262073)
    # Pre-saturate both hidden layers' active cells (S_sat_frac = 1.0 >= 0.75 in both).
    net_b.layers[0].K[:3, :] = 0.85
    net_b.layers[1].K[:3, :3] = 0.85

    rng_ser = np.random.default_rng(20262074)
    wake_events = []
    # Run past t_confirm to trigger wake, then through the full t_cooldown window.
    wake_step = -1
    for step_idx in range(cfg_b.t_confirm + cfg_b.t_cooldown):
        x = rng_ser.uniform(-1.0, 1.0, size=2)
        y = np.array([float(rng_ser.choice([-0.8, 0.8]))], dtype=np.float64)
        diag = net_b.step(x, y)
        if diag.wake_event is not None:
            wake_events.append((step_idx, diag.wake_event))
            if wake_step < 0:
                wake_step = step_idx
        if wake_step >= 0 and step_idx < wake_step + cfg_b.t_cooldown:
            # Layer 1 must never wake during layer 0's cooldown window.
            assert net_b.dormant_counts()[1] == 3

    assert len(wake_events) == 1
    assert wake_events[0][1].layer_idx == 0  # Tie-break selects closest layer to input.
    assert len(wake_events[0][1].cell_indices) == cfg_b.b_wake


def test_L2_08_nonlinear_xor_learning() -> None:
    """Two-layer PredictiveSpringNetwork solves nonlinear XOR using local PC only (no backprop)."""
    cfg = NetworkConfig(auto_wake=False)
    net = PredictiveSpringNetwork([2, 6, 1], [6], config=cfg, seed=2026208)
    rng = np.random.default_rng(20262080)

    xor_x = np.array(
        [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]],
        dtype=np.float64,
    )
    xor_y = np.array(
        [[0.75 * (-x[0] * x[1])] for x in xor_x],
        dtype=np.float64,
    )

    for _ in range(2500):
        idx = int(rng.integers(0, 4))
        net.step(xor_x[idx], xor_y[idx])

    preds = np.array([net.predict(x) for x in xor_x], dtype=np.float64)
    eval_mse = float(np.mean((preds - xor_y) ** 2))
    sign_acc = float(np.mean(np.sign(preds) == np.sign(xor_y)))
    hidden_mean_k_eff = float(np.mean(net.layers[0].effective_stiffness()))

    assert eval_mse < 0.02
    assert sign_acc == 1.0
    assert hidden_mean_k_eff > 0.40

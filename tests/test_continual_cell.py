"""Functional continual-learning verification on a single Predictive Spring Cell (v1.1.0-locked).

Spec reference: Section 7 (`tests/test_continual_cell.py`, test_09).
"""

from __future__ import annotations

import numpy as np

from spring_cell import CellConfig, CellState, PredictiveSpringCell


def _generate_task_data(
    rng: np.random.Generator,
    n_samples: int,
    active_slice: slice,
    true_weights: np.ndarray,
    n_inputs: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic inputs on active_slice (zeros elsewhere) and smooth tanh targets."""
    x_data = np.zeros((n_samples, n_inputs), dtype=np.float64)
    x_active = rng.uniform(-0.6, 0.6, size=(n_samples, true_weights.size))
    x_data[:, active_slice] = x_active
    y_data = np.tanh(x_active @ true_weights)
    return x_data, y_data


def _evaluate_mse(cell: PredictiveSpringCell, x_eval: np.ndarray, y_eval: np.ndarray) -> float:
    """Compute Mean Squared Error without mutating cell state."""
    preds = np.array([cell.forward(x_row) for x_row in x_eval], dtype=np.float64)
    return float(np.mean((preds - y_eval) ** 2))


def test_09_single_cell_two_task_continual_retention() -> None:
    """Single ACTIVE cell learns Task A on [0..3], then Task B on [4..7], retaining both."""
    cfg = CellConfig()
    cell = PredictiveSpringCell(n_inputs=8, config=cfg, initial_state=CellState.ACTIVE)

    rng = np.random.default_rng(202609)
    weights_a = np.array([0.65, -0.55, 0.45, -0.35], dtype=np.float64)
    weights_b = np.array([-0.50, 0.60, -0.40, 0.55], dtype=np.float64)

    x_train_a, y_train_a = _generate_task_data(rng, 1000, slice(0, 4), weights_a)
    x_eval_a, y_eval_a = _generate_task_data(rng, 200, slice(0, 4), weights_a)

    x_train_b, y_train_b = _generate_task_data(rng, 1000, slice(4, 8), weights_b)
    x_eval_b, y_eval_b = _generate_task_data(rng, 200, slice(4, 8), weights_b)

    # Confirm all targets stay within the recommended safe range [-0.85, +0.85].
    assert float(np.max(np.abs(y_train_a))) <= 0.85
    assert float(np.max(np.abs(y_train_b))) <= 0.85

    # Phase 1: Train exclusively on Task A until [0..3] selectively stiffen.
    for x_row, y_val in zip(x_train_a, y_train_a, strict=True):
        cell.step(x_row, target=float(y_val))

    mse_a_before = _evaluate_mse(cell, x_eval_a, y_eval_a)
    assert mse_a_before < 0.02
    assert float(np.mean(cell.k[:4])) > 0.5
    assert float(np.mean(cell.k[4:])) < 0.01

    # Phase 2: Train exclusively on Task B without any Task A replay.
    for x_row, y_val in zip(x_train_b, y_train_b, strict=True):
        cell.step(x_row, target=float(y_val))

    # Short elastic relaxation before evaluating both tasks.
    cell.relax(steps=10)

    mse_a_after = _evaluate_mse(cell, x_eval_a, y_eval_a)
    mse_b_after = _evaluate_mse(cell, x_eval_b, y_eval_b)
    retention_delta = mse_a_after - mse_a_before

    assert mse_b_after < 0.02
    assert mse_a_after < 0.02
    assert abs(retention_delta) < 0.01

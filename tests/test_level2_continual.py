"""Decisive Level 2 continual-learning ablation benchmark (`test_L2_09`, Spec v2.5.0-locked).

Compares:
  - Model A (`Spring-PC + Dormant Pool`): [2, 24, 3], init_active=[6], b_wake=4
  - Model B (`Spring-PC Fixed`):          [2, 6, 3],  init_active=[6] (zero dormant reserve)
  - Model C (`Unprotected PC`):           [2, 24, 3], init_active=[24], gamma=0.0, alpha_k=0.0
across three orthogonal 2D nonlinear tasks sharing [-1, 1]^2 (6,000 steps per task).
"""

from __future__ import annotations

import numpy as np

from spring_cell import NetworkConfig, PredictiveSpringNetwork


def _task_targets(x: np.ndarray) -> np.ndarray:
    """Compute exact 3-head nonlinear targets on 2D inputs x in [-1, 1]^2."""
    x1 = x[:, 0]
    x2 = x[:, 1]
    y1 = 0.75 * np.tanh(3.0 * x1 * x2)
    y2 = 0.75 * np.tanh(3.0 * (x1 * x1 - x2 * x2))
    y3 = 0.75 * np.tanh(3.5 * (0.65 - (x1 * x1 + x2 * x2)))
    return np.stack([y1, y2, y3], axis=1)


def _eval_head_mse(
    net: PredictiveSpringNetwork,
    x_eval: np.ndarray,
    y_eval_all: np.ndarray,
    head_idx: int,
) -> float:
    """Evaluate MSE on a single output head without mutating network state."""
    preds = np.array([net.predict(x_row)[head_idx] for x_row in x_eval], dtype=np.float64)
    return float(np.mean((preds - y_eval_all[:, head_idx]) ** 2))


def _train_three_tasks(
    net: PredictiveSpringNetwork,
    x_trains: list[np.ndarray],
    y_trains: list[np.ndarray],
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> dict[str, object]:
    """Train sequentially on Task 1 -> Task 2 -> Task 3 with head masking and record metrics."""
    masks = [
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    ]
    wakes_per_task: list[int] = []
    active_per_task: list[int] = []
    dormant_per_task: list[int] = []
    mse_t1_pre = 0.0
    mse_t2_pre = 0.0

    for task_idx in range(3):
        task_wakes = 0
        for x_row, y_row in zip(x_trains[task_idx], y_trains[task_idx], strict=True):
            diag = net.step(x_row, y_row, output_mask=masks[task_idx])
            if diag.wake_event is not None:
                task_wakes += 1
        wakes_per_task.append(task_wakes)
        active_per_task.append(net.active_counts()[0])
        dormant_per_task.append(net.dormant_counts()[0])
        if task_idx == 0:
            net.relax(steps=20)
            mse_t1_pre = _eval_head_mse(net, x_eval, y_eval, head_idx=0)
        elif task_idx == 1:
            mse_t2_pre = _eval_head_mse(net, x_eval, y_eval, head_idx=1)

    net.relax(steps=20)
    mse_t1_post = _eval_head_mse(net, x_eval, y_eval, head_idx=0)
    mse_t2_post = _eval_head_mse(net, x_eval, y_eval, head_idx=1)
    mse_t3_post = _eval_head_mse(net, x_eval, y_eval, head_idx=2)

    return {
        "mse_t1_pre": mse_t1_pre,
        "mse_t1_post": mse_t1_post,
        "mse_t2_pre": mse_t2_pre,
        "mse_t2_post": mse_t2_post,
        "mse_t3_post": mse_t3_post,
        "avg_mse": (mse_t1_post + mse_t2_post + mse_t3_post) / 3.0,
        "wakes_per_task": wakes_per_task,
        "active_per_task": active_per_task,
        "dormant_per_task": dormant_per_task,
    }


def test_L2_09_continual_three_nonlinear_tasks_vs_fixed() -> None:
    """Three-way ablation: Spring-PC + Dormant Pool outperforms Fixed and Unprotected PC."""
    rng_data = np.random.default_rng(2026209)
    steps_per_task = 6000

    x_trains = [rng_data.uniform(-1.0, 1.0, size=(steps_per_task, 2)) for _ in range(3)]
    y_trains = [_task_targets(x_tr) for x_tr in x_trains]
    x_eval = rng_data.uniform(-1.0, 1.0, size=(300, 2))
    y_eval = _task_targets(x_eval)

    # Model A — Spring-PC + Dormant Pool: [2, 24, 3], init_active=[6], b_wake=4
    net_a = PredictiveSpringNetwork(
        layer_sizes=[2, 24, 3],
        init_active_counts=[6],
        config=NetworkConfig(b_wake=4),
        seed=20262091,
    )
    res_a = _train_three_tasks(net_a, x_trains, y_trains, x_eval, y_eval)

    # Model B — Spring-PC Fixed: [2, 6, 3], init_active=[6] (zero dormant reserve)
    net_b = PredictiveSpringNetwork(
        layer_sizes=[2, 6, 3],
        init_active_counts=[6],
        config=NetworkConfig(b_wake=4),
        seed=20262091,
    )
    res_b = _train_three_tasks(net_b, x_trains, y_trains, x_eval, y_eval)

    # Model C — Unprotected PC: [2, 24, 3], init_active=[24], gamma=0.0, alpha_k=0.0
    net_c = PredictiveSpringNetwork(
        layer_sizes=[2, 24, 3],
        init_active_counts=[24],
        config=NetworkConfig(gamma=0.0, alpha_k=0.0, auto_wake=False),
        seed=20262091,
    )
    res_c = _train_three_tasks(net_c, x_trains, y_trains, x_eval, y_eval)

    # 1. Model A solves all 3 nonlinear tasks cleanly (< 0.03 MSE each)
    assert float(res_a["mse_t1_pre"]) < 0.03
    assert float(res_a["mse_t1_post"]) < 0.03
    assert float(res_a["mse_t2_post"]) < 0.03
    assert float(res_a["mse_t3_post"]) < 0.03

    # 2. Dynamic growth on demand via DormantPoolController
    wakes_a = res_a["wakes_per_task"]
    assert isinstance(wakes_a, list)
    assert sum(wakes_a[1:]) >= 1
    assert net_a.active_counts()[0] > 6

    # 3. Direct continual-forgetting and multi-task retention superiority over Unprotected PC (Model C)
    delta_t1_a = float(res_a["mse_t1_post"]) - float(res_a["mse_t1_pre"])
    delta_t2_a = float(res_a["mse_t2_post"]) - float(res_a["mse_t2_pre"])
    delta_t1_c = float(res_c["mse_t1_post"]) - float(res_c["mse_t1_pre"])
    delta_t2_c = float(res_c["mse_t2_post"]) - float(res_c["mse_t2_pre"])
    total_forgetting_a = max(delta_t1_a, 0.0) + max(delta_t2_a, 0.0)
    total_forgetting_c = max(delta_t1_c, 0.0) + max(delta_t2_c, 0.0)

    assert delta_t1_a < 0.01
    assert delta_t1_c > 0.0
    assert max(delta_t1_a, 0.0) < delta_t1_c * 0.25
    assert total_forgetting_c > 0.05
    assert total_forgetting_a < total_forgetting_c * 0.25
    assert float(res_a["avg_mse"]) < float(res_c["avg_mse"]) * 0.5

    # 4. Clearly outperforms Spring-PC Fixed (Model B) on average MSE across T1-T3
    assert float(res_a["avg_mse"]) < float(res_b["avg_mse"])

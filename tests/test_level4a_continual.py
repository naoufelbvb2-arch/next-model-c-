"""Decisive Level 4A continual-learning temporal ablation benchmark (`test_L4A_08`, Spec v4.1.0-locked).

Compares:
  - Model A (`Temporal Spring-PC + Pool`):     [2, 24, 3], init=[8], b_wake=4, default LRU lambda_bank
  - Model B (`Static Spring-PC v2.5.0`, l=0):  [2, 24, 3], init=[8], b_wake=4, lambda_bank=(0.0,)
  - Model C (`Unprotected Temporal PC`):       [2, 24, 3], init=[24], gamma=0.0, alpha_k=0.0
across three orthogonal shared-2D-channel 3-step nonlinear temporal tasks (H_0=2, H_L=3, 6,000 episodes/task).
"""

from __future__ import annotations

import numpy as np

from spring_cell.temporal_config import TemporalConfig
from spring_cell.temporal_network import TemporalSpringNetwork


def _generate_temporal_task(
    rng: np.random.Generator,
    n_episodes: int,
    task_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (seqs, targets) with seqs shape (N, 3, 2) and targets shape (N, 3)."""
    seqs = np.zeros((n_episodes, 3, 2), dtype=np.float64)
    targets = np.zeros((n_episodes, 3), dtype=np.float64)

    if task_idx == 0:
        # Task 1 (Head 0 — Delayed 2D XOR): x0=[a,b], x1=[0,0], x2=[0,0], y = 0.75*tanh(3.0*a*b)
        ab = rng.uniform(-1.0, 1.0, size=(n_episodes, 2))
        seqs[:, 0, :] = ab
        targets[:, 0] = 0.75 * np.tanh(3.0 * ab[:, 0] * ab[:, 1])
    elif task_idx == 1:
        # Task 2 (Head 1 — Cross-Time 2D XOR): x0=[a,0], x1=[0,0], x2=[0,b], y = 0.75*tanh(3.0*a*b)
        ab = rng.uniform(-1.0, 1.0, size=(n_episodes, 2))
        seqs[:, 0, 0] = ab[:, 0]
        seqs[:, 2, 1] = ab[:, 1]
        targets[:, 1] = 0.75 * np.tanh(3.0 * ab[:, 0] * ab[:, 1])
    elif task_idx == 2:
        # Task 3 (Head 2 — Cross-Time Closed Radial Circle): x0=[0,0], x1=[0,a], x2=[b,0], y = 0.75*tanh(3.5*(0.65 - a^2 - b^2))
        ab = rng.uniform(-1.0, 1.0, size=(n_episodes, 2))
        seqs[:, 1, 1] = ab[:, 0]
        seqs[:, 2, 0] = ab[:, 1]
        targets[:, 2] = 0.75 * np.tanh(3.5 * (0.65 - ab[:, 0] ** 2 - ab[:, 1] ** 2))
    else:
        raise ValueError(f"Unsupported task_idx {task_idx}.")

    return seqs, targets


def _eval_temporal_head_mse(
    net: TemporalSpringNetwork,
    seqs: np.ndarray,
    targets: np.ndarray,
    head_idx: int,
) -> float:
    """Evaluate single head MSE over 3-step episodes without mutating springs or counters."""
    sq_errs = np.empty(seqs.shape[0], dtype=np.float64)
    for ep in range(seqs.shape[0]):
        net.reset_state()
        net.observe(seqs[ep, 0])
        net.observe(seqs[ep, 1])
        y_hat = net.observe(seqs[ep, 2])
        diff = float(y_hat[head_idx]) - float(targets[ep, head_idx])
        sq_errs[ep] = diff * diff
    return float(np.mean(sq_errs))


def _train_three_temporal_tasks(
    net: TemporalSpringNetwork,
    train_sets: list[tuple[np.ndarray, np.ndarray]],
    eval_sets: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, object]:
    """Train sequentially across Tasks 1 -> 2 -> 3 with reset_state() between episodes."""
    masks = [
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    ]
    wakes_per_task: list[int] = []
    k_eff_per_task: list[float] = []
    grad_stiff = 0
    grad_ben = 0
    recycled = 0
    mse_t1_pre = 0.0
    mse_t2_pre = 0.0

    for task_idx in range(3):
        seqs, targets = train_sets[task_idx]
        m_out = masks[task_idx]
        task_wakes = 0
        for ep in range(seqs.shape[0]):
            net.reset_state()
            net.observe(seqs[ep, 0])
            net.observe(seqs[ep, 1])
            diag = net.step(seqs[ep, 2], targets[ep], output_mask=m_out)
            if diag.wake_event is not None:
                task_wakes += 1
            ld0 = diag.layer_diagnostics[0]
            grad_stiff += len(ld0.graduated_by_stiffness)
            grad_ben += len(ld0.graduated_by_benefit)
            recycled += len(ld0.recycled_indices)

        wakes_per_task.append(task_wakes)
        hid = net.layers[0]
        act_m = hid.active_mask()
        k_eff = hid.effective_stiffness()
        k_eff_per_task.append(float(np.mean(k_eff[act_m])) if bool(np.any(act_m)) else 0.0)

        if task_idx == 0:
            net.relax(steps=20)
            mse_t1_pre = _eval_temporal_head_mse(net, *eval_sets[0], head_idx=0)
        elif task_idx == 1:
            mse_t2_pre = _eval_temporal_head_mse(net, *eval_sets[1], head_idx=1)

    net.relax(steps=20)
    mse_t1_post = _eval_temporal_head_mse(net, *eval_sets[0], head_idx=0)
    mse_t2_post = _eval_temporal_head_mse(net, *eval_sets[1], head_idx=1)
    mse_t3_post = _eval_temporal_head_mse(net, *eval_sets[2], head_idx=2)

    delta_t1 = mse_t1_post - mse_t1_pre
    delta_t2 = mse_t2_post - mse_t2_pre
    total_forgetting = max(delta_t1, 0.0) + max(delta_t2, 0.0)
    avg_mse = (mse_t1_post + mse_t2_post + mse_t3_post) / 3.0

    return {
        "mse_t1_pre": mse_t1_pre,
        "mse_t1_post": mse_t1_post,
        "delta_t1": delta_t1,
        "mse_t2_pre": mse_t2_pre,
        "mse_t2_post": mse_t2_post,
        "delta_t2": delta_t2,
        "mse_t3_post": mse_t3_post,
        "total_forgetting": total_forgetting,
        "avg_mse": avg_mse,
        "wakes_per_task": wakes_per_task,
        "active_final": net.active_counts()[0],
        "dormant_final": net.dormant_counts()[0],
        "k_eff_per_task": k_eff_per_task,
        "grad_stiff": grad_stiff,
        "grad_ben": grad_ben,
        "recycled": recycled,
    }


def test_L4A_08_continual_three_temporal_tasks_ablation() -> None:
    """Three-way temporal continual ablation: Temporal Spring-PC + Pool vs Static and Unprotected PC."""
    rng_data = np.random.default_rng(2026408)
    episodes_per_task = 6000
    eval_episodes = 300

    train_sets = [_generate_temporal_task(rng_data, episodes_per_task, ti) for ti in range(3)]
    eval_sets = [_generate_temporal_task(rng_data, eval_episodes, ti) for ti in range(3)]

    # Model A — Temporal Spring-PC + Pool: [2, 24, 3], init=[8], b_wake=4
    net_a = TemporalSpringNetwork(
        layer_sizes=[2, 24, 3],
        init_active_counts=[8],
        config=TemporalConfig(b_wake=4),
        seed=20264081,
    )
    res_a = _train_three_temporal_tasks(net_a, train_sets, eval_sets)

    # Model B — Static Spring-PC v2.5.0 (lambda=0): [2, 24, 3], init=[8], b_wake=4
    net_b = TemporalSpringNetwork(
        layer_sizes=[2, 24, 3],
        init_active_counts=[8],
        config=TemporalConfig(lambda_bank=(0.0,), b_wake=4),
        seed=20264081,
    )
    res_b = _train_three_temporal_tasks(net_b, train_sets, eval_sets)

    # Model C — Unprotected Temporal PC: [2, 24, 3], init=[24], gamma=0.0, alpha_k=0.0
    net_c = TemporalSpringNetwork(
        layer_sizes=[2, 24, 3],
        init_active_counts=[24],
        config=TemporalConfig(gamma=0.0, alpha_k=0.0, auto_wake=False),
        seed=20264081,
    )
    res_c = _train_three_temporal_tasks(net_c, train_sets, eval_sets)

    # 1. Model A solves all 3 temporal tasks cleanly (< 0.03 MSE each) with near-zero forgetting.
    assert float(res_a["mse_t1_pre"]) < 0.03
    assert float(res_a["mse_t1_post"]) < 0.03
    assert float(res_a["mse_t2_post"]) < 0.03
    assert float(res_a["mse_t3_post"]) < 0.03
    assert float(res_a["delta_t1"]) < 0.01
    assert float(res_a["total_forgetting"]) < 0.015

    # 2. Dynamic growth via DormantPoolController on subsequent temporal tasks.
    wakes_a = res_a["wakes_per_task"]
    assert isinstance(wakes_a, list)
    assert sum(wakes_a[1:]) >= 1
    assert int(res_a["active_final"]) > 8

    # 3. Decisive superiority over Static Spring-PC (Model B — blind to past steps).
    assert float(res_a["avg_mse"]) < float(res_b["avg_mse"]) * 0.25

    # 4. Direct continual-forgetting & T1 retention superiority over full-capacity Unprotected Temporal PC (Model C).
    assert float(res_c["delta_t1"]) > 0.015
    assert max(float(res_a["delta_t1"]), 0.0) < float(res_c["delta_t1"]) * 0.25
    assert float(res_c["total_forgetting"]) > 0.015
    assert float(res_a["total_forgetting"]) < float(res_c["total_forgetting"]) * 0.25
    assert float(res_a["mse_t1_post"]) < float(res_c["mse_t1_post"])

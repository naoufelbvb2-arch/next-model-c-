"""Decisive Level 4B Single-Head Shared-Output Temporal Continual Ablation (`test_L4B_06`, Spec v4.3.1-locked).

Three sequential nonlinear temporal tasks sharing a SINGLE output head (`H_L = 1`, ZERO `output_mask`)
with prompt-prefix context appearing at t=0 ONLY (`H_0 = 5`, matched `[5, 36, 1]`, 6,000 episodes/task):
  - Model A: Level 4B — Thresholded Top-K Temporal Spring Network (`init=8`, `b_wake=8`, `top_k=12`)
  - Model B: Level 4A — Standard Temporal Spring Network without Top-K (`init=8`, `b_wake=8`)
  - Model C: Unprotected Temporal PC (`init=36`, `gamma=0.0`, `alpha_k=0.0`)
"""

from __future__ import annotations

import numpy as np

from spring_cell.temporal_config import TemporalConfig
from spring_cell.temporal_network import TemporalSpringNetwork
from spring_cell.temporal_topk_config import TemporalTopKConfig
from spring_cell.temporal_topk_network import TemporalTopKSpringNetwork


def _generate_prompt_prefix_task(
    rng: np.random.Generator,
    n_episodes: int,
    task_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (seqs, targets) with shape (N, 3, 5) and (N, 1); prompt prefix c shown at t=0 ONLY."""
    seqs = np.zeros((n_episodes, 3, 5), dtype=np.float64)
    targets = np.zeros((n_episodes, 1), dtype=np.float64)
    ab = rng.uniform(-1.0, 1.0, size=(n_episodes, 2))
    a = ab[:, 0]
    b = ab[:, 1]

    if task_idx == 0:
        # Task 1 (c=[1,0,0] at t=0 — Delayed 2D XOR)
        seqs[:, 0, 0] = a
        seqs[:, 0, 1] = b
        seqs[:, 0, 2] = 1.0
        targets[:, 0] = 0.75 * np.tanh(3.0 * a * b)
    elif task_idx == 1:
        # Task 2 (c=[0,1,0] at t=0 — Cross-Time 2D XOR)
        seqs[:, 0, 0] = a
        seqs[:, 0, 3] = 1.0
        seqs[:, 2, 1] = b
        targets[:, 0] = 0.75 * np.tanh(3.0 * a * b)
    elif task_idx == 2:
        # Task 3 (c=[0,0,1] at t=0 — Cross-Time Closed Radial Circle)
        seqs[:, 0, 4] = 1.0
        seqs[:, 1, 1] = a
        seqs[:, 2, 0] = b
        targets[:, 0] = 0.75 * np.tanh(3.5 * (0.65 - a * a - b * b))
    else:
        raise ValueError(f"Unsupported task_idx {task_idx}.")

    return seqs, targets


def _eval_shared_head_mse(
    net: TemporalTopKSpringNetwork | TemporalSpringNetwork,
    seqs: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, np.ndarray | None]:
    """Evaluate single shared head MSE over 3-step episodes; optionally collect t=2 routing masks."""
    n_ep = seqs.shape[0]
    sq_errs = np.empty(n_ep, dtype=np.float64)
    route_counts = (
        np.zeros(net.layers[0].n_cells, dtype=np.float64)
        if isinstance(net, TemporalTopKSpringNetwork)
        else None
    )
    for ep in range(n_ep):
        net.reset_state()
        net.observe(seqs[ep, 0])
        net.observe(seqs[ep, 1])
        y_hat = net.observe(seqs[ep, 2])
        diff = float(y_hat[0]) - float(targets[ep, 0])
        sq_errs[ep] = diff * diff
        if route_counts is not None and isinstance(net, TemporalTopKSpringNetwork):
            route_counts += net.last_route_masks[0].astype(np.float64)
    route_freq = route_counts / float(n_ep) if route_counts is not None else None
    return float(np.mean(sq_errs)), route_freq


def _train_three_shared_head_tasks(
    net: TemporalTopKSpringNetwork | TemporalSpringNetwork,
    train_sets: list[tuple[np.ndarray, np.ndarray]],
    eval_sets: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, object]:
    """Train sequentially across Tasks 1 -> 2 -> 3 on a single shared output head (output_mask=None)."""
    wakes_per_task: list[int] = []
    k_eff_per_task: list[float] = []
    grad_stiff = 0
    grad_ben = 0
    recycled = 0
    mse_t1_pre = 0.0
    mse_t2_pre = 0.0

    for task_idx in range(3):
        seqs, targets = train_sets[task_idx]
        task_wakes = 0
        for ep in range(seqs.shape[0]):
            net.reset_state()
            net.observe(seqs[ep, 0])
            net.observe(seqs[ep, 1])
            diag = net.step(seqs[ep, 2], targets[ep], output_mask=None)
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
            mse_t1_pre, _ = _eval_shared_head_mse(net, *eval_sets[0])
        elif task_idx == 1:
            mse_t2_pre, _ = _eval_shared_head_mse(net, *eval_sets[1])

    net.relax(steps=20)
    mse_t1_post, freq_t1 = _eval_shared_head_mse(net, *eval_sets[0])
    mse_t2_post, freq_t2 = _eval_shared_head_mse(net, *eval_sets[1])
    mse_t3_post, freq_t3 = _eval_shared_head_mse(net, *eval_sets[2])

    delta_t1 = mse_t1_post - mse_t1_pre
    delta_t2 = mse_t2_post - mse_t2_pre
    total_forgetting = max(delta_t1, 0.0) + max(delta_t2, 0.0)
    avg_mse = (mse_t1_post + mse_t2_post + mse_t3_post) / 3.0

    # Cross-context routing overlap (Jaccard-style average pairwise dot product of normalized routing frequencies).
    cross_overlap = None
    if freq_t1 is not None and freq_t2 is not None and freq_t3 is not None:
        def _pair_overlap(f_a: np.ndarray, f_b: np.ndarray) -> float:
            denom = float(np.sum(np.maximum(f_a, f_b)))
            return float(np.sum(np.minimum(f_a, f_b)) / denom) if denom > 0.0 else 0.0

        cross_overlap = (
            _pair_overlap(freq_t1, freq_t2)
            + _pair_overlap(freq_t1, freq_t3)
            + _pair_overlap(freq_t2, freq_t3)
        ) / 3.0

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
        "cross_overlap": cross_overlap,
    }


def test_L4B_06_single_head_temporal_continual_ablation() -> None:
    """Single-Head Shared-Output (H_L=1, zero output_mask) three-way temporal continual ablation."""
    rng_data = np.random.default_rng(20264206)
    episodes_per_task = 6000
    eval_episodes = 300

    train_sets = [_generate_prompt_prefix_task(rng_data, episodes_per_task, ti) for ti in range(3)]
    eval_sets = [_generate_prompt_prefix_task(rng_data, eval_episodes, ti) for ti in range(3)]

    # Model A — Level 4B Thresholded Top-K: [5, 36, 1], init=8, b_wake=8, top_k=12 (v4.3.1-locked defaults)
    net_a = TemporalTopKSpringNetwork(
        layer_sizes=[5, 36, 1],
        init_active_counts=[8],
        config=TemporalTopKConfig(b_wake=8, top_k=12),
        seed=202642061,
    )
    res_a = _train_three_shared_head_tasks(net_a, train_sets, eval_sets)

    # Model B — Level 4A No Top-K: [5, 36, 1], init=8, b_wake=8 (matched b_wake)
    net_b = TemporalSpringNetwork(
        layer_sizes=[5, 36, 1],
        init_active_counts=[8],
        config=TemporalConfig(b_wake=8),
        seed=202642061,
    )
    res_b = _train_three_shared_head_tasks(net_b, train_sets, eval_sets)

    # Model C — Unprotected Temporal PC: [5, 36, 1], init=36, gamma=0.0, alpha_k=0.0
    net_c = TemporalSpringNetwork(
        layer_sizes=[5, 36, 1],
        init_active_counts=[36],
        config=TemporalConfig(gamma=0.0, alpha_k=0.0, auto_wake=False),
        seed=202642061,
    )
    res_c = _train_three_shared_head_tasks(net_c, train_sets, eval_sets)

    # 1. Model A solves all 3 temporal tasks on the single shared head (< 0.03 MSE each) with low forgetting.
    assert float(res_a["mse_t1_pre"]) < 0.03
    assert float(res_a["mse_t1_post"]) < 0.03
    assert float(res_a["mse_t2_post"]) < 0.03
    assert float(res_a["mse_t3_post"]) < 0.03
    assert float(res_a["total_forgetting"]) < 0.015

    # 2. Dynamic dormant-pool growth and near-zero cross-context routing overlap.
    wakes_a = res_a["wakes_per_task"]
    assert isinstance(wakes_a, list)
    assert sum(wakes_a[1:]) >= 1
    assert int(res_a["active_final"]) > 8
    assert res_a["cross_overlap"] is not None
    assert float(res_a["cross_overlap"]) < 0.05

    # 3. Decisive superiority over Level 4A without Top-K (Model B) on shared output head.
    assert float(res_a["avg_mse"]) < float(res_b["avg_mse"]) * 0.25
    assert float(res_a["total_forgetting"]) < float(res_b["total_forgetting"]) * 0.25

    # 4. Decisive superiority over Unprotected Temporal PC (Model C) on shared output head.
    assert float(res_a["avg_mse"]) < float(res_c["avg_mse"]) * 0.25
    assert float(res_a["total_forgetting"]) < float(res_c["total_forgetting"]) * 0.25

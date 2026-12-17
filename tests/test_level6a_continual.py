"""Mandatory Level 6A untagged 3-domain continual ablation (`test_L6A_07`, v6.0.0-locked).

Zero domain tags (`<TEXT>/<MATH>/<CODE>` absent) and zero replay across:
  Phase 1: English Prose
  Phase 2: Arithmetic Equations
  Phase 3: Python Code (after atomic `.npz` checkpoint + Hot-Plug `add_dormant_experts(2)` with 0.0 diff)

Compares:
  - Model A: Full Level 6A (`SpringV6` springs + gradual backbone shield + locked-key MoE + Hot-Plug)
  - Model B: Unprotected Level 6A (`gamma=0, alpha_k=0, protect_backbone=False, auto_wake=False`, matched 6 active experts)
"""

from __future__ import annotations

from pathlib import Path

import torch

from spring_cell.v6 import SpringV6Config, SpringV6Network

PROSE_CORPUS: tuple[str, ...] = (
    "The silver harbor lantern glows beside the quiet wooden pier each autumn evening.\n",
    "The quiet village baker warms sweet golden loaves beside the stone hearth at dawn.\n",
    "The coastal autumn breeze carries salt across the silent wooden boats every night.\n",
    "The gentle valley river winds past mossy stone bridges toward the quiet silver bay.\n",
)

MATH_CORPUS: tuple[str, ...] = (
    "12 + 15 = 27\n24 + 35 = 59\n48 - 16 = 32\n63 - 21 = 42\n75 + 14 = 89\n",
    "18 + 21 = 39\n32 + 44 = 76\n57 - 25 = 32\n84 - 31 = 53\n66 + 13 = 79\n",
    "14 + 25 = 39\n41 + 36 = 77\n69 - 24 = 45\n92 - 41 = 51\n53 + 26 = 79\n",
    "16 + 33 = 49\n28 + 51 = 79\n74 - 32 = 42\n88 - 27 = 61\n45 + 34 = 79\n",
)

CODE_CORPUS: tuple[str, ...] = (
    "def sum_items(vals: list[int]) -> int:\n    res = 0\n    for x in vals:\n        res += x\n    return res\n",
    "def max_items(vals: list[int]) -> int:\n    top = 0\n    for x in vals:\n        if x > top:\n            top = x\n    return top\n",
    "def get_keys(data: dict[str, int]) -> list[str]:\n    out = []\n    for k in data:\n        out.append(k)\n    return out\n",
    "def inc_count(nums: list[int]) -> list[int]:\n    out = []\n    for n in nums:\n        out.append(n + 1)\n    return out\n",
)


def _collate_domain(net: SpringV6Network, texts: tuple[str, ...]) -> torch.Tensor:
    seqs = [net.tokenizer.encode(t, add_bos=True, add_eos=True) for t in texts]
    ids, _ = net.tokenizer.collate(seqs, device=net.device)
    return ids


def _backbone_snapshot(net: SpringV6Network) -> list[torch.Tensor]:
    snaps = [net.encoder.W_up.W.clone(), net.decoder.W_out.W.clone()]
    for blk in net.blocks:
        snaps.extend([blk.gd.W_u.W.clone(), blk.moe.shared_expert.W1.W.clone()])
    return snaps


def _backbone_drift(net: SpringV6Network, snap: list[torch.Tensor]) -> float:
    curr = _backbone_snapshot(net)
    return sum(float(torch.linalg.norm(a - b).item()) for a, b in zip(curr, snap, strict=True)) / float(len(curr))


def _train_domain(net: SpringV6Network, batch_ids: torch.Tensor, epochs: int) -> None:
    for _ in range(epochs):
        net.reset_state(batch_size=int(batch_ids.shape[0]))
        net.train_chunk(batch_ids)


def run_untagged_three_domain_ablation(
    net: SpringV6Network,
    phase_epochs: tuple[int, int, int] = (45, 45, 45),
    checkpoint_dir: Path | None = None,
    hotplug_before_phase3: int = 0,
) -> dict[str, object]:
    """Run incremental zero-replay, zero-tag, zero-manual-wake Prose -> Math -> Code training."""
    b_prose = _collate_domain(net, PROSE_CORPUS)
    b_math = _collate_domain(net, MATH_CORPUS)
    b_code = _collate_domain(net, CODE_CORPUS)

    init_prose = net.evaluate_bpb(b_prose)
    init_math = net.evaluate_bpb(b_math)
    init_code = net.evaluate_bpb(b_code)

    # Phase 1: Untagged English Prose
    _train_domain(net, b_prose, phase_epochs[0])
    net.relax(steps=5)
    ev_prose_pre = net.evaluate_bpb(b_prose)
    bb_snap_p1 = _backbone_snapshot(net)

    if checkpoint_dir is not None:
        p1_path = checkpoint_dir / "v6_phase1.npz"
        net.save_checkpoint(p1_path)
        net = SpringV6Network.load_checkpoint(p1_path)

    # Phase 2: Untagged Arithmetic (100% autonomous novelty auto_wake — zero manual wakes)
    _train_domain(net, b_math, phase_epochs[1])
    net.relax(steps=5)
    ev_math_pre = net.evaluate_bpb(b_math)

    expand_max_diff = 0.0
    if checkpoint_dir is not None:
        p2_path = checkpoint_dir / "v6_phase2.npz"
        net.save_checkpoint(p2_path)
        net = SpringV6Network.load_checkpoint(p2_path)

    if hotplug_before_phase3 > 0:
        net.reset_state(batch_size=1)
        p_before = net.forward(b_prose[:1], mutate_state=False)["probs"].clone()
        net.add_dormant_experts(hotplug_before_phase3)
        net.reset_state(batch_size=1)
        p_after = net.forward(b_prose[:1], mutate_state=False)["probs"].clone()
        expand_max_diff = float((p_after - p_before).abs().max().item())

    # Phase 3: Untagged Python Code (100% autonomous novelty auto_wake on Hot-Plugged experts)
    _train_domain(net, b_code, phase_epochs[2])
    net.relax(steps=5)

    ev_prose_post = net.evaluate_bpb(b_prose)
    ev_math_post = net.evaluate_bpb(b_math)
    ev_code_post = net.evaluate_bpb(b_code)

    delta_prose = ev_prose_post["bpb"] - ev_prose_pre["bpb"]
    delta_math = ev_math_post["bpb"] - ev_math_pre["bpb"]
    total_forgetting = max(0.0, delta_prose) + max(0.0, delta_math)
    avg_bpb_post = (ev_prose_post["bpb"] + ev_math_post["bpb"] + ev_code_post["bpb"]) / 3.0
    bb_drift = _backbone_drift(net, bb_snap_p1)

    return {
        "bpb_init": (init_prose["bpb"], init_math["bpb"], init_code["bpb"]),
        "bpb_prose_pre": ev_prose_pre["bpb"],
        "bpb_prose_post": ev_prose_post["bpb"],
        "delta_prose": delta_prose,
        "bpb_math_pre": ev_math_pre["bpb"],
        "bpb_math_post": ev_math_post["bpb"],
        "delta_math": delta_math,
        "bpb_code_post": ev_code_post["bpb"],
        "total_forgetting": total_forgetting,
        "avg_bpb_post": avg_bpb_post,
        "compression_ratios": (
            ev_prose_post["compression_ratio"],
            ev_math_post["compression_ratio"],
            ev_code_post["compression_ratio"],
        ),
        "expand_max_diff": expand_max_diff,
        "backbone_drift_post_p1": bb_drift,
        "capacity_final": net.capacity_report(),
    }


def test_L6A_07_untagged_three_domain_continual_ablation(tmp_path: Path) -> None:
    """Zero-tag, zero-replay Prose -> Math -> Python Code continual BPB & forgetting ablation (Model A vs Model B)."""
    # Verify zero domain tags exist anywhere in the corpora
    for text in PROSE_CORPUS + MATH_CORPUS + CODE_CORPUS:
        assert "<TEXT>" not in text and "<MATH>" not in text and "<CODE>" not in text

    # Model A: Full Level 6A (springs + gradual backbone shield + autonomous novelty auto_wake + locked-key MoE + Hot-Plug 4 -> 6)
    cfg_a = SpringV6Config.preset_mini(
        depth=2,
        n_routed_experts=4,
        init_active_experts=2,
        top_k_experts=2,
        eta=0.25,
        eta_mat=0.30,
        gamma=25.0,
        alpha_k=0.065,
        shared_alpha_k_mult=1.50,
        rho_e=0.05,
        rho_e_fast=0.35,
        sigma_e=0.38,
        k_locked_threshold=0.14,
        delta_err=0.02,
        z_novel=0.35,
        t_ramp_steps=4,
        t_grace_steps=10,
        t_cooldown_steps=4,
        protect_backbone=True,
        auto_wake=True,
        compute_dtype="float32",
    )
    net_a = SpringV6Network(cfg_a, seed=20266071)
    res_a = run_untagged_three_domain_ablation(
        net_a,
        phase_epochs=(35, 35, 35),
        checkpoint_dir=tmp_path,
        hotplug_before_phase3=2,
    )

    # Model B: Unprotected Level 6A (gamma=0, alpha_k=0, protect_backbone=False, matched 6 active experts)
    cfg_b = SpringV6Config.preset_mini(
        depth=2,
        n_routed_experts=6,
        init_active_experts=6,
        top_k_experts=2,
        eta=0.25,
        eta_mat=0.30,
        gamma=0.0,
        alpha_k=0.0,
        protect_backbone=False,
        auto_wake=False,
        compute_dtype="float32",
    )
    net_b = SpringV6Network(cfg_b, seed=20266071)
    res_b = run_untagged_three_domain_ablation(
        net_b,
        phase_epochs=(35, 35, 35),
        checkpoint_dir=None,
        hotplug_before_phase3=0,
    )

    # 1. Exact bitwise 0.0 Hot-Plug expansion & stable compression ratio across all 3 domains
    assert float(res_a["expand_max_diff"]) == 0.0
    for cr in res_a["compression_ratios"]:
        assert 2.5 <= float(cr) <= 6.5

    # 2. Genuine autonomous novelty auto_wake & LOCKED key transitions across all trunk layers
    for layer_rep in res_a["capacity_final"]["layers"]:
        assert int(layer_rep["locked"]) >= 2
        assert int(layer_rep["locked"]) + int(layer_rep["active"]) > cfg_a.init_active_experts
        assert int(layer_rep["dormant"]) == 0

    # 3. Both models genuinely learn all 3 domains (BPB drops well below initial ~8.0-9.0 BPB)
    init_a = res_a["bpb_init"]
    assert float(res_a["bpb_prose_pre"]) < float(init_a[0]) - 2.0
    assert float(res_a["bpb_math_pre"]) < float(init_a[1]) - 2.0
    assert float(res_a["bpb_code_post"]) < float(init_a[2]) - 1.5

    # 4. Decisive anti-forgetting superiority of Model A over unprotected Model B + lower backbone drift
    assert float(res_b["total_forgetting"]) > 1.0
    assert float(res_a["total_forgetting"]) < float(res_b["total_forgetting"]) * 0.50
    assert float(res_a["avg_bpb_post"]) < float(res_b["avg_bpb_post"])
    assert float(res_a["backbone_drift_post_p1"]) < float(res_b["backbone_drift_post_p1"])
    assert float(res_a["capacity_final"]["mean_k_backbone"]) > 0.15

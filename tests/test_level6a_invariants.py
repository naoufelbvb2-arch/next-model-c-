"""Mandatory Level 6A mathematical & systems invariant tests (`test_L6A_01` through `test_L6A_06`, v6.0.0-locked)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from spring_cell.v6 import (
    EXPERT_ACTIVE,
    EXPERT_DORMANT,
    EXPERT_LOCKED,
    EXPERT_MATURING,
    PAD_ID,
    V6_SCHEMA_VERSION,
    ByteStreamTokenizer,
    ContinualSpringMoE,
    PredictiveGatedDeltaLayer,
    RMSNorm,
    SpringV6Config,
    SpringV6Network,
)

HOT_PATH_METHODS: frozenset[str] = frozenset(
    {
        "train_chunk",
        "forward",
        "forward_trunk",
        "backward_local",
        "backward_local_trunk",
        "backward_and_update",
        "spring_update",
        "_compute_sliding_context",
        "_backbone_plasticity_scale",
        "update_entropy_ema",
        "compute_sequence",
        "_causal_depthwise_conv1d_forward",
        "_causal_depthwise_conv1d_backward",
        "_blend_block_grads",
        "clip_token_norm",
        "clip_matrix_grad",
        "l2_normalize_with_radius",
        "l2_normalize_backward",
        "silu_forward_and_deriv",
        "effective_stiffness",
        "effective_stiffness_rows",
        "shared_effective_stiffness",
        "routed_effective_stiffness",
        "backbone_effective_stiffness",
        "weight",
        "value",
    }
)


def _central_fd_tensor(
    param: torch.Tensor,
    loss_fn: callable,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Central finite-difference gradient `(L(p+eps) - L(p-eps)) / (2*eps)` in float64."""
    grad_fd = torch.zeros_like(param)
    flat_p = param.reshape(-1)
    flat_g = grad_fd.reshape(-1)
    for i in range(flat_p.numel()):
        orig = float(flat_p[i].item())
        flat_p[i] = orig + eps
        lp = float(loss_fn().item())
        flat_p[i] = orig - eps
        lm = float(loss_fn().item())
        flat_p[i] = orig
        flat_g[i] = (lp - lm) / (2.0 * eps)
    return grad_fd


def _assert_zero_autograd_runtime(net: SpringV6Network) -> None:
    tensors: list[torch.Tensor] = [
        net.e_norm_ema,
        net.ctx_ema,
        net.prev_c_hat,
        net.encoder.ema_entropy_mean,
        net.encoder.ema_entropy_var,
        net.decoder.W_out.W,
        net.decoder.W_out.W0,
        net.decoder.W_out.K,
        net.decoder.W_out.U,
    ]
    for blk in net.blocks:
        tensors.extend(
            [
                blk.norm_gd.gain.b,
                blk.gd.W_q.W,
                blk.gd.W_k.W,
                blk.gd.W_u.W,
                blk.gd.W_o.W,
                blk.gd.S,
                blk.moe.prototypes,
                blk.moe.b_bal,
                blk.moe.shared_expert.W1.W,
                blk.moe.shared_expert.W2.W,
            ]
        )
        for exp in blk.moe.experts:
            tensors.extend([exp.W1.W, exp.W1.W0, exp.W1.K, exp.W2.W])
    for t in tensors:
        assert t.requires_grad is False
        assert t.grad_fn is None


def test_L6A_01_math_parity_and_dual_ast_guard() -> None:
    """Dual AST Guard (0 Autograd + 0 hot-path GPU syncs) AND float64 central finite-diff < 1e-6."""
    # Part A: Dual AST Guard across ALL 7 files in src/spring_cell/v6/
    v6_dir = Path(__file__).resolve().parent.parent / "src" / "spring_cell" / "v6"
    v6_files = sorted(v6_dir.glob("*.py"))
    assert len(v6_files) == 8

    forbidden_autograd = {"backward", "autograd", "Parameter", "Module", "requires_grad_"}
    forbidden_sync = {"item", "cpu", "numpy", "tolist", "nonzero"}

    for path in v6_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "torch.nn" in alias.name or "torch.autograd" in alias.name:
                        raise AssertionError(f"Forbidden autograd/nn import {alias.name} in {path.name}")
            if isinstance(node, ast.ImportFrom) and node.module and (
                "torch.nn" in node.module or "torch.autograd" in node.module
            ):
                raise AssertionError(f"Forbidden autograd/nn import {node.module} in {path.name}")
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_autograd, f"Forbidden .{node.attr} in {path.name}"
                if node.attr == "nn" and isinstance(node.value, ast.Name) and node.value.id == "torch":
                    raise AssertionError(f"Forbidden torch.nn in {path.name}")
                if node.attr == "manual_seed" and isinstance(node.value, ast.Name) and node.value.id == "torch":
                    raise AssertionError(f"Forbidden global torch.manual_seed in {path.name}")
            if isinstance(node, ast.keyword) and node.arg == "requires_grad":
                assert isinstance(node.value, ast.Constant) and node.value.value is False

            # Zero-Sync Hot-Path Guard inside all hot-path functions
            if isinstance(node, ast.FunctionDef) and node.name in HOT_PATH_METHODS:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr in forbidden_sync:
                        raise AssertionError(
                            f"Forbidden GPU sync `.{sub.attr}()` inside hot-path `{node.name}` ({path.name}:{sub.lineno})"
                        )

    # Part B: Exact float64 central finite-difference parity (< 1e-6)
    dev = torch.device("cpu")
    dt = torch.float64
    gen = torch.Generator(device=dev).manual_seed(20266001)

    # 1. RMSNorm exact Jacobian
    rn = RMSNorm(dim=6, eps=1e-6, device=dev, master_dtype=dt)
    rn.gain.b = torch.randn(6, generator=gen, dtype=dt)
    x_rn = torch.randn((2, 4, 6), generator=gen, dtype=dt)
    w_rn = torch.randn((2, 4, 6), generator=gen, dtype=dt)
    y_rn, r_rn = rn.forward(x_rn)
    gx_rn, gg_rn = rn.backward_local(x_rn, r_rn, w_rn)
    fd_x_rn = _central_fd_tensor(x_rn, lambda: (rn.forward(x_rn)[0] * w_rn).sum())
    fd_g_rn = _central_fd_tensor(rn.gain.b, lambda: (rn.forward(x_rn)[0] * w_rn).sum())
    assert float((gx_rn - fd_x_rn).abs().max().item()) < 1e-6
    assert float((gg_rn - fd_g_rn).abs().max().item()) < 1e-6

    # 2. PredictiveGatedDeltaLayer sub-chunked exact adjoint (B_c=4 over seq_len=11 -> 3 sub-chunks)
    cfg_gd = SpringV6Config.preset_mini(
        d_model=8, n_heads=2, d_head=4, conv_kernel=3, sub_chunk_size=4, d_ff=8,
        n_routed_experts=3, init_active_experts=2, top_k_experts=2, sketch_dim=8,
        compute_dtype="float64",
    )
    gd = PredictiveGatedDeltaLayer(cfg_gd, gen, dev, dt)
    x_gd = torch.randn((2, 11, 8), generator=gen, dtype=dt)
    valid_gd = torch.ones((2, 11), dtype=torch.bool)
    valid_gd[1, 8:] = False  # test masked trailing slots too!
    w_gd = torch.randn((2, 11, 8), generator=gen, dtype=dt)
    gd.reset_state(2, dt)
    y_gd, cache_gd = gd.forward(x_gd, valid_gd, dt, mutate_state=False)
    gx_gd, grads_gd = gd.backward_local(w_gd, cache_gd, apply_token_clip=False)

    def _loss_gd() -> torch.Tensor:
        out, _ = gd.forward(x_gd, valid_gd, dt, mutate_state=False)
        return (out * w_gd).sum()

    assert float((gx_gd - _central_fd_tensor(x_gd, _loss_gd)).abs().max().item()) < 1e-6
    for name, param in (
        ("W_o", gd.W_o.W),
        ("W_q", gd.W_q.W),
        ("W_k", gd.W_k.W),
        ("W_u", gd.W_u.W),
        ("W_gamma", gd.W_gamma.W),
        ("b_gamma", gd.b_gamma.b),
        ("W_beta", gd.W_beta.W),
        ("b_beta", gd.b_beta.b),
        ("conv_w", gd.conv_w.W),
        ("conv_b", gd.conv_b.b),
    ):
        err = float((grads_gd[name] - _central_fd_tensor(param, _loss_gd)).abs().max().item())
        assert err < 1e-6, f"Gated-Delta FD mismatch on {name}: {err:.3e}"

    # 3. ContinualSpringMoE exact Jacobian (shared + active + maturing experts)
    moe = ContinualSpringMoE(cfg_gd, gen, dev, dt)
    moe.wake_experts(1, gen)
    moe.tau[2] = 4  # open maturing ramp gate a_e > 0
    x_m = torch.randn((2, 5, 8), generator=gen, dtype=dt)
    c_m = torch.randn((2, 5, cfg_gd.d_route), generator=gen, dtype=dt)
    v_m = torch.ones((2, 5), dtype=torch.bool)
    w_m = torch.randn((2, 5, 8), generator=gen, dtype=dt)
    y_m, cache_m = moe.forward(x_m, c_m, v_m, dt)
    gx_m, grads_m = moe.backward_local(w_m, cache_m, apply_token_clip=False)

    def _loss_moe() -> torch.Tensor:
        out, _ = moe.forward(x_m, c_m, v_m, dt)
        return (out * w_m).sum()

    assert float((gx_m - _central_fd_tensor(x_m, _loss_moe)).abs().max().item()) < 1e-6
    assert float((grads_m["shared"]["W1"] - _central_fd_tensor(moe.shared_expert.W1.W, _loss_moe)).abs().max().item()) < 1e-6
    assert float((grads_m["experts"][0]["W2"] - _central_fd_tensor(moe.experts[0].W2.W, _loss_moe)).abs().max().item()) < 1e-6
    assert float((grads_m["experts"][2]["W1"] - _central_fd_tensor(moe.experts[2].W1.W, _loss_moe)).abs().max().item()) < 1e-6

    # 4. Multi-layer Gauss-Seidel PC (K_pc = 1) exact Trunk parity
    cfg_tr = SpringV6Config.preset_mini(
        depth=2, d_model=8, n_heads=2, d_head=4, conv_kernel=3, sub_chunk_size=4, d_ff=8,
        n_routed_experts=3, init_active_experts=2, top_k_experts=2, sketch_dim=8,
        k_pc=1, compute_dtype="float64",
    )
    net = SpringV6Network(cfg_tr, seed=20266002)
    _assert_zero_autograd_runtime(net)
    net.reset_state(batch_size=2)
    z_in = torch.randn((2, 9, 8), generator=gen, dtype=dt)
    c_in = torch.randn((2, 9, cfg_tr.d_route), generator=gen, dtype=dt)
    v_in = torch.ones((2, 9), dtype=torch.bool)
    w_out = torch.randn((2, 9, 8), generator=gen, dtype=dt)

    c_hat, t_cache = net.forward_trunk(z_in, c_in, v_in, mutate_state=False)
    gz_tr, blk_grads, g_ton = net.backward_local_trunk(w_out, t_cache, apply_token_clip=False)

    def _loss_trunk() -> torch.Tensor:
        out, _ = net.forward_trunk(z_in, c_in, v_in, mutate_state=False)
        return (out * w_out).sum()

    assert float((gz_tr - _central_fd_tensor(z_in, _loss_trunk)).abs().max().item()) < 1e-6
    assert float((g_ton - _central_fd_tensor(net.trunk_out_norm.gain.b, _loss_trunk)).abs().max().item()) < 1e-6
    assert float((blk_grads[0]["gd"]["W_u"] - _central_fd_tensor(net.blocks[0].gd.W_u.W, _loss_trunk)).abs().max().item()) < 1e-6
    assert float((blk_grads[1]["moe"]["experts"][0]["W1"] - _central_fd_tensor(net.blocks[1].moe.experts[0].W1.W, _loss_trunk)).abs().max().item()) < 1e-6


def test_L6A_02_hourglass_strict_causality_and_compression() -> None:
    """Mutating future bytes x_{>t} yields bitwise 0.000e+00 diff at <=t; compression stays in 2.5x-6.5x."""
    cfg = SpringV6Config.preset_mini(compute_dtype="float64")
    net = SpringV6Network(cfg, seed=20266003)
    tok = net.tokenizer

    text = "The quiet coastal harbor welcomes wooden fishing boats every autumn morning.\n12 + 15 = 27.\n"
    base_ids = torch.tensor([tok.encode(text)], dtype=torch.long)

    net.reset_state(batch_size=1)
    fwd_base = net.forward(base_ids, mutate_state=False)
    b_base = fwd_base["enc_out"]["b_mask"]
    p_base = fwd_base["probs"]

    for t_split in (10, 29, 53):
        mut_ids = base_ids.clone()
        # Aggressively mutate ALL future bytes strictly after t_split
        mut_ids[0, t_split + 1 :] = (mut_ids[0, t_split + 1 :] + 37) % 250 + 4
        net.reset_state(batch_size=1)
        fwd_mut = net.forward(mut_ids, mutate_state=False)
        b_mut = fwd_mut["enc_out"]["b_mask"]
        p_mut = fwd_mut["probs"]

        assert torch.equal(b_base[:, : t_split + 1], b_mut[:, : t_split + 1]), f"Boundary future leak at t={t_split}"
        prob_diff = float((p_base[:, : t_split + 1] - p_mut[:, : t_split + 1]).abs().max().item())
        assert prob_diff == 0.0, f"Bitwise causality violation at t={t_split}: max_diff={prob_diff:.3e}"

    # Verify step-0 and post-training compression ratio stays cleanly inside [2.5x, 6.5x] across 3 domains
    domain_texts = [
        "The evening wind moved softly over the silent coastal village and dark stone bridge every night.\n",
        "12 + 15 = 27\n24 + 35 = 59\n48 - 16 = 32\n63 - 21 = 42\n75 + 14 = 89\n90 - 45 = 45\n",
        "def compute_total(values: list[int]) -> int:\n    acc = 0\n    for item in values:\n        acc += item\n    return acc\n",
    ]
    for sample in domain_texts:
        ids = torch.tensor([tok.encode(sample)], dtype=torch.long)
        ev = net.evaluate_bpb(ids)
        assert 2.5 <= ev["compression_ratio"] <= 6.5, f"Step-0 compression out of range: {ev['compression_ratio']:.2f}x"

    # Train 10 chunks and confirm compression stays stable inside [2.5x, 6.5x]
    for sample in domain_texts * 3:
        ids = torch.tensor([tok.encode(sample)], dtype=torch.long)
        net.reset_state(batch_size=1)
        res = net.train_chunk(ids)
        cr = float(res.compression_ratio.item())
        assert 2.5 <= cr <= 6.5, f"Post-step compression out of range: {cr:.2f}x"


def test_L6A_03_padding_invariance_and_chunk_state_continuity() -> None:
    """Exact B=1 vs padded B=4 parity, plus exact 1x64 vs 4x16 streaming chunk continuity with O(1) state."""
    cfg = SpringV6Config.preset_mini(compute_dtype="float64")
    net = SpringV6Network(cfg, seed=20266004)
    tok = net.tokenizer

    seqs = [
        tok.encode("The harbor lights flickered gently across the dark water."),
        tok.encode("12 + 15 = 27\n"),
        tok.encode("def get_item(x: int) -> int:\n    return x * 2\n"),
        tok.encode("Short text."),
    ]
    # Part A: Padding invariance (B=1 vs padded B=4)
    ids_b1 = torch.tensor([seqs[0]], dtype=torch.long)
    ids_b4, pm_b4 = tok.collate(seqs)

    net.reset_state(batch_size=1)
    f1 = net.forward(ids_b1, mutate_state=False)

    net.reset_state(batch_size=4)
    f4 = net.forward(ids_b4, pad_mask=pm_b4, mutate_state=False)

    len0 = len(seqs[0])
    assert torch.equal(f1["enc_out"]["b_mask"][0, :len0], f4["enc_out"]["b_mask"][0, :len0])
    pad_diff = float((f1["probs"][0, :len0] - f4["probs"][0, :len0]).abs().max().item())
    assert pad_diff < 1e-12, f"Padding invariance drift: {pad_diff:.3e}"

    # Part B: Chunk state continuity (1 x 64 vs 4 x 16) with O(1) state shape
    long_text = (
        "The wooden lantern glowed brightly above the silent coastal harbor while waves rolled ashore.\n"
    )
    ids_64 = torch.tensor([tok.encode(long_text)[:64]], dtype=torch.long)
    assert ids_64.shape == (1, 64)

    net.reset_state(batch_size=1)
    f_64 = net.forward(ids_64, mutate_state=True)
    s_64 = [blk.gd.S.clone() for blk in net.blocks]
    ctx_64 = net.ctx_ema.clone()

    net.reset_state(batch_size=1)
    chunk_probs = []
    for start in range(0, 64, 16):
        fc = net.forward(ids_64[:, start : start + 16], mutate_state=True)
        chunk_probs.append(fc["probs"])
        # O(1) constant state shape independent of accumulated sequence length
        for blk in net.blocks:
            assert blk.gd.S.shape == (1, cfg.n_heads, cfg.d_head, cfg.d_head)

    p_4x16 = torch.cat(chunk_probs, dim=1)
    s_4x16 = [blk.gd.S.clone() for blk in net.blocks]
    ctx_4x16 = net.ctx_ema.clone()

    assert float((f_64["probs"] - p_4x16).abs().max().item()) < 1e-12
    assert float((ctx_64 - ctx_4x16).abs().max().item()) < 1e-12
    for a, b in zip(s_64, s_4x16, strict=True):
        assert float((a - b).abs().max().item()) < 1e-12


def test_L6A_04_silent_expert_wake_hotplug_and_locked_key_freeze() -> None:
    """Bitwise 0.0 Silent Wake (full-rank), bitwise 0.0 Hot-Plug, concept-normalized tau, & bitwise locked-key freeze."""
    cfg = SpringV6Config.preset_mini(
        n_routed_experts=4, init_active_experts=2, top_k_experts=2, compute_dtype="float64", auto_wake=False
    )
    net = SpringV6Network(cfg, seed=20266005)
    tok = net.tokenizer
    probe = torch.tensor([tok.encode("The coastal breeze carries salt across the quiet harbor.\n")], dtype=torch.long)

    net.reset_state(batch_size=1)
    probs_before = net.forward(probe, mutate_state=False)["probs"].clone()

    # 1. Zero-Gate Full-Rank Silent Wake -> bitwise 0.000e+00 diff
    woken = net.wake_experts(1)
    assert woken[0] == [2]
    assert int(net.blocks[0].moe.states[2].item()) == EXPERT_MATURING
    assert int(net.blocks[0].moe.tau[2].item()) == 0
    # Verify full-rank (non-zero, high matrix rank) woken expert weights
    w1_rank = int(torch.linalg.matrix_rank(net.blocks[0].moe.experts[2].W1.W).item())
    w2_rank = int(torch.linalg.matrix_rank(net.blocks[0].moe.experts[2].W2.W).item())
    assert w1_rank == min(cfg.d_ff, cfg.d_model)
    assert w2_rank == min(cfg.d_ff, cfg.d_model)

    net.reset_state(batch_size=1)
    probs_after_wake = net.forward(probe, mutate_state=False)["probs"].clone()
    assert float((probs_after_wake - probs_before).abs().max().item()) == 0.0

    # 2. Hot-Plug add_dormant_experts(2) -> bitwise 0.000e+00 diff
    added = net.add_dormant_experts(2)
    assert added[0] == [4, 5]
    assert net.blocks[0].moe.n_experts == 6
    assert int(net.blocks[0].moe.states[4].item()) == EXPERT_DORMANT
    net.reset_state(batch_size=1)
    probs_after_hotplug = net.forward(probe, mutate_state=False)["probs"].clone()
    assert float((probs_after_hotplug - probs_before).abs().max().item()) == 0.0

    # 3. Concept-normalized tau progression + Locked-key bitwise freeze under a new domain
    for blk in net.blocks:
        blk.moe.force_lock_experts([0, 1])
    locked_keys_before = [blk.moe.prototypes[:2].clone() for blk in net.blocks]

    math_batch = torch.tensor(
        [tok.encode("12 + 15 = 27\n24 + 35 = 59\n48 - 16 = 32\n63 - 21 = 42\n")], dtype=torch.long
    )
    net.reset_state(batch_size=1)
    res = net.train_chunk(math_batch)
    closed_c = int(res.closed_patches.item())
    assert closed_c >= 4
    # tau advances by 1 training step (step-based lifecycle, immune to large-batch 1-step graduation)
    assert int(net.blocks[0].moe.tau[2].item()) == 1

    # Locked experts' keys stay bitwise identical and b_bal stays exact 0.0
    for l_idx, blk in enumerate(net.blocks):
        assert int(blk.moe.states[0].item()) == EXPERT_LOCKED
        assert torch.equal(blk.moe.prototypes[:2], locked_keys_before[l_idx])
        assert float(blk.moe.b_bal[:2].abs().max().item()) == 0.0


def test_L6A_05_atomic_checkpoint_and_10m_budget_audit(tmp_path: Path) -> None:
    """Bitwise 0.000e+00 .npz checkpoint parity, SHA-256 tamper guard, preset_10m() ~10.08M (<0.2% head), & bfloat16."""
    # Part A: Atomic .npz checkpoint round-trip parity
    cfg = SpringV6Config.preset_mini(compute_dtype="float32")
    net = SpringV6Network(cfg, seed=20266006)
    tok = net.tokenizer
    train_ids = torch.tensor(
        [tok.encode("def greet(name: str) -> str:\n    return 'hello ' + name\n")], dtype=torch.long
    )
    net.reset_state(batch_size=1)
    for _ in range(3):
        net.train_chunk(train_ids)
    net.add_dormant_experts(2)  # Verify post-Hot-Plug expert count persists!

    ckpt = tmp_path / "v6_model.npz"
    net.save_checkpoint(ckpt)

    # Verify allow_pickle=False & zero working memory saved
    with np.load(ckpt, allow_pickle=False) as raw:
        assert "metadata_utf8" in raw.files
        meta = json.loads(raw["metadata_utf8"].tobytes().decode("utf-8"))
        assert meta["schema_version"] == V6_SCHEMA_VERSION
        assert all("_S" not in k and "ctx_ema" not in k for k in raw.files)

    net.reset_state(batch_size=1)
    p_orig = net.forward(train_ids, mutate_state=False)["probs"].clone()
    g_orig = net.generate("def greet", max_new_bytes=16, temperature=0.0)

    loaded = SpringV6Network.load_checkpoint(ckpt)
    # Working memory zeroed on load
    assert float(loaded.ctx_ema.abs().max().item()) == 0.0
    assert float(loaded.blocks[0].gd.S.abs().max().item()) == 0.0
    assert loaded.blocks[0].moe.n_experts == net.blocks[0].moe.n_experts

    p_load = loaded.forward(train_ids, mutate_state=False)["probs"].clone()
    g_load = loaded.generate("def greet", max_new_bytes=16, temperature=0.0)
    assert float((p_orig - p_load).abs().max().item()) == 0.0
    assert g_orig == g_load

    # 5 resumed training chunks must match bitwise 0.0
    net.reset_state(batch_size=1)
    loaded.reset_state(batch_size=1)
    for _ in range(5):
        r1 = net.train_chunk(train_ids)
        r2 = loaded.train_chunk(train_ids)
        assert float((r1.bpb - r2.bpb).abs().item()) == 0.0

    # Tampered sketch SHA-256 must raise ValueError
    tampered = tmp_path / "tampered.npz"
    with np.load(ckpt, allow_pickle=False) as raw:
        arrs = {k: raw[k] for k in raw.files}
    meta_bad = json.loads(arrs["metadata_utf8"].tobytes().decode("utf-8"))
    meta_bad["sketch_sha256"] = "0" * 64
    arrs["metadata_utf8"] = np.frombuffer(json.dumps(meta_bad).encode("utf-8"), dtype=np.uint8)
    np.savez(tampered, **arrs)
    with pytest.raises(ValueError, match="SHA-256"):
        SpringV6Network.load_checkpoint(tampered)

    # Part B: preset_10m() parameter budget (~10.08M, Softmax head < 0.2%) + bfloat16 execution
    cfg_10m = SpringV6Config.preset_10m(compute_dtype="bfloat16")
    net_10m = SpringV6Network(cfg_10m, seed=20266007)
    pb = net_10m.parameter_breakdown()
    total_p = int(pb["total_params"])
    head_share = float(pb["vocab_head_share"])
    assert 9_900_000 <= total_p <= 10_250_000, f"preset_10m total_params={total_p:,} out of ~10.08M band"
    assert head_share < 0.002, f"Softmax(260) head share {head_share*100:.4f}% exceeds 0.2%"

    # Master springs remain float32, lifecycle remains float64, compute runs in bfloat16 cleanly
    assert net_10m.blocks[0].gd.W_q.W.dtype == torch.float32
    assert net_10m.e_norm_ema.dtype == torch.float64
    assert net_10m.compute_dtype == torch.bfloat16
    res_bf16 = net_10m.train_chunk(train_ids[:, :24])
    assert bool(torch.isfinite(res_bf16.bpb).item())
    assert net_10m.blocks[0].gd.W_q.W.dtype == torch.float32


def test_L6A_06_non_oracle_mid_document_routing_switch() -> None:
    """Continuous untagged Prose -> Math -> Python document shifts sliding c_m and switches experts automatically."""
    cfg = SpringV6Config.preset_mini(
        depth=1, n_routed_experts=3, init_active_experts=3, top_k_experts=1,
        beta_ctx=0.12, sketch_weight=0.75, compute_dtype="float64", auto_wake=False,
    )
    net = SpringV6Network(cfg, seed=20266008)
    tok = net.tokenizer

    seg_prose = (
        "The coastal harbor stayed peaceful under silver autumn clouds while wooden fishing boats drifted slowly "
        "beside the stone pier and fishermen mended woven nets along the quiet lantern lit shore every evening.\n"
    )
    seg_math = (
        "12 + 15 = 27\n24 + 35 = 59\n48 - 16 = 32\n63 - 21 = 42\n75 + 14 = 89\n90 - 45 = 45\n"
        "18 + 29 = 47\n84 - 37 = 47\n56 + 38 = 94\n72 - 19 = 53\n61 + 28 = 89\n95 - 48 = 47\n"
    )
    seg_code = (
        "def compute_metric(items: list[int]) -> int:\n"
        "    acc = 0\n"
        "    for idx, val in enumerate(items):\n"
        "        if val > 0:\n"
        "            acc += (val * idx)\n"
        "    return acc\n"
        "def filter_nodes(nodes: dict[str, int]) -> list[str]:\n"
        "    return [k for k, v in nodes.items() if v != 0]\n"
    )

    # Calibrate 3 expert prototype keys on untagged segments (ZERO domain tags anywhere!)
    moe = net.blocks[0].moe
    for e_idx, seg in enumerate((seg_prose, seg_math, seg_code)):
        net.reset_state(batch_size=1)
        ids = torch.tensor([tok.encode(seg)], dtype=torch.long)
        fwd = net.forward(ids, mutate_state=False)
        c_ctx = fwd["c_ctx"][0]
        pv = fwd["enc_out"]["patch_valid"][0]
        valid_c = c_ctx[pv]
        # Take steady-state second-half mean context vector as calibrated expert prototype
        mean_c = valid_c[valid_c.shape[0] // 2 :].mean(dim=0)
        moe.prototypes[e_idx] = mean_c / torch.linalg.vector_norm(mean_c)
    moe.force_lock_experts([0, 1, 2])

    # Stream ONE continuous untagged mixed document: Prose -> Math -> Python Code (ZERO reset, ZERO tags!)
    combined = seg_prose + seg_math + seg_code
    assert "<TEXT>" not in combined and "<MATH>" not in combined and "<CODE>" not in combined
    ids_comb = torch.tensor([tok.encode(combined)], dtype=torch.long)

    b1 = len(tok.encode(seg_prose))
    b2 = b1 + len(tok.encode(seg_math))

    net.reset_state(batch_size=1)
    fwd = net.forward(ids_comb, mutate_state=False)
    closed_cnt = fwd["enc_out"]["closed_count"][0]
    p1 = int(closed_cnt[b1 - 1].item())
    p2 = int(closed_cnt[b2 - 1].item())
    p_end = int(closed_cnt[-1].item())

    c_all = fwd["c_ctx"][0, :p_end]
    rw = moe.last_route_weights[0, :p_end]  # (P, 3)

    # Evaluate tail half of each continuous segment (after sliding EMA transition window)
    c_p = c_all[p1 // 2 : p1].mean(dim=0)
    c_m = c_all[p1 + (p2 - p1) // 2 : p2].mean(dim=0)
    c_c = c_all[p2 + (p_end - p2) // 2 : p_end].mean(dim=0)
    c_p, c_m, c_c = (v / torch.linalg.vector_norm(v) for v in (c_p, c_m, c_c))

    assert float(torch.dot(c_p, c_m).item()) < 0.65
    assert float(torch.dot(c_m, c_c).item()) < 0.65

    dom_prose = int(rw[p1 // 2 : p1].mean(dim=0).argmax().item())
    dom_math = int(rw[p1 + (p2 - p1) // 2 : p2].mean(dim=0).argmax().item())
    dom_code = int(rw[p2 + (p_end - p2) // 2 : p_end].mean(dim=0).argmax().item())
    assert (dom_prose, dom_math, dom_code) == (0, 1, 2), (
        f"Expected mid-document expert switch (0, 1, 2), got {(dom_prose, dom_math, dom_code)}"
    )

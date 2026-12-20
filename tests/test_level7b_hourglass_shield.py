"""Mandatory offline verification suite for Level 7B — Hourglass v2, Backbone Shield & Full-Net Adaptive Triton (`v7.1.0-locked`).

All 4 tests (`test_L7B_01` through `test_L7B_04`) run locally on Windows CPU in < 20s with 0 warnings.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch

import experiments.adapters as adapters_mod
from experiments.adapters import DenseTransformerAdapter, SpringV6Adapter, build_model, run_triton_parity_and_speed_gate
from experiments.config import ExperimentConfig, parse_minimal_yaml
from spring_cell.v6 import (
    PAD_ID,
    SpringV6Config,
    SpringV6Network,
    SpringVector,
    triton_adaptive_spring_vector_update,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V6_DIR = REPO_ROOT / "src" / "spring_cell" / "v6"
SMOKE_1M_V7A_YAML = REPO_ROOT / "experiments" / "configs" / "smoke_1m_v7a.yaml"
SMOKE_1M_V7B_YAML = REPO_ROOT / "experiments" / "configs" / "smoke_1m_v7b.yaml"
SCALE_10M_TR_YAML = REPO_ROOT / "experiments" / "configs" / "scale_10m_transformer.yaml"
SCALE_10M_V7B_YAML = REPO_ROOT / "experiments" / "configs" / "scale_10m_v7b.yaml"
COLAB_NOTEBOOK = REPO_ROOT / "notebooks" / "colab_level6b.ipynb"


def _central_fd_tensor(param: torch.Tensor, loss_fn: callable, eps: float = 1e-6) -> torch.Tensor:
    grad_fd = torch.zeros_like(param)
    for idx in torch.cartesian_prod(*[torch.arange(s) for s in param.shape]):
        key = tuple(int(x.item()) for x in idx) if param.ndim > 1 else int(idx.item())
        orig = float(param[key].item())
        param[key] = orig + eps
        lp = float(loss_fn().item())
        param[key] = orig - eps
        lm = float(loss_fn().item())
        param[key] = orig
        grad_fd[key] = (lp - lm) / (2.0 * eps)
    return grad_fd


def test_L7B_01_config_defaults_and_10m_param_parity() -> None:
    """Validate backward-compatible Level 7B defaults, YAML fairness vs Dense Transformer 10M, and `[9.8M, 10.8M]` budget."""
    d_cfg = SpringV6Config.preset_mini(device="cpu", compute_dtype="float32")
    assert d_cfg.hourglass_v2 is False
    assert d_cfg.backbone_eta_mult == pytest.approx(1.0)
    assert d_cfg.backbone_k_shield_power == pytest.approx(0.0)

    for bad_kwargs in (
        {"hourglass_v2": 1},
        {"hourglass_v2": "true"},
        {"backbone_eta_mult": 0.0},
        {"backbone_eta_mult": -0.2},
        {"backbone_eta_mult": 1.1},
        {"backbone_eta_mult": True},
        {"backbone_eta_mult": float("nan")},
        {"backbone_k_shield_power": -0.1},
        {"backbone_k_shield_power": 8.1},
        {"backbone_k_shield_power": False},
        {"backbone_k_shield_power": float("inf")},
    ):
        with pytest.raises((ValueError, TypeError)):
            SpringV6Config.preset_mini(device="cpu", compute_dtype="float32", **bad_kwargs)

    # Default hourglass_v2=False allocates zero v2_* decoder tensors
    net_v1 = SpringV6Network(d_cfg, seed=20267101)
    assert net_v1.decoder.v2_W_c_in is None
    assert net_v1.decoder.v2_W_proj is None

    # Validate smoke_1m_v7b.yaml
    v7a_cfg = ExperimentConfig.from_file(SMOKE_1M_V7A_YAML)
    v7b_1m_cfg = ExperimentConfig.from_file(SMOKE_1M_V7B_YAML)
    v7b_1m_fb = ExperimentConfig.from_dict(parse_minimal_yaml(SMOKE_1M_V7B_YAML.read_text(encoding="utf-8")))
    assert v7b_1m_cfg.to_dict() == v7b_1m_fb.to_dict()
    assert v7b_1m_cfg.name == "smoke_1m_v7b"
    assert v7b_1m_cfg.seed == v7a_cfg.seed
    assert v7b_1m_cfg.phases == v7a_cfg.phases
    assert v7b_1m_cfg.model_overrides["hourglass_v2"] is True
    assert v7b_1m_cfg.model_overrides["d_byte"] == 128
    assert v7b_1m_cfg.model_overrides["spring_optimizer"] == "factored_rms_mom"
    assert 0.35 <= float(v7b_1m_cfg.model_overrides["backbone_eta_mult"]) <= 0.55
    assert float(v7b_1m_cfg.model_overrides["backbone_k_shield_power"]) > 0.0

    # Validate scale_10m_v7b.yaml matches scale_10m_transformer.yaml byte-for-byte on benchmark settings
    tr_10m_cfg = ExperimentConfig.from_file(SCALE_10M_TR_YAML)
    v7b_10m_cfg = ExperimentConfig.from_file(SCALE_10M_V7B_YAML)
    v7b_10m_fb = ExperimentConfig.from_dict(parse_minimal_yaml(SCALE_10M_V7B_YAML.read_text(encoding="utf-8")))
    assert v7b_10m_cfg.to_dict() == v7b_10m_fb.to_dict()
    assert v7b_10m_cfg.name == "scale_10m_v7b"
    assert v7b_10m_cfg.model_kind == "spring_v6"
    assert v7b_10m_cfg.preset == "preset_10m"
    assert v7b_10m_cfg.seed == tr_10m_cfg.seed == 20266110
    assert v7b_10m_cfg.batch_size == tr_10m_cfg.batch_size
    assert v7b_10m_cfg.chunk_bytes == tr_10m_cfg.chunk_bytes
    assert v7b_10m_cfg.eval_batch_size == tr_10m_cfg.eval_batch_size
    assert v7b_10m_cfg.checkpoint_every_steps == tr_10m_cfg.checkpoint_every_steps
    assert v7b_10m_cfg.vram_probe_seq_lens == tr_10m_cfg.vram_probe_seq_lens
    assert v7b_10m_cfg.generation_bytes == tr_10m_cfg.generation_bytes
    assert v7b_10m_cfg.generation_temperature == tr_10m_cfg.generation_temperature
    assert v7b_10m_cfg.phases == tr_10m_cfg.phases
    assert v7b_10m_cfg.hot_plug_before_phase3 == 2
    assert v7b_10m_cfg.model_overrides["hourglass_v2"] is True
    assert v7b_10m_cfg.model_overrides["d_byte"] == 192
    assert v7b_10m_cfg.model_overrides["spring_optimizer"] == "factored_rms_mom"

    # Build both 10M models on CPU and assert pre-Hot-Plug parameter parity in [9.8M, 10.8M]
    m_v7b = build_model(ExperimentConfig.from_dict({**v7b_10m_cfg.to_dict(), "device": "cpu"}))
    m_tr = build_model(ExperimentConfig.from_dict({**tr_10m_cfg.to_dict(), "device": "cpu"}))
    assert isinstance(m_v7b, SpringV6Adapter) and isinstance(m_tr, DenseTransformerAdapter)
    bd_v7b = m_v7b.parameter_breakdown()
    p_v7b = int(bd_v7b["total_params"])
    p_tr = int(m_tr.parameter_breakdown()["total_params"])
    assert 9_800_000 <= p_v7b <= 10_800_000
    assert abs(p_v7b - p_tr) < 200_000
    assert float(bd_v7b["vocab_head_share"]) < 0.002


def test_L7B_02_hourglass_v2_forward_checkpoint_and_hotplug(tmp_path: Path) -> None:
    """Verify Hourglass v2 finite-diff gradients (< 1e-5), causality, PAD freeze, Hot-Plug==0.0, & `.npz` roundtrip."""
    # 1. Exact float64 local gradient parity on Decoder Hourglass v2 residual MLP springs
    cfg_fd = SpringV6Config.preset_mini(
        device="cpu", compute_dtype="float64", d_byte=8, d_vocab_head=6, d_model=8, n_heads=2, d_head=4,
        d_ff=8, sketch_dim=8, hourglass_v2=True, spring_optimizer="sgd", gamma=0.0, beta=1e-6,
        alpha_k=0.0, protect_backbone=False, token_grad_clip=1e6, matrix_grad_clip=1e6, eta=1e-3,
    )
    net_fd = SpringV6Network(cfg_fd, seed=20267102)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20267103)
    ids_fd = torch.randint(4, 250, (2, 8), generator=gen, dtype=torch.long)
    c_dec_fd = torch.randn((2, 8, cfg_fd.d_model), generator=gen, dtype=torch.float64) * 0.4
    pm_fd = torch.zeros((2, 8), dtype=torch.bool)
    ta_fd = torch.ones((2, 8), dtype=torch.bool)
    dec = net_fd.decoder
    assert (
        dec.v2_W_proj is not None and dec.v2_b_proj is not None
        and dec.v2_W_val is not None and dec.v2_W_gate is not None
        and dec.v2_W_c_in is not None and dec.v2_norm is not None
    )
    logits0, cache0 = dec.forward(ids_fd, c_dec_fd, pm_fd, torch.float64, mutate_state=False)
    grad_target = torch.randn(logits0.shape, generator=gen, dtype=torch.float64) * 0.3

    def _dec_loss() -> torch.Tensor:
        dec.reset_state(2, torch.float64)
        lg, _ = dec.forward(ids_fd, c_dec_fd, pm_fd, torch.float64, mutate_state=False)
        return (lg * grad_target).sum()

    # Exact central FD on v2_W_proj, v2_b_proj, v2_W_val, v2_W_gate, v2_W_c_in, v2_norm.gain
    # Compare against local update recovery `(W_before - W_after) / lr` with gamma=0, clip=1e6
    probe_items = [
        ("v2_W_proj", lambda: dec.v2_W_proj.W, _central_fd_tensor(dec.v2_W_proj.W[:2, :3], _dec_loss)),
        ("v2_b_proj", lambda: dec.v2_b_proj.b, _central_fd_tensor(dec.v2_b_proj.b[:3], _dec_loss)),
        ("v2_W_val", lambda: dec.v2_W_val.W, _central_fd_tensor(dec.v2_W_val.W[:2, :3], _dec_loss)),
        ("v2_W_gate", lambda: dec.v2_W_gate.W, _central_fd_tensor(dec.v2_W_gate.W[:2, :3], _dec_loss)),
        ("v2_W_c_in", lambda: dec.v2_W_c_in.W, _central_fd_tensor(dec.v2_W_c_in.W[:2, :3], _dec_loss)),
        ("v2_norm", lambda: dec.v2_norm.gain.b, _central_fd_tensor(dec.v2_norm.gain.b[:3], _dec_loss)),
    ]
    before_snaps = [fn().clone() for _, fn, _ in probe_items]
    dec.backward_and_update(
        grad_target, cache0, ta_fd, lr=cfg_fd.eta, e_norm_ema=net_fd.e_norm_ema,
        alpha_k_scale=1.0, plasticity_scale=None, target_ids=ids_fd,
    )
    for (nm, fn, fd_sub), prev_t in zip(probe_items, before_snaps, strict=True):
        cur_t = fn()
        assert float(fd_sub.abs().max().item()) > 1e-4, f"Zero FD probe on {nm}"
        got_sub = (prev_t - cur_t) / cfg_fd.eta
        got_slice = got_sub[:2, :3] if cur_t.ndim == 2 else got_sub[:3]
        err = float((got_slice - fd_sub).abs().max().item())
        assert err < 1e-5, f"Hourglass v2 FD mismatch on {nm}: max_err={err:.3e}"

    # 2. Causality, all-<PAD> freeze, Hot-Plug (+2) == 0.0, & atomic `.npz` roundtrip on factored_rms_mom + hourglass_v2
    cfg_v2 = SpringV6Config.preset_mini(
        device="cpu", compute_dtype="float32", hourglass_v2=True, spring_optimizer="factored_rms_mom",
        backbone_eta_mult=0.45, backbone_k_shield_power=1.5,
    )
    net = SpringV6Network(cfg_v2, seed=20267104)
    batch, _ = net.tokenizer.collate(
        [
            net.tokenizer.encode("def fib(n):\n    return n if n < 2 else n\n"),
            net.tokenizer.encode("Once upon a time, the moon rose quietly.\n"),
        ],
        device="cpu",
    )
    # Strict causality: mutating future bytes [16:] leaves probs[:16] unchanged (< 1e-6)
    x_a = batch[:, :28].clone()
    x_b = x_a.clone()
    x_b[:, 16:] = 4 + ((x_b[:, 16:] - 4 + 19) % 90)
    net.reset_state(batch_size=2)
    pa = net.forward(x_a, mutate_state=False)["probs"]
    net.reset_state(batch_size=2)
    pb = net.forward(x_b, mutate_state=False)["probs"]
    assert float((pa[:, :16] - pb[:, :16]).abs().max().item()) < 1e-6
    assert float((pa[:, 16:] - pb[:, 16:]).abs().max().item()) > 1e-4

    # All-<PAD> chunk leaves all v2_* springs bitwise 0.0
    assert net.decoder.v2_W_proj is not None and net.decoder.v2_W_c_in is not None and net.decoder.v2_b_val is not None
    pad_batch = torch.full((2, 16), PAD_ID, dtype=torch.long)
    v2_w_snap = (
        net.decoder.v2_W_proj.W.clone(),
        net.decoder.v2_W_c_in.W.clone(),
        net.decoder.v2_b_val.b.clone(),
    )
    net.train_chunk(pad_batch)
    assert torch.equal(v2_w_snap[0], net.decoder.v2_W_proj.W)
    assert torch.equal(v2_w_snap[1], net.decoder.v2_W_c_in.W)
    assert torch.equal(v2_w_snap[2], net.decoder.v2_b_val.b)

    # Train 2 chunks so all v2_* adaptive states are non-zero
    for _ in range(2):
        net.train_chunk(batch)

    # Hot-Plug (+2 dormant experts) == bitwise 0.0 output perturbation
    net.reset_state(batch_size=2)
    p_pre = net.forward(batch[:, :-1], mutate_state=False)["probs"].clone()
    net.add_dormant_experts(2)
    net.reset_state(batch_size=2)
    p_post = net.forward(batch[:, :-1], mutate_state=False)["probs"].clone()
    assert float((p_post - p_pre).abs().max().item()) == 0.0

    # Atomic `.npz` save/load -> 0.0 forward parity AND 0.0 post-step parity
    ckpt_v2 = tmp_path / "v7b_v2_rt.npz"
    net.save_checkpoint(ckpt_v2)
    net_rt = SpringV6Network.load_checkpoint(ckpt_v2, device="cpu", compute_dtype="float32")
    assert net_rt.config.hourglass_v2 is True
    assert net_rt.config.backbone_eta_mult == pytest.approx(0.45)
    assert net_rt.config.backbone_k_shield_power == pytest.approx(1.5)
    net.reset_state(batch_size=2)
    net_rt.reset_state(batch_size=2)
    assert float(
        (net_rt.forward(batch[:, :-1], mutate_state=False)["probs"] - net.forward(batch[:, :-1], mutate_state=False)["probs"])
        .abs().max().item()
    ) == 0.0
    r1 = net.train_chunk(batch)
    r2 = net_rt.train_chunk(batch)
    assert float((r1.ce_loss - r2.ce_loss).abs().item()) == 0.0
    assert net_rt.decoder.v2_W_proj is not None and net.decoder.v2_W_proj is not None
    assert float((net_rt.decoder.v2_W_proj.W - net.decoder.v2_W_proj.W).abs().max().item()) == 0.0

    # Backward compatibility: legacy hourglass_v2=False checkpoint loads cleanly alongside v2 models
    cfg_v1 = SpringV6Config.preset_mini(device="cpu", compute_dtype="float32", hourglass_v2=False)
    net_v1 = SpringV6Network(cfg_v1, seed=20267105)
    ckpt_v1 = tmp_path / "v7a_v1_rt.npz"
    net_v1.save_checkpoint(ckpt_v1)
    net_v1_rt = SpringV6Network.load_checkpoint(ckpt_v1, device="cpu", compute_dtype="float32")
    assert net_v1_rt.config.hourglass_v2 is False
    assert net_v1_rt.decoder.v2_W_proj is None


def test_L7B_03_backbone_shield_reduces_drift_preserving_expert_learning() -> None:
    """Prove adaptive backbone shield cuts shared-backbone drift while keeping routed experts at full plasticity."""
    cfg_unshielded = SpringV6Config.preset_mini(
        device="cpu", compute_dtype="float32", hourglass_v2=True, spring_optimizer="factored_rms_mom",
        backbone_eta_mult=1.0, backbone_k_shield_power=0.0,
    )
    cfg_shielded = SpringV6Config.preset_mini(
        device="cpu", compute_dtype="float32", hourglass_v2=True, spring_optimizer="factored_rms_mom",
        backbone_eta_mult=0.45, backbone_k_shield_power=1.5,
    )
    net_u = SpringV6Network(cfg_unshielded, seed=20267106)
    net_s = SpringV6Network(cfg_shielded, seed=20267106)

    # Simulate Phase-2 consolidated backbone (K = 0.40 on shared backbone) + fresh plastic routed experts (K = 0.0)
    for net in (net_u, net_s):
        for m in (
            net.encoder.W_up, net.encoder.W_loc_proj, net.encoder.W_loc_head,
            net.encoder.backbone.emb, net.encoder.backbone.conv_w, net.encoder.backbone.W_u, net.encoder.backbone.W_g,
            net.decoder.W_out, net.decoder.W_x, net.decoder.W_c,
            net.decoder.backbone.emb, net.decoder.backbone.conv_w, net.decoder.backbone.W_u, net.decoder.backbone.W_g,
        ):
            m.K.fill_(0.40)
        assert (
            net.decoder.v2_W_c_in is not None and net.decoder.v2_W_val is not None
            and net.decoder.v2_W_gate is not None and net.decoder.v2_W_proj is not None
        )
        for m in (net.decoder.v2_W_c_in, net.decoder.v2_W_val, net.decoder.v2_W_gate, net.decoder.v2_W_proj):
            m.K.fill_(0.40)
        for blk in net.blocks:
            for m in (
                blk.gd.W_q, blk.gd.W_k, blk.gd.W_u, blk.gd.W_o, blk.gd.W_gamma, blk.gd.W_beta, blk.gd.conv_w,
                blk.moe.shared_expert.W1, blk.moe.shared_expert.W2,
            ):
                m.K.fill_(0.40)
            for exp in blk.moe.experts:
                exp.W1.K.zero_()
                exp.W2.K.zero_()

    ps_u = net_u._backbone_plasticity_scale()
    ps_s = net_s._backbone_plasticity_scale()
    assert ps_u is not None and ps_s is not None
    assert float(ps_s.item()) < float(ps_u.item()) * 0.25

    # Snapshot initial Phase-2 weights, then run 5 Phase-2 domain chunks
    assert net_u.decoder.v2_W_proj is not None and net_s.decoder.v2_W_proj is not None
    snap_u = (
        net_u.decoder.W_out.W.clone(),
        net_u.decoder.v2_W_proj.W.clone(),
        net_u.blocks[0].gd.W_q.W.clone(),
        net_u.blocks[0].moe.shared_expert.W1.W.clone(),
        net_u.blocks[0].moe.experts[0].W1.W.clone(),
    )
    snap_s = (
        net_s.decoder.W_out.W.clone(),
        net_s.decoder.v2_W_proj.W.clone(),
        net_s.blocks[0].gd.W_q.W.clone(),
        net_s.blocks[0].moe.shared_expert.W1.W.clone(),
        net_s.blocks[0].moe.experts[0].W1.W.clone(),
    )
    batch, _ = net_u.tokenizer.collate(
        [
            net_u.tokenizer.encode("A bakery sells 24 loaves and buys 11 more. Total = 35.\n"),
            net_u.tokenizer.encode("Question: 12 * 4 = ? Answer: 48.\n"),
        ],
        device="cpu",
    )
    for _ in range(5):
        net_u.train_chunk(batch)
        net_s.train_chunk(batch)

    post_u = (
        net_u.decoder.W_out.W,
        net_u.decoder.v2_W_proj.W,
        net_u.blocks[0].gd.W_q.W,
        net_u.blocks[0].moe.shared_expert.W1.W,
    )
    post_s = (
        net_s.decoder.W_out.W,
        net_s.decoder.v2_W_proj.W,
        net_s.blocks[0].gd.W_q.W,
        net_s.blocks[0].moe.shared_expert.W1.W,
    )
    for nm, pu, su, ps, ss in zip(("W_out", "v2_W_proj", "gd.W_q", "shared.W1"), post_u, snap_u[:4], post_s, snap_s[:4], strict=True):
        drift_u = float((pu - su).norm().item())
        drift_s = float((ps - ss).norm().item())
        assert drift_u > 0.0
        assert drift_s < drift_u * 0.35, f"Shield failed on {nm}: shielded={drift_s:.4e} vs unshielded={drift_u:.4e}"

    # Verify routed experts retained full plasticity (not attenuated by backbone_eta_mult / backbone_k_shield_power)
    exp_drift_u = float((net_u.blocks[0].moe.experts[0].W1.W - snap_u[4]).norm().item())
    exp_drift_s = float((net_s.blocks[0].moe.experts[0].W1.W - snap_s[4]).norm().item())
    assert exp_drift_u > 0.0 and exp_drift_s > 0.0
    assert exp_drift_s > exp_drift_u * 0.70

    # Also verify shield activates even when protect_backbone=False if v7b shield params are set
    cfg_pb_false = SpringV6Config.preset_mini(
        device="cpu", compute_dtype="float32", protect_backbone=False,
        backbone_eta_mult=0.5, backbone_k_shield_power=1.0,
    )
    net_pbf = SpringV6Network(cfg_pb_false, seed=20267107)
    ps_pbf = net_pbf._backbone_plasticity_scale()
    assert ps_pbf is not None and float(ps_pbf.item()) == pytest.approx(0.5)


def test_L7B_04_adaptive_vector_triton_fallback_and_ast_guard() -> None:
    """Verify CPU fallback, `triton_adaptive_spring_vector_update` error guard, parity gate, Dual AST Guard & Colab Cells 9-10."""
    cfg_ad = SpringV6Config.preset_mini(device="cpu", compute_dtype="float32", spring_optimizer="factored_rms_mom")
    vec = SpringVector(16, torch.device("cpu"), torch.float32)
    vec.init_adaptive_state()
    assert vec._adapt_v is not None and vec._adapt_m is not None and vec._adapt_s is not None
    with pytest.raises(RuntimeError):
        triton_adaptive_spring_vector_update(
            vec.b, vec.b0, vec.kb, vec._adapt_v, vec._adapt_m, vec._adapt_s,
            torch.zeros(16), 0.04, torch.tensor(0.5), cfg_ad,
        )

    # Full parity orchestration (including 3E adaptive vector + 5 Hourglass v2 e2e) passes on CPU fallback
    fp32_res = adapters_mod._check_triton_parity_for_dtype("cpu", "float32", _triton_mode="auto")
    bf16_res = adapters_mod._check_triton_parity_for_dtype("cpu", "bfloat16", _triton_mode="auto")
    assert fp32_res["max_diff"] == 0.0 and bf16_res["max_diff"] == 0.0
    assert run_triton_parity_and_speed_gate(device="cpu", compute_dtype="float32")["reason"] == "cuda_unavailable"

    # Dual AST Guard across ALL 8 files in src/spring_cell/v6/ (0 Autograd + 0 hot-path host syncs)
    v6_files = sorted(V6_DIR.glob("*.py"))
    assert len(v6_files) == 8
    forbidden_autograd = {"backward", "autograd", "Parameter", "Module", "requires_grad_"}
    forbidden_sync = {"item", "cpu", "numpy", "tolist", "nonzero"}
    hot_methods = {
        "forward",
        "forward_trunk",
        "backward_local",
        "backward_local_trunk",
        "backward_and_update",
        "spring_update",
        "train_chunk",
        "_backbone_plasticity_scale",
        "triton_adaptive_spring_update",
        "triton_adaptive_spring_vector_update",
        "triton_implicit_euler_spring_update",
    }
    for path in v6_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "torch.nn" not in alias.name and "torch.autograd" not in alias.name
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "torch.nn" not in node.module and "torch.autograd" not in node.module
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_autograd, f"Forbidden .{node.attr} in {path.name}:{node.lineno}"
                if node.attr == "nn" and isinstance(node.value, ast.Name) and node.value.id == "torch":
                    raise AssertionError(f"Forbidden torch.nn in {path.name}:{node.lineno}")
            if isinstance(node, ast.keyword) and node.arg == "requires_grad":
                assert isinstance(node.value, ast.Constant) and node.value.value is False
            if isinstance(node, ast.FunctionDef) and node.name in hot_methods:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr in forbidden_sync:
                        raise AssertionError(
                            f"Forbidden host sync `.{sub.attr}()` in `{node.name}` ({path.name}:{sub.lineno})"
                        )

    # Validate Colab notebook Cells 9 and 10 (smoke_1m_v7b & scale_10m_v7b)
    nb = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "experiments/configs/smoke_1m_v7b.yaml" in all_src
    assert "{DRIVE_RUNS}/smoke_1m_v7b" in all_src
    assert "{DRIVE_RUNS}/smoke_1m_v7a/metrics.json" in all_src
    assert "experiments/configs/scale_10m_v7b.yaml" in all_src
    assert "{DRIVE_RUNS}/scale_10m_v7b" in all_src
    assert "{DRIVE_RUNS}/scale_10m_transformer/metrics.json" in all_src

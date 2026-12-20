"""Mandatory offline verification suite for Level 7C — Hard-Locked Experts, Orthogonal Wake Keys & Backbone Floor (`v7.2.0-locked`).

All 4 tests (`test_L7C_01` through `test_L7C_04`) run locally on Windows CPU in < 20s with 0 warnings.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch

from experiments.adapters import SpringV6Adapter, build_model
from experiments.config import ExperimentConfig, parse_minimal_yaml
from spring_cell.v6 import (
    EXPERT_ACTIVE,
    EXPERT_DORMANT,
    EXPERT_LOCKED,
    EXPERT_MATURING,
    SpringV6Config,
    SpringV6Network,
)
from spring_cell.v6.spring_moe import _orthogonalize_against_locked

REPO_ROOT = Path(__file__).resolve().parents[1]
V6_DIR = REPO_ROOT / "src" / "spring_cell" / "v6"
SMOKE_1M_V7B_YAML = REPO_ROOT / "experiments" / "configs" / "smoke_1m_v7b.yaml"
SMOKE_1M_V7C_YAML = REPO_ROOT / "experiments" / "configs" / "smoke_1m_v7c.yaml"
SCALE_10M_TR_YAML = REPO_ROOT / "experiments" / "configs" / "scale_10m_transformer.yaml"
SCALE_10M_V7B_YAML = REPO_ROOT / "experiments" / "configs" / "scale_10m_v7b.yaml"
SCALE_10M_V7C_YAML = REPO_ROOT / "experiments" / "configs" / "scale_10m_v7c.yaml"
COLAB_NOTEBOOK = REPO_ROOT / "notebooks" / "colab_level6b.ipynb"


def _snapshot_expert(exp: object) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for mat in (exp.W1, exp.W2):  # type: ignore[attr-defined]
        out.extend([mat.W.clone(), mat.W0.clone(), mat.K.clone(), mat.U.clone()])
        if mat._adapt_r is not None:
            out.extend(
                [
                    mat._adapt_r.clone(),
                    mat._adapt_c.clone(),
                    mat._adapt_m.clone(),
                    mat._adapt_s.clone(),
                    mat._adapt_s_glob.clone(),
                ]
            )
    for vec in (exp.b1, exp.b2):  # type: ignore[attr-defined]
        out.extend([vec.b.clone(), vec.b0.clone(), vec.kb.clone()])
        if vec._adapt_v is not None:
            out.extend([vec._adapt_v.clone(), vec._adapt_m.clone(), vec._adapt_s.clone()])
    return out


def test_L7C_01_config_defaults_and_v7c_yaml_parity() -> None:
    """Validate backward-compatible Level 7C defaults, bounds rejection, & YAML fairness vs `v7b` / `Transformer 10M`."""
    d_cfg = SpringV6Config.preset_mini(device="cpu", compute_dtype="float32")
    assert d_cfg.hard_lock_experts is False
    assert d_cfg.ortho_wake_keys is False
    assert d_cfg.router_locked_bonus == pytest.approx(0.0)
    assert d_cfg.backbone_floor_mult == pytest.approx(0.01)

    for bad_kwargs in (
        {"hard_lock_experts": 1},
        {"hard_lock_experts": "true"},
        {"ortho_wake_keys": 0},
        {"ortho_wake_keys": "false"},
        {"router_locked_bonus": -0.01},
        {"router_locked_bonus": 0.51},
        {"router_locked_bonus": True},
        {"router_locked_bonus": float("nan")},
        {"backbone_floor_mult": 0.0},
        {"backbone_floor_mult": -0.1},
        {"backbone_floor_mult": 1.1},
        {"backbone_floor_mult": False},
        {"backbone_floor_mult": float("inf")},
    ):
        with pytest.raises((ValueError, TypeError)):
            SpringV6Config.preset_mini(device="cpu", compute_dtype="float32", **bad_kwargs)

    # Validate smoke_1m_v7c.yaml
    v7b_1m = ExperimentConfig.from_file(SMOKE_1M_V7B_YAML)
    v7c_1m = ExperimentConfig.from_file(SMOKE_1M_V7C_YAML)
    v7c_1m_fb = ExperimentConfig.from_dict(parse_minimal_yaml(SMOKE_1M_V7C_YAML.read_text(encoding="utf-8")))
    assert v7c_1m.to_dict() == v7c_1m_fb.to_dict()
    assert v7c_1m.name == "smoke_1m_v7c"
    assert v7c_1m.seed == v7b_1m.seed
    assert v7c_1m.phases == v7b_1m.phases
    assert v7c_1m.model_overrides["hard_lock_experts"] is True
    assert v7c_1m.model_overrides["ortho_wake_keys"] is True
    assert v7c_1m.model_overrides["router_locked_bonus"] == pytest.approx(0.06)
    assert v7c_1m.model_overrides["backbone_eta_mult"] == pytest.approx(0.35)
    assert v7c_1m.model_overrides["backbone_k_shield_power"] == pytest.approx(0.5)
    assert v7c_1m.model_overrides["backbone_floor_mult"] == pytest.approx(0.12)

    # Validate scale_10m_v7c.yaml matches scale_10m_transformer.yaml byte-for-byte on benchmark settings
    tr_10m = ExperimentConfig.from_file(SCALE_10M_TR_YAML)
    v7b_10m = ExperimentConfig.from_file(SCALE_10M_V7B_YAML)
    v7c_10m = ExperimentConfig.from_file(SCALE_10M_V7C_YAML)
    v7c_10m_fb = ExperimentConfig.from_dict(parse_minimal_yaml(SCALE_10M_V7C_YAML.read_text(encoding="utf-8")))
    assert v7c_10m.to_dict() == v7c_10m_fb.to_dict()
    assert v7c_10m.name == "scale_10m_v7c"
    assert v7c_10m.seed == tr_10m.seed == v7b_10m.seed == 20266110
    assert v7c_10m.batch_size == tr_10m.batch_size
    assert v7c_10m.chunk_bytes == tr_10m.chunk_bytes
    assert v7c_10m.eval_batch_size == tr_10m.eval_batch_size
    assert v7c_10m.checkpoint_every_steps == tr_10m.checkpoint_every_steps
    assert v7c_10m.vram_probe_seq_lens == tr_10m.vram_probe_seq_lens
    assert v7c_10m.generation_bytes == tr_10m.generation_bytes
    assert v7c_10m.generation_temperature == tr_10m.generation_temperature
    assert v7c_10m.phases == tr_10m.phases == v7b_10m.phases
    assert v7c_10m.model_overrides["hard_lock_experts"] is True
    assert v7c_10m.model_overrides["ortho_wake_keys"] is True
    assert v7c_10m.model_overrides["router_locked_bonus"] == pytest.approx(0.06)
    assert v7c_10m.model_overrides["backbone_floor_mult"] == pytest.approx(0.12)

    m_v7c = build_model(ExperimentConfig.from_dict({**v7c_10m.to_dict(), "device": "cpu"}))
    assert isinstance(m_v7c, SpringV6Adapter)
    assert int(m_v7c.parameter_breakdown()["total_params"]) == 10_192_356


def test_L7C_02_hard_lock_experts_bitwise_freeze() -> None:
    """Verify `hard_lock_experts=True` freezes LOCKED expert weights/adaptive states/prototypes bitwise `0.0` (`factored_rms_mom` & `sgd`)."""
    for optimizer in ("factored_rms_mom", "sgd"):
        common_kw: dict[str, object] = {
            "device": "cpu",
            "compute_dtype": "float32",
            "depth": 1,
            "d_model": 32,
            "n_heads": 2,
            "d_head": 16,
            "d_ff": 24,
            "d_byte": 16,
            "d_vocab_head": 16,
            "sketch_dim": 16,
            "spring_optimizer": optimizer,
            "hourglass_v2": True,
            "auto_wake": False,
            "t_ramp_steps": 2,
            "t_grace_steps": 20,
            "k_locked_threshold": 0.95,
        }
        cfg_hard = SpringV6Config.preset_mini(hard_lock_experts=True, **common_kw)
        cfg_soft = SpringV6Config.preset_mini(hard_lock_experts=False, **common_kw)
        net_h = SpringV6Network(cfg_hard, seed=20267201)
        net_s = SpringV6Network(cfg_soft, seed=20267201)
        batch, _ = net_h.tokenizer.collate(
            [
                net_h.tokenizer.encode("def fib(n): return n\n"),
                net_h.tokenizer.encode("24 loaves minus 9.\n"),
            ],
            device="cpu",
        )
        # Warm 2 steps so adaptive buffers and anchors are non-zero before locking expert 0
        for _ in range(2):
            net_h.train_chunk(batch)
            net_s.train_chunk(batch)

        moe_h = net_h.blocks[0].moe
        moe_s = net_s.blocks[0].moe
        moe_h.force_lock_experts([0])
        moe_s.force_lock_experts([0])
        woken_h = moe_h.wake_experts(1, net_h._gen)
        woken_s = moe_s.wake_experts(1, net_s._gen)
        assert woken_h == woken_s == [2]
        assert int(moe_h.states[0].item()) == EXPERT_LOCKED
        assert int(moe_h.states[2].item()) == EXPERT_MATURING

        lock_snap_h = _snapshot_expert(moe_h.experts[0])
        lock_proto_h = moe_h.prototypes[0].clone()
        lock_snap_s = _snapshot_expert(moe_s.experts[0])
        mat_snap_h = _snapshot_expert(moe_h.experts[2])

        # Run 10 training steps + 5 cold relaxation steps
        for _ in range(10):
            net_h.train_chunk(batch)
            net_s.train_chunk(batch)
        net_h.relax(steps=5)
        net_s.relax(steps=5)

        # Hard-locked expert 0: bitwise 0.0 across every tensor & prototype
        lock_post_h = _snapshot_expert(moe_h.experts[0])
        for prev_t, cur_t in zip(lock_snap_h, lock_post_h, strict=True):
            assert torch.equal(prev_t, cur_t), f"Drift under hard_lock_experts=True ({optimizer})"
        assert torch.equal(lock_proto_h, moe_h.prototypes[0])

        # Hard-locked expert 0 still contributes actively in forward inference (zeroing it changes output)
        net_h.reset_state(batch_size=2)
        p_with_locked = net_h.forward(batch[:, :-1], mutate_state=False)["probs"].clone()
        w2_saved = moe_h.experts[0].W2.W.clone()
        moe_h.experts[0].W2.W.zero_()
        net_h.reset_state(batch_size=2)
        p_without_locked = net_h.forward(batch[:, :-1], mutate_state=False)["probs"].clone()
        moe_h.experts[0].W2.W.copy_(w2_saved)
        assert float((p_with_locked - p_without_locked).abs().max().item()) > 1e-4

        # Maturing expert 2 learned normally under hard_lock_experts=True
        mat_post_h = _snapshot_expert(moe_h.experts[2])
        assert float((mat_post_h[0] - mat_snap_h[0]).abs().max().item()) > 0.0

        # Negative control: with hard_lock_experts=False, expert 0 weights drifted
        lock_post_s = _snapshot_expert(moe_s.experts[0])
        assert float((lock_post_s[0] - lock_snap_s[0]).abs().max().item()) > 0.0


def test_L7C_03_ortho_wake_keys_and_locked_bonus_routing() -> None:
    """Verify 2-pass MGS `ortho_wake_keys` (`|cos| < 1e-4` across wake, batch, EMA & fallback) & `router_locked_bonus`."""
    cfg = SpringV6Config.preset_mini(
        device="cpu",
        compute_dtype="float32",
        spring_optimizer="factored_rms_mom",
        ortho_wake_keys=True,
        router_locked_bonus=0.06,
        hard_lock_experts=True,
        auto_wake=True,
        n_routed_experts=6,
        init_active_experts=2,
        top_k_experts=1,
        wake_batch_size=2,
        t_ramp_steps=2,
        t_grace_steps=20,
        t_cooldown_steps=0,
    )
    net = SpringV6Network(cfg, seed=20267202)
    moe = net.blocks[0].moe
    d_r = cfg.d_route
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20267203)

    # 1. Edge case: 0 locked experts -> unit norm preserved cleanly
    v_rand = torch.randn((2, d_r), generator=gen, dtype=torch.float32)
    out_none = _orthogonalize_against_locked(v_rand, moe.prototypes, moe.states == EXPERT_LOCKED, cfg.l2_norm_eps)
    assert torch.allclose(out_none.norm(dim=-1), torch.ones(2), atol=1e-5)

    # 2. Mutually correlated locked keys -> manual wake (with out-of-span component) yields |cos| < 1e-4
    base_k = torch.randn((d_r,), generator=gen, dtype=torch.float32)
    base_k = base_k / base_k.norm()
    alt_k = torch.randn((d_r,), generator=gen, dtype=torch.float32)
    alt_k = alt_k / alt_k.norm()
    third_k = torch.randn((d_r,), generator=gen, dtype=torch.float32)
    third_k = third_k / third_k.norm()
    moe.prototypes[0] = base_k
    corr_k = 0.90 * base_k + 0.43589 * alt_k
    moe.prototypes[1] = corr_k / corr_k.norm()
    moe.force_lock_experts([0, 1])

    chosen = moe.wake_experts(1, gen, init_prototype=0.6 * base_k + 0.3 * alt_k + 0.5 * third_k)
    assert chosen == [2]
    p2 = moe.prototypes[2]
    assert abs(float((p2 * moe.prototypes[0]).sum().item())) < 1e-4
    assert abs(float((p2 * moe.prototypes[1]).sum().item())) < 1e-4

    # 3. Collinear / in-span degenerate input (< 1e-3 residual) falls back safely to finite unit vector
    p_collinear = _orthogonalize_against_locked(
        0.8 * base_k + 0.2 * alt_k, moe.prototypes, moe.states == EXPERT_LOCKED, cfg.l2_norm_eps
    )
    assert torch.isfinite(p_collinear).all().item()
    assert abs(float(p_collinear.norm().item()) - 1.0) < 1e-5

    # 4. Subsequent MATURING EMA updates keep orthogonality < 1e-4 (no drift back onto locked keys!)
    batch, _ = net.tokenizer.collate(
        [
            net.tokenizer.encode("Once upon a time, the moon rose quietly over the lake.\n"),
            net.tokenizer.encode("def solve(x): return x * x + 1\n"),
        ],
        device="cpu",
    )
    for _ in range(5):
        net.train_chunk(batch)
    for e_lck in (0, 1):
        cos_lck = abs(float((moe.prototypes[2] * moe.prototypes[e_lck]).sum().item()))
        assert cos_lck < 1e-4, f"MATURING EMA drifted key 2 toward LOCKED key {e_lck}: |cos|={cos_lck:.3e}"

    # 5. Batch auto-wake path orthogonality across simultaneously woken experts (slots 3 and 4)
    moe.states[2] = EXPERT_ACTIVE
    moe.novel_streak.fill_(3)
    moe.cooldown_steps.zero_()
    moe.cos_count.fill_(32)
    moe.cos_mean.fill_(0.95)
    moe.cos_var.fill_(2.25e-4)
    net.e_norm_ema.fill_(0.2)
    net.e_fast_ema.fill_(0.8)
    moe.spring_update(
        {"shared": {"W1": torch.zeros_like(moe.shared_expert.W1.W), "b1": torch.zeros_like(moe.shared_expert.b1.b), "W2": torch.zeros_like(moe.shared_expert.W2.W), "b2": torch.zeros_like(moe.shared_expert.b2.b)},
         "experts": [{"W1": torch.zeros_like(e.W1.W), "b1": torch.zeros_like(e.b1.b), "W2": torch.zeros_like(e.W2.W), "b2": torch.zeros_like(e.b2.b)} for e in moe.experts]},
        {
            "x_m": torch.zeros((1, 2, cfg.d_model)),
            "valid_mask": torch.ones((1, 2), dtype=torch.bool),
            "c_hat": base_k.view(1, 1, d_r).expand(1, 2, d_r).clone(),
            "g_route": torch.zeros((1, 2, 6)),
            "g_total": torch.zeros((1, 2, 6)),
            "best_cos": torch.full((1, 2), 0.1),
            "best_idx": torch.zeros((1, 2), dtype=torch.long),
            "h1_sh": torch.zeros((1, 2, cfg.d_ff)),
            "exp_h1": [torch.zeros((1, 2, cfg.d_ff)) for _ in moe.experts],
        },
        lr=cfg.eta,
        e_norm=torch.tensor(0.8, dtype=torch.float64),
        e_norm_ema=torch.tensor(0.2, dtype=torch.float64),
        e_fast_prev=torch.tensor(0.2, dtype=torch.float64),
        e_fast_ema=torch.tensor(0.8, dtype=torch.float64),
        backbone_plasticity=None,
    )
    assert int(moe.states[3].item()) == EXPERT_MATURING and int(moe.states[4].item()) == EXPERT_MATURING
    assert int(moe.states[5].item()) == EXPERT_DORMANT
    for e_mat in (3, 4):
        for e_lck in (0, 1):
            assert abs(float((moe.prototypes[e_mat] * moe.prototypes[e_lck]).sum().item())) < 1e-4

    # 6. `router_locked_bonus` protects familiar inputs (sim > 0.25) from hijack, without boosting unfamiliar (sim <= 0.25)
    moe.states[:] = torch.tensor(
        [EXPERT_LOCKED, EXPERT_DORMANT, EXPERT_ACTIVE, EXPERT_DORMANT, EXPERT_DORMANT, EXPERT_DORMANT],
        dtype=torch.int8,
    )
    e0 = torch.zeros((d_r,), dtype=torch.float32); e0[0] = 1.0
    e1 = torch.zeros((d_r,), dtype=torch.float32); e1[1] = 1.0
    moe.prototypes[0] = e0  # LOCKED
    moe.prototypes[2] = e1  # ACTIVE competing expert
    moe.b_bal.zero_()
    x_in = torch.zeros((1, 1, cfg.d_model))
    vm = torch.ones((1, 1), dtype=torch.bool)

    # Familiar input: locked sim = 0.50 > 0.25, active sim = 0.53 -> locked wins (0.56 > 0.53)
    e2 = torch.zeros((d_r,), dtype=torch.float32); e2[2] = 1.0
    c_fam = (0.50 * e0 + 0.53 * e1 + (1.0 - 0.50**2 - 0.53**2) ** 0.5 * e2).view(1, 1, d_r)
    _, cache_fam = moe.forward(x_in, c_fam, vm, torch.float32)
    assert float(cache_fam["g_route"][0, 0, 0].item()) == pytest.approx(1.0)  # type: ignore[index]
    assert float(cache_fam["g_route"][0, 0, 2].item()) == 0.0  # type: ignore[index]

    # Unfamiliar input: locked sim = 0.20 <= 0.25, active sim = 0.23 -> NO bonus, active wins!
    c_unfam = (0.20 * e0 + 0.23 * e1 + (1.0 - 0.20**2 - 0.23**2) ** 0.5 * e2).view(1, 1, d_r)
    _, cache_unfam = moe.forward(x_in, c_unfam, vm, torch.float32)
    assert float(cache_unfam["g_route"][0, 0, 2].item()) == pytest.approx(1.0)  # type: ignore[index]
    assert float(cache_unfam["g_route"][0, 0, 0].item()) == 0.0  # type: ignore[index]

    # Same-step lock (slot 2) + graduation (slot 3): slot 3 is orthogonalized against newly locked slot 2
    moe.states[:] = torch.tensor(
        [EXPERT_LOCKED, EXPERT_LOCKED, EXPERT_ACTIVE, EXPERT_MATURING, EXPERT_DORMANT, EXPERT_DORMANT],
        dtype=torch.int8,
    )
    moe.prototypes[2] = e1
    moe.prototypes[3] = (0.6 * e1 + 0.8 * e2)
    moe.tau[3] = cfg.t_grace_steps
    moe.proto_steps[3] = 5
    for m in (moe.experts[2].W1, moe.experts[2].W2):
        m.K.fill_(0.95)
    moe.spring_update(
        {"shared": {"W1": torch.zeros_like(moe.shared_expert.W1.W), "b1": torch.zeros_like(moe.shared_expert.b1.b), "W2": torch.zeros_like(moe.shared_expert.W2.W), "b2": torch.zeros_like(moe.shared_expert.b2.b)},
         "experts": [{"W1": torch.zeros_like(e.W1.W), "b1": torch.zeros_like(e.b1.b), "W2": torch.zeros_like(e.W2.W), "b2": torch.zeros_like(e.b2.b)} for e in moe.experts]},
        {
            "x_m": torch.zeros((1, 2, cfg.d_model)),
            "valid_mask": torch.ones((1, 2), dtype=torch.bool),
            "c_hat": (0.6 * e1 + 0.8 * e2).view(1, 1, d_r).expand(1, 2, d_r).clone(),
            "g_route": torch.zeros((1, 2, 6)),
            "g_total": torch.zeros((1, 2, 6)),
            "best_cos": torch.full((1, 2), 0.5),
            "best_idx": torch.full((1, 2), 2, dtype=torch.long),
            "h1_sh": torch.zeros((1, 2, cfg.d_ff)),
            "exp_h1": [torch.zeros((1, 2, cfg.d_ff)) for _ in moe.experts],
        },
        lr=cfg.eta,
        e_norm=torch.tensor(0.2, dtype=torch.float64),
        e_norm_ema=torch.tensor(0.2, dtype=torch.float64),
        e_fast_prev=torch.tensor(0.2, dtype=torch.float64),
        e_fast_ema=torch.tensor(0.2, dtype=torch.float64),
        backbone_plasticity=None,
    )
    assert int(moe.states[2].item()) == EXPERT_LOCKED and int(moe.states[3].item()) == EXPERT_ACTIVE
    assert abs(float((moe.prototypes[3] * moe.prototypes[2]).sum().item())) < 1e-4


def test_L7C_04_backbone_floor_checkpoint_and_ast_guard(tmp_path: Path) -> None:
    """Verify `backbone_floor_mult`, atomic `.npz` roundtrip (`0.0`), Hot-Plug (`0.0`), Dual AST Guard & Colab 11-12."""
    cfg_lo = SpringV6Config.preset_mini(
        device="cpu", compute_dtype="float32", hourglass_v2=True, spring_optimizer="factored_rms_mom",
        backbone_eta_mult=0.35, backbone_k_shield_power=0.5, backbone_floor_mult=0.01,
        hard_lock_experts=True, ortho_wake_keys=True, router_locked_bonus=0.06,
    )
    cfg_hi = SpringV6Config.preset_mini(
        device="cpu", compute_dtype="float32", hourglass_v2=True, spring_optimizer="factored_rms_mom",
        backbone_eta_mult=0.35, backbone_k_shield_power=0.5, backbone_floor_mult=0.12,
        hard_lock_experts=True, ortho_wake_keys=True, router_locked_bonus=0.06,
    )
    net_lo = SpringV6Network(cfg_lo, seed=20267204)
    net_hi = SpringV6Network(cfg_hi, seed=20267204)
    for net in (net_lo, net_hi):
        for m in (
            net.encoder.W_up, net.encoder.W_loc_proj, net.encoder.W_loc_head,
            net.encoder.backbone.emb, net.encoder.backbone.conv_w, net.encoder.backbone.W_u, net.encoder.backbone.W_g,
            net.decoder.W_out, net.decoder.W_x, net.decoder.W_c,
            net.decoder.backbone.emb, net.decoder.backbone.conv_w, net.decoder.backbone.W_u, net.decoder.backbone.W_g,
        ):
            m.K.fill_(0.95)
        assert net.decoder.v2_W_c_in is not None and net.decoder.v2_W_val is not None
        assert net.decoder.v2_W_gate is not None and net.decoder.v2_W_proj is not None
        for m in (net.decoder.v2_W_c_in, net.decoder.v2_W_val, net.decoder.v2_W_gate, net.decoder.v2_W_proj):
            m.K.fill_(0.95)
        for blk in net.blocks:
            for m in (
                blk.gd.W_q, blk.gd.W_k, blk.gd.W_u, blk.gd.W_o, blk.gd.W_gamma, blk.gd.W_beta, blk.gd.conv_w,
                blk.moe.shared_expert.W1, blk.moe.shared_expert.W2,
            ):
                m.K.fill_(0.95)

    ps_lo = net_lo._backbone_plasticity_scale()
    ps_hi = net_hi._backbone_plasticity_scale()
    assert ps_lo is not None and ps_hi is not None
    assert float(ps_lo.item()) == pytest.approx(0.01)
    assert float(ps_hi.item()) == pytest.approx(0.12)

    # Also verify Hot-Plug (+2) == 0.0 and atomic `.npz` roundtrip == 0.0 (forward + post-step)
    batch, _ = net_hi.tokenizer.collate(
        [
            net_hi.tokenizer.encode("def add(a, b): return a + b\n"),
            net_hi.tokenizer.encode("The sky turned amber over the hills.\n"),
        ],
        device="cpu",
    )
    net_hi.blocks[0].moe.force_lock_experts([0])
    net_hi.train_chunk(batch)
    net_hi.reset_state(batch_size=2)
    p_pre = net_hi.forward(batch[:, :-1], mutate_state=False)["probs"].clone()
    net_hi.add_dormant_experts(2)
    net_hi.reset_state(batch_size=2)
    p_post = net_hi.forward(batch[:, :-1], mutate_state=False)["probs"].clone()
    assert float((p_post - p_pre).abs().max().item()) == 0.0

    ckpt = tmp_path / "v7c_rt.npz"
    net_hi.save_checkpoint(ckpt)
    net_rt = SpringV6Network.load_checkpoint(ckpt, device="cpu", compute_dtype="float32")
    assert net_rt.config.hard_lock_experts is True
    assert net_rt.config.ortho_wake_keys is True
    assert net_rt.config.router_locked_bonus == pytest.approx(0.06)
    assert net_rt.config.backbone_floor_mult == pytest.approx(0.12)
    net_hi.reset_state(batch_size=2)
    net_rt.reset_state(batch_size=2)
    assert float(
        (net_rt.forward(batch[:, :-1], mutate_state=False)["probs"] - net_hi.forward(batch[:, :-1], mutate_state=False)["probs"])
        .abs().max().item()
    ) == 0.0
    r1 = net_hi.train_chunk(batch)
    r2 = net_rt.train_chunk(batch)
    assert float((r1.ce_loss - r2.ce_loss).abs().item()) == 0.0

    # Legacy v7b checkpoint missing all 4 v7c config keys loads cleanly with opt-in defaults
    import numpy as np
    cfg_old = SpringV6Config.preset_mini(device="cpu", compute_dtype="float32", hourglass_v2=True)
    net_old = SpringV6Network(cfg_old, seed=20267205)
    ckpt_old = tmp_path / "v7b_legacy.npz"
    net_old.save_checkpoint(ckpt_old)
    with np.load(ckpt_old, allow_pickle=False) as raw_old:
        old_arrays = {k: raw_old[k] for k in raw_old.files}
    meta_old = json.loads(old_arrays["metadata_utf8"].tobytes().decode("utf-8"))
    for k_drop in ("hard_lock_experts", "ortho_wake_keys", "router_locked_bonus", "backbone_floor_mult"):
        meta_old["config"].pop(k_drop, None)
    old_arrays["metadata_utf8"] = np.frombuffer(json.dumps(meta_old, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    np.savez(ckpt_old, **old_arrays)
    net_old_rt = SpringV6Network.load_checkpoint(ckpt_old, device="cpu", compute_dtype="float32")
    assert net_old_rt.config.hard_lock_experts is False
    assert net_old_rt.config.ortho_wake_keys is False
    assert net_old_rt.config.router_locked_bonus == pytest.approx(0.0)
    assert net_old_rt.config.backbone_floor_mult == pytest.approx(0.01)

    # Dual AST Guard across ALL 8 files in src/spring_cell/v6/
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
        "_orthogonalize_against_locked",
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
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in hot_methods:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr in forbidden_sync:
                        raise AssertionError(
                            f"Forbidden host sync `.{sub.attr}()` in `{node.name}` ({path.name}:{sub.lineno})"
                        )

    # Validate Colab notebook Cells 11 and 12
    nb = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "experiments/configs/smoke_1m_v7c.yaml" in all_src
    assert "{DRIVE_RUNS}/smoke_1m_v7c" in all_src
    assert "{DRIVE_RUNS}/smoke_1m_v7b/metrics.json" in all_src
    assert "experiments/configs/scale_10m_v7c.yaml" in all_src
    assert "{DRIVE_RUNS}/scale_10m_v7c" in all_src
    assert "{DRIVE_RUNS}/comparison_10m_v7c_vs_transformer.json" in all_src

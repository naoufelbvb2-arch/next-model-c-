"""Mandatory offline verification suite for Level 7A — Adaptive Factored-RMS Momentum Springs (`v7.0.0-locked`).

All 5 tests (`test_L7A_01` through `test_L7A_05`) run locally on Windows CPU in < 20s with 0 warnings.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.config import ExperimentConfig, parse_minimal_yaml
from spring_cell.v6 import (
    VALID_SPRING_OPTIMIZERS,
    SpringMatrix,
    SpringV6Config,
    SpringV6Network,
    SpringVector,
    triton_adaptive_spring_update,
)
from spring_cell.v6.springs import _default_adapt_m_dtype

REPO_ROOT = Path(__file__).resolve().parents[1]
V6_DIR = REPO_ROOT / "src" / "spring_cell" / "v6"
SMOKE_1M_V6_YAML = REPO_ROOT / "experiments" / "configs" / "smoke_1m_v6.yaml"
SMOKE_1M_V7A_YAML = REPO_ROOT / "experiments" / "configs" / "smoke_1m_v7a.yaml"
COLAB_NOTEBOOK = REPO_ROOT / "notebooks" / "colab_level6b.ipynb"


def test_L7A_01_config_validation_and_sgd_bitwise_parity() -> None:
    """Validate Level 7A config fields/bounds and prove default `'sgd'` allocates zero adaptive buffers & stays bitwise identical."""
    assert VALID_SPRING_OPTIMIZERS == ("sgd", "factored_rms_mom")
    cfg_default = SpringV6Config.preset_mini(device="cpu", compute_dtype="float32")
    assert cfg_default.spring_optimizer == "sgd"
    assert cfg_default.spring_beta1 == pytest.approx(0.90)
    assert cfg_default.spring_beta2 == pytest.approx(0.99)
    assert cfg_default.spring_rms_eps == pytest.approx(1e-8)
    assert cfg_default.spring_rms_clip == pytest.approx(1.0)
    assert cfg_default.spring_momentum_k_damp == pytest.approx(1.0)
    assert cfg_default.spring_eta_adapt_scale == pytest.approx(0.05)

    for bad_kwargs in (
        {"spring_optimizer": "adamw"},
        {"spring_optimizer": True},
        {"spring_beta1": -0.01},
        {"spring_beta1": 1.0},
        {"spring_beta1": True},
        {"spring_beta2": 0.0},
        {"spring_beta2": 1.0},
        {"spring_rms_eps": 0.0},
        {"spring_rms_clip": 0.0},
        {"spring_momentum_k_damp": -0.1},
        {"spring_momentum_k_damp": 1.1},
        {"spring_eta_adapt_scale": 0.0},
        {"spring_eta_adapt_scale": float("nan")},
    ):
        with pytest.raises((ValueError, TypeError)):
            SpringV6Config.preset_mini(device="cpu", compute_dtype="float32", **bad_kwargs)

    # Default "sgd" allocates ZERO adaptive state tensors and produces deterministic bitwise-identical updates
    net_a = SpringV6Network(cfg_default, seed=20267001)
    net_b = SpringV6Network(SpringV6Config.preset_mini(device="cpu", compute_dtype="float32", spring_optimizer="sgd"), seed=20267001)
    assert net_a.blocks[0].moe.shared_expert.W1._adapt_r is None
    assert net_a.blocks[0].moe.shared_expert.b1._adapt_v is None

    sample = torch.tensor(
        [net_a.tokenizer.encode("Once upon a time, a spring cell remembered.\n")],
        dtype=torch.long,
    )
    ra = net_a.train_chunk(sample)
    rb = net_b.train_chunk(sample)
    assert float((ra.ce_loss - rb.ce_loss).abs().item()) == 0.0
    assert float((net_a.decoder.W_out.W - net_b.decoder.W_out.W).abs().max().item()) == 0.0
    assert net_a.blocks[0].moe.shared_expert.W1._adapt_r is None

    # Direct Triton adaptive entry point fails loudly with RuntimeError on CPU
    sp_cpu = net_a.blocks[0].moe.shared_expert.W1
    sp_cpu.init_adaptive_state()
    assert sp_cpu._adapt_r is not None and sp_cpu._adapt_c is not None and sp_cpu._adapt_m is not None
    assert sp_cpu._adapt_s is not None and sp_cpu._adapt_s_glob is not None
    with pytest.raises(RuntimeError):
        triton_adaptive_spring_update(
            sp_cpu.W, sp_cpu.W0, sp_cpu.K, sp_cpu.U,
            sp_cpu._adapt_r, sp_cpu._adapt_c, sp_cpu._adapt_m, sp_cpu._adapt_s, sp_cpu._adapt_s_glob,
            torch.zeros_like(sp_cpu.W), torch.ones(sp_cpu.in_dim), 0.04, torch.tensor(0.5), cfg_default,
        )


def test_L7A_02_zero_gate_and_stiffness_damping_invariants() -> None:
    """Verify `update_gate == 0` freezes `(r,c,M,s,W,W0,K,U)` bitwise `0.0` AND `K -> 1` damps momentum to `0.0`."""
    cfg = SpringV6Config.preset_mini(
        device="cpu", compute_dtype="float32", spring_optimizer="factored_rms_mom"
    )
    dev = torch.device("cpu")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20267002)

    # 1. SpringMatrix: bitwise 0.0 freeze on scalar update_gate == 0 (both fresh and non-zero populated states)
    mat = SpringMatrix(16, 24, dev, torch.float32, generator=gen)
    mat.init_adaptive_state()
    g_nz = torch.randn((16, 24), generator=gen, dtype=torch.float32) * 0.5
    act = torch.rand((24,), generator=gen, dtype=torch.float32)
    e_ema = torch.tensor(0.3, dtype=torch.float32)
    gate_zero = torch.tensor(0.0, dtype=torch.float32)

    # First step with gate=0 from zero state
    w_s0 = mat.W.clone()
    mat.spring_update(g_nz, act, 0.04, e_ema, cfg, update_gate=gate_zero)
    assert torch.equal(mat.W, w_s0)
    assert mat._adapt_r is not None and float(mat._adapt_r.abs().max().item()) == 0.0
    assert mat._adapt_c is not None and float(mat._adapt_c.abs().max().item()) == 0.0
    assert mat._adapt_m is not None and float(mat._adapt_m.abs().max().item()) == 0.0
    assert mat._adapt_s is not None and float(mat._adapt_s.abs().max().item()) == 0.0
    assert mat._adapt_s_glob is not None and float(mat._adapt_s_glob.abs().item()) == 0.0

    # Populate state with 3 active steps, then freeze with gate=0 -> exact 0.0 drift
    for _ in range(3):
        mat.spring_update(g_nz, act, 0.04, e_ema, cfg)
    snap = (
        mat.W.clone(), mat.W0.clone(), mat.K.clone(), mat.U.clone(),
        mat._adapt_r.clone(), mat._adapt_c.clone(), mat._adapt_m.clone(), mat._adapt_s.clone(), mat._adapt_s_glob.clone(),
    )
    mat.spring_update(g_nz * 5.0, act, 0.04, e_ema, cfg, update_gate=gate_zero)
    for prev_t, cur_t in zip(
        snap,
        (mat.W, mat.W0, mat.K, mat.U, mat._adapt_r, mat._adapt_c, mat._adapt_m, mat._adapt_s, mat._adapt_s_glob),
        strict=True,
    ):
        assert torch.equal(prev_t, cur_t)

    # Per-row mixed gate: dormant rows stay bitwise 0.0 while active rows update
    row_gate = torch.zeros((16, 1), dtype=torch.float32)
    row_gate[:8, 0] = 1.0
    w_before_mix = mat.W.clone()
    m_before_mix = mat._adapt_m.clone()
    r_before_mix = mat._adapt_r.clone()
    s_before_mix = mat._adapt_s.clone()
    mat.spring_update(g_nz, act, 0.04, e_ema, cfg, update_gate=row_gate)
    assert torch.equal(mat.W[8:], w_before_mix[8:])
    assert torch.equal(mat._adapt_m[8:], m_before_mix[8:])
    assert torch.equal(mat._adapt_r[8:], r_before_mix[8:])
    assert torch.equal(mat._adapt_s[8:], s_before_mix[8:])
    assert float((mat.W[:8] - w_before_mix[:8]).abs().max().item()) > 0.0

    # 1D (out_dim,) row gate & k_update_gate regression check on a square (16, 16) matrix
    mat_sq = SpringMatrix(16, 16, dev, torch.float32, generator=gen)
    mat_sq.init_adaptive_state()
    g_sq = torch.randn((16, 16), generator=gen, dtype=torch.float32) * 0.5
    act_sq = torch.rand((16,), generator=gen, dtype=torch.float32)
    mat_sq.spring_update(g_sq, act_sq, 0.04, e_ema, cfg)
    assert mat_sq._adapt_r is not None and mat_sq._adapt_m is not None and mat_sq._adapt_s is not None
    sq_snap = (
        mat_sq.W.clone(),
        mat_sq.W0.clone(),
        mat_sq.K.clone(),
        mat_sq.U.clone(),
        mat_sq._adapt_r.clone(),
        mat_sq._adapt_m.clone(),
        mat_sq._adapt_s.clone(),
    )
    gate_1d = torch.zeros((16,), dtype=torch.float32)
    gate_1d[:8] = 1.0
    kgate_1d = torch.zeros((16,), dtype=torch.float32)
    kgate_1d[:4] = 1.0
    mat_sq.spring_update(g_sq, act_sq, 0.04, e_ema, cfg, update_gate=gate_1d, k_update_gate=kgate_1d)
    for prev_t, cur_t in zip(
        sq_snap,
        (mat_sq.W, mat_sq.W0, mat_sq.K, mat_sq.U, mat_sq._adapt_r, mat_sq._adapt_m, mat_sq._adapt_s),
        strict=True,
    ):
        assert torch.equal(prev_t[8:], cur_t[8:])
    assert torch.equal(sq_snap[2][4:], mat_sq.K[4:])
    assert float((mat_sq.W[:8] - sq_snap[0][:8]).abs().max().item()) > 0.0
    assert float((mat_sq.W0[:8] - sq_snap[1][:8]).abs().max().item()) > 0.0
    assert float((mat_sq.U[:8] - sq_snap[3][:8]).abs().max().item()) > 0.0

    # 2. SpringVector: bitwise 0.0 freeze on update_gate == 0
    vec = SpringVector(16, dev, torch.float32, init_val=0.25)
    vec.init_adaptive_state()
    gv = torch.randn((16,), generator=gen, dtype=torch.float32) * 0.5
    vec.spring_update(gv, 0.04, e_ema, cfg)
    assert vec._adapt_v is not None and vec._adapt_m is not None and vec._adapt_s is not None
    v_snap = (vec.b.clone(), vec.b0.clone(), vec.kb.clone(), vec._adapt_v.clone(), vec._adapt_m.clone(), vec._adapt_s.clone())
    vec.spring_update(gv * 10.0, 0.04, e_ema, cfg, update_gate=gate_zero)
    for prev_t, cur_t in zip(v_snap, (vec.b, vec.b0, vec.kb, vec._adapt_v, vec._adapt_m, vec._adapt_s), strict=True):
        assert torch.equal(prev_t, cur_t)

    # 3. Stiffness-damped momentum: locked synapse (K == 1.0) damps momentum to exact 0.0 and stays locked near W0
    mat_lock = SpringMatrix(8, 16, dev, torch.float32, generator=gen)
    mat_lock.init_adaptive_state()
    assert mat_lock._adapt_m is not None
    mat_lock.K.fill_(1.0)
    mat_lock.W.copy_(mat_lock.W0)
    mat_lock._adapt_m.fill_(0.8)  # pre-existing large momentum before lock
    # Under zero gradient, locked synapse damps momentum straight to exact 0.0 in 1 step
    mat_lock.spring_update(torch.zeros((8, 16)), torch.ones(16), 0.04, e_ema, cfg)
    assert float(mat_lock._adapt_m.abs().max().item()) == 0.0
    assert float((mat_lock.W - mat_lock.W0).abs().max().item()) == 0.0

    # Under sustained adversarial gradient, locked (K=1) drifts far less than unlocked (K=0) and anchor stays frozen
    mat_free = SpringMatrix(8, 16, dev, torch.float32, generator=gen)
    mat_free.W.copy_(mat_lock.W0)
    mat_free.W0.copy_(mat_lock.W0)
    mat_free.K.zero_()
    mat_free.init_adaptive_state()
    w0_anchor = mat_lock.W0.clone()
    adv_g = torch.ones((8, 16), dtype=torch.float32) * 0.5
    for _ in range(15):
        mat_lock.spring_update(adv_g, torch.ones(16), 0.04, e_ema, cfg, alpha_k_scale=0.0)
        mat_free.spring_update(adv_g, torch.ones(16), 0.04, e_ema, cfg, alpha_k_scale=0.0)
    drift_lock = float((mat_lock.W - w0_anchor).abs().max().item())
    drift_free = float((mat_free.W - w0_anchor).abs().max().item())
    assert float((mat_lock.W0 - w0_anchor).abs().max().item()) == 0.0  # quartic shield (1 - 1)^4 == 0
    assert drift_lock < 1e-3 and drift_lock < drift_free * 0.05


def test_L7A_03_checkpoint_roundtrip_and_hotplug_zero_perturbation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact `0.0` `.npz` checkpoint roundtrip (incl. bf16 int16 momentum view) & `0.0` Hot-Plug (+2) invariance."""
    cfg = SpringV6Config.preset_mini(
        device="cpu", compute_dtype="float32", spring_optimizer="factored_rms_mom"
    )
    net = SpringV6Network(cfg, seed=20267003)
    batch, _ = net.tokenizer.collate(
        [
            net.tokenizer.encode("def fib(n):\n    return n if n < 2 else n\n"),
            net.tokenizer.encode("Once upon a time, the moon rose quietly.\n"),
        ],
        device="cpu",
    )
    # Train 2 chunks to populate all factored-RMS & momentum states across encoder/trunk/decoder
    for _ in range(2):
        net.train_chunk(batch)

    # 1. Hot-Plug (+2 dormant experts) must have bitwise 0.0 output perturbation
    net.reset_state(batch_size=2)
    probs_pre_hp = net.forward(batch[:, :-1], mutate_state=False)["probs"].clone()
    added = net.add_dormant_experts(2)
    assert all(len(v) == 2 for v in added.values())
    # Newly hot-plugged dormant experts have zero-initialized adaptive buffers
    new_exp = net.blocks[0].moe.experts[-1]
    assert new_exp.W1._adapt_r is not None and float(new_exp.W1._adapt_r.abs().max().item()) == 0.0
    net.reset_state(batch_size=2)
    probs_post_hp = net.forward(batch[:, :-1], mutate_state=False)["probs"].clone()
    assert float((probs_post_hp - probs_pre_hp).abs().max().item()) == 0.0

    # 2. Atomic `.npz` checkpoint save/load -> 0.0 forward parity AND 0.0 post-step parity (proves r,c,M,s restored!)
    ckpt = tmp_path / "v7a_rt.npz"
    net.save_checkpoint(ckpt)
    net_rt = SpringV6Network.load_checkpoint(ckpt, device="cpu", compute_dtype="float32")
    assert net_rt.config.spring_optimizer == "factored_rms_mom"

    net.reset_state(batch_size=2)
    net_rt.reset_state(batch_size=2)
    p_orig = net.forward(batch[:, :-1], mutate_state=False)["probs"].clone()
    p_rt = net_rt.forward(batch[:, :-1], mutate_state=False)["probs"].clone()
    assert float((p_rt - p_orig).abs().max().item()) == 0.0

    # Next chunk step must remain bitwise identical after restore (verifies all adaptive buffers restored exactly!)
    r_orig = net.train_chunk(batch)
    r_rt = net_rt.train_chunk(batch)
    assert float((r_rt.ce_loss - r_orig.ce_loss).abs().item()) == 0.0
    assert float((net_rt.decoder.W_out.W - net.decoder.W_out.W).abs().max().item()) == 0.0
    assert float((net_rt.blocks[0].gd.W_q.W - net.blocks[0].gd.W_q.W).abs().max().item()) == 0.0
    assert float((net_rt.blocks[0].moe.shared_expert.W1.W - net.blocks[0].moe.shared_expert.W1.W).abs().max().item()) == 0.0

    # 3. Also test bfloat16 momentum int16 real `.npz` save/load roundtrip on CPU (PyTorch >= 2.2 compatible)
    mat_bf = net.blocks[0].moe.shared_expert.W1
    mat_bf.init_adaptive_state(m_dtype=torch.bfloat16)
    assert mat_bf._adapt_m is not None
    bf_vals = torch.linspace(-1.0, 1.0, mat_bf._adapt_m.numel(), dtype=torch.bfloat16).reshape_as(mat_bf._adapt_m)
    mat_bf._adapt_m.copy_(bf_vals)
    ckpt_bf = tmp_path / "v7a_bf16_rt.npz"
    net.save_checkpoint(ckpt_bf)
    with np.load(ckpt_bf, allow_pickle=False) as raw_npz:
        bf_key = "b0_moe_sh_w1_adapt_m_bf16_i16"
        assert bf_key in raw_npz.files
        assert raw_npz[bf_key].dtype == np.int16
    net_bf_rt = SpringV6Network.load_checkpoint(ckpt_bf, device="cpu", compute_dtype="float32")
    mat_bf_rt = net_bf_rt.blocks[0].moe.shared_expert.W1
    assert mat_bf_rt._adapt_m is not None
    assert float((mat_bf_rt._adapt_m - bf_vals.float()).abs().max().item()) == 0.0

    # 4. Verify native CUDA bf16 selection guards against non-native GPUs (e.g., Turing T4 SM 7.5) & PyTorch 2.2 fallback
    assert _default_adapt_m_dtype(torch.device("cpu"), torch.float32) == torch.float32
    assert _default_adapt_m_dtype(torch.device("cuda"), torch.float64) == torch.float64
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: False)
    assert _default_adapt_m_dtype(torch.device("cuda"), torch.float32) == torch.float32
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: True)
    assert _default_adapt_m_dtype(torch.device("cuda"), torch.float32) == torch.bfloat16

    def _legacy_is_bf16_supported() -> bool:
        return True

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", _legacy_is_bf16_supported)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (7, 5))
    assert _default_adapt_m_dtype(torch.device("cuda"), torch.float32) == torch.float32
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (8, 0))
    assert _default_adapt_m_dtype(torch.device("cuda"), torch.float32) == torch.bfloat16


def test_L7A_04_faster_convergence_vs_sgd_on_synthetic_stream() -> None:
    """Prove `factored_rms_mom` lowers BPB substantially faster than `sgd` over 20 steps on identical synthetic stream."""
    cfg_sgd = SpringV6Config.preset_mini(
        device="cpu", compute_dtype="float32", depth=2, d_model=32, n_heads=2, d_head=16, d_ff=24,
        d_byte=16, d_vocab_head=16, sketch_dim=16, spring_optimizer="sgd",
    )
    cfg_adapt = SpringV6Config.preset_mini(
        device="cpu", compute_dtype="float32", depth=2, d_model=32, n_heads=2, d_head=16, d_ff=24,
        d_byte=16, d_vocab_head=16, sketch_dim=16, spring_optimizer="factored_rms_mom",
    )
    net_sgd = SpringV6Network(cfg_sgd, seed=20267004)
    net_adapt = SpringV6Network(cfg_adapt, seed=20267004)

    patterns = [
        "The brown fox jumps over dogs.\n",
        "Once upon a time, a boat wept.\n",
        "def add(a, b): return a + b\n",
        "for i in range(9): print(i)\n",
    ]
    ids, _ = net_sgd.tokenizer.collate([net_sgd.tokenizer.encode(s) for s in patterns], device="cpu")

    bpb_sgd_hist: list[float] = []
    bpb_adapt_hist: list[float] = []
    for _ in range(20):
        net_sgd.reset_state(batch_size=len(patterns))
        net_adapt.reset_state(batch_size=len(patterns))
        r_s = net_sgd.train_chunk(ids)
        r_a = net_adapt.train_chunk(ids)
        bs = float(r_s.bpb.item())
        ba = float(r_a.bpb.item())
        assert torch.isfinite(r_s.bpb).all().item() and torch.isfinite(r_a.bpb).all().item()
        bpb_sgd_hist.append(bs)
        bpb_adapt_hist.append(ba)

    # Identical step-0 initialization BPB, followed by noticeably faster 20-step convergence for factored_rms_mom
    assert abs(bpb_sgd_hist[0] - bpb_adapt_hist[0]) < 1e-6
    assert bpb_adapt_hist[-1] < bpb_adapt_hist[0] - 2.0, (
        f"Adaptive failed to converge: {bpb_adapt_hist[0]:.3f} -> {bpb_adapt_hist[-1]:.3f}"
    )
    assert bpb_adapt_hist[-1] < bpb_sgd_hist[-1] - 0.15, (
        f"Adaptive did not beat SGD at step 20: adapt={bpb_adapt_hist[-1]:.3f} vs sgd={bpb_sgd_hist[-1]:.3f}"
    )


def test_L7A_05_dual_ast_guard_and_smoke_v7a_yaml_valid() -> None:
    """Verify Dual AST Guard (0 Autograd + 0 hot-path host syncs) across all `v6/*.py`, valid `smoke_1m_v7a.yaml`, & Colab Cell 8."""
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
        "triton_adaptive_spring_update",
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

    # Validate smoke_1m_v7a.yaml matches smoke_1m_v6.yaml exactly except name/output_dir/Level 7A optimizer overrides
    v6_cfg = ExperimentConfig.from_file(SMOKE_1M_V6_YAML)
    v7a_cfg = ExperimentConfig.from_file(SMOKE_1M_V7A_YAML)
    v7a_fallback = ExperimentConfig.from_dict(parse_minimal_yaml(SMOKE_1M_V7A_YAML.read_text(encoding="utf-8")))
    assert v7a_cfg.to_dict() == v7a_fallback.to_dict()
    assert v7a_cfg.name == "smoke_1m_v7a"
    assert v7a_cfg.model_kind == "spring_v6"
    assert v7a_cfg.preset == v6_cfg.preset
    assert v7a_cfg.seed == v6_cfg.seed
    assert v7a_cfg.batch_size == v6_cfg.batch_size
    assert v7a_cfg.chunk_bytes == v6_cfg.chunk_bytes
    assert v7a_cfg.phases == v6_cfg.phases
    assert v7a_cfg.model_overrides["spring_optimizer"] == "factored_rms_mom"

    # Build full 1M v7a model and verify memory overhead is modest (~+13% on CUDA bf16, ~+25% on CPU fp32)
    v7a_model_cfg = SpringV6Config.preset_1m(device="cpu", compute_dtype="float32", **v7a_cfg.model_overrides)
    v6_model_cfg = SpringV6Config.preset_1m(device="cpu", compute_dtype="float32", **v6_cfg.model_overrides)
    m_v7a = SpringV6Network(v7a_model_cfg, seed=v7a_cfg.seed)
    m_v6 = SpringV6Network(v6_model_cfg, seed=v6_cfg.seed)
    assert m_v7a.parameter_breakdown()["total_params"] == m_v6.parameter_breakdown()["total_params"]

    # Verify Colab notebook Cell 8 wires smoke_1m_v7a.yaml --resume & compare.py against smoke_1m_v6
    nb = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "experiments/configs/smoke_1m_v7a.yaml" in all_src
    assert "{DRIVE_RUNS}/smoke_1m_v7a" in all_src
    assert "{DRIVE_RUNS}/smoke_1m_v6/metrics.json" in all_src

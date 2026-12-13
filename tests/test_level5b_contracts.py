"""Contract, validation, vertical isolation, selective-gate, Hot-Plug, and checkpoint tests (Level 5B, v5.2.1-locked)."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from spring_cell.deep_selective_config import (
    DEFAULT_ALPHA_INIT_BANK,
    DeepSelectiveConfig,
    logit_scalar,
)
from spring_cell.deep_selective_network import (
    DEEP_CHECKPOINT_SCHEMA_VERSION,
    DeepSelectiveNetwork,
)
from spring_cell.language_config import LanguageSpringConfig
from spring_cell.language_vocab import EOS_TOKEN, LanguageVocab


def _mini_vocab() -> LanguageVocab:
    return LanguageVocab.from_corpus(
        [["<RECALL>", "<OVERWRITE>", "<BIND>", "A", "B", "C", "D", "f0", "f1", "?", "set", "get", "var", "same", "next", "run", EOS_TOKEN]]
    )


def test_deep_selective_config_defaults_immutability_and_serialization() -> None:
    """DeepSelectiveConfig sets v5.2.1 defaults, is frozen, and round-trips JSON cleanly."""
    cfg = DeepSelectiveConfig()
    assert isinstance(cfg, LanguageSpringConfig)
    assert cfg.depth == 3
    assert math.isclose(cfg.alpha_res, 1.0 / math.sqrt(3.0), abs_tol=1e-15)
    assert cfg.g_tok == 1.2
    assert cfg.sigma_g == 0.25
    assert cfg.gate_lr_mult == 30.0
    assert cfg.upper_w_gain == 2.5
    assert cfg.eta_act == 0.12
    assert cfg.eta_mat == 0.15
    assert cfg.alpha_init_bank == (0.30, 0.15, 0.08, 0.04)
    assert cfg.alpha_init_bank == DEFAULT_ALPHA_INIT_BANK
    assert cfg.use_selective_gate is True
    assert cfg.top_k == 12
    assert cfg.b_wake == 12
    assert cfg.t_grace == 1600
    assert cfg.t_cooldown == 1600
    assert cfg.gamma_onset == 0.60
    assert cfg.sim_threshold == 0.30
    assert cfg.freeze_output_bias is True

    reloaded = DeepSelectiveConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert reloaded == cfg

    with pytest.raises(FrozenInstanceError):
        cfg.depth = 4  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"depth": 0},
        {"depth": -1},
        {"depth": True},
        {"sigma_g": 0.0},
        {"sigma_g": -0.1},
        {"sigma_g": float("nan")},
        {"sigma_g": True},
        {"gate_lr_mult": 0.0},
        {"gate_lr_mult": -5.0},
        {"gate_lr_mult": float("nan")},
        {"gate_lr_mult": True},
        {"upper_w_gain": 0.0},
        {"upper_w_gain": -1.0},
        {"upper_w_gain": float("inf")},
        {"upper_w_gain": False},
        {"use_selective_gate": 1},
        {"alpha_init_bank": ()},
        {"alpha_init_bank": (0.0, 0.5)},
        {"alpha_init_bank": (0.5, 1.0)},
        {"alpha_init_bank": (float("nan"),)},
        {"alpha_init_bank": (True,)},
        {"alpha_init_bank": [0.5]},
    ],
)
def test_deep_selective_config_rejects_invalid_bounds(kwargs: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        DeepSelectiveConfig(**kwargs)  # type: ignore[arg-type]


def test_deep_selective_init_scales_and_cyclic_gate_bias_anchor() -> None:
    """Dense mode (top_k=None): Layer 1 uses g_tok/sigma_g, layers l>=2 use 1/sqrt(N_act_in), c == c0 == logit(alpha_0), DORMANT == 0."""
    vocab = _mini_vocab()
    cfg = DeepSelectiveConfig(depth=3, top_k=None, freeze_output_bias=False, g_tok=1.2, sigma_g=0.25, auto_wake=False)
    net = DeepSelectiveNetwork(vocab, n_columns=240, init_active_columns=160, config=cfg, seed=5101)

    l0 = net.layers[0]
    assert abs(float(np.std(l0.W[:160])) - 1.2) < 0.06
    assert abs(float(np.std(l0.G[:160])) - 0.25) < 0.02
    assert np.array_equal(l0.W[160:], np.zeros((80, vocab.size), dtype=np.float64))
    assert np.array_equal(l0.G[160:], np.zeros((80, vocab.size), dtype=np.float64))

    for l_idx in (1, 2):
        lay = net.layers[l_idx]
        expected_w = cfg.upper_w_gain / math.sqrt(160.0)
        expected_g = 0.25 / math.sqrt(160.0)
        assert abs(float(np.std(lay.W[:160, :160])) - expected_w) < 0.02
        assert abs(float(np.std(lay.G[:160, :160])) - expected_g) < 0.005
        assert np.array_equal(lay.W[160:, :], np.zeros((80, 240), dtype=np.float64))
        assert np.array_equal(lay.W[:, 160:], np.zeros((240, 80), dtype=np.float64))
        assert np.array_equal(lay.G[160:, :], np.zeros((80, 240), dtype=np.float64))
        assert np.array_equal(lay.G[:, 160:], np.zeros((240, 80), dtype=np.float64))

    expected_c0 = np.array(
        [logit_scalar(DEFAULT_ALPHA_INIT_BANK[j % 4]) for j in range(160)], dtype=np.float64
    )
    for lay in net.layers:
        assert np.allclose(lay.c[:160], expected_c0, atol=1e-14)
        assert np.allclose(lay.c0[:160], expected_c0, atol=1e-14)
        assert np.array_equal(lay.c[160:], np.zeros(80, dtype=np.float64))
        assert np.array_equal(lay.c0[160:], np.zeros(80, dtype=np.float64))


def test_vertical_column_silencing_and_frozen_output_bias() -> None:
    """Silenced columns (r=0) stay bitwise 0.0 across all D=3 layers and receive zero parameter/prototype updates."""
    vocab = _mini_vocab()
    cfg = DeepSelectiveConfig(depth=3, top_k=2, sim_threshold=0.30, proto_warmup_steps=5, auto_wake=False)
    net = DeepSelectiveNetwork(vocab, n_columns=4, init_active_columns=4, config=cfg, seed=5102)

    id_rec = vocab.token_to_id("<RECALL>")
    id_ovr = vocab.token_to_id("<OVERWRITE>")
    net.proto_steps[:] = 25
    net.prototypes[0] = net.encoder.encode(id_rec)
    net.prototypes[1] = net.encoder.encode(id_rec)
    net.prototypes[2] = net.encoder.encode(id_ovr)
    net.prototypes[3] = net.encoder.encode(id_ovr)

    snaps_w = [lay.W[2:].copy() for lay in net.layers]
    snaps_g = [lay.G[2:].copy() for lay in net.layers]
    snaps_c = [lay.c[2:].copy() for lay in net.layers]
    snaps_cols_w = [lay.W[:, 2:].copy() for lay in net.layers[1:]]
    snaps_cols_g = [lay.G[:, 2:].copy() for lay in net.layers[1:]]
    out_cols_w = net.output_head.W[:, 2:].copy()
    p_snap = net.prototypes[2:].copy()
    ps_snap = net.proto_steps[2:].copy()

    for _ in range(10):
        net.reset_state()
        net.observe(id_rec)
        net.step(vocab.token_to_id("A"), target_id=vocab.token_to_id("B"))
        assert net.last_route_mask.tolist() == [True, True, False, False]
        for out_l in net.last_layer_outputs:
            assert float(out_l[2]) == 0.0 and float(out_l[3]) == 0.0

    for l_idx, lay in enumerate(net.layers):
        assert np.array_equal(lay.W[2:], snaps_w[l_idx])
        assert np.array_equal(lay.G[2:], snaps_g[l_idx])
        assert np.array_equal(lay.c[2:], snaps_c[l_idx])
    for idx, lay in enumerate(net.layers[1:]):
        assert np.array_equal(lay.W[:, 2:], snaps_cols_w[idx])
        assert np.array_equal(lay.G[:, 2:], snaps_cols_g[idx])
    assert np.array_equal(net.output_head.W[:, 2:], out_cols_w)
    assert np.array_equal(net.prototypes[2:], p_snap)
    assert np.array_equal(net.proto_steps[2:], ps_snap)
    assert np.array_equal(net.output_head.b, np.zeros(vocab.size, dtype=np.float64))


def test_fixed_lambda_mode_locks_alpha_and_freezes_gate_parameters() -> None:
    """When use_selective_gate=False, alpha_t == alpha_0 identically and G/c/psi_G/psi_c stay unchanged."""
    vocab = _mini_vocab()
    cfg = DeepSelectiveConfig(depth=3, use_selective_gate=False, top_k=4, auto_wake=False)
    net = DeepSelectiveNetwork(vocab, n_columns=4, init_active_columns=4, config=cfg, seed=5103)

    g_snaps = [lay.G.copy() for lay in net.layers]
    c_snaps = [lay.c.copy() for lay in net.layers]
    for tok in (0, 3, 5, 7):
        net.step(tok, target_id=4)
        for lay in net.layers:
            assert np.allclose(lay.last_alpha, lay.alpha_init, atol=1e-15)
            assert np.array_equal(lay.psi_G, np.zeros_like(lay.psi_G))
            assert np.array_equal(lay.psi_c, np.zeros_like(lay.psi_c))
            assert np.array_equal(lay.K_G, np.zeros_like(lay.K_G))
    for idx, lay in enumerate(net.layers):
        assert np.array_equal(lay.G, g_snaps[idx])
        assert np.array_equal(lay.c, c_snaps[idx])


def test_block_partitioned_silent_wake_and_per_context_auto_wake_cap() -> None:
    """wake_columns zeros [existing, woken] in l>=2 and W_out[:, woken]; auto_wake respects top_k budget."""
    vocab = _mini_vocab()
    cfg = DeepSelectiveConfig(
        depth=3,
        top_k=6,
        b_wake=4,
        sim_threshold=0.30,
        proto_warmup_steps=5,
        auto_wake=True,
        t_confirm=3,
        t_stagnate=4,
        t_grace=20,
        t_ramp=3,
        t_cooldown=20,
    )
    net = DeepSelectiveNetwork(vocab, n_columns=16, init_active_columns=4, config=cfg, seed=5104)
    id_rec = vocab.token_to_id("<RECALL>")
    net.proto_steps[:4] = 20
    net.prototypes[:4] = net.encoder.encode(id_rec)

    # Routed active count = 4, remaining Top-K budget = 6 - 4 = 2 < b_wake = 4.
    wake_ev = None
    for _ in range(15):
        net.reset_state()
        d = net.step(id_rec, target_id=vocab.token_to_id("A"))
        if d.wake_event is not None:
            wake_ev = d.wake_event
            break
    assert wake_ev is not None
    woken = list(wake_ev.cell_indices)
    assert len(woken) == 2

    # Block partition in layers l >= 2: W[0..3, woken] == 0.0 and G[0..3, woken] == 0.0; W_out[:, woken] == 0.0.
    for lay in net.layers[1:]:
        assert np.array_equal(lay.W[:4, woken], np.zeros((4, 2), dtype=np.float64))
        assert np.array_equal(lay.G[:4, woken], np.zeros((4, 2), dtype=np.float64))
    assert np.array_equal(net.output_head.W[:, woken], np.zeros((vocab.size, 2), dtype=np.float64))


def test_hotplug_expand_columns_capacity_report_and_checkpoint_guards(tmp_path: Path) -> None:
    """expand_dormant_columns validates input, continues cyclic alpha_0, updates capacity_report, and checkpoint checks schema."""
    vocab = _mini_vocab()
    cfg = DeepSelectiveConfig(depth=3, top_k=8, k_locked_threshold=0.70, auto_wake=False)
    net = DeepSelectiveNetwork(vocab, n_columns=8, init_active_columns=4, config=cfg, seed=5105)

    for lay in net.layers:
        lay.K_W[0, :] = 0.90
        lay.K_G[0, :] = 0.80  # mean 0.85 >= 0.70 -> locked
    net.wake_columns(2)  # 4 active (1 locked, 3 plastic), 2 maturing, 2 dormant

    rep_before = net.capacity_report()
    assert rep_before["total"] == 8
    assert rep_before["active_locked"] == 1
    assert rep_before["active_plastic"] == 3
    assert rep_before["maturing"] == 2
    assert rep_before["dormant"] == 2
    assert len(rep_before["layers"]) == 3  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        net.expand_dormant_columns(0)
    with pytest.raises(ValueError):
        net.expand_dormant_columns(-4)
    with pytest.raises(ValueError):
        net.expand_dormant_columns(True)  # type: ignore[arg-type]

    net.expand_dormant_columns(6)
    assert net.n_columns == 14
    rep_after = net.capacity_report()
    assert rep_after["total"] == 14 and rep_after["dormant"] == 8
    expected_new_a0 = [DEFAULT_ALPHA_INIT_BANK[(8 + i) % 4] for i in range(6)]
    for lay in net.layers:
        assert np.allclose(lay.alpha_init[8:], expected_new_a0, atol=1e-15)
        assert np.array_equal(lay.W[8:], np.zeros((6, lay.n_inputs), dtype=np.float64))
    assert np.array_equal(net.output_head.W[:, 8:], np.zeros((vocab.size, 6), dtype=np.float64))

    # Checkpoint excludes working memory & rejects invalid schema.
    net.observe(0)
    assert net.ctx_step == 1
    ckpt = tmp_path / "deep.npz"
    net.save_checkpoint(ckpt)
    with np.load(ckpt, allow_pickle=False) as arc:
        keys = set(arc.files)
        for forbidden in ("l0_v", "l0_psi_W", "l0_psi_G", "ctx_trace", "ctx_step"):
            assert forbidden not in keys
        meta = json.loads(arc["metadata_utf8"].tobytes().decode("utf-8"))
        assert meta["schema_version"] == DEEP_CHECKPOINT_SCHEMA_VERSION

    loaded = DeepSelectiveNetwork.load_checkpoint(ckpt)
    assert loaded.ctx_step == 0
    assert np.array_equal(loaded.ctx_trace, np.zeros(vocab.size, dtype=np.float64))
    assert np.array_equal(loaded.layers[0].v, np.zeros(14, dtype=np.float64))

    bad = tmp_path / "bad.npz"
    with np.load(ckpt, allow_pickle=False) as arc:
        payload = {k: arc[k] for k in arc.files}
    meta["schema_version"] = "bad-version"
    payload["metadata_utf8"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    np.savez(bad, **payload)
    with pytest.raises(ValueError, match="schema_version"):
        DeepSelectiveNetwork.load_checkpoint(bad)


def test_gate_lr_mult_scales_gate_updates_only_without_altering_content_steps() -> None:
    """gate_lr_mult = 30.0 scales (G, c) step sizes by exact 30x while leaving (W, b) updates bitwise identical."""
    vocab = _mini_vocab()
    cfg_1 = DeepSelectiveConfig(depth=3, top_k=4, gate_lr_mult=1.0, auto_wake=False)
    cfg_30 = DeepSelectiveConfig(depth=3, top_k=4, gate_lr_mult=30.0, auto_wake=False)

    net_1 = DeepSelectiveNetwork(vocab, n_columns=4, init_active_columns=4, config=cfg_1, seed=5201)
    net_30 = DeepSelectiveNetwork(vocab, n_columns=4, init_active_columns=4, config=cfg_30, seed=5201)

    w0_before = [lay.W.copy() for lay in net_1.layers]
    b0_before = [lay.b.copy() for lay in net_1.layers]
    g0_before = [lay.G.copy() for lay in net_1.layers]
    c0_before = [lay.c.copy() for lay in net_1.layers]

    for net in (net_1, net_30):
        net.reset_state()
        net.observe(0)
        net.observe(3)
        net.step(5, target_id=4)

    for idx in range(3):
        dw_1 = net_1.layers[idx].W - w0_before[idx]
        dw_30 = net_30.layers[idx].W - w0_before[idx]
        db_1 = net_1.layers[idx].b - b0_before[idx]
        db_30 = net_30.layers[idx].b - b0_before[idx]
        dg_1 = net_1.layers[idx].G - g0_before[idx]
        dg_30 = net_30.layers[idx].G - g0_before[idx]
        dc_1 = net_1.layers[idx].c - c0_before[idx]
        dc_30 = net_30.layers[idx].c - c0_before[idx]

        assert np.array_equal(dw_30, dw_1)
        assert np.array_equal(db_30, db_1)
        assert float(np.max(np.abs(dg_1))) > 0.0
        assert np.allclose(dg_30, 30.0 * dg_1, atol=1e-12, rtol=1e-11)
        assert np.allclose(dc_30, 30.0 * dc_1, atol=1e-12, rtol=1e-11)


def test_upper_w_gain_scales_woken_upper_blocks_while_preserving_silent_wake() -> None:
    """Top-K Hot-Plug scale invariance: upper_w_gain/sqrt(top_k) & sigma_g/sqrt(top_k) stay invariant across H=24->240 with 0.0 Silent Wake."""
    vocab = _mini_vocab()
    cfg = DeepSelectiveConfig(depth=3, top_k=12, upper_w_gain=2.5, sigma_g=0.25, auto_wake=False)
    net = DeepSelectiveNetwork(vocab, n_columns=24, init_active_columns=12, config=cfg, seed=5202)

    # Expand dramatically 24 -> 240 and wake 120 columns: routed fan-in N_eff = min(132, 12) = 12 stays invariant!
    net.expand_dormant_columns(216)
    assert net.n_columns == 240

    prompt = [0, 3, 5]
    net.reset_state()
    for t in prompt:
        net.observe(t)
    probs_before = net.predict_probs()

    woken = net.wake_columns(120)
    assert len(woken) == 120
    expected_w = 2.5 / math.sqrt(12.0)
    expected_g = 0.25 / math.sqrt(12.0)
    active_cols = np.flatnonzero(net.non_dormant_mask())
    assert active_cols.size == 132

    for l_idx in (1, 2):
        lay = net.layers[l_idx]
        woken_std_w = float(np.std(lay.W[np.ix_(woken, active_cols)]))
        woken_std_g = float(np.std(lay.G[np.ix_(woken, active_cols)]))
        assert abs(woken_std_w - expected_w) < 0.025
        assert abs(woken_std_g - expected_g) < 0.005
        assert np.array_equal(lay.W[:12, woken], np.zeros((12, 120), dtype=np.float64))
        assert np.array_equal(lay.G[:12, woken], np.zeros((12, 120), dtype=np.float64))
    assert np.array_equal(net.output_head.W[:, woken], np.zeros((vocab.size, 120), dtype=np.float64))

    net.reset_state()
    for t in prompt:
        net.observe(t)
    assert float(np.max(np.abs(net.predict_probs() - probs_before))) == 0.0


def test_topk_upper_stiffness_top_decile_invariant_across_hotplug_expansion() -> None:
    """Upper-layer top_m = ceil(N_eff / 10) is invariant across H=24->240 for top_k=12, while dense top_k=None uses N_act_in."""
    vocab = _mini_vocab()

    # 1. Sparse Top-K mode (top_k = 12): N_eff = min(N_act_in, 12) = 12 -> top_m = 2 across H = 24 -> 240.
    cfg_topk = DeepSelectiveConfig(depth=3, top_k=12, auto_wake=False)
    net_topk = DeepSelectiveNetwork(vocab, n_columns=24, init_active_columns=12, config=cfg_topk, seed=5204)
    for l_idx in (1, 2):
        net_topk.layers[l_idx].K_W[0, :] = 0.0
        net_topk.layers[l_idx].K_W[0, :2] = 0.80  # exactly 2 locked synapses in top-decile of N_eff=12

    nd_before = net_topk.non_dormant_mask()
    for l_idx in (1, 2):
        _, kw, _ = net_topk.layers[l_idx].effective_stiffness_parts(nd_before, active_input_mask=nd_before)
        assert math.isclose(float(kw[0]), 0.80, abs_tol=1e-15)

    net_topk.expand_dormant_columns(216)  # H: 24 -> 240
    net_topk.wake_columns(108)  # N_act_in: 12 -> 120 (10x growth!)
    nd_after = net_topk.non_dormant_mask()
    assert int(np.sum(nd_after)) == 120
    for l_idx in (1, 2):
        _, kw, _ = net_topk.layers[l_idx].effective_stiffness_parts(nd_after, active_input_mask=nd_after)
        assert math.isclose(float(kw[0]), 0.80, abs_tol=1e-15)  # zero dilution from 108 other-domain columns!

    # 2. Dense mode (top_k = None): N_eff = N_act_in = 120 -> top_m = ceil(120 / 10) = 12.
    cfg_dense = DeepSelectiveConfig(depth=3, top_k=None, freeze_output_bias=False, auto_wake=False)
    net_dense = DeepSelectiveNetwork(vocab, n_columns=120, init_active_columns=120, config=cfg_dense, seed=5205)
    nd_dense = net_dense.non_dormant_mask()
    for l_idx in (1, 2):
        net_dense.layers[l_idx].K_W[0, :] = 0.0
        net_dense.layers[l_idx].K_W[0, :2] = 0.80
        _, kw, _ = net_dense.layers[l_idx].effective_stiffness_parts(nd_dense, active_input_mask=nd_dense)
        assert math.isclose(float(kw[0]), (2.0 * 0.80) / 12.0, abs_tol=1e-15)


def test_cyclic_long_horizon_bank_and_full_pool_24_to_36_hotplug_expansion() -> None:
    """alpha_init_bank=(0.30,0.15,0.08,0.04) tiles cyclically and expands cleanly from full 24/24 -> 36."""
    vocab = _mini_vocab()
    cfg = DeepSelectiveConfig(depth=3, top_k=12, b_wake=12, auto_wake=False)
    net = DeepSelectiveNetwork(vocab, n_columns=24, init_active_columns=12, config=cfg, seed=5203)

    # Wake all 12 dormant columns -> pool full (24/24, 0 dormant).
    woken = net.wake_columns(12)
    assert len(woken) == 12
    rep_full = net.capacity_report()
    assert rep_full["total"] == 24 and rep_full["dormant"] == 0 and rep_full["maturing"] == 12

    net.reset_state()
    net.observe(0)
    net.observe(3)
    probs_full = net.predict_probs()

    # Hot-Plug expand +12 -> H = 36 with exact bitwise 0.0 perturbation & cyclic bank continuation.
    net.expand_dormant_columns(12)
    rep_exp = net.capacity_report()
    assert rep_exp["total"] == 36 and rep_exp["dormant"] == 12 and rep_exp["maturing"] == 12
    expected_bank_36 = np.array([(0.30, 0.15, 0.08, 0.04)[j % 4] for j in range(36)], dtype=np.float64)
    for lay in net.layers:
        assert np.allclose(lay.alpha_init, expected_bank_36, atol=1e-15)
    assert float(np.max(np.abs(net.predict_probs() - probs_full))) == 0.0

"""Contract, validation, scale-invariance, hybrid-precision, and TextBatcher tests (Level 5C, v5.3.2-locked)."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import torch

from spring_cell.deep_selective_config import DEFAULT_ALPHA_INIT_BANK, DeepSelectiveConfig
from spring_cell.torch_realtext_config import (
    DEFAULT_DENSE_GAMMA_ONSET,
    DEFAULT_EMBED_DIM,
    DEFAULT_PROJ_SEED,
    TorchRealTextConfig,
)
from spring_cell.torch_realtext_network import (
    TORCH_CHECKPOINT_SCHEMA_VERSION,
    TorchRealTextNetwork,
)
from spring_cell.torch_realtext_tokenizer import (
    BYTE_LEVEL_VOCAB_SIZE,
    CODE_TOKEN,
    CONTROL_TOKENS,
    EOS_TOKEN,
    MATH_TOKEN,
    NUM_CONTROL_TOKENS,
    PAD_TOKEN,
    TEXT_TOKEN,
    ByteLevelTokenizer,
    FixedProjectionEncoder,
    OneHotTorchEncoder,
    TextBatcher,
)


def test_torch_realtext_config_defaults_immutability_and_serialization() -> None:
    """TorchRealTextConfig sets v5.3.1 defaults, is frozen, and round-trips JSON."""
    cfg = TorchRealTextConfig()
    assert isinstance(cfg, DeepSelectiveConfig)
    assert cfg.depth == 3
    assert math.isclose(cfg.alpha_res, 1.0 / math.sqrt(3.0), abs_tol=1e-15)
    assert cfg.g_tok == 1.2
    assert cfg.sigma_g == 0.25
    assert cfg.gate_lr_mult == 30.0
    assert cfg.upper_w_gain == 2.5
    assert cfg.sigma_e == 0.035
    assert cfg.eta_act == 0.15
    assert cfg.eta_mat == 0.18
    assert cfg.alpha_init_bank == DEFAULT_ALPHA_INIT_BANK
    assert cfg.t_grace == 1600
    assert cfg.t_cooldown == 1600
    assert cfg.top_k == 16
    assert cfg.b_wake == 16
    assert cfg.gamma_onset == DEFAULT_DENSE_GAMMA_ONSET == 0.50
    assert cfg.embed_dim == DEFAULT_EMBED_DIM == 64
    assert cfg.proj_seed == DEFAULT_PROJ_SEED
    assert cfg.device == "cpu"
    assert cfg.dtype == "float32"
    assert cfg.torch_device == torch.device("cpu")
    assert cfg.torch_dtype == torch.float32

    reloaded = TorchRealTextConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert reloaded == cfg

    with pytest.raises(FrozenInstanceError):
        cfg.embed_dim = 128  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"embed_dim": 0},
        {"embed_dim": -8},
        {"embed_dim": True},
        {"proj_seed": True},
        {"proj_seed": 1.5},
        {"device": ""},
        {"device": "mps"},
        {"device": "not_a_device"},
        {"dtype": "float16"},
        {"dtype": "bfloat16"},
        {"dtype": 32},
    ],
)
def test_torch_realtext_config_rejects_invalid_bounds(kwargs: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        TorchRealTextConfig(**kwargs)  # type: ignore[arg-type]


def test_byte_level_tokenizer_contract_and_serialization() -> None:
    """ByteLevelTokenizer has V=264, control tokens 0..7, raw bytes 8..263, and zero-<UNK> UTF-8 round-trip."""
    tok = ByteLevelTokenizer()
    assert tok.vocab_size == BYTE_LEVEL_VOCAB_SIZE == 264
    assert tok.pad_id == 0
    assert tok.bos_id == 1
    assert tok.eos_id == 2
    for idx, sym in enumerate(CONTROL_TOKENS):
        assert tok.token_to_id(sym) == idx
        assert tok.id_to_token(idx) == sym

    ids = tok.encode("Hi!", domain_token=TEXT_TOKEN, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[1] == tok.token_to_id(TEXT_TOKEN)
    assert ids[-1] == tok.eos_id
    assert ids[2:-1] == [NUM_CONTROL_TOKENS + ord("H"), NUM_CONTROL_TOKENS + ord("i"), NUM_CONTROL_TOKENS + ord("!")]
    assert tok.decode(ids, skip_special=True) == "Hi!"
    assert tok.decode(ids, skip_special=False) == "<BOS><TEXT>Hi!<EOS>"

    reloaded = ByteLevelTokenizer.from_dict(json.loads(json.dumps(tok.to_dict())))
    assert reloaded.vocab_size == 264


def test_fixed_projection_encoder_unit_norm_and_cross_dtype_sha256() -> None:
    """FixedProjectionEncoder has unit-norm rows, exact subspace zeros, requires_grad=False, and dtype-invariant SHA-256."""
    enc_f32 = FixedProjectionEncoder(vocab_size=264, embed_dim=64, proj_seed=5301, device="cpu", dtype=torch.float32)
    enc_f64 = FixedProjectionEncoder(vocab_size=264, embed_dim=64, proj_seed=5301, device="cpu", dtype=torch.float64)
    enc_other = FixedProjectionEncoder(vocab_size=264, embed_dim=64, proj_seed=5302, device="cpu", dtype=torch.float32)

    assert enc_f32.fingerprint_sha256 == enc_f64.fingerprint_sha256
    assert enc_f32.fingerprint_sha256 != enc_other.fingerprint_sha256
    assert enc_f32.weight_matrix.requires_grad is False
    assert enc_f64.weight_matrix.requires_grad is False

    mat = enc_f64.weight_matrix
    assert mat.shape == (264, 64)
    row_norms = torch.linalg.vector_norm(mat, dim=-1)
    assert torch.allclose(row_norms, torch.ones(264, dtype=torch.float64), atol=1e-14)
    assert torch.equal(mat[:8, 8:], torch.zeros((8, 56), dtype=torch.float64))
    assert torch.equal(mat[8:, :8], torch.zeros((256, 8), dtype=torch.float64))

    enc_oh = OneHotTorchEncoder(vocab_size=16, device="cpu", dtype=torch.float64)
    assert enc_oh.is_one_hot is True
    assert enc_oh.embed_dim == 16
    assert enc_oh.weight_matrix.requires_grad is False


def test_isolated_generator_does_not_mutate_global_torch_rng() -> None:
    """Constructing, stepping, and waking TorchRealTextNetwork leaves global PyTorch RNG state untouched."""
    torch.manual_seed(98765)
    global_before = torch.get_rng_state().clone()

    cfg = TorchRealTextConfig(depth=3, top_k=8, b_wake=4, auto_wake=False, dtype="float32")
    net = TorchRealTextNetwork(n_columns=16, init_active_columns=8, config=cfg, seed=5303)
    net.wake_columns(4)
    net.train_sequence(net.tokenizer.encode("abc", domain_token=TEXT_TOKEN, add_eos=True), loss_start_idx=2)

    global_after = torch.get_rng_state()
    assert torch.equal(global_before, global_after)


def test_scale_invariant_init_and_top_decile_stiffness_across_hotplug_256() -> None:
    """Layer 1 uses unit-norm g_tok=1.2; upper layers keep std_w & top_m invariant across H=32->256 under top_k=16."""
    # 1. Sparse Top-K mode (top_k = 16): Layer 1 has std=1.2 (no 1/sqrt(64)), upper layers use N_eff = 16 across H=32->256.
    cfg_topk = TorchRealTextConfig(depth=3, top_k=16, g_tok=1.2, sigma_g=0.25, upper_w_gain=2.5, auto_wake=False, dtype="float64")
    net = TorchRealTextNetwork(n_columns=32, init_active_columns=16, config=cfg_topk, seed=5304)

    # Layer 1 scale check across all 16 x 64 entries (sample size 1,024 -> tight std tolerance).
    l0 = net.layers[0]
    assert abs(float(l0.W[:16].std().item()) - 1.2) < 0.08
    assert abs(float(l0.G[:16].std().item()) - 0.25) < 0.03

    # Upper-layer Top-Decile stiffness invariant: top_m = ceil(16/10) = 2 across H = 32 -> 256.
    for l_idx in (1, 2):
        net.layers[l_idx].K_W[0, :] = 0.0
        net.layers[l_idx].K_W[0, :2] = 0.85

    nd_before = net.non_dormant_mask()
    for l_idx in (1, 2):
        _, kw, _ = net.layers[l_idx].effective_stiffness_parts(nd_before, active_input_mask=nd_before)
        assert math.isclose(float(kw[0].item()), 0.85, abs_tol=1e-14)

    net.expand_dormant_columns(224)  # H: 32 -> 256
    woken = net.wake_columns(128)  # N_act_in: 16 -> 144 (9x growth)
    assert len(woken) == 128
    nd_after = net.non_dormant_mask()
    active_cols = torch.nonzero(nd_after, as_tuple=False).squeeze(-1)
    expected_w = 2.5 / math.sqrt(16.0)
    expected_g = 0.25 / math.sqrt(16.0)

    for l_idx in (1, 2):
        lay = net.layers[l_idx]
        woken_t = torch.tensor(woken, dtype=torch.long)
        woken_std_w = float(lay.W[woken_t[:, None], active_cols[None, :]].std().item())
        woken_std_g = float(lay.G[woken_t[:, None], active_cols[None, :]].std().item())
        assert abs(woken_std_w - expected_w) < 0.03
        assert abs(woken_std_g - expected_g) < 0.005
        # Block-partitioned Deep Silent Wake: [existing, woken] == 0.0.
        assert torch.equal(lay.W[:16, woken_t], torch.zeros((16, 128), dtype=torch.float64))
        assert torch.equal(lay.G[:16, woken_t], torch.zeros((16, 128), dtype=torch.float64))
        # Stiffness top_m = 2 stays invariant despite 144 active inputs!
        _, kw, _ = lay.effective_stiffness_parts(nd_after, active_input_mask=nd_after)
        assert math.isclose(float(kw[0].item()), 0.85, abs_tol=1e-14)

    # 2. Dense mode (top_k = None): upper layers scale with N_act_in = 120 and top_m = ceil(120/10) = 12.
    cfg_dense = TorchRealTextConfig(depth=3, top_k=None, freeze_output_bias=False, auto_wake=False, dtype="float64")
    net_d = TorchRealTextNetwork(n_columns=120, init_active_columns=120, config=cfg_dense, seed=5305)
    nd_d = net_d.non_dormant_mask()
    for l_idx in (1, 2):
        lay_d = net_d.layers[l_idx]
        assert abs(float(lay_d.W.std().item()) - 2.5 / math.sqrt(120.0)) < 0.02
        lay_d.K_W[0, :] = 0.0
        lay_d.K_W[0, :2] = 0.85
        _, kw, _ = lay_d.effective_stiffness_parts(nd_d, active_input_mask=nd_d)
        assert math.isclose(float(kw[0].item()), (2.0 * 0.85) / 12.0, abs_tol=1e-14)


def test_hybrid_float32_weights_with_float64_lifecycle_stats_and_frozen_bias() -> None:
    """In float32 mode, heavy weights are float32 while Welford, error_ema, and E_out stay float64."""
    cfg = TorchRealTextConfig(depth=3, top_k=8, b_wake=4, dtype="float32", auto_wake=False)
    net = TorchRealTextNetwork(n_columns=16, init_active_columns=8, config=cfg, seed=5306)
    net.wake_columns(4)

    for lay in net.layers:
        assert lay.W.dtype == torch.float32
        assert lay.G.dtype == torch.float32
        assert lay.error_ema.dtype == torch.float64
    assert net.output_head.W.dtype == torch.float32
    assert net.output_head.error_ema.dtype == torch.float64
    assert net.benefit_mean.dtype == torch.float64
    assert net.benefit_m2.dtype == torch.float64
    assert net.skill_mean.dtype == torch.float64
    assert net.skill_m2.dtype == torch.float64
    assert net.tau.dtype == torch.int64

    seq = net.tokenizer.encode("hello world", domain_token=TEXT_TOKEN, add_eos=True)
    net.train_sequence(seq, loss_start_idx=5)
    assert torch.equal(net.output_head.b, torch.zeros(net.tokenizer.vocab_size, dtype=torch.float32))
    assert torch.equal(net.output_head.kb, torch.zeros(net.tokenizer.vocab_size, dtype=torch.float32))


def test_fixed_lambda_mode_freezes_gate_parameters_and_locks_alpha() -> None:
    """When use_selective_gate=False, alpha_t == alpha_0 identically and G/c/psi_G/K_G stay frozen."""
    cfg = TorchRealTextConfig(depth=3, top_k=8, use_selective_gate=False, auto_wake=False, dtype="float64")
    net = TorchRealTextNetwork(n_columns=8, init_active_columns=8, config=cfg, seed=5307)

    g_snaps = [lay.G.clone() for lay in net.layers]
    c_snaps = [lay.c.clone() for lay in net.layers]
    seq = net.tokenizer.encode("12 + 34 = 46", domain_token=MATH_TOKEN, add_eos=True)
    net.train_sequence(seq, loss_start_idx=4)

    for idx, lay in enumerate(net.layers):
        assert torch.allclose(lay.last_alpha[0], lay.alpha_init, atol=1e-15)
        assert torch.equal(lay.G, g_snaps[idx])
        assert torch.equal(lay.c, c_snaps[idx])
        assert torch.equal(lay.psi_G, torch.zeros_like(lay.psi_G))
        assert torch.equal(lay.K_G, torch.zeros_like(lay.K_G))


def test_text_batcher_collation_jsonl_and_raw_text(tmp_path: Path) -> None:
    """TextBatcher collates variable-length pairs, JSONL files, and raw UTF-8 text into padded tensors."""
    tok = ByteLevelTokenizer()
    batcher = TextBatcher(tok, batch_size=2, max_seq_len=64, device="cpu")

    pairs = [
        ("A whale", " sea.", TEXT_TOKEN),
        ("def get(x):", " return x", CODE_TOKEN),
        ("1+1=", "2", MATH_TOKEN),
    ]
    batches = list(batcher.iter_pairs(pairs, shuffle=False))
    assert len(batches) == 2
    ids0, lm0 = batches[0]
    assert ids0.shape[0] == 2 and lm0.shape == ids0.shape
    assert ids0.dtype == torch.long and lm0.dtype == torch.bool
    # Shorter sequence is right-padded with pad_id=0 and has loss_mask=False on pads.
    assert int(ids0[0, -1].item()) == tok.pad_id
    assert bool(lm0[0, -1].item()) is False

    jsonl_path = tmp_path / "samples.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "hi ", "completion": "there", "domain": TEXT_TOKEN}),
                json.dumps({"prompt": "2+2=", "completion": "4", "domain": MATH_TOKEN}),
            ]
        ),
        encoding="utf-8",
    )
    j_batches = list(batcher.from_jsonl(jsonl_path))
    assert len(j_batches) == 1
    assert j_batches[0][0].shape[0] == 2

    raw_path = tmp_path / "corpus.txt"
    raw_path.write_text("Hello world! 123 + 456 = 579. مرحبا بالعالم", encoding="utf-8")
    r_batches = list(batcher.from_text_file(raw_path, domain_token=TEXT_TOKEN, chunk_bytes=20))
    assert len(r_batches) >= 2
    assert r_batches[0][0].shape[1] <= 22


def test_checkpoint_schema_version_constant_and_invalid_version_rejection(tmp_path: Path) -> None:
    """Checkpoint schema matches 5.3.2-locked and load_checkpoint rejects corrupted schema versions."""
    assert TORCH_CHECKPOINT_SCHEMA_VERSION == "5.3.2-locked"
    cfg = TorchRealTextConfig(depth=2, top_k=4, b_wake=2, auto_wake=False, dtype="float32")
    net = TorchRealTextNetwork(n_columns=8, init_active_columns=4, config=cfg, seed=5308)
    ckpt = tmp_path / "ok.npz"
    net.save_checkpoint(ckpt)

    import numpy as np

    bad = tmp_path / "bad.npz"
    with np.load(ckpt, allow_pickle=False) as arc:
        payload = {k: arc[k] for k in arc.files}
        meta = json.loads(arc["metadata_utf8"].tobytes().decode("utf-8"))
    meta["schema_version"] = "0.0.0-invalid"
    payload["metadata_utf8"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    np.savez(bad, **payload)
    with pytest.raises(ValueError, match="schema_version"):
        TorchRealTextNetwork.load_checkpoint(bad)


def test_zero_gate_full_rank_silent_wake_and_atomic_sleep() -> None:
    """Zero-Gate Full-Rank Silent Wake: a_j(0)==0.0, full-rank W_out[:,woken], 0.0 diff at tau=0, atomic 0.0 sleep."""
    tok = ByteLevelTokenizer()
    cfg = TorchRealTextConfig(depth=3, top_k=16, b_wake=8, auto_wake=False, dtype="float64")
    net = TorchRealTextNetwork(n_columns=32, init_active_columns=16, config=cfg, tokenizer=tok, seed=5309)

    prompt = tok.encode("A whale lives near ", domain_token=TEXT_TOKEN)
    net.reset_state(batch_size=1)
    for tid in prompt:
        net.observe(tid)
    probs_before = net.predict_probs()

    woken = net.wake_columns(8)
    assert len(woken) == 8
    w_t = torch.tensor(woken, dtype=torch.long)

    # 1. Zero-origin ramp gate: a_j(0) == 0.0 immediately upon wake.
    assert torch.equal(net.column_gates()[w_t], torch.zeros(8, dtype=torch.float64))

    # 2. Full-rank W_out[:, woken] ~ N(0, 1 / N_eff) with N_eff = min(24, 16) = 16, while W0/K/U stay 0.0.
    w_out_woken = net.output_head.W[:, w_t]
    assert float(w_out_woken.abs().max().item()) > 0.0
    assert abs(float(w_out_woken.std().item()) - (1.0 / math.sqrt(16.0))) < 0.03
    assert int(torch.linalg.matrix_rank(w_out_woken).item()) == 8
    assert torch.equal(net.output_head.W0[:, w_t], torch.zeros_like(w_out_woken))
    assert torch.equal(net.output_head.K[:, w_t], torch.zeros_like(w_out_woken))

    # 3. Bitwise 0.0 output perturbation at tau = 0 despite non-zero full-rank W_out[:, woken].
    net.reset_state(batch_size=1)
    for tid in prompt:
        net.observe(tid)
    assert float(torch.max(torch.abs(net.predict_probs() - probs_before)).item()) == 0.0

    # 4. Atomic 0.0 zeroing of W_out[:, woken] on sleep_columns().
    net.sleep_columns(woken)
    assert torch.equal(net.output_head.W[:, w_t], torch.zeros_like(w_out_woken))
    for lay in net.layers[1:]:
        assert torch.equal(lay.W[:, w_t], torch.zeros((32, 8), dtype=torch.float64))
        assert torch.equal(lay.G[:, w_t], torch.zeros((32, 8), dtype=torch.float64))


def test_vectorized_phase1b_ablation_matches_sequential_per_column() -> None:
    """Vectorized (M * B, H) Phase 1b ablation matches sequential per-column ablation identically."""
    tok = ByteLevelTokenizer()
    cfg = TorchRealTextConfig(depth=3, top_k=8, b_wake=6, t_grace=20, t_ramp=3, t_cooldown=20, auto_wake=False, dtype="float64")
    net = TorchRealTextNetwork(n_columns=16, init_active_columns=8, config=cfg, tokenizer=tok, seed=5310)
    woken = net.wake_columns(6)
    net.tau[torch.tensor(woken, dtype=torch.long)] = 15  # >= t_grace // 2

    batcher = TextBatcher(tok, batch_size=4, device="cpu")
    ids_2d, lm_2d = batcher.collate_pairs(
        [
            ("A whale ", "sea.", TEXT_TOKEN),
            ("12 + 15 = ", "27.", MATH_TOKEN),
            ("def get(x): ", "return x", CODE_TOKEN),
            ("hi", "!", TEXT_TOKEN),
        ]
    )
    net.reset_state(batch_size=4)
    for t in range(4):
        net.observe_batch(ids_2d[:, t])

    v_prev_list = [lay.v.clone() for lay in net.layers]
    ids_t = ids_2d[:, 4]
    tgts_t = ids_2d[:, 5]
    act_sample = torch.tensor([True, True, False, True], dtype=torch.bool)
    is_pad = ids_t == tok.pad_id
    x_batch = net.encoder.encode_ids(ids_t)
    nd = net.non_dormant_mask()
    _, _, _, _, route_mask = net.compute_column_routing_batch(x_batch, is_pad)
    g_eff = torch.where(route_mask, net.column_gates().unsqueeze(0), 0.0)

    h_fwd = x_batch
    for l_idx, lay in enumerate(net.layers):
        res_in = None if l_idx == 0 else h_fwd
        h_fwd, _, _, _, _ = lay.peek_step(h_fwd, nd, g_eff, v_prev=v_prev_list[l_idx], residual_in=res_in)
    _, lp_fwd, _ = net.output_head.forward_logits_logprobs_probs(h_fwd)
    _, en_fwd = net.output_head.cross_entropy_and_norm(lp_fwd, tgts_t, act_sample)

    vec_cols, vec_deltas, vec_skills = net._compute_vectorized_ablation_stats(
        eligible_cols=woken,
        x_batch=x_batch,
        v_prev_list=v_prev_list,
        nd=nd,
        route_mask=route_mask,
        g_eff=g_eff,
        tgts=tgts_t,
        act_sample=act_sample,
        e_norm_per_sample=en_fwd,
    )
    assert vec_cols == woken

    # Sequential reference per-column ablation.
    for m_idx, col_j in enumerate(woken):
        ra_j = act_sample & route_mask[:, col_j]
        g_abl = g_eff.clone()
        g_abl[:, col_j] = 0.0
        h_a = x_batch
        for l_idx, lay in enumerate(net.layers):
            res_in = None if l_idx == 0 else h_a
            h_a, _, _, _, _ = lay.peek_step(h_a, nd, g_abl, v_prev=v_prev_list[l_idx], residual_in=res_in)
        _, lp_a, _ = net.output_head.forward_logits_logprobs_probs(h_a)
        _, en_a = net.output_head.cross_entropy_and_norm(lp_a, tgts_t, ra_j)
        ra_f64 = ra_j.to(torch.float64)
        ra_cnt = float(ra_f64.sum().clamp(min=1.0).item())
        seq_delta = float(((en_a - en_fwd).to(torch.float64) * ra_f64).sum().item()) / ra_cnt
        seq_skill = float(((1.0 - en_fwd.to(torch.float64)) * ra_f64).sum().item()) / ra_cnt
        assert abs(float(vec_deltas[m_idx].item()) - seq_delta) < 1e-13
        assert abs(float(vec_skills[m_idx].item()) - seq_skill) < 1e-13


def test_physical_implicit_euler_gate_spring_decouples_drive_and_restoring_force() -> None:
    """At non-zero K_G / kc, (G, c) uses restoring denominator 1 + eta*gamma*K_G while scaling delta_pc by gate_lr_mult."""
    tok = ByteLevelTokenizer()
    cfg_1 = TorchRealTextConfig(
        depth=1, top_k=4, gate_lr_mult=1.0, eta_act=0.15, gamma=25.0, auto_wake=False, dtype="float64"
    )
    cfg_30 = TorchRealTextConfig(
        depth=1, top_k=4, gate_lr_mult=30.0, eta_act=0.15, gamma=25.0, auto_wake=False, dtype="float64"
    )
    net_1 = TorchRealTextNetwork(n_columns=4, init_active_columns=4, config=cfg_1, tokenizer=tok, seed=5311)
    net_30 = TorchRealTextNetwork(n_columns=4, init_active_columns=4, config=cfg_30, tokenizer=tok, seed=5311)

    # Set identical non-zero stiffness K_G = 0.20, kc = 0.20 and anchor G0 = G, c0 = c on both networks.
    for net in (net_1, net_30):
        lay = net.layers[0]
        lay.G0 = lay.G.clone()
        lay.c0 = lay.c.clone()
        lay.K_G.fill_(0.20)
        lay.kc.fill_(0.20)

    g_before = net_1.layers[0].G.clone()
    c_before = net_1.layers[0].c.clone()

    for net in (net_1, net_30):
        net.reset_state(batch_size=1)
        net.observe(tok.token_to_id(TEXT_TOKEN))
        net.observe(tok.token_to_id("A"))
        net.step(tok.token_to_id(" "), target_id=tok.token_to_id("t"))

    # Because G0 == G and c0 == c prior to step:
    #   G_next - G = (eta_drive * delta_pc_G) / (1 + eta_spring * gamma * K_G).
    # With physical eta_spring == eta (same for gate_lr_mult=1 and 30!), the denominator 1 + 0.15*25*0.20 = 1.75
    # is IDENTICAL, so (G_30 - G_0) == 30.0 * (G_1 - G_0) and (c_30 - c_0) == 30.0 * (c_1 - c_0) EXACTLY!
    # (Whereas the old bug 1 + 30*eta*gamma*K_G = 23.5 would have produced ratio 30 * 1.75 / 23.5 = 2.23x!)
    dg_1 = net_1.layers[0].G - g_before
    dg_30 = net_30.layers[0].G - g_before
    dc_1 = net_1.layers[0].c - c_before
    dc_30 = net_30.layers[0].c - c_before

    assert float(dg_1.abs().max().item()) > 0.0
    assert float(dc_1.abs().max().item()) > 0.0
    assert torch.allclose(dg_30, 30.0 * dg_1, atol=1e-12, rtol=1e-11)
    assert torch.allclose(dc_30, 30.0 * dc_1, atol=1e-12, rtol=1e-11)

    # Also verify exact relaxation toward displaced anchor G0 != G uses physical sp = eta * gamma * K_G = 0.75
    # (zero drive check: drive_v = 0 -> G_next = (G + 0.75 * G0) / 1.75 identically for gate_lr_mult=1 and 30!).
    lay_1 = net_1.layers[0]
    lay_30 = net_30.layers[0]
    lay_1.G.fill_(1.0); lay_1.G0.fill_(0.0); lay_1.K_G.fill_(0.20)
    lay_30.G.fill_(1.0); lay_30.G0.fill_(0.0); lay_30.K_G.fill_(0.20)
    zero_err = torch.zeros((1, 4), dtype=torch.float64)
    v_z = torch.zeros((1, 4), dtype=torch.float64)
    nd = torch.ones(4, dtype=torch.bool)
    mat_f = torch.zeros(4, dtype=torch.bool)
    rm = torch.ones((1, 4), dtype=torch.bool)
    act_s = torch.ones(1, dtype=torch.bool)
    g_ones = torch.ones((1, 4), dtype=torch.float64)
    z_psi = torch.zeros((1, 4, lay_1.n_inputs), dtype=torch.float64)
    z_vec = torch.zeros((1, 4), dtype=torch.float64)
    in_m = torch.ones(lay_1.n_inputs, dtype=torch.bool)
    r_in = torch.ones((1, lay_1.n_inputs), dtype=torch.bool)
    src_m = torch.zeros(lay_1.n_inputs, dtype=torch.bool)
    for lay in (lay_1, lay_30):
        lay.update_local_batch(
            error=zero_err, v_post=v_z, non_dormant_mask=nd, maturing_mask=mat_f,
            route_mask=rm, active_sample_mask=act_s, g_eff=g_ones,
            psi_W_eff=z_psi, psi_b_eff=z_vec, psi_G_eff=z_psi, psi_c_eff=z_vec, x_bar_eff=z_psi,
            global_error_ema=1.0, active_input_mask=in_m, routed_input_mask=r_in, source_maturing_mask=src_m,
        )
    expected_relaxed = 1.0 / (1.0 + 0.15 * 25.0 * 0.20)  # 1 / 1.75
    assert torch.allclose(lay_1.G, torch.full_like(lay_1.G, expected_relaxed), atol=1e-14)
    assert torch.allclose(lay_30.G, torch.full_like(lay_30.G, expected_relaxed), atol=1e-14)

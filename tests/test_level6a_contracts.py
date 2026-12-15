"""Unit and contract tests for Level 6A Scalable Spring-PC (`v6.0.0-locked`)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
import torch

from spring_cell.v6 import (
    BOS_ID,
    BYTE_VOCAB_SIZE,
    EOS_ID,
    EXPERT_ACTIVE,
    EXPERT_DORMANT,
    PAD_ID,
    V6_SCHEMA_VERSION,
    ByteStreamTokenizer,
    FrozenByteNgramSketch,
    RMSNorm,
    SpringMatrix,
    SpringV6Config,
    SpringV6Network,
    SpringVector,
)


def test_config_flat_mro_immutability_presets_and_serialization() -> None:
    """SpringV6Config must be completely flat (zero inheritance from Levels 1-5C) and immutable."""
    assert SpringV6Config.__mro__ == (SpringV6Config, object)

    for cfg in (SpringV6Config.preset_mini(), SpringV6Config.preset_1m(), SpringV6Config.preset_10m()):
        assert cfg.vocab_size == BYTE_VOCAB_SIZE == 260
        assert cfg.n_heads * cfg.d_head == cfg.d_model
        restored = SpringV6Config.from_dict(cfg.to_dict())
        assert restored == cfg

    cfg_mini = SpringV6Config.preset_mini()
    with pytest.raises(FrozenInstanceError):
        cfg_mini.eta = 0.5  # type: ignore[misc]

    # Float64 compute automatically promotes master_dtype to float64
    cfg_f64 = SpringV6Config.preset_mini(compute_dtype="float64")
    assert cfg_f64.master_dtype == "float64"
    assert cfg_f64.torch_compute_dtype == torch.float64
    assert cfg_f64.torch_master_dtype == torch.float64

    # BFloat16 compute retains float32 master springs
    cfg_bf16 = SpringV6Config.preset_mini(compute_dtype="bfloat16")
    assert cfg_bf16.master_dtype == "float32"
    assert cfg_bf16.torch_compute_dtype == torch.bfloat16
    assert cfg_bf16.torch_master_dtype == torch.float32


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"d_model": 65, "n_heads": 2, "d_head": 32},
        {"depth": 0},
        {"k_pc": 3},
        {"k_pc": 0},
        {"compute_dtype": "float16"},
        {"master_dtype": "bfloat16"},
        {"device": "mps"},
        {"patch_l_min": 5, "patch_l_max": 3},
        {"init_active_experts": 5, "n_routed_experts": 4},
        {"top_k_experts": 5, "n_routed_experts": 4},
        {"eta": 0.0},
        {"gamma": -1.0},
        {"alpha_k": -0.01},
        {"beta_ctx": 0.0},
        {"sketch_weight": 1.5},
        {"vocab_size": True},
        {"protect_backbone": "yes"},
    ],
)
def test_config_rejects_invalid_bounds(bad_kwargs: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        SpringV6Config.preset_mini(**bad_kwargs)


def test_byte_stream_tokenizer_zero_domain_tags_and_utf8_roundtrip() -> None:
    tok = ByteStreamTokenizer()
    assert tok.vocab_size == 260
    assert (tok.pad_id, tok.bos_id, tok.eos_id) == (PAD_ID, BOS_ID, EOS_ID)

    # Zero domain tags: "<TEXT>" is encoded as ordinary UTF-8 bytes (len 6), not a special token!
    assert len(tok.encode("<TEXT>")) == 6
    assert all(tid >= 4 for tid in tok.encode("<TEXT>"))

    samples = [
        "The quiet river flows past stone arches.",
        "12 + 15 = 27; √(144) = 12, π ≈ 3.14159",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)",
        "الساعة الرملية التنبؤية بدون انتشار خلفي",
    ]
    for s in samples:
        ids = tok.encode(s, add_bos=True, add_eos=True)
        assert ids[0] == BOS_ID and ids[-1] == EOS_ID
        assert tok.decode(ids, skip_special=True) == s

    batch_ids, pad_mask = tok.collate([tok.encode("hi"), tok.encode("hello world")])
    assert batch_ids.shape == (2, 11)
    assert bool((pad_mask[0, 2:]).all().item())
    assert not bool(pad_mask[1].any().item())


def test_frozen_byte_ngram_sketch_sha256_and_domain_separation() -> None:
    tok = ByteStreamTokenizer()
    sk_f32 = FrozenByteNgramSketch(260, 64, seed=20266000, device=torch.device("cpu"), compute_dtype=torch.float32)
    sk_f64 = FrozenByteNgramSketch(260, 64, seed=20266000, device=torch.device("cpu"), compute_dtype=torch.float64)
    assert sk_f32.fingerprint_sha256 == sk_f64.fingerprint_sha256

    def _mean_sketch(text: str) -> torch.Tensor:
        ids = torch.tensor([tok.encode(text)], dtype=torch.long)
        pm = ids == PAD_ID
        seq, _ = sk_f64.compute_sequence(ids, pm, torch.tensor([BOS_ID], dtype=torch.long))
        v = seq.mean(dim=1).squeeze(0)
        return v / torch.linalg.vector_norm(v)

    p1 = _mean_sketch("The quiet morning breeze moved across the green meadow near the village.")
    p2 = _mean_sketch("Every evening the lantern glowed beside the quiet harbor and wooden pier.")
    m1 = _mean_sketch("12 + 15 = 27\n34 + 45 = 79\n86 - 23 = 63\n91 - 47 = 44\n52 + 18 = 70")
    c1 = _mean_sketch("def compute_val(x: int) -> int:\n    res = (x * 2) + 1\n    return res")

    cos_same = float(torch.dot(p1, p2).item())
    cos_pm = float(torch.dot(p1, m1).item())
    cos_mc = float(torch.dot(m1, c1).item())
    assert cos_same > cos_pm + 0.25
    assert cos_same > cos_mc + 0.25


def test_spring_matrix_implicit_euler_quartic_shield_and_relax() -> None:
    cfg = SpringV6Config.preset_mini(compute_dtype="float64", gamma=25.0, beta=0.20, shield_power=4.0)
    gen = torch.Generator(device="cpu").manual_seed(7)
    sm = SpringMatrix(8, 12, torch.device("cpu"), torch.float64, generator=gen)
    e_ema = torch.tensor(0.05, dtype=torch.float64)
    act = torch.ones(12, dtype=torch.float64)
    grad = torch.ones((8, 12), dtype=torch.float64)

    # At K = 1.0, anchor W0 has exact 0.0 drift!
    sm.K.fill_(1.0)
    w0_before = sm.W0.clone()
    sm.spring_update(grad, act, lr=0.1, e_norm_ema=e_ema, cfg=cfg)
    assert float((sm.W0 - w0_before).abs().max().item()) == 0.0

    # At K = 0.9 vs K = 0.0, quartic shield attenuates anchor drift by (0.1)^4 = 1e-4 at matched stretch
    sm_soft = SpringMatrix(4, 4, torch.device("cpu"), torch.float64, zero_init=True)
    sm_stiff = SpringMatrix(4, 4, torch.device("cpu"), torch.float64, zero_init=True)
    sm_stiff.K.fill_(0.9)
    # Apply identical single-step stretch: compare W0 drift / (W_next - W0_before)
    sm_soft.spring_update(torch.ones((4, 4), dtype=torch.float64), torch.ones(4, dtype=torch.float64), 0.1, e_ema, cfg)
    sm_stiff.spring_update(torch.ones((4, 4), dtype=torch.float64), torch.ones(4, dtype=torch.float64), 0.1, e_ema, cfg)
    ratio_soft = float((sm_soft.W0 / sm_soft.W).mean().item())
    ratio_stiff = float((sm_stiff.W0 / sm_stiff.W).mean().item())
    assert abs((ratio_stiff / ratio_soft) - 1e-4) < 1e-12

    # Relax pulls W toward W0 without mutating W0, K, or U
    sm_stiff.W.add_(0.5)
    w0_snap, k_snap, u_snap = sm_stiff.W0.clone(), sm_stiff.K.clone(), sm_stiff.U.clone()
    dist_before = float((sm_stiff.W - sm_stiff.W0).abs().mean().item())
    sm_stiff.relax(eta_rel=0.1, gamma=25.0, steps=5)
    dist_after = float((sm_stiff.W - sm_stiff.W0).abs().mean().item())
    assert dist_after < dist_before * 0.1
    assert torch.equal(sm_stiff.W0, w0_snap)
    assert torch.equal(sm_stiff.K, k_snap)
    assert torch.equal(sm_stiff.U, u_snap)


def test_spring_vector_and_rmsnorm_contracts() -> None:
    cfg = SpringV6Config.preset_mini(compute_dtype="float64")
    sv = SpringVector(6, torch.device("cpu"), torch.float64, init_val=1.0)
    sv.kb.fill_(1.0)
    b0_before = sv.b0.clone()
    sv.spring_update(torch.ones(6, dtype=torch.float64), 0.1, torch.tensor(0.01, dtype=torch.float64), cfg)
    assert float((sv.b0 - b0_before).abs().max().item()) == 0.0

    rn = RMSNorm(8, eps=1e-6, device=torch.device("cpu"), master_dtype=torch.float64)
    x = torch.randn((2, 5, 8), dtype=torch.float64)
    y, r = rn.forward(x)
    assert y.shape == x.shape and r.shape == (2, 5, 1)
    assert bool(torch.isfinite(y).all().item())


def test_isolated_generator_and_readonly_generate_and_kpc2() -> None:
    global_before = torch.get_rng_state().clone()
    cfg = SpringV6Config.preset_mini(k_pc=2)
    net = SpringV6Network(cfg, seed=12345)
    assert torch.equal(torch.get_rng_state(), global_before)

    tok = net.tokenizer
    ids = torch.tensor([tok.encode("def add(a, b):\n    return a + b\n")], dtype=torch.long)

    # Verify K_pc=2 Pass-2 restores pre-chunk state cleanly so post-chunk (S, conv_buf) matches forward(ids[:, :-1])
    net_ref = SpringV6Network(cfg, seed=12345)
    net_ref.forward(ids[:, :-1], mutate_state=True)
    res = net.train_chunk(ids)
    assert torch.equal(torch.get_rng_state(), global_before)
    assert bool(torch.isfinite(res.bpb).item())
    assert float(res.bpb.item()) > 0.0
    for blk, blk_ref in zip(net.blocks, net_ref.blocks, strict=True):
        assert torch.equal(blk.gd.S, blk_ref.gd.S)
        assert torch.equal(blk.gd.conv_buf, blk_ref.gd.conv_buf)

    # Strict read-only generate() contract
    w_snap = net.decoder.W_out.W.clone()
    p_snap = net.blocks[0].moe.prototypes.clone()
    ema_snap = net.e_norm_ema.clone()
    ent_snap = net.encoder.ema_entropy_mean.clone()

    gen_ids = net.generate("def add", max_new_bytes=12, temperature=0.0)
    assert len(gen_ids) == 12
    assert torch.equal(net.decoder.W_out.W, w_snap)
    assert torch.equal(net.blocks[0].moe.prototypes, p_snap)
    assert torch.equal(net.e_norm_ema, ema_snap)
    assert torch.equal(net.encoder.ema_entropy_mean, ent_snap)

    rep = net.capacity_report()
    assert rep["schema_version"] == V6_SCHEMA_VERSION
    assert rep["layers"][0]["active"] == cfg.init_active_experts
    assert rep["layers"][0]["dormant"] == cfg.n_routed_experts - cfg.init_active_experts
    assert int(net.blocks[0].moe.states[0].item()) == EXPERT_ACTIVE
    assert int(net.blocks[0].moe.states[-1].item()) == EXPERT_DORMANT

    # Unseen byte rows (e.g. raw byte 240 -> ID 244) must NEVER stiffen in embeddings OR output heads!
    assert float(net.encoder.backbone.emb.K[244].abs().max().item()) == 0.0
    assert float(net.decoder.backbone.emb.K[244].abs().max().item()) == 0.0
    assert float(net.encoder.W_loc_head.K[244].abs().max().item()) == 0.0
    assert float(net.decoder.W_out.K[244].abs().max().item()) == 0.0


def test_zero_patch_microchunk_leaves_encoder_up_springs_bitwise_unchanged() -> None:
    """When a micro-chunk closes 0 patches (`closed_patches == 0`), `W_up`/`b_up` must have exact 0.0 drift."""
    cfg = SpringV6Config.preset_mini(alpha_k=0.08, sigma_e=0.60, compute_dtype="float64")
    net = SpringV6Network(cfg, seed=20266091)
    net.train_chunk(torch.tensor([net.tokenizer.encode("The silver harbor lantern glows softly.\n")], dtype=torch.long))

    snap = {
        k: v.clone()
        for k, v in {**net.encoder.W_up.state_dict_arrays("w_"), **net.encoder.b_up.state_dict_arrays("b_")}.items()
    }
    net.reset_state(batch_size=1)
    res = net.train_chunk(torch.tensor([[BOS_ID, 4 + ord("a")]], dtype=torch.long))
    assert int(res.closed_patches.item()) == 0
    after = {**net.encoder.W_up.state_dict_arrays("w_"), **net.encoder.b_up.state_dict_arrays("b_")}
    for k, prev in snap.items():
        assert torch.equal(after[k], prev), f"up-spring {k} drifted by {(after[k] - prev).abs().max().item():.3e}"


def test_all_pad_chunk_leaves_all_byte_springs_bitwise_unchanged() -> None:
    """An all-<PAD> chunk (or target_active.any()==False with 0 patches) must leave all byte springs at 0.0 drift."""
    cfg = SpringV6Config.preset_mini(alpha_k=0.08, sigma_e=0.60, compute_dtype="float64")
    net = SpringV6Network(cfg, seed=20266092)
    net.train_chunk(torch.tensor([net.tokenizer.encode("The silver harbor lantern glows softly.\n")], dtype=torch.long))

    def _byte_springs() -> dict[str, torch.Tensor]:
        return {
            **{k: v for k, v in net.encoder.state_dict_arrays("enc_").items() if not k.startswith("enc_ema_")},
            **net.decoder.state_dict_arrays("dec_"),
        }

    snap = {k: v.clone() for k, v in _byte_springs().items()}
    cases = (
        ("all-PAD chunk", torch.full((1, 6), PAD_ID, dtype=torch.long), None, 0),
        ("all-PAD target", torch.tensor([[BOS_ID]], dtype=torch.long), torch.tensor([[PAD_ID]], dtype=torch.long), 1),
    )
    for label, inp, tgt, exp_bytes in cases:
        net.reset_state(batch_size=1)
        res = net.train_chunk(inp, target_ids=tgt)
        assert int(res.active_bytes.item()) == exp_bytes
        assert int(res.closed_patches.item()) == 0
        after = _byte_springs()
        for k, prev in snap.items():
            assert torch.equal(after[k], prev), f"{k} drifted by {(after[k] - prev).abs().max().item():.3e} on {label}"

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
        {"rho_e": 0.20, "rho_e_fast": 0.20},
        {"rho_e": 0.20, "rho_e_fast": 0.10},
        {"delta_err": -0.01},
        {"t_ramp_steps": 0},
        {"t_ramp_steps": 8, "t_grace_steps": 4},
        {"t_cooldown_steps": -1},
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


def test_step_based_maturing_lifecycle_prevents_one_step_graduation_and_wake_storm() -> None:
    """Large batches closing >> t_grace concepts in 1 chunk must advance tau by 1 step and train before graduating."""
    from spring_cell.v6 import EXPERT_MATURING

    cfg = SpringV6Config.preset_mini(
        depth=1, n_routed_experts=4, init_active_experts=2, top_k_experts=2,
        compute_dtype="float32", auto_wake=False,
    )
    net = SpringV6Network(cfg, seed=20266093)
    moe = net.blocks[0].moe
    net.wake_experts(1)
    assert int(moe.states[2].item()) == EXPERT_MATURING and int(moe.tau[2].item()) == 0
    exp2_snap = {k: v.clone() for k, v in moe.experts[2].state_dict_arrays("e2_").items()}
    w1_init = moe.experts[2].W1.W.clone()

    # Large batch closing > 150 concepts in a SINGLE step (would instantly graduate under old concept-counted tau!)
    text = "The silver harbor lantern glows beside quiet wooden piers each autumn evening.\n" * 4
    ids = torch.tensor([net.tokenizer.encode(text)[:180]] * 8, dtype=torch.long)
    res1 = net.train_chunk(ids)
    assert int(res1.closed_patches.item()) >= 150
    # After 1 step (tau==0 wake step): tau == 1, still MATURING, cooldown intact, and W/W0/K/U bitwise untouched!
    assert int(moe.tau[2].item()) == 1
    assert int(moe.states[2].item()) == EXPERT_MATURING
    assert int(moe.cooldown_steps.item()) > 0
    for k, prev in exp2_snap.items():
        assert torch.equal(moe.experts[2].state_dict_arrays("e2_")[k], prev), f"tau==0 step mutated {k}"

    # Run t_ramp_steps more steps -> expert must receive non-zero gradient updates while still MATURING
    for _ in range(cfg.t_ramp_steps):
        net.train_chunk(ids)
    assert float((moe.experts[2].W1.W - w1_init).abs().max().item()) > 0.0
    assert int(moe.states[2].item()) == EXPERT_MATURING

    # Finish remaining grace steps -> expert graduates to ACTIVE cleanly
    for _ in range(cfg.t_grace_steps - cfg.t_ramp_steps):
        net.train_chunk(ids)
    assert int(moe.states[2].item()) == EXPERT_ACTIVE

    # Zero-concept chunk leaves tau, cooldown_steps, novel_streak, and post-Hot-Plug states bitwise unchanged
    net.reset_state(batch_size=1)
    cd_before = int(moe.cooldown_steps.item())
    res0 = net.train_chunk(torch.full((1, 4), PAD_ID, dtype=torch.long))
    assert int(res0.closed_patches.item()) == 0
    assert int(moe.cooldown_steps.item()) == cd_before

    # Post-Hot-Plug zero-concept chunk must NEVER trigger wake even if novel_streak was manually elevated
    net_hp = SpringV6Network(
        SpringV6Config.preset_mini(depth=1, n_routed_experts=2, init_active_experts=2, top_k_experts=2, auto_wake=True),
        seed=20266097,
    )
    net_hp.blocks[0].moe.novel_streak.fill_(4)
    net_hp.add_dormant_experts(2)
    assert int(net_hp.blocks[0].moe.novel_streak.item()) == 0
    # Even if streak >= 3 with dormant experts present, an all-PAD (0-concept) chunk must never wake!
    net_hp.blocks[0].moe.novel_streak.fill_(4)
    st_snap = net_hp.blocks[0].moe.states.clone()
    p_snap = net_hp.blocks[0].moe.prototypes.clone()
    net_hp.reset_state(batch_size=1)
    res_pad = net_hp.train_chunk(torch.full((1, 4), PAD_ID, dtype=torch.long))
    assert int(res_pad.closed_patches.item()) == 0
    assert torch.equal(net_hp.blocks[0].moe.states, st_snap)
    assert torch.equal(net_hp.blocks[0].moe.prototypes, p_snap)
    assert int(net_hp.blocks[0].moe.novel_streak.item()) == 4


def test_dual_ema_auto_wake_fires_on_english_heavy_domain_shift_without_theta_err_hack() -> None:
    """Default SpringV6Config must calibrate on Prose (>4 BPB) and autonomously wake on English-heavy GSM8K."""
    cfg = SpringV6Config.preset_mini(
        depth=2, n_routed_experts=4, init_active_experts=2, top_k_experts=2,
        eta=0.15, eta_mat=0.20, compute_dtype="float32", auto_wake=True,
    )
    net = SpringV6Network(cfg, seed=20266094)
    tok = net.tokenizer
    prose = [
        "Once upon a time, there was a little girl named Lily who loved to play in the sunny park every morning.\n",
        "One day, Tom found a shiny blue shell beside the calm river and carried it home to show his mother.\n",
        "The small brown dog ran happily across the green meadow while bright yellow butterflies danced overhead.\n",
        "Ben and Mia mixed sweet flour, milk, and eggs in a wooden bowl to bake a warm cake for supper.\n",
    ]
    gsm8k = [
        "Natalia sold clips to 48 friends in April and half as many in May. 48/2 = <<48/2=24>>24. 48+24 = <<48+24=72>>72. #### 72\n",
        "Weng earns $12/hr for 50 minutes. 12/60 = $<<12/60=0.2>>0.2/min. 0.2 * 50 = $<<0.2*50=10>>10. #### 10\n",
        "Betty needs $100 and has 100/2 = $<<100/2=50>>50. Parents give $15, grandparents give 15*2 = $<<15*2=30>>30. #### 5\n",
        "Julie reads 12 pages yesterday and 12*2 = <<12*2=24>>24 today from 120 pages. Remaining: 120-36=84, half=42. #### 42\n",
    ]
    bp, _ = tok.collate([tok.encode(d, add_eos=True) for d in prose])
    bm, _ = tok.collate([tok.encode(d, add_eos=True) for d in gsm8k])

    for _ in range(55):
        net.reset_state(bp.shape[0])
        net.train_chunk(bp)

    # 1. Must calibrate cosine envelope at realistic > 0.25 e_norm_ema without false-waking on familiar Prose!
    assert float(net.e_norm_ema.item()) > 0.25
    assert int(net.blocks[0].moe.cos_count[:2].sum().item()) >= 16
    assert all(blk.moe.state_summary()["dormant"] == 2 for blk in net.blocks)

    # 2. Switch to English-heavy GSM8K -> must autonomously wake dormant experts across all layers without theta_err!
    for _ in range(6):
        net.reset_state(bm.shape[0])
        net.train_chunk(bm)
    assert all(blk.moe.state_summary()["dormant"] < 2 for blk in net.blocks)


def test_generate_uses_f64_argmax_and_no_unused_trailing_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    """generate(max_new_bytes=K) must call forward() exactly K times and decode from log_probs_f64 (not probs)."""
    cfg = SpringV6Config.preset_mini(depth=1, compute_dtype="float32")
    net = SpringV6Network(cfg, seed=20266095)
    calls = 0
    orig_forward = net.forward
    forced_id = 4 + ord("Z")

    def _counting_forward(*args: object, **kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        out = orig_forward(*args, **kwargs)  # type: ignore[arg-type]
        # Poison `probs` to favor a different byte while making `log_probs_f64` peak sharply on `forced_id`
        lp = torch.full_like(out["log_probs_f64"], -100.0)  # type: ignore[arg-type]
        lp[:, :, forced_id] = 0.0
        bad_probs = torch.zeros_like(out["probs"])  # type: ignore[arg-type]
        bad_probs[:, :, 4 + ord(" ")] = 1.0
        out["log_probs_f64"] = lp
        out["probs"] = bad_probs
        return out

    monkeypatch.setattr(net, "forward", _counting_forward)
    assert net.generate("Once upon a time", max_new_bytes=0, temperature=0.0) == []
    assert calls == 0

    out_greedy = net.generate("Once upon a time", max_new_bytes=5, temperature=0.0)
    assert out_greedy == [forced_id] * 5
    assert calls == 5  # 1 prompt pass + 4 incremental steps (no wasted 6th forward after 5th byte!)

    calls = 0
    out_sampled = net.generate("Once upon a time", max_new_bytes=3, temperature=0.8)
    assert out_sampled == [forced_id] * 3
    assert calls == 3

    # Invalid temperature must fail fast with TypeError / ValueError
    for bad_t, exc_t in ((float("nan"), ValueError), (float("inf"), ValueError), (-0.1, ValueError), (True, TypeError)):
        with pytest.raises(exc_t):
            net.generate("Once upon a time", max_new_bytes=1, temperature=bad_t)  # type: ignore[arg-type]


def test_streaming_iid_prose_no_latchup_and_three_phase_hotplug_auto_wake() -> None:
    """Stream-packed IID Prose (with 2-step hard-Prose burst) at YAML default eta=0.04: 0 false wakes; P2 & P3 wake."""
    import random
    from experiments.datasets import pack_tokens_to_batches

    # Use actual smoke_1m_v6.yaml defaults (eta=0.04, eta_mat=0.06) and real continuous chunk streaming!
    cfg = SpringV6Config.preset_mini(
        depth=2, n_routed_experts=6, init_active_experts=4, top_k_experts=2,
        eta=0.04, eta_mat=0.06, alpha_k=0.014, shared_alpha_k_mult=0.6,
        k_locked_threshold=0.30, compute_dtype="float32", auto_wake=True,
    )
    net = SpringV6Network(cfg, seed=20266096)
    tok = net.tokenizer
    rng = random.Random(20266096)
    prose_pool = [
        f"Story {i}: Once upon a time, {n} walked across the {p} carrying a {o} in soft autumn light.\n"
        for i, (n, p, o) in enumerate([
            ("Lily", "sunny meadow", "painted basket"), ("Tom", "wooden bridge", "blue shell"),
            ("Mia", "stone orchard", "woven lantern"), ("Ben", "harbor pier", "warm loaf"),
            ("Clara", "forest trail", "copper compass"), ("Owen", "valley river", "wooden boat"),
            ("Nora", "flower garden", "glass marble"), ("Sam", "bakery door", "bundle of herbs"),
            ("Eva", "lakeside dock", "paper kite"), ("Leo", "cedar grove", "brass whistle"),
            ("Ada", "cobbled lane", "red scarf"), ("Max", "green pasture", "watering can"),
        ])
    ]
    hard_prose = [
        "Although the archipelago's chronometer remained immaculate, the hydrographer catalogued barometric anomalies.\n",
        "Consequently, the conservatory's botanists transplanted fragile alpine specimens into subterranean terrariums.\n",
        "Meanwhile, the municipal archivist cross-referenced nineteenth-century maritime ledgers documenting schooners.\n",
        "Nevertheless, the cartographer sketched intricate contour elevations along the escarpment in sepia ink.\n",
    ]
    gsm8k_pool = [
        "Natalia sold clips to 48 friends in April and half as many in May. 48/2 = <<48/2=24>>24. 48+24 = <<48+24=72>>72. #### 72\n",
        "Weng earns $12/hr for 50 minutes. 12/60 = $<<12/60=0.2>>0.2/min. 0.2 * 50 = $<<0.2*50=10>>10. #### 10\n",
        "Betty needs $100 and has 100/2 = $<<100/2=50>>50. Parents give $15, grandparents give 15*2 = $<<15*2=30>>30. #### 5\n",
        "Julie reads 12 pages yesterday and 12*2 = <<12*2=24>>24 today from 120 pages. Remaining: 120-36=84, half=42. #### 42\n",
        "A train travels 75 mph for 3 hours and 60 mph for 2 hours: 75*3+60*2 = <<225+120=345>>345 miles total. #### 345\n",
        "Sarah buys 4 notebooks at $3.50 and 6 pens at $1.25: 14.00 + 7.50 = <<14+7.5=21.5>>21.50 dollars spent. #### 21.5\n",
    ]
    code_pool = [
        "Write a Python function to sum positive integers.\ndef sum_pos(vals: list[int]) -> int:\n    return sum(v for v in vals if v > 0)\n",
        "Write a Python function to invert a dictionary.\ndef invert_dict(d: dict[str, int]) -> dict[int, str]:\n    return {v: k for k, v in d.items()}\n",
        "Write a Python function to compute factorial.\ndef fact(n: int) -> int:\n    out = 1\n    for i in range(2, n + 1):\n        out *= i\n    return out\n",
        "Write a Python function to flatten nested lists.\ndef flatten(rows: list[list[int]]) -> list[int]:\n    return [item for row in rows for item in row]\n",
        "Write a Python function to count characters.\ndef char_freq(s: str) -> dict[str, int]:\n    counts: dict[str, int] = {}\n    for ch in s:\n        counts[ch] = counts.get(ch, 0) + 1\n    return counts\n",
        "Write a Python function to check palindromes.\ndef is_pal(text: str) -> bool:\n    clean = text.lower().replace(' ', '')\n    return clean == clean[::-1]\n",
    ]

    def _pack_stream(pool: list[str], n_steps: int) -> list[torch.Tensor]:
        toks: list[int] = []
        while len(toks) < n_steps * 4 * 128 + 1024:
            toks.extend(tok.encode(rng.choice(pool), add_eos=True))
        return pack_tokens_to_batches(toks, batch_size=4, chunk_bytes=128, drop_last=True)[:n_steps]

    b_prose = _pack_stream(prose_pool, 90)
    b_hard = _pack_stream(hard_prose, 2)
    b_math = _pack_stream(gsm8k_pool, 75)
    b_code = _pack_stream(code_pool, 10)

    # Phase 1: 90 streamed IID Prose chunks with a 2-step arcane Prose outlier burst at steps 70-71
    cnt_at_60 = 0
    net.reset_state(batch_size=4)
    for s in range(90):
        net.train_chunk(b_hard[s - 70] if s in (70, 71) else b_prose[s])
        if s == 60:
            cnt_at_60 = int(net.blocks[0].moe.cos_count[:4].sum().item())

    # Calibration must keep advancing past step 60 (no truncation-ratchet freeze!) with 0 false wakes!
    assert int(net.blocks[0].moe.cos_count[:4].sum().item()) > cnt_at_60 + 200
    assert all(blk.moe.state_summary()["dormant"] == 2 for blk in net.blocks)

    # Phase 2: 75 streamed GSM8K chunks -> must wake [4, 5], graduate, finish cooldown, and calibrate them
    net.reset_state(batch_size=4)
    for b in b_math:
        net.train_chunk(b)
    assert all(blk.moe.state_summary()["dormant"] == 0 for blk in net.blocks)
    assert all(int(blk.moe.cos_count[4:6].sum().item()) >= 16 for blk in net.blocks)

    # Hot-Plug +2 -> Phase 3 streamed Python Code -> must wake Hot-Plugged [6, 7] autonomously at eta=0.04!
    net.add_dormant_experts(2)
    net.reset_state(batch_size=4)
    for b in b_code:
        net.train_chunk(b)
    assert all(blk.moe.state_summary()["dormant"] == 0 for blk in net.blocks)

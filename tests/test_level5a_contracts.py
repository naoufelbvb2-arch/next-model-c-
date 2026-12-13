"""Contract, validation, encoding, Softmax-CE, generation, Hot-Plug, and checkpoint tests (Level 5A, v5.0.0-locked)."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from spring_cell.language_config import LanguageSpringConfig
from spring_cell.language_layer import SoftmaxVocabHead
from spring_cell.language_network import CHECKPOINT_SCHEMA_VERSION, LanguageSpringNetwork
from spring_cell.language_vocab import (
    BOS_TOKEN,
    CODE_DOMAIN_TOKEN,
    EOS_TOKEN,
    MATH_DOMAIN_TOKEN,
    PAD_TOKEN,
    TEXT_DOMAIN_TOKEN,
    LanguageVocab,
    OneHotTokenEncoder,
    TokenEncoder,
)
from spring_cell.layer import activation_exact_deriv_vec
from spring_cell.temporal_topk_config import TemporalTopKConfig


def _sample_vocab() -> LanguageVocab:
    return LanguageVocab.from_corpus(
        [
            [TEXT_DOMAIN_TOKEN, "cat", "eats", "fish", EOS_TOKEN],
            [MATH_DOMAIN_TOKEN, "2", "+", "3", "=", "5", EOS_TOKEN],
            [CODE_DOMAIN_TOKEN, "let", "x", "=", "2", ";", "ret", "x", EOS_TOKEN],
        ]
    )


def test_vocab_and_onehot_encoder_contracts() -> None:
    """LanguageVocab and OneHotTokenEncoder enforce deterministic mapping, orthogonality, and immutability."""
    vocab = _sample_vocab()
    assert vocab.size == len(vocab)
    assert vocab.pad_id == 0
    assert vocab.bos_id == 1
    assert vocab.eos_id == 2
    assert PAD_TOKEN in vocab and BOS_TOKEN in vocab and EOS_TOKEN in vocab

    ids = vocab.encode_tokens([TEXT_DOMAIN_TOKEN, "cat", "eats", "fish", EOS_TOKEN])
    assert vocab.decode_ids(ids) == [TEXT_DOMAIN_TOKEN, "cat", "eats", "fish", EOS_TOKEN]
    assert LanguageVocab.from_dict(vocab.to_dict()) == vocab

    enc = OneHotTokenEncoder(vocab.size)
    assert isinstance(enc, TokenEncoder)
    assert enc.vocab_size == vocab.size
    assert enc.embed_dim == vocab.size
    assert enc.encoder_type == "one_hot"

    eye_mat = np.vstack([enc.encode(i) for i in range(vocab.size)])
    assert eye_mat.dtype == np.float64
    assert np.array_equal(eye_mat @ eye_mat.T, np.eye(vocab.size, dtype=np.float64))

    # Mutating returned vector does not mutate encoder internal eye matrix.
    vec = enc.encode(0)
    vec[0] = 99.0
    assert float(enc.encode(0)[0]) == 1.0

    with pytest.raises(ValueError):
        LanguageVocab(["only_one"])
    with pytest.raises(ValueError):
        LanguageVocab(["a", "a"])
    with pytest.raises(ValueError):
        LanguageVocab(["a", ""])
    with pytest.raises(KeyError):
        vocab.token_to_id("<UNKNOWN>")
    with pytest.raises(IndexError):
        vocab.id_to_token(vocab.size)
    with pytest.raises(ValueError):
        enc.encode(-1)
    with pytest.raises(TypeError):
        enc.encode(True)  # type: ignore[arg-type]


def test_language_config_defaults_immutability_and_serialization() -> None:
    """LanguageSpringConfig inherits v4.3.1 defaults, adds Level 5A fields, is frozen, and round-trips JSON."""
    cfg = LanguageSpringConfig()
    assert isinstance(cfg, TemporalTopKConfig)
    assert cfg.top_k == 12
    assert cfg.b_wake == 8
    assert cfg.t_grace == 800
    assert cfg.t_cooldown == 800
    assert cfg.sim_threshold == 0.30
    assert cfg.freeze_output_bias is True
    assert cfg.g_tok == 1.0
    assert cfg.gamma_onset == 0.60
    assert cfg.ce_eps == 1e-12
    assert cfg.k_locked_threshold == 0.70

    reloaded = LanguageSpringConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert reloaded == cfg

    with pytest.raises(FrozenInstanceError):
        cfg.g_tok = 2.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"g_tok": 0.0},
        {"g_tok": -0.5},
        {"g_tok": float("nan")},
        {"g_tok": float("inf")},
        {"g_tok": True},
        {"gamma_onset": 0.0},
        {"gamma_onset": 1.0},
        {"gamma_onset": -0.2},
        {"gamma_onset": False},
        {"ce_eps": 0.0},
        {"ce_eps": 0.1},
        {"ce_eps": True},
        {"k_locked_threshold": 0.0},
        {"k_locked_threshold": 1.1},
        {"k_locked_threshold": False},
    ],
)
def test_language_config_rejects_invalid_bounds(kwargs: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        LanguageSpringConfig(**kwargs)  # type: ignore[arg-type]


def test_onehot_hidden_init_uses_g_tok_without_sqrt_v_or_beta_scaling() -> None:
    """First hidden layer W^(1) uses std = g_tok (no 1/sqrt(V), no 1/beta_j) on initial and woken cells."""
    vocab = LanguageVocab([f"t{i}" for i in range(64)])
    cfg = LanguageSpringConfig(g_tok=1.0, auto_wake=False)
    net = LanguageSpringNetwork(vocab, hidden_sizes=[600], init_active_counts=[300], config=cfg, seed=5001)
    hid = net.hidden_layers[0]

    # Check empirical std across EACH of the 4 cyclic lambda slots independently (~1.0, NOT 1/beta_j or 1/sqrt(64)=0.125).
    for slot_idx in range(4):
        rows = np.arange(slot_idx, 300, 4)
        slot_std = float(np.std(hid.W[rows]))
        assert abs(slot_std - 1.0) < 0.06

    # DORMANT rows remain bitwise 0.0.
    assert np.array_equal(hid.W[300:], np.zeros((300, 64), dtype=np.float64))

    # Woken cells also follow std = g_tok = 1.0 with bitwise 0.0 outgoing SoftmaxVocabHead columns.
    woken = net.wake_layer_batch(0, 200)
    assert len(woken) == 200
    assert abs(float(np.std(hid.W[woken])) - 1.0) < 0.05
    assert np.array_equal(net.output_head.W[:, woken], np.zeros((64, 200), dtype=np.float64))


def test_softmax_vocab_head_numerical_stability_and_frozen_bias() -> None:
    """SoftmaxVocabHead handles extreme logits without overflow, normalizes E_norm = 1 at z=0, and freezes bias."""
    cfg = LanguageSpringConfig(top_k=4, freeze_output_bias=True)
    rng = np.random.default_rng(5002)
    head = SoftmaxVocabHead(n_inputs=4, vocab_size=10, config=cfg, rng=rng)

    # Zero hidden vector -> zero logits -> uniform probs = 1/10 -> L_CE = ln(10), E_norm = 1.0.
    z0, p0 = head.forward_logits_and_probs(np.zeros(4, dtype=np.float64))
    ce0, en0 = head.cross_entropy_and_norm(z0, target_id=3)
    assert np.allclose(p0, np.full(10, 0.1), atol=1e-15)
    assert math.isclose(ce0, math.log(10.0), abs_tol=1e-12)
    assert math.isclose(en0, 1.0, abs_tol=1e-12)

    # Extreme logits (+1000 / -1000) stay strictly finite and valid probability distribution.
    head.W[0, 0] = 1000.0
    head.W[1, 0] = -1000.0
    z_ext, p_ext = head.forward_logits_and_probs(np.array([1.0, 0.0, 0.0, 0.0]))
    ce_ext, en_ext = head.cross_entropy_and_norm(z_ext, target_id=1)
    assert np.all(np.isfinite(p_ext)) and math.isclose(float(np.sum(p_ext)), 1.0, abs_tol=1e-12)
    assert math.isfinite(ce_ext) and math.isfinite(en_ext) and ce_ext > 100.0

    # Frozen output bias stays bitwise 0.0 across updates and relax().
    vocab = _sample_vocab()
    net = LanguageSpringNetwork(vocab, hidden_sizes=[8], init_active_counts=[6], config=cfg, seed=5003)
    for _ in range(10):
        net.reset_state()
        net.step(0, target_id=1)
    net.relax(steps=5)
    assert np.array_equal(net.output_head.b, np.zeros(vocab.size, dtype=np.float64))
    assert np.array_equal(net.output_head.b0, np.zeros(vocab.size, dtype=np.float64))
    assert np.array_equal(net.output_head.kb, np.zeros(vocab.size, dtype=np.float64))


def test_softmax_ce_pc_inference_gradient_matches_finite_differences() -> None:
    """PC inference negative gradient under Softmax-CE free energy matches central finite differences."""
    vocab = _sample_vocab()
    cfg = LanguageSpringConfig(top_k=4, sim_threshold=-1.0, auto_wake=False)
    net = LanguageSpringNetwork(vocab, hidden_sizes=[6, 6], init_active_counts=[5, 5], config=cfg, seed=5004)
    rng = np.random.default_rng(50040)

    net.observe(0)
    net.observe(3)
    v_prev_list = [layer.v.copy() for layer in net.hidden_layers]
    route_masks = [
        np.array([True, False, True, True, False, False], dtype=np.bool_),
        np.array([False, True, True, False, True, False], dtype=np.bool_),
    ]
    x = net.encoder.encode(4)
    target_id = 5
    y_onehot = np.zeros(vocab.size, dtype=np.float64)
    y_onehot[target_id] = 1.0

    mus = [
        x.copy(),
        np.where(route_masks[0], rng.uniform(-0.6, 0.6, size=6), 0.0),
        np.where(route_masks[1], rng.uniform(-0.6, 0.6, size=6), 0.0),
    ]
    h_errs, h_thetas, out_err, _ = net._evaluate_errors_and_energy(
        mus, v_prev_list, route_masks, y_onehot, target_id
    )
    g_eff_1 = np.where(route_masks[1], net.hidden_layers[1].gates(), 0.0)
    betas_1 = net.hidden_layers[1].betas
    f_prime_1 = activation_exact_deriv_vec(h_thetas[1], cfg.activation)

    analytic_deltas = [
        -h_errs[0] + net.hidden_layers[1].W.T @ (h_errs[1] * g_eff_1 * betas_1 * f_prime_1),
        -h_errs[1] + net.output_head.W.T @ out_err,
    ]
    eps = 1e-6
    for l_idx in range(2):
        for j in np.flatnonzero(route_masks[l_idx]):
            mus_p = [m.copy() for m in mus]
            mus_m = [m.copy() for m in mus]
            mus_p[l_idx + 1][j] += eps
            mus_m[l_idx + 1][j] -= eps
            _, _, _, e_p = net._evaluate_errors_and_energy(
                mus_p, v_prev_list, route_masks, y_onehot, target_id
            )
            _, _, _, e_m = net._evaluate_errors_and_energy(
                mus_m, v_prev_list, route_masks, y_onehot, target_id
            )
            neg_grad_fd = -(e_p - e_m) / (2.0 * eps)
            assert math.isclose(float(analytic_deltas[l_idx][j]), neg_grad_fd, abs_tol=1e-7, rel_tol=1e-6)


def test_generate_is_strictly_read_only_and_supports_greedy_and_top_p() -> None:
    """generate() never mutates persistent state, stops on eos_id, and supports deterministic greedy & top_p."""
    vocab = _sample_vocab()
    cfg = LanguageSpringConfig(top_k=6, auto_wake=False)
    net = LanguageSpringNetwork(vocab, hidden_sizes=[8], init_active_counts=[6], config=cfg, seed=5005)
    seq = vocab.encode_tokens([TEXT_DOMAIN_TOKEN, "cat", "eats", "fish", EOS_TOKEN])
    for _ in range(15):
        net.train_sequence(seq, loss_start_idx=2)

    hid = net.hidden_layers[0]
    snap = (
        hid.W.copy(),
        hid.K.copy(),
        hid.prototypes.copy(),
        hid.proto_steps.copy(),
        hid.tau.copy(),
        hid.error_ema.copy(),
        net.output_head.W.copy(),
        net.output_error_ema,
        net.controller.cooldown_remaining,
    )

    prompt = vocab.encode_tokens([TEXT_DOMAIN_TOKEN, "cat"])
    g1 = net.generate(prompt, max_new_tokens=6, temperature=0.0, eos_id=vocab.eos_id)
    g2 = net.generate(prompt, max_new_tokens=6, temperature=0.0, eos_id=vocab.eos_id)
    assert g1 == g2
    assert 1 <= len(g1) <= 6

    s1 = net.generate(prompt, max_new_tokens=4, temperature=0.8, top_p=0.9, rng=np.random.default_rng(77))
    s2 = net.generate(prompt, max_new_tokens=4, temperature=0.8, top_p=0.9, rng=np.random.default_rng(77))
    assert s1 == s2

    # Persistent state strictly untouched bitwise after generate().
    assert np.array_equal(hid.W, snap[0])
    assert np.array_equal(hid.K, snap[1])
    assert np.array_equal(hid.prototypes, snap[2])
    assert np.array_equal(hid.proto_steps, snap[3])
    assert np.array_equal(hid.tau, snap[4])
    assert np.array_equal(hid.error_ema, snap[5])
    assert np.array_equal(net.output_head.W, snap[6])
    assert net.output_error_ema == snap[7]
    assert net.controller.cooldown_remaining == snap[8]


def test_hotplug_expand_validation_cyclic_lambdas_and_capacity_report() -> None:
    """expand_dormant_pool validates bounds, continues cyclic lambda_bank, and updates capacity_report."""
    vocab = _sample_vocab()
    cfg = LanguageSpringConfig(top_k=8, k_locked_threshold=0.70, auto_wake=False)
    net = LanguageSpringNetwork(vocab, hidden_sizes=[6], init_active_counts=[4], config=cfg, seed=5006)
    hid = net.hidden_layers[0]
    hid.K[0, :] = 0.85  # locked (>= 0.70)
    hid.K[1, :] = 0.70  # locked (== 0.70)
    hid.K[2, :] = 0.30  # plastic (< 0.70)
    hid.K[3, :] = 0.00  # plastic
    net.wake_layer_batch(0, 1)  # 1 maturing, 1 dormant

    rep_before = net.capacity_report()[0]
    assert rep_before == {
        "total": 6,
        "active_locked": 2,
        "active_plastic": 2,
        "maturing": 1,
        "dormant": 1,
    }

    with pytest.raises(ValueError):
        net.expand_dormant_pool(layer_idx=1, num_new_cells=4)  # output layer forbidden
    with pytest.raises(ValueError):
        net.expand_dormant_pool(layer_idx=-1, num_new_cells=4)
    with pytest.raises(ValueError):
        net.expand_dormant_pool(layer_idx=0, num_new_cells=0)
    with pytest.raises(ValueError):
        net.expand_dormant_pool(layer_idx=0, num_new_cells=-2)
    with pytest.raises(ValueError):
        net.expand_dormant_pool(layer_idx=0, num_new_cells=True)  # type: ignore[arg-type]

    net.expand_dormant_pool(layer_idx=0, num_new_cells=5)
    assert net.hidden_sizes == (11,)
    expected_new_lams = [cfg.lambda_bank[(6 + i) % len(cfg.lambda_bank)] for i in range(5)]
    assert np.allclose(hid.lambdas[6:], expected_new_lams, atol=1e-15)
    assert np.array_equal(hid.W[6:], np.zeros((5, vocab.size), dtype=np.float64))
    assert np.array_equal(net.output_head.W[:, 6:], np.zeros((vocab.size, 5), dtype=np.float64))

    rep_after = net.capacity_report()[0]
    assert rep_after == {
        "total": 11,
        "active_locked": 2,
        "active_plastic": 2,
        "maturing": 1,
        "dormant": 6,
    }


def test_checkpoint_excludes_working_memory_and_validates_schema(tmp_path: Path) -> None:
    """Saved .npz checkpoint loads with allow_pickle=False, omits working memory, and rejects bad schema."""
    vocab = _sample_vocab()
    net = LanguageSpringNetwork(vocab, hidden_sizes=[8], init_active_counts=[4], seed=5007)
    net.observe(0)
    net.observe(3)
    assert net.hidden_layers[0].ctx_step == 2
    assert float(np.max(np.abs(net.hidden_layers[0].v))) > 0.0

    ckpt = tmp_path / "model.npz"
    net.save_checkpoint(ckpt)

    with np.load(ckpt, allow_pickle=False) as archive:
        keys = set(archive.files)
        for forbidden in ("h0_v", "h0_psi", "h0_x_bar", "h0_ctx_trace", "h0_ctx_step"):
            assert forbidden not in keys
        meta = json.loads(archive["metadata_utf8"].tobytes().decode("utf-8"))
        assert meta["schema_version"] == CHECKPOINT_SCHEMA_VERSION

    loaded = LanguageSpringNetwork.load_checkpoint(ckpt)
    assert loaded.hidden_layers[0].ctx_step == 0
    assert np.array_equal(loaded.hidden_layers[0].v, np.zeros(8, dtype=np.float64))
    assert np.array_equal(loaded.hidden_layers[0].ctx_trace, np.zeros(vocab.size, dtype=np.float64))

    # Tamper with schema_version and verify loud rejection.
    bad_ckpt = tmp_path / "bad_schema.npz"
    with np.load(ckpt, allow_pickle=False) as archive:
        payload = {k: archive[k] for k in archive.files}
    meta["schema_version"] = "0.0.0-invalid"
    payload["metadata_utf8"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    np.savez(bad_ckpt, **payload)
    with pytest.raises(ValueError, match="schema_version"):
        LanguageSpringNetwork.load_checkpoint(bad_ckpt)

"""Mandatory Level 5A invariant tests (`test_L5A_01` through `test_L5A_06`, Spec v5.0.0-locked)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from spring_cell import CellState
from spring_cell.language_config import LanguageSpringConfig
from spring_cell.language_network import LanguageSpringNetwork
from spring_cell.language_vocab import (
    CODE_DOMAIN_TOKEN,
    EOS_TOKEN,
    MATH_DOMAIN_TOKEN,
    TEXT_DOMAIN_TOKEN,
    LanguageVocab,
)
from spring_cell.layer import activation_exact_deriv_vec


def _build_three_domain_vocab() -> LanguageVocab:
    return LanguageVocab.from_corpus(
        [
            [TEXT_DOMAIN_TOKEN, "cat", "eats", "fish", EOS_TOKEN],
            [TEXT_DOMAIN_TOKEN, "dog", "eats", "bone", EOS_TOKEN],
            [TEXT_DOMAIN_TOKEN, "bird", "eats", "seed", EOS_TOKEN],
            [TEXT_DOMAIN_TOKEN, "cow", "eats", "grass", EOS_TOKEN],
            [MATH_DOMAIN_TOKEN, "2", "+", "3", "=", "5", EOS_TOKEN],
            [MATH_DOMAIN_TOKEN, "2", "+", "4", "=", "6", EOS_TOKEN],
            [MATH_DOMAIN_TOKEN, "3", "+", "4", "=", "7", EOS_TOKEN],
            [MATH_DOMAIN_TOKEN, "5", "-", "2", "=", "3", EOS_TOKEN],
            [MATH_DOMAIN_TOKEN, "6", "-", "2", "=", "4", EOS_TOKEN],
            [MATH_DOMAIN_TOKEN, "6", "-", "4", "=", "2", EOS_TOKEN],
            [CODE_DOMAIN_TOKEN, "let", "x", "=", "2", ";", "ret", "x", EOS_TOKEN],
            [CODE_DOMAIN_TOKEN, "let", "y", "=", "4", ";", "ret", "y", EOS_TOKEN],
            [CODE_DOMAIN_TOKEN, "let", "z", "=", "3", ";", "ret", "z", EOS_TOKEN],
            [CODE_DOMAIN_TOKEN, "fn", "a", ":", "use", "a", EOS_TOKEN],
            [CODE_DOMAIN_TOKEN, "fn", "b", ":", "use", "b", EOS_TOKEN],
            [CODE_DOMAIN_TOKEN, "fn", "c", ":", "use", "c", EOS_TOKEN],
        ]
    )


def test_L5A_01_softmax_ce_eligibility_exact_gradient() -> None:
    """5-step (4 observe + 1 step) eligibility trace matches exact Softmax-CE finite-difference gradient < 1e-7 across all 4 lambdas."""
    vocab = LanguageVocab([f"tok_{i}" for i in range(10)])
    cfg = LanguageSpringConfig(top_k=None, freeze_output_bias=False, auto_wake=False)
    net = LanguageSpringNetwork(vocab, hidden_sizes=[4], init_active_counts=[4], config=cfg, seed=20265001)
    hid = net.hidden_layers[0]
    assert np.allclose(hid.lambdas, [0.00, 0.60, 0.85, -0.80], atol=1e-15)

    seq_tokens = [1, 3, 5, 2, 7]  # 4 observe + 1 step
    target_id = 4

    def _eval_ce_loss() -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        net.reset_state()
        for tok in seq_tokens[:-1]:
            net.observe(tok)
        x_last = net.encoder.encode(seq_tokens[-1])
        h_last, theta_last, route_last, _ = hid.forward_temporal(x_last)
        logits, probs = net.output_head.forward_logits_and_probs(h_last)
        ce, _ = net.output_head.cross_entropy_and_norm(logits, target_id)
        y_oh = np.zeros(vocab.size, dtype=np.float64)
        y_oh[target_id] = 1.0
        e_fwd = y_oh - probs
        g_eff = np.where(route_last, hid.gates(), 0.0)
        f_prime = activation_exact_deriv_vec(theta_last, cfg.activation)
        # Exact d(L_CE)/d(W_ji) = -[(W_out^T @ e_fwd)_j * g_eff_j * f'(theta_j) * psi_ji]
        d_h = net.output_head.W.T @ e_fwd
        analytic_grad = -((d_h * g_eff * f_prime)[:, None] * hid.psi)
        return ce, analytic_grad, hid.psi.copy(), theta_last.copy()

    _, analytic_grad, _, _ = _eval_ce_loss()
    eps = 1e-6
    max_err = 0.0
    w_orig = hid.W.copy()
    for j in range(4):
        for tok_i in set(seq_tokens):
            hid.W = w_orig.copy()
            hid.W[j, tok_i] += eps
            ce_p, _, _, _ = _eval_ce_loss()

            hid.W = w_orig.copy()
            hid.W[j, tok_i] -= eps
            ce_m, _, _, _ = _eval_ce_loss()

            fd_grad = (ce_p - ce_m) / (2.0 * eps)
            max_err = max(max_err, abs(float(analytic_grad[j, tok_i]) - fd_grad))
    hid.W = w_orig
    assert max_err < 1e-7


def test_L5A_02_softmax_ce_energy_descent() -> None:
    """Monotonic Softmax-CE free-energy descent F(s+1) <= F(s) + 1e-12 and F_final < 0.5 * F_0 under stress weights."""
    vocab = LanguageVocab([f"w{i}" for i in range(12)])
    cfg = LanguageSpringConfig(top_k=6, sim_threshold=-1.0, t_infer=25, auto_wake=False)
    net = LanguageSpringNetwork(vocab, hidden_sizes=[8, 8], init_active_counts=[8, 8], config=cfg, seed=20265002)
    rng = np.random.default_rng(202650020)

    for layer in net.hidden_layers:
        layer.W = rng.normal(0.0, 2.0, size=layer.W.shape).astype(np.float64)
        layer.b[:] = 0.0
    net.output_head.W = rng.normal(0.0, 2.0, size=net.output_head.W.shape).astype(np.float64)
    net.output_head.b[:] = 0.0

    net.observe(0)
    net.observe(3)
    probs_init = net.predict_probs(5)
    # Pick the lowest-probability token as adversarial high-loss stress target.
    target_id = int(np.argmin(probs_init))
    diag = net.step(5, target_id=target_id)

    energies = np.asarray(diag.energy_trace, dtype=np.float64)
    assert energies.size >= 2
    assert np.all(np.isfinite(energies))
    for s in range(energies.size - 1):
        assert energies[s + 1] <= energies[s] + 1e-12
    assert diag.final_energy < diag.initial_energy * 0.5


def test_L5A_03_silent_wake_and_hotplug_zero_perturbation() -> None:
    """Both wake_layer_batch() and expand_dormant_pool() cause exact bitwise 0.0 diff in predict_probs() and generate()."""
    vocab = _build_three_domain_vocab()
    cfg = LanguageSpringConfig(top_k=6, sim_threshold=0.30, proto_warmup_steps=5, auto_wake=False)
    net = LanguageSpringNetwork(vocab, hidden_sizes=[12], init_active_counts=[8], config=cfg, seed=20265003)

    seq_text = vocab.encode_tokens([TEXT_DOMAIN_TOKEN, "cat", "eats", "fish", EOS_TOKEN])
    for _ in range(30):
        net.train_sequence(seq_text, loss_start_idx=2)

    prompt = vocab.encode_tokens([TEXT_DOMAIN_TOKEN, "cat"])
    net.reset_state()
    for tok in prompt:
        net.observe(tok)
    probs_before_wake = net.predict_probs()
    peek_before_wake = net.predict_probs(vocab.token_to_id("eats"))
    gen_before_wake = net.generate(prompt, max_new_tokens=5, temperature=0.0, eos_id=vocab.eos_id)

    # 1. Silent Wake
    woken = net.wake_layer_batch(layer_idx=0, count=3)
    assert len(woken) == 3
    assert np.array_equal(net.output_head.W[:, woken], np.zeros((vocab.size, 3), dtype=np.float64))

    net.reset_state()
    for tok in prompt:
        net.observe(tok)
    # Non-vacuous check: woken MATURING cells have non-zero hidden outputs.
    assert float(np.max(np.abs(net._last_hidden_out[woken]))) > 0.0
    probs_after_wake = net.predict_probs()
    peek_after_wake = net.predict_probs(vocab.token_to_id("eats"))
    gen_after_wake = net.generate(prompt, max_new_tokens=5, temperature=0.0, eos_id=vocab.eos_id)

    assert float(np.max(np.abs(probs_after_wake - probs_before_wake))) == 0.0
    assert float(np.max(np.abs(peek_after_wake - peek_before_wake))) == 0.0
    assert gen_after_wake == gen_before_wake

    # 2. Hot-Plug Dormant Pool Expansion (+8 cells: 12 -> 20)
    net.reset_state()
    for tok in prompt:
        net.observe(tok)
    net.expand_dormant_pool(layer_idx=0, num_new_cells=8)
    assert net.hidden_sizes == (20,)
    probs_after_expand = net.predict_probs()
    peek_after_expand = net.predict_probs(vocab.token_to_id("eats"))
    gen_after_expand = net.generate(prompt, max_new_tokens=5, temperature=0.0, eos_id=vocab.eos_id)

    assert float(np.max(np.abs(probs_after_expand - probs_before_wake))) == 0.0
    assert float(np.max(np.abs(peek_after_expand - peek_before_wake))) == 0.0
    assert gen_after_expand == gen_before_wake


def test_L5A_04_temporal_noise_recycling_under_softmax_ce() -> None:
    """9 / 9 temporal pure-noise maturing cells recycle atomically under Softmax-CE (3 seeds x 3 cells)."""
    vocab = LanguageVocab([f"n{i}" for i in range(12)])
    cfg = LanguageSpringConfig(top_k=3, auto_wake=False)

    for seed_idx in range(3):
        net = LanguageSpringNetwork(
            vocab,
            hidden_sizes=[6],
            init_active_counts=[3],
            config=cfg,
            seed=20265004 + seed_idx,
        )
        woken = net.wake_layer_batch(layer_idx=0, count=3)
        assert len(woken) == 3
        rng = np.random.default_rng(202650040 + seed_idx * 17)

        for ep in range(cfg.t_grace):
            net.reset_state()
            net.observe(int(rng.integers(0, vocab.size)))
            net.observe(int(rng.integers(0, vocab.size)))
            net.step(int(rng.integers(0, vocab.size)), target_id=int(rng.integers(0, vocab.size)))
            if ep < cfg.t_grace - 1:
                assert net.maturing_counts()[0] == 3

        hid = net.hidden_layers[0]
        head = net.output_head
        assert net.dormant_counts()[0] == 3
        assert net.maturing_counts()[0] == 0
        assert all(hid.cell_states()[idx] is CellState.DORMANT for idx in woken)
        for arr in (
            hid.W[woken],
            hid.W0[woken],
            hid.K[woken],
            hid.U[woken],
            hid.b[woken],
            hid.b0[woken],
            hid.kb[woken],
            hid.v[woken],
            hid.psi[woken],
            hid.x_bar[woken],
            hid.prototypes[woken],
            hid.proto_steps[woken],
            hid.error_ema[woken],
            hid.benefit_count[woken],
            hid.skill_count[woken],
            head.W[:, woken],
            head.W0[:, woken],
            head.K[:, woken],
            head.U[:, woken],
        ):
            assert np.array_equal(arr, np.zeros_like(arr))


def test_L5A_05_onset_trace_stability_and_context_separation() -> None:
    """Onset marker weight stays >= 0.75 after 50 steps; <MATH> vs <CODE> cosine overlap stays < 0.10 despite shared tokens."""
    vocab = _build_three_domain_vocab()
    cfg = LanguageSpringConfig(top_k=8, sim_threshold=0.30, gamma_onset=0.60, auto_wake=False)
    net = LanguageSpringNetwork(vocab, hidden_sizes=[8], init_active_counts=[8], config=cfg, seed=20265005)
    hid = net.hidden_layers[0]

    # 1. Onset weight stability across 50 generation/observation steps.
    math_id = vocab.token_to_id(MATH_DOMAIN_TOKEN)
    filler_tokens = [tok_id for tok_id in range(vocab.size) if tok_id != math_id]
    net.reset_state()
    net.observe(math_id)
    for step_idx in range(50):
        net.observe(filler_tokens[step_idx % len(filler_tokens)])
    assert hid.ctx_step == 51
    s_hat_50 = hid.ctx_trace / (float(np.linalg.norm(hid.ctx_trace)) + 1e-8)
    assert float(s_hat_50[math_id]) >= 0.75

    # 2. Cross-domain trace cosine similarity between <MATH> and <CODE> sharing '=', '2', '3', '4' is < 0.10.
    math_seq = vocab.encode_tokens([MATH_DOMAIN_TOKEN, "2", "+", "3", "=", "5", EOS_TOKEN])
    code_seq = vocab.encode_tokens([CODE_DOMAIN_TOKEN, "let", "z", "=", "3", ";", "ret", "z", EOS_TOKEN])

    net.reset_state()
    for tok in math_seq:
        net.observe(tok)
    s_math = hid.ctx_trace / (float(np.linalg.norm(hid.ctx_trace)) + 1e-8)

    net.reset_state()
    for tok in code_seq:
        net.observe(tok)
    s_code = hid.ctx_trace / (float(np.linalg.norm(hid.ctx_trace)) + 1e-8)

    cosine_math_code = float(np.dot(s_math, s_code))
    assert cosine_math_code < 0.10

    # 3. Trained <MATH> cells route 100% on <MATH> and 0% on <CODE>.
    for _ in range(40):
        net.train_sequence(math_seq, loss_start_idx=5)
    assert all(int(s) >= cfg.proto_warmup_steps for s in hid.proto_steps)

    net.reset_state()
    for tok in math_seq[:-1]:
        net.observe(tok)
    math_route_frac = float(np.mean(net.last_route_masks[0]))

    net.reset_state()
    for tok in code_seq[:-1]:
        net.observe(tok)
    code_route_frac = float(np.mean(net.last_route_masks[0]))

    assert math_route_frac == 1.0
    assert code_route_frac == 0.0


def test_L5A_06_atomic_checkpoint_roundtrip_parity(tmp_path: Path) -> None:
    """save_checkpoint -> delete -> load_checkpoint yields exact bitwise 0.0 diff in probs, generation, and resumed training."""
    vocab = _build_three_domain_vocab()
    cfg = LanguageSpringConfig(
        top_k=8,
        b_wake=4,
        t_confirm=4,
        t_stagnate=6,
        t_grace=40,
        t_ramp=4,
        t_cooldown=40,
        auto_wake=True,
    )
    net_orig = LanguageSpringNetwork(vocab, hidden_sizes=[16], init_active_counts=[6], config=cfg, seed=20265006)
    net_twin = LanguageSpringNetwork(vocab, hidden_sizes=[16], init_active_counts=[6], config=cfg, seed=20265006)

    seq_a = vocab.encode_tokens([TEXT_DOMAIN_TOKEN, "cat", "eats", "fish", EOS_TOKEN])
    seq_b = vocab.encode_tokens([MATH_DOMAIN_TOKEN, "2", "+", "3", "=", "5", EOS_TOKEN])

    # Phase 1 training on both identical nets (triggering wakes & non-trivial controller / Welford state).
    for ep in range(25):
        seq = seq_a if ep % 2 == 0 else seq_b
        start = 2 if ep % 2 == 0 else 5
        net_orig.train_sequence(seq, loss_start_idx=start)
        net_twin.train_sequence(seq, loss_start_idx=start)

    ckpt_path = tmp_path / "roundtrip.npz"
    net_orig.save_checkpoint(ckpt_path)
    del net_orig

    net_loaded = LanguageSpringNetwork.load_checkpoint(ckpt_path)
    assert net_loaded.hidden_layers[0].ctx_step == 0
    assert np.array_equal(net_loaded.hidden_layers[0].v, np.zeros(16, dtype=np.float64))

    # 1. Exact bitwise 0.0 diff in predict_probs() and identical generate().
    for prompt_tokens in ([TEXT_DOMAIN_TOKEN, "cat"], [MATH_DOMAIN_TOKEN, "2", "+", "3", "="]):
        prompt = vocab.encode_tokens(prompt_tokens)
        net_twin.reset_state()
        net_loaded.reset_state()
        for tok in prompt:
            p_twin = net_twin.observe(tok)
            p_load = net_loaded.observe(tok)
            assert float(np.max(np.abs(p_twin - p_load))) == 0.0
        assert float(np.max(np.abs(net_twin.predict_probs() - net_loaded.predict_probs()))) == 0.0
        g_twin = net_twin.generate(prompt, max_new_tokens=5, temperature=0.0, eos_id=vocab.eos_id)
        g_load = net_loaded.generate(prompt, max_new_tokens=5, temperature=0.0, eos_id=vocab.eos_id)
        assert g_twin == g_load

    # 2. Exact bitwise 0.0 diff across 20 resumed training sequences (including potential wake events).
    for ep in range(20):
        seq = seq_b if ep % 2 == 0 else seq_a
        start = 5 if ep % 2 == 0 else 2
        d_twin = net_twin.train_sequence(seq, loss_start_idx=start)
        d_load = net_loaded.train_sequence(seq, loss_start_idx=start)
        for dt, dl in zip(d_twin, d_load, strict=True):
            assert float(np.max(np.abs(dt.y_pred - dl.y_pred))) == 0.0
            assert dt.forward_mse == dl.forward_mse
            assert dt.output_error_ema == dl.output_error_ema
            assert dt.wake_event == dl.wake_event

    assert np.array_equal(net_twin.hidden_layers[0].W, net_loaded.hidden_layers[0].W)
    assert np.array_equal(net_twin.hidden_layers[0].K, net_loaded.hidden_layers[0].K)
    assert np.array_equal(net_twin.hidden_layers[0].prototypes, net_loaded.hidden_layers[0].prototypes)
    assert np.array_equal(net_twin.output_head.W, net_loaded.output_head.W)

"""Mandatory Level 5B invariant tests (`test_L5B_01` through `test_L5B_06`, Spec v5.2.1-locked)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from spring_cell import CellState
from spring_cell.deep_selective_config import DeepSelectiveConfig
from spring_cell.deep_selective_layer import _tanh_exact_deriv
from spring_cell.deep_selective_network import DeepSelectiveNetwork
from spring_cell.language_vocab import EOS_TOKEN, LanguageVocab


def _build_long_range_vocab() -> LanguageVocab:
    return LanguageVocab.from_corpus(
        [
            ["<RECALL>", "A", "B", "C", "D", "f0", "f1", "f2", "f3", "f4", "f5", "?", EOS_TOKEN],
            ["<OVERWRITE>", "set", "get", "A", "B", "C", "D", EOS_TOKEN],
            ["<BIND>", "var", "same", "next", "run", "A", "B", "C", "D", EOS_TOKEN],
        ]
    )


def test_L5B_01_selective_gate_and_deep_pc_exact_gradients() -> None:
    """Exact < 1e-7 finite-difference checks: (a) D=1 6-step CE, (b) D=3 per-layer dv_t/d(W,b,G,c), (c) D=3 3-path -dF/dmu."""
    vocab = LanguageVocab([f"t{i}" for i in range(10)])
    eps = 1e-6

    # (a) End-to-end D=1 Softmax-CE gradient across 6 steps (5 observe + 1 step) for W, b, G, c (all 4 gate slots).
    cfg_1 = DeepSelectiveConfig(depth=1, top_k=None, freeze_output_bias=False, auto_wake=False)
    net_1 = DeepSelectiveNetwork(vocab, n_columns=4, init_active_columns=4, config=cfg_1, seed=20265101)
    seq_6 = [1, 4, 2, 7, 3, 5]
    tgt_1 = 6
    lay_1 = net_1.layers[0]

    def _run_d1_ce() -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        net_1.reset_state()
        for tok in seq_6:
            net_1.observe(tok)
        logits, probs = net_1.output_head.forward_logits_and_probs(net_1.last_layer_outputs[-1])
        ce, _ = net_1.output_head.cross_entropy_and_norm(logits, tgt_1)
        y_oh = np.zeros(vocab.size, dtype=np.float64)
        y_oh[tgt_1] = 1.0
        d_v = -(net_1.output_head.W.T @ (y_oh - probs)) * _tanh_exact_deriv(lay_1.v)
        return (
            ce,
            d_v[:, None] * lay_1.psi_W,
            d_v * lay_1.psi_b,
            d_v[:, None] * lay_1.psi_G,
            d_v * lay_1.psi_c,
        )

    _, gW_a, gb_a, gG_a, gc_a = _run_d1_ce()
    max_err_a = 0.0
    w0, b0, g0, c0 = lay_1.W.copy(), lay_1.b.copy(), lay_1.G.copy(), lay_1.c.copy()
    for j in range(4):
        for ti in set(seq_6):
            lay_1.W = w0.copy(); lay_1.W[j, ti] += eps; cp, *_ = _run_d1_ce()
            lay_1.W = w0.copy(); lay_1.W[j, ti] -= eps; cm, *_ = _run_d1_ce()
            max_err_a = max(max_err_a, abs(float(gW_a[j, ti]) - (cp - cm) / (2.0 * eps)))
            lay_1.W = w0.copy()

            lay_1.G = g0.copy(); lay_1.G[j, ti] += eps; cp, *_ = _run_d1_ce()
            lay_1.G = g0.copy(); lay_1.G[j, ti] -= eps; cm, *_ = _run_d1_ce()
            max_err_a = max(max_err_a, abs(float(gG_a[j, ti]) - (cp - cm) / (2.0 * eps)))
            lay_1.G = g0.copy()

        lay_1.b = b0.copy(); lay_1.b[j] += eps; cp, *_ = _run_d1_ce()
        lay_1.b = b0.copy(); lay_1.b[j] -= eps; cm, *_ = _run_d1_ce()
        max_err_a = max(max_err_a, abs(float(gb_a[j]) - (cp - cm) / (2.0 * eps)))
        lay_1.b = b0.copy()

        lay_1.c = c0.copy(); lay_1.c[j] += eps; cp, *_ = _run_d1_ce()
        lay_1.c = c0.copy(); lay_1.c[j] -= eps; cm, *_ = _run_d1_ce()
        max_err_a = max(max_err_a, abs(float(gc_a[j]) - (cp - cm) / (2.0 * eps)))
        lay_1.c = c0.copy()

    assert max_err_a < 1e-7

    # (b) Exact per-layer eligibility trace dv_t^(l)/d(W,b,G,c) across ALL 3 layers of D=3 over 5 steps.
    cfg_3 = DeepSelectiveConfig(depth=3, top_k=None, freeze_output_bias=False, auto_wake=False)
    net_3 = DeepSelectiveNetwork(vocab, n_columns=4, init_active_columns=4, config=cfg_3, seed=20265102)
    rng_3 = np.random.default_rng(202651020)
    nd_all = np.ones(4, dtype=np.bool_)
    g_ones = np.ones(4, dtype=np.float64)
    max_err_b = 0.0

    for l_idx, lay in enumerate(net_3.layers):
        xs_seq = [rng_3.uniform(-0.8, 0.8, size=lay.n_inputs) for _ in range(5)]
        in_m = np.ones(lay.n_inputs, dtype=np.bool_)
        res_dummy = np.zeros(4, dtype=np.float64)

        def _run_layer_v() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            lay.reset_state()
            for x_s in xs_seq:
                lay.forward_temporal(
                    x_s,
                    non_dormant_mask=nd_all,
                    g_eff=g_ones,
                    active_input_mask=in_m,
                    residual_in=None if l_idx == 0 else res_dummy,
                )
            return lay.v.copy(), lay.psi_W.copy(), lay.psi_b.copy(), lay.psi_G.copy(), lay.psi_c.copy()

        _, pW, pb, pG, pc = _run_layer_v()
        lw0, lb0, lg0, lc0 = lay.W.copy(), lay.b.copy(), lay.G.copy(), lay.c.copy()
        for j in range(4):
            for i in range(min(4, lay.n_inputs)):
                lay.W = lw0.copy(); lay.W[j, i] += eps; vp, *_ = _run_layer_v()
                lay.W = lw0.copy(); lay.W[j, i] -= eps; vm, *_ = _run_layer_v()
                max_err_b = max(max_err_b, abs(float(pW[j, i]) - float(vp[j] - vm[j]) / (2.0 * eps)))
                lay.W = lw0.copy()

                lay.G = lg0.copy(); lay.G[j, i] += eps; vp, *_ = _run_layer_v()
                lay.G = lg0.copy(); lay.G[j, i] -= eps; vm, *_ = _run_layer_v()
                max_err_b = max(max_err_b, abs(float(pG[j, i]) - float(vp[j] - vm[j]) / (2.0 * eps)))
                lay.G = lg0.copy()

            lay.b = lb0.copy(); lay.b[j] += eps; vp, *_ = _run_layer_v()
            lay.b = lb0.copy(); lay.b[j] -= eps; vm, *_ = _run_layer_v()
            max_err_b = max(max_err_b, abs(float(pb[j]) - float(vp[j] - vm[j]) / (2.0 * eps)))
            lay.b = lb0.copy()

            lay.c = lc0.copy(); lay.c[j] += eps; vp, *_ = _run_layer_v()
            lay.c = lc0.copy(); lay.c[j] -= eps; vm, *_ = _run_layer_v()
            max_err_b = max(max_err_b, abs(float(pc[j]) - float(vp[j] - vm[j]) / (2.0 * eps)))
            lay.c = lc0.copy()

    assert max_err_b < 1e-7

    # (c) Exact 3-path Deep PC gradient -dF/dmu^(l) across ALL 3 layers of D=3.
    net_pc = DeepSelectiveNetwork(vocab, n_columns=6, init_active_columns=5, config=DeepSelectiveConfig(depth=3, top_k=4, sim_threshold=-1.0, auto_wake=False), seed=20265103)
    net_pc.observe(1)
    net_pc.observe(3)
    v_prev_list = [lay.v.copy() for lay in net_pc.layers]
    nd = net_pc.non_dormant_mask()
    route = np.array([True, False, True, True, True, False], dtype=np.bool_)
    g_eff = np.where(route, net_pc.column_gates(), 0.0)
    x = net_pc.encoder.encode(5)
    y_oh = np.zeros(vocab.size, dtype=np.float64)
    y_oh[2] = 1.0
    rng_pc = np.random.default_rng(202651030)
    mus = [x.copy()] + [np.where(route, rng_pc.uniform(-0.7, 0.7, size=6), 0.0) for _ in range(3)]

    h_errs, v_list, alps, dgs, out_err, _ = net_pc._evaluate_deep_errors_and_energy(
        mus, v_prev_list, nd, route, g_eff, y_oh, 2
    )
    deltas = net_pc._compute_three_path_deltas(h_errs, v_list, alps, dgs, out_err, g_eff)

    max_err_c = 0.0
    for l_idx in range(3):
        for j in np.flatnonzero(route):
            mp = [m.copy() for m in mus]; mp[l_idx + 1][j] += eps
            mm = [m.copy() for m in mus]; mm[l_idx + 1][j] -= eps
            *_, ep = net_pc._evaluate_deep_errors_and_energy(mp, v_prev_list, nd, route, g_eff, y_oh, 2)
            *_, em = net_pc._evaluate_deep_errors_and_energy(mm, v_prev_list, nd, route, g_eff, y_oh, 2)
            fd = -(ep - em) / (2.0 * eps)
            max_err_c = max(max_err_c, abs(float(deltas[l_idx][j]) - fd))

    assert max_err_c < 1e-7


def test_L5B_02_deep_residual_energy_descent_and_signal_flow() -> None:
    """Monotonic energy descent F_final < 0.5*F_0 under stress weights on D=3 + deep residual error flow at 0.05x upper weights."""
    vocab = LanguageVocab([f"w{i}" for i in range(12)])

    # (a) Monotonic free-energy descent on D=3 under large stress weights.
    cfg = DeepSelectiveConfig(depth=3, top_k=6, sim_threshold=-1.0, t_infer=25, auto_wake=False)
    net = DeepSelectiveNetwork(vocab, n_columns=8, init_active_columns=8, config=cfg, seed=20265104)
    rng = np.random.default_rng(202651040)
    for lay in net.layers:
        lay.W = rng.normal(0.0, 1.5, size=lay.W.shape).astype(np.float64)
        lay.G = rng.normal(0.0, 0.5, size=lay.G.shape).astype(np.float64)
        lay.b[:] = 0.0
    net.output_head.W = rng.normal(0.0, 1.5, size=net.output_head.W.shape).astype(np.float64)

    net.observe(0)
    net.observe(3)
    target_id = int(np.argmin(net.predict_probs(5)))
    diag = net.step(5, target_id=target_id)

    energies = np.asarray(diag.energy_trace, dtype=np.float64)
    assert energies.size >= 2
    assert np.all(np.isfinite(energies))
    for s in range(energies.size - 1):
        assert energies[s + 1] <= energies[s] + 1e-12
    assert diag.final_energy < diag.initial_energy * 0.5

    # (b) Signal flow reaches Layer 1 cleanly even when upper-layer weights W^(2,3), G^(2,3) are scaled by 0.05x!
    net_flow = DeepSelectiveNetwork(vocab, n_columns=8, init_active_columns=8, config=cfg, seed=20265105)
    for lay in net_flow.layers[1:]:
        lay.W *= 0.05
        lay.G *= 0.05
    net_flow.observe(1)
    net_flow.observe(2)
    w1_before = net_flow.layers[0].W.copy()
    diag_flow = net_flow.step(4, target_id=7)
    w1_delta_norm = float(np.linalg.norm(net_flow.layers[0].W - w1_before))
    assert diag_flow.final_energy < diag_flow.initial_energy
    assert w1_delta_norm > 1e-3  # strong residual signal reached Layer 1 despite 0.05x upper weights


def test_L5B_03_deep_silent_wake_and_column_hotplug_parity() -> None:
    """wake_columns() and expand_dormant_columns(12) produce bitwise 0.0 diff in predict_probs() and generate() across D=3."""
    vocab = _build_long_range_vocab()
    cfg = DeepSelectiveConfig(depth=3, top_k=6, sim_threshold=0.30, proto_warmup_steps=5, auto_wake=False)
    net = DeepSelectiveNetwork(vocab, n_columns=12, init_active_columns=8, config=cfg, seed=20265106)

    seq = vocab.encode_tokens(["<RECALL>", "A", "f0", "f1", "f2", "?", "A", EOS_TOKEN])
    for _ in range(25):
        net.train_sequence(seq, loss_start_idx=6)

    prompt = vocab.encode_tokens(["<RECALL>", "A", "f0", "f1", "f2", "?"])
    net.reset_state()
    for tok in prompt:
        net.observe(tok)
    probs_before = net.predict_probs()
    peek_before = net.predict_probs(vocab.token_to_id("A"))
    gen_before = net.generate(prompt, max_new_tokens=4, temperature=0.0, eos_id=vocab.eos_id)

    # 1. Block-Partitioned Deep Silent Wake
    woken = net.wake_columns(4)
    assert len(woken) == 4
    net.reset_state()
    for tok in prompt:
        net.observe(tok)
    # Non-vacuous check: woken MATURING columns have non-zero activations at ALL 3 layers!
    for l_idx, out_l in enumerate(net.last_layer_outputs):
        assert float(np.max(np.abs(out_l[woken]))) > 0.0, f"Woken columns inactive at layer {l_idx + 1}"

    probs_after_wake = net.predict_probs()
    peek_after_wake = net.predict_probs(vocab.token_to_id("A"))
    gen_after_wake = net.generate(prompt, max_new_tokens=4, temperature=0.0, eos_id=vocab.eos_id)
    assert float(np.max(np.abs(probs_after_wake - probs_before))) == 0.0
    assert float(np.max(np.abs(peek_after_wake - peek_before))) == 0.0
    assert gen_after_wake == gen_before

    # 2. Hot-Plug Column Expansion (+12 columns: 12 -> 24)
    net.reset_state()
    for tok in prompt:
        net.observe(tok)
    net.expand_dormant_columns(12)
    assert net.n_columns == 24
    probs_after_exp = net.predict_probs()
    peek_after_exp = net.predict_probs(vocab.token_to_id("A"))
    gen_after_exp = net.generate(prompt, max_new_tokens=4, temperature=0.0, eos_id=vocab.eos_id)
    assert float(np.max(np.abs(probs_after_exp - probs_before))) == 0.0
    assert float(np.max(np.abs(peek_after_exp - peek_before))) == 0.0
    assert gen_after_exp == gen_before


def test_L5B_04_deep_column_noise_recycling() -> None:
    """9 / 9 pure-noise maturing columns recycle atomically across all 3 layers & output head (3 seeds x 3 columns)."""
    vocab = LanguageVocab([f"n{i}" for i in range(12)])
    cfg = DeepSelectiveConfig(depth=3, top_k=3, auto_wake=False)

    for seed_idx in range(3):
        net = DeepSelectiveNetwork(
            vocab, n_columns=6, init_active_columns=3, config=cfg, seed=20265107 + seed_idx
        )
        woken = net.wake_columns(3)
        assert len(woken) == 3
        rng = np.random.default_rng(202651070 + seed_idx * 19)

        for ep in range(cfg.t_grace):
            net.reset_state()
            net.observe(int(rng.integers(0, vocab.size)))
            net.observe(int(rng.integers(0, vocab.size)))
            net.step(int(rng.integers(0, vocab.size)), target_id=int(rng.integers(0, vocab.size)))
            if ep < cfg.t_grace - 1:
                assert net.maturing_count() == 3

        assert net.dormant_count() == 3
        assert net.maturing_count() == 0
        assert all(net.column_states()[idx] is CellState.DORMANT for idx in woken)
        assert np.array_equal(net.prototypes[woken], np.zeros((3, vocab.size), dtype=np.float64))
        assert np.array_equal(net.proto_steps[woken], np.zeros(3, dtype=np.int64))
        assert np.array_equal(net.benefit_count[woken], np.zeros(3, dtype=np.int64))
        assert np.array_equal(net.skill_count[woken], np.zeros(3, dtype=np.int64))

        for l_idx, lay in enumerate(net.layers):
            for arr in (
                lay.W[woken],
                lay.W0[woken],
                lay.K_W[woken],
                lay.U_W[woken],
                lay.G[woken],
                lay.G0[woken],
                lay.K_G[woken],
                lay.U_G[woken],
                lay.b[woken],
                lay.c[woken],
                lay.v[woken],
                lay.psi_W[woken],
                lay.psi_G[woken],
            ):
                assert np.array_equal(arr, np.zeros_like(arr))
            if l_idx >= 1:
                assert np.array_equal(lay.W[:, woken], np.zeros((6, 3), dtype=np.float64))
                assert np.array_equal(lay.G[:, woken], np.zeros((6, 3), dtype=np.float64))
        assert np.array_equal(net.output_head.W[:, woken], np.zeros((vocab.size, 3), dtype=np.float64))


def test_L5B_05_selective_gate_specialization_and_long_recall() -> None:
    """Selective gate specializes (top-half retention gap > 0.25, all-col mean > 0.10) and solves 14-filler recall with <EOS>."""
    vocab = _build_long_range_vocab()
    keys = [vocab.token_to_id(k) for k in ("A", "B", "C", "D")]
    fillers = [vocab.token_to_id(f"f{i}") for i in range(6)]
    tok_rec = vocab.token_to_id("<RECALL>")
    tok_q = vocab.token_to_id("?")
    tok_eos = vocab.eos_id
    assert tok_eos is not None

    def _sample_recall_14(rng: np.random.Generator) -> tuple[list[int], list[int]]:
        k = int(keys[int(rng.integers(0, len(keys)))])
        fls = [int(fillers[int(rng.integers(0, len(fillers)))]) for _ in range(14)]
        return [tok_rec, k] + fls + [tok_q], [k, tok_eos]

    rng_data = np.random.default_rng(20265108)
    train_eps = [_sample_recall_14(rng_data) for _ in range(1200)]
    eval_eps = [_sample_recall_14(rng_data) for _ in range(40)]

    cfg_sel = DeepSelectiveConfig(depth=3, top_k=8, use_selective_gate=True, auto_wake=False)
    net_sel = DeepSelectiveNetwork(vocab, n_columns=8, init_active_columns=8, config=cfg_sel, seed=202651081)

    cfg_fix = DeepSelectiveConfig(depth=3, top_k=8, use_selective_gate=False, auto_wake=False)
    net_fix = DeepSelectiveNetwork(vocab, n_columns=8, init_active_columns=8, config=cfg_fix, seed=202651081)

    for prompt, comp in train_eps:
        net_sel.train_sequence(prompt + comp, loss_start_idx=len(prompt))
        net_fix.train_sequence(prompt + comp, loss_start_idx=len(prompt))

    net_sel.relax(steps=20)
    net_fix.relax(steps=20)

    # Evaluate exact greedy generation accuracy & per-column Layer 1 gate specialization (retention vs <EOS>).
    sel_hits = 0
    fix_hits = 0
    ak_per_col = np.zeros(8, dtype=np.float64)
    af_per_col = np.zeros(8, dtype=np.float64)

    for prompt, comp in eval_eps:
        if net_sel.generate(prompt, max_new_tokens=3, temperature=0.0, eos_id=tok_eos) == comp:
            sel_hits += 1
        if net_fix.generate(prompt, max_new_tokens=3, temperature=0.0, eos_id=tok_eos) == comp:
            fix_hits += 1

        net_sel.reset_state()
        net_sel.observe(prompt[0])  # <RECALL>
        net_sel.observe(prompt[1])  # key k
        ak_per_col += net_sel.last_layer_alphas[0]
        for f_tok in prompt[2:-1]:
            net_sel.observe(f_tok)
            af_per_col += net_sel.last_layer_alphas[0] / 14.0

    ak_per_col /= float(len(eval_eps))
    af_per_col /= float(len(eval_eps))
    col_gaps = ak_per_col - af_per_col
    top_half_gap = float(np.mean(np.sort(col_gaps)[-4:]))
    all_col_gap = float(np.mean(col_gaps))

    sel_acc = sel_hits / float(len(eval_eps))
    fix_acc = fix_hits / float(len(eval_eps))

    assert sel_acc >= 0.90
    assert fix_acc < 0.70
    assert top_half_gap > 0.25
    assert all_col_gap > 0.10
    assert sel_acc > fix_acc + 0.25


def test_L5B_06_deep_atomic_checkpoint_roundtrip_parity(tmp_path: Path) -> None:
    """save_checkpoint -> delete -> load_checkpoint gives exact bitwise 0.000e+00 parity across D=3."""
    vocab = _build_long_range_vocab()
    cfg = DeepSelectiveConfig(
        depth=3,
        top_k=8,
        b_wake=4,
        t_confirm=4,
        t_stagnate=6,
        t_grace=30,
        t_ramp=4,
        t_cooldown=30,
        auto_wake=True,
    )
    net_orig = DeepSelectiveNetwork(vocab, n_columns=16, init_active_columns=4, config=cfg, seed=20265109)
    net_twin = DeepSelectiveNetwork(vocab, n_columns=16, init_active_columns=4, config=cfg, seed=20265109)

    seq_a = vocab.encode_tokens(["<RECALL>", "A", "f0", "f1", "?", "A", EOS_TOKEN])
    seq_b = vocab.encode_tokens(["<OVERWRITE>", "set", "A", "f2", "set", "C", "f3", "get", "C", EOS_TOKEN])

    for ep in range(20):
        seq = seq_a if ep % 2 == 0 else seq_b
        start = 5 if ep % 2 == 0 else 8
        net_orig.train_sequence(seq, loss_start_idx=start)
        net_twin.train_sequence(seq, loss_start_idx=start)

    ckpt_path = tmp_path / "deep_roundtrip.npz"
    net_orig.save_checkpoint(ckpt_path)
    del net_orig

    net_loaded = DeepSelectiveNetwork.load_checkpoint(ckpt_path)
    assert net_loaded.ctx_step == 0
    for lay in net_loaded.layers:
        assert np.array_equal(lay.v, np.zeros(16, dtype=np.float64))

    for p_toks in (["<RECALL>", "A", "f0", "f1", "?"], ["<OVERWRITE>", "set", "A", "f2", "set", "C", "f3", "get"]):
        prompt = vocab.encode_tokens(p_toks)
        net_twin.reset_state()
        net_loaded.reset_state()
        for tok in prompt:
            assert float(np.max(np.abs(net_twin.observe(tok) - net_loaded.observe(tok)))) == 0.0
        assert float(np.max(np.abs(net_twin.predict_probs() - net_loaded.predict_probs()))) == 0.0
        assert (
            net_twin.generate(prompt, max_new_tokens=3, temperature=0.0, eos_id=vocab.eos_id)
            == net_loaded.generate(prompt, max_new_tokens=3, temperature=0.0, eos_id=vocab.eos_id)
        )

    # Exact bitwise 0.0 parity across 20 resumed training sequences.
    for ep in range(20):
        seq = seq_b if ep % 2 == 0 else seq_a
        start = 8 if ep % 2 == 0 else 5
        d_t = net_twin.train_sequence(seq, loss_start_idx=start)
        d_l = net_loaded.train_sequence(seq, loss_start_idx=start)
        for dt, dl in zip(d_t, d_l, strict=True):
            assert float(np.max(np.abs(dt.y_pred - dl.y_pred))) == 0.0
            assert dt.forward_mse == dl.forward_mse
            assert dt.output_error_ema == dl.output_error_ema
            assert dt.wake_event == dl.wake_event

    for lt, ll in zip(net_twin.layers, net_loaded.layers, strict=True):
        assert np.array_equal(lt.W, ll.W)
        assert np.array_equal(lt.G, ll.G)
        assert np.array_equal(lt.K_W, ll.K_W)
        assert np.array_equal(lt.K_G, ll.K_G)
    assert np.array_equal(net_twin.output_head.W, net_loaded.output_head.W)

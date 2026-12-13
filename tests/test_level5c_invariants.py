"""Mandatory Level 5C invariant tests (`test_L5C_01` through `test_L5C_06`, Spec v5.3.2-locked)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from spring_cell import CellState
from spring_cell.deep_selective_config import DeepSelectiveConfig
from spring_cell.deep_selective_network import DeepSelectiveNetwork
from spring_cell.language_vocab import EOS_TOKEN as L5B_EOS_TOKEN
from spring_cell.language_vocab import LanguageVocab
from spring_cell.torch_realtext_config import TorchRealTextConfig
from spring_cell.torch_realtext_network import TorchRealTextNetwork
from spring_cell.torch_realtext_tokenizer import (
    CODE_TOKEN,
    EOS_TOKEN,
    MATH_TOKEN,
    TEXT_TOKEN,
    ByteLevelTokenizer,
    FixedProjectionEncoder,
    OneHotTorchEncoder,
    SimpleVocabTokenizer,
    TextBatcher,
)


def _sync_level5b_to_torch(np_net: DeepSelectiveNetwork, th_net: TorchRealTextNetwork) -> None:
    """Copy exact float64 persistent state from Level 5B NumPy network into Level 5C Torch network."""
    with torch.no_grad():
        th_net.states = torch.tensor(np_net.states, dtype=torch.int8, device=th_net.device)
        th_net.tau = torch.tensor(np_net.tau, dtype=torch.int64, device=th_net.device)
        th_net.prototypes = torch.tensor(np_net.prototypes, dtype=torch.float64, device=th_net.device)
        th_net.proto_steps = torch.tensor(np_net.proto_steps, dtype=torch.int64, device=th_net.device)
        th_net.benefit_count = torch.tensor(np_net.benefit_count, dtype=torch.int64, device=th_net.device)
        th_net.benefit_mean = torch.tensor(np_net.benefit_mean, dtype=torch.float64, device=th_net.device)
        th_net.benefit_m2 = torch.tensor(np_net.benefit_m2, dtype=torch.float64, device=th_net.device)
        th_net.skill_count = torch.tensor(np_net.skill_count, dtype=torch.int64, device=th_net.device)
        th_net.skill_mean = torch.tensor(np_net.skill_mean, dtype=torch.float64, device=th_net.device)
        th_net.skill_m2 = torch.tensor(np_net.skill_m2, dtype=torch.float64, device=th_net.device)
        th_net.output_error_ema = float(np_net.output_error_ema)

        for l_np, l_th in zip(np_net.layers, th_net.layers, strict=True):
            l_th.W = torch.tensor(l_np.W, dtype=torch.float64, device=th_net.device)
            l_th.W0 = torch.tensor(l_np.W0, dtype=torch.float64, device=th_net.device)
            l_th.K_W = torch.tensor(l_np.K_W, dtype=torch.float64, device=th_net.device)
            l_th.U_W = torch.tensor(l_np.U_W, dtype=torch.float64, device=th_net.device)
            l_th.b = torch.tensor(l_np.b, dtype=torch.float64, device=th_net.device)
            l_th.b0 = torch.tensor(l_np.b0, dtype=torch.float64, device=th_net.device)
            l_th.kb = torch.tensor(l_np.kb, dtype=torch.float64, device=th_net.device)
            l_th.G = torch.tensor(l_np.G, dtype=torch.float64, device=th_net.device)
            l_th.G0 = torch.tensor(l_np.G0, dtype=torch.float64, device=th_net.device)
            l_th.K_G = torch.tensor(l_np.K_G, dtype=torch.float64, device=th_net.device)
            l_th.U_G = torch.tensor(l_np.U_G, dtype=torch.float64, device=th_net.device)
            l_th.c = torch.tensor(l_np.c, dtype=torch.float64, device=th_net.device)
            l_th.c0 = torch.tensor(l_np.c0, dtype=torch.float64, device=th_net.device)
            l_th.kc = torch.tensor(l_np.kc, dtype=torch.float64, device=th_net.device)
            l_th.error_ema = torch.tensor(l_np.error_ema, dtype=torch.float64, device=th_net.device)
            l_th.set_active_input_mask(torch.tensor(l_np.active_input_mask(), dtype=torch.bool, device=th_net.device))

        th_net.output_head.W = torch.tensor(np_net.output_head.W, dtype=torch.float64, device=th_net.device)
        th_net.output_head.W0 = torch.tensor(np_net.output_head.W0, dtype=torch.float64, device=th_net.device)
        th_net.output_head.K = torch.tensor(np_net.output_head.K, dtype=torch.float64, device=th_net.device)
        th_net.output_head.U = torch.tensor(np_net.output_head.U, dtype=torch.float64, device=th_net.device)
        th_net.output_head.b = torch.tensor(np_net.output_head.b, dtype=torch.float64, device=th_net.device)
        th_net.output_head.b0 = torch.tensor(np_net.output_head.b0, dtype=torch.float64, device=th_net.device)
        th_net.output_head.kb = torch.tensor(np_net.output_head.kb, dtype=torch.float64, device=th_net.device)
        th_net.output_head.error_ema = torch.tensor(np_net.output_head.error_ema, dtype=torch.float64, device=th_net.device)
        th_net.output_head.set_active_input_mask(
            torch.tensor(np_net.output_head.active_input_mask(), dtype=torch.bool, device=th_net.device)
        )


def _assert_zero_autograd_runtime(net: TorchRealTextNetwork) -> None:
    tensors: list[torch.Tensor] = [
        net.encoder.weight_matrix,
        net.prototypes,
        net.ctx_trace,
        net.output_head.W,
        net.output_head.W0,
        net.output_head.K,
        net.output_head.U,
        net.output_head.b,
        net.output_head.b0,
        net.output_head.kb,
        net.output_head.error_ema,
    ]
    for lay in net.layers:
        tensors.extend(
            [
                lay.W, lay.W0, lay.K_W, lay.U_W, lay.b, lay.b0, lay.kb,
                lay.G, lay.G0, lay.K_G, lay.U_G, lay.c, lay.c0, lay.kc,
                lay.v, lay.psi_W, lay.psi_b, lay.psi_G, lay.psi_c, lay.x_bar, lay.error_ema,
            ]
        )
    for t in tensors:
        assert t.requires_grad is False
        assert t.grad_fn is None


def test_L5C_01_golden_parity_with_level5b_and_zero_autograd_guard() -> None:
    """AST + runtime Zero-Autograd guard AND < 1e-12 golden parity against Level 5B NumPy across D=3."""
    # Part A: Static AST verification of the Strict Zero-Autograd Contract across all 4 Level 5C source files.
    src_dir = Path(__file__).resolve().parent.parent / "src" / "spring_cell"
    level5c_files = [
        src_dir / "torch_realtext_tokenizer.py",
        src_dir / "torch_realtext_config.py",
        src_dir / "torch_realtext_layer.py",
        src_dir / "torch_realtext_network.py",
    ]
    forbidden_attrs = {"backward", "autograd", "Parameter", "Module", "requires_grad_"}
    for path in level5c_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and (
                "torch.nn" in node.module or "torch.autograd" in node.module
            ):
                raise AssertionError(f"Forbidden autograd/nn import {node.module} in {path.name}")
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, f"Forbidden attribute .{node.attr} in {path.name}"
                if node.attr == "nn" and isinstance(node.value, ast.Name) and node.value.id == "torch":
                    raise AssertionError(f"Forbidden torch.nn access in {path.name}")
                if node.attr == "manual_seed" and isinstance(node.value, ast.Name) and node.value.id == "torch":
                    raise AssertionError(f"Forbidden global torch.manual_seed in {path.name}")
            if isinstance(node, ast.keyword) and node.arg == "requires_grad":
                assert isinstance(node.value, ast.Constant) and node.value.value is False, (
                    f"requires_grad must only be False in {path.name}"
                )

    # Part B: Exact < 1e-12 Golden Parity with Level 5B NumPy (`DeepSelectiveNetwork`) at B=1, float64, OneHot.
    tokens = ["<RECALL>", "<OVERWRITE>", "A", "B", "C", "D", "f0", "f1", "?", "set", "get", L5B_EOS_TOKEN]
    vocab_np = LanguageVocab(tokens)
    tok_th = SimpleVocabTokenizer(tokens, pad_token=None, bos_token=None, eos_token=L5B_EOS_TOKEN)

    cfg_np = DeepSelectiveConfig(depth=3, top_k=6, b_wake=4, gamma_onset=0.60, auto_wake=False)
    cfg_th = TorchRealTextConfig(
        depth=3,
        top_k=6,
        b_wake=4,
        gamma_onset=0.60,
        sigma_e=0.07,
        eta_act=0.12,
        eta_mat=0.15,
        auto_wake=False,
        device="cpu",
        dtype="float64",
    )

    net_np = DeepSelectiveNetwork(vocab_np, n_columns=12, init_active_columns=6, config=cfg_np, seed=20265301)
    net_th = TorchRealTextNetwork(
        n_columns=12,
        init_active_columns=6,
        config=cfg_th,
        tokenizer=tok_th,
        encoder=OneHotTorchEncoder(vocab_np.size, device="cpu", dtype=torch.float64),
        seed=20265301,
    )
    _sync_level5b_to_torch(net_np, net_th)
    _assert_zero_autograd_runtime(net_th)

    seq_1 = vocab_np.encode_tokens(["<RECALL>", "A", "f0", "f1", "?", "A", L5B_EOS_TOKEN])
    seq_2 = vocab_np.encode_tokens(["<OVERWRITE>", "set", "B", "f0", "set", "C", "get", "C", L5B_EOS_TOKEN])

    # Run 15 training steps across multiple episodes and verify < 1e-12 parity on every step!
    max_prob_diff = 0.0
    max_energy_diff = 0.0
    steps_run = 0
    for ep in range(8):
        seq = seq_1 if ep % 2 == 0 else seq_2
        ls = 5 if ep % 2 == 0 else 7
        d_np = net_np.train_sequence(seq, loss_start_idx=ls)
        d_th = net_th.train_sequence(seq, loss_start_idx=ls)
        assert len(d_np) == len(d_th)
        for a, b in zip(d_np, d_th, strict=True):
            steps_run += 1
            max_prob_diff = max(max_prob_diff, float(np.max(np.abs(a.y_pred - b.probs[0].numpy()))))
            max_energy_diff = max(
                max_energy_diff,
                abs(a.initial_energy - b.initial_energy),
                abs(a.final_energy - b.final_energy),
                abs(a.forward_mse - b.forward_e_norm),
                abs(a.output_error_ema - b.output_error_ema),
            )
    assert steps_run >= 15
    assert max_prob_diff < 1e-12
    assert max_energy_diff < 1e-12

    net_np.relax(5)
    net_th.relax(5)

    max_param_diff = 0.0
    for l_np, l_th in zip(net_np.layers, net_th.layers, strict=True):
        for np_arr, th_t in (
            (l_np.W, l_th.W), (l_np.W0, l_th.W0), (l_np.K_W, l_th.K_W), (l_np.U_W, l_th.U_W),
            (l_np.b, l_th.b), (l_np.b0, l_th.b0), (l_np.kb, l_th.kb),
            (l_np.G, l_th.G), (l_np.G0, l_th.G0), (l_np.K_G, l_th.K_G), (l_np.U_G, l_th.U_G),
            (l_np.c, l_th.c), (l_np.c0, l_th.c0), (l_np.kc, l_th.kc), (l_np.error_ema, l_th.error_ema),
        ):
            max_param_diff = max(max_param_diff, float(np.max(np.abs(np_arr - th_t.numpy()))))
    max_param_diff = max(
        max_param_diff,
        float(np.max(np.abs(net_np.output_head.W - net_th.output_head.W.numpy()))),
        float(np.max(np.abs(net_np.output_head.K - net_th.output_head.K.numpy()))),
        float(np.max(np.abs(net_np.prototypes - net_th.prototypes.numpy()))),
    )
    assert max_param_diff < 1e-12

    # wake_columns & expand_dormant_columns parity: identical chosen indices & < 1e-12 probs!
    woken_np = net_np.wake_columns(4)
    woken_th = net_th.wake_columns(4)
    assert woken_np == woken_th

    prompt = vocab_np.encode_tokens(["<RECALL>", "A", "f0", "f1", "?"])
    net_np.reset_state()
    net_th.reset_state(batch_size=1)
    for tok in prompt:
        p_np = net_np.observe(tok)
        p_th = net_th.observe(tok).numpy()
        assert float(np.max(np.abs(p_np - p_th))) < 1e-12

    net_np.expand_dormant_columns(8)
    net_th.expand_dormant_columns(8)
    assert net_np.n_columns == net_th.n_columns == 20
    assert float(np.max(np.abs(net_np.predict_probs() - net_th.predict_probs().numpy()))) < 1e-12

    # Sync freshly initialized woken rows and confirm resumed post-wake training stays < 1e-12!
    _sync_level5b_to_torch(net_np, net_th)
    d_np2 = net_np.train_sequence(seq_1, loss_start_idx=5)
    d_th2 = net_th.train_sequence(seq_1, loss_start_idx=5)
    for a, b in zip(d_np2, d_th2, strict=True):
        assert float(np.max(np.abs(a.y_pred - b.probs[0].numpy()))) < 1e-12
    _assert_zero_autograd_runtime(net_th)


def test_L5C_02_padding_invariant_batching_and_vectorized_energy_descent() -> None:
    """Exact padding invariance (B=1 vs padded unequal-length B=6) + per-sample monotonic energy descent in f64 & f32."""
    tok = ByteLevelTokenizer()
    batcher = TextBatcher(tok, batch_size=6, device="cpu")

    # Part A: Padding invariance between B=1 and padded B=6 (slot 0 active, slots 1..5 masked/padded of varying lengths).
    cfg_f64 = TorchRealTextConfig(depth=3, top_k=8, b_wake=4, auto_wake=False, dtype="float64")
    net_single = TorchRealTextNetwork(n_columns=16, init_active_columns=8, config=cfg_f64, tokenizer=tok, seed=20265302)
    net_batch = TorchRealTextNetwork(n_columns=16, init_active_columns=8, config=cfg_f64, tokenizer=tok, seed=20265302)

    p0, c0 = "A whale lives near ", "the sea."
    ids_1, lm_1 = batcher.collate_pairs([(p0, c0, TEXT_TOKEN)])

    # Construct an unequal-length B=6 batch where slot 0 is (p0, c0) and slots 1..5 are padded/masked!
    padded_pairs = [
        (p0, c0, TEXT_TOKEN),
        ("short", "", MATH_TOKEN),
        ("medium prompt here", "", CODE_TOKEN),
        ("x", "", TEXT_TOKEN),
        ("a much longer prompt string with padding at end!!", "", CODE_TOKEN),
        ("123", "", MATH_TOKEN),
    ]
    ids_6, lm_6 = batcher.collate_pairs(padded_pairs, add_eos=True)
    lm_6[1:, :] = False  # Only slot 0 is supervised; slots 1..5 test unequal lengths + trailing <PAD>.
    assert ids_6.shape[1] > ids_1.shape[1]  # Slot 0 itself now has trailing <PAD> tokens!

    net_single.train_batch(ids_1, lm_1)
    net_batch.train_batch(ids_6, lm_6)

    for l_s, l_b in zip(net_single.layers, net_batch.layers, strict=True):
        assert float(torch.max(torch.abs(l_s.W - l_b.W)).item()) < 1e-12
        assert float(torch.max(torch.abs(l_s.G - l_b.G)).item()) < 1e-12
        assert float(torch.max(torch.abs(l_s.K_W - l_b.K_W)).item()) < 1e-12
        assert float(torch.max(torch.abs(l_s.b - l_b.b)).item()) < 1e-12
        assert float(torch.max(torch.abs(l_s.c - l_b.c)).item()) < 1e-12
    assert float(torch.max(torch.abs(net_single.output_head.W - net_batch.output_head.W)).item()) < 1e-12
    assert float(torch.max(torch.abs(net_single.prototypes - net_batch.prototypes)).item()) < 1e-12

    # Check read-only batched observe invariance: unequal-length sequences match B=1 predictions & freeze on <PAD>.
    prompts = [
        tok.encode("A whale lives near ", domain_token=TEXT_TOKEN),
        tok.encode("calc: 12 + 15 = ", domain_token=MATH_TOKEN),
        tok.encode("def get(item: int): ", domain_token=CODE_TOKEN),
        tok.encode("hi", domain_token=TEXT_TOKEN),
        tok.encode("1+1=", domain_token=MATH_TOKEN),
        tok.encode("x=0", domain_token=CODE_TOKEN),
    ]
    max_t = max(len(p) for p in prompts)
    padded_p = torch.full((6, max_t), tok.pad_id, dtype=torch.long)
    for b_i, p in enumerate(prompts):
        padded_p[b_i, : len(p)] = torch.tensor(p, dtype=torch.long)

    net_batch.reset_state(batch_size=6)
    v_at_end_of_slot3: torch.Tensor | None = None
    ctx_at_end_of_slot3: torch.Tensor | None = None
    for t_i in range(max_t):
        net_batch.observe_batch(padded_p[:, t_i])
        if t_i == len(prompts[3]) - 1:
            v_at_end_of_slot3 = net_batch.layers[0].v[3].clone()
            ctx_at_end_of_slot3 = net_batch.ctx_trace[3].clone()
    assert v_at_end_of_slot3 is not None and ctx_at_end_of_slot3 is not None
    # Slot 3 received <PAD> for all remaining steps -> working memory stayed bitwise frozen!
    assert torch.equal(net_batch.layers[0].v[3], v_at_end_of_slot3)
    assert torch.equal(net_batch.ctx_trace[3], ctx_at_end_of_slot3)
    assert int(net_batch.ctx_step[3].item()) == len(prompts[3])

    probs_batched = net_batch.predict_probs_batch()
    for b_i, p in enumerate(prompts):
        net_single.reset_state(batch_size=1)
        for tid in p:
            net_single.observe(tid)
        p_single = net_single.predict_probs()
        assert float(torch.max(torch.abs(probs_batched[b_i] - p_single)).item()) < 1e-12

    # Part B: Vectorized per-sample backtracking energy descent in BOTH float64 and float32 (B = 6).
    for dt_name in ("float64", "float32"):
        cfg_e = TorchRealTextConfig(
            depth=3, top_k=8, sim_threshold=-1.0, t_infer=25, auto_wake=False, dtype=dt_name
        )
        net_e = TorchRealTextNetwork(n_columns=10, init_active_columns=10, config=cfg_e, tokenizer=tok, seed=20265303)
        gen = torch.Generator(device="cpu").manual_seed(20265304)
        for lay in net_e.layers:
            lay.W = torch.randn(lay.W.shape, generator=gen, dtype=net_e.dtype) * 1.4
            lay.G = torch.randn(lay.G.shape, generator=gen, dtype=net_e.dtype) * 0.4
            lay.b.zero_()
        net_e.output_head.W = torch.randn(net_e.output_head.W.shape, generator=gen, dtype=net_e.dtype) * 1.4

        net_e.reset_state(batch_size=6)
        net_e.observe_batch(torch.tensor([3, 4, 5, 3, 4, 5], dtype=torch.long))
        net_e.observe_batch(torch.tensor([73, 74, 75, 76, 77, 78], dtype=torch.long))
        step_toks = torch.tensor([80, 81, 82, 83, 84, 85], dtype=torch.long)
        probs_pre = net_e.predict_probs_batch(step_toks)
        targets = torch.argmin(probs_pre, dim=-1)  # hardest target independently for each of the 6 samples!

        diag = net_e.step_batch(step_toks, targets)
        assert not isinstance(diag, torch.Tensor)
        trace = diag.per_sample_energy_trace  # (S+1, 6) float64
        assert trace.shape[0] >= 2 and trace.shape[1] == 6
        assert bool(torch.isfinite(trace).all().item())
        for b_i in range(6):
            for s in range(trace.shape[0] - 1):
                f_old = float(trace[s, b_i].item())
                f_new = float(trace[s + 1, b_i].item())
                tol = 1e-12 if dt_name == "float64" else 1e-5 * (1.0 + abs(f_old))
                assert f_new <= f_old + tol
            assert float(trace[-1, b_i].item()) < 0.5 * float(trace[0, b_i].item())


def test_L5C_03_subspace_orthogonality_and_deep_silent_hotplug() -> None:
    """Exact 0.0 control-vs-byte dot product, < 0.10 cross-domain similarity across 50 bytes, and 0.0 silent wake/Hot-Plug."""
    tok = ByteLevelTokenizer()
    enc = FixedProjectionEncoder(vocab_size=264, embed_dim=64, proj_seed=20265305, device="cpu", dtype=torch.float64)
    mat = enc.weight_matrix

    # 1. Exact bitwise 0.0 dot product between all 8 control/domain tokens and all 256 byte tokens.
    cross_dots = torch.matmul(mat[:8], mat[8:].T)
    assert float(torch.max(torch.abs(cross_dots)).item()) == 0.0

    # Control subspace is exact QR-orthonormal I_8.
    ctrl_gram = torch.matmul(mat[:8], mat[:8].T)
    assert float(torch.max(torch.abs(ctrl_gram - torch.eye(8, dtype=torch.float64))).item()) < 1e-14

    # 2. Onset-weighted trace separation across 50 bytes sharing the same English/ASCII alphabet.
    cfg = TorchRealTextConfig(depth=3, top_k=8, b_wake=8, gamma_onset=0.50, auto_wake=False, dtype="float64")
    net = TorchRealTextNetwork(n_columns=16, init_active_columns=8, config=cfg, tokenizer=tok, encoder=enc, seed=20265306)

    shared_tail = " lives near 12 + 15 = 27 and returns item from the pool!"  # > 50 bytes
    assert len(shared_tail.encode("utf-8")) >= 50
    seq_text = tok.encode("A whale" + shared_tail, domain_token=TEXT_TOKEN)
    seq_math = tok.encode("calc: 1" + shared_tail, domain_token=MATH_TOKEN)
    seq_code = tok.encode("def get" + shared_tail, domain_token=CODE_TOKEN)

    def _final_s_hat(seq_ids: list[int]) -> torch.Tensor:
        net.reset_state(batch_size=1)
        for tid in seq_ids:
            net.observe(tid)
        c = net.ctx_trace[0]
        return c / (torch.linalg.vector_norm(c) + 1e-8)

    s_text = _final_s_hat(seq_text)
    s_math = _final_s_hat(seq_math)
    s_code = _final_s_hat(seq_code)

    # Onset stability: domain projection remains strong (> 0.75) after 50+ bytes!
    assert float(torch.dot(s_text, mat[tok.token_to_id(TEXT_TOKEN)]).item()) >= 0.75
    assert float(torch.dot(s_math, mat[tok.token_to_id(MATH_TOKEN)]).item()) >= 0.75

    # Cross-domain cosine similarity < 0.10 across 50+ shared bytes!
    cos_tm = float(torch.dot(s_text, s_math).item())
    cos_tc = float(torch.dot(s_text, s_code).item())
    cos_mc = float(torch.dot(s_math, s_code).item())
    assert abs(cos_tm) < 0.10
    assert abs(cos_tc) < 0.10
    assert abs(cos_mc) < 0.10

    # 3. Zero-Gate Full-Rank Deep Silent Wake (tau=0 -> 0.0 diff despite non-zero W_out[:,woken]; tau=1 -> non-zero all 3 layers)
    #    and Hot-Plug expansion (+16 columns: 16 -> 32 -> 0.0 diff).
    train_seq = tok.encode("A whale lives near the sea.", domain_token=TEXT_TOKEN, add_eos=True)
    for _ in range(15):
        net.train_sequence(train_seq, loss_start_idx=20)

    prompt = tok.encode("A whale lives near ", domain_token=TEXT_TOKEN)
    net.reset_state(batch_size=1)
    for tid in prompt:
        net.observe(tid)
    probs_before = net.predict_probs()
    gen_before = net.generate(prompt, max_new_tokens=10, temperature=0.0, eos_id=tok.eos_id)

    woken = net.wake_columns(8)
    assert len(woken) == 8
    w_t = torch.tensor(woken, dtype=torch.long)
    # Full-rank output columns are non-zero immediately upon wake, yet tau=0 gives bitwise 0.0 perturbation!
    assert float(net.output_head.W[:, w_t].abs().max().item()) > 0.0
    net.reset_state(batch_size=1)
    for tid in prompt:
        net.observe(tid)
    assert float(torch.max(torch.abs(net.predict_probs() - probs_before)).item()) == 0.0
    assert net.generate(prompt, max_new_tokens=10, temperature=0.0, eos_id=tok.eos_id) == gen_before

    # Hot-Plug expansion (+16 columns: 16 -> 32) also yields bitwise 0.0 perturbation.
    net.reset_state(batch_size=1)
    for tid in prompt:
        net.observe(tid)
    net.expand_dormant_columns(16)
    assert net.n_columns == 32
    assert float(torch.max(torch.abs(net.predict_probs() - probs_before)).item()) == 0.0
    assert net.generate(prompt, max_new_tokens=10, temperature=0.0, eos_id=tok.eos_id) == gen_before

    # After 1 maturation step (tau = 1), woken columns are genuinely active (non-zero) across ALL 3 layers!
    net.step(prompt[-1], target_id=tok.token_to_id("t"))
    net.reset_state(batch_size=1)
    for tid in prompt:
        net.observe(tid)
    for l_idx, out_l in enumerate(net.last_layer_outputs):
        assert float(torch.max(torch.abs(out_l[0, woken])).item()) > 0.0, f"Woken inactive at layer {l_idx + 1}"


def test_L5C_04_batched_float32_deep_noise_recycling() -> None:
    """9 / 9 pure-noise maturing columns recycle atomically across D=3 in batched float32 (B = 4)."""
    tok = ByteLevelTokenizer()
    cfg = TorchRealTextConfig(depth=3, top_k=3, b_wake=3, t_grace=400, t_cooldown=400, auto_wake=False, dtype="float32")
    recycled_total = 0

    for seed_idx in range(3):
        net = TorchRealTextNetwork(
            n_columns=6, init_active_columns=3, config=cfg, tokenizer=tok, seed=20265307 + seed_idx
        )
        woken = net.wake_columns(3)
        assert len(woken) == 3
        rng = np.random.default_rng(202653070 + seed_idx * 31)

        for step_i in range(cfg.t_grace):
            net.reset_state(batch_size=4)
            # Uniform pure noise over all non-PAD tokens (1..263) across batch B=4.
            b0 = torch.tensor(rng.integers(1, tok.vocab_size, size=4), dtype=torch.long)
            b1 = torch.tensor(rng.integers(1, tok.vocab_size, size=4), dtype=torch.long)
            b2 = torch.tensor(rng.integers(1, tok.vocab_size, size=4), dtype=torch.long)
            tgt = torch.tensor(rng.integers(1, tok.vocab_size, size=4), dtype=torch.long)
            net.observe_batch(b0)
            net.observe_batch(b1)
            net.step_batch(b2, tgt)
            if step_i < cfg.t_grace - 1:
                assert net.maturing_count() == 3

        assert net.dormant_count() == 3
        assert net.maturing_count() == 0
        assert all(net.column_states()[j] is CellState.DORMANT for j in woken)
        recycled_total += 3

        w_t = torch.tensor(woken, dtype=torch.long)
        assert torch.equal(net.prototypes[w_t], torch.zeros((3, net.encoder.embed_dim), dtype=torch.float32))
        assert torch.equal(net.proto_steps[w_t], torch.zeros(3, dtype=torch.int64))
        assert torch.equal(net.benefit_count[w_t], torch.zeros(3, dtype=torch.int64))
        assert torch.equal(net.skill_count[w_t], torch.zeros(3, dtype=torch.int64))

        for l_idx, lay in enumerate(net.layers):
            for arr in (
                lay.W[w_t], lay.W0[w_t], lay.K_W[w_t], lay.U_W[w_t],
                lay.G[w_t], lay.G0[w_t], lay.K_G[w_t], lay.U_G[w_t],
                lay.b[w_t], lay.c[w_t], lay.v[:, w_t], lay.psi_W[:, w_t], lay.psi_G[:, w_t],
            ):
                assert torch.equal(arr, torch.zeros_like(arr))
            if l_idx >= 1:
                assert torch.equal(lay.W[:, w_t], torch.zeros((6, 3), dtype=torch.float32))
                assert torch.equal(lay.G[:, w_t], torch.zeros((6, 3), dtype=torch.float32))
        assert torch.equal(net.output_head.W[:, w_t], torch.zeros((tok.vocab_size, 3), dtype=torch.float32))

    assert recycled_total == 9


def test_L5C_05_atomic_cross_device_checkpoint_and_sha256_guard(tmp_path: Path) -> None:
    """Bitwise 0.000e+00 .npz checkpoint parity across reload + 10 resumed training steps, plus strict SHA-256 guard."""
    tok = ByteLevelTokenizer()
    cfg = TorchRealTextConfig(
        depth=3,
        top_k=8,
        b_wake=4,
        t_confirm=4,
        t_stagnate=6,
        t_grace=30,
        t_ramp=4,
        t_cooldown=30,
        auto_wake=True,
        dtype="float32",
    )
    net_orig = TorchRealTextNetwork(n_columns=16, init_active_columns=4, config=cfg, tokenizer=tok, seed=20265309)
    net_twin = TorchRealTextNetwork(n_columns=16, init_active_columns=4, config=cfg, tokenizer=tok, seed=20265309)

    batcher = TextBatcher(tok, batch_size=2, device="cpu")
    ids_b, lm_b = batcher.collate_pairs(
        [("A whale ", "sea.", TEXT_TOKEN), ("12 + 15 = ", "27.", MATH_TOKEN)]
    )
    for _ in range(10):
        net_orig.train_batch(ids_b, lm_b)
        net_twin.train_batch(ids_b, lm_b)

    ckpt_path = tmp_path / "level5c_roundtrip.npz"
    net_orig.save_checkpoint(ckpt_path)

    # Working memory excluded from archive.
    with np.load(ckpt_path, allow_pickle=False) as arc:
        keys = set(arc.files)
        for forbidden in ("l0_v", "l0_psi_W", "l0_psi_G", "ctx_trace", "ctx_step"):
            assert forbidden not in keys

    del net_orig
    net_loaded = TorchRealTextNetwork.load_checkpoint(ckpt_path, device="cpu", dtype="float32")
    assert torch.equal(net_loaded.ctx_step, torch.zeros((1,), dtype=torch.int64))
    for lay in net_loaded.layers:
        assert torch.equal(lay.v, torch.zeros((1, 16), dtype=torch.float32))

    # Bitwise 0.000e+00 parity on observe, predict_probs, and generate.
    for prompt_str, dom in (("A whale ", TEXT_TOKEN), ("12 + 15 = ", MATH_TOKEN)):
        p_ids = tok.encode(prompt_str, domain_token=dom)
        net_twin.reset_state(batch_size=1)
        net_loaded.reset_state(batch_size=1)
        for tid in p_ids:
            assert float(torch.max(torch.abs(net_twin.observe(tid) - net_loaded.observe(tid))).item()) == 0.0
        assert float(torch.max(torch.abs(net_twin.predict_probs() - net_loaded.predict_probs())).item()) == 0.0
        assert (
            net_twin.generate(p_ids, max_new_tokens=6, temperature=0.0, eos_id=tok.eos_id)
            == net_loaded.generate(p_ids, max_new_tokens=6, temperature=0.0, eos_id=tok.eos_id)
        )

    # Bitwise 0.000e+00 parity across 10 resumed batched training steps!
    for _ in range(10):
        d_t = net_twin.train_batch(ids_b, lm_b)
        d_l = net_loaded.train_batch(ids_b, lm_b)
        for dt_item, dl_item in zip(d_t, d_l, strict=True):
            assert float(torch.max(torch.abs(dt_item.probs - dl_item.probs)).item()) == 0.0
            assert dt_item.forward_e_norm == dl_item.forward_e_norm
            assert dt_item.output_error_ema == dl_item.output_error_ema
            assert dt_item.wake_event == dl_item.wake_event

    for lt, ll in zip(net_twin.layers, net_loaded.layers, strict=True):
        assert torch.equal(lt.W, ll.W)
        assert torch.equal(lt.G, ll.G)
        assert torch.equal(lt.K_W, ll.K_W)
        assert torch.equal(lt.K_G, ll.K_G)
    assert torch.equal(net_twin.output_head.W, net_loaded.output_head.W)

    # Cross-dtype reload (float32 -> float64) succeeds cleanly.
    net_f64 = TorchRealTextNetwork.load_checkpoint(ckpt_path, device="cpu", dtype="float64")
    assert net_f64.dtype == torch.float64 and net_f64.layers[0].W.dtype == torch.float64

    # Strict SHA-256 verification rejects wrong encoder OR tampered metadata fingerprint!
    wrong_enc = FixedProjectionEncoder(vocab_size=264, embed_dim=64, proj_seed=999999, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="SHA-256"):
        TorchRealTextNetwork.load_checkpoint(ckpt_path, encoder=wrong_enc)

    tampered = tmp_path / "tampered_sha.npz"
    with np.load(ckpt_path, allow_pickle=False) as arc:
        payload = {k: arc[k] for k in arc.files}
        meta = json.loads(arc["metadata_utf8"].tobytes().decode("utf-8"))
    meta["encoder"]["fingerprint_sha256"] = "0" * 64
    payload["metadata_utf8"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    np.savez(tampered, **payload)
    with pytest.raises(ValueError, match="SHA-256"):
        TorchRealTextNetwork.load_checkpoint(tampered)


def test_L5C_06_realtext_batcher_utf8_and_throughput_metrics(tmp_path: Path) -> None:
    """Zero-<UNK> UTF-8 round-trip (EN, math, Python, Arabic), JSONL & raw text streaming, and throughput/memory report."""
    tok = ByteLevelTokenizer()
    samples = [
        "The quick brown fox jumps over 13 lazy dogs.",
        "∑_{i=1}^n x_i^2 = π² / 6 ≈ 1.6449",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)",
        "الشبكة النابضة التنبؤية العميقة بلا نسيان كارثي!",
    ]
    for s in samples:
        ids = tok.encode(s, domain_token=TEXT_TOKEN, add_eos=True)
        assert tok.decode(ids, skip_special=True) == s

    batcher = TextBatcher(tok, batch_size=2, max_seq_len=96, device="cpu")
    jsonl_file = tmp_path / "train.jsonl"
    jsonl_file.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "A whale lives near ", "completion": "the sea.", "domain": TEXT_TOKEN}),
                json.dumps({"prompt": "calc: 12 + 15 = ", "completion": "27.", "domain": MATH_TOKEN}),
                json.dumps({"prompt": "def get(x): ", "completion": "return x", "domain": CODE_TOKEN}),
                json.dumps({"prompt": "ترجمة: ", "completion": "نجاح", "domain": TEXT_TOKEN}),
            ]
        ),
        encoding="utf-8",
    )
    raw_file = tmp_path / "raw.txt"
    raw_file.write_text(" ".join(samples), encoding="utf-8")

    cfg = TorchRealTextConfig(depth=3, top_k=8, b_wake=4, auto_wake=False, dtype="float32")
    net = TorchRealTextNetwork(n_columns=16, init_active_columns=8, config=cfg, tokenizer=tok, seed=20265310)

    n_batches = 0
    for ids_2d, lm_2d in batcher.from_jsonl(jsonl_file):
        net.train_batch(ids_2d, lm_2d)
        n_batches += 1
    assert n_batches == 2

    raw_batches = 0
    for ids_2d, lm_2d in batcher.from_text_file(raw_file, domain_token=TEXT_TOKEN, chunk_bytes=32):
        net.train_batch(ids_2d, lm_2d)
        raw_batches += 1
    assert raw_batches >= 2

    rep = net.capacity_report()
    assert float(rep["tokens_per_sec"]) > 0.0  # type: ignore[arg-type]
    assert float(rep["memory_mb"]) > 0.0  # type: ignore[arg-type]
    assert rep["device"] == "cpu"
    assert rep["dtype"] == "float32"
    assert len(rep["layers"]) == 3  # type: ignore[arg-type]

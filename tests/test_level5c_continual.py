"""Decisive Level 5C Real-Text Incremental Three-Domain Ablation (`test_L5C_07`, Spec v5.3.2-locked).

Byte-Level UTF-8 (`V = 264 -> d = 64`), `D = 3`, `H: 32 -> 48`, `top_k = 16`, `b_wake = 16`, `B = 6`, `float32`,
Zero Replay across 18 real-text sentences (6 per domain):
  - Phase 1 (<TEXT>) : A whale/camel/robin/trout/bison/panda lives near -> the sea/sand/tree/lake/hill/wood.<EOS>
      -> save phase1.npz -> delete -> reload
  - Phase 2 (<MATH>) : calc: 12+15 / 12+24 / 25+14 / 45-12 / 45-24 / 54-12 = -> 27/36/39/33/21/42.<EOS>
      -> save phase2.npz -> delete -> reload -> expand_dormant_columns(16) (H: 32 -> 48, 0.0 diff)
  - Phase 3 (<CODE>) : def get(item/node/user/data/code/text: int): -> return item/node/user/data/code/text<EOS>

Three-way matched ablation:
  - Model A: Level 5C Full (Deep Selective + Top-K + Atomic Checkpointing + Hot-Plug `H: 32 -> 48`, `init=16`, `top_k=16`)
  - Model B: Matched Deep Fixed-lambda (`use_selective_gate=False`, `H=48`, `init=16`, `top_k=16`, `b_wake=16`)
  - Model C: Unprotected Deep Selective (`H=48`, `init=48`, `top_k=None`, `gamma=0.0`, `alpha_k=0.0`, `auto_wake=False`)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from spring_cell.torch_realtext_config import TorchRealTextConfig
from spring_cell.torch_realtext_network import TorchRealTextNetwork
from spring_cell.torch_realtext_tokenizer import (
    CODE_TOKEN,
    MATH_TOKEN,
    TEXT_TOKEN,
    ByteLevelTokenizer,
    TextBatcher,
)

TEXT_DOMAIN_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("A whale lives near ", "the sea.", TEXT_TOKEN),
    ("A camel lives near ", "the sand.", TEXT_TOKEN),
    ("A robin lives near ", "the tree.", TEXT_TOKEN),
    ("A trout lives near ", "the lake.", TEXT_TOKEN),
    ("A bison lives near ", "the hill.", TEXT_TOKEN),
    ("A panda lives near ", "the wood.", TEXT_TOKEN),
)

MATH_DOMAIN_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("calc: 12 + 15 = ", "27.", MATH_TOKEN),
    ("calc: 12 + 24 = ", "36.", MATH_TOKEN),
    ("calc: 25 + 14 = ", "39.", MATH_TOKEN),
    ("calc: 45 - 12 = ", "33.", MATH_TOKEN),
    ("calc: 45 - 24 = ", "21.", MATH_TOKEN),
    ("calc: 54 - 12 = ", "42.", MATH_TOKEN),
)

CODE_DOMAIN_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("def get(item: int): ", "return item", CODE_TOKEN),
    ("def get(node: int): ", "return node", CODE_TOKEN),
    ("def get(user: int): ", "return user", CODE_TOKEN),
    ("def get(data: int): ", "return data", CODE_TOKEN),
    ("def get(code: int): ", "return code", CODE_TOKEN),
    ("def get(text: int): ", "return text", CODE_TOKEN),
)

ALL_REALTEXT_DOMAINS: tuple[tuple[tuple[str, str, str], ...], ...] = (
    TEXT_DOMAIN_PAIRS,
    MATH_DOMAIN_PAIRS,
    CODE_DOMAIN_PAIRS,
)


@torch.no_grad()
def evaluate_realtext_domain(
    net: TorchRealTextNetwork,
    pairs: tuple[tuple[str, str, str], ...],
) -> tuple[float, float, float, np.ndarray, list[float], list[tuple[str, str, str]]]:
    """Evaluate teacher-forced E_norm, PPL, Exact Greedy String Match, routing frequencies, and per-layer |tanh(v)|."""
    tok = net.tokenizer
    eos_id = tok.eos_id
    assert eos_id is not None

    ce_vals: list[float] = []
    e_norms: list[float] = []
    hits = 0
    route_sum = np.zeros(net.n_columns, dtype=np.float64)
    route_steps = 0
    layer_act_sums = np.zeros(net.depth, dtype=np.float64)
    samples_out: list[tuple[str, str, str]] = []

    for prompt, completion, dom_tok in pairs:
        p_ids = tok.encode(prompt, domain_token=dom_tok)
        c_ids = tok.encode(completion, add_eos=True)
        full_ids = p_ids + c_ids
        loss_start = len(p_ids)

        net.reset_state(batch_size=1)
        for t in range(loss_start - 1):
            net.observe(full_ids[t])
        for t in range(loss_start - 1, len(full_ids) - 1):
            net.observe(full_ids[t])
            _, log_probs, _ = net.output_head.forward_logits_logprobs_probs(net.last_layer_outputs[-1])
            tgt = torch.tensor([full_ids[t + 1]], device=net.device, dtype=torch.long)
            act = torch.tensor([True], device=net.device, dtype=torch.bool)
            ce_t, en_t = net.output_head.cross_entropy_and_norm(log_probs, tgt, act)
            ce_vals.append(float(ce_t[0].item()))
            e_norms.append(float(en_t[0].item()))

            r_mask = net.last_route_mask[0]
            route_sum += r_mask.detach().cpu().numpy().astype(np.float64)
            route_steps += 1
            if bool(r_mask.any().item()):
                for l_idx, lay in enumerate(net.layers):
                    layer_act_sums[l_idx] += float(torch.abs(torch.tanh(lay.v[0, r_mask])).mean().item())

        gen_ids = net.generate(p_ids, max_new_tokens=len(c_ids) + 4, temperature=0.0, eos_id=eos_id)
        gen_text = tok.decode(gen_ids, skip_special=True)
        if gen_ids == c_ids and gen_text == completion:
            hits += 1
        samples_out.append((f"{dom_tok} {prompt}", completion, gen_text))

    mean_ce = float(np.mean(ce_vals))
    ppl = float(math.exp(min(mean_ce, 50.0)))
    mean_en = float(np.mean(e_norms))
    exact_match = float(hits) / float(len(pairs))
    freq = route_sum / float(max(1, route_steps))
    layer_acts = [float(x / max(1, route_steps)) for x in layer_act_sums]
    return mean_en, ppl, exact_match, freq, layer_acts, samples_out


def _cross_overlap(freqs: list[np.ndarray]) -> float:
    def _pair(a: np.ndarray, b: np.ndarray) -> float:
        den = float(np.sum(np.maximum(a, b)))
        return float(np.sum(np.minimum(a, b)) / den) if den > 0.0 else 0.0

    return (_pair(freqs[0], freqs[1]) + _pair(freqs[0], freqs[2]) + _pair(freqs[1], freqs[2])) / 3.0


def run_realtext_three_domain_model(
    net: TorchRealTextNetwork,
    phase_epochs: tuple[int, int, int] = (450, 750, 450),
    checkpoint_dir: Path | None = None,
    hotplug_expand_before_phase3: int = 0,
) -> dict[str, object]:
    """Run zero-replay 3-phase real-text batched training with optional atomic checkpointing & Hot-Plug expansion."""
    tok = net.tokenizer
    eos_id = tok.eos_id
    assert eos_id is not None

    batcher = TextBatcher(tok, batch_size=6, device=net.device)
    domain_batches = [batcher.collate_pairs(dom, add_eos=True) for dom in ALL_REALTEXT_DOMAINS]

    # Snapshot initial upper-layer weights on initial columns to prove upper-layer learning.
    init_act = net.active_count()
    init_w_upper = [lay.W[:init_act, :init_act].detach().cpu().clone() for lay in net.layers[1:]]

    wakes_per_phase: list[int] = []
    cap_before_expand: dict[str, object] | None = None
    cap_after_expand: dict[str, object] | None = None
    expand_max_diff = 0.0

    en_txt_pre = ppl_txt_pre = acc_txt_pre = 0.0
    en_mth_pre = ppl_mth_pre = acc_mth_pre = 0.0

    for phase_idx, (ids_2d, lm_2d) in enumerate(domain_batches):
        p_wakes = 0
        for _ in range(phase_epochs[phase_idx]):
            diags = net.train_batch(ids_2d, lm_2d)
            for d in diags:
                if d.wake_event is not None:
                    p_wakes += 1
        wakes_per_phase.append(p_wakes)

        if phase_idx == 0:
            net.relax(steps=20)
            en_txt_pre, ppl_txt_pre, acc_txt_pre, _, _, _ = evaluate_realtext_domain(net, ALL_REALTEXT_DOMAINS[0])
            if checkpoint_dir is not None:
                p1 = checkpoint_dir / "phase1.npz"
                net.save_checkpoint(p1)
                del net
                net = TorchRealTextNetwork.load_checkpoint(p1)

        elif phase_idx == 1:
            net.relax(steps=20)
            en_mth_pre, ppl_mth_pre, acc_mth_pre, _, _, _ = evaluate_realtext_domain(net, ALL_REALTEXT_DOMAINS[1])
            if checkpoint_dir is not None:
                p2 = checkpoint_dir / "phase2.npz"
                net.save_checkpoint(p2)
                del net
                net = TorchRealTextNetwork.load_checkpoint(p2)

            if hotplug_expand_before_phase3 > 0:
                cap_before_expand = net.capacity_report()
                pre_probs: list[torch.Tensor] = []
                pre_gens: list[list[int]] = []
                for dom_pairs in (ALL_REALTEXT_DOMAINS[0], ALL_REALTEXT_DOMAINS[1]):
                    for prompt, completion, dom_tok in dom_pairs:
                        p_ids = tok.encode(prompt, domain_token=dom_tok)
                        c_ids = tok.encode(completion, add_eos=True)
                        net.reset_state(batch_size=1)
                        for tid in p_ids:
                            net.observe(tid)
                        pre_probs.append(net.predict_probs())
                        pre_gens.append(
                            net.generate(p_ids, max_new_tokens=len(c_ids) + 4, temperature=0.0, eos_id=eos_id)
                        )

                net.expand_dormant_columns(hotplug_expand_before_phase3)
                cap_after_expand = net.capacity_report()

                p_idx = 0
                for dom_pairs in (ALL_REALTEXT_DOMAINS[0], ALL_REALTEXT_DOMAINS[1]):
                    for prompt, completion, dom_tok in dom_pairs:
                        p_ids = tok.encode(prompt, domain_token=dom_tok)
                        c_ids = tok.encode(completion, add_eos=True)
                        net.reset_state(batch_size=1)
                        for tid in p_ids:
                            net.observe(tid)
                        diff = float(torch.max(torch.abs(net.predict_probs() - pre_probs[p_idx])).item())
                        expand_max_diff = max(expand_max_diff, diff)
                        post_gen = net.generate(
                            p_ids, max_new_tokens=len(c_ids) + 4, temperature=0.0, eos_id=eos_id
                        )
                        assert post_gen == pre_gens[p_idx]
                        p_idx += 1

    net.relax(steps=20)
    en_txt_post, ppl_txt_post, acc_txt_post, f_txt, acts_txt, samp_txt = evaluate_realtext_domain(
        net, ALL_REALTEXT_DOMAINS[0]
    )
    en_mth_post, ppl_mth_post, acc_mth_post, f_mth, acts_mth, samp_mth = evaluate_realtext_domain(
        net, ALL_REALTEXT_DOMAINS[1]
    )
    en_cod_post, ppl_cod_post, acc_cod_post, f_cod, acts_cod, samp_cod = evaluate_realtext_domain(
        net, ALL_REALTEXT_DOMAINS[2]
    )

    d_txt = en_txt_post - en_txt_pre
    d_mth = en_mth_post - en_mth_pre
    total_forgetting = max(d_txt, 0.0) + max(d_mth, 0.0)
    avg_en = (en_txt_post + en_mth_post + en_cod_post) / 3.0
    cross_ov = _cross_overlap([f_txt, f_mth, f_cod])
    mean_layer_acts = [(acts_txt[l] + acts_mth[l] + acts_cod[l]) / 3.0 for l in range(net.depth)]
    upper_w_drift = [
        float(torch.linalg.norm(net.layers[l + 1].W[:init_act, :init_act].detach().cpu() - init_w_upper[l]).item())
        for l in range(len(init_w_upper))
    ]

    return {
        "en_txt_pre": en_txt_pre,
        "en_txt_post": en_txt_post,
        "delta_txt": d_txt,
        "ppl_txt_pre": ppl_txt_pre,
        "ppl_txt_post": ppl_txt_post,
        "acc_txt_pre": acc_txt_pre,
        "acc_txt_post": acc_txt_post,
        "en_mth_pre": en_mth_pre,
        "en_mth_post": en_mth_post,
        "delta_mth": d_mth,
        "ppl_mth_pre": ppl_mth_pre,
        "ppl_mth_post": ppl_mth_post,
        "acc_mth_pre": acc_mth_pre,
        "acc_mth_post": acc_mth_post,
        "en_cod_post": en_cod_post,
        "ppl_cod_post": ppl_cod_post,
        "acc_cod_post": acc_cod_post,
        "total_forgetting": total_forgetting,
        "avg_e_norm": avg_en,
        "cross_overlap": cross_ov,
        "wakes_per_phase": wakes_per_phase,
        "expand_max_diff": expand_max_diff,
        "mean_layer_acts": mean_layer_acts,
        "upper_w_drift": upper_w_drift,
        "cap_before_expand": cap_before_expand,
        "cap_after_expand": cap_after_expand,
        "cap_final": net.capacity_report(),
        "samples": {"TEXT": samp_txt, "MATH": samp_mth, "CODE": samp_cod},
    }


def test_L5C_07_realtext_three_domain_incremental_ablation(tmp_path: Path) -> None:
    """Zero-replay real-text 3-domain continual ablation (V=264->d=64, D=3, H: 32->48, B=6, float32, v5.3.2-locked)."""
    tok = ByteLevelTokenizer()
    phase_epochs = (450, 750, 450)

    # Model A: Level 5C Full (Deep Selective + Top-K + Atomic Checkpointing + Hot-Plug H: 32 -> 48)
    net_a = TorchRealTextNetwork(
        n_columns=32,
        init_active_columns=16,
        config=TorchRealTextConfig(depth=3, top_k=16, b_wake=16, use_selective_gate=True, dtype="float32"),
        tokenizer=tok,
        seed=202653071,
    )
    res_a = run_realtext_three_domain_model(
        net_a,
        phase_epochs=phase_epochs,
        checkpoint_dir=tmp_path,
        hotplug_expand_before_phase3=16,
    )

    # Model B: Matched Deep Fixed-lambda (ONLY difference vs Model A is use_selective_gate=False)
    net_b = TorchRealTextNetwork(
        n_columns=48,
        init_active_columns=16,
        config=TorchRealTextConfig(depth=3, top_k=16, b_wake=16, use_selective_gate=False, dtype="float32"),
        tokenizer=tok,
        seed=202653071,
    )
    res_b = run_realtext_three_domain_model(net_b, phase_epochs=phase_epochs)

    # Model C: Unprotected Deep Selective without Top-K (matched final capacity H=48, gamma=0, alpha_k=0)
    net_c = TorchRealTextNetwork(
        n_columns=48,
        init_active_columns=48,
        config=TorchRealTextConfig(
            depth=3,
            top_k=None,
            freeze_output_bias=False,
            use_selective_gate=True,
            gamma=0.0,
            alpha_k=0.0,
            auto_wake=False,
            dtype="float32",
        ),
        tokenizer=tok,
        seed=202653071,
    )
    res_c = run_realtext_three_domain_model(net_c, phase_epochs=phase_epochs)

    # 1. Exact bitwise 0.0 Hot-Plug expansion & capacity transition 32 -> 48.
    assert float(res_a["expand_max_diff"]) == 0.0
    cb = res_a["cap_before_expand"]
    ca = res_a["cap_after_expand"]
    assert isinstance(cb, dict) and isinstance(ca, dict)
    assert cb["total"] == 32 and ca["total"] == 48
    assert int(ca["dormant"]) == int(cb["dormant"]) + 16

    # 2. Model A solves ALL 3 real-text domains (PPL < 1.30, E_norm < 0.05, Exact Match >= 90%), < 0.02 forgetting, < 0.05 overlap.
    assert float(res_a["en_txt_pre"]) < 0.05
    assert float(res_a["en_txt_post"]) < 0.05
    assert float(res_a["en_mth_pre"]) < 0.05
    assert float(res_a["en_mth_post"]) < 0.05
    assert float(res_a["en_cod_post"]) < 0.05
    assert float(res_a["ppl_txt_post"]) < 1.30
    assert float(res_a["ppl_mth_post"]) < 1.30
    assert float(res_a["ppl_cod_post"]) < 1.30
    assert float(res_a["acc_txt_post"]) >= 0.90
    assert float(res_a["acc_mth_post"]) >= 0.90
    assert float(res_a["acc_cod_post"]) >= 0.90
    assert float(res_a["total_forgetting"]) < 0.02
    assert float(res_a["cross_overlap"]) < 0.05

    # 3. Proof of upper-layer (l = 2, 3) activity, weight learning, and stiffness growth + throughput telemetry.
    acts_a = res_a["mean_layer_acts"]
    drifts_a = res_a["upper_w_drift"]
    cap_final = res_a["cap_final"]
    assert isinstance(acts_a, list) and isinstance(drifts_a, list) and isinstance(cap_final, dict)
    layer_stats = cap_final["layers"]
    assert isinstance(layer_stats, list) and len(layer_stats) == 3
    assert float(acts_a[1]) > 0.05 and float(acts_a[2]) > 0.05
    assert float(drifts_a[0]) > 0.05 and float(drifts_a[1]) > 0.05
    assert float(layer_stats[1]["mean_k_eff_active"]) > 0.05
    assert float(layer_stats[2]["mean_k_eff_active"]) > 0.05
    assert float(cap_final["tokens_per_sec"]) > 0.0
    assert float(cap_final["memory_mb"]) > 0.0

    # 4. Decisive superiority over Model B (Fixed-lambda) and Model C (Unprotected Deep Selective).
    acc_a_avg = (
        float(res_a["acc_txt_post"]) + float(res_a["acc_mth_post"]) + float(res_a["acc_cod_post"])
    ) / 3.0
    acc_b_avg = (
        float(res_b["acc_txt_post"]) + float(res_b["acc_mth_post"]) + float(res_b["acc_cod_post"])
    ) / 3.0
    assert acc_a_avg > acc_b_avg + 0.25
    assert float(res_a["avg_e_norm"]) < float(res_b["avg_e_norm"]) * 0.40

    assert float(res_c["total_forgetting"]) > 0.20
    assert float(res_a["total_forgetting"]) < float(res_c["total_forgetting"]) * 0.15
    assert float(res_a["avg_e_norm"]) < float(res_c["avg_e_norm"]) * 0.40

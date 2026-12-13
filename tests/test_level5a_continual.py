"""Decisive Level 5A Incremental Three-Domain Language Ablation (`test_L5A_07`, Spec v5.0.0-locked).

Zero-replay sequential training across three symbolic language domains sharing ONE vocabulary
and ONE Softmax output head:
  - Phase 1 (<TEXT>, 4 patterns)  -> save phase1.npz -> delete -> reload
  - Phase 2 (<MATH>, 6 equations) -> save phase2.npz -> delete -> reload -> Hot-Plug expand +16 (24 -> 40)
  - Phase 3 (<CODE>, 6 patterns)

Three-way ablation:
  - Model A: Level 5A Top-K + Atomic Checkpointing + Hot-Plug Expansion (H_1: 24 -> 40, top_k=12)
  - Model B: Static lambda=0 baseline (H_1=40, top_k=12) — fails temporal generation
  - Model C: Unprotected Temporal PC without Top-K (H_1=40, gamma=0, alpha_k=0) — catastrophic forgetting
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spring_cell.language_config import LanguageSpringConfig
from spring_cell.language_network import LanguageSpringNetwork
from spring_cell.language_vocab import (
    CODE_DOMAIN_TOKEN,
    EOS_TOKEN,
    MATH_DOMAIN_TOKEN,
    TEXT_DOMAIN_TOKEN,
    LanguageVocab,
)

# Exact 3-domain micro-language specifications (Section 5 of v5.0.0-locked).
TEXT_SPECS: tuple[tuple[list[str], list[str]], ...] = (
    ([TEXT_DOMAIN_TOKEN, "cat"], ["eats", "fish", EOS_TOKEN]),
    ([TEXT_DOMAIN_TOKEN, "dog"], ["eats", "bone", EOS_TOKEN]),
    ([TEXT_DOMAIN_TOKEN, "bird"], ["eats", "seed", EOS_TOKEN]),
    ([TEXT_DOMAIN_TOKEN, "cow"], ["eats", "grass", EOS_TOKEN]),
)

MATH_SPECS: tuple[tuple[list[str], list[str]], ...] = (
    ([MATH_DOMAIN_TOKEN, "2", "+", "3", "="], ["5", EOS_TOKEN]),
    ([MATH_DOMAIN_TOKEN, "2", "+", "4", "="], ["6", EOS_TOKEN]),
    ([MATH_DOMAIN_TOKEN, "3", "+", "4", "="], ["7", EOS_TOKEN]),
    ([MATH_DOMAIN_TOKEN, "5", "-", "2", "="], ["3", EOS_TOKEN]),
    ([MATH_DOMAIN_TOKEN, "6", "-", "2", "="], ["4", EOS_TOKEN]),
    ([MATH_DOMAIN_TOKEN, "6", "-", "4", "="], ["2", EOS_TOKEN]),
)

CODE_SPECS: tuple[tuple[list[str], list[str]], ...] = (
    ([CODE_DOMAIN_TOKEN, "let", "x", "=", "2", ";"], ["ret", "x", EOS_TOKEN]),
    ([CODE_DOMAIN_TOKEN, "let", "y", "=", "4", ";"], ["ret", "y", EOS_TOKEN]),
    ([CODE_DOMAIN_TOKEN, "let", "z", "=", "3", ";"], ["ret", "z", EOS_TOKEN]),
    ([CODE_DOMAIN_TOKEN, "fn", "a", ":"], ["use", "a", EOS_TOKEN]),
    ([CODE_DOMAIN_TOKEN, "fn", "b", ":"], ["use", "b", EOS_TOKEN]),
    ([CODE_DOMAIN_TOKEN, "fn", "c", ":"], ["use", "c", EOS_TOKEN]),
)


def build_three_domain_dataset() -> tuple[LanguageVocab, list[list[tuple[list[int], list[int]]]]]:
    """Construct canonical LanguageVocab and encoded [(prompt_ids, completion_ids), ...] per domain."""
    all_specs = (TEXT_SPECS, MATH_SPECS, CODE_SPECS)
    corpus = [prompt + comp for domain in all_specs for prompt, comp in domain]
    vocab = LanguageVocab.from_corpus(corpus)
    encoded_domains = [
        [(vocab.encode_tokens(prompt), vocab.encode_tokens(comp)) for prompt, comp in domain]
        for domain in all_specs
    ]
    return vocab, encoded_domains


def evaluate_domain(
    net: LanguageSpringNetwork,
    domain_items: list[tuple[list[int], list[int]]],
    eos_id: int,
) -> tuple[float, float, np.ndarray, list[list[int]]]:
    """Evaluate teacher-forced mean E_norm, exact greedy generation accuracy, routing frequencies, and completions."""
    e_norms: list[float] = []
    exact_matches = 0
    route_sum = np.zeros(net.hidden_layers[0].n_cells, dtype=np.float64)
    route_steps = 0
    completions: list[list[int]] = []

    for prompt_ids, comp_ids in domain_items:
        full_ids = prompt_ids + comp_ids
        loss_start = len(prompt_ids)
        net.reset_state()
        for t in range(loss_start - 1):
            net.observe(full_ids[t])
        for t in range(loss_start - 1, len(full_ids) - 1):
            net.observe(full_ids[t])
            logits, _ = net.output_head.forward_logits_and_probs(net._last_hidden_out)
            _, e_norm = net.output_head.cross_entropy_and_norm(logits, full_ids[t + 1])
            e_norms.append(e_norm)
            route_sum += net.last_route_masks[0].astype(np.float64)
            route_steps += 1

        gen = net.generate(prompt_ids, max_new_tokens=len(comp_ids) + 2, temperature=0.0, eos_id=eos_id)
        completions.append(gen)
        if gen == comp_ids:
            exact_matches += 1

    mean_e_norm = float(np.mean(e_norms))
    gen_acc = float(exact_matches) / float(len(domain_items))
    route_freq = route_sum / float(max(1, route_steps))
    return mean_e_norm, gen_acc, route_freq, completions


def _compute_cross_overlap(freqs: list[np.ndarray]) -> float:
    def _pair(f_a: np.ndarray, f_b: np.ndarray) -> float:
        denom = float(np.sum(np.maximum(f_a, f_b)))
        return float(np.sum(np.minimum(f_a, f_b)) / denom) if denom > 0.0 else 0.0

    return (_pair(freqs[0], freqs[1]) + _pair(freqs[0], freqs[2]) + _pair(freqs[1], freqs[2])) / 3.0


def run_incremental_model(
    net: LanguageSpringNetwork,
    domains: list[list[tuple[list[int], list[int]]]],
    epochs_per_phase: int,
    seed: int,
    checkpoint_dir: Path | None = None,
    hotplug_expand_before_phase3: int = 0,
) -> dict[str, object]:
    """Run zero-replay 3-phase incremental training with optional atomic checkpointing and Hot-Plug expansion."""
    eos_id = net.vocab.eos_id
    assert eos_id is not None
    rng_order = np.random.default_rng(seed)

    wakes_per_phase: list[int] = []
    cap_before_expand: dict[str, int] | None = None
    cap_after_expand: dict[str, int] | None = None
    expand_max_diff = 0.0

    en_text_pre = 0.0
    acc_text_pre = 0.0
    en_math_pre = 0.0
    acc_math_pre = 0.0

    for phase_idx, domain_items in enumerate(domains):
        phase_wakes = 0
        n_items = len(domain_items)
        for _ in range(epochs_per_phase):
            perm = rng_order.permutation(n_items)
            for idx in perm:
                prompt_ids, comp_ids = domain_items[int(idx)]
                diags = net.train_sequence(prompt_ids + comp_ids, loss_start_idx=len(prompt_ids))
                for d in diags:
                    if d.wake_event is not None:
                        phase_wakes += 1
        wakes_per_phase.append(phase_wakes)

        if phase_idx == 0:
            net.relax(steps=20)
            en_text_pre, acc_text_pre, _, _ = evaluate_domain(net, domains[0], eos_id)
            if checkpoint_dir is not None:
                p1_path = checkpoint_dir / "phase1.npz"
                net.save_checkpoint(p1_path)
                del net
                net = LanguageSpringNetwork.load_checkpoint(p1_path)

        elif phase_idx == 1:
            net.relax(steps=20)
            en_math_pre, acc_math_pre, _, _ = evaluate_domain(net, domains[1], eos_id)
            if checkpoint_dir is not None:
                p2_path = checkpoint_dir / "phase2.npz"
                net.save_checkpoint(p2_path)
                del net
                net = LanguageSpringNetwork.load_checkpoint(p2_path)

            if hotplug_expand_before_phase3 > 0:
                cap_before_expand = net.capacity_report()[0]
                # Snapshot exact probabilities & generations on <TEXT> and <MATH> prior to expansion.
                pre_probs: list[np.ndarray] = []
                pre_gens: list[list[int]] = []
                for dom in (domains[0], domains[1]):
                    for prompt_ids, comp_ids in dom:
                        net.reset_state()
                        for tok in prompt_ids:
                            net.observe(tok)
                        pre_probs.append(net.predict_probs())
                        pre_gens.append(
                            net.generate(prompt_ids, max_new_tokens=len(comp_ids) + 2, temperature=0.0, eos_id=eos_id)
                        )

                net.expand_dormant_pool(0, hotplug_expand_before_phase3)
                cap_after_expand = net.capacity_report()[0]

                probe_idx = 0
                for dom in (domains[0], domains[1]):
                    for prompt_ids, comp_ids in dom:
                        net.reset_state()
                        for tok in prompt_ids:
                            net.observe(tok)
                        diff = float(np.max(np.abs(net.predict_probs() - pre_probs[probe_idx])))
                        expand_max_diff = max(expand_max_diff, diff)
                        post_gen = net.generate(
                            prompt_ids, max_new_tokens=len(comp_ids) + 2, temperature=0.0, eos_id=eos_id
                        )
                        assert post_gen == pre_gens[probe_idx]
                        probe_idx += 1

    net.relax(steps=20)
    en_text_post, acc_text_post, freq_text, comps_text = evaluate_domain(net, domains[0], eos_id)
    en_math_post, acc_math_post, freq_math, comps_math = evaluate_domain(net, domains[1], eos_id)
    en_code_post, acc_code_post, freq_code, comps_code = evaluate_domain(net, domains[2], eos_id)

    delta_text = en_text_post - en_text_pre
    delta_math = en_math_post - en_math_pre
    total_forgetting = max(delta_text, 0.0) + max(delta_math, 0.0)
    avg_e_norm = (en_text_post + en_math_post + en_code_post) / 3.0
    cross_overlap = _compute_cross_overlap([freq_text, freq_math, freq_code])

    return {
        "en_text_pre": en_text_pre,
        "en_text_post": en_text_post,
        "delta_text": delta_text,
        "acc_text_pre": acc_text_pre,
        "acc_text_post": acc_text_post,
        "en_math_pre": en_math_pre,
        "en_math_post": en_math_post,
        "delta_math": delta_math,
        "acc_math_pre": acc_math_pre,
        "acc_math_post": acc_math_post,
        "en_code_post": en_code_post,
        "acc_code_post": acc_code_post,
        "total_forgetting": total_forgetting,
        "avg_e_norm": avg_e_norm,
        "cross_overlap": cross_overlap,
        "wakes_per_phase": wakes_per_phase,
        "cap_before_expand": cap_before_expand,
        "cap_after_expand": cap_after_expand,
        "cap_final": net.capacity_report()[0],
        "expand_max_diff": expand_max_diff,
        "completions": [comps_text, comps_math, comps_code],
    }


def test_L5A_07_incremental_three_domain_language_ablation(tmp_path: Path) -> None:
    """Zero-replay 3-domain incremental language ablation with Checkpointing & Hot-Plug Expansion."""
    vocab, domains = build_three_domain_dataset()
    epochs_per_phase = 400

    # Model A: Level 5A Top-K + Atomic Checkpointing + Hot-Plug Expansion (H_1: 24 -> 40, top_k=12)
    net_a = LanguageSpringNetwork(
        vocab=vocab,
        hidden_sizes=[24],
        init_active_counts=[8],
        config=LanguageSpringConfig(top_k=12, b_wake=8),
        seed=202650071,
    )
    res_a = run_incremental_model(
        net_a,
        domains,
        epochs_per_phase=epochs_per_phase,
        seed=202650070,
        checkpoint_dir=tmp_path,
        hotplug_expand_before_phase3=16,
    )

    # Model B: Static lambda=0 baseline (H_1=40, top_k=12)
    net_b = LanguageSpringNetwork(
        vocab=vocab,
        hidden_sizes=[40],
        init_active_counts=[12],
        config=LanguageSpringConfig(top_k=12, b_wake=8, lambda_bank=(0.0,)),
        seed=202650071,
    )
    res_b = run_incremental_model(
        net_b,
        domains,
        epochs_per_phase=epochs_per_phase,
        seed=202650070,
    )

    # Model C: Unprotected Temporal PC without Top-K (H_1=40 from start, gamma=0, alpha_k=0)
    net_c = LanguageSpringNetwork(
        vocab=vocab,
        hidden_sizes=[40],
        init_active_counts=[40],
        config=LanguageSpringConfig(
            top_k=None,
            freeze_output_bias=False,
            gamma=0.0,
            alpha_k=0.0,
            auto_wake=False,
        ),
        seed=202650071,
    )
    res_c = run_incremental_model(
        net_c,
        domains,
        epochs_per_phase=epochs_per_phase,
        seed=202650070,
    )

    # 1. Model A: exact 0.0 Hot-Plug expansion perturbation & capacity expansion 24 -> 40.
    assert float(res_a["expand_max_diff"]) == 0.0
    cap_before = res_a["cap_before_expand"]
    cap_after = res_a["cap_after_expand"]
    assert isinstance(cap_before, dict) and isinstance(cap_after, dict)
    assert cap_before["total"] == 24 and cap_after["total"] == 40
    assert cap_after["dormant"] == cap_before["dormant"] + 16

    # 2. Model A solves ALL 3 domains (< 0.05 E_norm, 100% greedy generation) with < 0.015 forgetting & < 0.05 overlap.
    assert float(res_a["en_text_pre"]) < 0.05
    assert float(res_a["en_text_post"]) < 0.05
    assert float(res_a["en_math_pre"]) < 0.05
    assert float(res_a["en_math_post"]) < 0.05
    assert float(res_a["en_code_post"]) < 0.05
    assert float(res_a["acc_text_post"]) == 1.0
    assert float(res_a["acc_math_post"]) == 1.0
    assert float(res_a["acc_code_post"]) == 1.0
    assert float(res_a["total_forgetting"]) < 0.015
    assert float(res_a["cross_overlap"]) < 0.05

    # 3. Model B (Static lambda=0) fails temporal generation across the 3 domains.
    acc_b_avg = (
        float(res_b["acc_text_post"]) + float(res_b["acc_math_post"]) + float(res_b["acc_code_post"])
    ) / 3.0
    assert acc_b_avg < 0.50
    assert float(res_a["avg_e_norm"]) < float(res_b["avg_e_norm"]) * 0.25

    # 4. Model C (Unprotected Temporal PC) forgets <TEXT> and <MATH> catastrophically on the shared Softmax head.
    assert float(res_c["acc_code_post"]) >= 0.80
    assert float(res_c["total_forgetting"]) > 0.30
    assert float(res_a["total_forgetting"]) < float(res_c["total_forgetting"]) * 0.10
    assert float(res_a["avg_e_norm"]) < float(res_c["avg_e_norm"]) * 0.25

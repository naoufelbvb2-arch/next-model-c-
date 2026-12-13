"""Decisive Level 5B Deep Long-Range Incremental Three-Domain Ablation (`test_L5B_07`, Spec v5.2.1-locked).

Zero-replay sequential training on D = 3 aligned residual columns (exact 3 x 12 allocation, H: 24 -> 36):
  - Phase 1 (<RECALL>, 3,000 eps)    : <RECALL> k [10-14 random fillers] ? -> k <EOS>
      -> save phase1.npz -> delete -> reload
  - Phase 2 (<OVERWRITE>, 3,000 eps) : <OVERWRITE> set v1 [4-6 fillers] set v2 [4-6 fillers] get -> v2 <EOS> (v1 != v2)
      -> save phase2.npz -> delete -> reload -> expand_dormant_columns(12) (H: 24 -> 36, 0.0 diff)
  - Phase 3 (<BIND>, 3,600 eps)      : <BIND> var k [4-6 fillers] op [4-6 fillers] run -> out <EOS> (same->k, next->cyclic next)

Three-way matched ablation:
  - Model A: Level 5B Deep Selective + Top-K + Atomic Checkpointing + Hot-Plug (H: 24 -> 36, init=12, top_k=12, b_wake=12)
  - Model B: Deep Fixed-lambda (use_selective_gate=False, matched upper_w_gain=2.5, eta=0.12/0.15, H=36, init=12, top_k=12, b_wake=12)
  - Model C: Unprotected Deep Selective without Top-K (H=36, gamma=0, alpha_k=0)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spring_cell.deep_selective_config import DeepSelectiveConfig
from spring_cell.deep_selective_network import DeepSelectiveNetwork
from spring_cell.language_vocab import EOS_TOKEN, LanguageVocab

KEYS: tuple[str, ...] = ("A", "B", "C", "D")
FILLERS: tuple[str, ...] = ("f0", "f1", "f2", "f3", "f4", "f5")
NEXT_KEY: dict[str, str] = {"A": "B", "B": "C", "C": "D", "D": "A"}


def build_level5b_vocab() -> LanguageVocab:
    return LanguageVocab.from_corpus(
        [
            ["<RECALL>", "<OVERWRITE>", "<BIND>", *KEYS, *FILLERS, "?", "set", "get", "var", "same", "next", "run", EOS_TOKEN]
        ]
    )


def sample_domain_episodes(
    vocab: LanguageVocab,
    domain_idx: int,
    n_episodes: int,
    rng: np.random.Generator,
) -> list[tuple[list[int], list[int]]]:
    """Generate deterministic (prompt_ids, completion_ids) pairs for domain 0 (<RECALL>), 1 (<OVERWRITE>), 2 (<BIND>)."""
    eos_id = vocab.eos_id
    assert eos_id is not None
    items: list[tuple[list[int], list[int]]] = []

    for _ in range(n_episodes):
        if domain_idx == 0:
            k = KEYS[int(rng.integers(0, len(KEYS)))]
            n_fill = int(rng.integers(10, 15))  # 10..14 random fillers
            fls = [FILLERS[int(rng.integers(0, len(FILLERS)))] for _ in range(n_fill)]
            prompt = ["<RECALL>", k, *fls, "?"]
            comp = [k, EOS_TOKEN]
        elif domain_idx == 1:
            idx1 = int(rng.integers(0, len(KEYS)))
            idx2 = (idx1 + 1 + int(rng.integers(0, len(KEYS) - 1))) % len(KEYS)
            v1, v2 = KEYS[idx1], KEYS[idx2]
            n1 = int(rng.integers(4, 7))  # 4..6 fillers
            n2 = int(rng.integers(4, 7))
            f1 = [FILLERS[int(rng.integers(0, len(FILLERS)))] for _ in range(n1)]
            f2 = [FILLERS[int(rng.integers(0, len(FILLERS)))] for _ in range(n2)]
            prompt = ["<OVERWRITE>", "set", v1, *f1, "set", v2, *f2, "get"]
            comp = [v2, EOS_TOKEN]
        elif domain_idx == 2:
            k = KEYS[int(rng.integers(0, len(KEYS)))]
            op = "same" if int(rng.integers(0, 2)) == 0 else "next"
            ans = k if op == "same" else NEXT_KEY[k]
            n1 = int(rng.integers(4, 7))
            n2 = int(rng.integers(4, 7))
            f1 = [FILLERS[int(rng.integers(0, len(FILLERS)))] for _ in range(n1)]
            f2 = [FILLERS[int(rng.integers(0, len(FILLERS)))] for _ in range(n2)]
            prompt = ["<BIND>", "var", k, *f1, op, *f2, "run"]
            comp = [ans, EOS_TOKEN]
        else:
            raise ValueError(f"Unsupported domain_idx {domain_idx}.")

        items.append((vocab.encode_tokens(prompt), vocab.encode_tokens(comp)))
    return items


def evaluate_deep_domain(
    net: DeepSelectiveNetwork,
    episodes: list[tuple[list[int], list[int]]],
) -> tuple[float, float, np.ndarray, list[float]]:
    """Evaluate teacher-forced E_norm, exact greedy generation accuracy, routing frequencies, and per-layer |tanh(v)|."""
    eos_id = net.vocab.eos_id
    assert eos_id is not None

    e_norms: list[float] = []
    hits = 0
    route_sum = np.zeros(net.n_columns, dtype=np.float64)
    route_steps = 0
    layer_act_sums = np.zeros(net.depth, dtype=np.float64)

    for prompt_ids, comp_ids in episodes:
        full_ids = prompt_ids + comp_ids
        loss_start = len(prompt_ids)
        net.reset_state()
        for t in range(loss_start - 1):
            net.observe(full_ids[t])
        for t in range(loss_start - 1, len(full_ids) - 1):
            net.observe(full_ids[t])
            logits, _ = net.output_head.forward_logits_and_probs(net.last_layer_outputs[-1])
            _, e_norm = net.output_head.cross_entropy_and_norm(logits, full_ids[t + 1])
            e_norms.append(e_norm)
            r_mask = net.last_route_mask
            route_sum += r_mask.astype(np.float64)
            route_steps += 1
            if bool(np.any(r_mask)):
                for l_idx, lay in enumerate(net.layers):
                    layer_act_sums[l_idx] += float(np.mean(np.abs(np.tanh(lay.v[r_mask]))))

        gen = net.generate(prompt_ids, max_new_tokens=len(comp_ids) + 1, temperature=0.0, eos_id=eos_id)
        if gen == comp_ids:
            hits += 1

    mean_en = float(np.mean(e_norms))
    acc = float(hits) / float(len(episodes))
    freq = route_sum / float(max(1, route_steps))
    layer_acts = [float(x / max(1, route_steps)) for x in layer_act_sums]
    return mean_en, acc, freq, layer_acts


def _cross_overlap(freqs: list[np.ndarray]) -> float:
    def _pair(a: np.ndarray, b: np.ndarray) -> float:
        den = float(np.sum(np.maximum(a, b)))
        return float(np.sum(np.minimum(a, b)) / den) if den > 0.0 else 0.0

    return (_pair(freqs[0], freqs[1]) + _pair(freqs[0], freqs[2]) + _pair(freqs[1], freqs[2])) / 3.0


def run_deep_three_domain_model(
    net: DeepSelectiveNetwork,
    train_domains: list[list[tuple[list[int], list[int]]]],
    eval_domains: list[list[tuple[list[int], list[int]]]],
    checkpoint_dir: Path | None = None,
    hotplug_expand_before_phase3: int = 0,
) -> dict[str, object]:
    """Run zero-replay 3-phase incremental training with optional atomic checkpointing and column Hot-Plug."""
    eos_id = net.vocab.eos_id
    assert eos_id is not None

    # Snapshot initial upper-layer weights on initial columns to prove upper-layer learning.
    init_w_upper = [lay.W[: net.active_count(), : net.active_count()].copy() for lay in net.layers[1:]]

    wakes_per_phase: list[int] = []
    cap_before_expand: dict[str, object] | None = None
    cap_after_expand: dict[str, object] | None = None
    expand_max_diff = 0.0

    en_rec_pre = acc_rec_pre = 0.0
    en_ovr_pre = acc_ovr_pre = 0.0

    for phase_idx, domain_eps in enumerate(train_domains):
        p_wakes = 0
        for prompt_ids, comp_ids in domain_eps:
            diags = net.train_sequence(prompt_ids + comp_ids, loss_start_idx=len(prompt_ids))
            for d in diags:
                if d.wake_event is not None:
                    p_wakes += 1
        wakes_per_phase.append(p_wakes)

        if phase_idx == 0:
            net.relax(steps=20)
            en_rec_pre, acc_rec_pre, _, _ = evaluate_deep_domain(net, eval_domains[0])
            if checkpoint_dir is not None:
                p1 = checkpoint_dir / "phase1.npz"
                net.save_checkpoint(p1)
                del net
                net = DeepSelectiveNetwork.load_checkpoint(p1)

        elif phase_idx == 1:
            net.relax(steps=20)
            en_ovr_pre, acc_ovr_pre, _, _ = evaluate_deep_domain(net, eval_domains[1])
            if checkpoint_dir is not None:
                p2 = checkpoint_dir / "phase2.npz"
                net.save_checkpoint(p2)
                del net
                net = DeepSelectiveNetwork.load_checkpoint(p2)

            if hotplug_expand_before_phase3 > 0:
                cap_before_expand = net.capacity_report()
                pre_probs: list[np.ndarray] = []
                pre_gens: list[list[int]] = []
                for dom_eval in (eval_domains[0][:6], eval_domains[1][:6]):
                    for prompt_ids, comp_ids in dom_eval:
                        net.reset_state()
                        for tok in prompt_ids:
                            net.observe(tok)
                        pre_probs.append(net.predict_probs())
                        pre_gens.append(
                            net.generate(prompt_ids, max_new_tokens=len(comp_ids) + 1, temperature=0.0, eos_id=eos_id)
                        )

                net.expand_dormant_columns(hotplug_expand_before_phase3)
                cap_after_expand = net.capacity_report()

                p_idx = 0
                for dom_eval in (eval_domains[0][:6], eval_domains[1][:6]):
                    for prompt_ids, comp_ids in dom_eval:
                        net.reset_state()
                        for tok in prompt_ids:
                            net.observe(tok)
                        diff = float(np.max(np.abs(net.predict_probs() - pre_probs[p_idx])))
                        expand_max_diff = max(expand_max_diff, diff)
                        post_gen = net.generate(
                            prompt_ids, max_new_tokens=len(comp_ids) + 1, temperature=0.0, eos_id=eos_id
                        )
                        assert post_gen == pre_gens[p_idx]
                        p_idx += 1

    net.relax(steps=20)
    en_rec_post, acc_rec_post, f_rec, acts_rec = evaluate_deep_domain(net, eval_domains[0])
    en_ovr_post, acc_ovr_post, f_ovr, acts_ovr = evaluate_deep_domain(net, eval_domains[1])
    en_bnd_post, acc_bnd_post, f_bnd, acts_bnd = evaluate_deep_domain(net, eval_domains[2])

    d_rec = en_rec_post - en_rec_pre
    d_ovr = en_ovr_post - en_ovr_pre
    total_forgetting = max(d_rec, 0.0) + max(d_ovr, 0.0)
    avg_en = (en_rec_post + en_ovr_post + en_bnd_post) / 3.0
    cross_ov = _cross_overlap([f_rec, f_ovr, f_bnd])
    mean_layer_acts = [
        (acts_rec[l] + acts_ovr[l] + acts_bnd[l]) / 3.0 for l in range(net.depth)
    ]
    upper_w_drift = [
        float(np.linalg.norm(net.layers[l + 1].W[: init_w_upper[l].shape[0], : init_w_upper[l].shape[1]] - init_w_upper[l]))
        for l in range(len(init_w_upper))
    ]

    return {
        "en_rec_pre": en_rec_pre,
        "en_rec_post": en_rec_post,
        "delta_rec": d_rec,
        "acc_rec_pre": acc_rec_pre,
        "acc_rec_post": acc_rec_post,
        "en_ovr_pre": en_ovr_pre,
        "en_ovr_post": en_ovr_post,
        "delta_ovr": d_ovr,
        "acc_ovr_pre": acc_ovr_pre,
        "acc_ovr_post": acc_ovr_post,
        "en_bnd_post": en_bnd_post,
        "acc_bnd_post": acc_bnd_post,
        "total_forgetting": total_forgetting,
        "avg_e_norm": avg_en,
        "cross_overlap": cross_ov,
        "wakes_per_phase": wakes_per_phase,
        "cap_before_expand": cap_before_expand,
        "cap_after_expand": cap_after_expand,
        "cap_final": net.capacity_report(),
        "expand_max_diff": expand_max_diff,
        "mean_layer_acts": mean_layer_acts,
        "upper_w_drift": upper_w_drift,
    }


def test_L5B_07_deep_long_range_incremental_three_domain_ablation(tmp_path: Path) -> None:
    """Zero-replay D=3 long-range 3-domain continual ablation with Checkpointing & Hot-Plug Expansion (v5.2.1-locked)."""
    vocab = build_level5b_vocab()
    rng_data = np.random.default_rng(20265107)
    phase_budgets = (3000, 3000, 3600)
    train_domains = [sample_domain_episodes(vocab, d, phase_budgets[d], rng_data) for d in range(3)]
    eval_domains = [sample_domain_episodes(vocab, d, 40, rng_data) for d in range(3)]

    # Model A: Level 5B Deep Selective + Top-K + Atomic Checkpointing + Hot-Plug (H: 24 -> 36, init=12, top_k=12, b_wake=12)
    net_a = DeepSelectiveNetwork(
        vocab=vocab,
        n_columns=24,
        init_active_columns=12,
        config=DeepSelectiveConfig(depth=3, top_k=12, b_wake=12, use_selective_gate=True),
        seed=202651071,
    )
    res_a = run_deep_three_domain_model(
        net_a,
        train_domains,
        eval_domains,
        checkpoint_dir=tmp_path,
        hotplug_expand_before_phase3=12,
    )

    # Model B: Matched Deep Fixed-lambda (ONLY difference vs Model A is use_selective_gate=False)
    net_b = DeepSelectiveNetwork(
        vocab=vocab,
        n_columns=36,
        init_active_columns=12,
        config=DeepSelectiveConfig(depth=3, top_k=12, b_wake=12, use_selective_gate=False),
        seed=202651071,
    )
    res_b = run_deep_three_domain_model(net_b, train_domains, eval_domains)

    # Model C: Unprotected Deep Selective without Top-K (matched final capacity H=36, gamma=0, alpha_k=0)
    net_c = DeepSelectiveNetwork(
        vocab=vocab,
        n_columns=36,
        init_active_columns=36,
        config=DeepSelectiveConfig(
            depth=3,
            top_k=None,
            freeze_output_bias=False,
            use_selective_gate=True,
            gamma=0.0,
            alpha_k=0.0,
            auto_wake=False,
        ),
        seed=202651071,
    )
    res_c = run_deep_three_domain_model(net_c, train_domains, eval_domains)

    # 1. Exact bitwise 0.0 Hot-Plug expansion & capacity transition 24 -> 36.
    assert float(res_a["expand_max_diff"]) == 0.0
    cb = res_a["cap_before_expand"]
    ca = res_a["cap_after_expand"]
    assert isinstance(cb, dict) and isinstance(ca, dict)
    assert cb["total"] == 24 and ca["total"] == 36
    assert int(ca["dormant"]) == int(cb["dormant"]) + 12

    # 2. Model A solves ALL 3 long-range domains (>= 90% greedy gen, E_norm < 0.08), < 0.02 forgetting, < 0.05 overlap.
    assert float(res_a["en_rec_pre"]) < 0.08
    assert float(res_a["en_rec_post"]) < 0.08
    assert float(res_a["en_ovr_pre"]) < 0.08
    assert float(res_a["en_ovr_post"]) < 0.08
    assert float(res_a["en_bnd_post"]) < 0.08
    assert float(res_a["acc_rec_post"]) >= 0.90
    assert float(res_a["acc_ovr_post"]) >= 0.90
    assert float(res_a["acc_bnd_post"]) >= 0.90
    assert float(res_a["total_forgetting"]) < 0.02
    assert float(res_a["cross_overlap"]) < 0.05

    # 3. Proof of upper-layer (l = 2, 3) activity, weight learning, and stiffness growth.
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

    # 4. Decisive superiority over Model B (Deep Fixed-lambda) and Model C (Unprotected Deep Selective).
    acc_a_avg = (
        float(res_a["acc_rec_post"]) + float(res_a["acc_ovr_post"]) + float(res_a["acc_bnd_post"])
    ) / 3.0
    acc_b_avg = (
        float(res_b["acc_rec_post"]) + float(res_b["acc_ovr_post"]) + float(res_b["acc_bnd_post"])
    ) / 3.0
    assert acc_a_avg > acc_b_avg + 0.25
    assert float(res_a["avg_e_norm"]) < float(res_b["avg_e_norm"]) * 0.40

    assert float(res_c["total_forgetting"]) > 0.20
    assert float(res_a["total_forgetting"]) < float(res_c["total_forgetting"]) * 0.15
    assert float(res_a["avg_e_norm"]) < float(res_c["avg_e_norm"]) * 0.40

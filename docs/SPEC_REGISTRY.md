# Specification & Architecture Registry

**Rule of truth:** Code in `src/spring_cell/` and `tests/` is authoritative. Historical spec files in `docs/specs/` and `docs/archive/` are preserved verbatim; any verified divergence from locked code is recorded in Section 3 below.

## 1. Canonical Level Map (`324` Tests Total)

| Level | Locked Version *(also schema, 5A–6B)* | Status | Source Files (`src/spring_cell/` for 1–6A; `experiments/` for 6B) | Tests (`tests/`) | Canonical Spec |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `1.1.0-locked` | Frozen | `activations.py`, `types.py`, `config.py`, `cell.py` *(exported via `__init__.py`)* | `test_contracts.py` (44), `test_invariants.py` (8), `test_continual_cell.py` (1) — **53** | [`docs/specs/level1_predictive_spring_cell_spec.md`](specs/level1_predictive_spring_cell_spec.md) |
| **2** | `2.5.0-locked` | Frozen | `network_types.py`, `network_config.py`, `layer.py`, `controller.py`, `network.py` *(exported via `__init__.py`)* | `test_level2_contracts.py` (54), `test_level2_invariants.py` (8), `test_level2_continual.py` (1) — **63** | [`docs/specs/level2_predictive_spring_network_spec.md`](specs/level2_predictive_spring_network_spec.md) |
| **3** | `3.0.0-experiment` | **DISCARDED** | *None (rolled back prior to `git init`)* | *None* | *Archived:* [`docs/archive/level 3.md`](archive/level%203.md) |
| **4A** | `4.1.0-locked` | Frozen | `temporal_config.py`, `temporal_layer.py`, `temporal_network.py` | `test_level4a_contracts.py` (16), `test_level4a_invariants.py` (7), `test_level4a_continual.py` (1) — **24** | [`docs/specs/level4a_temporal_spring_network_spec.md`](specs/level4a_temporal_spring_network_spec.md) |
| **4B** | `4.3.1-locked` | Frozen | `temporal_topk_config.py`, `temporal_topk_layer.py`, `temporal_topk_network.py` | `test_level4b_contracts.py` (31), `test_level4b_invariants.py` (5), `test_level4b_continual.py` (1) — **37** | [`docs/specs/level4b_topk_shared_head_spec.md`](specs/level4b_topk_shared_head_spec.md) |
| **5A** | `5.0.0-locked` | Frozen | `language_vocab.py`, `language_config.py`, `language_layer.py`, `language_network.py` | `test_level5a_contracts.py` (23), `test_level5a_invariants.py` (6), `test_level5a_continual.py` (1) — **30** | [`docs/specs/level5a_language_spring_spec.md`](specs/level5a_language_spring_spec.md) |
| **5B** | `5.2.1-locked` | Frozen | `deep_selective_config.py`, `deep_selective_layer.py`, `deep_selective_network.py` | `test_level5b_contracts.py` (32), `test_level5b_invariants.py` (6), `test_level5b_continual.py` (1) — **39** | [`docs/specs/level5b_deep_selective_spec.md`](specs/level5b_deep_selective_spec.md) |
| **5C** | `5.3.2-locked` | Frozen baseline | `torch_realtext_tokenizer.py`, `torch_realtext_config.py`, `torch_realtext_layer.py`, `torch_realtext_network.py` | `test_level5c_contracts.py` (23), `test_level5c_invariants.py` (6), `test_level5c_continual.py` (1) — **30** | [`docs/specs/level5c_torch_realtext_spec.md`](specs/level5c_torch_realtext_spec.md) |
| **6A** | `6.0.0-locked` | Active core | `v6/__init__.py`, `v6/config.py`, `v6/springs.py`, `v6/hourglass.py`, `v6/gated_delta.py`, `v6/spring_moe.py`, `v6/network.py` | `test_level6a_contracts.py` (35), `test_level6a_invariants.py` (6), `test_level6a_continual.py` (1) — **42** | [`docs/specs/level6a_v6_core_spec.md`](specs/level6a_v6_core_spec.md) |
| **6B** | `6.1.0-locked` | Active harness | `experiments/{__init__,config,datasets,adapters,telemetry,runner}.py`, `experiments/configs/{smoke_1m_v6,scale_10m_v6}.yaml`, `notebooks/colab_level6b.ipynb` | `test_level6b_workflow.py` (6) — **6** | [`docs/specs/level6b_experiment_workflow_spec.md`](specs/level6b_experiment_workflow_spec.md) |

## 2. Archived Drafts & Duplicates (`docs/archive/`)

| Archived File | Reason | Superseded By |
| :--- | :--- | :--- |
| [`docs/archive/code_artifact.md`](archive/code_artifact.md) | Byte-identical duplicate | `docs/specs/level1_predictive_spring_cell_spec.md` |
| [`docs/archive/prective spring network.md`](archive/prective%20spring%20network.md) | Byte-identical duplicate (filename typo) | `docs/specs/level2_predictive_spring_network_spec.md` |
| [`docs/archive/level 3.md`](archive/level%203.md) | Discarded contextual dendritic branching ablation (`3.0.0-experiment`) | Level 4B (`Thresholded Top-K`) |
| [`docs/archive/4a.md`](archive/4a.md) | Superseded `4.0.0-locked` draft (pre-`β`-compensated init & 2D shared-channel tasks) | `docs/specs/level4a_temporal_spring_network_spec.md` (`4.1.0-locked`) |
| [`docs/archive/4b_top_k.md`](archive/4b_top_k.md) | Superseded `4.2.0-locked` draft (`top_k=8`, `[5,32,1]`, names nonexistent `TemporalPredictiveSpringNetwork`) | `docs/specs/level4b_topk_shared_head_spec.md` (`4.3.1-locked`) |
| [`docs/archive/5b.md`](archive/5b.md) | Superseded `5.1.0-locked` draft (`alpha_0=(0.75..0.08)`, pre-`gate_lr_mult`/`upper_w_gain`/`N_eff`) | `docs/specs/level5b_deep_selective_spec.md` (`5.2.1-locked`) |
| [`docs/archive/5c_pytorch.md`](archive/5c_pytorch.md) | Superseded `5.3.0-locked` draft (pre-`sigma_e=0.035`, Zero-Gate Full-Rank Silent Wake, Physical Gate Spring) | `docs/specs/level5c_torch_realtext_spec.md` (`5.3.2-locked`) |
| [`docs/archive/6a_spring_pc_v6_0_0_locked.md`](archive/6a_spring_pc_v6_0_0_locked.md) | Byte-identical duplicate of locked Level 6A upload | `docs/specs/level6a_v6_core_spec.md` (`6.0.0-locked`) |
| [`docs/archive/6b_colab_a100_v6_1_0_locked.md`](archive/6b_colab_a100_v6_1_0_locked.md) | Byte-identical duplicate of locked Level 6B upload | `docs/specs/level6b_experiment_workflow_spec.md` (`6.1.0-locked`) |

## 3. Verified Spec & Docstring Errata

| Location (`file:line`) | Documented Statement | Verified Code Behavior |
| :--- | :--- | :--- |
| `docs/specs/level5a_language_spring_spec.md:44` | `ctx_step` increments after `observe`, `predict`, and `step`. | `predict_probs()` (`src/spring_cell/language_network.py:209-229`) is strictly read-only; `self.ctx_step += 1` runs only in `forward_temporal()` (`src/spring_cell/language_layer.py:406`). |
| `docs/specs/level5c_torch_realtext_spec.md:12` | Lists `26` prior source files and freezes `pyproject.toml`. | Actual prior `src/spring_cell/*.py` count is **23** (`27` total incl. Level 5C). Post-tag `v5.3.2-locked`, `pyproject.toml` was updated to `version = "5.3.2"` with optional `torch>=2.2`. |
| `docs/specs/level5c_torch_realtext_spec.md:49` | Lists 7 tensors frozen on `<PAD>`. | `TorchSelectiveResidualLayer.forward_temporal()` (`src/spring_cell/torch_realtext_layer.py:366-374`) also freezes `x_bar`, `last_alpha`, `last_delta_gate`, and layer output `mu_next` (stored as `_last_layer_outputs`), and `TorchRealTextNetwork` freezes `_last_route_mask` (`src/spring_cell/torch_realtext_network.py:569, 935`). |
| `docs/specs/level4a_temporal_spring_network_spec.md:9` | References "Section 6" for `test_L4A_08`. | The verification suite is **Section 4** (`L63`). |
| `docs/specs/level2_predictive_spring_network_spec.md:132, 136` | Section 5 heading reads `v2.3.0-locked`. | `NetworkConfig` defaults last changed in `v2.3.0`; full Level 2 spec and code are `2.5.0-locked`. |
| `src/spring_cell/torch_realtext_tokenizer.py:1, 735, 762` | Header says `v5.3.0-locked`; `from_jsonl`/`from_text_file` docstrings say `"Stream"`. | Level 5C release is `5.3.2-locked`; both methods read entire files into RAM before batching (`L737-751`, `L766-794`). |
| `src/spring_cell/network_config.py:1, 138` & `temporal_{config,layer,network}.py` | Docstrings say `v2.0.0-locked` (`network_config.py:1, 138`) and `v4.0.0-locked` (`temporal_config.py:1`, `temporal_layer.py:3`, `temporal_network.py:3, 36`). | Locked releases are `2.5.0-locked` and `4.1.0-locked`. |
| `src/spring_cell/deep_selective_config.py:51` | Docstring cites `level5b_deep_selective_spec.md`. | Canonical file now lives at `docs/specs/level5b_deep_selective_spec.md`. |
| `src/spring_cell/torch_realtext_config.py:33` | Defines 63 total fields (59 inherited via 6-level MRO + 4 new: `embed_dim`, `proj_seed`, `device`, `dtype`). | 8 inherited fields (`theta_z`, `sigma_init`, `activation`, `selectivity_mode`, `lambda_bank`, `lambda_ctx`, `w_init_gain`, `ce_eps`) are unused at runtime in Level 5C (`activation` hardcodes `tanh`). |
| `docs/specs/level6a_v6_core_spec.md:42` | Mentions an `L_min = 1` boundary exception on whitespace/newlines. | Locked code (`src/spring_cell/v6/hourglass.py:682-686`) enforces `l_curr >= cfg.patch_l_min` on newlines and `max(3, cfg.patch_l_min)` on whitespace delimiters to guarantee overflow-free `c_cap = max(1, 1 + (T - 1) // L_min)` without host sync. |
| `docs/specs/level6a_v6_core_spec.md` (Section 5.4) & `level6b_experiment_workflow_spec.md` | Static `theta_err = 0.20`, concept-counted `tau` (`t_ramp/grace/cooldown_concepts`), `std_floor = 0.05`, and greedy-only generation. | Post-L4 dynamics fix (`src/spring_cell/v6/{config,spring_moe,network}.py`, `experiments/{config,datasets,runner}.py`, `experiments/configs/*.yaml`): dual fast/slow error EMAs (`e_fast_ema` vs `e_norm_ema + delta_err` & step-0 `e_norm > e_fast_prev + delta_err`, `error_ema_init = 1.0`), unbiased total-variance cosine calibration (`3σ` outlier guard, `std_floor = 0.015`), excess-tail `relu(z_drop - 1.0)` novelty (`z_novel = 0.35`, sustained error-regime gate, 3-step `novel_streak` persistence), step-based lifecycle (`t_ramp/grace/cooldown_steps`), non-petrifying YAML stiffness kinetics, stride `chunk_bytes - 1` overlap, `generation_temperature = 0.8` (+ greedy comparison), and flushed progress logs. |

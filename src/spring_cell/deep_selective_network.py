"""Level 5B DeepSelectiveNetwork: Aligned Residual Columns, Coupled Selective Gate, Exact 3-Path Deep PC,
Deep Atomic Checkpointing (`allow_pickle=False`), Column Hot-Plug Expansion, & Capacity Monitor (`v5.2.1-locked`).

Strictly isolated from Levels 1, 2, 4A, 4B, and 5A. Reuses `LanguageVocab`, `OneHotTokenEncoder`,
`SoftmaxVocabHead`, `DormantPoolController`, and diagnostics dataclasses strictly read-only.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import overload

import numpy as np
from numpy.typing import NDArray

from .controller import DormantPoolController
from .deep_selective_config import (
    RESIDUAL_CLIP_MARGIN,
    DeepSelectiveConfig,
)
from .deep_selective_layer import DeepSelectiveLayer, _tanh_exact_deriv
from .language_config import ONSET_TRACE_CLIP_MAX, ONSET_TRACE_CLIP_MIN
from .language_layer import SoftmaxVocabHead
from .language_vocab import LanguageVocab, OneHotTokenEncoder, TokenEncoder
from .network_config import (
    BACKTRACK_HALVING_FACTOR,
    ENERGY_DESCENT_TOL,
    HALF_FACTOR,
    MIN_WELFORD_SAMPLES,
    WELFORD_SE_EPS,
)
from .network_types import LayerDiagnostics, NetworkStepDiagnostics, WakeEvent
from .temporal_topk_config import PROTO_NORM_EPS, WARMUP_SIMILARITY_SCORE
from .types import CellState

DEEP_CHECKPOINT_SCHEMA_VERSION: str = "5.2.1-locked"
_STATE_DORMANT: int = 0
_STATE_MATURING: int = 1
_STATE_ACTIVE: int = 2
_INT_TO_CELL_STATE: dict[int, CellState] = {
    _STATE_DORMANT: CellState.DORMANT,
    _STATE_MATURING: CellState.MATURING,
    _STATE_ACTIVE: CellState.ACTIVE,
}
_PROB_LOG_FLOOR: float = 1e-300
_UNIT: float = 1.0
_ZERO: float = 0.0
_ZERO_BASELINE_E_NORM: float = 1.0


class DeepSelectiveNetwork:
    """Deep Aligned Residual Column Network with Coupled Selective Memory Gates (`v5.2.1-locked`)."""

    def __init__(
        self,
        vocab: LanguageVocab,
        n_columns: int,
        init_active_columns: int,
        config: DeepSelectiveConfig | None = None,
        encoder: TokenEncoder | None = None,
        seed: int = 0,
    ) -> None:
        if not isinstance(vocab, LanguageVocab):
            raise TypeError(f"vocab must be a LanguageVocab, got {type(vocab).__name__}.")
        if isinstance(n_columns, bool) or not isinstance(n_columns, int) or n_columns < 1:
            raise ValueError(f"n_columns must be an int >= 1, got {n_columns!r}.")
        if isinstance(init_active_columns, bool) or not isinstance(init_active_columns, int):
            raise TypeError(
                f"init_active_columns must be an int, got {type(init_active_columns).__name__}."
            )
        if not (1 <= init_active_columns <= n_columns):
            raise ValueError(
                f"init_active_columns must be in [1, {n_columns}], got {init_active_columns}."
            )

        if config is None:
            config = DeepSelectiveConfig()
        if not isinstance(config, DeepSelectiveConfig):
            raise TypeError(f"config must be a DeepSelectiveConfig, got {type(config).__name__}.")

        if encoder is None:
            encoder = OneHotTokenEncoder(vocab.size)
        if not isinstance(encoder, TokenEncoder):
            raise TypeError(f"encoder must be a TokenEncoder, got {type(encoder).__name__}.")
        if encoder.vocab_size != vocab.size:
            raise ValueError(
                f"encoder.vocab_size ({encoder.vocab_size}) must match vocab.size ({vocab.size})."
            )
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an int, got {type(seed).__name__}.")

        self._vocab: LanguageVocab = vocab
        self._encoder: TokenEncoder = encoder
        self._config: DeepSelectiveConfig = config
        self._n_columns: int = n_columns
        self._depth: int = config.depth
        self._rng: np.random.Generator = np.random.default_rng(seed)

        embed_dim = encoder.embed_dim

        # Shared vertical column lifecycle, prototypes, and Dual Welford statistics (Section 2).
        self.states: NDArray[np.int8] = np.full(n_columns, _STATE_DORMANT, dtype=np.int8)
        self.states[:init_active_columns] = _STATE_ACTIVE
        self.tau: NDArray[np.int64] = np.zeros(n_columns, dtype=np.int64)
        self.prototypes: NDArray[np.float64] = np.zeros((n_columns, embed_dim), dtype=np.float64)
        self.proto_steps: NDArray[np.int64] = np.zeros(n_columns, dtype=np.int64)

        self.benefit_count: NDArray[np.int64] = np.zeros(n_columns, dtype=np.int64)
        self.benefit_mean: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.benefit_m2: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.skill_count: NDArray[np.int64] = np.zeros(n_columns, dtype=np.int64)
        self.skill_mean: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.skill_m2: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)

        # Shared onset-weighted cumulative context trace (working memory; cleared on reset_state()).
        self.ctx_trace: NDArray[np.float64] = np.zeros(embed_dim, dtype=np.float64)
        self.ctx_step: int = 0

        # Build D aligned residual layers.
        col_active_mask = self.non_dormant_mask().copy()
        self.layers: list[DeepSelectiveLayer] = []
        for l_idx in range(self._depth):
            is_first = l_idx == 0
            in_dim = embed_dim if is_first else n_columns
            in_mask = np.ones(embed_dim, dtype=np.bool_) if is_first else col_active_mask
            layer = DeepSelectiveLayer(
                n_inputs=in_dim,
                n_columns=n_columns,
                config=config,
                init_active=init_active_columns,
                rng=self._rng,
                is_first_layer=is_first,
                active_input_mask=in_mask,
            )
            self.layers.append(layer)

        # Shared SoftmaxVocabHead (reused strictly read-only from Level 5A).
        self.output_head: SoftmaxVocabHead = SoftmaxVocabHead(
            n_inputs=n_columns,
            vocab_size=vocab.size,
            config=config,
            rng=self._rng,
            active_input_mask=col_active_mask,
        )

        self.controller: DormantPoolController = DormantPoolController(config)
        self._output_error_ema: float = float(config.error_ema_init)
        self._last_route_mask: NDArray[np.bool_] = col_active_mask.copy()
        self._last_layer_outputs: list[NDArray[np.float64]] = [
            np.zeros(n_columns, dtype=np.float64) for _ in range(self._depth)
        ]

    # -- Metadata, Column Masks, & Capacity Queries --------------------------

    @property
    def vocab(self) -> LanguageVocab:
        return self._vocab

    @property
    def encoder(self) -> TokenEncoder:
        return self._encoder

    @property
    def config(self) -> DeepSelectiveConfig:
        return self._config

    @property
    def depth(self) -> int:
        return self._depth

    @property
    def n_columns(self) -> int:
        return self._n_columns

    @property
    def output_error_ema(self) -> float:
        return self._output_error_ema

    @output_error_ema.setter
    def output_error_ema(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
            raise TypeError("output_error_ema must be a real number.")
        scalar = float(value)
        if not math.isfinite(scalar) or scalar < _ZERO:
            raise ValueError(f"output_error_ema must be finite and >= 0.0, got {scalar}.")
        self._output_error_ema = scalar

    @property
    def last_route_mask(self) -> NDArray[np.bool_]:
        return self._last_route_mask.copy()

    @property
    def last_layer_alphas(self) -> tuple[NDArray[np.float64], ...]:
        return tuple(layer.last_alpha.copy() for layer in self.layers)

    @property
    def last_layer_outputs(self) -> tuple[NDArray[np.float64], ...]:
        return tuple(out.copy() for out in self._last_layer_outputs)

    def column_states(self) -> tuple[CellState, ...]:
        return tuple(_INT_TO_CELL_STATE[int(s)] for s in self.states)

    def active_mask(self) -> NDArray[np.bool_]:
        return self.states == _STATE_ACTIVE

    def maturing_mask(self) -> NDArray[np.bool_]:
        return self.states == _STATE_MATURING

    def dormant_mask(self) -> NDArray[np.bool_]:
        return self.states == _STATE_DORMANT

    def non_dormant_mask(self) -> NDArray[np.bool_]:
        return self.states != _STATE_DORMANT

    def active_count(self) -> int:
        return int(np.sum(self.active_mask()))

    def maturing_count(self) -> int:
        return int(np.sum(self.maturing_mask()))

    def dormant_count(self) -> int:
        return int(np.sum(self.dormant_mask()))

    def column_gates(self) -> NDArray[np.float64]:
        gates = np.zeros(self._n_columns, dtype=np.float64)
        gates[self.states == _STATE_ACTIVE] = _UNIT
        mat = self.states == _STATE_MATURING
        if bool(np.any(mat)):
            gates[mat] = np.minimum(
                _UNIT,
                (self.tau[mat].astype(np.float64) + _UNIT) / float(self._config.t_ramp),
            )
        return gates

    def column_effective_stiffness(self) -> NDArray[np.float64]:
        """Mean across all D layers of each column's content+gate effective stiffness (Section 3.3)."""
        nd = self.non_dormant_mask()
        if not bool(np.any(nd)):
            return np.zeros(self._n_columns, dtype=np.float64)
        in_masks = [np.ones(self._encoder.embed_dim, dtype=np.bool_)] + [nd] * (self._depth - 1)
        total_k = np.zeros(self._n_columns, dtype=np.float64)
        for l_idx, layer in enumerate(self.layers):
            k_l, _, _ = layer.effective_stiffness_parts(nd, active_input_mask=in_masks[l_idx])
            total_k += k_l
        return total_k / float(self._depth)

    def saturation_fraction(self) -> float:
        act = self.active_mask()
        if not bool(np.any(act)):
            return _ZERO
        k_col = self.column_effective_stiffness()
        return float(np.mean(k_col[act] >= self._config.k_sat_cell))

    def capacity_report(self) -> dict[str, object]:
        """Column lifecycle counts plus per-layer stiffness & activity metrics (Section 4)."""
        thr = self._config.k_locked_threshold
        act = self.active_mask()
        mat = self.maturing_mask()
        dorm = self.dormant_mask()
        nd = self.non_dormant_mask()
        k_col = self.column_effective_stiffness()

        in_masks = [np.ones(self._encoder.embed_dim, dtype=np.bool_)] + [nd] * (self._depth - 1)
        per_layer: list[dict[str, float]] = []
        for l_idx, layer in enumerate(self.layers):
            k_l, k_w, k_g = layer.effective_stiffness_parts(nd, active_input_mask=in_masks[l_idx])
            w_act_norm = (
                float(np.linalg.norm(layer.W[nd][:, in_masks[l_idx]]))
                if bool(np.any(nd)) and bool(np.any(in_masks[l_idx]))
                else _ZERO
            )
            g_act_norm = (
                float(np.linalg.norm(layer.G[nd][:, in_masks[l_idx]]))
                if bool(np.any(nd)) and bool(np.any(in_masks[l_idx]))
                else _ZERO
            )
            delta_nl = (
                float(np.mean(np.abs(np.tanh(layer.v[nd])))) if bool(np.any(nd)) else _ZERO
            )
            per_layer.append(
                {
                    "layer_idx": float(l_idx + 1),
                    "mean_k_eff_active": float(np.mean(k_l[act])) if bool(np.any(act)) else _ZERO,
                    "mean_k_w_active": float(np.mean(k_w[act])) if bool(np.any(act)) else _ZERO,
                    "mean_k_g_active": float(np.mean(k_g[act])) if bool(np.any(act)) else _ZERO,
                    "w_frobenius": w_act_norm,
                    "g_frobenius": g_act_norm,
                    "mean_abs_tanh_v": delta_nl,
                }
            )

        return {
            "total": int(self._n_columns),
            "active_locked": int(np.sum(act & (k_col >= thr))),
            "active_plastic": int(np.sum(act & (k_col < thr))),
            "maturing": int(np.sum(mat)),
            "dormant": int(np.sum(dorm)),
            "layers": per_layer,
        }

    # -- Shared Onset-Weighted Context Trace & Vertical Top-K Routing --------

    def compute_column_routing(
        self,
        x_arr: NDArray[np.float64],
        ctx_prev: NDArray[np.float64] | None = None,
        ctx_step: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        """Compute column-level (ctx_next, s_hat, similarities, route_mask) read-only."""
        cfg = self._config
        c_prev = self.ctx_trace if ctx_prev is None else ctx_prev
        step_t = self.ctx_step if ctx_step is None else ctx_step

        onset_weight = cfg.gamma_onset ** step_t
        ctx_next = np.clip(
            c_prev + onset_weight * x_arr,
            ONSET_TRACE_CLIP_MIN,
            ONSET_TRACE_CLIP_MAX,
        )
        ctx_norm = float(np.linalg.norm(ctx_next))
        s_hat = ctx_next / (ctx_norm + PROTO_NORM_EPS)

        sims = np.zeros(self._n_columns, dtype=np.float64)
        route_mask = np.zeros(self._n_columns, dtype=np.bool_)

        mat_mask = self.maturing_mask()
        act_mask = self.active_mask()

        if cfg.top_k is None:
            route_mask[act_mask | mat_mask] = True
            sims[act_mask | mat_mask] = WARMUP_SIMILARITY_SCORE
            return ctx_next, s_hat, sims, route_mask

        non_dorm = act_mask | mat_mask
        if bool(np.any(non_dorm)):
            p_norms = np.linalg.norm(self.prototypes[non_dorm], axis=1)
            p_hat = self.prototypes[non_dorm] / (p_norms[:, None] + PROTO_NORM_EPS)
            sims[non_dorm] = p_hat @ s_hat

        # MATURING columns stay outside ACTIVE Top-K competition; post-warmup gated by sim >= theta_sim.
        if bool(np.any(mat_mask)):
            warmup_mat = mat_mask & (self.proto_steps < cfg.proto_warmup_steps)
            sims[warmup_mat] = WARMUP_SIMILARITY_SCORE
            route_mask[warmup_mat] = True
            post_mat = mat_mask & ~warmup_mat
            if bool(np.any(post_mat)):
                route_mask[post_mat] = sims[post_mat] >= cfg.sim_threshold

        # ACTIVE columns: warmup override sim=1.0; select up to top_k with sim >= theta_sim.
        if bool(np.any(act_mask)):
            warmup_act = act_mask & (self.proto_steps < cfg.proto_warmup_steps)
            sims[warmup_act] = WARMUP_SIMILARITY_SCORE
            candidates = np.flatnonzero(act_mask & (sims >= cfg.sim_threshold))
            if candidates.size > 0:
                if candidates.size <= cfg.top_k:
                    winners = candidates
                else:
                    order = np.argsort(-sims[candidates], kind="stable")
                    winners = candidates[order[: cfg.top_k]]
                route_mask[winners] = True

        return ctx_next, s_hat, sims, route_mask

    # -- Working Memory, Observation, Read-Only Prediction, Relaxation -------

    def reset_state(self) -> None:
        """Clear all temporary working memory across all D layers and shared context trace."""
        for layer in self.layers:
            layer.reset_state()
        self.ctx_trace.fill(_ZERO)
        self.ctx_step = 0
        self._last_route_mask = self.non_dormant_mask().copy()
        self._last_layer_outputs = [
            np.zeros(self._n_columns, dtype=np.float64) for _ in range(self._depth)
        ]

    def observe(self, token_id: int) -> NDArray[np.float64]:
        """Advance temporal working memory across all D residual layers with zero parameter mutation."""
        x_arr = self._encoder.encode(token_id)
        nd = self.non_dormant_mask()
        ctx_next, _, _, route_mask = self.compute_column_routing(x_arr)
        g_eff = np.where(route_mask, self.column_gates(), _ZERO)

        self.ctx_trace = ctx_next
        self.ctx_step += 1

        h = x_arr
        in_mask_0 = np.ones(self._encoder.embed_dim, dtype=np.bool_)
        outputs: list[NDArray[np.float64]] = []
        for l_idx, layer in enumerate(self.layers):
            res_in = None if l_idx == 0 else h
            in_mask = in_mask_0 if l_idx == 0 else nd
            h, _, _, _ = layer.forward_temporal(
                h,
                non_dormant_mask=nd,
                g_eff=g_eff,
                active_input_mask=in_mask,
                residual_in=res_in,
            )
            outputs.append(h.copy())

        self._last_route_mask = route_mask.copy()
        self._last_layer_outputs = outputs
        _, probs = self.output_head.forward_logits_and_probs(h)
        return probs.copy()

    def predict_probs(self, token_id: int | None = None) -> NDArray[np.float64]:
        """Read-only next-token probabilities (zero mutation of working memory or parameters)."""
        if token_id is None:
            _, probs = self.output_head.forward_logits_and_probs(self._last_layer_outputs[-1])
            return probs.copy()

        x_arr = self._encoder.encode(token_id)
        nd = self.non_dormant_mask()
        _, _, _, route_mask = self.compute_column_routing(x_arr)
        g_eff = np.where(route_mask, self.column_gates(), _ZERO)

        h = x_arr
        for l_idx, layer in enumerate(self.layers):
            res_in = None if l_idx == 0 else h
            h, _, _, _, _ = layer.peek_step(
                h,
                non_dormant_mask=nd,
                g_eff=g_eff,
                v_prev=layer.v,
                residual_in=res_in,
            )
        _, probs = self.output_head.forward_logits_and_probs(h)
        return probs.copy()

    def relax(self, steps: int = 1) -> None:
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be an int >= 0, got {steps!r}.")
        if steps == 0:
            return
        nd = self.non_dormant_mask()
        for layer in self.layers:
            layer.relax(nd, steps=steps)
        self.output_head.relax(steps=steps)

    # -- Block-Partitioned Deep Silent Wake, Sleep, & Hot-Plug Expansion -----

    def wake_columns(self, count: int) -> list[int]:
        """Block-Partitioned Deep Silent Wake (Section 3.4): bitwise 0.0 perturbation across all D layers."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"count must be an int >= 1, got {count!r}.")

        dormant_indices = np.flatnonzero(self.dormant_mask())
        if dormant_indices.size == 0:
            return []

        existing_nd = np.flatnonzero(self.non_dormant_mask())
        batch_size = min(count, int(dormant_indices.size))

        if self._config.top_k is None:
            chosen = dormant_indices[:batch_size].astype(np.int64)
        else:
            # Balanced round-robin across cyclic alpha_init_bank slots.
            bank_len = len(self._config.alpha_init_bank)
            buckets: list[list[int]] = [[] for _ in range(bank_len)]
            for idx_raw in dormant_indices:
                idx = int(idx_raw)
                buckets[idx % bank_len].append(idx)
            chosen_list: list[int] = []
            while len(chosen_list) < batch_size and any(buckets):
                for s in range(bank_len):
                    if buckets[s] and len(chosen_list) < batch_size:
                        chosen_list.append(buckets[s].pop(0))
            chosen = np.sort(np.asarray(chosen_list, dtype=np.int64))

        # Update column-level lifecycle & reset prototypes/Welford atomically.
        self.states[chosen] = _STATE_MATURING
        self.tau[chosen] = 0
        self.prototypes[chosen, :] = _ZERO
        self.proto_steps[chosen] = 0
        self._reset_benefit_stats(chosen)

        non_dorm_after = self.non_dormant_mask()
        in_mask_0 = np.ones(self._encoder.embed_dim, dtype=np.bool_)

        for l_idx, layer in enumerate(self.layers):
            in_mask = in_mask_0 if l_idx == 0 else non_dorm_after
            layer.wake_rows(chosen, active_input_mask=in_mask, rng=self._rng)
            if l_idx >= 1:
                layer.zero_block_outgoing(existing_rows=existing_nd, woken_cols=chosen)
                layer.set_active_input_mask(non_dorm_after)

        self.output_head.zero_incoming_columns(chosen)
        self.output_head.set_active_input_mask(non_dorm_after)
        self.controller.on_wake()
        return [int(i) for i in chosen]

    def sleep_columns(self, indices: Sequence[int] | NDArray[np.integer]) -> None:
        """Atomically recycle specified columns to DORMANT across all D layers, output_head, and prototypes."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        if idx_arr.size == 0:
            return
        if idx_arr.ndim != 1 or bool(np.any(idx_arr < 0)) or bool(np.any(idx_arr >= self._n_columns)):
            raise ValueError(f"column indices out of bounds for n_columns={self._n_columns}.")

        self.states[idx_arr] = _STATE_DORMANT
        self.tau[idx_arr] = 0
        self.prototypes[idx_arr, :] = _ZERO
        self.proto_steps[idx_arr] = 0
        self._reset_benefit_stats(idx_arr)

        non_dorm_after = self.non_dormant_mask()
        for l_idx, layer in enumerate(self.layers):
            layer.sleep_rows(idx_arr)
            if l_idx >= 1:
                layer.zero_incoming_columns(idx_arr)
                layer.set_active_input_mask(non_dorm_after)

        self.output_head.zero_incoming_columns(idx_arr)
        self.output_head.set_active_input_mask(non_dorm_after)

    def expand_dormant_columns(self, num_new_columns: int) -> None:
        """Hot-Plug expand all D layers + SoftmaxVocabHead by `num_new_columns` DORMANT columns (0.0 diff)."""
        if isinstance(num_new_columns, bool) or not isinstance(num_new_columns, int) or num_new_columns <= 0:
            raise ValueError(f"num_new_columns must be an int >= 1, got {num_new_columns!r}.")

        embed_dim = self._encoder.embed_dim
        self.states = np.concatenate(
            [self.states, np.full(num_new_columns, _STATE_DORMANT, dtype=np.int8)]
        )
        self.tau = np.concatenate([self.tau, np.zeros(num_new_columns, dtype=np.int64)])
        self.prototypes = np.vstack(
            [self.prototypes, np.zeros((num_new_columns, embed_dim), dtype=np.float64)]
        )
        self.proto_steps = np.concatenate(
            [self.proto_steps, np.zeros(num_new_columns, dtype=np.int64)]
        )
        self.benefit_count = np.concatenate(
            [self.benefit_count, np.zeros(num_new_columns, dtype=np.int64)]
        )
        self.benefit_mean = np.concatenate(
            [self.benefit_mean, np.zeros(num_new_columns, dtype=np.float64)]
        )
        self.benefit_m2 = np.concatenate(
            [self.benefit_m2, np.zeros(num_new_columns, dtype=np.float64)]
        )
        self.skill_count = np.concatenate(
            [self.skill_count, np.zeros(num_new_columns, dtype=np.int64)]
        )
        self.skill_mean = np.concatenate(
            [self.skill_mean, np.zeros(num_new_columns, dtype=np.float64)]
        )
        self.skill_m2 = np.concatenate(
            [self.skill_m2, np.zeros(num_new_columns, dtype=np.float64)]
        )

        non_dorm_after = self.non_dormant_mask()
        for l_idx, layer in enumerate(self.layers):
            layer.expand_dormant(num_new_columns)
            if l_idx >= 1:
                layer.expand_inputs(num_new_columns)
                layer.set_active_input_mask(non_dorm_after)

        self.output_head.expand_inputs(num_new_columns)
        self.output_head.set_active_input_mask(non_dorm_after)

        self._n_columns += num_new_columns
        self._last_route_mask = np.concatenate(
            [self._last_route_mask, np.zeros(num_new_columns, dtype=np.bool_)]
        )
        self._last_layer_outputs = [
            np.concatenate([out, np.zeros(num_new_columns, dtype=np.float64)])
            for out in self._last_layer_outputs
        ]

    # -- Dual Welford Column Statistics --------------------------------------

    def _reset_benefit_stats(self, indices: NDArray[np.int64]) -> None:
        if indices.size == 0:
            return
        self.benefit_count[indices] = 0
        self.benefit_mean[indices] = _ZERO
        self.benefit_m2[indices] = _ZERO
        self.skill_count[indices] = 0
        self.skill_mean[indices] = _ZERO
        self.skill_m2[indices] = _ZERO

    @staticmethod
    def _welford_push(
        counts: NDArray[np.int64],
        means: NDArray[np.float64],
        m2s: NDArray[np.float64],
        idx: int,
        value: float,
    ) -> None:
        n = int(counts[idx]) + 1
        prev_mean = float(means[idx])
        delta = value - prev_mean
        new_mean = prev_mean + delta / float(n)
        delta2 = value - new_mean
        counts[idx] = n
        means[idx] = new_mean
        m2s[idx] = max(_ZERO, float(m2s[idx]) + delta * delta2)

    @staticmethod
    def _welford_t_stat(
        counts: NDArray[np.int64],
        means: NDArray[np.float64],
        m2s: NDArray[np.float64],
        idx: int,
    ) -> tuple[int, float, float, float]:
        n = int(counts[idx])
        mean = float(means[idx])
        if n < MIN_WELFORD_SAMPLES:
            return n, mean, _ZERO, _ZERO
        m2 = max(_ZERO, float(m2s[idx]))
        se = math.sqrt(m2 / float(n * (n - 1)))
        t_stat = mean / (se + WELFORD_SE_EPS)
        return n, mean, se, t_stat

    # -- Training Step, Sequence Training, & Autoregressive Generation -------

    @overload
    def step(self, token_id: int, target_id: None = None) -> NDArray[np.float64]: ...

    @overload
    def step(self, token_id: int, target_id: int) -> NetworkStepDiagnostics: ...

    def step(
        self,
        token_id: int,
        target_id: int | None = None,
    ) -> NetworkStepDiagnostics | NDArray[np.float64]:
        """Execute one step: observe-only if `target_id is None`, else Deep Selective 3-Path PC training."""
        if target_id is None:
            return self.observe(token_id)

        if isinstance(target_id, bool) or not isinstance(target_id, (int, np.integer)):
            raise TypeError(f"target_id must be an int or None, got {type(target_id).__name__}.")
        tgt_idx = int(target_id)
        if not (0 <= tgt_idx < self._vocab.size):
            raise ValueError(f"target_id {tgt_idx} out of bounds for vocab size {self._vocab.size}.")

        cfg = self._config
        x_arr = self._encoder.encode(token_id)
        nd = self.non_dormant_mask().copy()
        mat_mask = self.maturing_mask().copy()
        in_mask_0 = np.ones(self._encoder.embed_dim, dtype=np.bool_)

        # Snapshot pre-step working memory across all D layers.
        v_prev_list = [layer.v.copy() for layer in self.layers]
        psi_W_prev = [layer.psi_W.copy() for layer in self.layers]
        psi_b_prev = [layer.psi_b.copy() for layer in self.layers]
        psi_G_prev = [layer.psi_G.copy() for layer in self.layers]
        psi_c_prev = [layer.psi_c.copy() for layer in self.layers]
        x_bar_prev = [layer.x_bar.copy() for layer in self.layers]

        # Phase 1: Clean Forward Residual Pass with Shared Column Routing (Zero Target Leakage).
        ctx_next, s_hat, _, route_mask = self.compute_column_routing(x_arr)
        self.ctx_trace = ctx_next
        self.ctx_step += 1

        a_gates = self.column_gates()
        g_eff = np.where(route_mask, a_gates, _ZERO)

        mus_fwd: list[NDArray[np.float64]] = [x_arr]
        h_curr = x_arr
        for l_idx, layer in enumerate(self.layers):
            res_in = None if l_idx == 0 else h_curr
            in_mask = in_mask_0 if l_idx == 0 else nd
            h_curr, _, _, _ = layer.forward_temporal(
                h_curr,
                non_dormant_mask=nd,
                g_eff=g_eff,
                active_input_mask=in_mask,
                residual_in=res_in,
            )
            mus_fwd.append(h_curr.copy())

        self._last_route_mask = route_mask.copy()
        self._last_layer_outputs = [m.copy() for m in mus_fwd[1:]]

        logits_fwd, probs_fwd = self.output_head.forward_logits_and_probs(mus_fwd[-1])
        _, e_norm_fwd = self.output_head.cross_entropy_and_norm(logits_fwd, tgt_idx)
        y_onehot = np.zeros(self._vocab.size, dtype=np.float64)
        y_onehot[tgt_idx] = _UNIT
        e_fwd = y_onehot - probs_fwd

        # Phase 1b: Column-Level Dual Welford Causal Ablation on routed MATURING columns.
        min_causal_tau = cfg.t_grace // 2
        skill_t = _ZERO_BASELINE_E_NORM - e_norm_fwd
        eligible_mat = np.flatnonzero(
            (self.states == _STATE_MATURING) & (self.tau >= min_causal_tau) & route_mask
        )
        if eligible_mat.size > 0:
            for j_raw in eligible_mat:
                j = int(j_raw)
                g_eff_abl = g_eff.copy()
                g_eff_abl[j] = _ZERO
                h_abl = x_arr
                for l_idx, layer in enumerate(self.layers):
                    res_in = None if l_idx == 0 else h_abl
                    h_abl, _, _, _, _ = layer.peek_step(
                        h_abl,
                        non_dormant_mask=nd,
                        g_eff=g_eff_abl,
                        v_prev=v_prev_list[l_idx],
                        residual_in=res_in,
                    )
                logits_abl, _ = self.output_head.forward_logits_and_probs(h_abl)
                _, e_norm_abl = self.output_head.cross_entropy_and_norm(logits_abl, tgt_idx)
                self._welford_push(
                    self.benefit_count, self.benefit_mean, self.benefit_m2, j, e_norm_abl - e_norm_fwd
                )
                self._welford_push(self.skill_count, self.skill_mean, self.skill_m2, j, skill_t)

        # Phase 2 (Section 3.5): Exact 3-Path Deep PC Inference with Backtracking Energy Guard.
        k_col_pre = self.column_effective_stiffness()
        mobility = g_eff * np.clip(_UNIT - k_col_pre, _ZERO, _UNIT)
        clip_limits = [
            _UNIT + float(l_idx) * cfg.alpha_res + RESIDUAL_CLIP_MARGIN
            for l_idx in range(self._depth)
        ]

        mus: list[NDArray[np.float64]] = [m.copy() for m in mus_fwd]
        hid_errs, v_list, alphas_list, dgate_list, out_err, energy = (
            self._evaluate_deep_errors_and_energy(
                mus, v_prev_list, nd, route_mask, g_eff, y_onehot, tgt_idx
            )
        )
        initial_energy = energy
        energy_trace: list[float] = [energy]
        inference_steps = 0
        backtracks = 0

        for _ in range(cfg.t_infer):
            deltas = self._compute_three_path_deltas(
                hid_errs, v_list, alphas_list, dgate_list, out_err, g_eff
            )
            accepted = False
            max_delta = _ZERO
            lam = cfg.eta_mu
            for attempt in range(cfg.max_backtracks + 1):
                mus_cand: list[NDArray[np.float64]] = [x_arr]
                for l_idx in range(self._depth):
                    lim = clip_limits[l_idx]
                    moved = np.clip(mus[l_idx + 1] + lam * mobility * deltas[l_idx], -lim, lim)
                    cand = np.where(mobility == _ZERO, mus[l_idx + 1], moved)
                    mus_cand.append(cand)

                c_errs, c_v, c_alp, c_dg, c_out, c_energy = self._evaluate_deep_errors_and_energy(
                    mus_cand, v_prev_list, nd, route_mask, g_eff, y_onehot, tgt_idx
                )
                if c_energy <= energy + ENERGY_DESCENT_TOL:
                    max_delta = max(
                        float(np.max(np.abs(mus_cand[l_idx + 1] - mus[l_idx + 1])))
                        for l_idx in range(self._depth)
                    )
                    mus = mus_cand
                    hid_errs = c_errs
                    v_list = c_v
                    alphas_list = c_alp
                    dgate_list = c_dg
                    out_err = c_out
                    energy = c_energy
                    energy_trace.append(energy)
                    inference_steps += 1
                    accepted = True
                    break

                if attempt < cfg.max_backtracks:
                    backtracks += 1
                    lam *= BACKTRACK_HALVING_FACTOR

            if not accepted or max_delta < cfg.eps_mu:
                break

        final_energy = energy

        # Phase 3: Protected Local Dual-Spring & Shared Prototype Updates.
        self._output_error_ema = (
            (_UNIT - cfg.rho_e) * self._output_error_ema + cfg.rho_e * e_norm_fwd
        )
        output_error_ema = self._output_error_ema

        # 3a. SoftmaxVocabHead FIRST (Unified Output-Layer Forward Drive).
        out_diag = self.output_head.update_local(
            h_fwd=mus_fwd[-1],
            e_fwd=e_fwd,
            e_norm=e_norm_fwd,
            output_error_ema=output_error_ema,
            active_input_mask=nd,
            routed_input_mask=route_mask,
            source_maturing_mask=mat_mask,
        )

        # 3b. Hidden layers D .. 1 top-to-bottom.
        for l_idx in range(self._depth - 1, -1, -1):
            layer = self.layers[l_idx]
            if l_idx == 0:
                p_W, p_b, p_G, p_c, xb = (
                    layer.psi_W,
                    layer.psi_b,
                    layer.psi_G,
                    layer.psi_c,
                    layer.x_bar,
                )
                in_m = in_mask_0
                r_in = in_mask_0
                src_m = np.zeros(self._encoder.embed_dim, dtype=np.bool_)
            else:
                cell_in = nd[:, None] & nd[None, :]
                alp = alphas_list[l_idx]
                dec = _UNIT - alp
                dec_col = dec[:, None]
                alp_col = alp[:, None]
                mu_row = mus[l_idx][None, :]
                p_W = np.where(cell_in, dec_col * psi_W_prev[l_idx] + alp_col * mu_row, _ZERO)
                p_b = np.where(nd, dec * psi_b_prev[l_idx] + alp, _ZERO)
                if cfg.use_selective_gate:
                    dg = dgate_list[l_idx]
                    p_G = np.where(cell_in, dec_col * psi_G_prev[l_idx] + dg[:, None] * mu_row, _ZERO)
                    p_c = np.where(nd, dec * psi_c_prev[l_idx] + dg, _ZERO)
                else:
                    p_G = np.zeros_like(layer.psi_G)
                    p_c = np.zeros_like(layer.psi_c)
                xb = np.where(cell_in, dec_col * x_bar_prev[l_idx] + alp_col * np.abs(mu_row), _ZERO)
                in_m = nd
                r_in = route_mask
                src_m = mat_mask

            layer.update_local(
                error=hid_errs[l_idx],
                v_post=v_list[l_idx],
                non_dormant_mask=nd,
                maturing_mask=mat_mask,
                route_mask=route_mask,
                g_eff=g_eff,
                psi_W_eff=p_W,
                psi_b_eff=p_b,
                psi_G_eff=p_G,
                psi_c_eff=p_c,
                x_bar_eff=xb,
                global_error_ema=output_error_ema,
                active_input_mask=in_m,
                routed_input_mask=r_in,
                source_maturing_mask=src_m,
            )

        # 3c. Shared Column Prototype Update (strictly on routed non-dormant columns, frozen by 1 - k_col).
        proto_upd = nd & route_mask
        if bool(np.any(proto_upd)):
            plasticity = np.clip(_UNIT - k_col_pre[proto_upd], _ZERO, _UNIT)
            p_curr = self.prototypes[proto_upd]
            p_next = p_curr + cfg.eta_proto * plasticity[:, None] * (s_hat[None, :] - p_curr)
            if not bool(np.all(np.isfinite(p_next))):
                raise FloatingPointError("Non-finite column prototype update in DeepSelectiveNetwork.")
            self.prototypes[proto_upd] = p_next
            self.proto_steps[proto_upd] += 1

        # 3d. Shared Column Maturation Lifecycle Progression (advances tau every learning step).
        graduated_indices: list[int] = []
        graduated_by_stiffness: list[int] = []
        graduated_by_benefit: list[int] = []
        recycled_indices: list[int] = []

        mat_now = self.maturing_mask()
        if bool(np.any(mat_now)):
            k_col_post = self.column_effective_stiffness()
            self.tau[mat_now] += 1
            reached = np.flatnonzero(mat_now & (self.tau >= cfg.t_grace))
            if reached.size > 0:
                for idx_raw in reached:
                    idx = int(idx_raw)
                    by_stiff = float(k_col_post[idx]) >= cfg.k_min
                    n_b, mean_b, _, t_b = self._welford_t_stat(
                        self.benefit_count, self.benefit_mean, self.benefit_m2, idx
                    )
                    n_s, mean_s, _, t_s = self._welford_t_stat(
                        self.skill_count, self.skill_mean, self.skill_m2, idx
                    )
                    by_benefit = (
                        n_b >= MIN_WELFORD_SAMPLES
                        and mean_b >= cfg.b_min
                        and t_b >= cfg.z_benefit
                        and n_s >= MIN_WELFORD_SAMPLES
                        and mean_s >= cfg.b_min
                        and t_s >= cfg.z_benefit
                    )
                    if by_stiff or by_benefit:
                        graduated_indices.append(idx)
                        if by_stiff:
                            graduated_by_stiffness.append(idx)
                        if by_benefit:
                            graduated_by_benefit.append(idx)
                    else:
                        recycled_indices.append(idx)

                if graduated_indices:
                    grad_arr = np.asarray(graduated_indices, dtype=np.int64)
                    self.states[grad_arr] = _STATE_ACTIVE
                    self._reset_benefit_stats(grad_arr)
                if recycled_indices:
                    self.sleep_columns(recycled_indices)

        # Phase 4: Dormant Pool Controller (single vertical column pool, per-context Top-K wake cap).
        wake_event: WakeEvent | None = None
        if cfg.auto_wake:
            sat_frac = self.saturation_fraction()
            decision = self.controller.evaluate(
                output_error_ema=output_error_ema,
                dormant_counts=[self.dormant_count()],
                maturing_counts=[self.maturing_count()],
                saturation_fractions=[sat_frac],
            )
            if decision is not None:
                _, trigger = decision
                wake_count = cfg.b_wake
                if cfg.top_k is not None:
                    routed_active_count = int(np.sum(route_mask & self.active_mask()))
                    wake_count = min(cfg.b_wake, cfg.top_k - routed_active_count)
                if wake_count > 0:
                    woken = self.wake_columns(wake_count)
                    if woken:
                        wake_event = WakeEvent(
                            layer_idx=0,
                            cell_indices=tuple(woken),
                            trigger=trigger,
                            output_error_ema=output_error_ema,
                            saturation_fraction=sat_frac,
                        )

        # Diagnostics summary across columns + output head.
        nd_post = self.non_dormant_mask()
        act_post = self.active_mask()
        k_col_final = self.column_effective_stiffness()
        col_diag = LayerDiagnostics(
            mean_k_eff_active=float(np.mean(k_col_final[act_post])) if bool(np.any(act_post)) else _ZERO,
            mean_k_eff_non_dormant=float(np.mean(k_col_final[nd_post])) if bool(np.any(nd_post)) else _ZERO,
            mean_frustration=(
                float(np.mean(self.layers[0].mechanical_frustration(nd_post)[nd_post]))
                if bool(np.any(nd_post))
                else _ZERO
            ),
            mean_error_ema=(
                float(np.mean(self.layers[0].error_ema[nd_post])) if bool(np.any(nd_post)) else _ZERO
            ),
            saturation_fraction=self.saturation_fraction(),
            active_count=self.active_count(),
            maturing_count=self.maturing_count(),
            dormant_count=self.dormant_count(),
            graduated_indices=tuple(graduated_indices),
            graduated_by_stiffness=tuple(graduated_by_stiffness),
            graduated_by_benefit=tuple(graduated_by_benefit),
            recycled_indices=tuple(recycled_indices),
        )

        return NetworkStepDiagnostics(
            y_pred=probs_fwd,
            output_error=e_fwd,
            forward_mse=e_norm_fwd,
            output_error_ema=output_error_ema,
            initial_energy=initial_energy,
            final_energy=final_energy,
            energy_trace=tuple(energy_trace),
            inference_steps=inference_steps,
            backtracks=backtracks,
            layer_diagnostics=(col_diag, out_diag),
            wake_event=wake_event,
            active_counts=(self.active_count(), self._vocab.size),
            maturing_counts=(self.maturing_count(), 0),
            dormant_counts=(self.dormant_count(), 0),
        )

    def train_sequence(
        self,
        token_ids: Sequence[int],
        loss_start_idx: int,
    ) -> list[NetworkStepDiagnostics]:
        """Train on a Prompt-Completion token sequence without resetting working memory between completion steps."""
        n_tok = len(token_ids)
        if n_tok < 2:
            raise ValueError(f"token_ids must have length >= 2, got {n_tok}.")
        if isinstance(loss_start_idx, bool) or not isinstance(loss_start_idx, int):
            raise TypeError(f"loss_start_idx must be an int, got {type(loss_start_idx).__name__}.")
        if not (1 <= loss_start_idx < n_tok):
            raise ValueError(f"loss_start_idx must be in [1, {n_tok - 1}], got {loss_start_idx}.")

        self.reset_state()
        for t in range(loss_start_idx - 1):
            self.observe(int(token_ids[t]))

        diags: list[NetworkStepDiagnostics] = []
        for t in range(loss_start_idx - 1, n_tok - 1):
            diags.append(self.step(int(token_ids[t]), target_id=int(token_ids[t + 1])))
        return diags

    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_id: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        """Strictly read-only autoregressive generation returning newly generated token IDs (up to eos_id)."""
        if len(prompt_ids) < 1:
            raise ValueError("prompt_ids must contain at least one token ID.")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be an int >= 0, got {max_new_tokens!r}.")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise TypeError(f"temperature must be a real number, got {type(temperature).__name__}.")
        temp = float(temperature)
        if not math.isfinite(temp) or temp < _ZERO:
            raise ValueError(f"temperature must be finite and >= 0.0, got {temp}.")
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            raise TypeError(f"top_p must be a real number, got {type(top_p).__name__}.")
        p_nuc = float(top_p)
        if not math.isfinite(p_nuc) or not (_ZERO < p_nuc <= _UNIT):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {p_nuc}.")

        self.reset_state()
        for tok in prompt_ids:
            self.observe(int(tok))

        generated: list[int] = []
        sampler = rng if rng is not None else np.random.default_rng()
        for _ in range(max_new_tokens):
            probs = self.predict_probs()
            if temp == _ZERO:
                next_id = int(np.argmax(probs))
            else:
                scaled_logits = np.log(np.maximum(probs, _PROB_LOG_FLOOR)) / temp
                scaled_logits -= float(np.max(scaled_logits))
                p_temp = np.exp(scaled_logits)
                p_temp /= float(np.sum(p_temp))
                if p_nuc < _UNIT:
                    order = np.argsort(-p_temp, kind="stable")
                    cum_p = np.cumsum(p_temp[order])
                    keep_count = min(order.size, int(np.searchsorted(cum_p, p_nuc, side="left")) + 1)
                    kept = order[:keep_count]
                    kept_p = p_temp[kept]
                    kept_p = kept_p / float(np.sum(kept_p))
                    next_id = int(kept[int(sampler.choice(keep_count, p=kept_p))])
                else:
                    next_id = int(sampler.choice(p_temp.size, p=p_temp))

            generated.append(next_id)
            if eos_id is not None and next_id == int(eos_id):
                break
            self.observe(next_id)

        return generated

    # -- Deep Atomic Checkpointing (`allow_pickle=False`, Section 4) ---------

    def save_checkpoint(self, filepath: str | Path) -> Path:
        """Atomically persist all D layers, output head, column prototypes, and metadata (`allow_pickle=False`)."""
        target = Path(filepath)
        target.parent.mkdir(parents=True, exist_ok=True)

        metadata: dict[str, object] = {
            "schema_version": DEEP_CHECKPOINT_SCHEMA_VERSION,
            "vocab": self._vocab.to_dict(),
            "encoder_type": self._encoder.encoder_type,
            "n_columns": int(self._n_columns),
            "config": self._config.to_dict(),
            "output_error_ema": float(self._output_error_ema),
            "controller_state": {
                "cooldown_remaining": int(self.controller.cooldown_remaining),
                "high_error_streak": int(self.controller.high_error_streak),
                "stagnation_counter": int(self.controller.stagnation_counter),
                "best_error_window": (
                    None
                    if self.controller.best_error_window is None
                    else float(self.controller.best_error_window)
                ),
            },
            "rng_state": self._rng.bit_generator.state,
        }
        meta_bytes = np.frombuffer(json.dumps(metadata, sort_keys=True).encode("utf-8"), dtype=np.uint8)

        arrays: dict[str, NDArray[np.generic]] = {
            "metadata_utf8": meta_bytes,
            "col_states": self.states.astype(np.int8, copy=False),
            "col_tau": self.tau.astype(np.int64, copy=False),
            "col_prototypes": self.prototypes.astype(np.float64, copy=False),
            "col_proto_steps": self.proto_steps.astype(np.int64, copy=False),
            "col_benefit_count": self.benefit_count.astype(np.int64, copy=False),
            "col_benefit_mean": self.benefit_mean.astype(np.float64, copy=False),
            "col_benefit_m2": self.benefit_m2.astype(np.float64, copy=False),
            "col_skill_count": self.skill_count.astype(np.int64, copy=False),
            "col_skill_mean": self.skill_mean.astype(np.float64, copy=False),
            "col_skill_m2": self.skill_m2.astype(np.float64, copy=False),
        }

        for l_idx, layer in enumerate(self.layers):
            p = f"l{l_idx}_"
            arrays[p + "W"] = layer.W.astype(np.float64, copy=False)
            arrays[p + "W0"] = layer.W0.astype(np.float64, copy=False)
            arrays[p + "K_W"] = layer.K_W.astype(np.float64, copy=False)
            arrays[p + "U_W"] = layer.U_W.astype(np.float64, copy=False)
            arrays[p + "b"] = layer.b.astype(np.float64, copy=False)
            arrays[p + "b0"] = layer.b0.astype(np.float64, copy=False)
            arrays[p + "kb"] = layer.kb.astype(np.float64, copy=False)
            arrays[p + "G"] = layer.G.astype(np.float64, copy=False)
            arrays[p + "G0"] = layer.G0.astype(np.float64, copy=False)
            arrays[p + "K_G"] = layer.K_G.astype(np.float64, copy=False)
            arrays[p + "U_G"] = layer.U_G.astype(np.float64, copy=False)
            arrays[p + "c"] = layer.c.astype(np.float64, copy=False)
            arrays[p + "c0"] = layer.c0.astype(np.float64, copy=False)
            arrays[p + "kc"] = layer.kc.astype(np.float64, copy=False)
            arrays[p + "alpha_init"] = layer.alpha_init.astype(np.float64, copy=False)
            arrays[p + "error_ema"] = layer.error_ema.astype(np.float64, copy=False)
            arrays[p + "active_input_mask"] = layer.active_input_mask().astype(np.bool_, copy=False)

        arrays["out_W"] = self.output_head.W.astype(np.float64, copy=False)
        arrays["out_W0"] = self.output_head.W0.astype(np.float64, copy=False)
        arrays["out_K"] = self.output_head.K.astype(np.float64, copy=False)
        arrays["out_U"] = self.output_head.U.astype(np.float64, copy=False)
        arrays["out_b"] = self.output_head.b.astype(np.float64, copy=False)
        arrays["out_b0"] = self.output_head.b0.astype(np.float64, copy=False)
        arrays["out_kb"] = self.output_head.kb.astype(np.float64, copy=False)
        arrays["out_error_ema"] = self.output_head.error_ema.astype(np.float64, copy=False)
        arrays["out_active_input_mask"] = self.output_head.active_input_mask().astype(np.bool_, copy=False)

        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            with open(tmp_path, "wb") as handle:
                np.savez(handle, **arrays)
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        return target

    @classmethod
    def load_checkpoint(cls, filepath: str | Path) -> DeepSelectiveNetwork:
        """Load a `DeepSelectiveNetwork` from an `.npz` checkpoint (`allow_pickle=False`) with zeroed working memory."""
        source = Path(filepath)
        with np.load(source, allow_pickle=False) as data:
            if "metadata_utf8" not in data:
                raise ValueError("Deep checkpoint archive is missing 'metadata_utf8'.")
            metadata = json.loads(data["metadata_utf8"].tobytes().decode("utf-8"))

            version = metadata.get("schema_version")
            if version != DEEP_CHECKPOINT_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported deep checkpoint schema_version {version!r}; "
                    f"expected {DEEP_CHECKPOINT_SCHEMA_VERSION!r}."
                )

            vocab = LanguageVocab.from_dict(metadata["vocab"])
            config = DeepSelectiveConfig.from_dict(metadata["config"])
            n_columns = int(metadata["n_columns"])
            if metadata.get("encoder_type") != OneHotTokenEncoder.ENCODER_TAG:
                raise ValueError(f"Unsupported encoder_type {metadata.get('encoder_type')!r}.")
            encoder = OneHotTokenEncoder(vocab.size)

            net = cls(
                vocab=vocab,
                n_columns=n_columns,
                init_active_columns=1,
                config=config,
                encoder=encoder,
                seed=0,
            )

            net.states = np.array(data["col_states"], dtype=np.int8, copy=True)
            net.tau = np.array(data["col_tau"], dtype=np.int64, copy=True)
            net.prototypes = np.array(data["col_prototypes"], dtype=np.float64, copy=True)
            net.proto_steps = np.array(data["col_proto_steps"], dtype=np.int64, copy=True)
            net.benefit_count = np.array(data["col_benefit_count"], dtype=np.int64, copy=True)
            net.benefit_mean = np.array(data["col_benefit_mean"], dtype=np.float64, copy=True)
            net.benefit_m2 = np.array(data["col_benefit_m2"], dtype=np.float64, copy=True)
            net.skill_count = np.array(data["col_skill_count"], dtype=np.int64, copy=True)
            net.skill_mean = np.array(data["col_skill_mean"], dtype=np.float64, copy=True)
            net.skill_m2 = np.array(data["col_skill_m2"], dtype=np.float64, copy=True)

            for l_idx, layer in enumerate(net.layers):
                p = f"l{l_idx}_"
                layer.W = np.array(data[p + "W"], dtype=np.float64, copy=True)
                layer.W0 = np.array(data[p + "W0"], dtype=np.float64, copy=True)
                layer.K_W = np.array(data[p + "K_W"], dtype=np.float64, copy=True)
                layer.U_W = np.array(data[p + "U_W"], dtype=np.float64, copy=True)
                layer.b = np.array(data[p + "b"], dtype=np.float64, copy=True)
                layer.b0 = np.array(data[p + "b0"], dtype=np.float64, copy=True)
                layer.kb = np.array(data[p + "kb"], dtype=np.float64, copy=True)
                layer.G = np.array(data[p + "G"], dtype=np.float64, copy=True)
                layer.G0 = np.array(data[p + "G0"], dtype=np.float64, copy=True)
                layer.K_G = np.array(data[p + "K_G"], dtype=np.float64, copy=True)
                layer.U_G = np.array(data[p + "U_G"], dtype=np.float64, copy=True)
                layer.c = np.array(data[p + "c"], dtype=np.float64, copy=True)
                layer.c0 = np.array(data[p + "c0"], dtype=np.float64, copy=True)
                layer.kc = np.array(data[p + "kc"], dtype=np.float64, copy=True)
                layer.set_alpha_init(np.array(data[p + "alpha_init"], dtype=np.float64, copy=True))
                layer.error_ema = np.array(data[p + "error_ema"], dtype=np.float64, copy=True)
                layer.set_active_input_mask(
                    np.array(data[p + "active_input_mask"], dtype=np.bool_, copy=True)
                )

            net.output_head.W = np.array(data["out_W"], dtype=np.float64, copy=True)
            net.output_head.W0 = np.array(data["out_W0"], dtype=np.float64, copy=True)
            net.output_head.K = np.array(data["out_K"], dtype=np.float64, copy=True)
            net.output_head.U = np.array(data["out_U"], dtype=np.float64, copy=True)
            net.output_head.b = np.array(data["out_b"], dtype=np.float64, copy=True)
            net.output_head.b0 = np.array(data["out_b0"], dtype=np.float64, copy=True)
            net.output_head.kb = np.array(data["out_kb"], dtype=np.float64, copy=True)
            net.output_head.error_ema = np.array(data["out_error_ema"], dtype=np.float64, copy=True)
            net.output_head.set_active_input_mask(
                np.array(data["out_active_input_mask"], dtype=np.bool_, copy=True)
            )

            net.output_error_ema = float(metadata["output_error_ema"])
            ctrl = metadata["controller_state"]
            net.controller.cooldown_remaining = int(ctrl["cooldown_remaining"])
            net.controller.high_error_streak = int(ctrl["high_error_streak"])
            net.controller.stagnation_counter = int(ctrl["stagnation_counter"])
            net.controller.best_error_window = (
                None if ctrl["best_error_window"] is None else float(ctrl["best_error_window"])
            )
            if "rng_state" in metadata:
                net._rng.bit_generator.state = metadata["rng_state"]

        net.reset_state()
        return net

    # -- Internal 3-Path Deep PC Energy & Gradient Helpers (Section 3.5) -----

    def _evaluate_deep_errors_and_energy(
        self,
        mus: list[NDArray[np.float64]],
        v_prev_list: list[NDArray[np.float64]],
        non_dormant_mask: NDArray[np.bool_],
        route_mask: NDArray[np.bool_],
        g_eff: NDArray[np.float64],
        y_onehot: NDArray[np.float64],
        target_id: int,
    ) -> tuple[
        list[NDArray[np.float64]],
        list[NDArray[np.float64]],
        list[NDArray[np.float64]],
        list[NDArray[np.float64]],
        NDArray[np.float64],
        float,
    ]:
        hid_errs: list[NDArray[np.float64]] = []
        v_list: list[NDArray[np.float64]] = []
        alphas_list: list[NDArray[np.float64]] = []
        dgate_list: list[NDArray[np.float64]] = []
        hid_sq = _ZERO

        for l_idx, layer in enumerate(self.layers):
            res_in = None if l_idx == 0 else mus[l_idx]
            mu_hat_l, v_l, _, alp_l, dg_l = layer.peek_step(
                mus[l_idx],
                non_dormant_mask=non_dormant_mask,
                g_eff=g_eff,
                v_prev=v_prev_list[l_idx],
                residual_in=res_in,
            )
            e_l = np.where(route_mask, mus[l_idx + 1] - mu_hat_l, _ZERO)
            hid_errs.append(e_l)
            v_list.append(v_l)
            alphas_list.append(alp_l)
            dgate_list.append(dg_l)
            hid_sq += float(np.dot(e_l, e_l))

        logits, probs = self.output_head.forward_logits_and_probs(mus[-1])
        ce_loss, _ = self.output_head.cross_entropy_and_norm(logits, target_id)
        out_err = y_onehot - probs
        total_energy = ce_loss + HALF_FACTOR * hid_sq
        return hid_errs, v_list, alphas_list, dgate_list, out_err, total_energy

    def _compute_three_path_deltas(
        self,
        hid_errs: list[NDArray[np.float64]],
        v_list: list[NDArray[np.float64]],
        alphas_list: list[NDArray[np.float64]],
        dgate_list: list[NDArray[np.float64]],
        out_err: NDArray[np.float64],
        g_eff: NDArray[np.float64],
    ) -> list[NDArray[np.float64]]:
        """Compute exact -dF/dmu^(l) across all D layers (direct residual + content W^T + gate G^T)."""
        cfg = self._config
        deltas: list[NDArray[np.float64]] = []
        for l_idx in range(self._depth):
            if l_idx == self._depth - 1:
                delta_mu = -hid_errs[l_idx] + self.output_head.W.T @ out_err
            else:
                next_layer = self.layers[l_idx + 1]
                sech2_next = _tanh_exact_deriv(v_list[l_idx + 1])
                delta_v = cfg.alpha_res * g_eff * sech2_next * hid_errs[l_idx + 1]
                content_path = next_layer.W.T @ (alphas_list[l_idx + 1] * delta_v)
                gate_path = (
                    next_layer.G.T @ (dgate_list[l_idx + 1] * delta_v)
                    if cfg.use_selective_gate
                    else _ZERO
                )
                delta_mu = -hid_errs[l_idx] + hid_errs[l_idx + 1] + content_path + gate_path
            deltas.append(delta_mu)
        return deltas

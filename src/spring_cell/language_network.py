"""Level 5A LanguageSpringNetwork: Symbolic Language Core, Softmax-CE Local PC, Autoregressive Generation,
Atomic Checkpointing (`allow_pickle=False`), Hot-Plug Expansion, and Capacity Monitor (`v5.0.0-locked`).

Strictly isolated from Levels 1, 2, 4A, and 4B. Reuses `DormantPoolController` and diagnostics dataclasses
without modifying any existing file.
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
from .language_config import LanguageSpringConfig
from .language_layer import _STATE_MATURING, LanguageTopKSpringLayer, SoftmaxVocabHead
from .language_vocab import LanguageVocab, OneHotTokenEncoder, TokenEncoder
from .layer import activation_exact_deriv_vec
from .network_config import (
    BACKTRACK_HALVING_FACTOR,
    ENERGY_DESCENT_TOL,
    HALF_FACTOR,
    STATE_CLIP_MAX,
    STATE_CLIP_MIN,
)
from .network_types import LayerDiagnostics, NetworkStepDiagnostics, WakeEvent

CHECKPOINT_SCHEMA_VERSION: str = "5.0.0-locked"
_PROB_LOG_FLOOR: float = 1e-300
_UNIT: float = 1.0
_ZERO: float = 0.0
_ZERO_BASELINE_E_NORM: float = 1.0


class LanguageSpringNetwork:
    """Micro-Language Predictive Spring Network with Thresholded Top-K, Softmax-CE, Checkpointing & Hot-Plug."""

    def __init__(
        self,
        vocab: LanguageVocab,
        hidden_sizes: Sequence[int],
        init_active_counts: Sequence[int],
        config: LanguageSpringConfig | None = None,
        encoder: TokenEncoder | None = None,
        seed: int = 0,
    ) -> None:
        if not isinstance(vocab, LanguageVocab):
            raise TypeError(f"vocab must be a LanguageVocab, got {type(vocab).__name__}.")
        if len(hidden_sizes) < 1:
            raise ValueError("hidden_sizes must specify at least one hidden layer.")

        h_sizes: list[int] = []
        for idx, dim in enumerate(hidden_sizes):
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
                raise ValueError(f"hidden_sizes[{idx}] must be an int >= 1, got {dim!r}.")
            h_sizes.append(dim)

        if len(init_active_counts) != len(h_sizes):
            raise ValueError(
                f"init_active_counts must have length {len(h_sizes)}, got {len(init_active_counts)}."
            )
        init_acts: list[int] = []
        for idx, cnt in enumerate(init_active_counts):
            if isinstance(cnt, bool) or not isinstance(cnt, int):
                raise TypeError(
                    f"init_active_counts[{idx}] must be an int, got {type(cnt).__name__}."
                )
            if not (1 <= cnt <= h_sizes[idx]):
                raise ValueError(
                    f"init_active_counts[{idx}] must be in [1, {h_sizes[idx]}], got {cnt}."
                )
            init_acts.append(cnt)

        if config is None:
            config = LanguageSpringConfig()
        if not isinstance(config, LanguageSpringConfig):
            raise TypeError(f"config must be a LanguageSpringConfig, got {type(config).__name__}.")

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
        self._config: LanguageSpringConfig = config
        self._hidden_sizes: list[int] = h_sizes
        self._rng: np.random.Generator = np.random.default_rng(seed)

        self.hidden_layers: list[LanguageTopKSpringLayer] = []
        prev_dim = encoder.embed_dim
        prev_active_mask = np.ones(prev_dim, dtype=np.bool_)
        for l_idx, (h_dim, init_act) in enumerate(zip(h_sizes, init_acts, strict=True)):
            layer = LanguageTopKSpringLayer(
                n_inputs=prev_dim,
                n_cells=h_dim,
                config=config,
                init_active=init_act,
                rng=self._rng,
                is_token_input=(l_idx == 0),
                active_input_mask=prev_active_mask,
            )
            self.hidden_layers.append(layer)
            prev_dim = h_dim
            prev_active_mask = layer.non_dormant_mask().copy()

        self.output_head: SoftmaxVocabHead = SoftmaxVocabHead(
            n_inputs=prev_dim,
            vocab_size=vocab.size,
            config=config,
            rng=self._rng,
            active_input_mask=prev_active_mask,
        )

        self.controller: DormantPoolController = DormantPoolController(config)
        self._output_error_ema: float = float(config.error_ema_init)
        self._last_route_masks: list[NDArray[np.bool_]] = [
            layer.non_dormant_mask().copy() for layer in self.hidden_layers
        ]
        self._last_hidden_out: NDArray[np.float64] = np.zeros(h_sizes[-1], dtype=np.float64)

    # -- Metadata & capacity queries -----------------------------------------

    @property
    def vocab(self) -> LanguageVocab:
        return self._vocab

    @property
    def encoder(self) -> TokenEncoder:
        return self._encoder

    @property
    def config(self) -> LanguageSpringConfig:
        return self._config

    @property
    def hidden_sizes(self) -> tuple[int, ...]:
        return tuple(self._hidden_sizes)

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
    def last_route_masks(self) -> tuple[NDArray[np.bool_], ...]:
        return tuple(m.copy() for m in self._last_route_masks)

    def active_counts(self) -> list[int]:
        return [int(np.sum(layer.active_mask())) for layer in self.hidden_layers]

    def maturing_counts(self) -> list[int]:
        return [int(np.sum(layer.maturing_mask())) for layer in self.hidden_layers]

    def dormant_counts(self) -> list[int]:
        return [int(np.sum(layer.dormant_mask())) for layer in self.hidden_layers]

    def capacity_report(self) -> list[dict[str, int]]:
        """Return per-hidden-layer capacity dictionary (total, active_locked, active_plastic, maturing, dormant)."""
        return [
            layer.capacity_summary(self._config.k_locked_threshold)
            for layer in self.hidden_layers
        ]

    # -- Working Memory, Observation, Read-Only Prediction, Relaxation -------

    def reset_state(self) -> None:
        """Clear all temporary working memory (v, psi, x_bar, ctx_trace, ctx_step) without touching persistent state."""
        for layer in self.hidden_layers:
            layer.reset_state()
        self._last_route_masks = [layer.non_dormant_mask().copy() for layer in self.hidden_layers]
        self._last_hidden_out = np.zeros(self._hidden_sizes[-1], dtype=np.float64)

    def observe(self, token_id: int) -> NDArray[np.float64]:
        """Advance temporal working memory with `token_id` and return next-token probabilities (zero learning)."""
        x_arr = self._encoder.encode(token_id)
        h = x_arr
        prev_mask = np.ones(self._encoder.embed_dim, dtype=np.bool_)
        routes: list[NDArray[np.bool_]] = []
        for layer in self.hidden_layers:
            h, _, route_l, _ = layer.forward_temporal(h, active_input_mask=prev_mask)
            routes.append(route_l.copy())
            prev_mask = layer.non_dormant_mask()
        self._last_route_masks = routes
        self._last_hidden_out = h.copy()
        _, probs = self.output_head.forward_logits_and_probs(h)
        return probs.copy()

    def predict_probs(self, token_id: int | None = None) -> NDArray[np.float64]:
        """Read-only next-token probability distribution (strictly zero mutation of memory or parameters).

        - If `token_id is None`: computes probabilities from the current observed hidden output.
        - If `token_id` is provided: peeks one step forward from current `(v, ctx_trace, ctx_step)`
          without advancing working memory.
        """
        if token_id is None:
            _, probs = self.output_head.forward_logits_and_probs(self._last_hidden_out)
            return probs.copy()

        h = self._encoder.encode(token_id)
        for layer in self.hidden_layers:
            h, _, _, _, _, _ = layer.peek_forward(
                h,
                v_prev=layer.v,
                ctx_prev=layer.ctx_trace,
                ctx_step=layer.ctx_step,
            )
        _, probs = self.output_head.forward_logits_and_probs(h)
        return probs.copy()

    def relax(self, steps: int = 1) -> None:
        """Apply elastic relaxation to springs without mutating working memory, prototypes, EMA, or timers."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be an int >= 0, got {steps!r}.")
        if steps == 0:
            return
        for layer in self.hidden_layers:
            layer.relax(steps=steps)
        self.output_head.relax(steps=steps)

    # -- Atomic Silent Wake & Hot-Plug Dormant Pool Expansion ----------------

    def wake_layer_batch(self, layer_idx: int, count: int) -> list[int]:
        """Atomically wake up to `count` DORMANT cells in hidden layer `layer_idx` (Silent Wake)."""
        num_hidden = len(self.hidden_layers)
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
            raise TypeError(f"layer_idx must be an int, got {type(layer_idx).__name__}.")
        if not (0 <= layer_idx < num_hidden):
            raise ValueError(
                f"layer_idx must refer to a hidden layer in [0, {num_hidden - 1}], got {layer_idx}."
            )
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"count must be an int >= 1, got {count!r}.")

        layer = self.hidden_layers[layer_idx]
        dormant_indices = np.flatnonzero(layer.dormant_mask())
        if dormant_indices.size == 0:
            return []

        batch_size = min(count, int(dormant_indices.size))
        if self._config.top_k is None:
            chosen = dormant_indices[:batch_size].astype(np.int64)
        else:
            # Balanced non-zero-first round-robin selection across lambda_bank slots (v4.3.1-locked).
            bank = self._config.lambda_bank
            bank_len = len(bank)
            buckets: list[list[int]] = [[] for _ in range(bank_len)]
            for idx_raw in dormant_indices:
                idx = int(idx_raw)
                buckets[idx % bank_len].append(idx)
            nz_slots = [s for s in range(bank_len) if float(bank[s]) != _ZERO]
            z_slots = [s for s in range(bank_len) if float(bank[s]) == _ZERO]
            chosen_list: list[int] = []
            for slot_group in (nz_slots, z_slots):
                while len(chosen_list) < batch_size and any(buckets[s] for s in slot_group):
                    for s in slot_group:
                        if buckets[s] and len(chosen_list) < batch_size:
                            chosen_list.append(buckets[s].pop(0))
            chosen = np.sort(np.asarray(chosen_list, dtype=np.int64))

        in_mask = (
            np.ones(self._encoder.embed_dim, dtype=np.bool_)
            if layer_idx == 0
            else self.hidden_layers[layer_idx - 1].non_dormant_mask()
        )
        layer.wake_cells(chosen, active_input_mask=in_mask, rng=self._rng)

        # Atomic Silent Wake sync: zero outgoing columns in next layer (hidden or output_head).
        next_target: LanguageTopKSpringLayer | SoftmaxVocabHead = (
            self.hidden_layers[layer_idx + 1]
            if layer_idx + 1 < num_hidden
            else self.output_head
        )
        next_target.zero_incoming_columns(chosen)
        next_target.set_active_input_mask(layer.non_dormant_mask())

        self.controller.on_wake()
        return [int(i) for i in chosen]

    def expand_dormant_pool(self, layer_idx: int, num_new_cells: int) -> None:
        """Hot-Plug surgical expansion: append `num_new_cells` bitwise-zero DORMANT cells with 0.0 perturbation."""
        num_hidden = len(self.hidden_layers)
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
            raise TypeError(f"layer_idx must be an int, got {type(layer_idx).__name__}.")
        if not (0 <= layer_idx < num_hidden):
            raise ValueError(
                f"layer_idx must refer to a hidden layer in [0, {num_hidden - 1}], got {layer_idx}."
            )
        if isinstance(num_new_cells, bool) or not isinstance(num_new_cells, int) or num_new_cells <= 0:
            raise ValueError(f"num_new_cells must be an int >= 1, got {num_new_cells!r}.")

        self.hidden_layers[layer_idx].expand_dormant(num_new_cells)
        next_target: LanguageTopKSpringLayer | SoftmaxVocabHead = (
            self.hidden_layers[layer_idx + 1]
            if layer_idx + 1 < num_hidden
            else self.output_head
        )
        next_target.expand_inputs(num_new_cells)
        next_target.set_active_input_mask(self.hidden_layers[layer_idx].non_dormant_mask())

        self._hidden_sizes[layer_idx] += num_new_cells
        self._last_route_masks[layer_idx] = np.concatenate(
            [self._last_route_masks[layer_idx], np.zeros(num_new_cells, dtype=np.bool_)]
        )
        if layer_idx == num_hidden - 1:
            self._last_hidden_out = np.concatenate(
                [self._last_hidden_out, np.zeros(num_new_cells, dtype=np.float64)]
            )

    # -- Single-Step & Sequence Training (Sections 3.3 - 3.4) ----------------

    @overload
    def step(self, token_id: int, target_id: None = None) -> NDArray[np.float64]: ...

    @overload
    def step(self, token_id: int, target_id: int) -> NetworkStepDiagnostics: ...

    def step(
        self,
        token_id: int,
        target_id: int | None = None,
    ) -> NetworkStepDiagnostics | NDArray[np.float64]:
        """Execute one temporal language step: observe-only if `target_id is None`, else Softmax-CE PC training."""
        if target_id is None:
            return self.observe(token_id)

        if isinstance(target_id, bool) or not isinstance(target_id, (int, np.integer)):
            raise TypeError(f"target_id must be an int or None, got {type(target_id).__name__}.")
        tgt_idx = int(target_id)
        if not (0 <= tgt_idx < self._vocab.size):
            raise ValueError(f"target_id {tgt_idx} out of bounds for vocab size {self._vocab.size}.")

        cfg = self._config
        x_arr = self._encoder.encode(token_id)
        num_hidden = len(self.hidden_layers)

        # Snapshot pre-step working memory and active/maturing input masks.
        v_prev_list = [layer.v.copy() for layer in self.hidden_layers]
        psi_prev_list = [layer.psi.copy() for layer in self.hidden_layers]
        x_bar_prev_list = [layer.x_bar.copy() for layer in self.hidden_layers]

        input_active_masks: list[NDArray[np.bool_]] = [
            np.ones(self._encoder.embed_dim, dtype=np.bool_)
        ]
        source_maturing_masks: list[NDArray[np.bool_]] = [
            np.zeros(self._encoder.embed_dim, dtype=np.bool_)
        ]
        for l_idx in range(1, num_hidden + 1):
            prev_layer = self.hidden_layers[l_idx - 1]
            input_active_masks.append(prev_layer.non_dormant_mask().copy())
            source_maturing_masks.append(prev_layer.maturing_mask().copy())

        # Phase 1: Clean Forward Temporal Pass with Onset Trace & Thresholded Top-K (Zero Target Leakage).
        mus_fwd: list[NDArray[np.float64]] = [x_arr]
        route_masks: list[NDArray[np.bool_]] = []
        s_hats: list[NDArray[np.float64]] = []
        for l_idx, layer in enumerate(self.hidden_layers):
            y_hat_l, _, route_l, s_hat_l = layer.forward_temporal(
                mus_fwd[-1],
                active_input_mask=input_active_masks[l_idx],
            )
            mus_fwd.append(y_hat_l.copy())
            route_masks.append(route_l.copy())
            s_hats.append(s_hat_l.copy())

        self._last_route_masks = [m.copy() for m in route_masks]
        self._last_hidden_out = mus_fwd[-1].copy()

        logits_fwd, probs_fwd = self.output_head.forward_logits_and_probs(mus_fwd[-1])
        _, e_norm_fwd = self.output_head.cross_entropy_and_norm(logits_fwd, tgt_idx)
        y_onehot = np.zeros(self._vocab.size, dtype=np.float64)
        y_onehot[tgt_idx] = _UNIT
        e_fwd = y_onehot - probs_fwd

        # Phase 1b: Dual Welford Causal Ablation on routed MATURING hidden cells using E_norm & E_zero = 1.0.
        min_causal_tau = cfg.t_grace // 2
        skill_t = _ZERO_BASELINE_E_NORM - e_norm_fwd
        for l_idx, hid_layer in enumerate(self.hidden_layers):
            eligible_mat = np.flatnonzero(
                (hid_layer.states == _STATE_MATURING)
                & (hid_layer.tau >= min_causal_tau)
                & route_masks[l_idx]
            )
            if eligible_mat.size == 0:
                continue
            base_act = mus_fwd[l_idx + 1]
            for j_raw in eligible_mat:
                j = int(j_raw)
                h_abl = base_act.copy()
                h_abl[j] = _ZERO
                for next_l in range(l_idx + 1, num_hidden):
                    h_abl, _, _, _, _, _ = self.hidden_layers[next_l].peek_forward(
                        h_abl,
                        v_prev=v_prev_list[next_l],
                        fixed_route_mask=route_masks[next_l],
                    )
                logits_abl, _ = self.output_head.forward_logits_and_probs(h_abl)
                _, e_norm_abl = self.output_head.cross_entropy_and_norm(logits_abl, tgt_idx)
                hid_layer.record_causal_benefit(j, e_norm_abl - e_norm_fwd)
                hid_layer.record_zero_skill(j, skill_t)

        # Phase 2 (Section 3.3): Local PC Inference minimizing Softmax-CE + 0.5 * sum ||e^(l)||^2.
        mus: list[NDArray[np.float64]] = [m.copy() for m in mus_fwd]
        hid_errors, hid_thetas, out_error, energy = self._evaluate_errors_and_energy(
            mus,
            v_prev_list,
            route_masks,
            y_onehot,
            tgt_idx,
        )
        initial_energy = energy
        energy_trace: list[float] = [energy]
        inference_steps = 0
        backtracks = 0

        g_eff_list = [
            np.where(route_masks[l_idx], self.hidden_layers[l_idx].gates(), _ZERO)
            for l_idx in range(num_hidden)
        ]
        betas_list = [layer.betas for layer in self.hidden_layers]
        mobilities = [
            g_eff_list[l_idx]
            * np.clip(
                _UNIT
                - self.hidden_layers[l_idx].effective_stiffness(
                    active_input_mask=input_active_masks[l_idx]
                ),
                _ZERO,
                _UNIT,
            )
            for l_idx in range(num_hidden)
        ]

        for _ in range(cfg.t_infer):
            deltas: list[NDArray[np.float64]] = []
            for l_idx in range(num_hidden):
                if l_idx == num_hidden - 1:
                    # Top hidden layer exact Softmax-CE gradient: -e^(L-1) + (W^(L))^T (y - p).
                    delta_mu = -hid_errors[l_idx] + self.output_head.W.T @ out_error
                else:
                    next_layer = self.hidden_layers[l_idx + 1]
                    f_prime_next = activation_exact_deriv_vec(
                        hid_thetas[l_idx + 1], cfg.activation
                    )
                    weighted_err = (
                        hid_errors[l_idx + 1]
                        * g_eff_list[l_idx + 1]
                        * betas_list[l_idx + 1]
                        * f_prime_next
                    )
                    delta_mu = -hid_errors[l_idx] + next_layer.W.T @ weighted_err
                deltas.append(delta_mu)

            accepted = False
            max_delta = _ZERO
            lam = cfg.eta_mu
            for attempt in range(cfg.max_backtracks + 1):
                mus_cand: list[NDArray[np.float64]] = [x_arr]
                for l_idx in range(num_hidden):
                    mob_l = mobilities[l_idx]
                    moved_l = np.clip(
                        mus[l_idx + 1] + lam * mob_l * deltas[l_idx],
                        STATE_CLIP_MIN,
                        STATE_CLIP_MAX,
                    )
                    cand_l = np.where(mob_l == _ZERO, mus[l_idx + 1], moved_l)
                    mus_cand.append(cand_l)

                cand_h_errs, cand_thetas, cand_out_err, cand_energy = (
                    self._evaluate_errors_and_energy(
                        mus_cand,
                        v_prev_list,
                        route_masks,
                        y_onehot,
                        tgt_idx,
                    )
                )
                if cand_energy <= energy + ENERGY_DESCENT_TOL:
                    max_delta = max(
                        float(np.max(np.abs(mus_cand[l_idx + 1] - mus[l_idx + 1])))
                        for l_idx in range(num_hidden)
                    )
                    mus = mus_cand
                    hid_errors = cand_h_errs
                    hid_thetas = cand_thetas
                    out_error = cand_out_err
                    energy = cand_energy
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

        # Phase 3: Protected Local Spring & Prototype Updates (E_norm drives global EMA & stiffness gate).
        self._output_error_ema = (
            (_UNIT - cfg.rho_e) * self._output_error_ema + cfg.rho_e * e_norm_fwd
        )
        output_error_ema = self._output_error_ema

        routed_input_masks: list[NDArray[np.bool_]] = [
            np.ones(self._encoder.embed_dim, dtype=np.bool_)
        ]
        for l_idx in range(num_hidden):
            routed_input_masks.append(route_masks[l_idx].copy())

        layer_diags: list[LayerDiagnostics | None] = [None] * (num_hidden + 1)

        # Output SoftmaxVocabHead FIRST (Unified Output-Layer Forward Drive).
        layer_diags[num_hidden] = self.output_head.update_local(
            h_fwd=mus_fwd[-1],
            e_fwd=e_fwd,
            e_norm=e_norm_fwd,
            output_error_ema=output_error_ema,
            active_input_mask=input_active_masks[num_hidden],
            routed_input_mask=routed_input_masks[num_hidden],
            source_maturing_mask=source_maturing_masks[num_hidden],
        )

        # Hidden layers top-to-bottom.
        for l_idx in range(num_hidden - 1, -1, -1):
            hid_layer = self.hidden_layers[l_idx]
            if l_idx == 0:
                psi_eff = hid_layer.psi
                x_bar_eff = hid_layer.x_bar
            else:
                non_dorm = hid_layer.non_dormant_mask()
                cell_in_mask = non_dorm[:, None] & input_active_masks[l_idx][None, :]
                lams = hid_layer.lambdas[:, None]
                betas = hid_layer.betas[:, None]
                mu_in = mus[l_idx][None, :]
                psi_eff = np.where(cell_in_mask, lams * psi_prev_list[l_idx] + betas * mu_in, _ZERO)
                x_bar_eff = np.where(
                    cell_in_mask,
                    np.abs(lams) * x_bar_prev_list[l_idx] + betas * np.abs(mu_in),
                    _ZERO,
                )

            hid_diag, recycled = hid_layer.update_local(
                error=hid_errors[l_idx],
                theta=hid_thetas[l_idx],
                route_mask=route_masks[l_idx],
                s_hat=s_hats[l_idx],
                psi_eff=psi_eff,
                x_bar_eff=x_bar_eff,
                global_error_ema=output_error_ema,
                active_input_mask=input_active_masks[l_idx],
                routed_input_mask=routed_input_masks[l_idx],
                source_maturing_mask=source_maturing_masks[l_idx],
            )
            layer_diags[l_idx] = hid_diag
            if recycled.size > 0:
                next_target: LanguageTopKSpringLayer | SoftmaxVocabHead = (
                    self.hidden_layers[l_idx + 1]
                    if l_idx + 1 < num_hidden
                    else self.output_head
                )
                next_target.zero_incoming_columns(recycled)
                next_target.set_active_input_mask(hid_layer.non_dormant_mask())

        # Phase 4: Dormant Pool Controller with Per-Context Top-K Wake Budget Cap.
        wake_event: WakeEvent | None = None
        if cfg.auto_wake:
            hidden_dormant = [int(np.sum(layer.dormant_mask())) for layer in self.hidden_layers]
            hidden_maturing = [int(np.sum(layer.maturing_mask())) for layer in self.hidden_layers]
            hidden_sat_fracs = [layer.saturation_fraction() for layer in self.hidden_layers]

            decision = self.controller.evaluate(
                output_error_ema=output_error_ema,
                dormant_counts=hidden_dormant,
                maturing_counts=hidden_maturing,
                saturation_fractions=hidden_sat_fracs,
            )
            if decision is not None:
                target_layer_idx, trigger = decision
                wake_count = cfg.b_wake
                if cfg.top_k is not None:
                    target_layer = self.hidden_layers[target_layer_idx]
                    routed_active_count = int(
                        np.sum(route_masks[target_layer_idx] & target_layer.active_mask())
                    )
                    wake_count = min(cfg.b_wake, cfg.top_k - routed_active_count)
                if wake_count > 0:
                    sat_at_wake = hidden_sat_fracs[target_layer_idx]
                    woken = self.wake_layer_batch(target_layer_idx, wake_count)
                    if woken:
                        wake_event = WakeEvent(
                            layer_idx=target_layer_idx,
                            cell_indices=tuple(woken),
                            trigger=trigger,
                            output_error_ema=output_error_ema,
                            saturation_fraction=sat_at_wake,
                        )

        final_diags = tuple(d for d in layer_diags if d is not None)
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
            layer_diagnostics=final_diags,
            wake_event=wake_event,
            active_counts=tuple(self.active_counts() + [self._vocab.size]),
            maturing_counts=tuple(self.maturing_counts() + [0]),
            dormant_counts=tuple(self.dormant_counts() + [0]),
        )

    def train_sequence(
        self,
        token_ids: Sequence[int],
        loss_start_idx: int,
    ) -> list[NetworkStepDiagnostics]:
        """Train on a Prompt-Completion token sequence without resetting working memory across completion steps.

        - Resets working memory once at sequence start.
        - Calls `observe(token_ids[t])` for prompt prefix tokens `0 .. loss_start_idx - 2`.
        - Calls `step(token_ids[t], target_id=token_ids[t + 1])` for `t >= loss_start_idx - 1`.
        """
        n_tok = len(token_ids)
        if n_tok < 2:
            raise ValueError(f"token_ids must have length >= 2, got {n_tok}.")
        if isinstance(loss_start_idx, bool) or not isinstance(loss_start_idx, int):
            raise TypeError(f"loss_start_idx must be an int, got {type(loss_start_idx).__name__}.")
        if not (1 <= loss_start_idx < n_tok):
            raise ValueError(
                f"loss_start_idx must be in [1, {n_tok - 1}], got {loss_start_idx}."
            )

        self.reset_state()
        for t in range(loss_start_idx - 1):
            self.observe(int(token_ids[t]))

        diags: list[NetworkStepDiagnostics] = []
        for t in range(loss_start_idx - 1, n_tok - 1):
            diag = self.step(int(token_ids[t]), target_id=int(token_ids[t + 1]))
            diags.append(diag)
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
        if eos_id is not None and (isinstance(eos_id, bool) or not isinstance(eos_id, (int, np.integer))):
            raise TypeError(f"eos_id must be an int or None, got {type(eos_id).__name__}.")
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError(f"rng must be a numpy.random.Generator or None, got {type(rng).__name__}.")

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
                    sorted_p = p_temp[order]
                    cum_p = np.cumsum(sorted_p)
                    # Keep smallest prefix with cumulative probability >= top_p (always at least top-1).
                    cutoff_idx = int(np.searchsorted(cum_p, p_nuc, side="left"))
                    keep_count = min(order.size, cutoff_idx + 1)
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

    # -- Atomic Checkpointing (`allow_pickle=False`, Section 4) --------------

    def save_checkpoint(self, filepath: str | Path) -> Path:
        """Atomically persist all durable state to a single `.npz` archive (`allow_pickle=False`).

        Temporary working memory (`v`, `psi`, `x_bar`, `ctx_trace`, `ctx_step`) is excluded.
        """
        target = Path(filepath)
        target.parent.mkdir(parents=True, exist_ok=True)

        metadata: dict[str, object] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "vocab": self._vocab.to_dict(),
            "encoder_type": self._encoder.encoder_type,
            "hidden_sizes": list(self._hidden_sizes),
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

        arrays: dict[str, NDArray[np.generic]] = {"metadata_utf8": meta_bytes}
        for l_idx, layer in enumerate(self.hidden_layers):
            prefix = f"h{l_idx}_"
            arrays[prefix + "W"] = layer.W.astype(np.float64, copy=False)
            arrays[prefix + "W0"] = layer.W0.astype(np.float64, copy=False)
            arrays[prefix + "K"] = layer.K.astype(np.float64, copy=False)
            arrays[prefix + "U"] = layer.U.astype(np.float64, copy=False)
            arrays[prefix + "b"] = layer.b.astype(np.float64, copy=False)
            arrays[prefix + "b0"] = layer.b0.astype(np.float64, copy=False)
            arrays[prefix + "kb"] = layer.kb.astype(np.float64, copy=False)
            arrays[prefix + "lambdas"] = layer.lambdas.astype(np.float64, copy=False)
            arrays[prefix + "prototypes"] = layer.prototypes.astype(np.float64, copy=False)
            arrays[prefix + "proto_steps"] = layer.proto_steps.astype(np.int64, copy=False)
            arrays[prefix + "states"] = layer.states.astype(np.int8, copy=False)
            arrays[prefix + "tau"] = layer.tau.astype(np.int64, copy=False)
            arrays[prefix + "error_ema"] = layer.error_ema.astype(np.float64, copy=False)
            arrays[prefix + "benefit_count"] = layer.benefit_count.astype(np.int64, copy=False)
            arrays[prefix + "benefit_mean"] = layer.benefit_mean.astype(np.float64, copy=False)
            arrays[prefix + "benefit_m2"] = layer.benefit_m2.astype(np.float64, copy=False)
            arrays[prefix + "skill_count"] = layer.skill_count.astype(np.int64, copy=False)
            arrays[prefix + "skill_mean"] = layer.skill_mean.astype(np.float64, copy=False)
            arrays[prefix + "skill_m2"] = layer.skill_m2.astype(np.float64, copy=False)
            arrays[prefix + "active_input_mask"] = layer.active_input_mask().astype(np.bool_, copy=False)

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
    def load_checkpoint(cls, filepath: str | Path) -> LanguageSpringNetwork:
        """Load a `LanguageSpringNetwork` from an `.npz` checkpoint (`allow_pickle=False`) with zeroed working memory."""
        source = Path(filepath)
        with np.load(source, allow_pickle=False) as data:
            if "metadata_utf8" not in data:
                raise ValueError("Checkpoint archive is missing 'metadata_utf8'.")
            meta_raw = data["metadata_utf8"].tobytes().decode("utf-8")
            metadata = json.loads(meta_raw)

            version = metadata.get("schema_version")
            if version != CHECKPOINT_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported checkpoint schema_version {version!r}; expected {CHECKPOINT_SCHEMA_VERSION!r}."
                )

            vocab = LanguageVocab.from_dict(metadata["vocab"])
            config = LanguageSpringConfig.from_dict(metadata["config"])
            hidden_sizes = [int(d) for d in metadata["hidden_sizes"]]
            encoder_type = metadata.get("encoder_type")
            if encoder_type != OneHotTokenEncoder.ENCODER_TAG:
                raise ValueError(f"Unsupported encoder_type {encoder_type!r} in checkpoint.")
            encoder = OneHotTokenEncoder(vocab.size)

            net = cls(
                vocab=vocab,
                hidden_sizes=hidden_sizes,
                init_active_counts=[1] * len(hidden_sizes),
                config=config,
                encoder=encoder,
                seed=0,
            )

            for l_idx, layer in enumerate(net.hidden_layers):
                prefix = f"h{l_idx}_"
                layer.W = np.array(data[prefix + "W"], dtype=np.float64, copy=True)
                layer.W0 = np.array(data[prefix + "W0"], dtype=np.float64, copy=True)
                layer.K = np.array(data[prefix + "K"], dtype=np.float64, copy=True)
                layer.U = np.array(data[prefix + "U"], dtype=np.float64, copy=True)
                layer.b = np.array(data[prefix + "b"], dtype=np.float64, copy=True)
                layer.b0 = np.array(data[prefix + "b0"], dtype=np.float64, copy=True)
                layer.kb = np.array(data[prefix + "kb"], dtype=np.float64, copy=True)
                layer.set_lambdas(np.array(data[prefix + "lambdas"], dtype=np.float64, copy=True))
                layer.prototypes = np.array(data[prefix + "prototypes"], dtype=np.float64, copy=True)
                layer.proto_steps = np.array(data[prefix + "proto_steps"], dtype=np.int64, copy=True)
                layer.states = np.array(data[prefix + "states"], dtype=np.int8, copy=True)
                layer.tau = np.array(data[prefix + "tau"], dtype=np.int64, copy=True)
                layer.error_ema = np.array(data[prefix + "error_ema"], dtype=np.float64, copy=True)
                layer.benefit_count = np.array(data[prefix + "benefit_count"], dtype=np.int64, copy=True)
                layer.benefit_mean = np.array(data[prefix + "benefit_mean"], dtype=np.float64, copy=True)
                layer.benefit_m2 = np.array(data[prefix + "benefit_m2"], dtype=np.float64, copy=True)
                layer.skill_count = np.array(data[prefix + "skill_count"], dtype=np.int64, copy=True)
                layer.skill_mean = np.array(data[prefix + "skill_mean"], dtype=np.float64, copy=True)
                layer.skill_m2 = np.array(data[prefix + "skill_m2"], dtype=np.float64, copy=True)
                layer.set_active_input_mask(
                    np.array(data[prefix + "active_input_mask"], dtype=np.bool_, copy=True)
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

        # Guarantee fresh bitwise-zero temporary working memory after load.
        net.reset_state()
        return net

    # -- Internal PC Free Energy Evaluator -----------------------------------

    def _evaluate_errors_and_energy(
        self,
        mus: list[NDArray[np.float64]],
        v_prev_list: list[NDArray[np.float64]],
        route_masks: list[NDArray[np.bool_]],
        y_onehot: NDArray[np.float64],
        target_id: int,
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]], NDArray[np.float64], float]:
        hid_errors: list[NDArray[np.float64]] = []
        hid_thetas: list[NDArray[np.float64]] = []
        hid_sq_norm = _ZERO

        for l_idx, layer in enumerate(self.hidden_layers):
            y_hat_l, theta_l, _, _, _, _ = layer.peek_forward(
                mus[l_idx],
                v_prev=v_prev_list[l_idx],
                fixed_route_mask=route_masks[l_idx],
            )
            hid_thetas.append(theta_l)
            e_l = np.where(route_masks[l_idx], mus[l_idx + 1] - y_hat_l, _ZERO)
            hid_errors.append(e_l)
            hid_sq_norm += float(np.dot(e_l, e_l))

        logits, probs = self.output_head.forward_logits_and_probs(mus[-1])
        ce_loss, _ = self.output_head.cross_entropy_and_norm(logits, target_id)
        out_error = y_onehot - probs
        total_energy = ce_loss + HALF_FACTOR * hid_sq_norm
        return hid_errors, hid_thetas, out_error, total_energy

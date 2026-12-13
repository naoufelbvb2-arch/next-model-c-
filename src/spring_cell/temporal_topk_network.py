"""Level 4B TemporalTopKSpringNetwork: Thresholded Top-K routing for Single-Head Continual Learning.

Strictly isolated from Level 1, Level 2, and Level 4A core files (v4.3.1-locked).
Reuses `DormantPoolController` and diagnostics dataclasses without modifying any existing file.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .controller import DormantPoolController
from .layer import activation_exact_deriv_vec
from .network_config import (
    BACKTRACK_HALVING_FACTOR,
    ENERGY_DESCENT_TOL,
    HALF_FACTOR,
    STATE_CLIP_MAX,
    STATE_CLIP_MIN,
)
from .network_types import LayerDiagnostics, NetworkStepDiagnostics, WakeEvent
from .temporal_topk_config import TemporalTopKConfig
from .temporal_topk_layer import _STATE_MATURING, TemporalTopKSpringLayer

_ZERO: float = 0.0
_UNIT: float = 1.0


class TemporalTopKSpringNetwork:
    """Multi-layer Thresholded Top-K Temporal Predictive Spring Network (v4.3.1-locked).

    Enables continual learning on a single shared output head (`H_L = 1`, zero `output_mask`)
    via local temporal context traces, stiffness-frozen prototypes, ACTIVE-only Thresholded
    Top-K competition, balanced non-zero-first dormant waking, per-context Top-K wake budgeting,
    and frozen shared-head output bias.
    """

    def __init__(
        self,
        layer_sizes: Sequence[int],
        init_active_counts: Sequence[int],
        config: TemporalTopKConfig | None = None,
        seed: int = 0,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError(
                f"layer_sizes must specify at least input and output dimensions, got {layer_sizes!r}."
            )
        sizes: list[int] = []
        for idx, dim in enumerate(layer_sizes):
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
                raise ValueError(f"layer_sizes[{idx}] must be an int >= 1, got {dim!r}.")
            sizes.append(dim)

        num_layers = len(sizes) - 1
        num_hidden = num_layers - 1
        if len(init_active_counts) != num_hidden:
            raise ValueError(
                f"init_active_counts must have length {num_hidden} (one per hidden layer), "
                f"got {len(init_active_counts)}."
            )
        init_actives: list[int] = []
        for idx, count in enumerate(init_active_counts):
            if isinstance(count, bool) or not isinstance(count, int):
                raise TypeError(
                    f"init_active_counts[{idx}] must be an int, got {type(count).__name__}."
                )
            if not (1 <= count <= sizes[idx + 1]):
                raise ValueError(
                    f"init_active_counts[{idx}] must be in [1, {sizes[idx + 1]}], got {count}."
                )
            init_actives.append(count)

        if config is None:
            config = TemporalTopKConfig()
        if not isinstance(config, TemporalTopKConfig):
            raise TypeError(f"config must be a TemporalTopKConfig, got {type(config).__name__}.")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an int, got {type(seed).__name__}.")

        self._layer_sizes: tuple[int, ...] = tuple(sizes)
        self._config: TemporalTopKConfig = config
        self._rng: np.random.Generator = np.random.default_rng(seed)

        self.layers: list[TemporalTopKSpringLayer] = []
        prev_active_mask = np.ones(sizes[0], dtype=np.bool_)
        for layer_idx in range(num_layers):
            is_out = layer_idx == num_layers - 1
            init_act = sizes[layer_idx + 1] if is_out else init_actives[layer_idx]
            layer = TemporalTopKSpringLayer(
                n_inputs=sizes[layer_idx],
                n_cells=sizes[layer_idx + 1],
                config=config,
                init_active=init_act,
                rng=self._rng,
                is_output=is_out,
                active_input_mask=prev_active_mask,
            )
            self.layers.append(layer)
            prev_active_mask = layer.non_dormant_mask().copy()

        self.controller: DormantPoolController = DormantPoolController(config)
        self._output_error_ema: float = float(config.error_ema_init)
        self._last_route_masks: list[NDArray[np.bool_]] = [
            layer.non_dormant_mask().copy() for layer in self.layers
        ]

    # -- Metadata & capacity queries -----------------------------------------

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
    def layer_sizes(self) -> tuple[int, ...]:
        return self._layer_sizes

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def config(self) -> TemporalTopKConfig:
        return self._config

    @property
    def last_route_masks(self) -> tuple[NDArray[np.bool_], ...]:
        """Read-only snapshot of routing masks r_t from the most recent observe/step/predict."""
        return tuple(m.copy() for m in self._last_route_masks)

    def active_counts(self) -> list[int]:
        return [int(np.sum(layer.active_mask())) for layer in self.layers]

    def dormant_counts(self) -> list[int]:
        return [int(np.sum(layer.dormant_mask())) for layer in self.layers]

    def maturing_counts(self) -> list[int]:
        return [int(np.sum(layer.maturing_mask())) for layer in self.layers]

    # -- Working Memory & Observation API ------------------------------------

    def reset_state(self) -> None:
        """Clear temporal working memory (v, psi, x_bar, ctx_trace) without mutating springs/prototypes/timers."""
        for layer in self.layers:
            layer.reset_state()

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        """Read-only forward peek applying current context trace & Top-K routing with zero state mutation."""
        h = self._coerce_vector("x", x, self._layer_sizes[0])
        routes: list[NDArray[np.bool_]] = []
        for layer in self.layers:
            h, _, _, route_l, _, _ = layer.peek_forward(h)
            routes.append(route_l.copy())
        self._last_route_masks = routes
        return h.copy()

    def observe(self, x: ArrayLike) -> NDArray[np.float64]:
        """Advance clean working memory (v, psi, x_bar, ctx_trace) without modifying springs/prototypes/counters."""
        x_arr = self._coerce_vector("x", x, self._layer_sizes[0])
        h = x_arr
        prev_mask = np.ones(self._layer_sizes[0], dtype=np.bool_)
        routes: list[NDArray[np.bool_]] = []
        for layer in self.layers:
            h, _, route_l, _ = layer.forward_temporal(h, active_input_mask=prev_mask)
            routes.append(route_l.copy())
            prev_mask = layer.non_dormant_mask()
        self._last_route_masks = routes
        return h.copy()

    def relax(self, steps: int = 1) -> None:
        """Apply elastic relaxation without mutating working memory, prototypes, EMA, tau, or controller timers."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be an int >= 0, got {steps!r}.")
        if steps == 0:
            return
        for layer in self.layers:
            layer.relax(steps=steps)

    def wake_layer_batch(self, layer_idx: int, count: int) -> list[int]:
        """Atomically wake up to `count` DORMANT cells in hidden layer `layer_idx` (Silent Wake)."""
        num_hidden = len(self.layers) - 1
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
            raise TypeError(f"layer_idx must be an int, got {type(layer_idx).__name__}.")
        if not (0 <= layer_idx < num_hidden):
            raise ValueError(
                f"layer_idx must refer to a hidden layer in [0, {num_hidden - 1}], got {layer_idx}."
            )
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"count must be an int >= 1, got {count!r}.")

        layer = self.layers[layer_idx]
        dormant_indices = np.flatnonzero(layer.dormant_mask())
        if dormant_indices.size == 0:
            return []

        batch_size = min(count, int(dormant_indices.size))
        if self._config.top_k is None:
            chosen = dormant_indices[:batch_size].astype(np.int64)
        else:
            # Balanced non-zero-first round-robin selection across lambda_bank slots (v4.3.0-locked).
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
            np.ones(self._layer_sizes[0], dtype=np.bool_)
            if layer_idx == 0
            else self.layers[layer_idx - 1].non_dormant_mask()
        )
        layer.wake_cells(chosen, active_input_mask=in_mask, rng=self._rng)

        # Atomic Silent Wake sync: zero outgoing weights, traces, and prototype columns in layer_idx + 1.
        next_layer = self.layers[layer_idx + 1]
        next_layer.zero_incoming_columns(chosen)
        next_layer.set_active_input_mask(layer.non_dormant_mask())

        self.controller.on_wake()
        return [int(i) for i in chosen]

    # -- Temporal Top-K Training / Observation Step --------------------------

    @overload
    def step(
        self,
        x: ArrayLike,
        target: None = None,
        output_mask: ArrayLike | None = None,
    ) -> NDArray[np.float64]: ...

    @overload
    def step(
        self,
        x: ArrayLike,
        target: ArrayLike,
        output_mask: ArrayLike | None = None,
    ) -> NetworkStepDiagnostics: ...

    def step(
        self,
        x: ArrayLike,
        target: ArrayLike | None = None,
        output_mask: ArrayLike | None = None,
    ) -> NetworkStepDiagnostics | NDArray[np.float64]:
        """Execute one temporal step: observe-only if `target is None`, else full Top-K PC training step."""
        if target is None:
            return self.observe(x)

        cfg = self._config
        x_arr = self._coerce_vector("x", x, self._layer_sizes[0])
        y_target = self._coerce_vector("target", target, self._layer_sizes[-1])
        m_out = self._coerce_output_mask(output_mask)
        m_out_f = m_out.astype(np.float64)

        num_layers = len(self.layers)

        # Snapshot pre-step working memory (v_{t-1}, psi_{t-1}, x_bar_{t-1}) and masks.
        v_prev_list = [layer.v.copy() for layer in self.layers]
        psi_prev_list = [layer.psi.copy() for layer in self.layers]
        x_bar_prev_list = [layer.x_bar.copy() for layer in self.layers]

        input_active_masks: list[NDArray[np.bool_]] = [
            np.ones(self._layer_sizes[0], dtype=np.bool_)
        ]
        source_maturing_masks: list[NDArray[np.bool_]] = [
            np.zeros(self._layer_sizes[0], dtype=np.bool_)
        ]
        for l_idx in range(1, num_layers):
            prev_layer = self.layers[l_idx - 1]
            input_active_masks.append(prev_layer.non_dormant_mask().copy())
            source_maturing_masks.append(prev_layer.maturing_mask().copy())

        # Phase 1: Clean Forward Temporal Pass with Thresholded Top-K Routing (Zero Target Leakage).
        mus_fwd: list[NDArray[np.float64]] = [x_arr]
        thetas_fwd: list[NDArray[np.float64]] = []
        route_masks: list[NDArray[np.bool_]] = []
        s_hats: list[NDArray[np.float64]] = []
        for l_idx, layer in enumerate(self.layers):
            y_hat_l, theta_l, route_l, s_hat_l = layer.forward_temporal(
                mus_fwd[-1],
                active_input_mask=input_active_masks[l_idx],
            )
            mus_fwd.append(y_hat_l.copy())
            thetas_fwd.append(theta_l.copy())
            route_masks.append(route_l.copy())
            s_hats.append(s_hat_l.copy())
        self._last_route_masks = [m.copy() for m in route_masks]
        y_pred = mus_fwd[-1].copy()

        active_head_count = max(float(np.sum(m_out_f)), _UNIT)
        e_fwd = m_out_f * (y_target - y_pred)
        forward_mse = float(np.sum(m_out_f * (e_fwd * e_fwd)) / active_head_count)
        e_zero = float(np.sum(m_out_f * (y_target * y_target)) / active_head_count)

        # Phase 1b: Unbiased Expectation-Level Dual Welford Gate for routed MATURING hidden cells.
        min_causal_tau = cfg.t_grace // 2
        skill_t = e_zero - forward_mse
        for l_idx in range(num_layers - 1):
            hid_layer = self.layers[l_idx]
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
                for next_l in range(l_idx + 1, num_layers):
                    h_abl, _, _, _, _, _ = self.layers[next_l].peek_forward(
                        h_abl,
                        v_prev=v_prev_list[next_l],
                        fixed_route_mask=route_masks[next_l],
                    )
                e_abl = m_out_f * (y_target - h_abl)
                e_fwd_abl = float(np.sum(m_out_f * (e_abl * e_abl)) / active_head_count)
                hid_layer.record_causal_benefit(j, e_fwd_abl - forward_mse)
                hid_layer.record_zero_skill(j, skill_t)

        # Phase 2 (Section 3.3): PC Inference with fixed route masks r_t and effective gates g_eff = a * r_t.
        mus: list[NDArray[np.float64]] = [m.copy() for m in mus_fwd]
        mu_out = np.where(m_out, y_target, y_pred)
        mus[-1] = mu_out

        errors, thetas, energy = self._evaluate_errors_and_energy(
            mus,
            v_prev_list,
            route_masks,
            y_target,
            m_out_f,
        )
        initial_energy = energy
        energy_trace: list[float] = [energy]
        inference_steps = 0
        backtracks = 0

        if num_layers >= 2:
            g_eff_list = [
                np.where(route_masks[l_idx], self.layers[l_idx].gates(), _ZERO)
                for l_idx in range(num_layers)
            ]
            betas_list = [layer.betas for layer in self.layers]
            mobilities = [
                g_eff_list[l_idx]
                * np.clip(
                    _UNIT
                    - self.layers[l_idx].effective_stiffness(
                        active_input_mask=input_active_masks[l_idx]
                    ),
                    _ZERO,
                    _UNIT,
                )
                for l_idx in range(num_layers - 1)
            ]
            for _ in range(cfg.t_infer):
                deltas: list[NDArray[np.float64]] = []
                for l_idx in range(num_layers - 1):
                    next_layer = self.layers[l_idx + 1]
                    f_prime_next = activation_exact_deriv_vec(thetas[l_idx + 1], cfg.activation)
                    weighted_err = (
                        errors[l_idx + 1]
                        * g_eff_list[l_idx + 1]
                        * betas_list[l_idx + 1]
                        * f_prime_next
                    )
                    delta_mu = -errors[l_idx] + next_layer.W.T @ weighted_err
                    deltas.append(delta_mu)

                accepted = False
                max_delta = _ZERO
                lam = cfg.eta_mu
                for attempt in range(cfg.max_backtracks + 1):
                    mus_cand: list[NDArray[np.float64]] = [x_arr]
                    for l_idx in range(num_layers - 1):
                        mob_l = mobilities[l_idx]
                        moved_l = np.clip(
                            mus[l_idx + 1] + lam * mob_l * deltas[l_idx],
                            STATE_CLIP_MIN,
                            STATE_CLIP_MAX,
                        )
                        cand_l = np.where(mob_l == _ZERO, mus[l_idx + 1], moved_l)
                        mus_cand.append(cand_l)
                    mus_cand.append(mu_out)

                    cand_errors, cand_thetas, cand_energy = self._evaluate_errors_and_energy(
                        mus_cand,
                        v_prev_list,
                        route_masks,
                        y_target,
                        m_out_f,
                    )
                    if cand_energy <= energy + ENERGY_DESCENT_TOL:
                        max_delta = max(
                            float(np.max(np.abs(mus_cand[l_idx + 1] - mus[l_idx + 1])))
                            for l_idx in range(num_layers - 1)
                        )
                        mus = mus_cand
                        errors = cand_errors
                        thetas = cand_thetas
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
        output_error = errors[-1].copy()

        # Phase 3 (Section 3.4): Protected Local Spring & Prototype Updates.
        layer_diags: list[LayerDiagnostics | None] = [None] * num_layers

        self._output_error_ema = (
            (_UNIT - cfg.rho_e) * self._output_error_ema + cfg.rho_e * forward_mse
        )
        output_error_ema = self._output_error_ema

        routed_input_masks: list[NDArray[np.bool_]] = [
            np.ones(self._layer_sizes[0], dtype=np.bool_)
        ]
        for l_idx in range(1, num_layers):
            routed_input_masks.append(route_masks[l_idx - 1].copy())

        # Output layer FIRST: Unified Forward Drive, freezing silenced incoming columns & optional bias.
        out_idx = num_layers - 1
        out_diag, _ = self.layers[out_idx].update_local(
            error=e_fwd,
            theta=thetas_fwd[out_idx],
            route_mask=route_masks[out_idx],
            s_hat=None,
            psi_eff=self.layers[out_idx].psi,
            x_bar_eff=self.layers[out_idx].x_bar,
            global_error_ema=None,
            active_input_mask=input_active_masks[out_idx],
            routed_input_mask=routed_input_masks[out_idx],
            source_maturing_mask=source_maturing_masks[out_idx],
            cell_update_mask=m_out,
        )
        layer_diags[out_idx] = out_diag

        # Hidden layers top-to-bottom: update strictly on routed cells (r_{t,j} = 1).
        for l_idx in range(num_layers - 2, -1, -1):
            hid_layer = self.layers[l_idx]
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
                error=errors[l_idx],
                theta=thetas[l_idx],
                route_mask=route_masks[l_idx],
                s_hat=s_hats[l_idx],
                psi_eff=psi_eff,
                x_bar_eff=x_bar_eff,
                global_error_ema=output_error_ema,
                active_input_mask=input_active_masks[l_idx],
                routed_input_mask=routed_input_masks[l_idx],
                source_maturing_mask=source_maturing_masks[l_idx],
                cell_update_mask=None,
            )
            layer_diags[l_idx] = hid_diag
            if recycled.size > 0:
                next_layer = self.layers[l_idx + 1]
                next_layer.zero_incoming_columns(recycled)
                next_layer.set_active_input_mask(hid_layer.non_dormant_mask())

        # Phase 4: Dormant Pool Controller & Atomic Silent Wake (with Per-Context Top-K Budget Cap).
        wake_event: WakeEvent | None = None
        if cfg.auto_wake and num_layers >= 2:
            hidden_dormant = [int(np.sum(layer.dormant_mask())) for layer in self.layers[:-1]]
            hidden_maturing = [int(np.sum(layer.maturing_mask())) for layer in self.layers[:-1]]
            hidden_sat_fracs = [layer.saturation_fraction() for layer in self.layers[:-1]]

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
                    target_layer = self.layers[target_layer_idx]
                    routed_active_count = int(
                        np.sum(route_masks[target_layer_idx] & target_layer.active_mask())
                    )
                    remaining_budget = cfg.top_k - routed_active_count
                    wake_count = min(cfg.b_wake, remaining_budget)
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
            y_pred=y_pred,
            output_error=output_error,
            forward_mse=forward_mse,
            output_error_ema=output_error_ema,
            initial_energy=initial_energy,
            final_energy=final_energy,
            energy_trace=tuple(energy_trace),
            inference_steps=inference_steps,
            backtracks=backtracks,
            layer_diagnostics=final_diags,
            wake_event=wake_event,
            active_counts=tuple(self.active_counts()),
            maturing_counts=tuple(self.maturing_counts()),
            dormant_counts=tuple(self.dormant_counts()),
        )

    # -- Internal helpers ----------------------------------------------------

    def _evaluate_errors_and_energy(
        self,
        mus: list[NDArray[np.float64]],
        v_prev_list: list[NDArray[np.float64]],
        route_masks: list[NDArray[np.bool_]],
        y_target: NDArray[np.float64],
        m_out_f: NDArray[np.float64],
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]], float]:
        num_layers = len(self.layers)
        errors: list[NDArray[np.float64]] = []
        thetas: list[NDArray[np.float64]] = []
        total_sq_norm = _ZERO

        for l_idx, layer in enumerate(self.layers):
            y_hat_l, theta_l, _, _, _, _ = layer.peek_forward(
                mus[l_idx],
                v_prev=v_prev_list[l_idx],
                fixed_route_mask=route_masks[l_idx],
            )
            thetas.append(theta_l)
            if l_idx < num_layers - 1:
                routed = route_masks[l_idx]
                e_l = np.where(routed, mus[l_idx + 1] - y_hat_l, _ZERO)
            else:
                e_l = m_out_f * (y_target - y_hat_l)
            errors.append(e_l)
            total_sq_norm += float(np.dot(e_l, e_l))

        return errors, thetas, HALF_FACTOR * total_sq_norm

    @staticmethod
    def _coerce_vector(name: str, values: ArrayLike, expected_len: int) -> NDArray[np.float64]:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != expected_len:
            raise ValueError(
                f"{name} must be a 1D vector of length {expected_len}, got shape {arr.shape}."
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must contain only finite values.")
        return arr

    def _coerce_output_mask(self, output_mask: ArrayLike | None) -> NDArray[np.bool_]:
        out_dim = self._layer_sizes[-1]
        if output_mask is None:
            return np.ones(out_dim, dtype=np.bool_)

        raw = np.asarray(output_mask)
        if raw.ndim != 1 or raw.shape[0] != out_dim:
            raise ValueError(
                f"output_mask must be a 1D vector of length {out_dim}, got shape {raw.shape}."
            )
        if raw.dtype == np.bool_:
            mask = raw.copy()
        else:
            raw_f = raw.astype(np.float64)
            if not bool(np.all(np.isfinite(raw_f))):
                raise ValueError("output_mask must contain only finite binary (0/1 or bool) values.")
            if not bool(np.all((raw_f == _ZERO) | (raw_f == _UNIT))):
                raise ValueError("output_mask entries must be boolean or strictly 0/1.")
            mask = raw_f == _UNIT

        if not bool(np.any(mask)):
            raise ValueError("output_mask must activate at least one output head.")
        return mask

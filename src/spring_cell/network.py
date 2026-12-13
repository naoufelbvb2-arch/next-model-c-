"""Level 2 PredictiveSpringNetwork: Discriminative PC inference, local springs, and atomic wake/sleep."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .controller import DormantPoolController
from .layer import _STATE_MATURING, PredictiveSpringLayer, activation_exact_deriv_vec
from .network_config import (
    BACKTRACK_HALVING_FACTOR,
    ENERGY_DESCENT_TOL,
    HALF_FACTOR,
    STATE_CLIP_MAX,
    STATE_CLIP_MIN,
    NetworkConfig,
)
from .network_types import LayerDiagnostics, NetworkStepDiagnostics, WakeEvent

_ZERO: float = 0.0
_UNIT: float = 1.0


class PredictiveSpringNetwork:
    """Multi-layer Predictive Spring Network with local Discriminative PC and Dormant Pool.

    Implements Sections 2 - 4 of the Level 2 Predictive Spring Network specification
    (v2.5.0-locked) in float64 precision with zero global backpropagation.
    """

    def __init__(
        self,
        layer_sizes: Sequence[int],
        init_active_counts: Sequence[int],
        config: NetworkConfig | None = None,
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
            config = NetworkConfig()
        if not isinstance(config, NetworkConfig):
            raise TypeError(f"config must be a NetworkConfig, got {type(config).__name__}.")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an int, got {type(seed).__name__}.")

        self._layer_sizes: tuple[int, ...] = tuple(sizes)
        self._config: NetworkConfig = config
        self._rng: np.random.Generator = np.random.default_rng(seed)

        self.layers: list[PredictiveSpringLayer] = []
        prev_active_mask = np.ones(sizes[0], dtype=np.bool_)
        for layer_idx in range(num_layers):
            is_out = layer_idx == num_layers - 1
            init_act = sizes[layer_idx + 1] if is_out else init_actives[layer_idx]
            layer = PredictiveSpringLayer(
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

    # -- Read-only metadata & layer count queries ----------------------------

    @property
    def output_error_ema(self) -> float:
        """Global squared-error EMA tracked from pre-inference forward output MSE."""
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
    def config(self) -> NetworkConfig:
        return self._config

    def active_counts(self) -> list[int]:
        """Return count of ACTIVE cells for every layer."""
        return [int(np.sum(layer.active_mask())) for layer in self.layers]

    def dormant_counts(self) -> list[int]:
        """Return count of DORMANT cells for every layer."""
        return [int(np.sum(layer.dormant_mask())) for layer in self.layers]

    def maturing_counts(self) -> list[int]:
        """Return count of MATURING cells for every layer."""
        return [int(np.sum(layer.maturing_mask())) for layer in self.layers]

    # -- Public API Contract (Spec Section 6.2) ------------------------------

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        """Pure forward warm-start pass returning output prediction with zero side effects."""
        h = self._coerce_vector("x", x, self._layer_sizes[0])
        for layer in self.layers:
            h, _ = layer.forward(h)
        return h

    def relax(self, steps: int = 1) -> None:
        """Apply elastic relaxation across all layers without altering error_ema/tau/state/timers."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be an int >= 0, got {steps!r}.")
        if steps == 0:
            return
        for layer in self.layers:
            layer.relax(steps=steps)

    def wake_layer_batch(self, layer_idx: int, count: int) -> list[int]:
        """Atomically wake up to `count` DORMANT cells in hidden layer `layer_idx` (Silent Wake).

        Zeroes outgoing columns in layer `layer_idx + 1` to guarantee 0.0 prediction perturbation,
        updates layer `layer_idx + 1`'s active input mask, and starts controller cooldown.
        """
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
        chosen = dormant_indices[:batch_size].astype(np.int64)

        in_mask = (
            np.ones(self._layer_sizes[0], dtype=np.bool_)
            if layer_idx == 0
            else self.layers[layer_idx - 1].non_dormant_mask()
        )
        layer.wake_cells(chosen, active_input_mask=in_mask, rng=self._rng)

        # Atomic Silent Wake sync: zero outgoing columns in layer_idx + 1.
        next_layer = self.layers[layer_idx + 1]
        next_layer.zero_incoming_columns(chosen)
        next_layer.set_active_input_mask(layer.non_dormant_mask())

        # Reset controller timers and activate global cooldown (Spec Section 4.2).
        self.controller.on_wake()
        return [int(i) for i in chosen]

    def step(
        self,
        x: ArrayLike,
        target: ArrayLike,
        output_mask: ArrayLike | None = None,
    ) -> NetworkStepDiagnostics:
        """Execute one full Level 2 training step: Warm-Start -> PC Inference -> Local Update -> Pool Control."""
        cfg = self._config
        x_arr = self._coerce_vector("x", x, self._layer_sizes[0])
        y_target = self._coerce_vector("target", target, self._layer_sizes[-1])
        m_out = self._coerce_output_mask(output_mask)
        m_out_f = m_out.astype(np.float64)

        num_layers = len(self.layers)

        # Phase 1 (Section 3.1): Forward Warm-Start and pre-inference forward error.
        mus_fwd: list[NDArray[np.float64]] = [x_arr]
        for layer in self.layers:
            y_hat_l, _ = layer.forward(mus_fwd[-1])
            mus_fwd.append(y_hat_l.copy())
        y_pred = mus_fwd[-1].copy()

        active_head_count = max(float(np.sum(m_out_f)), _UNIT)
        e_fwd = m_out_f * (y_target - y_pred)
        forward_mse = float(np.sum(m_out_f * (e_fwd * e_fwd)) / active_head_count)
        e_zero = float(np.sum(m_out_f * (y_target * y_target)) / active_head_count)

        # Phase 1b (Section 3.1b): Unbiased Dual Welford Gate (benefit + zero-baseline skill, tau >= T_grace // 2).
        min_causal_tau = cfg.t_grace // 2
        skill_t = e_zero - forward_mse
        for l_idx in range(num_layers - 1):
            hid_layer = self.layers[l_idx]
            eligible_mat = np.flatnonzero(
                (hid_layer.states == _STATE_MATURING) & (hid_layer.tau >= min_causal_tau)
            )
            if eligible_mat.size == 0:
                continue
            base_act = mus_fwd[l_idx + 1]
            for j_raw in eligible_mat:
                j = int(j_raw)
                h_abl = base_act.copy()
                h_abl[j] = _ZERO
                for next_l in range(l_idx + 1, num_layers):
                    h_abl, _ = self.layers[next_l].forward(h_abl)
                e_abl = m_out_f * (y_target - h_abl)
                e_fwd_abl = float(np.sum(m_out_f * (e_abl * e_abl)) / active_head_count)
                hid_layer.record_causal_benefit(j, e_fwd_abl - forward_mse)
                hid_layer.record_zero_skill(j, skill_t)

        # Phase 2 (Section 3.2): Discriminative PC Inference + Backtracking Energy Guard.
        mus: list[NDArray[np.float64]] = [m.copy() for m in mus_fwd]
        # Clamp active output heads to target and masked heads to y_pred (e = 0.0).
        mu_out = np.where(m_out, y_target, y_pred)
        mus[-1] = mu_out

        errors, thetas, energy = self._evaluate_errors_and_energy(mus, y_target, m_out_f)
        initial_energy = energy
        energy_trace: list[float] = [energy]
        inference_steps = 0
        backtracks = 0

        # Snapshot pre-update input masks and source-maturing masks across all layers.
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

        if num_layers >= 2:
            gates_list = [layer.gates() for layer in self.layers]
            # Section 3.2.4 (v2.4.0): Stiffness-Coupled PC Inference Mobility m_infer = a * (1 - k_eff).
            mobilities = [
                gates_list[l_idx]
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
                # Compute exact negative free-energy gradient direction for each hidden layer.
                deltas: list[NDArray[np.float64]] = []
                for l_idx in range(num_layers - 1):
                    next_layer = self.layers[l_idx + 1]
                    f_prime_next = activation_exact_deriv_vec(thetas[l_idx + 1], cfg.activation)
                    weighted_err = errors[l_idx + 1] * gates_list[l_idx + 1] * f_prime_next
                    delta_mu = -errors[l_idx] + next_layer.W.T @ weighted_err
                    deltas.append(delta_mu)

                # Backtracking Energy Guard: accept only if F(cand) <= F(curr) + 1e-12.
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
                        mus_cand, y_target, m_out_f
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

        # Phase 3 (Sections 3.3 - 3.5 & 4.3): Local Spring Update & Atomic Sleep Sync.
        layer_diags: list[LayerDiagnostics | None] = [None] * num_layers

        # Update global output_error_ema from pre-inference forward_mse (Section 3.4).
        self._output_error_ema = (
            (_UNIT - cfg.rho_e) * self._output_error_ema + cfg.rho_e * forward_mse
        )
        output_error_ema = self._output_error_ema

        # Update output layer FIRST with unified forward drive (mus_fwd^{(L-1)}, e_fwd^{(L)}) (Section 3.3).
        out_idx = num_layers - 1
        out_diag, _ = self.layers[out_idx].update_local(
            x_in=mus_fwd[out_idx],
            error=e_fwd,
            global_error_ema=None,
            active_input_mask=input_active_masks[out_idx],
            source_maturing_mask=source_maturing_masks[out_idx],
            cell_update_mask=m_out,
            error_for_ema=None,
        )
        layer_diags[out_idx] = out_diag

        # Update hidden layers from top to bottom and atomically sync any recycled columns.
        for l_idx in range(num_layers - 2, -1, -1):
            hid_diag, recycled = self.layers[l_idx].update_local(
                x_in=mus[l_idx],
                error=errors[l_idx],
                global_error_ema=output_error_ema,
                active_input_mask=input_active_masks[l_idx],
                source_maturing_mask=source_maturing_masks[l_idx],
                cell_update_mask=None,
                error_for_ema=None,
            )
            layer_diags[l_idx] = hid_diag
            if recycled.size > 0:
                next_layer = self.layers[l_idx + 1]
                next_layer.zero_incoming_columns(recycled)
                next_layer.set_active_input_mask(self.layers[l_idx].non_dormant_mask())

        # Phase 4 (Sections 4.1 - 4.2): Dormant Pool Controller & Atomic Silent Wake.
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
                sat_at_wake = hidden_sat_fracs[target_layer_idx]
                woken = self.wake_layer_batch(target_layer_idx, cfg.b_wake)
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
        y_target: NDArray[np.float64],
        m_out_f: NDArray[np.float64],
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]], float]:
        num_layers = len(self.layers)
        errors: list[NDArray[np.float64]] = []
        thetas: list[NDArray[np.float64]] = []
        total_sq_norm = _ZERO

        for l_idx, layer in enumerate(self.layers):
            y_hat_l, theta_l = layer.forward(mus[l_idx])
            thetas.append(theta_l)
            if l_idx < num_layers - 1:
                non_dorm = layer.non_dormant_mask()
                e_l = np.where(non_dorm, mus[l_idx + 1] - y_hat_l, _ZERO)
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

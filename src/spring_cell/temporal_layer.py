"""Vectorized float64 TemporalSpringLayer with LRU membrane potential & local eligibility traces.

Implements Sections 2 - 3 of Level 4A Temporal Predictive Spring Network (v4.0.0-locked)
without modifying any Level 1 / Level 2 core module.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import (
    GATE_CLOSED,
    GATE_OPEN,
    GAUSSIAN_VARIANCE_FACTOR,
    SELECTIVITY_FLOOR,
    SINGLE_INPUT_SELECTIVITY_ACTIVE,
    SINGLE_INPUT_SELECTIVITY_INACTIVE,
    STIFFNESS_MAX,
    STIFFNESS_MIN,
    TOP_DECILE_DIVISOR,
)
from .layer import activation_floored_deriv_vec, activation_forward_vec
from .network_config import MIN_WELFORD_SAMPLES, WELFORD_SE_EPS
from .network_types import LayerDiagnostics
from .temporal_config import TemporalConfig
from .types import ERROR_EMA_MIN, CellState

_STATE_DORMANT: int = 0
_STATE_MATURING: int = 1
_STATE_ACTIVE: int = 2

_INT_TO_CELL_STATE: dict[int, CellState] = {
    _STATE_DORMANT: CellState.DORMANT,
    _STATE_MATURING: CellState.MATURING,
    _STATE_ACTIVE: CellState.ACTIVE,
}

_UNIT: float = 1.0
_ZERO: float = 0.0


class TemporalSpringLayer:
    """Vectorized layer of Temporal Predictive Spring Cells in float64 precision.

    Extends Level 2 spring matrices and lifecycle with:
      - Cyclic LRU retention factors `lambdas` in (-1, 1) and energy-preserving
        normalizers `betas = sqrt(1 - lambdas^2)` (output layer fixed to lambda=0, beta=1).
      - Working memory tensors `(v, psi, x_bar)` cleared by `reset_state()` without
        mutating springs, error EMA, tau, Welford stats, or lifecycle state.
      - Local temporal eligibility trace updates (`psi`) and temporal contribution
        selectivity (`x_bar`) with zero BPTT.
    """

    def __init__(
        self,
        n_inputs: int,
        n_cells: int,
        config: TemporalConfig,
        init_active: int,
        rng: np.random.Generator,
        is_output: bool = False,
        active_input_mask: NDArray[np.bool_] | None = None,
    ) -> None:
        if isinstance(n_inputs, bool) or not isinstance(n_inputs, int) or n_inputs < 1:
            raise ValueError(f"n_inputs must be an int >= 1, got {n_inputs!r}.")
        if isinstance(n_cells, bool) or not isinstance(n_cells, int) or n_cells < 1:
            raise ValueError(f"n_cells must be an int >= 1, got {n_cells!r}.")
        if not isinstance(config, TemporalConfig):
            raise TypeError(f"config must be a TemporalConfig, got {type(config).__name__}.")
        if isinstance(init_active, bool) or not isinstance(init_active, int):
            raise TypeError(f"init_active must be an int, got {type(init_active).__name__}.")
        if not isinstance(rng, np.random.Generator):
            raise TypeError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}.")
        if not isinstance(is_output, bool):
            raise TypeError(f"is_output must be a bool, got {type(is_output).__name__}.")

        if is_output:
            if init_active != n_cells:
                raise ValueError(
                    f"Output layer must have init_active == n_cells ({n_cells}), got {init_active}."
                )
        elif not (1 <= init_active <= n_cells):
            raise ValueError(
                f"Hidden layer init_active must be in [1, {n_cells}], got {init_active}."
            )

        if active_input_mask is None:
            in_mask = np.ones(n_inputs, dtype=np.bool_)
        else:
            in_mask = np.asarray(active_input_mask, dtype=np.bool_).copy()
            if in_mask.ndim != 1 or in_mask.shape[0] != n_inputs:
                raise ValueError(
                    f"active_input_mask must be 1D of length {n_inputs}, got shape {in_mask.shape}."
                )

        self._n_inputs: int = n_inputs
        self._n_cells: int = n_cells
        self._config: TemporalConfig = config
        self._is_output: bool = is_output
        self._active_input_mask: NDArray[np.bool_] = in_mask

        # Section 2.1: Cyclic LRU retention bank (output layer strictly instantaneous).
        if is_output:
            self._lambdas: NDArray[np.float64] = np.zeros(n_cells, dtype=np.float64)
            self._betas: NDArray[np.float64] = np.ones(n_cells, dtype=np.float64)
        else:
            bank = config.lambda_bank
            bank_len = len(bank)
            self._lambdas = np.array(
                [float(bank[j % bank_len]) for j in range(n_cells)],
                dtype=np.float64,
            )
            self._betas = np.sqrt(_UNIT - self._lambdas * self._lambdas)
        self._abs_lambdas: NDArray[np.float64] = np.abs(self._lambdas)

        # Synapse 3-state spring matrices and activity trace (float64)
        self.W: NDArray[np.float64] = np.zeros((n_cells, n_inputs), dtype=np.float64)
        self.W0: NDArray[np.float64] = np.zeros((n_cells, n_inputs), dtype=np.float64)
        self.K: NDArray[np.float64] = np.zeros((n_cells, n_inputs), dtype=np.float64)
        self.U: NDArray[np.float64] = np.zeros((n_cells, n_inputs), dtype=np.float64)

        # Protected bias 3-state spring vectors (float64)
        self.b: NDArray[np.float64] = np.zeros(n_cells, dtype=np.float64)
        self.b0: NDArray[np.float64] = np.zeros(n_cells, dtype=np.float64)
        self.kb: NDArray[np.float64] = np.zeros(n_cells, dtype=np.float64)

        # Section 2.2: Working memory tensors (float64), zeroed on init and reset_state().
        self.v: NDArray[np.float64] = np.zeros(n_cells, dtype=np.float64)
        self.psi: NDArray[np.float64] = np.zeros((n_cells, n_inputs), dtype=np.float64)
        self.x_bar: NDArray[np.float64] = np.zeros((n_cells, n_inputs), dtype=np.float64)

        # Lifecycle vectors & Dual Welford accumulators
        self.states: NDArray[np.int8] = np.full(n_cells, _STATE_DORMANT, dtype=np.int8)
        self.tau: NDArray[np.int64] = np.zeros(n_cells, dtype=np.int64)
        self.error_ema: NDArray[np.float64] = np.zeros(n_cells, dtype=np.float64)
        self.benefit_count: NDArray[np.int64] = np.zeros(n_cells, dtype=np.int64)
        self.benefit_mean: NDArray[np.float64] = np.zeros(n_cells, dtype=np.float64)
        self.benefit_m2: NDArray[np.float64] = np.zeros(n_cells, dtype=np.float64)
        self.skill_count: NDArray[np.int64] = np.zeros(n_cells, dtype=np.int64)
        self.skill_mean: NDArray[np.float64] = np.zeros(n_cells, dtype=np.float64)
        self.skill_m2: NDArray[np.float64] = np.zeros(n_cells, dtype=np.float64)

        # Exact Level 2 v2.5.0 RNG draw order with v4.1.0 beta-compensated hidden scaling.
        self.states[:init_active] = _STATE_ACTIVE
        self.error_ema[:init_active] = config.error_ema_init

        n_act_in = int(np.sum(in_mask))
        if n_act_in > 0:
            scale = _UNIT / math.sqrt(float(n_act_in))
            raw_w = rng.normal(
                loc=_ZERO,
                scale=scale,
                size=(init_active, n_act_in),
            ).astype(np.float64)
            if not is_output:
                raw_w = raw_w / self._betas[:init_active, None]
            self.W[:init_active, in_mask] = raw_w

        if not is_output and config.sigma_b_init > _ZERO:
            self.b[:init_active] = rng.normal(
                loc=_ZERO,
                scale=config.sigma_b_init,
                size=init_active,
            ).astype(np.float64)

    # -- Read-only metadata & views ------------------------------------------

    @property
    def n_inputs(self) -> int:
        return self._n_inputs

    @property
    def n_cells(self) -> int:
        return self._n_cells

    @property
    def config(self) -> TemporalConfig:
        return self._config

    @property
    def is_output(self) -> bool:
        return self._is_output

    @property
    def lambdas(self) -> NDArray[np.float64]:
        """Read-only copy of fixed per-cell LRU retention factors."""
        return self._lambdas.copy()

    @property
    def betas(self) -> NDArray[np.float64]:
        """Read-only copy of energy-preserving LRU input normalizers sqrt(1 - lambda^2)."""
        return self._betas.copy()

    def cell_states(self) -> tuple[CellState, ...]:
        return tuple(_INT_TO_CELL_STATE[int(s)] for s in self.states)

    def set_active_input_mask(self, active_input_mask: NDArray[np.bool_]) -> None:
        mask = np.asarray(active_input_mask, dtype=np.bool_).copy()
        if mask.ndim != 1 or mask.shape[0] != self._n_inputs:
            raise ValueError(
                f"active_input_mask must be 1D of length {self._n_inputs}, got shape {mask.shape}."
            )
        self._active_input_mask = mask

    def gates(self) -> NDArray[np.float64]:
        gates = np.zeros(self._n_cells, dtype=np.float64)
        gates[self.states == _STATE_ACTIVE] = GATE_OPEN
        mat_mask = self.states == _STATE_MATURING
        if bool(np.any(mat_mask)):
            gates[mat_mask] = np.minimum(
                GATE_OPEN,
                (self.tau[mat_mask].astype(np.float64) + _UNIT) / float(self._config.t_ramp),
            )
        return gates

    def active_mask(self) -> NDArray[np.bool_]:
        return self.states == _STATE_ACTIVE

    def maturing_mask(self) -> NDArray[np.bool_]:
        return self.states == _STATE_MATURING

    def dormant_mask(self) -> NDArray[np.bool_]:
        return self.states == _STATE_DORMANT

    def non_dormant_mask(self) -> NDArray[np.bool_]:
        return self.states != _STATE_DORMANT

    # -- Working Memory Management -------------------------------------------

    def reset_state(self) -> None:
        """Zero temporal working memory (v, psi, x_bar) without altering springs or counters."""
        self.v.fill(_ZERO)
        self.psi.fill(_ZERO)
        self.x_bar.fill(_ZERO)

    # -- Clean Forward Pass & Read-Only Peek ---------------------------------

    def peek_forward(
        self,
        x: ArrayLike,
        v_prev: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Read-only temporal forward evaluation returning (y_hat, theta, v_next) without mutating state."""
        x_arr = self._coerce_input_vector("x", x)
        v_ref = self.v if v_prev is None else self._coerce_cell_vector("v_prev", v_prev)
        non_dorm = self.non_dormant_mask()
        a = self.gates()

        wx = self.W @ x_arr
        v_raw = self._lambdas * v_ref + self._betas * wx
        v_next = np.where(non_dorm, v_raw, _ZERO)
        theta = v_next + self.b
        if not bool(np.all(np.isfinite(theta))):
            raise FloatingPointError("Non-finite pre-activation encountered in temporal forward().")
        f_theta = activation_forward_vec(theta, self._config.activation)
        y_hat = np.where(a == GATE_CLOSED, _ZERO, a * f_theta)
        return y_hat, theta, v_next

    def forward_temporal(
        self,
        x: ArrayLike,
        active_input_mask: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Advance clean working memory (v, psi, x_bar) by one step and return (y_hat, theta)."""
        x_arr = self._coerce_input_vector("x", x)
        m_in = self._resolve_input_mask(active_input_mask)
        non_dorm = self.non_dormant_mask()

        y_hat, theta, v_next = self.peek_forward(x_arr, v_prev=self.v)

        # Section 3.1: Clean forward eligibility and input-magnitude traces.
        cell_in_mask = non_dorm[:, None] & m_in[None, :]
        psi_raw = self._lambdas[:, None] * self.psi + self._betas[:, None] * x_arr[None, :]
        x_bar_raw = (
            self._abs_lambdas[:, None] * self.x_bar + self._betas[:, None] * np.abs(x_arr)[None, :]
        )
        psi_next = np.where(cell_in_mask, psi_raw, _ZERO)
        x_bar_next = np.where(cell_in_mask, x_bar_raw, _ZERO)

        if not (
            bool(np.all(np.isfinite(v_next)))
            and bool(np.all(np.isfinite(psi_next)))
            and bool(np.all(np.isfinite(x_bar_next)))
        ):
            raise FloatingPointError("Non-finite working memory state in forward_temporal().")

        self.v = v_next
        self.psi = psi_next
        self.x_bar = x_bar_next
        return y_hat, theta

    # -- Stiffness, Frustration, Saturation ----------------------------------

    def effective_stiffness(
        self,
        active_input_mask: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.float64]:
        m_in = self._resolve_input_mask(active_input_mask)
        n_act_in = int(np.sum(m_in))
        if n_act_in == 0:
            return np.zeros(self._n_cells, dtype=np.float64)
        top_m = max(1, (n_act_in + TOP_DECILE_DIVISOR - 1) // TOP_DECILE_DIVISOR)
        k_sorted = np.sort(self.K[:, m_in], axis=1)
        k_eff = np.mean(k_sorted[:, -top_m:], axis=1)
        k_eff[self.states == _STATE_DORMANT] = _ZERO
        return k_eff

    def mechanical_frustration(
        self,
        active_input_mask: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.float64]:
        m_in = self._resolve_input_mask(active_input_mask)
        n_act_in = int(np.sum(m_in))
        if n_act_in == 0:
            return np.zeros(self._n_cells, dtype=np.float64)
        frust = np.mean(
            self.K[:, m_in] * np.abs(self.W[:, m_in] - self.W0[:, m_in]),
            axis=1,
        )
        frust[self.states == _STATE_DORMANT] = _ZERO
        return frust

    def saturation_fraction(
        self,
        active_input_mask: NDArray[np.bool_] | None = None,
    ) -> float:
        act = self.active_mask()
        if not bool(np.any(act)):
            return _ZERO
        k_eff = self.effective_stiffness(active_input_mask=active_input_mask)
        return float(np.mean(k_eff[act] >= self._config.k_sat_cell))

    # -- Dual Welford Accumulators -------------------------------------------

    def reset_benefit_stats(self, indices: Sequence[int] | NDArray[np.integer]) -> None:
        idx_arr = self._validate_cell_indices(indices)
        if idx_arr.size == 0:
            return
        self.benefit_count[idx_arr] = 0
        self.benefit_mean[idx_arr] = _ZERO
        self.benefit_m2[idx_arr] = _ZERO
        self.skill_count[idx_arr] = 0
        self.skill_mean[idx_arr] = _ZERO
        self.skill_m2[idx_arr] = _ZERO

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
        new_m2 = max(_ZERO, float(m2s[idx]) + delta * delta2)
        counts[idx] = n
        means[idx] = new_mean
        m2s[idx] = new_m2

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

    def record_causal_benefit(self, cell_idx: int, delta_loss: float) -> None:
        idx = self._validate_single_index(cell_idx)
        if not math.isfinite(delta_loss):
            raise ValueError(f"delta_loss must be finite, got {delta_loss}.")
        self._welford_push(self.benefit_count, self.benefit_mean, self.benefit_m2, idx, float(delta_loss))

    def record_zero_skill(self, cell_idx: int, skill: float) -> None:
        idx = self._validate_single_index(cell_idx)
        if not math.isfinite(skill):
            raise ValueError(f"skill must be finite, got {skill}.")
        self._welford_push(self.skill_count, self.skill_mean, self.skill_m2, idx, float(skill))

    def causal_benefit_t_stat(self, cell_idx: int) -> tuple[int, float, float, float]:
        return self._welford_t_stat(self.benefit_count, self.benefit_mean, self.benefit_m2, int(cell_idx))

    def zero_skill_t_stat(self, cell_idx: int) -> tuple[int, float, float, float]:
        return self._welford_t_stat(self.skill_count, self.skill_mean, self.skill_m2, int(cell_idx))

    # -- Atomic Wake, Sleep, Column Sync, and Elastic Relaxation -------------

    def wake_cells(
        self,
        indices: Sequence[int] | NDArray[np.integer],
        active_input_mask: NDArray[np.bool_],
        rng: np.random.Generator,
    ) -> None:
        """Transition specified DORMANT cells -> MATURING and zero their working memory."""
        if self._is_output:
            raise RuntimeError("Cannot call wake_cells() on the output layer.")
        if not isinstance(rng, np.random.Generator):
            raise TypeError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}.")

        idx_arr = self._validate_cell_indices(indices)
        if idx_arr.size == 0:
            return
        if bool(np.any(self.states[idx_arr] != _STATE_DORMANT)):
            raise RuntimeError("wake_cells() is only valid for cells currently in DORMANT state.")

        m_in = self._resolve_input_mask(active_input_mask)
        self._active_input_mask = m_in.copy()
        n_act_in = int(np.sum(m_in))
        scale = _UNIT / math.sqrt(float(max(1, n_act_in)))

        self.W[idx_arr, :] = _ZERO
        self.W0[idx_arr, :] = _ZERO
        self.K[idx_arr, :] = _ZERO
        self.U[idx_arr, :] = _ZERO
        self.b[idx_arr] = _ZERO
        self.b0[idx_arr] = _ZERO
        self.kb[idx_arr] = _ZERO

        # Working memory for newly woken cells starts strictly at 0.0.
        self.v[idx_arr] = _ZERO
        self.psi[idx_arr, :] = _ZERO
        self.x_bar[idx_arr, :] = _ZERO

        if n_act_in > 0:
            raw_w = rng.normal(
                loc=_ZERO,
                scale=scale,
                size=(idx_arr.size, n_act_in),
            ).astype(np.float64)
            raw_w = raw_w / self._betas[idx_arr, None]
            self.W[np.ix_(idx_arr, np.flatnonzero(m_in))] = raw_w

        if self._config.sigma_b_init > _ZERO:
            self.b[idx_arr] = rng.normal(
                loc=_ZERO,
                scale=self._config.sigma_b_init,
                size=idx_arr.size,
            ).astype(np.float64)

        self.states[idx_arr] = _STATE_MATURING
        self.tau[idx_arr] = 0
        self.error_ema[idx_arr] = self._config.error_ema_init
        self.reset_benefit_stats(idx_arr)

    def zero_incoming_columns(self, col_indices: Sequence[int] | NDArray[np.integer]) -> None:
        """Atomically zero incoming spring and trace columns (W, W0, K, U, psi, x_bar)[:, cols]."""
        cols = np.asarray(col_indices, dtype=np.int64)
        if cols.size == 0:
            return
        if cols.ndim != 1 or bool(np.any(cols < 0)) or bool(np.any(cols >= self._n_inputs)):
            raise ValueError(f"col_indices out of bounds for n_inputs={self._n_inputs}.")
        self.W[:, cols] = _ZERO
        self.W0[:, cols] = _ZERO
        self.K[:, cols] = _ZERO
        self.U[:, cols] = _ZERO
        self.psi[:, cols] = _ZERO
        self.x_bar[:, cols] = _ZERO

    def sleep_cells(self, indices: Sequence[int] | NDArray[np.integer]) -> None:
        """Zero all internal springs, working memory, and lifecycle state -> DORMANT."""
        if self._is_output:
            raise RuntimeError("Output layer cells cannot be put to sleep.")
        idx_arr = self._validate_cell_indices(indices)
        if idx_arr.size == 0:
            return
        self.W[idx_arr, :] = _ZERO
        self.W0[idx_arr, :] = _ZERO
        self.K[idx_arr, :] = _ZERO
        self.U[idx_arr, :] = _ZERO
        self.b[idx_arr] = _ZERO
        self.b0[idx_arr] = _ZERO
        self.kb[idx_arr] = _ZERO
        self.v[idx_arr] = _ZERO
        self.psi[idx_arr, :] = _ZERO
        self.x_bar[idx_arr, :] = _ZERO
        self.error_ema[idx_arr] = _ZERO
        self.tau[idx_arr] = 0
        self.states[idx_arr] = _STATE_DORMANT
        self.reset_benefit_stats(idx_arr)

    def relax(self, steps: int = 1) -> None:
        """Apply elastic relaxation to (W, b) of non-dormant cells without touching working memory or counters."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be an int >= 0, got {steps!r}.")
        if steps == 0:
            return
        non_dorm = self.non_dormant_mask()
        if not bool(np.any(non_dorm)):
            return

        cfg = self._config
        k_nd = np.clip(self.K[non_dorm], STIFFNESS_MIN, STIFFNESS_MAX)
        kb_nd = np.clip(self.kb[non_dorm], STIFFNESS_MIN, STIFFNESS_MAX)
        spring_w = cfg.eta_rel * cfg.gamma * k_nd
        spring_b = cfg.eta_rel * cfg.gamma * kb_nd
        denom_w = _UNIT + spring_w
        denom_b = _UNIT + spring_b

        w_nd = self.W[non_dorm]
        w0_nd = self.W0[non_dorm]
        b_nd = self.b[non_dorm]
        b0_nd = self.b0[non_dorm]
        for _ in range(steps):
            w_nd = (w_nd + spring_w * w0_nd) / denom_w
            b_nd = (b_nd + spring_b * b0_nd) / denom_b

        self.W[non_dorm] = w_nd
        self.b[non_dorm] = b_nd

    # -- Local Temporal Spring Update (Section 3.3) --------------------------

    def update_local(
        self,
        error: ArrayLike,
        theta: ArrayLike,
        psi_eff: NDArray[np.float64] | None = None,
        x_bar_eff: NDArray[np.float64] | None = None,
        global_error_ema: float | None = None,
        active_input_mask: NDArray[np.bool_] | None = None,
        source_maturing_mask: NDArray[np.bool_] | None = None,
        cell_update_mask: NDArray[np.bool_] | None = None,
    ) -> tuple[LayerDiagnostics, NDArray[np.int64]]:
        """Execute deterministic local temporal spring update using eligibility traces."""
        cfg = self._config
        err_arr = self._coerce_cell_vector("error", error)
        theta_arr = self._coerce_cell_vector("theta", theta)

        psi_mat = self.psi if psi_eff is None else np.asarray(psi_eff, dtype=np.float64)
        x_bar_mat = self.x_bar if x_bar_eff is None else np.asarray(x_bar_eff, dtype=np.float64)
        expected_shape = (self._n_cells, self._n_inputs)
        if psi_mat.shape != expected_shape or not bool(np.all(np.isfinite(psi_mat))):
            raise ValueError(f"psi_eff must be finite with shape {expected_shape}.")
        if x_bar_mat.shape != expected_shape or not bool(np.all(np.isfinite(x_bar_mat))):
            raise ValueError(f"x_bar_eff must be finite with shape {expected_shape}.")

        if global_error_ema is not None:
            if isinstance(global_error_ema, bool) or not isinstance(
                global_error_ema, (int, float, np.floating, np.integer)
            ):
                raise TypeError("global_error_ema must be a real float or None.")
            g_ema_val = float(global_error_ema)
            if not math.isfinite(g_ema_val) or g_ema_val < ERROR_EMA_MIN:
                raise ValueError(f"global_error_ema must be finite and >= 0, got {g_ema_val}.")
        else:
            g_ema_val = None

        m_in = self._resolve_input_mask(active_input_mask)
        self._active_input_mask = m_in.copy()
        m_in_f = m_in.astype(np.float64)
        n_act_in = int(np.sum(m_in))

        if source_maturing_mask is None:
            src_mat = np.zeros(self._n_inputs, dtype=np.bool_)
        else:
            src_mat = np.asarray(source_maturing_mask, dtype=np.bool_)
            if src_mat.ndim != 1 or src_mat.shape[0] != self._n_inputs:
                raise ValueError(
                    f"source_maturing_mask must be 1D of length {self._n_inputs}, "
                    f"got shape {src_mat.shape}."
                )

        if cell_update_mask is None:
            row_mask = np.ones(self._n_cells, dtype=np.bool_)
        else:
            row_mask = np.asarray(cell_update_mask, dtype=np.bool_)
            if row_mask.ndim != 1 or row_mask.shape[0] != self._n_cells:
                raise ValueError(
                    f"cell_update_mask must be 1D of length {self._n_cells}, "
                    f"got shape {row_mask.shape}."
                )

        update_mask = (self.states != _STATE_DORMANT) & row_mask
        graduated_indices = np.empty(0, dtype=np.int64)
        graduated_by_stiffness: list[int] = []
        graduated_by_benefit: list[int] = []
        recycled_indices = np.empty(0, dtype=np.int64)

        if bool(np.any(update_mask)):
            a = self.gates()
            f_theta = activation_forward_vec(theta_arr, cfg.activation)
            y_hat = np.where(a == GATE_CLOSED, _ZERO, a * f_theta)
            f_prime_tilde = activation_floored_deriv_vec(theta_arr, cfg.activation, cfg.eps_f)

            # Source-Maturing Boost learning rate matrix.
            cell_mat = self.states == _STATE_MATURING
            boost_matrix = cell_mat[:, None] | src_mat[None, :]
            eta_w = np.where(boost_matrix, cfg.eta_mat, cfg.eta_act)
            eta_b = np.where(cell_mat, cfg.eta_mat, cfg.eta_act)

            # Section 3.3: Eligibility-trace local predictive drive.
            drive_scale = a * err_arr * f_prime_tilde
            delta_pc_w = (
                np.clip(drive_scale[:, None] * psi_mat, -cfg.delta_max, cfg.delta_max)
                * m_in_f[None, :]
            )
            delta_pc_b = np.clip(drive_scale, -cfg.delta_max, cfg.delta_max)

            # Implicit Euler & Quartic Anchor Shield.
            k_curr = np.clip(self.K, STIFFNESS_MIN, STIFFNESS_MAX)
            kb_curr = np.clip(self.kb, STIFFNESS_MIN, STIFFNESS_MAX)

            spring_w = eta_w * cfg.gamma * k_curr
            w_next = (self.W + eta_w * delta_pc_w + spring_w * self.W0) / (_UNIT + spring_w)
            w_next[:, ~m_in] = _ZERO

            spring_b = eta_b * cfg.gamma * kb_curr
            b_next = (self.b + eta_b * delta_pc_b + spring_b * self.b0) / (_UNIT + spring_b)

            shield_w = np.power(np.maximum(_ZERO, _UNIT - k_curr), cfg.p)
            w0_next = self.W0 + cfg.beta * shield_w * (w_next - self.W0)
            w0_next[:, ~m_in] = _ZERO

            shield_b = np.power(np.maximum(_ZERO, _UNIT - kb_curr), cfg.p)
            b0_next = self.b0 + cfg.beta * shield_b * (b_next - self.b0)

            # Cell squared-error EMA and unified error gate.
            ema_curr = np.maximum(ERROR_EMA_MIN, self.error_ema)
            error_ema_next = (_UNIT - cfg.rho_e) * ema_curr + cfg.rho_e * (err_arr * err_arr)

            if self._is_output or g_ema_val is None:
                e_eff = error_ema_next
            else:
                e_eff = np.maximum(error_ema_next, g_ema_val)
            g_err = np.exp(-e_eff / (GAUSSIAN_VARIANCE_FACTOR * cfg.sigma_e * cfg.sigma_e))

            # Section 3.3: Temporal Contribution Selectivity (or zscore parity mode).
            if cfg.selectivity_mode == "contribution":
                u_next = m_in_f[None, :] * (
                    (_UNIT - cfg.rho_u) * self.U + cfg.rho_u * (np.abs(w_next) * x_bar_mat)
                )
                s_sel = np.zeros_like(u_next)
                if n_act_in > 0:
                    u_max = np.max(u_next[:, m_in], axis=1)
                    denom = np.maximum(u_max, cfg.u_scale) - cfg.u_floor + cfg.eps_z
                    s_sel[:, m_in] = np.clip(
                        (u_next[:, m_in] - cfg.u_floor) / denom[:, None],
                        _ZERO,
                        _UNIT,
                    )
            else:
                u_next = m_in_f[None, :] * (
                    (_UNIT - cfg.rho_u) * self.U + cfg.rho_u * (x_bar_mat * np.abs(y_hat)[:, None])
                )
                s_sel = np.zeros_like(u_next)
                if n_act_in == 1:
                    s_sel[:, m_in] = np.where(
                        u_next[:, m_in] > cfg.eps_z,
                        SINGLE_INPUT_SELECTIVITY_ACTIVE,
                        SINGLE_INPUT_SELECTIVITY_INACTIVE,
                    )
                elif n_act_in >= 2:
                    u_act = u_next[:, m_in]
                    mu_u = np.mean(u_act, axis=1, keepdims=True)
                    centered = u_act - mu_u
                    sigma_u = np.sqrt(np.mean(centered * centered, axis=1, keepdims=True))
                    z_scores = centered / (sigma_u + cfg.eps_z)
                    s_sel[:, m_in] = np.maximum(SELECTIVITY_FLOOR, z_scores - cfg.theta_z)

            # Alignment gates, stiffness growth, top-decile k_eff, and protected bias stiffness.
            diff_w = w_next - w0_next
            denom_a = GAUSSIAN_VARIANCE_FACTOR * cfg.sigma_a * cfg.sigma_a
            g_align_w = np.exp(-(diff_w * diff_w) / denom_a)
            diff_b = b_next - b0_next
            g_align_b = np.exp(-(diff_b * diff_b) / denom_a)

            k_next = np.clip(
                k_curr + cfg.alpha_k * (_UNIT - k_curr) * g_err[:, None] * g_align_w * s_sel,
                STIFFNESS_MIN,
                STIFFNESS_MAX,
            )
            k_next[:, ~m_in] = _ZERO

            if n_act_in > 0:
                top_m = max(1, (n_act_in + TOP_DECILE_DIVISOR - 1) // TOP_DECILE_DIVISOR)
                k_eff_next = np.mean(np.sort(k_next[:, m_in], axis=1)[:, -top_m:], axis=1)
            else:
                k_eff_next = np.zeros(self._n_cells, dtype=np.float64)

            kb_candidate = kb_curr + cfg.alpha_b * (_UNIT - kb_curr) * g_err * g_align_b
            kb_next = np.clip(
                np.maximum(kb_curr, np.minimum(k_eff_next, kb_candidate)),
                STIFFNESS_MIN,
                STIFFNESS_MAX,
            )

            # Numerical integrity guard prior to atomic commit.
            for arr in (
                w_next,
                w0_next,
                k_next,
                u_next,
                b_next,
                b0_next,
                kb_next,
                error_ema_next,
            ):
                if not bool(np.all(np.isfinite(arr[update_mask]))):
                    raise FloatingPointError("Non-finite numerical state in temporal update_local().")

            self.W[update_mask] = w_next[update_mask]
            self.W0[update_mask] = w0_next[update_mask]
            self.K[update_mask] = k_next[update_mask]
            self.U[update_mask] = u_next[update_mask]
            self.b[update_mask] = b_next[update_mask]
            self.b0[update_mask] = b0_next[update_mask]
            self.kb[update_mask] = kb_next[update_mask]
            self.error_ema[update_mask] = error_ema_next[update_mask]

            # Maturation lifecycle progression (stiffness OR Dual Welford Gate).
            mat_updated = update_mask & (self.states == _STATE_MATURING)
            if bool(np.any(mat_updated)):
                self.tau[mat_updated] += 1
                reached_indices = np.flatnonzero(mat_updated & (self.tau >= cfg.t_grace))
                if reached_indices.size > 0:
                    grad_list: list[int] = []
                    fail_list: list[int] = []
                    for idx_raw in reached_indices:
                        idx = int(idx_raw)
                        by_stiff = float(k_eff_next[idx]) >= cfg.k_min
                        n_b, mean_b, _, t_b = self.causal_benefit_t_stat(idx)
                        n_s, mean_s, _, t_s = self.zero_skill_t_stat(idx)
                        by_benefit = (
                            n_b >= MIN_WELFORD_SAMPLES
                            and mean_b >= cfg.b_min
                            and t_b >= cfg.z_benefit
                            and n_s >= MIN_WELFORD_SAMPLES
                            and mean_s >= cfg.b_min
                            and t_s >= cfg.z_benefit
                        )
                        if by_stiff or by_benefit:
                            grad_list.append(idx)
                            if by_stiff:
                                graduated_by_stiffness.append(idx)
                            if by_benefit:
                                graduated_by_benefit.append(idx)
                        else:
                            fail_list.append(idx)

                    graduated_indices = np.asarray(grad_list, dtype=np.int64)
                    recycled_indices = np.asarray(fail_list, dtype=np.int64)
                    if graduated_indices.size > 0:
                        self.states[graduated_indices] = _STATE_ACTIVE
                        self.reset_benefit_stats(graduated_indices)
                    if recycled_indices.size > 0:
                        self.sleep_cells(recycled_indices)

        k_eff_post = self.effective_stiffness(active_input_mask=m_in)
        frust_post = self.mechanical_frustration(active_input_mask=m_in)
        act_m = self.active_mask()
        mat_m = self.maturing_mask()
        dorm_m = self.dormant_mask()
        non_dorm_m = self.non_dormant_mask()

        mean_k_eff_active = float(np.mean(k_eff_post[act_m])) if bool(np.any(act_m)) else _ZERO
        mean_k_eff_nd = (
            float(np.mean(k_eff_post[non_dorm_m])) if bool(np.any(non_dorm_m)) else _ZERO
        )
        mean_frust = float(np.mean(frust_post[non_dorm_m])) if bool(np.any(non_dorm_m)) else _ZERO
        mean_ema = (
            float(np.mean(self.error_ema[non_dorm_m])) if bool(np.any(non_dorm_m)) else _ZERO
        )
        sat_frac = (
            float(np.mean(k_eff_post[act_m] >= cfg.k_sat_cell)) if bool(np.any(act_m)) else _ZERO
        )

        diag = LayerDiagnostics(
            mean_k_eff_active=mean_k_eff_active,
            mean_k_eff_non_dormant=mean_k_eff_nd,
            mean_frustration=mean_frust,
            mean_error_ema=mean_ema,
            saturation_fraction=sat_frac,
            active_count=int(np.sum(act_m)),
            maturing_count=int(np.sum(mat_m)),
            dormant_count=int(np.sum(dorm_m)),
            graduated_indices=tuple(int(i) for i in graduated_indices),
            graduated_by_stiffness=tuple(graduated_by_stiffness),
            graduated_by_benefit=tuple(graduated_by_benefit),
            recycled_indices=tuple(int(i) for i in recycled_indices),
        )
        return diag, recycled_indices

    # -- Validation helpers --------------------------------------------------

    def _coerce_input_vector(self, name: str, values: ArrayLike) -> NDArray[np.float64]:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self._n_inputs:
            raise ValueError(
                f"{name} must be a 1D vector of length {self._n_inputs}, got shape {arr.shape}."
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must contain only finite values.")
        return arr

    def _coerce_cell_vector(self, name: str, values: ArrayLike) -> NDArray[np.float64]:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self._n_cells:
            raise ValueError(
                f"{name} must be a 1D vector of length {self._n_cells}, got shape {arr.shape}."
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must contain only finite values.")
        return arr

    def _resolve_input_mask(
        self,
        active_input_mask: NDArray[np.bool_] | None,
    ) -> NDArray[np.bool_]:
        if active_input_mask is None:
            return self._active_input_mask
        mask = np.asarray(active_input_mask, dtype=np.bool_)
        if mask.ndim != 1 or mask.shape[0] != self._n_inputs:
            raise ValueError(
                f"active_input_mask must be 1D of length {self._n_inputs}, got shape {mask.shape}."
            )
        return mask

    def _validate_cell_indices(
        self,
        indices: Sequence[int] | NDArray[np.integer],
    ) -> NDArray[np.int64]:
        idx_arr = np.asarray(indices, dtype=np.int64)
        if idx_arr.ndim != 1:
            raise ValueError(f"indices must be 1D, got shape {idx_arr.shape}.")
        if idx_arr.size > 0 and (
            bool(np.any(idx_arr < 0)) or bool(np.any(idx_arr >= self._n_cells))
        ):
            raise ValueError(f"cell indices out of bounds for n_cells={self._n_cells}.")
        return idx_arr

    def _validate_single_index(self, cell_idx: int) -> int:
        if isinstance(cell_idx, bool) or not isinstance(cell_idx, (int, np.integer)):
            raise TypeError(f"cell_idx must be an int, got {type(cell_idx).__name__}.")
        idx = int(cell_idx)
        if not (0 <= idx < self._n_cells):
            raise ValueError(f"cell_idx {idx} out of bounds for n_cells={self._n_cells}.")
        return idx

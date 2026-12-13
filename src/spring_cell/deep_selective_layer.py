"""Vectorized float64 DeepSelectiveLayer implementing Coupled Selective Gate & Dual Spring Physics (v5.2.1-locked).

Strictly isolated from Levels 1, 2, 4A, 4B, and 5A. Implements Sections 3.1 - 3.4:
  - Coupled Selective Memory Gate:
      u_t = W x_t + b, alpha_t = sigmoid(G x_t + c), v_t = (1 - alpha_t) v_{t-1} + alpha_t u_t
    plus reference `use_selective_gate = False` mode locking `alpha_t = alpha_0`.
  - Exact O(1) eligibility traces (psi_W, psi_b, psi_G, psi_c) without BPTT.
  - Dual 3-state spring physics (w, w0, k, u) on BOTH content (W, b) and gate (G, c).
  - Block-Partitioned Deep Silent Wake & atomic column recycling / Hot-Plug expansion.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import (
    GAUSSIAN_VARIANCE_FACTOR,
    STIFFNESS_MAX,
    STIFFNESS_MIN,
    TOP_DECILE_DIVISOR,
)
from .deep_selective_config import (
    GATE_LOGIT_CLIP_MAX,
    GATE_LOGIT_CLIP_MIN,
    DeepSelectiveConfig,
    logit_scalar,
)
from .types import ERROR_EMA_MIN

_UNIT: float = 1.0
_ZERO: float = 0.0


def _sigmoid_clipped(z: NDArray[np.float64]) -> NDArray[np.float64]:
    clipped = np.clip(z, GATE_LOGIT_CLIP_MIN, GATE_LOGIT_CLIP_MAX)
    return _UNIT / (_UNIT + np.exp(-clipped))


def _tanh_floored_deriv(v: NDArray[np.float64], eps_f: float) -> NDArray[np.float64]:
    t = np.tanh(v)
    return np.maximum(_UNIT - t * t, eps_f)


def _tanh_exact_deriv(v: NDArray[np.float64]) -> NDArray[np.float64]:
    t = np.tanh(v)
    return _UNIT - t * t


class DeepSelectiveLayer:
    """Single hidden layer inside an Aligned Residual Column stack (`v5.2.1-locked`).

    Column lifecycle (`ACTIVE / MATURING / DORMANT`), prototypes, and Top-K routing are
    managed vertically by `DeepSelectiveNetwork` and passed into each layer as masks.
    """

    def __init__(
        self,
        n_inputs: int,
        n_columns: int,
        config: DeepSelectiveConfig,
        init_active: int,
        rng: np.random.Generator,
        is_first_layer: bool,
        active_input_mask: NDArray[np.bool_] | None = None,
    ) -> None:
        if isinstance(n_inputs, bool) or not isinstance(n_inputs, int) or n_inputs < 1:
            raise ValueError(f"n_inputs must be an int >= 1, got {n_inputs!r}.")
        if isinstance(n_columns, bool) or not isinstance(n_columns, int) or n_columns < 1:
            raise ValueError(f"n_columns must be an int >= 1, got {n_columns!r}.")
        if not isinstance(config, DeepSelectiveConfig):
            raise TypeError(f"config must be a DeepSelectiveConfig, got {type(config).__name__}.")
        if isinstance(init_active, bool) or not isinstance(init_active, int) or not (1 <= init_active <= n_columns):
            raise ValueError(f"init_active must be an int in [1, {n_columns}], got {init_active!r}.")
        if not isinstance(rng, np.random.Generator):
            raise TypeError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}.")
        if not isinstance(is_first_layer, bool):
            raise TypeError(f"is_first_layer must be a bool, got {type(is_first_layer).__name__}.")

        if active_input_mask is None:
            in_mask = np.ones(n_inputs, dtype=np.bool_)
        else:
            in_mask = np.asarray(active_input_mask, dtype=np.bool_).copy()
            if in_mask.ndim != 1 or in_mask.shape[0] != n_inputs:
                raise ValueError(
                    f"active_input_mask must be 1D of length {n_inputs}, got shape {in_mask.shape}."
                )

        self._n_inputs: int = n_inputs
        self._n_columns: int = n_columns
        self._config: DeepSelectiveConfig = config
        self._is_first_layer: bool = is_first_layer
        self._active_input_mask: NDArray[np.bool_] = in_mask

        # Cyclic gate-bias bank alpha_0 in (0, 1) and c_0 = logit(alpha_0) (Section 3.3).
        bank = config.alpha_init_bank
        bank_len = len(bank)
        self._alpha_init: NDArray[np.float64] = np.array(
            [float(bank[j % bank_len]) for j in range(n_columns)],
            dtype=np.float64,
        )
        self._c_init: NDArray[np.float64] = np.array(
            [logit_scalar(float(a0)) for a0 in self._alpha_init],
            dtype=np.float64,
        )

        # Content 3-state springs (W, W0, K_W, U_W) and protected bias (b, b0, kb)
        self.W: NDArray[np.float64] = np.zeros((n_columns, n_inputs), dtype=np.float64)
        self.W0: NDArray[np.float64] = np.zeros((n_columns, n_inputs), dtype=np.float64)
        self.K_W: NDArray[np.float64] = np.zeros((n_columns, n_inputs), dtype=np.float64)
        self.U_W: NDArray[np.float64] = np.zeros((n_columns, n_inputs), dtype=np.float64)
        self.b: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.b0: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.kb: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)

        # Selective gate 3-state springs (G, G0, K_G, U_G) and protected bias (c, c0, kc)
        self.G: NDArray[np.float64] = np.zeros((n_columns, n_inputs), dtype=np.float64)
        self.G0: NDArray[np.float64] = np.zeros((n_columns, n_inputs), dtype=np.float64)
        self.K_G: NDArray[np.float64] = np.zeros((n_columns, n_inputs), dtype=np.float64)
        self.U_G: NDArray[np.float64] = np.zeros((n_columns, n_inputs), dtype=np.float64)
        self.c: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.c0: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.kc: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)

        # Per-layer local error EMA (for non-dormant cells; bitwise 0.0 for dormant)
        self.error_ema: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.error_ema[:init_active] = config.error_ema_init

        # Temporary working memory (excluded from checkpoints; zeroed on reset_state())
        self.v: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.psi_W: NDArray[np.float64] = np.zeros((n_columns, n_inputs), dtype=np.float64)
        self.psi_b: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.psi_G: NDArray[np.float64] = np.zeros((n_columns, n_inputs), dtype=np.float64)
        self.psi_c: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.x_bar: NDArray[np.float64] = np.zeros((n_columns, n_inputs), dtype=np.float64)
        self.last_alpha: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)
        self.last_delta_gate: NDArray[np.float64] = np.zeros(n_columns, dtype=np.float64)

        # Initialize initial ACTIVE rows (Section 3.3); DORMANT rows remain bitwise 0.0.
        self._init_rows(np.arange(init_active, dtype=np.int64), in_mask, rng)

    def _effective_fan_in(self, n_act_in: int) -> int:
        """Top-K scale-invariant routed fan-in: min(n_act_in, top_k) for upper layers (l >= 2), else n_act_in."""
        if not self._is_first_layer and self._config.top_k is not None:
            return max(1, min(n_act_in, self._config.top_k))
        return max(1, n_act_in)

    def _init_rows(
        self,
        row_indices: NDArray[np.int64],
        in_mask: NDArray[np.bool_],
        rng: np.random.Generator,
    ) -> None:
        cfg = self._config
        n_rows = int(row_indices.size)
        n_act_in = int(np.sum(in_mask))
        if n_rows == 0:
            return

        if n_act_in > 0:
            if self._is_first_layer:
                std_w = cfg.g_tok
                std_g = cfg.sigma_g
            else:
                eff_fan_in = self._effective_fan_in(n_act_in)
                inv_sqrt_in = _UNIT / math.sqrt(float(eff_fan_in))
                std_w = cfg.upper_w_gain * inv_sqrt_in
                std_g = cfg.sigma_g * inv_sqrt_in

            in_cols = np.flatnonzero(in_mask)
            self.W[np.ix_(row_indices, in_cols)] = rng.normal(
                loc=_ZERO, scale=std_w, size=(n_rows, n_act_in)
            ).astype(np.float64)
            if cfg.use_selective_gate:
                self.G[np.ix_(row_indices, in_cols)] = rng.normal(
                    loc=_ZERO, scale=std_g, size=(n_rows, n_act_in)
                ).astype(np.float64)

        if cfg.sigma_b_init > _ZERO:
            self.b[row_indices] = rng.normal(
                loc=_ZERO, scale=cfg.sigma_b_init, size=n_rows
            ).astype(np.float64)

        # Gate bias c and its initial spring anchor c0 both start at logit(alpha_0) (Section 3.3).
        self.c[row_indices] = self._c_init[row_indices]
        self.c0[row_indices] = self._c_init[row_indices]

    # -- Metadata & views ----------------------------------------------------

    @property
    def n_inputs(self) -> int:
        return self._n_inputs

    @property
    def n_columns(self) -> int:
        return self._n_columns

    @property
    def is_first_layer(self) -> bool:
        return self._is_first_layer

    @property
    def alpha_init(self) -> NDArray[np.float64]:
        return self._alpha_init.copy()

    @property
    def c_init(self) -> NDArray[np.float64]:
        return self._c_init.copy()

    def set_alpha_init(self, alpha_init: NDArray[np.float64]) -> None:
        arr = np.asarray(alpha_init, dtype=np.float64).copy()
        if arr.ndim != 1 or arr.shape[0] != self._n_columns:
            raise ValueError(f"alpha_init must have shape ({self._n_columns},), got {arr.shape}.")
        self._alpha_init = arr
        self._c_init = np.array([logit_scalar(float(a0)) for a0 in arr], dtype=np.float64)

    def active_input_mask(self) -> NDArray[np.bool_]:
        return self._active_input_mask.copy()

    def set_active_input_mask(self, active_input_mask: NDArray[np.bool_]) -> None:
        mask = np.asarray(active_input_mask, dtype=np.bool_).copy()
        if mask.ndim != 1 or mask.shape[0] != self._n_inputs:
            raise ValueError(
                f"active_input_mask must be 1D of length {self._n_inputs}, got shape {mask.shape}."
            )
        self._active_input_mask = mask

    # -- Working Memory Management -------------------------------------------

    def reset_state(self) -> None:
        """Zero all temporary working memory without mutating springs or error_ema."""
        self.v.fill(_ZERO)
        self.psi_W.fill(_ZERO)
        self.psi_b.fill(_ZERO)
        self.psi_G.fill(_ZERO)
        self.psi_c.fill(_ZERO)
        self.x_bar.fill(_ZERO)
        self.last_alpha.fill(_ZERO)
        self.last_delta_gate.fill(_ZERO)

    # -- Coupled Selective Gate Forward & Peek (Sections 2 & 3.1 - 3.2) ------

    def peek_step(
        self,
        x_in: ArrayLike,
        non_dormant_mask: NDArray[np.bool_],
        g_eff: NDArray[np.float64],
        v_prev: NDArray[np.float64] | None = None,
        residual_in: NDArray[np.float64] | None = None,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Read-only forward step returning (mu_out, v_next, u, alpha, delta_gate).

        For layer 1 (`is_first_layer=True`): mu_out = g_eff * tanh(v_next).
        For layer l >= 2: mu_out = residual_in + alpha_res * g_eff * tanh(v_next).
        """
        x_arr = np.asarray(x_in, dtype=np.float64)
        v_ref = self.v if v_prev is None else v_prev
        nd = non_dormant_mask

        u_raw = self.W @ x_arr + self.b
        u = np.where(nd, u_raw, _ZERO)

        if self._config.use_selective_gate:
            gate_logit = self.G @ x_arr + self.c
            alpha_raw = _sigmoid_clipped(gate_logit)
            alpha = np.where(nd, alpha_raw, _ZERO)
            delta_gate = np.where(nd, (u - v_ref) * alpha * (_UNIT - alpha), _ZERO)
        else:
            alpha = np.where(nd, self._alpha_init, _ZERO)
            delta_gate = np.zeros(self._n_columns, dtype=np.float64)

        v_next = np.where(nd, (_UNIT - alpha) * v_ref + alpha * u, _ZERO)
        if not bool(np.all(np.isfinite(v_next))):
            raise FloatingPointError("Non-finite membrane potential v_next in DeepSelectiveLayer.")

        h_nl = np.where(g_eff == _ZERO, _ZERO, g_eff * np.tanh(v_next))
        if self._is_first_layer:
            mu_out = h_nl
        else:
            if residual_in is None:
                raise ValueError("residual_in is required for layers l >= 2.")
            mu_out = residual_in + self._config.alpha_res * h_nl

        return mu_out, v_next, u, alpha, delta_gate

    def forward_temporal(
        self,
        x_in: ArrayLike,
        non_dormant_mask: NDArray[np.bool_],
        g_eff: NDArray[np.float64],
        active_input_mask: NDArray[np.bool_],
        residual_in: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Advance clean forward working memory (v, psi_W, psi_b, psi_G, psi_c, x_bar) by one step."""
        x_arr = np.asarray(x_in, dtype=np.float64)
        v_prev = self.v

        mu_out, v_next, _, alpha, delta_gate = self.peek_step(
            x_arr,
            non_dormant_mask=non_dormant_mask,
            g_eff=g_eff,
            v_prev=v_prev,
            residual_in=residual_in,
        )

        # Exact O(1) eligibility traces (Section 3.2) for all non-dormant cells & active input columns.
        cell_in_mask = non_dormant_mask[:, None] & active_input_mask[None, :]
        decay = _UNIT - alpha
        decay_col = decay[:, None]
        alpha_col = alpha[:, None]
        x_row = x_arr[None, :]

        psi_W_next = np.where(cell_in_mask, decay_col * self.psi_W + alpha_col * x_row, _ZERO)
        psi_b_next = np.where(non_dormant_mask, decay * self.psi_b + alpha, _ZERO)
        if self._config.use_selective_gate:
            dg_col = delta_gate[:, None]
            psi_G_next = np.where(cell_in_mask, decay_col * self.psi_G + dg_col * x_row, _ZERO)
            psi_c_next = np.where(non_dormant_mask, decay * self.psi_c + delta_gate, _ZERO)
        else:
            psi_G_next = np.zeros_like(self.psi_G)
            psi_c_next = np.zeros_like(self.psi_c)

        x_bar_next = np.where(
            cell_in_mask, decay_col * self.x_bar + alpha_col * np.abs(x_row), _ZERO
        )

        if not (
            bool(np.all(np.isfinite(psi_W_next)))
            and bool(np.all(np.isfinite(psi_G_next)))
            and bool(np.all(np.isfinite(x_bar_next)))
        ):
            raise FloatingPointError("Non-finite eligibility traces in DeepSelectiveLayer.")

        self.v = v_next
        self.psi_W = psi_W_next
        self.psi_b = psi_b_next
        self.psi_G = psi_G_next
        self.psi_c = psi_c_next
        self.x_bar = x_bar_next
        self.last_alpha = alpha
        self.last_delta_gate = delta_gate
        return mu_out, v_next, alpha, delta_gate

    # -- Stiffness & Activity Queries ----------------------------------------

    def effective_stiffness_parts(
        self,
        non_dormant_mask: NDArray[np.bool_],
        active_input_mask: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return (k_eff_layer, k_eff_W, k_eff_G) per column (0.0 for dormant columns)."""
        m_in = self._active_input_mask if active_input_mask is None else active_input_mask
        n_act_in = int(np.sum(m_in))
        if n_act_in == 0:
            z = np.zeros(self._n_columns, dtype=np.float64)
            return z, z.copy(), z.copy()
        eff_fan_in = self._effective_fan_in(n_act_in)
        top_m = max(1, (eff_fan_in + TOP_DECILE_DIVISOR - 1) // TOP_DECILE_DIVISOR)
        k_eff_w = np.mean(np.sort(self.K_W[:, m_in], axis=1)[:, -top_m:], axis=1)
        k_eff_w = np.where(non_dormant_mask, k_eff_w, _ZERO)
        if self._config.use_selective_gate:
            k_eff_g = np.mean(np.sort(self.K_G[:, m_in], axis=1)[:, -top_m:], axis=1)
            k_eff_g = np.where(non_dormant_mask, k_eff_g, _ZERO)
            k_eff_layer = 0.5 * (k_eff_w + k_eff_g)
        else:
            k_eff_g = np.zeros(self._n_columns, dtype=np.float64)
            k_eff_layer = k_eff_w.copy()
        return k_eff_layer, k_eff_w, k_eff_g

    def mechanical_frustration(
        self,
        non_dormant_mask: NDArray[np.bool_],
        active_input_mask: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.float64]:
        m_in = self._active_input_mask if active_input_mask is None else active_input_mask
        n_act_in = int(np.sum(m_in))
        if n_act_in == 0:
            return np.zeros(self._n_columns, dtype=np.float64)
        f_w = np.mean(self.K_W[:, m_in] * np.abs(self.W[:, m_in] - self.W0[:, m_in]), axis=1)
        if self._config.use_selective_gate:
            f_g = np.mean(self.K_G[:, m_in] * np.abs(self.G[:, m_in] - self.G0[:, m_in]), axis=1)
            frust = 0.5 * (f_w + f_g)
        else:
            frust = f_w
        return np.where(non_dormant_mask, frust, _ZERO)

    # -- Block-Partitioned Deep Silent Wake, Sleep, Hot-Plug, Relaxation -----

    def wake_rows(
        self,
        woken_indices: NDArray[np.int64],
        active_input_mask: NDArray[np.bool_],
        rng: np.random.Generator,
    ) -> None:
        """Initialize newly woken rows (content + gate) and zero their anchors/stiffness/traces."""
        if woken_indices.size == 0:
            return
        self._active_input_mask = active_input_mask.copy()

        for mat in (
            self.W,
            self.W0,
            self.K_W,
            self.U_W,
            self.G,
            self.G0,
            self.K_G,
            self.U_G,
            self.psi_W,
            self.psi_G,
            self.x_bar,
        ):
            mat[woken_indices, :] = _ZERO
        for vec in (
            self.b,
            self.b0,
            self.kb,
            self.c,
            self.c0,
            self.kc,
            self.v,
            self.psi_b,
            self.psi_c,
            self.last_alpha,
            self.last_delta_gate,
        ):
            vec[woken_indices] = _ZERO

        self.error_ema[woken_indices] = self._config.error_ema_init
        self._init_rows(woken_indices, active_input_mask, rng)

    def zero_block_outgoing(
        self,
        existing_rows: NDArray[np.int64],
        woken_cols: NDArray[np.int64],
    ) -> None:
        """Block-Partitioned Deep Silent Wake (Section 3.4): zero [existing, woken] in layers l >= 2."""
        if existing_rows.size == 0 or woken_cols.size == 0:
            return
        grid = np.ix_(existing_rows, woken_cols)
        for mat in (
            self.W,
            self.W0,
            self.K_W,
            self.U_W,
            self.G,
            self.G0,
            self.K_G,
            self.U_G,
            self.psi_W,
            self.psi_G,
            self.x_bar,
        ):
            mat[grid] = _ZERO

    def sleep_rows(self, indices: NDArray[np.int64]) -> None:
        """Atomically zero all incoming weights, gate parameters, springs, and traces for sleeping rows."""
        if indices.size == 0:
            return
        for mat in (
            self.W,
            self.W0,
            self.K_W,
            self.U_W,
            self.G,
            self.G0,
            self.K_G,
            self.U_G,
            self.psi_W,
            self.psi_G,
            self.x_bar,
        ):
            mat[indices, :] = _ZERO
        for vec in (
            self.b,
            self.b0,
            self.kb,
            self.c,
            self.c0,
            self.kc,
            self.error_ema,
            self.v,
            self.psi_b,
            self.psi_c,
            self.last_alpha,
            self.last_delta_gate,
        ):
            vec[indices] = _ZERO

    def zero_incoming_columns(self, col_indices: Sequence[int] | NDArray[np.integer]) -> None:
        """Atomically zero incoming columns [:, cols] across content, gate, and traces (l >= 2)."""
        cols = np.asarray(col_indices, dtype=np.int64)
        if cols.size == 0:
            return
        for mat in (
            self.W,
            self.W0,
            self.K_W,
            self.U_W,
            self.G,
            self.G0,
            self.K_G,
            self.U_G,
            self.psi_W,
            self.psi_G,
            self.x_bar,
        ):
            mat[:, cols] = _ZERO

    def expand_dormant(self, num_new_columns: int) -> None:
        """Hot-Plug append `num_new_columns` bitwise-zero DORMANT rows continuing cyclic alpha_init_bank."""
        if isinstance(num_new_columns, bool) or not isinstance(num_new_columns, int) or num_new_columns <= 0:
            raise ValueError(f"num_new_columns must be an int >= 1, got {num_new_columns!r}.")

        old_h = self._n_columns
        n_in = self._n_inputs
        bank = self._config.alpha_init_bank
        bank_len = len(bank)

        new_a0 = np.array(
            [float(bank[(old_h + i) % bank_len]) for i in range(num_new_columns)],
            dtype=np.float64,
        )
        new_c0 = np.array([logit_scalar(float(a)) for a in new_a0], dtype=np.float64)
        self._alpha_init = np.concatenate([self._alpha_init, new_a0])
        self._c_init = np.concatenate([self._c_init, new_c0])

        z_mat = np.zeros((num_new_columns, n_in), dtype=np.float64)
        z_vec = np.zeros(num_new_columns, dtype=np.float64)

        self.W = np.vstack([self.W, z_mat])
        self.W0 = np.vstack([self.W0, z_mat])
        self.K_W = np.vstack([self.K_W, z_mat])
        self.U_W = np.vstack([self.U_W, z_mat])
        self.b = np.concatenate([self.b, z_vec])
        self.b0 = np.concatenate([self.b0, z_vec])
        self.kb = np.concatenate([self.kb, z_vec])

        self.G = np.vstack([self.G, z_mat])
        self.G0 = np.vstack([self.G0, z_mat])
        self.K_G = np.vstack([self.K_G, z_mat])
        self.U_G = np.vstack([self.U_G, z_mat])
        self.c = np.concatenate([self.c, z_vec])
        self.c0 = np.concatenate([self.c0, z_vec])
        self.kc = np.concatenate([self.kc, z_vec])

        self.error_ema = np.concatenate([self.error_ema, z_vec])
        self.v = np.concatenate([self.v, z_vec])
        self.psi_W = np.vstack([self.psi_W, z_mat])
        self.psi_b = np.concatenate([self.psi_b, z_vec])
        self.psi_G = np.vstack([self.psi_G, z_mat])
        self.psi_c = np.concatenate([self.psi_c, z_vec])
        self.x_bar = np.vstack([self.x_bar, z_mat])
        self.last_alpha = np.concatenate([self.last_alpha, z_vec])
        self.last_delta_gate = np.concatenate([self.last_delta_gate, z_vec])
        self._n_columns = old_h + num_new_columns

    def expand_inputs(self, num_new_inputs: int) -> None:
        """Hot-Plug append `num_new_inputs` bitwise-zero incoming columns (for layers l >= 2)."""
        if isinstance(num_new_inputs, bool) or not isinstance(num_new_inputs, int) or num_new_inputs <= 0:
            raise ValueError(f"num_new_inputs must be an int >= 1, got {num_new_inputs!r}.")

        z_cols = np.zeros((self._n_columns, num_new_inputs), dtype=np.float64)
        self.W = np.hstack([self.W, z_cols])
        self.W0 = np.hstack([self.W0, z_cols])
        self.K_W = np.hstack([self.K_W, z_cols])
        self.U_W = np.hstack([self.U_W, z_cols])
        self.G = np.hstack([self.G, z_cols])
        self.G0 = np.hstack([self.G0, z_cols])
        self.K_G = np.hstack([self.K_G, z_cols])
        self.U_G = np.hstack([self.U_G, z_cols])
        self.psi_W = np.hstack([self.psi_W, z_cols])
        self.psi_G = np.hstack([self.psi_G, z_cols])
        self.x_bar = np.hstack([self.x_bar, z_cols])
        self._active_input_mask = np.concatenate(
            [self._active_input_mask, np.zeros(num_new_inputs, dtype=np.bool_)]
        )
        self._n_inputs += num_new_inputs

    def relax(self, non_dormant_mask: NDArray[np.bool_], steps: int = 1) -> None:
        if steps <= 0 or not bool(np.any(non_dormant_mask)):
            return
        cfg = self._config
        nd = non_dormant_mask

        def _relax_pair(
            fast: NDArray[np.float64], anchor: NDArray[np.float64], stiff: NDArray[np.float64]
        ) -> NDArray[np.float64]:
            k_c = np.clip(stiff[nd], STIFFNESS_MIN, STIFFNESS_MAX)
            sp = cfg.eta_rel * cfg.gamma * k_c
            den = _UNIT + sp
            val = fast[nd]
            anc = anchor[nd]
            for _ in range(steps):
                val = (val + sp * anc) / den
            return val

        self.W[nd] = _relax_pair(self.W, self.W0, self.K_W)
        self.b[nd] = _relax_pair(self.b, self.b0, self.kb)
        if cfg.use_selective_gate:
            self.G[nd] = _relax_pair(self.G, self.G0, self.K_G)
            self.c[nd] = _relax_pair(self.c, self.c0, self.kc)

    # -- Local Dual Spring Update (Content + Gate, Section 3.3) --------------

    def update_local(
        self,
        error: NDArray[np.float64],
        v_post: NDArray[np.float64],
        non_dormant_mask: NDArray[np.bool_],
        maturing_mask: NDArray[np.bool_],
        route_mask: NDArray[np.bool_],
        g_eff: NDArray[np.float64],
        psi_W_eff: NDArray[np.float64],
        psi_b_eff: NDArray[np.float64],
        psi_G_eff: NDArray[np.float64],
        psi_c_eff: NDArray[np.float64],
        x_bar_eff: NDArray[np.float64],
        global_error_ema: float,
        active_input_mask: NDArray[np.bool_],
        routed_input_mask: NDArray[np.bool_],
        source_maturing_mask: NDArray[np.bool_],
    ) -> None:
        """Update content (W, b) and gate (G, c) springs strictly on routed non-dormant rows & columns."""
        cfg = self._config
        self._active_input_mask = active_input_mask.copy()
        update_mask = non_dormant_mask & route_mask
        if not bool(np.any(update_mask)):
            return

        m_in = active_input_mask
        m_col = m_in & routed_input_mask
        m_col_f = m_col.astype(np.float64)
        n_col_in = int(np.sum(m_col))
        n_act_in = int(np.sum(m_in))

        layer_scale = _UNIT if self._is_first_layer else cfg.alpha_res
        f_prime_tilde = _tanh_floored_deriv(v_post, cfg.eps_f)
        drive_v = layer_scale * g_eff * error * f_prime_tilde

        boost_mat = maturing_mask[:, None] | source_maturing_mask[None, :]
        eta_mat_w = np.where(boost_mat, cfg.eta_mat, cfg.eta_act)
        eta_vec_b = np.where(maturing_mask, cfg.eta_mat, cfg.eta_act)
        eta_mat_g = cfg.gate_lr_mult * eta_mat_w
        eta_vec_c = cfg.gate_lr_mult * eta_vec_b

        # Shared error EMA & stiffness error gate (global_error_ema is EMA of E_norm).
        ema_curr = np.maximum(ERROR_EMA_MIN, self.error_ema)
        error_ema_next = (_UNIT - cfg.rho_e) * ema_curr + cfg.rho_e * (error * error)
        e_eff = np.maximum(error_ema_next, float(global_error_ema))
        g_err = np.exp(-e_eff / (GAUSSIAN_VARIANCE_FACTOR * cfg.sigma_e * cfg.sigma_e))
        denom_a = GAUSSIAN_VARIANCE_FACTOR * cfg.sigma_a * cfg.sigma_a

        def _spring_update_matrix(
            w_curr: NDArray[np.float64],
            w0_curr: NDArray[np.float64],
            k_curr_raw: NDArray[np.float64],
            u_curr: NDArray[np.float64],
            psi_mat: NDArray[np.float64],
            eta_mat_use: NDArray[np.float64],
        ) -> tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]:
            delta_pc = (
                np.clip(drive_v[:, None] * psi_mat, -cfg.delta_max, cfg.delta_max)
                * m_col_f[None, :]
            )
            k_curr = np.clip(k_curr_raw, STIFFNESS_MIN, STIFFNESS_MAX)
            sp = eta_mat_use * cfg.gamma * k_curr
            w_cand = (w_curr + eta_mat_use * delta_pc + sp * w0_curr) / (_UNIT + sp)
            w_next = np.where(m_col[None, :], w_cand, w_curr)
            w_next[:, ~m_in] = _ZERO

            shield = np.power(np.maximum(_ZERO, _UNIT - k_curr), cfg.p)
            w0_cand = w0_curr + cfg.beta * shield * (w_next - w0_curr)
            w0_next = np.where(m_col[None, :], w0_cand, w0_curr)
            w0_next[:, ~m_in] = _ZERO

            u_next = u_curr.copy()
            s_sel = np.zeros_like(u_next)
            if n_col_in > 0:
                u_col = (_UNIT - cfg.rho_u) * u_curr[:, m_col] + cfg.rho_u * (
                    np.abs(w_next[:, m_col]) * x_bar_eff[:, m_col]
                )
                u_next[:, m_col] = u_col
                u_max = np.max(u_col, axis=1)
                denom = np.maximum(u_max, cfg.u_scale) - cfg.u_floor + cfg.eps_z
                s_sel[:, m_col] = np.clip((u_col - cfg.u_floor) / denom[:, None], _ZERO, _UNIT)
            u_next[:, ~m_in] = _ZERO

            diff = w_next - w0_next
            g_align = np.exp(-(diff * diff) / denom_a)
            k_cand = np.clip(
                k_curr + cfg.alpha_k * (_UNIT - k_curr) * g_err[:, None] * g_align * s_sel,
                STIFFNESS_MIN,
                STIFFNESS_MAX,
            )
            k_next = np.where(m_col[None, :], k_cand, k_curr)
            k_next[:, ~m_in] = _ZERO

            if n_act_in > 0:
                eff_fan_in = self._effective_fan_in(n_act_in)
                top_m = max(1, (eff_fan_in + TOP_DECILE_DIVISOR - 1) // TOP_DECILE_DIVISOR)
                k_eff_next = np.mean(np.sort(k_next[:, m_in], axis=1)[:, -top_m:], axis=1)
            else:
                k_eff_next = np.zeros(self._n_columns, dtype=np.float64)
            return w_next, w0_next, k_next, u_next, k_eff_next

        def _spring_update_bias(
            b_curr: NDArray[np.float64],
            b0_curr: NDArray[np.float64],
            kb_curr_raw: NDArray[np.float64],
            psi_vec: NDArray[np.float64],
            k_eff_cap: NDArray[np.float64],
            eta_vec_use: NDArray[np.float64],
        ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
            delta_b = np.clip(drive_v * psi_vec, -cfg.delta_max, cfg.delta_max)
            kb_curr = np.clip(kb_curr_raw, STIFFNESS_MIN, STIFFNESS_MAX)
            sp = eta_vec_use * cfg.gamma * kb_curr
            b_next = (b_curr + eta_vec_use * delta_b + sp * b0_curr) / (_UNIT + sp)
            shield = np.power(np.maximum(_ZERO, _UNIT - kb_curr), cfg.p)
            b0_next = b0_curr + cfg.beta * shield * (b_next - b0_curr)
            diff_b = b_next - b0_next
            g_align_b = np.exp(-(diff_b * diff_b) / denom_a)
            kb_cand = kb_curr + cfg.alpha_b * (_UNIT - kb_curr) * g_err * g_align_b
            kb_next = np.clip(
                np.maximum(kb_curr, np.minimum(k_eff_cap, kb_cand)),
                STIFFNESS_MIN,
                STIFFNESS_MAX,
            )
            return b_next, b0_next, kb_next

        # 1. Content springs (W, b) using eta_w, eta_b
        w_next, w0_next, kw_next, uw_next, k_eff_w = _spring_update_matrix(
            self.W, self.W0, self.K_W, self.U_W, psi_W_eff, eta_mat_w
        )
        b_next, b0_next, kb_next = _spring_update_bias(
            self.b, self.b0, self.kb, psi_b_eff, k_eff_w, eta_vec_b
        )

        # 2. Gate springs (G, c) using eta_gate = gate_lr_mult * eta when selective gate is enabled
        if cfg.use_selective_gate:
            g_next, g0_next, kg_next, ug_next, k_eff_g = _spring_update_matrix(
                self.G, self.G0, self.K_G, self.U_G, psi_G_eff, eta_mat_g
            )
            c_next, c0_next, kc_next = _spring_update_bias(
                self.c, self.c0, self.kc, psi_c_eff, k_eff_g, eta_vec_c
            )
        else:
            g_next, g0_next, kg_next, ug_next = self.G, self.G0, self.K_G, self.U_G
            c_next, c0_next, kc_next = self.c, self.c0, self.kc

        # Finite guard prior to atomic commit.
        for arr in (
            w_next,
            w0_next,
            kw_next,
            uw_next,
            b_next,
            b0_next,
            kb_next,
            g_next,
            g0_next,
            kg_next,
            ug_next,
            c_next,
            c0_next,
            kc_next,
            error_ema_next,
        ):
            if not bool(np.all(np.isfinite(arr[update_mask]))):
                raise FloatingPointError("Non-finite numerical state in DeepSelectiveLayer.update_local().")

        self.W[update_mask] = w_next[update_mask]
        self.W0[update_mask] = w0_next[update_mask]
        self.K_W[update_mask] = kw_next[update_mask]
        self.U_W[update_mask] = uw_next[update_mask]
        self.b[update_mask] = b_next[update_mask]
        self.b0[update_mask] = b0_next[update_mask]
        self.kb[update_mask] = kb_next[update_mask]
        self.error_ema[update_mask] = error_ema_next[update_mask]

        if cfg.use_selective_gate:
            self.G[update_mask] = g_next[update_mask]
            self.G0[update_mask] = g0_next[update_mask]
            self.K_G[update_mask] = kg_next[update_mask]
            self.U_G[update_mask] = ug_next[update_mask]
            self.c[update_mask] = c_next[update_mask]
            self.c0[update_mask] = c0_next[update_mask]
            self.kc[update_mask] = kc_next[update_mask]

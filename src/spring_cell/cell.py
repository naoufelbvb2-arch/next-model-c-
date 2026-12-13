"""Level 1 Predictive Spring Cell: pure mathematical steps and lifecycle state machine."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .activations import Activation, get_activation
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
    CellConfig,
)
from .types import (
    ACTIVITY_MIN,
    ERROR_EMA_MIN,
    BiasSpringState,
    CellState,
    LifecycleState,
    StepDiagnostics,
    SynapseSpringState,
)

_UNIT: float = 1.0
_ZERO: float = 0.0


# ---------------------------------------------------------------------------
# Pure Mathematical Update Steps (Spec Sections 3.1 - 3.8)
# ---------------------------------------------------------------------------


def compute_gate(state: CellState, tau: int, t_ramp: int) -> float:
    """Compute output/update gate a in [0, 1] per Spec Section 3.1."""
    if state is CellState.DORMANT:
        return GATE_CLOSED
    if state is CellState.ACTIVE:
        return GATE_OPEN
    return min(GATE_OPEN, float(tau + 1) / float(t_ramp))


def implicit_euler_vector(
    fast: NDArray[np.float64],
    anchor: NDArray[np.float64],
    stiffness: NDArray[np.float64],
    drive: NDArray[np.float64],
    eta: float,
    gamma: float,
) -> NDArray[np.float64]:
    """Implicit Euler spring update for synaptic stretch vector (Spec Section 3.3 / 3.4)."""
    spring_term = eta * gamma * stiffness
    return (fast + eta * drive + spring_term * anchor) / (_UNIT + spring_term)


def implicit_euler_scalar(
    fast: float,
    anchor: float,
    stiffness: float,
    drive: float,
    eta: float,
    gamma: float,
) -> float:
    """Implicit Euler spring update for scalar bias (Spec Section 3.3 / 3.4)."""
    spring_term = eta * gamma * stiffness
    return (fast + eta * drive + spring_term * anchor) / (_UNIT + spring_term)


def quartic_anchor_update_vector(
    w_next: NDArray[np.float64],
    w0: NDArray[np.float64],
    k: NDArray[np.float64],
    beta: float,
    p: float,
) -> NDArray[np.float64]:
    """Quartic-shielded mechanical anchor update for synapses (Spec Section 3.5)."""
    compliance = np.maximum(_ZERO, _UNIT - k)
    shield = np.power(compliance, p)
    return w0 + beta * shield * (w_next - w0)


def quartic_anchor_update_scalar(
    b_next: float,
    b0: float,
    kb: float,
    beta: float,
    p: float,
) -> float:
    """Quartic-shielded mechanical anchor update for protected bias (Spec Section 3.5)."""
    compliance = max(_ZERO, _UNIT - kb)
    shield = compliance**p
    return b0 + beta * shield * (b_next - b0)


def update_error_ema(error_ema: float, error: float, rho_e: float) -> float:
    """Update cell-level squared-error EMA trace E_bar_{t+1} (Spec Section 3.6)."""
    return (_UNIT - rho_e) * error_ema + rho_e * (error * error)


def compute_error_gate(error_ema: float, sigma_e: float) -> float:
    """Compute squared-error EMA stiffness gate g_err(E_bar) (Spec Section 3.6)."""
    denom = GAUSSIAN_VARIANCE_FACTOR * sigma_e * sigma_e
    return math.exp(-error_ema / denom)


def compute_alignment_gate_vector(
    w_next: NDArray[np.float64],
    w0_next: NDArray[np.float64],
    sigma_a: float,
) -> NDArray[np.float64]:
    """Compute synaptic anchor-alignment gate g_align,i (Spec Section 3.6)."""
    diff = w_next - w0_next
    denom = GAUSSIAN_VARIANCE_FACTOR * sigma_a * sigma_a
    return np.exp(-(diff * diff) / denom)


def compute_alignment_gate_scalar(b_next: float, b0_next: float, sigma_a: float) -> float:
    """Compute bias anchor-alignment gate g_align,b (Spec Section 3.6)."""
    diff = b_next - b0_next
    denom = GAUSSIAN_VARIANCE_FACTOR * sigma_a * sigma_a
    return math.exp(-(diff * diff) / denom)


def compute_selectivity_gate(
    u_next: NDArray[np.float64],
    theta_z: float,
    eps_z: float,
) -> NDArray[np.float64]:
    """Compute local Z-score selectivity gate S_sel,i (Spec Section 3.6)."""
    n_inputs = u_next.size
    if n_inputs == 1:
        val = (
            SINGLE_INPUT_SELECTIVITY_ACTIVE
            if float(u_next[0]) > eps_z
            else SINGLE_INPUT_SELECTIVITY_INACTIVE
        )
        return np.array([val], dtype=np.float64)

    mu_u = float(np.mean(u_next))
    centered = u_next - mu_u
    sigma_u = math.sqrt(float(np.mean(centered * centered)))
    z_scores = centered / (sigma_u + eps_z)
    return np.maximum(SELECTIVITY_FLOOR, z_scores - theta_z)


def compute_effective_stiffness(k: NDArray[np.float64]) -> float:
    """Compute top-decile mean effective cell stiffness k_eff (Spec Section 3.7)."""
    n_inputs = k.size
    # Exact integer ceiling of N / 10 (avoids float rounding error in ceil(0.1 * N)).
    top_m = max(1, (n_inputs + TOP_DECILE_DIVISOR - 1) // TOP_DECILE_DIVISOR)
    sorted_k = np.sort(k)
    return float(np.mean(sorted_k[-top_m:]))


def compute_mechanical_frustration(
    w: NDArray[np.float64],
    w0: NDArray[np.float64],
    k: NDArray[np.float64],
) -> float:
    """Compute read-only mechanical frustration telemetry F (Spec Section 3.8)."""
    return float(np.mean(k * np.abs(w - w0)))


# ---------------------------------------------------------------------------
# Predictive Spring Cell Unit
# ---------------------------------------------------------------------------


class PredictiveSpringCell:
    """Isolated Level 1 Predictive Spring Cell with 3-state springs and lifecycle.

    Implements the single-cell mathematical dynamics and 3-state lifecycle
    (DORMANT, MATURING, ACTIVE) in float64 precision.
    """

    def __init__(
        self,
        n_inputs: int,
        config: CellConfig | None = None,
        initial_state: CellState = CellState.DORMANT,
        activation: Activation | None = None,
    ) -> None:
        if isinstance(n_inputs, bool) or not isinstance(n_inputs, int) or n_inputs < 1:
            raise ValueError(f"n_inputs must be an int >= 1, got {n_inputs!r}.")
        if config is None:
            config = CellConfig()
        if not isinstance(config, CellConfig):
            raise TypeError(f"config must be a CellConfig, got {type(config).__name__}.")
        if not isinstance(initial_state, CellState):
            raise TypeError(
                f"initial_state must be a CellState, got {type(initial_state).__name__}."
            )
        if activation is None:
            activation = get_activation(config.activation)
        elif not isinstance(activation, Activation):
            raise TypeError(f"activation must be an Activation, got {type(activation).__name__}.")

        self._n_inputs: int = n_inputs
        self._config: CellConfig = config
        self._activation: Activation = activation
        self._synapses: SynapseSpringState = SynapseSpringState.zeros(n_inputs)
        self._bias: BiasSpringState = BiasSpringState()
        initial_error_ema = _ZERO if initial_state is CellState.DORMANT else config.error_ema_init
        self._lifecycle: LifecycleState = LifecycleState(
            state=initial_state,
            tau=0,
            error_ema=initial_error_ema,
        )

    # -- Read-only metadata & structured state views -------------------------

    @property
    def n_inputs(self) -> int:
        return self._n_inputs

    @property
    def config(self) -> CellConfig:
        return self._config

    @property
    def activation(self) -> Activation:
        return self._activation

    @property
    def synapses(self) -> SynapseSpringState:
        return self._synapses

    @property
    def bias(self) -> BiasSpringState:
        return self._bias

    @property
    def lifecycle(self) -> LifecycleState:
        return self._lifecycle

    # -- Validated convenience accessors for state tensors & scalars ---------

    @property
    def w(self) -> NDArray[np.float64]:
        return self._synapses.w

    @w.setter
    def w(self, values: ArrayLike) -> None:
        self._synapses.w = self._coerce_vector("w", values)

    @property
    def w0(self) -> NDArray[np.float64]:
        return self._synapses.w0

    @w0.setter
    def w0(self, values: ArrayLike) -> None:
        self._synapses.w0 = self._coerce_vector("w0", values)

    @property
    def k(self) -> NDArray[np.float64]:
        return self._synapses.k

    @k.setter
    def k(self, values: ArrayLike) -> None:
        arr = self._coerce_vector("k", values)
        if bool(np.any(arr < STIFFNESS_MIN)) or bool(np.any(arr > STIFFNESS_MAX)):
            raise ValueError(f"k entries must lie in [{STIFFNESS_MIN}, {STIFFNESS_MAX}].")
        self._synapses.k = arr

    @property
    def u(self) -> NDArray[np.float64]:
        return self._synapses.u

    @u.setter
    def u(self, values: ArrayLike) -> None:
        arr = self._coerce_vector("u", values)
        if bool(np.any(arr < ACTIVITY_MIN)):
            raise ValueError(f"u entries must be >= {ACTIVITY_MIN}.")
        self._synapses.u = arr

    @property
    def b(self) -> float:
        return self._bias.b

    @b.setter
    def b(self, value: float) -> None:
        self._bias.b = self._coerce_scalar("b", value)

    @property
    def b0(self) -> float:
        return self._bias.b0

    @b0.setter
    def b0(self, value: float) -> None:
        self._bias.b0 = self._coerce_scalar("b0", value)

    @property
    def kb(self) -> float:
        return self._bias.kb

    @kb.setter
    def kb(self, value: float) -> None:
        scalar = self._coerce_scalar("kb", value)
        if not (STIFFNESS_MIN <= scalar <= STIFFNESS_MAX):
            raise ValueError(f"kb must lie in [{STIFFNESS_MIN}, {STIFFNESS_MAX}], got {scalar}.")
        self._bias.kb = scalar

    @property
    def state(self) -> CellState:
        return self._lifecycle.state

    @property
    def tau(self) -> int:
        return self._lifecycle.tau

    @property
    def error_ema(self) -> float:
        return self._lifecycle.error_ema

    @error_ema.setter
    def error_ema(self, value: float) -> None:
        scalar = self._coerce_scalar("error_ema", value)
        if scalar < ERROR_EMA_MIN:
            raise ValueError(f"error_ema must be >= {ERROR_EMA_MIN}, got {scalar}.")
        self._lifecycle.error_ema = scalar

    # -- Public API Contract (Spec Section 6.2 & 6.3) ------------------------

    def gate(self) -> float:
        """Return current output/update gate value a in [0, 1]."""
        return compute_gate(
            state=self._lifecycle.state,
            tau=self._lifecycle.tau,
            t_ramp=self._config.t_ramp,
        )

    def forward(self, x: ArrayLike) -> float:
        """Compute gated prediction y_hat without mutating internal state."""
        x_arr = self._coerce_vector("x", x)
        if self._lifecycle.state is CellState.DORMANT:
            return _ZERO

        a = self.gate()
        theta = self._compute_preactivation(x_arr)
        return float(a * self._activation.forward(theta))

    def step(self, x: ArrayLike, target: float) -> StepDiagnostics:
        """Execute one full predictive learning step using target y (Spec Section 3 & 4)."""
        x_arr = self._coerce_vector("x", x)
        y_target = self._coerce_scalar("target", target)

        if self._lifecycle.state is CellState.DORMANT:
            return self._dormant_diagnostics()

        a = self.gate()
        theta = self._compute_preactivation(x_arr)
        y_hat = float(a * self._activation.forward(theta))
        error = y_target - y_hat
        return self._apply_update(x_arr=x_arr, a=a, theta=theta, y_hat=y_hat, error=error)

    def step_with_error(self, x: ArrayLike, error: float) -> StepDiagnostics:
        """Level 2 integration hook: execute one learning step using an external error signal."""
        x_arr = self._coerce_vector("x", x)
        ext_error = self._coerce_scalar("error", error)

        if self._lifecycle.state is CellState.DORMANT:
            return self._dormant_diagnostics()

        a = self.gate()
        theta = self._compute_preactivation(x_arr)
        y_hat = float(a * self._activation.forward(theta))
        return self._apply_update(x_arr=x_arr, a=a, theta=theta, y_hat=y_hat, error=ext_error)

    def wake(self, rng: np.random.Generator) -> None:
        """Transition DORMANT -> MATURING with minimal Gaussian weight initialization."""
        if not isinstance(rng, np.random.Generator):
            raise TypeError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}.")
        if self._lifecycle.state is not CellState.DORMANT:
            raise RuntimeError(
                f"wake() is only valid from DORMANT state, current state is {self._lifecycle.state.value}."
            )

        self._synapses.reset_zero()
        self._synapses.w = rng.normal(
            loc=_ZERO,
            scale=self._config.sigma_init,
            size=self._n_inputs,
        ).astype(np.float64)
        self._bias.reset_zero()
        self._lifecycle.tau = 0
        self._lifecycle.error_ema = self._config.error_ema_init
        self._lifecycle.state = CellState.MATURING

    def sleep(self) -> None:
        """Zero all internal state tensors/scalars and transition to DORMANT."""
        self._synapses.reset_zero()
        self._bias.reset_zero()
        self._lifecycle.tau = 0
        self._lifecycle.error_ema = _ZERO
        self._lifecycle.state = CellState.DORMANT

    def relax(self, steps: int = 1) -> None:
        """Apply elastic relaxation steps (Delta_PC = 0) pulling w, b toward w0, b0."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be an int >= 0, got {steps!r}.")
        if steps == 0 or self._lifecycle.state is CellState.DORMANT:
            return

        cfg = self._config
        zero_drive = np.zeros(self._n_inputs, dtype=np.float64)
        for _ in range(steps):
            self._synapses.w = implicit_euler_vector(
                fast=self._synapses.w,
                anchor=self._synapses.w0,
                stiffness=self._synapses.k,
                drive=zero_drive,
                eta=cfg.eta_rel,
                gamma=cfg.gamma,
            )
            self._bias.b = implicit_euler_scalar(
                fast=self._bias.b,
                anchor=self._bias.b0,
                stiffness=self._bias.kb,
                drive=_ZERO,
                eta=cfg.eta_rel,
                gamma=cfg.gamma,
            )

    def effective_stiffness(self) -> float:
        """Compute top-decile mean effective cell stiffness k_eff (Spec Section 3.7)."""
        return compute_effective_stiffness(self._synapses.k)

    def mechanical_frustration(self) -> float:
        """Compute read-only mechanical frustration telemetry F (Spec Section 3.8)."""
        return compute_mechanical_frustration(
            w=self._synapses.w,
            w0=self._synapses.w0,
            k=self._synapses.k,
        )

    # -- Internal helpers ----------------------------------------------------

    def _coerce_vector(self, name: str, values: ArrayLike) -> NDArray[np.float64]:
        arr = np.array(values, dtype=np.float64, copy=True)
        if arr.ndim != 1 or arr.shape[0] != self._n_inputs:
            raise ValueError(
                f"{name} must be a 1D vector of length {self._n_inputs}, got shape {arr.shape}."
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{name} must contain only finite values.")
        return arr

    @staticmethod
    def _coerce_scalar(name: str, value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
            raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
        scalar = float(value)
        if not math.isfinite(scalar):
            raise ValueError(f"{name} must be finite, got {scalar}.")
        return scalar

    def _compute_preactivation(self, x_arr: NDArray[np.float64]) -> float:
        theta = float(np.dot(self._synapses.w, x_arr) + self._bias.b)
        if not math.isfinite(theta):
            raise FloatingPointError(f"Non-finite pre-activation encountered: theta={theta}.")
        return theta

    @staticmethod
    def _dormant_diagnostics() -> StepDiagnostics:
        return StepDiagnostics(
            y_hat=_ZERO,
            error=_ZERO,
            error_ema=_ZERO,
            gate=GATE_CLOSED,
            k_eff=_ZERO,
            frustration=_ZERO,
            state=CellState.DORMANT,
        )

    def _apply_update(
        self,
        x_arr: NDArray[np.float64],
        a: float,
        theta: float,
        y_hat: float,
        error: float,
    ) -> StepDiagnostics:
        """Execute deterministic update sequence 3.2 -> 3.3 -> 3.5 -> 3.6 -> 3.7 -> 4.1."""
        cfg = self._config
        syn = self._synapses
        bias = self._bias

        # Validate internal invariants before computing updates (guards direct mutation).
        k_curr = np.clip(syn.k, STIFFNESS_MIN, STIFFNESS_MAX)
        kb_curr = min(STIFFNESS_MAX, max(STIFFNESS_MIN, bias.kb))

        # Section 3.2: Floored derivative and clipped local predictive drive.
        f_prime_tilde = self._activation.floored_derivative(theta, cfg.eps_f)
        drive_scale = a * error * f_prime_tilde
        delta_pc_w = np.clip(drive_scale * x_arr, -cfg.delta_max, cfg.delta_max)
        delta_pc_b = float(np.clip(drive_scale, -cfg.delta_max, cfg.delta_max))

        # Section 3.3: Implicit Euler fast stretch update.
        eta_eff = cfg.eta_mat if self._lifecycle.state is CellState.MATURING else cfg.eta_act
        w_next = implicit_euler_vector(
            fast=syn.w,
            anchor=syn.w0,
            stiffness=k_curr,
            drive=delta_pc_w,
            eta=eta_eff,
            gamma=cfg.gamma,
        )
        b_next = implicit_euler_scalar(
            fast=bias.b,
            anchor=bias.b0,
            stiffness=kb_curr,
            drive=delta_pc_b,
            eta=eta_eff,
            gamma=cfg.gamma,
        )

        # Section 3.5: Quartic-shielded anchor update (uses k(t), kb(t) and w(t+1), b(t+1)).
        w0_next = quartic_anchor_update_vector(
            w_next=w_next,
            w0=syn.w0,
            k=k_curr,
            beta=cfg.beta,
            p=cfg.p,
        )
        b0_next = quartic_anchor_update_scalar(
            b_next=b_next,
            b0=bias.b0,
            kb=kb_curr,
            beta=cfg.beta,
            p=cfg.p,
        )

        # Section 3.6: Activity EMA trace, squared-error EMA, and three-gate stiffness growth.
        u_next = (_UNIT - cfg.rho_u) * syn.u + cfg.rho_u * np.abs(x_arr * y_hat)
        error_ema_curr = max(ERROR_EMA_MIN, self._lifecycle.error_ema)
        error_ema_next = update_error_ema(
            error_ema=error_ema_curr,
            error=error,
            rho_e=cfg.rho_e,
        )
        g_err = compute_error_gate(error_ema=error_ema_next, sigma_e=cfg.sigma_e)
        g_align_w = compute_alignment_gate_vector(w_next=w_next, w0_next=w0_next, sigma_a=cfg.sigma_a)
        g_align_b = compute_alignment_gate_scalar(b_next=b_next, b0_next=b0_next, sigma_a=cfg.sigma_a)
        s_sel = compute_selectivity_gate(u_next=u_next, theta_z=cfg.theta_z, eps_z=cfg.eps_z)

        k_next = np.clip(
            k_curr + cfg.alpha_k * (_UNIT - k_curr) * g_err * g_align_w * s_sel,
            STIFFNESS_MIN,
            STIFFNESS_MAX,
        )

        # Section 3.7: Effective cell stiffness and monotonic protected bias stiffness.
        k_eff_next = compute_effective_stiffness(k_next)
        kb_candidate = kb_curr + cfg.alpha_b * (_UNIT - kb_curr) * g_err * g_align_b
        kb_next = float(
            np.clip(
                max(kb_curr, min(k_eff_next, kb_candidate)),
                STIFFNESS_MIN,
                STIFFNESS_MAX,
            )
        )

        # Numerical integrity check before committing state.
        if not (
            bool(np.all(np.isfinite(w_next)))
            and bool(np.all(np.isfinite(w0_next)))
            and bool(np.all(np.isfinite(k_next)))
            and bool(np.all(np.isfinite(u_next)))
            and math.isfinite(b_next)
            and math.isfinite(b0_next)
            and math.isfinite(kb_next)
            and math.isfinite(error_ema_next)
        ):
            raise FloatingPointError("Non-finite numerical state encountered during cell update.")

        # Commit next state atomically.
        syn.w = w_next
        syn.w0 = w0_next
        syn.k = k_next
        syn.u = u_next
        bias.b = b_next
        bias.b0 = b0_next
        bias.kb = kb_next
        self._lifecycle.error_ema = error_ema_next

        # Section 4.1: Lifecycle state machine progression (MATURING only).
        if self._lifecycle.state is CellState.MATURING:
            self._lifecycle.tau += 1
            if self._lifecycle.tau >= cfg.t_grace:
                if k_eff_next >= cfg.k_min:
                    self._lifecycle.state = CellState.ACTIVE
                else:
                    self.sleep()

        return StepDiagnostics(
            y_hat=y_hat,
            error=error,
            error_ema=self._lifecycle.error_ema,
            gate=a,
            k_eff=self.effective_stiffness(),
            frustration=self.mechanical_frustration(),
            state=self._lifecycle.state,
        )

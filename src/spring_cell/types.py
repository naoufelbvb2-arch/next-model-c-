"""Explicit state structures and diagnostic types for the Predictive Spring Cell."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

STIFFNESS_MIN: float = 0.0
STIFFNESS_MAX: float = 1.0
ACTIVITY_MIN: float = 0.0
ERROR_EMA_MIN: float = 0.0


def _validate_finite_float(name: str, value: float) -> float:
    """Validate that a scalar value is a finite real float (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite, got {scalar}.")
    return scalar


def _validate_non_negative_int(name: str, value: int) -> int:
    """Validate that a counter is a non-negative integer (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}.")
    return value


def _validate_float64_vector(name: str, array: NDArray[np.float64]) -> NDArray[np.float64]:
    """Validate that a state tensor is a finite 1D float64 NumPy array."""
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(array).__name__}.")
    if array.dtype != np.float64:
        raise TypeError(f"{name} must have dtype float64, got {array.dtype}.")
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {array.shape}.")
    if array.size < 1:
        raise ValueError(f"{name} must have length >= 1, got {array.size}.")
    if not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{name} must contain only finite values.")
    return array


class CellState(Enum):
    """Three-state operational lifecycle of a Predictive Spring Cell."""

    DORMANT = "DORMANT"
    MATURING = "MATURING"
    ACTIVE = "ACTIVE"


@dataclass
class SynapseSpringState:
    """3-state elastic spring arrays plus activity EMA trace for input synapses.

    Attributes:
        w: Fast elastic stretch vector, shape (N,), dtype float64.
        w0: Mechanical anchor (long-term memory) vector, shape (N,), dtype float64.
        k: Adaptive stiffness vector in [0, 1]^N, shape (N,), dtype float64.
        u: Activity EMA trace in [0, inf)^N, shape (N,), dtype float64.
    """

    w: NDArray[np.float64]
    w0: NDArray[np.float64]
    k: NDArray[np.float64]
    u: NDArray[np.float64]

    def __post_init__(self) -> None:
        self.w = _validate_float64_vector("w", self.w)
        self.w0 = _validate_float64_vector("w0", self.w0)
        self.k = _validate_float64_vector("k", self.k)
        self.u = _validate_float64_vector("u", self.u)

        expected_shape = self.w.shape
        if self.w0.shape != expected_shape or self.k.shape != expected_shape or self.u.shape != expected_shape:
            raise ValueError(
                "All synapse state vectors must share identical shape, got "
                f"w={self.w.shape}, w0={self.w0.shape}, k={self.k.shape}, u={self.u.shape}."
            )
        if bool(np.any(self.k < STIFFNESS_MIN)) or bool(np.any(self.k > STIFFNESS_MAX)):
            raise ValueError(f"k entries must lie in [{STIFFNESS_MIN}, {STIFFNESS_MAX}].")
        if bool(np.any(self.u < ACTIVITY_MIN)):
            raise ValueError(f"u entries must be >= {ACTIVITY_MIN}.")

    @classmethod
    def zeros(cls, n_inputs: int) -> SynapseSpringState:
        """Construct a zero-initialized float64 synapse state for n_inputs."""
        if isinstance(n_inputs, bool) or not isinstance(n_inputs, int) or n_inputs < 1:
            raise ValueError(f"n_inputs must be an int >= 1, got {n_inputs!r}.")
        return cls(
            w=np.zeros(n_inputs, dtype=np.float64),
            w0=np.zeros(n_inputs, dtype=np.float64),
            k=np.zeros(n_inputs, dtype=np.float64),
            u=np.zeros(n_inputs, dtype=np.float64),
        )

    def reset_zero(self) -> None:
        """Zero all synaptic vectors in-place."""
        self.w.fill(0.0)
        self.w0.fill(0.0)
        self.k.fill(0.0)
        self.u.fill(0.0)


@dataclass
class BiasSpringState:
    """Protected 3-state elastic spring for the scalar bias term.

    Attributes:
        b: Fast elastic bias.
        b0: Mechanical bias anchor.
        kb: Bias stiffness in [0, 1].
    """

    b: float = 0.0
    b0: float = 0.0
    kb: float = 0.0

    def __post_init__(self) -> None:
        self.b = _validate_finite_float("b", self.b)
        self.b0 = _validate_finite_float("b0", self.b0)
        self.kb = _validate_finite_float("kb", self.kb)
        if not (STIFFNESS_MIN <= self.kb <= STIFFNESS_MAX):
            raise ValueError(f"kb must lie in [{STIFFNESS_MIN}, {STIFFNESS_MAX}], got {self.kb}.")

    def reset_zero(self) -> None:
        """Zero all bias spring components."""
        self.b = 0.0
        self.b0 = 0.0
        self.kb = 0.0


@dataclass
class LifecycleState:
    """Operational lifecycle state, maturation counter, and squared-error EMA.

    Attributes:
        state: Current cell state (DORMANT, MATURING, or ACTIVE).
        tau: Number of maturation steps completed since wake().
        error_ema: Tracked cell-level squared-error EMA trace (>= 0.0).
    """

    state: CellState = CellState.DORMANT
    tau: int = 0
    error_ema: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.state, CellState):
            raise TypeError(f"state must be a CellState, got {type(self.state).__name__}.")
        self.tau = _validate_non_negative_int("tau", self.tau)
        self.error_ema = _validate_finite_float("error_ema", self.error_ema)
        if self.error_ema < ERROR_EMA_MIN:
            raise ValueError(f"error_ema must be >= {ERROR_EMA_MIN}, got {self.error_ema}.")


@dataclass(frozen=True)
class StepDiagnostics:
    """Immutable telemetry record returned by each cell learning step.

    Attributes:
        y_hat: Gated forward prediction produced before weight updates.
        error: Local prediction error used for this step (0.0 when DORMANT).
        error_ema: Post-step squared-error EMA trace (0.0 when DORMANT).
        gate: Gate value a in [0, 1] active during this step.
        k_eff: Post-step effective cell stiffness (top-decile mean).
        frustration: Post-step mechanical frustration telemetry F.
        state: Post-step lifecycle state of the cell.
    """

    y_hat: float
    error: float
    error_ema: float
    gate: float
    k_eff: float
    frustration: float
    state: CellState

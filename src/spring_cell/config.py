"""Validated immutable configuration and named constants for Predictive Spring Cell."""

from __future__ import annotations

import math
from dataclasses import dataclass

# Named mathematical & architectural constants (zero magic numbers in core logic).
GATE_CLOSED: float = 0.0
GATE_OPEN: float = 1.0
STIFFNESS_MIN: float = 0.0
STIFFNESS_MAX: float = 1.0
SELECTIVITY_FLOOR: float = 0.0
SINGLE_INPUT_SELECTIVITY_ACTIVE: float = 1.0
SINGLE_INPUT_SELECTIVITY_INACTIVE: float = 0.0
TOP_DECILE_DIVISOR: int = 10
GAUSSIAN_VARIANCE_FACTOR: float = 2.0

# Exact rational bound for T_ramp <= floor(0.15 * T_grace) = (3 * T_grace) // 20.
MAX_RAMP_GRACE_NUMERATOR: int = 3
MAX_RAMP_GRACE_DENOMINATOR: int = 20

# Spec Section 5 hyperparameter validation ranges.
ETA_ACT_MIN_EXCL: float = 0.0
ETA_ACT_MAX_INCL: float = 0.5
ETA_MAT_MAX_INCL: float = 0.5
ETA_REL_MIN_EXCL: float = 0.0
ETA_REL_MAX_INCL: float = 1.0
GAMMA_MIN_INCL: float = 5.0
GAMMA_MAX_INCL: float = 200.0
BETA_MIN_EXCL: float = 0.0
BETA_MAX_INCL: float = 0.2
SHIELD_POWER_MIN_INCL: float = 2.0
SHIELD_POWER_MAX_INCL: float = 6.0
ALPHA_K_MIN_EXCL: float = 0.0
ALPHA_K_MAX_INCL: float = 0.2
ALPHA_B_MIN_EXCL: float = 0.0
ALPHA_B_MAX_INCL: float = 0.2
RHO_U_MIN_EXCL: float = 0.0
RHO_U_MAX_INCL: float = 0.5
RHO_E_MIN_EXCL: float = 0.0
RHO_E_MAX_INCL: float = 1.0
ERROR_EMA_INIT_MIN_EXCL: float = 0.0
SIGMA_E_MIN_EXCL: float = 0.01
SIGMA_E_MAX_INCL: float = 1.0
SIGMA_A_MIN_EXCL: float = 0.01
SIGMA_A_MAX_INCL: float = 1.0
THETA_Z_MIN_INCL: float = 0.0
THETA_Z_MAX_INCL: float = 2.0
EPS_F_MIN_INCL: float = 0.01
EPS_F_MAX_INCL: float = 0.2
EPS_Z_MIN_EXCL: float = 0.0
EPS_Z_MAX_INCL: float = 1e-3
DELTA_MAX_MIN_EXCL: float = 0.1
DELTA_MAX_MAX_INCL: float = 5.0
T_GRACE_MIN_INCL: int = 20
T_RAMP_MIN_INCL: int = 1
K_MIN_MIN_EXCL: float = 0.05
K_MIN_MAX_INCL: float = 0.8
SIGMA_INIT_MIN_EXCL: float = 0.001
SIGMA_INIT_MAX_INCL: float = 0.2

SUPPORTED_ACTIVATION_NAMES: frozenset[str] = frozenset({"tanh", "softsign"})


def _check_real_finite(name: str, value: float) -> float:
    """Validate that a hyperparameter is a finite real number (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite, got {scalar}.")
    return scalar


def _check_int(name: str, value: int) -> int:
    """Validate that an integer hyperparameter is an int (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    return value


def _check_open_closed(name: str, value: float, low_excl: float, high_incl: float) -> None:
    """Assert low_excl < value <= high_incl."""
    scalar = _check_real_finite(name, value)
    if not (low_excl < scalar <= high_incl):
        raise ValueError(f"{name} must be in ({low_excl}, {high_incl}], got {scalar}.")


def _check_closed_closed(name: str, value: float, low_incl: float, high_incl: float) -> None:
    """Assert low_incl <= value <= high_incl."""
    scalar = _check_real_finite(name, value)
    if not (low_incl <= scalar <= high_incl):
        raise ValueError(f"{name} must be in [{low_incl}, {high_incl}], got {scalar}.")


def _check_open_positive(name: str, value: float, low_excl: float) -> None:
    """Assert low_excl < value < inf."""
    scalar = _check_real_finite(name, value)
    if not (scalar > low_excl):
        raise ValueError(f"{name} must be > {low_excl}, got {scalar}.")


@dataclass(frozen=True)
class CellConfig:
    """Immutable validated hyperparameters for a Level 1 Predictive Spring Cell.

    All defaults and validation bounds follow Section 4.2 and Section 5 of the
    Level 1 Predictive Spring Cell specification (v1.1.0-locked).
    """

    eta_act: float = 0.05
    eta_mat: float = 0.10
    eta_rel: float = 0.10
    gamma: float = 25.0
    beta: float = 0.20
    p: float = 4.0
    alpha_k: float = 0.005
    alpha_b: float = 0.05
    rho_u: float = 0.05
    rho_e: float = 0.06
    error_ema_init: float = 0.50
    sigma_e: float = 0.08
    sigma_a: float = 0.10
    theta_z: float = 0.25
    eps_f: float = 0.05
    eps_z: float = 1e-6
    delta_max: float = 1.0
    t_grace: int = 200
    t_ramp: int = 20
    k_min: float = 0.20
    sigma_init: float = 0.05
    activation: str = "tanh"

    def __post_init__(self) -> None:
        _check_open_closed("eta_act", self.eta_act, ETA_ACT_MIN_EXCL, ETA_ACT_MAX_INCL)
        _check_closed_closed("eta_mat", self.eta_mat, self.eta_act, ETA_MAT_MAX_INCL)
        _check_open_closed("eta_rel", self.eta_rel, ETA_REL_MIN_EXCL, ETA_REL_MAX_INCL)
        _check_closed_closed("gamma", self.gamma, GAMMA_MIN_INCL, GAMMA_MAX_INCL)
        _check_open_closed("beta", self.beta, BETA_MIN_EXCL, BETA_MAX_INCL)
        _check_closed_closed("p", self.p, SHIELD_POWER_MIN_INCL, SHIELD_POWER_MAX_INCL)
        _check_open_closed("alpha_k", self.alpha_k, ALPHA_K_MIN_EXCL, ALPHA_K_MAX_INCL)
        _check_open_closed("alpha_b", self.alpha_b, ALPHA_B_MIN_EXCL, ALPHA_B_MAX_INCL)
        _check_open_closed("rho_u", self.rho_u, RHO_U_MIN_EXCL, RHO_U_MAX_INCL)
        _check_open_closed("rho_e", self.rho_e, RHO_E_MIN_EXCL, RHO_E_MAX_INCL)
        _check_open_positive("error_ema_init", self.error_ema_init, ERROR_EMA_INIT_MIN_EXCL)
        _check_open_closed("sigma_e", self.sigma_e, SIGMA_E_MIN_EXCL, SIGMA_E_MAX_INCL)
        _check_open_closed("sigma_a", self.sigma_a, SIGMA_A_MIN_EXCL, SIGMA_A_MAX_INCL)
        _check_closed_closed("theta_z", self.theta_z, THETA_Z_MIN_INCL, THETA_Z_MAX_INCL)
        _check_closed_closed("eps_f", self.eps_f, EPS_F_MIN_INCL, EPS_F_MAX_INCL)
        _check_open_closed("eps_z", self.eps_z, EPS_Z_MIN_EXCL, EPS_Z_MAX_INCL)
        _check_open_closed("delta_max", self.delta_max, DELTA_MAX_MIN_EXCL, DELTA_MAX_MAX_INCL)

        t_grace_val = _check_int("t_grace", self.t_grace)
        if t_grace_val < T_GRACE_MIN_INCL:
            raise ValueError(f"t_grace must be >= {T_GRACE_MIN_INCL}, got {t_grace_val}.")

        t_ramp_val = _check_int("t_ramp", self.t_ramp)
        max_ramp = (MAX_RAMP_GRACE_NUMERATOR * t_grace_val) // MAX_RAMP_GRACE_DENOMINATOR
        if not (T_RAMP_MIN_INCL <= t_ramp_val <= max_ramp):
            raise ValueError(
                f"t_ramp must be in [{T_RAMP_MIN_INCL}, floor(0.15 * t_grace)={max_ramp}], "
                f"got {t_ramp_val}."
            )

        _check_open_closed("k_min", self.k_min, K_MIN_MIN_EXCL, K_MIN_MAX_INCL)
        _check_open_closed("sigma_init", self.sigma_init, SIGMA_INIT_MIN_EXCL, SIGMA_INIT_MAX_INCL)

        if not isinstance(self.activation, str) or self.activation not in SUPPORTED_ACTIVATION_NAMES:
            raise ValueError(
                f"activation must be one of {sorted(SUPPORTED_ACTIVATION_NAMES)}, "
                f"got {self.activation!r}."
            )

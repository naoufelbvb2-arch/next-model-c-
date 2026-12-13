"""Validated immutable configuration for Level 2 Predictive Spring Network (v2.0.0-locked)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import (
    ALPHA_B_MAX_INCL,
    ALPHA_K_MAX_INCL,
    BETA_MAX_INCL,
    BETA_MIN_EXCL,
    DELTA_MAX_MAX_INCL,
    DELTA_MAX_MIN_EXCL,
    EPS_F_MAX_INCL,
    EPS_F_MIN_INCL,
    EPS_Z_MAX_INCL,
    EPS_Z_MIN_EXCL,
    ERROR_EMA_INIT_MIN_EXCL,
    ETA_ACT_MAX_INCL,
    ETA_ACT_MIN_EXCL,
    ETA_MAT_MAX_INCL,
    ETA_REL_MAX_INCL,
    ETA_REL_MIN_EXCL,
    GAMMA_MAX_INCL,
    K_MIN_MAX_INCL,
    K_MIN_MIN_EXCL,
    MAX_RAMP_GRACE_DENOMINATOR,
    MAX_RAMP_GRACE_NUMERATOR,
    RHO_E_MAX_INCL,
    RHO_E_MIN_EXCL,
    RHO_U_MAX_INCL,
    RHO_U_MIN_EXCL,
    SHIELD_POWER_MAX_INCL,
    SHIELD_POWER_MIN_INCL,
    SIGMA_A_MAX_INCL,
    SIGMA_A_MIN_EXCL,
    SIGMA_E_MAX_INCL,
    SIGMA_E_MIN_EXCL,
    SIGMA_INIT_MAX_INCL,
    SIGMA_INIT_MIN_EXCL,
    SUPPORTED_ACTIVATION_NAMES,
    T_GRACE_MIN_INCL,
    T_RAMP_MIN_INCL,
    THETA_Z_MAX_INCL,
    THETA_Z_MIN_INCL,
)

# Level 2 named constants & bounds (zero magic numbers in core logic).
ENERGY_DESCENT_TOL: float = 1e-12
BACKTRACK_HALVING_FACTOR: float = 0.5
STATE_CLIP_MIN: float = -1.0
STATE_CLIP_MAX: float = 1.0
HALF_FACTOR: float = 0.5
WELFORD_SE_EPS: float = 1e-12
MIN_WELFORD_SAMPLES: int = 2
B_MIN_EXCL: float = 0.0
Z_BENEFIT_MIN_INCL: float = 0.0
SIGMA_B_INIT_MIN_INCL: float = 0.0
SIGMA_B_INIT_MAX_INCL: float = 2.0

GAMMA_L2_MIN_INCL: float = 0.0
ALPHA_K_L2_MIN_INCL: float = 0.0
ALPHA_B_L2_MIN_INCL: float = 0.0

T_INFER_MIN_INCL: int = 1
ETA_MU_MIN_EXCL: float = 0.0
ETA_MU_MAX_INCL: float = 1.0
EPS_MU_MIN_EXCL: float = 0.0
EPS_MU_MAX_INCL: float = 1e-1
MAX_BACKTRACKS_MIN_INCL: int = 0
MAX_BACKTRACKS_MAX_INCL: int = 10
U_FLOOR_MIN_INCL: float = 0.0
U_SCALE_MAX_INCL: float = 5.0
THETA_WAKE_MIN_EXCL: float = 0.0
THETA_WAKE_MAX_EXCL: float = 1.0
T_CONFIRM_MIN_INCL: int = 1
K_SAT_CELL_MIN_EXCL: float = 0.0
K_SAT_CELL_MAX_INCL: float = 1.0
THETA_SAT_FRAC_MIN_EXCL: float = 0.0
THETA_SAT_FRAC_MAX_INCL: float = 1.0
DELTA_IMP_MIN_EXCL: float = 0.0
DELTA_IMP_MAX_EXCL: float = 1.0
B_WAKE_MIN_INCL: int = 1

SUPPORTED_SELECTIVITY_MODES: frozenset[str] = frozenset({"contribution", "zscore"})


def _check_real_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite, got {scalar}.")
    return scalar


def _check_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    return value


def _check_open_closed(name: str, value: float, low_excl: float, high_incl: float) -> None:
    scalar = _check_real_finite(name, value)
    if not (low_excl < scalar <= high_incl):
        raise ValueError(f"{name} must be in ({low_excl}, {high_incl}], got {scalar}.")


def _check_closed_closed(name: str, value: float, low_incl: float, high_incl: float) -> None:
    scalar = _check_real_finite(name, value)
    if not (low_incl <= scalar <= high_incl):
        raise ValueError(f"{name} must be in [{low_incl}, {high_incl}], got {scalar}.")


def _check_open_open(name: str, value: float, low_excl: float, high_excl: float) -> None:
    scalar = _check_real_finite(name, value)
    if not (low_excl < scalar < high_excl):
        raise ValueError(f"{name} must be in ({low_excl}, {high_excl}), got {scalar}.")


def _check_open_positive(name: str, value: float, low_excl: float) -> None:
    scalar = _check_real_finite(name, value)
    if not (scalar > low_excl):
        raise ValueError(f"{name} must be > {low_excl}, got {scalar}.")


def _check_closed_non_negative(name: str, value: float, low_incl: float) -> None:
    scalar = _check_real_finite(name, value)
    if not (scalar >= low_incl):
        raise ValueError(f"{name} must be >= {low_incl}, got {scalar}.")


@dataclass(frozen=True)
class NetworkConfig:
    """Immutable validated hyperparameters for Level 2 Predictive Spring Network.

    Inherits Level 1 v1.1.0-locked spring defaults and adds Level 2 v2.0.0-locked
    inference, contribution selectivity, and dormant pool controller settings.
    Note: gamma=0.0 and alpha_k=0.0 are explicitly permitted for the Unprotected PC
    ablation baseline specified in Section 7 (test_L2_09).
    """

    # Level 1 spring parameters (v1.1.0-locked defaults)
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
    sigma_e: float = 0.07
    sigma_a: float = 0.10
    theta_z: float = 0.25
    eps_f: float = 0.05
    eps_z: float = 1e-6
    delta_max: float = 1.0
    k_min: float = 0.20
    sigma_init: float = 0.05
    activation: str = "tanh"

    # Level 2 inference parameters
    t_infer: int = 15
    eta_mu: float = 0.25
    eps_mu: float = 1e-4
    max_backtracks: int = 4

    # Level 2 selectivity parameters
    selectivity_mode: str = "contribution"
    u_floor: float = 0.05
    u_scale: float = 0.15

    # Level 2 lifecycle & dormant pool controller parameters
    t_grace: int = 600
    t_ramp: int = 25
    theta_wake: float = 0.028
    t_confirm: int = 25
    k_sat_cell: float = 0.50
    theta_sat_frac: float = 0.75
    t_stagnate: int = 300
    delta_imp: float = 0.05
    b_wake: int = 3
    t_cooldown: int = 600
    b_min: float = 0.001
    z_benefit: float = 2.0
    sigma_b_init: float = 0.5
    auto_wake: bool = True

    def __post_init__(self) -> None:
        # Spring hyperparameters
        _check_open_closed("eta_act", self.eta_act, ETA_ACT_MIN_EXCL, ETA_ACT_MAX_INCL)
        _check_closed_closed("eta_mat", self.eta_mat, self.eta_act, ETA_MAT_MAX_INCL)
        _check_open_closed("eta_rel", self.eta_rel, ETA_REL_MIN_EXCL, ETA_REL_MAX_INCL)
        _check_closed_closed("gamma", self.gamma, GAMMA_L2_MIN_INCL, GAMMA_MAX_INCL)
        _check_open_closed("beta", self.beta, BETA_MIN_EXCL, BETA_MAX_INCL)
        _check_closed_closed("p", self.p, SHIELD_POWER_MIN_INCL, SHIELD_POWER_MAX_INCL)
        _check_closed_closed("alpha_k", self.alpha_k, ALPHA_K_L2_MIN_INCL, ALPHA_K_MAX_INCL)
        _check_closed_closed("alpha_b", self.alpha_b, ALPHA_B_L2_MIN_INCL, ALPHA_B_MAX_INCL)
        _check_open_closed("rho_u", self.rho_u, RHO_U_MIN_EXCL, RHO_U_MAX_INCL)
        _check_open_closed("rho_e", self.rho_e, RHO_E_MIN_EXCL, RHO_E_MAX_INCL)
        _check_open_positive("error_ema_init", self.error_ema_init, ERROR_EMA_INIT_MIN_EXCL)
        _check_open_closed("sigma_e", self.sigma_e, SIGMA_E_MIN_EXCL, SIGMA_E_MAX_INCL)
        _check_open_closed("sigma_a", self.sigma_a, SIGMA_A_MIN_EXCL, SIGMA_A_MAX_INCL)
        _check_closed_closed("theta_z", self.theta_z, THETA_Z_MIN_INCL, THETA_Z_MAX_INCL)
        _check_closed_closed("eps_f", self.eps_f, EPS_F_MIN_INCL, EPS_F_MAX_INCL)
        _check_open_closed("eps_z", self.eps_z, EPS_Z_MIN_EXCL, EPS_Z_MAX_INCL)
        _check_open_closed("delta_max", self.delta_max, DELTA_MAX_MIN_EXCL, DELTA_MAX_MAX_INCL)
        _check_open_closed("k_min", self.k_min, K_MIN_MIN_EXCL, K_MIN_MAX_INCL)
        _check_open_closed("sigma_init", self.sigma_init, SIGMA_INIT_MIN_EXCL, SIGMA_INIT_MAX_INCL)

        if not isinstance(self.activation, str) or self.activation not in SUPPORTED_ACTIVATION_NAMES:
            raise ValueError(
                f"activation must be one of {sorted(SUPPORTED_ACTIVATION_NAMES)}, "
                f"got {self.activation!r}."
            )

        # Level 2 inference hyperparameters
        t_infer_val = _check_int("t_infer", self.t_infer)
        if t_infer_val < T_INFER_MIN_INCL:
            raise ValueError(f"t_infer must be >= {T_INFER_MIN_INCL}, got {t_infer_val}.")

        _check_open_closed("eta_mu", self.eta_mu, ETA_MU_MIN_EXCL, ETA_MU_MAX_INCL)
        _check_open_closed("eps_mu", self.eps_mu, EPS_MU_MIN_EXCL, EPS_MU_MAX_INCL)

        m_bt_val = _check_int("max_backtracks", self.max_backtracks)
        if not (MAX_BACKTRACKS_MIN_INCL <= m_bt_val <= MAX_BACKTRACKS_MAX_INCL):
            raise ValueError(
                f"max_backtracks must be in [{MAX_BACKTRACKS_MIN_INCL}, {MAX_BACKTRACKS_MAX_INCL}], "
                f"got {m_bt_val}."
            )

        # Level 2 selectivity hyperparameters
        if (
            not isinstance(self.selectivity_mode, str)
            or self.selectivity_mode not in SUPPORTED_SELECTIVITY_MODES
        ):
            raise ValueError(
                f"selectivity_mode must be one of {sorted(SUPPORTED_SELECTIVITY_MODES)}, "
                f"got {self.selectivity_mode!r}."
            )

        u_floor_val = _check_real_finite("u_floor", self.u_floor)
        u_scale_val = _check_real_finite("u_scale", self.u_scale)
        if u_floor_val < U_FLOOR_MIN_INCL:
            raise ValueError(f"u_floor must be >= {U_FLOOR_MIN_INCL}, got {u_floor_val}.")
        if not (u_floor_val < u_scale_val <= U_SCALE_MAX_INCL):
            raise ValueError(
                f"u_scale must satisfy u_floor ({u_floor_val}) < u_scale <= {U_SCALE_MAX_INCL}, "
                f"got {u_scale_val}."
            )

        # Level 2 lifecycle & controller hyperparameters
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

        _check_open_open("theta_wake", self.theta_wake, THETA_WAKE_MIN_EXCL, THETA_WAKE_MAX_EXCL)

        t_confirm_val = _check_int("t_confirm", self.t_confirm)
        if t_confirm_val < T_CONFIRM_MIN_INCL:
            raise ValueError(f"t_confirm must be >= {T_CONFIRM_MIN_INCL}, got {t_confirm_val}.")

        _check_open_closed("k_sat_cell", self.k_sat_cell, K_SAT_CELL_MIN_EXCL, K_SAT_CELL_MAX_INCL)
        _check_open_closed(
            "theta_sat_frac",
            self.theta_sat_frac,
            THETA_SAT_FRAC_MIN_EXCL,
            THETA_SAT_FRAC_MAX_INCL,
        )

        t_stagnate_val = _check_int("t_stagnate", self.t_stagnate)
        if t_stagnate_val < t_confirm_val:
            raise ValueError(
                f"t_stagnate must be >= t_confirm ({t_confirm_val}), got {t_stagnate_val}."
            )

        _check_open_open("delta_imp", self.delta_imp, DELTA_IMP_MIN_EXCL, DELTA_IMP_MAX_EXCL)

        b_wake_val = _check_int("b_wake", self.b_wake)
        if b_wake_val < B_WAKE_MIN_INCL:
            raise ValueError(f"b_wake must be >= {B_WAKE_MIN_INCL}, got {b_wake_val}.")

        t_cooldown_val = _check_int("t_cooldown", self.t_cooldown)
        if t_cooldown_val < t_grace_val:
            raise ValueError(
                f"t_cooldown must be >= t_grace ({t_grace_val}), got {t_cooldown_val}."
            )

        _check_open_positive("b_min", self.b_min, B_MIN_EXCL)
        _check_closed_non_negative("z_benefit", self.z_benefit, Z_BENEFIT_MIN_INCL)
        _check_closed_closed(
            "sigma_b_init",
            self.sigma_b_init,
            SIGMA_B_INIT_MIN_INCL,
            SIGMA_B_INIT_MAX_INCL,
        )

        if not isinstance(self.auto_wake, bool):
            raise TypeError(f"auto_wake must be a bool, got {type(self.auto_wake).__name__}.")

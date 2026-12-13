"""Validated immutable configuration for Level 4B Thresholded Top-K Temporal Spring Network (v4.3.1-locked).

Strictly isolated from Level 1, Level 2, and Level 4A core files. Subclasses `TemporalConfig`
so `DormantPoolController` and all `v4.1.0-locked` hyperparameters are reused verbatim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .temporal_config import TemporalConfig

# Level 4B named constants & validation bounds (zero magic numbers in core logic).
TOP_K_MIN_INCL: int = 1
SIM_THRESHOLD_MIN_INCL: float = -1.0
SIM_THRESHOLD_MAX_EXCL: float = 1.0
LAMBDA_CTX_MIN_INCL: float = 0.0
LAMBDA_CTX_MAX_EXCL: float = 1.0
ETA_PROTO_MIN_EXCL: float = 0.0
ETA_PROTO_MAX_INCL: float = 1.0
PROTO_WARMUP_MIN_INCL: int = 0
PROTO_NORM_EPS: float = 1e-8
WARMUP_SIMILARITY_SCORE: float = 1.0
W_INIT_GAIN_MIN_EXCL: float = 0.0
W_INIT_GAIN_DEFAULT_TOPK: float = 2.0
W_INIT_GAIN_DEFAULT_DISABLED: float = 1.0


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


@dataclass(frozen=True)
class TemporalTopKConfig(TemporalConfig):
    """Immutable validated hyperparameters for Level 4B Thresholded Top-K Temporal Network (v4.3.1-locked).

    Calibrates cold-start pool/grace parameters (`top_k=12`, `b_wake=8`, `t_grace=800`,
    `t_cooldown=800`) and sparse-input hidden init gain (`w_init_gain=2.0` when `top_k is not None`,
    auto-resolving to `1.0` when `top_k is None` for exact Level 4A parity).
    """

    b_wake: int = 8
    t_grace: int = 800
    t_cooldown: int = 800
    top_k: int | None = 12
    sim_threshold: float = 0.30
    lambda_ctx: float = 0.85
    eta_proto: float = 0.05
    proto_warmup_steps: int = 20
    freeze_output_bias: bool = True
    w_init_gain: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()

        if self.top_k is not None:
            k_val = _check_int("top_k", self.top_k)
            if k_val < TOP_K_MIN_INCL:
                raise ValueError(f"top_k must be >= {TOP_K_MIN_INCL} or None, got {k_val}.")

        sim_th = _check_real_finite("sim_threshold", self.sim_threshold)
        if not (SIM_THRESHOLD_MIN_INCL <= sim_th < SIM_THRESHOLD_MAX_EXCL):
            raise ValueError(
                f"sim_threshold must be in [{SIM_THRESHOLD_MIN_INCL}, {SIM_THRESHOLD_MAX_EXCL}), "
                f"got {sim_th}."
            )

        lam_ctx = _check_real_finite("lambda_ctx", self.lambda_ctx)
        if not (LAMBDA_CTX_MIN_INCL <= lam_ctx < LAMBDA_CTX_MAX_EXCL):
            raise ValueError(
                f"lambda_ctx must be in [{LAMBDA_CTX_MIN_INCL}, {LAMBDA_CTX_MAX_EXCL}), "
                f"got {lam_ctx}."
            )

        eta_p = _check_real_finite("eta_proto", self.eta_proto)
        if not (ETA_PROTO_MIN_EXCL < eta_p <= ETA_PROTO_MAX_INCL):
            raise ValueError(
                f"eta_proto must be in ({ETA_PROTO_MIN_EXCL}, {ETA_PROTO_MAX_INCL}], got {eta_p}."
            )

        warmup = _check_int("proto_warmup_steps", self.proto_warmup_steps)
        if warmup < PROTO_WARMUP_MIN_INCL:
            raise ValueError(
                f"proto_warmup_steps must be >= {PROTO_WARMUP_MIN_INCL}, got {warmup}."
            )

        if not isinstance(self.freeze_output_bias, bool):
            raise TypeError(
                f"freeze_output_bias must be a bool, got {type(self.freeze_output_bias).__name__}."
            )

        if self.w_init_gain is None:
            resolved_gain = (
                W_INIT_GAIN_DEFAULT_TOPK if self.top_k is not None else W_INIT_GAIN_DEFAULT_DISABLED
            )
            object.__setattr__(self, "w_init_gain", resolved_gain)
        else:
            gain_val = _check_real_finite("w_init_gain", self.w_init_gain)
            if gain_val <= W_INIT_GAIN_MIN_EXCL:
                raise ValueError(
                    f"w_init_gain must be > {W_INIT_GAIN_MIN_EXCL}, got {gain_val}."
                )
            object.__setattr__(self, "w_init_gain", gain_val)

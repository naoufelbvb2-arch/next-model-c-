"""Validated immutable configuration for Level 5A Micro-Language Spring-PC (v5.0.0-locked).

Strictly isolated from Levels 1, 2, 4A, and 4B. Subclasses `TemporalTopKConfig` so all
verified `v4.3.1-locked` hyperparameters and `DormantPoolController` contracts are reused verbatim.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .temporal_topk_config import TemporalTopKConfig

# Level 5A named constants & validation bounds (zero magic numbers in core logic).
G_TOK_MIN_EXCL: float = 0.0
GAMMA_ONSET_MIN_EXCL: float = 0.0
GAMMA_ONSET_MAX_EXCL: float = 1.0
CE_EPS_MIN_EXCL: float = 0.0
CE_EPS_MAX_INCL: float = 1e-2
K_LOCKED_MIN_EXCL: float = 0.0
K_LOCKED_MAX_INCL: float = 1.0
ONSET_TRACE_CLIP_MIN: float = 0.0
ONSET_TRACE_CLIP_MAX: float = 1.0


def _check_real_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite, got {scalar}.")
    return scalar


@dataclass(frozen=True)
class LanguageSpringConfig(TemporalTopKConfig):
    """Immutable validated hyperparameters for Level 5A Micro-Language Spring-PC (`v5.0.0-locked`).

    Inherits all `v4.3.1-locked` `TemporalTopKConfig` defaults (`top_k=12`, `b_wake=8`,
    `t_grace=800`, `t_cooldown=800`, `sim_threshold=0.30`, `freeze_output_bias=True`) and adds:
      - `g_tok = 1.0`: standard deviation of first-hidden-layer one-hot input weights (no 1/sqrt(V), no 1/beta_j).
      - `gamma_onset = 0.60`: exponential onset weighting for cumulative context trace.
      - `ce_eps = 1e-12`: numerical stability epsilon for cross-entropy diagnostics.
      - `k_locked_threshold = 0.70`: stiffness threshold separating `active_locked` from `active_plastic`.
    """

    g_tok: float = 1.0
    gamma_onset: float = 0.60
    ce_eps: float = 1e-12
    k_locked_threshold: float = 0.70

    def __post_init__(self) -> None:
        super().__post_init__()

        g_tok_val = _check_real_finite("g_tok", self.g_tok)
        if g_tok_val <= G_TOK_MIN_EXCL:
            raise ValueError(f"g_tok must be > {G_TOK_MIN_EXCL}, got {g_tok_val}.")

        gamma_o = _check_real_finite("gamma_onset", self.gamma_onset)
        if not (GAMMA_ONSET_MIN_EXCL < gamma_o < GAMMA_ONSET_MAX_EXCL):
            raise ValueError(
                f"gamma_onset must be in ({GAMMA_ONSET_MIN_EXCL}, {GAMMA_ONSET_MAX_EXCL}), "
                f"got {gamma_o}."
            )

        eps_ce = _check_real_finite("ce_eps", self.ce_eps)
        if not (CE_EPS_MIN_EXCL < eps_ce <= CE_EPS_MAX_INCL):
            raise ValueError(
                f"ce_eps must be in ({CE_EPS_MIN_EXCL}, {CE_EPS_MAX_INCL}], got {eps_ce}."
            )

        k_lock = _check_real_finite("k_locked_threshold", self.k_locked_threshold)
        if not (K_LOCKED_MIN_EXCL < k_lock <= K_LOCKED_MAX_INCL):
            raise ValueError(
                f"k_locked_threshold must be in ({K_LOCKED_MIN_EXCL}, {K_LOCKED_MAX_INCL}], "
                f"got {k_lock}."
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize all configuration fields into a JSON-safe dictionary."""
        raw = asdict(self)
        raw["lambda_bank"] = [float(x) for x in self.lambda_bank]
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> LanguageSpringConfig:
        """Reconstruct a validated LanguageSpringConfig from a JSON dictionary."""
        payload = dict(data)
        if "lambda_bank" in payload and isinstance(payload["lambda_bank"], list):
            payload["lambda_bank"] = tuple(float(x) for x in payload["lambda_bank"])
        return cls(**payload)  # type: ignore[arg-type]

"""Validated immutable configuration for Level 5B Deep Selective-Gate Residual Columns (v5.2.1-locked).

Strictly isolated from Levels 1, 2, 4A, 4B, and 5A. Subclasses `LanguageSpringConfig` so
`SoftmaxVocabHead` and `DormantPoolController` are reused read-only without modification.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .language_config import LanguageSpringConfig

# Level 5B named constants & validation bounds (zero magic numbers in core logic).
DEPTH_MIN_INCL: int = 1
SIGMA_G_MIN_EXCL: float = 0.0
GATE_LR_MULT_MIN_EXCL: float = 0.0
UPPER_W_GAIN_MIN_EXCL: float = 0.0
ALPHA_BANK_MIN_EXCL: float = 0.0
ALPHA_BANK_MAX_EXCL: float = 1.0
GATE_LOGIT_CLIP_MIN: float = -30.0
GATE_LOGIT_CLIP_MAX: float = 30.0
RESIDUAL_CLIP_MARGIN: float = 2.0
DEFAULT_ALPHA_INIT_BANK: tuple[float, ...] = (0.30, 0.15, 0.08, 0.04)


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


def logit_scalar(alpha: float) -> float:
    """Compute exact log(alpha / (1 - alpha)) for alpha strictly in (0, 1)."""
    return math.log(alpha / (1.0 - alpha))


@dataclass(frozen=True)
class DeepSelectiveConfig(LanguageSpringConfig):
    """Immutable validated hyperparameters for Level 5B Deep Selective-Gate Residual Columns (`v5.2.1-locked`).

    Defaults match Sections 2 & 3 of `level5b_deep_selective_spec.md` (`v5.2.1-locked`):
      - `depth = 3` aligned residual layers (`alpha_res = 1 / sqrt(D)`)
      - `g_tok = 1.2`, `sigma_g = 0.25`, `upper_w_gain = 2.5` (Top-K scale-invariant upper `l >= 2` fan-in)
      - `gate_lr_mult = 30.0`, `eta_act = 0.12`, `eta_mat = 0.15` (local gate curvature compensation, zero BPTT)
      - `alpha_init_bank = (0.30, 0.15, 0.08, 0.04)` (horizons 3.3 -> 25 tokens)
      - `use_selective_gate = True` (`False` locks `alpha_t = alpha_0` for fixed-lambda ablation)
      - `top_k = 12`, `b_wake = 12`, `t_grace = 1600`, `t_cooldown = 1600`, `gamma_onset = 0.60`, `sim_threshold = 0.30`
    """

    depth: int = 3
    g_tok: float = 1.2
    sigma_g: float = 0.25
    gate_lr_mult: float = 30.0
    upper_w_gain: float = 2.5
    eta_act: float = 0.12
    eta_mat: float = 0.15
    alpha_init_bank: tuple[float, ...] = DEFAULT_ALPHA_INIT_BANK
    use_selective_gate: bool = True
    top_k: int | None = 12
    b_wake: int = 12
    t_grace: int = 1600
    t_cooldown: int = 1600

    def __post_init__(self) -> None:
        super().__post_init__()

        d_val = _check_int("depth", self.depth)
        if d_val < DEPTH_MIN_INCL:
            raise ValueError(f"depth must be >= {DEPTH_MIN_INCL}, got {d_val}.")

        sg = _check_real_finite("sigma_g", self.sigma_g)
        if sg <= SIGMA_G_MIN_EXCL:
            raise ValueError(f"sigma_g must be > {SIGMA_G_MIN_EXCL}, got {sg}.")

        g_mult = _check_real_finite("gate_lr_mult", self.gate_lr_mult)
        if g_mult <= GATE_LR_MULT_MIN_EXCL:
            raise ValueError(f"gate_lr_mult must be > {GATE_LR_MULT_MIN_EXCL}, got {g_mult}.")

        uw_gain = _check_real_finite("upper_w_gain", self.upper_w_gain)
        if uw_gain <= UPPER_W_GAIN_MIN_EXCL:
            raise ValueError(f"upper_w_gain must be > {UPPER_W_GAIN_MIN_EXCL}, got {uw_gain}.")

        if not isinstance(self.use_selective_gate, bool):
            raise TypeError(
                f"use_selective_gate must be a bool, got {type(self.use_selective_gate).__name__}."
            )

        if not isinstance(self.alpha_init_bank, tuple) or len(self.alpha_init_bank) < 1:
            raise ValueError(
                f"alpha_init_bank must be a non-empty tuple of floats in (0, 1), got {self.alpha_init_bank!r}."
            )
        cleaned_bank: list[float] = []
        for idx, raw_a in enumerate(self.alpha_init_bank):
            a_val = _check_real_finite(f"alpha_init_bank[{idx}]", raw_a)
            if not (ALPHA_BANK_MIN_EXCL < a_val < ALPHA_BANK_MAX_EXCL):
                raise ValueError(
                    f"alpha_init_bank[{idx}] must be strictly in "
                    f"({ALPHA_BANK_MIN_EXCL}, {ALPHA_BANK_MAX_EXCL}), got {a_val}."
                )
            cleaned_bank.append(a_val)
        object.__setattr__(self, "alpha_init_bank", tuple(cleaned_bank))

    @property
    def alpha_res(self) -> float:
        """Residual stream scaling factor 1 / sqrt(D)."""
        return 1.0 / math.sqrt(float(self.depth))

    def to_dict(self) -> dict[str, object]:
        """Serialize all configuration fields into a JSON-safe dictionary."""
        raw = asdict(self)
        raw["lambda_bank"] = [float(x) for x in self.lambda_bank]
        raw["alpha_init_bank"] = [float(x) for x in self.alpha_init_bank]
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> DeepSelectiveConfig:
        """Reconstruct a validated DeepSelectiveConfig from a JSON dictionary."""
        payload = dict(data)
        if "lambda_bank" in payload and isinstance(payload["lambda_bank"], list):
            payload["lambda_bank"] = tuple(float(x) for x in payload["lambda_bank"])
        if "alpha_init_bank" in payload and isinstance(payload["alpha_init_bank"], list):
            payload["alpha_init_bank"] = tuple(float(x) for x in payload["alpha_init_bank"])
        return cls(**payload)  # type: ignore[arg-type]

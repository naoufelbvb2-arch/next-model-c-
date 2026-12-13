"""Validated immutable configuration for Level 4A Temporal Predictive Spring Network (v4.0.0-locked).

Strictly isolated from Level 1 / Level 2 core files. Subclasses `NetworkConfig` so
`DormantPoolController` and all `v2.5.0-locked` hyperparameters are reused verbatim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .network_config import NetworkConfig

# Level 4A named constants & bounds (zero magic numbers in core logic).
DEFAULT_LAMBDA_BANK: tuple[float, ...] = (0.00, 0.60, 0.85, -0.80)
LAMBDA_MIN_EXCL: float = -1.0
LAMBDA_MAX_EXCL: float = 1.0


def _check_lambda_entry(idx: int, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"lambda_bank[{idx}] must be a real number, got {type(value).__name__}."
        )
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"lambda_bank[{idx}] must be finite, got {scalar}.")
    if not (LAMBDA_MIN_EXCL < scalar < LAMBDA_MAX_EXCL):
        raise ValueError(
            f"lambda_bank[{idx}] must be strictly in ({LAMBDA_MIN_EXCL}, {LAMBDA_MAX_EXCL}), "
            f"got {scalar}."
        )
    return scalar


@dataclass(frozen=True)
class TemporalConfig(NetworkConfig):
    """Immutable validated hyperparameters for Level 4A Temporal Predictive Spring Network.

    Inherits all `v2.5.0-locked` `NetworkConfig` defaults unchanged and adds the cyclic
    LRU membrane retention bank `lambda_bank`.
    """

    lambda_bank: tuple[float, ...] = DEFAULT_LAMBDA_BANK

    def __post_init__(self) -> None:
        super().__post_init__()

        if not isinstance(self.lambda_bank, tuple):
            raise TypeError(
                f"lambda_bank must be a tuple of floats, got {type(self.lambda_bank).__name__}."
            )
        if len(self.lambda_bank) < 1:
            raise ValueError("lambda_bank must contain at least one retention factor.")
        for idx, entry in enumerate(self.lambda_bank):
            _check_lambda_entry(idx, entry)

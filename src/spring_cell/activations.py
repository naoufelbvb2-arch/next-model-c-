"""Pluggable activation functions with derivative floor support."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

_DERIVATIVE_MIN_NONNEG: float = 0.0
_UNIT: float = 1.0


class Activation(ABC):
    """Abstract interface for scalar cell activations with derivative flooring."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical lowercase name of the activation function."""

    @abstractmethod
    def forward(self, theta: float) -> float:
        """Evaluate f(theta) in float64."""

    @abstractmethod
    def derivative(self, theta: float) -> float:
        """Evaluate exact analytical derivative f'(theta) in float64."""

    def floored_derivative(self, theta: float, eps_f: float) -> float:
        """Evaluate floored derivative max(f'(theta), eps_f) for update rules."""
        if not math.isfinite(theta):
            raise ValueError(f"theta must be finite, got {theta}.")
        if not math.isfinite(eps_f) or eps_f <= 0.0:
            raise ValueError(f"eps_f must be finite and > 0, got {eps_f}.")
        return max(self.derivative(theta), float(eps_f))


class TanhActivation(Activation):
    """Hyperbolic tangent activation: f(theta) = tanh(theta)."""

    @property
    def name(self) -> str:
        return "tanh"

    def forward(self, theta: float) -> float:
        if not math.isfinite(theta):
            raise ValueError(f"theta must be finite, got {theta}.")
        return math.tanh(theta)

    def derivative(self, theta: float) -> float:
        if not math.isfinite(theta):
            raise ValueError(f"theta must be finite, got {theta}.")
        t = math.tanh(theta)
        return max(_DERIVATIVE_MIN_NONNEG, _UNIT - t * t)


class SoftsignActivation(Activation):
    """Softsign activation: f(theta) = theta / (1 + |theta|)."""

    @property
    def name(self) -> str:
        return "softsign"

    def forward(self, theta: float) -> float:
        if not math.isfinite(theta):
            raise ValueError(f"theta must be finite, got {theta}.")
        return theta / (_UNIT + abs(theta))

    def derivative(self, theta: float) -> float:
        if not math.isfinite(theta):
            raise ValueError(f"theta must be finite, got {theta}.")
        # Compute (1 / (1 + |theta|))^2 instead of 1 / (1 + |theta|)^2 to avoid overflow.
        inv_denom = _UNIT / (_UNIT + abs(theta))
        return inv_denom * inv_denom


SUPPORTED_ACTIVATIONS: dict[str, type[Activation]] = {
    "tanh": TanhActivation,
    "softsign": SoftsignActivation,
}


def get_activation(name: str) -> Activation:
    """Instantiate a built-in activation by canonical name."""
    if name not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation {name!r}; expected one of {sorted(SUPPORTED_ACTIVATIONS)}."
        )
    return SUPPORTED_ACTIVATIONS[name]()

"""Explicit diagnostic and telemetry dataclasses for Level 2 Predictive Spring Network."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class WakeEvent:
    """Immutable record emitted whenever dormant cells are awakened in a hidden layer."""

    layer_idx: int
    cell_indices: tuple[int, ...]
    trigger: str
    output_error_ema: float
    saturation_fraction: float


@dataclass(frozen=True)
class LayerDiagnostics:
    """Immutable post-update telemetry for a single PredictiveSpringLayer."""

    mean_k_eff_active: float
    mean_k_eff_non_dormant: float
    mean_frustration: float
    mean_error_ema: float
    saturation_fraction: float
    active_count: int
    maturing_count: int
    dormant_count: int
    graduated_indices: tuple[int, ...]
    graduated_by_stiffness: tuple[int, ...]
    graduated_by_benefit: tuple[int, ...]
    recycled_indices: tuple[int, ...]


@dataclass(frozen=True)
class NetworkStepDiagnostics:
    """Immutable telemetry record returned by PredictiveSpringNetwork.step()."""

    y_pred: NDArray[np.float64]
    output_error: NDArray[np.float64]
    forward_mse: float
    output_error_ema: float
    initial_energy: float
    final_energy: float
    energy_trace: tuple[float, ...]
    inference_steps: int
    backtracks: int
    layer_diagnostics: tuple[LayerDiagnostics, ...]
    wake_event: WakeEvent | None
    active_counts: tuple[int, ...]
    maturing_counts: tuple[int, ...]
    dormant_counts: tuple[int, ...]

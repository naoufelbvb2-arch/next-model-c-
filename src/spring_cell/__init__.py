"""Predictive Spring Cell (Level 1) & Predictive Spring Network (Level 2) public interface."""

from .activations import Activation, SoftsignActivation, TanhActivation, get_activation
from .cell import (
    PredictiveSpringCell,
    compute_alignment_gate_scalar,
    compute_alignment_gate_vector,
    compute_effective_stiffness,
    compute_error_gate,
    compute_gate,
    compute_mechanical_frustration,
    compute_selectivity_gate,
    implicit_euler_scalar,
    implicit_euler_vector,
    quartic_anchor_update_scalar,
    quartic_anchor_update_vector,
    update_error_ema,
)
from .config import CellConfig
from .controller import DormantPoolController
from .layer import (
    PredictiveSpringLayer,
    activation_exact_deriv_vec,
    activation_floored_deriv_vec,
    activation_forward_vec,
)
from .network import PredictiveSpringNetwork
from .network_config import NetworkConfig
from .network_types import LayerDiagnostics, NetworkStepDiagnostics, WakeEvent
from .types import (
    BiasSpringState,
    CellState,
    LifecycleState,
    StepDiagnostics,
    SynapseSpringState,
)

__all__ = [
    # Level 1
    "Activation",
    "BiasSpringState",
    "CellConfig",
    "CellState",
    "LifecycleState",
    "PredictiveSpringCell",
    "SoftsignActivation",
    "StepDiagnostics",
    "SynapseSpringState",
    "TanhActivation",
    "compute_alignment_gate_scalar",
    "compute_alignment_gate_vector",
    "compute_effective_stiffness",
    "compute_error_gate",
    "compute_gate",
    "compute_mechanical_frustration",
    "compute_selectivity_gate",
    "get_activation",
    "implicit_euler_scalar",
    "implicit_euler_vector",
    "quartic_anchor_update_scalar",
    "quartic_anchor_update_vector",
    "update_error_ema",
    # Level 2
    "DormantPoolController",
    "LayerDiagnostics",
    "NetworkConfig",
    "NetworkStepDiagnostics",
    "PredictiveSpringLayer",
    "PredictiveSpringNetwork",
    "WakeEvent",
    "activation_exact_deriv_vec",
    "activation_floored_deriv_vec",
    "activation_forward_vec",
]

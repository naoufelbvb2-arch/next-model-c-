"""Flat, standalone immutable configuration for Level 6A Scalable Spring-PC (v6.0.0-locked).

Zero inheritance from Levels 1-5C and zero unused legacy fields. Every parameter declared
here is consumed by the Level 6A runtime (`Hourglass`, `Gated-Delta`, `Spring-MoE`, `Gauss-Seidel PC`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

V6_SCHEMA_VERSION: str = "6.0.0-locked"
VALID_COMPUTE_DTYPES: tuple[str, ...] = ("float64", "float32", "bfloat16")
VALID_MASTER_DTYPES: tuple[str, ...] = ("float32", "float64")
VALID_USE_TRITON: tuple[str, ...] = ("auto", "on", "off")
VALID_SPRING_OPTIMIZERS: tuple[str, ...] = ("sgd", "factored_rms_mom")
BYTE_VOCAB_SIZE: int = 260


def resolve_torch_dtype(name: str) -> torch.dtype:
    """Resolve a canonical dtype string into a `torch.dtype`."""
    if name == "float64":
        return torch.float64
    if name == "float32":
        return torch.float32
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype {name!r}; expected one of {VALID_COMPUTE_DTYPES}.")


def _check_int(name: str, val: int, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}.")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}.")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}.")
    return val


def _check_float(
    name: str,
    val: float,
    min_excl: float | None = None,
    min_incl: float | None = None,
    max_incl: float | None = None,
    max_excl: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if min_excl is not None and not (fval > min_excl):
        raise ValueError(f"{name} must be > {min_excl}, got {fval}.")
    if min_incl is not None and not (fval >= min_incl):
        raise ValueError(f"{name} must be >= {min_incl}, got {fval}.")
    if max_incl is not None and not (fval <= max_incl):
        raise ValueError(f"{name} must be <= {max_incl}, got {fval}.")
    if max_excl is not None and not (fval < max_excl):
        raise ValueError(f"{name} must be < {max_excl}, got {fval}.")
    return fval


@dataclass(frozen=True)
class SpringV6Config:
    """Flat, validated hyperparameters for Level 6A (`v6.0.0-locked`)."""

    # Topology & Hourglass
    vocab_size: int = BYTE_VOCAB_SIZE
    d_byte: int = 128
    d_vocab_head: int = 64
    depth: int = 6
    d_model: int = 320
    n_heads: int = 5
    d_head: int = 64
    conv_kernel: int = 4
    sub_chunk_size: int = 16
    d_ff: int = 272
    n_routed_experts: int = 6
    init_active_experts: int = 4
    top_k_experts: int = 2
    sketch_dim: int = 64
    sketch_seed: int = 20266000
    sketch_weight: float = 0.70

    # Causal Surprise-Patching Hourglass
    patch_l_min: int = 2
    patch_l_max: int = 8
    entropy_kappa: float = 0.75
    entropy_delta: float = 0.35
    entropy_ema_rho: float = 0.05

    # Gauss-Seidel PC & Norm Clipping
    k_pc: int = 1
    token_grad_clip: float = 2.0
    matrix_grad_clip: float = 1.0
    rmsnorm_eps: float = 1e-6
    l2_norm_eps: float = 1e-6

    # Elastic Spring Physics
    eta: float = 0.04
    eta_mat: float = 0.06
    eta_rel: float = 0.10
    gamma: float = 25.0
    beta: float = 0.20
    shield_power: float = 4.0
    alpha_k: float = 0.015
    shared_alpha_k_mult: float = 2.0
    rho_u: float = 0.05
    u_floor: float = 0.01
    u_scale: float = 0.10
    eps_z: float = 1e-6
    rho_e: float = 0.05
    rho_e_fast: float = 0.35
    error_ema_init: float = 1.0
    sigma_e: float = 0.35
    sigma_a: float = 0.15
    protect_backbone: bool = True

    # Level 7A Opt-In Adaptive Factored-RMS Momentum Springs (defaults keep `"sgd"` bitwise identical)
    spring_optimizer: str = "sgd"
    spring_beta1: float = 0.90
    spring_beta2: float = 0.99
    spring_rms_eps: float = 1e-8
    spring_rms_clip: float = 1.0
    spring_momentum_k_damp: float = 1.0
    spring_eta_adapt_scale: float = 0.05

    # Level 7B Opt-In Hourglass v2 & Adaptive Backbone Plasticity Shield (defaults keep v7.0.0 bitwise identical)
    hourglass_v2: bool = False
    backbone_eta_mult: float = 1.0
    backbone_k_shield_power: float = 0.0

    # Level 7C Opt-In Hard-Lock, Orthogonal Wake Keys, Locked Priority & Backbone Floor (v7.1.0 bitwise identical)
    hard_lock_experts: bool = False
    ortho_wake_keys: bool = False
    router_locked_bonus: float = 0.0
    backbone_floor_mult: float = 0.01

    # Continual Sparse Spring-MoE Routing & Lifecycle
    beta_ctx: float = 0.12
    eta_proto: float = 0.08
    bal_lr: float = 0.01
    bal_clip: float = 0.25
    k_locked_threshold: float = 0.45
    z_novel: float = 0.35
    delta_err: float = 0.02
    t_ramp_steps: int = 8
    t_grace_steps: int = 32
    t_cooldown_steps: int = 24
    wake_batch_size: int = 2
    auto_wake: bool = True

    # Device & Precision
    device: str = "cpu"
    compute_dtype: str = "float32"
    master_dtype: str = "float32"
    use_triton: str = "auto"

    def __post_init__(self) -> None:
        _check_int("vocab_size", self.vocab_size, min_val=8)
        _check_int("d_byte", self.d_byte, min_val=8)
        _check_int("d_vocab_head", self.d_vocab_head, min_val=4)
        _check_int("depth", self.depth, min_val=1)
        _check_int("d_model", self.d_model, min_val=8)
        _check_int("n_heads", self.n_heads, min_val=1)
        _check_int("d_head", self.d_head, min_val=4)
        if self.n_heads * self.d_head != self.d_model:
            raise ValueError(
                f"n_heads * d_head ({self.n_heads} * {self.d_head}) must equal d_model ({self.d_model})."
            )
        _check_int("conv_kernel", self.conv_kernel, min_val=1, max_val=16)
        _check_int("sub_chunk_size", self.sub_chunk_size, min_val=1)
        _check_int("d_ff", self.d_ff, min_val=8)
        _check_int("n_routed_experts", self.n_routed_experts, min_val=1)
        _check_int("init_active_experts", self.init_active_experts, min_val=1, max_val=self.n_routed_experts)
        _check_int("top_k_experts", self.top_k_experts, min_val=1, max_val=self.n_routed_experts)
        _check_int("sketch_dim", self.sketch_dim, min_val=8)
        _check_int("sketch_seed", self.sketch_seed)
        _check_float("sketch_weight", self.sketch_weight, min_incl=0.0, max_incl=1.0)

        _check_int("patch_l_min", self.patch_l_min, min_val=1)
        _check_int("patch_l_max", self.patch_l_max, min_val=self.patch_l_min)
        _check_float("entropy_kappa", self.entropy_kappa, min_incl=-5.0, max_incl=10.0)
        _check_float("entropy_delta", self.entropy_delta, min_incl=0.0)
        _check_float("entropy_ema_rho", self.entropy_ema_rho, min_excl=0.0, max_incl=1.0)

        _check_int("k_pc", self.k_pc, min_val=1, max_val=2)
        _check_float("token_grad_clip", self.token_grad_clip, min_excl=0.0)
        _check_float("matrix_grad_clip", self.matrix_grad_clip, min_excl=0.0)
        _check_float("rmsnorm_eps", self.rmsnorm_eps, min_excl=0.0, max_incl=1e-2)
        _check_float("l2_norm_eps", self.l2_norm_eps, min_excl=0.0, max_incl=1e-2)

        _check_float("eta", self.eta, min_excl=0.0, max_incl=1.0)
        _check_float("eta_mat", self.eta_mat, min_excl=0.0, max_incl=1.0)
        _check_float("eta_rel", self.eta_rel, min_excl=0.0, max_incl=1.0)
        _check_float("gamma", self.gamma, min_incl=0.0, max_incl=200.0)
        _check_float("beta", self.beta, min_excl=0.0, max_incl=1.0)
        _check_float("shield_power", self.shield_power, min_incl=1.0, max_incl=8.0)
        _check_float("alpha_k", self.alpha_k, min_incl=0.0, max_incl=0.5)
        _check_float("shared_alpha_k_mult", self.shared_alpha_k_mult, min_excl=0.0, max_incl=10.0)
        _check_float("rho_u", self.rho_u, min_excl=0.0, max_incl=1.0)
        _check_float("u_floor", self.u_floor, min_incl=0.0)
        _check_float("u_scale", self.u_scale, min_excl=self.u_floor)
        _check_float("eps_z", self.eps_z, min_excl=0.0, max_incl=1e-2)
        _check_float("rho_e", self.rho_e, min_excl=0.0, max_incl=1.0)
        _check_float("rho_e_fast", self.rho_e_fast, min_excl=self.rho_e, max_incl=1.0)
        _check_float("error_ema_init", self.error_ema_init, min_excl=0.0)
        _check_float("sigma_e", self.sigma_e, min_excl=0.01, max_incl=2.0)
        _check_float("sigma_a", self.sigma_a, min_excl=0.01, max_incl=2.0)
        if not isinstance(self.protect_backbone, bool):
            raise TypeError(f"protect_backbone must be a bool, got {type(self.protect_backbone).__name__}.")

        if not isinstance(self.spring_optimizer, str) or self.spring_optimizer not in VALID_SPRING_OPTIMIZERS:
            raise ValueError(
                f"spring_optimizer must be one of {VALID_SPRING_OPTIMIZERS}, got {self.spring_optimizer!r}."
            )
        _check_float("spring_beta1", self.spring_beta1, min_incl=0.0, max_excl=1.0)
        _check_float("spring_beta2", self.spring_beta2, min_excl=0.0, max_excl=1.0)
        _check_float("spring_rms_eps", self.spring_rms_eps, min_excl=0.0, max_incl=1e-2)
        _check_float("spring_rms_clip", self.spring_rms_clip, min_excl=0.0)
        _check_float("spring_momentum_k_damp", self.spring_momentum_k_damp, min_incl=0.0, max_incl=1.0)
        _check_float("spring_eta_adapt_scale", self.spring_eta_adapt_scale, min_excl=0.0, max_incl=10.0)

        if not isinstance(self.hourglass_v2, bool):
            raise TypeError(f"hourglass_v2 must be a bool, got {type(self.hourglass_v2).__name__}.")
        _check_float("backbone_eta_mult", self.backbone_eta_mult, min_excl=0.0, max_incl=1.0)
        _check_float("backbone_k_shield_power", self.backbone_k_shield_power, min_incl=0.0, max_incl=8.0)

        if not isinstance(self.hard_lock_experts, bool):
            raise TypeError(f"hard_lock_experts must be a bool, got {type(self.hard_lock_experts).__name__}.")
        if not isinstance(self.ortho_wake_keys, bool):
            raise TypeError(f"ortho_wake_keys must be a bool, got {type(self.ortho_wake_keys).__name__}.")
        _check_float("router_locked_bonus", self.router_locked_bonus, min_incl=0.0, max_incl=0.5)
        _check_float("backbone_floor_mult", self.backbone_floor_mult, min_excl=0.0, max_incl=1.0)

        _check_float("beta_ctx", self.beta_ctx, min_excl=0.0, max_incl=1.0)
        _check_float("eta_proto", self.eta_proto, min_excl=0.0, max_incl=1.0)
        _check_float("bal_lr", self.bal_lr, min_incl=0.0, max_incl=1.0)
        _check_float("bal_clip", self.bal_clip, min_incl=0.0, max_incl=2.0)
        _check_float("k_locked_threshold", self.k_locked_threshold, min_excl=0.0, max_incl=1.0)
        _check_float("z_novel", self.z_novel, min_incl=0.0)
        _check_float("delta_err", self.delta_err, min_incl=0.0)
        _check_int("t_ramp_steps", self.t_ramp_steps, min_val=1)
        _check_int("t_grace_steps", self.t_grace_steps, min_val=self.t_ramp_steps)
        _check_int("t_cooldown_steps", self.t_cooldown_steps, min_val=0)
        _check_int("wake_batch_size", self.wake_batch_size, min_val=1)
        if not isinstance(self.auto_wake, bool):
            raise TypeError(f"auto_wake must be a bool, got {type(self.auto_wake).__name__}.")

        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError(f"device must be a non-empty string, got {self.device!r}.")
        try:
            dev = torch.device(self.device)
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid torch device {self.device!r}: {exc}") from exc
        if dev.type not in ("cpu", "cuda"):
            raise ValueError(f"device type must be 'cpu' or 'cuda', got {dev.type!r}.")

        if not isinstance(self.compute_dtype, str) or self.compute_dtype not in VALID_COMPUTE_DTYPES:
            raise ValueError(
                f"compute_dtype must be one of {VALID_COMPUTE_DTYPES}, got {self.compute_dtype!r}."
            )
        if not isinstance(self.master_dtype, str) or self.master_dtype not in VALID_MASTER_DTYPES:
            raise ValueError(
                f"master_dtype must be one of {VALID_MASTER_DTYPES}, got {self.master_dtype!r}."
            )
        if self.compute_dtype == "float64" and self.master_dtype != "float64":
            object.__setattr__(self, "master_dtype", "float64")
        if not isinstance(self.use_triton, str) or self.use_triton not in VALID_USE_TRITON:
            raise ValueError(
                f"use_triton must be one of {VALID_USE_TRITON}, got {self.use_triton!r}."
            )

    @property
    def alpha_res(self) -> float:
        """Residual stream scaling factor 1 / sqrt(D)."""
        return 1.0 / math.sqrt(float(self.depth))

    @property
    def d_route(self) -> int:
        """Dimension of the non-oracle sliding routing vector c_m (sketch + normalized concept)."""
        return self.sketch_dim + self.d_model

    @property
    def beta_pc(self) -> float:
        """Analytical Gauss-Seidel PC step size (1.0 for K_pc=1, 0.5 for K_pc=2)."""
        return 1.0 if self.k_pc == 1 else 0.5

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)

    @property
    def torch_compute_dtype(self) -> torch.dtype:
        return resolve_torch_dtype(self.compute_dtype)

    @property
    def torch_master_dtype(self) -> torch.dtype:
        return resolve_torch_dtype(self.master_dtype)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SpringV6Config:
        return cls(**dict(data))  # type: ignore[arg-type]

    @classmethod
    def preset_mini(
        cls,
        *,
        device: str = "cpu",
        compute_dtype: str = "float32",
        master_dtype: str | None = None,
        **overrides: object,
    ) -> SpringV6Config:
        """Compact preset for fast CPU unit, invariant, and continual verification."""
        resolved_master = (
            "float64" if compute_dtype == "float64" else ("float32" if master_dtype is None else master_dtype)
        )
        kwargs: dict[str, object] = {
            "vocab_size": BYTE_VOCAB_SIZE,
            "d_byte": 32,
            "d_vocab_head": 32,
            "depth": 2,
            "d_model": 64,
            "n_heads": 2,
            "d_head": 32,
            "conv_kernel": 4,
            "sub_chunk_size": 8,
            "d_ff": 64,
            "n_routed_experts": 4,
            "init_active_experts": 2,
            "top_k_experts": 2,
            "sketch_dim": 32,
            "device": device,
            "compute_dtype": compute_dtype,
            "master_dtype": resolved_master,
        }
        kwargs.update(overrides)
        return cls(**kwargs)  # type: ignore[arg-type]

    @classmethod
    def preset_1m(
        cls,
        *,
        device: str = "cpu",
        compute_dtype: str = "float32",
        master_dtype: str | None = None,
        **overrides: object,
    ) -> SpringV6Config:
        """~1M-parameter mid-scale preset for rapid iteration."""
        resolved_master = (
            "float64" if compute_dtype == "float64" else ("float32" if master_dtype is None else master_dtype)
        )
        kwargs: dict[str, object] = {
            "vocab_size": BYTE_VOCAB_SIZE,
            "d_byte": 64,
            "d_vocab_head": 48,
            "depth": 4,
            "d_model": 128,
            "n_heads": 4,
            "d_head": 32,
            "conv_kernel": 4,
            "sub_chunk_size": 16,
            "d_ff": 112,
            "n_routed_experts": 6,
            "init_active_experts": 4,
            "top_k_experts": 2,
            "sketch_dim": 64,
            "device": device,
            "compute_dtype": compute_dtype,
            "master_dtype": resolved_master,
        }
        kwargs.update(overrides)
        return cls(**kwargs)  # type: ignore[arg-type]

    @classmethod
    def preset_10m(
        cls,
        *,
        device: str = "cpu",
        compute_dtype: str = "float32",
        master_dtype: str | None = None,
        **overrides: object,
    ) -> SpringV6Config:
        """Canonical 10M-parameter Colab/GPU benchmark preset (~10.08M params, Softmax head < 0.2%)."""
        resolved_master = (
            "float64" if compute_dtype == "float64" else ("float32" if master_dtype is None else master_dtype)
        )
        kwargs: dict[str, object] = {
            "vocab_size": BYTE_VOCAB_SIZE,
            "d_byte": 128,
            "d_vocab_head": 64,
            "depth": 6,
            "d_model": 320,
            "n_heads": 5,
            "d_head": 64,
            "conv_kernel": 4,
            "sub_chunk_size": 16,
            "d_ff": 272,
            "n_routed_experts": 6,
            "init_active_experts": 4,
            "top_k_experts": 2,
            "sketch_dim": 64,
            "device": device,
            "compute_dtype": compute_dtype,
            "master_dtype": resolved_master,
        }
        kwargs.update(overrides)
        return cls(**kwargs)  # type: ignore[arg-type]

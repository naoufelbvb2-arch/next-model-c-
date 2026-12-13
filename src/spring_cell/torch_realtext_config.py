"""Validated immutable configuration for Level 5C Batched Zero-Autograd PyTorch Spring-PC (v5.3.2-locked).

Strictly isolated from Levels 1, 2, 4A, 4B, 5A, and 5B. Subclasses `DeepSelectiveConfig`
read-only so `DormantPoolController` is reused verbatim without modification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .deep_selective_config import DEFAULT_ALPHA_INIT_BANK, DeepSelectiveConfig

# Level 5C named constants & validation bounds (zero magic numbers in core logic).
VALID_TORCH_DTYPES: tuple[str, ...] = ("float32", "float64")
ENERGY_TOL_FLOAT64: float = 1e-12
ENERGY_TOL_FLOAT32_BASE: float = 1e-5
DEFAULT_DENSE_GAMMA_ONSET: float = 0.50
DEFAULT_EMBED_DIM: int = 64
DEFAULT_PROJ_SEED: int = 20265300


def _resolve_torch_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(f"dtype must be one of {VALID_TORCH_DTYPES}, got {name!r}.")


@dataclass(frozen=True)
class TorchRealTextConfig(DeepSelectiveConfig):
    """Immutable validated hyperparameters for Level 5C Batched PyTorch Engine (`v5.3.2-locked`).

    Calibrated for Byte-Level (`V = 264 -> d = 64`) real-text batched training:
      - `depth = 3`, `g_tok = 1.2`, `sigma_g = 0.25`, `upper_w_gain = 2.5`
      - `gate_lr_mult = 30.0`, `eta_act = 0.15`, `eta_mat = 0.18`, `sigma_e = 0.035`
      - `alpha_init_bank = (0.30, 0.15, 0.08, 0.04)`, `t_grace = 1600`, `t_cooldown = 1600`
      - `top_k = 16`, `b_wake = 16`, `gamma_onset = 0.50` (for signed dense projection)
      - `embed_dim = 64`, `proj_seed = 20265300`, `device = "cpu"`, `dtype = "float32"`
    """

    sigma_e: float = 0.035
    eta_act: float = 0.15
    eta_mat: float = 0.18
    top_k: int | None = 16
    b_wake: int = 16
    gamma_onset: float = DEFAULT_DENSE_GAMMA_ONSET
    embed_dim: int = DEFAULT_EMBED_DIM
    proj_seed: int = DEFAULT_PROJ_SEED
    device: str = "cpu"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        super().__post_init__()

        if isinstance(self.embed_dim, bool) or not isinstance(self.embed_dim, int) or self.embed_dim < 1:
            raise ValueError(f"embed_dim must be an int >= 1, got {self.embed_dim!r}.")

        if isinstance(self.proj_seed, bool) or not isinstance(self.proj_seed, int):
            raise TypeError(f"proj_seed must be an int, got {type(self.proj_seed).__name__}.")

        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError(f"device must be a non-empty device string, got {self.device!r}.")
        try:
            dev = torch.device(self.device)
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid torch device specification {self.device!r}: {exc}") from exc
        if dev.type not in ("cpu", "cuda"):
            raise ValueError(f"device type must be 'cpu' or 'cuda', got {dev.type!r}.")

        if not isinstance(self.dtype, str) or self.dtype not in VALID_TORCH_DTYPES:
            raise ValueError(f"dtype must be one of {VALID_TORCH_DTYPES}, got {self.dtype!r}.")

    @property
    def torch_device(self) -> torch.device:
        """Resolved `torch.device`."""
        return torch.device(self.device)

    @property
    def torch_dtype(self) -> torch.dtype:
        """Resolved `torch.dtype` (`torch.float32` or `torch.float64`)."""
        return _resolve_torch_dtype(self.dtype)

    def to_dict(self) -> dict[str, object]:
        """Serialize all configuration fields into a JSON-safe dictionary."""
        raw = asdict(self)
        raw["lambda_bank"] = [float(x) for x in self.lambda_bank]
        raw["alpha_init_bank"] = [float(x) for x in self.alpha_init_bank]
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> TorchRealTextConfig:
        """Reconstruct a validated `TorchRealTextConfig` from a JSON dictionary."""
        payload = dict(data)
        if "lambda_bank" in payload and isinstance(payload["lambda_bank"], list):
            payload["lambda_bank"] = tuple(float(x) for x in payload["lambda_bank"])
        if "alpha_init_bank" in payload and isinstance(payload["alpha_init_bank"], list):
            payload["alpha_init_bank"] = tuple(float(x) for x in payload["alpha_init_bank"])
        return cls(**payload)  # type: ignore[arg-type]


__all__ = [
    "DEFAULT_ALPHA_INIT_BANK",
    "DEFAULT_DENSE_GAMMA_ONSET",
    "DEFAULT_EMBED_DIM",
    "DEFAULT_PROJ_SEED",
    "ENERGY_TOL_FLOAT32_BASE",
    "ENERGY_TOL_FLOAT64",
    "TorchRealTextConfig",
    "VALID_TORCH_DTYPES",
]

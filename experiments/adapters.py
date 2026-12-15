"""Model-agnostic `BenchmarkModel` adapter, `SpringV6Adapter`, auto-precision & CUDA smoke gate (`v6.1.0-locked`)."""

from __future__ import annotations

import math
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from spring_cell.v6 import PAD_ID, ByteStreamTokenizer, SpringV6Config, SpringV6Network

from .config import ExperimentConfig

_LN2: float = math.log(2.0)


def resolve_device(device_spec: str) -> str:
    """Resolve `'auto'` to `'cuda'` when available, else `'cpu'`."""
    if device_spec == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_spec == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Config explicitly requested device='cuda', but torch.cuda.is_available() is False.")
    return device_spec


def resolve_compute_dtype(dtype_spec: str, device: str) -> str:
    """Auto-select native `bfloat16` on A100/L4 (SM >= 8.0), else `float32` on T4/CPU."""
    if dtype_spec != "auto":
        return dtype_spec
    if device.startswith("cuda") and torch.cuda.is_available():
        try:
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            native_bf16 = bool(torch.cuda.is_bf16_supported()) and torch.cuda.get_device_capability()[0] >= 8
        if native_bf16:
            return "bfloat16"
    return "float32"


class BenchmarkModel(ABC):
    """Model-agnostic interface shared by Level 6B (`SpringV6`), 6C (`Triton`), and 6D (`Dense Transformer`)."""

    @property
    @abstractmethod
    def device(self) -> torch.device: ...

    @property
    @abstractmethod
    def tokenizer(self) -> ByteStreamTokenizer: ...

    @abstractmethod
    def reset_state(self, batch_size: int) -> None: ...

    @abstractmethod
    def train_chunk(self, byte_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one zero-sync training step and return on-device `(active_bytes, closed_patches)` scalar tensors."""

    @abstractmethod
    def evaluate_bpb(self, batches: Sequence[torch.Tensor]) -> dict[str, float]: ...

    @abstractmethod
    def forward_probs(self, byte_ids: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def relax(self, steps: int) -> None: ...

    @abstractmethod
    def hot_plug_experts(self, num_new: int) -> dict[int, list[int]] | None: ...

    @abstractmethod
    def generate_text(self, prompt: str, max_new_bytes: int, temperature: float = 0.0) -> str: ...

    @abstractmethod
    def capacity_report(self) -> dict[str, Any]: ...

    @abstractmethod
    def parameter_breakdown(self) -> dict[str, Any]: ...

    @abstractmethod
    def save_checkpoint(self, path: str | Path) -> Path: ...

    @classmethod
    @abstractmethod
    def load_checkpoint(cls, path: str | Path, device: str, compute_dtype: str) -> BenchmarkModel: ...


class SpringV6Adapter(BenchmarkModel):
    """Read-only adapter wrapping `src/spring_cell/v6/SpringV6Network` (`v6.0.0-locked`)."""

    def __init__(self, network: SpringV6Network) -> None:
        self.net: SpringV6Network = network

    @classmethod
    def from_experiment_config(cls, cfg: ExperimentConfig) -> SpringV6Adapter:
        dev = resolve_device(cfg.device)
        dt = resolve_compute_dtype(cfg.compute_dtype, dev)
        preset_fn = getattr(SpringV6Config, cfg.preset)
        v6_cfg: SpringV6Config = preset_fn(device=dev, compute_dtype=dt, **cfg.model_overrides)
        return cls(SpringV6Network(config=v6_cfg, seed=cfg.seed))

    @property
    def device(self) -> torch.device:
        return self.net.device

    @property
    def tokenizer(self) -> ByteStreamTokenizer:
        return self.net.tokenizer

    def reset_state(self, batch_size: int) -> None:
        self.net.reset_state(batch_size=batch_size)

    def train_chunk(self, byte_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        res = self.net.train_chunk(byte_ids)
        return res.active_bytes, res.closed_patches

    def evaluate_bpb(self, batches: Sequence[torch.Tensor]) -> dict[str, float]:
        if not batches:
            raise ValueError("evaluate_bpb received an empty batch list.")
        total_nll = 0.0
        total_active = 0
        total_bytes = 0
        total_patches = 0
        log_vocab = math.log(float(self.net.config.vocab_size))

        prev_bs = -1
        for batch in batches:
            ids = batch.to(device=self.net.device, dtype=torch.long)
            bs = int(ids.shape[0])
            if bs != prev_bs:
                self.net.reset_state(batch_size=bs)
                prev_bs = bs
            inp = ids[:, :-1]
            tgt = ids[:, 1:]
            pm = inp == PAD_ID
            act = (~pm) & (tgt != PAD_ID)
            fwd = self.net.forward(inp, pad_mask=pm, mutate_state=True)
            lp_f64 = fwd["log_probs_f64"]
            enc_out = fwd["enc_out"]
            assert isinstance(lp_f64, torch.Tensor) and isinstance(enc_out, dict)
            safe_tgt = torch.where(act, tgt, 0)
            nll = -lp_f64.gather(2, safe_tgt.unsqueeze(-1)).squeeze(-1)
            total_nll += float((nll * act.to(torch.float64)).sum().detach().cpu().item())
            total_active += int(act.sum().detach().cpu().item())
            total_bytes += int((~pm).sum().detach().cpu().item())
            total_patches += int(enc_out["b_mask"].sum().detach().cpu().item())

        mean_ce = total_nll / max(1, total_active)
        return {
            "ce": mean_ce,
            "bpb": mean_ce / _LN2,
            "e_norm": mean_ce / log_vocab,
            "compression_ratio": float(total_bytes) / float(max(1, total_patches)),
            "bytes": float(total_bytes),
            "patches": float(total_patches),
        }

    def forward_probs(self, byte_ids: torch.Tensor) -> torch.Tensor:
        ids = byte_ids.to(device=self.net.device, dtype=torch.long)
        self.net.reset_state(batch_size=int(ids.shape[0]))
        out = self.net.forward(ids, mutate_state=False)
        probs = out["probs"]
        assert isinstance(probs, torch.Tensor)
        return probs.clone()

    def relax(self, steps: int) -> None:
        self.net.relax(steps=steps)

    def hot_plug_experts(self, num_new: int) -> dict[int, list[int]]:
        return self.net.add_dormant_experts(num_new)

    def generate_text(self, prompt: str, max_new_bytes: int, temperature: float = 0.0) -> str:
        gen_ids = self.net.generate(prompt, max_new_bytes=max_new_bytes, temperature=temperature)
        return self.net.tokenizer.decode(gen_ids)

    def capacity_report(self) -> dict[str, Any]:
        return self.net.capacity_report()

    def parameter_breakdown(self) -> dict[str, Any]:
        return self.net.parameter_breakdown()

    def save_checkpoint(self, path: str | Path) -> Path:
        return self.net.save_checkpoint(path)

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str, compute_dtype: str) -> SpringV6Adapter:
        net = SpringV6Network.load_checkpoint(path, device=device, compute_dtype=compute_dtype)
        return cls(net)


def build_model(cfg: ExperimentConfig) -> BenchmarkModel:
    """Instantiate the configured `BenchmarkModel` adapter."""
    if cfg.model_kind == "spring_v6":
        return SpringV6Adapter.from_experiment_config(cfg)
    raise ValueError(f"Unsupported model_kind: {cfg.model_kind!r}.")


def load_model_checkpoint(cfg: ExperimentConfig, path: str | Path) -> BenchmarkModel:
    """Restore a checkpoint for the configured `BenchmarkModel` on the resolved device/dtype."""
    dev = resolve_device(cfg.device)
    dt = resolve_compute_dtype(cfg.compute_dtype, dev)
    if cfg.model_kind == "spring_v6":
        return SpringV6Adapter.load_checkpoint(path, device=dev, compute_dtype=dt)
    raise ValueError(f"Unsupported model_kind: {cfg.model_kind!r}.")


def run_cuda_smoke_check(device: str = "cuda", compute_dtype: str = "auto") -> dict[str, Any]:
    """Mandatory pre-training GPU sanity gate (`CUDA -> disk -> CPU -> CUDA == 0.0`, CUDA RNG, Hot-Plug 0.0)."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return {"ran": False, "passed": True, "reason": "cuda_unavailable"}

    resolved_dt = resolve_compute_dtype(compute_dtype, device)
    cfg = SpringV6Config.preset_mini(device=device, compute_dtype=resolved_dt)
    net = SpringV6Network(cfg, seed=20266199)
    sample = torch.tensor(
        [net.tokenizer.encode("def add(x, y):\n    return x + y\n")],
        device=net.device,
        dtype=torch.long,
    )
    step_res = net.train_chunk(sample)
    bpb_val = float(step_res.bpb.detach().cpu().item())
    if not math.isfinite(bpb_val):
        raise RuntimeError(f"CUDA smoke train_chunk produced non-finite BPB: {bpb_val}")

    net.reset_state(batch_size=1)
    probs_before = net.forward(sample, mutate_state=False)["probs"].clone()
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "cuda_smoke_1.npz"
        p2 = Path(td) / "cuda_smoke_2.npz"
        net.save_checkpoint(p1)
        net_cpu = SpringV6Network.load_checkpoint(p1, device="cpu", compute_dtype=resolved_dt)
        net_cpu.save_checkpoint(p2)
        net_cuda = SpringV6Network.load_checkpoint(p2, device=device, compute_dtype=resolved_dt)
    net_cuda.reset_state(batch_size=1)
    probs_rt = net_cuda.forward(sample, mutate_state=False)["probs"].clone()
    ckpt_diff = float((probs_rt - probs_before).abs().max().detach().cpu().item())
    if ckpt_diff != 0.0:
        raise RuntimeError(f"CUDA->CPU->CUDA checkpoint parity failed: max_diff={ckpt_diff:.3e}")

    gen_ids = net_cuda.generate("def add", max_new_bytes=16, temperature=0.8)
    if len(gen_ids) != 16:
        raise RuntimeError(f"CUDA generate() returned {len(gen_ids)} bytes, expected 16.")

    net_cuda.reset_state(batch_size=1)
    p_pre_hp = net_cuda.forward(sample, mutate_state=False)["probs"].clone()
    net_cuda.add_dormant_experts(2)
    net_cuda.reset_state(batch_size=1)
    p_post_hp = net_cuda.forward(sample, mutate_state=False)["probs"].clone()
    hp_diff = float((p_post_hp - p_pre_hp).abs().max().detach().cpu().item())
    if hp_diff != 0.0:
        raise RuntimeError(f"CUDA Hot-Plug +2 perturbation non-zero: max_diff={hp_diff:.3e}")

    torch.cuda.synchronize()
    return {
        "ran": True,
        "passed": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "compute_dtype": resolved_dt,
        "train_bpb": bpb_val,
        "cuda_cpu_cuda_ckpt_diff": ckpt_diff,
        "cuda_hot_plug_diff": hp_diff,
    }

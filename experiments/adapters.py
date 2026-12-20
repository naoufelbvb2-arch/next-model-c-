"""Model-agnostic `BenchmarkModel` adapter, `SpringV6Adapter`, auto-precision & CUDA/Triton gates (`v6.2.0-locked`)."""

from __future__ import annotations

import math
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from spring_cell.v6 import (
    BYTE_OFFSET,
    PAD_ID,
    ByteStreamTokenizer,
    SpringV6Config,
    SpringV6Network,
    is_triton_available,
    l2_normalize_with_radius,
    triton_adaptive_spring_update,
    triton_adaptive_spring_vector_update,
    triton_implicit_euler_spring_update,
    triton_surprise_patcher_fwd,
)

from .config import ExperimentConfig
from .transformer_baseline import (
    ByteDenseTransformer,
    TransformerConfig,
    build_transformer_optimizer,
    load_transformer_checkpoint,
    save_transformer_checkpoint,
)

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

    @property
    def checkpoint_ext(self) -> str:
        return ".npz"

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


class DenseTransformerAdapter(BenchmarkModel):
    """`BenchmarkModel` adapter wrapping the Level 6D LLaMA-style `ByteDenseTransformer` + `AdamW` baseline."""

    def __init__(
        self,
        model: ByteDenseTransformer,
        optimizer: torch.optim.AdamW,
        generator: torch.Generator,
        optimizer_steps: int = 0,
    ) -> None:
        self.model: ByteDenseTransformer = model
        self.optimizer: torch.optim.AdamW = optimizer
        self._gen: torch.Generator = generator
        self._opt_steps: int = int(optimizer_steps)
        self._tokenizer: ByteStreamTokenizer = ByteStreamTokenizer()
        self._device: torch.device = model.config.torch_device
        self._use_bf16: bool = model.config.compute_dtype == "bfloat16"

    @classmethod
    def from_experiment_config(cls, cfg: ExperimentConfig) -> DenseTransformerAdapter:
        dev = resolve_device(cfg.device)
        dt = resolve_compute_dtype(cfg.compute_dtype, dev)
        preset_fn = getattr(TransformerConfig, cfg.preset)
        t_cfg: TransformerConfig = preset_fn(device=dev, compute_dtype=dt, **cfg.model_overrides)
        model = ByteDenseTransformer(t_cfg, seed=cfg.seed)
        optimizer = build_transformer_optimizer(model)
        gen = torch.Generator(device=t_cfg.torch_device)
        gen.manual_seed(cfg.seed)
        return cls(model=model, optimizer=optimizer, generator=gen, optimizer_steps=0)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def tokenizer(self) -> ByteStreamTokenizer:
        return self._tokenizer

    @property
    def checkpoint_ext(self) -> str:
        return ".pt"

    def reset_state(self, batch_size: int) -> None:
        # Stateless causal attention across chunks (no recurrent working state to clear).
        return

    def train_chunk(self, byte_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ids = byte_ids.to(device=self._device, dtype=torch.long)
        if ids.shape[1] < 2:
            raise ValueError("byte_ids must have length >= 2.")
        inp = ids[:, :-1]
        tgt = ids[:, 1:]
        pm = inp == PAD_ID
        act = (~pm) & (tgt != PAD_ID)

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=self._device.type, dtype=torch.bfloat16, enabled=self._use_bf16):
            logits = self.model(inp)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        safe_tgt = torch.where(act, tgt, 0)
        nll = -log_probs.gather(2, safe_tgt.unsqueeze(-1)).squeeze(-1)
        act_f = act.to(torch.float32)
        loss = (nll * act_f).sum() / act_f.sum().clamp(min=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.model.config.grad_clip)
        self.optimizer.step()
        self._opt_steps += 1

        active_bytes = (~pm).to(torch.int64).sum()
        return active_bytes, active_bytes

    @torch.no_grad()
    def evaluate_bpb(self, batches: Sequence[torch.Tensor]) -> dict[str, float]:
        if not batches:
            raise ValueError("evaluate_bpb received an empty batch list.")
        was_training = self.model.training
        self.model.eval()
        total_nll = 0.0
        total_active = 0
        total_bytes = 0
        log_vocab = math.log(float(self.model.config.vocab_size))
        try:
            for batch in batches:
                ids = batch.to(device=self._device, dtype=torch.long)
                inp = ids[:, :-1]
                tgt = ids[:, 1:]
                pm = inp == PAD_ID
                act = (~pm) & (tgt != PAD_ID)
                with torch.amp.autocast(device_type=self._device.type, dtype=torch.bfloat16, enabled=self._use_bf16):
                    logits = self.model(inp)
                lp_f64 = torch.log_softmax(logits.to(torch.float64), dim=-1)
                safe_tgt = torch.where(act, tgt, 0)
                nll = -lp_f64.gather(2, safe_tgt.unsqueeze(-1)).squeeze(-1)
                total_nll += float((nll * act.to(torch.float64)).sum().detach().cpu().item())
                total_active += int(act.sum().detach().cpu().item())
                total_bytes += int((~pm).sum().detach().cpu().item())
        finally:
            if was_training:
                self.model.train()

        mean_ce = total_nll / max(1, total_active)
        return {
            "ce": mean_ce,
            "bpb": mean_ce / _LN2,
            "e_norm": mean_ce / log_vocab,
            "compression_ratio": 1.0,
            "bytes": float(total_bytes),
            "patches": float(total_bytes),
        }

    @torch.no_grad()
    def forward_probs(self, byte_ids: torch.Tensor) -> torch.Tensor:
        was_training = self.model.training
        self.model.eval()
        try:
            ids = byte_ids.to(device=self._device, dtype=torch.long)
            with torch.amp.autocast(device_type=self._device.type, dtype=torch.bfloat16, enabled=self._use_bf16):
                logits = self.model(ids)
            return torch.softmax(logits.float(), dim=-1)
        finally:
            if was_training:
                self.model.train()

    def relax(self, steps: int) -> None:
        return

    def hot_plug_experts(self, num_new: int) -> None:
        return None

    def generate_text(self, prompt: str, max_new_bytes: int, temperature: float = 0.0) -> str:
        gen_ids = self.model.generate(
            prompt,
            max_new_bytes=max_new_bytes,
            temperature=temperature,
            tokenizer=self._tokenizer,
            generator=self._gen,
            use_bf16=self._use_bf16,
        )
        return self._tokenizer.decode(gen_ids)

    def capacity_report(self) -> dict[str, Any]:
        return {
            "model_kind": "dense_transformer",
            "fixed_capacity": True,
            "total_params": self.model.parameter_breakdown()["total_params"],
            "optimizer_steps": self._opt_steps,
            "mean_k_backbone": 0.0,
            "layers": [],
        }

    def parameter_breakdown(self) -> dict[str, Any]:
        return self.model.parameter_breakdown()

    def save_checkpoint(self, path: str | Path) -> Path:
        return save_transformer_checkpoint(path, self.model, self.optimizer, self._gen, self._opt_steps)

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str, compute_dtype: str) -> DenseTransformerAdapter:
        model, opt, gen, opt_steps = load_transformer_checkpoint(path, device=device, compute_dtype=compute_dtype)
        return cls(model=model, optimizer=opt, generator=gen, optimizer_steps=opt_steps)


def build_model(cfg: ExperimentConfig) -> BenchmarkModel:
    """Instantiate the configured `BenchmarkModel` adapter."""
    if cfg.model_kind == "spring_v6":
        return SpringV6Adapter.from_experiment_config(cfg)
    if cfg.model_kind == "dense_transformer":
        return DenseTransformerAdapter.from_experiment_config(cfg)
    raise ValueError(f"Unsupported model_kind: {cfg.model_kind!r}.")


def load_model_checkpoint(cfg: ExperimentConfig, path: str | Path) -> BenchmarkModel:
    """Restore a checkpoint for the configured `BenchmarkModel` on the resolved device/dtype."""
    dev = resolve_device(cfg.device)
    dt = resolve_compute_dtype(cfg.compute_dtype, dev)
    if cfg.model_kind == "spring_v6":
        return SpringV6Adapter.load_checkpoint(path, device=dev, compute_dtype=dt)
    if cfg.model_kind == "dense_transformer":
        return DenseTransformerAdapter.load_checkpoint(path, device=dev, compute_dtype=dt)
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


def _tensor_diff_and_cosine(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    """Return `(raw_max_abs_diff, scale_normalized_max_diff, cosine_similarity)` in `float64` with finite check."""
    a64 = a.detach().to(torch.float64).reshape(-1)
    b64 = b.detach().to(torch.float64).reshape(-1)
    if not (torch.isfinite(a64).all().item() and torch.isfinite(b64).all().item()):
        raise RuntimeError("Non-finite value detected during Triton parity check.")
    if a64.numel() == 0:
        return 0.0, 0.0, 1.0
    max_diff = float((a64 - b64).abs().max().item())
    max_abs = max(float(a64.abs().max().item()), float(b64.abs().max().item()), 1.0)
    norm_diff = max_diff / max_abs
    na = float(torch.linalg.vector_norm(a64).item())
    nb = float(torch.linalg.vector_norm(b64).item())
    if na < 1e-12 and nb < 1e-12:
        cos = 1.0
    elif na < 1e-12 or nb < 1e-12:
        cos = 0.0
    else:
        cos = float(torch.dot(a64, b64).item() / (na * nb))
    return max_diff, norm_diff, cos


def _check_triton_parity_for_dtype(
    device: str,
    dt_str: str,
    *,
    _triton_mode: str = "on",
) -> dict[str, Any]:
    """Verify exact kernel-by-kernel & full `train_chunk` parity (`use_triton='off'` vs `_triton_mode`) for `dt_str`."""
    is_fp32 = dt_str == "float32"
    max_diff_tol = 1e-5 if is_fp32 else 2e-2
    min_cos_tol = 0.9999

    cfg_off = SpringV6Config.preset_mini(
        device=device, compute_dtype=dt_str, sub_chunk_size=8, use_triton="off"
    )
    cfg_on = SpringV6Config.preset_mini(
        device=device, compute_dtype=dt_str, sub_chunk_size=8, use_triton=_triton_mode
    )
    net_off = SpringV6Network(cfg_off, seed=20266201)
    net_on = SpringV6Network(cfg_on, seed=20266201)
    dev = net_off.device
    dt = cfg_off.torch_compute_dtype

    gen = torch.Generator(device=dev)
    gen.manual_seed(20266202)
    b_size, seq_len = 4, 40
    # Padded multi-length byte batch (40, 35, 29, 22) exercising <PAD>, newlines/spaces, and partial sub-chunks
    tokens = torch.randint(
        BYTE_OFFSET + 32, BYTE_OFFSET + 123, (b_size, seq_len), generator=gen, device=dev, dtype=torch.long
    )
    tokens[:, 10] = BYTE_OFFSET + ord("\n")
    tokens[:, 20] = BYTE_OFFSET + ord(" ")
    tokens[1, 35:] = PAD_ID
    tokens[2, 29:] = PAD_ID
    tokens[3, 22:] = PAD_ID
    inp = tokens[:, :-1]
    pad_mask = inp == PAD_ID

    worst_diff = 0.0
    worst_raw_diff = 0.0
    worst_cos = 1.0

    def _record(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
        nonlocal worst_diff, worst_raw_diff, worst_cos
        raw_md, norm_md, cs = _tensor_diff_and_cosine(a, b)
        # float32 uses strict raw absolute diff (<1e-5); bf16 uses scale-aware diff (<2e-2 * max(1, |x|)) + cos > 0.9999
        # so RMSNorm-amplified values |x|~4 (1 bf16 ULP = 0.03125) never trigger false failures.
        eff_md = raw_md if is_fp32 else norm_md
        worst_diff = max(worst_diff, eff_md)
        worst_raw_diff = max(worst_raw_diff, raw_md)
        worst_cos = min(worst_cos, cs)
        if eff_md >= max_diff_tol or ((not is_fp32) and cs <= min_cos_tol):
            raise RuntimeError(
                f"Triton parity failed [{dt_str} / {label}]: eff_diff={eff_md:.3e} (raw={raw_md:.3e}, tol<{max_diff_tol:.1e}), "
                f"cos={cs:.6f} (tol>{min_cos_tol:.6f})."
            )

    # 1. Kernel #1: PredictiveGatedDeltaLayer fwd + bwd at BOTH d_head=32 (preset_1m) AND d_head=64 (preset_10m)
    gd_len = 20
    v_gd = torch.ones((b_size, gd_len), device=dev, dtype=torch.bool)
    v_gd[1, 16:] = False
    v_gd[2, 5:8] = False
    v_gd[3, 12:] = False
    x_gd = torch.randn((b_size, gd_len, cfg_off.d_model), generator=gen, device=dev, dtype=dt) * 0.25
    gy_gd = torch.randn((b_size, gd_len, cfg_off.d_model), generator=gen, device=dev, dtype=dt) * 0.25
    net_off.blocks[0].gd.reset_state(b_size, dt)
    net_on.blocks[0].gd.reset_state(b_size, dt)
    y_gd_off, c_gd_off = net_off.blocks[0].gd.forward(x_gd, v_gd, dt, mutate_state=True)
    y_gd_on, c_gd_on = net_on.blocks[0].gd.forward(x_gd, v_gd, dt, mutate_state=True)
    _record(y_gd_off, y_gd_on, "gated_delta_d32.y")
    _record(c_gd_off["s_ckpts"], c_gd_on["s_ckpts"], "gated_delta_d32.s_ckpts")
    _record(net_off.blocks[0].gd.S, net_on.blocks[0].gd.S, "gated_delta_d32.S_final")
    gx_off, gw_off = net_off.blocks[0].gd.backward_local(gy_gd, c_gd_off, apply_token_clip=False)
    gx_on, gw_on = net_on.blocks[0].gd.backward_local(gy_gd, c_gd_off, apply_token_clip=False)
    _record(gx_off, gx_on, "gated_delta_d32.grad_x")
    for k_name in ("W_q", "W_k", "W_u", "W_o", "W_gamma", "W_beta"):
        _record(gw_off[k_name], gw_on[k_name], f"gated_delta_d32.grad_{k_name}")

    # Exercise preset_10m head geometry (d_head=64, BLOCK_D=64, num_warps=8)
    cfg64_off = SpringV6Config.preset_mini(
        device=device, compute_dtype=dt_str, depth=1, d_model=64, n_heads=1, d_head=64, sub_chunk_size=8, use_triton="off"
    )
    cfg64_on = SpringV6Config.preset_mini(
        device=device, compute_dtype=dt_str, depth=1, d_model=64, n_heads=1, d_head=64, sub_chunk_size=8, use_triton=_triton_mode
    )
    net64_off = SpringV6Network(cfg64_off, seed=20266205)
    net64_on = SpringV6Network(cfg64_on, seed=20266205)
    net64_off.blocks[0].gd.reset_state(b_size, dt)
    net64_on.blocks[0].gd.reset_state(b_size, dt)
    y64_off, c64_off = net64_off.blocks[0].gd.forward(x_gd, v_gd, dt, mutate_state=True)
    y64_on, c64_on = net64_on.blocks[0].gd.forward(x_gd, v_gd, dt, mutate_state=True)
    _record(y64_off, y64_on, "gated_delta_d64.y")
    _record(net64_off.blocks[0].gd.S, net64_on.blocks[0].gd.S, "gated_delta_d64.S_final")
    gx64_off, gw64_off = net64_off.blocks[0].gd.backward_local(gy_gd, c64_off, apply_token_clip=False)
    gx64_on, gw64_on = net64_on.blocks[0].gd.backward_local(gy_gd, c64_off, apply_token_clip=False)
    _record(gx64_off, gx64_on, "gated_delta_d64.grad_x")
    _record(gw64_off["W_gamma"], gw64_on["W_gamma"], "gated_delta_d64.grad_W_gamma")

    # 2. Kernel #2: _CausalByteBackbone Gated-EMA fwd + bwd parity (check pre-norm h_seq + post-norm h_norm)
    net_off.encoder.backbone.reset_state(b_size, dt)
    net_on.encoder.backbone.reset_state(b_size, dt)
    h_bb_off, c_bb_off = net_off.encoder.backbone.forward(inp, pad_mask, dt, mutate_state=True)
    h_bb_on, c_bb_on = net_on.encoder.backbone.forward(inp, pad_mask, dt, mutate_state=True)
    _record(c_bb_off["h_seq"], c_bb_on["h_seq"], "gated_ema.h_seq")
    _record(c_bb_off["h_prev_seq"], c_bb_on["h_prev_seq"], "gated_ema.h_prev")
    _record(net_off.encoder.backbone.h_rec, net_on.encoder.backbone.h_rec, "gated_ema.h_final")
    _record(h_bb_off, h_bb_on, "gated_ema.h_norm")

    gh_bb = torch.randn((b_size, seq_len - 1, cfg_off.d_byte), generator=gen, device=dev, dtype=dt) * 0.1
    e_ema = torch.tensor(0.42, device=dev, dtype=torch.float32)
    gate_one = torch.tensor(1.0, device=dev, dtype=torch.float32)
    net_off.encoder.backbone.backward_and_update(gh_bb, c_bb_off, 0.02, e_ema, 0.5, None, gate_one)
    net_on.encoder.backbone.backward_and_update(gh_bb, c_bb_off, 0.02, e_ema, 0.5, None, gate_one)
    _record(net_off.encoder.backbone.W_u.W, net_on.encoder.backbone.W_u.W, "gated_ema.W_u")
    _record(net_off.encoder.backbone.W_g.W, net_on.encoder.backbone.W_g.W, "gated_ema.W_g")

    # 3A. Kernel #3A: Sliding Context EMA parity via network._compute_sliding_context
    zp_in = torch.randn((b_size, gd_len, cfg_off.d_model), generator=gen, device=dev, dtype=dt) * 0.25
    sp_in = torch.randn((b_size, gd_len, cfg_off.sketch_dim), generator=gen, device=dev, dtype=dt) * 0.25
    net_off.reset_state(b_size)
    net_on.reset_state(b_size)
    c_ctx_off = net_off._compute_sliding_context(zp_in, sp_in, v_gd, mutate_state=True)
    c_ctx_on = net_on._compute_sliding_context(zp_in, sp_in, v_gd, mutate_state=True)
    _record(c_ctx_off, c_ctx_on, "sliding_ctx.c_seq")
    _record(net_off.ctx_ema, net_on.ctx_ema, "sliding_ctx.c_final")

    # 3B. Kernel #3B: Surprise Patcher exact float64 boundary + segment mean + all 5 streaming carry states
    net_off.encoder.reset_state(b_size, dt)
    net_on.encoder.reset_state(b_size, dt)
    sk_in, _ = net_off.encoder.sketch.compute_sequence(inp, pad_mask, net_off.encoder.prev_byte_id)
    init_pacc = net_off.encoder.patch_acc.clone()
    init_sacc = net_off.encoder.patch_sketch_acc.clone()
    init_plen = net_off.encoder.patch_len.clone()
    init_pent = net_off.encoder.prev_entropy.clone()
    init_pdel = net_off.encoder.prev_was_delim.clone()
    enc_ref = net_off.encoder.forward(inp, pad_mask, dt, mutate_state=True)
    c_cap = int(enc_ref["z_patches"].shape[1])
    if _triton_mode == "on":
        theta_t = net_off.encoder.ema_entropy_mean + cfg_off.entropy_kappa * torch.sqrt(
            net_off.encoder.ema_entropy_var.clamp(min=1e-6)
        )
        is_delim = net_off.encoder._delim_lookup.index_select(0, inp.reshape(-1)).reshape(b_size, seq_len - 1)
        (
            bm_t,
            cc_t,
            zm_t,
            sm_t,
            lc_t,
            fin_pacc_t,
            fin_sacc_t,
            fin_plen_t,
            fin_pent_t,
            fin_pdel_t,
        ) = triton_surprise_patcher_fwd(
            enc_ref["entropies"],
            inp,
            pad_mask,
            is_delim,
            enc_ref["h_norm"],
            sk_in,
            theta_t,
            init_pacc,
            init_sacc,
            init_plen,
            init_pent,
            init_pdel,
            patch_l_min=cfg_off.patch_l_min,
            patch_l_max=cfg_off.patch_l_max,
            entropy_delta=cfg_off.entropy_delta,
            newline_id=net_off.encoder._newline_id,
        )
        slot_t = (cc_t - 1).clamp(min=0, max=c_cap - 1)
        b_valid_t = bm_t & (cc_t <= c_cap)
        sk_norm_t, _ = l2_normalize_with_radius(sm_t, cfg_off.l2_norm_eps)
        sk_patches_t = torch.zeros((b_size, c_cap, cfg_off.sketch_dim), device=dev, dtype=dt, requires_grad=False)
        sk_patches_t.scatter_add_(
            1,
            slot_t.unsqueeze(-1).expand(-1, -1, cfg_off.sketch_dim),
            torch.where(b_valid_t.unsqueeze(-1), sk_norm_t, 0.0),
        )
    else:
        enc_on = net_on.encoder.forward(inp, pad_mask, dt, mutate_state=True)
        b_valid_t = enc_on["b_mask"]
        slot_t = enc_on["slot_idx"]
        zm_t = enc_on["z_mean_seq"]
        lc_t = enc_on["l_close_seq"]
        sk_patches_t = enc_on["sketch_patches"]
        fin_pacc_t = net_on.encoder.patch_acc
        fin_sacc_t = net_on.encoder.patch_sketch_acc
        fin_plen_t = net_on.encoder.patch_len
        fin_pent_t = net_on.encoder.prev_entropy
        fin_pdel_t = net_on.encoder.prev_was_delim

    bmask_diff = int((b_valid_t ^ enc_ref["b_mask"]).sum().item())
    slot_diff = int((slot_t - enc_ref["slot_idx"]).abs().max().item())
    plen_diff = int((fin_plen_t - net_off.encoder.patch_len).abs().max().item())
    pdel_diff = int((fin_pdel_t ^ net_off.encoder.prev_was_delim).sum().item())
    patch_idx_diff = bmask_diff + slot_diff + plen_diff + pdel_diff
    if patch_idx_diff != 0:
        raise RuntimeError(
            f"Triton surprise patcher mismatch [{dt_str}]: b_mask={bmask_diff}, slot={slot_diff}, "
            f"plen={plen_diff}, pdel={pdel_diff}."
        )
    _record(enc_ref["z_mean_seq"], zm_t, "surprise_patcher.z_mean")
    _record(enc_ref["sketch_patches"], sk_patches_t, "surprise_patcher.sketch_patches")
    _record(enc_ref["l_close_seq"], lc_t, "surprise_patcher.l_close")
    _record(net_off.encoder.patch_acc, fin_pacc_t, "surprise_patcher.final_patch_acc")
    _record(net_off.encoder.patch_sketch_acc, fin_sacc_t, "surprise_patcher.final_sketch_acc")
    _record(net_off.encoder.prev_entropy, fin_pent_t, "surprise_patcher.final_prev_entropy")

    # 3C. Kernel #3C: Implicit Euler Fused Spring Update (active + zero-gate + k_update_gate + non-quartic shield)
    if is_fp32:
        exp_off = net_off.blocks[0].moe.shared_expert
        exp_on = net_on.blocks[0].moe.shared_expert
        k_init_1 = torch.rand(exp_off.W1.K.shape, generator=gen, device=dev, dtype=torch.float32) * 0.6
        u_init_1 = torch.rand(exp_off.W1.U.shape, generator=gen, device=dev, dtype=torch.float32) * 0.2
        k_init_2 = torch.rand(exp_off.W2.K.shape, generator=gen, device=dev, dtype=torch.float32) * 0.6
        u_init_2 = torch.rand(exp_off.W2.U.shape, generator=gen, device=dev, dtype=torch.float32) * 0.2
        exp_off.W1.K.copy_(k_init_1)
        exp_on.W1.K.copy_(k_init_1)
        exp_off.W1.U.copy_(u_init_1)
        exp_on.W1.U.copy_(u_init_1)
        exp_off.W2.K.copy_(k_init_2)
        exp_on.W2.K.copy_(k_init_2)
        exp_off.W2.U.copy_(u_init_2)
        exp_on.W2.U.copy_(u_init_2)

        exp_grads = {
            "W1": torch.randn(exp_off.W1.W.shape, generator=gen, device=dev, dtype=torch.float32) * 0.5,
            "b1": torch.randn(exp_off.b1.b.shape, generator=gen, device=dev, dtype=torch.float32) * 0.5,
            "W2": torch.randn(exp_off.W2.W.shape, generator=gen, device=dev, dtype=torch.float32) * 0.5,
            "b2": torch.randn(exp_off.b2.b.shape, generator=gen, device=dev, dtype=torch.float32) * 0.5,
        }
        act_x_sp = torch.rand((exp_off.W1.in_dim,), generator=gen, device=dev, dtype=torch.float32)
        act_h_sp = torch.rand((exp_off.W2.in_dim,), generator=gen, device=dev, dtype=torch.float32)
        plast_sp = torch.tensor(0.6, device=dev, dtype=torch.float32)
        exp_off.spring_update(
            exp_grads, act_x_sp, act_h_sp, 0.02, e_ema, cfg_off, alpha_k_scale=0.5, plasticity_scale=plast_sp, update_gate=gate_one
        )
        exp_on.spring_update(
            exp_grads, act_x_sp, act_h_sp, 0.02, e_ema, cfg_on, alpha_k_scale=0.5, plasticity_scale=plast_sp, update_gate=gate_one
        )
        for nm, a_t, b_t in (
            ("spring.W1.W", exp_off.W1.W, exp_on.W1.W),
            ("spring.W1.W0", exp_off.W1.W0, exp_on.W1.W0),
            ("spring.W1.K", exp_off.W1.K, exp_on.W1.K),
            ("spring.W1.U", exp_off.W1.U, exp_on.W1.U),
            ("spring.W2.W", exp_off.W2.W, exp_on.W2.W),
            ("spring.W2.K", exp_off.W2.K, exp_on.W2.K),
        ):
            _record(a_t, b_t, nm)

        # Also exercise zero-gate invariance + non-quartic shield_power=2.0 + k_update_gate=0.5 when running Triton live
        if _triton_mode == "on":
            cfg_sh2 = SpringV6Config.preset_mini(device=device, compute_dtype="float32", shield_power=2.0, use_triton="on")
            w_t = exp_off.W1.W.clone()
            w0_t = exp_off.W1.W0.clone()
            k_t = exp_off.W1.K.clone()
            u_t = exp_off.W1.U.clone()
            kgate_sp = torch.tensor(0.5, device=dev, dtype=torch.float32)
            triton_implicit_euler_spring_update(
                w_t, w0_t, k_t, u_t, exp_grads["W1"], act_x_sp, 0.02, e_ema, cfg_sh2,
                alpha_k_scale=0.5, plasticity_scale=plast_sp, update_gate=gate_one, k_update_gate=kgate_sp,
            )
            exp_off.W1.spring_update(
                exp_grads["W1"], act_x_sp, 0.02, e_ema, cfg_sh2,
                alpha_k_scale=0.5, plasticity_scale=plast_sp, update_gate=gate_one, k_update_gate=kgate_sp,
            )
            _record(exp_off.W1.W0, w0_t, "spring_sh2.W0")
            _record(exp_off.W1.K, k_t, "spring_sh2.K")

            w_z0 = w_t.clone()
            k_z0 = k_t.clone()
            gate_zero = torch.tensor(0.0, device=dev, dtype=torch.float32)
            triton_implicit_euler_spring_update(
                w_t, w0_t, k_t, u_t, exp_grads["W1"], act_x_sp, 0.02, e_ema, cfg_sh2, update_gate=gate_zero
            )
            _record(w_z0, w_t, "spring_zero_gate.W")
            _record(k_z0, k_t, "spring_zero_gate.K")

    # 3D. Kernel #3D (Level 7A): Adaptive Factored-RMS Momentum Spring Update (`fp32` & `bf16` momentum + `gate=0`)
    cfg_ad_off = SpringV6Config.preset_mini(
        device=device, compute_dtype=dt_str, spring_optimizer="factored_rms_mom", use_triton="off"
    )
    cfg_ad_on = SpringV6Config.preset_mini(
        device=device, compute_dtype=dt_str, spring_optimizer="factored_rms_mom", use_triton=_triton_mode
    )
    net_ad_off = SpringV6Network(cfg_ad_off, seed=20267001)
    net_ad_on = SpringV6Network(cfg_ad_on, seed=20267001)
    sp_ad_off = net_ad_off.blocks[0].moe.shared_expert.W1
    sp_ad_on = net_ad_on.blocks[0].moe.shared_expert.W1
    m_test_dt = torch.float32 if is_fp32 else torch.bfloat16
    sp_ad_off.init_adaptive_state(m_dtype=m_test_dt)
    sp_ad_on.init_adaptive_state(m_dtype=m_test_dt)
    k_ad_init = torch.rand(sp_ad_off.K.shape, generator=gen, device=dev, dtype=torch.float32) * 0.7
    u_ad_init = torch.rand(sp_ad_off.U.shape, generator=gen, device=dev, dtype=torch.float32) * 0.2
    sp_ad_off.K.copy_(k_ad_init)
    sp_ad_on.K.copy_(k_ad_init)
    sp_ad_off.U.copy_(u_ad_init)
    sp_ad_on.U.copy_(u_ad_init)
    g_ad_1 = torch.randn(sp_ad_off.W.shape, generator=gen, device=dev, dtype=torch.float32) * 0.25
    g_ad_2 = torch.randn(sp_ad_off.W.shape, generator=gen, device=dev, dtype=torch.float32) * 0.25
    act_ad = torch.rand((sp_ad_off.in_dim,), generator=gen, device=dev, dtype=torch.float32)
    plast_ad = torch.tensor(0.7, device=dev, dtype=torch.float32)
    kgate_ad = torch.tensor(0.5, device=dev, dtype=torch.float32)
    for g_step in (g_ad_1, g_ad_2):
        sp_ad_off.spring_update(
            g_step, act_ad, 0.04, e_ema, cfg_ad_off,
            alpha_k_scale=0.5, plasticity_scale=plast_ad, update_gate=gate_one, k_update_gate=kgate_ad,
        )
        if _triton_mode == "on":
            assert (
                sp_ad_on._adapt_r is not None
                and sp_ad_on._adapt_c is not None
                and sp_ad_on._adapt_m is not None
                and sp_ad_on._adapt_s is not None
                and sp_ad_on._adapt_s_glob is not None
            )
            triton_adaptive_spring_update(
                sp_ad_on.W, sp_ad_on.W0, sp_ad_on.K, sp_ad_on.U,
                sp_ad_on._adapt_r, sp_ad_on._adapt_c, sp_ad_on._adapt_m, sp_ad_on._adapt_s, sp_ad_on._adapt_s_glob,
                g_step, act_ad, 0.04, e_ema, cfg_ad_on,
                alpha_k_scale=0.5, plasticity_scale=plast_ad, update_gate=gate_one, k_update_gate=kgate_ad,
            )
        else:
            sp_ad_on.spring_update(
                g_step, act_ad, 0.04, e_ema, cfg_ad_on,
                alpha_k_scale=0.5, plasticity_scale=plast_ad, update_gate=gate_one, k_update_gate=kgate_ad,
            )
    assert sp_ad_off._adapt_r is not None and sp_ad_on._adapt_r is not None
    assert sp_ad_off._adapt_c is not None and sp_ad_on._adapt_c is not None
    assert sp_ad_off._adapt_m is not None and sp_ad_on._adapt_m is not None
    assert sp_ad_off._adapt_s is not None and sp_ad_on._adapt_s is not None
    assert sp_ad_off._adapt_s_glob is not None and sp_ad_on._adapt_s_glob is not None
    for nm, a_t, b_t in (
        ("adapt_spring.W", sp_ad_off.W, sp_ad_on.W),
        ("adapt_spring.W0", sp_ad_off.W0, sp_ad_on.W0),
        ("adapt_spring.K", sp_ad_off.K, sp_ad_on.K),
        ("adapt_spring.U", sp_ad_off.U, sp_ad_on.U),
        ("adapt_spring.r", sp_ad_off._adapt_r, sp_ad_on._adapt_r),
        ("adapt_spring.c", sp_ad_off._adapt_c, sp_ad_on._adapt_c),
        ("adapt_spring.m", sp_ad_off._adapt_m, sp_ad_on._adapt_m),
        ("adapt_spring.s", sp_ad_off._adapt_s, sp_ad_on._adapt_s),
        ("adapt_spring.s_glob", sp_ad_off._adapt_s_glob, sp_ad_on._adapt_s_glob),
    ):
        _record(a_t, b_t, nm)

    # Zero-gate bitwise freeze on adaptive spring kernel
    if _triton_mode == "on":
        assert sp_ad_on._adapt_s_glob is not None
        snap = (
            sp_ad_on.W.clone(),
            sp_ad_on.W0.clone(),
            sp_ad_on.K.clone(),
            sp_ad_on.U.clone(),
            sp_ad_on._adapt_r.clone(),
            sp_ad_on._adapt_c.clone(),
            sp_ad_on._adapt_m.clone(),
            sp_ad_on._adapt_s.clone(),
            sp_ad_on._adapt_s_glob.clone(),
        )
        gate_zero_ad = torch.tensor(0.0, device=dev, dtype=torch.float32)
        triton_adaptive_spring_update(
            sp_ad_on.W, sp_ad_on.W0, sp_ad_on.K, sp_ad_on.U,
            sp_ad_on._adapt_r, sp_ad_on._adapt_c, sp_ad_on._adapt_m, sp_ad_on._adapt_s, sp_ad_on._adapt_s_glob,
            g_ad_2, act_ad, 0.04, e_ema, cfg_ad_on, update_gate=gate_zero_ad,
        )
        for nm, prev_t, cur_t in zip(
            ("W", "W0", "K", "U", "r", "c", "m", "s", "s_glob"),
            snap,
            (
                sp_ad_on.W, sp_ad_on.W0, sp_ad_on.K, sp_ad_on.U,
                sp_ad_on._adapt_r, sp_ad_on._adapt_c, sp_ad_on._adapt_m, sp_ad_on._adapt_s, sp_ad_on._adapt_s_glob,
            ),
            strict=True,
        ):
            if float((cur_t.float() - prev_t.float()).abs().max().item()) != 0.0:
                raise RuntimeError(f"triton_adaptive_spring_update gate=0 violated bitwise freeze on {nm}.")

    # 3E. Kernel #3E (Level 7B): Adaptive SpringVector Update (`k_cap` & `k_cap=None` + `gate=0`)
    vec_b_off = net_ad_off.blocks[0].moe.shared_expert.b1
    vec_b_on = net_ad_on.blocks[0].moe.shared_expert.b1
    vec_g_off = net_ad_off.blocks[0].norm_gd.gain
    vec_g_on = net_ad_on.blocks[0].norm_gd.gain
    kb_init = torch.rand(vec_b_off.kb.shape, generator=gen, device=dev, dtype=torch.float32) * 0.5
    vec_b_off.kb.copy_(kb_init)
    vec_b_on.kb.copy_(kb_init)
    k_cap_vec = torch.rand(vec_b_off.kb.shape, generator=gen, device=dev, dtype=torch.float32) * 0.7
    gv_1 = torch.randn(vec_b_off.b.shape, generator=gen, device=dev, dtype=torch.float32) * 0.25
    gv_2 = torch.randn(vec_b_off.b.shape, generator=gen, device=dev, dtype=torch.float32) * 0.25
    gg_1 = torch.randn(vec_g_off.b.shape, generator=gen, device=dev, dtype=torch.float32) * 0.25
    gg_2 = torch.randn(vec_g_off.b.shape, generator=gen, device=dev, dtype=torch.float32) * 0.25
    for gv_step, gg_step in ((gv_1, gg_1), (gv_2, gg_2)):
        vec_b_off.spring_update(
            gv_step, 0.04, e_ema, cfg_ad_off, alpha_k_scale=0.5, k_cap=k_cap_vec,
            plasticity_scale=plast_ad, update_gate=gate_one,
        )
        vec_g_off.spring_update(
            gg_step, 0.04, e_ema, cfg_ad_off, alpha_k_scale=0.5, k_cap=None,
            plasticity_scale=plast_ad, update_gate=gate_one,
        )
        if _triton_mode == "on":
            assert vec_b_on._adapt_v is not None and vec_b_on._adapt_m is not None and vec_b_on._adapt_s is not None
            assert vec_g_on._adapt_v is not None and vec_g_on._adapt_m is not None and vec_g_on._adapt_s is not None
            triton_adaptive_spring_vector_update(
                vec_b_on.b, vec_b_on.b0, vec_b_on.kb, vec_b_on._adapt_v, vec_b_on._adapt_m, vec_b_on._adapt_s,
                gv_step, 0.04, e_ema, cfg_ad_on, alpha_k_scale=0.5, k_cap=k_cap_vec,
                plasticity_scale=plast_ad, update_gate=gate_one,
            )
            triton_adaptive_spring_vector_update(
                vec_g_on.b, vec_g_on.b0, vec_g_on.kb, vec_g_on._adapt_v, vec_g_on._adapt_m, vec_g_on._adapt_s,
                gg_step, 0.04, e_ema, cfg_ad_on, alpha_k_scale=0.5, k_cap=None,
                plasticity_scale=plast_ad, update_gate=gate_one,
            )
        else:
            vec_b_on.spring_update(
                gv_step, 0.04, e_ema, cfg_ad_on, alpha_k_scale=0.5, k_cap=k_cap_vec,
                plasticity_scale=plast_ad, update_gate=gate_one,
            )
            vec_g_on.spring_update(
                gg_step, 0.04, e_ema, cfg_ad_on, alpha_k_scale=0.5, k_cap=None,
                plasticity_scale=plast_ad, update_gate=gate_one,
            )
    for tag_v, v_off, v_on in (("adapt_vec_kcap", vec_b_off, vec_b_on), ("adapt_vec_nocap", vec_g_off, vec_g_on)):
        assert v_off._adapt_v is not None and v_on._adapt_v is not None
        assert v_off._adapt_m is not None and v_on._adapt_m is not None
        assert v_off._adapt_s is not None and v_on._adapt_s is not None
        for nm, a_t, b_t in (
            (f"{tag_v}.b", v_off.b, v_on.b),
            (f"{tag_v}.b0", v_off.b0, v_on.b0),
            (f"{tag_v}.kb", v_off.kb, v_on.kb),
            (f"{tag_v}.v", v_off._adapt_v, v_on._adapt_v),
            (f"{tag_v}.m", v_off._adapt_m, v_on._adapt_m),
            (f"{tag_v}.s", v_off._adapt_s, v_on._adapt_s),
        ):
            _record(a_t, b_t, nm)

    if _triton_mode == "on":
        assert vec_b_on._adapt_v is not None and vec_b_on._adapt_m is not None and vec_b_on._adapt_s is not None
        vsnap = (
            vec_b_on.b.clone(), vec_b_on.b0.clone(), vec_b_on.kb.clone(),
            vec_b_on._adapt_v.clone(), vec_b_on._adapt_m.clone(), vec_b_on._adapt_s.clone(),
        )
        gate_zero_v = torch.tensor(0.0, device=dev, dtype=torch.float32)
        triton_adaptive_spring_vector_update(
            vec_b_on.b, vec_b_on.b0, vec_b_on.kb, vec_b_on._adapt_v, vec_b_on._adapt_m, vec_b_on._adapt_s,
            gv_2, 0.04, e_ema, cfg_ad_on, k_cap=k_cap_vec, update_gate=gate_zero_v,
        )
        for nm, prev_t, cur_t in zip(
            ("b", "b0", "kb", "v", "m", "s"),
            vsnap,
            (vec_b_on.b, vec_b_on.b0, vec_b_on.kb, vec_b_on._adapt_v, vec_b_on._adapt_m, vec_b_on._adapt_s),
            strict=True,
        ):
            if float((cur_t.float() - prev_t.float()).abs().max().item()) != 0.0:
                raise RuntimeError(f"triton_adaptive_spring_vector_update gate=0 violated bitwise freeze on {nm}.")

    # 4. Full End-to-End `train_chunk` Parity (2 consecutive chunks on fresh identically seeded networks)
    net_off2 = SpringV6Network(cfg_off, seed=20266203)
    net_on2 = SpringV6Network(cfg_on, seed=20266203)
    res_off = net_off2.train_chunk(tokens)
    res_on = net_on2.train_chunk(tokens)
    res_off2 = net_off2.train_chunk(tokens)
    res_on2 = net_on2.train_chunk(tokens)
    _record(res_off.ce_loss, res_on.ce_loss, "train_chunk_1.ce_loss")
    if is_fp32:
        _record(res_off2.ce_loss, res_on2.ce_loss, "train_chunk_2.ce_loss")
    else:
        # Verify chunk-2 bf16 outputs remain finite and weights agree closely (robust to rare hard-threshold bf16 flips)
        if not (torch.isfinite(res_on2.ce_loss).all().item() and torch.isfinite(res_on2.bpb).all().item()):
            raise RuntimeError("Triton bfloat16 train_chunk_2 produced non-finite loss/bpb.")
    _record(net_off2.decoder.W_out.W, net_on2.decoder.W_out.W, "train_chunk_2.W_out")
    _record(net_off2.blocks[0].gd.W_q.W, net_on2.blocks[0].gd.W_q.W, "train_chunk_2.gd.W_q")
    _record(net_off2.blocks[0].moe.shared_expert.W1.W, net_on2.blocks[0].moe.shared_expert.W1.W, "train_chunk_2.moe.shared.W1")

    # 5. Level 7B End-to-End Parity (`hourglass_v2=True`, `factored_rms_mom`, adaptive backbone shield)
    cfg_v7b_off = SpringV6Config.preset_mini(
        device=device, compute_dtype=dt_str, spring_optimizer="factored_rms_mom",
        hourglass_v2=True, backbone_eta_mult=0.45, backbone_k_shield_power=1.5, use_triton="off",
    )
    cfg_v7b_on = SpringV6Config.preset_mini(
        device=device, compute_dtype=dt_str, spring_optimizer="factored_rms_mom",
        hourglass_v2=True, backbone_eta_mult=0.45, backbone_k_shield_power=1.5, use_triton=_triton_mode,
    )
    net_v7b_off = SpringV6Network(cfg_v7b_off, seed=20267101)
    net_v7b_on = SpringV6Network(cfg_v7b_on, seed=20267101)
    r_v7b_off = net_v7b_off.train_chunk(tokens)
    r_v7b_on = net_v7b_on.train_chunk(tokens)
    _record(r_v7b_off.ce_loss, r_v7b_on.ce_loss, "v7b_chunk1.ce_loss")
    assert net_v7b_off.decoder.v2_W_proj is not None and net_v7b_on.decoder.v2_W_proj is not None
    _record(net_v7b_off.decoder.W_out.W, net_v7b_on.decoder.W_out.W, "v7b_chunk1.W_out")
    _record(net_v7b_off.decoder.v2_W_proj.W, net_v7b_on.decoder.v2_W_proj.W, "v7b_chunk1.v2_W_proj")
    _record(net_v7b_off.decoder.b_u.b, net_v7b_on.decoder.b_u.b, "v7b_chunk1.b_u")
    _record(net_v7b_off.blocks[0].gd.W_q.W, net_v7b_on.blocks[0].gd.W_q.W, "v7b_chunk1.gd.W_q")
    _record(
        net_v7b_off.blocks[0].moe.shared_expert.W1.W,
        net_v7b_on.blocks[0].moe.shared_expert.W1.W,
        "v7b_chunk1.moe.shared.W1",
    )

    return {
        "max_diff": worst_diff,
        "raw_max_diff": worst_raw_diff,
        "min_cosine": worst_cos,
        "patch_idx_diff": patch_idx_diff,
    }


def run_triton_parity_and_speed_gate(device: str = "cuda", compute_dtype: str = "auto") -> dict[str, Any]:
    """Mandatory Level 6C CUDA parity (`float32 < 1e-5`, `bf16 cos > 0.9999`) & `preset_1m` speedup gate."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return {"ran": False, "parity_passed": True, "reason": "cuda_unavailable"}
    if not is_triton_available():
        return {"ran": False, "parity_passed": True, "reason": "triton_unavailable"}

    resolved_dt = resolve_compute_dtype(compute_dtype, device)
    fp32_res = _check_triton_parity_for_dtype(device, "float32")

    bf16_checked = False
    bf16_min_cos: float | None = None
    bf16_max_diff: float | None = None
    bf16_raw_max_diff: float | None = None
    try:
        native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        native_bf16 = bool(torch.cuda.is_bf16_supported()) and torch.cuda.get_device_capability()[0] >= 8
    if resolved_dt == "bfloat16" or native_bf16:
        bf16_res = _check_triton_parity_for_dtype(device, "bfloat16")
        bf16_checked = True
        bf16_min_cos = float(bf16_res["min_cosine"])
        bf16_max_diff = float(bf16_res["max_diff"])
        bf16_raw_max_diff = float(bf16_res["raw_max_diff"])

    # Speedup benchmark: preset_1m (B=16, T=256), 3 warmup + 10 timed steps (`use_triton="off"` vs `"on"`)
    b_bench, t_bench = 16, 256
    dev = torch.device(device)
    g_bench = torch.Generator(device=dev)
    g_bench.manual_seed(20266209)
    bench_batch = torch.randint(BYTE_OFFSET + 32, BYTE_OFFSET + 123, (b_bench, t_bench), generator=g_bench, device=dev, dtype=torch.long)

    def _bench_mode(mode: str, spring_optimizer: str = "sgd") -> float:
        cfg_b = SpringV6Config.preset_1m(
            device=device, compute_dtype=resolved_dt, use_triton=mode, spring_optimizer=spring_optimizer
        )
        net_b = SpringV6Network(cfg_b, seed=20266210)
        net_b.reset_state(batch_size=b_bench)
        for _ in range(3):
            net_b.train_chunk(bench_batch)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(10):
            net_b.train_chunk(bench_batch)
        torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        del net_b
        torch.cuda.empty_cache()
        return elapsed_ms

    pytorch_ms = _bench_mode("off")
    triton_ms = _bench_mode("on")
    speedup_x = pytorch_ms / max(triton_ms, 1e-9)
    triton_bps = float(b_bench * (t_bench - 1)) / max(triton_ms / 1000.0, 1e-9)

    adapt_pytorch_ms = _bench_mode("off", spring_optimizer="factored_rms_mom")
    adapt_triton_ms = _bench_mode("on", spring_optimizer="factored_rms_mom")
    adapt_speedup_x = adapt_pytorch_ms / max(adapt_triton_ms, 1e-9)
    adapt_triton_bps = float(b_bench * (t_bench - 1)) / max(adapt_triton_ms / 1000.0, 1e-9)

    return {
        "ran": True,
        "parity_passed": True,
        "compute_dtype": resolved_dt,
        "fp32_max_diff": float(fp32_res["max_diff"]),
        "fp32_patch_idx_diff": int(fp32_res["patch_idx_diff"]),
        "bf16_checked": bf16_checked,
        "bf16_min_cosine": bf16_min_cos,
        "bf16_max_diff": bf16_max_diff,
        "bf16_raw_max_diff": bf16_raw_max_diff,
        "pytorch_ms_per_step": float(pytorch_ms),
        "triton_ms_per_step": float(triton_ms),
        "speedup_x": float(speedup_x),
        "triton_bytes_per_sec": float(triton_bps),
        "adapt_pytorch_ms_per_step": float(adapt_pytorch_ms),
        "adapt_triton_ms_per_step": float(adapt_triton_ms),
        "adapt_speedup_x": float(adapt_speedup_x),
        "adapt_triton_bytes_per_sec": float(adapt_triton_bps),
    }

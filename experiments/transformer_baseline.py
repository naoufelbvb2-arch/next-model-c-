"""LLaMA-style Byte-Level Dense Transformer baseline for Level 6D (`v6.3.0-locked`).

Strictly isolated inside `experiments/` so `src/spring_cell/**` remains 100% Zero-Autograd.
Architecture: Pre-LN RMSNorm + RoPE + Causal SDPA (FlashAttention on A100/L4) + SwiGLU + AdamW.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from spring_cell.v6 import BYTE_VOCAB_SIZE, ByteStreamTokenizer

TRANSFORMER_SCHEMA_VERSION: str = "6.3.0-locked"
VALID_TRANSFORMER_DTYPES: tuple[str, ...] = ("bfloat16", "float32", "float64")


def _check_int(name: str, val: Any, min_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}.")
    if val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}.")
    return val


def _check_float(name: str, val: Any, min_val: float, *, strict_min: bool = False, max_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}.")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if (strict_min and fv <= min_val) or ((not strict_min) and fv < min_val):
        op = ">" if strict_min else ">="
        raise ValueError(f"{name} must be {op} {min_val}, got {fv}.")
    if max_val is not None and fv >= max_val:
        raise ValueError(f"{name} must be < {max_val}, got {fv}.")
    return fv


@dataclass(frozen=True)
class TransformerConfig:
    """Validated configuration for `ByteDenseTransformer` (`preset_mini`, `preset_1m`, `preset_10m`)."""

    vocab_size: int = BYTE_VOCAB_SIZE
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 960
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rmsnorm_eps: float = 1e-6
    lr: float = 3e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    tie_weights: bool = True
    device: str = "cpu"
    compute_dtype: str = "float32"

    def __post_init__(self) -> None:
        _check_int("vocab_size", self.vocab_size, 16)
        _check_int("d_model", self.d_model, 8)
        _check_int("n_layers", self.n_layers, 1)
        _check_int("n_heads", self.n_heads, 1)
        _check_int("d_ff", self.d_ff, 8)
        _check_int("max_seq_len", self.max_seq_len, 8)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}.")
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim={head_dim} (d_model // n_heads) must be even for RoPE.")
        _check_float("rope_theta", self.rope_theta, 1.0, strict_min=True)
        _check_float("rmsnorm_eps", self.rmsnorm_eps, 0.0, strict_min=True)
        _check_float("lr", self.lr, 0.0, strict_min=True)
        _check_float("weight_decay", self.weight_decay, 0.0)
        _check_float("beta1", self.beta1, 0.0, max_val=1.0)
        _check_float("beta2", self.beta2, 0.0, max_val=1.0)
        _check_float("grad_clip", self.grad_clip, 0.0, strict_min=True)
        if not isinstance(self.tie_weights, bool):
            raise TypeError(f"tie_weights must be bool, got {type(self.tie_weights).__name__}.")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError(f"device must be a non-empty string, got {self.device!r}.")
        if self.compute_dtype not in VALID_TRANSFORMER_DTYPES:
            raise ValueError(
                f"compute_dtype must be one of {VALID_TRANSFORMER_DTYPES}, got {self.compute_dtype!r}."
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)

    @property
    def torch_compute_dtype(self) -> torch.dtype:
        return {
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "float64": torch.float64,
        }[self.compute_dtype]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TransformerConfig:
        return cls(**data)

    @classmethod
    def preset_mini(cls, **overrides: Any) -> TransformerConfig:
        """Tiny ~99K-parameter preset for fast deterministic offline CPU verification."""
        base: dict[str, Any] = {
            "d_model": 64,
            "n_layers": 2,
            "n_heads": 4,
            "d_ff": 128,
            "max_seq_len": 256,
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def preset_1m(cls, **overrides: Any) -> TransformerConfig:
        """~1.19M-parameter preset matched to `SpringV6Config.preset_1m()` (`1.18M`)."""
        base: dict[str, Any] = {
            "d_model": 160,
            "n_layers": 4,
            "n_heads": 4,
            "d_ff": 384,
            "max_seq_len": 2048,
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def preset_10m(cls, **overrides: Any) -> TransformerConfig:
        """~10.28M-parameter preset matched to `SpringV6Config.preset_10m()` (`10.09M`, target `10.1M–10.5M`)."""
        base: dict[str, Any] = {
            "d_model": 384,
            "n_layers": 6,
            "n_heads": 6,
            "d_ff": 960,
            "max_seq_len": 2048,
        }
        base.update(overrides)
        return cls(**base)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight.to(x.dtype)


def _build_rope_tables(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) * (2.0 / head_dim)))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to `(B, H, T, head_dim)` tensor `x`."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos.to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)  # (1, 1, T, half)
    s = sin.to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class _CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b_size, seq_len, d_model = x.shape
        q = self.q_proj(x).view(b_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
        merged = attn_out.transpose(1, 2).contiguous().view(b_size, seq_len, d_model)
        return self.o_proj(merged)


class _SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class _TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, eps: float) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(d_model, eps=eps)
        self.attn = _CausalSelfAttention(d_model, n_heads)
        self.norm2 = _RMSNorm(d_model, eps=eps)
        self.ffn = _SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class ByteDenseTransformer(nn.Module):
    """Standard LLaMA-style causal byte-level Dense Transformer (`V=260`, Pre-LN RMSNorm, RoPE, SDPA, SwiGLU)."""

    def __init__(self, config: TransformerConfig, seed: int = 0) -> None:
        super().__init__()
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an int, got {type(seed).__name__}.")
        self.config: TransformerConfig = config
        self.seed: int = seed

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(config.d_model, config.n_heads, config.d_ff, config.rmsnorm_eps)
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = _RMSNorm(config.d_model, eps=config.rmsnorm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights(seed)
        master_dtype = torch.float64 if config.compute_dtype == "float64" else torch.float32
        self.to(device=config.torch_device, dtype=master_dtype)

        cos, sin = _build_rope_tables(config.max_seq_len, config.head_dim, config.rope_theta, config.torch_device)
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)

    @torch.no_grad()
    def _init_weights(self, seed: int) -> None:
        """Deterministic CPU-generator initialization (never mutates global PyTorch RNG)."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        base_std = 0.02
        resid_std = base_std / math.sqrt(2.0 * float(self.config.n_layers))

        self.tok_emb.weight.copy_(torch.randn(self.tok_emb.weight.shape, generator=gen) * base_std)
        if not self.config.tie_weights:
            self.lm_head.weight.copy_(torch.randn(self.lm_head.weight.shape, generator=gen) * base_std)
        for blk in self.blocks:
            assert isinstance(blk, _TransformerBlock)
            for proj in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj, blk.ffn.w_gate, blk.ffn.w_up):
                proj.weight.copy_(torch.randn(proj.weight.shape, generator=gen) * base_std)
            for proj in (blk.attn.o_proj, blk.ffn.w_down):
                proj.weight.copy_(torch.randn(proj.weight.shape, generator=gen) * resid_std)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > int(self._rope_cos.shape[0]) or self._rope_cos.device != device:
            new_len = max(seq_len, int(self._rope_cos.shape[0]))
            cos, sin = _build_rope_tables(new_len, self.config.head_dim, self.config.rope_theta, device)
            self._rope_cos = cos
            self._rope_sin = sin
        return self._rope_cos[:seq_len], self._rope_sin[:seq_len]

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """Compute strictly causal next-byte logits `(B, T, V)`."""
        seq_len = int(byte_ids.shape[1])
        cos, sin = self._get_rope(seq_len, byte_ids.device)
        x = self.tok_emb(byte_ids)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.final_norm(x)
        return self.lm_head(x)

    def parameter_breakdown(self) -> dict[str, Any]:
        """Return unique parameter counts broken down by subsystem (respecting weight tying)."""
        emb_p = int(self.tok_emb.weight.numel())
        head_p = 0 if self.config.tie_weights else int(self.lm_head.weight.numel())
        attn_p = 0
        ffn_p = 0
        norm_p = int(self.final_norm.weight.numel())
        for blk in self.blocks:
            assert isinstance(blk, _TransformerBlock)
            attn_p += sum(int(p.numel()) for p in blk.attn.parameters())
            ffn_p += sum(int(p.numel()) for p in blk.ffn.parameters())
            norm_p += int(blk.norm1.weight.numel()) + int(blk.norm2.weight.numel())
        total = sum(int(p.numel()) for p in self.parameters())
        assert total == emb_p + head_p + attn_p + ffn_p + norm_p
        return {
            "total_params": total,
            "embedding_and_head": emb_p + head_p,
            "attention": attn_p,
            "ffn": ffn_p,
            "norms": norm_p,
            "tie_weights": self.config.tie_weights,
            "vocab_head_share": float(emb_p + head_p) / float(max(1, total)),
        }

    @torch.no_grad()
    def generate(
        self,
        prompt: str | Sequence[int],
        max_new_bytes: int,
        temperature: float = 0.0,
        *,
        tokenizer: ByteStreamTokenizer,
        generator: torch.Generator,
        use_bf16: bool = False,
        eos_id: int | None = None,
    ) -> list[int]:
        """Strictly read-only autoregressive byte generation matching `SpringV6Network.generate` semantics."""
        prompt_ids = tokenizer.encode(prompt) if isinstance(prompt, str) else [int(x) for x in prompt]
        if len(prompt_ids) < 1:
            raise ValueError("prompt must contain at least 1 token.")
        if isinstance(max_new_bytes, bool) or not isinstance(max_new_bytes, int) or max_new_bytes < 0:
            raise ValueError(f"max_new_bytes must be an int >= 0, got {max_new_bytes!r}.")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise TypeError(f"temperature must be a real number, got {type(temperature).__name__}.")
        temp_f = float(temperature)
        if not math.isfinite(temp_f) or temp_f < 0.0:
            raise ValueError(f"temperature must be finite and >= 0.0, got {temperature!r}.")
        if max_new_bytes == 0:
            return []

        was_training = self.training
        self.eval()
        dev = self.tok_emb.weight.device
        ctx = list(prompt_ids)
        generated: list[int] = []
        max_ctx = self.config.max_seq_len
        try:
            for _ in range(max_new_bytes):
                inp = torch.tensor([ctx[-max_ctx:]], device=dev, dtype=torch.long)
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = self.forward(inp)
                last_lp = F.log_softmax(logits[0, -1].to(torch.float64), dim=-1)
                if temp_f <= 0.0:
                    next_id = int(torch.argmax(last_lp).detach().cpu().item())
                else:
                    scaled = last_lp / temp_f
                    scaled = scaled - scaled.max()
                    p_t = torch.exp(scaled)
                    p_t = p_t / p_t.sum()
                    next_id = int(torch.multinomial(p_t, num_samples=1, generator=generator).detach().cpu().item())
                generated.append(next_id)
                ctx.append(next_id)
                if eos_id is not None and next_id == int(eos_id):
                    break
        finally:
            if was_training:
                self.train()
        return generated


def build_transformer_optimizer(model: ByteDenseTransformer) -> torch.optim.AdamW:
    """Create standard AdamW (`betas=(0.9, 0.95)`) applying weight decay to >=2D matrices only (not norms/1D)."""
    cfg = model.config
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
    )


def save_transformer_checkpoint(
    filepath: str | Path,
    model: ByteDenseTransformer,
    optimizer: torch.optim.AdamW,
    generator: torch.Generator,
    optimizer_steps: int,
) -> Path:
    """Atomically save model weights, AdamW state, isolated RNG state, and config to `.pt` via `os.replace()`."""
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": TRANSFORMER_SCHEMA_VERSION,
        "config": model.config.to_dict(),
        "seed": int(model.seed),
        "rng_device_type": str(model.config.torch_device.type),
        "rng_state_u8": generator.get_state().detach().cpu().clone(),
        "optimizer_steps": int(optimizer_steps),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
    }
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def load_transformer_checkpoint(
    filepath: str | Path,
    *,
    device: str | None = None,
    compute_dtype: str | None = None,
) -> tuple[ByteDenseTransformer, torch.optim.AdamW, torch.Generator, int]:
    """Load an atomic `.pt` checkpoint safely (`weights_only=True`) onto target `device`/`compute_dtype`."""
    source = Path(filepath)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict checkpoint in {source}, got {type(payload).__name__}.")
    ver = payload.get("schema_version")
    if ver != TRANSFORMER_SCHEMA_VERSION:
        raise ValueError(f"Unsupported transformer checkpoint schema {ver!r}; expected {TRANSFORMER_SCHEMA_VERSION!r}.")

    cfg_dict = dict(payload["config"])
    if device is not None:
        cfg_dict["device"] = str(torch.device(device))
    if compute_dtype is not None:
        cfg_dict["compute_dtype"] = str(compute_dtype)
    cfg = TransformerConfig.from_dict(cfg_dict)
    seed = int(payload.get("seed", 0))

    model = ByteDenseTransformer(cfg, seed=seed)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    optimizer = build_transformer_optimizer(model)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    # Move AdamW momentum buffers onto target device/dtype; keep scalar `step` on CPU per PyTorch AdamW contract
    target_dev = cfg.torch_device
    master_dt = torch.float64 if cfg.compute_dtype == "float64" else torch.float32
    for st in optimizer.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                if k == "step":
                    st[k] = v.to(device="cpu", dtype=torch.float32 if v.is_floating_point() else v.dtype)
                else:
                    st[k] = v.to(device=target_dev, dtype=master_dt if v.is_floating_point() else v.dtype)

    gen = torch.Generator(device=target_dev)
    saved_dev = str(payload.get("rng_device_type", "cpu"))
    rng_u8 = payload.get("rng_state_u8")
    if isinstance(rng_u8, torch.Tensor) and saved_dev == target_dev.type:
        gen.set_state(rng_u8.to(dtype=torch.uint8, device="cpu"))
    else:
        gen.manual_seed(seed)

    opt_steps = int(payload.get("optimizer_steps", 0))
    return model, optimizer, gen, opt_steps

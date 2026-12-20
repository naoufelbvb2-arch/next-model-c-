"""Level 6A SpringV6Network: Scalable Zero-Autograd, Zero-Sync Hourglass + Gated-Delta + Spring-MoE (v6.0.0-locked).

Strictly isolated from Levels 1-5C (`src/spring_cell/v6/`). Enforces:
  - Dual AST Guard: zero `Autograd` across all files, and zero `.item()/.cpu()/.numpy()/.tolist()` inside
    hot training paths (`train_chunk`, `forward`, `forward_trunk`, `backward_local`, `spring_update`).
  - Parallel `Gauss-Seidel PC` (`K_pc = 1` or `2`, analytical step, zero backtracking).
  - Non-oracle sliding context EMA `c_m = (1 - beta_ctx) c_{m-1} + beta_ctx phi_m` (`beta_ctx = 0.12`).
  - Atomic cross-device `.npz` checkpointing (`allow_pickle=False`) with Frozen Sketch `SHA-256` verification.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import V6_SCHEMA_VERSION, SpringV6Config
from .gated_delta import PredictiveGatedDeltaLayer
from .hourglass import (
    PAD_ID,
    ByteStreamTokenizer,
    FastByteDecoder,
    FastByteEncoder,
    FrozenByteNgramSketch,
)
from .spring_moe import ContinualSpringMoE
from .springs import RMSNorm, clip_token_norm, l2_normalize_with_radius
from .triton_kernels import should_use_triton, triton_sliding_context_ema, validate_triton_mode

_LN2: float = math.log(2.0)


@dataclass(frozen=True)
class ChunkStepResult:
    """Device-resident 0-sync tensors returned by `train_chunk()` (caller reads `.item()` only outside hot loop)."""

    ce_loss: torch.Tensor
    bpb: torch.Tensor
    e_norm: torch.Tensor
    local_ce: torch.Tensor
    e_norm_ema: torch.Tensor
    active_bytes: torch.Tensor
    closed_patches: torch.Tensor
    compression_ratio: torch.Tensor


class _TrunkBlock:
    """Single residual block: `RMSNorm -> PredictiveGatedDelta -> +res -> RMSNorm -> ContinualSpringMoE -> +res`."""

    @torch.no_grad()
    def __init__(
        self,
        cfg: SpringV6Config,
        generator: torch.Generator,
        device: torch.device,
        master_dtype: torch.dtype,
    ) -> None:
        self.cfg: SpringV6Config = cfg
        self.norm_gd: RMSNorm = RMSNorm(cfg.d_model, cfg.rmsnorm_eps, device, master_dtype)
        self.gd: PredictiveGatedDeltaLayer = PredictiveGatedDeltaLayer(cfg, generator, device, master_dtype)
        self.norm_moe: RMSNorm = RMSNorm(cfg.d_model, cfg.rmsnorm_eps, device, master_dtype)
        self.moe: ContinualSpringMoE = ContinualSpringMoE(cfg, generator, device, master_dtype)

    @property
    def num_params(self) -> int:
        return self.norm_gd.num_params + self.gd.num_params + self.norm_moe.num_params + self.moe.num_params

    @torch.no_grad()
    def reset_state(self, batch_size: int, compute_dtype: torch.dtype) -> None:
        self.gd.reset_state(batch_size, compute_dtype)

    @torch.no_grad()
    def forward(
        self,
        x_in: torch.Tensor,
        c_ctx: torch.Tensor,
        valid_mask: torch.Tensor,
        compute_dtype: torch.dtype,
        mutate_state: bool = True,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        alpha_res = self.cfg.alpha_res
        x_n1, r1 = self.norm_gd.forward(x_in)
        y_gd, gd_cache = self.gd.forward(x_n1, valid_mask, compute_dtype, mutate_state=mutate_state)
        x_mid = torch.where(valid_mask.unsqueeze(-1), x_in + alpha_res * y_gd, 0.0)

        x_n2, r2 = self.norm_moe.forward(x_mid)
        y_moe, moe_cache = self.moe.forward(x_n2, c_ctx, valid_mask, compute_dtype)
        x_out = torch.where(valid_mask.unsqueeze(-1), x_mid + alpha_res * y_moe, 0.0)

        return x_out, {
            "x_in": x_in,
            "r1": r1,
            "x_mid": x_mid,
            "r2": r2,
            "valid_mask": valid_mask,
            "gd_cache": gd_cache,
            "moe_cache": moe_cache,
        }

    @torch.no_grad()
    def backward_local(
        self,
        grad_out: torch.Tensor,
        cache: dict[str, object],
        apply_token_clip: bool = True,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        alpha_res = self.cfg.alpha_res
        valid_mask = cache["valid_mask"]
        x_in = cache["x_in"]
        r1 = cache["r1"]
        x_mid = cache["x_mid"]
        r2 = cache["r2"]
        gd_cache = cache["gd_cache"]
        moe_cache = cache["moe_cache"]
        assert isinstance(valid_mask, torch.Tensor) and isinstance(x_in, torch.Tensor) and isinstance(x_mid, torch.Tensor)
        assert isinstance(r1, torch.Tensor) and isinstance(r2, torch.Tensor)
        assert isinstance(gd_cache, dict) and isinstance(moe_cache, dict)

        go = torch.where(valid_mask.unsqueeze(-1), grad_out, 0.0)
        if apply_token_clip:
            go = clip_token_norm(go, self.cfg.token_grad_clip)

        grad_y_moe = alpha_res * go
        grad_xn2, moe_grads = self.moe.backward_local(grad_y_moe, moe_cache, apply_token_clip=apply_token_clip)
        grad_xmid_branch, grad_g2 = self.norm_moe.backward_local(x_mid, r2, grad_xn2, valid_mask=valid_mask)
        grad_xmid = go + grad_xmid_branch

        grad_y_gd = alpha_res * grad_xmid
        grad_xn1, gd_grads = self.gd.backward_local(grad_y_gd, gd_cache, apply_token_clip=apply_token_clip)
        grad_xin_branch, grad_g1 = self.norm_gd.backward_local(x_in, r1, grad_xn1, valid_mask=valid_mask)
        grad_xin = torch.where(valid_mask.unsqueeze(-1), grad_xmid + grad_xin_branch, 0.0)

        return grad_xin, {
            "gd": gd_grads,
            "g1": grad_g1,
            "moe": moe_grads,
            "g2": grad_g2,
        }

    @torch.no_grad()
    def spring_update(
        self,
        grads: dict[str, object],
        cache: dict[str, object],
        lr: float | torch.Tensor,
        e_norm: torch.Tensor,
        e_norm_ema: torch.Tensor,
        e_fast_prev: torch.Tensor,
        e_fast_ema: torch.Tensor,
        backbone_plasticity: torch.Tensor | None,
        update_gate: torch.Tensor | None = None,
    ) -> None:
        cfg = self.cfg
        gd_grads = grads["gd"]
        g1 = grads["g1"]
        moe_grads = grads["moe"]
        g2 = grads["g2"]
        gd_cache = cache["gd_cache"]
        moe_cache = cache["moe_cache"]
        assert isinstance(gd_grads, dict) and isinstance(g1, torch.Tensor)
        assert isinstance(moe_grads, dict) and isinstance(g2, torch.Tensor)
        assert isinstance(gd_cache, dict) and isinstance(moe_cache, dict)

        self.norm_gd.spring_update(g1, lr, e_norm_ema, cfg, alpha_k_scale=cfg.shared_alpha_k_mult, plasticity_scale=backbone_plasticity, update_gate=update_gate)
        self.gd.spring_update(gd_grads, gd_cache, lr, e_norm_ema, alpha_k_scale=cfg.shared_alpha_k_mult, plasticity_scale=backbone_plasticity)
        self.norm_moe.spring_update(g2, lr, e_norm_ema, cfg, alpha_k_scale=cfg.shared_alpha_k_mult, plasticity_scale=backbone_plasticity, update_gate=update_gate)
        self.moe.spring_update(
            moe_grads, moe_cache, lr, e_norm, e_norm_ema, e_fast_prev, e_fast_ema,
            backbone_plasticity=backbone_plasticity,
        )

    @torch.no_grad()
    def backbone_effective_stiffness(self) -> torch.Tensor:
        return 0.5 * (self.gd.effective_stiffness() + self.moe.shared_effective_stiffness())

    @torch.no_grad()
    def relax(self, eta_rel: float, gamma: float, steps: int = 1) -> None:
        self.norm_gd.relax(eta_rel, gamma, steps=steps)
        self.gd.relax(eta_rel, gamma, steps=steps)
        self.norm_moe.relax(eta_rel, gamma, steps=steps)
        self.moe.relax(eta_rel, gamma, steps=steps)

    def memory_bytes(self) -> int:
        return (
            self.norm_gd.memory_bytes()
            + self.gd.memory_bytes()
            + self.norm_moe.memory_bytes()
            + self.moe.memory_bytes()
        )

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        out.update(self.norm_gd.state_dict_arrays(f"{prefix}ngd_"))
        out.update(self.gd.state_dict_arrays(f"{prefix}gd_"))
        out.update(self.norm_moe.state_dict_arrays(f"{prefix}nmoe_"))
        out.update(self.moe.state_dict_arrays(f"{prefix}moe_"))
        return out

    @torch.no_grad()
    def load_state_arrays(
        self,
        arrays: dict[str, torch.Tensor],
        prefix: str,
        n_experts: int,
        generator: torch.Generator,
    ) -> None:
        self.norm_gd.load_state_arrays(arrays, f"{prefix}ngd_")
        self.gd.load_state_arrays(arrays, f"{prefix}gd_")
        self.norm_moe.load_state_arrays(arrays, f"{prefix}nmoe_")
        self.moe.load_state_arrays(arrays, f"{prefix}moe_", n_experts=n_experts, generator=generator)


class SpringV6Network:
    """Level 6A Scalable Zero-Autograd Hourglass + Predictive Gated-Delta + Continual Spring-MoE Network (`v6.0.0-locked`)."""

    @torch.no_grad()
    def __init__(
        self,
        config: SpringV6Config | None = None,
        seed: int = 0,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an int, got {type(seed).__name__}.")
        cfg = SpringV6Config.preset_mini() if config is None else config
        if not isinstance(cfg, SpringV6Config):
            raise TypeError(f"config must be a SpringV6Config, got {type(cfg).__name__}.")

        self._config: SpringV6Config = cfg
        self._seed: int = seed
        self._device: torch.device = cfg.torch_device
        self._compute_dtype: torch.dtype = cfg.torch_compute_dtype
        validate_triton_mode(cfg.use_triton, self._device, compute_dtype=self._compute_dtype)
        self._master_dtype: torch.dtype = cfg.torch_master_dtype
        self._log_vocab: float = math.log(float(cfg.vocab_size))

        # Strictly isolated generator (never mutates global PyTorch RNG)
        self._gen: torch.Generator = torch.Generator(device=self._device)
        self._gen.manual_seed(seed)

        self.tokenizer: ByteStreamTokenizer = ByteStreamTokenizer()
        self.sketch: FrozenByteNgramSketch = FrozenByteNgramSketch(
            vocab_size=cfg.vocab_size,
            sketch_dim=cfg.sketch_dim,
            seed=cfg.sketch_seed,
            device=self._device,
            compute_dtype=self._compute_dtype,
        )

        self.encoder: FastByteEncoder = FastByteEncoder(
            cfg, self.sketch, self._gen, self._device, self._master_dtype
        )
        self.router_concept_norm: RMSNorm = RMSNorm(cfg.d_model, cfg.rmsnorm_eps, self._device, self._master_dtype)
        self.blocks: list[_TrunkBlock] = [
            _TrunkBlock(cfg, self._gen, self._device, self._master_dtype) for _ in range(cfg.depth)
        ]
        self.trunk_out_norm: RMSNorm = RMSNorm(cfg.d_model, cfg.rmsnorm_eps, self._device, self._master_dtype)
        self.decoder: FastByteDecoder = FastByteDecoder(cfg, self._gen, self._device, self._master_dtype)
        if cfg.spring_optimizer == "factored_rms_mom":
            self._init_adaptive_states()

        # Persistent float64 lifecycle & telemetry counters (zero-sync on device)
        self.e_norm_ema: torch.Tensor = torch.tensor(
            cfg.error_ema_init, device=self._device, dtype=torch.float64, requires_grad=False
        )
        self.e_fast_ema: torch.Tensor = torch.tensor(
            cfg.error_ema_init, device=self._device, dtype=torch.float64, requires_grad=False
        )
        self._total_bytes: torch.Tensor = torch.zeros((), device=self._device, dtype=torch.int64, requires_grad=False)
        self._total_patches: torch.Tensor = torch.zeros((), device=self._device, dtype=torch.int64, requires_grad=False)

        # O(1) streaming working memory (cleared in reset_state(), excluded from checkpoints)
        self.ctx_ema: torch.Tensor = torch.zeros(
            (1, cfg.d_route), device=self._device, dtype=self._compute_dtype, requires_grad=False
        )
        self.prev_c_hat: torch.Tensor = torch.zeros(
            (1, cfg.d_model), device=self._device, dtype=self._compute_dtype, requires_grad=False
        )

    @torch.no_grad()
    def _init_adaptive_states(self) -> None:
        """Eagerly allocate zero-initialized Level 7A factored-RMS buffers across every spring matrix/vector."""
        for bb in (self.encoder.backbone, self.decoder.backbone):
            for sp in (bb.emb, bb.conv_w, bb.conv_b, bb.W_u, bb.b_u, bb.W_g, bb.b_g, bb.norm):
                sp.init_adaptive_state()
        for sp in (
            self.encoder.W_loc_proj,
            self.encoder.b_loc_proj,
            self.encoder.W_loc_head,
            self.encoder.W_up,
            self.encoder.b_up,
            self.router_concept_norm,
            self.trunk_out_norm,
            self.decoder.W_x,
            self.decoder.W_c,
            self.decoder.b_u,
            self.decoder.norm_u,
            self.decoder.W_out,
        ):
            sp.init_adaptive_state()
        if self._config.hourglass_v2:
            assert (
                self.decoder.v2_W_c_in is not None
                and self.decoder.v2_norm is not None
                and self.decoder.v2_W_val is not None
                and self.decoder.v2_b_val is not None
                and self.decoder.v2_W_gate is not None
                and self.decoder.v2_b_gate is not None
                and self.decoder.v2_W_proj is not None
                and self.decoder.v2_b_proj is not None
            )
            for sp in (
                self.decoder.v2_W_c_in,
                self.decoder.v2_norm,
                self.decoder.v2_W_val,
                self.decoder.v2_b_val,
                self.decoder.v2_W_gate,
                self.decoder.v2_b_gate,
                self.decoder.v2_W_proj,
                self.decoder.v2_b_proj,
            ):
                sp.init_adaptive_state()
        for blk in self.blocks:
            blk.norm_gd.init_adaptive_state()
            for sp in (
                blk.gd.conv_w,
                blk.gd.conv_b,
                blk.gd.W_q,
                blk.gd.W_k,
                blk.gd.W_u,
                blk.gd.W_gamma,
                blk.gd.b_gamma,
                blk.gd.W_beta,
                blk.gd.b_beta,
                blk.gd.W_o,
            ):
                sp.init_adaptive_state()
            blk.norm_moe.init_adaptive_state()
            blk.moe.shared_expert.init_adaptive_state()
            for exp in blk.moe.experts:
                exp.init_adaptive_state()

    @property
    def config(self) -> SpringV6Config:
        return self._config

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def compute_dtype(self) -> torch.dtype:
        return self._compute_dtype

    @property
    def master_dtype(self) -> torch.dtype:
        return self._master_dtype

    @torch.no_grad()
    def reset_state(self, batch_size: int = 1) -> None:
        """Zero all temporary streaming working memory across Hourglass, Gated-Delta, and sliding router EMA."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}.")
        dt = self._compute_dtype
        self.encoder.reset_state(batch_size, dt)
        for blk in self.blocks:
            blk.reset_state(batch_size, dt)
        self.decoder.reset_state(batch_size, dt)
        self.ctx_ema = torch.zeros((batch_size, self._config.d_route), device=self._device, dtype=dt, requires_grad=False)
        self.prev_c_hat = torch.zeros((batch_size, self._config.d_model), device=self._device, dtype=dt, requires_grad=False)

    @torch.no_grad()
    def _compute_sliding_context(
        self,
        z_patches: torch.Tensor,
        sketch_patches: torch.Tensor,
        patch_valid: torch.Tensor,
        mutate_state: bool = True,
    ) -> torch.Tensor:
        """Non-oracle sliding context EMA `c_m = (1 - beta_ctx) c_{m-1} + beta_ctx phi_m` (Section 5.2, 0-sync)."""
        cfg = self._config
        b_size, c_len, _ = z_patches.shape
        dt = z_patches.dtype
        if self.ctx_ema.shape[0] != b_size or self.ctx_ema.dtype != dt:
            self.ctx_ema = torch.zeros((b_size, cfg.d_route), device=self._device, dtype=dt, requires_grad=False)

        z_norm, _ = self.router_concept_norm.forward(z_patches)
        z_hat, _ = l2_normalize_with_radius(z_norm, cfg.l2_norm_eps)
        sk_hat, _ = l2_normalize_with_radius(sketch_patches, cfg.l2_norm_eps)

        ws = math.sqrt(cfg.sketch_weight)
        wz = math.sqrt(max(0.0, 1.0 - cfg.sketch_weight))
        phi = torch.cat([ws * sk_hat, wz * z_hat], dim=-1)  # (B, C, d_route)

        if should_use_triton(cfg.use_triton, phi):
            c_seq, c_curr = triton_sliding_context_ema(phi, self.ctx_ema, patch_valid, cfg.beta_ctx)
        else:
            c_seq = torch.empty((b_size, c_len, cfg.d_route), device=self._device, dtype=dt, requires_grad=False)
            c_curr = self.ctx_ema
            beta_c = cfg.beta_ctx
            for m in range(c_len):
                vm = patch_valid[:, m].unsqueeze(-1)
                c_cand = (1.0 - beta_c) * c_curr + beta_c * phi[:, m, :]
                c_curr = torch.where(vm, c_cand, c_curr)
                c_seq[:, m, :] = torch.where(vm, c_curr, 0.0)

        if mutate_state:
            self.ctx_ema = c_curr
        return c_seq

    @torch.no_grad()
    def forward_trunk(
        self,
        z_patches: torch.Tensor,
        c_ctx: torch.Tensor,
        patch_valid: torch.Tensor,
        mutate_state: bool = True,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        """Forward pass through the D-layer residual trunk + output RMSNorm (zero-sync)."""
        dt = self._compute_dtype
        x = torch.where(patch_valid.unsqueeze(-1), z_patches.to(dt), 0.0)
        block_caches: list[dict[str, object]] = []
        save_pre_state = self._config.k_pc == 2
        for blk in self.blocks:
            s_pre = blk.gd.S.clone() if save_pre_state else None
            cb_pre = blk.gd.conv_buf.clone() if save_pre_state else None
            x, bc = blk.forward(x, c_ctx, patch_valid, dt, mutate_state=mutate_state)
            if save_pre_state and s_pre is not None and cb_pre is not None:
                bc["s_pre"] = s_pre
                bc["cb_pre"] = cb_pre
            block_caches.append(bc)
        c_hat, r_out = self.trunk_out_norm.forward(x)
        c_hat = torch.where(patch_valid.unsqueeze(-1), c_hat, 0.0)
        return c_hat, {
            "x_pre_out_norm": x,
            "r_out": r_out,
            "patch_valid": patch_valid,
            "c_ctx": c_ctx,
            "block_caches": block_caches,
        }

    @torch.no_grad()
    def backward_local_trunk(
        self,
        grad_c_hat: torch.Tensor,
        trunk_cache: dict[str, object],
        apply_token_clip: bool = True,
    ) -> tuple[torch.Tensor, list[dict[str, object]], torch.Tensor]:
        """Parallel top-down `Gauss-Seidel PC` sweep (`K_pc = 1` or `2`, analytical step, zero backtracking, 0-sync)."""
        cfg = self._config
        patch_valid = trunk_cache["patch_valid"]
        x_pre = trunk_cache["x_pre_out_norm"]
        r_out = trunk_cache["r_out"]
        block_caches = trunk_cache["block_caches"]
        c_ctx = trunk_cache["c_ctx"]
        assert isinstance(patch_valid, torch.Tensor) and isinstance(x_pre, torch.Tensor) and isinstance(r_out, torch.Tensor)
        assert isinstance(block_caches, list) and isinstance(c_ctx, torch.Tensor)

        grad_x_top, grad_out_norm_g = self.trunk_out_norm.backward_local(
            x_pre, r_out, grad_c_hat, valid_mask=patch_valid
        )

        beta_pc = cfg.beta_pc
        block_grads: list[dict[str, object]] = [{} for _ in range(cfg.depth)]
        delta = grad_x_top

        if cfg.k_pc == 1:
            # Analytical 1-sweep top-down Gauss-Seidel PC (beta_pc = 1.0 -> exact trunk gradient)
            for l_idx in range(cfg.depth - 1, -1, -1):
                delta_in, bg = self.blocks[l_idx].backward_local(
                    delta, block_caches[l_idx], apply_token_clip=apply_token_clip
                )
                block_grads[l_idx] = bg
                delta = beta_pc * delta_in
            return delta, block_grads, grad_out_norm_g

        # K_pc = 2: 2 parallel top-down Gauss-Seidel passes with step beta_pc = 0.5 (zero backtracking, zero .item())
        dt = grad_x_top.dtype
        # Pass 1: relax hidden latents mu_l = x_l - 0.5 * delta_l
        deltas_p1: list[torch.Tensor] = [torch.zeros_like(grad_x_top) for _ in range(cfg.depth)]
        d_cur = grad_x_top
        for l_idx in range(cfg.depth - 1, -1, -1):
            deltas_p1[l_idx] = d_cur
            d_in, bg1 = self.blocks[l_idx].backward_local(d_cur, block_caches[l_idx], apply_token_clip=apply_token_clip)
            block_grads[l_idx] = bg1
            d_cur = beta_pc * d_in

        # Pass 2: re-evaluate local prediction error at relaxed states mu_l using exact pre-chunk (S_0, conv_buf_0)
        d_cur2 = grad_x_top
        for l_idx in range(cfg.depth - 1, -1, -1):
            blk = self.blocks[l_idx]
            x_in_orig = block_caches[l_idx]["x_in"]
            assert isinstance(x_in_orig, torch.Tensor)
            # Relaxed input state (read-only forward at pre-chunk state without corrupting post-chunk S_T)
            x_in_rel = torch.where(
                patch_valid.unsqueeze(-1),
                x_in_orig - beta_pc * (deltas_p1[l_idx - 1] if l_idx > 0 else d_cur),
                0.0,
            )
            s_post_saved = blk.gd.S
            cb_post_saved = blk.gd.conv_buf
            if "s_pre" in block_caches[l_idx] and "cb_pre" in block_caches[l_idx]:
                blk.gd.S = block_caches[l_idx]["s_pre"]  # type: ignore[assignment]
                blk.gd.conv_buf = block_caches[l_idx]["cb_pre"]  # type: ignore[assignment]
            x_out_rel, bc_rel = blk.forward(
                x_in_rel, c_ctx, patch_valid, dt, mutate_state=False
            )
            blk.gd.S = s_post_saved
            blk.gd.conv_buf = cb_post_saved
            # Combine top-down residual with local mismatch at relaxed state
            mu_target = (block_caches[l_idx + 1]["x_in"] if l_idx + 1 < cfg.depth else x_pre)
            assert isinstance(mu_target, torch.Tensor)
            local_err = 0.5 * d_cur2 + 0.5 * (x_out_rel - mu_target)
            d_in2, bg2 = blk.backward_local(local_err, bc_rel, apply_token_clip=apply_token_clip)
            block_grads[l_idx] = _blend_block_grads(block_grads[l_idx], bg2)
            d_cur2 = beta_pc * d_in2

        return 0.5 * (d_cur + d_cur2), block_grads, grad_out_norm_g

    @torch.no_grad()
    def forward(
        self,
        byte_ids: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        mutate_state: bool = True,
    ) -> dict[str, object]:
        """Full causal Hourglass -> Sliding Router -> Deep Trunk -> Decoder forward pass (0-sync)."""
        ids = byte_ids.to(device=self._device, dtype=torch.long)
        if ids.ndim != 2:
            raise ValueError(f"byte_ids must have shape (B, T), got {tuple(ids.shape)}.")
        b_size, seq_len = ids.shape
        pm = (ids == PAD_ID) if pad_mask is None else pad_mask.to(device=self._device, dtype=torch.bool)

        dt = self._compute_dtype
        if self.prev_c_hat.shape[0] != b_size or self.prev_c_hat.dtype != dt:
            self.reset_state(batch_size=b_size)

        enc_out = self.encoder.forward(ids, pm, dt, mutate_state=mutate_state)
        z_patches = enc_out["z_patches"]
        sketch_patches = enc_out["sketch_patches"]
        patch_valid = enc_out["patch_valid"]
        closed_count = enc_out["closed_count"]

        c_ctx = self._compute_sliding_context(z_patches, sketch_patches, patch_valid, mutate_state=mutate_state)
        c_hat_chunk, trunk_cache = self.forward_trunk(z_patches, c_ctx, patch_valid, mutate_state=mutate_state)

        # Strictly causal top-down broadcast: patch m closed at t predicts x_{t+1} onwards via c_hat_m.
        c_hat_table = torch.cat([self.prev_c_hat.unsqueeze(1), c_hat_chunk], dim=1)  # (B, C_cap + 1, d_model)
        c_dec = c_hat_table.gather(1, closed_count.unsqueeze(-1).expand(-1, -1, self._config.d_model))
        c_dec = torch.where(pm.unsqueeze(-1), 0.0, c_dec)

        # Carry last closed c_hat across chunk boundary without `.item()`
        last_cnt = closed_count[:, -1]  # (B,)
        next_prev_c = c_hat_table.gather(1, last_cnt.view(b_size, 1, 1).expand(-1, 1, self._config.d_model)).squeeze(1)
        if mutate_state:
            self.prev_c_hat = next_prev_c

        logits, dec_cache = self.decoder.forward(ids, c_dec, pm, dt, mutate_state=mutate_state)
        log_probs_f64 = torch.log_softmax(logits.to(torch.float64), dim=-1)
        probs = torch.exp(log_probs_f64).to(dt)

        return {
            "logits": logits,
            "log_probs_f64": log_probs_f64,
            "probs": probs,
            "enc_out": enc_out,
            "c_ctx": c_ctx,
            "trunk_cache": trunk_cache,
            "dec_cache": dec_cache,
            "pad_mask": pm,
        }

    @torch.no_grad()
    def _backbone_plasticity_scale(self) -> torch.Tensor | None:
        """Zero-sync Adaptive Backbone Plasticity Shield for shared backbone (Levels 6A, 7B & 7C)."""
        cfg = self._config
        use_v7b_shield = (cfg.backbone_eta_mult < 1.0) or (cfg.backbone_k_shield_power > 0.0)
        if not cfg.protect_backbone and not use_v7b_shield:
            return None
        k_sum = self.encoder.effective_stiffness() + self.decoder.effective_stiffness()
        for blk in self.blocks:
            k_sum = k_sum + blk.backbone_effective_stiffness()
        k_bar = k_sum / float(cfg.depth + 2)
        omk = torch.clamp(1.0 - k_bar, min=0.05, max=1.0)
        if not use_v7b_shield:
            return torch.clamp(omk, min=cfg.backbone_floor_mult, max=1.0)
        scale = omk if cfg.protect_backbone else torch.ones_like(omk)
        if cfg.backbone_k_shield_power > 0.0:
            scale = scale * omk.pow(cfg.backbone_k_shield_power)
        if cfg.backbone_eta_mult < 1.0:
            scale = scale * cfg.backbone_eta_mult
        return torch.clamp(scale, min=cfg.backbone_floor_mult, max=1.0)

    @torch.no_grad()
    def train_chunk(
        self,
        byte_ids: torch.Tensor,
        target_ids: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> ChunkStepResult:
        """Zero-Autograd, Zero-Sync parallel chunk training step (`(B, T)` bytes).

        If `target_ids is None`, uses next-byte autoregressive targets `byte_ids[:, 1:]` for inputs `byte_ids[:, :-1]`.
        """
        ids_raw = byte_ids.to(device=self._device, dtype=torch.long)
        if target_ids is None:
            if ids_raw.shape[1] < 2:
                raise ValueError("byte_ids must have length >= 2 when target_ids is None.")
            inp_ids = ids_raw[:, :-1]
            tgt_ids = ids_raw[:, 1:]
        else:
            inp_ids = ids_raw
            tgt_ids = target_ids.to(device=self._device, dtype=torch.long)
            if tgt_ids.shape != inp_ids.shape:
                raise ValueError(f"target_ids shape {tuple(tgt_ids.shape)} must match byte_ids {tuple(inp_ids.shape)}.")

        pm = (inp_ids == PAD_ID) if pad_mask is None else pad_mask.to(device=self._device, dtype=torch.bool)
        target_active = (~pm) & (tgt_ids != PAD_ID)

        fwd = self.forward(inp_ids, pad_mask=pm, mutate_state=True)
        logits = fwd["logits"]
        lp_f64 = fwd["log_probs_f64"]
        enc_out = fwd["enc_out"]
        trunk_cache = fwd["trunk_cache"]
        dec_cache = fwd["dec_cache"]
        assert isinstance(logits, torch.Tensor) and isinstance(lp_f64, torch.Tensor)
        assert isinstance(enc_out, dict) and isinstance(trunk_cache, dict) and isinstance(dec_cache, dict)

        cfg = self._config
        dt = self._compute_dtype

        # Decoder Cross-Entropy, BPB, & Vocabulary-Invariant E_norm (float64, 0-sync)
        safe_tgt = torch.where(target_active, tgt_ids, 0)
        nll = -lp_f64.gather(2, safe_tgt.unsqueeze(-1)).squeeze(-1)
        act_f64 = target_active.to(torch.float64)
        act_cnt = act_f64.sum().clamp(min=1.0)
        ce_loss = (nll * act_f64).sum() / act_cnt
        bpb = ce_loss / _LN2
        e_norm = ce_loss / self._log_vocab

        has_any = (act_f64.sum() > 0.0).to(torch.float64)
        e_fast_prev = self.e_fast_ema
        self.e_norm_ema = self.e_norm_ema + has_any * cfg.rho_e * (e_norm - self.e_norm_ema)
        self.e_fast_ema = self.e_fast_ema + has_any * cfg.rho_e_fast * (e_norm - self.e_fast_ema)
        self.encoder.update_entropy_ema(enc_out["entropies"], ~pm)

        # Telemetry counters on device (0-sync)
        n_bytes = (~pm).to(torch.int64).sum()
        n_patches = enc_out["b_mask"].to(torch.int64).sum()
        self._total_bytes = self._total_bytes + n_bytes
        self._total_patches = self._total_patches + n_patches
        comp_ratio = n_bytes.to(torch.float64) / n_patches.to(torch.float64).clamp(min=1.0)

        # Shared backbone gradual plasticity shield
        bb_plast = self._backbone_plasticity_scale()

        # 1. Decoder backward & spring update -> returns grad_c_dec: (B, T, d_model)
        probs = torch.exp(lp_f64).to(dt)
        y_oh = torch.zeros_like(probs)
        y_oh.scatter_(2, safe_tgt.unsqueeze(-1), 1.0)
        grad_logits = (probs - y_oh) * target_active.to(dt).unsqueeze(-1) * (1.0 / act_cnt).to(dt)

        grad_c_dec = self.decoder.backward_and_update(
            grad_logits=grad_logits,
            cache=dec_cache,
            target_active=target_active,
            lr=cfg.eta,
            e_norm_ema=self.e_norm_ema,
            alpha_k_scale=cfg.shared_alpha_k_mult,
            plasticity_scale=bb_plast,
            target_ids=safe_tgt,
        )

        # 2. Scatter-add Decoder error back to Trunk concepts (Section 2.3: scaled by 1 / sqrt(L_{m+1}))
        closed_count = enc_out["closed_count"]  # (B, T) in [0, C_cap]
        patch_valid = enc_out["patch_valid"]  # (B, C_cap)
        b_size, c_cap = patch_valid.shape
        from_chunk = target_active & (closed_count >= 1)
        trunk_slot = (closed_count - 1).clamp(0, c_cap - 1)

        grad_trunk = torch.zeros((b_size, c_cap, cfg.d_model), device=self._device, dtype=dt, requires_grad=False)
        grad_trunk.scatter_add_(
            1,
            trunk_slot.unsqueeze(-1).expand(-1, -1, cfg.d_model),
            torch.where(from_chunk.unsqueeze(-1), grad_c_dec, 0.0),
        )
        patch_byte_cnt = torch.zeros((b_size, c_cap), device=self._device, dtype=dt, requires_grad=False)
        patch_byte_cnt.scatter_add_(1, trunk_slot, from_chunk.to(dt))
        grad_trunk = grad_trunk / torch.sqrt(patch_byte_cnt.clamp(min=1.0)).unsqueeze(-1)
        grad_trunk = torch.where(patch_valid.unsqueeze(-1), grad_trunk, 0.0)

        # 3. Parallel Gauss-Seidel PC sweep over D trunk blocks + spring updates
        grad_z_patches, block_grads, grad_out_norm_g = self.backward_local_trunk(
            grad_trunk, trunk_cache, apply_token_clip=True
        )
        has_patches = (n_patches > 0).to(self._master_dtype)
        self.trunk_out_norm.spring_update(
            grad_out_norm_g, cfg.eta, self.e_norm_ema, cfg,
            alpha_k_scale=cfg.shared_alpha_k_mult, plasticity_scale=bb_plast, update_gate=has_patches,
        )
        block_caches = trunk_cache["block_caches"]
        assert isinstance(block_caches, list)
        for l_idx in range(cfg.depth - 1, -1, -1):
            self.blocks[l_idx].spring_update(
                block_grads[l_idx], block_caches[l_idx], cfg.eta,
                e_norm, self.e_norm_ema, e_fast_prev, self.e_fast_ema,
                backbone_plasticity=bb_plast, update_gate=has_patches,
            )

        # 4. Encoder dual local supervision (Local Byte CE + Layer-0 Trunk error)
        local_ce = self.encoder.backward_and_update(
            enc_out=enc_out,
            target_ids=tgt_ids,
            target_active=target_active,
            grad_z_patches=grad_z_patches,
            lr=cfg.eta,
            e_norm_ema=self.e_norm_ema,
            alpha_k_scale=cfg.shared_alpha_k_mult,
            plasticity_scale=bb_plast,
        )

        return ChunkStepResult(
            ce_loss=ce_loss,
            bpb=bpb,
            e_norm=e_norm,
            local_ce=local_ce,
            e_norm_ema=self.e_norm_ema.clone(),
            active_bytes=n_bytes,
            closed_patches=n_patches,
            compression_ratio=comp_ratio,
        )

    # -- Cold-Path Lifecycle, Hot-Plug, Relaxation, Evaluation, Generation --

    @torch.no_grad()
    def wake_experts(self, count: int, layer_indices: Sequence[int] | None = None) -> dict[int, list[int]]:
        """Wake up to `count` dormant experts across specified (or all) trunk layers with 0.0 perturbation."""
        targets = range(self._config.depth) if layer_indices is None else layer_indices
        out: dict[int, list[int]] = {}
        for l_idx in targets:
            out[int(l_idx)] = self.blocks[int(l_idx)].moe.wake_experts(count, self._gen)
        return out

    @torch.no_grad()
    def add_dormant_experts(self, num_new: int, layer_indices: Sequence[int] | None = None) -> dict[int, list[int]]:
        """Hot-Plug expand dormant experts across specified (or all) trunk layers with bitwise 0.0 perturbation."""
        targets = range(self._config.depth) if layer_indices is None else layer_indices
        out: dict[int, list[int]] = {}
        for l_idx in targets:
            out[int(l_idx)] = self.blocks[int(l_idx)].moe.add_dormant_experts(num_new, self._gen)
        return out

    @torch.no_grad()
    def relax(self, steps: int = 1) -> None:
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be an int >= 0, got {steps!r}.")
        if steps == 0:
            return
        eta_r = self._config.eta_rel
        gam = self._config.gamma
        self.encoder.relax(eta_r, gam, steps=steps)
        self.router_concept_norm.relax(eta_r, gam, steps=steps)
        for blk in self.blocks:
            blk.relax(eta_r, gam, steps=steps)
        self.trunk_out_norm.relax(eta_r, gam, steps=steps)
        self.decoder.relax(eta_r, gam, steps=steps)

    @torch.no_grad()
    def evaluate_bpb(self, byte_ids: torch.Tensor, chunk_size: int | None = None) -> dict[str, float]:
        """Strictly read-only BPB and compression evaluation over `(B, T)` byte sequences."""
        ids = byte_ids.to(device=self._device, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        b_size, total_len = ids.shape
        if total_len < 2:
            raise ValueError("byte_ids must have length >= 2.")

        self.reset_state(batch_size=b_size)
        step_len = (total_len - 1) if chunk_size is None else int(chunk_size)
        total_nll = 0.0
        total_active = 0
        total_bytes = 0
        total_patches = 0

        for start in range(0, total_len - 1, step_len):
            end = min(total_len - 1, start + step_len)
            inp = ids[:, start:end]
            tgt = ids[:, start + 1 : end + 1]
            pm = inp == PAD_ID
            act = (~pm) & (tgt != PAD_ID)
            fwd = self.forward(inp, pad_mask=pm, mutate_state=True)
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
            "e_norm": mean_ce / self._log_vocab,
            "compression_ratio": float(total_bytes) / float(max(1, total_patches)),
            "bytes": float(total_bytes),
            "patches": float(total_patches),
        }

    @torch.no_grad()
    def generate(
        self,
        prompt: str | Sequence[int],
        max_new_bytes: int,
        temperature: float = 0.0,
        eos_id: int | None = None,
    ) -> list[int]:
        """Strictly read-only byte-by-byte autoregressive generation."""
        if isinstance(prompt, str):
            prompt_ids = self.tokenizer.encode(prompt)
        else:
            prompt_ids = [int(x) for x in prompt]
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

        self.reset_state(batch_size=1)
        inp = torch.tensor([prompt_ids], device=self._device, dtype=torch.long)
        fwd = self.forward(inp, mutate_state=True)
        lp_f64 = fwd["log_probs_f64"]
        assert isinstance(lp_f64, torch.Tensor)
        last_lp = lp_f64[0, -1]

        generated: list[int] = []
        for step_idx in range(max_new_bytes):
            if temp_f <= 0.0:
                next_id = int(torch.argmax(last_lp).detach().cpu().item())
            else:
                scaled = last_lp / temp_f
                scaled = scaled - scaled.max()
                p_t = torch.exp(scaled)
                p_t = p_t / p_t.sum()
                next_id = int(torch.multinomial(p_t, num_samples=1, generator=self._gen).detach().cpu().item())

            generated.append(next_id)
            if eos_id is not None and next_id == int(eos_id):
                break
            if step_idx + 1 < max_new_bytes:
                nxt = torch.tensor([[next_id]], device=self._device, dtype=torch.long)
                fwd = self.forward(nxt, mutate_state=True)
                lp_f64 = fwd["log_probs_f64"]
                assert isinstance(lp_f64, torch.Tensor)
                last_lp = lp_f64[0, -1]
        return generated

    # -- Cold-Path Budget Audit & Capacity Report ----------------------------

    def parameter_breakdown(self) -> dict[str, object]:
        enc_p = self.encoder.num_params
        dec_body_p = self.decoder.num_params - self.decoder.vocab_head_params
        head_p = self.decoder.vocab_head_params
        norm_p = self.router_concept_norm.num_params + self.trunk_out_norm.num_params
        gd_p = sum(b.gd.num_params + b.norm_gd.num_params for b in self.blocks)
        moe_p = sum(b.moe.num_params + b.norm_moe.num_params for b in self.blocks)
        total = enc_p + dec_body_p + head_p + norm_p + gd_p + moe_p
        return {
            "total_params": total,
            "encoder_params": enc_p,
            "decoder_body_params": dec_body_p,
            "vocab_head_params": head_p,
            "vocab_head_share": float(head_p) / float(max(1, total)),
            "trunk_gated_delta_params": gd_p,
            "trunk_spring_moe_params": moe_p,
            "trunk_norm_params": norm_p,
        }

    def memory_mb(self) -> float:
        total = (
            self.sketch.memory_bytes()
            + self.encoder.memory_bytes()
            + self.router_concept_norm.memory_bytes()
            + self.trunk_out_norm.memory_bytes()
            + self.decoder.memory_bytes()
            + sum(b.memory_bytes() for b in self.blocks)
            + int(self.ctx_ema.nelement() * self.ctx_ema.element_size())
            + int(self.prev_c_hat.nelement() * self.prev_c_hat.element_size())
        )
        return float(total) / (1024.0 * 1024.0)

    @torch.no_grad()
    def capacity_report(self) -> dict[str, object]:
        per_layer = [blk.moe.state_summary() for blk in self.blocks]
        tot_b = int(self._total_bytes.detach().cpu().item())
        tot_p = int(self._total_patches.detach().cpu().item())
        bb_k = (
            float(self.encoder.effective_stiffness().detach().cpu().item())
            + float(self.decoder.effective_stiffness().detach().cpu().item())
            + sum(float(b.backbone_effective_stiffness().detach().cpu().item()) for b in self.blocks)
        ) / float(self._config.depth + 2)
        return {
            "schema_version": V6_SCHEMA_VERSION,
            "device": str(self._device),
            "compute_dtype": self._config.compute_dtype,
            "master_dtype": self._config.master_dtype,
            "memory_mb": self.memory_mb(),
            "e_norm_ema": float(self.e_norm_ema.detach().cpu().item()),
            "e_fast_ema": float(self.e_fast_ema.detach().cpu().item()),
            "compression_ratio": float(tot_b) / float(max(1, tot_p)) if tot_p > 0 else 0.0,
            "mean_k_backbone": bb_k,
            "layers": per_layer,
            "parameters": self.parameter_breakdown(),
        }

    # -- Atomic Cross-Device `.npz` Checkpointing with SHA-256 Verification --

    @torch.no_grad()
    def save_checkpoint(self, filepath: str | Path) -> Path:
        """Atomically persist all master spring tensors, MoE lifecycle/keys, and sketch SHA-256 (`allow_pickle=False`)."""
        target = Path(filepath)
        target.parent.mkdir(parents=True, exist_ok=True)

        metadata: dict[str, object] = {
            "schema_version": V6_SCHEMA_VERSION,
            "config": self._config.to_dict(),
            "seed": int(self._seed),
            "rng_device_type": str(self._device.type),
            "sketch_sha256": self.sketch.fingerprint_sha256,
            "layer_n_experts": [int(blk.moe.n_experts) for blk in self.blocks],
        }
        meta_bytes = np.frombuffer(json.dumps(metadata, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        rng_bytes = self._gen.get_state().detach().cpu().numpy().astype(np.uint8, copy=True)

        tensors: dict[str, torch.Tensor] = {}
        tensors.update(self.encoder.state_dict_arrays("enc_"))
        tensors.update(self.router_concept_norm.state_dict_arrays("rcn_"))
        for l_idx, blk in enumerate(self.blocks):
            tensors.update(blk.state_dict_arrays(f"b{l_idx}_"))
        tensors.update(self.trunk_out_norm.state_dict_arrays("ton_"))
        tensors.update(self.decoder.state_dict_arrays("dec_"))
        tensors["net_e_norm_ema"] = self.e_norm_ema
        tensors["net_e_fast_ema"] = self.e_fast_ema
        tensors["net_total_bytes"] = self._total_bytes
        tensors["net_total_patches"] = self._total_patches

        arrays: dict[str, np.ndarray] = {
            "metadata_utf8": meta_bytes,
            "rng_state_u8": rng_bytes,
        }
        for k, t in tensors.items():
            arrays[k] = t.detach().cpu().numpy()

        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            with open(tmp_path, "wb") as handle:
                np.savez(handle, **arrays)
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        return target

    @classmethod
    @torch.no_grad()
    def load_checkpoint(
        cls,
        filepath: str | Path,
        device: str | torch.device | None = None,
        compute_dtype: str | None = None,
        use_triton: str | None = None,
    ) -> SpringV6Network:
        """Load `SpringV6Network` across devices/dtypes with strict SHA-256 verification and zeroed working memory."""
        source = Path(filepath)
        with np.load(source, allow_pickle=False) as data:
            if "metadata_utf8" not in data:
                raise ValueError("Level 6A checkpoint is missing 'metadata_utf8'.")
            metadata = json.loads(data["metadata_utf8"].tobytes().decode("utf-8"))

            ver = metadata.get("schema_version")
            if ver != V6_SCHEMA_VERSION:
                raise ValueError(f"Unsupported checkpoint schema_version {ver!r}; expected {V6_SCHEMA_VERSION!r}.")

            cfg_dict = dict(metadata["config"])
            if device is not None:
                cfg_dict["device"] = str(torch.device(device))
            if compute_dtype is not None:
                cfg_dict["compute_dtype"] = str(compute_dtype)
            if use_triton is not None:
                cfg_dict["use_triton"] = str(use_triton)
            elif cfg_dict.get("use_triton") == "on" and (
                (device is not None and torch.device(device).type == "cpu")
                or str(cfg_dict.get("compute_dtype", "")) == "float64"
            ):
                cfg_dict["use_triton"] = "auto"
            try:
                cfg = SpringV6Config.from_dict(cfg_dict)
            except TypeError as exc:
                raise ValueError(f"Incompatible Level 6A checkpoint config fields: {exc}") from exc

            seed = int(metadata.get("seed", 0))
            net = cls(config=cfg, seed=seed)

            expected_fp = metadata.get("sketch_sha256")
            if not isinstance(expected_fp, str) or net.sketch.fingerprint_sha256 != expected_fp:
                raise ValueError(
                    f"FrozenByteNgramSketch SHA-256 mismatch: expected {expected_fp!r}, "
                    f"got {net.sketch.fingerprint_sha256!r}."
                )

            loaded_tensors: dict[str, torch.Tensor] = {}
            for key in data.files:
                if key in ("metadata_utf8", "rng_state_u8"):
                    continue
                loaded_tensors[key] = torch.tensor(data[key], device=net.device, requires_grad=False)

            layer_n_exp = metadata.get("layer_n_experts", [cfg.n_routed_experts] * cfg.depth)
            net.encoder.load_state_arrays(loaded_tensors, "enc_")
            net.router_concept_norm.load_state_arrays(loaded_tensors, "rcn_")
            for l_idx, blk in enumerate(net.blocks):
                blk.load_state_arrays(loaded_tensors, f"b{l_idx}_", n_experts=int(layer_n_exp[l_idx]), generator=net._gen)
            net.trunk_out_norm.load_state_arrays(loaded_tensors, "ton_")
            net.decoder.load_state_arrays(loaded_tensors, "dec_")
            net.e_norm_ema = loaded_tensors["net_e_norm_ema"].to(device=net.device, dtype=torch.float64)
            if "net_e_fast_ema" not in loaded_tensors:
                raise ValueError("Incompatible Level 6A checkpoint missing 'net_e_fast_ema'.")
            net.e_fast_ema = loaded_tensors["net_e_fast_ema"].to(device=net.device, dtype=torch.float64)
            net._total_bytes = loaded_tensors["net_total_bytes"].to(device=net.device, dtype=torch.int64)
            net._total_patches = loaded_tensors["net_total_patches"].to(device=net.device, dtype=torch.int64)

            saved_dev = metadata.get("rng_device_type", "cpu")
            if "rng_state_u8" in data and saved_dev == net.device.type:
                rng_t = torch.tensor(data["rng_state_u8"], dtype=torch.uint8, device="cpu")
                net._gen.set_state(rng_t)
            else:
                net._gen.manual_seed(seed)

        net.reset_state(batch_size=1)
        return net


@torch.no_grad()
def _blend_block_grads(g1: dict[str, object], g2: dict[str, object]) -> dict[str, object]:
    """Elementwise 0.5*(g1 + g2) blend for K_pc=2 Gauss-Seidel accumulation (zero-sync)."""
    out: dict[str, object] = {}
    for k, v1 in g1.items():
        v2 = g2[k]
        if isinstance(v1, torch.Tensor) and isinstance(v2, torch.Tensor):
            out[k] = 0.5 * (v1 + v2)
        elif isinstance(v1, dict) and isinstance(v2, dict):
            out[k] = _blend_block_grads(v1, v2)
        elif isinstance(v1, list) and isinstance(v2, list):
            out[k] = [_blend_block_grads(a, b) for a, b in zip(v1, v2, strict=True)]
        else:
            out[k] = v1
    return out

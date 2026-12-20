"""Zero-Autograd, Zero-Sync Master Spring Primitives & Exact RMSNorm Jacobian for Level 6A (v6.0.0-locked).

Every method in this module obeys BOTH guards:
  1. Zero Autograd (`requires_grad=False`, `@torch.no_grad()`, zero `torch.nn` / `autograd`).
  2. Zero Blocking GPU Syncs in hot paths (zero `.item()`, `.cpu()`, `.numpy()`, `.tolist()`).
"""

from __future__ import annotations

import math

import torch

from .config import SpringV6Config
from .triton_kernels import (
    should_use_triton,
    triton_adaptive_spring_update,
    triton_adaptive_spring_vector_update,
    triton_implicit_euler_spring_update,
)

_STIFF_MIN: float = 0.0
_STIFF_MAX: float = 1.0
_TOP_DECILE_DIV: int = 10
_TWO: float = 2.0
_EPS1_RMS: float = 1e-30
_EPS2_RMS: float = 1e-12


@torch.no_grad()
def clip_token_norm(x: torch.Tensor, max_norm: float, eps: float = 1e-6) -> torch.Tensor:
    """Per-token L2 norm clipping applied BEFORE GEMM (eliminates 3D `(B, V, H)` / `(B, H, H)` outer products)."""
    norms = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps * eps)
    scale = torch.clamp(max_norm / norms, max=1.0)
    return x * scale


@torch.no_grad()
def clip_matrix_grad(grad: torch.Tensor, max_val: float) -> torch.Tensor:
    """Light elementwise matrix gradient clamp applied AFTER GEMM."""
    return torch.clamp(grad, -max_val, max_val)


@torch.no_grad()
def l2_normalize_with_radius(x: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth exact L2 normalization returning `(x_hat, r)` where `r = sqrt(||x||_2^2 + eps^2)`."""
    r = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps * eps)
    return x / r, r


@torch.no_grad()
def l2_normalize_backward(
    x_hat: torch.Tensor,
    r: torch.Tensor,
    grad_x_hat: torch.Tensor,
) -> torch.Tensor:
    """Exact Jacobian of `x_hat = x / sqrt(||x||_2^2 + eps^2)`."""
    dot = (grad_x_hat * x_hat).sum(dim=-1, keepdim=True)
    return (grad_x_hat - x_hat * dot) / r


@torch.no_grad()
def silu_forward_and_deriv(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact `SiLU(z) = z * sigmoid(z)` and its exact derivative `sigmoid(z) * (1 + z * (1 - sigmoid(z)))`."""
    sig = torch.sigmoid(torch.clamp(z, -30.0, 30.0))
    out = z * sig
    deriv = sig * (1.0 + z * (1.0 - sig))
    return out, deriv


def _default_adapt_m_dtype(device: torch.device, master_dtype: torch.dtype) -> torch.dtype:
    """Select native CUDA `bfloat16` momentum on SM >= 8.0 GPUs (A100/L4/H100); else `master_dtype`."""
    if device.type == "cuda" and master_dtype == torch.float32 and torch.cuda.is_available():
        try:
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            native_bf16 = bool(torch.cuda.is_bf16_supported()) and torch.cuda.get_device_capability(device)[0] >= 8
        if native_bf16:
            return torch.bfloat16
    return master_dtype


class SpringMatrix:
    """Master-precision (`float32` or `float64`) 3-state elastic spring matrix `(W, W0, K, U)`."""

    @torch.no_grad()
    def __init__(
        self,
        out_dim: int,
        in_dim: int,
        device: torch.device,
        master_dtype: torch.dtype,
        generator: torch.Generator | None = None,
        init_std: float | None = None,
        zero_init: bool = False,
    ) -> None:
        self.out_dim: int = out_dim
        self.in_dim: int = in_dim
        self.device: torch.device = device
        self.master_dtype: torch.dtype = master_dtype
        self._top_m: int = max(1, (in_dim + _TOP_DECILE_DIV - 1) // _TOP_DECILE_DIV)

        if zero_init:
            w = torch.zeros((out_dim, in_dim), device=device, dtype=master_dtype, requires_grad=False)
        else:
            std = (1.0 / math.sqrt(float(max(1, in_dim)))) if init_std is None else float(init_std)
            w = (
                torch.randn((out_dim, in_dim), generator=generator, device=device, dtype=master_dtype)
                * std
            )

        self.W: torch.Tensor = w
        self.W0: torch.Tensor = w.clone()
        self.K: torch.Tensor = torch.zeros((out_dim, in_dim), device=device, dtype=master_dtype, requires_grad=False)
        self.U: torch.Tensor = torch.zeros((out_dim, in_dim), device=device, dtype=master_dtype, requires_grad=False)
        # Opt-in Level 7A factored-RMS momentum buffers (allocated ONLY when spring_optimizer == "factored_rms_mom")
        self._adapt_r: torch.Tensor | None = None
        self._adapt_c: torch.Tensor | None = None
        self._adapt_m: torch.Tensor | None = None
        self._adapt_s: torch.Tensor | None = None
        self._adapt_s_glob: torch.Tensor | None = None

    @torch.no_grad()
    def init_adaptive_state(self, m_dtype: torch.dtype | None = None) -> None:
        """Allocate zero-initialized factored-RMS momentum state `(r, c, M, s, s_glob)` (`~+13%` memory on CUDA)."""
        m_dt = _default_adapt_m_dtype(self.device, self.master_dtype) if m_dtype is None else m_dtype
        dt = self.master_dtype
        self._adapt_r = torch.zeros((self.out_dim,), device=self.device, dtype=dt, requires_grad=False)
        self._adapt_c = torch.zeros((self.in_dim,), device=self.device, dtype=dt, requires_grad=False)
        self._adapt_m = torch.zeros((self.out_dim, self.in_dim), device=self.device, dtype=m_dt, requires_grad=False)
        self._adapt_s = torch.zeros((self.out_dim,), device=self.device, dtype=dt, requires_grad=False)
        self._adapt_s_glob = torch.zeros((), device=self.device, dtype=dt, requires_grad=False)

    @property
    def num_params(self) -> int:
        return self.out_dim * self.in_dim

    @torch.no_grad()
    def weight(self, compute_dtype: torch.dtype) -> torch.Tensor:
        if self.W.dtype == compute_dtype:
            return self.W
        return self.W.to(compute_dtype)

    @torch.no_grad()
    def reset_full_rank(self, generator: torch.Generator, init_std: float | None = None) -> None:
        """Re-initialize full-rank weights with soft zero stiffness/activity (for Silent Wake)."""
        std = (1.0 / math.sqrt(float(max(1, self.in_dim)))) if init_std is None else float(init_std)
        w = torch.randn(
            (self.out_dim, self.in_dim), generator=generator, device=self.device, dtype=self.master_dtype
        ) * std
        self.W.copy_(w)
        self.W0.copy_(w)
        self.K.zero_()
        self.U.zero_()
        if self._adapt_r is not None:
            self._adapt_r.zero_()
            assert self._adapt_c is not None and self._adapt_m is not None
            assert self._adapt_s is not None and self._adapt_s_glob is not None
            self._adapt_c.zero_()
            self._adapt_m.zero_()
            self._adapt_s.zero_()
            self._adapt_s_glob.zero_()

    @torch.no_grad()
    def effective_stiffness_rows(self) -> torch.Tensor:
        """Per-row top-decile effective stiffness via `torch.topk(..., sorted=False)` (0-sync)."""
        return torch.topk(self.K, k=self._top_m, dim=-1, sorted=False).values.mean(dim=-1)

    @torch.no_grad()
    def effective_stiffness(self) -> torch.Tensor:
        """0-D master-dtype scalar mean top-decile stiffness (0-sync)."""
        return self.effective_stiffness_rows().mean()

    @torch.no_grad()
    def relax(self, eta_rel: float, gamma: float, steps: int = 1) -> None:
        """Elastic relaxation pulling fast weight `W` toward anchor `W0` proportionally to `K`."""
        if steps <= 0 or gamma <= 0.0:
            return
        k_c = torch.clamp(self.K, _STIFF_MIN, _STIFF_MAX)
        sp = eta_rel * gamma * k_c
        den = 1.0 + sp
        w = self.W
        for _ in range(steps):
            w = (w + sp * self.W0) / den
        self.W = w

    @torch.no_grad()
    def spring_update(
        self,
        grad: torch.Tensor,
        activity_in: torch.Tensor,
        lr: float | torch.Tensor,
        e_norm_ema: torch.Tensor,
        cfg: SpringV6Config,
        alpha_k_scale: float = 1.0,
        plasticity_scale: torch.Tensor | None = None,
        update_gate: torch.Tensor | None = None,
        k_update_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Zero-sync Implicit Euler + Quartic Anchor Shield + Triple-Gated Stiffness update.

        Returns per-row effective stiffness `(out_dim,)` for paired bias cap.
        """
        use_tri = should_use_triton(cfg.use_triton, self.W)
        if use_tri and cfg.use_triton != "on":
            use_tri = self.W.dtype == torch.float32 and self.in_dim <= 2048
        if use_tri:
            if cfg.spring_optimizer == "factored_rms_mom":
                if self._adapt_r is None:
                    self.init_adaptive_state()
                assert (
                    self._adapt_r is not None
                    and self._adapt_c is not None
                    and self._adapt_m is not None
                    and self._adapt_s is not None
                    and self._adapt_s_glob is not None
                )
                triton_adaptive_spring_update(
                    self.W, self.W0, self.K, self.U,
                    self._adapt_r, self._adapt_c, self._adapt_m, self._adapt_s, self._adapt_s_glob,
                    grad, activity_in, lr, e_norm_ema, cfg,
                    alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale,
                    update_gate=update_gate, k_update_gate=k_update_gate,
                )
            else:
                triton_implicit_euler_spring_update(
                    self.W, self.W0, self.K, self.U,
                    grad, activity_in, lr, e_norm_ema, cfg,
                    alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale,
                    update_gate=update_gate, k_update_gate=k_update_gate,
                )
            return self.effective_stiffness_rows()

        dt = self.master_dtype
        act_m = activity_in.to(dt)
        lr_t = lr.to(dt) if isinstance(lr, torch.Tensor) else torch.tensor(float(lr), device=self.device, dtype=dt)
        if update_gate is not None:
            gate = update_gate.to(dt)
            if gate.ndim == 1 and gate.numel() == self.out_dim:
                gate = gate.unsqueeze(1)
        else:
            gate = torch.ones((), device=self.device, dtype=dt)
        if k_update_gate is not None:
            kg_raw = k_update_gate.to(dt)
            if kg_raw.ndim == 1 and kg_raw.numel() == self.out_dim:
                kg_raw = kg_raw.unsqueeze(1)
            k_gate = gate * kg_raw
        else:
            k_gate = gate

        eta_drive = lr_t if plasticity_scale is None else lr_t * torch.clamp(plasticity_scale.to(dt), 0.0, 1.0)
        k_curr = torch.clamp(self.K, _STIFF_MIN, _STIFF_MAX)
        sp = lr_t * cfg.gamma * k_curr

        if cfg.spring_optimizer == "factored_rms_mom":
            if self._adapt_r is None:
                self.init_adaptive_state()
            assert (
                self._adapt_r is not None
                and self._adapt_c is not None
                and self._adapt_m is not None
                and self._adapt_s is not None
                and self._adapt_s_glob is not None
            )
            g_raw = grad.to(dt)
            gate_row = gate.reshape(1).expand(self.out_dim) if gate.numel() == 1 else gate.reshape(self.out_dim)
            gate_2d = gate_row.unsqueeze(1)
            g_glob = gate_row.mean()
            row_active = gate_row > 0.0
            row_active_2d = row_active.unsqueeze(1)

            s_next = torch.where(row_active, self._adapt_s + gate_row, self._adapt_s)
            s_glob_next = torch.where(g_glob > 0.0, self._adapt_s_glob + g_glob, self._adapt_s_glob)

            one_m_b2 = 1.0 - cfg.spring_beta2
            g_sq = g_raw * g_raw + _EPS1_RMS
            r_mean = g_sq.mean(dim=1)
            c_mean = g_sq.mean(dim=0)
            r_alpha = one_m_b2 * gate_row
            c_alpha = one_m_b2 * g_glob
            r_next = torch.where(row_active, (1.0 - r_alpha) * self._adapt_r + r_alpha * r_mean, self._adapt_r)
            c_next = torch.where(g_glob > 0.0, (1.0 - c_alpha) * self._adapt_c + c_alpha * c_mean, self._adapt_c)

            b2_t = torch.tensor(cfg.spring_beta2, device=self.device, dtype=dt)
            b2_row = (1.0 - torch.pow(b2_t, torch.clamp(s_next, min=1.0))).clamp(min=_EPS2_RMS)
            b2_glob = (1.0 - torch.pow(b2_t, torch.clamp(s_glob_next, min=1.0))).clamp(min=_EPS2_RMS)
            r_hat = r_next / b2_row
            c_hat = c_next / b2_glob
            r_hat_mean = r_hat.mean().clamp(min=_EPS2_RMS)
            v_hat = (r_hat.unsqueeze(1) * c_hat.unsqueeze(0)) / r_hat_mean

            u = g_raw / (torch.sqrt(v_hat) + cfg.spring_rms_eps)
            rms_u = torch.sqrt((u * u).mean(dim=-1, keepdim=True))
            u_tilde = u / torch.clamp(rms_u / cfg.spring_rms_clip, min=1.0)

            m_prev_f = self._adapt_m.to(dt)
            b1_eff = cfg.spring_beta1 * (1.0 - cfg.spring_momentum_k_damp * k_curr)
            m_cand = (1.0 - gate_2d) * m_prev_f + gate_2d * (b1_eff * m_prev_f + (1.0 - cfg.spring_beta1) * u_tilde)
            m_next_stored = torch.where(row_active_2d, m_cand.to(self._adapt_m.dtype), self._adapt_m)
            m_next_f = m_next_stored.to(dt)

            if cfg.spring_beta1 > 0.0:
                b1_t = torch.tensor(cfg.spring_beta1, device=self.device, dtype=dt)
                b1_corr = (1.0 - torch.pow(b1_t, torch.clamp(s_next, min=1.0))).clamp(min=_EPS2_RMS).unsqueeze(1)
            else:
                b1_corr = torch.ones((self.out_dim, 1), device=self.device, dtype=dt)
            delta_adapt = torch.clamp(m_next_f / b1_corr, -cfg.matrix_grad_clip, cfg.matrix_grad_clip)

            eta_adapt_drive = eta_drive * cfg.spring_eta_adapt_scale
            w_cand = (self.W - eta_adapt_drive * delta_adapt + sp * self.W0) / (1.0 + sp)
            w_next = torch.where(row_active_2d, self.W + gate_2d * (w_cand - self.W), self.W)

            self._adapt_r = r_next
            self._adapt_c = c_next
            self._adapt_m = m_next_stored
            self._adapt_s = s_next
            self._adapt_s_glob = s_glob_next
        else:
            g_m = clip_matrix_grad(grad.to(dt), cfg.matrix_grad_clip)
            w_cand = (self.W - eta_drive * g_m + sp * self.W0) / (1.0 + sp)
            w_next = self.W + gate * (w_cand - self.W)

        shield = torch.clamp(1.0 - k_curr, min=0.0).pow(cfg.shield_power)
        w0_cand = self.W0 + cfg.beta * shield * (w_next - self.W0)
        w0_next = self.W0 + gate * (w0_cand - self.W0)

        u_cand = (1.0 - cfg.rho_u) * self.U + cfg.rho_u * (torch.abs(w_next) * act_m.unsqueeze(0))
        u_next = self.U + gate * (u_cand - self.U)

        u_max = u_next.max(dim=-1, keepdim=True).values
        denom = torch.clamp(u_max, min=cfg.u_scale) - cfg.u_floor + cfg.eps_z
        s_sel = torch.clamp((u_next - cfg.u_floor) / denom, 0.0, 1.0)

        g_err = torch.exp(-e_norm_ema.to(dt) / (_TWO * cfg.sigma_e * cfg.sigma_e))
        diff = w_next - w0_next
        g_align = torch.exp(-(diff * diff) / (_TWO * cfg.sigma_a * cfg.sigma_a))

        ak = cfg.alpha_k * alpha_k_scale
        k_cand = torch.clamp(k_curr + ak * (1.0 - k_curr) * g_err * g_align * s_sel, _STIFF_MIN, _STIFF_MAX)
        k_next = k_curr + k_gate * (k_cand - k_curr)

        self.W = w_next
        self.W0 = w0_next
        self.K = k_next
        self.U = u_next
        return self.effective_stiffness_rows()

    def memory_bytes(self) -> int:
        tensors: list[torch.Tensor] = [self.W, self.W0, self.K, self.U]
        if self._adapt_r is not None:
            assert (
                self._adapt_c is not None
                and self._adapt_m is not None
                and self._adapt_s is not None
                and self._adapt_s_glob is not None
            )
            tensors.extend([self._adapt_r, self._adapt_c, self._adapt_m, self._adapt_s, self._adapt_s_glob])
        return sum(int(t.nelement() * t.element_size()) for t in tensors)

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            f"{prefix}W": self.W,
            f"{prefix}W0": self.W0,
            f"{prefix}K": self.K,
            f"{prefix}U": self.U,
        }
        if self._adapt_r is not None:
            assert (
                self._adapt_c is not None
                and self._adapt_m is not None
                and self._adapt_s is not None
                and self._adapt_s_glob is not None
            )
            out[f"{prefix}adapt_r"] = self._adapt_r
            out[f"{prefix}adapt_c"] = self._adapt_c
            out[f"{prefix}adapt_s"] = self._adapt_s
            out[f"{prefix}adapt_s_glob"] = self._adapt_s_glob
            if self._adapt_m.dtype == torch.bfloat16:
                out[f"{prefix}adapt_m_bf16_i16"] = self._adapt_m.view(torch.int16)
            else:
                out[f"{prefix}adapt_m"] = self._adapt_m
        return out

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str) -> None:
        self.W = arrays[f"{prefix}W"].to(device=self.device, dtype=self.master_dtype)
        self.W0 = arrays[f"{prefix}W0"].to(device=self.device, dtype=self.master_dtype)
        self.K = arrays[f"{prefix}K"].to(device=self.device, dtype=self.master_dtype)
        self.U = arrays[f"{prefix}U"].to(device=self.device, dtype=self.master_dtype)
        if f"{prefix}adapt_r" in arrays:
            self._adapt_r = arrays[f"{prefix}adapt_r"].to(device=self.device, dtype=self.master_dtype)
            self._adapt_c = arrays[f"{prefix}adapt_c"].to(device=self.device, dtype=self.master_dtype)
            self._adapt_s = arrays[f"{prefix}adapt_s"].to(device=self.device, dtype=self.master_dtype)
            self._adapt_s_glob = arrays[f"{prefix}adapt_s_glob"].to(device=self.device, dtype=self.master_dtype)
            target_m_dt = _default_adapt_m_dtype(self.device, self.master_dtype)
            if f"{prefix}adapt_m_bf16_i16" in arrays:
                m_loaded = arrays[f"{prefix}adapt_m_bf16_i16"].to(device=self.device, dtype=torch.int16).view(
                    torch.bfloat16
                )
                self._adapt_m = m_loaded.to(dtype=target_m_dt)
            else:
                self._adapt_m = arrays[f"{prefix}adapt_m"].to(device=self.device, dtype=target_m_dt)
        else:
            self._adapt_r = None
            self._adapt_c = None
            self._adapt_m = None
            self._adapt_s = None
            self._adapt_s_glob = None


class SpringVector:
    """Master-precision (`float32` or `float64`) 3-state elastic spring vector `(b, b0, kb)`."""

    @torch.no_grad()
    def __init__(
        self,
        dim: int,
        device: torch.device,
        master_dtype: torch.dtype,
        init_val: float | torch.Tensor = 0.0,
    ) -> None:
        self.dim: int = dim
        self.device: torch.device = device
        self.master_dtype: torch.dtype = master_dtype
        if isinstance(init_val, torch.Tensor):
            b = init_val.to(device=device, dtype=master_dtype).clone()
        else:
            b = torch.full((dim,), float(init_val), device=device, dtype=master_dtype, requires_grad=False)
        self.b: torch.Tensor = b
        self.b0: torch.Tensor = b.clone()
        self.kb: torch.Tensor = torch.zeros((dim,), device=device, dtype=master_dtype, requires_grad=False)
        # Opt-in Level 7A vector RMS momentum buffers (allocated ONLY when spring_optimizer == "factored_rms_mom")
        self._adapt_v: torch.Tensor | None = None
        self._adapt_m: torch.Tensor | None = None
        self._adapt_s: torch.Tensor | None = None

    @torch.no_grad()
    def init_adaptive_state(self) -> None:
        """Allocate zero-initialized vector RMS momentum state `(v, m, s)` in master precision."""
        dt = self.master_dtype
        self._adapt_v = torch.zeros((self.dim,), device=self.device, dtype=dt, requires_grad=False)
        self._adapt_m = torch.zeros((self.dim,), device=self.device, dtype=dt, requires_grad=False)
        self._adapt_s = torch.zeros((self.dim,), device=self.device, dtype=dt, requires_grad=False)

    @property
    def num_params(self) -> int:
        return self.dim

    @torch.no_grad()
    def value(self, compute_dtype: torch.dtype) -> torch.Tensor:
        if self.b.dtype == compute_dtype:
            return self.b
        return self.b.to(compute_dtype)

    @torch.no_grad()
    def reset_value(self, init_val: float = 0.0) -> None:
        self.b.fill_(float(init_val))
        self.b0.fill_(float(init_val))
        self.kb.zero_()
        if self._adapt_v is not None:
            assert self._adapt_m is not None and self._adapt_s is not None
            self._adapt_v.zero_()
            self._adapt_m.zero_()
            self._adapt_s.zero_()

    @torch.no_grad()
    def effective_stiffness(self) -> torch.Tensor:
        return self.kb.mean()

    @torch.no_grad()
    def relax(self, eta_rel: float, gamma: float, steps: int = 1) -> None:
        if steps <= 0 or gamma <= 0.0:
            return
        k_c = torch.clamp(self.kb, _STIFF_MIN, _STIFF_MAX)
        sp = eta_rel * gamma * k_c
        den = 1.0 + sp
        b = self.b
        for _ in range(steps):
            b = (b + sp * self.b0) / den
        self.b = b

    @torch.no_grad()
    def spring_update(
        self,
        grad: torch.Tensor,
        lr: float | torch.Tensor,
        e_norm_ema: torch.Tensor,
        cfg: SpringV6Config,
        alpha_k_scale: float = 1.0,
        k_cap: torch.Tensor | None = None,
        plasticity_scale: torch.Tensor | None = None,
        update_gate: torch.Tensor | None = None,
    ) -> None:
        """Zero-sync Implicit Euler + Quartic Anchor Shield update for protected bias / RMSNorm gain."""
        if cfg.spring_optimizer == "factored_rms_mom":
            use_tri = should_use_triton(cfg.use_triton, self.b)
            if use_tri and cfg.use_triton != "on":
                use_tri = self.b.dtype == torch.float32 and self.dim <= 2048
            if use_tri:
                if self._adapt_v is None:
                    self.init_adaptive_state()
                assert self._adapt_v is not None and self._adapt_m is not None and self._adapt_s is not None
                triton_adaptive_spring_vector_update(
                    self.b, self.b0, self.kb, self._adapt_v, self._adapt_m, self._adapt_s,
                    grad, lr, e_norm_ema, cfg,
                    alpha_k_scale=alpha_k_scale, k_cap=k_cap,
                    plasticity_scale=plasticity_scale, update_gate=update_gate,
                )
                return

        dt = self.master_dtype
        lr_t = lr.to(dt) if isinstance(lr, torch.Tensor) else torch.tensor(float(lr), device=self.device, dtype=dt)
        gate = (
            update_gate.to(dt)
            if update_gate is not None
            else torch.ones((), device=self.device, dtype=dt)
        )
        eta_drive = lr_t if plasticity_scale is None else lr_t * torch.clamp(plasticity_scale.to(dt), 0.0, 1.0)
        kb_curr = torch.clamp(self.kb, _STIFF_MIN, _STIFF_MAX)
        sp = lr_t * cfg.gamma * kb_curr

        if cfg.spring_optimizer == "factored_rms_mom":
            if self._adapt_v is None:
                self.init_adaptive_state()
            assert self._adapt_v is not None and self._adapt_m is not None and self._adapt_s is not None
            g_raw = grad.to(dt)
            gate_v = gate.reshape(1).expand(self.dim) if gate.numel() == 1 else gate.reshape(self.dim)
            active_v = gate_v > 0.0

            s_next = torch.where(active_v, self._adapt_s + gate_v, self._adapt_s)
            v_alpha = (1.0 - cfg.spring_beta2) * gate_v
            v_next = torch.where(
                active_v,
                (1.0 - v_alpha) * self._adapt_v + v_alpha * (g_raw * g_raw + _EPS1_RMS),
                self._adapt_v,
            )

            b2_t = torch.tensor(cfg.spring_beta2, device=self.device, dtype=dt)
            b2_v = (1.0 - torch.pow(b2_t, torch.clamp(s_next, min=1.0))).clamp(min=_EPS2_RMS)
            v_hat = v_next / b2_v

            u = torch.where(active_v, g_raw / (torch.sqrt(v_hat) + cfg.spring_rms_eps), 0.0)
            rms_u = torch.sqrt((u * u).sum() / active_v.to(dt).sum().clamp(min=1.0))
            u_tilde = u / torch.clamp(rms_u / cfg.spring_rms_clip, min=1.0)

            b1_eff = cfg.spring_beta1 * (1.0 - cfg.spring_momentum_k_damp * kb_curr)
            m_cand = (1.0 - gate_v) * self._adapt_m + gate_v * (
                b1_eff * self._adapt_m + (1.0 - cfg.spring_beta1) * u_tilde
            )
            m_next = torch.where(active_v, m_cand, self._adapt_m)

            if cfg.spring_beta1 > 0.0:
                b1_t = torch.tensor(cfg.spring_beta1, device=self.device, dtype=dt)
                b1_corr = (1.0 - torch.pow(b1_t, torch.clamp(s_next, min=1.0))).clamp(min=_EPS2_RMS)
            else:
                b1_corr = torch.ones((self.dim,), device=self.device, dtype=dt)
            delta_adapt = torch.clamp(m_next / b1_corr, -cfg.matrix_grad_clip, cfg.matrix_grad_clip)

            eta_adapt_drive = eta_drive * cfg.spring_eta_adapt_scale
            b_cand = (self.b - eta_adapt_drive * delta_adapt + sp * self.b0) / (1.0 + sp)
            b_next = torch.where(active_v, self.b + gate_v * (b_cand - self.b), self.b)

            self._adapt_v = v_next
            self._adapt_m = m_next
            self._adapt_s = s_next
        else:
            g_m = clip_matrix_grad(grad.to(dt), cfg.matrix_grad_clip)
            b_cand = (self.b - eta_drive * g_m + sp * self.b0) / (1.0 + sp)
            b_next = self.b + gate * (b_cand - self.b)

        shield = torch.clamp(1.0 - kb_curr, min=0.0).pow(cfg.shield_power)
        b0_cand = self.b0 + cfg.beta * shield * (b_next - self.b0)
        b0_next = self.b0 + gate * (b0_cand - self.b0)

        g_err = torch.exp(-e_norm_ema.to(dt) / (_TWO * cfg.sigma_e * cfg.sigma_e))
        diff = b_next - b0_next
        g_align = torch.exp(-(diff * diff) / (_TWO * cfg.sigma_a * cfg.sigma_a))

        ak = cfg.alpha_k * alpha_k_scale
        kb_raw = kb_curr + ak * (1.0 - kb_curr) * g_err * g_align
        if k_cap is not None:
            kb_cand = torch.clamp(torch.maximum(kb_curr, torch.minimum(k_cap.to(dt), kb_raw)), _STIFF_MIN, _STIFF_MAX)
        else:
            kb_cand = torch.clamp(kb_raw, _STIFF_MIN, _STIFF_MAX)
        kb_next = kb_curr + gate * (kb_cand - kb_curr)

        self.b = b_next
        self.b0 = b0_next
        self.kb = kb_next

    def memory_bytes(self) -> int:
        tensors: list[torch.Tensor] = [self.b, self.b0, self.kb]
        if self._adapt_v is not None:
            assert self._adapt_m is not None and self._adapt_s is not None
            tensors.extend([self._adapt_v, self._adapt_m, self._adapt_s])
        return sum(int(t.nelement() * t.element_size()) for t in tensors)

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            f"{prefix}b": self.b,
            f"{prefix}b0": self.b0,
            f"{prefix}kb": self.kb,
        }
        if self._adapt_v is not None:
            assert self._adapt_m is not None and self._adapt_s is not None
            out[f"{prefix}adapt_v"] = self._adapt_v
            out[f"{prefix}adapt_m"] = self._adapt_m
            out[f"{prefix}adapt_s"] = self._adapt_s
        return out

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str) -> None:
        self.b = arrays[f"{prefix}b"].to(device=self.device, dtype=self.master_dtype)
        self.b0 = arrays[f"{prefix}b0"].to(device=self.device, dtype=self.master_dtype)
        self.kb = arrays[f"{prefix}kb"].to(device=self.device, dtype=self.master_dtype)
        if f"{prefix}adapt_v" in arrays:
            self._adapt_v = arrays[f"{prefix}adapt_v"].to(device=self.device, dtype=self.master_dtype)
            self._adapt_m = arrays[f"{prefix}adapt_m"].to(device=self.device, dtype=self.master_dtype)
            self._adapt_s = arrays[f"{prefix}adapt_s"].to(device=self.device, dtype=self.master_dtype)
        else:
            self._adapt_v = None
            self._adapt_m = None
            self._adapt_s = None


class RMSNorm:
    """Zero-Autograd RMSNorm with exact Section 4 Jacobian (`delta_x`, `delta_g`) and elastic gain spring."""

    @torch.no_grad()
    def __init__(
        self,
        dim: int,
        eps: float,
        device: torch.device,
        master_dtype: torch.dtype,
    ) -> None:
        self.dim: int = dim
        self.eps: float = float(eps)
        self.gain: SpringVector = SpringVector(dim, device=device, master_dtype=master_dtype, init_val=1.0)

    @property
    def num_params(self) -> int:
        return self.gain.num_params

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(y, r)` where `r = sqrt(mean(x^2) + eps)` and `y = g * (x / r)`."""
        dt = x.dtype
        r = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
        g = self.gain.value(dt)
        y = (x / r) * g
        return y, r

    @torch.no_grad()
    def backward_local(
        self,
        x: torch.Tensor,
        r: torch.Tensor,
        grad_y: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact RMSNorm Jacobian (Spec Section 4):

            delta_x = (1 / r) * (g * delta_y - (x / r^2) * mean(g * delta_y * x))
            delta_g = sum_pos((x / r) * delta_y)
        """
        dt = x.dtype
        g = self.gain.value(dt)
        gy = grad_y if valid_mask is None else torch.where(valid_mask.unsqueeze(-1), grad_y, 0.0)
        u = g * gy
        dot_mean = (u * x).mean(dim=-1, keepdim=True)
        grad_x = (u - (x / (r * r)) * dot_mean) / r
        if valid_mask is not None:
            grad_x = torch.where(valid_mask.unsqueeze(-1), grad_x, 0.0)

        x_hat = x / r
        reduce_dims = tuple(range(x.ndim - 1))
        grad_g = (x_hat * gy).sum(dim=reduce_dims)
        return grad_x, grad_g

    @torch.no_grad()
    def spring_update(
        self,
        grad_g: torch.Tensor,
        lr: float | torch.Tensor,
        e_norm_ema: torch.Tensor,
        cfg: SpringV6Config,
        alpha_k_scale: float = 1.0,
        plasticity_scale: torch.Tensor | None = None,
        update_gate: torch.Tensor | None = None,
    ) -> None:
        self.gain.spring_update(
            grad=grad_g,
            lr=lr,
            e_norm_ema=e_norm_ema,
            cfg=cfg,
            alpha_k_scale=alpha_k_scale,
            plasticity_scale=plasticity_scale,
            update_gate=update_gate,
        )

    @torch.no_grad()
    def init_adaptive_state(self) -> None:
        self.gain.init_adaptive_state()

    @torch.no_grad()
    def relax(self, eta_rel: float, gamma: float, steps: int = 1) -> None:
        self.gain.relax(eta_rel, gamma, steps=steps)

    def memory_bytes(self) -> int:
        return self.gain.memory_bytes()

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        return self.gain.state_dict_arrays(prefix)

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str) -> None:
        self.gain.load_state_arrays(arrays, prefix)

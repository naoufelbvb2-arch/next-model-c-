"""Zero-Autograd, Zero-Sync Master Spring Primitives & Exact RMSNorm Jacobian for Level 6A (v6.0.0-locked).

Every method in this module obeys BOTH guards:
  1. Zero Autograd (`requires_grad=False`, `@torch.no_grad()`, zero `torch.nn` / `autograd`).
  2. Zero Blocking GPU Syncs in hot paths (zero `.item()`, `.cpu()`, `.numpy()`, `.tolist()`).
"""

from __future__ import annotations

import math

import torch

from .config import SpringV6Config

_STIFF_MIN: float = 0.0
_STIFF_MAX: float = 1.0
_TOP_DECILE_DIV: int = 10
_TWO: float = 2.0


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
        dt = self.master_dtype
        g_m = clip_matrix_grad(grad.to(dt), cfg.matrix_grad_clip)
        act_m = activity_in.to(dt)
        lr_t = lr.to(dt) if isinstance(lr, torch.Tensor) else torch.tensor(float(lr), device=self.device, dtype=dt)
        if update_gate is not None:
            gate = update_gate.to(dt)
        else:
            gate = torch.ones((), device=self.device, dtype=dt)
        k_gate = gate if k_update_gate is None else gate * k_update_gate.to(dt)

        eta_drive = lr_t if plasticity_scale is None else lr_t * torch.clamp(plasticity_scale.to(dt), 0.0, 1.0)
        k_curr = torch.clamp(self.K, _STIFF_MIN, _STIFF_MAX)
        sp = lr_t * cfg.gamma * k_curr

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
        return sum(int(t.nelement() * t.element_size()) for t in (self.W, self.W0, self.K, self.U))

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}W": self.W,
            f"{prefix}W0": self.W0,
            f"{prefix}K": self.K,
            f"{prefix}U": self.U,
        }

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str) -> None:
        self.W = arrays[f"{prefix}W"].to(device=self.device, dtype=self.master_dtype)
        self.W0 = arrays[f"{prefix}W0"].to(device=self.device, dtype=self.master_dtype)
        self.K = arrays[f"{prefix}K"].to(device=self.device, dtype=self.master_dtype)
        self.U = arrays[f"{prefix}U"].to(device=self.device, dtype=self.master_dtype)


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
        dt = self.master_dtype
        g_m = clip_matrix_grad(grad.to(dt), cfg.matrix_grad_clip)
        lr_t = lr.to(dt) if isinstance(lr, torch.Tensor) else torch.tensor(float(lr), device=self.device, dtype=dt)
        gate = (
            update_gate.to(dt)
            if update_gate is not None
            else torch.ones((), device=self.device, dtype=dt)
        )
        eta_drive = lr_t if plasticity_scale is None else lr_t * torch.clamp(plasticity_scale.to(dt), 0.0, 1.0)
        kb_curr = torch.clamp(self.kb, _STIFF_MIN, _STIFF_MAX)
        sp = lr_t * cfg.gamma * kb_curr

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
        return sum(int(t.nelement() * t.element_size()) for t in (self.b, self.b0, self.kb))

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}b": self.b,
            f"{prefix}b0": self.b0,
            f"{prefix}kb": self.kb,
        }

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str) -> None:
        self.b = arrays[f"{prefix}b"].to(device=self.device, dtype=self.master_dtype)
        self.b0 = arrays[f"{prefix}b0"].to(device=self.device, dtype=self.master_dtype)
        self.kb = arrays[f"{prefix}kb"].to(device=self.device, dtype=self.master_dtype)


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
    def relax(self, eta_rel: float, gamma: float, steps: int = 1) -> None:
        self.gain.relax(eta_rel, gamma, steps=steps)

    def memory_bytes(self) -> int:
        return self.gain.memory_bytes()

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        return self.gain.state_dict_arrays(prefix)

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str) -> None:
        self.gain.load_state_arrays(arrays, prefix)

"""Multi-Head Predictive Gated-Delta State with Short Causal Conv1D & Sub-Chunked Exact Adjoint (v6.0.0-locked).

Implements Spec Section 3 strictly with:
  - Zero Autograd (`requires_grad=False`, `@torch.no_grad()`).
  - Zero Blocking GPU Syncs (zero `.item()`, `.cpu()`, `.numpy()`, `.tolist()`).
  - Strict L2 normalization of keys and queries (`||k_t||_2 = ||q_t||_2 = 1`) and sigmoid gates `gamma, beta in (0, 1)`.
  - Sub-chunk boundary state checkpointing (`B_c = sub_chunk_size`, default 16) + local reverse matrix adjoint `G_t`.
"""

from __future__ import annotations

import math

import torch

from .config import SpringV6Config
from .hourglass import _causal_depthwise_conv1d_backward, _causal_depthwise_conv1d_forward
from .springs import (
    SpringMatrix,
    SpringVector,
    clip_token_norm,
    l2_normalize_backward,
    l2_normalize_with_radius,
)
from .triton_kernels import should_use_triton, triton_gated_delta_bwd, triton_gated_delta_fwd

_GATE_LOGIT_CLIP: float = 15.0


class PredictiveGatedDeltaLayer:
    """Multi-head associative Predictive Gated-Delta layer with O(1) context state and sub-chunked exact adjoint."""

    @torch.no_grad()
    def __init__(
        self,
        cfg: SpringV6Config,
        generator: torch.Generator,
        device: torch.device,
        master_dtype: torch.dtype,
    ) -> None:
        self.cfg: SpringV6Config = cfg
        self.device: torch.device = device
        self.master_dtype: torch.dtype = master_dtype
        d_m = cfg.d_model
        n_h = cfg.n_heads
        d_h = cfg.d_head
        k = cfg.conv_kernel

        self.conv_w: SpringMatrix = SpringMatrix(
            d_m, k, device, master_dtype, generator=generator, init_std=1.0 / math.sqrt(float(k))
        )
        self.conv_b: SpringVector = SpringVector(d_m, device, master_dtype, init_val=0.0)

        self.W_q: SpringMatrix = SpringMatrix(d_m, d_m, device, master_dtype, generator=generator)
        self.W_k: SpringMatrix = SpringMatrix(d_m, d_m, device, master_dtype, generator=generator)
        self.W_u: SpringMatrix = SpringMatrix(d_m, d_m, device, master_dtype, generator=generator)
        self.W_o: SpringMatrix = SpringMatrix(d_m, d_m, device, master_dtype, generator=generator)

        gate_std = 0.2 / math.sqrt(float(d_m))
        self.W_gamma: SpringMatrix = SpringMatrix(n_h, d_m, device, master_dtype, generator=generator, init_std=gate_std)
        self.W_beta: SpringMatrix = SpringMatrix(n_h, d_m, device, master_dtype, generator=generator, init_std=gate_std)

        # Multi-timescale head retention bank gamma_0 in [0.60, 0.96] -> logit(gamma_0)
        g_bank = [0.65, 0.80, 0.88, 0.93, 0.96]
        g_vals = [g_bank[h % len(g_bank)] for h in range(n_h)]
        bg_init = torch.tensor(
            [math.log(g / (1.0 - g)) for g in g_vals], device=device, dtype=master_dtype, requires_grad=False
        )
        self.b_gamma: SpringVector = SpringVector(n_h, device, master_dtype, init_val=bg_init)
        self.b_beta: SpringVector = SpringVector(n_h, device, master_dtype, init_val=-0.4)

        # O(1) working memory (cleared on reset_state, excluded from checkpoints)
        dt = cfg.torch_compute_dtype
        self.conv_buf: torch.Tensor = torch.zeros((1, max(0, k - 1), d_m), device=device, dtype=dt, requires_grad=False)
        self.S: torch.Tensor = torch.zeros((1, n_h, d_h, d_h), device=device, dtype=dt, requires_grad=False)

    @property
    def num_params(self) -> int:
        return (
            self.conv_w.num_params
            + self.conv_b.num_params
            + self.W_q.num_params
            + self.W_k.num_params
            + self.W_u.num_params
            + self.W_o.num_params
            + self.W_gamma.num_params
            + self.b_gamma.num_params
            + self.W_beta.num_params
            + self.b_beta.num_params
        )

    @torch.no_grad()
    def reset_state(self, batch_size: int, compute_dtype: torch.dtype) -> None:
        cfg = self.cfg
        self.conv_buf = torch.zeros(
            (batch_size, max(0, cfg.conv_kernel - 1), cfg.d_model),
            device=self.device,
            dtype=compute_dtype,
            requires_grad=False,
        )
        self.S = torch.zeros(
            (batch_size, cfg.n_heads, cfg.d_head, cfg.d_head),
            device=self.device,
            dtype=compute_dtype,
            requires_grad=False,
        )

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        compute_dtype: torch.dtype,
        mutate_state: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass storing ONLY sub-chunk boundary states `S_[c]` every `B_c = sub_chunk_size` concepts (0-sync)."""
        cfg = self.cfg
        b_size, seq_len, d_m = x.shape
        n_h, d_h = cfg.n_heads, cfg.d_head
        bc = cfg.sub_chunk_size

        if self.S.shape[0] != b_size or self.S.dtype != compute_dtype:
            self.reset_state(b_size, compute_dtype)

        x_conv, conv_buf_next, full_x = _causal_depthwise_conv1d_forward(
            x,
            self.conv_buf,
            self.conv_w.weight(compute_dtype),
            self.conv_b.value(compute_dtype),
            valid_mask,
        )

        q_raw = torch.matmul(x_conv, self.W_q.weight(compute_dtype).T).reshape(b_size, seq_len, n_h, d_h)
        k_raw = torch.matmul(x_conv, self.W_k.weight(compute_dtype).T).reshape(b_size, seq_len, n_h, d_h)
        u_all = torch.matmul(x_conv, self.W_u.weight(compute_dtype).T).reshape(b_size, seq_len, n_h, d_h)

        q_all, r_q = l2_normalize_with_radius(q_raw, cfg.l2_norm_eps)
        k_all, r_k = l2_normalize_with_radius(k_raw, cfg.l2_norm_eps)

        gamma_logit = torch.clamp(
            torch.matmul(x_conv, self.W_gamma.weight(compute_dtype).T) + self.b_gamma.value(compute_dtype),
            -_GATE_LOGIT_CLIP,
            _GATE_LOGIT_CLIP,
        )
        beta_logit = torch.clamp(
            torch.matmul(x_conv, self.W_beta.weight(compute_dtype).T) + self.b_beta.value(compute_dtype),
            -_GATE_LOGIT_CLIP,
            _GATE_LOGIT_CLIP,
        )
        gamma_all = torch.sigmoid(gamma_logit).unsqueeze(-1)  # (B, C, H, 1)
        beta_all = torch.sigmoid(beta_logit).unsqueeze(-1)  # (B, C, H, 1)

        if should_use_triton(cfg.use_triton, q_all) and (cfg.use_triton == "on" or d_h <= 64):
            o_all, s_ckpts, s_curr = triton_gated_delta_fwd(
                q_all, k_all, u_all, gamma_all, beta_all, valid_mask, self.S, bc
            )
        else:
            n_subchunks = (seq_len + bc - 1) // bc
            s_ckpts = torch.empty(
                (n_subchunks, b_size, n_h, d_h, d_h),
                device=self.device,
                dtype=compute_dtype,
                requires_grad=False,
            )
            o_all = torch.empty(
                (b_size, seq_len, n_h, d_h), device=self.device, dtype=compute_dtype, requires_grad=False
            )

            s_curr = self.S
            for sc in range(n_subchunks):
                s_ckpts[sc] = s_curr
                t_start = sc * bc
                t_end = min(seq_len, t_start + bc)
                for t in range(t_start, t_end):
                    vt = valid_mask[:, t]
                    vt_mat = vt.view(b_size, 1, 1, 1)
                    vt_vec = vt.view(b_size, 1, 1)

                    kt = k_all[:, t]  # (B, H, d_h)
                    qt = q_all[:, t]
                    ut = u_all[:, t]
                    gt = gamma_all[:, t]  # (B, H, 1)
                    bt = beta_all[:, t]

                    # u_hat = gamma_t * (S_{t-1} @ k_t)
                    s_k = torch.einsum("bhij,bhj->bhi", s_curr, kt)
                    eps_t = ut - gt * s_k
                    s_cand = gt.unsqueeze(-1) * s_curr + (bt * eps_t).unsqueeze(-1) * kt.unsqueeze(-2)
                    s_curr = torch.where(vt_mat, s_cand, s_curr)
                    o_t = torch.einsum("bhij,bhj->bhi", s_curr, qt)
                    o_all[:, t] = torch.where(vt_vec, o_t, 0.0)

        o_flat = o_all.reshape(b_size, seq_len, d_m)
        y = torch.matmul(o_flat, self.W_o.weight(compute_dtype).T)
        y = torch.where(valid_mask.unsqueeze(-1), y, 0.0)

        if mutate_state:
            self.conv_buf = conv_buf_next
            self.S = s_curr

        cache: dict[str, torch.Tensor] = {
            "valid_mask": valid_mask,
            "full_x": full_x,
            "x_conv": x_conv,
            "q_all": q_all,
            "r_q": r_q,
            "k_all": k_all,
            "r_k": r_k,
            "u_all": u_all,
            "gamma_all": gamma_all,
            "beta_all": beta_all,
            "s_ckpts": s_ckpts,
            "o_flat": o_flat,
        }
        return y, cache

    @torch.no_grad()
    def backward_local(
        self,
        grad_y: torch.Tensor,
        cache: dict[str, torch.Tensor],
        apply_token_clip: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Exact Sub-Chunked Local Matrix Adjoint (`B_c = sub_chunk_size`, Spec Section 3, zero-sync)."""
        cfg = self.cfg
        dt = grad_y.dtype
        valid_mask = cache["valid_mask"]
        b_size, seq_len, d_m = grad_y.shape
        n_h, d_h = cfg.n_heads, cfg.d_head
        bc = cfg.sub_chunk_size

        gy = torch.where(valid_mask.unsqueeze(-1), grad_y, 0.0)
        gy_flat = gy.reshape(-1, d_m)
        if apply_token_clip:
            gy_flat = clip_token_norm(gy_flat, cfg.token_grad_clip)

        o_flat_2d = cache["o_flat"].reshape(-1, d_m)
        grad_W_o = torch.matmul(gy_flat.T, o_flat_2d)
        grad_o = torch.matmul(gy_flat, self.W_o.weight(dt)).reshape(b_size, seq_len, n_h, d_h)

        q_all = cache["q_all"]
        k_all = cache["k_all"]
        u_all = cache["u_all"]
        gamma_all = cache["gamma_all"]
        beta_all = cache["beta_all"]
        s_ckpts = cache["s_ckpts"]

        if should_use_triton(cfg.use_triton, grad_o) and (cfg.use_triton == "on" or d_h <= 64):
            grad_q, grad_k, grad_u, grad_gamma, grad_beta = triton_gated_delta_bwd(
                grad_o, q_all, k_all, u_all, gamma_all, beta_all, s_ckpts, valid_mask, bc
            )
        else:
            grad_q = torch.zeros_like(q_all)
            grad_k = torch.zeros_like(k_all)
            grad_u = torch.zeros_like(u_all)
            grad_gamma = torch.zeros_like(gamma_all)
            grad_beta = torch.zeros_like(beta_all)

            n_subchunks = int(s_ckpts.shape[0])
            g_adj = torch.zeros((b_size, n_h, d_h, d_h), device=self.device, dtype=dt, requires_grad=False)

            for sc in range(n_subchunks - 1, -1, -1):
                t_start = sc * bc
                t_end = min(seq_len, t_start + bc)
                sub_len = t_end - t_start

                # Local recomputation of S_{t-1}, S_t, eps_t inside this sub-chunk ONLY (<= B_c steps).
                s_prev_buf = torch.empty((sub_len, b_size, n_h, d_h, d_h), device=self.device, dtype=dt, requires_grad=False)
                s_post_buf = torch.empty_like(s_prev_buf)
                eps_buf = torch.empty((sub_len, b_size, n_h, d_h), device=self.device, dtype=dt, requires_grad=False)
                sk_buf = torch.empty_like(eps_buf)

                s_cur = s_ckpts[sc]
                for off in range(sub_len):
                    t = t_start + off
                    vt_mat = valid_mask[:, t].view(b_size, 1, 1, 1)
                    kt = k_all[:, t]
                    ut = u_all[:, t]
                    gt = gamma_all[:, t]
                    bt = beta_all[:, t]

                    s_prev_buf[off] = s_cur
                    s_k = torch.einsum("bhij,bhj->bhi", s_cur, kt)
                    eps_t = ut - gt * s_k
                    s_cand = gt.unsqueeze(-1) * s_cur + (bt * eps_t).unsqueeze(-1) * kt.unsqueeze(-2)
                    s_cur = torch.where(vt_mat, s_cand, s_cur)

                    s_post_buf[off] = s_cur
                    eps_buf[off] = eps_t
                    sk_buf[off] = s_k

                # Exact reverse adjoint scan inside this sub-chunk (Spec Section 3 equations).
                for off in range(sub_len - 1, -1, -1):
                    t = t_start + off
                    vt = valid_mask[:, t]
                    vt_mat = vt.view(b_size, 1, 1, 1)
                    vt_vec = vt.view(b_size, 1, 1)

                    do_t = grad_o[:, t]
                    qt = q_all[:, t]
                    kt = k_all[:, t]
                    gt = gamma_all[:, t]
                    bt = beta_all[:, t]
                    s_prev = s_prev_buf[off]
                    s_post = s_post_buf[off]
                    eps_t = eps_buf[off]
                    s_k = sk_buf[off]

                    # G_t <- G_t + delta_o_t q_t^T
                    g_curr = torch.where(vt_mat, g_adj + do_t.unsqueeze(-1) * qt.unsqueeze(-2), g_adj)
                    # delta_q_t = S_t^T delta_o_t
                    dq_t = torch.einsum("bhij,bhi->bhj", s_post, do_t)
                    # Gk = G_t k_t ; g_eps = beta_t (G_t k_t)
                    gk = torch.einsum("bhij,bhj->bhi", g_curr, kt)
                    g_eps = bt * gk

                    du_t = g_eps
                    dbeta_t = (gk * eps_t).sum(dim=-1, keepdim=True)
                    dgamma_t = (g_curr * s_prev).sum(dim=(-2, -1)).unsqueeze(-1) - (g_eps * s_k).sum(dim=-1, keepdim=True)
                    dk_t = bt * torch.einsum("bhij,bhi->bhj", g_curr, eps_t) - gt * torch.einsum(
                        "bhij,bhi->bhj", s_prev, g_eps
                    )

                    grad_q[:, t] = torch.where(vt_vec, dq_t, 0.0)
                    grad_k[:, t] = torch.where(vt_vec, dk_t, 0.0)
                    grad_u[:, t] = torch.where(vt_vec, du_t, 0.0)
                    grad_gamma[:, t] = torch.where(vt_vec, dgamma_t, 0.0)
                    grad_beta[:, t] = torch.where(vt_vec, dbeta_t, 0.0)

                    # G_{t-1} = gamma_t (G_t - g_eps k_t^T)
                    g_prev = gt.unsqueeze(-1) * (g_curr - g_eps.unsqueeze(-1) * kt.unsqueeze(-2))
                    g_adj = torch.where(vt_mat, g_prev, g_adj)

        # Backprop through exact L2 norm (q, k) and sigmoid gates (gamma, beta)
        grad_q_raw = l2_normalize_backward(q_all, cache["r_q"], grad_q).reshape(-1, d_m)
        grad_k_raw = l2_normalize_backward(k_all, cache["r_k"], grad_k).reshape(-1, d_m)
        grad_u_2d = grad_u.reshape(-1, d_m)
        grad_g_logit = (grad_gamma * gamma_all * (1.0 - gamma_all)).squeeze(-1).reshape(-1, n_h)
        grad_b_logit = (grad_beta * beta_all * (1.0 - beta_all)).squeeze(-1).reshape(-1, n_h)

        if apply_token_clip:
            grad_q_raw = clip_token_norm(grad_q_raw, cfg.token_grad_clip)
            grad_k_raw = clip_token_norm(grad_k_raw, cfg.token_grad_clip)
            grad_u_2d = clip_token_norm(grad_u_2d, cfg.token_grad_clip)
            grad_g_logit = clip_token_norm(grad_g_logit, cfg.token_grad_clip)
            grad_b_logit = clip_token_norm(grad_b_logit, cfg.token_grad_clip)

        xc_flat = cache["x_conv"].reshape(-1, d_m)
        grad_W_q = torch.matmul(grad_q_raw.T, xc_flat)
        grad_W_k = torch.matmul(grad_k_raw.T, xc_flat)
        grad_W_u = torch.matmul(grad_u_2d.T, xc_flat)
        grad_W_gamma = torch.matmul(grad_g_logit.T, xc_flat)
        grad_b_gamma = grad_g_logit.sum(dim=0)
        grad_W_beta = torch.matmul(grad_b_logit.T, xc_flat)
        grad_b_beta = grad_b_logit.sum(dim=0)

        grad_x_conv = (
            torch.matmul(grad_q_raw, self.W_q.weight(dt))
            + torch.matmul(grad_k_raw, self.W_k.weight(dt))
            + torch.matmul(grad_u_2d, self.W_u.weight(dt))
            + torch.matmul(grad_g_logit, self.W_gamma.weight(dt))
            + torch.matmul(grad_b_logit, self.W_beta.weight(dt))
        ).reshape(b_size, seq_len, d_m)

        grad_x, grad_conv_w, grad_conv_b = _causal_depthwise_conv1d_backward(
            grad_x_conv, cache["full_x"], self.conv_w.weight(dt), valid_mask
        )

        grads: dict[str, torch.Tensor] = {
            "W_o": grad_W_o,
            "W_q": grad_W_q,
            "W_k": grad_W_k,
            "W_u": grad_W_u,
            "W_gamma": grad_W_gamma,
            "b_gamma": grad_b_gamma,
            "W_beta": grad_W_beta,
            "b_beta": grad_b_beta,
            "conv_w": grad_conv_w,
            "conv_b": grad_conv_b,
        }
        return grad_x, grads

    @torch.no_grad()
    def spring_update(
        self,
        grads: dict[str, torch.Tensor],
        cache: dict[str, torch.Tensor],
        lr: float | torch.Tensor,
        e_norm_ema: torch.Tensor,
        alpha_k_scale: float,
        plasticity_scale: torch.Tensor | None,
    ) -> None:
        cfg = self.cfg
        valid_mask = cache["valid_mask"]
        dt = cache["x_conv"].dtype
        has_valid = valid_mask.any().to(self.master_dtype)
        denom = valid_mask.to(dt).sum().clamp(min=1.0)
        act_xc = cache["x_conv"].reshape(-1, cfg.d_model).abs().sum(dim=0) / denom
        act_o = cache["o_flat"].reshape(-1, cfg.d_model).abs().sum(dim=0) / denom
        # Exact padding-invariant per-tap activity over valid concept positions only
        k_sz = cfg.conv_kernel
        c_len = valid_mask.shape[1]
        full_abs = cache["full_x"].abs()
        vm_3d = valid_mask.to(dt).unsqueeze(-1)
        denom_conv = (denom * float(cfg.d_model)).clamp(min=1.0)
        act_conv = torch.stack(
            [(full_abs[:, j : j + c_len, :] * vm_3d).sum() / denom_conv for j in range(k_sz)],
            dim=0,
        )

        self.W_o.spring_update(grads["W_o"], act_o, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_valid)
        self.W_q.spring_update(grads["W_q"], act_xc, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_valid)
        self.W_k.spring_update(grads["W_k"], act_xc, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_valid)
        self.W_u.spring_update(grads["W_u"], act_xc, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_valid)
        k_wg = self.W_gamma.spring_update(grads["W_gamma"], act_xc, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_valid)
        self.b_gamma.spring_update(grads["b_gamma"], lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, k_cap=k_wg, plasticity_scale=plasticity_scale, update_gate=has_valid)
        k_wb = self.W_beta.spring_update(grads["W_beta"], act_xc, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_valid)
        self.b_beta.spring_update(grads["b_beta"], lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, k_cap=k_wb, plasticity_scale=plasticity_scale, update_gate=has_valid)
        k_cw = self.conv_w.spring_update(grads["conv_w"], act_conv, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_valid)
        self.conv_b.spring_update(grads["conv_b"], lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, k_cap=k_cw, plasticity_scale=plasticity_scale, update_gate=has_valid)

    @torch.no_grad()
    def effective_stiffness(self) -> torch.Tensor:
        return (
            self.W_q.effective_stiffness()
            + self.W_k.effective_stiffness()
            + self.W_u.effective_stiffness()
            + self.W_o.effective_stiffness()
            + self.W_gamma.effective_stiffness()
            + self.W_beta.effective_stiffness()
        ) / 6.0

    @torch.no_grad()
    def relax(self, eta_rel: float, gamma: float, steps: int = 1) -> None:
        for m in (self.conv_w, self.W_q, self.W_k, self.W_u, self.W_o, self.W_gamma, self.W_beta):
            m.relax(eta_rel, gamma, steps=steps)
        for v in (self.conv_b, self.b_gamma, self.b_beta):
            v.relax(eta_rel, gamma, steps=steps)

    def memory_bytes(self) -> int:
        total = sum(
            m.memory_bytes()
            for m in (
                self.conv_w, self.conv_b, self.W_q, self.W_k, self.W_u, self.W_o,
                self.W_gamma, self.b_gamma, self.W_beta, self.b_beta,
            )
        )
        total += int(self.conv_buf.nelement() * self.conv_buf.element_size())
        total += int(self.S.nelement() * self.S.element_size())
        return total

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for name, obj in (
            ("convw_", self.conv_w), ("convb_", self.conv_b),
            ("wq_", self.W_q), ("wk_", self.W_k), ("wu_", self.W_u), ("wo_", self.W_o),
            ("wg_", self.W_gamma), ("bg_", self.b_gamma), ("wb_", self.W_beta), ("bb_", self.b_beta),
        ):
            out.update(obj.state_dict_arrays(f"{prefix}{name}"))
        return out

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str) -> None:
        for name, obj in (
            ("convw_", self.conv_w), ("convb_", self.conv_b),
            ("wq_", self.W_q), ("wk_", self.W_k), ("wu_", self.W_u), ("wo_", self.W_o),
            ("wg_", self.W_gamma), ("bg_", self.b_gamma), ("wb_", self.W_beta), ("bb_", self.b_beta),
        ):
            obj.load_state_arrays(arrays, f"{prefix}{name}")

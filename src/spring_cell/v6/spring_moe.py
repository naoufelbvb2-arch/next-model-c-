"""Continual Sparse Spring-MoE with Sliding Prototype Router, Locked-Key Freeze, & Silent Hot-Plug (v6.0.0-locked).

Implements Spec Section 5:
  - 1 always-active Shared Spring Expert + E Routed Spring Experts (`top_k` active per concept).
  - Non-oracle prototype router over sliding context `c_m`: `score = cos(c_hat, p_hat) + b_bal`.
  - Locked experts (`k_eff >= k_locked_threshold`) freeze `p_e` bitwise and fix `b_bal[e] = 0.0`.
  - Scoped Bias Balancing restricted strictly to plastic `ACTIVE` experts.
  - Per-expert `float64` cosine Z-score novelty detection + step-based `tau` + Zero-Gate Full-Rank Silent Wake.
  - All hot-path methods (`forward`, `backward_local`, `spring_update`) are Zero-Autograd & Zero-Sync.
"""

from __future__ import annotations

import math

import torch

from .config import SpringV6Config
from .springs import (
    SpringMatrix,
    SpringVector,
    clip_token_norm,
    l2_normalize_with_radius,
    silu_forward_and_deriv,
)

EXPERT_DORMANT: int = 0
EXPERT_MATURING: int = 1
EXPERT_ACTIVE: int = 2
EXPERT_LOCKED: int = 3

_STATE_NAMES: dict[int, str] = {
    EXPERT_DORMANT: "DORMANT",
    EXPERT_MATURING: "MATURING",
    EXPERT_ACTIVE: "ACTIVE",
    EXPERT_LOCKED: "LOCKED",
}
_ROUTE_TEMP: float = 4.0
_COS_VAR_FLOOR: float = 2.25e-4  # std floor = 0.015 for English-heavy domain-shift sensitivity
_COS_EMA_RHO: float = 0.20       # cosine envelope EMA rate (fast warm-up decay, low lag)
_OUTLIER_Z_CUTOFF: float = 3.0   # 0.13% Gaussian tail guard (prevents calibration truncation ratchet)
_EXCESS_Z_MARGIN: float = 1.0    # relu(z_drop - 1.0) -> IID N(0,1) baseline = 0.0833
_NOVEL_PERSIST_STEPS: int = 3    # consecutive novel steps required before waking (rejects 1-2 step outlier batches)
_LOCKED_BONUS_SIM_THRESHOLD: float = 0.25  # raw cosine familiarity floor for router_locked_bonus
_ORTHO_BASIS_MIN_NORM: float = 1e-6
_ORTHO_PERP_MIN_NORM: float = 1e-3


@torch.no_grad()
def _orthogonalize_against_locked(
    v: torch.Tensor,
    prototypes: torch.Tensor,
    locked_mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Zero-sync 2-pass reorthogonalized MGS projection orthogonal to all LOCKED prototype keys (`float64`)."""
    v_f64 = v.to(torch.float64)
    v_unit, _ = l2_normalize_with_radius(v_f64, eps)
    p_f64 = prototypes.to(torch.float64)
    n_e = int(p_f64.shape[0])

    basis: list[torch.Tensor] = []
    for i in range(n_e):
        q = torch.where(locked_mask[i], p_f64[i], torch.zeros_like(p_f64[i]))
        for _ in range(2):
            for b in basis:
                q = q - (q * b).sum() * b
        q_norm = torch.sqrt((q * q).sum())
        q_unit = torch.where(q_norm > _ORTHO_BASIS_MIN_NORM, q / q_norm.clamp(min=1e-12), torch.zeros_like(q))
        basis.append(q_unit)

    v_perp = v_unit
    for _ in range(2):
        for q_unit in basis:
            dot = (v_perp * q_unit).sum(dim=-1, keepdim=True)
            v_perp = v_perp - dot * q_unit

    perp_norm = torch.sqrt((v_perp * v_perp).sum(dim=-1, keepdim=True))
    use_perp = perp_norm >= _ORTHO_PERP_MIN_NORM
    out = torch.where(use_perp, v_perp / perp_norm.clamp(min=1e-12), v_unit)
    return out.to(v.dtype)


class _SpringFFNExpert:
    """2-matrix SiLU Spring FFN (`W1: (d_ff, d_model)`, `W2: (d_model, d_ff)`) with zero-sync spring physics."""

    @torch.no_grad()
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device,
        master_dtype: torch.dtype,
        generator: torch.Generator,
    ) -> None:
        self.d_model: int = d_model
        self.d_ff: int = d_ff
        self.W1: SpringMatrix = SpringMatrix(d_ff, d_model, device, master_dtype, generator=generator)
        self.b1: SpringVector = SpringVector(d_ff, device, master_dtype, init_val=0.0)
        self.W2: SpringMatrix = SpringMatrix(
            d_model, d_ff, device, master_dtype, generator=generator, init_std=1.0 / math.sqrt(float(d_ff))
        )
        self.b2: SpringVector = SpringVector(d_model, device, master_dtype, init_val=0.0)

    @property
    def num_params(self) -> int:
        return self.W1.num_params + self.b1.num_params + self.W2.num_params + self.b2.num_params

    @torch.no_grad()
    def reset_full_rank(self, generator: torch.Generator) -> None:
        self.W1.reset_full_rank(generator)
        self.b1.reset_value(0.0)
        self.W2.reset_full_rank(generator, init_std=1.0 / math.sqrt(float(self.d_ff)))
        self.b2.reset_value(0.0)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, compute_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w1 = self.W1.weight(compute_dtype)
        b1 = self.b1.value(compute_dtype)
        w2 = self.W2.weight(compute_dtype)
        b2 = self.b2.value(compute_dtype)
        z1 = torch.matmul(x, w1.T) + b1
        h1, d1 = silu_forward_and_deriv(z1)
        y = torch.matmul(h1, w2.T) + b2
        return y, h1, d1

    @torch.no_grad()
    def backward_local(
        self,
        grad_y: torch.Tensor,
        x: torch.Tensor,
        h1: torch.Tensor,
        d1: torch.Tensor,
        cfg: SpringV6Config,
        apply_token_clip: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dt = grad_y.dtype
        gy_2d = grad_y.reshape(-1, self.d_model)
        if apply_token_clip:
            gy_2d = clip_token_norm(gy_2d, cfg.token_grad_clip)
        h1_2d = h1.reshape(-1, self.d_ff)
        grad_W2 = torch.matmul(gy_2d.T, h1_2d)
        grad_b2 = gy_2d.sum(dim=0)

        grad_h1 = torch.matmul(gy_2d, self.W2.weight(dt))
        grad_z1_2d = grad_h1 * d1.reshape(-1, self.d_ff)
        if apply_token_clip:
            grad_z1_2d = clip_token_norm(grad_z1_2d, cfg.token_grad_clip)

        x_2d = x.reshape(-1, self.d_model)
        grad_W1 = torch.matmul(grad_z1_2d.T, x_2d)
        grad_b1 = grad_z1_2d.sum(dim=0)
        grad_x = torch.matmul(grad_z1_2d, self.W1.weight(dt)).reshape(x.shape)
        return grad_x, {"W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2}

    @torch.no_grad()
    def spring_update(
        self,
        grads: dict[str, torch.Tensor],
        act_x: torch.Tensor,
        act_h1: torch.Tensor,
        lr: float | torch.Tensor,
        e_norm_ema: torch.Tensor,
        cfg: SpringV6Config,
        alpha_k_scale: float = 1.0,
        plasticity_scale: torch.Tensor | None = None,
        update_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        k1 = self.W1.spring_update(
            grads["W1"], act_x, lr, e_norm_ema, cfg,
            alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=update_gate,
        )
        self.b1.spring_update(
            grads["b1"], lr, e_norm_ema, cfg,
            alpha_k_scale=alpha_k_scale, k_cap=k1, plasticity_scale=plasticity_scale, update_gate=update_gate,
        )
        k2 = self.W2.spring_update(
            grads["W2"], act_h1, lr, e_norm_ema, cfg,
            alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=update_gate,
        )
        self.b2.spring_update(
            grads["b2"], lr, e_norm_ema, cfg,
            alpha_k_scale=alpha_k_scale, k_cap=k2, plasticity_scale=plasticity_scale, update_gate=update_gate,
        )
        return 0.5 * (k1.mean() + k2.mean())

    @torch.no_grad()
    def init_adaptive_state(self) -> None:
        self.W1.init_adaptive_state()
        self.b1.init_adaptive_state()
        self.W2.init_adaptive_state()
        self.b2.init_adaptive_state()

    @torch.no_grad()
    def effective_stiffness(self) -> torch.Tensor:
        return 0.5 * (self.W1.effective_stiffness() + self.W2.effective_stiffness())

    @torch.no_grad()
    def relax(self, eta_rel: float, gamma: float, steps: int = 1) -> None:
        self.W1.relax(eta_rel, gamma, steps=steps)
        self.b1.relax(eta_rel, gamma, steps=steps)
        self.W2.relax(eta_rel, gamma, steps=steps)
        self.b2.relax(eta_rel, gamma, steps=steps)

    def memory_bytes(self) -> int:
        return self.W1.memory_bytes() + self.b1.memory_bytes() + self.W2.memory_bytes() + self.b2.memory_bytes()

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        out.update(self.W1.state_dict_arrays(f"{prefix}w1_"))
        out.update(self.b1.state_dict_arrays(f"{prefix}b1_"))
        out.update(self.W2.state_dict_arrays(f"{prefix}w2_"))
        out.update(self.b2.state_dict_arrays(f"{prefix}b2_"))
        return out

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str) -> None:
        self.W1.load_state_arrays(arrays, f"{prefix}w1_")
        self.b1.load_state_arrays(arrays, f"{prefix}b1_")
        self.W2.load_state_arrays(arrays, f"{prefix}w2_")
        self.b2.load_state_arrays(arrays, f"{prefix}b2_")


class ContinualSpringMoE:
    """Continual Sparse Spring-MoE (1 shared + E routed experts) with non-oracle prototype routing & Silent Hot-Plug."""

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
        self._n_experts: int = cfg.n_routed_experts
        self._d_route: int = cfg.d_route

        self.shared_expert: _SpringFFNExpert = _SpringFFNExpert(
            cfg.d_model, cfg.d_ff, device, master_dtype, generator
        )
        # All routed experts initialized full-rank (dormant slots are gated at 0.0 and masked -inf in router).
        self.experts: list[_SpringFFNExpert] = [
            _SpringFFNExpert(cfg.d_model, cfg.d_ff, device, master_dtype, generator)
            for _ in range(self._n_experts)
        ]

        # Expert lifecycle states: 0..init_active-1 ACTIVE, remaining DORMANT.
        states = torch.full((self._n_experts,), EXPERT_DORMANT, device=device, dtype=torch.int8, requires_grad=False)
        states[: cfg.init_active_experts] = EXPERT_ACTIVE
        self.states: torch.Tensor = states

        self.tau: torch.Tensor = torch.zeros((self._n_experts,), device=device, dtype=torch.int64, requires_grad=False)
        self.proto_steps: torch.Tensor = torch.zeros(
            (self._n_experts,), device=device, dtype=torch.int64, requires_grad=False
        )
        self.b_bal: torch.Tensor = torch.zeros(
            (self._n_experts,), device=device, dtype=master_dtype, requires_grad=False
        )

        # Distinct unit-norm initial prototypes for ACTIVE experts; bitwise 0.0 for DORMANT.
        protos = torch.zeros((self._n_experts, self._d_route), device=device, dtype=master_dtype, requires_grad=False)
        raw_p = torch.randn(
            (cfg.init_active_experts, self._d_route), generator=generator, device=device, dtype=master_dtype
        )
        raw_p, _ = l2_normalize_with_radius(raw_p, cfg.l2_norm_eps)
        protos[: cfg.init_active_experts] = raw_p
        self.prototypes: torch.Tensor = protos

        # Fixed per-slot unit symmetry-breaking directions so simultaneously woken experts specialize cleanly.
        slot_j = torch.randn(
            (self._n_experts, self._d_route), generator=generator, device=device, dtype=master_dtype
        )
        slot_j, _ = l2_normalize_with_radius(slot_j, cfg.l2_norm_eps)
        self._slot_jitter: torch.Tensor = slot_j

        # Per-expert float64 cosine Z-score novelty statistics & step cooldown counter (zero-sync).
        self.cos_mean: torch.Tensor = torch.zeros((self._n_experts,), device=device, dtype=torch.float64, requires_grad=False)
        self.cos_var: torch.Tensor = torch.full((self._n_experts,), 0.04, device=device, dtype=torch.float64, requires_grad=False)
        self.cos_count: torch.Tensor = torch.zeros((self._n_experts,), device=device, dtype=torch.int64, requires_grad=False)
        self.cooldown_steps: torch.Tensor = torch.zeros((), device=device, dtype=torch.int64, requires_grad=False)
        self.novel_streak: torch.Tensor = torch.zeros((), device=device, dtype=torch.int64, requires_grad=False)
        self.e_shift_ref: torch.Tensor = torch.tensor(
            cfg.error_ema_init, device=device, dtype=torch.float64, requires_grad=False
        )
        self.last_route_weights: torch.Tensor = torch.zeros(
            (1, 1, self._n_experts), device=device, dtype=cfg.torch_compute_dtype, requires_grad=False
        )

    @property
    def n_experts(self) -> int:
        return self._n_experts

    @property
    def num_params(self) -> int:
        # Trainable spring weights (shared + routed experts) + prototype router keys
        exp_params = self.shared_expert.num_params + sum(e.num_params for e in self.experts)
        return exp_params + int(self.prototypes.nelement())

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        c_ctx: torch.Tensor,
        valid_mask: torch.Tensor,
        compute_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        """Sparse top-k forward over ACTIVE|LOCKED experts + zero-gate ramped MATURING experts (0-sync)."""
        cfg = self.cfg
        b_size, seq_len, d_m = x.shape
        n_e = self._n_experts
        dev = self.device

        x_m = torch.where(valid_mask.unsqueeze(-1), x, 0.0)
        c_hat, _ = l2_normalize_with_radius(c_ctx.to(compute_dtype), cfg.l2_norm_eps)
        p_hat, _ = l2_normalize_with_radius(self.prototypes.to(compute_dtype), cfg.l2_norm_eps)
        # Row-wise reduction strictly along d_route -> bitwise 0.0 invariant to E expansion (Hot-Plug).
        cos_sim = (c_hat.unsqueeze(2) * p_hat.view(1, 1, n_e, self._d_route)).sum(dim=-1)  # (B, C, E)

        is_act = self.states == EXPERT_ACTIVE
        is_lck = self.states == EXPERT_LOCKED
        is_mat = self.states == EXPERT_MATURING
        comp_mask = is_act | is_lck  # Only ACTIVE & LOCKED compete for top_k!

        # Scoped bias balancing applies strictly to plastic ACTIVE experts (LOCKED fixed at 0.0).
        b_bal_eff = torch.where(is_act, self.b_bal.to(compute_dtype), 0.0)
        neg_inf = torch.tensor(float("-inf"), device=dev, dtype=compute_dtype)
        if cfg.router_locked_bonus > 0.0:
            bonus_val = torch.tensor(cfg.router_locked_bonus, device=dev, dtype=compute_dtype)
            locked_bonus = torch.where(
                is_lck.view(1, 1, n_e) & (cos_sim > _LOCKED_BONUS_SIM_THRESHOLD),
                bonus_val,
                0.0,
            )
            eff_scores = cos_sim + b_bal_eff.view(1, 1, n_e) + locked_bonus
        else:
            eff_scores = cos_sim + b_bal_eff.view(1, 1, n_e)
        comp_scores = torch.where(comp_mask.view(1, 1, n_e), eff_scores, neg_inf)

        k_sel = min(cfg.top_k_experts, n_e)
        top_vals, top_idx = torch.topk(comp_scores, k=k_sel, dim=-1, sorted=False)  # (B, C, K)
        valid_top = torch.isfinite(top_vals)
        top_cos = cos_sim.gather(-1, top_idx)
        safe_logits = torch.where(valid_top, top_cos * _ROUTE_TEMP, torch.tensor(-1e9, device=dev, dtype=compute_dtype))
        w_top = torch.softmax(safe_logits, dim=-1)
        w_top = torch.where(valid_top, w_top, 0.0)
        w_sum = w_top.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        w_top = w_top / w_sum
        w_top = torch.where(valid_mask.unsqueeze(-1) & valid_top, w_top, 0.0)

        g_route = torch.zeros((b_size, seq_len, n_e), device=dev, dtype=compute_dtype, requires_grad=False)
        g_route.scatter_(-1, top_idx, w_top)

        # Maturing experts stay OUTSIDE top_k competition with Zero-Gate Silent Wake ramp a_e(0) = 0.0.
        a_mat = torch.clamp(self.tau.to(compute_dtype) / float(cfg.t_ramp_steps), 0.0, 1.0)
        w_mat = torch.where(
            valid_mask.unsqueeze(-1) & is_mat.view(1, 1, n_e),
            a_mat.view(1, 1, n_e),
            0.0,
        )
        g_total = g_route + w_mat

        # Best similarity among ACTIVE|LOCKED for per-expert cosine Z-score novelty
        comp_cos = torch.where(comp_mask.view(1, 1, n_e), cos_sim, neg_inf)
        best_cos, best_idx = comp_cos.max(dim=-1)  # (B, C)

        # Shared expert (always active)
        y_sh, h1_sh, d1_sh = self.shared_expert.forward(x_m, compute_dtype)
        y_sh = torch.where(valid_mask.unsqueeze(-1), y_sh, 0.0)

        # Routed experts summed strictly in index order 0..E-1 (guarantees bitwise 0.0 Hot-Plug & Silent Wake).
        y_routed = torch.zeros_like(y_sh)
        exp_h1: list[torch.Tensor] = []
        exp_d1: list[torch.Tensor] = []
        for e_idx, exp in enumerate(self.experts):
            ye, h1e, d1e = exp.forward(x_m, compute_dtype)
            ge = g_total[:, :, e_idx : e_idx + 1]
            y_routed = torch.where(ge == 0.0, y_routed, y_routed + ge * ye)
            exp_h1.append(h1e)
            exp_d1.append(d1e)

        y_total = torch.where(valid_mask.unsqueeze(-1), y_sh + y_routed, 0.0)
        self.last_route_weights = g_total

        cache: dict[str, object] = {
            "x_m": x_m,
            "valid_mask": valid_mask,
            "c_hat": c_hat,
            "cos_sim": cos_sim,
            "g_route": g_route,
            "g_total": g_total,
            "best_cos": best_cos,
            "best_idx": best_idx,
            "h1_sh": h1_sh,
            "d1_sh": d1_sh,
            "exp_h1": exp_h1,
            "exp_d1": exp_d1,
        }
        return y_total, cache

    @torch.no_grad()
    def backward_local(
        self,
        grad_y: torch.Tensor,
        cache: dict[str, object],
        apply_token_clip: bool = True,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        """Exact MoE backward w.r.t. `x` and all expert weights (zero-sync, zero 3D outer products)."""
        cfg = self.cfg
        x_m = cache["x_m"]
        valid_mask = cache["valid_mask"]
        g_total = cache["g_total"]
        h1_sh = cache["h1_sh"]
        d1_sh = cache["d1_sh"]
        exp_h1 = cache["exp_h1"]
        exp_d1 = cache["exp_d1"]
        assert isinstance(x_m, torch.Tensor) and isinstance(valid_mask, torch.Tensor)
        assert isinstance(g_total, torch.Tensor) and isinstance(h1_sh, torch.Tensor) and isinstance(d1_sh, torch.Tensor)
        assert isinstance(exp_h1, list) and isinstance(exp_d1, list)

        gy = torch.where(valid_mask.unsqueeze(-1), grad_y, 0.0)
        grad_x_sh, grads_sh = self.shared_expert.backward_local(
            gy, x_m, h1_sh, d1_sh, cfg, apply_token_clip=apply_token_clip
        )
        grad_x = grad_x_sh
        exp_grads: list[dict[str, torch.Tensor]] = []
        for e_idx, exp in enumerate(self.experts):
            ge = g_total[:, :, e_idx : e_idx + 1]
            gy_e = gy * ge
            gx_e, gr_e = exp.backward_local(
                gy_e, x_m, exp_h1[e_idx], exp_d1[e_idx], cfg, apply_token_clip=apply_token_clip
            )
            grad_x = grad_x + gx_e
            exp_grads.append(gr_e)

        grad_x = torch.where(valid_mask.unsqueeze(-1), grad_x, 0.0)
        return grad_x, {"shared": grads_sh, "experts": exp_grads}

    @torch.no_grad()
    def spring_update(
        self,
        grads_pack: dict[str, object],
        cache: dict[str, object],
        lr: float | torch.Tensor,
        e_norm: torch.Tensor,
        e_norm_ema: torch.Tensor,
        e_fast_prev: torch.Tensor,
        e_fast_ema: torch.Tensor,
        backbone_plasticity: torch.Tensor | None,
    ) -> None:
        """Zero-sync spring updates, locked-key freeze, scoped bias balancing, cosine Z-score novelty & lifecycle."""
        cfg = self.cfg
        dev = self.device
        mdt = self.master_dtype
        n_e = self._n_experts

        x_m = cache["x_m"]
        valid_mask = cache["valid_mask"]
        c_hat = cache["c_hat"]
        g_route = cache["g_route"]
        g_total = cache["g_total"]
        best_cos = cache["best_cos"]
        best_idx = cache["best_idx"]
        h1_sh = cache["h1_sh"]
        exp_h1 = cache["exp_h1"]
        grads_sh = grads_pack["shared"]
        exp_grads = grads_pack["experts"]
        assert isinstance(x_m, torch.Tensor) and isinstance(valid_mask, torch.Tensor)
        assert isinstance(c_hat, torch.Tensor) and isinstance(g_route, torch.Tensor) and isinstance(g_total, torch.Tensor)
        assert isinstance(best_cos, torch.Tensor) and isinstance(best_idx, torch.Tensor) and isinstance(h1_sh, torch.Tensor)
        assert isinstance(exp_h1, list) and isinstance(grads_sh, dict) and isinstance(exp_grads, list)

        dt = x_m.dtype
        valid_f = valid_mask.to(dt)
        n_valid_concepts = valid_mask.to(torch.int64).sum()
        denom_all = valid_f.sum().clamp(min=1.0)

        # 1. Shared Expert update (accelerated stiffness + gradual backbone plasticity shield; frozen when 0 concepts)
        has_concepts = (n_valid_concepts > 0).to(mdt)
        act_x_all = x_m.reshape(-1, cfg.d_model).abs().sum(dim=0) / denom_all
        act_h1_sh = (h1_sh.abs() * valid_f.unsqueeze(-1)).reshape(-1, cfg.d_ff).sum(dim=0) / denom_all
        self.shared_expert.spring_update(
            grads_sh, act_x_all, act_h1_sh, lr, e_norm_ema, cfg,
            alpha_k_scale=cfg.shared_alpha_k_mult, plasticity_scale=backbone_plasticity,
            update_gate=has_concepts,
        )

        # 2. Routed Expert spring updates (DORMANT frozen at gate=0; MATURING uses eta_mat)
        k_eff_experts = torch.zeros((n_e,), device=dev, dtype=mdt, requires_grad=False)
        route_mask = (g_route > 0.0) & valid_mask.unsqueeze(-1)  # (B, C, E)
        is_mat_mask = self.states == EXPERT_MATURING
        is_dorm_mask = self.states == EXPERT_DORMANT
        is_lck_mask = self.states == EXPERT_LOCKED
        is_act_mask = self.states == EXPERT_ACTIVE

        # Active concept count per expert: routed concepts for ACTIVE/LOCKED, active chunk concepts for MATURING.
        routed_counts = route_mask.to(torch.int64).sum(dim=(0, 1))  # (E,)
        eff_counts = torch.where(is_mat_mask, n_valid_concepts.expand(n_e), routed_counts)
        eff_counts = torch.where(is_dorm_mask, torch.zeros_like(eff_counts), eff_counts)

        lr_base = lr.to(device=dev, dtype=mdt) if isinstance(lr, torch.Tensor) else torch.tensor(float(lr), device=dev, dtype=mdt)
        lr_mat_t = torch.tensor(cfg.eta_mat, device=dev, dtype=mdt)
        for e_idx, exp in enumerate(self.experts):
            st_e = self.states[e_idx]
            # Maturing experts at tau == 0 have zero gate & zero grad; keep W, W0, K, U bitwise frozen on wake step.
            active_e = (
                (st_e != EXPERT_DORMANT)
                & ((st_e != EXPERT_MATURING) | (self.tau[e_idx] > 0))
                & (eff_counts[e_idx] > 0)
            )
            if cfg.hard_lock_experts:
                active_e = active_e & (st_e != EXPERT_LOCKED)
            gate_e = active_e.to(mdt)
            lr_e = torch.where(st_e == EXPERT_MATURING, lr_mat_t, lr_base)

            mask_e_f = torch.where(st_e == EXPERT_MATURING, valid_f, route_mask[:, :, e_idx].to(dt))
            den_e = mask_e_f.sum().clamp(min=1.0)
            act_xe = (x_m.abs() * mask_e_f.unsqueeze(-1)).reshape(-1, cfg.d_model).sum(dim=0) / den_e
            act_he = (exp_h1[e_idx].abs() * mask_e_f.unsqueeze(-1)).reshape(-1, cfg.d_ff).sum(dim=0) / den_e

            ke = exp.spring_update(
                exp_grads[e_idx], act_xe, act_he, lr_e, e_norm_ema, cfg,
                alpha_k_scale=1.0, plasticity_scale=None, update_gate=gate_e,
            )
            k_eff_experts[e_idx] = ke

        # 3. Per-Expert Float64 Excess-Tail Cosine Novelty & Dual-EMA Shift Detection (computed BEFORE prototype updates)
        valid_f64 = valid_mask.to(torch.float64)
        valid_cnt_f64 = valid_f64.sum().clamp(min=1.0)
        bc_f64 = torch.where(valid_mask & torch.isfinite(best_cos), best_cos.to(torch.float64), 0.0)
        mu_best = self.cos_mean.gather(0, best_idx.reshape(-1)).reshape(best_idx.shape)
        std_best = torch.sqrt(
            self.cos_var.gather(0, best_idx.reshape(-1)).reshape(best_idx.shape).clamp(min=_COS_VAR_FLOOR)
        )
        cnt_best = self.cos_count.gather(0, best_idx.reshape(-1)).reshape(best_idx.shape)
        calibrated = (cnt_best >= 16) & valid_mask
        cal_f64 = calibrated.to(torch.float64)
        z_drop = torch.where(calibrated, (mu_best - bc_f64) / std_best, 0.0)
        # Excess tail above 1 sigma (IID N(0,1) expectation = 0.0833 vs z_novel = 0.35) prevents IID latch-up.
        excess_z = torch.clamp(z_drop - _EXCESS_Z_MARGIN, min=0.0)
        cal_cnt = cal_f64.sum()
        # Fraction-weighted excess z-drop drops naturally once newly graduated experts absorb a new domain's tokens.
        novel_score = (excess_z * cal_f64).sum() / valid_cnt_f64
        has_calibrated = cal_cnt > 0.0
        # Dual-EMA error spike: detects sustained rise (fast > slow while current batch stays above slow),
        # step-0 jump (e_norm > fast_prev + delta_err), and continuation above latched pre-shift baseline `e_shift_ref`.
        err_spike = (
            ((e_fast_ema > (e_norm_ema + cfg.delta_err)) & (e_norm > e_norm_ema))
            | (e_norm > (e_fast_prev + cfg.delta_err))
            | ((self.novel_streak > 0) & (e_norm > (self.e_shift_ref + 0.75 * cfg.delta_err)))
        )
        is_novel_batch = has_calibrated & (novel_score > cfg.z_novel)
        # Sustained error regime shift: catches English-prefixed domains (e.g., Alpaca Python) whose cosine
        # overlaps existing English+Math experts while prediction error stays >= 1.5*delta_err above slow baseline.
        is_err_regime = (
            has_calibrated
            & (e_fast_ema > (e_norm_ema + 1.5 * cfg.delta_err))
            & (e_norm > (e_norm_ema + 1.5 * cfg.delta_err))
        )
        is_shift = (is_novel_batch & err_spike) | is_err_regime
        is_familiar_bool = ~is_shift

        # 4. Prototype Key Update (LOCKED and DORMANT keys remain BITWISE FROZEN; unlocked ACTIVE lag-protected)
        c_hat_m = c_hat.to(mdt)
        mean_c_all = (c_hat_m * valid_mask.to(mdt).unsqueeze(-1)).sum(dim=(0, 1)) / valid_mask.to(mdt).sum().clamp(min=1.0)
        # Routed mean context per expert (E, d_route)
        rm_m = route_mask.to(mdt)  # (B, C, E)
        routed_c_sum = torch.einsum("bce,bcd->ed", rm_m, c_hat_m)
        routed_c_mean = routed_c_sum / routed_counts.to(mdt).clamp(min=1.0).unsqueeze(-1)
        target_c = torch.where(is_mat_mask.unsqueeze(-1), mean_c_all.unsqueeze(0).expand(n_e, -1), routed_c_mean)

        # First-step prototype snap for newly woken MATURING experts (with per-slot symmetry breaking); EMA thereafter.
        # Gate unlocked ACTIVE prototypes by familiarity so they do not chase novel domains during EMA lag.
        plastic_proto = ((is_act_mask & is_familiar_bool) | is_mat_mask) & (eff_counts > 0)
        is_first_snap = is_mat_mask & (self.proto_steps == 0) & (eff_counts > 0)
        snapped_target = target_c + 0.20 * self._slot_jitter
        eff_target = torch.where(is_first_snap.unsqueeze(-1), snapped_target, target_c)
        rate_p = torch.where(
            is_first_snap,
            torch.ones((n_e,), device=dev, dtype=mdt),
            cfg.eta_proto * torch.clamp(1.0 - k_eff_experts, 0.0, 1.0),
        )
        p_cand = self.prototypes + rate_p.unsqueeze(-1) * (eff_target - self.prototypes)
        p_cand_norm, _ = l2_normalize_with_radius(p_cand, cfg.l2_norm_eps)
        if cfg.ortho_wake_keys:
            p_mat_ortho = _orthogonalize_against_locked(p_cand, self.prototypes, is_lck_mask, cfg.l2_norm_eps)
            p_final = torch.where(is_mat_mask.unsqueeze(-1), p_mat_ortho, p_cand_norm)
        else:
            p_final = p_cand_norm
        self.prototypes = torch.where(plastic_proto.unsqueeze(-1), p_final, self.prototypes)
        self.proto_steps = self.proto_steps + plastic_proto.to(torch.int64) * eff_counts

        # 5. Scoped Bias Balancing (STRICTLY plastic ACTIVE experts; frozen when 0 concepts; LOCKED & DORMANT = 0.0)
        n_plastic_act = is_act_mask.to(mdt).sum()
        has_plastic_act = ((n_plastic_act > 0.0) & (n_valid_concepts > 0)).to(mdt)
        target_load = 1.0 / n_plastic_act.clamp(min=1.0)
        plastic_total_routed = (routed_counts.to(mdt) * is_act_mask.to(mdt)).sum().clamp(min=1.0)
        actual_load = routed_counts.to(mdt) / plastic_total_routed
        b_cand = torch.clamp(self.b_bal + has_plastic_act * cfg.bal_lr * (target_load - actual_load), -cfg.bal_clip, cfg.bal_clip)
        self.b_bal = torch.where(is_act_mask, b_cand, 0.0)

        # 6. Calibrate per-expert cosine envelope strictly when familiar (vectorized over E, 0 loops, 3-sigma guard)
        is_familiar = is_familiar_bool.to(torch.float64)
        non_outlier = ~(calibrated & (z_drop > _OUTLIER_Z_CUTOFF))
        e_ids = torch.arange(n_e, device=dev, dtype=best_idx.dtype).view(1, 1, n_e)
        is_winner = (valid_mask & torch.isfinite(best_cos) & non_outlier).unsqueeze(-1) & (best_idx.unsqueeze(-1) == e_ids)
        wf = is_winner.to(torch.float64)  # (B, C, E)
        wc = wf.sum(dim=(0, 1))  # (E,)
        # Freeze cosine envelope of already-calibrated LOCKED experts; weight updates by concept support wc/(wc+8)
        # so 1-3 stray cross-domain concepts cannot drag cos_mean down or inflate cos_var.
        can_cal = (~((self.states == EXPERT_LOCKED) & (self.cos_count >= 16))).to(torch.float64)
        upd = (wc > 0.0).to(torch.float64) * is_familiar * can_cal
        bc_3d = bc_f64.unsqueeze(-1)
        m_batch = (bc_3d * wf).sum(dim=(0, 1)) / wc.clamp(min=1.0)
        v_within = (((bc_3d - m_batch.view(1, 1, n_e)) ** 2) * wf).sum(dim=(0, 1)) / wc.clamp(min=1.0)
        first_c = (self.cos_count == 0).to(torch.float64)
        w_supp = wc / (wc + 8.0)
        rho_c = first_c * 1.0 + (1.0 - first_c) * (_COS_EMA_RHO * w_supp)
        delta_m = m_batch - self.cos_mean
        # Finch (2009) online EMA total variance: captures within + between-batch variance without warm-up inflation.
        v_cand = (1.0 - rho_c) * (self.cos_var + rho_c * (delta_m ** 2)) + rho_c * v_within
        self.cos_mean = self.cos_mean + upd * rho_c * delta_m
        self.cos_var = torch.where(upd > 0.0, v_cand.clamp(min=_COS_VAR_FLOOR), self.cos_var)
        self.cos_count = self.cos_count + (upd > 0.0).to(torch.int64) * is_winner.to(torch.int64).sum(dim=(0, 1))

        # 7. Step-Based Lifecycle Transitions (MATURING -> ACTIVE -> LOCKED, and Zero-Sync Auto-Wake)
        has_concepts_i64 = (n_valid_concepts > 0).to(torch.int64)
        any_mat_before = is_mat_mask.any()
        self.tau = self.tau + is_mat_mask.to(torch.int64) * has_concepts_i64
        # Graduate strictly AFTER tau == 0 wake step + t_grace_steps (>= t_ramp_steps) ramped gradient steps.
        grad_mask = is_mat_mask & (self.tau > cfg.t_grace_steps)
        self.states = torch.where(grad_mask, torch.tensor(EXPERT_ACTIVE, device=dev, dtype=torch.int8), self.states)

        # Lock ACTIVE experts when stiffness crosses threshold -> bitwise frozen key + b_bal = 0.0
        lock_mask = (self.states == EXPERT_ACTIVE) & (k_eff_experts >= cfg.k_locked_threshold)
        self.states = torch.where(lock_mask, torch.tensor(EXPERT_LOCKED, device=dev, dtype=torch.int8), self.states)
        self.b_bal = torch.where(self.states == EXPERT_LOCKED, 0.0, self.b_bal)
        if cfg.ortho_wake_keys:
            # Handle same-step lock + graduation: orthogonalize just-graduated keys against updated LOCKED set
            p_grad_ortho = _orthogonalize_against_locked(
                self.prototypes, self.prototypes, self.states == EXPERT_LOCKED, cfg.l2_norm_eps
            )
            self.prototypes = torch.where(grad_mask.unsqueeze(-1), p_grad_ortho, self.prototypes)

        # Check readiness BEFORE decrementing so `t_cooldown_steps = N` blocks `N` full post-graduation steps.
        cooldown_ready = self.cooldown_steps == 0
        self.cooldown_steps = torch.clamp(
            self.cooldown_steps - (~any_mat_before).to(torch.int64) * has_concepts_i64, min=0
        )

        # Multi-step novelty persistence streak (requires dormant capacity & valid concepts; latches pre-shift e_fast_prev)
        dorm_now = self.states == EXPERT_DORMANT
        any_dorm = dorm_now.any()
        has_concepts_bool = n_valid_concepts > 0
        next_streak = torch.where(
            is_shift & (~any_mat_before) & cooldown_ready & any_dorm,
            self.novel_streak + 1,
            torch.zeros_like(self.novel_streak),
        )
        self.e_shift_ref = torch.where(
            has_concepts_bool & (self.novel_streak == 0) & (next_streak > 0),
            e_fast_prev,
            self.e_shift_ref,
        )
        self.novel_streak = torch.where(has_concepts_bool, next_streak, self.novel_streak)

        # Zero-Sync Novelty Auto-Wake (pure tensor state flip DORMANT -> MATURING with tau=0, a_e(0)=0)
        if cfg.auto_wake:
            novel_trigger = (
                has_concepts_bool
                & (self.novel_streak >= _NOVEL_PERSIST_STEPS)
                & cooldown_ready
                & (~any_mat_before)
                & any_dorm
            )
            dorm_rank = torch.cumsum(dorm_now.to(torch.int64), dim=0)
            wake_mask = novel_trigger & dorm_now & (dorm_rank <= cfg.wake_batch_size)
            self.states = torch.where(wake_mask, torch.tensor(EXPERT_MATURING, device=dev, dtype=torch.int8), self.states)
            self.tau = torch.where(wake_mask, torch.zeros_like(self.tau), self.tau)
            self.proto_steps = torch.where(wake_mask, torch.zeros_like(self.proto_steps), self.proto_steps)
            self.b_bal = torch.where(wake_mask, torch.zeros_like(self.b_bal), self.b_bal)
            # Snap newly woken prototypes to novel context mean with distinct per-slot symmetry breaking
            mean_c_norm, _ = l2_normalize_with_radius(mean_c_all, cfg.l2_norm_eps)
            raw_woken_p = mean_c_norm.unsqueeze(0) + 0.20 * self._slot_jitter
            if cfg.ortho_wake_keys:
                woken_p = _orthogonalize_against_locked(
                    raw_woken_p, self.prototypes, self.states == EXPERT_LOCKED, cfg.l2_norm_eps
                )
            else:
                woken_p, _ = l2_normalize_with_radius(raw_woken_p, cfg.l2_norm_eps)
            self.prototypes = torch.where(wake_mask.unsqueeze(-1), woken_p, self.prototypes)
            self.proto_steps = torch.where(wake_mask, torch.ones_like(self.proto_steps), self.proto_steps)
            woke_any = wake_mask.any()
            self.cooldown_steps = torch.where(
                woke_any,
                torch.tensor(cfg.t_cooldown_steps, device=dev, dtype=torch.int64),
                self.cooldown_steps,
            )
            self.novel_streak = torch.where(woke_any, torch.zeros_like(self.novel_streak), self.novel_streak)

    @torch.no_grad()
    def wake_experts(self, count: int, generator: torch.Generator, init_prototype: torch.Tensor | None = None) -> list[int]:
        """Cold-path manual Zero-Gate Full-Rank Silent Wake (`a_e(0) = 0.0`, bitwise 0.0 perturbation)."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"count must be an int >= 1, got {count!r}.")
        dorm_idx = torch.nonzero(self.states == EXPERT_DORMANT, as_tuple=False).squeeze(-1).detach().cpu().tolist()
        chosen = [int(i) for i in dorm_idx[:count]]
        if not chosen:
            return []
        for idx in chosen:
            self.experts[idx].reset_full_rank(generator)
            self.states[idx] = EXPERT_MATURING
            self.tau[idx] = 0
            self.b_bal[idx] = 0.0
            if init_prototype is not None:
                p_src = init_prototype.to(device=self.device, dtype=self.master_dtype)
                if self.cfg.ortho_wake_keys:
                    p_n = _orthogonalize_against_locked(
                        p_src, self.prototypes, self.states == EXPERT_LOCKED, self.cfg.l2_norm_eps
                    )
                else:
                    p_n, _ = l2_normalize_with_radius(p_src, self.cfg.l2_norm_eps)
                self.prototypes[idx] = p_n
                self.proto_steps[idx] = 1
            else:
                raw_p = torch.randn((self._d_route,), generator=generator, device=self.device, dtype=self.master_dtype)
                if self.cfg.ortho_wake_keys:
                    p_n = _orthogonalize_against_locked(
                        raw_p, self.prototypes, self.states == EXPERT_LOCKED, self.cfg.l2_norm_eps
                    )
                else:
                    p_n, _ = l2_normalize_with_radius(raw_p, self.cfg.l2_norm_eps)
                self.prototypes[idx] = p_n
                self.proto_steps[idx] = 0
        self.cooldown_steps = torch.tensor(self.cfg.t_cooldown_steps, device=self.device, dtype=torch.int64)
        self.novel_streak.zero_()
        return chosen

    @torch.no_grad()
    def add_dormant_experts(self, num_new: int, generator: torch.Generator) -> list[int]:
        """Hot-Plug append `num_new` full-rank `DORMANT` experts with bitwise `0.000e+00` output perturbation."""
        if isinstance(num_new, bool) or not isinstance(num_new, int) or num_new < 1:
            raise ValueError(f"num_new must be an int >= 1, got {num_new!r}.")
        old_n = self._n_experts
        dev, mdt = self.device, self.master_dtype
        for _ in range(num_new):
            exp = _SpringFFNExpert(self.cfg.d_model, self.cfg.d_ff, dev, mdt, generator)
            if self.cfg.spring_optimizer == "factored_rms_mom":
                exp.init_adaptive_state()
            self.experts.append(exp)
        self.states = torch.cat(
            [self.states, torch.full((num_new,), EXPERT_DORMANT, device=dev, dtype=torch.int8, requires_grad=False)],
            dim=0,
        )
        self.tau = torch.cat(
            [self.tau, torch.zeros((num_new,), device=dev, dtype=torch.int64, requires_grad=False)], dim=0
        )
        self.proto_steps = torch.cat(
            [self.proto_steps, torch.zeros((num_new,), device=dev, dtype=torch.int64, requires_grad=False)], dim=0
        )
        self.b_bal = torch.cat(
            [self.b_bal, torch.zeros((num_new,), device=dev, dtype=mdt, requires_grad=False)], dim=0
        )
        self.prototypes = torch.cat(
            [self.prototypes, torch.zeros((num_new, self._d_route), device=dev, dtype=mdt, requires_grad=False)],
            dim=0,
        )
        new_j = torch.randn((num_new, self._d_route), generator=generator, device=dev, dtype=mdt)
        new_j, _ = l2_normalize_with_radius(new_j, self.cfg.l2_norm_eps)
        self._slot_jitter = torch.cat([self._slot_jitter, new_j], dim=0)
        self.cos_mean = torch.cat(
            [self.cos_mean, torch.zeros((num_new,), device=dev, dtype=torch.float64, requires_grad=False)], dim=0
        )
        self.cos_var = torch.cat(
            [self.cos_var, torch.full((num_new,), 0.04, device=dev, dtype=torch.float64, requires_grad=False)], dim=0
        )
        self.cos_count = torch.cat(
            [self.cos_count, torch.zeros((num_new,), device=dev, dtype=torch.int64, requires_grad=False)], dim=0
        )
        self._n_experts = old_n + num_new
        self.novel_streak.zero_()
        return list(range(old_n, self._n_experts))

    @torch.no_grad()
    def force_lock_experts(self, indices: list[int]) -> None:
        """Explicitly transition specified experts to `LOCKED` (useful for controlled unit tests)."""
        for idx in indices:
            self.states[idx] = EXPERT_LOCKED
            self.b_bal[idx] = 0.0

    @torch.no_grad()
    def shared_effective_stiffness(self) -> torch.Tensor:
        return self.shared_expert.effective_stiffness()

    @torch.no_grad()
    def routed_effective_stiffness(self) -> torch.Tensor:
        vals = torch.stack([e.effective_stiffness() for e in self.experts])
        non_dorm = self.states != EXPERT_DORMANT
        cnt = non_dorm.to(self.master_dtype).sum().clamp(min=1.0)
        return (vals * non_dorm.to(self.master_dtype)).sum() / cnt

    @torch.no_grad()
    def relax(self, eta_rel: float, gamma: float, steps: int = 1) -> None:
        self.shared_expert.relax(eta_rel, gamma, steps=steps)
        if self.cfg.hard_lock_experts:
            st_list = self.states.detach().cpu().tolist()
            for e_idx, e in enumerate(self.experts):
                if st_list[e_idx] != EXPERT_LOCKED:
                    e.relax(eta_rel, gamma, steps=steps)
        else:
            for e in self.experts:
                e.relax(eta_rel, gamma, steps=steps)

    def state_summary(self) -> dict[str, object]:
        """Cold-path capacity report helper."""
        st_list = self.states.detach().cpu().tolist()
        return {
            "total": self._n_experts,
            "active": sum(1 for s in st_list if s == EXPERT_ACTIVE),
            "locked": sum(1 for s in st_list if s == EXPERT_LOCKED),
            "maturing": sum(1 for s in st_list if s == EXPERT_MATURING),
            "dormant": sum(1 for s in st_list if s == EXPERT_DORMANT),
            "states": [_STATE_NAMES[int(s)] for s in st_list],
            "mean_k_shared": float(self.shared_effective_stiffness().detach().cpu().item()),
            "mean_k_routed": float(self.routed_effective_stiffness().detach().cpu().item()),
        }

    def memory_bytes(self) -> int:
        total = self.shared_expert.memory_bytes() + sum(e.memory_bytes() for e in self.experts)
        for t in (
            self.states, self.tau, self.proto_steps, self.b_bal, self.prototypes,
            self._slot_jitter, self.cos_mean, self.cos_var, self.cos_count,
            self.cooldown_steps, self.novel_streak, self.e_shift_ref,
        ):
            total += int(t.nelement() * t.element_size())
        if self.last_route_weights is not None:
            total += int(self.last_route_weights.nelement() * self.last_route_weights.element_size())
        return total

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        out = self.shared_expert.state_dict_arrays(f"{prefix}sh_")
        for idx, exp in enumerate(self.experts):
            out.update(exp.state_dict_arrays(f"{prefix}e{idx}_"))
        out[f"{prefix}states"] = self.states
        out[f"{prefix}tau"] = self.tau
        out[f"{prefix}proto_steps"] = self.proto_steps
        out[f"{prefix}b_bal"] = self.b_bal
        out[f"{prefix}prototypes"] = self.prototypes
        out[f"{prefix}slot_jitter"] = self._slot_jitter
        out[f"{prefix}cos_mean"] = self.cos_mean
        out[f"{prefix}cos_var"] = self.cos_var
        out[f"{prefix}cos_count"] = self.cos_count
        out[f"{prefix}cooldown_steps"] = self.cooldown_steps
        out[f"{prefix}novel_streak"] = self.novel_streak
        out[f"{prefix}e_shift_ref"] = self.e_shift_ref
        return out

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str, n_experts: int, generator: torch.Generator) -> None:
        if n_experts > self._n_experts:
            self.add_dormant_experts(n_experts - self._n_experts, generator)
        elif n_experts < self._n_experts:
            self.experts = self.experts[:n_experts]
            self._n_experts = n_experts

        self.shared_expert.load_state_arrays(arrays, f"{prefix}sh_")
        for idx, exp in enumerate(self.experts):
            exp.load_state_arrays(arrays, f"{prefix}e{idx}_")
        self.states = arrays[f"{prefix}states"].to(device=self.device, dtype=torch.int8)
        self.tau = arrays[f"{prefix}tau"].to(device=self.device, dtype=torch.int64)
        self.proto_steps = arrays[f"{prefix}proto_steps"].to(device=self.device, dtype=torch.int64)
        self.b_bal = arrays[f"{prefix}b_bal"].to(device=self.device, dtype=self.master_dtype)
        self.prototypes = arrays[f"{prefix}prototypes"].to(device=self.device, dtype=self.master_dtype)
        self._slot_jitter = arrays[f"{prefix}slot_jitter"].to(device=self.device, dtype=self.master_dtype)
        self.cos_mean = arrays[f"{prefix}cos_mean"].to(device=self.device, dtype=torch.float64)
        self.cos_var = arrays[f"{prefix}cos_var"].to(device=self.device, dtype=torch.float64)
        self.cos_count = arrays[f"{prefix}cos_count"].to(device=self.device, dtype=torch.int64)
        for req in ("cooldown_steps", "novel_streak", "e_shift_ref"):
            if f"{prefix}{req}" not in arrays:
                raise ValueError(f"Incompatible Level 6A checkpoint missing '{prefix}{req}'.")
        self.cooldown_steps = arrays[f"{prefix}cooldown_steps"].to(device=self.device, dtype=torch.int64)
        self.novel_streak = arrays[f"{prefix}novel_streak"].to(device=self.device, dtype=torch.int64)
        self.e_shift_ref = arrays[f"{prefix}e_shift_ref"].to(device=self.device, dtype=torch.float64)

"""Batched Zero-Autograd PyTorch Layers for Level 5C Real-Text Spring-PC (v5.3.2-locked).

Strictly isolated from Levels 1, 2, 4A, 4B, 5A, and 5B. Enforces:
  - Strict Zero-Autograd Contract (`requires_grad=False`, `@torch.no_grad()`, zero `nn.Parameter`).
  - Scale-invariant init: Layer 1 unit-norm (`std_w = g_tok = 1.2`, `std_g = sigma_g = 0.25`);
    upper layers (`l >= 2`) use `N_eff = max(1, min(N_act_in, top_k))` for init & Top-Decile stiffness.
  - Strict padding invariance via `torch.where(is_pad, prev, new)` across working memory.
  - Numerically stable `torch.log_softmax` Cross-Entropy & hybrid `float64` error EMA precision.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from .config import (
    GAUSSIAN_VARIANCE_FACTOR,
    STIFFNESS_MAX,
    STIFFNESS_MIN,
    TOP_DECILE_DIVISOR,
)
from .deep_selective_config import GATE_LOGIT_CLIP_MAX, GATE_LOGIT_CLIP_MIN, logit_scalar
from .torch_realtext_config import TorchRealTextConfig
from .types import ERROR_EMA_MIN

_UNIT: float = 1.0
_ZERO: float = 0.0


@torch.no_grad()
def _sigmoid_clipped(z: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(torch.clamp(z, GATE_LOGIT_CLIP_MIN, GATE_LOGIT_CLIP_MAX))


@torch.no_grad()
def _tanh_floored_deriv(v: torch.Tensor, eps_f: float) -> torch.Tensor:
    t = torch.tanh(v)
    return torch.clamp(_UNIT - t * t, min=eps_f)


@torch.no_grad()
def _tanh_exact_deriv(v: torch.Tensor) -> torch.Tensor:
    t = torch.tanh(v)
    return _UNIT - t * t


class TorchSelectiveResidualLayer:
    """Batched Zero-Autograd Selective-Gate Residual Layer (`CPU` & `CUDA`, `float32` & `float64`)."""

    @torch.no_grad()
    def __init__(
        self,
        n_inputs: int,
        n_columns: int,
        config: TorchRealTextConfig,
        init_active: int,
        generator: torch.Generator,
        is_first_layer: bool,
        device: torch.device,
        dtype: torch.dtype,
        active_input_mask: torch.Tensor | None = None,
    ) -> None:
        if isinstance(n_inputs, bool) or not isinstance(n_inputs, int) or n_inputs < 1:
            raise ValueError(f"n_inputs must be an int >= 1, got {n_inputs!r}.")
        if isinstance(n_columns, bool) or not isinstance(n_columns, int) or n_columns < 1:
            raise ValueError(f"n_columns must be an int >= 1, got {n_columns!r}.")
        if not isinstance(config, TorchRealTextConfig):
            raise TypeError(f"config must be a TorchRealTextConfig, got {type(config).__name__}.")
        if isinstance(init_active, bool) or not isinstance(init_active, int) or not (1 <= init_active <= n_columns):
            raise ValueError(f"init_active must be an int in [1, {n_columns}], got {init_active!r}.")
        if not isinstance(is_first_layer, bool):
            raise TypeError(f"is_first_layer must be a bool, got {type(is_first_layer).__name__}.")

        self._n_inputs: int = n_inputs
        self._n_columns: int = n_columns
        self._config: TorchRealTextConfig = config
        self._is_first_layer: bool = is_first_layer
        self._device: torch.device = device
        self._dtype: torch.dtype = dtype

        if active_input_mask is None:
            in_mask = torch.ones(n_inputs, dtype=torch.bool, device=device, requires_grad=False)
        else:
            in_mask = active_input_mask.to(device=device, dtype=torch.bool).clone()
            if in_mask.ndim != 1 or in_mask.shape[0] != n_inputs:
                raise ValueError(
                    f"active_input_mask must be 1D of length {n_inputs}, got shape {tuple(in_mask.shape)}."
                )
        self._active_input_mask: torch.Tensor = in_mask

        # Cyclic gate-bias bank alpha_0 in (0, 1) and c_0 = logit(alpha_0).
        bank = config.alpha_init_bank
        bank_len = len(bank)
        alpha_vals = [float(bank[j % bank_len]) for j in range(n_columns)]
        c_vals = [logit_scalar(a0) for a0 in alpha_vals]
        self._alpha_init: torch.Tensor = torch.tensor(
            alpha_vals, device=device, dtype=dtype, requires_grad=False
        )
        self._c_init: torch.Tensor = torch.tensor(
            c_vals, device=device, dtype=dtype, requires_grad=False
        )

        # Content 3-state springs (W, W0, K_W, U_W) and protected bias (b, b0, kb).
        self.W: torch.Tensor = torch.zeros((n_columns, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.W0: torch.Tensor = torch.zeros((n_columns, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.K_W: torch.Tensor = torch.zeros((n_columns, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.U_W: torch.Tensor = torch.zeros((n_columns, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.b: torch.Tensor = torch.zeros(n_columns, device=device, dtype=dtype, requires_grad=False)
        self.b0: torch.Tensor = torch.zeros(n_columns, device=device, dtype=dtype, requires_grad=False)
        self.kb: torch.Tensor = torch.zeros(n_columns, device=device, dtype=dtype, requires_grad=False)

        # Selective gate 3-state springs (G, G0, K_G, U_G) and protected bias (c, c0, kc).
        self.G: torch.Tensor = torch.zeros((n_columns, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.G0: torch.Tensor = torch.zeros((n_columns, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.K_G: torch.Tensor = torch.zeros((n_columns, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.U_G: torch.Tensor = torch.zeros((n_columns, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.c: torch.Tensor = torch.zeros(n_columns, device=device, dtype=dtype, requires_grad=False)
        self.c0: torch.Tensor = torch.zeros(n_columns, device=device, dtype=dtype, requires_grad=False)
        self.kc: torch.Tensor = torch.zeros(n_columns, device=device, dtype=dtype, requires_grad=False)

        # Per-layer error EMA kept strictly in float64 (hybrid precision, Section 3.4).
        self.error_ema: torch.Tensor = torch.zeros(n_columns, device=device, dtype=torch.float64, requires_grad=False)
        self.error_ema[:init_active] = float(config.error_ema_init)

        # Batched working memory (excluded from checkpoints; zeroed on reset_state(batch_size)).
        self._batch_size: int = 1
        self.v: torch.Tensor = torch.zeros((1, n_columns), device=device, dtype=dtype, requires_grad=False)
        self.psi_W: torch.Tensor = torch.zeros((1, n_columns, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.psi_b: torch.Tensor = torch.zeros((1, n_columns), device=device, dtype=dtype, requires_grad=False)
        self.psi_G: torch.Tensor = torch.zeros((1, n_columns, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.psi_c: torch.Tensor = torch.zeros((1, n_columns), device=device, dtype=dtype, requires_grad=False)
        self.x_bar: torch.Tensor = torch.zeros((1, n_columns, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.last_alpha: torch.Tensor = torch.zeros((1, n_columns), device=device, dtype=dtype, requires_grad=False)
        self.last_delta_gate: torch.Tensor = torch.zeros((1, n_columns), device=device, dtype=dtype, requires_grad=False)

        # Initialize initial ACTIVE rows; DORMANT rows remain bitwise 0.0.
        init_rows = torch.arange(init_active, device=device, dtype=torch.long)
        self._init_rows(init_rows, in_mask, generator)

    def _effective_fan_in(self, n_act_in: int) -> int:
        """Top-K scale-invariant routed fan-in: min(n_act_in, top_k) for upper layers (l >= 2), else n_act_in."""
        if not self._is_first_layer and self._config.top_k is not None:
            return max(1, min(n_act_in, self._config.top_k))
        return max(1, n_act_in)

    @torch.no_grad()
    def _init_rows(
        self,
        row_indices: torch.Tensor,
        in_mask: torch.Tensor,
        generator: torch.Generator,
    ) -> None:
        cfg = self._config
        n_rows = int(row_indices.numel())
        n_act_in = int(in_mask.sum().item())
        if n_rows == 0:
            return

        if n_act_in > 0:
            if self._is_first_layer:
                # Section 3.2: unit-norm input embeddings -> no 1/sqrt(d) dilution.
                std_w = cfg.g_tok
                std_g = cfg.sigma_g
            else:
                eff_fan_in = self._effective_fan_in(n_act_in)
                inv_sqrt_in = _UNIT / math.sqrt(float(eff_fan_in))
                std_w = cfg.upper_w_gain * inv_sqrt_in
                std_g = cfg.sigma_g * inv_sqrt_in

            in_cols = torch.nonzero(in_mask, as_tuple=False).squeeze(-1)
            w_draw = (
                torch.randn((n_rows, n_act_in), generator=generator, device=self._device, dtype=self._dtype)
                * std_w
            )
            self.W[row_indices[:, None], in_cols[None, :]] = w_draw
            if cfg.use_selective_gate:
                g_draw = (
                    torch.randn((n_rows, n_act_in), generator=generator, device=self._device, dtype=self._dtype)
                    * std_g
                )
                self.G[row_indices[:, None], in_cols[None, :]] = g_draw

        if cfg.sigma_b_init > _ZERO:
            b_draw = (
                torch.randn((n_rows,), generator=generator, device=self._device, dtype=self._dtype)
                * cfg.sigma_b_init
            )
            self.b[row_indices] = b_draw

        self.c[row_indices] = self._c_init[row_indices]
        self.c0[row_indices] = self._c_init[row_indices]

    # -- Metadata & Views ----------------------------------------------------

    @property
    def n_inputs(self) -> int:
        return self._n_inputs

    @property
    def n_columns(self) -> int:
        return self._n_columns

    @property
    def is_first_layer(self) -> bool:
        return self._is_first_layer

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def alpha_init(self) -> torch.Tensor:
        return self._alpha_init.clone()

    @property
    def c_init(self) -> torch.Tensor:
        return self._c_init.clone()

    @torch.no_grad()
    def set_alpha_init(self, alpha_init: torch.Tensor) -> None:
        arr = alpha_init.to(device=self._device, dtype=self._dtype).clone()
        if arr.ndim != 1 or arr.shape[0] != self._n_columns:
            raise ValueError(f"alpha_init must have shape ({self._n_columns},), got {tuple(arr.shape)}.")
        self._alpha_init = arr
        c_vals = [logit_scalar(float(a0)) for a0 in arr.detach().cpu().tolist()]
        self._c_init = torch.tensor(c_vals, device=self._device, dtype=self._dtype, requires_grad=False)

    def active_input_mask(self) -> torch.Tensor:
        return self._active_input_mask.clone()

    @torch.no_grad()
    def set_active_input_mask(self, active_input_mask: torch.Tensor) -> None:
        mask = active_input_mask.to(device=self._device, dtype=torch.bool).clone()
        if mask.ndim != 1 or mask.shape[0] != self._n_inputs:
            raise ValueError(
                f"active_input_mask must be 1D of length {self._n_inputs}, got shape {tuple(mask.shape)}."
            )
        self._active_input_mask = mask

    def memory_bytes(self) -> int:
        total = 0
        for t in (
            self.W, self.W0, self.K_W, self.U_W, self.b, self.b0, self.kb,
            self.G, self.G0, self.K_G, self.U_G, self.c, self.c0, self.kc,
            self._alpha_init, self._c_init, self.error_ema, self._active_input_mask,
            self.v, self.psi_W, self.psi_b, self.psi_G, self.psi_c,
            self.x_bar, self.last_alpha, self.last_delta_gate,
        ):
            total += int(t.nelement() * t.element_size())
        return total

    # -- Working Memory Management -------------------------------------------

    @torch.no_grad()
    def reset_state(self, batch_size: int = 1) -> None:
        """Zero all batched temporary working memory without mutating springs or error_ema."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}.")
        self._batch_size = batch_size
        h, n_in = self._n_columns, self._n_inputs
        dev, dt = self._device, self._dtype
        self.v = torch.zeros((batch_size, h), device=dev, dtype=dt, requires_grad=False)
        self.psi_W = torch.zeros((batch_size, h, n_in), device=dev, dtype=dt, requires_grad=False)
        self.psi_b = torch.zeros((batch_size, h), device=dev, dtype=dt, requires_grad=False)
        self.psi_G = torch.zeros((batch_size, h, n_in), device=dev, dtype=dt, requires_grad=False)
        self.psi_c = torch.zeros((batch_size, h), device=dev, dtype=dt, requires_grad=False)
        self.x_bar = torch.zeros((batch_size, h, n_in), device=dev, dtype=dt, requires_grad=False)
        self.last_alpha = torch.zeros((batch_size, h), device=dev, dtype=dt, requires_grad=False)
        self.last_delta_gate = torch.zeros((batch_size, h), device=dev, dtype=dt, requires_grad=False)

    # -- Batched Coupled Selective Gate Forward & Peek -----------------------

    @torch.no_grad()
    def peek_step(
        self,
        x_in: torch.Tensor,
        non_dormant_mask: torch.Tensor,
        g_eff: torch.Tensor,
        v_prev: torch.Tensor | None = None,
        residual_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read-only batched forward step returning `(mu_out, v_next, u, alpha, delta_gate)` of shape `(B, H)`."""
        v_ref = self.v if v_prev is None else v_prev
        nd_2d = non_dormant_mask.unsqueeze(0)

        u_raw = torch.matmul(x_in, self.W.T) + self.b.unsqueeze(0)
        u = torch.where(nd_2d, u_raw, _ZERO)

        if self._config.use_selective_gate:
            gate_logit = torch.matmul(x_in, self.G.T) + self.c.unsqueeze(0)
            alpha_raw = _sigmoid_clipped(gate_logit)
            alpha = torch.where(nd_2d, alpha_raw, _ZERO)
            delta_gate = torch.where(nd_2d, (u - v_ref) * alpha * (_UNIT - alpha), _ZERO)
        else:
            alpha = torch.where(nd_2d, self._alpha_init.unsqueeze(0), _ZERO)
            delta_gate = torch.zeros_like(u)

        v_next = torch.where(nd_2d, (_UNIT - alpha) * v_ref + alpha * u, _ZERO)
        if not bool(torch.isfinite(v_next).all().item()):
            raise FloatingPointError("Non-finite membrane potential v_next in TorchSelectiveResidualLayer.")

        h_nl = torch.where(g_eff == _ZERO, _ZERO, g_eff * torch.tanh(v_next))
        if self._is_first_layer:
            mu_out = h_nl
        else:
            if residual_in is None:
                raise ValueError("residual_in is required for layers l >= 2.")
            mu_out = residual_in + self._config.alpha_res * h_nl

        return mu_out, v_next, u, alpha, delta_gate

    @torch.no_grad()
    def forward_temporal(
        self,
        x_in: torch.Tensor,
        non_dormant_mask: torch.Tensor,
        g_eff: torch.Tensor,
        active_input_mask: torch.Tensor,
        is_pad: torch.Tensor,
        prev_mu_out: torch.Tensor,
        residual_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance clean batched forward working memory with strict `<PAD>` freeze via `torch.where`."""
        b_size = int(x_in.shape[0])
        if self.v.shape[0] != b_size:
            self.reset_state(batch_size=b_size)

        mu_cand, v_cand, _, alpha_cand, dg_cand = self.peek_step(
            x_in,
            non_dormant_mask=non_dormant_mask,
            g_eff=g_eff,
            v_prev=self.v,
            residual_in=residual_in,
        )

        # Exact O(1) eligibility traces (B, H, n_in).
        cell_in_3d = (non_dormant_mask[:, None] & active_input_mask[None, :]).unsqueeze(0)
        nd_2d = non_dormant_mask.unsqueeze(0)
        decay_2d = _UNIT - alpha_cand
        decay_3d = decay_2d.unsqueeze(-1)
        alpha_3d = alpha_cand.unsqueeze(-1)
        x_3d = x_in.unsqueeze(1)

        psi_W_cand = torch.where(cell_in_3d, decay_3d * self.psi_W + alpha_3d * x_3d, _ZERO)
        psi_b_cand = torch.where(nd_2d, decay_2d * self.psi_b + alpha_cand, _ZERO)
        if self._config.use_selective_gate:
            dg_3d = dg_cand.unsqueeze(-1)
            psi_G_cand = torch.where(cell_in_3d, decay_3d * self.psi_G + dg_3d * x_3d, _ZERO)
            psi_c_cand = torch.where(nd_2d, decay_2d * self.psi_c + dg_cand, _ZERO)
        else:
            psi_G_cand = torch.zeros_like(self.psi_G)
            psi_c_cand = torch.zeros_like(self.psi_c)

        x_bar_cand = torch.where(cell_in_3d, decay_3d * self.x_bar + alpha_3d * torch.abs(x_3d), _ZERO)

        # Padding-invariant freeze (Section 3.3).
        pad_2d = is_pad.unsqueeze(-1)
        pad_3d = is_pad.view(b_size, 1, 1)

        v_next = torch.where(pad_2d, self.v, v_cand)
        psi_W_next = torch.where(pad_3d, self.psi_W, psi_W_cand)
        psi_b_next = torch.where(pad_2d, self.psi_b, psi_b_cand)
        psi_G_next = torch.where(pad_3d, self.psi_G, psi_G_cand)
        psi_c_next = torch.where(pad_2d, self.psi_c, psi_c_cand)
        x_bar_next = torch.where(pad_3d, self.x_bar, x_bar_cand)
        alpha_next = torch.where(pad_2d, self.last_alpha, alpha_cand)
        dg_next = torch.where(pad_2d, self.last_delta_gate, dg_cand)
        mu_next = torch.where(pad_2d, prev_mu_out, mu_cand)

        if not (
            bool(torch.isfinite(psi_W_next).all().item())
            and bool(torch.isfinite(psi_G_next).all().item())
            and bool(torch.isfinite(x_bar_next).all().item())
        ):
            raise FloatingPointError("Non-finite eligibility traces in TorchSelectiveResidualLayer.")

        self.v = v_next
        self.psi_W = psi_W_next
        self.psi_b = psi_b_next
        self.psi_G = psi_G_next
        self.psi_c = psi_c_next
        self.x_bar = x_bar_next
        self.last_alpha = alpha_next
        self.last_delta_gate = dg_next
        return mu_next, v_next, alpha_next, dg_next

    # -- Scale-Invariant Stiffness & Frustration Queries ---------------------

    @torch.no_grad()
    def effective_stiffness_parts(
        self,
        non_dormant_mask: torch.Tensor,
        active_input_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(k_eff_layer, k_eff_W, k_eff_G)` of shape `(H,)` (`float64` precision)."""
        m_in = self._active_input_mask if active_input_mask is None else active_input_mask
        n_act_in = int(m_in.sum().item())
        if n_act_in == 0:
            z = torch.zeros(self._n_columns, device=self._device, dtype=torch.float64, requires_grad=False)
            return z, z.clone(), z.clone()

        eff_fan_in = self._effective_fan_in(n_act_in)
        top_m = max(1, (eff_fan_in + TOP_DECILE_DIVISOR - 1) // TOP_DECILE_DIVISOR)

        kw_active = self.K_W[:, m_in].to(torch.float64)
        k_eff_w = torch.sort(kw_active, dim=1).values[:, -top_m:].mean(dim=1)
        k_eff_w = torch.where(non_dormant_mask, k_eff_w, _ZERO)

        if self._config.use_selective_gate:
            kg_active = self.K_G[:, m_in].to(torch.float64)
            k_eff_g = torch.sort(kg_active, dim=1).values[:, -top_m:].mean(dim=1)
            k_eff_g = torch.where(non_dormant_mask, k_eff_g, _ZERO)
            k_eff_layer = 0.5 * (k_eff_w + k_eff_g)
        else:
            k_eff_g = torch.zeros(self._n_columns, device=self._device, dtype=torch.float64, requires_grad=False)
            k_eff_layer = k_eff_w.clone()
        return k_eff_layer, k_eff_w, k_eff_g

    @torch.no_grad()
    def mechanical_frustration(
        self,
        non_dormant_mask: torch.Tensor,
        active_input_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m_in = self._active_input_mask if active_input_mask is None else active_input_mask
        n_act_in = int(m_in.sum().item())
        if n_act_in == 0:
            return torch.zeros(self._n_columns, device=self._device, dtype=torch.float64, requires_grad=False)
        f_w = (self.K_W[:, m_in] * torch.abs(self.W[:, m_in] - self.W0[:, m_in])).to(torch.float64).mean(dim=1)
        if self._config.use_selective_gate:
            f_g = (self.K_G[:, m_in] * torch.abs(self.G[:, m_in] - self.G0[:, m_in])).to(torch.float64).mean(dim=1)
            frust = 0.5 * (f_w + f_g)
        else:
            frust = f_w
        return torch.where(non_dormant_mask, frust, _ZERO)

    # -- Block-Partitioned Deep Silent Wake, Sleep, Hot-Plug, Relaxation -----

    @torch.no_grad()
    def wake_rows(
        self,
        woken_indices: torch.Tensor,
        active_input_mask: torch.Tensor,
        generator: torch.Generator,
    ) -> None:
        if woken_indices.numel() == 0:
            return
        self._active_input_mask = active_input_mask.to(device=self._device, dtype=torch.bool).clone()

        for mat in (self.W, self.W0, self.K_W, self.U_W, self.G, self.G0, self.K_G, self.U_G):
            mat[woken_indices, :] = _ZERO
        for vec in (self.b, self.b0, self.kb, self.c, self.c0, self.kc):
            vec[woken_indices] = _ZERO
        for bmat in (self.psi_W, self.psi_G, self.x_bar):
            bmat[:, woken_indices, :] = _ZERO
        for bvec in (self.v, self.psi_b, self.psi_c, self.last_alpha, self.last_delta_gate):
            bvec[:, woken_indices] = _ZERO

        self.error_ema[woken_indices] = float(self._config.error_ema_init)
        self._init_rows(woken_indices, self._active_input_mask, generator)

    @torch.no_grad()
    def zero_block_outgoing(self, existing_rows: torch.Tensor, woken_cols: torch.Tensor) -> None:
        """Block-Partitioned Deep Silent Wake: zero `[existing, woken]` in layers `l >= 2`."""
        if existing_rows.numel() == 0 or woken_cols.numel() == 0:
            return
        r_idx = existing_rows[:, None]
        c_idx = woken_cols[None, :]
        for mat in (self.W, self.W0, self.K_W, self.U_W, self.G, self.G0, self.K_G, self.U_G):
            mat[r_idx, c_idx] = _ZERO
        for bmat in (self.psi_W, self.psi_G, self.x_bar):
            bmat[:, r_idx, c_idx] = _ZERO

    @torch.no_grad()
    def sleep_rows(self, indices: torch.Tensor) -> None:
        if indices.numel() == 0:
            return
        for mat in (self.W, self.W0, self.K_W, self.U_W, self.G, self.G0, self.K_G, self.U_G):
            mat[indices, :] = _ZERO
        for vec in (self.b, self.b0, self.kb, self.c, self.c0, self.kc, self.error_ema):
            vec[indices] = _ZERO
        for bmat in (self.psi_W, self.psi_G, self.x_bar):
            bmat[:, indices, :] = _ZERO
        for bvec in (self.v, self.psi_b, self.psi_c, self.last_alpha, self.last_delta_gate):
            bvec[:, indices] = _ZERO

    @torch.no_grad()
    def zero_incoming_columns(self, col_indices: Sequence[int] | torch.Tensor) -> None:
        cols = (
            col_indices.to(device=self._device, dtype=torch.long)
            if isinstance(col_indices, torch.Tensor)
            else torch.tensor(list(col_indices), device=self._device, dtype=torch.long)
        )
        if cols.numel() == 0:
            return
        for mat in (self.W, self.W0, self.K_W, self.U_W, self.G, self.G0, self.K_G, self.U_G):
            mat[:, cols] = _ZERO
        for bmat in (self.psi_W, self.psi_G, self.x_bar):
            bmat[:, :, cols] = _ZERO

    @torch.no_grad()
    def expand_dormant(self, num_new_columns: int) -> None:
        """In-device Hot-Plug append `num_new_columns` bitwise-zero DORMANT rows continuing cyclic bank."""
        if isinstance(num_new_columns, bool) or not isinstance(num_new_columns, int) or num_new_columns <= 0:
            raise ValueError(f"num_new_columns must be an int >= 1, got {num_new_columns!r}.")

        old_h = self._n_columns
        n_in = self._n_inputs
        b_sz = int(self.v.shape[0])
        dev, dt = self._device, self._dtype
        bank = self._config.alpha_init_bank
        bank_len = len(bank)

        new_a0_vals = [float(bank[(old_h + i) % bank_len]) for i in range(num_new_columns)]
        new_c0_vals = [logit_scalar(a) for a in new_a0_vals]
        self._alpha_init = torch.cat(
            [self._alpha_init, torch.tensor(new_a0_vals, device=dev, dtype=dt, requires_grad=False)], dim=0
        )
        self._c_init = torch.cat(
            [self._c_init, torch.tensor(new_c0_vals, device=dev, dtype=dt, requires_grad=False)], dim=0
        )

        z_mat = torch.zeros((num_new_columns, n_in), device=dev, dtype=dt, requires_grad=False)
        z_vec = torch.zeros(num_new_columns, device=dev, dtype=dt, requires_grad=False)
        z_f64 = torch.zeros(num_new_columns, device=dev, dtype=torch.float64, requires_grad=False)
        z_bmat = torch.zeros((b_sz, num_new_columns, n_in), device=dev, dtype=dt, requires_grad=False)
        z_bvec = torch.zeros((b_sz, num_new_columns), device=dev, dtype=dt, requires_grad=False)

        self.W = torch.cat([self.W, z_mat], dim=0)
        self.W0 = torch.cat([self.W0, z_mat.clone()], dim=0)
        self.K_W = torch.cat([self.K_W, z_mat.clone()], dim=0)
        self.U_W = torch.cat([self.U_W, z_mat.clone()], dim=0)
        self.b = torch.cat([self.b, z_vec], dim=0)
        self.b0 = torch.cat([self.b0, z_vec.clone()], dim=0)
        self.kb = torch.cat([self.kb, z_vec.clone()], dim=0)

        self.G = torch.cat([self.G, z_mat.clone()], dim=0)
        self.G0 = torch.cat([self.G0, z_mat.clone()], dim=0)
        self.K_G = torch.cat([self.K_G, z_mat.clone()], dim=0)
        self.U_G = torch.cat([self.U_G, z_mat.clone()], dim=0)
        self.c = torch.cat([self.c, z_vec.clone()], dim=0)
        self.c0 = torch.cat([self.c0, z_vec.clone()], dim=0)
        self.kc = torch.cat([self.kc, z_vec.clone()], dim=0)

        self.error_ema = torch.cat([self.error_ema, z_f64], dim=0)
        self.v = torch.cat([self.v, z_bvec], dim=1)
        self.psi_W = torch.cat([self.psi_W, z_bmat], dim=1)
        self.psi_b = torch.cat([self.psi_b, z_bvec.clone()], dim=1)
        self.psi_G = torch.cat([self.psi_G, z_bmat.clone()], dim=1)
        self.psi_c = torch.cat([self.psi_c, z_bvec.clone()], dim=1)
        self.x_bar = torch.cat([self.x_bar, z_bmat.clone()], dim=1)
        self.last_alpha = torch.cat([self.last_alpha, z_bvec.clone()], dim=1)
        self.last_delta_gate = torch.cat([self.last_delta_gate, z_bvec.clone()], dim=1)
        self._n_columns = old_h + num_new_columns

    @torch.no_grad()
    def expand_inputs(self, num_new_inputs: int) -> None:
        """In-device Hot-Plug append `num_new_inputs` bitwise-zero incoming columns (layers `l >= 2`)."""
        if isinstance(num_new_inputs, bool) or not isinstance(num_new_inputs, int) or num_new_inputs <= 0:
            raise ValueError(f"num_new_inputs must be an int >= 1, got {num_new_inputs!r}.")
        b_sz = int(self.v.shape[0])
        dev, dt = self._device, self._dtype
        z_cols = torch.zeros((self._n_columns, num_new_inputs), device=dev, dtype=dt, requires_grad=False)
        z_bcols = torch.zeros((b_sz, self._n_columns, num_new_inputs), device=dev, dtype=dt, requires_grad=False)

        self.W = torch.cat([self.W, z_cols], dim=1)
        self.W0 = torch.cat([self.W0, z_cols.clone()], dim=1)
        self.K_W = torch.cat([self.K_W, z_cols.clone()], dim=1)
        self.U_W = torch.cat([self.U_W, z_cols.clone()], dim=1)
        self.G = torch.cat([self.G, z_cols.clone()], dim=1)
        self.G0 = torch.cat([self.G0, z_cols.clone()], dim=1)
        self.K_G = torch.cat([self.K_G, z_cols.clone()], dim=1)
        self.U_G = torch.cat([self.U_G, z_cols.clone()], dim=1)
        self.psi_W = torch.cat([self.psi_W, z_bcols], dim=2)
        self.psi_G = torch.cat([self.psi_G, z_bcols.clone()], dim=2)
        self.x_bar = torch.cat([self.x_bar, z_bcols.clone()], dim=2)
        self._active_input_mask = torch.cat(
            [self._active_input_mask, torch.zeros(num_new_inputs, dtype=torch.bool, device=dev, requires_grad=False)],
            dim=0,
        )
        self._n_inputs += num_new_inputs

    @torch.no_grad()
    def relax(self, non_dormant_mask: torch.Tensor, steps: int = 1) -> None:
        if steps <= 0 or not bool(non_dormant_mask.any().item()):
            return
        cfg = self._config
        nd = non_dormant_mask

        def _relax_pair(fast: torch.Tensor, anchor: torch.Tensor, stiff: torch.Tensor) -> torch.Tensor:
            k_c = torch.clamp(stiff[nd], STIFFNESS_MIN, STIFFNESS_MAX)
            sp = cfg.eta_rel * cfg.gamma * k_c
            den = _UNIT + sp
            val = fast[nd]
            anc = anchor[nd]
            for _ in range(steps):
                val = (val + sp * anc) / den
            return val

        self.W[nd] = _relax_pair(self.W, self.W0, self.K_W)
        self.b[nd] = _relax_pair(self.b, self.b0, self.kb)
        if cfg.use_selective_gate:
            self.G[nd] = _relax_pair(self.G, self.G0, self.K_G)
            self.c[nd] = _relax_pair(self.c, self.c0, self.kc)

    # -- Batched Local Dual-Spring Update (Content + Gate) -------------------

    @torch.no_grad()
    def update_local_batch(
        self,
        error: torch.Tensor,
        v_post: torch.Tensor,
        non_dormant_mask: torch.Tensor,
        maturing_mask: torch.Tensor,
        route_mask: torch.Tensor,
        active_sample_mask: torch.Tensor,
        g_eff: torch.Tensor,
        psi_W_eff: torch.Tensor,
        psi_b_eff: torch.Tensor,
        psi_G_eff: torch.Tensor,
        psi_c_eff: torch.Tensor,
        x_bar_eff: torch.Tensor,
        global_error_ema: float,
        active_input_mask: torch.Tensor,
        routed_input_mask: torch.Tensor,
        source_maturing_mask: torch.Tensor,
    ) -> None:
        """Update content `(W, b)` and gate `(G, c)` springs strictly on active routed rows & columns."""
        cfg = self._config
        dev, dt = self._device, self._dtype
        self._active_input_mask = active_input_mask.to(device=dev, dtype=torch.bool).clone()

        r_act = route_mask & active_sample_mask.unsqueeze(-1)  # (B, H)
        row_any = non_dormant_mask & r_act.any(dim=0)  # (H,)
        if not bool(row_any.any().item()):
            return

        r_act_f = r_act.to(dt)
        row_counts = r_act_f.sum(dim=0).clamp(min=_UNIT)  # (H,)

        m_in = self._active_input_mask
        n_act_in = int(m_in.sum().item())
        r_in_act = routed_input_mask & active_sample_mask.unsqueeze(-1)  # (B, n_in)

        pair_act = r_act.unsqueeze(2) & r_in_act.unsqueeze(1)  # (B, H, n_in)
        pair_act_f = pair_act.to(dt)
        pair_any = pair_act.any(dim=0) & m_in.unsqueeze(0)  # (H, n_in)
        pair_counts = pair_act_f.sum(dim=0).clamp(min=_UNIT)  # (H, n_in)

        layer_scale = _UNIT if self._is_first_layer else cfg.alpha_res
        f_prime_tilde = _tanh_floored_deriv(v_post, cfg.eps_f)
        drive_v = layer_scale * g_eff * error * f_prime_tilde  # (B, H)

        boost_mat = maturing_mask[:, None] | source_maturing_mask[None, :]
        eta_mat_w = torch.where(
            boost_mat,
            torch.tensor(cfg.eta_mat, device=dev, dtype=dt),
            torch.tensor(cfg.eta_act, device=dev, dtype=dt),
        )
        eta_vec_b = torch.where(
            maturing_mask,
            torch.tensor(cfg.eta_mat, device=dev, dtype=dt),
            torch.tensor(cfg.eta_act, device=dev, dtype=dt),
        )
        eta_mat_g = cfg.gate_lr_mult * eta_mat_w
        eta_vec_c = cfg.gate_lr_mult * eta_vec_b

        # Hybrid float64 error EMA & stiffness gate g_err.
        err_sq_mean = (
            (error.to(torch.float64).square() * r_act.to(torch.float64)).sum(dim=0)
            / r_act.to(torch.float64).sum(dim=0).clamp(min=_UNIT)
        )
        ema_curr = torch.clamp(self.error_ema, min=ERROR_EMA_MIN)
        error_ema_next = (_UNIT - cfg.rho_e) * ema_curr + cfg.rho_e * err_sq_mean
        e_eff = torch.clamp(error_ema_next, min=float(global_error_ema))
        g_err_f64 = torch.exp(-e_eff / (GAUSSIAN_VARIANCE_FACTOR * cfg.sigma_e * cfg.sigma_e))
        g_err = g_err_f64.to(dt)
        denom_a = GAUSSIAN_VARIANCE_FACTOR * cfg.sigma_a * cfg.sigma_a

        x_bar_mean = (x_bar_eff * pair_act_f).sum(dim=0) / pair_counts
        has_pair_row = pair_any.any(dim=1)
        eff_fan_in = self._effective_fan_in(n_act_in) if n_act_in > 0 else 1
        top_m = max(1, (eff_fan_in + TOP_DECILE_DIVISOR - 1) // TOP_DECILE_DIVISOR)

        def _spring_update_matrix(
            w_curr: torch.Tensor,
            w0_curr: torch.Tensor,
            k_curr_raw: torch.Tensor,
            u_curr: torch.Tensor,
            psi_mat: torch.Tensor,
            eta_drive: torch.Tensor,
            eta_spring: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            delta_b = torch.clamp(drive_v.unsqueeze(-1) * psi_mat, -cfg.delta_max, cfg.delta_max)
            delta_pc = torch.where(pair_any, (delta_b * pair_act_f).sum(dim=0) / pair_counts, _ZERO)

            k_curr = torch.clamp(k_curr_raw, STIFFNESS_MIN, STIFFNESS_MAX)
            sp = eta_spring * cfg.gamma * k_curr
            w_cand = (w_curr + eta_drive * delta_pc + sp * w0_curr) / (_UNIT + sp)
            w_next = torch.where(pair_any, w_cand, w_curr)
            w_next = torch.where(m_in.unsqueeze(0), w_next, _ZERO)

            shield = torch.clamp(_UNIT - k_curr, min=_ZERO).pow(cfg.p)
            w0_cand = w0_curr + cfg.beta * shield * (w_next - w0_curr)
            w0_next = torch.where(pair_any, w0_cand, w0_curr)
            w0_next = torch.where(m_in.unsqueeze(0), w0_next, _ZERO)

            u_cand = (_UNIT - cfg.rho_u) * u_curr + cfg.rho_u * (torch.abs(w_next) * x_bar_mean)
            u_next = torch.where(pair_any, u_cand, u_curr)
            u_next = torch.where(m_in.unsqueeze(0), u_next, _ZERO)

            neg_inf = torch.tensor(float("-inf"), device=dev, dtype=dt)
            u_masked = torch.where(pair_any, u_next, neg_inf)
            u_max_raw = u_masked.max(dim=1).values
            u_max = torch.where(has_pair_row, u_max_raw, _ZERO)
            denom = torch.clamp(u_max, min=cfg.u_scale) - cfg.u_floor + cfg.eps_z
            s_sel_raw = torch.clamp((u_next - cfg.u_floor) / denom.unsqueeze(-1), _ZERO, _UNIT)
            s_sel = torch.where(pair_any, s_sel_raw, _ZERO)

            diff = w_next - w0_next
            g_align = torch.exp(-(diff * diff) / denom_a)
            k_cand = torch.clamp(
                k_curr + cfg.alpha_k * (_UNIT - k_curr) * g_err.unsqueeze(-1) * g_align * s_sel,
                STIFFNESS_MIN,
                STIFFNESS_MAX,
            )
            k_next = torch.where(pair_any, k_cand, k_curr)
            k_next = torch.where(m_in.unsqueeze(0), k_next, _ZERO)

            if n_act_in > 0:
                k_eff_next = torch.sort(k_next[:, m_in], dim=1).values[:, -top_m:].mean(dim=1)
            else:
                k_eff_next = torch.zeros(self._n_columns, device=dev, dtype=dt, requires_grad=False)
            return w_next, w0_next, k_next, u_next, k_eff_next

        def _spring_update_bias(
            b_curr: torch.Tensor,
            b0_curr: torch.Tensor,
            kb_curr_raw: torch.Tensor,
            psi_vec: torch.Tensor,
            k_eff_cap: torch.Tensor,
            eta_drive: torch.Tensor,
            eta_spring: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            delta_b = (
                torch.clamp(drive_v * psi_vec, -cfg.delta_max, cfg.delta_max) * r_act_f
            ).sum(dim=0) / row_counts
            kb_curr = torch.clamp(kb_curr_raw, STIFFNESS_MIN, STIFFNESS_MAX)
            sp = eta_spring * cfg.gamma * kb_curr
            b_next = (b_curr + eta_drive * delta_b + sp * b0_curr) / (_UNIT + sp)
            shield = torch.clamp(_UNIT - kb_curr, min=_ZERO).pow(cfg.p)
            b0_next = b0_curr + cfg.beta * shield * (b_next - b0_curr)
            diff_b = b_next - b0_next
            g_align_b = torch.exp(-(diff_b * diff_b) / denom_a)
            kb_cand = kb_curr + cfg.alpha_b * (_UNIT - kb_curr) * g_err * g_align_b
            kb_next = torch.clamp(
                torch.maximum(kb_curr, torch.minimum(k_eff_cap, kb_cand)),
                STIFFNESS_MIN,
                STIFFNESS_MAX,
            )
            return b_next, b0_next, kb_next

        w_next, w0_next, kw_next, uw_next, k_eff_w = _spring_update_matrix(
            self.W, self.W0, self.K_W, self.U_W, psi_W_eff, eta_mat_w, eta_mat_w
        )
        b_next, b0_next, kb_next = _spring_update_bias(
            self.b, self.b0, self.kb, psi_b_eff, k_eff_w, eta_vec_b, eta_vec_b
        )

        if cfg.use_selective_gate:
            # Exact Physical Implicit Euler (v5.3.2-locked): drive uses gate_lr_mult*eta, restoring spring uses eta*gamma*K_G.
            g_next, g0_next, kg_next, ug_next, k_eff_g = _spring_update_matrix(
                self.G, self.G0, self.K_G, self.U_G, psi_G_eff, eta_mat_g, eta_mat_w
            )
            c_next, c0_next, kc_next = _spring_update_bias(
                self.c, self.c0, self.kc, psi_c_eff, k_eff_g, eta_vec_c, eta_vec_b
            )
        else:
            g_next, g0_next, kg_next, ug_next = self.G, self.G0, self.K_G, self.U_G
            c_next, c0_next, kc_next = self.c, self.c0, self.kc

        for arr in (
            w_next, w0_next, kw_next, uw_next, b_next, b0_next, kb_next,
            g_next, g0_next, kg_next, ug_next, c_next, c0_next, kc_next, error_ema_next,
        ):
            if not bool(torch.isfinite(arr[row_any]).all().item()):
                raise FloatingPointError("Non-finite state in TorchSelectiveResidualLayer.update_local_batch().")

        self.W[row_any] = w_next[row_any]
        self.W0[row_any] = w0_next[row_any]
        self.K_W[row_any] = kw_next[row_any]
        self.U_W[row_any] = uw_next[row_any]
        self.b[row_any] = b_next[row_any]
        self.b0[row_any] = b0_next[row_any]
        self.kb[row_any] = kb_next[row_any]
        self.error_ema[row_any] = error_ema_next[row_any]

        if cfg.use_selective_gate:
            self.G[row_any] = g_next[row_any]
            self.G0[row_any] = g0_next[row_any]
            self.K_G[row_any] = kg_next[row_any]
            self.U_G[row_any] = ug_next[row_any]
            self.c[row_any] = c_next[row_any]
            self.c0[row_any] = c0_next[row_any]
            self.kc[row_any] = kc_next[row_any]


class TorchSoftmaxVocabHead:
    """Batched Zero-Autograd Softmax + `torch.log_softmax` Cross-Entropy Vocabulary Head (`v5.3.2-locked`)."""

    @torch.no_grad()
    def __init__(
        self,
        n_inputs: int,
        vocab_size: int,
        config: TorchRealTextConfig,
        generator: torch.Generator,
        device: torch.device,
        dtype: torch.dtype,
        active_input_mask: torch.Tensor | None = None,
    ) -> None:
        if isinstance(n_inputs, bool) or not isinstance(n_inputs, int) or n_inputs < 1:
            raise ValueError(f"n_inputs must be an int >= 1, got {n_inputs!r}.")
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 2:
            raise ValueError(f"vocab_size must be an int >= 2, got {vocab_size!r}.")
        if not isinstance(config, TorchRealTextConfig):
            raise TypeError(f"config must be a TorchRealTextConfig, got {type(config).__name__}.")

        self._n_inputs: int = n_inputs
        self._vocab_size: int = vocab_size
        self._config: TorchRealTextConfig = config
        self._device: torch.device = device
        self._dtype: torch.dtype = dtype
        self._log_vocab: float = math.log(float(vocab_size))

        if active_input_mask is None:
            in_mask = torch.ones(n_inputs, dtype=torch.bool, device=device, requires_grad=False)
        else:
            in_mask = active_input_mask.to(device=device, dtype=torch.bool).clone()
            if in_mask.ndim != 1 or in_mask.shape[0] != n_inputs:
                raise ValueError(
                    f"active_input_mask must be 1D of length {n_inputs}, got shape {tuple(in_mask.shape)}."
                )
        self._active_input_mask: torch.Tensor = in_mask

        self.W: torch.Tensor = torch.zeros((vocab_size, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.W0: torch.Tensor = torch.zeros((vocab_size, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.K: torch.Tensor = torch.zeros((vocab_size, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.U: torch.Tensor = torch.zeros((vocab_size, n_inputs), device=device, dtype=dtype, requires_grad=False)
        self.b: torch.Tensor = torch.zeros(vocab_size, device=device, dtype=dtype, requires_grad=False)
        self.b0: torch.Tensor = torch.zeros(vocab_size, device=device, dtype=dtype, requires_grad=False)
        self.kb: torch.Tensor = torch.zeros(vocab_size, device=device, dtype=dtype, requires_grad=False)
        self.error_ema: torch.Tensor = torch.full(
            (vocab_size,), float(config.error_ema_init), device=device, dtype=torch.float64, requires_grad=False
        )

        n_act_in = int(in_mask.sum().item())
        if n_act_in > 0:
            scale = _UNIT / math.sqrt(float(n_act_in))
            in_cols = torch.nonzero(in_mask, as_tuple=False).squeeze(-1)
            w_draw = (
                torch.randn((vocab_size, n_act_in), generator=generator, device=device, dtype=dtype) * scale
            )
            self.W[:, in_cols] = w_draw

    @property
    def n_inputs(self) -> int:
        return self._n_inputs

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def log_vocab(self) -> float:
        return self._log_vocab

    def active_input_mask(self) -> torch.Tensor:
        return self._active_input_mask.clone()

    @torch.no_grad()
    def set_active_input_mask(self, active_input_mask: torch.Tensor) -> None:
        mask = active_input_mask.to(device=self._device, dtype=torch.bool).clone()
        if mask.ndim != 1 or mask.shape[0] != self._n_inputs:
            raise ValueError(
                f"active_input_mask must be 1D of length {self._n_inputs}, got shape {tuple(mask.shape)}."
            )
        self._active_input_mask = mask

    def _bias_frozen(self) -> bool:
        return self._config.top_k is not None and self._config.freeze_output_bias

    def memory_bytes(self) -> int:
        total = 0
        for t in (
            self.W, self.W0, self.K, self.U, self.b, self.b0, self.kb,
            self.error_ema, self._active_input_mask,
        ):
            total += int(t.nelement() * t.element_size())
        return total

    @torch.no_grad()
    def forward_logits_logprobs_probs(
        self,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute numerically stable `(logits, log_probs, probs)` of shape `(B, V)` via `torch.log_softmax`."""
        logits = torch.matmul(h, self.W.T) if self._bias_frozen() else torch.matmul(h, self.W.T) + self.b.unsqueeze(0)
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("Non-finite logits in TorchSoftmaxVocabHead.")
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        return logits, log_probs, probs

    @torch.no_grad()
    def cross_entropy_and_norm(
        self,
        log_probs: torch.Tensor,
        target_ids: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-sample `(ce, e_norm)` of shape `(B,)` (`0.0` on inactive samples)."""
        safe_tgt = torch.where(active_mask, target_ids, torch.zeros_like(target_ids))
        nll = -log_probs.gather(1, safe_tgt.unsqueeze(1)).squeeze(1)
        ce = torch.where(active_mask, torch.clamp(nll, min=_ZERO), torch.zeros_like(nll))
        e_norm = ce / self._log_vocab
        if not (bool(torch.isfinite(ce).all().item()) and bool(torch.isfinite(e_norm).all().item())):
            raise FloatingPointError("Non-finite cross-entropy in TorchSoftmaxVocabHead.")
        return ce, e_norm

    @torch.no_grad()
    def zero_incoming_columns(self, col_indices: Sequence[int] | torch.Tensor) -> None:
        cols = (
            col_indices.to(device=self._device, dtype=torch.long)
            if isinstance(col_indices, torch.Tensor)
            else torch.tensor(list(col_indices), device=self._device, dtype=torch.long)
        )
        if cols.numel() == 0:
            return
        self.W[:, cols] = _ZERO
        self.W0[:, cols] = _ZERO
        self.K[:, cols] = _ZERO
        self.U[:, cols] = _ZERO

    @torch.no_grad()
    def expand_inputs(self, num_new_inputs: int) -> None:
        if isinstance(num_new_inputs, bool) or not isinstance(num_new_inputs, int) or num_new_inputs <= 0:
            raise ValueError(f"num_new_inputs must be an int >= 1, got {num_new_inputs!r}.")
        dev, dt = self._device, self._dtype
        z_cols = torch.zeros((self._vocab_size, num_new_inputs), device=dev, dtype=dt, requires_grad=False)
        self.W = torch.cat([self.W, z_cols], dim=1)
        self.W0 = torch.cat([self.W0, z_cols.clone()], dim=1)
        self.K = torch.cat([self.K, z_cols.clone()], dim=1)
        self.U = torch.cat([self.U, z_cols.clone()], dim=1)
        self._active_input_mask = torch.cat(
            [self._active_input_mask, torch.zeros(num_new_inputs, dtype=torch.bool, device=dev, requires_grad=False)],
            dim=0,
        )
        self._n_inputs += num_new_inputs

    @torch.no_grad()
    def relax(self, steps: int = 1) -> None:
        if steps <= 0:
            return
        cfg = self._config
        k_c = torch.clamp(self.K, STIFFNESS_MIN, STIFFNESS_MAX)
        kb_c = torch.clamp(self.kb, STIFFNESS_MIN, STIFFNESS_MAX)
        sp_w = cfg.eta_rel * cfg.gamma * k_c
        sp_b = cfg.eta_rel * cfg.gamma * kb_c
        den_w = _UNIT + sp_w
        den_b = _UNIT + sp_b
        w = self.W
        b = self.b
        for _ in range(steps):
            w = (w + sp_w * self.W0) / den_w
            b = (b + sp_b * self.b0) / den_b
        self.W = w
        if not self._bias_frozen():
            self.b = b

    @torch.no_grad()
    def update_local_batch(
        self,
        h_fwd: torch.Tensor,
        e_fwd: torch.Tensor,
        e_norm_mean: float,
        output_error_ema: float,
        active_sample_mask: torch.Tensor,
        active_input_mask: torch.Tensor,
        routed_input_mask: torch.Tensor,
        source_maturing_mask: torch.Tensor,
    ) -> None:
        """Unified Output-Layer Forward Drive update averaged strictly over active routed samples."""
        cfg = self._config
        dev, dt = self._device, self._dtype
        m_in = active_input_mask.to(device=dev, dtype=torch.bool).clone()
        self._active_input_mask = m_in

        r_act = routed_input_mask & active_sample_mask.unsqueeze(-1)  # (B, H)
        r_act_f = r_act.to(dt)
        col_any = m_in & r_act.any(dim=0)  # (H,)
        col_counts = r_act_f.sum(dim=0).clamp(min=_UNIT)  # (H,)
        active_f = active_sample_mask.to(dt)
        active_count = active_f.sum().clamp(min=_UNIT)
        n_act_in = int(m_in.sum().item())
        n_col_in = int(col_any.sum().item())

        freeze_bias = self._bias_frozen()
        eta_w = torch.where(
            source_maturing_mask.unsqueeze(0),
            torch.tensor(cfg.eta_mat, device=dev, dtype=dt),
            torch.tensor(cfg.eta_act, device=dev, dtype=dt),
        )

        # Per-sample clipped outer product averaged over samples that routed column i.
        raw_outer = e_fwd.unsqueeze(2) * h_fwd.unsqueeze(1)  # (B, V, H)
        delta_pc_w = (
            torch.clamp(raw_outer, -cfg.delta_max, cfg.delta_max) * r_act_f.unsqueeze(1)
        ).sum(dim=0) / col_counts.unsqueeze(0)
        delta_pc_w = torch.where(col_any.unsqueeze(0), delta_pc_w, _ZERO)

        delta_pc_b = (
            torch.clamp(e_fwd, -cfg.delta_max, cfg.delta_max) * active_f.unsqueeze(-1)
        ).sum(dim=0) / active_count

        k_curr = torch.clamp(self.K, STIFFNESS_MIN, STIFFNESS_MAX)
        kb_curr = torch.clamp(self.kb, STIFFNESS_MIN, STIFFNESS_MAX)

        sp_w = eta_w * cfg.gamma * k_curr
        w_cand = (self.W + eta_w * delta_pc_w + sp_w * self.W0) / (_UNIT + sp_w)
        w_next = torch.where(col_any.unsqueeze(0), w_cand, self.W)
        w_next = torch.where(m_in.unsqueeze(0), w_next, _ZERO)

        shield_w = torch.clamp(_UNIT - k_curr, min=_ZERO).pow(cfg.p)
        w0_cand = self.W0 + cfg.beta * shield_w * (w_next - self.W0)
        w0_next = torch.where(col_any.unsqueeze(0), w0_cand, self.W0)
        w0_next = torch.where(m_in.unsqueeze(0), w0_next, _ZERO)

        if freeze_bias:
            b_next = torch.zeros(self._vocab_size, device=dev, dtype=dt, requires_grad=False)
            b0_next = torch.zeros(self._vocab_size, device=dev, dtype=dt, requires_grad=False)
        else:
            sp_b = cfg.eta_act * cfg.gamma * kb_curr
            b_next = (self.b + cfg.eta_act * delta_pc_b + sp_b * self.b0) / (_UNIT + sp_b)
            shield_b = torch.clamp(_UNIT - kb_curr, min=_ZERO).pow(cfg.p)
            b0_next = self.b0 + cfg.beta * shield_b * (b_next - self.b0)

        error_ema_next = (_UNIT - cfg.rho_e) * torch.clamp(self.error_ema, min=ERROR_EMA_MIN) + cfg.rho_e * float(e_norm_mean)
        g_err_scalar = math.exp(
            -float(output_error_ema) / (GAUSSIAN_VARIANCE_FACTOR * cfg.sigma_e * cfg.sigma_e)
        )

        u_next = self.U.clone()
        s_sel = torch.zeros_like(u_next)
        if n_col_in > 0:
            abs_h_mean = (torch.abs(h_fwd) * r_act_f).sum(dim=0) / col_counts
            u_col = (_UNIT - cfg.rho_u) * self.U[:, col_any] + cfg.rho_u * (
                torch.abs(w_next[:, col_any]) * abs_h_mean[col_any].unsqueeze(0)
            )
            u_next[:, col_any] = u_col
            u_max = u_col.max(dim=1).values
            denom = torch.clamp(u_max, min=cfg.u_scale) - cfg.u_floor + cfg.eps_z
            s_sel[:, col_any] = torch.clamp((u_col - cfg.u_floor) / denom.unsqueeze(-1), _ZERO, _UNIT)
        u_next = torch.where(m_in.unsqueeze(0), u_next, _ZERO)

        diff_w = w_next - w0_next
        denom_a = GAUSSIAN_VARIANCE_FACTOR * cfg.sigma_a * cfg.sigma_a
        g_align_w = torch.exp(-(diff_w * diff_w) / denom_a)
        k_cand = torch.clamp(
            k_curr + cfg.alpha_k * (_UNIT - k_curr) * g_err_scalar * g_align_w * s_sel,
            STIFFNESS_MIN,
            STIFFNESS_MAX,
        )
        k_next = torch.where(col_any.unsqueeze(0), k_cand, k_curr)
        k_next = torch.where(m_in.unsqueeze(0), k_next, _ZERO)

        if n_act_in > 0:
            top_m = max(1, (n_act_in + TOP_DECILE_DIVISOR - 1) // TOP_DECILE_DIVISOR)
            k_eff_next = torch.sort(k_next[:, m_in], dim=1).values[:, -top_m:].mean(dim=1)
        else:
            k_eff_next = torch.zeros(self._vocab_size, device=dev, dtype=dt, requires_grad=False)

        if freeze_bias:
            kb_next = torch.zeros(self._vocab_size, device=dev, dtype=dt, requires_grad=False)
        else:
            diff_b = b_next - b0_next
            g_align_b = torch.exp(-(diff_b * diff_b) / denom_a)
            kb_cand = kb_curr + cfg.alpha_b * (_UNIT - kb_curr) * g_err_scalar * g_align_b
            kb_next = torch.clamp(
                torch.maximum(kb_curr, torch.minimum(k_eff_next, kb_cand)),
                STIFFNESS_MIN,
                STIFFNESS_MAX,
            )

        for arr in (w_next, w0_next, k_next, u_next, b_next, b0_next, kb_next, error_ema_next):
            if not bool(torch.isfinite(arr).all().item()):
                raise FloatingPointError("Non-finite state in TorchSoftmaxVocabHead.update_local_batch().")

        self.W = w_next
        self.W0 = w0_next
        self.K = k_next
        self.U = u_next
        self.b = b_next
        self.b0 = b0_next
        self.kb = kb_next
        self.error_ema = error_ema_next

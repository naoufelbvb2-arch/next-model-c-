"""Level 5C TorchRealTextNetwork: Batched Zero-Autograd PyTorch Real-Text Spring-PC Engine (v5.3.2-locked).

Strictly isolated from Levels 1, 2, 4A, 4B, 5A, and 5B. Reuses `DormantPoolController`, `WakeEvent`,
and `CellState` read-only. Enforces:
  - Strict Zero-Autograd Contract (`requires_grad=False`, `@torch.no_grad()`, zero `nn.Parameter`/autograd).
  - Isolated per-network `torch.Generator` (never mutates global PyTorch RNG).
  - Unified `CPU` / `CUDA` execution in `float64` (golden parity) and `float32` (fast batched training).
  - Hybrid precision: `float64` lightweight lifecycle state (`Welford`, `output_error_ema`, `tau`, `error_ema`).
  - Vectorized per-sample backtracking `beta_pc` with dtype-adaptive energy tolerance.
  - Atomic cross-device `.npz` checkpointing (`allow_pickle=False`) with strict `SHA-256` projection verification.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .controller import DormantPoolController
from .deep_selective_config import RESIDUAL_CLIP_MARGIN
from .language_config import ONSET_TRACE_CLIP_MAX, ONSET_TRACE_CLIP_MIN
from .network_config import (
    BACKTRACK_HALVING_FACTOR,
    HALF_FACTOR,
    MIN_WELFORD_SAMPLES,
    WELFORD_SE_EPS,
)
from .network_types import WakeEvent
from .temporal_topk_config import PROTO_NORM_EPS, WARMUP_SIMILARITY_SCORE
from .torch_realtext_config import (
    ENERGY_TOL_FLOAT32_BASE,
    ENERGY_TOL_FLOAT64,
    TorchRealTextConfig,
)
from .torch_realtext_layer import (
    TorchSelectiveResidualLayer,
    TorchSoftmaxVocabHead,
    _tanh_exact_deriv,
)
from .torch_realtext_tokenizer import (
    ByteLevelTokenizer,
    FixedProjectionEncoder,
    TextTokenizer,
    TorchTokenEncoder,
    encoder_from_dict,
    tokenizer_from_dict,
)
from .types import CellState

TORCH_CHECKPOINT_SCHEMA_VERSION: str = "5.3.2-locked"
_STATE_DORMANT: int = 0
_STATE_MATURING: int = 1
_STATE_ACTIVE: int = 2
_INT_TO_CELL_STATE: dict[int, CellState] = {
    _STATE_DORMANT: CellState.DORMANT,
    _STATE_MATURING: CellState.MATURING,
    _STATE_ACTIVE: CellState.ACTIVE,
}
_PROB_LOG_FLOOR: float = 1e-300
_UNIT: float = 1.0
_ZERO: float = 0.0
_ZERO_BASELINE_E_NORM: float = 1.0


@dataclass(frozen=True)
class TorchStepDiagnostics:
    """Diagnostics returned by `TorchRealTextNetwork.step_batch()` / `step()`."""

    probs: torch.Tensor
    forward_e_norm: float
    per_sample_e_norm: torch.Tensor
    output_error_ema: float
    initial_energy: float
    final_energy: float
    per_sample_energy_trace: torch.Tensor
    inference_steps: int
    backtracks: int
    wake_event: WakeEvent | None
    active_count: int
    maturing_count: int
    dormant_count: int
    graduated_indices: tuple[int, ...]
    graduated_by_stiffness: tuple[int, ...]
    graduated_by_benefit: tuple[int, ...]
    recycled_indices: tuple[int, ...]


class TorchRealTextNetwork:
    """Batched Zero-Autograd PyTorch Deep Selective-Gate Residual Column Network (`v5.3.2-locked`)."""

    @torch.no_grad()
    def __init__(
        self,
        n_columns: int,
        init_active_columns: int,
        config: TorchRealTextConfig | None = None,
        tokenizer: TextTokenizer | None = None,
        encoder: TorchTokenEncoder | None = None,
        seed: int = 0,
    ) -> None:
        if isinstance(n_columns, bool) or not isinstance(n_columns, int) or n_columns < 1:
            raise ValueError(f"n_columns must be an int >= 1, got {n_columns!r}.")
        if isinstance(init_active_columns, bool) or not isinstance(init_active_columns, int):
            raise TypeError(
                f"init_active_columns must be an int, got {type(init_active_columns).__name__}."
            )
        if not (1 <= init_active_columns <= n_columns):
            raise ValueError(
                f"init_active_columns must be in [1, {n_columns}], got {init_active_columns}."
            )
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an int, got {type(seed).__name__}.")

        if config is None:
            config = TorchRealTextConfig()
        if not isinstance(config, TorchRealTextConfig):
            raise TypeError(f"config must be a TorchRealTextConfig, got {type(config).__name__}.")

        if tokenizer is None:
            tokenizer = ByteLevelTokenizer()
        if not isinstance(tokenizer, TextTokenizer):
            raise TypeError(f"tokenizer must be a TextTokenizer, got {type(tokenizer).__name__}.")

        device = config.torch_device
        dtype = config.torch_dtype

        if encoder is None:
            encoder = FixedProjectionEncoder(
                vocab_size=tokenizer.vocab_size,
                embed_dim=config.embed_dim,
                proj_seed=config.proj_seed,
                device=device,
                dtype=dtype,
            )
        else:
            if not isinstance(encoder, TorchTokenEncoder):
                raise TypeError(f"encoder must be a TorchTokenEncoder, got {type(encoder).__name__}.")
            if encoder.vocab_size != tokenizer.vocab_size:
                raise ValueError(
                    f"encoder.vocab_size ({encoder.vocab_size}) must match tokenizer.vocab_size ({tokenizer.vocab_size})."
                )
            if encoder.weight_matrix.device != device or encoder.weight_matrix.dtype != dtype:
                encoder = encoder.to(device=device, dtype=dtype)

        self._config: TorchRealTextConfig = config
        self._tokenizer: TextTokenizer = tokenizer
        self._encoder: TorchTokenEncoder = encoder
        self._device: torch.device = device
        self._dtype: torch.dtype = dtype
        self._n_columns: int = n_columns
        self._depth: int = config.depth
        self._seed: int = seed

        # Strictly isolated generator (never mutates global PyTorch RNG).
        self._gen: torch.Generator = torch.Generator(device=device)
        self._gen.manual_seed(seed)

        embed_dim = encoder.embed_dim

        # Shared vertical column lifecycle, prototypes, and float64 Dual Welford stats.
        self.states: torch.Tensor = torch.full(
            (n_columns,), _STATE_DORMANT, dtype=torch.int8, device=device, requires_grad=False
        )
        self.states[:init_active_columns] = _STATE_ACTIVE
        self.tau: torch.Tensor = torch.zeros(n_columns, dtype=torch.int64, device=device, requires_grad=False)
        self.prototypes: torch.Tensor = torch.zeros(
            (n_columns, embed_dim), dtype=dtype, device=device, requires_grad=False
        )
        self.proto_steps: torch.Tensor = torch.zeros(
            n_columns, dtype=torch.int64, device=device, requires_grad=False
        )

        # Lightweight lifecycle Welford accumulators strictly in float64 (Section 3.4).
        self.benefit_count: torch.Tensor = torch.zeros(n_columns, dtype=torch.int64, device=device, requires_grad=False)
        self.benefit_mean: torch.Tensor = torch.zeros(n_columns, dtype=torch.float64, device=device, requires_grad=False)
        self.benefit_m2: torch.Tensor = torch.zeros(n_columns, dtype=torch.float64, device=device, requires_grad=False)
        self.skill_count: torch.Tensor = torch.zeros(n_columns, dtype=torch.int64, device=device, requires_grad=False)
        self.skill_mean: torch.Tensor = torch.zeros(n_columns, dtype=torch.float64, device=device, requires_grad=False)
        self.skill_m2: torch.Tensor = torch.zeros(n_columns, dtype=torch.float64, device=device, requires_grad=False)

        # Batched onset-weighted cumulative context trace (working memory; cleared on reset_state).
        self._batch_size: int = 1
        self.ctx_trace: torch.Tensor = torch.zeros((1, embed_dim), dtype=dtype, device=device, requires_grad=False)
        self.ctx_step: torch.Tensor = torch.zeros((1,), dtype=torch.int64, device=device, requires_grad=False)

        # Build D aligned residual layers.
        col_active_mask = self.non_dormant_mask().clone()
        self.layers: list[TorchSelectiveResidualLayer] = []
        for l_idx in range(self._depth):
            is_first = l_idx == 0
            in_dim = embed_dim if is_first else n_columns
            in_mask = (
                torch.ones(embed_dim, dtype=torch.bool, device=device, requires_grad=False)
                if is_first
                else col_active_mask
            )
            layer = TorchSelectiveResidualLayer(
                n_inputs=in_dim,
                n_columns=n_columns,
                config=config,
                init_active=init_active_columns,
                generator=self._gen,
                is_first_layer=is_first,
                device=device,
                dtype=dtype,
                active_input_mask=in_mask,
            )
            self.layers.append(layer)

        self.output_head: TorchSoftmaxVocabHead = TorchSoftmaxVocabHead(
            n_inputs=n_columns,
            vocab_size=tokenizer.vocab_size,
            config=config,
            generator=self._gen,
            device=device,
            dtype=dtype,
            active_input_mask=col_active_mask,
        )

        self.controller: DormantPoolController = DormantPoolController(config)
        self._output_error_ema: float = float(config.error_ema_init)
        self._last_route_mask: torch.Tensor = col_active_mask.unsqueeze(0).clone()
        self._last_layer_outputs: list[torch.Tensor] = [
            torch.zeros((1, n_columns), dtype=dtype, device=device, requires_grad=False)
            for _ in range(self._depth)
        ]

        # Throughput counters (reset on load).
        self._tokens_processed: int = 0
        self._elapsed_seconds: float = 0.0

    # -- Metadata, Masks, Stiffness, & Capacity Report -----------------------

    @property
    def tokenizer(self) -> TextTokenizer:
        return self._tokenizer

    @property
    def encoder(self) -> TorchTokenEncoder:
        return self._encoder

    @property
    def config(self) -> TorchRealTextConfig:
        return self._config

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def depth(self) -> int:
        return self._depth

    @property
    def n_columns(self) -> int:
        return self._n_columns

    @property
    def output_error_ema(self) -> float:
        return self._output_error_ema

    @output_error_ema.setter
    def output_error_ema(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("output_error_ema must be a real number.")
        scalar = float(value)
        if not math.isfinite(scalar) or scalar < _ZERO:
            raise ValueError(f"output_error_ema must be finite and >= 0.0, got {scalar}.")
        self._output_error_ema = scalar

    @property
    def last_route_mask(self) -> torch.Tensor:
        return self._last_route_mask.clone()

    @property
    def last_layer_alphas(self) -> tuple[torch.Tensor, ...]:
        return tuple(layer.last_alpha.clone() for layer in self.layers)

    @property
    def last_layer_outputs(self) -> tuple[torch.Tensor, ...]:
        return tuple(out.clone() for out in self._last_layer_outputs)

    def column_states(self) -> tuple[CellState, ...]:
        return tuple(_INT_TO_CELL_STATE[int(s)] for s in self.states.detach().cpu().tolist())

    def active_mask(self) -> torch.Tensor:
        return self.states == _STATE_ACTIVE

    def maturing_mask(self) -> torch.Tensor:
        return self.states == _STATE_MATURING

    def dormant_mask(self) -> torch.Tensor:
        return self.states == _STATE_DORMANT

    def non_dormant_mask(self) -> torch.Tensor:
        return self.states != _STATE_DORMANT

    def active_count(self) -> int:
        return int(self.active_mask().sum().item())

    def maturing_count(self) -> int:
        return int(self.maturing_mask().sum().item())

    def dormant_count(self) -> int:
        return int(self.dormant_mask().sum().item())

    @torch.no_grad()
    def column_gates(self) -> torch.Tensor:
        gates = torch.zeros(self._n_columns, device=self._device, dtype=self._dtype, requires_grad=False)
        gates[self.states == _STATE_ACTIVE] = _UNIT
        mat = self.states == _STATE_MATURING
        if bool(mat.any().item()):
            if self._encoder.is_one_hot:
                ramps = torch.clamp(
                    (self.tau[mat].to(self._dtype) + _UNIT) / float(self._config.t_ramp), max=_UNIT
                )
            else:
                # Zero-Gate Silent Wake (v5.3.1-locked): a_j(0) = 0.0 -> bitwise 0.0 perturbation at wake.
                ramps = torch.clamp(
                    self.tau[mat].to(self._dtype) / float(self._config.t_ramp), max=_UNIT
                )
            gates[mat] = ramps
        return gates

    @torch.no_grad()
    def column_effective_stiffness(self) -> torch.Tensor:
        """Mean across all D layers of each column's effective stiffness (`float64`)."""
        nd = self.non_dormant_mask()
        if not bool(nd.any().item()):
            return torch.zeros(self._n_columns, device=self._device, dtype=torch.float64, requires_grad=False)
        in_mask_0 = torch.ones(self._encoder.embed_dim, dtype=torch.bool, device=self._device, requires_grad=False)
        total_k = torch.zeros(self._n_columns, device=self._device, dtype=torch.float64, requires_grad=False)
        for l_idx, layer in enumerate(self.layers):
            in_m = in_mask_0 if l_idx == 0 else nd
            k_l, _, _ = layer.effective_stiffness_parts(nd, active_input_mask=in_m)
            total_k = total_k + k_l
        return total_k / float(self._depth)

    @torch.no_grad()
    def saturation_fraction(self) -> float:
        act = self.active_mask()
        if not bool(act.any().item()):
            return _ZERO
        k_col = self.column_effective_stiffness()
        return float((k_col[act] >= self._config.k_sat_cell).to(torch.float64).mean().item())

    @torch.no_grad()
    def memory_mb(self) -> float:
        total = self._encoder.weight_matrix.nelement() * self._encoder.weight_matrix.element_size()
        total += self.output_head.memory_bytes()
        for layer in self.layers:
            total += layer.memory_bytes()
        for t in (
            self.states, self.tau, self.prototypes, self.proto_steps,
            self.benefit_count, self.benefit_mean, self.benefit_m2,
            self.skill_count, self.skill_mean, self.skill_m2,
            self.ctx_trace, self.ctx_step, self._last_route_mask,
            *self._last_layer_outputs,
        ):
            total += int(t.nelement() * t.element_size())
        return float(total) / (1024.0 * 1024.0)

    @property
    def tokens_per_sec(self) -> float:
        if self._elapsed_seconds <= 0.0:
            return 0.0
        return float(self._tokens_processed) / float(self._elapsed_seconds)

    def reset_throughput_stats(self) -> None:
        self._tokens_processed = 0
        self._elapsed_seconds = 0.0

    @torch.no_grad()
    def capacity_report(self) -> dict[str, object]:
        """Column lifecycle counts, per-layer stiffness/activity, throughput (`tokens_per_sec`), and `memory_mb`."""
        thr = self._config.k_locked_threshold
        act = self.active_mask()
        mat = self.maturing_mask()
        dorm = self.dormant_mask()
        nd = self.non_dormant_mask()
        k_col = self.column_effective_stiffness()

        in_mask_0 = torch.ones(self._encoder.embed_dim, dtype=torch.bool, device=self._device, requires_grad=False)
        per_layer: list[dict[str, float]] = []
        any_act = bool(act.any().item())
        any_nd = bool(nd.any().item())

        for l_idx, layer in enumerate(self.layers):
            in_m = in_mask_0 if l_idx == 0 else nd
            k_l, k_w, k_g = layer.effective_stiffness_parts(nd, active_input_mask=in_m)
            any_in = bool(in_m.any().item())
            w_frob = float(torch.linalg.norm(layer.W[nd][:, in_m]).item()) if (any_nd and any_in) else _ZERO
            g_frob = float(torch.linalg.norm(layer.G[nd][:, in_m]).item()) if (any_nd and any_in) else _ZERO
            delta_nl = float(torch.abs(torch.tanh(layer.v[:, nd])).mean().item()) if any_nd else _ZERO
            per_layer.append(
                {
                    "layer_idx": float(l_idx + 1),
                    "mean_k_eff_active": float(k_l[act].mean().item()) if any_act else _ZERO,
                    "mean_k_w_active": float(k_w[act].mean().item()) if any_act else _ZERO,
                    "mean_k_g_active": float(k_g[act].mean().item()) if any_act else _ZERO,
                    "w_frobenius": w_frob,
                    "g_frobenius": g_frob,
                    "mean_abs_tanh_v": delta_nl,
                }
            )

        return {
            "total": int(self._n_columns),
            "active_locked": int((act & (k_col >= thr)).sum().item()),
            "active_plastic": int((act & (k_col < thr)).sum().item()),
            "maturing": int(mat.sum().item()),
            "dormant": int(dorm.sum().item()),
            "layers": per_layer,
            "tokens_per_sec": float(self.tokens_per_sec),
            "memory_mb": float(self.memory_mb()),
            "device": str(self._device),
            "dtype": self._config.dtype,
        }

    # -- Batched Onset-Weighted Context Trace & Vertical Top-K Routing -------

    @torch.no_grad()
    def compute_column_routing_batch(
        self,
        x_batch: torch.Tensor,
        is_pad: torch.Tensor,
        ctx_prev: torch.Tensor | None = None,
        ctx_step: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(ctx_next, step_next, s_hat, sims, route_mask)` read-only with `<PAD>` freeze."""
        cfg = self._config
        b_size = int(x_batch.shape[0])
        c_prev = self.ctx_trace if ctx_prev is None else ctx_prev
        s_prev = self.ctx_step if ctx_step is None else ctx_step

        onset_weight = (cfg.gamma_onset ** s_prev.to(self._dtype)).unsqueeze(-1)  # (B, 1)
        ctx_cand = c_prev + onset_weight * x_batch
        if self._encoder.is_one_hot:
            ctx_cand = torch.clamp(ctx_cand, ONSET_TRACE_CLIP_MIN, ONSET_TRACE_CLIP_MAX)

        ctx_next = torch.where(is_pad.unsqueeze(-1), c_prev, ctx_cand)
        step_next = torch.where(is_pad, s_prev, s_prev + 1)

        ctx_norm = torch.linalg.vector_norm(ctx_next, dim=-1, keepdim=True)
        s_hat = ctx_next / (ctx_norm + PROTO_NORM_EPS)

        sims = torch.zeros((b_size, self._n_columns), device=self._device, dtype=self._dtype, requires_grad=False)
        route_mask = torch.zeros((b_size, self._n_columns), device=self._device, dtype=torch.bool, requires_grad=False)

        mat_mask = self.maturing_mask()
        act_mask = self.active_mask()
        non_dorm = act_mask | mat_mask

        if cfg.top_k is None:
            route_mask = non_dorm.unsqueeze(0).expand(b_size, self._n_columns).clone()
            sims = torch.where(route_mask, torch.tensor(WARMUP_SIMILARITY_SCORE, device=self._device, dtype=self._dtype), _ZERO)
            return ctx_next, step_next, s_hat, sims, route_mask

        if bool(non_dorm.any().item()):
            p_norms = torch.linalg.vector_norm(self.prototypes, dim=-1, keepdim=True)
            p_hat = self.prototypes / (p_norms + PROTO_NORM_EPS)
            raw_sims = torch.matmul(s_hat, p_hat.T)
            sims = torch.where(non_dorm.unsqueeze(0), raw_sims, _ZERO)

        # MATURING columns stay outside ACTIVE Top-K competition; post-warmup gated by sim >= theta_sim.
        if bool(mat_mask.any().item()):
            warmup_mat = mat_mask & (self.proto_steps < cfg.proto_warmup_steps)
            post_mat = mat_mask & (~warmup_mat)
            if bool(warmup_mat.any().item()):
                sims[:, warmup_mat] = WARMUP_SIMILARITY_SCORE
                route_mask[:, warmup_mat] = True
            if bool(post_mat.any().item()):
                route_mask[:, post_mat] = sims[:, post_mat] >= cfg.sim_threshold

        # ACTIVE columns: warmup override sim=1.0; select up to top_k with sim >= theta_sim (stable tie-break).
        if bool(act_mask.any().item()):
            warmup_act = act_mask & (self.proto_steps < cfg.proto_warmup_steps)
            if bool(warmup_act.any().item()):
                sims[:, warmup_act] = WARMUP_SIMILARITY_SCORE

            elig = act_mask.unsqueeze(0) & (sims >= cfg.sim_threshold)
            if bool(elig.any().item()):
                neg_inf = torch.tensor(float("-inf"), device=self._device, dtype=self._dtype)
                scores = torch.where(elig, sims, neg_inf)
                k_sel = min(cfg.top_k, self._n_columns)
                order = torch.argsort(-scores, dim=-1, stable=True)[:, :k_sel]
                valid_top = elig.gather(1, order)
                route_mask.scatter_(1, order, route_mask.gather(1, order) | valid_top)

        return ctx_next, step_next, s_hat, sims, route_mask

    # -- Working Memory, Observation, Read-Only Prediction, Relaxation -------

    @torch.no_grad()
    def reset_state(self, batch_size: int = 1) -> None:
        """Clear all temporary working memory across all D layers and shared context trace."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}.")
        self._batch_size = batch_size
        for layer in self.layers:
            layer.reset_state(batch_size=batch_size)
        self.ctx_trace = torch.zeros(
            (batch_size, self._encoder.embed_dim), device=self._device, dtype=self._dtype, requires_grad=False
        )
        self.ctx_step = torch.zeros((batch_size,), device=self._device, dtype=torch.int64, requires_grad=False)
        self._last_route_mask = self.non_dormant_mask().unsqueeze(0).expand(batch_size, self._n_columns).clone()
        self._last_layer_outputs = [
            torch.zeros((batch_size, self._n_columns), device=self._device, dtype=self._dtype, requires_grad=False)
            for _ in range(self._depth)
        ]

    def _pad_mask_from_ids(self, token_ids_1d: torch.Tensor) -> torch.Tensor:
        pad_id = self._tokenizer.pad_id
        if pad_id is None:
            return torch.zeros(token_ids_1d.shape, dtype=torch.bool, device=self._device, requires_grad=False)
        return token_ids_1d == int(pad_id)

    def _ensure_batch_size(self, b_size: int) -> None:
        if self._batch_size != b_size or self.ctx_trace.shape[0] != b_size:
            self.reset_state(batch_size=b_size)

    @torch.no_grad()
    def observe_batch(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Advance batched working memory with zero parameter mutation; returns `(B, V)` probabilities."""
        t0 = time.perf_counter()
        ids = token_ids.to(device=self._device, dtype=torch.long)
        if ids.ndim != 1:
            raise ValueError(f"token_ids must be 1D of shape (B,), got {tuple(ids.shape)}.")
        b_size = int(ids.shape[0])
        self._ensure_batch_size(b_size)

        is_pad = self._pad_mask_from_ids(ids)
        x_batch = self._encoder.encode_ids(ids)
        nd = self.non_dormant_mask()

        ctx_next, step_next, _, _, route_mask = self.compute_column_routing_batch(x_batch, is_pad)
        self.ctx_trace = ctx_next
        self.ctx_step = step_next

        g_eff = torch.where(route_mask, self.column_gates().unsqueeze(0), _ZERO)
        h = x_batch
        in_mask_0 = torch.ones(self._encoder.embed_dim, dtype=torch.bool, device=self._device, requires_grad=False)
        outputs: list[torch.Tensor] = []
        for l_idx, layer in enumerate(self.layers):
            res_in = None if l_idx == 0 else h
            in_m = in_mask_0 if l_idx == 0 else nd
            h, _, _, _ = layer.forward_temporal(
                h,
                non_dormant_mask=nd,
                g_eff=g_eff,
                active_input_mask=in_m,
                is_pad=is_pad,
                prev_mu_out=self._last_layer_outputs[l_idx],
                residual_in=res_in,
            )
            outputs.append(h.clone())

        self._last_route_mask = torch.where(is_pad.unsqueeze(-1), self._last_route_mask, route_mask)
        self._last_layer_outputs = outputs
        _, _, probs = self.output_head.forward_logits_logprobs_probs(h)

        self._tokens_processed += int((~is_pad).sum().item())
        self._elapsed_seconds += max(0.0, time.perf_counter() - t0)
        return probs.clone()

    @torch.no_grad()
    def observe(self, token_id: int) -> torch.Tensor:
        """Single-sample convenience wrapper around `observe_batch`, returning 1D `(V,)` probs."""
        t = torch.tensor([int(token_id)], device=self._device, dtype=torch.long)
        return self.observe_batch(t)[0]

    @torch.no_grad()
    def predict_probs_batch(self, token_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Read-only next-token probabilities of shape `(B, V)` (zero state or parameter mutation)."""
        if token_ids is None:
            _, _, probs = self.output_head.forward_logits_logprobs_probs(self._last_layer_outputs[-1])
            return probs.clone()

        ids = token_ids.to(device=self._device, dtype=torch.long)
        if ids.ndim != 1:
            raise ValueError(f"token_ids must be 1D of shape (B,), got {tuple(ids.shape)}.")
        b_size = int(ids.shape[0])
        self._ensure_batch_size(b_size)

        is_pad = self._pad_mask_from_ids(ids)
        x_batch = self._encoder.encode_ids(ids)
        nd = self.non_dormant_mask()
        _, _, _, _, route_mask = self.compute_column_routing_batch(x_batch, is_pad)
        g_eff = torch.where(route_mask, self.column_gates().unsqueeze(0), _ZERO)

        h = x_batch
        for l_idx, layer in enumerate(self.layers):
            res_in = None if l_idx == 0 else h
            h_cand, _, _, _, _ = layer.peek_step(
                h,
                non_dormant_mask=nd,
                g_eff=g_eff,
                v_prev=layer.v,
                residual_in=res_in,
            )
            h = torch.where(is_pad.unsqueeze(-1), self._last_layer_outputs[l_idx], h_cand)
        _, _, probs = self.output_head.forward_logits_logprobs_probs(h)
        return probs.clone()

    @torch.no_grad()
    def predict_probs(self, token_id: int | None = None) -> torch.Tensor:
        """Single-sample read-only next-token probabilities of shape `(V,)`."""
        if token_id is None:
            return self.predict_probs_batch(None)[0]
        t = torch.tensor([int(token_id)], device=self._device, dtype=torch.long)
        return self.predict_probs_batch(t)[0]

    @torch.no_grad()
    def relax(self, steps: int = 1) -> None:
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be an int >= 0, got {steps!r}.")
        if steps == 0:
            return
        nd = self.non_dormant_mask()
        for layer in self.layers:
            layer.relax(nd, steps=steps)
        self.output_head.relax(steps=steps)

    # -- Block-Partitioned Deep Silent Wake, Sleep, & In-Device Hot-Plug -----

    @torch.no_grad()
    def wake_columns(self, count: int) -> list[int]:
        """Block-Partitioned Deep Silent Wake: bitwise `0.0` perturbation across all D layers."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"count must be an int >= 1, got {count!r}.")

        dormant_indices = torch.nonzero(self.dormant_mask(), as_tuple=False).squeeze(-1).detach().cpu().tolist()
        if not dormant_indices:
            return []

        existing_nd = torch.nonzero(self.non_dormant_mask(), as_tuple=False).squeeze(-1)
        batch_size = min(count, len(dormant_indices))

        if self._config.top_k is None:
            chosen_list = [int(i) for i in dormant_indices[:batch_size]]
        else:
            bank_len = len(self._config.alpha_init_bank)
            buckets: list[list[int]] = [[] for _ in range(bank_len)]
            for idx in dormant_indices:
                buckets[int(idx) % bank_len].append(int(idx))
            chosen_list = []
            while len(chosen_list) < batch_size and any(buckets):
                for s in range(bank_len):
                    if buckets[s] and len(chosen_list) < batch_size:
                        chosen_list.append(buckets[s].pop(0))
            chosen_list.sort()

        chosen = torch.tensor(chosen_list, device=self._device, dtype=torch.long)
        self.states[chosen] = _STATE_MATURING
        self.tau[chosen] = 0
        self.prototypes[chosen, :] = _ZERO
        self.proto_steps[chosen] = 0
        self._reset_benefit_stats(chosen)

        non_dorm_after = self.non_dormant_mask()
        in_mask_0 = torch.ones(self._encoder.embed_dim, dtype=torch.bool, device=self._device, requires_grad=False)

        for l_idx, layer in enumerate(self.layers):
            in_m = in_mask_0 if l_idx == 0 else non_dorm_after
            layer.wake_rows(chosen, active_input_mask=in_m, generator=self._gen)
            if l_idx >= 1:
                layer.zero_block_outgoing(existing_rows=existing_nd, woken_cols=chosen)
                layer.set_active_input_mask(non_dorm_after)

        self.output_head.zero_incoming_columns(chosen)
        if not self._encoder.is_one_hot:
            # Zero-Gate Full-Rank Silent Wake: full-rank W_out[:, woken] ~ N(0, 1 / N_eff) while a_j(0) == 0.0.
            n_act_after = int(non_dorm_after.sum().item())
            n_eff = (
                max(1, min(n_act_after, self._config.top_k))
                if self._config.top_k is not None
                else max(1, n_act_after)
            )
            scale_out = _UNIT / math.sqrt(float(n_eff))
            self.output_head.W[:, chosen] = (
                torch.randn(
                    (self.output_head.vocab_size, len(chosen_list)),
                    generator=self._gen,
                    device=self._device,
                    dtype=self._dtype,
                )
                * scale_out
            )
        self.output_head.set_active_input_mask(non_dorm_after)
        self.controller.on_wake()
        return chosen_list

    @torch.no_grad()
    def sleep_columns(self, indices: Sequence[int] | torch.Tensor) -> None:
        """Atomically recycle specified columns to DORMANT across all D layers, output head, and prototypes."""
        idx_t = (
            indices.to(device=self._device, dtype=torch.long)
            if isinstance(indices, torch.Tensor)
            else torch.tensor([int(i) for i in indices], device=self._device, dtype=torch.long)
        )
        if idx_t.numel() == 0:
            return
        if idx_t.ndim != 1 or bool((idx_t < 0).any().item()) or bool((idx_t >= self._n_columns).any().item()):
            raise ValueError(f"column indices out of bounds for n_columns={self._n_columns}.")

        self.states[idx_t] = _STATE_DORMANT
        self.tau[idx_t] = 0
        self.prototypes[idx_t, :] = _ZERO
        self.proto_steps[idx_t] = 0
        self._reset_benefit_stats(idx_t)

        non_dorm_after = self.non_dormant_mask()
        for l_idx, layer in enumerate(self.layers):
            layer.sleep_rows(idx_t)
            if l_idx >= 1:
                layer.zero_incoming_columns(idx_t)
                layer.set_active_input_mask(non_dorm_after)

        self.output_head.zero_incoming_columns(idx_t)
        self.output_head.set_active_input_mask(non_dorm_after)

    @torch.no_grad()
    def expand_dormant_columns(self, num_new_columns: int) -> None:
        """In-device Hot-Plug expand all D layers + SoftmaxVocabHead by `num_new_columns` DORMANT columns (0.0 diff)."""
        if isinstance(num_new_columns, bool) or not isinstance(num_new_columns, int) or num_new_columns <= 0:
            raise ValueError(f"num_new_columns must be an int >= 1, got {num_new_columns!r}.")

        dev, dt = self._device, self._dtype
        embed_dim = self._encoder.embed_dim
        b_sz = int(self.ctx_trace.shape[0])

        self.states = torch.cat(
            [self.states, torch.full((num_new_columns,), _STATE_DORMANT, dtype=torch.int8, device=dev, requires_grad=False)],
            dim=0,
        )
        self.tau = torch.cat(
            [self.tau, torch.zeros(num_new_columns, dtype=torch.int64, device=dev, requires_grad=False)], dim=0
        )
        self.prototypes = torch.cat(
            [self.prototypes, torch.zeros((num_new_columns, embed_dim), dtype=dt, device=dev, requires_grad=False)],
            dim=0,
        )
        self.proto_steps = torch.cat(
            [self.proto_steps, torch.zeros(num_new_columns, dtype=torch.int64, device=dev, requires_grad=False)],
            dim=0,
        )
        z_i64 = torch.zeros(num_new_columns, dtype=torch.int64, device=dev, requires_grad=False)
        z_f64 = torch.zeros(num_new_columns, dtype=torch.float64, device=dev, requires_grad=False)
        self.benefit_count = torch.cat([self.benefit_count, z_i64], dim=0)
        self.benefit_mean = torch.cat([self.benefit_mean, z_f64], dim=0)
        self.benefit_m2 = torch.cat([self.benefit_m2, z_f64.clone()], dim=0)
        self.skill_count = torch.cat([self.skill_count, z_i64.clone()], dim=0)
        self.skill_mean = torch.cat([self.skill_mean, z_f64.clone()], dim=0)
        self.skill_m2 = torch.cat([self.skill_m2, z_f64.clone()], dim=0)

        non_dorm_after = self.non_dormant_mask()
        for l_idx, layer in enumerate(self.layers):
            layer.expand_dormant(num_new_columns)
            if l_idx >= 1:
                layer.expand_inputs(num_new_columns)
                layer.set_active_input_mask(non_dorm_after)

        self.output_head.expand_inputs(num_new_columns)
        self.output_head.set_active_input_mask(non_dorm_after)

        self._n_columns += num_new_columns
        self._last_route_mask = torch.cat(
            [self._last_route_mask, torch.zeros((b_sz, num_new_columns), dtype=torch.bool, device=dev, requires_grad=False)],
            dim=1,
        )
        self._last_layer_outputs = [
            torch.cat(
                [out, torch.zeros((b_sz, num_new_columns), dtype=dt, device=dev, requires_grad=False)], dim=1
            )
            for out in self._last_layer_outputs
        ]

    # -- Float64 Dual Welford Statistics -------------------------------------

    @torch.no_grad()
    def _reset_benefit_stats(self, indices: torch.Tensor) -> None:
        if indices.numel() == 0:
            return
        self.benefit_count[indices] = 0
        self.benefit_mean[indices] = _ZERO
        self.benefit_m2[indices] = _ZERO
        self.skill_count[indices] = 0
        self.skill_mean[indices] = _ZERO
        self.skill_m2[indices] = _ZERO

    @torch.no_grad()
    def _welford_push(
        self,
        counts: torch.Tensor,
        means: torch.Tensor,
        m2s: torch.Tensor,
        idx: int,
        value: float,
    ) -> None:
        n = int(counts[idx].item()) + 1
        prev_mean = float(means[idx].item())
        delta = value - prev_mean
        new_mean = prev_mean + delta / float(n)
        delta2 = value - new_mean
        counts[idx] = n
        means[idx] = new_mean
        m2s[idx] = max(_ZERO, float(m2s[idx].item()) + delta * delta2)

    @torch.no_grad()
    def _welford_t_stat(
        self,
        counts: torch.Tensor,
        means: torch.Tensor,
        m2s: torch.Tensor,
        idx: int,
    ) -> tuple[int, float, float, float]:
        n = int(counts[idx].item())
        mean = float(means[idx].item())
        if n < MIN_WELFORD_SAMPLES:
            return n, mean, _ZERO, _ZERO
        m2 = max(_ZERO, float(m2s[idx].item()))
        se = math.sqrt(m2 / float(n * (n - 1)))
        t_stat = mean / (se + WELFORD_SE_EPS)
        return n, mean, se, t_stat

    # -- Batched Training Step, Sequence Training, & Autoregressive Generation --

    @torch.no_grad()
    def step_batch(
        self,
        token_ids: torch.Tensor,
        target_ids: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
    ) -> TorchStepDiagnostics | torch.Tensor:
        """Execute one batched step: observe-only if `target_ids is None` or no active targets, else Batched 3-Path PC."""
        if target_ids is None:
            return self.observe_batch(token_ids)

        t0 = time.perf_counter()
        ids = token_ids.to(device=self._device, dtype=torch.long)
        tgts = target_ids.to(device=self._device, dtype=torch.long)
        if ids.ndim != 1 or tgts.shape != ids.shape:
            raise ValueError(
                f"token_ids and target_ids must be 1D with matching shape (B,), got {tuple(ids.shape)} and {tuple(tgts.shape)}."
            )
        b_size = int(ids.shape[0])
        self._ensure_batch_size(b_size)

        is_pad = self._pad_mask_from_ids(ids)
        if loss_mask is None:
            act_sample = ~is_pad
        else:
            lm = loss_mask.to(device=self._device, dtype=torch.bool)
            if lm.shape != ids.shape:
                raise ValueError(f"loss_mask shape {tuple(lm.shape)} must match token_ids {tuple(ids.shape)}.")
            act_sample = lm & (~is_pad)

        pad_id = self._tokenizer.pad_id
        if pad_id is not None:
            act_sample = act_sample & (tgts != int(pad_id))

        # If every sample in the batch is masked/padded at this step, observe-only!
        if not bool(act_sample.any().item()):
            probs_obs = self.observe_batch(ids)
            return TorchStepDiagnostics(
                probs=probs_obs,
                forward_e_norm=0.0,
                per_sample_e_norm=torch.zeros(b_size, device=self._device, dtype=self._dtype),
                output_error_ema=self._output_error_ema,
                initial_energy=0.0,
                final_energy=0.0,
                per_sample_energy_trace=torch.zeros((1, b_size), device=self._device, dtype=torch.float64),
                inference_steps=0,
                backtracks=0,
                wake_event=None,
                active_count=self.active_count(),
                maturing_count=self.maturing_count(),
                dormant_count=self.dormant_count(),
                graduated_indices=(),
                graduated_by_stiffness=(),
                graduated_by_benefit=(),
                recycled_indices=(),
            )

        cfg = self._config
        dev, dt = self._device, self._dtype
        x_batch = self._encoder.encode_ids(ids)
        nd = self.non_dormant_mask().clone()
        mat_mask = self.maturing_mask().clone()
        in_mask_0 = torch.ones(self._encoder.embed_dim, dtype=torch.bool, device=dev, requires_grad=False)

        # Snapshot pre-step working memory across all D layers.
        v_prev_list = [layer.v.clone() for layer in self.layers]
        psi_W_prev = [layer.psi_W.clone() for layer in self.layers]
        psi_b_prev = [layer.psi_b.clone() for layer in self.layers]
        psi_G_prev = [layer.psi_G.clone() for layer in self.layers]
        psi_c_prev = [layer.psi_c.clone() for layer in self.layers]
        x_bar_prev = [layer.x_bar.clone() for layer in self.layers]

        # Phase 1: Clean Forward Residual Pass with Shared Column Routing (Zero Target Leakage).
        ctx_next, step_next, s_hat, _, route_mask = self.compute_column_routing_batch(x_batch, is_pad)
        self.ctx_trace = ctx_next
        self.ctx_step = step_next

        a_gates = self.column_gates()
        g_eff = torch.where(route_mask, a_gates.unsqueeze(0), _ZERO)

        mus_fwd: list[torch.Tensor] = [x_batch]
        h_curr = x_batch
        for l_idx, layer in enumerate(self.layers):
            res_in = None if l_idx == 0 else h_curr
            in_m = in_mask_0 if l_idx == 0 else nd
            h_curr, _, _, _ = layer.forward_temporal(
                h_curr,
                non_dormant_mask=nd,
                g_eff=g_eff,
                active_input_mask=in_m,
                is_pad=is_pad,
                prev_mu_out=self._last_layer_outputs[l_idx],
                residual_in=res_in,
            )
            mus_fwd.append(h_curr.clone())

        self._last_route_mask = torch.where(is_pad.unsqueeze(-1), self._last_route_mask, route_mask)
        self._last_layer_outputs = [m.clone() for m in mus_fwd[1:]]

        _, log_probs_fwd, probs_fwd = self.output_head.forward_logits_logprobs_probs(mus_fwd[-1])
        _, e_norm_per_sample = self.output_head.cross_entropy_and_norm(log_probs_fwd, tgts, act_sample)
        act_f64 = act_sample.to(torch.float64)
        act_cnt_f64 = float(act_f64.sum().clamp(min=_UNIT).item())
        e_norm_mean = float((e_norm_per_sample.to(torch.float64) * act_f64).sum().item()) / act_cnt_f64

        safe_tgt = torch.where(act_sample, tgts, torch.zeros_like(tgts))
        y_onehot = torch.zeros_like(probs_fwd)
        y_onehot.scatter_(1, safe_tgt.unsqueeze(1), _UNIT)
        e_fwd = (y_onehot - probs_fwd) * act_sample.to(dt).unsqueeze(-1)

        # Phase 1b: Vectorized Float64 Column-Level Dual Welford Causal Ablation on active routed MATURING columns.
        min_causal_tau = cfg.t_grace // 2
        eligible_mat_t = torch.nonzero(
            (self.states == _STATE_MATURING) & (self.tau >= min_causal_tau), as_tuple=False
        ).squeeze(-1)
        if eligible_mat_t.numel() > 0:
            active_cols, deltas_f64, skills_f64 = self._compute_vectorized_ablation_stats(
                eligible_cols=eligible_mat_t.detach().cpu().tolist(),
                x_batch=x_batch,
                v_prev_list=v_prev_list,
                nd=nd,
                route_mask=route_mask,
                g_eff=g_eff,
                tgts=tgts,
                act_sample=act_sample,
                e_norm_per_sample=e_norm_per_sample,
            )
            for idx_m, col_j in enumerate(active_cols):
                self._welford_push(
                    self.benefit_count, self.benefit_mean, self.benefit_m2, col_j, float(deltas_f64[idx_m].item())
                )
                self._welford_push(
                    self.skill_count, self.skill_mean, self.skill_m2, col_j, float(skills_f64[idx_m].item())
                )

        # Phase 2: Exact 3-Path Deep PC Inference with Vectorized Per-Sample Backtracking (Section 3.4).
        k_col_pre_f64 = self.column_effective_stiffness()
        k_col_pre = k_col_pre_f64.to(dt)
        mobility = g_eff * torch.clamp(_UNIT - k_col_pre.unsqueeze(0), _ZERO, _UNIT)
        mobility = torch.where(act_sample.unsqueeze(-1), mobility, _ZERO)

        clip_limits = [
            _UNIT + float(l_idx) * cfg.alpha_res + RESIDUAL_CLIP_MARGIN
            for l_idx in range(self._depth)
        ]

        mus = [m.clone() for m in mus_fwd]
        hid_errs, v_list, alphas_list, dgate_list, out_err, energy = (
            self._evaluate_deep_errors_and_energy_batch(
                mus, v_prev_list, nd, route_mask, g_eff, y_onehot, tgts, act_sample
            )
        )
        initial_energy_mean = float((energy.to(torch.float64) * act_f64).sum().item()) / act_cnt_f64
        energy_traces: list[torch.Tensor] = [energy.to(torch.float64).clone()]

        sample_active = act_sample.clone()
        inference_steps = 0
        backtracks = 0

        for _ in range(cfg.t_infer):
            if not bool(sample_active.any().item()):
                break

            deltas = self._compute_three_path_deltas_batch(
                hid_errs, v_list, alphas_list, dgate_list, out_err, g_eff
            )
            if dt == torch.float64:
                energy_tol = torch.full((b_size,), ENERGY_TOL_FLOAT64, device=dev, dtype=torch.float64)
            else:
                energy_tol = ENERGY_TOL_FLOAT32_BASE * (_UNIT + torch.abs(energy.to(torch.float64)))

            searching = sample_active.clone()
            beta_pc = torch.full((b_size,), cfg.eta_mu, device=dev, dtype=dt, requires_grad=False)
            step_accepted = torch.zeros(b_size, dtype=torch.bool, device=dev, requires_grad=False)
            step_max_delta = torch.zeros(b_size, dtype=dt, device=dev, requires_grad=False)

            for attempt in range(cfg.max_backtracks + 1):
                if not bool(searching.any().item()):
                    break
                search_2d = searching.unsqueeze(-1)
                mus_cand: list[torch.Tensor] = [x_batch]
                for l_idx in range(self._depth):
                    lim = clip_limits[l_idx]
                    moved = torch.clamp(
                        mus[l_idx + 1] + beta_pc.unsqueeze(-1) * mobility * deltas[l_idx],
                        -lim,
                        lim,
                    )
                    cand = torch.where((mobility == _ZERO) | (~search_2d), mus[l_idx + 1], moved)
                    mus_cand.append(cand)

                c_errs, c_v, c_alp, c_dg, c_out, c_energy = self._evaluate_deep_errors_and_energy_batch(
                    mus_cand, v_prev_list, nd, route_mask, g_eff, y_onehot, tgts, act_sample
                )
                ok = searching & (c_energy.to(torch.float64) <= energy.to(torch.float64) + energy_tol)
                if bool(ok.any().item()):
                    ok_2d = ok.unsqueeze(-1)
                    delta_b = torch.zeros(b_size, device=dev, dtype=dt, requires_grad=False)
                    for l_idx in range(self._depth):
                        diff_l = torch.abs(mus_cand[l_idx + 1] - mus[l_idx + 1]).max(dim=-1).values
                        delta_b = torch.maximum(delta_b, diff_l)
                        mus[l_idx + 1] = torch.where(ok_2d, mus_cand[l_idx + 1], mus[l_idx + 1])
                        hid_errs[l_idx] = torch.where(ok_2d, c_errs[l_idx], hid_errs[l_idx])
                        v_list[l_idx] = torch.where(ok_2d, c_v[l_idx], v_list[l_idx])
                        alphas_list[l_idx] = torch.where(ok_2d, c_alp[l_idx], alphas_list[l_idx])
                        dgate_list[l_idx] = torch.where(ok_2d, c_dg[l_idx], dgate_list[l_idx])
                    out_err = torch.where(ok_2d, c_out, out_err)
                    energy = torch.where(ok, c_energy, energy)
                    step_accepted = step_accepted | ok
                    step_max_delta = torch.where(ok, delta_b, step_max_delta)
                    searching = searching & (~ok)

                if attempt < cfg.max_backtracks and bool(searching.any().item()):
                    backtracks += 1
                    beta_pc = torch.where(searching, beta_pc * BACKTRACK_HALVING_FACTOR, beta_pc)

            if bool(step_accepted.any().item()):
                energy_traces.append(energy.to(torch.float64).clone())
                inference_steps += 1
            sample_active = sample_active & step_accepted & (step_max_delta >= cfg.eps_mu)

        final_energy_mean = float((energy.to(torch.float64) * act_f64).sum().item()) / act_cnt_f64
        trace_tensor = torch.stack(energy_traces, dim=0)  # (S+1, B) float64

        # Phase 3: Protected Local Dual-Spring & Shared Prototype Updates.
        self._output_error_ema = (_UNIT - cfg.rho_e) * self._output_error_ema + cfg.rho_e * e_norm_mean
        output_error_ema = self._output_error_ema

        # 3a. SoftmaxVocabHead FIRST (Unified Output-Layer Forward Drive).
        self.output_head.update_local_batch(
            h_fwd=mus_fwd[-1],
            e_fwd=e_fwd,
            e_norm_mean=e_norm_mean,
            output_error_ema=output_error_ema,
            active_sample_mask=act_sample,
            active_input_mask=nd,
            routed_input_mask=route_mask,
            source_maturing_mask=mat_mask,
        )

        # 3b. Hidden layers D .. 1 top-to-bottom.
        all_embed_routed = act_sample.unsqueeze(-1).expand(b_size, self._encoder.embed_dim)
        zero_src_embed = torch.zeros(self._encoder.embed_dim, dtype=torch.bool, device=dev, requires_grad=False)
        for l_idx in range(self._depth - 1, -1, -1):
            layer = self.layers[l_idx]
            if l_idx == 0:
                p_W, p_b, p_G, p_c, xb = (
                    layer.psi_W,
                    layer.psi_b,
                    layer.psi_G,
                    layer.psi_c,
                    layer.x_bar,
                )
                in_m = in_mask_0
                r_in = all_embed_routed
                src_m = zero_src_embed
            else:
                cell_in_3d = (nd[:, None] & nd[None, :]).unsqueeze(0)
                nd_2d = nd.unsqueeze(0)
                alp = alphas_list[l_idx]
                dec = _UNIT - alp
                dec_3d = dec.unsqueeze(-1)
                alp_3d = alp.unsqueeze(-1)
                mu_3d = mus[l_idx].unsqueeze(1)
                p_W = torch.where(cell_in_3d, dec_3d * psi_W_prev[l_idx] + alp_3d * mu_3d, _ZERO)
                p_b = torch.where(nd_2d, dec * psi_b_prev[l_idx] + alp, _ZERO)
                if cfg.use_selective_gate:
                    dg = dgate_list[l_idx]
                    p_G = torch.where(cell_in_3d, dec_3d * psi_G_prev[l_idx] + dg.unsqueeze(-1) * mu_3d, _ZERO)
                    p_c = torch.where(nd_2d, dec * psi_c_prev[l_idx] + dg, _ZERO)
                else:
                    p_G = torch.zeros_like(layer.psi_G)
                    p_c = torch.zeros_like(layer.psi_c)
                xb = torch.where(cell_in_3d, dec_3d * x_bar_prev[l_idx] + alp_3d * torch.abs(mu_3d), _ZERO)
                in_m = nd
                r_in = route_mask
                src_m = mat_mask

            layer.update_local_batch(
                error=hid_errs[l_idx],
                v_post=v_list[l_idx],
                non_dormant_mask=nd,
                maturing_mask=mat_mask,
                route_mask=route_mask,
                active_sample_mask=act_sample,
                g_eff=g_eff,
                psi_W_eff=p_W,
                psi_b_eff=p_b,
                psi_G_eff=p_G,
                psi_c_eff=p_c,
                x_bar_eff=xb,
                global_error_ema=output_error_ema,
                active_input_mask=in_m,
                routed_input_mask=r_in,
                source_maturing_mask=src_m,
            )

        # 3c. Shared Column Prototype Update (strictly over active routed samples, frozen by 1 - k_col).
        r_act = route_mask & act_sample.unsqueeze(-1)  # (B, H)
        proto_upd = nd & r_act.any(dim=0)
        if bool(proto_upd.any().item()):
            r_act_f = r_act.to(dt)
            col_cnt = r_act_f.sum(dim=0).clamp(min=_UNIT)  # (H,)
            s_hat_mean = torch.matmul(r_act_f.T, s_hat) / col_cnt.unsqueeze(-1)  # (H, d)
            plasticity = torch.clamp(_UNIT - k_col_pre[proto_upd], _ZERO, _UNIT)
            p_curr = self.prototypes[proto_upd]
            p_next = p_curr + cfg.eta_proto * plasticity.unsqueeze(-1) * (s_hat_mean[proto_upd] - p_curr)
            if not bool(torch.isfinite(p_next).all().item()):
                raise FloatingPointError("Non-finite prototype update in TorchRealTextNetwork.")
            self.prototypes[proto_upd] = p_next
            self.proto_steps[proto_upd] += 1

        # 3d. Shared Column Maturation Lifecycle Progression (float64 Welford & stiffness).
        graduated_indices: list[int] = []
        graduated_by_stiffness: list[int] = []
        graduated_by_benefit: list[int] = []
        recycled_indices: list[int] = []

        mat_now = self.maturing_mask()
        if bool(mat_now.any().item()):
            k_col_post = self.column_effective_stiffness()
            self.tau[mat_now] += 1
            reached = torch.nonzero(mat_now & (self.tau >= cfg.t_grace), as_tuple=False).squeeze(-1)
            if reached.numel() > 0:
                for idx in reached.detach().cpu().tolist():
                    by_stiff = float(k_col_post[idx].item()) >= cfg.k_min
                    n_b, mean_b, _, t_b = self._welford_t_stat(
                        self.benefit_count, self.benefit_mean, self.benefit_m2, idx
                    )
                    n_s, mean_s, _, t_s = self._welford_t_stat(
                        self.skill_count, self.skill_mean, self.skill_m2, idx
                    )
                    by_benefit = (
                        n_b >= MIN_WELFORD_SAMPLES
                        and mean_b >= cfg.b_min
                        and t_b >= cfg.z_benefit
                        and n_s >= MIN_WELFORD_SAMPLES
                        and mean_s >= cfg.b_min
                        and t_s >= cfg.z_benefit
                    )
                    if by_stiff or by_benefit:
                        graduated_indices.append(int(idx))
                        if by_stiff:
                            graduated_by_stiffness.append(int(idx))
                        if by_benefit:
                            graduated_by_benefit.append(int(idx))
                    else:
                        recycled_indices.append(int(idx))

                if graduated_indices:
                    grad_t = torch.tensor(graduated_indices, device=dev, dtype=torch.long)
                    self.states[grad_t] = _STATE_ACTIVE
                    self._reset_benefit_stats(grad_t)
                if recycled_indices:
                    self.sleep_columns(recycled_indices)

        # Phase 4: Dormant Pool Controller (per-context Top-K wake cap).
        wake_event: WakeEvent | None = None
        if cfg.auto_wake:
            sat_frac = self.saturation_fraction()
            decision = self.controller.evaluate(
                output_error_ema=output_error_ema,
                dormant_counts=[self.dormant_count()],
                maturing_counts=[self.maturing_count()],
                saturation_fractions=[sat_frac],
            )
            if decision is not None:
                _, trigger = decision
                wake_count = cfg.b_wake
                if cfg.top_k is not None:
                    # Per-context routed active count: minimum across active samples so starved contexts wake cleanly.
                    act_cols = self.active_mask().unsqueeze(0)
                    routed_act_per_sample = (route_mask & act_cols)[act_sample].sum(dim=1)
                    routed_active_count = int(routed_act_per_sample.min().item())
                    wake_count = min(cfg.b_wake, cfg.top_k - routed_active_count)
                if wake_count > 0:
                    woken = self.wake_columns(wake_count)
                    if woken:
                        wake_event = WakeEvent(
                            layer_idx=0,
                            cell_indices=tuple(woken),
                            trigger=trigger,
                            output_error_ema=output_error_ema,
                            saturation_fraction=sat_frac,
                        )

        self._tokens_processed += int((~is_pad).sum().item())
        self._elapsed_seconds += max(0.0, time.perf_counter() - t0)

        return TorchStepDiagnostics(
            probs=probs_fwd.clone(),
            forward_e_norm=e_norm_mean,
            per_sample_e_norm=e_norm_per_sample.clone(),
            output_error_ema=output_error_ema,
            initial_energy=initial_energy_mean,
            final_energy=final_energy_mean,
            per_sample_energy_trace=trace_tensor,
            inference_steps=inference_steps,
            backtracks=backtracks,
            wake_event=wake_event,
            active_count=self.active_count(),
            maturing_count=self.maturing_count(),
            dormant_count=self.dormant_count(),
            graduated_indices=tuple(graduated_indices),
            graduated_by_stiffness=tuple(graduated_by_stiffness),
            graduated_by_benefit=tuple(graduated_by_benefit),
            recycled_indices=tuple(recycled_indices),
        )

    @torch.no_grad()
    def step(
        self,
        token_id: int,
        target_id: int | None = None,
    ) -> TorchStepDiagnostics | torch.Tensor:
        """Single-sample convenience wrapper around `step_batch`."""
        if target_id is None:
            return self.observe(token_id)
        t_in = torch.tensor([int(token_id)], device=self._device, dtype=torch.long)
        t_out = torch.tensor([int(target_id)], device=self._device, dtype=torch.long)
        return self.step_batch(t_in, t_out)

    @torch.no_grad()
    def train_batch(
        self,
        token_ids: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> list[TorchStepDiagnostics]:
        """Train on a padded batch `(token_ids, loss_mask)` of shape `(B, T)` without resetting between steps."""
        ids_2d = token_ids.to(device=self._device, dtype=torch.long)
        lm_2d = loss_mask.to(device=self._device, dtype=torch.bool)
        if ids_2d.ndim != 2 or lm_2d.shape != ids_2d.shape:
            raise ValueError(
                f"token_ids and loss_mask must be 2D with matching shape (B, T), "
                f"got {tuple(ids_2d.shape)} and {tuple(lm_2d.shape)}."
            )
        b_size, seq_len = int(ids_2d.shape[0]), int(ids_2d.shape[1])
        if seq_len < 2:
            raise ValueError(f"Sequence length T must be >= 2, got {seq_len}.")

        self.reset_state(batch_size=b_size)
        diags: list[TorchStepDiagnostics] = []
        for t in range(seq_len - 1):
            step_mask = lm_2d[:, t + 1]
            if bool(step_mask.any().item()):
                d = self.step_batch(ids_2d[:, t], ids_2d[:, t + 1], loss_mask=step_mask)
                assert isinstance(d, TorchStepDiagnostics)
                diags.append(d)
            else:
                self.observe_batch(ids_2d[:, t])
        return diags

    @torch.no_grad()
    def train_sequence(
        self,
        token_ids: Sequence[int],
        loss_start_idx: int,
    ) -> list[TorchStepDiagnostics]:
        """Single-sequence convenience wrapper matching Level 5B's `train_sequence` semantics."""
        n_tok = len(token_ids)
        if n_tok < 2:
            raise ValueError(f"token_ids must have length >= 2, got {n_tok}.")
        if isinstance(loss_start_idx, bool) or not isinstance(loss_start_idx, int):
            raise TypeError(f"loss_start_idx must be an int, got {type(loss_start_idx).__name__}.")
        if not (1 <= loss_start_idx < n_tok):
            raise ValueError(f"loss_start_idx must be in [1, {n_tok - 1}], got {loss_start_idx}.")

        ids_2d = torch.tensor([[int(x) for x in token_ids]], device=self._device, dtype=torch.long)
        lm_2d = torch.zeros((1, n_tok), device=self._device, dtype=torch.bool)
        lm_2d[0, loss_start_idx:] = True
        return self.train_batch(ids_2d, lm_2d)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> list[int]:
        """Strictly read-only autoregressive generation returning newly generated token IDs (up to eos_id)."""
        if len(prompt_ids) < 1:
            raise ValueError("prompt_ids must contain at least one token ID.")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be an int >= 0, got {max_new_tokens!r}.")
        temp = float(temperature)
        if not math.isfinite(temp) or temp < _ZERO:
            raise ValueError(f"temperature must be finite and >= 0.0, got {temp}.")
        p_nuc = float(top_p)
        if not math.isfinite(p_nuc) or not (_ZERO < p_nuc <= _UNIT):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {p_nuc}.")

        self.reset_state(batch_size=1)
        for tok in prompt_ids:
            self.observe(int(tok))

        generated: list[int] = []
        gen = self._gen if generator is None else generator
        for _ in range(max_new_tokens):
            probs = self.predict_probs()
            if temp == _ZERO:
                next_id = int(torch.argmax(probs).item())
            else:
                scaled = torch.log(torch.clamp(probs.to(torch.float64), min=_PROB_LOG_FLOOR)) / temp
                scaled = scaled - scaled.max()
                p_temp = torch.exp(scaled)
                p_temp = p_temp / p_temp.sum()
                if p_nuc < _UNIT:
                    order = torch.argsort(-p_temp, stable=True)
                    cum_p = torch.cumsum(p_temp[order], dim=0)
                    keep = int((cum_p < p_nuc).sum().item()) + 1
                    keep = min(keep, int(order.numel()))
                    kept = order[:keep]
                    kp = p_temp[kept]
                    kp = kp / kp.sum()
                    pick = int(torch.multinomial(kp, num_samples=1, generator=gen).item())
                    next_id = int(kept[pick].item())
                else:
                    next_id = int(torch.multinomial(p_temp, num_samples=1, generator=gen).item())

            generated.append(next_id)
            if eos_id is not None and next_id == int(eos_id):
                break
            self.observe(next_id)
        return generated

    # -- Atomic Cross-Device `.npz` Checkpointing with SHA-256 Guard ---------

    @torch.no_grad()
    def save_checkpoint(self, filepath: str | Path) -> Path:
        """Atomically persist all D layers, vocab head, prototypes, controller, and encoder SHA-256 (`allow_pickle=False`)."""
        target = Path(filepath)
        target.parent.mkdir(parents=True, exist_ok=True)

        metadata: dict[str, object] = {
            "schema_version": TORCH_CHECKPOINT_SCHEMA_VERSION,
            "tokenizer": self._tokenizer.to_dict(),
            "encoder": self._encoder.to_dict(),
            "n_columns": int(self._n_columns),
            "config": self._config.to_dict(),
            "seed": int(self._seed),
            "rng_device_type": str(self._device.type),
            "output_error_ema": float(self._output_error_ema),
            "controller_state": {
                "cooldown_remaining": int(self.controller.cooldown_remaining),
                "high_error_streak": int(self.controller.high_error_streak),
                "stagnation_counter": int(self.controller.stagnation_counter),
                "best_error_window": (
                    None
                    if self.controller.best_error_window is None
                    else float(self.controller.best_error_window)
                ),
            },
        }
        meta_bytes = np.frombuffer(json.dumps(metadata, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        rng_bytes = self._gen.get_state().detach().cpu().numpy().astype(np.uint8, copy=True)

        def _np(t: torch.Tensor) -> np.ndarray:
            return t.detach().cpu().numpy()

        arrays: dict[str, np.ndarray] = {
            "metadata_utf8": meta_bytes,
            "rng_state_u8": rng_bytes,
            "col_states": _np(self.states).astype(np.int8, copy=False),
            "col_tau": _np(self.tau).astype(np.int64, copy=False),
            "col_prototypes": _np(self.prototypes),
            "col_proto_steps": _np(self.proto_steps).astype(np.int64, copy=False),
            "col_benefit_count": _np(self.benefit_count).astype(np.int64, copy=False),
            "col_benefit_mean": _np(self.benefit_mean).astype(np.float64, copy=False),
            "col_benefit_m2": _np(self.benefit_m2).astype(np.float64, copy=False),
            "col_skill_count": _np(self.skill_count).astype(np.int64, copy=False),
            "col_skill_mean": _np(self.skill_mean).astype(np.float64, copy=False),
            "col_skill_m2": _np(self.skill_m2).astype(np.float64, copy=False),
        }

        for l_idx, layer in enumerate(self.layers):
            p = f"l{l_idx}_"
            arrays[p + "W"] = _np(layer.W)
            arrays[p + "W0"] = _np(layer.W0)
            arrays[p + "K_W"] = _np(layer.K_W)
            arrays[p + "U_W"] = _np(layer.U_W)
            arrays[p + "b"] = _np(layer.b)
            arrays[p + "b0"] = _np(layer.b0)
            arrays[p + "kb"] = _np(layer.kb)
            arrays[p + "G"] = _np(layer.G)
            arrays[p + "G0"] = _np(layer.G0)
            arrays[p + "K_G"] = _np(layer.K_G)
            arrays[p + "U_G"] = _np(layer.U_G)
            arrays[p + "c"] = _np(layer.c)
            arrays[p + "c0"] = _np(layer.c0)
            arrays[p + "kc"] = _np(layer.kc)
            arrays[p + "alpha_init"] = _np(layer.alpha_init)
            arrays[p + "error_ema"] = _np(layer.error_ema).astype(np.float64, copy=False)
            arrays[p + "active_input_mask"] = _np(layer.active_input_mask()).astype(np.bool_, copy=False)

        arrays["out_W"] = _np(self.output_head.W)
        arrays["out_W0"] = _np(self.output_head.W0)
        arrays["out_K"] = _np(self.output_head.K)
        arrays["out_U"] = _np(self.output_head.U)
        arrays["out_b"] = _np(self.output_head.b)
        arrays["out_b0"] = _np(self.output_head.b0)
        arrays["out_kb"] = _np(self.output_head.kb)
        arrays["out_error_ema"] = _np(self.output_head.error_ema).astype(np.float64, copy=False)
        arrays["out_active_input_mask"] = _np(self.output_head.active_input_mask()).astype(np.bool_, copy=False)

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
        dtype: str | torch.dtype | None = None,
        encoder: TorchTokenEncoder | None = None,
    ) -> TorchRealTextNetwork:
        """Load `TorchRealTextNetwork` across devices/dtypes with strict SHA-256 verification and zeroed working memory."""
        source = Path(filepath)
        with np.load(source, allow_pickle=False) as data:
            if "metadata_utf8" not in data:
                raise ValueError("Torch checkpoint archive is missing 'metadata_utf8'.")
            metadata = json.loads(data["metadata_utf8"].tobytes().decode("utf-8"))

            version = metadata.get("schema_version")
            if version != TORCH_CHECKPOINT_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported torch checkpoint schema_version {version!r}; "
                    f"expected {TORCH_CHECKPOINT_SCHEMA_VERSION!r}."
                )

            cfg_dict = dict(metadata["config"])
            if device is not None:
                cfg_dict["device"] = str(torch.device(device))
            if dtype is not None:
                if isinstance(dtype, torch.dtype):
                    cfg_dict["dtype"] = "float64" if dtype == torch.float64 else "float32"
                else:
                    cfg_dict["dtype"] = str(dtype)
            config = TorchRealTextConfig.from_dict(cfg_dict)
            dev = config.torch_device
            dt = config.torch_dtype

            tokenizer = tokenizer_from_dict(metadata["tokenizer"])
            enc_meta = metadata["encoder"]
            expected_fp = enc_meta.get("fingerprint_sha256")
            if encoder is not None:
                if encoder.fingerprint_sha256 != expected_fp:
                    raise ValueError(
                        f"Provided encoder SHA-256 ({encoder.fingerprint_sha256}) does not match "
                        f"checkpoint SHA-256 ({expected_fp})."
                    )
                resolved_encoder = (
                    encoder
                    if (encoder.weight_matrix.device == dev and encoder.weight_matrix.dtype == dt)
                    else encoder.to(device=dev, dtype=dt)
                )
            else:
                resolved_encoder = encoder_from_dict(enc_meta, device=dev, dtype=dt)

            n_columns = int(metadata["n_columns"])
            seed = int(metadata.get("seed", 0))
            net = cls(
                n_columns=n_columns,
                init_active_columns=1,
                config=config,
                tokenizer=tokenizer,
                encoder=resolved_encoder,
                seed=seed,
            )

            def _t(key: str, target_dtype: torch.dtype) -> torch.Tensor:
                return torch.tensor(data[key], device=dev, dtype=target_dtype, requires_grad=False)

            net.states = _t("col_states", torch.int8)
            net.tau = _t("col_tau", torch.int64)
            net.prototypes = _t("col_prototypes", dt)
            net.proto_steps = _t("col_proto_steps", torch.int64)
            net.benefit_count = _t("col_benefit_count", torch.int64)
            net.benefit_mean = _t("col_benefit_mean", torch.float64)
            net.benefit_m2 = _t("col_benefit_m2", torch.float64)
            net.skill_count = _t("col_skill_count", torch.int64)
            net.skill_mean = _t("col_skill_mean", torch.float64)
            net.skill_m2 = _t("col_skill_m2", torch.float64)

            for l_idx, layer in enumerate(net.layers):
                p = f"l{l_idx}_"
                layer.W = _t(p + "W", dt)
                layer.W0 = _t(p + "W0", dt)
                layer.K_W = _t(p + "K_W", dt)
                layer.U_W = _t(p + "U_W", dt)
                layer.b = _t(p + "b", dt)
                layer.b0 = _t(p + "b0", dt)
                layer.kb = _t(p + "kb", dt)
                layer.G = _t(p + "G", dt)
                layer.G0 = _t(p + "G0", dt)
                layer.K_G = _t(p + "K_G", dt)
                layer.U_G = _t(p + "U_G", dt)
                layer.c = _t(p + "c", dt)
                layer.c0 = _t(p + "c0", dt)
                layer.kc = _t(p + "kc", dt)
                layer.set_alpha_init(_t(p + "alpha_init", dt))
                layer.error_ema = _t(p + "error_ema", torch.float64)
                layer.set_active_input_mask(_t(p + "active_input_mask", torch.bool))

            net.output_head.W = _t("out_W", dt)
            net.output_head.W0 = _t("out_W0", dt)
            net.output_head.K = _t("out_K", dt)
            net.output_head.U = _t("out_U", dt)
            net.output_head.b = _t("out_b", dt)
            net.output_head.b0 = _t("out_b0", dt)
            net.output_head.kb = _t("out_kb", dt)
            net.output_head.error_ema = _t("out_error_ema", torch.float64)
            net.output_head.set_active_input_mask(_t("out_active_input_mask", torch.bool))

            net.output_error_ema = float(metadata["output_error_ema"])
            ctrl = metadata["controller_state"]
            net.controller.cooldown_remaining = int(ctrl["cooldown_remaining"])
            net.controller.high_error_streak = int(ctrl["high_error_streak"])
            net.controller.stagnation_counter = int(ctrl["stagnation_counter"])
            net.controller.best_error_window = (
                None if ctrl["best_error_window"] is None else float(ctrl["best_error_window"])
            )

            saved_dev_type = metadata.get("rng_device_type", "cpu")
            if "rng_state_u8" in data and saved_dev_type == dev.type:
                state_tensor = torch.tensor(data["rng_state_u8"], dtype=torch.uint8, device="cpu")
                net._gen.set_state(state_tensor)
            else:
                net._gen.manual_seed(seed)

        net.reset_state(batch_size=1)
        net.reset_throughput_stats()
        return net

    # -- Internal Vectorized Phase 1b Ablation & 3-Path Deep PC Helpers ------

    @torch.no_grad()
    def _compute_vectorized_ablation_stats(
        self,
        eligible_cols: Sequence[int],
        x_batch: torch.Tensor,
        v_prev_list: list[torch.Tensor],
        nd: torch.Tensor,
        route_mask: torch.Tensor,
        g_eff: torch.Tensor,
        tgts: torch.Tensor,
        act_sample: torch.Tensor,
        e_norm_per_sample: torch.Tensor,
    ) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        """Vectorized `(M * B, H)` Phase 1b causal ablation matching sequential per-column ablation identically."""
        active_cols: list[int] = []
        ra_rows: list[torch.Tensor] = []
        for col_j in eligible_cols:
            ra_j = act_sample & route_mask[:, int(col_j)]
            if bool(ra_j.any().item()):
                active_cols.append(int(col_j))
                ra_rows.append(ra_j)

        if not active_cols:
            empty = torch.zeros((0,), device=self._device, dtype=torch.float64, requires_grad=False)
            return [], empty, empty.clone()

        m_cnt = len(active_cols)
        b_size = int(x_batch.shape[0])
        h_dim = self._n_columns
        d_dim = int(x_batch.shape[1])

        ra_2d = torch.stack(ra_rows, dim=0)  # (M, B)
        g_abl_3d = g_eff.unsqueeze(0).expand(m_cnt, b_size, h_dim).clone()
        col_idx_t = torch.tensor(active_cols, device=self._device, dtype=torch.long)
        g_abl_3d[torch.arange(m_cnt, device=self._device, dtype=torch.long), :, col_idx_t] = _ZERO
        g_abl_flat = g_abl_3d.reshape(m_cnt * b_size, h_dim)

        h_abl = x_batch.unsqueeze(0).expand(m_cnt, b_size, d_dim).reshape(m_cnt * b_size, d_dim)
        for l_idx, layer in enumerate(self.layers):
            res_in = None if l_idx == 0 else h_abl
            v_prev_rep = v_prev_list[l_idx].unsqueeze(0).expand(m_cnt, b_size, h_dim).reshape(m_cnt * b_size, h_dim)
            h_abl, _, _, _, _ = layer.peek_step(
                h_abl,
                non_dormant_mask=nd,
                g_eff=g_abl_flat,
                v_prev=v_prev_rep,
                residual_in=res_in,
            )

        _, lp_abl, _ = self.output_head.forward_logits_logprobs_probs(h_abl)
        tgts_rep = tgts.unsqueeze(0).expand(m_cnt, b_size).reshape(m_cnt * b_size)
        ra_flat = ra_2d.reshape(m_cnt * b_size)
        _, en_abl_flat = self.output_head.cross_entropy_and_norm(lp_abl, tgts_rep, ra_flat)
        en_abl_2d = en_abl_flat.reshape(m_cnt, b_size).to(torch.float64)

        en_base_2d = e_norm_per_sample.to(torch.float64).unsqueeze(0)
        ra_f64 = ra_2d.to(torch.float64)
        ra_cnt = ra_f64.sum(dim=1).clamp(min=_UNIT)
        deltas_f64 = ((en_abl_2d - en_base_2d) * ra_f64).sum(dim=1) / ra_cnt
        skills_f64 = ((_ZERO_BASELINE_E_NORM - en_base_2d) * ra_f64).sum(dim=1) / ra_cnt
        return active_cols, deltas_f64, skills_f64

    @torch.no_grad()
    def _evaluate_deep_errors_and_energy_batch(
        self,
        mus: list[torch.Tensor],
        v_prev_list: list[torch.Tensor],
        non_dormant_mask: torch.Tensor,
        route_mask: torch.Tensor,
        g_eff: torch.Tensor,
        y_onehot: torch.Tensor,
        target_ids: torch.Tensor,
        active_sample_mask: torch.Tensor,
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        hid_errs: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        alphas_list: list[torch.Tensor] = []
        dgate_list: list[torch.Tensor] = []
        hid_sq = torch.zeros(int(mus[0].shape[0]), device=self._device, dtype=self._dtype, requires_grad=False)

        act_2d = active_sample_mask.unsqueeze(-1)
        active_route = route_mask & act_2d

        for l_idx, layer in enumerate(self.layers):
            res_in = None if l_idx == 0 else mus[l_idx]
            mu_hat_l, v_l, _, alp_l, dg_l = layer.peek_step(
                mus[l_idx],
                non_dormant_mask=non_dormant_mask,
                g_eff=g_eff,
                v_prev=v_prev_list[l_idx],
                residual_in=res_in,
            )
            e_l = torch.where(active_route, mus[l_idx + 1] - mu_hat_l, _ZERO)
            hid_errs.append(e_l)
            v_list.append(v_l)
            alphas_list.append(alp_l)
            dgate_list.append(dg_l)
            hid_sq = hid_sq + (e_l * e_l).sum(dim=-1)

        _, log_probs, probs = self.output_head.forward_logits_logprobs_probs(mus[-1])
        ce_loss, _ = self.output_head.cross_entropy_and_norm(log_probs, target_ids, active_sample_mask)
        out_err = (y_onehot - probs) * active_sample_mask.to(self._dtype).unsqueeze(-1)
        total_energy = ce_loss + HALF_FACTOR * hid_sq
        return hid_errs, v_list, alphas_list, dgate_list, out_err, total_energy

    @torch.no_grad()
    def _compute_three_path_deltas_batch(
        self,
        hid_errs: list[torch.Tensor],
        v_list: list[torch.Tensor],
        alphas_list: list[torch.Tensor],
        dgate_list: list[torch.Tensor],
        out_err: torch.Tensor,
        g_eff: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Compute exact batched `-dF/dmu^(l)` across all D layers (direct residual + content W^T + gate G^T)."""
        cfg = self._config
        deltas: list[torch.Tensor] = []
        for l_idx in range(self._depth):
            if l_idx == self._depth - 1:
                delta_mu = -hid_errs[l_idx] + torch.matmul(out_err, self.output_head.W)
            else:
                next_layer = self.layers[l_idx + 1]
                sech2_next = _tanh_exact_deriv(v_list[l_idx + 1])
                delta_v = cfg.alpha_res * g_eff * sech2_next * hid_errs[l_idx + 1]
                content_path = torch.matmul(alphas_list[l_idx + 1] * delta_v, next_layer.W)
                if cfg.use_selective_gate:
                    gate_path = torch.matmul(dgate_list[l_idx + 1] * delta_v, next_layer.G)
                    delta_mu = -hid_errs[l_idx] + hid_errs[l_idx + 1] + content_path + gate_path
                else:
                    delta_mu = -hid_errs[l_idx] + hid_errs[l_idx + 1] + content_path
            deltas.append(delta_mu)
        return deltas

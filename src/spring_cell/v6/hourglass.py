"""Causal Predictive Surprise-Patching Hourglass for Level 6A (v6.0.0-locked).

Contains:
  - `ByteStreamTokenizer` (V = 260: IDs 0..3 control only, 4..259 raw UTF-8 bytes; zero domain tags, zero <UNK>)
  - `FrozenByteNgramSketch` (deterministic frozen byte unigram+bigram projection with canonical float64 SHA-256)
  - `FastByteEncoder` (strictly causal x_{<=t} byte backbone, adaptive float64 EMA entropy patching, zero-sync packing)
  - `FastByteDecoder` (strictly causal byte backbone fused with top-down trunk concept c_hat_{m(t)} -> Softmax(260))

All hot-path methods (`forward`, `backward_local`, `spring_update`) are strictly Zero-Autograd and Zero-Sync.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np
import torch

from .config import BYTE_VOCAB_SIZE, SpringV6Config
from .springs import (
    RMSNorm,
    SpringMatrix,
    SpringVector,
    clip_token_norm,
    l2_normalize_with_radius,
    silu_forward_and_deriv,
)
from .triton_kernels import (
    should_use_triton,
    triton_gated_ema_bwd,
    triton_gated_ema_fwd,
    triton_surprise_patcher_fwd,
)

PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
SEP_ID: int = 3
BYTE_OFFSET: int = 4

CONTROL_TOKENS: tuple[str, ...] = ("<PAD>", "<BOS>", "<EOS>", "<SEP>")
DELIMITER_BYTE_IDS: tuple[int, ...] = (
    BYTE_OFFSET + ord(" "),
    BYTE_OFFSET + ord("\n"),
    BYTE_OFFSET + ord("\r"),
    BYTE_OFFSET + ord("\t"),
)
_BI_BUCKETS: int = 512
_BI_MULT: int = 131
_BI_MASK: int = _BI_BUCKETS - 1


def _sha256_f64(arr: np.ndarray) -> str:
    canonical = np.ascontiguousarray(arr, dtype="<f8")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


class ByteStreamTokenizer:
    """Zero-<UNK>, zero-domain-tag UTF-8 Byte Stream Tokenizer (`V = 260`)."""

    vocab_size: int = BYTE_VOCAB_SIZE
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    sep_id: int = SEP_ID

    def __init__(self) -> None:
        self._ctrl_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(CONTROL_TOKENS)}
        self._id_to_ctrl: dict[int, str] = {idx: tok for idx, tok in enumerate(CONTROL_TOKENS)}

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}.")
        ids: list[int] = []
        if add_bos:
            ids.append(BOS_ID)
        raw = text.encode("utf-8")
        ids.extend(BYTE_OFFSET + b for b in raw)
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        parts: list[str] = []
        buf = bytearray()

        def _flush() -> None:
            if buf:
                parts.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        for raw_id in token_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, (int, np.integer)):
                raise TypeError(f"token_ids must contain ints, got {type(raw_id).__name__}.")
            tid = int(raw_id)
            if not (0 <= tid < BYTE_VOCAB_SIZE):
                raise ValueError(f"token_id {tid} out of range [0, {BYTE_VOCAB_SIZE - 1}].")
            if tid < BYTE_OFFSET:
                if not skip_special:
                    _flush()
                    parts.append(self._id_to_ctrl[tid])
            else:
                buf.append(tid - BYTE_OFFSET)
        _flush()
        return "".join(parts)

    @torch.no_grad()
    def collate(
        self,
        sequences: Sequence[Sequence[int]],
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad variable-length byte sequences into `(token_ids, pad_mask)` of shape `(B, T_max)`."""
        if len(sequences) == 0:
            raise ValueError("sequences must be non-empty.")
        dev = torch.device(device)
        max_len = max(len(s) for s in sequences)
        if max_len < 1:
            raise ValueError("Each sequence must contain at least 1 token.")
        b_size = len(sequences)
        ids = torch.full((b_size, max_len), PAD_ID, device=dev, dtype=torch.long, requires_grad=False)
        for i, seq in enumerate(sequences):
            if len(seq) > 0:
                ids[i, : len(seq)] = torch.tensor(list(seq), device=dev, dtype=torch.long, requires_grad=False)
        pad_mask = ids == PAD_ID
        return ids, pad_mask


class FrozenByteNgramSketch:
    """Deterministic frozen byte unigram + bigram sketch (`requires_grad=False`) with SHA-256 verification."""

    @torch.no_grad()
    def __init__(
        self,
        vocab_size: int,
        sketch_dim: int,
        seed: int,
        device: torch.device,
        compute_dtype: torch.dtype,
    ) -> None:
        self.vocab_size: int = vocab_size
        self.sketch_dim: int = sketch_dim
        self.seed: int = seed
        self.device: torch.device = device
        self.compute_dtype: torch.dtype = compute_dtype

        rng = np.random.default_rng(seed)
        uni_f64 = rng.standard_normal((vocab_size, sketch_dim)).astype(np.float64)
        uni_f64 /= np.maximum(np.linalg.norm(uni_f64, axis=1, keepdims=True), 1e-12)
        # Zero PAD and universal whitespace/control unigrams so shared spaces/newlines never create
        # an artificial cross-domain cosine floor (bigrams still capture indentation & word boundaries).
        uni_f64[PAD_ID, :] = 0.0
        for did in DELIMITER_BYTE_IDS:
            if did < vocab_size:
                uni_f64[did, :] = 0.0

        bi_f64 = rng.standard_normal((_BI_BUCKETS, sketch_dim)).astype(np.float64)
        bi_f64 /= np.maximum(np.linalg.norm(bi_f64, axis=1, keepdims=True), 1e-12)

        self._fingerprint: str = _sha256_f64(np.concatenate([uni_f64, bi_f64], axis=0))
        self._uni: torch.Tensor = torch.tensor(uni_f64, device=device, dtype=compute_dtype, requires_grad=False)
        self._bi: torch.Tensor = torch.tensor(bi_f64, device=device, dtype=compute_dtype, requires_grad=False)

    @property
    def fingerprint_sha256(self) -> str:
        return self._fingerprint

    def memory_bytes(self) -> int:
        return int(self._uni.nelement() * self._uni.element_size() + self._bi.nelement() * self._bi.element_size())

    @torch.no_grad()
    def compute_sequence(
        self,
        byte_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        prev_byte_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute strictly causal unigram+bigram sketch `(B, T, sketch_dim)` and updated `prev_byte_id` `(B,)`."""
        b_size, seq_len = byte_ids.shape
        # Vectorized strictly causal previous non-pad byte IDs across chunk boundary (0 Python loops, 0 syncs).
        ext_ids = torch.cat([prev_byte_id.unsqueeze(1), byte_ids], dim=1)  # (B, T + 1)
        valid_ext = torch.cat(
            [torch.ones((b_size, 1), device=byte_ids.device, dtype=torch.bool), ~pad_mask],
            dim=1,
        )
        pos_ext = torch.arange(seq_len + 1, device=byte_ids.device, dtype=torch.long).unsqueeze(0)
        last_valid_pos = torch.cummax(torch.where(valid_ext, pos_ext, 0), dim=1).values
        prev_ids = ext_ids.gather(1, last_valid_pos[:, :-1])
        curr_prev = ext_ids.gather(1, last_valid_pos[:, -1:]).squeeze(1)

        uni_vecs = self._uni.index_select(0, byte_ids.reshape(-1)).reshape(b_size, seq_len, self.sketch_dim)
        bi_idx = ((prev_ids * _BI_MULT + byte_ids) & _BI_MASK).reshape(-1)
        bi_vecs = self._bi.index_select(0, bi_idx).reshape(b_size, seq_len, self.sketch_dim)
        raw = 0.65 * uni_vecs + 0.35 * bi_vecs
        out = torch.where(pad_mask.unsqueeze(-1), 0.0, raw)
        return out, curr_prev


@torch.no_grad()
def _causal_depthwise_conv1d_forward(
    x: torch.Tensor,
    conv_buf: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causal depthwise Conv1D (`k = conv_w.shape[1]`) with exact chunk-boundary continuity and zero `.item()`.

    Args:
        x: `(B, T, D)`
        conv_buf: `(B, k-1, D)` carried from previous chunk
        conv_w: `(D, k)`
        conv_b: `(D,)`
        valid_mask: `(B, T)` bool (`True` for active non-pad positions)
    Returns:
        `(y, conv_buf_next, full_x)` where `full_x` is `(B, (k-1)+T, D)` for exact backward.
    """
    b_size, seq_len, d_dim = x.shape
    k_size = int(conv_w.shape[1])
    x_masked = torch.where(valid_mask.unsqueeze(-1), x, 0.0)
    if k_size == 1:
        y = x_masked * conv_w[:, 0].view(1, 1, d_dim) + conv_b.view(1, 1, d_dim)
        y = torch.where(valid_mask.unsqueeze(-1), y, 0.0)
        return y, conv_buf, x_masked

    # Build step-wise causal buffer strictly freezing on invalid/pad positions.
    # For contiguous non-pad prefixes (standard batching & packed patches), slicing `cat([conv_buf, x])` is exact,
    # and maintaining `buf_next` via `n_valid = valid_mask.sum(dim=1)` works with zero `.item()`.
    full_x = torch.cat([conv_buf, x_masked], dim=1)  # (B, (k-1)+T, D)
    y = conv_b.view(1, 1, d_dim).expand(b_size, seq_len, d_dim).clone()
    for j in range(k_size):
        y = y + full_x[:, j : j + seq_len, :] * conv_w[:, j].view(1, 1, d_dim)
    y = torch.where(valid_mask.unsqueeze(-1), y, 0.0)

    # Extract last (k-1) valid vectors for next chunk without `.item()`.
    n_valid = valid_mask.to(torch.long).sum(dim=1)  # (B,)
    offsets = torch.arange(k_size - 1, device=x.device, dtype=torch.long).unsqueeze(0)  # (1, k-1)
    gather_idx = (n_valid.unsqueeze(1) + offsets).clamp(0, seq_len + k_size - 2)  # (B, k-1)
    buf_next = full_x.gather(1, gather_idx.unsqueeze(-1).expand(-1, -1, d_dim))
    return y, buf_next, full_x


@torch.no_grad()
def _causal_depthwise_conv1d_backward(
    grad_y: torch.Tensor,
    full_x: torch.Tensor,
    conv_w: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Jacobian of `_causal_depthwise_conv1d_forward` (returns `grad_x, grad_w, grad_b`)."""
    b_size, seq_len, d_dim = grad_y.shape
    k_size = int(conv_w.shape[1])
    gy = torch.where(valid_mask.unsqueeze(-1), grad_y, 0.0)
    grad_b = gy.sum(dim=(0, 1))
    grad_w = torch.zeros_like(conv_w)

    if k_size == 1:
        grad_w[:, 0] = (gy * full_x).sum(dim=(0, 1))
        grad_x = gy * conv_w[:, 0].view(1, 1, d_dim)
        return torch.where(valid_mask.unsqueeze(-1), grad_x, 0.0), grad_w, grad_b

    for j in range(k_size):
        grad_w[:, j] = (gy * full_x[:, j : j + seq_len, :]).sum(dim=(0, 1))

    # grad_x[b, t] = sum_{j=0}^{k-1} conv_w[:, j] * gy[b, t + (k - 1 - j)] (0 outside [0, T-1]).
    pad_right = torch.zeros((b_size, k_size - 1, d_dim), device=gy.device, dtype=gy.dtype, requires_grad=False)
    gy_pad = torch.cat([gy, pad_right], dim=1)  # (B, T + k - 1, D)
    grad_x = torch.zeros_like(gy)
    for j in range(k_size):
        shift = k_size - 1 - j
        grad_x = grad_x + gy_pad[:, shift : shift + seq_len, :] * conv_w[:, j].view(1, 1, d_dim)
    grad_x = torch.where(valid_mask.unsqueeze(-1), grad_x, 0.0)
    return grad_x, grad_w, grad_b


class _CausalByteBackbone:
    """Shared lightweight causal byte backbone (Embedding + Conv1D + Gated-EMA + RMSNorm) with O(1) streaming state."""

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
        d_b = cfg.d_byte
        k = cfg.conv_kernel

        self.emb: SpringMatrix = SpringMatrix(
            cfg.vocab_size, d_b, device, master_dtype, generator=generator, init_std=0.25
        )
        self.emb.W[PAD_ID].zero_()
        self.emb.W0[PAD_ID].zero_()

        self.conv_w: SpringMatrix = SpringMatrix(
            d_b, k, device, master_dtype, generator=generator, init_std=1.0 / math.sqrt(float(k))
        )
        self.conv_b: SpringVector = SpringVector(d_b, device, master_dtype, init_val=0.0)

        self.W_u: SpringMatrix = SpringMatrix(d_b, d_b, device, master_dtype, generator=generator)
        self.b_u: SpringVector = SpringVector(d_b, device, master_dtype, init_val=0.0)
        self.W_g: SpringMatrix = SpringMatrix(
            d_b, d_b, device, master_dtype, generator=generator, init_std=0.2 / math.sqrt(float(d_b))
        )
        # Cyclic retention init across byte channels (alpha in [0.15, 0.70])
        a_init = torch.tensor(
            [0.65, 0.45, 0.25, 0.15] * ((d_b + 3) // 4),
            device=device,
            dtype=master_dtype,
            requires_grad=False,
        )[:d_b]
        c_init = torch.log(a_init / (1.0 - a_init))
        self.b_g: SpringVector = SpringVector(d_b, device, master_dtype, init_val=c_init)
        self.norm: RMSNorm = RMSNorm(d_b, cfg.rmsnorm_eps, device, master_dtype)

        self.conv_buf: torch.Tensor = torch.zeros((1, max(0, k - 1), d_b), device=device, dtype=cfg.torch_compute_dtype)
        self.h_rec: torch.Tensor = torch.zeros((1, d_b), device=device, dtype=cfg.torch_compute_dtype)

    @property
    def num_params(self) -> int:
        return (
            self.emb.num_params
            + self.conv_w.num_params
            + self.conv_b.num_params
            + self.W_u.num_params
            + self.b_u.num_params
            + self.W_g.num_params
            + self.b_g.num_params
            + self.norm.num_params
        )

    @torch.no_grad()
    def reset_state(self, batch_size: int, compute_dtype: torch.dtype) -> None:
        k_prev = max(0, self.cfg.conv_kernel - 1)
        self.conv_buf = torch.zeros(
            (batch_size, k_prev, self.cfg.d_byte), device=self.device, dtype=compute_dtype, requires_grad=False
        )
        self.h_rec = torch.zeros(
            (batch_size, self.cfg.d_byte), device=self.device, dtype=compute_dtype, requires_grad=False
        )

    @torch.no_grad()
    def forward(
        self,
        byte_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        compute_dtype: torch.dtype,
        mutate_state: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        b_size, seq_len = byte_ids.shape
        if self.h_rec.shape[0] != b_size or self.h_rec.dtype != compute_dtype:
            self.reset_state(b_size, compute_dtype)

        valid_mask = ~pad_mask
        emb_w = self.emb.weight(compute_dtype)
        x_emb = emb_w.index_select(0, byte_ids.reshape(-1)).reshape(b_size, seq_len, self.cfg.d_byte)
        x_emb = torch.where(valid_mask.unsqueeze(-1), x_emb, 0.0)

        x_conv, conv_buf_next, full_x = _causal_depthwise_conv1d_forward(
            x_emb,
            self.conv_buf,
            self.conv_w.weight(compute_dtype),
            self.conv_b.value(compute_dtype),
            valid_mask,
        )

        wu = self.W_u.weight(compute_dtype)
        bu = self.b_u.value(compute_dtype)
        wg = self.W_g.weight(compute_dtype)
        bg = self.b_g.value(compute_dtype)

        u_pre = torch.matmul(x_conv, wu.T) + bu
        u_all = torch.tanh(u_pre)
        g_pre = torch.clamp(torch.matmul(x_conv, wg.T) + bg, -20.0, 20.0)
        a_all = torch.sigmoid(g_pre)

        if should_use_triton(self.cfg.use_triton, u_all):
            h_seq, h_prev_seq, h_curr = triton_gated_ema_fwd(u_all, a_all, valid_mask, self.h_rec)
        else:
            h_seq = torch.empty(
                (b_size, seq_len, self.cfg.d_byte), device=self.device, dtype=compute_dtype, requires_grad=False
            )
            h_prev_seq = torch.empty_like(h_seq)
            h_curr = self.h_rec
            for t in range(seq_len):
                h_prev_seq[:, t, :] = h_curr
                h_cand = (1.0 - a_all[:, t, :]) * h_curr + a_all[:, t, :] * u_all[:, t, :]
                h_curr = torch.where(valid_mask[:, t].unsqueeze(-1), h_cand, h_curr)
                h_seq[:, t, :] = torch.where(valid_mask[:, t].unsqueeze(-1), h_curr, 0.0)

        h_norm, r_norm = self.norm.forward(h_seq)
        h_norm = torch.where(valid_mask.unsqueeze(-1), h_norm, 0.0)

        if mutate_state:
            self.conv_buf = conv_buf_next
            self.h_rec = h_curr

        cache: dict[str, torch.Tensor] = {
            "byte_ids": byte_ids,
            "valid_mask": valid_mask,
            "full_x": full_x,
            "x_conv": x_conv,
            "u_all": u_all,
            "a_all": a_all,
            "h_prev_seq": h_prev_seq,
            "h_seq": h_seq,
            "r_norm": r_norm,
        }
        return h_norm, cache

    @torch.no_grad()
    def backward_and_update(
        self,
        grad_h_norm: torch.Tensor,
        cache: dict[str, torch.Tensor],
        lr: float | torch.Tensor,
        e_norm_ema: torch.Tensor,
        alpha_k_scale: float,
        plasticity_scale: torch.Tensor | None,
        update_gate: torch.Tensor,
    ) -> None:
        cfg = self.cfg
        dt = grad_h_norm.dtype
        valid_mask = cache["valid_mask"]
        b_size, seq_len = valid_mask.shape
        d_b = cfg.d_byte

        grad_h_norm = clip_token_norm(grad_h_norm, cfg.token_grad_clip)
        grad_h_seq, grad_norm_g = self.norm.backward_local(
            cache["h_seq"], cache["r_norm"], grad_h_norm, valid_mask=valid_mask
        )

        # Exact local adjoint scan backwards through gated-EMA recurrence (zero BPTT beyond chunk).
        u_all = cache["u_all"]
        a_all = cache["a_all"]
        h_prev_seq = cache["h_prev_seq"]

        if should_use_triton(cfg.use_triton, grad_h_seq):
            grad_u_pre, grad_g_pre = triton_gated_ema_bwd(grad_h_seq, u_all, a_all, h_prev_seq, valid_mask)
        else:
            grad_u_pre = torch.zeros_like(u_all)
            grad_g_pre = torch.zeros_like(a_all)
            g_h = torch.zeros((b_size, d_b), device=self.device, dtype=dt, requires_grad=False)
            for t in range(seq_len - 1, -1, -1):
                vt = valid_mask[:, t].unsqueeze(-1)
                gh_t = torch.where(vt, g_h + grad_h_seq[:, t, :], g_h)
                at = a_all[:, t, :]
                ut = u_all[:, t, :]
                hp = h_prev_seq[:, t, :]

                gu = gh_t * at * (1.0 - ut * ut)
                ga = gh_t * (ut - hp) * at * (1.0 - at)
                grad_u_pre[:, t, :] = torch.where(vt, gu, 0.0)
                grad_g_pre[:, t, :] = torch.where(vt, ga, 0.0)
                g_h = torch.where(vt, gh_t * (1.0 - at), g_h)

        x_conv = cache["x_conv"]
        v_flat = valid_mask.reshape(-1)
        x_flat = x_conv.reshape(-1, d_b)
        gu_flat = clip_token_norm(grad_u_pre.reshape(-1, d_b), cfg.token_grad_clip)
        gg_flat = clip_token_norm(grad_g_pre.reshape(-1, d_b), cfg.token_grad_clip)

        grad_Wu = torch.matmul(gu_flat.T, x_flat)
        grad_bu = gu_flat.sum(dim=0)
        grad_Wg = torch.matmul(gg_flat.T, x_flat)
        grad_bg = gg_flat.sum(dim=0)

        wu = self.W_u.weight(dt)
        wg = self.W_g.weight(dt)
        grad_x_conv = (torch.matmul(gu_flat, wu) + torch.matmul(gg_flat, wg)).reshape(b_size, seq_len, d_b)

        grad_x_emb, grad_conv_w, grad_conv_b = _causal_depthwise_conv1d_backward(
            grad_x_conv, cache["full_x"], self.conv_w.weight(dt), valid_mask
        )

        # Embedding gradient accumulation via index_add_ (zero 3D tensor), strictly masking unseen bytes.
        grad_emb = torch.zeros((cfg.vocab_size, d_b), device=self.device, dtype=self.master_dtype, requires_grad=False)
        flat_ids = cache["byte_ids"].reshape(-1)
        flat_g_emb = clip_token_norm(grad_x_emb.reshape(-1, d_b), cfg.token_grad_clip).to(self.master_dtype)
        grad_emb.index_add_(0, flat_ids, flat_g_emb)
        grad_emb[PAD_ID].zero_()

        byte_seen = torch.zeros((cfg.vocab_size,), device=self.device, dtype=self.master_dtype, requires_grad=False)
        byte_seen.index_add_(0, flat_ids, v_flat.to(self.master_dtype))
        byte_seen[PAD_ID] = 0.0
        emb_row_gate = (byte_seen > 0.0).to(self.master_dtype).unsqueeze(-1)

        # Mean activity vectors (1D, zero 3D tensors, strictly masked to active non-pad positions).
        denom_tok = v_flat.to(dt).sum().clamp(min=1.0)
        act_x_conv = (x_flat.abs() * v_flat.to(dt).unsqueeze(-1)).sum(dim=0) / denom_tok
        act_conv_in = torch.ones((cfg.conv_kernel,), device=self.device, dtype=dt) * (
            (cache["x_conv"].abs() * valid_mask.to(dt).unsqueeze(-1)).sum() / (denom_tok * float(d_b))
        )
        act_emb = torch.ones((d_b,), device=self.device, dtype=dt)

        bb_gate = valid_mask.any().to(self.master_dtype) * update_gate.to(self.master_dtype)

        self.norm.spring_update(grad_norm_g, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=bb_gate)
        k_wu = self.W_u.spring_update(grad_Wu, act_x_conv, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=bb_gate)
        self.b_u.spring_update(grad_bu, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, k_cap=k_wu, plasticity_scale=plasticity_scale, update_gate=bb_gate)
        k_wg = self.W_g.spring_update(grad_Wg, act_x_conv, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=bb_gate)
        self.b_g.spring_update(grad_bg, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, k_cap=k_wg, plasticity_scale=plasticity_scale, update_gate=bb_gate)
        k_cw = self.conv_w.spring_update(grad_conv_w, act_conv_in, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=bb_gate)
        self.conv_b.spring_update(grad_conv_b, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, k_cap=k_cw, plasticity_scale=plasticity_scale, update_gate=bb_gate)
        self.emb.spring_update(
            grad_emb, act_emb, lr, e_norm_ema, cfg,
            alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=emb_row_gate * bb_gate,
        )
        self.emb.W[PAD_ID].zero_()
        self.emb.W0[PAD_ID].zero_()

    @torch.no_grad()
    def effective_stiffness(self) -> torch.Tensor:
        return (
            self.W_u.effective_stiffness()
            + self.W_g.effective_stiffness()
            + self.conv_w.effective_stiffness()
            + self.emb.effective_stiffness()
        ) * 0.25

    @torch.no_grad()
    def relax(self, eta_rel: float, gamma: float, steps: int = 1) -> None:
        for m in (self.emb, self.conv_w, self.W_u, self.W_g):
            m.relax(eta_rel, gamma, steps=steps)
        for v in (self.conv_b, self.b_u, self.b_g):
            v.relax(eta_rel, gamma, steps=steps)
        self.norm.relax(eta_rel, gamma, steps=steps)
        self.emb.W[PAD_ID].zero_()

    def memory_bytes(self) -> int:
        total = (
            self.emb.memory_bytes()
            + self.conv_w.memory_bytes()
            + self.conv_b.memory_bytes()
            + self.W_u.memory_bytes()
            + self.b_u.memory_bytes()
            + self.W_g.memory_bytes()
            + self.b_g.memory_bytes()
            + self.norm.memory_bytes()
        )
        total += int(self.conv_buf.nelement() * self.conv_buf.element_size())
        total += int(self.h_rec.nelement() * self.h_rec.element_size())
        return total

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        out.update(self.emb.state_dict_arrays(f"{prefix}emb_"))
        out.update(self.conv_w.state_dict_arrays(f"{prefix}convw_"))
        out.update(self.conv_b.state_dict_arrays(f"{prefix}convb_"))
        out.update(self.W_u.state_dict_arrays(f"{prefix}wu_"))
        out.update(self.b_u.state_dict_arrays(f"{prefix}bu_"))
        out.update(self.W_g.state_dict_arrays(f"{prefix}wg_"))
        out.update(self.b_g.state_dict_arrays(f"{prefix}bg_"))
        out.update(self.norm.state_dict_arrays(f"{prefix}norm_"))
        return out

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str) -> None:
        self.emb.load_state_arrays(arrays, f"{prefix}emb_")
        self.conv_w.load_state_arrays(arrays, f"{prefix}convw_")
        self.conv_b.load_state_arrays(arrays, f"{prefix}convb_")
        self.W_u.load_state_arrays(arrays, f"{prefix}wu_")
        self.b_u.load_state_arrays(arrays, f"{prefix}bu_")
        self.W_g.load_state_arrays(arrays, f"{prefix}wg_")
        self.b_g.load_state_arrays(arrays, f"{prefix}bg_")
        self.norm.load_state_arrays(arrays, f"{prefix}norm_")


class FastByteEncoder:
    """Strictly causal Predictive Surprise-Patching Encoder (`V = 260`, adaptive `float64` EMA entropy)."""

    @torch.no_grad()
    def __init__(
        self,
        cfg: SpringV6Config,
        sketch: FrozenByteNgramSketch,
        generator: torch.Generator,
        device: torch.device,
        master_dtype: torch.dtype,
    ) -> None:
        self.cfg: SpringV6Config = cfg
        self.sketch: FrozenByteNgramSketch = sketch
        self.device: torch.device = device
        self.master_dtype: torch.dtype = master_dtype

        self.backbone: _CausalByteBackbone = _CausalByteBackbone(cfg, generator, device, master_dtype)
        self.W_loc_proj: SpringMatrix = SpringMatrix(cfg.d_vocab_head, cfg.d_byte, device, master_dtype, generator=generator)
        self.b_loc_proj: SpringVector = SpringVector(cfg.d_vocab_head, device, master_dtype, init_val=0.0)
        self.W_loc_head: SpringMatrix = SpringMatrix(cfg.vocab_size, cfg.d_vocab_head, device, master_dtype, generator=generator)
        self.W_up: SpringMatrix = SpringMatrix(cfg.d_model, cfg.d_byte, device, master_dtype, generator=generator)
        self.b_up: SpringVector = SpringVector(cfg.d_model, device, master_dtype, init_val=0.0)

        # Adaptive float64 entropy EMA (persistent, zero-sync)
        init_h = math.log(float(cfg.vocab_size)) * 0.98
        self.ema_entropy_mean: torch.Tensor = torch.tensor(init_h, device=device, dtype=torch.float64, requires_grad=False)
        self.ema_entropy_var: torch.Tensor = torch.tensor(0.04, device=device, dtype=torch.float64, requires_grad=False)

        # Delimiter & newline lookup tensors on device (zero-sync)
        delim_mask = torch.zeros(cfg.vocab_size, device=device, dtype=torch.bool, requires_grad=False)
        for did in DELIMITER_BYTE_IDS:
            if did < cfg.vocab_size:
                delim_mask[did] = True
        self._delim_lookup: torch.Tensor = delim_mask
        self._newline_id: int = BYTE_OFFSET + ord("\n")

        # Streaming working memory (cleared on reset_state, excluded from checkpoints)
        self.patch_acc: torch.Tensor = torch.zeros((1, cfg.d_byte), device=device, dtype=cfg.torch_compute_dtype)
        self.patch_sketch_acc: torch.Tensor = torch.zeros((1, cfg.sketch_dim), device=device, dtype=cfg.torch_compute_dtype)
        self.patch_len: torch.Tensor = torch.zeros((1,), device=device, dtype=torch.long)
        self.prev_entropy: torch.Tensor = torch.full((1,), init_h, device=device, dtype=torch.float64)
        self.prev_was_delim: torch.Tensor = torch.zeros((1,), device=device, dtype=torch.bool)
        self.prev_byte_id: torch.Tensor = torch.full((1,), BOS_ID, device=device, dtype=torch.long)

    @property
    def num_params(self) -> int:
        return (
            self.backbone.num_params
            + self.W_loc_proj.num_params
            + self.b_loc_proj.num_params
            + self.W_loc_head.num_params
            + self.W_up.num_params
            + self.b_up.num_params
        )

    @torch.no_grad()
    def reset_state(self, batch_size: int, compute_dtype: torch.dtype) -> None:
        self.backbone.reset_state(batch_size, compute_dtype)
        self.patch_acc = torch.zeros((batch_size, self.cfg.d_byte), device=self.device, dtype=compute_dtype, requires_grad=False)
        self.patch_sketch_acc = torch.zeros(
            (batch_size, self.cfg.sketch_dim), device=self.device, dtype=compute_dtype, requires_grad=False
        )
        self.patch_len = torch.zeros((batch_size,), device=self.device, dtype=torch.long, requires_grad=False)
        self.prev_entropy = self.ema_entropy_mean.expand(batch_size).clone()
        self.prev_was_delim = torch.zeros((batch_size,), device=self.device, dtype=torch.bool, requires_grad=False)
        self.prev_byte_id = torch.full((batch_size,), BOS_ID, device=self.device, dtype=torch.long, requires_grad=False)

    @torch.no_grad()
    def forward(
        self,
        byte_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        compute_dtype: torch.dtype,
        mutate_state: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Strictly causal forward pass returning packed concept patches `(B, C_cap, d_model)` and metadata (0-sync)."""
        cfg = self.cfg
        b_size, seq_len = byte_ids.shape
        if self.patch_len.shape[0] != b_size or self.patch_acc.dtype != compute_dtype:
            self.reset_state(b_size, compute_dtype)

        h_norm, bb_cache = self.backbone.forward(byte_ids, pad_mask, compute_dtype, mutate_state=mutate_state)

        # Local next-byte predictor P_local(x_{t+1} | x_{<=t})
        w_lp = self.W_loc_proj.weight(compute_dtype)
        b_lp = self.b_loc_proj.value(compute_dtype)
        w_lh = self.W_loc_head.weight(compute_dtype)
        loc_pre = torch.matmul(h_norm, w_lp.T) + b_lp
        loc_act, loc_deriv = silu_forward_and_deriv(loc_pre)
        local_logits = torch.matmul(loc_act, w_lh.T)

        # Prior entropy H_t in float64
        loc_lp_f64 = torch.log_softmax(local_logits.to(torch.float64), dim=-1)
        entropies = -(torch.exp(loc_lp_f64) * loc_lp_f64).sum(dim=-1)  # (B, T) float64

        # Causal frozen byte n-gram sketch
        sketch_seq, next_prev_byte = self.sketch.compute_sequence(byte_ids, pad_mask, self.prev_byte_id)

        # Adaptive threshold theta = mu_H + kappa * sigma_H (constant within chunk -> bitwise causality & pad invariance)
        theta = self.ema_entropy_mean + cfg.entropy_kappa * torch.sqrt(self.ema_entropy_var.clamp(min=1e-6))

        is_delim_seq = self._delim_lookup.index_select(0, byte_ids.reshape(-1)).reshape(b_size, seq_len)

        if should_use_triton(cfg.use_triton, h_norm):
            (
                b_mask,
                closed_count,
                z_mean_seq,
                sk_mean_seq,
                l_close_seq,
                p_acc,
                s_acc,
                p_len,
                prev_ent,
                prev_del,
            ) = triton_surprise_patcher_fwd(
                entropies,
                byte_ids,
                pad_mask,
                is_delim_seq,
                h_norm,
                sketch_seq,
                theta,
                self.patch_acc,
                self.patch_sketch_acc,
                self.patch_len,
                self.prev_entropy,
                self.prev_was_delim,
                patch_l_min=cfg.patch_l_min,
                patch_l_max=cfg.patch_l_max,
                entropy_delta=cfg.entropy_delta,
                newline_id=self._newline_id,
            )
        else:
            p_acc = self.patch_acc
            s_acc = self.patch_sketch_acc
            p_len = self.patch_len
            prev_ent = self.prev_entropy
            prev_del = self.prev_was_delim

            b_mask = torch.zeros((b_size, seq_len), device=self.device, dtype=torch.bool, requires_grad=False)
            z_mean_seq = torch.zeros((b_size, seq_len, cfg.d_byte), device=self.device, dtype=compute_dtype, requires_grad=False)
            sk_mean_seq = torch.zeros((b_size, seq_len, cfg.sketch_dim), device=self.device, dtype=compute_dtype, requires_grad=False)
            l_close_seq = torch.ones((b_size, seq_len), device=self.device, dtype=compute_dtype, requires_grad=False)

            for t in range(seq_len):
                is_pad_t = pad_mask[:, t]
                not_pad_t = ~is_pad_t
                l_curr = torch.where(is_pad_t, p_len, p_len + 1)
                acc_curr = torch.where(is_pad_t.unsqueeze(-1), p_acc, p_acc + h_norm[:, t, :])
                sk_curr = torch.where(is_pad_t.unsqueeze(-1), s_acc, s_acc + sketch_seq[:, t, :])

                ent_t = entropies[:, t]
                surprised = (ent_t > theta) | ((ent_t - prev_ent) > cfg.entropy_delta)
                is_nl_t = byte_ids[:, t] == self._newline_id
                delim_min = max(3, cfg.patch_l_min)
                delim_close = (
                    (is_delim_seq[:, t] & (~prev_del) & (l_curr >= delim_min))
                    | (is_nl_t & (~prev_del) & (l_curr >= cfg.patch_l_min))
                )
                b_t = not_pad_t & (
                    ((l_curr >= cfg.patch_l_min) & surprised)
                    | delim_close
                    | (l_curr >= cfg.patch_l_max)
                )

                denom = l_curr.clamp(min=1).to(compute_dtype).unsqueeze(-1)
                z_mean_seq[:, t, :] = acc_curr / denom
                sk_mean_seq[:, t, :] = sk_curr / denom
                l_close_seq[:, t] = l_curr.clamp(min=1).to(compute_dtype)
                b_mask[:, t] = b_t

                p_len = torch.where(b_t, 0, l_curr)
                p_acc = torch.where(b_t.unsqueeze(-1), 0.0, acc_curr)
                s_acc = torch.where(b_t.unsqueeze(-1), 0.0, sk_curr)
                prev_ent = torch.where(is_pad_t, prev_ent, ent_t)
                prev_del = torch.where(is_pad_t, prev_del, is_delim_seq[:, t])
            closed_count = torch.cumsum(b_mask.to(torch.long), dim=1)  # (B, T) in [0, C_cap]

        if mutate_state:
            self.patch_acc = p_acc
            self.patch_sketch_acc = s_acc
            self.patch_len = p_len
            self.prev_entropy = prev_ent
            self.prev_was_delim = prev_del
            self.prev_byte_id = next_prev_byte

        # Zero-sync deterministic scatter-pack; exact worst-case bound since every boundary requires l_curr >= patch_l_min
        c_cap = max(1, 1 + (seq_len - 1) // cfg.patch_l_min)
        slot_idx = (closed_count - 1).clamp(0, c_cap - 1)
        b_valid_slot = b_mask & (closed_count <= c_cap)

        w_up = self.W_up.weight(compute_dtype)
        b_up = self.b_up.value(compute_dtype)
        z_cand = torch.matmul(z_mean_seq, w_up.T) + b_up  # (B, T, d_model)

        z_masked = torch.where(b_valid_slot.unsqueeze(-1), z_cand, 0.0)
        z_patches = torch.zeros((b_size, c_cap, cfg.d_model), device=self.device, dtype=compute_dtype, requires_grad=False)
        z_patches.scatter_add_(1, slot_idx.unsqueeze(-1).expand(-1, -1, cfg.d_model), z_masked)

        sk_norm, _ = l2_normalize_with_radius(sk_mean_seq, cfg.l2_norm_eps)
        sk_masked = torch.where(b_valid_slot.unsqueeze(-1), sk_norm, 0.0)
        sketch_patches = torch.zeros(
            (b_size, c_cap, cfg.sketch_dim), device=self.device, dtype=compute_dtype, requires_grad=False
        )
        sketch_patches.scatter_add_(1, slot_idx.unsqueeze(-1).expand(-1, -1, cfg.sketch_dim), sk_masked)

        total_closed = closed_count[:, -1:].clamp(0, c_cap)
        patch_valid = torch.arange(c_cap, device=self.device, dtype=torch.long).unsqueeze(0) < total_closed

        return {
            "z_patches": z_patches,
            "sketch_patches": sketch_patches,
            "patch_valid": patch_valid,
            "b_mask": b_valid_slot,
            "closed_count": closed_count.clamp(0, c_cap),
            "slot_idx": slot_idx,
            "local_logits": local_logits,
            "local_log_probs_f64": loc_lp_f64,
            "entropies": entropies,
            "h_norm": h_norm,
            "loc_act": loc_act,
            "loc_deriv": loc_deriv,
            "z_mean_seq": z_mean_seq,
            "l_close_seq": l_close_seq,
            "bb_byte_ids": bb_cache["byte_ids"],
            "bb_valid_mask": bb_cache["valid_mask"],
            "bb_full_x": bb_cache["full_x"],
            "bb_x_conv": bb_cache["x_conv"],
            "bb_u_all": bb_cache["u_all"],
            "bb_a_all": bb_cache["a_all"],
            "bb_h_prev_seq": bb_cache["h_prev_seq"],
            "bb_h_seq": bb_cache["h_seq"],
            "bb_r_norm": bb_cache["r_norm"],
        }

    @torch.no_grad()
    def update_entropy_ema(self, entropies: torch.Tensor, active_mask: torch.Tensor) -> None:
        """Update persistent `float64` entropy EMA `(mu_H, var_H)` strictly on non-pad bytes (zero-sync)."""
        af = active_mask.to(torch.float64)
        cnt = af.sum()
        has_any = (cnt > 0.0).to(torch.float64)
        mean_h = (entropies * af).sum() / cnt.clamp(min=1.0)
        var_h = (((entropies - mean_h) ** 2) * af).sum() / cnt.clamp(min=1.0)
        rho = self.cfg.entropy_ema_rho
        self.ema_entropy_mean = self.ema_entropy_mean + has_any * rho * (mean_h - self.ema_entropy_mean)
        self.ema_entropy_var = self.ema_entropy_var + has_any * rho * (var_h.clamp(min=1e-4) - self.ema_entropy_var)

    @torch.no_grad()
    def backward_and_update(
        self,
        enc_out: dict[str, torch.Tensor],
        target_ids: torch.Tensor,
        target_active: torch.Tensor,
        grad_z_patches: torch.Tensor,
        lr: float | torch.Tensor,
        e_norm_ema: torch.Tensor,
        alpha_k_scale: float,
        plasticity_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Dual local supervision (Section 2.3): Local Byte CE + Layer-0 Trunk error at patch boundaries (0-sync).

        Returns 0-D `float64` local CE loss.
        """
        cfg = self.cfg
        local_logits = enc_out["local_logits"]
        dt = local_logits.dtype
        b_size, seq_len, vocab_size = local_logits.shape

        # 1. Local Byte CE gradient (prevents representation collapse and calibrates entropy patching)
        lp_f64 = enc_out["local_log_probs_f64"]
        safe_tgt = torch.where(target_active, target_ids, 0)
        nll = -lp_f64.gather(2, safe_tgt.unsqueeze(-1)).squeeze(-1)
        act_f64 = target_active.to(torch.float64)
        act_cnt = act_f64.sum().clamp(min=1.0)
        local_ce = (nll * act_f64).sum() / act_cnt

        probs = torch.exp(lp_f64).to(dt)
        y_oh = torch.zeros_like(probs)
        y_oh.scatter_(2, safe_tgt.unsqueeze(-1), 1.0)
        scale_inv = (1.0 / act_cnt).to(dt)
        grad_loc_logits = (probs - y_oh) * target_active.to(dt).unsqueeze(-1) * scale_inv

        g_ll_flat = clip_token_norm(grad_loc_logits.reshape(-1, vocab_size), cfg.token_grad_clip)
        loc_act_flat = enc_out["loc_act"].reshape(-1, cfg.d_vocab_head)
        grad_W_lh = torch.matmul(g_ll_flat.T, loc_act_flat)
        grad_loc_act = torch.matmul(g_ll_flat, self.W_loc_head.weight(dt)).reshape(b_size, seq_len, cfg.d_vocab_head)
        grad_loc_pre = grad_loc_act * enc_out["loc_deriv"]

        g_lp_flat = clip_token_norm(grad_loc_pre.reshape(-1, cfg.d_vocab_head), cfg.token_grad_clip)
        h_norm_flat = enc_out["h_norm"].reshape(-1, cfg.d_byte)
        grad_W_lp = torch.matmul(g_lp_flat.T, h_norm_flat)
        grad_b_lp = g_lp_flat.sum(dim=0)
        grad_h_local = torch.matmul(g_lp_flat, self.W_loc_proj.weight(dt)).reshape(b_size, seq_len, cfg.d_byte)

        # 2. Layer-0 Trunk error mapped back to patch boundary bytes
        b_mask = enc_out["b_mask"]
        slot_idx = enc_out["slot_idx"]
        gz_at_bytes = grad_z_patches.gather(1, slot_idx.unsqueeze(-1).expand(-1, -1, cfg.d_model))
        gz_at_bytes = torch.where(b_mask.unsqueeze(-1), gz_at_bytes, 0.0)

        gz_flat = clip_token_norm(gz_at_bytes.reshape(-1, cfg.d_model), cfg.token_grad_clip)
        zm_flat = enc_out["z_mean_seq"].reshape(-1, cfg.d_byte)
        grad_W_up = torch.matmul(gz_flat.T, zm_flat)
        grad_b_up = gz_flat.sum(dim=0)
        grad_h_trunk = torch.matmul(gz_flat, self.W_up.weight(dt)).reshape(b_size, seq_len, cfg.d_byte)
        grad_h_trunk = grad_h_trunk / enc_out["l_close_seq"].unsqueeze(-1)

        # Combine both local signals into byte backbone
        grad_h_total = grad_h_local + grad_h_trunk

        # Spring updates for encoder heads & upward projection (strictly masked against <PAD> bias leak)
        ta_flat = target_active.reshape(-1, 1).to(dt)
        act_loc_act = (loc_act_flat.abs() * ta_flat).sum(dim=0) / act_cnt.to(dt)
        act_h = (h_norm_flat.abs() * ta_flat).sum(dim=0) / act_cnt.to(dt)
        patch_cnt = b_mask.to(dt).sum().clamp(min=1.0)
        act_zm = (zm_flat.abs() * b_mask.reshape(-1, 1).to(dt)).sum(dim=0) / patch_cnt

        # Only stiffen vocab output rows for bytes actually observed as positive targets (never freeze unseen bytes!)
        tgt_seen_enc = torch.zeros((cfg.vocab_size,), device=self.device, dtype=self.master_dtype, requires_grad=False)
        tgt_seen_enc.scatter_add_(0, safe_tgt.reshape(-1), target_active.reshape(-1).to(self.master_dtype))
        tgt_k_gate_enc = (tgt_seen_enc > 0.0).to(self.master_dtype).unsqueeze(-1)

        has_active = target_active.any().to(self.master_dtype)
        has_patches = b_mask.any().to(self.master_dtype)

        self.W_loc_head.spring_update(
            grad_W_lh, act_loc_act, lr, e_norm_ema, cfg,
            alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale,
            update_gate=has_active, k_update_gate=tgt_k_gate_enc,
        )
        k_lp = self.W_loc_proj.spring_update(grad_W_lp, act_h, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_active)
        self.b_loc_proj.spring_update(grad_b_lp, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, k_cap=k_lp, plasticity_scale=plasticity_scale, update_gate=has_active)
        k_up = self.W_up.spring_update(grad_W_up, act_zm, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_patches)
        self.b_up.spring_update(grad_b_up, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, k_cap=k_up, plasticity_scale=plasticity_scale, update_gate=has_patches)

        bb_cache = {
            "byte_ids": enc_out["bb_byte_ids"],
            "valid_mask": enc_out["bb_valid_mask"],
            "full_x": enc_out["bb_full_x"],
            "x_conv": enc_out["bb_x_conv"],
            "u_all": enc_out["bb_u_all"],
            "a_all": enc_out["bb_a_all"],
            "h_prev_seq": enc_out["bb_h_prev_seq"],
            "h_seq": enc_out["bb_h_seq"],
            "r_norm": enc_out["bb_r_norm"],
        }
        self.backbone.backward_and_update(
            grad_h_total, bb_cache, lr, e_norm_ema, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale,
            update_gate=torch.maximum(has_active, has_patches),
        )
        return local_ce

    @torch.no_grad()
    def effective_stiffness(self) -> torch.Tensor:
        return (
            self.backbone.effective_stiffness()
            + self.W_up.effective_stiffness()
            + self.W_loc_proj.effective_stiffness()
            + self.W_loc_head.effective_stiffness()
        ) * 0.25

    @torch.no_grad()
    def relax(self, eta_rel: float, gamma: float, steps: int = 1) -> None:
        self.backbone.relax(eta_rel, gamma, steps=steps)
        for m in (self.W_loc_proj, self.W_loc_head, self.W_up):
            m.relax(eta_rel, gamma, steps=steps)
        for v in (self.b_loc_proj, self.b_up):
            v.relax(eta_rel, gamma, steps=steps)

    def memory_bytes(self) -> int:
        total = (
            self.backbone.memory_bytes()
            + self.W_loc_proj.memory_bytes()
            + self.b_loc_proj.memory_bytes()
            + self.W_loc_head.memory_bytes()
            + self.W_up.memory_bytes()
            + self.b_up.memory_bytes()
        )
        for t in (
            self.ema_entropy_mean, self.ema_entropy_var, self._delim_lookup,
            self.patch_acc, self.patch_sketch_acc, self.patch_len,
            self.prev_entropy, self.prev_was_delim, self.prev_byte_id,
        ):
            total += int(t.nelement() * t.element_size())
        return total

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        out = self.backbone.state_dict_arrays(f"{prefix}bb_")
        out.update(self.W_loc_proj.state_dict_arrays(f"{prefix}wlp_"))
        out.update(self.b_loc_proj.state_dict_arrays(f"{prefix}blp_"))
        out.update(self.W_loc_head.state_dict_arrays(f"{prefix}wlh_"))
        out.update(self.W_up.state_dict_arrays(f"{prefix}wup_"))
        out.update(self.b_up.state_dict_arrays(f"{prefix}bup_"))
        out[f"{prefix}ema_entropy_mean"] = self.ema_entropy_mean
        out[f"{prefix}ema_entropy_var"] = self.ema_entropy_var
        return out

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str) -> None:
        self.backbone.load_state_arrays(arrays, f"{prefix}bb_")
        self.W_loc_proj.load_state_arrays(arrays, f"{prefix}wlp_")
        self.b_loc_proj.load_state_arrays(arrays, f"{prefix}blp_")
        self.W_loc_head.load_state_arrays(arrays, f"{prefix}wlh_")
        self.W_up.load_state_arrays(arrays, f"{prefix}wup_")
        self.b_up.load_state_arrays(arrays, f"{prefix}bup_")
        self.ema_entropy_mean = arrays[f"{prefix}ema_entropy_mean"].to(device=self.device, dtype=torch.float64)
        self.ema_entropy_var = arrays[f"{prefix}ema_entropy_var"].to(device=self.device, dtype=torch.float64)


class FastByteDecoder:
    """Strictly causal Byte Decoder fusing local byte state with top-down Trunk concept `c_hat_{m(t)}` -> Softmax(260)."""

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

        self.backbone: _CausalByteBackbone = _CausalByteBackbone(cfg, generator, device, master_dtype)
        # Opt-in Level 7B Hourglass v2: single local gated residual MLP block in FastByteDecoder
        self.v2_W_c_in: SpringMatrix | None = None
        self.v2_norm: RMSNorm | None = None
        self.v2_W_val: SpringMatrix | None = None
        self.v2_b_val: SpringVector | None = None
        self.v2_W_gate: SpringMatrix | None = None
        self.v2_b_gate: SpringVector | None = None
        self.v2_W_proj: SpringMatrix | None = None
        self.v2_b_proj: SpringVector | None = None
        if cfg.hourglass_v2:
            d_dec_mlp = 2 * cfg.d_byte
            self.v2_W_c_in = SpringMatrix(cfg.d_byte, cfg.d_model, device, master_dtype, generator=generator)
            self.v2_norm = RMSNorm(cfg.d_byte, cfg.rmsnorm_eps, device, master_dtype)
            self.v2_W_val = SpringMatrix(d_dec_mlp, cfg.d_byte, device, master_dtype, generator=generator)
            self.v2_b_val = SpringVector(d_dec_mlp, device, master_dtype, init_val=0.0)
            self.v2_W_gate = SpringMatrix(d_dec_mlp, cfg.d_byte, device, master_dtype, generator=generator)
            self.v2_b_gate = SpringVector(d_dec_mlp, device, master_dtype, init_val=0.0)
            self.v2_W_proj = SpringMatrix(
                cfg.d_byte,
                d_dec_mlp,
                device,
                master_dtype,
                generator=generator,
                init_std=1.0 / math.sqrt(float(d_dec_mlp)),
            )
            self.v2_b_proj = SpringVector(cfg.d_byte, device, master_dtype, init_val=0.0)
        self.W_x: SpringMatrix = SpringMatrix(cfg.d_vocab_head, cfg.d_byte, device, master_dtype, generator=generator)
        self.W_c: SpringMatrix = SpringMatrix(cfg.d_vocab_head, cfg.d_model, device, master_dtype, generator=generator)
        self.b_u: SpringVector = SpringVector(cfg.d_vocab_head, device, master_dtype, init_val=0.0)
        self.norm_u: RMSNorm = RMSNorm(cfg.d_vocab_head, cfg.rmsnorm_eps, device, master_dtype)
        self.W_out: SpringMatrix = SpringMatrix(cfg.vocab_size, cfg.d_vocab_head, device, master_dtype, generator=generator)

    @property
    def vocab_head_params(self) -> int:
        return self.W_out.num_params

    @property
    def num_params(self) -> int:
        total = (
            self.backbone.num_params
            + self.W_x.num_params
            + self.W_c.num_params
            + self.b_u.num_params
            + self.norm_u.num_params
            + self.W_out.num_params
        )
        if self.cfg.hourglass_v2:
            assert (
                self.v2_W_c_in is not None
                and self.v2_norm is not None
                and self.v2_W_val is not None
                and self.v2_b_val is not None
                and self.v2_W_gate is not None
                and self.v2_b_gate is not None
                and self.v2_W_proj is not None
                and self.v2_b_proj is not None
            )
            total += (
                self.v2_W_c_in.num_params
                + self.v2_norm.num_params
                + self.v2_W_val.num_params
                + self.v2_b_val.num_params
                + self.v2_W_gate.num_params
                + self.v2_b_gate.num_params
                + self.v2_W_proj.num_params
                + self.v2_b_proj.num_params
            )
        return total

    @torch.no_grad()
    def reset_state(self, batch_size: int, compute_dtype: torch.dtype) -> None:
        self.backbone.reset_state(batch_size, compute_dtype)

    @torch.no_grad()
    def forward(
        self,
        byte_ids: torch.Tensor,
        c_dec: torch.Tensor,
        pad_mask: torch.Tensor,
        compute_dtype: torch.dtype,
        mutate_state: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Fuse `h_t^dec` and top-down `c_dec` via `u_t^dec = W_x h_t^dec + W_c c_dec + b_u` -> Softmax(260) logits."""
        h_bb, bb_cache = self.backbone.forward(byte_ids, pad_mask, compute_dtype, mutate_state=mutate_state)
        v2_cache: dict[str, torch.Tensor] = {}
        if self.cfg.hourglass_v2:
            assert (
                self.v2_W_c_in is not None
                and self.v2_norm is not None
                and self.v2_W_val is not None
                and self.v2_b_val is not None
                and self.v2_W_gate is not None
                and self.v2_b_gate is not None
                and self.v2_W_proj is not None
                and self.v2_b_proj is not None
            )
            c_in = torch.matmul(c_dec, self.v2_W_c_in.weight(compute_dtype).T)
            h_fused = torch.where(pad_mask.unsqueeze(-1), 0.0, h_bb + c_in)
            h_n, r_v2 = self.v2_norm.forward(h_fused)
            v_lin = torch.matmul(h_n, self.v2_W_val.weight(compute_dtype).T) + self.v2_b_val.value(compute_dtype)
            g_lin = torch.matmul(h_n, self.v2_W_gate.weight(compute_dtype).T) + self.v2_b_gate.value(compute_dtype)
            g_act, g_deriv = silu_forward_and_deriv(g_lin)
            mlp_hid = g_act * v_lin
            mlp_out = torch.matmul(mlp_hid, self.v2_W_proj.weight(compute_dtype).T) + self.v2_b_proj.value(compute_dtype)
            h_dec = torch.where(pad_mask.unsqueeze(-1), 0.0, h_fused + mlp_out)
            v2_cache = {
                "v2_h_fused": h_fused,
                "v2_h_n": h_n,
                "v2_r": r_v2,
                "v2_v_lin": v_lin,
                "v2_g_act": g_act,
                "v2_g_deriv": g_deriv,
                "v2_mlp_hid": mlp_hid,
            }
        else:
            h_dec = h_bb

        wx = self.W_x.weight(compute_dtype)
        wc = self.W_c.weight(compute_dtype)
        bu = self.b_u.value(compute_dtype)
        w_out = self.W_out.weight(compute_dtype)

        u_pre = torch.matmul(h_dec, wx.T) + torch.matmul(c_dec, wc.T) + bu
        u_act, u_deriv = silu_forward_and_deriv(u_pre)
        u_norm, r_u = self.norm_u.forward(u_act)
        logits = torch.matmul(u_norm, w_out.T)

        cache: dict[str, torch.Tensor] = {
            "h_dec": h_dec,
            "c_dec": c_dec,
            "u_act": u_act,
            "u_deriv": u_deriv,
            "u_norm": u_norm,
            "r_u": r_u,
            "bb_byte_ids": bb_cache["byte_ids"],
            "bb_valid_mask": bb_cache["valid_mask"],
            "bb_full_x": bb_cache["full_x"],
            "bb_x_conv": bb_cache["x_conv"],
            "bb_u_all": bb_cache["u_all"],
            "bb_a_all": bb_cache["a_all"],
            "bb_h_prev_seq": bb_cache["h_prev_seq"],
            "bb_h_seq": bb_cache["h_seq"],
            "bb_r_norm": bb_cache["r_norm"],
        }
        cache.update(v2_cache)
        return logits, cache

    @torch.no_grad()
    def backward_and_update(
        self,
        grad_logits: torch.Tensor,
        cache: dict[str, torch.Tensor],
        target_active: torch.Tensor,
        lr: float | torch.Tensor,
        e_norm_ema: torch.Tensor,
        alpha_k_scale: float,
        plasticity_scale: torch.Tensor | None,
        target_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact local decoder backward & spring update; returns `grad_c_dec` `(B, T, d_model)` (zero-sync)."""
        cfg = self.cfg
        dt = grad_logits.dtype
        b_size, seq_len, vocab_size = grad_logits.shape

        gl_flat = clip_token_norm(grad_logits.reshape(-1, vocab_size), cfg.token_grad_clip)
        un_flat = cache["u_norm"].reshape(-1, cfg.d_vocab_head)
        grad_W_out = torch.matmul(gl_flat.T, un_flat)
        grad_u_norm = torch.matmul(gl_flat, self.W_out.weight(dt)).reshape(b_size, seq_len, cfg.d_vocab_head)

        grad_u_act, grad_norm_u_g = self.norm_u.backward_local(
            cache["u_act"], cache["r_u"], grad_u_norm, valid_mask=target_active
        )
        grad_u_pre = grad_u_act * cache["u_deriv"]
        gu_flat = clip_token_norm(grad_u_pre.reshape(-1, cfg.d_vocab_head), cfg.token_grad_clip)

        h_flat = cache["h_dec"].reshape(-1, cfg.d_byte)
        c_flat = cache["c_dec"].reshape(-1, cfg.d_model)
        grad_W_x = torch.matmul(gu_flat.T, h_flat)
        grad_W_c = torch.matmul(gu_flat.T, c_flat)
        grad_b_u = gu_flat.sum(dim=0)

        grad_h_dec = torch.matmul(gu_flat, self.W_x.weight(dt)).reshape(b_size, seq_len, cfg.d_byte)
        grad_c_dec = torch.matmul(gu_flat, self.W_c.weight(dt)).reshape(b_size, seq_len, cfg.d_model)
        grad_c_dec = torch.where(target_active.unsqueeze(-1), grad_c_dec, 0.0)

        act_cnt = target_active.to(dt).sum().clamp(min=1.0)
        ta_flat = target_active.reshape(-1, 1).to(dt)
        act_un = (un_flat.abs() * ta_flat).sum(dim=0) / act_cnt
        act_h = (h_flat.abs() * ta_flat).sum(dim=0) / act_cnt
        act_c = (c_flat.abs() * ta_flat).sum(dim=0) / act_cnt

        tgt_k_gate_dec: torch.Tensor | None = None
        if target_ids is not None:
            safe_dec_tgt = torch.where(target_active, target_ids, 0)
            tgt_seen_dec = torch.zeros((cfg.vocab_size,), device=self.device, dtype=self.master_dtype, requires_grad=False)
            tgt_seen_dec.scatter_add_(0, safe_dec_tgt.reshape(-1), target_active.reshape(-1).to(self.master_dtype))
            tgt_k_gate_dec = (tgt_seen_dec > 0.0).to(self.master_dtype).unsqueeze(-1)

        has_active = target_active.any().to(self.master_dtype)
        self.W_out.spring_update(
            grad_W_out, act_un, lr, e_norm_ema, cfg,
            alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale,
            update_gate=has_active, k_update_gate=tgt_k_gate_dec,
        )
        self.norm_u.spring_update(grad_norm_u_g, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_active)
        k_wx = self.W_x.spring_update(grad_W_x, act_h, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_active)
        self.W_c.spring_update(grad_W_c, act_c, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_active)
        self.b_u.spring_update(grad_b_u, lr, e_norm_ema, cfg, alpha_k_scale=alpha_k_scale, k_cap=k_wx, plasticity_scale=plasticity_scale, update_gate=has_active)

        grad_h_bb = grad_h_dec
        if cfg.hourglass_v2:
            assert (
                self.v2_W_c_in is not None
                and self.v2_norm is not None
                and self.v2_W_val is not None
                and self.v2_b_val is not None
                and self.v2_W_gate is not None
                and self.v2_b_gate is not None
                and self.v2_W_proj is not None
                and self.v2_b_proj is not None
            )
            d_dec_mlp = 2 * cfg.d_byte
            h_fused = cache["v2_h_fused"]
            h_n = cache["v2_h_n"]
            r_v2 = cache["v2_r"]
            v_lin = cache["v2_v_lin"]
            g_act = cache["v2_g_act"]
            g_deriv = cache["v2_g_deriv"]
            mlp_hid = cache["v2_mlp_hid"]

            grad_h_out = torch.where(target_active.unsqueeze(-1), grad_h_dec, 0.0)
            gp_flat = clip_token_norm(grad_h_out.reshape(-1, cfg.d_byte), cfg.token_grad_clip)
            mh_flat = mlp_hid.reshape(-1, d_dec_mlp)
            grad_v2_W_proj = torch.matmul(gp_flat.T, mh_flat)
            grad_v2_b_proj = gp_flat.sum(dim=0)
            grad_mlp_hid = torch.matmul(gp_flat, self.v2_W_proj.weight(dt)).reshape(b_size, seq_len, d_dec_mlp)

            grad_v_lin = clip_token_norm((grad_mlp_hid * g_act).reshape(-1, d_dec_mlp), cfg.token_grad_clip)
            grad_g_lin = clip_token_norm(
                (grad_mlp_hid * v_lin * g_deriv).reshape(-1, d_dec_mlp), cfg.token_grad_clip
            )
            hn_flat = h_n.reshape(-1, cfg.d_byte)
            grad_v2_W_val = torch.matmul(grad_v_lin.T, hn_flat)
            grad_v2_b_val = grad_v_lin.sum(dim=0)
            grad_v2_W_gate = torch.matmul(grad_g_lin.T, hn_flat)
            grad_v2_b_gate = grad_g_lin.sum(dim=0)
            grad_h_n = (
                torch.matmul(grad_v_lin, self.v2_W_val.weight(dt))
                + torch.matmul(grad_g_lin, self.v2_W_gate.weight(dt))
            ).reshape(b_size, seq_len, cfg.d_byte)

            grad_h_branch, grad_v2_norm_g = self.v2_norm.backward_local(
                h_fused, r_v2, grad_h_n, valid_mask=target_active
            )
            grad_h_fused = torch.where(target_active.unsqueeze(-1), grad_h_out + grad_h_branch, 0.0)
            gf_flat = clip_token_norm(grad_h_fused.reshape(-1, cfg.d_byte), cfg.token_grad_clip)
            grad_v2_W_c_in = torch.matmul(gf_flat.T, c_flat)
            grad_c_in = torch.matmul(gf_flat, self.v2_W_c_in.weight(dt)).reshape(b_size, seq_len, cfg.d_model)
            grad_c_dec = torch.where(target_active.unsqueeze(-1), grad_c_dec + grad_c_in, 0.0)
            grad_h_bb = grad_h_fused

            act_mlp_hid = (mh_flat.abs() * ta_flat).sum(dim=0) / act_cnt
            act_h_n = (hn_flat.abs() * ta_flat).sum(dim=0) / act_cnt

            k_wp = self.v2_W_proj.spring_update(
                grad_v2_W_proj, act_mlp_hid, lr, e_norm_ema, cfg,
                alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_active,
            )
            self.v2_b_proj.spring_update(
                grad_v2_b_proj, lr, e_norm_ema, cfg,
                alpha_k_scale=alpha_k_scale, k_cap=k_wp, plasticity_scale=plasticity_scale, update_gate=has_active,
            )
            k_wv = self.v2_W_val.spring_update(
                grad_v2_W_val, act_h_n, lr, e_norm_ema, cfg,
                alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_active,
            )
            self.v2_b_val.spring_update(
                grad_v2_b_val, lr, e_norm_ema, cfg,
                alpha_k_scale=alpha_k_scale, k_cap=k_wv, plasticity_scale=plasticity_scale, update_gate=has_active,
            )
            k_wg = self.v2_W_gate.spring_update(
                grad_v2_W_gate, act_h_n, lr, e_norm_ema, cfg,
                alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_active,
            )
            self.v2_b_gate.spring_update(
                grad_v2_b_gate, lr, e_norm_ema, cfg,
                alpha_k_scale=alpha_k_scale, k_cap=k_wg, plasticity_scale=plasticity_scale, update_gate=has_active,
            )
            self.v2_norm.spring_update(
                grad_v2_norm_g, lr, e_norm_ema, cfg,
                alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_active,
            )
            self.v2_W_c_in.spring_update(
                grad_v2_W_c_in, act_c, lr, e_norm_ema, cfg,
                alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_active,
            )

        bb_cache = {
            "byte_ids": cache["bb_byte_ids"],
            "valid_mask": cache["bb_valid_mask"],
            "full_x": cache["bb_full_x"],
            "x_conv": cache["bb_x_conv"],
            "u_all": cache["bb_u_all"],
            "a_all": cache["bb_a_all"],
            "h_prev_seq": cache["bb_h_prev_seq"],
            "h_seq": cache["bb_h_seq"],
            "r_norm": cache["bb_r_norm"],
        }
        self.backbone.backward_and_update(
            grad_h_bb, bb_cache, lr, e_norm_ema, alpha_k_scale=alpha_k_scale, plasticity_scale=plasticity_scale, update_gate=has_active
        )
        return grad_c_dec

    @torch.no_grad()
    def effective_stiffness(self) -> torch.Tensor:
        k_sum = (
            self.backbone.effective_stiffness()
            + self.W_x.effective_stiffness()
            + self.W_c.effective_stiffness()
            + self.W_out.effective_stiffness()
        )
        if self.cfg.hourglass_v2:
            assert (
                self.v2_W_c_in is not None
                and self.v2_W_val is not None
                and self.v2_W_gate is not None
                and self.v2_W_proj is not None
            )
            k_sum = (
                k_sum
                + self.v2_W_c_in.effective_stiffness()
                + self.v2_W_val.effective_stiffness()
                + self.v2_W_gate.effective_stiffness()
                + self.v2_W_proj.effective_stiffness()
            )
            return k_sum * 0.125
        return k_sum * 0.25

    @torch.no_grad()
    def relax(self, eta_rel: float, gamma: float, steps: int = 1) -> None:
        self.backbone.relax(eta_rel, gamma, steps=steps)
        if self.cfg.hourglass_v2:
            assert (
                self.v2_W_c_in is not None
                and self.v2_norm is not None
                and self.v2_W_val is not None
                and self.v2_b_val is not None
                and self.v2_W_gate is not None
                and self.v2_b_gate is not None
                and self.v2_W_proj is not None
                and self.v2_b_proj is not None
            )
            for obj in (
                self.v2_W_c_in,
                self.v2_norm,
                self.v2_W_val,
                self.v2_b_val,
                self.v2_W_gate,
                self.v2_b_gate,
                self.v2_W_proj,
                self.v2_b_proj,
            ):
                obj.relax(eta_rel, gamma, steps=steps)
        for m in (self.W_x, self.W_c, self.W_out):
            m.relax(eta_rel, gamma, steps=steps)
        self.b_u.relax(eta_rel, gamma, steps=steps)
        self.norm_u.relax(eta_rel, gamma, steps=steps)

    def memory_bytes(self) -> int:
        total = (
            self.backbone.memory_bytes()
            + self.W_x.memory_bytes()
            + self.W_c.memory_bytes()
            + self.b_u.memory_bytes()
            + self.norm_u.memory_bytes()
            + self.W_out.memory_bytes()
        )
        if self.cfg.hourglass_v2:
            assert (
                self.v2_W_c_in is not None
                and self.v2_norm is not None
                and self.v2_W_val is not None
                and self.v2_b_val is not None
                and self.v2_W_gate is not None
                and self.v2_b_gate is not None
                and self.v2_W_proj is not None
                and self.v2_b_proj is not None
            )
            total += (
                self.v2_W_c_in.memory_bytes()
                + self.v2_norm.memory_bytes()
                + self.v2_W_val.memory_bytes()
                + self.v2_b_val.memory_bytes()
                + self.v2_W_gate.memory_bytes()
                + self.v2_b_gate.memory_bytes()
                + self.v2_W_proj.memory_bytes()
                + self.v2_b_proj.memory_bytes()
            )
        return total

    def state_dict_arrays(self, prefix: str) -> dict[str, torch.Tensor]:
        out = self.backbone.state_dict_arrays(f"{prefix}bb_")
        if self.cfg.hourglass_v2:
            assert (
                self.v2_W_c_in is not None
                and self.v2_norm is not None
                and self.v2_W_val is not None
                and self.v2_b_val is not None
                and self.v2_W_gate is not None
                and self.v2_b_gate is not None
                and self.v2_W_proj is not None
                and self.v2_b_proj is not None
            )
            out.update(self.v2_W_c_in.state_dict_arrays(f"{prefix}v2_wcin_"))
            out.update(self.v2_norm.state_dict_arrays(f"{prefix}v2_norm_"))
            out.update(self.v2_W_val.state_dict_arrays(f"{prefix}v2_wval_"))
            out.update(self.v2_b_val.state_dict_arrays(f"{prefix}v2_bval_"))
            out.update(self.v2_W_gate.state_dict_arrays(f"{prefix}v2_wgate_"))
            out.update(self.v2_b_gate.state_dict_arrays(f"{prefix}v2_bgate_"))
            out.update(self.v2_W_proj.state_dict_arrays(f"{prefix}v2_wproj_"))
            out.update(self.v2_b_proj.state_dict_arrays(f"{prefix}v2_bproj_"))
        out.update(self.W_x.state_dict_arrays(f"{prefix}wx_"))
        out.update(self.W_c.state_dict_arrays(f"{prefix}wc_"))
        out.update(self.b_u.state_dict_arrays(f"{prefix}bu_"))
        out.update(self.norm_u.state_dict_arrays(f"{prefix}normu_"))
        out.update(self.W_out.state_dict_arrays(f"{prefix}wout_"))
        return out

    @torch.no_grad()
    def load_state_arrays(self, arrays: dict[str, torch.Tensor], prefix: str) -> None:
        self.backbone.load_state_arrays(arrays, f"{prefix}bb_")
        if self.cfg.hourglass_v2:
            assert (
                self.v2_W_c_in is not None
                and self.v2_norm is not None
                and self.v2_W_val is not None
                and self.v2_b_val is not None
                and self.v2_W_gate is not None
                and self.v2_b_gate is not None
                and self.v2_W_proj is not None
                and self.v2_b_proj is not None
            )
            self.v2_W_c_in.load_state_arrays(arrays, f"{prefix}v2_wcin_")
            self.v2_norm.load_state_arrays(arrays, f"{prefix}v2_norm_")
            self.v2_W_val.load_state_arrays(arrays, f"{prefix}v2_wval_")
            self.v2_b_val.load_state_arrays(arrays, f"{prefix}v2_bval_")
            self.v2_W_gate.load_state_arrays(arrays, f"{prefix}v2_wgate_")
            self.v2_b_gate.load_state_arrays(arrays, f"{prefix}v2_bgate_")
            self.v2_W_proj.load_state_arrays(arrays, f"{prefix}v2_wproj_")
            self.v2_b_proj.load_state_arrays(arrays, f"{prefix}v2_bproj_")
        self.W_x.load_state_arrays(arrays, f"{prefix}wx_")
        self.W_c.load_state_arrays(arrays, f"{prefix}wc_")
        self.b_u.load_state_arrays(arrays, f"{prefix}bu_")
        self.norm_u.load_state_arrays(arrays, f"{prefix}normu_")
        self.W_out.load_state_arrays(arrays, f"{prefix}wout_")

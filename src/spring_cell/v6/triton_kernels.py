"""Profiler-guided Triton kernels for Level 6C (`v6.2.0-locked`) with transparent CPU fallback.

Contains:
  1. `triton_gated_delta_fwd` & `triton_gated_delta_bwd` (sub-chunked `B_c=16` exact matrix adjoint).
  2. `triton_gated_ema_fwd` & `triton_gated_ema_bwd` (`_CausalByteBackbone` encoder & decoder scans).
  3. `triton_sliding_context_ema` (non-oracle sliding context EMA scan).
  4. `triton_surprise_patcher_fwd` (exact causal `float64` entropy-boundary scan + segment mean reduction).
  5. `triton_implicit_euler_spring_update` (fused row-wise Implicit Euler + quartic shield + stiffness update).
  6. `triton_adaptive_spring_update` (Level 7A fused row-wise factored-RMS + stiffness-damped momentum update).
  7. `triton_adaptive_spring_vector_update` (Level 7B single-launch 1D adaptive RMS + momentum `SpringVector` update).

All `triton` imports are guarded so CPU-only environments import cleanly with zero warnings.
Strictly obeys the Dual AST Guard: zero Autograd and zero blocking host syncs (`.item()/.cpu()/.numpy()`).
"""

from __future__ import annotations

import math

import torch

from .config import VALID_USE_TRITON, SpringV6Config

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


def is_triton_available() -> bool:
    """Return `True` iff `triton` is importable in the current Python runtime."""
    return _TRITON_AVAILABLE


def validate_triton_mode(
    use_triton: str,
    device: torch.device,
    compute_dtype: torch.dtype | None = None,
) -> None:
    """Validate `use_triton` against runtime capabilities; raise `RuntimeError` when `'on'` cannot run."""
    if use_triton not in VALID_USE_TRITON:
        raise ValueError(f"use_triton must be one of {VALID_USE_TRITON}, got {use_triton!r}.")
    if use_triton == "on":
        if not _TRITON_AVAILABLE:
            raise RuntimeError("use_triton='on' requested, but Triton is not installed in this environment.")
        if device.type != "cuda":
            raise RuntimeError(f"use_triton='on' requires a CUDA device, got device={str(device)!r}.")
        if compute_dtype is not None and compute_dtype not in (torch.float32, torch.bfloat16):
            raise RuntimeError(
                f"use_triton='on' supports float32/bfloat16 only (got {compute_dtype}); "
                "use use_triton='auto' or 'off' for float64."
            )


def should_use_triton(use_triton: str, tensor: torch.Tensor) -> bool:
    """Decide whether to dispatch to Triton for `tensor` under `use_triton` (`'auto' | 'on' | 'off'`)."""
    if use_triton == "off":
        return False
    if use_triton == "on":
        validate_triton_mode(use_triton, tensor.device, compute_dtype=tensor.dtype)
        return True
    if use_triton == "auto":
        # Auto-enable on CUDA for float32/bfloat16 (keep float64 on PyTorch for exact 1e-12 FD verification).
        return _TRITON_AVAILABLE and tensor.is_cuda and tensor.dtype in (torch.float32, torch.bfloat16)
    raise ValueError(f"use_triton must be one of {VALID_USE_TRITON}, got {use_triton!r}.")


def _require_triton_cuda(tensor: torch.Tensor, op_name: str) -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError(f"{op_name} requires Triton, which is not installed in this environment.")
    if not tensor.is_cuda:
        raise RuntimeError(f"{op_name} requires CUDA tensors, got device={str(tensor.device)!r}.")
    if tensor.dtype not in (torch.float32, torch.bfloat16):
        raise RuntimeError(
            f"{op_name} supports float32/bfloat16 compute tensors only (got {tensor.dtype}); "
            "use PyTorch fallback for float64."
        )


if _TRITON_AVAILABLE:  # pragma: no cover - compiled and executed on CUDA + Triton runtimes

    # ------------------------------------------------------------------
    # Kernel #1: Sub-Chunked Predictive Gated-Delta Forward & Exact Adjoint
    # ------------------------------------------------------------------

    @triton.jit
    def _gated_delta_fwd_kernel(
        q_ptr,
        k_ptr,
        u_ptr,
        g_ptr,
        b_ptr,
        valid_ptr,
        s_init_ptr,
        o_ptr,
        s_ckpts_ptr,
        s_final_ptr,
        seq_len,
        n_subchunks,
        stride_qb,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_gb,
        stride_gt,
        stride_gh,
        stride_vb,
        stride_vt,
        stride_sib,
        stride_sih,
        stride_sii,
        stride_sij,
        stride_cks,
        stride_ckb,
        stride_ckh,
        stride_cki,
        stride_ckj,
        D_HEAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SUB_CHUNK: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        zero64 = pid_b - pid_b
        one64 = zero64 + 1

        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D_HEAD
        mat_mask = d_mask[:, None] & d_mask[None, :]
        offs_v = offs_d.to(tl.int64)
        offs_i32 = offs_d[:, None]
        offs_j32 = offs_d[None, :]

        # Scalar int64 bases + compact int32 tile offsets eliminate hoisted (64,64) int64 register arrays.
        s_io_base = pid_b * stride_sib + pid_h * stride_sih
        ck_bh_base = pid_b * stride_ckb + pid_h * stride_ckh
        S = tl.load(
            (s_init_ptr + s_io_base) + (offs_i32 * stride_sii + offs_j32 * stride_sij),
            mask=mat_mask,
            other=0.0,
        ).to(tl.float32)

        q_bh_off = pid_b * stride_qb + pid_h * stride_qh + offs_v * stride_qd
        g_bh_off = pid_b * stride_gb + pid_h * stride_gh
        v_b_off = pid_b * stride_vb

        for sc in range(0, n_subchunks):
            sc64 = sc * one64
            tl.store(
                (s_ckpts_ptr + sc64 * stride_cks + ck_bh_base) + (offs_i32 * stride_cki + offs_j32 * stride_ckj),
                S.to(s_ckpts_ptr.dtype.element_ty),
                mask=mat_mask,
            )
            t_start = sc * SUB_CHUNK
            for off in range(0, SUB_CHUNK):
                t = t_start + off
                in_b = t < seq_len
                t64 = t * one64
                vt = in_b & (tl.load(valid_ptr + v_b_off + t64 * stride_vt, mask=in_b, other=0) != 0)
                vm_vec = in_b & d_mask

                vec_off = q_bh_off + t64 * stride_qt
                kt = tl.load(k_ptr + vec_off, mask=vm_vec, other=0.0).to(tl.float32)
                qt = tl.load(q_ptr + vec_off, mask=vm_vec, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + vec_off, mask=vm_vec, other=0.0).to(tl.float32)

                sc_off = g_bh_off + t64 * stride_gt
                gt = tl.load(g_ptr + sc_off, mask=in_b, other=0.0).to(tl.float32)
                bt = tl.load(b_ptr + sc_off, mask=in_b, other=0.0).to(tl.float32)

                s_k = tl.sum(S * kt[None, :], axis=1)
                eps_t = ut - gt * s_k
                s_cand = gt * S + (bt * eps_t)[:, None] * kt[None, :]
                S = tl.where(vt & mat_mask, s_cand, S)

                o_t = tl.sum(S * qt[None, :], axis=1)
                o_out = tl.where(vt & d_mask, o_t, 0.0)
                tl.store(o_ptr + vec_off, o_out.to(o_ptr.dtype.element_ty), mask=vm_vec)

        tl.store(
            (s_final_ptr + s_io_base) + (offs_i32 * stride_sii + offs_j32 * stride_sij),
            S.to(s_final_ptr.dtype.element_ty),
            mask=mat_mask,
        )

    @triton.jit
    def _gated_delta_bwd_kernel(
        grad_o_ptr,
        q_ptr,
        k_ptr,
        u_ptr,
        g_ptr,
        b_ptr,
        s_ckpts_ptr,
        valid_ptr,
        scratch_ptr,
        grad_q_ptr,
        grad_k_ptr,
        grad_u_ptr,
        grad_g_ptr,
        grad_b_ptr,
        seq_len,
        n_subchunks,
        stride_qb,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_gb,
        stride_gt,
        stride_gh,
        stride_vb,
        stride_vt,
        stride_cks,
        stride_ckb,
        stride_ckh,
        stride_cki,
        stride_ckj,
        stride_scb,
        stride_sch,
        stride_sco,
        stride_sci,
        stride_scj,
        D_HEAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SUB_CHUNK: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        zero64 = pid_b - pid_b
        one64 = zero64 + 1

        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D_HEAD
        mat_mask = d_mask[:, None] & d_mask[None, :]
        offs_v = offs_d.to(tl.int64)
        offs_i32 = offs_d[:, None]
        offs_j32 = offs_d[None, :]

        # Hoist scalar int64 bases only (avoid holding two (64,64) int64 offset matrices in registers).
        ck_bh_base = pid_b * stride_ckb + pid_h * stride_ckh
        scr_bh_base = pid_b * stride_scb + pid_h * stride_sch
        q_bh_off = pid_b * stride_qb + pid_h * stride_qh + offs_v * stride_qd
        g_bh_off = pid_b * stride_gb + pid_h * stride_gh
        v_b_off = pid_b * stride_vb

        G = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)

        for sc_rev in range(0, n_subchunks):
            sc = n_subchunks - 1 - sc_rev
            sc64 = sc * one64
            t_start = sc * SUB_CHUNK

            # Local forward recomputation of S_{t-1} inside this sub-chunk ONLY (<= SUB_CHUNK steps).
            S = tl.load(
                (s_ckpts_ptr + sc64 * stride_cks + ck_bh_base) + (offs_i32 * stride_cki + offs_j32 * stride_ckj),
                mask=mat_mask,
                other=0.0,
            ).to(tl.float32)
            for off in range(0, SUB_CHUNK):
                off64 = off * one64
                tl.store(
                    (scratch_ptr + scr_bh_base + off64 * stride_sco) + (offs_i32 * stride_sci + offs_j32 * stride_scj),
                    S,
                    mask=mat_mask,
                )
                t = t_start + off
                in_b = t < seq_len
                t64 = t * one64
                vt = in_b & (tl.load(valid_ptr + v_b_off + t64 * stride_vt, mask=in_b, other=0) != 0)
                vm_vec = in_b & d_mask

                vec_off = q_bh_off + t64 * stride_qt
                kt = tl.load(k_ptr + vec_off, mask=vm_vec, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + vec_off, mask=vm_vec, other=0.0).to(tl.float32)
                sc_off = g_bh_off + t64 * stride_gt
                gt = tl.load(g_ptr + sc_off, mask=in_b, other=0.0).to(tl.float32)
                bt = tl.load(b_ptr + sc_off, mask=in_b, other=0.0).to(tl.float32)

                s_k = tl.sum(S * kt[None, :], axis=1)
                eps_t = ut - gt * s_k
                s_cand = gt * S + (bt * eps_t)[:, None] * kt[None, :]
                S = tl.where(vt & mat_mask, s_cand, S)

            # Exact reverse matrix adjoint scan inside this sub-chunk.
            for off_rev in range(0, SUB_CHUNK):
                off = SUB_CHUNK - 1 - off_rev
                t = t_start + off
                in_b = t < seq_len
                t64 = t * one64
                off64 = off * one64
                vt = in_b & (tl.load(valid_ptr + v_b_off + t64 * stride_vt, mask=in_b, other=0) != 0)
                vm_vec = in_b & d_mask

                S_prev = tl.load(
                    (scratch_ptr + scr_bh_base + off64 * stride_sco) + (offs_i32 * stride_sci + offs_j32 * stride_scj),
                    mask=mat_mask,
                    other=0.0,
                )
                vec_off = q_bh_off + t64 * stride_qt
                do_t = tl.load(grad_o_ptr + vec_off, mask=vm_vec, other=0.0).to(tl.float32)
                qt = tl.load(q_ptr + vec_off, mask=vm_vec, other=0.0).to(tl.float32)
                kt = tl.load(k_ptr + vec_off, mask=vm_vec, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + vec_off, mask=vm_vec, other=0.0).to(tl.float32)

                sc_off = g_bh_off + t64 * stride_gt
                gt = tl.load(g_ptr + sc_off, mask=in_b, other=0.0).to(tl.float32)
                bt = tl.load(b_ptr + sc_off, mask=in_b, other=0.0).to(tl.float32)

                s_k = tl.sum(S_prev * kt[None, :], axis=1)
                eps_t = ut - gt * s_k

                # Exact S_post^T @ do_t = gt * (S_prev^T @ do_t) + bt * (eps_t . do_t) * kt
                s_prev_t_do = tl.sum(S_prev * do_t[:, None], axis=0)
                dq_t = gt * s_prev_t_do + (bt * tl.sum(eps_t * do_t, axis=0)) * kt

                # Overwrite G -> g_curr (equal to G whenever ~(vt & mat_mask)), eliminating 4th live (64,64) matrix.
                g_curr = tl.where(vt & mat_mask, G + do_t[:, None] * qt[None, :], G)
                gk = tl.sum(g_curr * kt[None, :], axis=1)
                g_eps = bt * gk

                du_t = g_eps
                dbeta_t = tl.sum(gk * eps_t, axis=0)
                dgamma_t = tl.sum(tl.sum(g_curr * S_prev, axis=1), axis=0) - tl.sum(g_eps * s_k, axis=0)
                dk_t = bt * tl.sum(g_curr * eps_t[:, None], axis=0) - gt * tl.sum(S_prev * g_eps[:, None], axis=0)

                vt_vec = vt & d_mask
                tl.store(grad_q_ptr + vec_off, tl.where(vt_vec, dq_t, 0.0).to(grad_q_ptr.dtype.element_ty), mask=vm_vec)
                tl.store(grad_k_ptr + vec_off, tl.where(vt_vec, dk_t, 0.0).to(grad_k_ptr.dtype.element_ty), mask=vm_vec)
                tl.store(grad_u_ptr + vec_off, tl.where(vt_vec, du_t, 0.0).to(grad_u_ptr.dtype.element_ty), mask=vm_vec)
                tl.store(grad_g_ptr + sc_off, tl.where(vt, dgamma_t, 0.0).to(grad_g_ptr.dtype.element_ty), mask=in_b)
                tl.store(grad_b_ptr + sc_off, tl.where(vt, dbeta_t, 0.0).to(grad_b_ptr.dtype.element_ty), mask=in_b)

                g_prev = gt * (g_curr - g_eps[:, None] * kt[None, :])
                G = tl.where(vt & mat_mask, g_prev, g_curr)

    # ------------------------------------------------------------------
    # Kernel #2: _CausalByteBackbone Gated-EMA Forward & Backward Scans
    # ------------------------------------------------------------------

    @triton.jit
    def _gated_ema_fwd_kernel(
        u_ptr,
        a_ptr,
        valid_ptr,
        h_init_ptr,
        h_seq_ptr,
        h_prev_ptr,
        h_final_ptr,
        seq_len,
        dim,
        stride_ub,
        stride_ut,
        stride_ud,
        stride_vb,
        stride_vt,
        stride_hb,
        stride_hd,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        zero64 = pid_b - pid_b
        one64 = zero64 + 1

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = offs_d < dim

        h_off = pid_b * stride_hb + offs_d * stride_hd
        h_curr = tl.load(h_init_ptr + h_off, mask=d_mask, other=0.0).to(tl.float32)

        u_bd_off = pid_b * stride_ub + offs_d * stride_ud
        v_b_off = pid_b * stride_vb

        for t in range(0, seq_len):
            t64 = t * one64
            vt = tl.load(valid_ptr + v_b_off + t64 * stride_vt) != 0
            vt_d = vt & d_mask
            ut_off = u_bd_off + t64 * stride_ut

            tl.store(h_prev_ptr + ut_off, h_curr.to(h_prev_ptr.dtype.element_ty), mask=d_mask)
            ut = tl.load(u_ptr + ut_off, mask=d_mask, other=0.0).to(tl.float32)
            at = tl.load(a_ptr + ut_off, mask=d_mask, other=0.0).to(tl.float32)

            h_cand = (1.0 - at) * h_curr + at * ut
            h_curr = tl.where(vt_d, h_cand, h_curr)
            tl.store(h_seq_ptr + ut_off, tl.where(vt_d, h_curr, 0.0).to(h_seq_ptr.dtype.element_ty), mask=d_mask)

        tl.store(h_final_ptr + h_off, h_curr.to(h_final_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _gated_ema_bwd_kernel(
        grad_h_ptr,
        u_ptr,
        a_ptr,
        h_prev_ptr,
        valid_ptr,
        grad_u_ptr,
        grad_g_ptr,
        seq_len,
        dim,
        stride_ub,
        stride_ut,
        stride_ud,
        stride_vb,
        stride_vt,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        zero64 = pid_b - pid_b
        one64 = zero64 + 1

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = offs_d < dim

        g_h = tl.zeros((BLOCK_D,), dtype=tl.float32)
        u_bd_off = pid_b * stride_ub + offs_d * stride_ud
        v_b_off = pid_b * stride_vb

        for t_rev in range(0, seq_len):
            t = seq_len - 1 - t_rev
            t64 = t * one64
            vt = tl.load(valid_ptr + v_b_off + t64 * stride_vt) != 0
            vt_d = vt & d_mask
            ut_off = u_bd_off + t64 * stride_ut

            gh_in = tl.load(grad_h_ptr + ut_off, mask=d_mask, other=0.0).to(tl.float32)
            ut = tl.load(u_ptr + ut_off, mask=d_mask, other=0.0).to(tl.float32)
            at = tl.load(a_ptr + ut_off, mask=d_mask, other=0.0).to(tl.float32)
            hp = tl.load(h_prev_ptr + ut_off, mask=d_mask, other=0.0).to(tl.float32)

            gh_t = tl.where(vt_d, g_h + gh_in, g_h)
            gu = gh_t * at * (1.0 - ut * ut)
            ga = gh_t * (ut - hp) * at * (1.0 - at)

            tl.store(grad_u_ptr + ut_off, tl.where(vt_d, gu, 0.0).to(grad_u_ptr.dtype.element_ty), mask=d_mask)
            tl.store(grad_g_ptr + ut_off, tl.where(vt_d, ga, 0.0).to(grad_g_ptr.dtype.element_ty), mask=d_mask)
            g_h = tl.where(vt_d, gh_t * (1.0 - at), g_h)

    # ------------------------------------------------------------------
    # Kernel #3A: Non-Oracle Sliding Context EMA Scan
    # ------------------------------------------------------------------

    @triton.jit
    def _sliding_context_ema_kernel(
        phi_ptr,
        ctx_init_ptr,
        valid_ptr,
        c_seq_ptr,
        c_final_ptr,
        c_len,
        d_route,
        beta_ctx,
        stride_pb,
        stride_pm,
        stride_pd,
        stride_ib,
        stride_id,
        stride_vb,
        stride_vm,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        zero64 = pid_b - pid_b
        one64 = zero64 + 1

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = offs_d < d_route

        i_off = pid_b * stride_ib + offs_d * stride_id
        c_curr = tl.load(ctx_init_ptr + i_off, mask=d_mask, other=0.0).to(tl.float32)
        p_bd_off = pid_b * stride_pb + offs_d * stride_pd
        v_b_off = pid_b * stride_vb
        one_minus_b = 1.0 - beta_ctx

        for m in range(0, c_len):
            m64 = m * one64
            vm = tl.load(valid_ptr + v_b_off + m64 * stride_vm) != 0
            vm_d = vm & d_mask
            pm_off = p_bd_off + m64 * stride_pm
            phi_m = tl.load(phi_ptr + pm_off, mask=d_mask, other=0.0).to(tl.float32)
            c_cand = one_minus_b * c_curr + beta_ctx * phi_m
            c_curr = tl.where(vm_d, c_cand, c_curr)
            tl.store(c_seq_ptr + pm_off, tl.where(vm_d, c_curr, 0.0).to(c_seq_ptr.dtype.element_ty), mask=d_mask)

        tl.store(c_final_ptr + i_off, c_curr.to(c_final_ptr.dtype.element_ty), mask=d_mask)

    # ------------------------------------------------------------------
    # Kernel #3B: Causal Surprise-Patcher (float64) + Segment Mean Reduction
    # ------------------------------------------------------------------

    @triton.jit
    def _surprise_patcher_boundaries_kernel(
        ent_ptr,
        bid_ptr,
        pad_ptr,
        delim_ptr,
        theta_delta_ptr,
        init_plen_ptr,
        init_pent_ptr,
        init_pdel_ptr,
        b_mask_ptr,
        l_close_ptr,
        closed_cnt_ptr,
        final_plen_ptr,
        final_pent_ptr,
        final_pdel_ptr,
        seq_len,
        stride_eb,
        stride_et,
        stride_idb,
        stride_idt,
        stride_pb,
        stride_pt,
        stride_db,
        stride_dt,
        stride_ob,
        stride_ot,
        PATCH_L_MIN: tl.constexpr,
        PATCH_L_MAX: tl.constexpr,
        DELIM_MIN: tl.constexpr,
        NEWLINE_ID: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        zero64 = pid_b - pid_b
        one64 = zero64 + 1

        # Load both theta and entropy_delta from float64 memory (prevents constexpr fp32 truncation of 0.35).
        theta = tl.load(theta_delta_ptr).to(tl.float64)
        ent_delta = tl.load(theta_delta_ptr + one64).to(tl.float64)
        p_len = tl.load(init_plen_ptr + pid_b).to(tl.int64)
        prev_ent = tl.load(init_pent_ptr + pid_b).to(tl.float64)
        prev_del = tl.load(init_pdel_ptr + pid_b).to(tl.int8)
        cc = zero64

        for t in range(0, seq_len):
            t64 = t * one64
            pad_v = tl.load(pad_ptr + pid_b * stride_pb + t64 * stride_pt)
            is_pad = pad_v != 0
            not_pad = pad_v == 0
            l_curr = tl.where(is_pad, p_len, p_len + one64)

            ent_t = tl.load(ent_ptr + pid_b * stride_eb + t64 * stride_et).to(tl.float64)
            bid_t = tl.load(bid_ptr + pid_b * stride_idb + t64 * stride_idt).to(tl.int64)
            del_v = tl.load(delim_ptr + pid_b * stride_db + t64 * stride_dt).to(tl.int8)
            is_del_t = del_v != 0
            not_prev_del = prev_del == 0

            surprised = (ent_t > theta) | ((ent_t - prev_ent) > ent_delta)
            is_nl_t = bid_t == NEWLINE_ID
            delim_close = (
                (is_del_t & not_prev_del & (l_curr >= DELIM_MIN))
                | (is_nl_t & not_prev_del & (l_curr >= PATCH_L_MIN))
            )
            b_t = not_pad & (((l_curr >= PATCH_L_MIN) & surprised) | delim_close | (l_curr >= PATCH_L_MAX))

            cc = cc + tl.where(b_t, one64, zero64)
            l_clamped = tl.where(l_curr > one64, l_curr, one64)

            o_off = pid_b * stride_ob + t64 * stride_ot
            tl.store(b_mask_ptr + o_off, tl.where(b_t, 1, 0).to(tl.int8))
            tl.store(l_close_ptr + o_off, l_clamped)
            tl.store(closed_cnt_ptr + o_off, cc)

            p_len = tl.where(b_t, zero64, l_curr)
            prev_ent = tl.where(is_pad, prev_ent, ent_t)
            prev_del = tl.where(is_pad, prev_del, tl.where(is_del_t, 1, 0).to(tl.int8))

        tl.store(final_plen_ptr + pid_b, p_len)
        tl.store(final_pent_ptr + pid_b, prev_ent)
        tl.store(final_pdel_ptr + pid_b, prev_del)

    @triton.jit
    def _patch_segment_mean_kernel(
        x_ptr,
        init_acc_ptr,
        pad_ptr,
        b_mask_ptr,
        l_close_ptr,
        mean_out_ptr,
        final_acc_ptr,
        seq_len,
        dim,
        stride_xb,
        stride_xt,
        stride_xd,
        stride_ab,
        stride_ad,
        stride_pb,
        stride_pt,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        zero64 = pid_b - pid_b
        one64 = zero64 + 1

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = offs_d < dim

        a_off = pid_b * stride_ab + offs_d * stride_ad
        acc = tl.load(init_acc_ptr + a_off, mask=d_mask, other=0.0).to(tl.float32)
        x_bd_off = pid_b * stride_xb + offs_d * stride_xd
        p_b_off = pid_b * stride_pb

        for t in range(0, seq_len):
            t64 = t * one64
            p_off = p_b_off + t64 * stride_pt
            not_pad = tl.load(pad_ptr + p_off) == 0
            b_t = tl.load(b_mask_ptr + p_off) != 0
            l_c = tl.load(l_close_ptr + p_off).to(tl.float32)

            xt_off = x_bd_off + t64 * stride_xt
            x_t = tl.load(x_ptr + xt_off, mask=d_mask, other=0.0).to(tl.float32)
            acc_curr = tl.where(not_pad & d_mask, acc + x_t, acc)
            tl.store(mean_out_ptr + xt_off, (acc_curr / l_c).to(mean_out_ptr.dtype.element_ty), mask=d_mask)
            acc = tl.where(b_t & d_mask, 0.0, acc_curr)

        tl.store(final_acc_ptr + a_off, acc.to(final_acc_ptr.dtype.element_ty), mask=d_mask)

    # ------------------------------------------------------------------
    # Kernel #3C: Fused Row-Wise Implicit Euler Elastic Spring Update
    # ------------------------------------------------------------------

    @triton.jit
    def _implicit_euler_spring_update_kernel(
        w_ptr,
        w0_ptr,
        k_ptr,
        u_ptr,
        grad_ptr,
        act_ptr,
        lr_ptr,
        eta_drive_ptr,
        g_err_ptr,
        gate_ptr,
        kgate_ptr,
        in_dim,
        inv_in_dim,
        stride_wr,
        stride_wc,
        stride_gr,
        stride_gc,
        stride_gate_r,
        stride_kgate_r,
        matrix_grad_clip,
        gamma,
        beta,
        shield_power,
        rho_u,
        u_floor,
        u_scale,
        eps_z,
        inv_2_sigma_a2,
        ak,
        BLOCK_N: tl.constexpr,
        SHIELD_IS_4: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        gate_r = tl.load(gate_ptr + row * stride_gate_r).to(tl.float32)
        kgate_r = tl.load(kgate_ptr + row * stride_kgate_r).to(tl.float32)

        # Predicated full-warp execution (no scf.if wrapping tl.max) + compact int32 column offsets.
        offs_n = tl.arange(0, BLOCK_N)
        n_mask = offs_n < in_dim
        w_row_ptr = w_ptr + row * stride_wr
        w0_row_ptr = w0_ptr + row * stride_wr
        k_row_ptr = k_ptr + row * stride_wr
        u_row_ptr = u_ptr + row * stride_wr
        g_row_ptr = grad_ptr + row * stride_gr
        w_col = offs_n * stride_wc
        g_col = offs_n * stride_gc

        W = tl.load(w_row_ptr + w_col, mask=n_mask, other=0.0).to(tl.float32)
        W0 = tl.load(w0_row_ptr + w_col, mask=n_mask, other=0.0).to(tl.float32)
        K = tl.load(k_row_ptr + w_col, mask=n_mask, other=0.0).to(tl.float32)
        U = tl.load(u_row_ptr + w_col, mask=n_mask, other=0.0).to(tl.float32)
        g_raw = tl.load(g_row_ptr + g_col, mask=n_mask, other=0.0).to(tl.float32)
        act = tl.load(act_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)

        lr = tl.load(lr_ptr).to(tl.float32)
        eta_drive = tl.load(eta_drive_ptr).to(tl.float32)
        g_err = tl.load(g_err_ptr).to(tl.float32)

        g_m = tl.maximum(tl.minimum(g_raw, matrix_grad_clip), -matrix_grad_clip)
        k_curr = tl.maximum(tl.minimum(K, 1.0), 0.0)
        sp = lr * gamma * k_curr

        w_cand = (W - eta_drive * g_m + sp * W0) / (1.0 + sp)
        w_next = W + gate_r * (w_cand - W)

        omk = tl.maximum(1.0 - k_curr, 0.0)
        if SHIELD_IS_4:
            omk2 = omk * omk
            shield = omk2 * omk2
        else:
            # 1e-30 >> 2^-126 stays strictly tl.float32 (avoids Triton's subnormal fp64 promotion).
            shield = tl.where(omk > 0.0, tl.exp(shield_power * tl.log(tl.maximum(omk, 1e-30))), 0.0)

        w0_cand = W0 + beta * shield * (w_next - W0)
        w0_next = W0 + gate_r * (w0_cand - W0)

        u_cand = (1.0 - rho_u) * U + rho_u * (tl.abs(w_next) * act)
        u_next = U + gate_r * (u_cand - U)

        u_max = tl.max(tl.where(n_mask, u_next, -1e30), axis=0)
        denom = tl.maximum(u_max, u_scale) - u_floor + eps_z
        s_sel = tl.maximum(tl.minimum((u_next - u_floor) / denom, 1.0), 0.0)

        diff = w_next - w0_next
        g_align = tl.exp(-(diff * diff) * inv_2_sigma_a2)
        k_cand = tl.maximum(tl.minimum(k_curr + ak * (1.0 - k_curr) * g_err * g_align * s_sel, 1.0), 0.0)
        k_next = k_curr + kgate_r * (k_cand - k_curr)

        tl.store(w_row_ptr + w_col, w_next, mask=n_mask)
        tl.store(w0_row_ptr + w_col, w0_next, mask=n_mask)
        tl.store(k_row_ptr + w_col, k_next, mask=n_mask)
        tl.store(u_row_ptr + w_col, u_next, mask=n_mask)

    # ------------------------------------------------------------------
    # Kernel #3D (Level 7A): Fused Row-Wise Adaptive Factored-RMS Spring Update
    # ------------------------------------------------------------------

    @triton.jit
    def _adaptive_spring_update_kernel(
        w_ptr,
        w0_ptr,
        k_ptr,
        u_ptr,
        m_ptr,
        grad_ptr,
        act_ptr,
        r_hat_ptr,
        c_hat_ptr,
        r_hat_mean_ptr,
        b1_corr_ptr,
        lr_ptr,
        eta_drive_ptr,
        g_err_ptr,
        gate_ptr,
        kgate_ptr,
        in_dim,
        inv_in_dim,
        stride_wr,
        stride_wc,
        stride_mr,
        stride_mc,
        stride_gr,
        stride_gc,
        stride_gate_r,
        stride_kgate_r,
        matrix_grad_clip,
        gamma,
        beta,
        shield_power,
        rho_u,
        u_floor,
        u_scale,
        eps_z,
        inv_2_sigma_a2,
        ak,
        spring_beta1,
        spring_rms_eps,
        spring_rms_clip,
        spring_momentum_k_damp,
        spring_eta_adapt_scale,
        BLOCK_N: tl.constexpr,
        SHIELD_IS_4: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        gate_r = tl.load(gate_ptr + row * stride_gate_r).to(tl.float32)
        kgate_r = tl.load(kgate_ptr + row * stride_kgate_r).to(tl.float32)
        r_hat_r = tl.load(r_hat_ptr + row).to(tl.float32)
        r_hat_m = tl.load(r_hat_mean_ptr).to(tl.float32)
        b1_corr_r = tl.load(b1_corr_ptr + row).to(tl.float32)

        offs_n = tl.arange(0, BLOCK_N)
        n_mask = offs_n < in_dim
        row_act = (gate_r > 0.0) & n_mask

        w_row_ptr = w_ptr + row * stride_wr
        w0_row_ptr = w0_ptr + row * stride_wr
        k_row_ptr = k_ptr + row * stride_wr
        u_row_ptr = u_ptr + row * stride_wr
        m_row_ptr = m_ptr + row * stride_mr
        g_row_ptr = grad_ptr + row * stride_gr
        w_col = offs_n * stride_wc
        m_col = offs_n * stride_mc
        g_col = offs_n * stride_gc

        W = tl.load(w_row_ptr + w_col, mask=n_mask, other=0.0).to(tl.float32)
        W0 = tl.load(w0_row_ptr + w_col, mask=n_mask, other=0.0).to(tl.float32)
        K = tl.load(k_row_ptr + w_col, mask=n_mask, other=0.0).to(tl.float32)
        U = tl.load(u_row_ptr + w_col, mask=n_mask, other=0.0).to(tl.float32)
        m_prev_raw = tl.load(m_row_ptr + m_col, mask=n_mask, other=0.0)
        m_prev = m_prev_raw.to(tl.float32)
        g_raw = tl.load(g_row_ptr + g_col, mask=n_mask, other=0.0).to(tl.float32)
        act = tl.load(act_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        c_hat = tl.load(c_hat_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)

        lr = tl.load(lr_ptr).to(tl.float32)
        eta_drive = tl.load(eta_drive_ptr).to(tl.float32)
        g_err = tl.load(g_err_ptr).to(tl.float32)

        # Factored RMS normalization + per-row Adafactor RMS clipping
        v_hat = (r_hat_r * c_hat) / r_hat_m
        u_norm = g_raw / (tl.sqrt(tl.maximum(v_hat, 0.0)) + spring_rms_eps)
        rms_u = tl.sqrt(tl.sum(tl.where(n_mask, u_norm * u_norm, 0.0), axis=0) * inv_in_dim)
        u_tilde = u_norm / tl.maximum(rms_u / spring_rms_clip, 1.0)

        # Stiffness-damped momentum with bitwise zero-gate freeze & storage-dtype rounding parity
        k_curr = tl.maximum(tl.minimum(K, 1.0), 0.0)
        b1_eff = spring_beta1 * (1.0 - spring_momentum_k_damp * k_curr)
        m_cand = (1.0 - gate_r) * m_prev + gate_r * (b1_eff * m_prev + (1.0 - spring_beta1) * u_tilde)
        m_store = tl.where(row_act, m_cand.to(m_ptr.dtype.element_ty), m_prev_raw)
        m_next_f = m_store.to(tl.float32)

        delta_adapt = tl.maximum(tl.minimum(m_next_f / b1_corr_r, matrix_grad_clip), -matrix_grad_clip)
        sp = lr * gamma * k_curr
        eta_adapt_drive = eta_drive * spring_eta_adapt_scale
        w_cand = (W - eta_adapt_drive * delta_adapt + sp * W0) / (1.0 + sp)
        w_next = tl.where(row_act, W + gate_r * (w_cand - W), W)

        omk = tl.maximum(1.0 - k_curr, 0.0)
        if SHIELD_IS_4:
            omk2 = omk * omk
            shield = omk2 * omk2
        else:
            shield = tl.where(omk > 0.0, tl.exp(shield_power * tl.log(tl.maximum(omk, 1e-30))), 0.0)

        w0_cand = W0 + beta * shield * (w_next - W0)
        w0_next = W0 + gate_r * (w0_cand - W0)

        u_cand = (1.0 - rho_u) * U + rho_u * (tl.abs(w_next) * act)
        u_next = U + gate_r * (u_cand - U)

        u_max = tl.max(tl.where(n_mask, u_next, -1e30), axis=0)
        denom = tl.maximum(u_max, u_scale) - u_floor + eps_z
        s_sel = tl.maximum(tl.minimum((u_next - u_floor) / denom, 1.0), 0.0)

        diff = w_next - w0_next
        g_align = tl.exp(-(diff * diff) * inv_2_sigma_a2)
        k_cand = tl.maximum(tl.minimum(k_curr + ak * (1.0 - k_curr) * g_err * g_align * s_sel, 1.0), 0.0)
        k_next = k_curr + kgate_r * (k_cand - k_curr)

        tl.store(w_row_ptr + w_col, w_next, mask=n_mask)
        tl.store(w0_row_ptr + w_col, w0_next, mask=n_mask)
        tl.store(k_row_ptr + w_col, k_next, mask=n_mask)
        tl.store(u_row_ptr + w_col, u_next, mask=n_mask)
        tl.store(m_row_ptr + m_col, m_store, mask=n_mask)

    @triton.jit
    def _adaptive_spring_vector_update_kernel(
        b_ptr,
        b0_ptr,
        kb_ptr,
        v_ptr,
        m_ptr,
        s_ptr,
        grad_ptr,
        lr_ptr,
        eta_drive_ptr,
        g_err_ptr,
        gate_ptr,
        k_cap_ptr,
        dim,
        stride_gate,
        stride_kcap,
        matrix_grad_clip,
        gamma,
        beta,
        shield_power,
        inv_2_sigma_a2,
        ak,
        spring_beta1,
        spring_beta2,
        log_beta1,
        log_beta2,
        spring_rms_eps,
        spring_rms_clip,
        spring_momentum_k_damp,
        spring_eta_adapt_scale,
        BLOCK_N: tl.constexpr,
        HAS_BETA1: tl.constexpr,
        HAS_K_CAP: tl.constexpr,
        SHIELD_IS_4: tl.constexpr,
    ):
        offs_n = tl.arange(0, BLOCK_N)
        n_mask = offs_n < dim
        gate_v = tl.load(gate_ptr + offs_n * stride_gate, mask=n_mask, other=0.0).to(tl.float32)
        act_mask = (gate_v > 0.0) & n_mask

        b_prev = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        b0_prev = tl.load(b0_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        kb_prev = tl.load(kb_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        v_prev = tl.load(v_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        m_prev = tl.load(m_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        s_prev = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        g_raw = tl.load(grad_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)

        lr = tl.load(lr_ptr).to(tl.float32)
        eta_drive = tl.load(eta_drive_ptr).to(tl.float32)
        g_err = tl.load(g_err_ptr).to(tl.float32)

        s_next = tl.where(act_mask, s_prev + gate_v, s_prev)
        v_alpha = (1.0 - spring_beta2) * gate_v
        v_next = tl.where(act_mask, (1.0 - v_alpha) * v_prev + v_alpha * (g_raw * g_raw + 1e-30), v_prev)
        b2_v = tl.maximum(1.0 - tl.exp(log_beta2 * tl.maximum(s_next, 1.0)), 1e-12)
        v_hat = v_next / b2_v

        u = tl.where(act_mask, g_raw / (tl.sqrt(tl.maximum(v_hat, 0.0)) + spring_rms_eps), 0.0)
        act_cnt = tl.maximum(tl.sum(tl.where(act_mask, 1.0, 0.0), axis=0), 1.0)
        rms_u = tl.sqrt(tl.sum(tl.where(act_mask, u * u, 0.0), axis=0) / act_cnt)
        u_tilde = u / tl.maximum(rms_u / spring_rms_clip, 1.0)

        kb_curr = tl.maximum(tl.minimum(kb_prev, 1.0), 0.0)
        b1_eff = spring_beta1 * (1.0 - spring_momentum_k_damp * kb_curr)
        m_cand = (1.0 - gate_v) * m_prev + gate_v * (b1_eff * m_prev + (1.0 - spring_beta1) * u_tilde)
        m_next = tl.where(act_mask, m_cand, m_prev)

        if HAS_BETA1:
            b1_corr = tl.maximum(1.0 - tl.exp(log_beta1 * tl.maximum(s_next, 1.0)), 1e-12)
        else:
            b1_corr = 1.0
        delta_adapt = tl.maximum(tl.minimum(m_next / b1_corr, matrix_grad_clip), -matrix_grad_clip)

        sp = lr * gamma * kb_curr
        eta_adapt_drive = eta_drive * spring_eta_adapt_scale
        b_cand = (b_prev - eta_adapt_drive * delta_adapt + sp * b0_prev) / (1.0 + sp)
        b_next = tl.where(act_mask, b_prev + gate_v * (b_cand - b_prev), b_prev)

        omk = tl.maximum(1.0 - kb_curr, 0.0)
        if SHIELD_IS_4:
            omk2 = omk * omk
            shield = omk2 * omk2
        else:
            shield = tl.where(omk > 0.0, tl.exp(shield_power * tl.log(tl.maximum(omk, 1e-30))), 0.0)

        b0_cand = b0_prev + beta * shield * (b_next - b0_prev)
        b0_next = tl.where(act_mask, b0_prev + gate_v * (b0_cand - b0_prev), b0_prev)

        diff = b_next - b0_next
        g_align = tl.exp(-(diff * diff) * inv_2_sigma_a2)
        kb_raw = kb_curr + ak * (1.0 - kb_curr) * g_err * g_align
        if HAS_K_CAP:
            k_cap_v = tl.load(k_cap_ptr + offs_n * stride_kcap, mask=n_mask, other=1.0).to(tl.float32)
            kb_cand = tl.maximum(tl.minimum(tl.maximum(kb_curr, tl.minimum(k_cap_v, kb_raw)), 1.0), 0.0)
        else:
            kb_cand = tl.maximum(tl.minimum(kb_raw, 1.0), 0.0)
        kb_next = tl.where(act_mask, kb_curr + gate_v * (kb_cand - kb_curr), kb_prev)

        tl.store(b_ptr + offs_n, b_next, mask=n_mask)
        tl.store(b0_ptr + offs_n, b0_next, mask=n_mask)
        tl.store(kb_ptr + offs_n, kb_next, mask=n_mask)
        tl.store(v_ptr + offs_n, v_next, mask=n_mask)
        tl.store(m_ptr + offs_n, m_next, mask=n_mask)
        tl.store(s_ptr + offs_n, s_next, mask=n_mask)


# ----------------------------------------------------------------------
# Python Launch Wrappers (Zero-Autograd, Zero-Sync, Contiguous Guarded)
# ----------------------------------------------------------------------


@torch.no_grad()
def triton_gated_delta_fwd(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    u_all: torch.Tensor,
    gamma_all: torch.Tensor,
    beta_all: torch.Tensor,
    valid_mask: torch.Tensor,
    s_init: torch.Tensor,
    sub_chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton forward scan for `PredictiveGatedDeltaLayer` (`(B, H)` grid, `tl.float32` accumulation)."""
    _require_triton_cuda(q_all, "triton_gated_delta_fwd")
    b_size, seq_len, n_h, d_h = q_all.shape
    if d_h > 64:
        raise RuntimeError(f"triton_gated_delta_fwd supports d_head <= 64, got d_head={d_h}.")
    dt = q_all.dtype
    dev = q_all.device

    q_c = q_all.contiguous()
    k_c = k_all.contiguous()
    u_c = u_all.contiguous()
    g_c = gamma_all.reshape(b_size, seq_len, n_h).contiguous()
    b_c = beta_all.reshape(b_size, seq_len, n_h).contiguous()
    v_c = valid_mask.to(torch.int8).contiguous()
    s_c = s_init.contiguous()

    n_subchunks = (seq_len + sub_chunk_size - 1) // sub_chunk_size
    o_all = torch.empty((b_size, seq_len, n_h, d_h), device=dev, dtype=dt, requires_grad=False)
    s_ckpts = torch.empty((n_subchunks, b_size, n_h, d_h, d_h), device=dev, dtype=dt, requires_grad=False)
    s_final = torch.empty_like(s_c)
    if seq_len == 0:
        s_final.copy_(s_c)
        return o_all, s_ckpts, s_final

    block_d = max(16, triton.next_power_of_2(d_h))
    warps = 8 if block_d >= 64 else 4
    _gated_delta_fwd_kernel[(b_size, n_h)](
        q_c, k_c, u_c, g_c, b_c, v_c, s_c,
        o_all, s_ckpts, s_final,
        seq_len, n_subchunks,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        g_c.stride(0), g_c.stride(1), g_c.stride(2),
        v_c.stride(0), v_c.stride(1),
        s_c.stride(0), s_c.stride(1), s_c.stride(2), s_c.stride(3),
        s_ckpts.stride(0), s_ckpts.stride(1), s_ckpts.stride(2), s_ckpts.stride(3), s_ckpts.stride(4),
        D_HEAD=d_h,
        BLOCK_D=block_d,
        SUB_CHUNK=sub_chunk_size,
        num_warps=warps,
    )
    return o_all, s_ckpts, s_final


@torch.no_grad()
def triton_gated_delta_bwd(
    grad_o: torch.Tensor,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    u_all: torch.Tensor,
    gamma_all: torch.Tensor,
    beta_all: torch.Tensor,
    s_ckpts: torch.Tensor,
    valid_mask: torch.Tensor,
    sub_chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton sub-chunked exact matrix adjoint for `PredictiveGatedDeltaLayer` (1 launch/layer)."""
    _require_triton_cuda(grad_o, "triton_gated_delta_bwd")
    b_size, seq_len, n_h, d_h = q_all.shape
    if d_h > 64:
        raise RuntimeError(f"triton_gated_delta_bwd supports d_head <= 64, got d_head={d_h}.")
    dt = grad_o.dtype
    dev = grad_o.device

    grad_q = torch.zeros((b_size, seq_len, n_h, d_h), device=dev, dtype=dt, requires_grad=False)
    grad_k = torch.zeros_like(grad_q)
    grad_u = torch.zeros_like(grad_q)
    grad_g = torch.zeros((b_size, seq_len, n_h), device=dev, dtype=dt, requires_grad=False)
    grad_b = torch.zeros_like(grad_g)
    if seq_len == 0:
        return grad_q, grad_k, grad_u, grad_g.unsqueeze(-1), grad_b.unsqueeze(-1)

    go_c = grad_o.contiguous()
    q_c = q_all.contiguous()
    k_c = k_all.contiguous()
    u_c = u_all.contiguous()
    g_c = gamma_all.reshape(b_size, seq_len, n_h).contiguous()
    b_c = beta_all.reshape(b_size, seq_len, n_h).contiguous()
    ck_c = s_ckpts.contiguous()
    v_c = valid_mask.to(torch.int8).contiguous()

    n_subchunks = int(ck_c.shape[0])
    scratch = torch.empty((b_size, n_h, sub_chunk_size, d_h, d_h), device=dev, dtype=torch.float32, requires_grad=False)
    block_d = max(16, triton.next_power_of_2(d_h))
    warps = 8 if block_d >= 64 else 4

    _gated_delta_bwd_kernel[(b_size, n_h)](
        go_c, q_c, k_c, u_c, g_c, b_c, ck_c, v_c, scratch,
        grad_q, grad_k, grad_u, grad_g, grad_b,
        seq_len, n_subchunks,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        g_c.stride(0), g_c.stride(1), g_c.stride(2),
        v_c.stride(0), v_c.stride(1),
        ck_c.stride(0), ck_c.stride(1), ck_c.stride(2), ck_c.stride(3), ck_c.stride(4),
        scratch.stride(0), scratch.stride(1), scratch.stride(2), scratch.stride(3), scratch.stride(4),
        D_HEAD=d_h,
        BLOCK_D=block_d,
        SUB_CHUNK=sub_chunk_size,
        num_warps=warps,
    )
    return grad_q, grad_k, grad_u, grad_g.unsqueeze(-1), grad_b.unsqueeze(-1)


@torch.no_grad()
def triton_gated_ema_fwd(
    u_all: torch.Tensor,
    a_all: torch.Tensor,
    valid_mask: torch.Tensor,
    h_init: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton forward scan for `_CausalByteBackbone` Gated-EMA (`tl.float32` accumulation)."""
    _require_triton_cuda(u_all, "triton_gated_ema_fwd")
    b_size, seq_len, dim = u_all.shape
    dt = u_all.dtype
    dev = u_all.device

    u_c = u_all.contiguous()
    a_c = a_all.contiguous()
    v_c = valid_mask.to(torch.int8).contiguous()
    h_c = h_init.contiguous()

    h_seq = torch.empty((b_size, seq_len, dim), device=dev, dtype=dt, requires_grad=False)
    h_prev = torch.empty_like(h_seq)
    h_final = torch.empty_like(h_c)
    if seq_len == 0:
        h_final.copy_(h_c)
        return h_seq, h_prev, h_final

    block_d = min(128, max(16, triton.next_power_of_2(dim)))
    grid = (b_size, triton.cdiv(dim, block_d))
    _gated_ema_fwd_kernel[grid](
        u_c, a_c, v_c, h_c,
        h_seq, h_prev, h_final,
        seq_len, dim,
        u_c.stride(0), u_c.stride(1), u_c.stride(2),
        v_c.stride(0), v_c.stride(1),
        h_c.stride(0), h_c.stride(1),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return h_seq, h_prev, h_final


@torch.no_grad()
def triton_gated_ema_bwd(
    grad_h_seq: torch.Tensor,
    u_all: torch.Tensor,
    a_all: torch.Tensor,
    h_prev_seq: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton reverse adjoint scan for `_CausalByteBackbone` Gated-EMA (`tl.float32` accumulation)."""
    _require_triton_cuda(grad_h_seq, "triton_gated_ema_bwd")
    b_size, seq_len, dim = u_all.shape
    dt = grad_h_seq.dtype
    dev = grad_h_seq.device

    grad_u = torch.zeros((b_size, seq_len, dim), device=dev, dtype=dt, requires_grad=False)
    grad_g = torch.zeros_like(grad_u)
    if seq_len == 0:
        return grad_u, grad_g

    gh_c = grad_h_seq.contiguous()
    u_c = u_all.contiguous()
    a_c = a_all.contiguous()
    hp_c = h_prev_seq.contiguous()
    v_c = valid_mask.to(torch.int8).contiguous()

    block_d = min(128, max(16, triton.next_power_of_2(dim)))
    grid = (b_size, triton.cdiv(dim, block_d))
    _gated_ema_bwd_kernel[grid](
        gh_c, u_c, a_c, hp_c, v_c,
        grad_u, grad_g,
        seq_len, dim,
        u_c.stride(0), u_c.stride(1), u_c.stride(2),
        v_c.stride(0), v_c.stride(1),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return grad_u, grad_g


@torch.no_grad()
def triton_sliding_context_ema(
    phi: torch.Tensor,
    ctx_init: torch.Tensor,
    patch_valid: torch.Tensor,
    beta_ctx: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton scan for `c_m = (1 - beta_ctx) c_{m-1} + beta_ctx phi_m` (`(B, cdiv(d_route, BLOCK_D))`)."""
    _require_triton_cuda(phi, "triton_sliding_context_ema")
    b_size, c_len, d_route = phi.shape
    dt = phi.dtype
    dev = phi.device

    p_c = phi.contiguous()
    i_c = ctx_init.contiguous()
    v_c = patch_valid.to(torch.int8).contiguous()

    c_seq = torch.empty((b_size, c_len, d_route), device=dev, dtype=dt, requires_grad=False)
    c_final = torch.empty_like(i_c)
    if c_len == 0:
        c_final.copy_(i_c)
        return c_seq, c_final

    block_d = min(128, max(16, triton.next_power_of_2(d_route)))
    grid = (b_size, triton.cdiv(d_route, block_d))
    _sliding_context_ema_kernel[grid](
        p_c, i_c, v_c, c_seq, c_final,
        c_len, d_route, float(beta_ctx),
        p_c.stride(0), p_c.stride(1), p_c.stride(2),
        i_c.stride(0), i_c.stride(1),
        v_c.stride(0), v_c.stride(1),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return c_seq, c_final


@torch.no_grad()
def triton_surprise_patcher_fwd(
    entropies: torch.Tensor,
    byte_ids: torch.Tensor,
    pad_mask: torch.Tensor,
    is_delim_seq: torch.Tensor,
    h_norm: torch.Tensor,
    sketch_seq: torch.Tensor,
    theta: torch.Tensor,
    init_patch_acc: torch.Tensor,
    init_sketch_acc: torch.Tensor,
    init_patch_len: torch.Tensor,
    init_prev_entropy: torch.Tensor,
    init_prev_delim: torch.Tensor,
    *,
    patch_l_min: int,
    patch_l_max: int,
    entropy_delta: float,
    newline_id: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Fused Triton causal `float64` surprise-boundary detection + segment mean reduction (3 launches total)."""
    _require_triton_cuda(h_norm, "triton_surprise_patcher_fwd")
    b_size, seq_len = entropies.shape
    dev = entropies.device
    dt = h_norm.dtype
    d_byte = int(h_norm.shape[2])
    d_sketch = int(sketch_seq.shape[2])

    ent_c = entropies.to(torch.float64).contiguous()
    bid_c = byte_ids.to(torch.int64).contiguous()
    pad_c = pad_mask.to(torch.int8).contiguous()
    del_c = is_delim_seq.to(torch.int8).contiguous()
    th_delta_c = torch.stack(
        [
            theta.to(device=dev, dtype=torch.float64).reshape(()),
            torch.tensor(float(entropy_delta), device=dev, dtype=torch.float64),
        ]
    ).contiguous()
    plen_c = init_patch_len.to(torch.int64).contiguous()
    pent_c = init_prev_entropy.to(torch.float64).contiguous()
    pdel_c = init_prev_delim.to(torch.int8).contiguous()

    b_mask_i8 = torch.empty((b_size, seq_len), device=dev, dtype=torch.int8, requires_grad=False)
    l_close_i64 = torch.empty((b_size, seq_len), device=dev, dtype=torch.int64, requires_grad=False)
    closed_cnt = torch.empty((b_size, seq_len), device=dev, dtype=torch.int64, requires_grad=False)
    final_plen = torch.empty_like(plen_c)
    final_pent = torch.empty_like(pent_c)
    final_pdel_i8 = torch.empty_like(pdel_c)

    _surprise_patcher_boundaries_kernel[(b_size,)](
        ent_c, bid_c, pad_c, del_c, th_delta_c,
        plen_c, pent_c, pdel_c,
        b_mask_i8, l_close_i64, closed_cnt,
        final_plen, final_pent, final_pdel_i8,
        seq_len,
        ent_c.stride(0), ent_c.stride(1),
        bid_c.stride(0), bid_c.stride(1),
        pad_c.stride(0), pad_c.stride(1),
        del_c.stride(0), del_c.stride(1),
        b_mask_i8.stride(0), b_mask_i8.stride(1),
        PATCH_L_MIN=int(patch_l_min),
        PATCH_L_MAX=int(patch_l_max),
        DELIM_MIN=int(max(3, patch_l_min)),
        NEWLINE_ID=int(newline_id),
        num_warps=1,
    )

    h_c = h_norm.contiguous()
    ha_c = init_patch_acc.contiguous()
    z_mean_seq = torch.empty((b_size, seq_len, d_byte), device=dev, dtype=dt, requires_grad=False)
    final_patch_acc = torch.empty_like(ha_c)
    block_db = min(128, max(16, triton.next_power_of_2(d_byte)))
    _patch_segment_mean_kernel[(b_size, triton.cdiv(d_byte, block_db))](
        h_c, ha_c, pad_c, b_mask_i8, l_close_i64,
        z_mean_seq, final_patch_acc,
        seq_len, d_byte,
        h_c.stride(0), h_c.stride(1), h_c.stride(2),
        ha_c.stride(0), ha_c.stride(1),
        pad_c.stride(0), pad_c.stride(1),
        BLOCK_D=block_db,
        num_warps=4,
    )

    sk_c = sketch_seq.contiguous()
    sa_c = init_sketch_acc.contiguous()
    sk_mean_seq = torch.empty((b_size, seq_len, d_sketch), device=dev, dtype=dt, requires_grad=False)
    final_sketch_acc = torch.empty_like(sa_c)
    block_ds = min(128, max(16, triton.next_power_of_2(d_sketch)))
    _patch_segment_mean_kernel[(b_size, triton.cdiv(d_sketch, block_ds))](
        sk_c, sa_c, pad_c, b_mask_i8, l_close_i64,
        sk_mean_seq, final_sketch_acc,
        seq_len, d_sketch,
        sk_c.stride(0), sk_c.stride(1), sk_c.stride(2),
        sa_c.stride(0), sa_c.stride(1),
        pad_c.stride(0), pad_c.stride(1),
        BLOCK_D=block_ds,
        num_warps=4,
    )

    return (
        b_mask_i8.to(torch.bool),
        closed_cnt,
        z_mean_seq,
        sk_mean_seq,
        l_close_i64.to(dt),
        final_patch_acc,
        final_sketch_acc,
        final_plen,
        final_pent,
        final_pdel_i8.to(torch.bool),
    )


@torch.no_grad()
def triton_implicit_euler_spring_update(
    W: torch.Tensor,
    W0: torch.Tensor,
    K: torch.Tensor,
    U: torch.Tensor,
    grad: torch.Tensor,
    activity_in: torch.Tensor,
    lr: float | torch.Tensor,
    e_norm_ema: torch.Tensor,
    cfg: SpringV6Config,
    alpha_k_scale: float = 1.0,
    plasticity_scale: torch.Tensor | None = None,
    update_gate: torch.Tensor | None = None,
    k_update_gate: torch.Tensor | None = None,
) -> None:
    """In-place fused Triton row-wise Implicit Euler + quartic shield + stiffness update (`float32` master)."""
    _require_triton_cuda(W, "triton_implicit_euler_spring_update")
    if W.dtype != torch.float32:
        raise RuntimeError(f"triton_implicit_euler_spring_update requires float32 master tensors, got {W.dtype}.")
    if not (W.is_contiguous() and W0.is_contiguous() and K.is_contiguous() and U.is_contiguous()):
        raise RuntimeError("triton_implicit_euler_spring_update requires contiguous (W, W0, K, U) master tensors.")
    out_dim, in_dim = int(W.shape[0]), int(W.shape[1])
    if in_dim > 2048:
        raise RuntimeError(f"triton_implicit_euler_spring_update supports in_dim <= 2048, got in_dim={in_dim}.")
    dev = W.device

    lr_t = lr.to(device=dev, dtype=torch.float32) if isinstance(lr, torch.Tensor) else torch.tensor(float(lr), device=dev, dtype=torch.float32)
    eta_drive = lr_t if plasticity_scale is None else lr_t * torch.clamp(plasticity_scale.to(device=dev, dtype=torch.float32), 0.0, 1.0)
    g_err = torch.exp(-e_norm_ema.to(device=dev, dtype=torch.float32) / (2.0 * cfg.sigma_e * cfg.sigma_e))

    allowed_shapes = ((), (1,), (1, 1), (out_dim,), (out_dim, 1))
    gate = torch.ones((), device=dev, dtype=torch.float32) if update_gate is None else update_gate.to(device=dev, dtype=torch.float32)
    if gate.shape not in allowed_shapes:
        raise ValueError(f"update_gate shape must be one of {allowed_shapes}, got {tuple(gate.shape)}.")
    gate_1d = gate.contiguous().reshape(-1)
    if k_update_gate is None:
        kgate_1d = gate_1d
    else:
        kg_raw = k_update_gate.to(device=dev, dtype=torch.float32)
        if kg_raw.shape not in allowed_shapes:
            raise ValueError(f"k_update_gate shape must be one of {allowed_shapes}, got {tuple(kg_raw.shape)}.")
        kgate_1d = (gate_1d * kg_raw.contiguous().reshape(-1)).contiguous()
    stride_gate_r = 0 if gate_1d.numel() == 1 else 1
    stride_kgate_r = 0 if kgate_1d.numel() == 1 else 1

    g_c = grad.to(device=dev, dtype=torch.float32).contiguous()
    act_c = activity_in.to(device=dev, dtype=torch.float32).contiguous()
    block_n = max(16, triton.next_power_of_2(in_dim))
    warps = 8 if block_n >= 1024 else 4
    inv_2_sa2 = 1.0 / (2.0 * cfg.sigma_a * cfg.sigma_a)
    ak = float(cfg.alpha_k * alpha_k_scale)

    _implicit_euler_spring_update_kernel[(out_dim,)](
        W, W0, K, U,
        g_c, act_c, lr_t, eta_drive, g_err, gate_1d, kgate_1d,
        in_dim,
        1.0 / float(in_dim),
        W.stride(0), W.stride(1),
        g_c.stride(0), g_c.stride(1),
        stride_gate_r, stride_kgate_r,
        float(cfg.matrix_grad_clip),
        float(cfg.gamma),
        float(cfg.beta),
        float(cfg.shield_power),
        float(cfg.rho_u),
        float(cfg.u_floor),
        float(cfg.u_scale),
        float(cfg.eps_z),
        inv_2_sa2,
        ak,
        BLOCK_N=block_n,
        SHIELD_IS_4=(cfg.shield_power == 4.0),
        num_warps=warps,
    )


@torch.no_grad()
def triton_adaptive_spring_update(
    W: torch.Tensor,
    W0: torch.Tensor,
    K: torch.Tensor,
    U: torch.Tensor,
    adapt_r: torch.Tensor,
    adapt_c: torch.Tensor,
    adapt_m: torch.Tensor,
    adapt_s: torch.Tensor,
    adapt_s_glob: torch.Tensor,
    grad: torch.Tensor,
    activity_in: torch.Tensor,
    lr: float | torch.Tensor,
    e_norm_ema: torch.Tensor,
    cfg: SpringV6Config,
    alpha_k_scale: float = 1.0,
    plasticity_scale: torch.Tensor | None = None,
    update_gate: torch.Tensor | None = None,
    k_update_gate: torch.Tensor | None = None,
) -> None:
    """In-place fused Triton Level 7A Factored-RMS + Stiffness-Damped Momentum + Implicit Euler spring update."""
    _require_triton_cuda(W, "triton_adaptive_spring_update")
    if W.dtype != torch.float32:
        raise RuntimeError(f"triton_adaptive_spring_update requires float32 master tensors, got {W.dtype}.")
    if adapt_m.dtype not in (torch.float32, torch.bfloat16):
        raise RuntimeError(f"triton_adaptive_spring_update requires float32/bfloat16 momentum, got {adapt_m.dtype}.")
    if not (
        W.is_contiguous()
        and W0.is_contiguous()
        and K.is_contiguous()
        and U.is_contiguous()
        and adapt_m.is_contiguous()
    ):
        raise RuntimeError("triton_adaptive_spring_update requires contiguous (W, W0, K, U, adapt_m) tensors.")
    out_dim, in_dim = int(W.shape[0]), int(W.shape[1])
    if in_dim > 2048:
        raise RuntimeError(f"triton_adaptive_spring_update supports in_dim <= 2048, got in_dim={in_dim}.")
    dev = W.device

    lr_t = lr.to(device=dev, dtype=torch.float32) if isinstance(lr, torch.Tensor) else torch.tensor(float(lr), device=dev, dtype=torch.float32)
    eta_drive = lr_t if plasticity_scale is None else lr_t * torch.clamp(plasticity_scale.to(device=dev, dtype=torch.float32), 0.0, 1.0)
    g_err = torch.exp(-e_norm_ema.to(device=dev, dtype=torch.float32) / (2.0 * cfg.sigma_e * cfg.sigma_e))

    allowed_shapes = ((), (1,), (1, 1), (out_dim,), (out_dim, 1))
    gate = torch.ones((), device=dev, dtype=torch.float32) if update_gate is None else update_gate.to(device=dev, dtype=torch.float32)
    if gate.shape not in allowed_shapes:
        raise ValueError(f"update_gate shape must be one of {allowed_shapes}, got {tuple(gate.shape)}.")
    gate_1d = gate.contiguous().reshape(-1)
    if k_update_gate is None:
        kgate_1d = gate_1d
    else:
        kg_raw = k_update_gate.to(device=dev, dtype=torch.float32)
        if kg_raw.shape not in allowed_shapes:
            raise ValueError(f"k_update_gate shape must be one of {allowed_shapes}, got {tuple(kg_raw.shape)}.")
        kgate_1d = (gate_1d * kg_raw.contiguous().reshape(-1)).contiguous()
    stride_gate_r = 0 if gate_1d.numel() == 1 else 1
    stride_kgate_r = 0 if kgate_1d.numel() == 1 else 1

    # Vector-only 0-sync factored RMS statistics update (r, c, s, s_glob) in fp32 before single fused matrix launch
    g_c = grad.to(device=dev, dtype=torch.float32).contiguous()
    gate_row = gate_1d.expand(out_dim) if gate_1d.numel() == 1 else gate_1d
    g_glob = gate_row.mean()
    row_active = gate_row > 0.0

    s_next = torch.where(row_active, adapt_s + gate_row, adapt_s)
    s_glob_next = torch.where(g_glob > 0.0, adapt_s_glob + g_glob, adapt_s_glob)
    one_m_b2 = 1.0 - cfg.spring_beta2
    g_sq = g_c * g_c + 1e-30
    r_mean = g_sq.mean(dim=1)
    c_mean = g_sq.mean(dim=0)
    r_alpha = one_m_b2 * gate_row
    c_alpha = one_m_b2 * g_glob
    r_next = torch.where(row_active, (1.0 - r_alpha) * adapt_r + r_alpha * r_mean, adapt_r)
    c_next = torch.where(g_glob > 0.0, (1.0 - c_alpha) * adapt_c + c_alpha * c_mean, adapt_c)

    adapt_r.copy_(r_next)
    adapt_c.copy_(c_next)
    adapt_s.copy_(s_next)
    adapt_s_glob.copy_(s_glob_next)

    b2_t = torch.tensor(cfg.spring_beta2, device=dev, dtype=torch.float32)
    b2_row = (1.0 - torch.pow(b2_t, torch.clamp(s_next, min=1.0))).clamp(min=1e-12)
    b2_glob = (1.0 - torch.pow(b2_t, torch.clamp(s_glob_next, min=1.0))).clamp(min=1e-12)
    r_hat = (r_next / b2_row).contiguous()
    c_hat = (c_next / b2_glob).contiguous()
    r_hat_mean = r_hat.mean().clamp(min=1e-12).contiguous()

    if cfg.spring_beta1 > 0.0:
        b1_t = torch.tensor(cfg.spring_beta1, device=dev, dtype=torch.float32)
        b1_corr = (1.0 - torch.pow(b1_t, torch.clamp(s_next, min=1.0))).clamp(min=1e-12).contiguous()
    else:
        b1_corr = torch.ones((out_dim,), device=dev, dtype=torch.float32)

    act_c = activity_in.to(device=dev, dtype=torch.float32).contiguous()
    block_n = max(16, triton.next_power_of_2(in_dim))
    warps = 8 if block_n >= 1024 else 4
    inv_2_sa2 = 1.0 / (2.0 * cfg.sigma_a * cfg.sigma_a)
    ak = float(cfg.alpha_k * alpha_k_scale)

    _adaptive_spring_update_kernel[(out_dim,)](
        W, W0, K, U, adapt_m,
        g_c, act_c, r_hat, c_hat, r_hat_mean, b1_corr,
        lr_t, eta_drive, g_err, gate_1d, kgate_1d,
        in_dim,
        1.0 / float(in_dim),
        W.stride(0), W.stride(1),
        adapt_m.stride(0), adapt_m.stride(1),
        g_c.stride(0), g_c.stride(1),
        stride_gate_r, stride_kgate_r,
        float(cfg.matrix_grad_clip),
        float(cfg.gamma),
        float(cfg.beta),
        float(cfg.shield_power),
        float(cfg.rho_u),
        float(cfg.u_floor),
        float(cfg.u_scale),
        float(cfg.eps_z),
        inv_2_sa2,
        ak,
        float(cfg.spring_beta1),
        float(cfg.spring_rms_eps),
        float(cfg.spring_rms_clip),
        float(cfg.spring_momentum_k_damp),
        float(cfg.spring_eta_adapt_scale),
        BLOCK_N=block_n,
        SHIELD_IS_4=(cfg.shield_power == 4.0),
        num_warps=warps,
    )


@torch.no_grad()
def triton_adaptive_spring_vector_update(
    b: torch.Tensor,
    b0: torch.Tensor,
    kb: torch.Tensor,
    adapt_v: torch.Tensor,
    adapt_m: torch.Tensor,
    adapt_s: torch.Tensor,
    grad: torch.Tensor,
    lr: float | torch.Tensor,
    e_norm_ema: torch.Tensor,
    cfg: SpringV6Config,
    alpha_k_scale: float = 1.0,
    k_cap: torch.Tensor | None = None,
    plasticity_scale: torch.Tensor | None = None,
    update_gate: torch.Tensor | None = None,
) -> None:
    """In-place single-launch Triton Level 7B adaptive RMS + stiffness-damped momentum update for `SpringVector`."""
    _require_triton_cuda(b, "triton_adaptive_spring_vector_update")
    if b.dtype != torch.float32:
        raise RuntimeError(f"triton_adaptive_spring_vector_update requires float32 master tensors, got {b.dtype}.")
    if b.ndim != 1:
        raise ValueError(f"triton_adaptive_spring_vector_update requires 1D tensors, got shape {tuple(b.shape)}.")
    if not (
        b.is_contiguous()
        and b0.is_contiguous()
        and kb.is_contiguous()
        and adapt_v.is_contiguous()
        and adapt_m.is_contiguous()
        and adapt_s.is_contiguous()
    ):
        raise RuntimeError(
            "triton_adaptive_spring_vector_update requires contiguous (b, b0, kb, adapt_v, adapt_m, adapt_s) tensors."
        )
    dim = int(b.shape[0])
    if dim < 1 or dim > 2048:
        raise RuntimeError(f"triton_adaptive_spring_vector_update supports 1 <= dim <= 2048, got dim={dim}.")
    for name_t, tensor_t in (
        ("b0", b0),
        ("kb", kb),
        ("adapt_v", adapt_v),
        ("adapt_m", adapt_m),
        ("adapt_s", adapt_s),
    ):
        if tensor_t.dtype != torch.float32 or tensor_t.shape != b.shape:
            raise ValueError(
                f"triton_adaptive_spring_vector_update expects {name_t} float32 shape {tuple(b.shape)}, "
                f"got {tensor_t.dtype} {tuple(tensor_t.shape)}."
            )
    if grad.shape != b.shape:
        raise ValueError(
            f"triton_adaptive_spring_vector_update expects grad shape {tuple(b.shape)}, got {tuple(grad.shape)}."
        )
    dev = b.device

    lr_t = lr.to(device=dev, dtype=torch.float32) if isinstance(lr, torch.Tensor) else torch.tensor(float(lr), device=dev, dtype=torch.float32)
    eta_drive = lr_t if plasticity_scale is None else lr_t * torch.clamp(plasticity_scale.to(device=dev, dtype=torch.float32), 0.0, 1.0)
    g_err = torch.exp(-e_norm_ema.to(device=dev, dtype=torch.float32) / (2.0 * cfg.sigma_e * cfg.sigma_e))

    allowed_shapes = ((), (1,), (dim,))
    gate = torch.ones((), device=dev, dtype=torch.float32) if update_gate is None else update_gate.to(device=dev, dtype=torch.float32)
    if gate.shape not in allowed_shapes:
        raise ValueError(f"update_gate shape must be one of {allowed_shapes}, got {tuple(gate.shape)}.")
    gate_1d = gate.contiguous().reshape(-1)
    stride_gate = 0 if gate_1d.numel() == 1 else 1

    has_k_cap = k_cap is not None
    if has_k_cap:
        kc_t = k_cap.to(device=dev, dtype=torch.float32)
        if kc_t.shape not in allowed_shapes:
            raise ValueError(f"k_cap shape must be one of {allowed_shapes}, got {tuple(kc_t.shape)}.")
        kcap_1d = kc_t.contiguous().reshape(-1)
        stride_kcap = 0 if kcap_1d.numel() == 1 else 1
    else:
        kcap_1d = lr_t
        stride_kcap = 0

    g_c = grad.to(device=dev, dtype=torch.float32).contiguous()
    block_n = max(16, triton.next_power_of_2(dim))
    warps = 8 if block_n >= 1024 else 4
    inv_2_sa2 = 1.0 / (2.0 * cfg.sigma_a * cfg.sigma_a)
    ak = float(cfg.alpha_k * alpha_k_scale)
    has_beta1 = cfg.spring_beta1 > 0.0
    log_beta1 = math.log(cfg.spring_beta1) if has_beta1 else 0.0
    log_beta2 = math.log(cfg.spring_beta2)

    _adaptive_spring_vector_update_kernel[(1,)](
        b, b0, kb, adapt_v, adapt_m, adapt_s,
        g_c, lr_t, eta_drive, g_err, gate_1d, kcap_1d,
        dim,
        stride_gate,
        stride_kcap,
        float(cfg.matrix_grad_clip),
        float(cfg.gamma),
        float(cfg.beta),
        float(cfg.shield_power),
        inv_2_sa2,
        ak,
        float(cfg.spring_beta1),
        float(cfg.spring_beta2),
        log_beta1,
        log_beta2,
        float(cfg.spring_rms_eps),
        float(cfg.spring_rms_clip),
        float(cfg.spring_momentum_k_damp),
        float(cfg.spring_eta_adapt_scale),
        BLOCK_N=block_n,
        HAS_BETA1=has_beta1,
        HAS_K_CAP=has_k_cap,
        SHIELD_IS_4=(cfg.shield_power == 4.0),
        num_warps=warps,
    )

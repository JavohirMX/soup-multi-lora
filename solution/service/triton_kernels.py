"""Turing (sm_75, <= 64 KB SRAM) Triton kernels for zero-padding attention, CE, SGMV, RMSNorm, and AdamW.

All kernels have strict bounds and pure-PyTorch reference equivalents so CPU tests and non-CUDA
environments run seamlessly, and every kernel is individually toggleable via SOUP_* env flags.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    import xformers.ops as _xf_ops
    from xformers.ops.fmha.attn_bias import BlockDiagonalCausalMask as _XFBlockDiagMask

    _HAS_XFORMERS = True
except Exception:
    _xf_ops = None
    _XFBlockDiagMask = None
    _HAS_XFORMERS = False


def has_xformers() -> bool:
    return _HAS_XFORMERS


def make_varlen_tile_plan(
    cu_seqlens: torch.Tensor,
    block_m: int = 32,
    block_n: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build compact per-tile (seq_start, seq_end, local_offset) plans for varlen FlashAttention.

    Works on CPU or CUDA; takes cu_seqlens [B + 1] and emits 6 int32 tensors on the same device.
    """
    cs = cu_seqlens.tolist()
    q_s, q_e, q_m0 = [], [], []
    kv_s, kv_e, kv_n0 = [], [], []
    for i in range(len(cs) - 1):
        s, e = int(cs[i]), int(cs[i + 1])
        L = e - s
        for m0 in range(0, L, block_m):
            q_s.append(s)
            q_e.append(e)
            q_m0.append(m0)
        for n0 in range(0, L, block_n):
            kv_s.append(s)
            kv_e.append(e)
            kv_n0.append(n0)
    dev = cu_seqlens.device
    return (
        torch.tensor(q_s, dtype=torch.int32, device=dev),
        torch.tensor(q_e, dtype=torch.int32, device=dev),
        torch.tensor(q_m0, dtype=torch.int32, device=dev),
        torch.tensor(kv_s, dtype=torch.int32, device=dev),
        torch.tensor(kv_e, dtype=torch.int32, device=dev),
        torch.tensor(kv_n0, dtype=torch.int32, device=dev),
    )


def make_sgmv_tile_plan(
    segs: list[tuple[int, int, object]],
    block_m: int = 64,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build tile metadata for zero-copy Segmented Multi-LoRA (SGMV).

    Returns (tile_seg, tile_start, tile_end, seg_tile_start, seg_tile_end) as int32 tensors.
    """
    t_seg, t_s, t_e = [], [], []
    seg_ts, seg_te = [], []
    k = 0
    for seg_idx, (s, e, _) in enumerate(segs):
        seg_ts.append(k)
        for p in range(s, e, block_m):
            t_seg.append(seg_idx)
            t_s.append(p)
            t_e.append(min(p + block_m, e))
            k += 1
        seg_te.append(k)
    return (
        torch.tensor(t_seg, dtype=torch.int32, device=device),
        torch.tensor(t_s, dtype=torch.int32, device=device),
        torch.tensor(t_e, dtype=torch.int32, device=device),
        torch.tensor(seg_ts, dtype=torch.int32, device=device),
        torch.tensor(seg_te, dtype=torch.int32, device=device),
    )


if _HAS_TRITON:

    @triton.jit
    def _varlen_attn_fwd_k(
        q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr,
        q_s_ptr, q_e_ptr, q_m0_ptr,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        stride_ot, stride_oh, stride_od,
        stride_lt, stride_lh,
        sm_scale,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        hq = tl.program_id(1)
        hkv = hq // GQA_GROUP

        seq_s = tl.load(q_s_ptr + pid_t)
        seq_e = tl.load(q_e_ptr + pid_t)
        m0 = tl.load(q_m0_ptr + pid_t)
        seq_len = seq_e - seq_s

        offs_m = m0 + tl.arange(0, BLOCK_M)
        q_idx = seq_s + offs_m
        q_mask = q_idx < seq_e
        offs_d = tl.arange(0, HEAD_DIM)

        q = tl.load(
            q_ptr + q_idx[:, None] * stride_qt + hq * stride_qh + offs_d[None, :] * stride_qd,
            mask=q_mask[:, None],
            other=0.0,
        )

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        n_limit = tl.minimum(seq_len, m0 + BLOCK_M)
        offs_n_base = tl.arange(0, BLOCK_N)

        for n0 in range(0, n_limit, BLOCK_N):
            offs_n = n0 + offs_n_base
            k_idx = seq_s + offs_n
            k_mask = k_idx < seq_e

            k_t = tl.load(
                k_ptr + k_idx[None, :] * stride_kt + hkv * stride_kh + offs_d[:, None] * stride_kd,
                mask=k_mask[None, :],
                other=0.0,
            )
            v_b = tl.load(
                v_ptr + k_idx[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :] * stride_vd,
                mask=k_mask[:, None],
                other=0.0,
            )

            qk = tl.dot(q, k_t) * sm_scale
            valid = (offs_m[:, None] >= offs_n[None, :]) & k_mask[None, :] & q_mask[:, None]
            qk_masked = tl.where(valid, qk, -float("inf"))

            row_max = tl.max(qk_masked, axis=1)
            m_ij = tl.where(q_mask, tl.maximum(m_i, row_max), 0.0)
            p = tl.where(valid, tl.exp(qk_masked - m_ij[:, None]), 0.0)
            alpha = tl.where(q_mask, tl.exp(m_i - m_ij), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v_b)
            m_i = m_ij

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        o_val = (acc * inv_l[:, None]).to(tl.float16)
        lse_val = tl.where(q_mask & (l_i > 0.0), m_i + tl.log(l_i), 0.0)

        tl.store(
            o_ptr + q_idx[:, None] * stride_ot + hq * stride_oh + offs_d[None, :] * stride_od,
            o_val,
            mask=q_mask[:, None],
        )
        tl.store(
            lse_ptr + q_idx * stride_lt + hq * stride_lh,
            lse_val,
            mask=q_mask,
        )

    @triton.jit
    def _varlen_attn_bwd_delta_k(
        o_ptr, do_ptr, delta_ptr, T,
        stride_ot, stride_oh, stride_od,
        stride_dot, stride_doh, stride_dod,
        stride_dt, stride_dh,
        HEAD_DIM: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        hq = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = offs_t < T
        offs_d = tl.arange(0, HEAD_DIM)
        o = tl.load(
            o_ptr + offs_t[:, None] * stride_ot + hq * stride_oh + offs_d[None, :] * stride_od,
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            do_ptr + offs_t[:, None] * stride_dot + hq * stride_doh + offs_d[None, :] * stride_dod,
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        d = tl.sum(o * do, axis=1)
        tl.store(delta_ptr + offs_t * stride_dt + hq * stride_dh, d, mask=t_mask)

    @triton.jit
    def _varlen_attn_bwd_dkdv_k(
        q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
        kv_s_ptr, kv_e_ptr, kv_n0_ptr,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        stride_dot, stride_doh, stride_dod,
        stride_lt, stride_lh,
        stride_dt, stride_dh,
        stride_dkt, stride_dkh, stride_dkd,
        stride_dvt, stride_dvh, stride_dvd,
        sm_scale,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        hkv = tl.program_id(1)

        seq_s = tl.load(kv_s_ptr + pid_t)
        seq_e = tl.load(kv_e_ptr + pid_t)
        n0 = tl.load(kv_n0_ptr + pid_t)
        seq_len = seq_e - seq_s

        offs_n = n0 + tl.arange(0, BLOCK_N)
        k_idx = seq_s + offs_n
        k_mask = k_idx < seq_e
        offs_d = tl.arange(0, HEAD_DIM)

        k = tl.load(
            k_ptr + k_idx[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :] * stride_kd,
            mask=k_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            v_ptr + k_idx[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :] * stride_vd,
            mask=k_mask[:, None],
            other=0.0,
        )
        k_t = tl.trans(k)
        v_t = tl.trans(v)

        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

        m_start = (n0 // BLOCK_M) * BLOCK_M
        offs_m_base = tl.arange(0, BLOCK_M)

        for g in range(GQA_GROUP):
            hq = hkv * GQA_GROUP + g
            for m0 in range(m_start, seq_len, BLOCK_M):
                offs_m = m0 + offs_m_base
                q_idx = seq_s + offs_m
                q_mask = q_idx < seq_e

                q = tl.load(
                    q_ptr + q_idx[:, None] * stride_qt + hq * stride_qh + offs_d[None, :] * stride_qd,
                    mask=q_mask[:, None],
                    other=0.0,
                )
                do = tl.load(
                    do_ptr + q_idx[:, None] * stride_dot + hq * stride_doh + offs_d[None, :] * stride_dod,
                    mask=q_mask[:, None],
                    other=0.0,
                )
                lse = tl.load(lse_ptr + q_idx * stride_lt + hq * stride_lh, mask=q_mask, other=0.0)
                delta = tl.load(delta_ptr + q_idx * stride_dt + hq * stride_dh, mask=q_mask, other=0.0)

                qk = tl.dot(q, k_t) * sm_scale
                valid = (offs_m[:, None] >= offs_n[None, :]) & q_mask[:, None] & k_mask[None, :]
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dv += tl.dot(tl.trans(p.to(tl.float16)), do)

                dp = tl.dot(do, v_t)
                ds = tl.where(valid, p * (dp - delta[:, None]) * sm_scale, 0.0)
                dk += tl.dot(tl.trans(ds.to(tl.float16)), q)

        tl.store(
            dk_ptr + k_idx[:, None] * stride_dkt + hkv * stride_dkh + offs_d[None, :] * stride_dkd,
            dk.to(tl.float16),
            mask=k_mask[:, None],
        )
        tl.store(
            dv_ptr + k_idx[:, None] * stride_dvt + hkv * stride_dvh + offs_d[None, :] * stride_dvd,
            dv.to(tl.float16),
            mask=k_mask[:, None],
        )

    @triton.jit
    def _varlen_attn_bwd_dq_k(
        q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr,
        q_s_ptr, q_e_ptr, q_m0_ptr,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        stride_dot, stride_doh, stride_dod,
        stride_lt, stride_lh,
        stride_dt, stride_dh,
        stride_dqt, stride_dqh, stride_dqd,
        sm_scale,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        hq = tl.program_id(1)
        hkv = hq // GQA_GROUP

        seq_s = tl.load(q_s_ptr + pid_t)
        seq_e = tl.load(q_e_ptr + pid_t)
        m0 = tl.load(q_m0_ptr + pid_t)
        seq_len = seq_e - seq_s

        offs_m = m0 + tl.arange(0, BLOCK_M)
        q_idx = seq_s + offs_m
        q_mask = q_idx < seq_e
        offs_d = tl.arange(0, HEAD_DIM)

        q = tl.load(
            q_ptr + q_idx[:, None] * stride_qt + hq * stride_qh + offs_d[None, :] * stride_qd,
            mask=q_mask[:, None],
            other=0.0,
        )
        do = tl.load(
            do_ptr + q_idx[:, None] * stride_dot + hq * stride_doh + offs_d[None, :] * stride_dod,
            mask=q_mask[:, None],
            other=0.0,
        )
        lse = tl.load(lse_ptr + q_idx * stride_lt + hq * stride_lh, mask=q_mask, other=0.0)
        delta = tl.load(delta_ptr + q_idx * stride_dt + hq * stride_dh, mask=q_mask, other=0.0)

        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        n_limit = tl.minimum(seq_len, m0 + BLOCK_M)
        offs_n_base = tl.arange(0, BLOCK_N)

        for n0 in range(0, n_limit, BLOCK_N):
            offs_n = n0 + offs_n_base
            k_idx = seq_s + offs_n
            k_mask = k_idx < seq_e

            k = tl.load(
                k_ptr + k_idx[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :] * stride_kd,
                mask=k_mask[:, None],
                other=0.0,
            )
            v = tl.load(
                v_ptr + k_idx[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :] * stride_vd,
                mask=k_mask[:, None],
                other=0.0,
            )

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            valid = (offs_m[:, None] >= offs_n[None, :]) & q_mask[:, None] & k_mask[None, :]
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = tl.where(valid, p * (dp - delta[:, None]) * sm_scale, 0.0)
            dq += tl.dot(ds.to(tl.float16), k)

        tl.store(
            dq_ptr + q_idx[:, None] * stride_dqt + hq * stride_dqh + offs_d[None, :] * stride_dqd,
            dq.to(tl.float16),
            mask=q_mask[:, None],
        )

    @triton.jit
    def _ce_vocab_fwd_step_k(
        lg_ptr, tgt_ptr, m_ptr, s_ptr, tval_ptr,
        stride_m, v_start, v_len,
        BLOCK: tl.constexpr,
    ):
        """Online logsumexp update across one vocabulary slice [v_start, v_start + v_len)."""
        row = tl.program_id(0)
        base = lg_ptr + row * stride_m
        m_val = tl.load(m_ptr + row)
        s_val = tl.load(s_ptr + row)

        for off in range(0, v_len, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < v_len
            x = tl.load(base + cols, mask=mask, other=-float("inf")).to(tl.float32)
            b_max = tl.max(x, axis=0)
            new_m = tl.maximum(m_val, b_max)
            s_val = s_val * tl.exp(m_val - new_m) + tl.sum(tl.where(mask, tl.exp(x - new_m), 0.0), axis=0)
            m_val = new_m

        tl.store(m_ptr + row, m_val)
        tl.store(s_ptr + row, s_val)

        t_idx = tl.load(tgt_ptr + row)
        if t_idx >= v_start and t_idx < v_start + v_len:
            tv = tl.load(base + (t_idx - v_start)).to(tl.float32)
            tl.store(tval_ptr + row, tv)

    @triton.jit
    def _ce_vocab_bwd_inplace_k(
        lg_ptr, tgt_ptr, lse_ptr, g_ptr,
        stride_m, v_start, v_len,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        base = lg_ptr + row * stride_m
        lse = tl.load(lse_ptr + row)
        t_idx = tl.load(tgt_ptr + row)
        g = tl.load(g_ptr + row)
        for off in range(0, v_len, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < v_len
            x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
            p = tl.exp(x - lse)
            p = tl.where((v_start + cols) == t_idx, p - 1.0, p) * g
            tl.store(base + cols, p.to(tl.float16), mask=mask)

    @triton.jit
    def _sgmv_tile_gemm_k(
        x_ptr, w_ptr, y_ptr,
        t_seg_ptr, t_s_ptr, t_e_ptr,
        stride_xm, stride_xk,
        stride_ws, stride_wk, stride_wn,
        stride_ym, stride_yn,
        K, N,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-copy segmented matmul: y[s:e, :N] = x[s:e, :K] @ w[seg, :K, :N]."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        seg = tl.load(t_seg_ptr + pid_m)
        row_s = tl.load(t_s_ptr + pid_m)
        row_e = tl.load(t_e_ptr + pid_m)

        offs_m = row_s + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < row_e
        n_mask = offs_n < N

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        w_base = w_ptr + seg * stride_ws

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_tile = tl.load(
                w_base + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc += tl.dot(x_tile, w_tile)

        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
            acc.to(tl.float16),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _sgmv_tile_add_out_k(
        x_ptr, w_ptr, base_ptr, y_ptr,
        t_seg_ptr, t_s_ptr, t_e_ptr,
        stride_xm, stride_xk,
        stride_ws, stride_wk, stride_wn,
        stride_bm, stride_bn,
        stride_ym, stride_yn,
        K, N,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-clone segmented matmul-add: y[s:e, :N] = base[s:e, :N] + x[s:e, :K] @ w[seg, :K, :N]."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        seg = tl.load(t_seg_ptr + pid_m)
        row_s = tl.load(t_s_ptr + pid_m)
        row_e = tl.load(t_e_ptr + pid_m)

        offs_m = row_s + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < row_e
        n_mask = offs_n < N

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        w_base = w_ptr + seg * stride_ws

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_tile = tl.load(
                w_base + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc += tl.dot(x_tile, w_tile)

        b_prev = tl.load(
            base_ptr + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
            (b_prev + acc).to(tl.float16),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _sgmv_dw_k(
        x_ptr, dy_ptr, dw_ptr,
        seg_ts_ptr, seg_te_ptr, t_s_ptr, t_e_ptr,
        stride_xm, stride_xk,
        stride_dym, stride_dyn,
        stride_ws, stride_wk, stride_wn,
        K, N,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-atomic segmented weight gradient: dw[seg, :K, :N] = x[s:e, :K]^T @ dy[s:e, :N]."""
        pid_s = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_n = tl.program_id(2)

        ts = tl.load(seg_ts_ptr + pid_s)
        te = tl.load(seg_te_ptr + pid_s)

        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        k_mask = offs_k < K
        n_mask = offs_n < N

        acc = tl.zeros([BLOCK_K, BLOCK_N], dtype=tl.float32)
        offs_m_base = tl.arange(0, BLOCK_M)

        for tid in range(ts, te):
            row_s = tl.load(t_s_ptr + tid)
            row_e = tl.load(t_e_ptr + tid)
            offs_m = row_s + offs_m_base
            m_mask = offs_m < row_e

            xt = tl.load(
                x_ptr + offs_k[:, None] * stride_xk + offs_m[None, :] * stride_xm,
                mask=k_mask[:, None] & m_mask[None, :],
                other=0.0,
            )
            dy = tl.load(
                dy_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn,
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc += tl.dot(xt, dy)

        tl.store(
            dw_ptr + pid_s * stride_ws + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
            acc.to(tl.float16),
            mask=k_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _fused_add_rms_fwd_k(
        h_ptr, d_ptr, w_ptr, h_out_ptr, x_out_ptr, rstd_ptr,
        stride_hm, stride_dm, stride_hom, stride_xom,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        h = tl.load(h_ptr + row * stride_hm + cols, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(d_ptr + row * stride_dm + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        hn = (h + d).to(tl.float16)
        tl.store(h_out_ptr + row * stride_hom + cols, hn, mask=mask)
        xf = hn.to(tl.float32)
        var = tl.sum(xf * xf, axis=0) / D
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        u = (xf * rstd).to(tl.float16)
        tl.store(x_out_ptr + row * stride_xom + cols, u * w, mask=mask)

    @triton.jit
    def _fused_add_rms_bwd_k(
        dx_ptr, dh_out_ptr, h_out_ptr, w_ptr, rstd_ptr, dh_in_ptr,
        stride_dxm, stride_dhom, stride_hom, stride_dhim,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        dx = tl.load(dx_ptr + row * stride_dxm + cols, mask=mask, other=0.0)
        dh_out = tl.load(dh_out_ptr + row * stride_dhom + cols, mask=mask, other=0.0).to(tl.float32)
        hn = tl.load(h_out_ptr + row * stride_hom + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        rstd = tl.load(rstd_ptr + row)

        u = hn * rstd
        dx_f = (dx * w).to(tl.float32)
        mean_du = tl.sum(dx_f * u, axis=0) / D
        dh_rms = rstd * (dx_f - u * mean_du)
        dh_tot = (dh_out + dh_rms).to(tl.float16)
        tl.store(dh_in_ptr + row * stride_dhim + cols, dh_tot, mask=mask)

    @triton.jit
    def _unscale_norm_k(
        g_ptr, n_elems, inv_scale, inf_ptr, norm_sq_ptr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        finite = (g == g) & (tl.abs(g) < float("inf"))
        if tl.sum(tl.where(mask & (~finite), 1, 0), axis=0) > 0:
            tl.atomic_xchg(inf_ptr, 1)
        gu = g * inv_scale
        tl.store(g_ptr + offs, gu, mask=mask)
        sq = tl.sum(tl.where(mask, gu * gu, 0.0), axis=0)
        tl.atomic_add(norm_sq_ptr, sq)

    @triton.jit
    def _fused_clip_adamw_k(
        p_ptr, g_ptr, m_ptr, v_ptr, norm_sq_ptr,
        n_elems, lr, wd, beta1, beta2, eps, bc1, inv_sqrt_bc2, max_norm,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems

        total_norm = tl.sqrt(tl.load(norm_sq_ptr))
        clip_coef = tl.minimum(1.0, max_norm / (total_norm + 1e-6))

        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0) * clip_coef
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)

        p = p * (1.0 - lr * wd)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
        p = p - (lr / bc1) * (m / denom)

        tl.store(p_ptr + offs, p, mask=mask)
        tl.store(m_ptr + offs, m, mask=mask)
        tl.store(v_ptr + offs, v, mask=mask)


class VarlenFlashAttention(torch.autograd.Function):
    """Causal Varlen FlashAttention-2 with native GQA tuned for Turing sm_75 (64x32)."""

    @staticmethod
    def forward(ctx, q, k, v, q_s, q_e, q_m0, kv_s, kv_e, kv_n0):
        T, H_q, D = q.shape
        H_kv = k.shape[1]
        gqa_group = H_q // H_kv
        sm_scale = 1.0 / math.sqrt(D)
        o = torch.empty_like(q)
        lse = torch.empty((T, H_q), dtype=torch.float32, device=q.device)
        n_q_tiles = q_s.shape[0]
        _varlen_attn_fwd_k[(n_q_tiles, H_q)](
            q, k, v, o, lse,
            q_s, q_e, q_m0,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            lse.stride(0), lse.stride(1),
            sm_scale,
            GQA_GROUP=gqa_group,
            HEAD_DIM=D,
            BLOCK_M=32,
            BLOCK_N=32,
            num_warps=4,
            num_stages=1,
        )
        ctx.save_for_backward(q, k, v, o, lse, q_s, q_e, q_m0, kv_s, kv_e, kv_n0)
        ctx.sm_scale = sm_scale
        ctx.gqa_group = gqa_group
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, q_s, q_e, q_m0, kv_s, kv_e, kv_n0 = ctx.saved_tensors
        do = do.contiguous()
        T, H_q, D = q.shape
        H_kv = k.shape[1]
        delta = torch.empty((T, H_q), dtype=torch.float32, device=q.device)
        _varlen_attn_bwd_delta_k[(triton.cdiv(T, 16), H_q)](
            o, do, delta, T,
            o.stride(0), o.stride(1), o.stride(2),
            do.stride(0), do.stride(1), do.stride(2),
            delta.stride(0), delta.stride(1),
            HEAD_DIM=D,
            BLOCK_T=16,
            num_warps=4,
        )
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dq = torch.empty_like(q)

        _varlen_attn_bwd_dkdv_k[(kv_s.shape[0], H_kv)](
            q, k, v, do, lse, delta, dk, dv,
            kv_s, kv_e, kv_n0,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            do.stride(0), do.stride(1), do.stride(2),
            lse.stride(0), lse.stride(1),
            delta.stride(0), delta.stride(1),
            dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2),
            ctx.sm_scale,
            GQA_GROUP=ctx.gqa_group,
            HEAD_DIM=D,
            BLOCK_M=32,
            BLOCK_N=32,
            num_warps=4,
            num_stages=1,
        )
        _varlen_attn_bwd_dq_k[(q_s.shape[0], H_q)](
            q, k, v, do, lse, delta, dq,
            q_s, q_e, q_m0,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            do.stride(0), do.stride(1), do.stride(2),
            lse.stride(0), lse.stride(1),
            delta.stride(0), delta.stride(1),
            dq.stride(0), dq.stride(1), dq.stride(2),
            ctx.sm_scale,
            GQA_GROUP=ctx.gqa_group,
            HEAD_DIM=D,
            BLOCK_M=32,
            BLOCK_N=32,
            num_warps=4,
            num_stages=1,
        )
        return dq, dk, dv, None, None, None, None, None, None


def cutlass_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_i64: torch.Tensor | None = None,
    seqlens: list[int] | None = None,
    varlen_plan: tuple | None = None,
    backend: str = "auto",
) -> torch.Tensor:
    """Zero-padding causal GQA varlen attention supporting xformers, PyTorch NJT, Triton, and CPU reference.

    Args:
        q: [T, H_q, D]
        k: [T, H_kv, D]
        v: [T, H_kv, D]
        cu_seqlens: int32 [B + 1]
    """
    if q.device.type != "cuda":
        return varlen_attn_reference(q, k, v, cu_seqlens)

    if backend == "auto":
        if _HAS_XFORMERS:
            backend = "xformers"
        else:
            backend = "njt"

    rep = q.shape[1] // k.shape[1]

    if backend == "xformers" and _HAS_XFORMERS:
        if seqlens is None:
            cs = cu_seqlens.tolist()
            seqlens = [int(cs[i + 1] - cs[i]) for i in range(len(cs) - 1)]
        mask = _XFBlockDiagMask.from_seqlens(seqlens)
        if rep > 1:
            # Zero-copy GQA expand if xformers supports 5D or stride-0; fall back safely if needed
            k_in = k.repeat_interleave(rep, dim=1) if os.environ.get("SOUP_XF_REPEAT", "1") == "1" else k[:, :, None, :].expand(-1, -1, rep, -1).reshape(q.shape)
            v_in = v.repeat_interleave(rep, dim=1) if os.environ.get("SOUP_XF_REPEAT", "1") == "1" else v[:, :, None, :].expand(-1, -1, rep, -1).reshape(q.shape)
        else:
            k_in, v_in = k, v
        out = _xf_ops.memory_efficient_attention(
            q.unsqueeze(0),
            k_in.unsqueeze(0),
            v_in.unsqueeze(0),
            attn_bias=mask,
        )
        return out.squeeze(0)

    if backend == "njt":
        offs = cu_seqlens_i64 if cu_seqlens_i64 is not None else cu_seqlens.long()
        k_in = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_in = v.repeat_interleave(rep, dim=1) if rep > 1 else v
        qn = torch.nested.nested_tensor_from_jagged(q, offsets=offs).transpose(1, 2)
        kn = torch.nested.nested_tensor_from_jagged(k_in, offsets=offs).transpose(1, 2)
        vn = torch.nested.nested_tensor_from_jagged(v_in, offsets=offs).transpose(1, 2)
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(qn, kn, vn, is_causal=True)
        return out.transpose(1, 2).values()

    if _HAS_TRITON:
        if varlen_plan is None:
            varlen_plan = make_varlen_tile_plan(cu_seqlens, block_m=32, block_n=32)
        q_s, q_e, q_m0, kv_s, kv_e, kv_n0 = varlen_plan
        return VarlenFlashAttention.apply(q, k, v, q_s, q_e, q_m0, kv_s, kv_e, kv_n0)

    return varlen_attn_reference(q, k, v, cu_seqlens)


class VocabChunkedCE(torch.autograd.Function):
    """Vocab-chunked Cross-Entropy: keeps full token batch in cuBLAS while bounding logit VRAM to [N, v_chunk]."""

    @staticmethod
    def forward(ctx, h, W, tgt, v_chunk=8192):
        n, V = h.shape[0], W.shape[0]
        m = torch.full((n,), -float("inf"), dtype=torch.float32, device=h.device)
        s = torch.zeros((n,), dtype=torch.float32, device=h.device)
        tval = torch.zeros((n,), dtype=torch.float32, device=h.device)
        for vs in range(0, V, v_chunk):
            ve = min(vs + v_chunk, V)
            lg = h @ W[vs:ve].t()
            _ce_vocab_fwd_step_k[(n,)](
                lg, tgt, m, s, tval,
                lg.stride(0), vs, ve - vs,
                BLOCK=4096, num_warps=4,
            )
        lse = m + torch.log(s)
        out = lse - tval
        ctx.save_for_backward(h, W, tgt, lse)
        ctx.v_chunk = v_chunk
        return out

    @staticmethod
    def backward(ctx, g):
        h, W, tgt, lse = ctx.saved_tensors
        n, V = h.shape[0], W.shape[0]
        gh = torch.zeros_like(h)
        for vs in range(0, V, ctx.v_chunk):
            ve = min(vs + ctx.v_chunk, V)
            wv = W[vs:ve]
            lg = h @ wv.t()
            _ce_vocab_bwd_inplace_k[(n,)](
                lg, tgt, lse, g,
                lg.stride(0), vs, ve - vs,
                BLOCK=4096, num_warps=4,
            )
            gh.addmm_(lg, wv)
        return gh, None, None, None


class TritonSGMVOp(torch.autograd.Function):
    """Zero-copy, zero-clone Segmented Multi-LoRA matmul: y = x @ W_seg (or base_out + x @ W_seg)."""

    @staticmethod
    def forward(ctx, x, w_stack, t_seg, t_s, t_e, seg_ts, seg_te, base_out=None, all_cover=True):
        T, K = x.shape
        N = w_stack.shape[2]
        n_tiles = t_seg.shape[0]
        block_m = 64
        block_k = 16 if K <= 16 else 32
        block_n = 16 if N <= 16 else (32 if N <= 32 else 64)
        grid = (n_tiles, triton.cdiv(N, block_n))
        if base_out is None:
            y = torch.empty((T, N), dtype=x.dtype, device=x.device) if all_cover else torch.zeros((T, N), dtype=x.dtype, device=x.device)
            _sgmv_tile_gemm_k[grid](
                x, w_stack, y, t_seg, t_s, t_e,
                x.stride(0), x.stride(1),
                w_stack.stride(0), w_stack.stride(1), w_stack.stride(2),
                y.stride(0), y.stride(1),
                K, N,
                BLOCK_M=block_m, BLOCK_K=block_k, BLOCK_N=block_n,
                num_warps=4, num_stages=2,
            )
        else:
            # Zero-clone when every row is covered; partial coverage preserves uncovered base rows
            y = torch.empty_like(base_out) if all_cover else base_out.clone()
            _sgmv_tile_add_out_k[grid](
                x, w_stack, base_out, y, t_seg, t_s, t_e,
                x.stride(0), x.stride(1),
                w_stack.stride(0), w_stack.stride(1), w_stack.stride(2),
                base_out.stride(0), base_out.stride(1),
                y.stride(0), y.stride(1),
                K, N,
                BLOCK_M=block_m, BLOCK_K=block_k, BLOCK_N=block_n,
                num_warps=4, num_stages=2,
            )
        ctx.save_for_backward(x, w_stack, t_seg, t_s, t_e, seg_ts, seg_te)
        ctx.has_base = base_out is not None
        ctx.all_cover = all_cover
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w_stack, t_seg, t_s, t_e, seg_ts, seg_te = ctx.saved_tensors
        dy = dy.contiguous()
        T, K = x.shape
        S, _, N = w_stack.shape
        n_tiles = t_seg.shape[0]
        block_m = 64
        dx = torch.empty_like(x) if ctx.all_cover else torch.zeros_like(x)
        w_t = w_stack.transpose(1, 2).contiguous()  # (S, N, K)
        block_k_dx = 16 if K <= 16 else (32 if K <= 32 else 64)
        block_n_dx = 16 if N <= 16 else 32
        _sgmv_tile_gemm_k[(n_tiles, triton.cdiv(K, block_k_dx))](
            dy, w_t, dx, t_seg, t_s, t_e,
            dy.stride(0), dy.stride(1),
            w_t.stride(0), w_t.stride(1), w_t.stride(2),
            dx.stride(0), dx.stride(1),
            N, K,
            BLOCK_M=block_m, BLOCK_K=block_n_dx, BLOCK_N=block_k_dx,
            num_warps=4, num_stages=2,
        )
        dw = torch.empty_like(w_stack)
        bk_w = 16 if K <= 16 else 32
        bn_w = 16 if N <= 16 else (32 if N <= 32 else 64)
        _sgmv_dw_k[(S, triton.cdiv(K, bk_w), triton.cdiv(N, bn_w))](
            x, dy, dw, seg_ts, seg_te, t_s, t_e,
            x.stride(0), x.stride(1),
            dy.stride(0), dy.stride(1),
            dw.stride(0), dw.stride(1), dw.stride(2),
            K, N,
            BLOCK_M=block_m, BLOCK_K=bk_w, BLOCK_N=bn_w,
            num_warps=4, num_stages=2,
        )
        dbase = dy if ctx.has_base else None
        return dx, dw, None, None, None, None, None, dbase, None


class FusedAddRMSNormOp(torch.autograd.Function):
    """Fused residual add + RMSNorm: (h_next, x_norm) = rms_norm(h + delta, w, eps)."""

    @staticmethod
    def forward(ctx, h, delta, w, eps):
        T, D = h.shape
        h_out = torch.empty_like(h)
        x_out = torch.empty_like(h)
        rstd = torch.empty((T,), dtype=torch.float32, device=h.device)
        block_d = triton.next_power_of_2(D)
        _fused_add_rms_fwd_k[(T,)](
            h, delta, w, h_out, x_out, rstd,
            h.stride(0), delta.stride(0), h_out.stride(0), x_out.stride(0),
            eps, D=D, BLOCK_D=block_d, num_warps=4,
        )
        ctx.save_for_backward(h_out, w, rstd)
        return x_out, h_out

    @staticmethod
    def backward(ctx, dx_out, dh_out):
        h_out, w, rstd = ctx.saved_tensors
        T, D = h_out.shape
        if dh_out is None:
            dh_out = torch.zeros_like(h_out)
        if dx_out is None:
            dx_out = torch.zeros_like(h_out)
        dh_in = torch.empty_like(h_out)
        block_d = triton.next_power_of_2(D)
        _fused_add_rms_bwd_k[(T,)](
            dx_out.contiguous(), dh_out.contiguous(), h_out, w, rstd, dh_in,
            dx_out.stride(0), dh_out.stride(0), h_out.stride(0), dh_in.stride(0),
            D=D, BLOCK_D=block_d, num_warps=4,
        )
        return dh_in, dh_in, None, None


def fused_add_rms_norm(h: torch.Tensor, delta: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (x_norm, h_next) where h_next = h + delta and x_norm = rms(h_next, w, eps)."""
    if _HAS_TRITON and h.is_cuda and h.dtype == torch.float16:
        return FusedAddRMSNormOp.apply(h, delta, w, eps)
    h_next = h + delta
    dt = h_next.dtype
    xf = h_next.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(dt), h_next


def fused_unscale_and_norm(adapter, inv_scale: float, inf_buf: torch.Tensor, norm_sq_buf: torch.Tensor) -> None:
    """Check non-finite, unscale fp32 slab grads in place, and accumulate squared norm on CUDA via Triton."""
    block = 1024
    for p in adapter.params:
        if p.grad is None:
            continue
        g = p.grad
        n = g.numel()
        _unscale_norm_k[(triton.cdiv(n, block),)](
            g, n, inv_scale, inf_buf, norm_sq_buf, BLOCK=block, num_warps=4,
        )


def fused_clip_and_adamw(adapter, norm_sq_buf: torch.Tensor, max_norm: float = 1.0) -> None:
    """Clip fp32 slab grads, step AdamW (betas=(0.9,0.999), eps=1e-8, wd=0.01), and zero grads via Triton."""
    lr = float(adapter.lr)
    wd = 0.01
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    opt_state = adapter.opt.state
    block = 1024
    for p in adapter.params:
        st = opt_state.setdefault(p, {})
        if "step" not in st:
            st["step"] = torch.tensor(0.0, dtype=torch.float32)
            st["exp_avg"] = torch.zeros_like(p)
            st["exp_avg_sq"] = torch.zeros_like(p)
        step_t = st["step"]
        step_val = int(step_t.item()) + 1
        step_t.fill_(float(step_val))
        bc1 = 1.0 - beta1 ** step_val
        bc2 = 1.0 - beta2 ** step_val
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        g = p.grad
        if g is None:
            g = torch.zeros_like(p)
        n = p.numel()
        _fused_clip_adamw_k[(triton.cdiv(n, block),)](
            p, g, st["exp_avg"], st["exp_avg_sq"], norm_sq_buf,
            n, lr, wd, beta1, beta2, eps, bc1, inv_sqrt_bc2, max_norm,
            BLOCK=block, num_warps=4,
        )
        p.grad = None


def varlen_attn_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Exact CPU/PyTorch reference for causal varlen GQA attention (used for parity tests)."""
    H_q, H_kv = q.shape[1], k.shape[1]
    rep = H_q // H_kv
    cs = cu_seqlens.tolist()
    outs = []
    for i in range(len(cs) - 1):
        s, e = int(cs[i]), int(cs[i + 1])
        qi = q[s:e].transpose(0, 1).unsqueeze(0)  # [1, H_q, L, D]
        ki = k[s:e].repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0)
        vi = v[s:e].repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0)
        oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True)
        outs.append(oi.squeeze(0).transpose(0, 1))
    return torch.cat(outs, dim=0)

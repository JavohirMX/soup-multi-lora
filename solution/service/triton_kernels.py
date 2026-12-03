"""Turing (sm_75, <= 64 KB SRAM) Triton kernels for zero-padding attention, CE, and multi-LoRA SGMV.

All kernels have strict bounds and pure-PyTorch reference equivalents so CPU tests and non-CUDA
environments run seamlessly, and every kernel is individually toggleable via SOUP_* env flags.
"""
from __future__ import annotations

import math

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
    def _sgmv_tile_add_k(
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
        """Zero-copy segmented matmul-add: y[s:e, :N] += x[s:e, :K] @ w[seg, :K, :N]."""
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

        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
        y_prev = tl.load(y_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        tl.store(y_ptrs, (y_prev + acc).to(tl.float16), mask=m_mask[:, None] & n_mask[None, :])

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


class VarlenFlashAttention(torch.autograd.Function):
    """Causal Varlen FlashAttention-2 with native GQA tuned for Turing sm_75."""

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
    """Zero-copy Segmented Multi-LoRA matmul: y = x @ W_seg (or y_in + x @ W_seg)."""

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
            y = base_out.clone()
            _sgmv_tile_add_k[grid](
                x, w_stack, y, t_seg, t_s, t_e,
                x.stride(0), x.stride(1),
                w_stack.stride(0), w_stack.stride(1), w_stack.stride(2),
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

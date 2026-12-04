"""Frozen Qwen3 base with fused projections, compiled leaf base ops, and short-segment batched LoRA.

Tokens of all rows in a micro-batch are packed into one [T, hidden] tensor with rows of one adapter contiguous.
Base qkv and gate_up projections are fused at load time; pure-tensor norm, RoPE, and SwiGLU ops are compiled
with dynamic=True on CUDA (zero graph breaks). When >= 4 adapters share short segments (e.g. Tiny), LoRA runs
via tiled torch.bmm with fused QKV/GateUp A-bmm; long-segment multi-adapter micro-batches use direct F.linear.
"""
from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
TARGETS = ATTN + MLP

LORA_BMM_MIN = int(os.environ.get("SOUP_LORA_BMM_MIN", "4"))
LORA_BMM_MAX_AVG = int(os.environ.get("SOUP_LORA_BMM_MAX_AVG", "384"))
LORA_TILE_MAX = int(os.environ.get("SOUP_LORA_TILE_MAX", "512"))

from .triton_kernels import (
    _HAS_TRITON as _TRITON_AVAIL,
    TritonSGMVOp,
    VarlenFlashAttention,
    VocabChunkedCE,
    cutlass_varlen_attn,
    fused_add_rms_norm,
    has_xformers,
    make_sgmv_tile_plan,
    make_varlen_tile_plan,
)


def _rms_impl(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(dt)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _qk_norm_rope_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    qn = _rms_impl(q, q_norm, eps)
    kn = _rms_impl(k, k_norm, eps)
    return qn * cos + _rotate_half(qn) * sin, kn * cos + _rotate_half(kn) * sin


def _silu_mul_impl(gu: torch.Tensor) -> torch.Tensor:
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


def _silu_mul_pair_impl(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return F.silu(g) * u


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _ce_fwd_lse_kernel(lg_ptr, tgt_ptr, out_ptr, lse_ptr, stride_m, V, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        base = lg_ptr + row * stride_m
        m_val = -float("inf")
        s_val = 0.0
        for off in range(0, V, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < V
            x = tl.load(base + cols, mask=mask, other=-float("inf")).to(tl.float32)
            b_max = tl.max(x, axis=0)
            new_m = tl.maximum(m_val, b_max)
            s_val = s_val * tl.exp(m_val - new_m) + tl.sum(tl.where(mask, tl.exp(x - new_m), 0.0), axis=0)
            m_val = new_m
        lse = m_val + tl.log(s_val)
        t_idx = tl.load(tgt_ptr + row)
        t_val = tl.load(base + t_idx).to(tl.float32)
        tl.store(lse_ptr + row, lse)
        tl.store(out_ptr + row, lse - t_val)

    @triton.jit
    def _ce_bwd_inplace_kernel(lg_ptr, tgt_ptr, lse_ptr, g_ptr, stride_m, V, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        base = lg_ptr + row * stride_m
        lse = tl.load(lse_ptr + row)
        t_idx = tl.load(tgt_ptr + row)
        g = tl.load(g_ptr + row)
        for off in range(0, V, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < V
            x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
            p = tl.exp(x - lse)
            p = tl.where(cols == t_idx, p - 1.0, p) * g
            tl.store(base + cols, p.to(tl.float16), mask=mask)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


class Base:
    def __init__(self, path: str, device: torch.device, dtype: torch.dtype):
        cfg = json.load(open(os.path.join(path, "config.json")))
        self.device, self.dtype = device, dtype
        self.hidden = cfg["hidden_size"]
        self.n_layers = cfg["num_hidden_layers"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = cfg.get("head_dim") or self.hidden // self.n_heads
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.eps = cfg["rms_norm_eps"]
        theta = cfg.get("rope_theta") or (cfg.get("rope_parameters") or {}).get("rope_theta", 1e6)
        sd = load_file(os.path.join(path, "model.safetensors"))
        w = lambda k: sd[k].to(device=device, dtype=dtype)  # noqa: E731
        self.embed = w("model.embed_tokens.weight")
        self.lm_head = self.embed if cfg.get("tie_word_embeddings", False) or "lm_head.weight" not in sd \
            else w("lm_head.weight")
        self.norm = w("model.norm.weight")
        self.shapes = {}
        self.layers = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            qp = w(p + "self_attn.q_proj.weight")
            kp = w(p + "self_attn.k_proj.weight")
            vp = w(p + "self_attn.v_proj.weight")
            op = w(p + "self_attn.o_proj.weight")
            gp = w(p + "mlp.gate_proj.weight")
            up = w(p + "mlp.up_proj.weight")
            dp = w(p + "mlp.down_proj.weight")
            if i == 0:
                self.shapes = {
                    "q_proj": tuple(qp.shape), "k_proj": tuple(kp.shape),
                    "v_proj": tuple(vp.shape), "o_proj": tuple(op.shape),
                    "gate_proj": tuple(gp.shape), "up_proj": tuple(up.shape),
                    "down_proj": tuple(dp.shape),
                }
            self.layers.append({
                "in_norm": w(p + "input_layernorm.weight"),
                "post_norm": w(p + "post_attention_layernorm.weight"),
                "q_norm": w(p + "self_attn.q_norm.weight"),
                "k_norm": w(p + "self_attn.k_norm.weight"),
                "qkv_proj": torch.cat([qp, kp, vp], dim=0),
                "o_proj": op,
                "gate_up_proj": torch.cat([gp, up], dim=0),
                "down_proj": dp,
            })
        del sd
        inv = 1.0 / (theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.max_pos = 8192
        f = torch.outer(torch.arange(self.max_pos, dtype=torch.float32), inv)
        emb = torch.cat([f, f], dim=-1)
        self.cos = emb.cos().to(device=device, dtype=dtype)
        self.sin = emb.sin().to(device=device, dtype=dtype)
        self.use_gqa = False


class _TileGroup:
    """Precomputed gather/scatter plan for batched multi-LoRA over a subset of short segments."""
    __slots__ = ("K", "M", "r_max", "all_cover", "gather_idx", "gather_back", "scatter_src", "scatter_dst",
                 "tile_seg", "adapters")

    def __init__(self, segs: list[tuple[int, int, object]], T: int, device: torch.device):
        self.adapters = [a for _, _, a in segs]
        self.r_max = max(a.r for a in self.adapters)
        max_len = max(e - s for s, e, _ in segs)
        tile_m = min(LORA_TILE_MAX, max_len)
        tile_m = max(16, ((tile_m + 15) // 16) * 16)
        self.M = tile_m

        gather_list = []
        tile_seg = []
        scatter_src = []
        scatter_dst = []
        k = 0
        for seg_idx, (s, e, _) in enumerate(segs):
            for p in range(s, e, tile_m):
                end = min(p + tile_m, e)
                cnt = end - p
                base = k * tile_m
                gather_list.extend(range(p, end))
                if cnt < tile_m:
                    gather_list.extend([T] * (tile_m - cnt))
                scatter_src.extend(range(base, base + cnt))
                scatter_dst.extend(range(p, end))
                tile_seg.append(seg_idx)
                k += 1

        self.K = k
        self.gather_idx = torch.tensor(gather_list, dtype=torch.long, device=device)
        self.tile_seg = torch.tensor(tile_seg, dtype=torch.long, device=device)
        self.all_cover = len(scatter_dst) == T and scatter_dst == list(range(T))
        if self.all_cover:
            self.gather_back = torch.tensor(scatter_src, dtype=torch.long, device=device)
            self.scatter_src = self.scatter_dst = None
        else:
            self.gather_back = None
            self.scatter_src = torch.tensor(scatter_src, dtype=torch.long, device=device)
            self.scatter_dst = torch.tensor(scatter_dst, dtype=torch.long, device=device)

    def pack_x(self, x: torch.Tensor) -> torch.Tensor:
        xz = F.pad(x, (0, 0, 0, 1))
        return xz.index_select(0, self.gather_idx).view(self.K, self.M, x.shape[1])

    def unpack_add(self, y: torch.Tensor, d_flat: torch.Tensor) -> torch.Tensor:
        if self.all_cover:
            return y + d_flat.index_select(0, self.gather_back)
        return y.index_add(0, self.scatter_dst, d_flat.index_select(0, self.scatter_src))


class _SGMVGroup:
    """Zero-copy Segmented Multi-LoRA tile metadata for a subset of contiguous adapter segments."""
    __slots__ = ("adapters", "r_max", "all_cover", "t_seg", "t_s", "t_e", "seg_ts", "seg_te")

    def __init__(self, segs: list[tuple[int, int, object]], T: int, device: torch.device):
        self.adapters = [a for _, _, a in segs]
        self.r_max = max(a.r for a in self.adapters)
        self.all_cover = sum(e - s for s, e, _ in segs) == T
        self.t_seg, self.t_s, self.t_e, self.seg_ts, self.seg_te = make_sgmv_tile_plan(segs, block_m=64, device=device)


class Batch:
    """One packed micro-batch. rows: [(slot, ids, labels)] with rows of one slot contiguous.
    weight_of: slot -> loss weight per answer token (loss scale / answer tokens of the slot's whole step)."""

    def __init__(self, rows, weight_of, adapters, device):
        ids, pos, flat, pred, tgt, wts, slot_of_pred = [], [], [], [], [], [], []
        self.segments = []  # (start, end, adapter)
        cu_seqlens = [0]
        L = max(len(r[1]) for r in rows)
        t = 0
        for b, row in enumerate(rows):
            slot, x, lab = row[0], row[1], row[2]
            n = len(x)
            ad = adapters[slot]
            if self.segments and self.segments[-1][2] is ad:
                s, _, _ = self.segments[-1]
                self.segments[-1] = (s, t + n, ad)
            else:
                self.segments.append((t, t + n, ad))
            ids.extend(x)
            pos.extend(range(n))
            base = b * L
            flat.extend(range(base, base + n))
            w = weight_of[slot]
            if len(row) >= 5:
                p_off, p_tgt = row[3], row[4]
                for off, yt in zip(p_off, p_tgt):
                    pred.append(t + off)
                    tgt.append(yt)
                    wts.append(w)
                    slot_of_pred.append(slot)
            else:
                for j in range(n - 1):
                    y_tok = lab[j + 1]
                    if y_tok != -100:
                        pred.append(t + j)
                        tgt.append(y_tok)
                        wts.append(w)
                        slot_of_pred.append(slot)
            t += n
            cu_seqlens.append(t)
        self.B, self.L, self.T = len(rows), L, t
        dev = device
        self.ids = torch.tensor(ids, dtype=torch.long, device=dev)
        self.pos = torch.tensor(pos, dtype=torch.long, device=dev)
        self.flat = torch.tensor(flat, dtype=torch.long, device=dev)
        self.pred = torch.tensor(pred, dtype=torch.long, device=dev)
        self.tgt = torch.tensor(tgt, dtype=torch.long, device=dev)
        self.wts = torch.tensor(wts, dtype=torch.float32, device=dev)
        self.cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=dev)
        self.cu_seqlens_i64 = torch.tensor(cu_seqlens, dtype=torch.int64, device=dev) if (dev.type == "cuda") else None
        self.seqlens = [len(r[1]) for r in rows]
        self.pad_ratio = (self.B * self.L) / max(t, 1)
        self.slot_of_pred = slot_of_pred
        self.varlen_plan = None
        self.varlen_backend = None
        vb = os.environ.get("SOUP_VARLEN_BACKEND", "auto")
        if os.environ.get("SOUP_VARLEN_ATTN", "0") == "1" and vb == "off":
            vb = "triton"
        if dev.type == "cuda" and self.B > 1 and vb != "off":
            resolved_vb = ("xformers" if has_xformers() else "njt") if vb == "auto" else vb
            default_min_pad = "1.01" if resolved_vb == "xformers" else "1.20"
            min_pad = float(os.environ.get("SOUP_VARLEN_MIN_PAD", default_min_pad))
            if self.pad_ratio >= min_pad:
                self.varlen_backend = resolved_vb
                if resolved_vb == "triton" and _TRITON_AVAIL:
                    self.varlen_plan = make_varlen_tile_plan(self.cu_seqlens, block_m=32, block_n=32)

        use_sgmv = _TRITON_AVAIL and dev.type == "cuda" and os.environ.get("SOUP_SGMV", "1") != "0"
        self.target_segs: dict[str, list[tuple[int, int, object]]] = {}
        self.target_group: dict[str, _TileGroup] = {}
        self.sgmv_group: dict[str, _SGMVGroup] = {}
        group_cache: dict[tuple[int, ...], _TileGroup] = {}
        sgmv_cache: dict[tuple[int, ...], _SGMVGroup] = {}
        for name in TARGETS:
            act = [(s, e, a) for s, e, a in self.segments if name in a.targets]
            self.target_segs[name] = act
            if len(act) >= LORA_BMM_MIN and (sum(e - s for s, e, _ in act) / len(act)) <= LORA_BMM_MAX_AVG:
                key = tuple(id(a) for _, _, a in act)
                if use_sgmv and max(a.r for _, _, a in act) <= 32:
                    sgrp = sgmv_cache.get(key)
                    if sgrp is None:
                        sgrp = _SGMVGroup(act, t, dev)
                        sgmv_cache[key] = sgrp
                    self.sgmv_group[name] = sgrp
                else:
                    grp = group_cache.get(key)
                    if grp is None:
                        grp = _TileGroup(act, t, dev)
                        group_cache[key] = grp
                    self.target_group[name] = grp


class ChunkedCE(torch.autograd.Function):
    """Per-token cross entropy of h @ W^T without keeping [N, vocab] logits in HBM.

    Saves per-token logsumexp in forward so backward computes softmax(z) = exp(z - lse) in place.
    """

    @staticmethod
    def forward(ctx, h, W, tgt, chunk):
        n = h.shape[0]
        out = torch.empty(n, dtype=torch.float32, device=h.device)
        lse = torch.empty(n, dtype=torch.float32, device=h.device)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            lg = (h[s:e] @ W.t()).float()
            lse_s = torch.logsumexp(lg, -1)
            lse[s:e] = lse_s
            out[s:e] = lse_s - lg.gather(1, tgt[s:e, None]).squeeze(1)
        ctx.save_for_backward(h, W, tgt, lse)
        ctx.chunk = chunk
        return out

    @staticmethod
    def backward(ctx, g):
        h, W, tgt, lse = ctx.saved_tensors
        n = h.shape[0]
        gh = torch.empty_like(h)
        for s in range(0, n, ctx.chunk):
            e = min(s + ctx.chunk, n)
            p = (h[s:e] @ W.t()).float()
            p.sub_(lse[s:e, None]).exp_()
            rows = torch.arange(e - s, device=p.device)
            p[rows, tgt[s:e]] -= 1.0
            p.mul_(g[s:e, None])
            gh[s:e] = p.to(h.dtype) @ W
        return gh, None, None, None


class TritonChunkedCE(torch.autograd.Function):
    """Per-token cross entropy computing logsumexp/softmax in Triton directly on fp16 logits."""

    @staticmethod
    def forward(ctx, h, W, tgt, chunk):
        n, V = h.shape[0], W.shape[0]
        out = torch.empty(n, dtype=torch.float32, device=h.device)
        lse = torch.empty(n, dtype=torch.float32, device=h.device)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            lg = h[s:e] @ W.t()
            _ce_fwd_lse_kernel[(e - s,)](lg, tgt[s:e], out[s:e], lse[s:e], lg.stride(0), V, BLOCK=4096)
        ctx.save_for_backward(h, W, tgt, lse)
        ctx.chunk = chunk
        return out

    @staticmethod
    def backward(ctx, g):
        h, W, tgt, lse = ctx.saved_tensors
        n, V = h.shape[0], W.shape[0]
        gh = torch.empty_like(h)
        for s in range(0, n, ctx.chunk):
            e = min(s + ctx.chunk, n)
            lg = h[s:e] @ W.t()
            _ce_bwd_inplace_kernel[(e - s,)](lg, tgt[s:e], lse[s:e], g[s:e], lg.stride(0), V, BLOCK=4096)
            gh[s:e] = lg @ W
        return gh, None, None, None


class Forward:
    def __init__(self, base: Base, ce_chunk=1024, grad_ckpt=False):
        self.m, self.ce_chunk, self.grad_ckpt = base, ce_chunk, grad_ckpt
        use_compile = (not grad_ckpt) and base.device.type == "cuda" and os.environ.get("SOUP_COMPILE", "1") != "0"
        if use_compile:
            self._rms = torch.compile(_rms_impl, dynamic=True)
            self._qk_rope = torch.compile(_qk_norm_rope_impl, dynamic=True)
            self._silu_mul = torch.compile(_silu_mul_impl, dynamic=True)
            self._silu_mul_pair = torch.compile(_silu_mul_pair_impl, dynamic=True)
        else:
            self._rms = _rms_impl
            self._qk_rope = _qk_norm_rope_impl
            self._silu_mul = _silu_mul_impl
            self._silu_mul_pair = _silu_mul_pair_impl

    def _get_stacked_ab(self, bt: Batch, name: str, grp: _TileGroup) -> tuple[torch.Tensor, torch.Tensor]:
        cache = getattr(bt, "_ab_cache", None)
        if cache is None:
            cache = {}
            bt._ab_cache = cache
        hit = cache.get(name)
        if hit is not None:
            return hit
        r_max = grp.r_max
        a_list, b_list = [], []
        for a in grp.adapters:
            aw, bw = a.half_slab(name)  # (L, r, in), (L, out, r)
            at = aw.transpose(1, 2)     # (L, in, r)
            bt_w = bw.transpose(1, 2)   # (L, r, out)
            if a.r < r_max:
                pad_r = r_max - a.r
                at = F.pad(at, (0, pad_r))
                bt_w = F.pad(bt_w, (0, 0, 0, pad_r))
            a_list.append(at)
            b_list.append(bt_w)
        A_seg = torch.stack(a_list, dim=1)
        B_seg = torch.stack(b_list, dim=1)
        if grp.K != len(grp.adapters):
            A_seg = A_seg.index_select(1, grp.tile_seg)
            B_seg = B_seg.index_select(1, grp.tile_seg)
        cache[name] = (A_seg, B_seg)
        return A_seg, B_seg

    def _get_fused_group_a(self, bt: Batch, names: tuple[str, ...], grp: _TileGroup) -> torch.Tensor:
        cache = getattr(bt, "_fused_a_cache", None)
        if cache is None:
            cache = {}
            bt._fused_a_cache = cache
        key = (id(grp), names)
        hit = cache.get(key)
        if hit is None:
            hit = torch.cat([self._get_stacked_ab(bt, n, grp)[0] for n in names], dim=-1)
            cache[key] = hit
        return hit

    def _get_sgmv_ab(self, bt: Batch, name: str, sgrp: _SGMVGroup) -> tuple[torch.Tensor, torch.Tensor]:
        cache = getattr(bt, "_sgmv_ab_cache", None)
        if cache is None:
            cache = {}
            bt._sgmv_ab_cache = cache
        hit = cache.get(name)
        if hit is not None:
            return hit
        r_max = sgrp.r_max
        a_list, b_list = [], []
        for a in sgrp.adapters:
            aw, bw = a.half_slab(name)  # (L, r, in), (L, out, r)
            at = aw.transpose(1, 2)     # (L, in, r)
            bt_w = bw.transpose(1, 2)   # (L, r, out)
            if a.r < r_max:
                pad_r = r_max - a.r
                at = F.pad(at, (0, pad_r))
                bt_w = F.pad(bt_w, (0, 0, 0, pad_r))
            a_list.append(at)
            b_list.append(bt_w)
        A_seg = torch.stack(a_list, dim=1).contiguous()
        B_seg = torch.stack(b_list, dim=1).contiguous()
        cache[name] = (A_seg, B_seg)
        return A_seg, B_seg

    def _get_sgmv_fused_a(self, bt: Batch, names: tuple[str, ...], sgrp: _SGMVGroup) -> torch.Tensor:
        cache = getattr(bt, "_sgmv_fused_a_cache", None)
        if cache is None:
            cache = {}
            bt._sgmv_fused_a_cache = cache
        key = (id(sgrp), names)
        hit = cache.get(key)
        if hit is None:
            hit = torch.cat([self._get_sgmv_ab(bt, n, sgrp)[0] for n in names], dim=-1).contiguous()
            cache[key] = hit
        return hit

    def _lora_delta(self, x: torch.Tensor, li: int, name: str, bt: Batch, x_tile_cache: dict) -> torch.Tensor | None:
        act = bt.target_segs[name]
        if not act:
            return None
        if len(act) == 1:
            s, e, a = act[0]
            ab = a.half_weights(li, name)
            if s == 0 and e == bt.T:
                return F.linear(F.linear(x, ab[0]), ab[1])
            d = F.linear(F.linear(x[s:e], ab[0]), ab[1])
            return F.pad(d, (0, 0, s, bt.T - e))
        sgrp = bt.sgmv_group.get(name)
        if sgrp is not None:
            A_all, B_all = self._get_sgmv_ab(bt, name, sgrp)
            h_s = TritonSGMVOp.apply(x, A_all[li], sgrp.t_seg, sgrp.t_s, sgrp.t_e, sgrp.seg_ts, sgrp.seg_te, None, sgrp.all_cover)
            return TritonSGMVOp.apply(h_s, B_all[li], sgrp.t_seg, sgrp.t_s, sgrp.t_e, sgrp.seg_ts, sgrp.seg_te, None, sgrp.all_cover)
        grp = bt.target_group.get(name)
        if grp is not None:
            key = id(grp)
            x_tile = x_tile_cache.get(key)
            if x_tile is None:
                x_tile = grp.pack_x(x)
                x_tile_cache[key] = x_tile
            A_all, B_all = self._get_stacked_ab(bt, name, grp)
            d = torch.bmm(torch.bmm(x_tile, A_all[li]), B_all[li]).view(grp.K * grp.M, -1)
            if grp.all_cover:
                return d.index_select(0, grp.gather_back)
            out = x.new_zeros(bt.T, d.shape[1])
            return out.index_add(0, grp.scatter_dst, d.index_select(0, grp.scatter_src))
        if len(act) == len(bt.segments):
            pieces = [F.linear(F.linear(x[s:e], a.half_weights(li, name)[0]), a.half_weights(li, name)[1])
                      for s, e, a in act]
            return torch.cat(pieces, dim=0)
        out_dim = act[0][2].half_weights(li, name)[1].shape[0]
        pieces, pos = [], 0
        for s, e, a in act:
            if s > pos:
                pieces.append(x.new_zeros(s - pos, out_dim))
            ab = a.half_weights(li, name)
            pieces.append(F.linear(F.linear(x[s:e], ab[0]), ab[1]))
            pos = e
        if pos < bt.T:
            pieces.append(x.new_zeros(bt.T - pos, out_dim))
        return torch.cat(pieces, dim=0)

    def _apply_fused_qkv_lora(self, qkv: torch.Tensor, x: torch.Tensor, li: int, bt: Batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.m
        q, k, v = qkv.split([m.q_dim, m.kv_dim, m.kv_dim], dim=-1)
        sq, sk, sv = bt.sgmv_group.get("q_proj"), bt.sgmv_group.get("k_proj"), bt.sgmv_group.get("v_proj")
        if sq is not None and sq is sk and sq is sv:
            A_qkv = self._get_sgmv_fused_a(bt, ("q_proj", "k_proj", "v_proj"), sq)
            h_qkv = TritonSGMVOp.apply(x, A_qkv[li], sq.t_seg, sq.t_s, sq.t_e, sq.seg_ts, sq.seg_te, None, sq.all_cover)
            hq, hk, hv = h_qkv.split(sq.r_max, dim=-1)
            Bq = self._get_sgmv_ab(bt, "q_proj", sq)[1][li]
            Bk = self._get_sgmv_ab(bt, "k_proj", sq)[1][li]
            Bv = self._get_sgmv_ab(bt, "v_proj", sq)[1][li]
            q = TritonSGMVOp.apply(hq, Bq, sq.t_seg, sq.t_s, sq.t_e, sq.seg_ts, sq.seg_te, q, sq.all_cover)
            k = TritonSGMVOp.apply(hk, Bk, sq.t_seg, sq.t_s, sq.t_e, sq.seg_ts, sq.seg_te, k, sq.all_cover)
            v = TritonSGMVOp.apply(hv, Bv, sq.t_seg, sq.t_s, sq.t_e, sq.seg_ts, sq.seg_te, v, sq.all_cover)
            return q, k, v
        gq, gk, gv = bt.target_group.get("q_proj"), bt.target_group.get("k_proj"), bt.target_group.get("v_proj")
        if gq is not None and gq is gk and gq is gv:
            x_tile = gq.pack_x(x)
            A_qkv = self._get_fused_group_a(bt, ("q_proj", "k_proj", "v_proj"), gq)
            h_qkv = torch.bmm(x_tile, A_qkv[li])
            hq, hk, hv = h_qkv.split(gq.r_max, dim=-1)
            Bq = self._get_stacked_ab(bt, "q_proj", gq)[1][li]
            Bk = self._get_stacked_ab(bt, "k_proj", gq)[1][li]
            Bv = self._get_stacked_ab(bt, "v_proj", gq)[1][li]
            km = gq.K * gq.M
            q = gq.unpack_add(q, torch.bmm(hq, Bq).view(km, m.q_dim))
            k = gq.unpack_add(k, torch.bmm(hk, Bk).view(km, m.kv_dim))
            v = gq.unpack_add(v, torch.bmm(hv, Bv).view(km, m.kv_dim))
            return q, k, v
        aq, ak, av = bt.target_segs["q_proj"], bt.target_segs["k_proj"], bt.target_segs["v_proj"]
        if (sq is None and gq is None and gk is None and gv is None and 1 <= len(aq) <= 3
                and len(aq) == len(ak) == len(av)
                and all(q_[2] is k_[2] is v_[2] and q_[0] == k_[0] == v_[0] and q_[1] == k_[1] == v_[1]
                        for q_, k_, v_ in zip(aq, ak, av))):
            dq_p, dk_p, dv_p = [], [], []
            pos = 0
            for s, e, a in aq:
                if s > pos:
                    dq_p.append(x.new_zeros(s - pos, m.q_dim))
                    dk_p.append(x.new_zeros(s - pos, m.kv_dim))
                    dv_p.append(x.new_zeros(s - pos, m.kv_dim))
                _, bw_q = a.half_weights(li, "q_proj")
                _, bw_k = a.half_weights(li, "k_proj")
                _, bw_v = a.half_weights(li, "v_proj")
                a_qkv = getattr(a, "_half_A_qkv", None)
                w_a = a_qkv[li] if a_qkv is not None else torch.cat(
                    [a.half_weights(li, "q_proj")[0], a.half_weights(li, "k_proj")[0], a.half_weights(li, "v_proj")[0]],
                    dim=0,
                )
                xs = x if (s == 0 and e == bt.T) else x[s:e]
                hq, hk, hv = F.linear(xs, w_a).split(a.r, dim=-1)
                dq_p.append(F.linear(hq, bw_q))
                dk_p.append(F.linear(hk, bw_k))
                dv_p.append(F.linear(hv, bw_v))
                pos = e
            if pos < bt.T:
                dq_p.append(x.new_zeros(bt.T - pos, m.q_dim))
                dk_p.append(x.new_zeros(bt.T - pos, m.kv_dim))
                dv_p.append(x.new_zeros(bt.T - pos, m.kv_dim))
            dq = dq_p[0] if len(dq_p) == 1 else torch.cat(dq_p, dim=0)
            dk = dk_p[0] if len(dk_p) == 1 else torch.cat(dk_p, dim=0)
            dv = dv_p[0] if len(dv_p) == 1 else torch.cat(dv_p, dim=0)
            return q + dq, k + dk, v + dv
        x_tile_cache = {}
        dq = self._lora_delta(x, li, "q_proj", bt, x_tile_cache)
        dk = self._lora_delta(x, li, "k_proj", bt, x_tile_cache)
        dv = self._lora_delta(x, li, "v_proj", bt, x_tile_cache)
        if dq is not None:
            q = q + dq
        if dk is not None:
            k = k + dk
        if dv is not None:
            v = v + dv
        return q, k, v

    def _apply_fused_gu_lora_pair(self, gu: torch.Tensor, x: torch.Tensor, li: int, bt: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        sg, su = bt.sgmv_group.get("gate_proj"), bt.sgmv_group.get("up_proj")
        if sg is not None and sg is su:
            A_gu = self._get_sgmv_fused_a(bt, ("gate_proj", "up_proj"), sg)
            h_gu = TritonSGMVOp.apply(x, A_gu[li], sg.t_seg, sg.t_s, sg.t_e, sg.seg_ts, sg.seg_te, None, sg.all_cover)
            hg, hu = h_gu.split(sg.r_max, dim=-1)
            Bg = self._get_sgmv_ab(bt, "gate_proj", sg)[1][li]
            Bu = self._get_sgmv_ab(bt, "up_proj", sg)[1][li]
            g, u = gu.chunk(2, dim=-1)
            g = TritonSGMVOp.apply(hg, Bg, sg.t_seg, sg.t_s, sg.t_e, sg.seg_ts, sg.seg_te, g, sg.all_cover)
            u = TritonSGMVOp.apply(hu, Bu, sg.t_seg, sg.t_s, sg.t_e, sg.seg_ts, sg.seg_te, u, sg.all_cover)
            return g, u
        gg, gu_grp = bt.target_group.get("gate_proj"), bt.target_group.get("up_proj")
        if gg is not None and gg is gu_grp:
            x_tile = gg.pack_x(x)
            A_gu = self._get_fused_group_a(bt, ("gate_proj", "up_proj"), gg)
            h_gu = torch.bmm(x_tile, A_gu[li])
            hg, hu = h_gu.split(gg.r_max, dim=-1)
            Bg = self._get_stacked_ab(bt, "gate_proj", gg)[1][li]
            Bu = self._get_stacked_ab(bt, "up_proj", gg)[1][li]
            km = gg.K * gg.M
            g, u = gu.chunk(2, dim=-1)
            g = gg.unpack_add(g, torch.bmm(hg, Bg).view(km, g.shape[-1]))
            u = gg.unpack_add(u, torch.bmm(hu, Bu).view(km, u.shape[-1]))
            return g, u
        ag, au = bt.target_segs["gate_proj"], bt.target_segs["up_proj"]
        if (sg is None and gg is None and gu_grp is None and 1 <= len(ag) <= 3 and len(ag) == len(au)
                and all(g_[2] is u_[2] and g_[0] == u_[0] and g_[1] == u_[1] for g_, u_ in zip(ag, au))):
            g, u = gu.chunk(2, dim=-1)
            dg_p, du_p = [], []
            pos = 0
            out_dim = g.shape[-1]
            for s, e, a in ag:
                if s > pos:
                    dg_p.append(x.new_zeros(s - pos, out_dim))
                    du_p.append(x.new_zeros(s - pos, out_dim))
                _, bw_g = a.half_weights(li, "gate_proj")
                _, bw_u = a.half_weights(li, "up_proj")
                a_gu = getattr(a, "_half_A_gu", None)
                w_a = a_gu[li] if a_gu is not None else torch.cat(
                    [a.half_weights(li, "gate_proj")[0], a.half_weights(li, "up_proj")[0]], dim=0
                )
                xs = x if (s == 0 and e == bt.T) else x[s:e]
                hg, hu = F.linear(xs, w_a).split(a.r, dim=-1)
                dg_p.append(F.linear(hg, bw_g))
                du_p.append(F.linear(hu, bw_u))
                pos = e
            if pos < bt.T:
                dg_p.append(x.new_zeros(bt.T - pos, out_dim))
                du_p.append(x.new_zeros(bt.T - pos, out_dim))
            dg = dg_p[0] if len(dg_p) == 1 else torch.cat(dg_p, dim=0)
            du = du_p[0] if len(du_p) == 1 else torch.cat(du_p, dim=0)
            return g + dg, u + du
        x_tile_cache = {}
        dg = self._lora_delta(x, li, "gate_proj", bt, x_tile_cache)
        du = self._lora_delta(x, li, "up_proj", bt, x_tile_cache)
        g, u = gu.chunk(2, dim=-1)
        if dg is not None:
            g = g + dg
        if du is not None:
            u = u + du
        return g, u

    def _apply_fused_gu_lora(self, gu: torch.Tensor, x: torch.Tensor, li: int, bt: Batch) -> torch.Tensor:
        g, u = self._apply_fused_gu_lora_pair(gu, x, li, bt)
        return torch.cat([g, u], dim=-1)

    def _lin(self, x: torch.Tensor, li: int, name: str, bt: Batch, W: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, W)
        sgrp = bt.sgmv_group.get(name)
        if sgrp is not None:
            A_all, B_all = self._get_sgmv_ab(bt, name, sgrp)
            h_s = TritonSGMVOp.apply(x, A_all[li], sgrp.t_seg, sgrp.t_s, sgrp.t_e, sgrp.seg_ts, sgrp.seg_te, None, sgrp.all_cover)
            return TritonSGMVOp.apply(h_s, B_all[li], sgrp.t_seg, sgrp.t_s, sgrp.t_e, sgrp.seg_ts, sgrp.seg_te, y, sgrp.all_cover)
        d = self._lora_delta(x, li, name, bt, {})
        return y if d is None else y + d

    def _layer(self, h, li, bt: Batch, cos: torch.Tensor, sin: torch.Tensor):
        m, P = self.m, self.m.layers[li]
        T = bt.T
        x = self._rms(h, P["in_norm"], m.eps)
        qkv = F.linear(x, P["qkv_proj"])
        q, k, v = self._apply_fused_qkv_lora(qkv, x, li, bt)
        q = q.view(T, m.n_heads, m.head_dim)
        k = k.view(T, m.n_kv, m.head_dim)
        v = v.view(T, m.n_kv, m.head_dim)
        q, k = self._qk_rope(q, k, P["q_norm"], P["k_norm"], cos, sin, m.eps)
        if bt.varlen_backend is not None:
            o = cutlass_varlen_attn(
                q, k, v, bt.cu_seqlens,
                cu_seqlens_i64=bt.cu_seqlens_i64,
                seqlens=bt.seqlens,
                varlen_plan=bt.varlen_plan,
                backend=bt.varlen_backend,
            ).reshape(T, m.q_dim)
        else:
            if not m.use_gqa:
                rep = m.n_heads // m.n_kv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            if bt.B == 1:
                o = F.scaled_dot_product_attention(
                    q.unsqueeze(0).transpose(1, 2),
                    k.unsqueeze(0).transpose(1, 2),
                    v.unsqueeze(0).transpose(1, 2),
                    is_causal=True,
                    enable_gqa=m.use_gqa,
                ).transpose(1, 2).reshape(T, m.q_dim)
            else:
                BL = bt.B * bt.L

                def pad(z):
                    zp = z.new_zeros(BL, z.shape[1], z.shape[2]).index_copy(0, bt.flat, z)
                    return zp.view(bt.B, bt.L, z.shape[1], z.shape[2]).transpose(1, 2)

                o = F.scaled_dot_product_attention(pad(q), pad(k), pad(v), is_causal=True, enable_gqa=m.use_gqa)
                o = o.transpose(1, 2).reshape(BL, m.q_dim).index_select(0, bt.flat)
        o_delta = self._lin(o, li, "o_proj", bt, P["o_proj"])
        if os.environ.get("SOUP_FUSED_RMS", "0") == "1" and _TRITON_AVAIL and h.is_cuda and h.dtype == torch.float16:
            x, h = fused_add_rms_norm(h, o_delta, P["post_norm"], m.eps)
        else:
            h = h + o_delta
            x = self._rms(h, P["post_norm"], m.eps)
        g, u = self._apply_fused_gu_lora_pair(F.linear(x, P["gate_up_proj"]), x, li, bt)
        return h + self._lin(self._silu_mul_pair(g, u), li, "down_proj", bt, P["down_proj"])

    def hidden(self, bt: Batch):
        m = self.m
        h = F.embedding(bt.ids, m.embed)
        cos = m.cos[bt.pos][:, None, :]
        sin = m.sin[bt.pos][:, None, :]
        for li in range(m.n_layers):
            if self.grad_ckpt and torch.is_grad_enabled():
                h = checkpoint(self._layer, h, li, bt, cos, sin, use_reentrant=False)
            else:
                h = self._layer(h, li, bt, cos, sin)
        return self._rms(h, m.norm, m.eps)

    def token_losses(self, bt: Batch):
        """Per answer-token loss (fp32), aligned with bt.pred / bt.tgt / bt.wts."""
        h = self.hidden(bt).index_select(0, bt.pred)
        ce_mode = os.environ.get("SOUP_CE_MODE", "adaptive")
        if _HAS_TRITON and h.is_cuda and h.dtype == torch.float16 and ce_mode != "pytorch" and os.environ.get("SOUP_TRITON_CE", "1") != "0":
            n = h.shape[0]
            ce_full_max = int(os.environ.get("SOUP_CE_FULL_MAX", "512"))
            if ce_mode == "adaptive" and ce_full_max > 0 and n <= ce_full_max:
                return TritonChunkedCE.apply(h, self.m.lm_head, bt.tgt, max(n, 1))
            if ce_mode in ("vocab", "adaptive"):
                v_chunk = int(os.environ.get("SOUP_V_CHUNK", "8192"))
                return VocabChunkedCE.apply(h, self.m.lm_head, bt.tgt, v_chunk)
            return TritonChunkedCE.apply(h, self.m.lm_head, bt.tgt, self.ce_chunk)
        return ChunkedCE.apply(h, self.m.lm_head, bt.tgt, self.ce_chunk)

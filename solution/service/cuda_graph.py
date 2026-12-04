"""Static-buffer shared-pool CUDA Graph runner for N=1 small-batch (Tiny) steps.

Fixes dev-v11 (private pool bloat), dev-v13 (AccumulateGrad stream invalidation), and dev-v17
(95-kernel VocabChunkedCE inside small buckets & host allocation overhead) by:
1. Decoupling static fp32 leaf LoRA weight/grad buffers from per-job Adapter / AdamW parameters.
2. Sharing one torch.cuda.graph_pool_handle() across all captured (B, L_cap) buckets.
3. Routing small-n buckets (n_pred <= 512) through single-pass TritonChunkedCE (5 kernels total).
4. Using pre-allocated pinned host staging tensors for non-blocking H2D input copies.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

from .model import (
    TARGETS,
    Base,
    ChunkedCE,
    TritonChunkedCE,
    VocabChunkedCE,
    _HAS_TRITON,
    _qk_norm_rope_impl,
    _rms_impl,
    _silu_mul_pair_impl,
)


class _StaticAdapterProxy:
    """Adapter-like view exposing pre-allocated static fp32 leaf slabs for CUDA Graph capture.

    Leaf parameters and gradients stay in fp32 so fp16 matmul backward accumulates gradients in
    fp32, avoiding fp16 (>65504) overflow when loss_scale / ntok is large on small batches.
    """

    def __init__(self, r_max: int, base: Base):
        dev = base.device
        self.r = r_max
        self.targets = set(TARGETS)
        self.scale_buf = torch.ones((), device=dev, dtype=torch.float32)
        self.A_slabs: dict[str, torch.Tensor] = {}
        self.B_slabs: dict[str, torch.Tensor] = {}
        for t in TARGETS:
            out_d, in_d = base.shapes[t]
            a = torch.zeros(base.n_layers, r_max, in_d, device=dev, dtype=torch.float32, requires_grad=True)
            b = torch.zeros(base.n_layers, out_d, r_max, device=dev, dtype=torch.float32, requires_grad=True)
            a.grad = torch.zeros_like(a)
            b.grad = torch.zeros_like(b)
            self.A_slabs[t] = a
            self.B_slabs[t] = b

    def zero_grads(self):
        for t in TARGETS:
            self.A_slabs[t].grad.zero_()
            self.B_slabs[t].grad.zero_()

    def load_from(self, adapter):
        r = adapter.r
        with torch.no_grad():
            self.scale_buf.fill_(float(adapter.scale))
            for t in TARGETS:
                a_dst = self.A_slabs[t]
                b_dst = self.B_slabs[t]
                if t not in adapter.targets:
                    a_dst.zero_()
                    b_dst.zero_()
                    continue
                a_src = adapter.A_slabs[t]
                b_src = adapter.B_slabs[t]
                if r < self.r:
                    a_dst.zero_()
                    b_dst.zero_()
                a_dst[:, :r, :].copy_(a_src)
                b_dst[:, :, :r].copy_(b_src)

    def copy_grads_to(self, adapter):
        r = adapter.r
        with torch.no_grad():
            for t in TARGETS:
                if t not in adapter.targets:
                    continue
                ag = self.A_slabs[t].grad[:, :r, :]
                bg = self.B_slabs[t].grad[:, :, :r]
                a_p = adapter.A_slabs[t]
                b_p = adapter.B_slabs[t]
                if a_p.grad is None:
                    a_p.grad = ag.clone()
                else:
                    a_p.grad.copy_(ag)
                if b_p.grad is None:
                    b_p.grad = bg.clone()
                else:
                    b_p.grad.copy_(bg)


class StaticGraphRunner:
    """Captures and replays N=1 B in {1,2} (L in {64,128,192,256}) fwd+bwd graphs with fp32 static leaves."""

    def __init__(self, base: Base, ce_chunk: int = 1024, r_max: int = 16):
        self.base = base
        self.ce_chunk = ce_chunk
        self.r_max = r_max
        self.enabled = base.device.type == "cuda" and base.dtype == torch.float16
        raw_b = os.environ.get("SOUP_N1_BUCKETS", "64,128,192,256")
        self.allowed_L = tuple(sorted(int(x) for x in raw_b.split(",") if x.strip()))
        self.max_B = int(os.environ.get("SOUP_CG_MAX_B", "2"))
        self.proxy = _StaticAdapterProxy(r_max, base) if self.enabled else None
        self.graph_pool = torch.cuda.graph_pool_handle() if self.enabled else None
        self.buckets: dict[tuple[int, int], dict] = {}
        self.failed_buckets: set[tuple[int, int]] = set()

    def can_run(self, job, rows) -> tuple[int, int] | None:
        if not self.enabled or not self.allowed_L or job.overflows > 0:
            return None
        s = job.spec
        if s["r"] > self.r_max:
            return None
        B = len(rows)
        if B < 1 or B > self.max_B:
            return None
        L_max = max(len(r[1]) for r in rows)
        L_cap = next((L for L in self.allowed_L if L_max <= L), None)
        if L_cap is None or (B, L_cap) in self.failed_buckets:
            return None
        return (B, L_cap)

    def _static_hidden(self, ids_buf, cos_buf, sin_buf, B: int, L_cap: int):
        m = self.base
        dt = m.dtype
        T = B * L_cap
        h = F.embedding(ids_buf, m.embed)
        px = self.proxy
        sc = px.scale_buf
        # Cast fp32 static LoRA slabs once per forward (matches Adapter.cast() exact fp32 grad accumulation)
        a_qkv_all = torch.cat([px.A_slabs["q_proj"], px.A_slabs["k_proj"], px.A_slabs["v_proj"]], dim=1).to(dt)
        a_gu_all = torch.cat([px.A_slabs["gate_proj"], px.A_slabs["up_proj"]], dim=1).to(dt)
        half_A = {t: px.A_slabs[t].to(dt) for t in ("o_proj", "down_proj")}
        half_B = {t: (px.B_slabs[t] * sc).to(dt) for t in TARGETS}
        for li in range(m.n_layers):
            P = m.layers[li]
            x = _rms_impl(h, P["in_norm"], m.eps)
            qkv = F.linear(x, P["qkv_proj"])
            q, k, v = qkv.split([m.q_dim, m.kv_dim, m.kv_dim], dim=-1)
            hq, hk, hv = F.linear(x, a_qkv_all[li]).split(self.r_max, dim=-1)
            q = q + F.linear(hq, half_B["q_proj"][li])
            k = k + F.linear(hk, half_B["k_proj"][li])
            v = v + F.linear(hv, half_B["v_proj"][li])

            q = q.view(T, m.n_heads, m.head_dim)
            k = k.view(T, m.n_kv, m.head_dim)
            v = v.view(T, m.n_kv, m.head_dim)
            q, k = _qk_norm_rope_impl(q, k, P["q_norm"], P["k_norm"], cos_buf, sin_buf, m.eps)
            if not m.use_gqa:
                rep = m.n_heads // m.n_kv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            q4 = q.view(B, L_cap, m.n_heads, m.head_dim).transpose(1, 2)
            k4 = k.view(B, L_cap, m.n_heads, m.head_dim).transpose(1, 2)
            v4 = v.view(B, L_cap, m.n_heads, m.head_dim).transpose(1, 2)
            o = F.scaled_dot_product_attention(q4, k4, v4, is_causal=True, enable_gqa=m.use_gqa)
            o = o.transpose(1, 2).reshape(T, m.q_dim)

            o_lin = F.linear(o, P["o_proj"]) + F.linear(F.linear(o, half_A["o_proj"][li]), half_B["o_proj"][li])
            h = h + o_lin

            x = _rms_impl(h, P["post_norm"], m.eps)
            gu = F.linear(x, P["gate_up_proj"])
            g, u = gu.chunk(2, dim=-1)
            hg, hu = F.linear(x, a_gu_all[li]).split(self.r_max, dim=-1)
            g = g + F.linear(hg, half_B["gate_proj"][li])
            u = u + F.linear(hu, half_B["up_proj"][li])
            act = _silu_mul_pair_impl(g, u)
            d_lin = F.linear(act, P["down_proj"]) + F.linear(F.linear(act, half_A["down_proj"][li]), half_B["down_proj"][li])
            h = h + d_lin
        return _rms_impl(h, m.norm, m.eps)

    def _get_or_capture(self, B: int, L_cap: int) -> dict | None:
        key = (B, L_cap)
        if key in self.buckets:
            return self.buckets[key]
        if key in self.failed_buckets:
            return None
        dev = self.base.device
        T = B * L_cap
        n_pred = B * (L_cap - 1)
        ids_buf = torch.zeros(T, dtype=torch.long, device=dev)
        pos = torch.arange(L_cap, dtype=torch.long, device=dev).repeat(B)
        cos_buf = self.base.cos[pos][:, None, :].contiguous()
        sin_buf = self.base.sin[pos][:, None, :].contiguous()
        pred_buf = torch.zeros(n_pred, dtype=torch.long, device=dev)
        tgt_buf = torch.zeros(n_pred, dtype=torch.long, device=dev)
        wts_buf = torch.zeros(n_pred, dtype=torch.float32, device=dev)
        losses_buf = torch.zeros(n_pred, dtype=torch.float32, device=dev)

        # Pinned CPU staging buffers avoid per-step tensor allocation and enable non-blocking H2D
        ids_pin = torch.zeros(T, dtype=torch.long, pin_memory=True)
        pred_pin = torch.zeros(n_pred, dtype=torch.long, pin_memory=True)
        tgt_pin = torch.zeros(n_pred, dtype=torch.long, pin_memory=True)
        wts_pin = torch.zeros(n_pred, dtype=torch.float32, pin_memory=True)

        cg_ce = os.environ.get("SOUP_CG_CE", "adaptive")
        v_chunk = int(os.environ.get("SOUP_V_CHUNK", "8192"))
        ce_full_max = int(os.environ.get("SOUP_CE_FULL_MAX", "512"))
        use_triton_single = _HAS_TRITON and os.environ.get("SOUP_TRITON_CE", "1") != "0" and (
            cg_ce == "triton" or (cg_ce == "adaptive" and n_pred <= ce_full_max)
        )

        def fwd_bwd():
            h = self._static_hidden(ids_buf, cos_buf, sin_buf, B, L_cap).index_select(0, pred_buf)
            if use_triton_single:
                chunk = max(n_pred, 1) if n_pred <= ce_full_max else self.ce_chunk
                losses = TritonChunkedCE.apply(h, self.base.lm_head, tgt_buf, chunk)
            elif cg_ce in ("vocab", "adaptive") and _HAS_TRITON and os.environ.get("SOUP_TRITON_CE", "1") != "0":
                losses = VocabChunkedCE.apply(h, self.base.lm_head, tgt_buf, v_chunk)
            else:
                losses = ChunkedCE.apply(h, self.base.lm_head, tgt_buf, self.ce_chunk)
            losses_buf.copy_(losses.detach())
            (losses * wts_buf).sum().backward()

        try:
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                for _ in range(3):
                    self.proxy.zero_grads()
                    fwd_bwd()
            torch.cuda.current_stream(dev).wait_stream(s)
            torch.cuda.synchronize(dev)

            self.proxy.zero_grads()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.graph_pool, stream=s):
                fwd_bwd()
            torch.cuda.synchronize(dev)

            entry = {
                "graph": g,
                "ids": ids_buf,
                "pred": pred_buf,
                "tgt": tgt_buf,
                "wts": wts_buf,
                "losses": losses_buf,
                "ids_pin": ids_pin,
                "pred_pin": pred_pin,
                "tgt_pin": tgt_pin,
                "wts_pin": wts_pin,
                "B": B,
                "L_cap": L_cap,
            }
            self.buckets[key] = entry
            return entry
        except Exception:
            self.failed_buckets.add(key)
            return None

    def warmup_common(self):
        if not self.enabled:
            return
        for B in range(1, self.max_B + 1):
            for L_cap in self.allowed_L:
                self._get_or_capture(B, L_cap)

    def run_step(self, job, rows, weight: float) -> float | None:
        """Run one N=1 step via static CUDA Graph. Returns total raw loss sum or None on fallback."""
        key = self.can_run(job, rows)
        if key is None:
            return None
        entry = self._get_or_capture(*key)
        if entry is None:
            return None
        B, L_cap = key
        T = B * L_cap
        n_pred = B * (L_cap - 1)

        pred_list, tgt_list = [], []
        for b, row in enumerate(rows):
            x, lab = row[1], row[2]
            n = len(x)
            base_off = b * L_cap
            if len(row) >= 5:
                for off, yt in zip(row[3], row[4]):
                    pred_list.append(base_off + off)
                    tgt_list.append(yt)
            else:
                for j in range(n - 1):
                    yt = lab[j + 1]
                    if yt != -100:
                        pred_list.append(base_off + j)
                        tgt_list.append(yt)

        k_n = len(pred_list)
        if k_n > n_pred:
            return None
        pad_n = n_pred - k_n
        entry["ids_pin"].zero_()
        ids_np = entry["ids_pin"].numpy()
        for b, row in enumerate(rows):
            x = row[1]
            base_off = b * L_cap
            ids_np[base_off:base_off + len(x)] = x
        entry["pred_pin"].numpy()[:k_n] = pred_list
        if pad_n:
            entry["pred_pin"].numpy()[k_n:] = 0
        entry["tgt_pin"].numpy()[:k_n] = tgt_list
        if pad_n:
            entry["tgt_pin"].numpy()[k_n:] = 0
        wts_np = entry["wts_pin"].numpy()
        wts_np[:k_n] = weight
        if pad_n:
            wts_np[k_n:] = 0.0

        entry["ids"].copy_(entry["ids_pin"], non_blocking=True)
        entry["pred"].copy_(entry["pred_pin"], non_blocking=True)
        entry["tgt"].copy_(entry["tgt_pin"], non_blocking=True)
        entry["wts"].copy_(entry["wts_pin"], non_blocking=True)

        self.proxy.load_from(job.adapter)
        self.proxy.zero_grads()
        entry["graph"].replay()
        self.proxy.copy_grads_to(job.adapter)
        if k_n == 0:
            return 0.0
        raw = float(entry["losses"][:k_n].sum().item())
        if not math.isfinite(raw):
            return None
        return raw

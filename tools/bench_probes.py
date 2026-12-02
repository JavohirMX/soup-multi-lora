"""Phase-1 T4 profiling & out-of-the-box kernel/batching probes for dev-v11."""
from __future__ import annotations

import copy
import importlib.util
import math
import os
import random
import time
import traceback

import torch
import torch.nn.functional as F

from service.engine import Engine, JobRun
from service.model import TARGETS, Base, Batch, ChunkedCE, Forward


def _ms(t0: float, t1: float) -> float:
    return round((t1 - t0) * 1000.0, 2)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _profile_one(base: Base, label: str, jobs: list[JobRun], iters: int, mb_tokens=4096, ce_chunk=256) -> dict:
    """Measure CPU prep, cast, fwd, bwd, opt, and pad ratio for a multi-step regime."""
    eng = Engine(base, mb_tokens=mb_tokens, mb_pad=mb_tokens * 2, ce_chunk=ce_chunk)
    # Warmup 2 iterations
    for _ in range(2):
        live = [j for j in jobs if j.done_steps < j.total_steps]
        if live:
            eng.iterate(live)
    _sync()
    torch.cuda.reset_peak_memory_stats()

    tot_prep = tot_cast = tot_fwd = tot_ce_fwd = tot_bwd = tot_opt = 0.0
    tot_tok = tot_bl = tot_t = tot_mbs = 0
    dev = base.device

    for _ in range(iters):
        live = [j for j in jobs if j.done_steps < j.total_steps]
        if not live:
            break
        t_iter0 = time.perf_counter()
        rows, weight_of, ntok = [], {}, {}
        for slot, j in enumerate(live):
            if j.adapter is None:
                s = j.spec
                from service.engine import Adapter
                j.adapter = Adapter(s["r"], s["alpha"], s["targets"], s["lr"], s["seed"], base)
            idx = sorted(j.steps[j.done_steps], key=lambda i: j.lens[i])
            n = sum(j.ntok[i] for i in idx)
            ntok[slot] = n
            weight_of[slot] = j.adapter.loss_scale / n if n else 0.0
            rows += [(slot, j.rows[i][0], j.rows[i][1]) for i in idx]
        adapters = {slot: j.adapter for slot, j in enumerate(live)}
        loss_sum = torch.zeros(len(live), dtype=torch.float32, device=dev)

        t0 = time.perf_counter()
        mbs = eng._microbatches(rows)
        tot_prep += time.perf_counter() - t0
        tot_mbs += len(mbs)

        for mb in mbs:
            t0 = time.perf_counter()
            present = {r[0] for r in mb}
            for s in present:
                adapters[s].cast()
            _sync()
            t1 = time.perf_counter()
            tot_cast += t1 - t0

            bt = Batch(mb, weight_of, adapters, dev)
            _sync()
            t2 = time.perf_counter()
            tot_prep += t2 - t1
            tot_bl += bt.B * bt.L
            tot_t += bt.T

            if bt.pred.numel():
                h = eng.fwd.hidden(bt).index_select(0, bt.pred)
                _sync()
                t3 = time.perf_counter()
                losses = ChunkedCE.apply(h, base.lm_head, bt.tgt, ce_chunk)
                loss = (losses * bt.wts).sum()
                _sync()
                t4 = time.perf_counter()
                tot_fwd += t4 - t2
                tot_ce_fwd += t4 - t3

                loss.backward()
                slots = torch.tensor(bt.slot_of_pred, dtype=torch.long, device=dev)
                loss_sum.index_add_(0, slots, losses.detach())
                _sync()
                t5 = time.perf_counter()
                tot_bwd += t5 - t4
            for s in present:
                adapters[s].uncast()

        t6 = time.perf_counter()
        found = []
        for slot, j in enumerate(live):
            a = j.adapter
            for p in a.params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            f = torch.zeros(1, device=dev)
            grads = [p.grad for p in a.params]
            if ntok[slot] > 0:
                torch._amp_foreach_non_finite_check_and_unscale_(grads, f, torch.full((1,), 1.0 / a.loss_scale, device=dev))
            found.append(f)
        found = torch.cat(found).cpu().tolist()
        _ = loss_sum.cpu().tolist()
        for slot, j in enumerate(live):
            a = j.adapter
            if ntok[slot] == 0 or found[slot] > 0:
                a.opt.zero_grad(set_to_none=True)
                if found[slot] > 0:
                    a.loss_scale = max(a.loss_scale / 2, 1.0)
            else:
                torch.nn.utils.clip_grad_norm_(a.params, 1.0, foreach=True)
                a.opt.step()
                a.opt.zero_grad(set_to_none=True)
                j.done_steps += 1
        _sync()
        tot_opt += time.perf_counter() - t6
        tot_tok += sum(len(r[1]) for r in rows)

    tot_s = tot_prep + tot_cast + tot_fwd + tot_bwd + tot_opt
    rec = {
        "regime": label,
        "iters": iters,
        "mbs_per_iter": round(tot_mbs / iters, 2),
        "iter_ms": round(tot_s / iters * 1000, 1),
        "prep_ms": round(tot_prep / iters * 1000, 1),
        "cast_ms": round(tot_cast / iters * 1000, 1),
        "fwd_ms": round(tot_fwd / iters * 1000, 1),
        "ce_fwd_ms": round(tot_ce_fwd / iters * 1000, 1),
        "bwd_ms": round(tot_bwd / iters * 1000, 1),
        "opt_ms": round(tot_opt / iters * 1000, 1),
        "prep_pct": round(100.0 * tot_prep / max(tot_s, 1e-9), 1),
        "pad_ratio": round(tot_bl / max(tot_t, 1), 3),
        "tok_per_s": round(tot_tok / max(tot_s, 1e-9)),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    print("profile", rec, flush=True)
    del eng
    torch.cuda.empty_cache()
    return rec


def sec_profile(base: Base, out: dict, synth_job):
    all_t = list(TARGETS)
    regimes = [
        ("tiny_n1_bs1", [synth_job("t0", 64, 1, 60, 256, r=16, targets=all_t, seed=1)], 12),
        ("tiny_n8", [synth_job(f"t{i}", 64, 1 if i % 2 == 0 else 2, 60, 256, r=8 if i % 2 else 16, targets=all_t, seed=i)
                     for i in range(8)], 8),
        ("steady_n1_bs8", [synth_job("s0", 160, 8, 120, 500, r=16, targets=all_t, seed=2)], 8),
        ("steady_n2_bs8", [synth_job(f"s{i}", 160, 8, 120, 500, r=16, targets=all_t, seed=10 + i) for i in range(2)], 6),
        ("hetero_n4", [
            synth_job("h0", 160, 4, 128, 1024, r=32, targets=all_t, seed=20),
            synth_job("h1", 160, 8, 64, 256, r=16, targets=["q_proj", "v_proj"], seed=21),
            synth_job("h2", 160, 4, 256, 512, r=64, targets=["q_proj", "k_proj", "v_proj", "o_proj"], seed=22),
            synth_job("h3", 160, 16, 64, 128, r=8, targets=all_t, seed=23),
        ], 6),
    ]
    res = []
    for name, jobs, iters in regimes:
        try:
            res.append(_profile_one(base, name, jobs, iters))
        except Exception:
            err = {"regime": name, "error": traceback.format_exc()[-1500:]}
            print("profile failed", err, flush=True)
            res.append(err)
    out["profile"] = res


def _probe_ce(base: Base, out: dict):
    dev = base.device
    n_tok = 2048
    res = {"chunks": []}
    h = torch.randn(n_tok, base.hidden, device=dev, dtype=base.dtype, requires_grad=True)
    tgt = torch.randint(0, base.lm_head.shape[0], (n_tok,), device=dev)
    for chunk in (128, 256, 512, 1024):
        try:
            torch.cuda.reset_peak_memory_stats()
            for _ in range(2):
                h.grad = None
                loss = ChunkedCE.apply(h, base.lm_head, tgt, chunk).mean()
                loss.backward()
            _sync()
            t0 = time.perf_counter()
            for _ in range(10):
                h.grad = None
                loss = ChunkedCE.apply(h, base.lm_head, tgt, chunk).mean()
                loss.backward()
            _sync()
            dt = (time.perf_counter() - t0) / 10
            rec = {"ce_chunk": chunk, "ms": round(dt * 1000, 2), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        except Exception:
            rec = {"ce_chunk": chunk, "error": traceback.format_exc()[-800:]}
        print("kernel_ce", rec, flush=True)
        res["chunks"].append(rec)

    # Probe torch.compile on CE & custom Triton chunked CE (no fp32 [chunk, V] allocation)
    for pkg in ("triton", "xformers", "flash_attn", "liger_kernel"):
        spec = importlib.util.find_spec(pkg)
        val = None
        if spec is not None:
            try:
                m = __import__(pkg)
                val = getattr(m, "__version__", "installed")
            except Exception as e:
                val = f"import_err:{e!r}"
        res[f"pkg_{pkg}"] = val
    print("kernel_pkgs", {k: v for k, v in res.items() if k.startswith("pkg_")}, flush=True)

    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _ce_fwd_lse_k(lg_ptr, tgt_ptr, out_ptr, lse_ptr, stride_m, V, BLOCK: tl.constexpr):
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
        def _ce_bwd_inplace_k(lg_ptr, tgt_ptr, lse_ptr, g_ptr, stride_m, V, BLOCK: tl.constexpr):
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

        class _TritonChunkedCE(torch.autograd.Function):
            @staticmethod
            def forward(ctx, h, W, tgt, chunk):
                n, V = h.shape[0], W.shape[0]
                out = torch.empty(n, dtype=torch.float32, device=h.device)
                lse = torch.empty(n, dtype=torch.float32, device=h.device)
                for s in range(0, n, chunk):
                    e = min(s + chunk, n)
                    lg = h[s:e] @ W.t()  # fp16 [chunk, V]
                    _ce_fwd_lse_k[(e - s,)](lg, tgt[s:e], out[s:e], lse[s:e], lg.stride(0), V, BLOCK=4096)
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
                    _ce_bwd_inplace_k[(e - s,)](lg, tgt[s:e], lse[s:e], g[s:e], lg.stride(0), V, BLOCK=4096)
                    gh[s:e] = lg @ W
                return gh, None, None, None

        # Parity check vs ChunkedCE
        h_ref = h.detach().clone().requires_grad_()
        h_tri = h.detach().clone().requires_grad_()
        l_ref = ChunkedCE.apply(h_ref, base.lm_head, tgt, 256)
        l_tri = _TritonChunkedCE.apply(h_tri, base.lm_head, tgt, 512)
        l_ref.mean().backward()
        l_tri.mean().backward()
        res["triton_ce_loss_diff"] = round((l_ref - l_tri).abs().max().item(), 5)
        res["triton_ce_grad_diff"] = round((h_ref.grad - h_tri.grad).abs().max().item(), 5)

        triton_chunks = []
        for chunk in (512, 1024, 2048):
            torch.cuda.reset_peak_memory_stats()
            for _ in range(2):
                h.grad = None
                _TritonChunkedCE.apply(h, base.lm_head, tgt, chunk).mean().backward()
            _sync()
            t0 = time.perf_counter()
            for _ in range(10):
                h.grad = None
                _TritonChunkedCE.apply(h, base.lm_head, tgt, chunk).mean().backward()
            _sync()
            triton_chunks.append({
                "triton_chunk": chunk,
                "ms": round((time.perf_counter() - t0) / 10 * 1000, 2),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            })
        res["triton_chunks"] = triton_chunks
        print("kernel_triton_ce", res["triton_chunks"], "diffs:", res["triton_ce_loss_diff"], res["triton_ce_grad_diff"], flush=True)
    except Exception:
        res["triton_ce_err"] = traceback.format_exc()[-1000:]
        print("triton_ce failed", res["triton_ce_err"], flush=True)
    out["ce_probe"] = res


def _probe_attention(base: Base, out: dict):
    """Compare padded [B, L] SDPA vs block-diagonal unpadded SDPA & flex_attention."""
    dev, dt = base.device, base.dtype
    rng = random.Random(42)
    lens = [rng.choice([96, 128, 192, 256, 480, 960]) for _ in range(8)]
    T = sum(lens)
    B, L = len(lens), max(lens)
    H, Hkv, D = base.n_heads, base.n_kv, base.head_dim
    res = {"lens": lens, "T": T, "BL": B * L, "pad_ratio": round(B * L / T, 2)}

    # 1. Baseline padded [B, L] with repeat_interleave
    q = torch.randn(B, H, L, D, device=dev, dtype=dt, requires_grad=True)
    k = torch.randn(B, Hkv, L, D, device=dev, dtype=dt, requires_grad=True)
    v = torch.randn(B, Hkv, L, D, device=dev, dtype=dt, requires_grad=True)
    g = torch.randn(B, H, L, D, device=dev, dtype=dt)

    def run_padded():
        kr = k.repeat_interleave(H // Hkv, dim=1)
        vr = v.repeat_interleave(H // Hkv, dim=1)
        o = F.scaled_dot_product_attention(q, kr, vr, is_causal=True)
        o.backward(g)

    for _ in range(3):
        q.grad = k.grad = v.grad = None
        run_padded()
    _sync()
    t0 = time.perf_counter()
    for _ in range(28):
        q.grad = k.grad = v.grad = None
        run_padded()
    _sync()
    res["padded_28layers_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    # 2. Packed [1, H, T, D] with float block-diagonal causal mask via EFFICIENT_ATTENTION
    qp = torch.randn(1, H, T, D, device=dev, dtype=dt, requires_grad=True)
    kp = torch.randn(1, Hkv, T, D, device=dev, dtype=dt, requires_grad=True)
    vp = torch.randn(1, Hkv, T, D, device=dev, dtype=dt, requires_grad=True)
    gp = torch.randn(1, H, T, D, device=dev, dtype=dt)
    seg_id = torch.cat([torch.full((ln,), i, device=dev) for i, ln in enumerate(lens)])
    pos = torch.arange(T, device=dev)
    allow = (seg_id[:, None] == seg_id[None, :]) & (pos[:, None] >= pos[None, :])
    bias = torch.where(allow, 0.0, float("-inf")).to(dt).view(1, 1, T, T)

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        def run_packed_bias():
            kr = kp.repeat_interleave(H // Hkv, dim=1)
            vr = vp.repeat_interleave(H // Hkv, dim=1)
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                o = F.scaled_dot_product_attention(qp, kr, vr, attn_mask=bias)
            o.backward(gp)

        for _ in range(3):
            qp.grad = kp.grad = vp.grad = None
            run_packed_bias()
        _sync()
        t0 = time.perf_counter()
        for _ in range(28):
            qp.grad = kp.grad = vp.grad = None
            run_packed_bias()
        _sync()
        res["packed_bias_28layers_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    except Exception:
        res["packed_bias_err"] = traceback.format_exc()[-800:]

    # 3. flex_attention block-diagonal causal + GQA
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        seg_id_cpu = torch.cat([torch.full((ln,), i, device=dev) for i, ln in enumerate(lens)])
        def mask_mod(b, h, q_idx, kv_idx):
            return (seg_id_cpu[q_idx] == seg_id_cpu[kv_idx]) & (q_idx >= kv_idx)
        bm = create_block_mask(mask_mod, B=None, H=None, Q_LEN=T, KV_LEN=T, device=dev)
        cflex = torch.compile(flex_attention)
        for _ in range(3):
            qp.grad = kp.grad = vp.grad = None
            o = cflex(qp, kp, vp, block_mask=bm, enable_gqa=True)
            o.backward(gp)
        _sync()
        t0 = time.perf_counter()
        for _ in range(28):
            qp.grad = kp.grad = vp.grad = None
            o = cflex(qp, kp, vp, block_mask=bm, enable_gqa=True)
            o.backward(gp)
        _sync()
        res["flex_gqa_28layers_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    except Exception:
        res["flex_gqa_err"] = traceback.format_exc()[-800:]

    print("kernel_attn", res, flush=True)
    out["attn_probe"] = res


def _probe_cudagraph_n1(base: Base, out: dict, synth_job):
    """Benchmark CUDAGraph fwd+bwd on N=1 fixed padded (B=1, L=256) and (B=2, L=256) vs eager."""
    dev = base.device
    results = []
    for bs, L in ((1, 256), (2, 256), (8, 512)):
        try:
            eng = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=256)
            j = synth_job("cg", 64, bs, L // 2, L, r=16, targets=list(TARGETS), seed=5)
            # Run 3 warmup steps
            for _ in range(3):
                eng.iterate([j])
            _sync()
            t0 = time.perf_counter()
            for _ in range(10):
                eng.iterate([j])
            _sync()
            eager_ms = (time.perf_counter() - t0) / 10 * 1000

            # Build static padded batch tensors for (B=bs, L=L)
            from service.engine import Adapter
            ad = Adapter(16, 32, list(TARGETS), 1e-4, 5, base)
            rows = [(0, j.rows[k][0] + [0] * (L - len(j.rows[k][0])),
                     j.rows[k][1] + [-100] * (L - len(j.rows[k][1]))) for k in range(bs)]
            # Recompute Batch tensors cleanly at exact (B, L)
            w_of = {0: ad.loss_scale / max(sum(1 for r in rows for y in r[2][1:] if y != -100), 1)}
            ad.cast()
            bt = Batch(rows, w_of, {0: ad}, dev)
            # Pad pred/tgt/wts to fixed bs*(L-1) for static shape CE
            n_static = bs * (L - 1)
            pred_buf = torch.zeros(n_static, dtype=torch.long, device=dev)
            tgt_buf = torch.zeros(n_static, dtype=torch.long, device=dev)
            wts_buf = torch.zeros(n_static, dtype=torch.float32, device=dev)
            k_n = bt.pred.numel()
            pred_buf[:k_n] = bt.pred
            tgt_buf[:k_n] = bt.tgt
            wts_buf[:k_n] = bt.wts

            bt.pred, bt.tgt, bt.wts = pred_buf, tgt_buf, wts_buf

            def step_fn():
                ad.opt.zero_grad(set_to_none=False)
                ad.cast()
                h = eng.fwd.hidden(bt).index_select(0, bt.pred)
                losses = ChunkedCE.apply(h, base.lm_head, bt.tgt, 256)
                (losses * bt.wts).sum().backward()
                return losses

            # Warmup on side stream before graph capture
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    step_fn()
                    ad.opt.step()
            torch.cuda.current_stream().wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                losses_out = step_fn()

            _sync()
            t0 = time.perf_counter()
            for _ in range(10):
                g.replay()
                ad.opt.step()
            _sync()
            cg_ms = (time.perf_counter() - t0) / 10 * 1000
            rec = {"bs": bs, "L": L, "eager_ms": round(eager_ms, 1), "cudagraph_ms": round(cg_ms, 1),
                   "speedup": round(eager_ms / cg_ms, 2)}
            del g, bt, ad, eng, losses_out
        except Exception:
            rec = {"bs": bs, "L": L, "error": traceback.format_exc()[-1000:]}
        print("kernel_cg", rec, flush=True)
        results.append(rec)
        torch.cuda.empty_cache()
    out["cudagraph_probe"] = results


class _FusedSingleForward(Forward):
    """Test fusing QKV and GateUp A-projections into one F.linear for N<=3 segments."""

    def _apply_fused_qkv_lora(self, qkv, x, li, bt):
        m = self.m
        q, k, v = qkv.split([m.q_dim, m.kv_dim, m.kv_dim], dim=-1)
        aq = bt.target_segs["q_proj"]
        ak = bt.target_segs["k_proj"]
        av = bt.target_segs["v_proj"]
        if (1 <= len(aq) <= 3 and len(aq) == len(ak) == len(av)
                and all(q_[2] is k_[2] is v_[2] and q_[0] == k_[0] == v_[0] and q_[1] == k_[1] == v_[1]
                        for q_, k_, v_ in zip(aq, ak, av))):
            dq_p, dk_p, dv_p = [], [], []
            pos = 0
            for s, e, a in aq:
                if s > pos:
                    dq_p.append(x.new_zeros(s - pos, m.q_dim))
                    dk_p.append(x.new_zeros(s - pos, m.kv_dim))
                    dv_p.append(x.new_zeros(s - pos, m.kv_dim))
                aw_q, bw_q = a.half_weights(li, "q_proj")
                aw_k, bw_k = a.half_weights(li, "k_proj")
                aw_v, bw_v = a.half_weights(li, "v_proj")
                xs = x if (s == 0 and e == bt.T) else x[s:e]
                hq, hk, hv = F.linear(xs, torch.cat([aw_q, aw_k, aw_v], dim=0)).split(a.r, dim=-1)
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
        return super()._apply_fused_qkv_lora(qkv, x, li, bt)

    def _apply_fused_gu_lora(self, gu, x, li, bt):
        ag = bt.target_segs["gate_proj"]
        au = bt.target_segs["up_proj"]
        if (1 <= len(ag) <= 3 and len(ag) == len(au)
                and all(g_[2] is u_[2] and g_[0] == u_[0] and g_[1] == u_[1] for g_, u_ in zip(ag, au))):
            g, u = gu.chunk(2, dim=-1)
            dg_p, du_p = [], []
            pos = 0
            out_dim = g.shape[-1]
            for s, e, a in ag:
                if s > pos:
                    dg_p.append(x.new_zeros(s - pos, out_dim))
                    du_p.append(x.new_zeros(s - pos, out_dim))
                aw_g, bw_g = a.half_weights(li, "gate_proj")
                aw_u, bw_u = a.half_weights(li, "up_proj")
                xs = x if (s == 0 and e == bt.T) else x[s:e]
                hg, hu = F.linear(xs, torch.cat([aw_g, aw_u], dim=0)).split(a.r, dim=-1)
                dg_p.append(F.linear(hg, bw_g))
                du_p.append(F.linear(hu, bw_u))
                pos = e
            if pos < bt.T:
                dg_p.append(x.new_zeros(bt.T - pos, out_dim))
                du_p.append(x.new_zeros(bt.T - pos, out_dim))
            dg = dg_p[0] if len(dg_p) == 1 else torch.cat(dg_p, dim=0)
            du = du_p[0] if len(du_p) == 1 else torch.cat(du_p, dim=0)
            return torch.cat([g + dg, u + du], dim=-1)
        return super()._apply_fused_gu_lora(gu, x, li, bt)


def _probe_fused_single(base: Base, out: dict, synth_job):
    results = []
    for n, bs, lo, hi in ((1, 1, 60, 256), (1, 8, 120, 500), (2, 8, 120, 500)):
        try:
            e1 = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=256)
            e2 = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=256)
            e2.fwd = _FusedSingleForward(base, ce_chunk=256)
            jobs1 = [synth_job(f"f{i}", 128, bs, lo, hi, r=16, targets=list(TARGETS), seed=7 + i) for i in range(n)]
            jobs2 = copy.deepcopy(jobs1)
            for _ in range(2):
                e1.iterate(jobs1)
                e2.iterate(jobs2)
            _sync()
            t0 = time.perf_counter()
            for _ in range(8):
                e1.iterate(jobs1)
            _sync()
            base_ms = (time.perf_counter() - t0) / 8 * 1000
            t0 = time.perf_counter()
            for _ in range(8):
                e2.iterate(jobs2)
            _sync()
            fused_ms = (time.perf_counter() - t0) / 8 * 1000
            rec = {"n": n, "bs": bs, "len": [lo, hi], "base_ms": round(base_ms, 1), "fused_ms": round(fused_ms, 1),
                   "speedup": round(base_ms / fused_ms, 3)}
            del e1, e2, jobs1, jobs2
        except Exception:
            rec = {"n": n, "bs": bs, "error": traceback.format_exc()[-800:]}
        print("kernel_fused_single", rec, flush=True)
        results.append(rec)
        torch.cuda.empty_cache()
    out["fused_single_probe"] = results


def sec_kernels(base: Base, out: dict, synth_job):
    _probe_ce(base, out)
    _probe_attention(base, out)
    _probe_cudagraph_n1(base, out, synth_job)
    _probe_fused_single(base, out, synth_job)


def _length_grouped_steps(rows: list, bs: int, epochs: int, seed: int, jitter: float) -> list[list[int]]:
    """Build length-homogeneous bs-sized steps per epoch, then shuffle step execution order."""
    rng = random.Random(seed)
    n = len(rows)
    lens = [len(ids) for ids, _ in rows]
    steps = []
    for _ in range(epochs):
        perm = list(range(n))
        rng.shuffle(perm)
        if jitter >= 0:
            # Sort with multiplicative jitter so step lengths match closely while preserving variation
            perm.sort(key=lambda i: lens[i] * (1.0 + rng.uniform(-jitter, jitter)))
        ep_steps = [perm[k:k + bs] for k in range(0, n, bs)]
        rng.shuffle(ep_steps)
        steps.extend(ep_steps)
    return steps


def sec_pack_ab(base: Base, out: dict, kit: str):
    """Compare random step grouping vs length-grouped shuffled steps on padding, speed, and quality."""
    import io
    import json
    import multiprocessing
    import sys
    import tarfile
    sys.path.insert(0, kit)
    import soup_ref as S
    from transformers import AutoTokenizer
    from service.export import build_tar
    from service.formatting import Formatter

    ref = json.load(open(os.path.join(kit, "reference.json")))
    path = base.path
    fit = S.Fitter(path)
    sc = S.build_scenarios(S.load_dolly(), fit, False, seed=ref["seed"])
    fmt = Formatter(AutoTokenizer.from_pretrained(path))
    pick = []
    for name in ("steady", "tiny", "hetero", "burst"):
        pick += sc[name][:3]

    eval_dev = 1 if torch.cuda.device_count() > 1 else (base.device.index or 0)
    mp_ctx = multiprocessing.get_context("spawn")
    results = []
    for mode, jitter in (("random", -1.0), ("len_jitter_0.15", 0.15), ("len_exact_0.0", 0.0)):
        runs = []
        for j in pick:
            tr = j["train"]
            jr = JobRun({"id": j["job_id"], "tier": j["tier"], "deadline": 0, "arrival": 0, "r": j["lora"]["r"],
                         "alpha": j["lora"]["alpha"], "targets": j["lora"]["targets"], "lr": tr["lr"],
                         "epochs": tr["epochs"], "batch_size": tr["batch_size"], "seed": tr["seed"],
                         "rows": fmt.encode_many(j["examples"], tr["max_len"])})
            jr.steps = _length_grouped_steps(jr.rows, tr["batch_size"], tr["epochs"], tr["seed"], jitter)
            jr.total_steps = len(jr.steps)
            runs.append(jr)

        bl_tot = t_tot = 0
        for jr in runs:
            for st in jr.steps:
                ls = [jr.lens[i] for i in st]
                bl_tot += len(ls) * max(ls)
                t_tot += sum(ls)

        eng = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
        _sync()
        t0 = time.time()
        while any(r.done_steps < r.total_steps for r in runs):
            live = [r for r in runs if r.done_steps < r.total_steps]
            live.sort(key=lambda r: r.total_steps - r.done_steps)
            sel, tok = [], 0
            for r in live:
                st = r.next_step_tokens()
                if sel and tok + st > 4096:
                    continue
                sel.append(r)
                tok += st
            eng.iterate(sel)
            for r in sel:
                if r.done_steps >= r.total_steps:
                    d = f"/kaggle/working/pack_ab/{mode}/{r.id}"
                    os.makedirs(d, exist_ok=True)
                    s = r.spec
                    with tarfile.open(fileobj=io.BytesIO(build_tar(r.adapter.state_for_export(), s["r"], s["alpha"],
                                                                   s["targets"]))) as tf:
                        tf.extractall(d)
                    r.adapter = None
        _sync()
        train_s = time.time() - t0
        ovf = eng.stats["overflows"]
        del eng
        torch.cuda.empty_cache()

        items = [{"key": j["job_id"], "dir": f"/kaggle/working/pack_ab/{mode}/{j['job_id']}",
                  "val": j["val"], "max_len": j["train"]["max_len"]} for j in pick]
        ev_path = f"/kaggle/working/pack_ab/{mode}_eval.json"
        p = mp_ctx.Process(target=S.eval_worker, args=(eval_dev, items, path, ev_path))
        p.start()
        p.join()
        ev = json.load(open(ev_path))
        deltas = []
        for j in pick:
            k = j["job_id"]
            rj = ref["jobs"][k]
            m = sum(rj["loss_seeds"]) / len(rj["loss_seeds"])
            deltas.append(ev[k]["loss"] - m)
        rec = {
            "mode": mode,
            "pad_ratio": round(bl_tot / max(t_tot, 1), 3),
            "train_s": round(train_s, 2),
            "overflows": ovf,
            "mean_delta": round(sum(deltas) / len(deltas), 5),
            "max_delta": round(max(deltas), 5),
        }
        print("pack_ab", rec, flush=True)
        results.append(rec)
    out["pack_ab"] = results


def sec_tiny_lora(base: Base, out: dict, synth_job):
    """Compare _TileGroup vs direct F.linear on Tiny N=8 bs=1..2 steps."""
    import service.model as M
    orig_min, orig_tile = M.LORA_BMM_MIN, M.LORA_TILE_MAX
    results = []
    try:
        for bmm_min, tile_max in ((4, 128), (4, 64), (99, 128)):
            M.LORA_BMM_MIN = bmm_min
            M.LORA_TILE_MAX = tile_max
            eng = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
            jobs = [synth_job(f"t{i}", 64, 1 if i % 2 == 0 else 2, 60, 256, r=8 if i % 2 else 16,
                              targets=list(TARGETS), seed=i) for i in range(8)]
            for _ in range(2):
                eng.iterate(jobs)
            _sync()
            t0 = time.perf_counter()
            tok = 0
            for _ in range(8):
                tok += sum(j.next_step_tokens() for j in jobs)
                eng.iterate(jobs)
            _sync()
            dt = time.perf_counter() - t0
            rec = {"bmm_min": bmm_min, "tile_max": tile_max, "iter_ms": round(dt / 8 * 1000, 1),
                   "tok_per_s": round(tok / dt)}
            print("tiny_lora", rec, flush=True)
            results.append(rec)
            del jobs, eng
            torch.cuda.empty_cache()
    finally:
        M.LORA_BMM_MIN, M.LORA_TILE_MAX = orig_min, orig_tile
    out["tiny_lora"] = results


def _probe_v13_cudagraph(base: Base, out: dict, synth_job):
    """Test CUDAGraph N=1 (bs=1..2) with eager leaf ops inside graph + shared pool."""
    dev = base.device
    results = []
    pool = torch.cuda.graph_pool_handle()
    prev_compile = os.environ.get("SOUP_COMPILE")
    os.environ["SOUP_COMPILE"] = "0"
    try:
        from service.engine import Adapter
        fwd_eager = Forward(base, ce_chunk=1024, grad_ckpt=False)
        for bs, L in ((1, 160), (1, 256), (2, 256)):
            try:
                eng = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
                eng.fwd = fwd_eager
                j_eager = synth_job("cg_e", 64, bs, max(48, L // 2), min(L, int(L * 0.85)), r=16, targets=list(TARGETS), seed=5)
                for _ in range(3):
                    eng.iterate([j_eager])
                _sync()
                t0 = time.perf_counter()
                for _ in range(10):
                    eng.iterate([j_eager])
                _sync()
                eager_ms = (time.perf_counter() - t0) / 10 * 1000

                # Static buffers for (bs, L)
                ad = Adapter(16, 32, list(TARGETS), 1e-4, 5, base)
                # Static tokens & prediction positions up to bs * L
                T_st = bs * L
                ids_buf = torch.zeros(T_st, dtype=torch.long, device=dev)
                pos_buf = torch.arange(L, device=dev).repeat(bs)
                flat_buf = torch.arange(T_st, dtype=torch.long, device=dev)
                n_pred = bs * (L - 1)
                pred_buf = torch.zeros(n_pred, dtype=torch.long, device=dev)
                tgt_buf = torch.zeros(n_pred, dtype=torch.long, device=dev)
                wts_buf = torch.zeros(n_pred, dtype=torch.float32, device=dev)

                rows = [(0, j_eager.rows[k][0] + [0] * (L - len(j_eager.rows[k][0])),
                         j_eager.rows[k][1] + [-100] * (L - len(j_eager.rows[k][1]))) for k in range(bs)]
                bt0 = Batch(rows, {0: ad.loss_scale / 100.0}, {0: ad}, dev)
                ids_buf.copy_(bt0.ids)
                k_n = bt0.pred.numel()
                pred_buf[:k_n].copy_(bt0.pred)
                tgt_buf[:k_n].copy_(bt0.tgt)
                wts_buf[:k_n].copy_(bt0.wts)
                bt0.ids, bt0.pos, bt0.flat = ids_buf, pos_buf, flat_buf
                bt0.pred, bt0.tgt, bt0.wts = pred_buf, tgt_buf, wts_buf

                def step_fn():
                    ad.opt.zero_grad(set_to_none=False)
                    ad.cast()
                    losses = fwd_eager.token_losses(bt0)
                    (losses * bt0.wts).sum().backward()
                    return losses

                # Warmup on main stream first so params/opt/triton init cleanly
                for _ in range(3):
                    step_fn()
                    ad.opt.step()
                _sync()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    losses_out = step_fn()

                _sync()
                t0 = time.perf_counter()
                for _ in range(10):
                    # Realistic step: copy inputs into static buffers, replay graph, clip + opt.step()
                    ids_buf.copy_(bt0.ids)
                    g.replay()
                    torch.nn.utils.clip_grad_norm_(ad.params, 1.0, foreach=True)
                    ad.opt.step()
                _sync()
                cg_ms = (time.perf_counter() - t0) / 10 * 1000
                rec = {"bs": bs, "L": L, "eager_ms": round(eager_ms, 1), "cg_ms": round(cg_ms, 1),
                       "speedup": round(eager_ms / cg_ms, 2)}
                del g, losses_out, bt0, ad, eng
            except Exception:
                rec = {"bs": bs, "L": L, "error": traceback.format_exc()[-1000:]}
            print("v13_cg", rec, flush=True)
            results.append(rec)
            torch.cuda.empty_cache()
    finally:
        if prev_compile is None:
            os.environ.pop("SOUP_COMPILE", None)
        else:
            os.environ["SOUP_COMPILE"] = prev_compile
    out["v13_cudagraph"] = results


def _probe_v13_tiny_tiles_and_ce(base: Base, out: dict, synth_job):
    """Benchmark LORA_TILE_MAX in {128, 256, 512} on tiny_n8 and Triton CE warp/block variants."""
    import service.model as M
    orig_min, orig_tile = M.LORA_BMM_MIN, M.LORA_TILE_MAX
    tile_res = []
    try:
        M.LORA_BMM_MIN = 4
        for tmax in (128, 256, 512):
            M.LORA_TILE_MAX = tmax
            eng = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
            jobs = [synth_job(f"t{i}", 64, 1 if i % 2 == 0 else 2, 60, 256, r=8 if i % 2 else 16,
                              targets=list(TARGETS), seed=i) for i in range(8)]
            for _ in range(2):
                eng.iterate(jobs)
            _sync()
            t0 = time.perf_counter()
            tok = 0
            for _ in range(8):
                tok += sum(j.next_step_tokens() for j in jobs)
                eng.iterate(jobs)
            _sync()
            dt = time.perf_counter() - t0
            rec = {"tile_max": tmax, "iter_ms": round(dt / 8 * 1000, 1), "tok_per_s": round(tok / dt)}
            print("v13_tile", rec, flush=True)
            tile_res.append(rec)
            del jobs, eng
            torch.cuda.empty_cache()
    finally:
        M.LORA_BMM_MIN, M.LORA_TILE_MAX = orig_min, orig_tile
    out["v13_tiny_tiles"] = tile_res

    # Triton CE block/warp sweep
    import triton
    import triton.language as tl
    from service.model import _ce_bwd_inplace_kernel, _ce_fwd_lse_kernel
    dev = base.device
    h = torch.randn(2048, base.hidden, device=dev, dtype=base.dtype, requires_grad=True)
    tgt = torch.randint(0, base.lm_head.shape[0], (2048,), device=dev)
    ce_res = []
    for block, warps in ((4096, 4), (4096, 8), (8192, 8)):
        try:
            class _CEVar(torch.autograd.Function):
                @staticmethod
                def forward(ctx, h_, W_, tgt_):
                    n, V = h_.shape[0], W_.shape[0]
                    o = torch.empty(n, dtype=torch.float32, device=h_.device)
                    lse = torch.empty(n, dtype=torch.float32, device=h_.device)
                    for s in range(0, n, 1024):
                        e = min(s + 1024, n)
                        lg = h_[s:e] @ W_.t()
                        _ce_fwd_lse_kernel[(e - s,)](lg, tgt_[s:e], o[s:e], lse[s:e], lg.stride(0), V,
                                                     BLOCK=block, num_warps=warps)
                    ctx.save_for_backward(h_, W_, tgt_, lse)
                    return o
                @staticmethod
                def backward(ctx, g_):
                    h_, W_, tgt_, lse = ctx.saved_tensors
                    n, V = h_.shape[0], W_.shape[0]
                    gh = torch.empty_like(h_)
                    for s in range(0, n, 1024):
                        e = min(s + 1024, n)
                        lg = h_[s:e] @ W_.t()
                        _ce_bwd_inplace_kernel[(e - s,)](lg, tgt_[s:e], lse[s:e], g_[s:e], lg.stride(0), V,
                                                         BLOCK=block, num_warps=warps)
                        gh[s:e] = lg @ W_
                    return gh, None, None
            for _ in range(2):
                h.grad = None
                _CEVar.apply(h, base.lm_head, tgt).mean().backward()
            _sync()
            t0 = time.perf_counter()
            for _ in range(10):
                h.grad = None
                _CEVar.apply(h, base.lm_head, tgt).mean().backward()
            _sync()
            rec = {"block": block, "warps": warps, "ms": round((time.perf_counter() - t0) / 10 * 1000, 2)}
        except Exception:
            rec = {"block": block, "warps": warps, "error": traceback.format_exc()[-500:]}
        print("v13_ce", rec, flush=True)
        ce_res.append(rec)
    out["v13_ce"] = ce_res


def sec_v13_probes(base: Base, out: dict, synth_job):
    _probe_v13_tiny_tiles_and_ce(base, out, synth_job)
    _probe_v13_cudagraph(base, out, synth_job)

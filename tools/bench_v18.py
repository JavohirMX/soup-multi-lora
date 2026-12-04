"""v18-turbo T4 probes: Cutlass/NJT/Triton Varlen Attention, Adaptive CE, Zero-Clone SGMV, Fused RMSNorm+AdamW, Fixed Static CUDAGraph, and SHM 2-GPU Split-Step."""
from __future__ import annotations

import copy
import multiprocessing as mp
import os
import random
import time
import traceback

import torch
import torch.nn.functional as F

from service.engine import Adapter, Engine, JobRun
from service.ipc_shm import SplitShmPool
from service.model import TARGETS, Base, TritonChunkedCE
from service.triton_kernels import (
    VocabChunkedCE,
    cutlass_varlen_attn,
    fused_add_rms_norm,
    has_xformers,
    make_varlen_tile_plan,
    varlen_attn_reference,
)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _probe_v18_varlen(base: Base, out: dict, synth_job):
    dev, dt = base.device, base.dtype
    rng = random.Random(42)
    lens = [rng.choice([96, 128, 192, 256, 480, 960]) for _ in range(8)]
    T = sum(lens)
    B, L = len(lens), max(lens)
    H, Hkv, D = base.n_heads, base.n_kv, base.head_dim
    res = {"lens": lens, "T": T, "BL": B * L, "pad_ratio": round(B * L / T, 2), "has_xformers": has_xformers()}

    q = torch.randn(T, H, D, device=dev, dtype=dt, requires_grad=True)
    k = torch.randn(T, Hkv, D, device=dev, dtype=dt, requires_grad=True)
    v = torch.randn(T, Hkv, D, device=dev, dtype=dt, requires_grad=True)
    do = torch.randn(T, H, D, device=dev, dtype=dt)
    cu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(len(lens))], dtype=torch.int32, device=dev)
    cu64 = cu.long()
    plan = make_varlen_tile_plan(cu, 64, 32)

    o_ref = varlen_attn_reference(q, k, v, cu)
    (o_ref * do).sum().backward()
    dq_ref, dk_ref, dv_ref = q.grad.clone(), k.grad.clone(), v.grad.clone()

    # Padded SDPA 28-layer baseline
    qp = torch.randn(B, H, L, D, device=dev, dtype=dt, requires_grad=True)
    kp = torch.randn(B, Hkv, L, D, device=dev, dtype=dt, requires_grad=True)
    vp = torch.randn(B, Hkv, L, D, device=dev, dtype=dt, requires_grad=True)
    gp = torch.randn(B, H, L, D, device=dev, dtype=dt)
    for _ in range(3):
        qp.grad = kp.grad = vp.grad = None
        kr, vr = kp.repeat_interleave(H // Hkv, dim=1), vp.repeat_interleave(H // Hkv, dim=1)
        F.scaled_dot_product_attention(qp, kr, vr, is_causal=True).backward(gp)
    _sync()
    t0 = time.perf_counter()
    for _ in range(28):
        qp.grad = kp.grad = vp.grad = None
        kr, vr = kp.repeat_interleave(H // Hkv, dim=1), vp.repeat_interleave(H // Hkv, dim=1)
        F.scaled_dot_product_attention(qp, kr, vr, is_causal=True).backward(gp)
    _sync()
    res["padded_28l_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    backends = []
    for bk in (("xformers", "njt", "triton") if has_xformers() else ("njt", "triton")):
        try:
            q.grad = k.grad = v.grad = None
            ob = cutlass_varlen_attn(q, k, v, cu, cu64, lens, plan, backend=bk)
            (ob * do).sum().backward()
            rec = {
                "backend": bk,
                "o_diff": round((ob - o_ref).abs().max().item(), 5),
                "dq_diff": round((q.grad - dq_ref).abs().max().item(), 5),
                "dk_diff": round((k.grad - dk_ref).abs().max().item(), 5),
                "dv_diff": round((v.grad - dv_ref).abs().max().item(), 5),
            }
            for _ in range(3):
                q.grad = k.grad = v.grad = None
                cutlass_varlen_attn(q, k, v, cu, cu64, lens, plan, backend=bk).backward(do)
            _sync()
            t0 = time.perf_counter()
            for _ in range(28):
                q.grad = k.grad = v.grad = None
                cutlass_varlen_attn(q, k, v, cu, cu64, lens, plan, backend=bk).backward(do)
            _sync()
            ms = (time.perf_counter() - t0) * 1000
            rec["ms_28l"] = round(ms, 2)
            rec["speedup_vs_padded"] = round(res["padded_28l_ms"] / max(ms, 1e-6), 3)
        except Exception:
            rec = {"backend": bk, "error": traceback.format_exc()[-1000:]}
        print("v18_varlen_attn", rec, flush=True)
        backends.append(rec)
    res["backends"] = backends

    # End-to-end Engine hetero_n4 comparison across padded vs fastest varlen backend
    e2e = []
    for vb in ("off", "njt") + (("xformers",) if has_xformers() else ()):
        prev = os.environ.get("SOUP_VARLEN_BACKEND")
        os.environ["SOUP_VARLEN_BACKEND"] = vb
        try:
            eng = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
            jobs = [
                synth_job("h0", 128, 4, 128, 1024, r=32, targets=list(TARGETS), seed=20),
                synth_job("h1", 128, 8, 64, 256, r=16, targets=["q_proj", "v_proj"], seed=21),
                synth_job("h2", 128, 4, 256, 512, r=64, targets=["q_proj", "k_proj", "v_proj", "o_proj"], seed=22),
                synth_job("h3", 128, 16, 64, 128, r=8, targets=list(TARGETS), seed=23),
            ]
            for _ in range(2):
                live = [j for j in jobs if j.done_steps < j.total_steps]
                eng.iterate(live)
            _sync()
            t0 = time.perf_counter()
            tok = 0
            for _ in range(4):
                live = [j for j in jobs if j.done_steps < j.total_steps]
                if not live:
                    break
                tok += sum(j.next_step_tokens() for j in live)
                eng.iterate(live)
            _sync()
            dt_s = time.perf_counter() - t0
            rec = {"backend": vb, "iter_ms": round(dt_s / 4 * 1000, 1), "tok_per_s": round(tok / dt_s)}
            del jobs, eng
            torch.cuda.empty_cache()
        except Exception:
            rec = {"backend": vb, "error": traceback.format_exc()[-800:]}
        finally:
            if prev is None:
                os.environ.pop("SOUP_VARLEN_BACKEND", None)
            else:
                os.environ["SOUP_VARLEN_BACKEND"] = prev
        print("v18_hetero_e2e", rec, flush=True)
        e2e.append(rec)
    res["hetero_e2e"] = e2e
    out["v18_varlen_attn"] = res


def _probe_v18_ce_adaptive(base: Base, out: dict):
    dev = base.device
    res = []
    for n_tok in (64, 128, 256, 512, 1024, 2048):
        h = torch.randn(n_tok, base.hidden, device=dev, dtype=base.dtype, requires_grad=True)
        tgt = torch.randint(0, base.lm_head.shape[0], (n_tok,), device=dev)
        h_ref = h.detach().clone().requires_grad_()
        l_ref = VocabChunkedCE.apply(h_ref, base.lm_head, tgt, 8192)
        l_ref.mean().backward()
        ref_l, ref_g = l_ref.detach(), h_ref.grad.detach()

        for label, fn, arg in (
            ("triton_full", TritonChunkedCE, n_tok),
            ("vocab_8192", VocabChunkedCE, 8192),
            ("vocab_16384", VocabChunkedCE, 16384),
        ):
            try:
                torch.cuda.reset_peak_memory_stats()
                ht = h.detach().clone().requires_grad_()
                lt = fn.apply(ht, base.lm_head, tgt, arg)
                lt.mean().backward()
                ldiff = round((lt.detach() - ref_l).abs().max().item(), 5)
                gdiff = round((ht.grad.detach() - ref_g).abs().max().item(), 5)
                for _ in range(2):
                    h.grad = None
                    fn.apply(h, base.lm_head, tgt, arg).mean().backward()
                _sync()
                t0 = time.perf_counter()
                for _ in range(8):
                    h.grad = None
                    fn.apply(h, base.lm_head, tgt, arg).mean().backward()
                _sync()
                rec = {
                    "n_tok": n_tok, "mode": label,
                    "ms": round((time.perf_counter() - t0) / 8 * 1000, 2),
                    "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    "loss_diff": ldiff, "grad_diff": gdiff,
                }
            except Exception:
                rec = {"n_tok": n_tok, "mode": label, "error": traceback.format_exc()[-600:]}
            print("v18_ce", rec, flush=True)
            res.append(rec)
    out["v18_ce_adaptive"] = res


def _probe_v18_kernels_e2e(base: Base, out: dict, synth_job):
    dev, dt = base.device, base.dtype
    # 1. FusedAddRMSNorm parity
    h0 = torch.randn(256, base.hidden, device=dev, dtype=dt, requires_grad=True)
    d0 = torch.randn(256, base.hidden, device=dev, dtype=dt, requires_grad=True)
    w0 = base.layers[0]["post_norm"]
    hr = h0.detach().clone().requires_grad_()
    dr = d0.detach().clone().requires_grad_()
    h_ref = hr + dr
    x_ref = w0 * (h_ref.float() * torch.rsqrt(h_ref.float().pow(2).mean(-1, keepdim=True) + base.eps)).to(dt)
    gx, gh = torch.randn_like(x_ref), torch.randn_like(h_ref)
    (x_ref * gx + h_ref * gh).sum().backward()

    x_tri, h_tri = fused_add_rms_norm(h0, d0, w0, base.eps)
    (x_tri * gx + h_tri * gh).sum().backward()
    rms_parity = {
        "x_diff": round((x_tri - x_ref).abs().max().item(), 5),
        "h_diff": round((h_tri - h_ref).abs().max().item(), 5),
        "dh_diff": round((h0.grad - hr.grad).abs().max().item(), 5),
        "dd_diff": round((d0.grad - dr.grad).abs().max().item(), 5),
    }
    print("v18_rms_parity", rms_parity, flush=True)

    # 2. Isolated step-by-step ablation across tiny_n8 and steady_n2
    res = {"rms_parity": rms_parity, "regimes": []}
    for label, make_jobs, iters in (
        ("tiny_n8", lambda: [synth_job(f"t{i}", 64, 1 if i % 2 == 0 else 2, 60, 256, r=8 if i % 2 else 16,
                                       targets=list(TARGETS), seed=i) for i in range(8)], 6),
        ("steady_n2", lambda: [synth_job(f"s{i}", 128, 8, 120, 500, r=16, targets=list(TARGETS), seed=i)
                               for i in range(2)], 4),
    ):
        for tag, env_set in (
            ("0_v12_like", {"SOUP_FUSED_RMS": "0", "SOUP_FUSED_ADAMW": "0", "SOUP_CE_MODE": "vocab", "SOUP_CE_FULL_MAX": "0", "SOUP_VARLEN_BACKEND": "off", "SOUP_N1_GRAPH": "0"}),
            ("1_plus_rms", {"SOUP_FUSED_RMS": "1", "SOUP_FUSED_ADAMW": "0", "SOUP_CE_MODE": "vocab", "SOUP_CE_FULL_MAX": "0", "SOUP_VARLEN_BACKEND": "off", "SOUP_N1_GRAPH": "0"}),
            ("2_plus_adamw", {"SOUP_FUSED_RMS": "1", "SOUP_FUSED_ADAMW": "1", "SOUP_CE_MODE": "vocab", "SOUP_CE_FULL_MAX": "0", "SOUP_VARLEN_BACKEND": "off", "SOUP_N1_GRAPH": "0"}),
            ("3_plus_adapce", {"SOUP_FUSED_RMS": "1", "SOUP_FUSED_ADAMW": "1", "SOUP_CE_MODE": "adaptive", "SOUP_CE_FULL_MAX": "512", "SOUP_V_CHUNK": "8192", "SOUP_VARLEN_BACKEND": "off", "SOUP_N1_GRAPH": "0"}),
            ("4_plus_njt", {"SOUP_FUSED_RMS": "1", "SOUP_FUSED_ADAMW": "1", "SOUP_CE_MODE": "adaptive", "SOUP_CE_FULL_MAX": "512", "SOUP_V_CHUNK": "8192", "SOUP_VARLEN_BACKEND": "njt", "SOUP_N1_GRAPH": "0"}),
            ("4_plus_xformers", {"SOUP_FUSED_RMS": "1", "SOUP_FUSED_ADAMW": "1", "SOUP_CE_MODE": "adaptive", "SOUP_CE_FULL_MAX": "512", "SOUP_V_CHUNK": "8192", "SOUP_VARLEN_BACKEND": "xformers", "SOUP_N1_GRAPH": "0"}),
        ):
            prev = {k: os.environ.get(k) for k in env_set}
            os.environ.update(env_set)
            try:
                eng = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
                jobs = make_jobs()
                for _ in range(2):
                    eng.iterate(jobs)
                _sync()
                t0 = time.perf_counter()
                tok = 0
                for _ in range(iters):
                    tok += sum(j.next_step_tokens() for j in jobs)
                    eng.iterate(jobs)
                _sync()
                dt_s = time.perf_counter() - t0
                rec = {
                    "regime": label, "tag": tag,
                    "iter_ms": round(dt_s / iters * 1000, 1),
                    "tok_per_s": round(tok / dt_s),
                    "loss_0": round(jobs[0].last_loss, 5),
                }
                del jobs, eng
                torch.cuda.empty_cache()
            except Exception:
                rec = {"regime": label, "tag": tag, "error": traceback.format_exc()[-800:]}
            finally:
                for k, v in prev.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            print("v18_e2e", rec, flush=True)
            res["regimes"].append(rec)
    out["v18_kernels_e2e"] = res


def _probe_v18_cudagraph(base: Base, out: dict, synth_job):
    res = []
    prev_ng = os.environ.get("SOUP_N1_GRAPH")
    prev_cgce = os.environ.get("SOUP_CG_CE")
    prev_ce = os.environ.get("SOUP_CE_MODE")
    prev_fa = os.environ.get("SOUP_FUSED_ADAMW")
    try:
        os.environ["SOUP_CE_MODE"] = "adaptive"
        os.environ["SOUP_CE_FULL_MAX"] = "512"
        os.environ["SOUP_CG_CE"] = "adaptive"
        os.environ["SOUP_FUSED_ADAMW"] = "1"
        cases = [
            (1, 64, 16, list(TARGETS), "adaptive", "1"),
            (1, 128, 16, list(TARGETS), "adaptive", "1"),
            (1, 128, 16, list(TARGETS), "vocab", "0"),
            (1, 128, 8, list(TARGETS), "adaptive", "1"),
            (1, 256, 16, list(TARGETS), "adaptive", "1"),
            (2, 128, 16, list(TARGETS), "adaptive", "1"),
            (2, 256, 16, list(TARGETS), "adaptive", "1"),
            (2, 256, 16, list(TARGETS), "vocab", "0"),
            (1, 128, 16, ["q_proj", "v_proj"], "adaptive", "1"),
        ]
        for bs, L, r, tgs, cg_ce_mode, fa_mode in cases:
            try:
                os.environ["SOUP_CG_CE"] = cg_ce_mode
                os.environ["SOUP_FUSED_ADAMW"] = fa_mode
                os.environ["SOUP_N1_GRAPH"] = "0"
                e_eager = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
                j_e = synth_job("eg", 64, bs, max(32, L // 2), int(L * 0.85), r=r, targets=tgs, seed=5)
                j_g = copy.deepcopy(j_e)
                for _ in range(2):
                    e_eager.iterate([j_e])
                _sync()
                t0 = time.perf_counter()
                for _ in range(8):
                    e_eager.iterate([j_e])
                _sync()
                eager_ms = (time.perf_counter() - t0) / 8 * 1000

                os.environ["SOUP_N1_GRAPH"] = "1"
                e_cg = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
                e_cg.graph_runner.warmup_common()
                torch.cuda.reset_peak_memory_stats()
                ovf_events = []
                def _run_cg_step(si):
                    prev_ovf = j_g.overflows
                    e_cg.iterate([j_g])
                    if j_g.overflows > prev_ovf:
                        bad = [i for i, p in enumerate(j_g.adapter.params)
                               if p.grad is not None and not torch.isfinite(p.grad).all()]
                        mx = float(max(float(e_cg.graph_runner.proxy.A_slabs[t].grad.abs().max())
                                       for t in TARGETS))
                        mxb = float(max(float(e_cg.graph_runner.proxy.B_slabs[t].grad.abs().max())
                                        for t in TARGETS))
                        ovf_events.append({"step": si, "bad_grads": bad, "px_maxA": mx, "px_maxB": mxb})
                for si in range(2):
                    _run_cg_step(si)
                _sync()
                t0 = time.perf_counter()
                for si in range(2, 10):
                    _run_cg_step(si)
                _sync()
                cg_ms = (time.perf_counter() - t0) / 8 * 1000

                p_e = torch.cat([p.detach().flatten() for p in j_e.adapter.params])
                p_g = torch.cat([p.detach().flatten() for p in j_g.adapter.params])
                rel_diff = round(float((p_e - p_g).norm() / (p_e.norm() + 1e-12)), 6)
                loss_diff = round(abs(j_e.last_loss - j_g.last_loss), 5) if (j_e.last_loss is not None and j_g.last_loss is not None) else 999.0
                rec = {
                    "bs": bs, "L": L, "r": r, "n_targets": len(tgs),
                    "cg_ce": cg_ce_mode, "fused_adamw": fa_mode,
                    "eager_ms": round(eager_ms, 1),
                    "cg_ms": round(cg_ms, 1),
                    "speedup": round(eager_ms / cg_ms, 2),
                    "done_e": j_e.done_steps, "done_g": j_g.done_steps, "ovf_g": j_g.overflows,
                    "ovf_events": ovf_events,
                    "failed_buckets": list(e_cg.graph_runner.failed_buckets),
                    "param_rel_diff": rel_diff, "loss_diff": loss_diff,
                    "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                }
                del e_eager, e_cg, j_e, j_g
                torch.cuda.empty_cache()
            except Exception:
                rec = {"bs": bs, "L": L, "r": r, "error": traceback.format_exc()[-1000:]}
            print("v18_cudagraph", rec, flush=True)
            res.append(rec)
    finally:
        for k, v in (("SOUP_N1_GRAPH", prev_ng), ("SOUP_CG_CE", prev_cgce), ("SOUP_CE_MODE", prev_ce), ("SOUP_FUSED_ADAMW", prev_fa)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    out["v18_cudagraph"] = res


def _shm_helper_proc(model_path: str, req_q, resp_q, shm_pool):
    torch.cuda.set_device(1)
    base1 = Base(model_path, torch.device("cuda:1"), torch.float16)
    e1 = Engine(base1, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
    resp_q.put("ready")
    while True:
        msg = req_q.get()
        if msg is None:
            break
        spec_mini, remote_rows, weights_half, weight, use_shm = msg
        res = e1.compute_split_grads(
            spec_mini, remote_rows, weights_half, weight,
            shm_pool=shm_pool if use_shm else None,
            reply_to=0 if use_shm else None,
        )
        resp_q.put(res)


def _probe_v18_shm_split(base: Base, out: dict, synth_job):
    if torch.cuda.device_count() < 2:
        out["v18_shm_split"] = {"skipped": "needs 2 GPUs"}
        return
    prev_shm = os.environ.get("SOUP_IPC_SHM")
    os.environ["SOUP_IPC_SHM"] = "1"
    res = []
    ctx = mp.get_context("spawn")
    req_q, resp_q = ctx.Queue(), ctx.Queue()
    shm_pool = SplitShmPool(2)
    proc = ctx.Process(target=_shm_helper_proc, args=(base.path, req_q, resp_q, shm_pool))
    proc.start()
    e0 = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
    try:
        assert resp_q.get(timeout=120) == "ready"
        for label, bs, lo, hi, r in (
            ("steady_bs8_small", 8, 80, 140, 16),
            ("steady_bs8", 8, 200, 500, 16),
            ("hetero_bs4", 4, 400, 1000, 32),
        ):
            j_single = synth_job("sp", 64, bs, lo, hi, r=r, targets=list(TARGETS), seed=17)
            j_split_q = copy.deepcopy(j_single)
            j_split_s = copy.deepcopy(j_single)
            for _ in range(2):
                e0.iterate([j_single])
            _sync()
            t0 = time.perf_counter()
            for _ in range(5):
                e0.iterate([j_single])
            _sync()
            single_ms = (time.perf_counter() - t0) / 5 * 1000

            for mode_name, pool_arg, jr_m in (("queue", None, j_split_q), ("shm", shm_pool, j_split_s)):
                def run_split_once(jr, _pool=pool_arg):
                    tok = jr.next_step_tokens()
                    lr, rr, ntok, wt, wh = e0.prepare_split_step(jr, shm_pool=_pool, owner_idx=0)
                    spec_mini = {"r": jr.spec["r"], "alpha": jr.spec["alpha"], "targets": jr.spec["targets"]}
                    req_q.put((spec_mini, rr, wh, wt, _pool is not None))
                    loc_l = e0.run_local_split_half(jr, lr, wt)
                    rem_res = resp_q.get(timeout=60)
                    e0.finish_split_step(jr, ntok, loc_l, rem_res, tok, shm_pool=_pool)

                for _ in range(2):
                    run_split_once(jr_m)
                _sync()
                t0 = time.perf_counter()
                for _ in range(5):
                    run_split_once(jr_m)
                _sync()
                split_ms = (time.perf_counter() - t0) / 5 * 1000

                p0 = torch.cat([p.detach().flatten() for p in j_single.adapter.params])
                p1 = torch.cat([p.detach().flatten() for p in jr_m.adapter.params])
                rec = {
                    "regime": label,
                    "ipc_mode": mode_name,
                    "shm_enabled": shm_pool.enabled,
                    "single_ms": round(single_ms, 1),
                    "split_ms": round(split_ms, 1),
                    "speedup": round(single_ms / split_ms, 2),
                    "param_rel_diff": round(float((p0 - p1).norm() / (p0.norm() + 1e-12)), 6),
                    "loss_diff": round(abs(j_single.last_loss - jr_m.last_loss), 5),
                }
                print("v18_shm_split", rec, flush=True)
                res.append(rec)
    except Exception:
        res.append({"error": traceback.format_exc()[-1200:]})
    finally:
        if prev_shm is None:
            os.environ.pop("SOUP_IPC_SHM", None)
        else:
            os.environ["SOUP_IPC_SHM"] = prev_shm
        try:
            req_q.put(None)
        except Exception:
            pass
        proc.join(timeout=10)
        if proc.is_alive():
            proc.kill()
        del e0
        torch.cuda.empty_cache()
    out["v18_shm_split"] = res


def _probe_v18_cg_diag(base: Base, out: dict, synth_job):
    """Isolate exact cause of StaticGraphRunner ovf_g=1 on (bs=1, L=128, r=16)."""
    res = []
    bs, L, r, tgs = 1, 128, 16, list(TARGETS)
    j_ref = synth_job("eg", 64, bs, max(32, L // 2), int(L * 0.85), r=r, targets=tgs, seed=5)
    prev = {k: os.environ.get(k) for k in ("SOUP_N1_GRAPH", "SOUP_CG_CE", "SOUP_CE_MODE", "SOUP_FUSED_ADAMW")}
    try:
        os.environ["SOUP_CE_MODE"] = "vocab"
        os.environ["SOUP_CG_CE"] = "vocab"
        os.environ["SOUP_FUSED_ADAMW"] = "0"
        os.environ["SOUP_N1_GRAPH"] = "0"
        e_e = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
        j_e = copy.deepcopy(j_ref)
        for _ in range(10):
            e_e.iterate([j_e])
        _sync()
        p_e = torch.cat([p.detach().flatten() for p in j_e.adapter.params])

        for mode_name, do_warmup, use_graph, own_pool, extra_sync in (
            ("proxy_no_graph", False, False, False, False),
            ("cg_math_sdpa", True, True, False, False),
            ("cg_chunked_ce", True, True, False, False),
            ("cg_math_chunked_ce", True, True, False, False),
            ("cg_xformers_attn", True, True, False, False),
        ):
            try:
                os.environ["SOUP_N1_GRAPH"] = "1"
                os.environ["SOUP_CG_CE"] = "pytorch" if "chunked_ce" in mode_name else "vocab"
                e_cg = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
                gr = e_cg.graph_runner
                if "math" in mode_name or "xformers" in mode_name:
                    orig_hidden = gr._static_hidden
                    if "math" in mode_name:
                        from torch.nn.attention import SDPBackend, sdpa_kernel
                        def _math_hidden(*args, _orig=orig_hidden):
                            with sdpa_kernel(SDPBackend.MATH):
                                return _orig(*args)
                        gr._static_hidden = _math_hidden
                    elif "xformers" in mode_name:
                        from service.triton_kernels import has_xformers
                        if has_xformers():
                            import xformers.ops as xops
                            orig_sdpa = torch.nn.functional.scaled_dot_product_attention
                            def _xf_hidden(ids_buf, cos_buf, sin_buf, B_arg, L_arg):
                                # Temporarily use xformers MEA during capture/trace
                                def _xf_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
                                    qb = q.transpose(1, 2).contiguous()
                                    kb = k.transpose(1, 2).contiguous()
                                    vb = v.transpose(1, 2).contiguous()
                                    return xops.memory_efficient_attention(
                                        qb, kb, vb, attn_bias=xops.LowerTriangularMask() if is_causal else None
                                    ).transpose(1, 2)
                                torch.nn.functional.scaled_dot_product_attention = _xf_sdpa
                                try:
                                    return orig_hidden(ids_buf, cos_buf, sin_buf, B_arg, L_arg)
                                finally:
                                    torch.nn.functional.scaled_dot_product_attention = orig_sdpa
                            gr._static_hidden = _xf_hidden
                if not use_graph:
                    # Monkeypatch run_step to execute static fwd_bwd eagerly without CUDA graph
                    def _eager_static(job, rows, weight):
                        key = gr.can_run(job, rows)
                        B, L_cap = key
                        dev = base.device
                        T, n_pred = B * L_cap, B * (L_cap - 1)
                        ids_b = torch.zeros(T, dtype=torch.long, device=dev)
                        pos = torch.arange(L_cap, dtype=torch.long, device=dev).repeat(B)
                        cos_b, sin_b = base.cos[pos][:, None, :].contiguous(), base.sin[pos][:, None, :].contiguous()
                        pred_b = torch.zeros(n_pred, dtype=torch.long, device=dev)
                        tgt_b = torch.zeros(n_pred, dtype=torch.long, device=dev)
                        wts_b = torch.zeros(n_pred, dtype=torch.float32, device=dev)
                        pl, tl_ = [], []
                        for b, row in enumerate(rows):
                            x = row[1]
                            ids_b[b * L_cap:b * L_cap + len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
                            for off, yt in zip(row[3], row[4]):
                                pl.append(b * L_cap + off)
                                tl_.append(yt)
                        k_n = len(pl)
                        pred_b[:k_n] = torch.tensor(pl, dtype=torch.long, device=dev)
                        tgt_b[:k_n] = torch.tensor(tl_, dtype=torch.long, device=dev)
                        wts_b[:k_n] = weight
                        gr.proxy.load_from(job.adapter)
                        gr.proxy.zero_grads()
                        h = gr._static_hidden(ids_b, cos_b, sin_b, B, L_cap).index_select(0, pred_b)
                        from service.triton_kernels import VocabChunkedCE
                        losses = VocabChunkedCE.apply(h, base.lm_head, tgt_b, 8192)
                        (losses * wts_b).sum().backward()
                        gr.proxy.copy_grads_to(job.adapter)
                        return float(losses[:k_n].sum().item())
                    gr.run_step = _eager_static
                elif own_pool:
                    gr.graph_pool = None
                if extra_sync:
                    orig_run = gr.run_step
                    def _sync_run(job, rows, weight, _orig=orig_run):
                        torch.cuda.synchronize()
                        return _orig(job, rows, weight)
                    gr.run_step = _sync_run
                if do_warmup:
                    gr.warmup_common()
                j_g = copy.deepcopy(j_ref)
                ovf_info = []
                # Hook copy_grads_to to inspect grads before _apply_step_updates zeroes them
                orig_cp = gr.proxy.copy_grads_to
                step_box = [0]
                def _spy_cp(adapter):
                    orig_cp(adapter)
                    nonf = []
                    for t in TARGETS:
                        ag, bg = gr.proxy.A_slabs[t].grad, gr.proxy.B_slabs[t].grad
                        if not torch.isfinite(ag).all() or not torch.isfinite(bg).all():
                            nonf.append(t)
                    if nonf:
                        # Also find bad layers
                        bad_A = [li for li in range(base.n_layers) if not torch.isfinite(gr.proxy.A_slabs[nonf[0]].grad[li]).all()]
                        bad_B = [li for li in range(base.n_layers) if not torch.isfinite(gr.proxy.B_slabs[nonf[0]].grad[li]).all()]
                        ovf_info.append({"step": step_box[0], "nonf_targets": nonf, "bad_layers_A": bad_A[:6], "bad_layers_B": bad_B[:6]})
                gr.proxy.copy_grads_to = _spy_cp
                for si in range(10):
                    step_box[0] = si
                    e_cg.iterate([j_g])
                _sync()
                p_g = torch.cat([p.detach().flatten() for p in j_g.adapter.params])
                rec = {
                    "mode": mode_name,
                    "done_g": j_g.done_steps, "ovf_g": j_g.overflows,
                    "ovf_info": ovf_info,
                    "param_rel_diff": round(float((p_e - p_g).norm() / (p_e.norm() + 1e-12)), 6),
                    "loss_diff": round(abs(j_e.last_loss - j_g.last_loss), 5),
                }
                del e_cg, j_g
                torch.cuda.empty_cache()
            except Exception:
                rec = {"mode": mode_name, "error": traceback.format_exc()[-1000:]}
            print("v18_cg_diag", rec, flush=True)
            res.append(rec)
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    out["v18_cg_diag"] = res


def sec_v18_probes(base: Base, out: dict, synth_job, kit: str | None = None):
    _probe_v18_varlen(base, out, synth_job)
    _probe_v18_ce_adaptive(base, out)
    _probe_v18_kernels_e2e(base, out, synth_job)
    _probe_v18_cudagraph(base, out, synth_job)
    _probe_v18_shm_split(base, out, synth_job)


def sec_v18_cg_shm(base: Base, out: dict, synth_job):
    _probe_v18_cg_diag(base, out, synth_job)
    _probe_v18_shm_split(base, out, synth_job)


def sec_v18_cg_diag(base: Base, out: dict, synth_job):
    _probe_v18_cg_diag(base, out, synth_job)

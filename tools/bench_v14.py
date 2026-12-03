"""dev-v14 T4 probes: VarlenFlashAttention, VocabChunkedCE, TritonSGMV, StaticCUDAGraph, 2-GPU Split-Step, and Quality RNG."""
from __future__ import annotations

import copy
import json
import os
import random
import sys
import time
import traceback

import torch
import torch.nn.functional as F

from service.engine import Engine, JobRun
from service.model import TARGETS, Base, TritonChunkedCE


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _probe_varlen_attn(base: Base, out: dict, synth_job):
    from service.triton_kernels import VarlenFlashAttention, make_varlen_tile_plan, varlen_attn_reference

    dev, dt = base.device, base.dtype
    rng = random.Random(42)
    lens = [rng.choice([96, 128, 192, 256, 480, 960]) for _ in range(8)]
    T = sum(lens)
    B, L = len(lens), max(lens)
    H, Hkv, D = base.n_heads, base.n_kv, base.head_dim
    res = {"lens": lens, "T": T, "BL": B * L, "pad_ratio": round(B * L / T, 2)}

    try:
        q = torch.randn(T, H, D, device=dev, dtype=dt, requires_grad=True)
        k = torch.randn(T, Hkv, D, device=dev, dtype=dt, requires_grad=True)
        v = torch.randn(T, Hkv, D, device=dev, dtype=dt, requires_grad=True)
        do = torch.randn(T, H, D, device=dev, dtype=dt)
        cu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(len(lens))], dtype=torch.int32, device=dev)
        plan = make_varlen_tile_plan(cu, 32, 32)

        o_ref = varlen_attn_reference(q, k, v, cu)
        (o_ref * do).sum().backward()
        dq_ref, dk_ref, dv_ref = q.grad.clone(), k.grad.clone(), v.grad.clone()
        q.grad = k.grad = v.grad = None

        o_tri = VarlenFlashAttention.apply(q, k, v, *plan)
        (o_tri * do).sum().backward()
        res["o_max_diff"] = round((o_tri - o_ref).abs().max().item(), 5)
        res["dq_max_diff"] = round((q.grad - dq_ref).abs().max().item(), 5)
        res["dk_max_diff"] = round((k.grad - dk_ref).abs().max().item(), 5)
        res["dv_max_diff"] = round((v.grad - dv_ref).abs().max().item(), 5)

        # 28-layer benchmark: padded SDPA vs VarlenFlashAttention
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

        for _ in range(3):
            q.grad = k.grad = v.grad = None
            VarlenFlashAttention.apply(q, k, v, *plan).backward(do)
        _sync()
        t0 = time.perf_counter()
        for _ in range(28):
            q.grad = k.grad = v.grad = None
            VarlenFlashAttention.apply(q, k, v, *plan).backward(do)
        _sync()
        res["varlen_28l_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        res["attn_speedup"] = round(res["padded_28l_ms"] / max(res["varlen_28l_ms"], 1e-6), 3)

        # End-to-end Engine hetero_n4 comparison
        e2e = []
        for flag in ("0", "1"):
            prev = os.environ.get("SOUP_VARLEN_ATTN")
            os.environ["SOUP_VARLEN_ATTN"] = flag
            try:
                eng = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
                jobs = [
                    synth_job("h0", 128, 4, 128, 1024, r=32, targets=list(TARGETS), seed=20),
                    synth_job("h1", 128, 8, 64, 256, r=16, targets=["q_proj", "v_proj"], seed=21),
                    synth_job("h2", 128, 4, 256, 512, r=64, targets=["q_proj", "k_proj", "v_proj", "o_proj"], seed=22),
                    synth_job("h3", 128, 16, 64, 128, r=8, targets=list(TARGETS), seed=23),
                ]
                for _ in range(2):
                    eng.iterate(jobs)
                _sync()
                t0 = time.perf_counter()
                tok = 0
                for _ in range(4):
                    tok += sum(j.next_step_tokens() for j in jobs)
                    eng.iterate(jobs)
                _sync()
                dt_s = time.perf_counter() - t0
                e2e.append({"varlen": int(flag), "iter_ms": round(dt_s / 4 * 1000, 1), "tok_per_s": round(tok / dt_s)})
                del jobs, eng
                torch.cuda.empty_cache()
            finally:
                if prev is None:
                    os.environ.pop("SOUP_VARLEN_ATTN", None)
                else:
                    os.environ["SOUP_VARLEN_ATTN"] = prev
        res["hetero_n4_e2e"] = e2e
    except Exception:
        res["error"] = traceback.format_exc()[-1500:]
    print("v14_varlen_attn", res, flush=True)
    out["v14_varlen_attn"] = res


def _probe_ce_modes(base: Base, out: dict):
    from service.triton_kernels import VocabChunkedCE

    dev = base.device
    n_tok = 2048
    h = torch.randn(n_tok, base.hidden, device=dev, dtype=base.dtype, requires_grad=True)
    tgt = torch.randint(0, base.lm_head.shape[0], (n_tok,), device=dev)
    res = []
    try:
        h_ref = h.detach().clone().requires_grad_()
        l_ref = TritonChunkedCE.apply(h_ref, base.lm_head, tgt, 1024)
        l_ref.mean().backward()
        ref_l = l_ref.detach()
        ref_g = h_ref.grad.detach()

        for mode, arg in (("triton_1024", 1024), ("vocab_8192", 8192), ("vocab_16384", 16384)):
            torch.cuda.reset_peak_memory_stats()
            fn = TritonChunkedCE if mode.startswith("triton") else VocabChunkedCE
            h_t = h.detach().clone().requires_grad_()
            l_t = fn.apply(h_t, base.lm_head, tgt, arg)
            l_t.mean().backward()
            loss_diff = round((l_t.detach() - ref_l).abs().max().item(), 5)
            grad_diff = round((h_t.grad.detach() - ref_g).abs().max().item(), 5)

            for _ in range(2):
                h.grad = None
                fn.apply(h, base.lm_head, tgt, arg).mean().backward()
            _sync()
            t0 = time.perf_counter()
            for _ in range(10):
                h.grad = None
                fn.apply(h, base.lm_head, tgt, arg).mean().backward()
            _sync()
            rec = {
                "mode": mode,
                "ms": round((time.perf_counter() - t0) / 10 * 1000, 2),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "loss_diff": loss_diff,
                "grad_diff": grad_diff,
            }
            print("v14_ce", rec, flush=True)
            res.append(rec)
    except Exception:
        res.append({"error": traceback.format_exc()[-1000:]})
    out["v14_ce"] = res


def _probe_sgmv(base: Base, out: dict, synth_job):
    res = []
    for label, make_jobs in (
        ("tiny_n8", lambda: [synth_job(f"t{i}", 64, 1 if i % 2 == 0 else 2, 60, 256, r=8 if i % 2 else 16,
                                       targets=list(TARGETS), seed=i) for i in range(8)]),
        ("hetero_n4", lambda: [
            synth_job("h0", 64, 2, 64, 256, r=32, targets=list(TARGETS), seed=20),
            synth_job("h1", 64, 4, 64, 192, r=16, targets=["q_proj", "v_proj"], seed=21),
            synth_job("h2", 64, 2, 128, 320, r=64, targets=["q_proj", "k_proj", "v_proj", "o_proj"], seed=22),
            synth_job("h3", 64, 8, 64, 128, r=8, targets=list(TARGETS), seed=23),
        ]),
    ):
        for sgmv in ("0", "1"):
            prev = os.environ.get("SOUP_SGMV")
            os.environ["SOUP_SGMV"] = sgmv
            try:
                eng = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
                jobs = make_jobs()
                for _ in range(2):
                    eng.iterate(jobs)
                _sync()
                t0 = time.perf_counter()
                tok = 0
                for _ in range(6):
                    tok += sum(j.next_step_tokens() for j in jobs)
                    eng.iterate(jobs)
                _sync()
                dt = time.perf_counter() - t0
                rec = {"regime": label, "sgmv": int(sgmv), "iter_ms": round(dt / 6 * 1000, 1),
                       "tok_per_s": round(tok / dt), "loss_0": round(jobs[0].last_loss, 5)}
                print("v14_sgmv", rec, flush=True)
                res.append(rec)
                del jobs, eng
                torch.cuda.empty_cache()
            except Exception:
                res.append({"regime": label, "sgmv": int(sgmv), "error": traceback.format_exc()[-1000:]})
            finally:
                if prev is None:
                    os.environ.pop("SOUP_SGMV", None)
                else:
                    os.environ["SOUP_SGMV"] = prev
    out["v14_sgmv"] = res


def _probe_static_cudagraph(base: Base, out: dict, synth_job):
    res = []
    prev_ng = os.environ.get("SOUP_N1_GRAPH")
    prev_cgce = os.environ.get("SOUP_CG_CE")
    prev_ce = os.environ.get("SOUP_CE_MODE")
    try:
        os.environ["SOUP_CE_MODE"] = "vocab"
        for cg_ce in ("vocab",):
            os.environ["SOUP_CG_CE"] = cg_ce
            for bs, L, r in ((1, 128, 16), (1, 128, 8), (1, 256, 16), (2, 128, 16), (2, 256, 16)):
                try:
                    os.environ["SOUP_N1_GRAPH"] = "0"
                    e_eager = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
                    j_e = synth_job("eg", 64, bs, max(48, L // 2), int(L * 0.85), r=r, targets=list(TARGETS), seed=5)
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
                    for _ in range(2):
                        e_cg.iterate([j_g])
                    _sync()
                    t0 = time.perf_counter()
                    for _ in range(8):
                        e_cg.iterate([j_g])
                    _sync()
                    cg_ms = (time.perf_counter() - t0) / 8 * 1000

                    p_e = torch.cat([p.detach().flatten() for p in j_e.adapter.params])
                    p_g = torch.cat([p.detach().flatten() for p in j_g.adapter.params])
                    rel_diff = round(float((p_e - p_g).norm() / (p_e.norm() + 1e-12)), 6)
                    loss_diff = round(abs(j_e.last_loss - j_g.last_loss), 5) if (j_e.last_loss is not None and j_g.last_loss is not None) else 999.0
                    rec = {
                        "cg_ce": cg_ce,
                        "bs": bs,
                        "L": L,
                        "r": r,
                        "eager_ms": round(eager_ms, 1),
                        "cg_ms": round(cg_ms, 1),
                        "speedup": round(eager_ms / cg_ms, 2),
                        "done_e": j_e.done_steps,
                        "done_g": j_g.done_steps,
                        "ovf_g": j_g.overflows,
                        "param_rel_diff": rel_diff,
                        "loss_diff": loss_diff,
                        "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    }
                    del e_eager, e_cg, j_e, j_g
                    torch.cuda.empty_cache()
                except Exception:
                    rec = {"cg_ce": cg_ce, "bs": bs, "L": L, "r": r, "error": traceback.format_exc()[-1000:]}
                print("v14_static_cg", rec, flush=True)
                res.append(rec)
    finally:
        for k, v in (("SOUP_N1_GRAPH", prev_ng), ("SOUP_CG_CE", prev_cgce), ("SOUP_CE_MODE", prev_ce)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    out["v14_static_cudagraph"] = res


def _split_helper_proc(model_path: str, req_q, resp_q):
    torch.cuda.set_device(1)
    base1 = Base(model_path, torch.device("cuda:1"), torch.float16)
    e1 = Engine(base1, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
    resp_q.put("ready")
    while True:
        msg = req_q.get()
        if msg is None:
            break
        spec_mini, remote_rows, weights_half, weight = msg
        res = e1.compute_split_grads(spec_mini, remote_rows, weights_half, weight)
        resp_q.put(res)


def _probe_split_step(base: Base, out: dict, synth_job):
    import multiprocessing as mp
    if torch.cuda.device_count() < 2:
        out["v14_split_step"] = {"skipped": "needs 2 GPUs"}
        return
    res = []
    ctx = mp.get_context("spawn")
    req_q, resp_q = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=_split_helper_proc, args=(base.path, req_q, resp_q))
    proc.start()
    e0 = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
    try:
        assert resp_q.get(timeout=120) == "ready"
        for label, bs, lo, hi, r in (("steady_bs8", 8, 200, 500, 16), ("hetero_bs4", 4, 400, 1000, 32)):
            j_single = synth_job("sp", 64, bs, lo, hi, r=r, targets=list(TARGETS), seed=17)
            j_split = copy.deepcopy(j_single)
            for _ in range(2):
                e0.iterate([j_single])
            _sync()
            t0 = time.perf_counter()
            for _ in range(5):
                e0.iterate([j_single])
            _sync()
            single_ms = (time.perf_counter() - t0) / 5 * 1000

            def run_split_once(jr):
                tok = jr.next_step_tokens()
                lr, rr, ntok, wt, wh = e0.prepare_split_step(jr)
                spec_mini = {"r": jr.spec["r"], "alpha": jr.spec["alpha"], "targets": jr.spec["targets"]}
                req_q.put((spec_mini, rr, wh, wt))
                loc_l = e0.run_local_split_half(jr, lr, wt)
                rem_res = resp_q.get(timeout=60)
                e0.finish_split_step(jr, ntok, loc_l, rem_res, tok)

            for _ in range(2):
                run_split_once(j_split)
            _sync()
            t0 = time.perf_counter()
            for _ in range(5):
                run_split_once(j_split)
            _sync()
            split_ms = (time.perf_counter() - t0) / 5 * 1000

            p0 = torch.cat([p.detach().flatten() for p in j_single.adapter.params])
            p1 = torch.cat([p.detach().flatten() for p in j_split.adapter.params])
            rec = {
                "regime": label,
                "single_ms": round(single_ms, 1),
                "split_ms": round(split_ms, 1),
                "speedup": round(single_ms / split_ms, 2),
                "param_rel_diff": round(float((p0 - p1).norm() / (p0.norm() + 1e-12)), 6),
                "loss_diff": round(abs(j_single.last_loss - j_split.last_loss), 5),
            }
            print("v14_split_step", rec, flush=True)
            res.append(rec)
    except Exception:
        res.append({"error": traceback.format_exc()[-1200:]})
    finally:
        try:
            req_q.put(None)
        except Exception:
            pass
        proc.join(timeout=10)
        if proc.is_alive():
            proc.kill()
        del e0
        torch.cuda.empty_cache()
    out["v14_split_step"] = res


def _probe_quality_rng(base: Base, out: dict, kit: str | None):
    if not kit or not os.path.exists(os.path.join(kit, "reference.json")):
        out["v14_quality_rng"] = {"skipped": "kit/reference.json missing"}
        return
    sys.path.insert(0, kit)
    import io
    import multiprocessing
    import tarfile
    import soup_ref as S
    from transformers import AutoTokenizer
    from service.export import build_tar
    from service.formatting import Formatter

    ref = json.load(open(os.path.join(kit, "reference.json")))
    fit = S.Fitter(base.path)
    sc = S.build_scenarios(S.load_dolly(), fit, False, seed=ref["seed"])
    fmt = Formatter(AutoTokenizer.from_pretrained(base.path))
    by_id = {j["job_id"]: j for js in sc.values() for j in js}
    pick = [by_id[k] for k in ("ti-59", "ti-04", "he-13", "st-21") if k in by_id]
    eval_dev = 1 if torch.cuda.device_count() > 1 else 0
    mp_ctx = multiprocessing.get_context("spawn")
    res = []
    prev = os.environ.get("SOUP_SHUFFLE_MODE")
    try:
        for mode in ("python", "torch"):
            os.environ["SOUP_SHUFFLE_MODE"] = mode
            eng = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=1024)
            runs = []
            for j in pick:
                tr = j["train"]
                jr = JobRun({
                    "id": j["job_id"], "tier": j["tier"], "deadline": 0, "arrival": 0,
                    "r": j["lora"]["r"], "alpha": j["lora"]["alpha"], "targets": j["lora"]["targets"],
                    "lr": tr["lr"], "epochs": tr["epochs"], "batch_size": tr["batch_size"],
                    "seed": tr["seed"], "rows": fmt.encode_many(j["examples"], tr["max_len"]),
                })
                while jr.done_steps < jr.total_steps:
                    eng.iterate([jr])
                d = f"/kaggle/working/q_rng/{mode}/{jr.id}"
                os.makedirs(d, exist_ok=True)
                s = jr.spec
                with tarfile.open(fileobj=io.BytesIO(build_tar(jr.adapter.state_for_export(), s["r"], s["alpha"], s["targets"]))) as tf:
                    tf.extractall(d)
                jr.adapter = None
                runs.append(j)
            del eng
            torch.cuda.empty_cache()

            items = [{"key": j["job_id"], "dir": f"/kaggle/working/q_rng/{mode}/{j['job_id']}",
                      "val": j["val"], "max_len": j["train"]["max_len"]} for j in runs]
            ev_path = f"/kaggle/working/q_rng/{mode}_eval.json"
            p = mp_ctx.Process(target=S.eval_worker, args=(eval_dev, items, base.path, ev_path))
            p.start()
            p.join()
            ev = json.load(open(ev_path))
            for j in runs:
                k = j["job_id"]
                rj = ref["jobs"][k]
                rm = sum(rj["loss_seeds"]) / len(rj["loss_seeds"])
                rec = {"mode": mode, "job": k, "loss": round(ev[k]["loss"], 5),
                       "ref": round(rm, 5), "delta": round(ev[k]["loss"] - rm, 5)}
                print("v14_quality_rng", rec, flush=True)
                res.append(rec)
    finally:
        if prev is None:
            os.environ.pop("SOUP_SHUFFLE_MODE", None)
        else:
            os.environ["SOUP_SHUFFLE_MODE"] = prev
    out["v14_quality_rng"] = res


def sec_v14_probes(base: Base, out: dict, synth_job, kit: str | None = None):
    _probe_varlen_attn(base, out, synth_job)
    _probe_ce_modes(base, out)
    _probe_sgmv(base, out, synth_job)
    _probe_static_cudagraph(base, out, synth_job)
    _probe_split_step(base, out, synth_job)
    _probe_quality_rng(base, out, kit)


def sec_v15_probes(base: Base, out: dict, synth_job):
    _probe_static_cudagraph(base, out, synth_job)
    _probe_split_step(base, out, synth_job)

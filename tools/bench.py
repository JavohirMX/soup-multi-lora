#!/usr/bin/env python3
"""Engine benchmarks on one GPU (no HTTP): shared-step throughput vs number of adapters, single-job step latency,
micro-batch / checkpointing variants, and a quality probe that trains open-seed jobs and scores them like the stand.

  python tools/bench.py [--sections shared,latency,mb,quality,compile] [--quality-jobs 12]
"""
import argparse
import json
import os
import random
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "solution"))

import torch  # noqa: E402

from service.engine import Engine, JobRun  # noqa: E402
from service.model import TARGETS, Base  # noqa: E402

ALL = list(TARGETS)


def synth_job(jid, n, bs, lo, hi, r=16, targets=ALL, epochs=1, seed=0, tier="batch"):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        L = rng.randint(lo, hi)
        ids = [rng.randrange(1000, 100000) for _ in range(L)]
        p = rng.randint(L // 4, 3 * L // 4)
        rows.append((ids, [-100] * p + ids[p:]))
    return JobRun({"id": jid, "tier": tier, "deadline": 0, "arrival": 0, "r": r, "alpha": 2 * r, "targets": targets,
                   "lr": 1e-4, "epochs": epochs, "batch_size": bs, "seed": seed, "rows": rows})


def timed(engine, jobs, iters):
    torch.cuda.synchronize()
    t0 = time.time()
    tok = 0
    for _ in range(iters):
        live = [j for j in jobs if j.done_steps < j.total_steps]
        if not live:
            break
        tok += sum(j.next_step_tokens() for j in live)
        engine.iterate(live)
    torch.cuda.synchronize()
    return time.time() - t0, tok


def sec_shared(base, out):
    res = []
    for n in (1, 2, 4, 8, 16, 24):
        eng = Engine(base)
        jobs = [synth_job(f"j{i}", 400, 8, 120, 500, seed=i) for i in range(n)]
        timed(eng, jobs, 1)
        torch.cuda.reset_peak_memory_stats()
        dt, tok = timed(eng, jobs, 4)
        res.append({"adapters": n, "iter_s": round(dt / 4, 3), "tok_per_s": round(tok / dt),
                    "steps_per_s": round(4 * n / dt, 2), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        print("shared", res[-1], flush=True)
        del jobs, eng
        torch.cuda.empty_cache()
    out["shared"] = res


def sec_latency(base, out):
    res = []
    for bs, lo, hi, r, tg in ((1, 60, 256, 16, ALL), (2, 60, 256, 8, ALL), (8, 120, 500, 16, ALL),
                              (4, 300, 1024, 64, ALL), (16, 40, 128, 4, ["q_proj", "v_proj"])):
        eng = Engine(base)
        j = synth_job("lat", 200, bs, lo, hi, r=r, targets=tg)
        timed(eng, [j], 2)
        dt, tok = timed(eng, [j], 10)
        res.append({"bs": bs, "len": [lo, hi], "r": r, "targets": len(tg), "step_s": round(dt / 10, 4),
                    "tok_per_s": round(tok / dt)})
        print("latency", res[-1], flush=True)
    out["latency"] = res


def sec_mb(base, out):
    res = []
    for mb, pad, ck in ((3072, 8192, False), (4096, 8192, False), (5120, 10240, False),
                        (6144, 12288, False), (12288, 16384, True)):
        try:
            eng = Engine(base, mb_tokens=mb, mb_pad=pad, ce_chunk=512, grad_ckpt=ck)
            jobs = [synth_job(f"j{i}", 400, 8, 120, 500, seed=i) for i in range(12)]
            timed(eng, jobs, 1)
            torch.cuda.reset_peak_memory_stats()
            dt, tok = timed(eng, jobs, 3)
            res.append({"mb_tokens": mb, "ckpt": ck, "tok_per_s": round(tok / dt), "oom": eng.stats["oom"],
                        "final_mb": eng.mb_tokens, "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        except Exception as e:
            res.append({"mb_tokens": mb, "ckpt": ck, "error": repr(e)[:200]})
        print("mb", res[-1], flush=True)
        torch.cuda.empty_cache()
    out["mb"] = res


def sec_tiny_shared(base, out):
    """Packed Tiny-shaped jobs (bs=1..2, len 60..256) at N=1..24."""
    res = []
    for n in (1, 4, 8, 16, 24):
        eng = Engine(base, mb_tokens=4096, mb_pad=8192, ce_chunk=512)
        jobs = [synth_job(f"t{i}", 64, 1 if i % 2 == 0 else 2, 60, 256, r=8 if i % 2 else 16, seed=i)
                for i in range(n)]
        timed(eng, jobs, 1)
        torch.cuda.reset_peak_memory_stats()
        dt, tok = timed(eng, jobs, 6)
        res.append({"adapters": n, "iter_s": round(dt / 6, 4), "tok_per_s": round(tok / dt),
                    "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        print("tiny_shared", res[-1], flush=True)
        del jobs, eng
        torch.cuda.empty_cache()
    out["tiny_shared"] = res


def _shared_points(base, hook=None):
    """Same packed shapes as sec_shared. hook(engine) may replace the forward before the timed steps."""
    res = []
    for n in (1, 2, 4, 8, 16, 24):
        eng = Engine(base)
        if hook is not None:
            hook(eng)
        jobs = [synth_job(f"j{i}", 400, 8, 120, 500, seed=i) for i in range(n)]
        torch.cuda.synchronize()
        tw = time.time()
        timed(eng, jobs, 1)
        torch.cuda.synchronize()
        warmup_s = time.time() - tw
        torch.cuda.reset_peak_memory_stats()
        dt, tok = timed(eng, jobs, 4)
        res.append({"adapters": n, "iter_s": round(dt / 4, 3), "tok_per_s": round(tok / dt),
                    "warmup_s": round(warmup_s, 2),
                    "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        print("compile-point", res[-1], flush=True)
        del jobs, eng
        torch.cuda.empty_cache()
    return res


def sec_compile(base, out):
    """Compare eager base ops (SOUP_COMPILE=0) vs compiled pure-tensor ops (SOUP_COMPILE=1)."""
    prev = os.environ.get("SOUP_COMPILE")
    try:
        os.environ["SOUP_COMPILE"] = "0"
        eager = _shared_points(base)
        os.environ["SOUP_COMPILE"] = "1"
        compiled = _shared_points(base)
    except Exception:
        compiled = {"error": traceback.format_exc()[-3000:]}
        print("compile failed:", compiled["error"], flush=True)
    finally:
        if prev is None:
            os.environ.pop("SOUP_COMPILE", None)
        else:
            os.environ["SOUP_COMPILE"] = prev
    out["compile"] = {"eager": eager, "compiled": compiled}
    if isinstance(compiled, list):
        by_n = {r["adapters"]: r["tok_per_s"] for r in compiled}
        for r in eager:
            other = by_n.get(r["adapters"])
            if other:
                print(f"compile speedup n={r['adapters']}: {other / r['tok_per_s']:.3f}x", flush=True)


def sec_quality(base, out, n_jobs, kit):
    """Train open-seed jobs in one shared run and score them with the stand's own evaluation."""
    sys.path.insert(0, kit)
    import soup_ref as S
    from transformers import AutoTokenizer
    from service.formatting import Formatter
    ref = json.load(open(os.path.join(kit, "reference.json")))
    path = base.path
    fit = S.Fitter(path)
    sc = S.build_scenarios(S.load_dolly(), fit, False, seed=ref["seed"])
    fmt = Formatter(AutoTokenizer.from_pretrained(path))
    pick = []
    for name in ("steady", "tiny", "hetero", "burst"):
        pick += sc[name][: max(1, n_jobs // 4)]
    runs = []
    for j in pick:
        tr = j["train"]
        runs.append(JobRun({"id": j["job_id"], "tier": j["tier"], "deadline": 0, "arrival": 0, "r": j["lora"]["r"],
                            "alpha": j["lora"]["alpha"], "targets": j["lora"]["targets"], "lr": tr["lr"],
                            "epochs": tr["epochs"], "batch_size": tr["batch_size"], "seed": tr["seed"],
                            "rows": fmt.encode_many(j["examples"], tr["max_len"])}))
    eng = Engine(base)
    t0 = time.time()
    while any(r.done_steps < r.total_steps for r in runs):
        live = [r for r in runs if r.done_steps < r.total_steps]
        live.sort(key=lambda r: r.total_steps - r.done_steps)
        sel, tok = [], 0
        for r in live:
            st = r.next_step_tokens()
            if sel and tok + st > 16384:
                continue
            sel.append(r)
            tok += st
        eng.iterate(sel)
        for r in sel:
            if r.done_steps >= r.total_steps:
                from service.export import build_tar
                import io
                import tarfile
                d = f"/kaggle/working/qprobe/{r.id}"
                os.makedirs(d, exist_ok=True)
                s = r.spec
                with tarfile.open(fileobj=io.BytesIO(build_tar(r.adapter.state_for_export(), s["r"], s["alpha"],
                                                               s["targets"]))) as tf:
                    tf.extractall(d)
                r.adapter = None
    train_s = time.time() - t0
    print(f"quality probe: trained {len(runs)} jobs in {train_s:.1f}s, overflows {eng.stats['overflows']}", flush=True)
    del eng
    torch.cuda.empty_cache()
    items = [{"key": j["job_id"], "dir": f"/kaggle/working/qprobe/{j['job_id']}", "val": j["val"],
              "max_len": j["train"]["max_len"]} for j in pick]
    S.eval_worker(base.device.index or 0, items, path, "/kaggle/working/qprobe/eval.json")
    ev = json.load(open("/kaggle/working/qprobe/eval.json"))
    rows = []
    for j in pick:
        k = j["job_id"]
        rj = ref["jobs"][k]
        m = sum(rj["loss_seeds"]) / len(rj["loss_seeds"])
        rows.append({"job": k, "loss": ev[k].get("loss"), "ref": m, "delta": (ev[k].get("loss") or 99) - m})
        print("quality", rows[-1], flush=True)
    out["quality"] = {"train_s": train_s, "mean_delta": sum(r["delta"] for r in rows) / len(rows),
                      "max_delta": max(r["delta"] for r in rows), "rows": rows}
    print("quality summary", {k: v for k, v in out["quality"].items() if k != "rows"}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="latency,shared,mb,quality")
    ap.add_argument("--quality-jobs", type=int, default=12)
    ap.add_argument("--kit", default=None)
    ap.add_argument("--out", default="/kaggle/working/bench.json")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    path = snapshot_download("Qwen/Qwen3-0.6B")
    base = Base(path, torch.device("cuda:0"), torch.float16)
    base.path = path
    kit = a.kit
    if kit is None:
        import glob
        kit = os.path.dirname(sorted(glob.glob("/kaggle/input/**/run_stand.sh", recursive=True))[0])
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    for s in a.sections.split(","):
        try:
            {"shared": sec_shared, "latency": sec_latency, "mb": sec_mb,
             "compile": sec_compile, "tiny_shared": sec_tiny_shared}[s](base, out) \
                if s != "quality" else sec_quality(base, out, a.quality_jobs, kit)
        except Exception:
            out[s] = {"error": traceback.format_exc()[-3000:]}
            print(s, "failed:", out[s]["error"], flush=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

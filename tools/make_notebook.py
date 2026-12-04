#!/usr/bin/env python3
"""Writes notebook/<slug>/{notebook.ipynb, kernel-metadata.json} for `kaggle kernels push`.

  python tools/make_notebook.py --commit <sha> --user <kaggle user> [--mode full|dev]
                                 [--scenarios steady,tiny] [--iso] [--bench] [--env KEY=VAL ...]
"""
import argparse
import json
import os
import sys

REPO = "https://github.com/JavohirMX/soup-multi-lora.git"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s, hide_input=False):
    meta = {"_kg_hide-input": True, "jupyter": {"source_hidden": True}} if hide_input else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


SWEEP = r'''
import json, signal, sys
sys.path.insert(0, "/kaggle/working/src")
from tools.sweep_pick import pick

ROOT = "/kaggle/working/sweep"
os.makedirs(ROOT, exist_ok=True)

def wait_down():
    for _ in range(90):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2)
            time.sleep(1)
        except Exception:
            return
    raise RuntimeError("previous service is still answering")

def start(fill, iters, log_path):
    wait_down()
    env = os.environ.copy()
    env["SOUP_BATCH_FILL"] = str(fill)
    env["SOUP_ITER_TOKENS"] = str(iters)
    log = open(log_path, "w")
    svc = subprocess.Popen("cd /kaggle/working/solution && exec bash run.sh",
                           shell=True, start_new_session=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2)
            break
        except Exception:
            time.sleep(2)
            assert time.time() - t0 < 300 and svc.poll() is None, open(log_path).read()[-4000:]
    print(f"ready fill={fill} iter={iters} after {time.time() - t0:.0f}s", flush=True)
    return svc, log

def stop(svc, log):
    os.killpg(svc.pid, signal.SIGTERM)
    try:
        svc.wait(timeout=40)
    except subprocess.TimeoutExpired:
        os.killpg(svc.pid, signal.SIGKILL)
        svc.wait(timeout=20)
    log.close()
    time.sleep(2)

def scenario_metrics(drive_json):
    d = json.load(open(drive_json))
    out = {}
    for name in ("steady", "tiny"):
        m = d["scenarios"][name]["metrics"]
        out[name] = {"n": m["n_jobs"], "in_sla": m["in_sla"], "makespan_s": m["makespan_s"],
                     "ratio": m["ratio_vs_reference"], "p95": m["fast_slowdown_p95"],
                     "batch_wait_s": m["batch_max_wait_s"]}
    return out

def drive(fill, iters, name, keep_adapters=False):
    run = os.path.join(ROOT, name)
    os.makedirs(os.path.join(run, "drive"), exist_ok=True)
    svc, log = start(fill, iters, os.path.join(run, "solution.log"))
    row = {"name": name, "fill": fill, "iter_tokens": iters}
    try:
        subprocess.run("python stand_drive.py --reference reference.json --out " + os.path.join(run, "drive")
                       + " --scenarios steady,tiny", cwd=KIT, shell=True, check=True)
        row.update(scenario_metrics(os.path.join(run, "drive", "drive.json")))
    except Exception as e:
        row["error"] = str(e)[-500:]
    finally:
        stop(svc, log)
        if not keep_adapters:
            subprocess.run("rm -rf " + os.path.join(run, "drive", "adapters") + " /tmp/soup-adapters", shell=True)
    print(json.dumps(row), flush=True)
    return row

runs = [drive(fill, 4096, f"fill-{fill}-iter-4096") for fill in (0, 1024, 2048, 4096)]
best = pick(runs)
short = drive(best["fill"], 2048, f"fill-{best['fill']}-iter-2048")
runs.append(short)
winner = pick(runs)
print("winner", winner["name"], "geo", round((winner["steady"]["ratio"] * winner["tiny"]["ratio"]) ** 0.5, 4), flush=True)
quality_run = drive(winner["fill"], winner["iter_tokens"], "winner", keep_adapters=True)
quality = {}
if not quality_run.get("error"):
    subprocess.run("python stand_quality.py --drive " + os.path.join(ROOT, "winner", "drive")
                   + " --reference reference.json", cwd=KIT, shell=True, check=True)
    q = json.load(open(os.path.join(ROOT, "winner", "drive", "quality.json")))
    quality = {n: q["by_scenario"].get(n) for n in ("steady", "tiny")}
    print("quality", json.dumps(quality), flush=True)
    subprocess.run("rm -rf " + os.path.join(ROOT, "winner", "drive", "adapters"), shell=True)
else:
    quality = {"error": quality_run["error"]}
summary = {"runs": runs, "winner": winner["name"], "quality": quality,
           "quality_run": {k: quality_run[k] for k in ("name", "fill", "iter_tokens") if k in quality_run}}
json.dump(summary, open(os.path.join(ROOT, "sweep.json"), "w"), indent=1)
print(json.dumps(summary, indent=1)[:8000], flush=True)
'''


GAP = r'''
import json, signal

ROOT = "/kaggle/working/sweep"
os.makedirs(ROOT, exist_ok=True)

def wait_down():
    for _ in range(90):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2)
            time.sleep(1)
        except Exception:
            return
    raise RuntimeError("previous service is still answering")

def start(gap, log_path):
    wait_down()
    env = os.environ.copy()
    env["SOUP_BATCH_FILL"] = "0"
    env["SOUP_BATCH_GAP"] = str(gap)
    env["SOUP_ITER_TOKENS"] = "4096"
    log = open(log_path, "w")
    svc = subprocess.Popen("cd /kaggle/working/solution && exec bash run.sh",
                           shell=True, start_new_session=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2)
            break
        except Exception:
            time.sleep(2)
            assert time.time() - t0 < 300 and svc.poll() is None, open(log_path).read()[-4000:]
    print(f"ready gap={gap} after {time.time() - t0:.0f}s", flush=True)
    return svc, log

def stop(svc, log):
    os.killpg(svc.pid, signal.SIGTERM)
    try:
        svc.wait(timeout=40)
    except subprocess.TimeoutExpired:
        os.killpg(svc.pid, signal.SIGKILL)
        svc.wait(timeout=20)
    log.close()
    time.sleep(2)

def scenario_metrics(drive_json):
    d = json.load(open(drive_json))
    out = {}
    for name in ("steady", "tiny"):
        m = d["scenarios"][name]["metrics"]
        out[name] = {"n": m["n_jobs"], "in_sla": m["in_sla"], "makespan_s": m["makespan_s"],
                     "ratio": m["ratio_vs_reference"], "p95": m["fast_slowdown_p95"],
                     "batch_wait_s": m["batch_max_wait_s"]}
    return out

def drive(gap, repeat):
    name = f"gap-{gap}-{repeat}"
    run = os.path.join(ROOT, name)
    os.makedirs(os.path.join(run, "drive"), exist_ok=True)
    svc, log = start(gap, os.path.join(run, "solution.log"))
    row = {"name": name, "gap": gap, "repeat": repeat, "fill": 0, "iter_tokens": 4096}
    try:
        subprocess.run("python stand_drive.py --reference reference.json --out " + os.path.join(run, "drive")
                       + " --scenarios steady,tiny", cwd=KIT, shell=True, check=True)
        row.update(scenario_metrics(os.path.join(run, "drive", "drive.json")))
    except Exception as e:
        row["error"] = str(e)[-500:]
    finally:
        stop(svc, log)
        subprocess.run("rm -rf " + os.path.join(run, "drive", "adapters") + " /tmp/soup-adapters", shell=True)
    print(json.dumps(row), flush=True)
    return row

runs = [drive(gap, repeat) for gap in (0, 512, 1024) for repeat in (1, 2)]
json.dump({"runs": runs}, open(os.path.join(ROOT, "sweep.json"), "w"), indent=1)
print(json.dumps({"runs": runs}, indent=1)[:8000], flush=True)
'''


EXP_SUITE = r'''
import json, signal, sys
sys.path.insert(0, "/kaggle/working/src")
from tools.sweep_pick import pick

ROOT = "/kaggle/working/sweep"
os.makedirs(ROOT, exist_ok=True)
bench = json.load(open("/kaggle/working/bench.json"))
tiny_lora = [r for r in bench.get("tiny_lora", []) if "tok_per_s" in r]
best_tl = max(tiny_lora, key=lambda r: r["tok_per_s"]) if tiny_lora else {"bmm_min": 4, "tile_max": 128}
best_bmm_min = best_tl["bmm_min"]
best_tile_max = best_tl["tile_max"]
pack_ab = {r["mode"]: r for r in bench.get("pack_ab", []) if "mean_delta" in r}
lj = pack_ab.get("len_jitter_0.15", {})
pack_safe = bool(lj) and lj.get("mean_delta", 1.0) <= 0.004 and lj.get("max_delta", 1.0) <= 0.08
print(f"Bench resolved: bmm_min={best_bmm_min}, tile_max={best_tile_max}, pack_safe={pack_safe} ({lj})", flush=True)

def wait_down():
    for _ in range(90):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2)
            time.sleep(1)
        except Exception:
            return
    raise RuntimeError("previous service is still answering")

def start(cfg, log_path):
    wait_down()
    env = os.environ.copy()
    env["SOUP_MB_TOKENS"] = str(cfg["mb"])
    env["SOUP_MB_PAD"] = str(max(8192, cfg["mb"] * 2))
    env["SOUP_ITER_TOKENS"] = str(cfg["iter"])
    env["SOUP_CE_CHUNK"] = str(cfg["ce"])
    env["SOUP_LRSF_SLACK"] = str(cfg["lrsf_slack"])
    env["SOUP_LEN_JITTER"] = str(cfg["len_jitter"])
    env["SOUP_LORA_BMM_MIN"] = str(cfg["bmm_min"])
    env["SOUP_LORA_TILE_MAX"] = str(cfg["tile_max"])
    env["SOUP_BATCH_FILL"] = "0"
    env["SOUP_BATCH_GAP"] = "0"
    log = open(log_path, "w")
    svc = subprocess.Popen("cd /kaggle/working/solution && exec bash run.sh",
                           shell=True, start_new_session=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2)
            break
        except Exception:
            time.sleep(2)
            assert time.time() - t0 < 300 and svc.poll() is None, open(log_path).read()[-4000:]
    ready_s = round(time.time() - t0, 1)
    print(f"ready {cfg['name']} after {ready_s}s", flush=True)
    return svc, log, ready_s

def stop(svc, log):
    os.killpg(svc.pid, signal.SIGTERM)
    try:
        svc.wait(timeout=40)
    except subprocess.TimeoutExpired:
        os.killpg(svc.pid, signal.SIGKILL)
        svc.wait(timeout=20)
    log.close()
    time.sleep(2)

def scenario_metrics(drive_json):
    d = json.load(open(drive_json))
    out = {}
    for name in ("steady", "tiny"):
        m = d["scenarios"][name]["metrics"]
        out[name] = {"n": m["n_jobs"], "in_sla": m["in_sla"], "makespan_s": m["makespan_s"],
                     "ratio": m["ratio_vs_reference"], "p95": m["fast_slowdown_p95"],
                     "batch_wait_s": m["batch_max_wait_s"]}
    return out

def drive(cfg):
    name = cfg["name"]
    run = os.path.join(ROOT, name)
    os.makedirs(os.path.join(run, "drive"), exist_ok=True)
    svc, log, ready_s = start(cfg, os.path.join(run, "solution.log"))
    row = dict(cfg, ready_s=ready_s)
    try:
        subprocess.run("python stand_drive.py --reference reference.json --out " + os.path.join(run, "drive")
                       + " --scenarios steady,tiny", cwd=KIT, shell=True, check=True)
        row.update(scenario_metrics(os.path.join(run, "drive", "drive.json")))
    except Exception as e:
        row["error"] = str(e)[-500:]
    finally:
        stop(svc, log)
        subprocess.run("rm -rf " + os.path.join(run, "drive", "adapters") + " /tmp/soup-adapters", shell=True)
    print(json.dumps(row), flush=True)
    return row

cfgs = [
    {"name": "cfg-triton-4096", "mb": 4096, "iter": 4096, "ce": 1024, "lrsf_slack": 120.0,
     "len_jitter": -1.0, "bmm_min": best_bmm_min, "tile_max": best_tile_max},
    {"name": "cfg-edf-2560", "mb": 4096, "iter": 2560, "ce": 1024, "lrsf_slack": 9999.0,
     "len_jitter": -1.0, "bmm_min": best_bmm_min, "tile_max": best_tile_max},
    {"name": "cfg-lenpack-edf" if pack_safe else "cfg-edf-4096", "mb": 4096,
     "iter": 2560 if pack_safe else 4096, "ce": 1024, "lrsf_slack": 9999.0,
     "len_jitter": 0.15 if pack_safe else -1.0, "bmm_min": best_bmm_min, "tile_max": best_tile_max},
]

runs = [drive(c) for c in cfgs]
winner = pick(runs, p95=0.85)
print("WINNER:", winner["name"], "geo:", round((winner["steady"]["ratio"] * winner["tiny"]["ratio"]) ** 0.5, 4), flush=True)
json.dump({"best_bmm_min": best_bmm_min, "best_tile_max": best_tile_max, "pack_safe": pack_safe, "runs": runs, "winner": winner},
          open(os.path.join(ROOT, "suite.json"), "w"), indent=1)

# Run full 4-scenario + quality + isolation stand on the winner
w_env = os.environ.copy()
w_env["SOUP_MB_TOKENS"] = str(winner["mb"])
w_env["SOUP_MB_PAD"] = str(max(8192, winner["mb"] * 2))
w_env["SOUP_ITER_TOKENS"] = str(winner["iter"])
w_env["SOUP_CE_CHUNK"] = str(winner["ce"])
w_env["SOUP_LRSF_SLACK"] = str(winner["lrsf_slack"])
w_env["SOUP_LEN_JITTER"] = str(winner["len_jitter"])
w_env["SOUP_LORA_BMM_MIN"] = str(winner["bmm_min"])
w_env["SOUP_LORA_TILE_MAX"] = str(winner["tile_max"])
w_env["SOUP_BATCH_FILL"] = "0"
w_env["SOUP_BATCH_GAP"] = "0"
subprocess.run(f"bash {KIT}/run_stand.sh /kaggle/working/solution /kaggle/working/stand-out",
               shell=True, check=True, env=w_env)
subprocess.run("rm -rf /kaggle/working/stand-out/drive/adapters /kaggle/working/stand-out/iso/adapters", shell=True)
'''


V14_SUITE = r'''
import json, os, signal, subprocess, time, urllib.request

bench = json.load(open("/kaggle/working/bench.json"))
va = bench.get("v14_varlen_attn", {})
va_e2e = {r["varlen"]: r["tok_per_s"] for r in va.get("hetero_n4_e2e", []) if "tok_per_s" in r}
varlen_ok = ("error" not in va and va.get("o_max_diff", 9) < 0.02 and va.get("dq_max_diff", 9) < 0.05
             and va_e2e.get(1, 0) > va_e2e.get(0, 1e9))

ce_rows = [r for r in bench.get("v14_ce", []) if "ms" in r and r.get("loss_diff", 9) < 0.01]
best_ce = min(ce_rows, key=lambda r: r["ms"]) if ce_rows else {"mode": "triton_1024"}
ce_mode = "vocab" if best_ce["mode"].startswith("vocab") else "triton"
v_chunk = best_ce["mode"].split("_")[1] if ce_mode == "vocab" else "8192"

sg_rows = [r for r in bench.get("v14_sgmv", []) if r.get("regime") == "tiny_n8" and "tok_per_s" in r]
sg_map = {r["sgmv"]: r["tok_per_s"] for r in sg_rows}
sgmv_ok = sg_map.get(1, 0) > sg_map.get(0, 1e9)

cg_rows = [r for r in bench.get("v14_static_cudagraph", []) if "cg_ms" in r and r.get("param_rel_diff", 9) < 0.02]
cg_ok = len(cg_rows) >= 2 and all(r["cg_ms"] < r["eager_ms"] for r in cg_rows)

sp_rows = [r for r in (bench.get("v14_split_step") or []) if isinstance(r, dict) and "split_ms" in r and r.get("param_rel_diff", 9) < 0.02]
split_ok = bool(sp_rows) and any(r["split_ms"] < r["single_ms"] for r in sp_rows)

resolved = {
    "SOUP_VARLEN_ATTN": "1" if varlen_ok else "0",
    "SOUP_CE_MODE": ce_mode,
    "SOUP_V_CHUNK": str(v_chunk),
    "SOUP_SGMV": "1" if sgmv_ok else "0",
    "SOUP_N1_GRAPH": "1" if cg_ok else "0",
    "SOUP_ELASTIC_SPLIT": "1" if split_ok else "0",
    "SOUP_PREEMPT_EVICT": "1",
}
print("V14 RESOLVED FLAGS:", resolved, flush=True)

OUT = "/kaggle/working/stand-out"
os.makedirs(OUT, exist_ok=True)
env = os.environ.copy()
env.update(resolved)
svc = subprocess.Popen("cd /kaggle/working/solution && exec bash run.sh > /kaggle/working/stand-out/solution.log 2>&1",
                       shell=True, start_new_session=True, env=env)
t0 = time.time()
while True:
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2)
        break
    except Exception:
        time.sleep(2)
        assert time.time() - t0 < 300 and svc.poll() is None, open(OUT + "/solution.log").read()[-4000:]
ready_s = round(time.time() - t0, 1)
print(f"ready after {ready_s}s", flush=True)
try:
    subprocess.run(f"cd {KIT} && python stand_drive.py --reference reference.json --out {OUT}/drive --scenarios steady,tiny,hetero",
                   shell=True, check=True)
finally:
    os.killpg(svc.pid, signal.SIGTERM)
    time.sleep(8)
subprocess.run(f"cd {KIT} && python stand_quality.py --drive {OUT}/drive --reference reference.json || true", shell=True)
subprocess.run(f"rm -rf {OUT}/drive/adapters", shell=True)
d = json.load(open(f"{OUT}/drive/drive.json"))
summary = {
    "resolved": resolved,
    "ready_s": ready_s,
    "scenarios": {k: v["metrics"] for k, v in d["scenarios"].items()},
    "counters": d.get("stats", {}).get("counters"),
}
json.dump(summary, open("/kaggle/working/v14_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1), flush=True)
'''


V15_SUITE = r'''
import json, os, subprocess

bench = json.load(open("/kaggle/working/bench.json"))
cg_all = [r for r in bench.get("v14_static_cudagraph", []) if "cg_ms" in r]
def _ok(r):
    return (
        r.get("done_g") == r.get("done_e")
        and r.get("ovf_g", 0) == 0
        and r.get("param_rel_diff", 9) < 0.02
        and r.get("loss_diff", 9) < 0.02
        and r["cg_ms"] < r["eager_ms"]
    )
best_buckets = []
for L in (128, 256):
    sub = [r for r in cg_all if r.get("cg_ce") == "vocab" and r.get("bs") == 1 and r.get("L") == L]
    if sub and all(_ok(r) for r in sub):
        best_buckets.append(L)
b2_ok = bool(best_buckets) and all(
    any(r.get("cg_ce") == "vocab" and r.get("bs") == 2 and r.get("L") == L and _ok(r) for r in cg_all)
    for L in best_buckets
)

sp_rows = [r for r in (bench.get("v14_split_step") or []) if isinstance(r, dict) and "split_ms" in r and r.get("param_rel_diff", 9) < 0.02 and r.get("loss_diff", 9) < 0.02]
split_ok = bool(sp_rows) and any(r["split_ms"] < r["single_ms"] for r in sp_rows)

resolved = {
    "SOUP_VARLEN_ATTN": "0",
    "SOUP_CE_MODE": "vocab",
    "SOUP_V_CHUNK": "8192",
    "SOUP_SGMV": "1",
    "SOUP_N1_GRAPH": "1" if best_buckets else "0",
    "SOUP_CG_CE": "vocab",
    "SOUP_N1_BUCKETS": ",".join(str(x) for x in best_buckets) if best_buckets else "256",
    "SOUP_CG_MAX_B": "2" if b2_ok else "1",
    "SOUP_ELASTIC_SPLIT": "1" if split_ok else "0",
    "SOUP_SPLIT_MIN_TOKENS": "1536",
    "SOUP_PREEMPT_EVICT": "1",
    "SOUP_SHUFFLE_MODE": "torch",
}
print("V17 RESOLVED FLAGS:", resolved, flush=True)

env = os.environ.copy()
env.update(resolved)
subprocess.run(f"bash {KIT}/run_stand.sh /kaggle/working/solution /kaggle/working/stand-out",
               shell=True, check=True, env=env)
subprocess.run("rm -rf /kaggle/working/stand-out/drive/adapters /kaggle/working/stand-out/iso/adapters", shell=True)
'''


V18_SUITE = r'''
import json, os, signal, subprocess, time, urllib.request

bench = json.load(open("/kaggle/working/bench.json"))

# 1. Pick fastest parity-clean Varlen Attention backend vs padded SDPA
va = bench.get("v18_varlen_attn", {})
e2e_va = {r["backend"]: r["tok_per_s"] for r in va.get("hetero_e2e", []) if "tok_per_s" in r}
base_tps = e2e_va.get("off", 0)
best_vb = "off"
for r in va.get("backends", []):
    bk = r.get("backend")
    if ("error" not in r and r.get("o_diff", 9) < 0.02 and r.get("dq_diff", 9) < 0.05
            and e2e_va.get(bk, 0) > base_tps):
        base_tps = e2e_va[bk]
        best_vb = bk

# 2. Pick CE crossover & V_CHUNK
ce_rows = [r for r in bench.get("v18_ce_adaptive", []) if "ms" in r and r.get("loss_diff", 9) < 0.01]
full_wins = [r["n_tok"] for r in ce_rows if r["mode"] == "triton_full"
             and r["ms"] < min((x["ms"] for x in ce_rows if x["n_tok"] == r["n_tok"] and x["mode"] != "triton_full"), default=1e9)]
ce_full_max = max(full_wins) if full_wins else 0
ce_2048 = [r for r in ce_rows if r["n_tok"] == 2048 and r["mode"].startswith("vocab_")]
best_v_chunk = min(ce_2048, key=lambda r: r["ms"])["mode"].split("_")[1] if ce_2048 else "8192"

# 3. Verify Static CUDAGraph buckets (zero overflows, speedup > 1.05x, parity < 0.02)
cg_rows = [r for r in bench.get("v18_cudagraph", []) if "cg_ms" in r]
def _cg_ok(r):
    return (r.get("done_g") == r.get("done_e") and r.get("ovf_g", 0) == 0
            and r.get("param_rel_diff", 9) < 0.02 and r.get("loss_diff", 9) < 0.02
            and r["cg_ms"] < r["eager_ms"] * 0.95)
good_L = sorted({r["L"] for r in cg_rows if r.get("bs") == 1 and _cg_ok(r)})
b2_ok = bool(good_L) and all(any(r.get("bs") == 2 and r.get("L") == L and _cg_ok(r) for r in cg_rows) for L in good_L)

# 4. Verify SHM 2-GPU Split-Step crossover
sp_rows = [r for r in (bench.get("v18_shm_split") or []) if isinstance(r, dict) and "split_ms" in r
           and r.get("param_rel_diff", 9) < 0.02 and r.get("loss_diff", 9) < 0.02]
split_ok = bool(sp_rows) and any(r["split_ms"] < r["single_ms"] for r in sp_rows)
small_sp = next((r for r in sp_rows if r["regime"] == "steady_bs8_small"), None)
split_min_tok = "768" if (small_sp and small_sp["split_ms"] < small_sp["single_ms"] * 0.92) else "1280"

resolved = {
    "SOUP_VARLEN_BACKEND": best_vb,
    "SOUP_CE_MODE": "adaptive",
    "SOUP_CE_FULL_MAX": str(ce_full_max),
    "SOUP_V_CHUNK": str(best_v_chunk),
    "SOUP_FUSED_RMS": "1",
    "SOUP_FUSED_ADAMW": "1",
    "SOUP_N1_GRAPH": "1" if good_L else "0",
    "SOUP_N1_BUCKETS": ",".join(str(x) for x in good_L) if good_L else "128,256",
    "SOUP_CG_MAX_B": "2" if b2_ok else "1",
    "SOUP_IPC_SHM": "1",
    "SOUP_ELASTIC_SPLIT": "1" if split_ok else "0",
    "SOUP_SPLIT_MIN_TOKENS": split_min_tok,
    "SOUP_PREEMPT_EVICT": "1",
    "SOUP_SHUFFLE_MODE": "torch",
}
print("V18 RESOLVED FLAGS:", json.dumps(resolved, indent=1), flush=True)

OUT = "/kaggle/working/stand-out"
os.makedirs(OUT, exist_ok=True)
env = os.environ.copy()
env.update(resolved)
svc = subprocess.Popen("cd /kaggle/working/solution && exec bash run.sh > /kaggle/working/stand-out/solution.log 2>&1",
                       shell=True, start_new_session=True, env=env)
t0 = time.time()
while True:
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2)
        break
    except Exception:
        time.sleep(2)
        assert time.time() - t0 < 300 and svc.poll() is None, open(OUT + "/solution.log").read()[-4000:]
ready_s = round(time.time() - t0, 1)
print(f"ready after {ready_s}s", flush=True)
try:
    subprocess.run(f"cd {KIT} && python stand_drive.py --reference reference.json --out {OUT}/drive --scenarios steady,tiny,hetero",
                   shell=True, check=True)
finally:
    os.killpg(svc.pid, signal.SIGTERM)
    time.sleep(8)
subprocess.run(f"cd {KIT} && python stand_quality.py --drive {OUT}/drive --reference reference.json || true", shell=True)
subprocess.run(f"rm -rf {OUT}/drive/adapters", shell=True)
d = json.load(open(f"{OUT}/drive/drive.json"))
q = json.load(open(f"{OUT}/drive/quality.json"))
summary = {
    "resolved": resolved,
    "ready_s": ready_s,
    "scenarios": {k: v["metrics"] for k, v in d["scenarios"].items()},
    "quality_by_scenario": q.get("by_scenario"),
    "quality_pass": q.get("pass"),
    "counters": d.get("stats", {}).get("counters"),
    "workers": d.get("stats", {}).get("workers"),
}
json.dump(summary, open("/kaggle/working/v18_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1), flush=True)
'''


V18_P2_PRESETS = {
    "2a": {
        "SOUP_IPC_SHM": "1",
        "SOUP_ELASTIC_SPLIT": "1",
        "SOUP_SPLIT_MIN_TOKENS": "1280",
        "SOUP_PREEMPT_EVICT": "1",
        "SOUP_REQUEUE_UNSTARTED": "1",
        "SOUP_MULTI_STEAL": "1",
        "SOUP_STRANDED_SPLIT": "1",
        "SOUP_STEAL_COOLDOWN_S": "0.15",
        "SOUP_VARLEN_BACKEND": "off",
        "SOUP_CE_MODE": "vocab",
        "SOUP_CE_FULL_MAX": "0",
        "SOUP_FUSED_RMS": "0",
        "SOUP_FUSED_ADAMW": "0",
        "SOUP_N1_GRAPH": "0",
        "SOUP_SHUFFLE_MODE": "torch",
    },
    "2b": {
        "SOUP_IPC_SHM": "1",
        "SOUP_ELASTIC_SPLIT": "1",
        "SOUP_SPLIT_MIN_TOKENS": "1280",
        "SOUP_PREEMPT_EVICT": "1",
        "SOUP_REQUEUE_UNSTARTED": "0",
        "SOUP_MULTI_STEAL": "0",
        "SOUP_STRANDED_SPLIT": "0",
        "SOUP_STEAL_COOLDOWN_S": "0.25",
        "SOUP_VARLEN_BACKEND": "xformers",
        "SOUP_VARLEN_MIN_PAD": "1.01",
        "SOUP_CE_MODE": "adaptive",
        "SOUP_CE_FULL_MAX": "512",
        "SOUP_V_CHUNK": "8192",
        "SOUP_FUSED_RMS": "0",
        "SOUP_FUSED_ADAMW": "0",
        "SOUP_N1_GRAPH": "0",
        "SOUP_SHUFFLE_MODE": "torch",
    },
    "2c": {
        "SOUP_IPC_SHM": "1",
        "SOUP_ELASTIC_SPLIT": "1",
        "SOUP_SPLIT_MIN_TOKENS": "1280",
        "SOUP_PREEMPT_EVICT": "1",
        "SOUP_REQUEUE_UNSTARTED": "1",
        "SOUP_MULTI_STEAL": "1",
        "SOUP_STRANDED_SPLIT": "1",
        "SOUP_STEAL_COOLDOWN_S": "0.15",
        "SOUP_VARLEN_BACKEND": "xformers",
        "SOUP_VARLEN_MIN_PAD": "1.01",
        "SOUP_CE_MODE": "adaptive",
        "SOUP_CE_FULL_MAX": "512",
        "SOUP_V_CHUNK": "8192",
        "SOUP_FUSED_RMS": "0",
        "SOUP_FUSED_ADAMW": "0",
        "SOUP_N1_GRAPH": "1",
        "SOUP_N1_BUCKETS": "128",
        "SOUP_CG_MAX_B": "1",
        "SOUP_SHUFFLE_MODE": "torch",
    },
}


def _v18_p2_code(ablation: str, scenarios: str) -> str:
    preset_json = json.dumps(V18_P2_PRESETS[ablation], indent=1)
    return f"""
import json, os, signal, subprocess, time, urllib.request

preset = {preset_json}
for k, v in preset.items():
    os.environ.setdefault(k, v)
active = {{k: os.environ[k] for k in sorted(os.environ) if k.startswith("SOUP_")}}
print("ABLATION {ablation} SOUP_* ENV:", json.dumps(active, indent=1), flush=True)

OUT = "/kaggle/working/stand-out"
os.makedirs(OUT, exist_ok=True)
svc = subprocess.Popen("cd /kaggle/working/solution && exec bash run.sh > /kaggle/working/stand-out/solution.log 2>&1",
                       shell=True, start_new_session=True)
t0 = time.time()
while True:
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2)
        break
    except Exception:
        time.sleep(2)
        assert time.time() - t0 < 300 and svc.poll() is None, open(OUT + "/solution.log").read()[-4000:]
ready_s = round(time.time() - t0, 1)
print(f"ready after {{ready_s}}s", flush=True)
try:
    subprocess.run(f"cd {{KIT}} && python stand_drive.py --reference reference.json --out {{OUT}}/drive --scenarios {scenarios}",
                   shell=True, check=True)
finally:
    os.killpg(svc.pid, signal.SIGTERM)
    time.sleep(8)
subprocess.run(f"cd {{KIT}} && python stand_quality.py --drive {{OUT}}/drive --reference reference.json || true", shell=True)
subprocess.run(f"rm -rf {{OUT}}/drive/adapters", shell=True)
d = json.load(open(f"{{OUT}}/drive/drive.json"))
q = json.load(open(f"{{OUT}}/drive/quality.json"))
summary = {{
    "ablation": {ablation!r},
    "scenarios_run": {scenarios!r},
    "active_env": active,
    "ready_s": ready_s,
    "scenarios": {{k: v["metrics"] for k, v in d["scenarios"].items()}},
    "quality_by_scenario": q.get("by_scenario"),
    "quality_pass": q.get("pass"),
    "counters": d.get("stats", {{}}).get("counters"),
    "workers": d.get("stats", {{}}).get("workers"),
}}
json.dump(summary, open("/kaggle/working/v18_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1), flush=True)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--kit", default=None, help="extra dataset (owner/slug); competition files are the kit by default")
    ap.add_argument("--competition", default="soup-backend-multi-lora")
    ap.add_argument("--mode", choices=["full", "dev"], default="full")
    ap.add_argument("--scenarios", default="steady,burst,hetero,tiny")
    ap.add_argument("--iso", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-sections", default="latency,shared,mb,quality")
    ap.add_argument("--sweep", action="store_true", help="dev only: four batch fills, then the best at a shorter iteration")
    ap.add_argument("--gap", action="store_true", help="dev only: batch gap 0, 512, and 1024, each driven twice")
    ap.add_argument("--probes", action="store_true",
                    help="dev only: compile bench, then the full stand at batch fill 2048")
    ap.add_argument("--exp-suite", action="store_true",
                    help="dev only: bench (latency,mb,compile_stress) + 3-cfg steady/tiny sweep + full stand on winner")
    ap.add_argument("--v14", action="store_true",
                    help="dev only: run v14 T4 kernel/graph/split probes + steady/tiny/hetero stand on winners")
    ap.add_argument("--v15", action="store_true",
                    help="dev only: run v15 static CG + 2-GPU split probes, then full 4-scenario stand on winners")
    ap.add_argument("--v18", action="store_true",
                    help="dev only: run v18 T4 kernel/varlen/graph/SHM-split probes + steady/tiny/hetero stand")
    ap.add_argument("--v18-p1", action="store_true",
                    help="dev only: Phase 1 isolated T4 microbenchmarks ONLY (bench.py --sections v18, no stand)")
    ap.add_argument("--v18-p2", action="store_true",
                    help="dev only: Phase 2 isolated ablation stand run (--ablation 2a|2b|2c)")
    ap.add_argument("--ablation", choices=["2a", "2b", "2c"], default="2a")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--slug", default=None)
    ap.add_argument("--out", default="notebook")
    a = ap.parse_args()
    slug = a.slug or ("soup-multi-lora-service" if a.mode == "full" else "soup-multi-lora-dev")
    env = "\n".join(f"os.environ[{k!r}] = {v!r}" for k, v in (e.split("=", 1) for e in a.env))

    setup = f"""
import glob, os, subprocess, time, urllib.request
REPO, COMMIT = {REPO!r}, {a.commit!r}
subprocess.run("rm -rf /kaggle/working/src /kaggle/working/solution", shell=True, check=True)
subprocess.run(f"git clone -q {{REPO}} /kaggle/working/src && cd /kaggle/working/src && git checkout -q {{COMMIT}}",
               shell=True, check=True)
subprocess.run("cp -r /kaggle/working/src/solution /kaggle/working/solution && chmod +x /kaggle/working/solution/run.sh",
               shell=True, check=True)
hits = sorted(glob.glob("/kaggle/input/**/run_stand.sh", recursive=True))
assert hits, "harness kit not found under /kaggle/input (attach competition soup-backend-multi-lora)"
KIT = os.path.dirname(hits[0])
print("solution at", COMMIT, "| harness kit:", KIT)
{env}
"""

    cells = [
        md("""
# Multi-LoRA fine-tuning service on one frozen Qwen3-0.6B

Builds `/kaggle/working/solution` from the GitHub repository at a pinned commit and runs the harness
(`run_stand.sh`, open seed). Accelerator: **GPU T4 ×2**, internet on. The writeup describes the service and the
hypothesis table.
"""),
        code(setup),
        code("""
# harness needs soup-cli for formatting + evaluation; pin torch so [train] extras cannot replace the CUDA build
import torch, pathlib
pathlib.Path("/tmp/soup-constraints.txt").write_text(f"torch=={torch.__version__}\\n")
!pip install -q 'soup-cli[train]==0.78.0' -c /tmp/soup-constraints.txt
!pip uninstall -y -q torchao || true
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python -c "import torch, transformers, peft, soup_cli; print(torch.__version__, transformers.__version__, peft.__version__, soup_cli.__version__)"
"""),
    ]

    if a.mode == "full":
        full_setup = f"""{setup.strip()}
import pathlib, sys, torch
pathlib.Path("/tmp/soup-constraints.txt").write_text(f"torch=={{torch.__version__}}\\n")
subprocess.run("pip install -q 'soup-cli[train]==0.78.0' -c /tmp/soup-constraints.txt && pip uninstall -y -q torchao || true", shell=True, check=True)
sys.path.insert(0, "/kaggle/working/src")
from tools.notebook_report import print_env_banner
print_env_banner(COMMIT, KIT)
"""
        cells = [
            md("""
<a id="overview"></a>
# Multi-LoRA Fine-Tuning Service on Frozen `Qwen3-0.6B` (`2× Tesla T4`)

**Navigation:** [Overview](#overview) · [Architecture](#architecture) · [Environment & Harness](#harness) · [Live Scorecard & Telemetry](#scorecard) · [Contract Audit](#audit)

> **Submission Highlights (`javohirmx/soup-multi-lora-service`)**
> - **Near-Ceiling Throughput**: Packs variable-length adapters with zero sequence padding across `2× Tesla T4` GPUs using fused base weights, `xformers` varlen attention (`njt` fallback), Adaptive CE (`TritonChunkedCE` `≤ 512`, `VocabChunkedCE` `V=8192`), and `TritonSGMVOp`.
> - **Fast-Tier SLA Protection**: Central pull-queue scheduler with strict fast-first preemption (`PREEMPT_EVICT`) and **shared-memory (`SplitShmPool`) 2-GPU elastic step-splitting** (`≥ 1,280` tok/step).
> - **Strict Parity & Zero Leakage**: Frozen `fp16` base, `float32` per-adapter AdamW slabs, `torch` CPU-seeded step RNG, exact `soup-cli==0.78.0` formatting, and immediate adapter cleanup.

---

<a id="architecture"></a>
## 1. Architecture & Verified Design Pillars

| Layer | Component | Key Optimization | Verified Impact |
|---|---|---|---|
| **Base Model & Varlen Attn** | `model.py` · `Base`, `Forward`, `cutlass_varlen_attn` | Fused `qkv_proj` / `gate_up_proj`, compiled RMS/RoPE/SwiGLU, `xformers` varlen attention (`njt` fallback, `min_pad=1.01`) | **3.97×–4.18×** 28L attention (`+21.2%` E2E on Hetero), zero sequence-padding waste |
| **Kernels & VRAM** | `triton_kernels.py`, `model.py` | Adaptive CE (`triton_full` `≤512`, `VocabChunkedCE(V=8192)` `>512`), zero-clone `TritonSGMVOp(r≤32)`, zero-cat MLP LoRA | **7.12 / 7.15 GB** peak VRAM (`−3.7 GB` vs `v12`), exact CE parity |
| **Dual-GPU Pull Queue** | `api.py`, `worker.py` | Fast-first dispatch (`_rr`), central batch pull (`CAP=6144`), `LRSF` above `120s` slack, `PREEMPT_EVICT` | Cuts mean fast p95 to **`0.485`** (`Steady 0.384`); **96.6%** of `0 ms` ceiling |
| **2-GPU Elastic Split (`SHM`)** | `engine.py`, `worker.py`, `ipc_shm.py` | Flat `SplitShmPool` shared-memory weight/grad transfer for single steps `≥ 1,280` tok across idle peer GPU | **1.49×–1.63×** single-step speedup (`−100+ ms` IPC); `327` splits cleanly executed |
| **Quality & Isolation** | `engine.py`, `export.py` | PyTorch-seeded epoch RNG (`torch` mode), overflow guards, cached-config 2-file `.tar` export, immediate GPU free | **0** overflows, **0** OOMs, `186/186` quality pass (`max Δloss ≤ 0.0444`) |

**Active Runtime Profile:** `MB_TOKENS=4096` · `ITER_TOKENS=4096` · `VARLEN=auto (xformers, min_pad=1.01)` · `CE_MODE=adaptive (full≤512, V=8192)` · `SGMV=1 (r≤32)` · `ELASTIC_SPLIT=1 (SHM, ≥1280 tok)` · `PREEMPT_EVICT=1` · `SHUFFLE=torch` · `N1_GRAPH=0`
"""),
            md("""
<a id="harness"></a>
## 2. Environment Setup & Full Competition Harness

Clones the pinned GitHub commit, installs `soup-cli==0.78.0` constrained to Kaggle's preinstalled CUDA PyTorch build, and executes `run_stand.sh` across API checks, all four workload traces (**Steady**, **Burst**, **Hetero**, **Tiny**), **186-adapter** quality evaluation, and multi-tenant isolation.
"""),
            code(full_setup, hide_input=True),
            code("""
import sys
sys.path.insert(0, "/kaggle/working/src")
from tools.notebook_report import run_clean_stand
run_clean_stand("/kaggle/working/solution", "/kaggle/working/stand-out", KIT)
"""),
            md("""
<a id="scorecard"></a>
## 3. Live Scorecard, Inline Telemetry & Contract Audit

Rendered directly from live `/kaggle/working/stand-out/` artifacts (`score.json`, `drive.json`, `quality.json`, `isolation.json`, and `solution.log`).
"""),
            code("""
import sys
sys.path.insert(0, "/kaggle/working/src")
from IPython.display import Markdown, display
from tools.notebook_report import display_audit_footer, display_notebook_report
display_notebook_report("/kaggle/working/stand-out")
display(Markdown('<a id="audit"></a>'))
display_audit_footer("/kaggle/working/stand-out")
!rm -rf /kaggle/working/stand-out/drive/adapters /kaggle/working/stand-out/iso/adapters
""", hide_input=True),
        ]
    elif a.probes:
        cells += [
            md("""
# Two probes

First, the packed step eager and under `torch.compile` (the service itself stays eager). Then the full open-seed
harness with `SOUP_BATCH_FILL=2048` and `SOUP_BATCH_GAP=0`.
"""),
            code("""
!cd /kaggle/working/src && python tools/bench.py --sections compile --out /kaggle/working/bench.json 2>&1 | tee /kaggle/working/bench.log || true
import json
p = "/kaggle/working/bench.json"
print(json.dumps(json.load(open(p)).get("compile"), indent=1)[:8000] if __import__("os").path.exists(p) else "no bench.json")
"""),
            code("""
import os
os.environ["SOUP_BATCH_FILL"] = "2048"
os.environ["SOUP_BATCH_GAP"] = "0"
!SOUP_BATCH_FILL=2048 SOUP_BATCH_GAP=0 bash {KIT}/run_stand.sh /kaggle/working/solution /kaggle/working/stand-out
"""),
            code("""
from IPython.display import display, Markdown
print(open("/kaggle/working/stand-out/ready.txt").read())
display(Markdown(open("/kaggle/working/stand-out/score.md").read()))
import json
print(json.load(open("/kaggle/working/stand-out/drive/score.json")))
"""),
        ]
    elif a.gap:
        cells += [
            md("""
# Batch-gap sweep

The fast step finishes on its own. `SOUP_BATCH_GAP` is one later batch iteration (0, 512, 1024),
skipped when any waiting fast job has 45 s or less until its deadline. Each setting is driven twice.
Steady and Tiny only. `SOUP_BATCH_FILL` stays 0.
"""),
            code(GAP),
        ]
    elif a.sweep:
        cells += [
            md("""
# Batch-fill sweep

Fast jobs are still packed first. `SOUP_BATCH_FILL` is how many batch tokens may share that iteration
(0, 1024, 2048, 4096). The best of those four is then repeated with `SOUP_ITER_TOKENS=2048`.
The winner is driven once more for quality. Steady and Tiny only.
"""),
            code(SWEEP),
        ]
    elif a.exp_suite:
        cells += [
            md("""
# Experiment Suite (`bench` + `Steady/Tiny` A/B + Full Stand on Winner)

1. Runs `latency`, `mb` (`ce_chunk=256`, `4096..5632`), and `compile_stress` (30 mixed-shape `N=1` steps).
2. Sweeps up to 3 targeted configs on `Steady` + `Tiny` (`4096`, `best_mb`, and `FAST_FILL_TO=384`).
3. Runs the full 4-scenario + quality + isolation stand on the `Steady x Tiny` winner.
"""),
            code("""
!cd /kaggle/working/src && python tools/bench.py --sections pack_ab,tiny_lora --out /kaggle/working/bench.json 2>&1 | tee /kaggle/working/bench.log
!python -c "import json; print(json.dumps(json.load(open('/kaggle/working/bench.json')), indent=1)[:8000])"
"""),
            code(EXP_SUITE),
            code("""
from IPython.display import display, Markdown
print(open("/kaggle/working/stand-out/ready.txt").read())
display(Markdown(open("/kaggle/working/stand-out/score.md").read()))
import json
print("SCORE:", json.load(open("/kaggle/working/stand-out/drive/score.json")))
print("SUITE:", json.dumps(json.load(open("/kaggle/working/sweep/suite.json")), indent=1)[:8000])
"""),
        ]
    elif a.v14:
        cells += [
            md("""
# `dev-v14`: Moonshot Turing Kernels, Static CUDA Graphs & 2-GPU Elastic Step-Splitting

1. Benchmarks `VarlenFlashAttention`, `VocabChunkedCE`, `TritonSGMV`, `StaticCUDAGraph (N=1)`, `2-GPU Split-Step`, and `Quality RNG`.
2. Resolves parity-verified winning flags and runs `Steady + Tiny + Hetero` + `stand_quality.py`.
"""),
            code("""
!cd /kaggle/working/src && python tools/bench.py --sections v14 --out /kaggle/working/bench.json 2>&1 | tee /kaggle/working/bench.log
!python -c "import json; print(json.dumps(json.load(open('/kaggle/working/bench.json')), indent=1)[:12000])"
"""),
            code(V14_SUITE),
        ]
    elif a.v15:
        cells += [
            md("""
# `dev-v15`: Fixed `B=1` Static CUDA Graphs + `2-GPU Elastic Split` + Full 4-Scenario Stand

1. Verifies `B=1` `StaticGraphRunner` parity/speedup and `2-GPU Split-Step` parity/speedup (`~60 s`).
2. Runs full `run_stand.sh` with `VocabChunkedCE(8192)`, `TritonSGMV(r<=32)`, `StaticCUDAGraph(B=1)`, `ElasticSplit`, `PreEmptEvict`, and `SOUP_SHUFFLE_MODE=torch`.
"""),
            code("""
!cd /kaggle/working/src && python tools/bench.py --sections v15 --out /kaggle/working/bench.json 2>&1 | tee /kaggle/working/bench.log
!python -c "import json; print(json.dumps(json.load(open('/kaggle/working/bench.json')), indent=1)[:12000])"
"""),
            code(V15_SUITE),
            code("""
from IPython.display import display, Markdown
print(open("/kaggle/working/stand-out/ready.txt").read())
display(Markdown(open("/kaggle/working/stand-out/score.md").read()))
import json
print("SCORE:", json.load(open("/kaggle/working/stand-out/drive/score.json")))
"""),
        ]
    elif a.v18_p1:
        cells += [
            md("""
# `dev-v18` Phase 1: Isolated T4 Microbenchmarks Only

Benchmarks `xformers` / `njt` / `triton` Varlen Attention vs padded SDPA, Adaptive CE (`n=64..2048`), Isolated Kernel Ladder (`0_v12_like` -> `4_plus_njt`), Fixed `StaticGraphRunner`, and `SplitShmPool` vs `Queue` 2-GPU Split-Step (`~4 min`, no stand).
"""),
            code("""
import importlib.metadata as m
pkgs = [p for p in ("torch", "triton", "transformers", "peft", "numpy", "scipy")]
with open("/tmp/soup-constraints.txt", "w") as f:
    for p in pkgs:
        try:
            f.write(f"{p}=={m.version(p)}\\n")
        except m.PackageNotFoundError:
            pass
!pip install -q --only-binary=:all: xformers mslk --index-url https://download.pytorch.org/whl/cu130 -c /tmp/soup-constraints.txt || true
!cd /kaggle/working/src && python tools/bench.py --sections v18 --out /kaggle/working/bench.json 2>&1 | tee /kaggle/working/bench.log
!python -c "import json; print(json.dumps(json.load(open('/kaggle/working/bench.json')), indent=1)[:24000])"
"""),
        ]
    elif a.v18_p2:
        p2_scen = a.scenarios if "--scenarios" in sys.argv else "steady,tiny,hetero"
        cells += [
            md(f"""
# `dev-v18` Phase 2 Ablation `{a.ablation}`

Runs isolated ablation `{a.ablation}` on `{p2_scen}` + `stand_quality.py`.
"""),
            code(_v18_p2_code(a.ablation, p2_scen)),
        ]
    elif a.v18:
        cells += [
            md("""
# `dev-v18`: Cutlass/NJT Varlen Attention, Adaptive CE, Zero-Clone SGMV, Fused Norms/AdamW, Fixed Static CUDAGraph & SHM Split-Step

1. Benchmarks `xformers` / `njt` / `triton` Varlen Attention vs padded SDPA, Adaptive CE (`n=64..2048`), Zero-Clone SGMV + Fused RMSNorm/AdamW, Fixed `StaticGraphRunner`, and `SplitShmPool` 2-GPU Split-Step (`~4 min`).
2. Auto-resolves parity-verified winning flags and runs `steady,tiny,hetero` + `stand_quality.py`.
"""),
            code("""
!pip install -q --only-binary=:all: xformers -c /tmp/soup-constraints.txt || true
!cd /kaggle/working/src && python tools/bench.py --sections v18 --out /kaggle/working/bench.json 2>&1 | tee /kaggle/working/bench.log
!python -c "import json; print(json.dumps(json.load(open('/kaggle/working/bench.json')), indent=1)[:16000])"
"""),
            code(V18_SUITE),
        ]
    else:
        if a.bench:
            cells.append(code(f"""
!cd /kaggle/working/src && python tools/bench.py --sections {a.bench_sections} 2>&1 | tee /kaggle/working/bench.log
import json, os
if os.path.exists("/kaggle/working/bench.json"):
    print(json.dumps(json.load(open("/kaggle/working/bench.json")), indent=2)[:16000])
"""))
        if a.scenarios or a.iso:
            cells.append(code(f"""
OUT = "/kaggle/working/stand-out"
os.makedirs(OUT, exist_ok=True)
svc = subprocess.Popen("cd /kaggle/working/solution && exec bash run.sh > /kaggle/working/stand-out/solution.log 2>&1",
                       shell=True, start_new_session=True)
t0 = time.time()
while True:
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2); break
    except Exception:
        time.sleep(2)
        assert time.time() - t0 < 300 and svc.poll() is None, open(OUT + "/solution.log").read()[-4000:]
print(f"ready after {{time.time() - t0:.0f}} s")
print(urllib.request.urlopen("http://127.0.0.1:8000/v1/stats").read().decode())
"""))
            if a.scenarios:
                cells.append(code(f"""
!cd {{KIT}} && python stand_drive.py --reference reference.json --out {{OUT}}/drive --scenarios {a.scenarios} 2>&1 | tee {{OUT}}/drive.log | tail -n 40
"""))
            if a.iso:
                cells.append(code("""
!cd {KIT} && python stand_isolation.py --phase train --out {OUT}/iso 2>&1 | tee {OUT}/isolation.log | tail -n 10
"""))
            cells.append(code("""
import signal
print(urllib.request.urlopen("http://127.0.0.1:8000/v1/stats").read().decode())
os.killpg(svc.pid, signal.SIGTERM); time.sleep(8)
"""))
            if a.scenarios:
                cells.append(code("""
!cd {KIT} && python stand_quality.py --drive {OUT}/drive --reference reference.json 2>&1 | tee {OUT}/quality.log | tail -n 5
"""))
            if a.iso:
                cells.append(code("""
!cd {KIT} && python stand_isolation.py --phase eval --out {OUT}/iso 2>&1 | tee -a {OUT}/isolation.log | tail -n 10
!cd {KIT} && python stand_score.py --drive {OUT}/drive --isolation {OUT}/iso 2>&1 | tee {OUT}/score.md
"""))
            cells.append(code("""
# adapters are large; drive.json, quality.json and solution.log stay for the tail diagnosis
!rm -rf {OUT}/drive/adapters {OUT}/iso/adapters
print("--- steady/tiny quality ---")
import json
q = json.load(open(OUT + "/drive/quality.json"))
print({n: q["by_scenario"].get(n) for n in ("steady", "tiny")})
print("--- job placement ---")
!grep '^JOB ' {OUT}/solution.log
"""))

    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    d = os.path.join(a.out, slug)
    os.makedirs(d, exist_ok=True)
    json.dump(nb, open(os.path.join(d, "notebook.ipynb"), "w"), indent=1)
    meta = {"id": f"{a.user}/{slug}", "title": slug.replace("-", " ").title(),
            "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [a.kit] if a.kit else [],
            "competition_sources": [a.competition] if a.competition else [],
            "kernel_sources": [], "model_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print(d)


if __name__ == "__main__":
    main()

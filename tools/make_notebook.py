#!/usr/bin/env python3
"""Writes notebook/<slug>/{notebook.ipynb, kernel-metadata.json} for `kaggle kernels push`.

  python tools/make_notebook.py --commit <sha> --user <kaggle user> [--mode full|dev]
                                 [--scenarios steady,tiny] [--iso] [--bench] [--env KEY=VAL ...]
"""
import argparse
import json
import os

REPO = "https://github.com/JavohirMX/soup-multi-lora.git"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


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
        cells += [
            code("""
!bash {KIT}/run_stand.sh /kaggle/working/solution /kaggle/working/stand-out
"""),
            code("""
from IPython.display import display, Markdown
print(open("/kaggle/working/stand-out/ready.txt").read())
display(Markdown(open("/kaggle/working/stand-out/score.md").read()))
import json
print(json.load(open("/kaggle/working/stand-out/drive/score.json")))
"""),
        ]
    else:
        if a.bench:
            cells.append(code(f"""
!cd /kaggle/working/src && python tools/bench.py --sections {a.bench_sections} 2>&1 | tee /kaggle/working/bench.log
!python -c "import json; print(json.dumps(json.load(open('/kaggle/working/bench.json')), indent=2)[:6000])"
"""))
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

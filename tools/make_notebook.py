#!/usr/bin/env python3
"""Writes notebook/<slug>/{notebook.ipynb, kernel-metadata.json} for `kaggle kernels push`.

  python tools/make_notebook.py --commit <sha> --user <kaggle user> --kit <owner/dataset> [--mode full|dev]
                                 [--scenarios steady,tiny] [--iso] [--bench] [--env KEY=VAL ...]

full: the submission notebook (builds /kaggle/working/solution at the pinned commit and runs run_stand.sh on the open
seed). dev: same build, then only the chosen scenarios / isolation / engine benchmark, for tuning.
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
    ap.add_argument("--kit", default=None, help="extra dataset with the harness kit (owner/slug); by default the "
                                                "competition's own files are the kit")
    ap.add_argument("--competition", default="soup-backend-multi-lora")
    ap.add_argument("--mode", choices=["full", "dev"], default="full")
    ap.add_argument("--scenarios", default="steady,burst,hetero,tiny")
    ap.add_argument("--iso", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--slug", default=None)
    ap.add_argument("--out", default="notebook")
    a = ap.parse_args()
    slug = a.slug or ("soup-multi-lora-service" if a.mode == "full" else "soup-multi-lora-dev")
    env = "\n".join(f"os.environ[{k!r}] = {v!r}" for k, v in (e.split("=", 1) for e in a.env))
    cells = [
        md("""
# Multi-LoRA fine-tuning service on one frozen Qwen3-0.6B

The notebook builds the solution in `/kaggle/working/solution` from the GitHub repository at a pinned commit and runs
the harness on it (`run_stand.sh`, open seed). The writeup describes the service and the hypothesis table.
"""),
        code(f"""
import glob, os, subprocess
REPO, COMMIT = {REPO!r}, {a.commit!r}
subprocess.run("rm -rf /kaggle/working/src /kaggle/working/solution", shell=True, check=True)
subprocess.run(f"git clone -q {{REPO}} /kaggle/working/src && cd /kaggle/working/src && git checkout -q {{COMMIT}}",
               shell=True, check=True)
subprocess.run("cp -r /kaggle/working/src/solution /kaggle/working/solution", shell=True, check=True)
KIT = os.path.dirname(sorted(glob.glob("/kaggle/input/**/run_stand.sh", recursive=True))[0])
print("solution at", COMMIT, "| harness kit:", KIT)
{env}
"""),
        code("""
# the harness itself needs soup-cli (reference formatting, evaluation); see the kit README
!pip install -q 'soup-cli[train]==0.78.0' && pip uninstall -y -q torchao
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__)"
"""),
    ]
    if a.mode == "full":
        cells.append(code("""
!bash {KIT}/run_stand.sh /kaggle/working/solution /kaggle/working/stand-out
"""))
        cells.append(code("""
print(open("/kaggle/working/stand-out/score.md").read())
"""))
    else:
        steps = []
        if a.bench:
            steps.append('!cd /kaggle/working/src && python tools/bench.py 2>&1 | tee /kaggle/working/bench.log')
        steps.append("""
OUT = "/kaggle/working/stand-out"
os.makedirs(OUT, exist_ok=True)
svc = subprocess.Popen("cd /kaggle/working/solution && exec bash run.sh > /kaggle/working/stand-out/solution.log 2>&1",
                       shell=True, start_new_session=True)
import time, urllib.request
t0 = time.time()
while True:
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2); break
    except Exception:
        time.sleep(2)
        assert time.time() - t0 < 300 and svc.poll() is None, open(OUT + "/solution.log").read()[-3000:]
print(f"ready after {time.time() - t0:.0f} s")
""")
        if a.scenarios:
            steps.append(f'!cd {{KIT}} && python stand_drive.py --reference reference.json --out {{OUT}}/drive '
                         f'--scenarios {a.scenarios} 2>&1 | tail -n 30')
        if a.iso:
            steps.append('!cd {KIT} && python stand_isolation.py --phase train --out {OUT}/iso 2>&1 | tail -n 5')
        steps.append("""
print(urllib.request.urlopen("http://127.0.0.1:8000/v1/stats").read().decode())
import signal
os.killpg(svc.pid, signal.SIGTERM); time.sleep(8)
""")
        if a.scenarios:
            steps.append('!cd {KIT} && python stand_quality.py --drive {OUT}/drive --reference reference.json 2>&1 '
                         '| tail -n 3')
        if a.iso:
            steps.append('!cd {KIT} && python stand_isolation.py --phase eval --out {OUT}/iso 2>&1 | tail -n 3')
        steps.append('!rm -rf {OUT}/drive/adapters {OUT}/iso/adapters; tail -n 40 {OUT}/solution.log')
        cells += [code(s) for s in steps]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    d = os.path.join(a.out, slug)
    os.makedirs(d, exist_ok=True)
    json.dump(nb, open(os.path.join(d, "notebook.ipynb"), "w"), indent=1)
    meta = {"id": f"{a.user}/{slug}", "title": slug.replace("-", " ").title(),
            "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [a.kit] if a.kit else [], "competition_sources": [a.competition] if a.competition else [],
            "kernel_sources": [], "model_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print(d)


if __name__ == "__main__":
    main()

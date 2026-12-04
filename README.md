# Multi-LoRA fine-tuning service (Soup backend track)

A FastAPI service that keeps **one frozen fp16 `Qwen/Qwen3-0.6B`** resident per Tesla T4 and trains concurrent fast and batch LoRA adapters together via zero-padding packed micro-batches, `xformers` varlen attention, custom Turing (`sm_75`) Triton kernels, preemptive pull-queue scheduling, and flat shared-memory (`SplitShmPool`) 2-GPU elastic step-splitting.

- **Verified Score (`service-v21`)**: **`1.948`** (`1.9483`, **`97.0%`** of the `2.0088` `0 ms` arrival-schedule ceiling, pass threshold `1.2`) · **`tiebreak_fast_p95`: `0.479`** · **`186/186` in SLA** · **`0` overflows / `0` quality failures / `isolation PASS`**
- **Competition**: [soup-backend-multi-lora](https://www.kaggle.com/competitions/soup-backend-multi-lora)
- **Code**: [github.com/JavohirMX/soup-multi-lora](https://github.com/JavohirMX/soup-multi-lora) (`service-v21` notebook commit `dbe0f6e`, engine `8dae0bb`; prior `v12` preserved at tag `service-v12`)
- **Submission notebook**: [javohirmx/soup-multi-lora-service](https://www.kaggle.com/code/javohirmx/soup-multi-lora-service) (**Version 21**, `KernelWorkerStatus.COMPLETE`)
- **Dev notebook**: [javohirmx/soup-multi-lora-dev](https://www.kaggle.com/code/javohirmx/soup-multi-lora-dev)

## Verified Results (`service-v21`)

| Scenario | In SLA | Ratio vs Ref | % of `0 ms` Ceiling | Makespan (`max_arr` + Tail) | Fast p50 / p95 | Batch Max Wait | Quality (Mean / Max Δ) |
|---|---:|---:|---:|---|---:|---:|---:|
| **Steady** (`40` jobs) | `40/40` | **`1.691×`** | `95.2%` | `233.8 s` (`222.5 + 11.3 s`) | **`0.268 / 0.329`** | `15.1 s` | `−0.0003 / 0.0226` |
| **Burst** (`56` jobs) | `56/56` | **`3.168×`** | **`99.3%`** | `276.9 s` (`275.0 + 1.9 s`) | `0.321 / 0.373` | **`158.2 s`** | `+0.0010 / 0.0291` |
| **Hetero** (`30` jobs) | `30/30` | **`1.243×`** | **`98.8%`** | `338.1 s` (`334.1 + 4.0 s`) | `0.419 / 0.543` | `62.3 s` | `−0.0027 / 0.0128` |
| **Tiny** (`60` jobs) | `60/60` | **`2.164×`** | **`94.8%`** | `164.8 s` (`156.2 + 8.6 s`) | `0.546 / 0.669` | `32.3 s` | `−0.0010 / 0.0442` |

## Layout

```
solution/          # what run_stand.sh starts (bash run.sh) — engine 8dae0bb
  run.sh           # pin deps (+ xformers wheel), download model offline, start the service
  service/         # FastAPI, pull-queue + SplitShmPool elastic split coordinator, packed multi-LoRA & Triton kernels
tools/             # make_notebook.py, notebook_report.py, bench.py, bench_v18.py, make_writeup_charts.py
tests/             # 38 CPU tests (formatting / parity / SHM split / isolation / export / report)
docs/              # Kaggle Writeup copy/paste HTML+MD guide & publication figures
notebook/          # checked-in generated Kaggle notebook mirror
local/             # downloaded Kaggle logs/runs & harness kit (machine-local, not in git)
```

## Local (CPU, Mac)

```bash
uv sync --python 3.13
HF_HUB_OFFLINE=1 uv run pytest -v   # 38 passed
# smoke the API against the kit's quick scenarios (~5 min on CPU)
cd solution && HF_HUB_OFFLINE=1 SOUP_ADAPTER_DIR=/tmp/soup-adapters uv run --project .. python -m service.main
# other terminal:
cd local/harness-kit && python fake_ref.py Qwen/Qwen3-0.6B ../ref-quick.json
python stand_drive.py --reference ../ref-quick.json --out ../quick --quick
```

## Kaggle

1. Accelerator **GPU T4 ×2**, internet on, competition `soup-backend-multi-lora` attached.
2. Push a notebook that clones this repo at a **pinned commit** into `/kaggle/working/solution` and runs
   `bash $KIT/run_stand.sh /kaggle/working/solution /kaggle/working/stand-out`.

```bash
SHA=dbe0f6e70424d9b658cd68f765be2fe94865c8d4
uv run python tools/make_notebook.py --commit "$SHA" --user javohirmx --mode full
kaggle kernels push -p notebook/soup-multi-lora-service          # run full harness
# or save without running, then click Run All in the UI:
kaggle kernels push -p notebook/soup-multi-lora-service --no-run

uv run python tools/make_notebook.py --commit "$SHA" --user javohirmx --mode dev \
  --bench --scenarios steady,tiny --iso
kaggle kernels push -p notebook/soup-multi-lora-dev
```

## Design (short)

- **One frozen base per GPU (`8dae0bb`)**: Frozen `fp16` `Qwen/Qwen3-0.6B` with fused `qkv_proj` / `gate_up_proj`, leaf `torch.compile(dynamic=True)` on RMSNorm/RoPE/SwiGLU, `xformers` varlen attention (`njt` fallback, `min_pad=1.01`, `3.97×–4.18×` 28L attention), and `fp32` contiguous `[28, ...]` LoRA slabs (zero-clone `TritonSGMVOp` for `r ≤ 32`, `_TileGroup(512)` for multi-adapter short steps, zero-cat fused MLP LoRA).
- **Adaptive Cross-Entropy (`CE_MODE=adaptive`, `CE_FULL_MAX=512`, `V_CHUNK=8192`)**: Single-pass `TritonChunkedCE` for `n_tok ≤ 512` and online-logsumexp `VocabChunkedCE(8192)` for `n_tok > 512` (`0.0` loss/grad delta, `7.20 / 7.14 GB` peak VRAM, `−3.64 GB` vs `v12`).
- **Scheduler & `SplitShmPool` 2-GPU Elastic Split**: Fast EDF preemption (`BATCH_FILL=0, BATCH_GAP=0`), lazy pull-queue (`DISPATCH_CAP=6144`), LRSF above `120 s` batch slack, `PREEMPT_EVICT=1` + idle work-stealing, and flat `share_memory_()` 2-GPU step-splitting above `1280` tokens (`1.49×–1.63×` step speedup).
- **Formatting, Isolation & Export**: Bit-identical `soup-cli==0.78.0` formatting (`build_assistant_only_labels`), strict Bearer-token `404` isolation, `SOUP_SHUFFLE_MODE=torch` step RNG, and strict 2-file PEFT tar export.

See [WRITEUP.md](WRITEUP.md), [EXPERIMENTS.md](EXPERIMENTS.md), and [docs/KAGGLE_WRITEUP.md](docs/KAGGLE_WRITEUP.md).

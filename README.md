# Multi-LoRA fine-tuning service (Soup backend track)

A FastAPI service that keeps **one frozen fp16 `Qwen/Qwen3-0.6B`** resident per Tesla T4 and trains concurrent fast and batch LoRA adapters together via zero-padding packed micro-batches, custom Turing (`sm_75`) Triton kernels, preemptive pull-queue scheduling, and 2-GPU elastic step-splitting.

- **Verified Score (`service-v12`)**: **`1.933`** (`1.9326`, **`96.2%`** of the `2.0088` `0 ms` arrival-schedule ceiling, pass threshold `1.2`) · **`tiebreak_fast_p95`: `0.508`** · **`186/186` in SLA** · **`0` overflows / `0` quality failures / `isolation PASS`**
- **Competition**: [soup-backend-multi-lora](https://www.kaggle.com/competitions/soup-backend-multi-lora)
- **Code**: [github.com/JavohirMX/soup-multi-lora](https://github.com/JavohirMX/soup-multi-lora) (frozen service engine `c23e426`, notebook `c9e6d88`)
- **Submission notebook**: [javohirmx/soup-multi-lora-service](https://www.kaggle.com/code/javohirmx/soup-multi-lora-service) (**Version 12**, `KernelWorkerStatus.COMPLETE`)
- **Dev notebook**: [javohirmx/soup-multi-lora-dev](https://www.kaggle.com/code/javohirmx/soup-multi-lora-dev)

## Verified Results (`service-v12`)

| Scenario | In SLA | Ratio vs Ref | % of `0 ms` Ceiling | Makespan (`max_arr` + Tail) | Fast p50 / p95 | Batch Max Wait | Quality (Mean / Max Δ) |
|---|---:|---:|---:|---|---:|---:|---:|
| **Steady** (`40` jobs) | `40/40` | **`1.661×`** | `93.5%` | `238.1 s` (`222.5 + 15.6 s`) | `0.351 / 0.477` | `18.1 s` | `−0.0003 / 0.0229` |
| **Burst** (`56` jobs) | `56/56` | **`3.168×`** | **`99.3%`** | `276.9 s` (`275.0 + 1.9 s`) | `0.319 / 0.358` | `189.9 s` | `+0.0010 / 0.0291` |
| **Hetero** (`30` jobs) | `30/30` | **`1.243×`** | **`98.8%`** | `338.1 s` (`334.1 + 4.0 s`) | `0.440 / 0.534` | `67.9 s` | `−0.0024 / 0.0129` |
| **Tiny** (`60` jobs) | `60/60` | **`2.134×`** | `93.5%` | `167.1 s` (`156.2 + 10.9 s`) | `0.586 / 0.662` | `39.3 s` | `−0.0008 / 0.0443` |

## Layout

```
solution/          # what run_stand.sh starts (bash run.sh) — frozen at c23e426
  run.sh           # pin deps, download model offline, start the service
  service/         # FastAPI, pull-queue + elastic split coordinator, packed multi-LoRA & Triton kernels
tools/             # make_notebook.py, notebook_report.py, bench.py, make_writeup_charts.py
tests/             # 33 CPU tests (formatting / parity / elastic split / isolation / export / report)
docs/              # Kaggle Writeup copy/paste HTML+MD guide & publication figures
notebook/          # checked-in generated Kaggle notebook mirror
local/             # downloaded Kaggle logs/runs & harness kit (machine-local, not in git)
```

## Local (CPU, Mac)

```bash
uv sync --python 3.13
HF_HUB_OFFLINE=1 uv run pytest -v   # 33 passed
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
SHA=c9e6d8800363f44da9ee5fd0cb7f9009aee7e43d
uv run python tools/make_notebook.py --commit "$SHA" --user javohirmx --mode full
kaggle kernels push -p notebook/soup-multi-lora-service          # run full harness
# or save without running, then click Run All in the UI:
kaggle kernels push -p notebook/soup-multi-lora-service --no-run

uv run python tools/make_notebook.py --commit "$SHA" --user javohirmx --mode dev \
  --bench --scenarios steady,tiny --iso
kaggle kernels push -p notebook/soup-multi-lora-dev
```

## Design (short)

- **One frozen base per GPU (`c23e426`)**: Frozen `fp16` `Qwen/Qwen3-0.6B` with fused `qkv_proj` / `gate_up_proj`, leaf `torch.compile(dynamic=True)` on RMSNorm/RoPE/SwiGLU, and `fp32` contiguous `[28, ...]` LoRA slabs (`TritonSGMVOp` for `r ≤ 32`, `_TileGroup(512)` for multi-adapter short steps, fused `F.linear` for `N ≤ 3`).
- **Turing Cross-Entropy (`VocabChunkedCE`, `V_CHUNK=8192`)**: Exact online logsumexp vocab-chunked cross-entropy (`0.0` loss/grad delta, `−0.51 GB` HBM vs row chunking).
- **Scheduler & 2-GPU Elastic Step-Splitting**: Fast EDF preemption (`BATCH_FILL=0, BATCH_GAP=0`), lazy pull-queue (`DISPATCH_CAP=6144`), LRSF above `120 s` batch slack, `PREEMPT_EVICT=1` + idle work-stealing, and dual-GPU step-splitting above `1536` tokens.
- **Formatting, Isolation & Export**: Bit-identical `soup-cli==0.78.0` formatting (`build_assistant_only_labels`), strict Bearer-token `404` isolation, `SOUP_SHUFFLE_MODE=torch` step RNG, and strict 2-file PEFT tar export.

See [WRITEUP.md](WRITEUP.md), [EXPERIMENTS.md](EXPERIMENTS.md), and [docs/KAGGLE_WRITEUP.md](docs/KAGGLE_WRITEUP.md).

# Multi-LoRA Fine-Tuning Service on Frozen Qwen3-0.6B

- **Submission Notebook**: [javohirmx/soup-multi-lora-service](https://www.kaggle.com/code/javohirmx/soup-multi-lora-service) (Version 8, `KernelWorkerStatus.COMPLETE`)
- **Repository**: [github.com/JavohirMX/soup-multi-lora](https://github.com/JavohirMX/soup-multi-lora) (pinned solution commit `bb869fa`)

---

## 1. Results Summary

Evaluated on Kaggle **2× Tesla T4 (15 GB)** using the open-seed harness (`run_stand.sh`, `soup-cli==0.78.0`):

- **Score**: **`1.927`** (`1.9266`; pass threshold `1.2`) — **`95.9%`** of the theoretical **`2.0088`** 0 ms-per-job arrival-schedule ceiling
- **Tie-break (`tiebreak_fast_p95`)**: **`0.517`** (`v6`: `0.546`, `v7`: `0.543`, `dev-v12`: `0.527`)
- **All Gates Passed**: `api: True`, `quality: True`, `isolation: True`, `all_four_scenarios: True`, **`186/186`** jobs in SLA, ready in `57 s`
- **Stability & Balance**: `0` overflows across `5,727` optimizer steps, `0` OOMs (`10.98 / 11.06 GB` peak VRAM), `19` live cross-GPU migrations, GPU 0/1 busy times balanced **`674.4 s / 673.7 s` (`50.0% / 50.0%`, `1,348.1 s` total)**, and no round-2 isolation repeat flagged.

### Scenario Scorecard & Arrival-Schedule Ceiling (`v8`, `bb869fa`)

Because `stand_drive.py` replays Poisson arrivals in real time, no service can finish a scenario before its final job arrives (`max_arr`). Even against an infinitely fast (`0 ms`) hypothetical GPU, `Burst` and `Hetero` sit within seconds of the arrival floor:

| Scenario | In SLA | GPU-h | Ratio vs Ref | Makespan (`max_arr` → tail) | 0 ms Ceiling (% reached) | Fast Slowdown p50 / p95 | Batch Max Wait | Δ Loss (Mean / Max) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **Steady** | `40/40` | `0.134` | **`1.645×`** | `240.3 s` (`222.5 s` + `17.8 s`) | `1.777×` (92.6%) | `0.37 / 0.48` | `19 s` | `−0.0026 / 0.0134` |
| **Burst** | `56/56` | `0.154` | **`3.166×`** | `277.1 s` (`275.0 s` + `2.1 s`) | `3.190×` (**99.2%**) | `0.38 / 0.41` | `212 s` | `+0.0002 / 0.0168` |
| **Hetero** | `30/30` | `0.188` | **`1.240×`** | `338.7 s` (`334.1 s` + `4.6 s`) | `1.258×` (**98.6%**) | `0.47 / 0.56` | `73 s` | `+0.0000 / 0.0453` |
| **Tiny** | `60/60` | `0.093` | **`2.132×`** | `167.3 s` (`156.2 s` + `11.1 s`) | `2.283×` (93.4%) | `0.59 / 0.63` | `42 s` | `+0.0014 / 0.0689` |

### Key Progression Across Locked Runs

| Version | Key Changes | Score | Fast p95 | Burst Wait | Total GPU Busy (0 / 1) |
|---|---|---:|---:|---:|---|
| `service-v5` (`b06c825`) | Static arrival dispatch + compiled leaf ops | `1.821` | `0.625` | `316 s` | — |
| `service-v6` (`5afe9ce`) | Central pull-queues, work-stealing, LRSF, saved-`lse` CE | `1.926` | `0.546` | `267 s` | ~`1,482 s` (`v8-dev`) |
| `service-v7` (`b090cf9`) | Short-seg `_TileGroup` gate, fused `A-bmm`, `ce_chunk=256`, `_rr` | `1.911` | `0.543` | `237 s` | `1,400.5 s` (`689 / 711 s`, `dev-v10`) |
| **`service-v8` (`bb869fa`)** | **Triton fp16 CE (`1024`), fused `N≤3` QKV/GateUp, `tile_max=512`** | **`1.927`** | **`0.517`** | **`212 s`** | **`1,348.1 s` (`674.4 / 673.7 s`)** |

---

## 2. How the Service Works

```text
POST /v1/jobs ──▶ FastAPI validation + 4-thread Alpaca/Qwen3 tokenization
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
  pending_fast                   pending_batch
  (EDF dispatch)        (pull up to DISPATCH_CAP=6144;
        │                LRSF when slack > 120 s, else EDF)
        └───────────────┬───────────────┘
                        ▼
        Central Coordinator + Idle-GPU Work-Stealing
           ├──▶ Worker 0 (cuda:0): Frozen fp16 Qwen3-0.6B + packed step Engine
           └──▶ Worker 1 (cuda:1): Frozen fp16 Qwen3-0.6B + packed step Engine
                        │
                        ▼
      GET /v1/jobs/{id}/adapter ──▶ 2-file PEFT tar (Bearer-token gated)
```

### Request Handling & Dual-GPU Scheduling (`api.py`, `worker.py`, `formatting.py`)
- **Validation & Formatting**: `POST /v1/jobs` validates bounds and returns an opaque `job_id`, Bearer token, tier, and deadline estimate. A 4-thread pool formats examples using `soup-cli==0.78.0` (`format_to_messages` + `build_assistant_only_labels`) for exact baseline label parity. Repeated `job_id`s never leak prior state (`400` avoided), and status/adapter lookups without the matching Bearer token always return `404`.
- **On-Demand Pull Dispatch & Work-Stealing**: Instead of static arrival pinning, tokenized jobs enter central `pending_fast` and `pending_batch` queues. Fast jobs dispatch immediately to the worker with the fewest queued fast tokens (breaking ties round-robin via `_rr`). Batch jobs are pulled lazily up to `DISPATCH_CAP=6144` per-step tokens per idle worker so batch queues do not sit stranded behind fast preemption. Whenever either GPU finishes its queue while the peer holds ≥ 2 active jobs with a multi-step batch job, the coordinator steals one paused/queued batch job (migrating `JobRun` + fp32 weights + AdamW state to the idle GPU — `19` migrations on `v8`).
- **Tier & Slack-Aware Iteration Packing**: Fast jobs run pure fast steps (`BATCH_FILL=0`, `FAST_FILL_TO=0`, `BATCH_GAP=0`) so fast slowdown stays low (`0.517` mean p95). Waiting batch jobs run longest-remaining-steps first (LRSF) while every job has `> 120 s` deadline slack, switching strictly to earliest-deadline first (EDF) below `120 s`.

### Packed Multi-LoRA Training Engine (`model.py`, `engine.py`)
- **Fused Base Projections & Compiled Leaf Ops**: Each worker loads one frozen **fp16** `Qwen/Qwen3-0.6B` copy and fuses `q/k/v` → `qkv_proj` and `gate/up` → `gate_up_proj` (`7 → 4` base GEMMs per layer). Pure-tensor RMSNorm, QK-norm+RoPE, and SwiGLU ops are compiled with `torch.compile(dynamic=True)` on CUDA with zero Python objects inside compiled graphs.
- **Length-Bucketed Micro-Batch Packing**: Every iteration selects steps up to `ITER_TOKENS = 4096`, buckets examples into 128-token length bins before slicing to `MB_TOKENS = 4096` / `MB_PAD = 8192`, then sorts rows by adapter slot inside each micro-batch so each adapter owns one contiguous `[s, e)` token slice and base linears run zero-padding GEMMs. Attention temporarily scatters only `[T]` → `[B, L]` for causal SDPA (`repeat_interleave` GQA on T4).
- **Hybrid Multi-LoRA Dispatch**:
  - **Contiguous parameter slabs**: Adapter weights are packed per target into `[n_layers, ...]` fp32 tensors (`≤ 14` optimizer tensors per adapter instead of `392`), preserving exact PEFT `(li, target)` Kaiming-uniform init order.
  - **Short-segment batched `torch.bmm` (`≥ 4` adapters, `avg_seg_len ≤ 384`, e.g. `Tiny`)**: `_TileGroup` (`LORA_TILE_MAX=512`, keeping each `Tiny` adapter in 1 tile with zero `tile_seg` gather backward) runs stacked `bmm` with fused QKV/GateUp `A-bmm`, supporting mixed ranks (`4..64`) and mixed target sets.
  - **Long/few-adapter path (`1–3` adapters, e.g. `Steady` / `Burst`)**: Fuses QKV and GateUp `A` weights via `torch.cat` into a single `F.linear` per segment block with zero tile-copy overhead.
- **Triton In-Place Cross-Entropy (`TritonChunkedCE`, `ce_chunk=1024`)**: Built-in `triton 3.6.0` kernels (`_ce_fwd_lse_kernel` and `_ce_bwd_inplace_kernel`) compute exact fp32 `logsumexp` in forward and in-place fp16 probability gradients directly on `[chunk, 151936]` fp16 logits in backward (`1.83×` CE speedup vs PyTorch fp32 chunked softmax, `0.0` loss/grad delta, with PyTorch `ChunkedCE` fallback on CPU).
- **fp16 Numerical Stability**: Each adapter uses separate fp32 AdamW (`fused=True` on CUDA, betas `(0.9, 0.999)`, eps `1e-8`, wd `0.01`, grad clip `1.0`) with `INIT_SCALE=4096` and `GROWTH_INTERVAL=100` clean steps before doubling (`0` overflows across `5,727` steps).

### Readiness & Offline Serving (`run.sh`, `main.py`, `export.py`)
`run.sh` pins dependency versions, uninstalls the image's `torchao 0.10` (incompatible with current PEFT), snapshots `Qwen/Qwen3-0.6B`, sets `HF_HUB_OFFLINE=1` before starting FastAPI, warms both GPUs across single- and multi-adapter shapes, and only then serves `GET /v1/stats` with `200` (`57 s`).

---

## 3. Isolation & Fresh Training

- **Strict Tensor Isolation**: Adapters never share weights, optimizer states, RNG streams, loss scales, or `GradScaler` counters. Inside packed batches, gradients for slice `[s, e)` flow exclusively into that adapter's slabs (`N0/N1/N2` canary delta `≤ 0.0010`, garbage-neighbour delta `0.00024` vs `0.03` tolerance).
- **Fresh Training & Clean Export**: Every accepted job seeds its own Kaiming init and within-epoch shuffle. Upon completion, `Adapter` slabs are exported as `(adapter_config.json, adapter_model.safetensors)` in a two-file `.tar` and immediately freed from worker memory so repeated identical jobs always retrain from scratch.

---

## 4. Hypothesis Table

Measured across the open-seed 2×T4 harness and `tools/bench.py` (`v5` `1.821` → `v6` `1.926` → `v7` `1.911` → `dev-v12` `1.919` → `v8` **`1.927`**). Both confirmed and rejected hypotheses are kept.

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | A shared step of N adapters beats sequential training on tokens/s per GPU | `tools/bench.py` `shared` & `tiny_shared`, N ∈ {1..24} on T4 | `shared`: `4204` (`N=1`) → `2957` (`N=24`); `tiny_shared`: `1092` (`N=1`) → `2356 tok/s` (`N=8`) | Rejected for large-batch FLOPs (`bs=8`), confirmed for small-batch occupancy (`Tiny`) |
| 2 | Saving per-token `lse` and shrinking `CE_CHUNK` to `256` speeds up PyTorch `ChunkedCE` | `bench.py` `mb` (`v8` `512` vs `v10` `256`) + full stands | `mb=4096` rose `2936 → 3361 tok/s` (`+14.5%`), peak `11.61 → 10.92 GB` | Confirmed |
| 3 | 128-token length-bucketed packing per micro-batch suffices without cross-example packing | Full open-seed stands (`v6`–`v8`) | `186/186` in SLA, Score `1.911–1.927` | Confirmed |
| 4 | Gradient checkpointing enables a larger token budget that outweighs recompute | `bench.py` `mb` with/without `grad_ckpt` | No ckpt `4096`: `3361 tok/s`; ckpt `12288`: `1635 tok/s` (`5.44 GB`) | Rejected |
| 5 | Pure fast iterations (`BATCH_FILL=0`, `FAST_FILL_TO=0`, `BATCH_GAP=0`) minimize `fast_p95` within batch deadlines | Swept `BATCH_FILL ∈ {0..4096}`, `BATCH_GAP ∈ {0..1024}`, `fill=2048` (`1.865`, `tiny p95=2.75`), `FAST_FILL_TO=384` (`tiny p95=0.914`) | `0` kept `mean fast_p95 = 0.517` (`v8`) with batch waits `19–212 s` (< `360 s`) | Confirmed |
| 6 | Splitting the Mixed tail job across both GPUs cuts makespan | Measured Mixed arrival horizon (`334.1 s` last arrival vs `338.7 s` makespan) | Within `1.4%` of theoretical 0 ms arrival floor | Not used |
| 7 | Per-adapter `INIT_SCALE=4096` + `GROWTH_INTERVAL=100` stops overflow retries at baseline loss | Full stands (`stand_quality.py` + `/v1/stats`) | `0` overflows across `5,727` steps (down from `18` at `65536`); mean Δ `−0.0026..+0.0014` | Confirmed |
| 8 | fp16 compute on fp32 contiguous LoRA slabs matches PEFT quality | CPU parity (`< 1e-3` grads) + full 4-scenario GPU validation | Max Δ `+0.0689` (`< 0.10`), scenario mean Δ `≤ +0.0014` (`≤ 0.01`) | Confirmed |
| 9 | `torch.compile(dynamic=True)` on pure-tensor leaf ops beats eager; compiling full/split layers is brittle | `bench.py` `compile` (`44b0f9e` vs `5688ff0`) and `compile_stress` (`ca94d9d` vs `7f37f69`) | Leaf ops warmed in `0.59 s` (`1.11×–1.42×`); `_single_layer` (`B, L` ints) stalled Steady `st-05` (`39/40`); `B, L`-free split took `50.4 s` warmup for `+3%` | Confirmed for leaf ops; rejected for layer compile |
| 10 | Gating tiled `torch.bmm` to short segments (`avg_seg_len <= 384`, `N >= 4`) beats applying it to long segments | `bench.py` `shared` (`v8` ungated vs `v9`/`v10` gated) + full stands | `shared n=4..24` jumped `2529–2812 → 2953–3080 tok/s` (`+17%`); `Burst` wait dropped `267 s → 219 s` | Confirmed |
| 11 | Central pull-queues + idle-GPU work-stealing + `_rr` + LRSF cut GPU imbalance and Burst tail | Full stands (`v5` `1.821` → `v6` `1.926` / `v8` `1.927`) | `19` migrations; GPU busy `805/677 s → 674.4/673.7 s` (`−133.6 s` total vs `v8-dev`) | Confirmed |
| 12 | Raising `MB_TOKENS` and `ITER_TOKENS` to `5120` improves 2-job Steady packing | `bench.py` `mb` + `Steady/Tiny` sweep (`cfg-a-4096` vs `cfg-b-5120`) | `5120` (`13.68 GB`, `0` OOMs) scored Steady `1.653×` vs `1.654×`, Tiny `2.104×` vs `2.107×` | Rejected |
| 13 | Built-in Triton in-place fp16 `TritonChunkedCE` (`ce_chunk=1024`) removes `[chunk, vocab]` fp32 logit traffic | `bench.py` `kernels` (`dev-v11`) + `dev-v12` stand (`99607f3`) | `2048`-tok CE dropped `156.88 → 85.92 ms` (`1.83×`, `0.0` diff, `1.73 GB`); `dev-v12` `1.919`, `fast_p95=0.527` | Confirmed |
| 14 | Fusing QKV/GateUp `A` projections (`torch.cat` + single `F.linear`) speeds up `1–3` adapter batches | `bench.py` `kernels` (`_FusedSingleForward`) + CPU parity test | `N=1 bs=1`: `167.2 → 160.6 ms` (`+4.1%`); `N=2 bs=8`: `1453 → 1418 ms` (`+2.5%`); param diff `0.00e+00` | Confirmed |
| 15 | Asynchronous CPU prep / H2D stream overlap cuts idle GPU bubbles | `bench.py` `profile` across 5 regimes (`dev-v11`) | Host prep was only `0.4–4.8 ms` (`0.2%–0.3%` of step); `98.5%` is GPU compute | Rejected |
| 16 | Unpadded block-diagonal `SDPA` / `flex_attention` or `CUDAGraph` on `N=1` speeds up Hetero & Tiny | `bench.py` `kernels` (`dev-v11`, `dev-v13`) on T4 `sm_75` | `packed_bias` `697 vs 439 ms`; `flex_attention` OOM'd 64 KB SRAM; `CUDAGraph` `bs=2` `+7%` but locked `876 MB` (`bs=1` capture invalidated) | Rejected |
| 17 | Windowed length-grouped epoch batching (Rule 1.4) cuts padding without quality regression | `bench.py` `pack_ab` (`12` jobs evaluated on GPU 1, `dev-v12`) | `len_exact_0.0` cut `pad_ratio` `1.592 → 1.039` and time `109.1 → 84.7 s` (`−22.4%`), **but** Burst 3-job mean Δ rose `+0.00653` (vs `−0.00085` random) | Rejected |
| 18 | Raising `_TileGroup` `SOUP_LORA_TILE_MAX` `128 → 512` removes `tile_seg` gather autograd on Tiny | `bench.py` `v13` (`tiny_n8`, `ba9df7a`) + `v8` stand (`bb869fa`) | `tiny_n8` improved `704.1 → 648.1 ms` (`2,687 → 2,919 tok/s`, `+8.6%`); `v8` reached `1.927`, Tiny `2.132×`, `fast_p95 = 0.517` | Confirmed |

Local CPU verification on the final code (`bb869fa`):
- `HF_HUB_OFFLINE=1 uv run pytest -v`: **23 passed** (`soup-cli` formatting parity, HF Qwen3+PEFT gradient/weight parity for `N=1`, `N=2` fused QKV/GateUp, and `N=4` batched `torch.bmm`, micro-batching & garbage-neighbour isolation, cross-GPU migration roundtrip `< 1e-6`, PEFT tar load, LRSF/EDF/steal/`fast_fill_to` scheduler tests, `SOUP_LEN_JITTER` coverage).

---

## 5. Third-Party Code and Licences

| Code | Use | Licence |
|---|---|---|
| [soup-cli 0.78.0](https://pypi.org/project/soup-cli/) | Reference Alpaca formatting / assistant-only labels (`build_assistant_only_labels`) | Apache-2.0 |
| [Hugging Face transformers](https://github.com/huggingface/transformers) & [tokenizers](https://github.com/huggingface/tokenizers) | Tokenizer loading and chat template application | Apache-2.0 |
| [Hugging Face PEFT](https://github.com/huggingface/peft) & [safetensors](https://github.com/huggingface/safetensors) | Adapter export format (`adapter_config.json`, `adapter_model.safetensors`) | Apache-2.0 |
| [Hugging Face huggingface_hub](https://github.com/huggingface/huggingface_hub) | Pre-readiness offline model snapshot download (`Qwen/Qwen3-0.6B`) | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) / [Triton](https://github.com/triton-lang/triton) | Tensor execution, `torch.compile`, and fused fp16 `ChunkedCE` Triton kernels | BSD-3-Clause / MIT |
| [FastAPI](https://github.com/fastapi/fastapi) / [Uvicorn](https://github.com/encode/uvicorn) | Asynchronous HTTP API serving | MIT / BSD-3-Clause |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Frozen fp16 base model | Apache-2.0 |
| Competition harness (`soup_ref.py`, `stand_*.py`) | Evaluation and scoring only (not packaged inside `solution/`) | As published with the competition brief |

All orchestration, scheduling, work-stealing, multi-LoRA packing engine, Triton CE kernels, and tests in `solution/service/` and `tests/` are original for this submission.

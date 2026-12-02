# Writeup: Cheap Fine-Tuning of Many LoRAs on One Model

## Result

Open-seed harness on Kaggle 2×T4. Verified across `service-v6` (`5afe9ce`, **1.926**, `tiebreak_fast_p95 = 0.546`, ready in `54 s`) and `dev-v10` (`7f37f69`, **1.912**, `tiebreak_fast_p95 = 0.541`, `−81 s` GPU busy time, `49/51` GPU balance, `10.92 GB` peak VRAM, `219 s` Burst batch wait); promoted tidy cleanup as `soup-multi-lora-service` v7.

Latest verified full-stand table (`dev-v10` config promoted into v7; `service-v6` scored `1.926` with `Burst` batch wait `267 s` and `11.61 GB` peak VRAM):

**Score 1.912** (`service-v6`: **1.926**; pass threshold 1.2). API, quality, and isolation all passed. 186/186 jobs finished on time. Zero overflows across 5,721 optimizer steps, zero OOMs (`max_mem_gb = 10.92 GB`), and no round-2 isolation repeat finished suspiciously fast.

- Steady: 40/40, **1.645×** (`v6`: 1.642×), fast p50/p95 0.40/0.48, batch max wait 19 s, mean/max loss shift −0.0026/0.0135
- Burst: 56/56, **3.165×** (`v6`: 3.167×), fast p50/p95 0.39/0.42, batch max wait **219 s** (`v6`: 267 s), mean/max loss shift +0.0002/0.0169
- Mixed (hetero): 30/30, **1.240×** (`v6`: 1.240×), fast p50/p95 0.48/0.60, batch max wait 84 s, mean/max loss shift +0.0003/0.0460
- Tiny: 60/60, **2.072×** (`v6`: 2.131×), fast p50/p95 0.63/0.66, batch max wait 51 s, mean/max loss shift +0.0016/0.0693

## How the service works

Users post fine-tuning jobs to `POST /v1/jobs`. The main process validates the body, assigns a fresh `job_id` and a secret token, and tokenizes examples across a 4-thread pool using the exact Alpaca → Qwen3 chat-template path of `soup-cli==0.78.0` (`format_to_messages` + `build_assistant_only_labels`).

Prepared jobs enter central coordinator queues (`pending_fast` and `pending_batch`) rather than being statically pinned to a GPU at arrival:
- **On-demand pull dispatch & work-stealing**: Fast jobs dispatch immediately to the worker with the fewest fast tokens using round-robin tie-breaking (`_rr`, balancing GPU 0/1 busy time to `689 s / 711 s`). Batch jobs are pulled on demand up to `DISPATCH_CAP=6144` per-step tokens so neither GPU hoards unstarted work behind fast preemption. If one GPU goes idle while the peer holds ≥ 2 active jobs (including a paused batch job), a steal request migrates one batch job (`JobRun` + fp32 weights + AdamW state) to the idle GPU (`18–20` live migrations during a full stand).
- **Tier & slack-aware scheduling**: Fast jobs run in pure fast iterations (`BATCH_FILL=0`, `FAST_FILL_TO=0`, `BATCH_GAP=0`) so fast p95 stays low (`0.541` mean). Batch jobs run most-remaining-steps first while every waiting batch job has > 120 s until its 360 s deadline, and switch strictly to earliest-deadline first below 120 s.

Each worker keeps one frozen **fp16** copy of `Qwen/Qwen3-0.6B` with fused `qkv_proj` and `gate_up_proj` base weights. An iteration takes the next optimizer step of every selected job up to `ITER_TOKENS = MB_TOKENS = 4096` tokens, buckets rows by 128-token length bins before micro-batch slicing (then sorts each micro-batch by adapter slot), and runs a shared forward/backward:

- Tokens of all rows are concatenated; rows of one adapter are contiguous per micro-batch, so every base linear runs without padding.
- Pure-tensor norm, QK-norm+RoPE, and SwiGLU ops are compiled with `torch.compile(dynamic=True)` on CUDA (zero Python `Adapter` objects inside compiled regions, so zero graph breaks or adapter-count recompilations).
- Each target linear adds `(α/r) · B(A x)` using fp16-cast slices of contiguous per-target `[n_layers, ...]` fp32 parameter slabs (`<= 14` optimizer tensors per adapter instead of 392). When `>= 4` adapters share short segments (`avg_seg_len <= 384`, e.g. Tiny), precomputed `_TileGroup` chunks run batched `torch.bmm` with fused QKV/GateUp `A-bmm`; long-segment multi-adapter batches (Steady/Burst) use zero-copy direct `F.linear` slices.
- Attention scatters into a right-padded `[B, L]` tensor and uses causal SDPA (memory-efficient kernel on T4).
- Cross-entropy is computed only at answer-token positions via `ChunkedCE` (`ce_chunk=256`), saving per-token `logsumexp` from forward so backward computes `exp(z - lse)` in place without materializing full `[N, vocab]` softmax buffers.
- Per-adapter fp32 AdamW (betas 0.9/0.999, eps 1e-8, weight decay 0.01, clip 1.0) with `INIT_SCALE=4096` and `GROWTH_INTERVAL=100` clean steps before doubling: zero overflows occurred across the full stand.

Finished adapters are exported as PEFT `adapter_config.json` + `adapter_model.safetensors` as a two-file tar. Status and adapter endpoints require the job's own Bearer token; anything else returns 404.

`bash run.sh` pins dependency versions, uninstalls the image's `torchao 0.10` (it breaks PEFT), downloads the full base snapshot, warms both workers (including multi-adapter `bmm` and compiled kernels), and only then answers `GET /v1/stats` with 200. After readiness the service does not use the network.

## Isolation

Adapters never share parameters, optimizer state, RNG or loss scale. Example order and Kaiming-uniform init of A are seeded per job. Gradients of one adapter only flow into that adapter's A/B slabs. Fresh training every time: completed adapters are deleted from the worker; a repeated job is trained from scratch.

## Hypothesis table

Full open-seed harness on 2×T4 across our dev/service progression (`b06c825` v5 `1.821`, `5afe9ce` v6 `1.926`, `7f37f69` dev-v10 `1.912`). Rejected hypotheses stay.

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | A shared step of N adapters beats sequential training on tokens/s per GPU | `tools/bench.py` section `shared` and `tiny_shared`, N ∈ {1..24} on one T4 | `shared`: 4204 tok/s (N=1) → 2957 (N=24); `tiny_shared`: 1092 (N=1) → 2356 (N=8) | Rejected for large-batch FLOPs (`bs=8`), confirmed for small-batch occupancy (`Tiny`) and keeping GPUs saturated |
| 2 | Saving per-token `lse` and shrinking `CE_CHUNK` to `256` cuts peak VRAM and speeds up `ChunkedCE` | `bench.py` section `mb` (`ce_chunk=512` in v8 vs `256` in v10) + full stands | `mb=4096` rose `2936 → 3361 tok/s` (`+14.5%`), peak `11.61 → 10.92 GB` in full stand | Confirmed |
| 3 | Length-bucketed packing is enough; true cross-example packing is not needed to pass | Full open-seed harness with 128-token length buckets and no cross-example packing | Score 1.912–1.926, 186/186 on time | Confirmed |
| 4 | Gradient checkpointing allows a larger token budget that outweighs recompute | `bench.py` section `mb` with/without ckpt | No ckpt 4096: `3361 tok/s`; ckpt 12288: `1635 tok/s`, peak `5.44 GB` | Rejected: checkpointing is slower |
| 5 | Keeping fast iterations free of batch tokens (`BATCH_FILL=0`, `FAST_FILL_TO=0`, `BATCH_GAP=0`) keeps `fast_p95` low without missing batch deadlines | Swept `BATCH_FILL ∈ {0..4096}`, `BATCH_GAP ∈ {0..1024}`, full stand `fill=2048` (`1.865`, `tiny p95=2.75`), and `FAST_FILL_TO=384` (`tiny p95=0.914`) | Pure fast (`0`) kept `mean fast_p95=0.541` (`v10`) while batch max waits stayed 19–219 s (< 360 s) | Confirmed (`fill > 0`, `gap > 0`, and `fast_fill_to=384` all rejected due to fast-p95 inflation) |
| 6 | Splitting the Mixed tail job across both GPUs cuts makespan | Not run; Mixed makespan is 338.7–339.0 s vs 334.05 s last arrival | Within 1.5% of the arrival floor | Not used: gain too small to risk quality gate |
| 7 | Per-adapter loss scaling with `INIT_SCALE=4096` and `GROWTH_INTERVAL=100` eliminates overflow retries while matching baseline quality | Full harness (`stand_quality.py`) and worker counters | `0` overflows across 5,721 steps (down from 18 in Steady+Tiny at `65536`); mean Δ ~0.000, max +0.0693 | Confirmed |
| 8 | fp16 compute for the LoRA path (fp32 contiguous parameter slabs) matches PEFT quality | CPU parity test (`< 1e-3` grads) + full 4-scenario GPU losses | Mean Δ −0.0026 / +0.0002 / +0.0003 / +0.0016; max +0.0693 (< 0.10 cap) | Confirmed |
| 9 | `torch.compile(dynamic=True)` on pure-tensor leaf ops (RMSNorm, QK-norm+RoPE, SwiGLU) beats eager without recompiling; compiling larger blocks is too fragile/slow | `bench.py` `compile` (`44b0f9e` vs `5688ff0`) and `compile_stress` (`ca94d9d` vs `7f37f69`) | Leaf ops warmed up in 0.59 s with `1.11×–1.42×` speedup; `fwd.hidden` thrashed at `n=8`; `_single_layer` (`B, L` ints) stalled Steady `st-05` (`39/40`); `B, L`-free split took `50.4 s` warmup for `+3%` | Confirmed for pure-tensor leaf ops; rejected for full/split layer compilation |
| 10 | Gating tiled `torch.bmm` on short segments (`avg_seg_len <= 384`, `N >= 4`) beats applying it to long segments | `bench.py` `shared` (`v8` ungated vs `v9`/`v10` gated) + full stands | `shared n=4..24` jumped `2529–2812 → 2953–3080 tok/s` (`+17%`); `Burst` batch wait dropped `267 s → 219 s` | Confirmed |
| 11 | Central pull-queue dispatch + idle-GPU work-stealing + round-robin tie-break (`_rr`) + LRSF batch order balance both GPUs and cut tails | Full 4-scenario stands (`v5` `1.821` → `v6` `1.926` / `v10` `1.912`) | 18–20 live migrations; GPU busy time balanced `805/677 s → 689/711 s` (`−81 s` total) | Confirmed |
| 12 | Raising `MB_TOKENS` and `ITER_TOKENS` to `5120` (made feasible by `ce_chunk=256`) improves 2-job Steady packing | `bench.py` `mb` + `Steady/Tiny` sweep (`cfg-a-4096` vs `cfg-b-5120` in `local/dev-v10/`) | `5120` ran with `0` OOMs (`13.68 GB`), but Steady (`1.653×` vs `1.654×`) and Tiny (`2.104×` vs `2.107×`) did not beat `4096` | Rejected: `4096` stays optimal |

Local CPU checks run on the final cleaned tree:
- `HF_HUB_OFFLINE=1 uv run pytest -v`: 22 passed in `26.32s` (formatting parity with `soup_cli`, HF Qwen3+PEFT parity for `N=1`, `N=2`, and `N=4` batched `torch.bmm` LoRA, micro-batching and garbage-neighbour isolation, cross-GPU migration roundtrip `< 1e-6`, PEFT tar load, LRSF/EDF/steal/`fast_fill_to` scheduler tests).

## Third-party code and licences

| Code | Use | Licence |
|---|---|---|
| [soup-cli 0.78.0](https://pypi.org/project/soup-cli/) | Reference formatting / loss mask; harness evaluation | Apache-2.0 |
| [Hugging Face transformers](https://github.com/huggingface/transformers) | Tokenizer, PEFT load path for quality checks | Apache-2.0 |
| [Hugging Face PEFT](https://github.com/huggingface/peft) | Adapter export schema, `PeftModel.from_pretrained` | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) | Training and TorchInductor compilation | BSD-style |
| [FastAPI](https://github.com/fastapi/fastapi) / [Uvicorn](https://github.com/encode/uvicorn) | HTTP API | MIT |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Frozen base | Apache-2.0 |
| Competition harness (`soup_ref.py`, `stand_*.py`) | Scoring only, not part of the service | As published with the brief |

The multi-LoRA engine, scheduler, workers and API in `solution/service/` are original for this submission.

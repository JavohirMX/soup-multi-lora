# Writeup: Cheap Fine-Tuning of Many LoRAs on One Model

## Result

Open-seed harness on Kaggle 2×T4. Verified across `service-v6` (`5afe9ce`, **1.926**, `tiebreak_fast_p95 = 0.546`, ready in `54 s`), `service-v7` (`b090cf9`, **1.911**, `tiebreak_fast_p95 = 0.543`, ready in `57 s`), and `dev-v12` (`99607f3`, **1.919**, **`tiebreak_fast_p95 = 0.527`**, ready in **`26 s`**, **`1,377.1 s`** GPU busy balanced **`49.9% / 50.1%`**, `213 s` Burst wait), plus `dev-v13` `SOUP_LORA_TILE_MAX=512` (`+8.6%` on `tiny_n8`) promoted into `soup-multi-lora-service` **v8**.

Latest verified full-stand table (`dev-v12` config with `TritonChunkedCE(1024)` + fused `N<=3` QKV/GateUp LoRA; `v8` adds `SOUP_LORA_TILE_MAX=512`):

**Score 1.919** (`service-v6`: **1.926**, `service-v7`: **1.911**; pass threshold 1.2). API, quality, and isolation all passed. 186/186 jobs finished on time (`95%+` of the `2.0088` open-seed 0 ms arrival-schedule ceiling). Zero overflows across 5,726 optimizer steps, zero OOMs (`max_mem_gb = 11.17 GB`), and no round-2 isolation repeat finished suspiciously fast.

- Steady: 40/40, **1.643×** (`240.7 s` vs `222.5 s` arrival end), fast p50/p95 **0.38/0.48**, batch max wait 21 s, mean/max loss shift −0.0027/0.0141
- Burst: 56/56, **3.165×** (`277.2 s` vs `275.0 s` arrival end, 99.2% of arrival ceiling), fast p50/p95 **0.40/0.43**, batch max wait **213 s** (`v6`: 267 s), mean/max loss shift +0.0002/0.0169
- Mixed (hetero): 30/30, **1.240×** (`338.7 s` vs `334.1 s` arrival end, 98.5% of arrival ceiling), fast p50/p95 **0.49/0.57**, batch max wait **78 s**, mean/max loss shift +0.0001/0.0454
- Tiny: 60/60, **2.103×** (`169.6 s` vs `156.2 s` arrival end), fast p50/p95 0.61/0.64, batch max wait 46 s, mean/max loss shift +0.0014/0.0687

## How the service works

Users post fine-tuning jobs to `POST /v1/jobs`. The main process validates the body, assigns a fresh `job_id` and a secret token, and tokenizes examples across a 4-thread pool using the exact Alpaca → Qwen3 chat-template path of `soup-cli==0.78.0` (`format_to_messages` + `build_assistant_only_labels`).

Prepared jobs enter central coordinator queues (`pending_fast` and `pending_batch`) rather than being statically pinned to a GPU at arrival:
- **On-demand pull dispatch & work-stealing**: Fast jobs dispatch immediately to the worker with the fewest fast tokens using round-robin tie-breaking (`_rr`, balancing GPU 0/1 busy time to `689 s / 711 s`). Batch jobs are pulled on demand up to `DISPATCH_CAP=6144` per-step tokens so neither GPU hoards unstarted work behind fast preemption. If one GPU goes idle while the peer holds ≥ 2 active jobs (including a paused batch job), a steal request migrates one batch job (`JobRun` + fp32 weights + AdamW state) to the idle GPU (`18–20` live migrations during a full stand).
- **Tier & slack-aware scheduling**: Fast jobs run in pure fast iterations (`BATCH_FILL=0`, `FAST_FILL_TO=0`, `BATCH_GAP=0`) so fast p95 stays low (`0.541` mean). Batch jobs run most-remaining-steps first while every waiting batch job has > 120 s until its 360 s deadline, and switch strictly to earliest-deadline first below 120 s.

Each worker keeps one frozen **fp16** copy of `Qwen/Qwen3-0.6B` with fused `qkv_proj` and `gate_up_proj` base weights. An iteration takes the next optimizer step of every selected job up to `ITER_TOKENS = MB_TOKENS = 4096` tokens, buckets rows by 128-token length bins before micro-batch slicing (then sorts each micro-batch by adapter slot), and runs a shared forward/backward:

- Tokens of all rows are concatenated; rows of one adapter are contiguous per micro-batch, so every base linear runs without padding.
- Pure-tensor norm, QK-norm+RoPE, and SwiGLU ops are compiled with `torch.compile(dynamic=True)` on CUDA (zero Python `Adapter` objects inside compiled regions, so zero graph breaks or adapter-count recompilations).
- Each target linear adds `(α/r) · B(A x)` using fp16-cast slices of contiguous per-target `[n_layers, ...]` fp32 parameter slabs (`<= 14` optimizer tensors per adapter instead of 392). When `>= 4` adapters share short segments (`avg_seg_len <= 384`, e.g. Tiny), precomputed `_TileGroup` chunks (`tile_max=512`, fitting each adapter in 1 tile with zero `tile_seg` gather backward) run batched `torch.bmm` with fused QKV/GateUp `A-bmm`; `1–3` adapter batches (Steady/Burst) fuse QKV/GateUp `A` weights via `torch.cat` into a single `F.linear` per block.
- Attention scatters into a right-padded `[B, L]` tensor and uses causal SDPA (`repeat_interleave` GQA on T4).
- Cross-entropy is computed only at answer-token positions via `TritonChunkedCE` (`ce_chunk=1024` on CUDA fp16, PyTorch `ChunkedCE` fallback): built-in Triton kernels compute online `logsumexp` in forward and in-place fp16 probability gradients in backward without allocating `[chunk, vocab]` fp32 buffers (`1.83×` CE speedup).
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
| 13 | Built-in Triton in-place fp16 `TritonChunkedCE` (`ce_chunk=1024`) eliminates `[chunk, vocab]` fp32 logits HBM traffic | `bench.py` `kernels` (`dev-v11`) + `dev-v12` stand (`99607f3`) | `2048`-tok CE dropped `156.88 → 85.92 ms` (`1.83×`, `0.0` loss/grad diff, `1.73 GB`); full stand `1.919`, `fast_p95=0.527` | Confirmed |
| 14 | Fusing QKV/GateUp `A` projections for `1–3` adapters speeds up `Steady`/`Burst`/`N=1` | `bench.py` `kernels` (`_FusedSingleForward`) + CPU parity test | `N=1 bs=1`: `167.2 → 160.6 ms` (`+4.1%`); `N=2 bs=8`: `1453 → 1418 ms` (`+2.5%`); param diff `0.00e+00` | Confirmed |
| 15 | Asynchronous CPU prep / H2D stream overlap reduces idle GPU gaps | `bench.py` `profile` across 5 regimes (`dev-v11`) | `prep_ms` (`Batch` + H2D) was only `0.4–4.8 ms` (`0.2%–0.3%` of iter); `98.5%` is GPU compute | Rejected: gain too small |
| 16 | Unpadded block-diagonal `SDPA` / `flex_attention` or `CUDAGraph` on `N=1` speeds up Hetero & Tiny | `bench.py` `kernels` (`dev-v11`, `dev-v13`) on T4 `sm_75` | `packed_bias` `697 vs 439 ms`; `flex_attention` OOM'd 64 KB SRAM; `CUDAGraph` `bs=2` `+7%` but reserved `876 MB` (`bs=1` capture invalidated) | Rejected |
| 17 | Windowed length-grouped epoch batching (Rule 1.4) cuts padding while keeping validation loss parity | `bench.py` `pack_ab` (`12` jobs evaluated on GPU 1, `dev-v12`) | `len_exact_0.0` cut `pad_ratio` `1.592 → 1.039` and time `109.1 → 84.7 s` (`−22.4%`), **but** Burst 3-job mean Δ rose `+0.00653` (vs `−0.00085` random) | Rejected default (`−1.0`) to protect `0.01` quality gate |
| 18 | Raising `_TileGroup` `SOUP_LORA_TILE_MAX` `128 → 512` eliminates per-layer `tile_seg` gather autograd on Tiny | `bench.py` `v13` (`tiny_n8`, `ba9df7a`) | `704.1 ms` (`2,687 tok/s`) → **`648.1 ms`** (`2,919 tok/s`, **`+8.6%`**) | Confirmed |

Local CPU checks run on the final cleaned tree:
- `HF_HUB_OFFLINE=1 uv run pytest -v`: 23 passed (formatting parity with `soup_cli`, HF Qwen3+PEFT parity for `N=1`, `N=2` fused QKV/GateUp, and `N=4` batched `torch.bmm` LoRA, micro-batching and garbage-neighbour isolation, cross-GPU migration roundtrip `< 1e-6`, PEFT tar load, LRSF/EDF/steal/`fast_fill_to` scheduler tests, `SOUP_LEN_JITTER` step coverage).

## Third-party code and licences

| Code | Use | Licence |
|---|---|---|
| [soup-cli 0.78.0](https://pypi.org/project/soup-cli/) | Reference formatting / loss mask; harness evaluation | Apache-2.0 |
| [Hugging Face transformers](https://github.com/huggingface/transformers) | Tokenizer, PEFT load path for quality checks | Apache-2.0 |
| [Hugging Face PEFT](https://github.com/huggingface/peft) | Adapter export schema, `PeftModel.from_pretrained` | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) / [Triton](https://github.com/triton-lang/triton) | Training, TorchInductor compilation, fused fp16 `ChunkedCE` kernels | BSD-style / MIT |
| [FastAPI](https://github.com/fastapi/fastapi) / [Uvicorn](https://github.com/encode/uvicorn) | HTTP API | MIT |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Frozen base | Apache-2.0 |
| Competition harness (`soup_ref.py`, `stand_*.py`) | Scoring only, not part of the service | As published with the brief |

The multi-LoRA engine, scheduler, workers and API in `solution/service/` are original for this submission.

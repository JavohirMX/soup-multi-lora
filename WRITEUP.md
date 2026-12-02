# Writeup: Cheap Fine-Tuning of Many LoRAs on One Model

## Result

Open-seed harness on Kaggle 2×T4, solution commit `5688ff0` (validated on `soup-multi-lora-dev` v8; promoted to `soup-multi-lora-service`). Ready in 40 s.

**Score 1.928** (pass threshold 1.2). API, quality, and isolation all passed. 186/186 jobs finished on time. Tie-break mean fast p95 is **0.535**. Zero overflows across 5,724 optimizer steps, zero OOMs (`max_mem_gb = 11.61 GB`), and no round-2 isolation repeat finished suspiciously fast.

- Steady: 40/40, **1.654×** the baseline, fast p50/p95 0.39/0.49, batch max wait 21 s, mean/max loss shift −0.0026/0.0134
- Burst: 56/56, **3.165×**, fast p50/p95 0.41/0.47, batch max wait 258 s, mean/max loss shift +0.0002/0.0169
- Mixed (hetero): 30/30, **1.241×**, fast p50/p95 0.49/0.56, batch max wait 73 s, mean/max loss shift +0.0002/0.0456
- Tiny: 60/60, **2.124×**, fast p50/p95 0.56/0.62, batch max wait 44 s, mean/max loss shift +0.0014/0.0685

Burst and Mixed both finish within 2.1–4.7 s of their last job arrival (`275.0 s` and `334.05 s`), approaching the physical arrival-time ceiling on the open seed.

## How the service works

Users post fine-tuning jobs to `POST /v1/jobs`. The main process validates the body, assigns a fresh `job_id` and a secret token, and tokenizes examples across a 4-thread pool using the exact Alpaca → Qwen3 chat-template path of `soup-cli==0.78.0` (`format_to_messages` + `build_assistant_only_labels`).

Prepared jobs enter central coordinator queues (`pending_fast` and `pending_batch`) rather than being statically pinned to a GPU at arrival:
- **On-demand pull dispatch & work-stealing**: Fast jobs dispatch immediately to the worker with the fewest fast tokens. Batch jobs are pulled on demand up to `DISPATCH_CAP=6144` per-step tokens so neither GPU hoards unstarted work behind fast preemption. If one GPU goes idle while the peer holds ≥ 2 active jobs (including a paused batch job), a steal request migrates one batch job (`JobRun` + fp32 weights + AdamW state) to the idle GPU (`20` live migrations during the full stand).
- **Tier & slack-aware scheduling**: Fast jobs run in pure fast iterations (`BATCH_FILL=0`, `BATCH_GAP=0`) so fast p95 stays low (`0.535` mean). Batch jobs run most-remaining-steps first while every waiting batch job has > 120 s until its 360 s deadline, and switch strictly to earliest-deadline first below 120 s.

Each worker keeps one frozen **fp16** copy of `Qwen/Qwen3-0.6B` with fused `qkv_proj` and `gate_up_proj` base weights. An iteration takes the next optimizer step of every selected job up to `ITER_TOKENS = MB_TOKENS = 4096` tokens, buckets rows by 128-token length bins before micro-batch slicing (then sorts each micro-batch by adapter slot), and runs a shared forward/backward:

- Tokens of all rows are concatenated; rows of one adapter are contiguous per micro-batch, so every base linear runs without padding.
- Pure-tensor norm, QK-norm+RoPE, and SwiGLU ops are compiled with `torch.compile(dynamic=True)` on CUDA (zero Python `Adapter` objects inside compiled regions, so zero graph breaks or adapter-count recompilations).
- Each target linear adds `(α/r) · B(A x)` using fp16-cast slices of contiguous per-target `[n_layers, ...]` fp32 parameter slabs (`<= 14` optimizer tensors per adapter instead of 392). When `>= 3` adapters share a micro-batch, precomputed `_TileGroup` chunks run batched `torch.bmm`.
- Attention scatters into a right-padded `[B, L]` tensor and uses causal SDPA (memory-efficient kernel on T4).
- Cross-entropy is computed only at answer-token positions via `ChunkedCE` (`ce_chunk=512`), saving per-token `logsumexp` from forward so backward computes `exp(z - lse)` in place without materializing full `[N, vocab]` softmax buffers.
- Per-adapter fp32 AdamW (betas 0.9/0.999, eps 1e-8, weight decay 0.01, clip 1.0) with `INIT_SCALE=4096` and `GROWTH_INTERVAL=100` clean steps before doubling: zero overflows occurred across the full stand.

Finished adapters are exported as PEFT `adapter_config.json` + `adapter_model.safetensors` as a two-file tar. Status and adapter endpoints require the job's own Bearer token; anything else returns 404.

`bash run.sh` pins dependency versions, uninstalls the image's `torchao 0.10` (it breaks PEFT), downloads the full base snapshot, warms both workers (including multi-adapter `bmm` and compiled kernels), and only then answers `GET /v1/stats` with 200. After readiness the service does not use the network.

## Isolation

Adapters never share parameters, optimizer state, RNG or loss scale. Example order and Kaiming-uniform init of A are seeded per job. Gradients of one adapter only flow into that adapter's A/B slabs. Fresh training every time: completed adapters are deleted from the worker; a repeated job is trained from scratch.

## Hypothesis table

Full open-seed harness on 2×T4 (`v5` baseline at `b06c825`, `1.821`; promoted service at `5688ff0`, `1.928`; `bench.py` numbers from `local/dev-v8/bench.json` and earlier dev runs).

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | A shared step of N adapters beats sequential training on tokens/s per GPU | `tools/bench.py` section `shared`, N ∈ {1,2,4,8,16,24} on one T4, then the full harness | 2951 tok/s at N=1, 2571 tok/s at N=24 (v5); `tiny_shared` 1092→2356 tok/s at N=1→8 (`5688ff0`) | Rejected for large-batch FLOPs (`bs=8`), confirmed for small-batch occupancy (`Tiny`) and keeping model/GPUs busy |
| 2 | Saving per-token `lse` and chunking `lm_head` CE (`ce_chunk=512`) cuts peak VRAM vs larger chunks and softmax allocations | `bench.py` section `mb` (`3072..6144`) + full harness on 2×T4 | `mb_tokens=4096` ran at 12.16 GB (`0` OOMs; `max_mem_gb=11.61` in full stand); `5120` OOMed once | Confirmed for raising safe `MB_TOKENS` from 3072 to 4096 |
| 3 | Length-bucketed packing is enough; true cross-example packing is not needed to pass | Full open-seed harness with 128-token length buckets and no cross-example packing | Score 1.928, 186/186 on time | Confirmed |
| 4 | Gradient checkpointing allows a larger token budget that outweighs recompute | `bench.py` section `mb` with/without ckpt (`311e4e3`) | No ckpt 3072: 2600 tok/s; ckpt 12288: 1874 tok/s, peak 5.3 GB | Rejected: checkpointing is slower |
| 5 | Keeping fast iterations free of batch tokens (`BATCH_FILL=0`, `BATCH_GAP=0`) keeps `fast_p95` low without missing batch deadlines | Swept `SOUP_BATCH_FILL ∈ {0,1024,2048,4096}` (`local/sweep-fill/`) and `SOUP_BATCH_GAP ∈ {0,512,1024}` (`local/sweep-gap/`), plus full stand at `fill=2048` (`1.865`, `tiny p95=2.75`) | `fill=0, gap=0` kept `mean fast_p95=0.535` (vs `1.823` at `fill=2048` and `1.84` at `gap=1024`) while batch max waits stayed 21–258 s (< 360 s) | Confirmed (`fill > 0` / `gap > 0` rejected due to fast-p95 inflation near 3× deadline) |
| 6 | Splitting the Mixed tail job across both GPUs cuts makespan | Not run; Mixed makespan at `5688ff0` is 338.7 s vs 334.05 s last arrival | Within 1.4% of the arrival floor | Not used: gain too small to risk quality gate |
| 7 | Per-adapter loss scaling with `INIT_SCALE=4096` and `GROWTH_INTERVAL=100` eliminates overflow retries while matching baseline quality | Full harness (`stand_quality.py`) and worker counters (`5688ff0`) | `0` overflows across 5,724 steps (down from 18 in Steady+Tiny at `65536`); mean Δ −0.0026 / +0.0002 / +0.0002 / +0.0014; max +0.0685 | Confirmed |
| 8 | fp16 compute for the LoRA path (fp32 contiguous parameter slabs) matches PEFT quality | CPU parity test (`< 1e-3` grads) + full 4-scenario GPU losses | Mean Δ ~0.000, worst adapter +0.0685 (< 0.10 cap) | Confirmed |
| 9 | `torch.compile(dynamic=True)` on pure-tensor base ops (RMSNorm, QK-norm+RoPE, SwiGLU) speeds up T4 without recompilation thrashing | `bench.py` section `compile`: `fwd.hidden` (`44b0f9e`) vs pure-tensor leaf ops (`5688ff0`) | Compiling `fwd.hidden` took 233–482 s warmup and thrashed at `n=8` (`261 tok/s`); compiling pure-tensor leaf ops warmed up in 0.7–21.9 s and gave `1.11×–1.31×` across `n=1..24` (`n=1`: `2829→3705 tok/s`) | Confirmed for pure-tensor leaf ops; rejected for full `fwd.hidden` |
| 10 | Contiguous `[n_layers, ...]` adapter slabs + tiled `torch.bmm` reduce Python/kernel overhead | `bench.py` (`latency`, `shared`) + full harness (`5688ff0`) | `latency bs=8` `3025→4202 tok/s`, `bs=16` `3476→5279 tok/s`; `shared` at `n>=4` dropped to `2529–2812 tok/s` due to `_TileGroup` copies on long segments | Confirmed for slabs & `Tiny`; `_TileGroup` on long segments needs gating |
| 11 | Central pull-queue dispatch + idle-GPU work-stealing + LRSF batch order reduce tail finish gaps vs static placement | Full 4-scenario stand (`5688ff0` vs `b06c825`) | Score `1.821 → 1.928`, 20 live migrations, Steady `1.575→1.654`, Burst `2.964→3.165`, Hetero `1.208→1.241`, Tiny `1.952→2.124` | Confirmed |

Local CPU checks run on `5688ff0`:
- `HF_HUB_OFFLINE=1 uv run pytest -v`: 20 passed (formatting parity with `soup_cli`, HF Qwen3+PEFT parity for both direct and `N=4` batched `torch.bmm` LoRA, micro-batching and garbage-neighbour isolation, cross-GPU migration roundtrip `< 1e-6`, PEFT tar load, LRSF/EDF/steal scheduler tests).
- 2-worker HTTP quick smoke test (`stand_drive.py --quick`, `stand_quality.py --quick`): API checks and all 4 quick scenarios passed (`15/15` jobs done, quality pass).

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

# Writeup: Cheap Fine-Tuning of Many LoRAs on One Model

## How the service works

Users post fine-tuning jobs to `POST /v1/jobs`. The main process validates the body, assigns a fresh `job_id` and a
secret token, and formats every example with the same Alpaca → Qwen3 chat-template path as `soup-cli==0.78.0`
(`format_to_messages` + `build_assistant_only_labels`). The job is then placed on the GPU worker with the least
remaining work.

Each worker keeps one frozen **fp16** copy of `Qwen/Qwen3-0.6B`. An iteration of the engine takes the next optimizer
step of every selected job (fast first, then earliest deadline, up to a token budget), packs their rows into
micro-batches and runs a shared forward/backward:

- Tokens of all rows are concatenated; rows of one adapter are contiguous, so every linear layer (base + LoRA) runs
  without padding.
- Attention scatters into a right-padded `[B, L]` tensor and uses causal SDPA. Padding at the end of a row is never
  attended by that row's real tokens, so no padding mask is required (FlashAttention 2 is unavailable on T4).
- Each target linear is `y = W x + (α/r) · B(A x)` over that adapter's token range. A and B live in fp32; the forward
  casts them to fp16.
- Cross-entropy is computed only at answer-token positions: the `lm_head` never materialises a full `[T, vocab]`
  tensor. Each token's contribution is weighted by `loss_scale / N_answer_tokens(step)`, so a step split into
  micro-batches has the same loss and gradient as one large batch (confirmed by the organizers for §1.4).
- Per-adapter AdamW (betas 0.9/0.999, eps 1e-8, weight decay 0.01, clip 1.0) with a per-adapter loss scale: an
  overflow retries only that adapter at half the scale, so one user's NaNs never touch a neighbour.

Finished adapters are exported as PEFT `adapter_config.json` + `adapter_model.safetensors` and served as a two-file
tar. Status and adapter endpoints require the job's own Bearer token; anything else returns 404.

`bash run.sh` pins dependency versions, uninstalls the image's `torchao 0.10` (it breaks PEFT), downloads the base
model, warms both workers and only then answers `GET /v1/stats` with 200. After readiness the service does not use the
network.

## Isolation

Adapters never share parameters, optimizer state, RNG or loss scale. Example order and Kaiming-uniform init of A are
seeded per job. Gradients of one adapter only flow into that adapter's A/B. Fresh training every time: completed
adapters are deleted from the worker; a repeated job is trained from scratch.

## Hypothesis table

Partial open-seed run on 2×T4 (commit `311e4e3`): bench, steady, tiny, and isolation. Burst and mixed were not
in that notebook, so the printed score was 0 only because those adapters were missing. Rejected hypotheses stay.

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | A shared step of N adapters beats sequential training on tokens/s per GPU | `tools/bench.py` section `shared`, N ∈ {1,2,4,8,16,24} on one T4 | 2951 tok/s at N=1, 2571 tok/s at N=24; steps/s stayed ~1.0. Steady 1.59× and tiny 2.08× vs baseline came from keeping the model loaded | Rejected as a FLOPs win. Confirmed as an occupancy win |
| 2 | Gathering label positions before `lm_head` cuts peak memory vs full logits | Engine always gathers; peak GB from `bench.py` / worker stats | TBD | TBD |
| 3 | Length-bucketed packing (contiguous per-adapter, length-sorted within a step) is enough; true cross-example packing is not needed for the pass threshold | Open-seed drive metrics vs a sequential baseline of the same engine | TBD (score, GPU-h) | TBD |
| 4 | Gradient checkpointing allows a larger token budget that outweighs recompute | `bench.py` section `mb` with/without ckpt | No ckpt, micro-batch 3072: 2600 tok/s. Ckpt at 12288 tokens: 1874 tok/s, peak 5.3 GB. 6144+ without ckpt OOMs once on a 15 GB T4 | Rejected. Checkpointing fits, and it is slower |
| 5 | Fast-first + EDF keeps fast-job p95 slowdown low without batch jobs missing the 6-minute window | Open-seed steady and tiny (burst not run). Fast and batch shared one iteration | Steady 40/40, p50/p95 0.86/3.79, batch max wait 34 s. Tiny 60/60, p50/p95 1.26/2.98, batch max wait 48 s. One 24-adapter iteration took 23 s | Rejected for p95. On-time held. Follow-up: a fast iteration contains only fast jobs (not yet remeasured) |
| 6 | Splitting the Mixed-scenario tail job across both GPUs cuts makespan | With vs without DP on the last heavy job | TBD | TBD / deferred if score ≥ 1.2 without it |
| 7 | Per-adapter loss scaling with retry matches the baseline quality (mean Δ ≤ 0.01) | `stand_quality.py` on steady and tiny; 8-job probe. 18 overflow retries in the live run | Steady mean/max Δ −0.0027/0.013. Tiny +0.0014/0.068. Probe mean/max +0.0011/0.016 | Confirmed on steady and tiny |
| 8 | fp16 compute for the LoRA path (fp32 masters) matches PEFT quality | CPU parity test + the same open-seed losses | CPU loss/grad within 1e-3. GPU mean Δ −0.0027 (steady) and +0.0014 (tiny) | Confirmed |
| 9 | `torch.compile` on T4 with dynamic shapes is a worthwhile speedup | Bench with/without compile | TBD | TBD |
| 10 | At these job counts, keeping idle adapters on GPU vs offloading to CPU does not matter | Live service, no offload. r16 all-linear ≈ 160 MB with Adam | 112 jobs finished, 0 failures. Peak 14.2 GB was activations; both workers settled at micro-batch 3072 | Confirmed for these job counts |

Local CPU checks already done before any GPU run:

- Formatting parity with `soup_cli` over Dolly samples and `max_len ∈ {128,256,512,1024}`.
- Packed multi-adapter forward/backward matches HF Qwen3 + PEFT (loss and per-tensor gradients).
- Micro-batching and a garbage neighbour leave a job's weights unchanged (relative error &lt; 1e-4).
- Exported tar loads with `PeftModel.from_pretrained`.
- Harness API checks and all four quick scenarios deliver adapters (`stand_drive.py --quick`).

## Third-party code and licences

| Code | Use | Licence |
|---|---|---|
| [soup-cli 0.78.0](https://pypi.org/project/soup-cli/) | Reference formatting / loss mask; harness evaluation | Apache-2.0 |
| [Hugging Face transformers](https://github.com/huggingface/transformers) | Tokenizer, PEFT load path for quality checks | Apache-2.0 |
| [Hugging Face PEFT](https://github.com/huggingface/peft) | Adapter export schema, `PeftModel.from_pretrained` | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) | Training | BSD-style |
| [FastAPI](https://github.com/fastapi/fastapi) / [Uvicorn](https://github.com/encode/uvicorn) | HTTP API | MIT |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Frozen base | Apache-2.0 |
| Competition harness (`soup_ref.py`, `stand_*.py`) | Scoring only, not part of the service | As published with the brief |

The multi-LoRA engine, scheduler, workers and API in `solution/service/` are original for this submission.

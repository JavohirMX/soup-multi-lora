# Writeup: Cheap Fine-Tuning of Many LoRAs on One Model

## Result

Open-seed harness on Kaggle 2×T4, notebook version 5, solution commit `b06c825`. Ready in 19 s.

**Score 1.821** (pass threshold 1.2). API, quality, and isolation all passed. 186/186 jobs finished on time. Tie-break mean fast p95 is 0.694. No round-2 repeat finished suspiciously fast.

- Steady: 40/40, 1.575× the baseline, fast p50/p95 0.52/0.74, batch max wait 32 s, mean/max loss shift −0.0027/0.013
- Burst: 56/56, 2.964×, fast p50/p95 0.53/0.58, batch max wait 296 s, mean/max loss shift +0.0002/0.017
- Mixed: 30/30, 1.208×, fast p50/p95 0.64/0.70, batch max wait 111 s, mean/max loss shift +0.0002/0.045
- Tiny: 60/60, 1.952×, fast p50/p95 0.69/0.76, batch max wait 70 s, mean/max loss shift +0.0014/0.070

The worst single adapter is tiny job `ti-59` at +0.070, under the 0.10 cap. Mixed ended about 347 s after the first arrival; the last job arrives at 334 s, so that scenario is already within about 1% of the earliest possible finish.

## How the service works

Users post fine-tuning jobs to `POST /v1/jobs`. The main process validates the body, assigns a fresh `job_id` and a
secret token, and formats every example with the same Alpaca → Qwen3 chat-template path as `soup-cli==0.78.0`
(`format_to_messages` + `build_assistant_only_labels`). The job is then placed on the GPU worker with the least
remaining work.

Each worker keeps one frozen **fp16** copy of `Qwen/Qwen3-0.6B`. An iteration takes the next optimizer step of
every selected job, up to a token budget, packs their rows into micro-batches and runs a shared forward/backward.
If any waiting job is fast, that iteration contains only fast jobs, so a fast step is not held behind a packed batch
iteration. Otherwise jobs are taken earliest-deadline first:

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

Full open-seed harness on 2×T4, commit `b06c825`, score 1.821. An earlier dev run (commit `311e4e3`) measured the
bench rows. Rejected hypotheses stay.

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | A shared step of N adapters beats sequential training on tokens/s per GPU | `tools/bench.py` section `shared`, N ∈ {1,2,4,8,16,24} on one T4, then the full harness | 2951 tok/s at N=1, 2571 tok/s at N=24; steps/s stayed ~1.0. Full score 1.821 came from keeping the model loaded and both GPUs busy | Rejected as a FLOPs win. Confirmed as an occupancy win |
| 2 | Gathering label positions before `lm_head` cuts peak memory vs full logits | Not run as an ablation. The engine always gathers | Not measured | Untested |
| 3 | Length-bucketed packing is enough; true cross-example packing is not needed to pass | Full open-seed harness with length-sorted contiguous segments and no cross-example packing | Score 1.821, 186/186 on time | Confirmed for the pass threshold |
| 4 | Gradient checkpointing allows a larger token budget that outweighs recompute | `bench.py` section `mb` with/without ckpt | No ckpt, micro-batch 3072: 2600 tok/s. Ckpt at 12288 tokens: 1874 tok/s, peak 5.3 GB. 6144+ without ckpt OOMs once on a 15 GB T4 | Rejected. Checkpointing fits, and it is slower |
| 5 | A fast iteration that contains only fast jobs keeps fast p95 low without a batch job missing its 6-minute window | Full open-seed harness after that scheduler change | Fast p95 0.74 / 0.58 / 0.70 / 0.76 (mean 0.694). Batch max waits 32 / 296 / 111 / 70 s, all under 360 s. 186/186 on time | Confirmed |
| 6 | Splitting the Mixed tail job across both GPUs cuts makespan | Not run. Mixed makespan was about 347 s and the last job arrives at 334 s | Within about 1% of the arrival floor at score 1.821 | Not used. The gain was too small to risk the quality gate |
| 7 | Per-adapter loss scaling with retry matches the baseline quality (mean shift ≤ 0.01, every adapter ≤ 0.10) | `stand_quality.py` on all four scenarios | Mean shifts −0.0027 / +0.0002 / +0.0002 / +0.0014. Worst adapter `ti-59` at +0.070 | Confirmed |
| 8 | fp16 compute for the LoRA path (fp32 masters) matches PEFT quality | CPU parity test, then the same four-scenario losses | CPU loss and gradients within 1e-3. GPU mean shift about 0, worst adapter +0.070 | Confirmed |
| 9 | `torch.compile` on T4 with dynamic shapes is a worthwhile speedup | Not run | Not measured | Untested |
| 10 | At these job counts, keeping idle adapters on GPU vs offloading to CPU does not matter | Full harness, no offload. r16 all-linear is about 160 MB with Adam state | 186 jobs delivered, 0 failures, micro-batch held at 3072 | Confirmed for these job counts |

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

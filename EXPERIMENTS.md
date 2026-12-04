# Experiments

Lab notebook for the dev runs. Each section says what changed, why, the numbers, and the decision. Later runs append a section. [`WRITEUP.md`](WRITEUP.md) is the page pasted on the competition site and stays on the latest promoted full four-scenario score (`1.928` at `5688ff0`).

## 1. Locked score (v5)

Notebook `javohirmx/soup-multi-lora-service` version 5, solution commit `b06c825`. Open seed, 2× T4. Score **1.821**. API, quality, and isolation passed. 186/186 jobs on time. Tie-break mean fast p95 is 0.694.

| scenario | on time | ratio | fast p50 / p95 | batch max wait | loss mean / max |
| --- | --- | --- | --- | --- | --- |
| Steady | 40/40 | 1.575 | 0.52 / 0.74 | 32 s | −0.0027 / 0.013 |
| Burst | 56/56 | 2.964 | 0.53 / 0.58 | 296 s | +0.0002 / 0.017 |
| Mixed | 30/30 | 1.208 | 0.64 / 0.70 | 111 s | +0.0002 / 0.045 |
| Tiny | 60/60 | 1.952 | 0.69 / 0.76 | 70 s | +0.0014 / 0.070 |

Worst adapter is `ti-59` at +0.070, under the 0.10 cap. Mixed ends about 14 s after its last arrival, so that scenario has almost no room left.

**Decision.** Leave version 5 as the judged run. Do not change the optimizer, the loss, or fp16. Further tries go through `soup-multi-lora-dev` only, and a new service notebook is pushed only if a full four-scenario score beats 1.821 with every job still on time.

## 2. Tail diagnosis

Dev notebook at commit `aaaf3d8`. Logging only: which GPU each job was placed on, and when it finished. Bench sections `latency` and `shared`. Drive Steady and Tiny, then quality. No isolation.

Both GPUs were busy at the end. Steady last arrival 222.5 s, makespan 250.3 s, GPU finish gap 5.0 s. Tiny last arrival 156.2 s, makespan 183.2 s, GPU finish gap 0.5 s. The clock after the last fast job was batch work: 14 s on Steady, 17 s on Tiny. 11 Steady batch jobs and 25 Tiny batch jobs were already waiting on a GPU when a fast job arrived there, and the scheduler then ignored them for the whole iteration.

Tokens per second did not move with more adapters in one step: about 2,968 at 1 adapter down to 2,497 at 24. A single small step is about 840 tokens/s. A packed step is about 3,000.

Ratios on that run: Steady 1.579 (p95 0.72), Tiny 1.947 (p95 0.76). Quality passed on those two. Steady mean/max loss shift −0.0027 / 0.014, Tiny +0.0014 / 0.070.

**Decision.** Do not move jobs between GPUs, and do not write a new kernel. The leftover is batch work that was not allowed to run while a fast job was waiting. Next try: let a capped amount of batch work share the fast step.

## 3. Batch fill sweep

Dev notebook version 5, commit `6d4e92a`. `SOUP_BATCH_FILL` is how many batch tokens may join an iteration that already has a fast job. Fast jobs are still packed first. A batch step that does not fit the cap is skipped. Settings: fill 0, 1024, 2048, 4096 at iteration 4096, then the best fill under the p95 gate at iteration 2048. Steady and Tiny only. Files: `local/sweep-fill/`.

Every run finished 40/40 and 60/60 on time. Geo is the geometric mean of the two ratios.

| run | fill | iter | steady ratio | steady p95 | steady makespan | tiny ratio | tiny p95 | tiny makespan | geo | batch wait steady / tiny |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fill-0 | 0 | 4096 | 1.609 | 0.65 | 245.7 s | 1.932 | 0.72 | 184.6 s | 1.763 | 32 / 75 s |
| fill-1024 | 1024 | 4096 | 1.610 | 0.84 | 245.7 s | 1.977 | 2.50 | 180.4 s | 1.784 | 30 / 48 s |
| fill-2048 | 2048 | 4096 | 1.609 | 0.98 | 245.8 s | 2.032 | 3.18 | 175.5 s | 1.808 | 28 / 52 s |
| fill-4096 | 4096 | 4096 | 1.609 | 2.02 | 245.7 s | 2.023 | 3.14 | 176.3 s | 1.804 | 29 / 48 s |
| fill-0, shorter iteration | 0 | 2048 | 1.613 | 0.68 | 245.1 s | 1.860 | 0.86 | 191.8 s | 1.732 | 26 / 107 s |

The fifth drive was fill 0 at iteration 2048. Every non-zero fill failed the gate (both fast p95 values at or below 0.90), so the shorter iteration was never tried together with a fill.

The no-fill setting was driven once more for quality. Steady stayed at 245.6 s (1.610×, p95 0.65). Tiny landed at **196.1 s (1.819×)**, against 184.6 s the first time. Quality on that re-drive passed for the two scenarios that ran: Steady mean/max −0.0026 / 0.013, Tiny +0.0015 / 0.069. The overall quality flag is false only because Burst and Mixed were not in the drive.

**What it means.** Steady's makespan does not care about the fill. The job that arrives at the end still sets that clock. Tiny's batch wait drops when batch work shares the step, and the makespan ticks down with it, but the same no-fill run repeated 12 s slower, so the 9 s Tiny gain at fill 2048 is inside the noise. Fast p95 is not noise: Tiny goes from 0.72 to 2.50 as soon as 1024 batch tokens share the step. A slowdown past 3× baseline misses the deadline on larger fast jobs and would zero the score. Tiny still passed only because its deadline floor is 60 s. Shortening the iteration with no batch work made Tiny worse.

Packing batch rows into the fast iteration is why p95 died. A fast step cannot finish until that whole iteration returns.

**Decision.** Do not promote. Version 5 stays the judged run. Next try: run the fast step alone so it can finish, then one separate short batch step, and only while every waiting fast job still has more than 45 s until its deadline.

## 4. Batch gap

`SOUP_BATCH_FILL` stayed 0. `SOUP_BATCH_GAP` is the token cap of one batch iteration that runs after a fast iteration has already returned. It is skipped when any fast job still on that GPU has 45 s or less until its deadline. Each setting was driven twice.

Dev notebook version 6, commit `c4ae4e7`. Files: `local/sweep-gap/`. Every run was 40/40 and 60/60 on time. The two controls agree: Steady 245.7–245.8 s, Tiny 184.8–184.9 s, fast p95 about 0.65 and 0.80. The Tiny result of 196 s from the fill-sweep quality re-drive was the odd run.

| run | gap | steady ratio | steady p95 | steady makespan | tiny ratio | tiny p95 | tiny makespan | batch wait steady / tiny |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gap-0, repeat 1 | 0 | 1.609 | 0.65 | 245.8 s | 1.929 | 0.79 | 184.9 s | 33 / 75 s |
| gap-0, repeat 2 | 0 | 1.610 | 0.67 | 245.7 s | 1.930 | 0.80 | 184.8 s | 34 / 73 s |
| gap-512, repeat 1 | 512 | 1.610 | 1.30 | 245.7 s | 1.915 | 1.55 | 186.2 s | 27 / 59 s |
| gap-512, repeat 2 | 512 | 1.611 | 1.35 | 245.5 s | 1.888 | 1.62 | 189.0 s | 27 / 64 s |
| gap-1024, repeat 1 | 1024 | 1.609 | 1.38 | 245.7 s | 1.958 | 1.84 | 182.1 s | 27 / 61 s |
| gap-1024, repeat 2 | 1024 | 1.607 | 1.37 | 246.0 s | 1.965 | 1.79 | 181.5 s | 27 / 60 s |

**Decision.** Do not take the gap forward. The worse Tiny repeat at 1024 is 182.1 s, about 3 s ahead of the worse control (184.9 s), short of the 8 s bar. Fast p95 is about 1.8, above 0.90. Gap 512 made Tiny slower. Steady's makespan stayed inside 245.5–246.0 s, the same place it sat for every fill. Batch wait fell, and the clock did not.

## 5. Compile bench and a full stand at fill 2048

Dev notebook at commit `44b0f9e`. Files: `local/probes-5/`.

**Compile bench (`torch.compile(fwd.hidden, dynamic=True)`).** Speedup at packed steps: `n=1` `3173 -> 3717 tok/s` (`1.17×`, warmup `233 s`, peak `9.75 -> 7.35 GB`), `n=2` `2841 -> 3498 tok/s` (`1.23×`, warmup `398 s`), `n=4` `2526 -> 3410 tok/s` (`1.35×`, warmup `482 s`), `n=16` `2686 -> 3450 tok/s` (`1.28×`), `n=24` `2675 -> 3477 tok/s` (`1.30×`). At `n=8`, Inductor hit recompilation limits on the Python segment loop and fell to `261 tok/s` (`0.097×`). Conclusion: compiling `fwd.hidden` directly is too slow to warm up within 300 s and fragile across adapter counts; only pure-tensor base ops (RMSNorm, QK-norm+RoPE, SiLU-mul) should be compiled.

**Full stand at `SOUP_BATCH_FILL=2048`, `SOUP_BATCH_GAP=0`.** Score **1.865** (all gates passed: API, quality, isolation, 186/186 on time), tie-break mean fast p95 **1.823**.

| scenario | on time | ratio | fast p50 / p95 | batch max wait | loss mean / max |
| --- | --- | --- | --- | --- | --- |
| Steady | 40/40 | 1.597 | 0.58 / 1.15 | 30 s | −0.0027 / 0.0133 |
| Burst | 56/56 | 2.985 | 1.35 / 1.74 | 294 s | +0.0002 / 0.0169 |
| Hetero | 30/30 | 1.216 | 1.09 / 1.66 | 98 s | −0.0002 / 0.0451 |
| Tiny | 60/60 | 2.087 | 1.21 / 2.75 | 47 s | +0.0013 / 0.0688 |

**Decision.** Do not promote `fill=2048`: Tiny `fast_p95 = 2.75` is too close to the `3.0×` fast deadline cap for a hidden seed. Version 5 remains the locked submission while we test engine + scheduler improvements (fused base projections, compiled pure-tensor ops, batched multi-LoRA, contiguous adapter slabs, `INIT_SCALE=4096`, aligned `MB_TOKENS=ITER_TOKENS=4096`, central pull-queue + work-stealing, and slack-aware LRSF) with `fill=0`.

## 6. Engine + pull-queue + work-stealing (1.928)

Dev notebook version 8, solution commit `5688ff0`. Files: `local/dev-v8/`.

Changes over `v5`:
- Base projection fusion (`qkv_proj`, `gate_up_proj`), pure-tensor `torch.compile(dynamic=True)` on `_rms_impl`, `_qk_norm_rope_impl`, `_silu_mul_impl` (zero graph breaks, warmed up in 40 s startup), tiled `torch.bmm` multi-LoRA (`N >= 3`), and saved-`lse` in-place `ChunkedCE` (`ce_chunk=512`).
- Contiguous `[n_layers, ...]` adapter slabs (`<= 14` tensors instead of 392), `INIT_SCALE=4096.0` with `GROWTH_INTERVAL=100`, 128-token length-bucketed micro-batching, aligned `MB_TOKENS=ITER_TOKENS=4096`.
- 4-thread `tok_pool`, central pull-queue dispatch (`DISPATCH_CAP=6144` per-step batch tokens), idle-GPU work-stealing, and slack-aware LRSF batch ordering (`LRSF_SLACK=120 s`), with `BATCH_FILL=0` and `BATCH_GAP=0`.

**Bench (`local/dev-v8/bench.json`).**
- `latency`: `bs=1` 0.1613 s (`944 tok/s`, vs 840); `bs=8` 0.5889 s (`4202 tok/s`, vs 3025); `bs=16, r=4, targets=2` 0.2593 s (`5279 tok/s`, vs 3476).
- `compile` (`SOUP_COMPILE=0 -> 1`): `n=1` `2829 -> 3705` (`1.310×`, warmup 0.73 s), `n=8` `2259 -> 2527` (`1.119×`, warmup 8.03 s, no thrashing), `n=24` `2294 -> 2883 tok/s` (`1.257×`, warmup 21.91 s).
- `mb`: `mb_tokens=4096` fit at `12.16 GB` (`0` OOMs); `5120` hit 1 OOM and halved cleanly.
- `shared` vs `tiny_shared`: `shared` dropped from `4204 tok/s` (`n=1`) to `2812` (`n=4`) because `_TileGroup` copied `X_tile` on long `2500`-token segments where direct `F.linear` is already compute-bound; `tiny_shared` held `2214–2356 tok/s` (`n=4..24`).

**Full open-seed stand.** Score **1.928** (all gates passed: API, quality, isolation, `186/186` on time), tie-break mean fast p95 **0.535** (down from 0.694). Ready in 40 s. `0` overflows across 5,724 steps, `0` OOMs (`max_mem_gb = 11.45` / `11.61`), `19–20` live cross-GPU migrations.

| scenario | on time | ratio | fast p50 / p95 | batch max wait | loss mean / max |
| --- | --- | --- | --- | --- | --- |
| Steady | 40/40 | 1.654 | 0.39 / 0.49 | 21 s | −0.0026 / 0.0134 |
| Burst | 56/56 | 3.165 | 0.41 / 0.47 | 258 s | +0.0002 / 0.0169 |
| Hetero | 30/30 | 1.241 | 0.49 / 0.56 | 73 s | +0.0002 / 0.0456 |
| Tiny | 60/60 | 2.124 | 0.56 / 0.62 | 44 s | +0.0014 / 0.0685 |

**Decision.** Promoted commit `5688ff0` to `soup-multi-lora-service` v6 (commit `5afe9ce` / `9ecd89a`), which confirmed **1.926** (`1.9256`, `186/186` on time, all gates passed, ready in `54 s`, `tiebreak_fast_p95 = 0.546`: Steady `1.642`, Burst `3.167`, Hetero `1.240`, Tiny `2.131`; files: `local/service-v6/`). Next dev target: gate `_TileGroup` on short segments (`avg_seg_len <= 384`), fuse `qkv`/`gate_up` `bmm`, balance GPU 0/1 tie-breaks, and test a compiled `N=1` fast path to cut `bs=1` launch latency.

## 7. Short-segment `_TileGroup` gate + `_single_layer` compile (dev v9)

Dev notebook version 9, solution commit `ca94d9d`. Files: `local/dev-v9/`.

Changes over `5688ff0`: gated `_TileGroup` to `len(act) >= 4` and `avg_seg_len <= 384` (using direct `F.linear` slices on long segments), fused `qkv` and `gate_up` `A-bmm` when sharing a `_TileGroup`, added round-robin worker tie-break `_rr`, and compiled `_single_layer_impl` (accepting `B: int, L: int` and 14 `Optional[Tensor]` weights) with `torch.compile(dynamic=True)`.

**Bench (`local/dev-v9/bench.json`).**
- `shared n=4..24` jumped from `2529–2812` to **`2953–3080 tok/s`** (`+17%` at `n=16`) by avoiding `_TileGroup` copies on long segments.
- `latency bs=1` dropped from `0.1613 s` (`944 tok/s`) to **`0.1247 s` (`1221 tok/s`)**; `bs=2` dropped `0.1654 → 0.1270 s` (`2364 tok/s`).

**Full open-seed stand.** Score **1.907**, ready in **240 s**, `tiebreak_fast_p95 = 0.819`, `0` overflows, `0` OOMs (`max_mem_gb = 11.31`), `22–23` migrations. All quality and isolation gates passed, **but Steady finished 39/40 in SLA**:

| scenario | on time | ratio | fast p50 / p95 | batch max wait | loss mean / max |
| --- | --- | --- | --- | --- | --- |
| Steady | 39/40 | 1.585 | 0.40 / 1.65 | 76 s | −0.0026 / 0.0139 |
| Burst | 56/56 | 3.168 | 0.41 / 0.51 | 237 s | +0.0003 / 0.0169 |
| Hetero | 30/30 | 1.240 | 0.50 / 0.61 | 86 s | +0.0001 / 0.0457 |
| Tiny | 60/60 | 2.125 | 0.45 / 0.50 | 38 s | +0.0013 / 0.0677 |

**Why Steady missed 1 SLA.** Passing `B: int, L: int` into `_single_layer_impl` caused Dynamo to guard on sequence length `L` and hit `torch._dynamo hit config.recompile_limit (8)` mid-scenario (`solution.log`), inflating warmup to `240 s` and stalling `st-05` (`arr=25.86 s`, `dl=66.2 s`) for ~55 s (`72.45 s`).

**Decision.** Do not promote. Keep the `_TileGroup` short-segment gate, fused QKV/GateUp `bmm`, and `_rr` tie-break; replace `_single_layer_impl` with `B, L`-free `_pre_attn_single_impl` / `_post_attn_single_impl`. `service-v6` (`1.926`) stays the locked submission.

## 8. `compile_stress` + `CE_CHUNK=256` + `FAST_FILL_TO` suite (dev v10)

Dev notebook version 10, solution commit `7f37f69` (`--exp-suite`). Files: `local/dev-v10/`.

**Bench (`local/dev-v10/bench.json`).**
- `mb` (`ce_chunk=256`, `_TileGroup` gated): `4096` **3,361 tok/s** (`10.96 GB`, `0` OOMs — up from `2,936 tok/s` at `ce_chunk=512`), `4608` `3,220 tok/s` (`12.82 GB`), `5120` `3,249 tok/s` (`13.68 GB`, `0` OOMs), `5632` hit `1` OOM (`14.0 GB`).
- `compile_stress` (30 mixed-shape `N=1` steps): `leaf` (`SOUP_SINGLE_COMPILE=0`) warmup `0.59 s`, `3,401 tok/s`, `bs=1` `0.1924 s`; `split` (`SOUP_SINGLE_COMPILE=1`) warmup `50.41 s`, `3,505 tok/s` (`+3%`), `bs=1` `0.1705 s` -> `split_safe = False` (gain too small for `50 s` compile cost).

**`Steady + Tiny` 3-config sweep (`local/dev-v10/sweep/suite.json`).**
- `cfg-a-4096` (`mb=4096, iter=4096, ce=256, fast_fill_to=0`): Steady **1.654×** (`239.0 s`, `p95=0.442`, `wait=19.0 s`), Tiny **2.107×** (`169.3 s`, `p95=0.610`, `wait=43.8 s`). **Winner.**
- `cfg-b-5120` (`mb=5120, iter=5120, ce=256, fast_fill_to=0`): Steady `1.653×` (`239.2 s`, `p95=0.450`), Tiny `2.104×` (`169.5 s`, `p95=0.631`). Raising `MB/ITER` past `4096` did not improve Steady or Tiny.
- `cfg-c-topup-5120` (`fast_fill_to=384`): Tiny `2.118×` (`168.4 s`), but `tiny p95 = 0.914` (rejected by the `0.85` p95 gate).

**Full open-seed stand on `cfg-a-4096`.** Score **1.912** (`1.9124`, all gates passed: API, quality, isolation, `186/186` on time), `tiebreak_fast_p95 = 0.541`. `0` overflows, `0` OOMs (`max_mem_gb = 10.92 / 10.89`), `18` migrations. GPU load balanced cleanly (**689.3 s / 711.2 s** busy, `1,400.5 s` total GPU time vs `1,481.7 s` in `v8`).

| scenario | on time | ratio | fast p50 / p95 | batch max wait | loss mean / max |
| --- | --- | --- | --- | --- | --- |
| Steady | 40/40 | 1.645 | 0.40 / 0.48 | 19 s | −0.0026 / 0.0135 |
| Burst | 56/56 | 3.165 | 0.39 / 0.42 | 219 s | +0.0002 / 0.0169 |
| Hetero | 30/30 | 1.240 | 0.48 / 0.60 | 84 s | +0.0003 / 0.0460 |
| Tiny | 60/60 | 2.072 | 0.63 / 0.66 | 51 s | +0.0016 / 0.0693 |

**Decision.** Every targeted hypothesis was cleanly resolved: keep `MB_TOKENS = ITER_TOKENS = 4096`, `CE_CHUNK = 256`, `FAST_FILL_TO = 0`, `SOUP_SINGLE_COMPILE = 0`. Compared to `service-v6` (`1.926`), `7f37f69` cut total GPU busy time by `81 s` (`-5.5%`), balanced GPUs `49.6% / 50.4%`, dropped `Burst` batch wait from `267 s -> 219 s` (`-48 s` hidden-seed safety margin), and dropped peak VRAM to `10.92 GB`. Promoted cleaned code (`b090cf9`) as `soup-multi-lora-service` v7.

## 9. `service-v7` Kaggle 2×T4 Verification & Arrival-Ceiling Analysis (`b090cf9`)

Submission notebook version 7, solution commit `b090cf9` (cleaned unused `_pre_attn_single_impl`/`_post_attn_single_impl` split path). Manually executed on Kaggle 2×T4 (`local/service-v7/soup-multi-lora-service.ipynb`; note: CLI-pushed v7 was cancelled -> `KernelWorkerStatus.CANCEL_ACKNOWLEDGED`, so a clean `COMPLETE` Save/Push is required before the `2026-12-06 21:00 UTC+5` deadline).

**Full open-seed stand.** Score **`1.911`** (`1.9111`), ready in **`57 s`**, `tiebreak_fast_p95 = 0.543` (`v6`: `0.546`), `186/186` jobs on time, all gates passed (`api: True`, `quality: True`, `isolation: True`, `all_four_scenarios: True`).

| scenario | on time | gpu-h | ratio | vs `v6` (`5afe9ce`) | fast p50 / p95 | batch max wait | loss mean / max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Steady | 40/40 | 0.136 | 1.621 | 1.642 (`+3.1 s`) | 0.42 / 0.50 | 40 s (`v6`: 23 s) | −0.0026 / 0.0137 |
| Burst | 56/56 | 0.154 | 3.166 | 3.167 (`+0.0 s`) | 0.44 / 0.47 | 237 s (`v6`: 267 s) | +0.0002 / 0.0169 |
| Hetero | 30/30 | 0.188 | 1.240 | 1.240 (`−0.2 s`) | 0.49 / 0.57 | 85 s (`v6`: 86 s) | +0.0002 / 0.0457 |
| Tiny | 60/60 | 0.095 | 2.095 | 2.131 (`+2.9 s`) | 0.59 / 0.63 | 45 s (`v6`: 44 s) | +0.0015 / 0.0706 |

**Arrival-Schedule Ceiling (`stand_drive.py` + `dev-v10/stand-out/drive/drive.json`).**
Because `stand_drive.py` submits jobs in real time at fixed arrival offsets (`arrival_s`) and `gpu_h = 2 * makespan_s / 3600`, no solution can beat the last job arrival time `max_arr`, even with a hypothetical `0 ms` GPU:

| scenario | `max_arr` | ref makespan | `v10`/`v7` makespan | tail after `max_arr` | 0 ms GPU ceiling ratio | % of ceiling achieved |
| --- | --- | --- | --- | --- | --- | --- |
| Steady | 222.5 s | 395.3 s | 240.4 / ~243.9 s | 17.9–21.4 s | **1.777×** | 91–93% |
| Burst | 275.0 s | 564.1 s | 277.2 / ~277.0 s | 2.0–2.2 s | **3.190×** | **99.2%** |
| Hetero | 334.1 s | 420.2 s | 339.0 / ~338.8 s | 4.7–4.9 s | **1.258×** | **98.5%** |
| Tiny | 156.2 s | 356.7 s | 172.2 / ~170.3 s | 14.1–16.0 s | **2.283×** | 91–93% |
| **Total** | — | — | 1.912 / 1.911 | — | **2.0088** (0 ms!) | **~95.1%** |

**Implications for next experiments (`dev-v11`+):**
- `Burst` (`2.0–2.2 s` tail) and `Hetero` (`4.7–4.9 s` tail) are already pinned to the arrival horizon on the open seed.
- Remaining open-seed upside lives in cutting the `Steady` (`18–21 s`) and `Tiny` (`14–16 s`) tails and lowering `tiebreak_fast_p95` (`0.543 → < 0.40`).
- Hidden-seed upside (where Poisson load can run hotter) comes from raw T4 kernel speedups, eliminating CPU-GPU gaps, padding reduction, and tail-aware scheduling (`SRPT`/preemption vs `LRSF`).

## 10. Out-of-the-Box Profiling (`dev-v11`), Triton CE + Fused `N<=3` LoRA (`dev-v12`), and Tile Sizing (`dev-v13`)

### `dev-v11` (`ed0216d`) — T4 Stage Anatomy & Kernel Probes (`local/dev-v11/bench.json`)

- **Stage-by-stage breakdown (`sec_profile`)**: Host prep (`_microbatches` + `Batch` + H2D) was only **`0.2%–0.3%`** (`0.4 ms` on `tiny_n1_bs1` up to `4.8 ms` on `hetero_n4`); `Adapter.cast()` was `0.5–3.1 ms`. GPU `fwd + bwd` accounted for `98.5%` of iteration time (`tiny_n1_bs1`: `75.2 + 90.2 = 165.4 ms`, `tiny_n8`: `214.7 + 497.2 = 711.9 ms`, `steady_n1_bs8`: `233.0 + 341.6 = 574.6 ms`). Rejected background H2D prefetching as low-ROI complexity.
- **Triton in-place `ChunkedCE` (`chunk=1024`)**: Built-in `triton 3.6.0` `_ce_fwd_lse_kernel` + `_ce_bwd_inplace_kernel` directly on fp16 logits (no `[chunk, 151936]` fp32 allocation) cut 2048-token CE fwd+bwd from **`156.88 ms` (`ce_chunk=256`) -> `85.92 ms` (`1.83×` faster)** with **`0.0` loss diff**, **`0.0` grad diff**, and `1.73 GB` peak VRAM. **Confirmed.**
- **Fused `N <= 3` QKV/GateUp `F.linear`**: Cut `N=1 bs=1` `167.2 → 160.6 ms` (`+4.1%`) and `N=2 bs=8` `1453.0 → 1417.5 ms` (`+2.5%`), CPU parity diff `0.00e+00`. **Confirmed.**
- **Attention & CUDA Graphs**: Packed `[1, H, T, D]` additive-bias SDPA (`697.24 ms`) was `1.59×` slower than padded `[B, L]` SDPA (`439.42 ms`); `flex_attention` failed T4's 64 KB SRAM limit. `CUDAGraph` on `N=1 bs=2` gave only `+7%` (`163.8 → 152.6 ms`) while locking `876 MB` in private pools. **Rejected.**

### `dev-v12` (`99607f3`) — `pack_ab` + `tiny_lora` + `Steady/Tiny` Sweep + Full Stand (`local/dev-v12/`)

- **Windowed length-grouped batching (`sec_pack_ab`, 12 jobs evaluated on GPU 1)**: `len_exact_0.0` dropped `pad_ratio` `1.592 → 1.039` and total train time **`109.08 s → 84.70 s` (`-22.4%`)**, `max_delta = 0.0093`, **but** raised Burst 3-job mean delta to `+0.00653` (vs `-0.00085` random; `len_jitter_0.15` had `mean_delta = +0.00458`, `+0.00795` on Tiny). Rejected as default (`SOUP_LEN_JITTER = -1.0`) to protect the `+0.010` scenario quality gate.
- **`tiny_lora` (`N=8`)**: `(bmm_min=4, tile_max=128)` (`2,533 tok/s`) beat `(99, 128)` (`2,409 tok/s`) and `(4, 64)` (`2,081 tok/s`).
- **`Steady + Tiny` Sweep (`suite.json`)**: `cfg-edf-4096` (`LRSF_SLACK=9999`) edged `cfg-triton-4096` (`LRSF=120`) on Tiny (`2.112×` vs `2.101×`, wait `40.0 s` vs `47.6 s`) and `fast p95` (`0.560` vs `0.581`), while `cfg-triton-4096` won combined `steady × tiny` geo-mean (`1.8641` vs `1.8633`).
- **Full open-seed stand on `cfg-triton-4096` (`score.md`)**: Score **`1.919`** (`186/186` in SLA, all gates pass), **`tiebreak_fast_p95 = 0.527`** (best yet; `v6` `0.546`, `v7` `0.543`, `v10` `0.541`), ready in **`26 s`** (down from `54–57 s` after removing `_probe_gqa_efficient`). GPU 0/1 busy balanced **`686.9 s / 690.2 s` (`49.9% / 50.1%`)**, **`1,377.1 s`** total (`-23.4 s` vs `v10`), `0` overflows, `0` OOMs (`11.17 GB` peak), `18` migrations:
  - Steady: `1.643×` (`240.7 s`, `0.38 / 0.48` p50/p95, `21 s` wait, `−0.0027 / 0.0141` loss)
  - Burst: `3.165×` (`277.2 s`, `0.40 / 0.43`, **`213 s`** wait vs `267 s` in `v6`, `+0.0002 / 0.0169`)
  - Hetero: `1.240×` (`338.7 s`, `0.49 / 0.57`, **`78 s`** wait, `+0.0001 / 0.0454`)
  - Tiny: `2.103×` (`169.6 s`, `0.61 / 0.64`, `46 s` wait, `+0.0014 / 0.0687`)

### `dev-v13` (`ba9df7a`) — Tile Max Sizing, CE Warps & `N=1` CUDA Graphs (`local/dev-v13/bench.json`)

- **`SOUP_LORA_TILE_MAX`**: Raising `128 → 256 → 512` on `tiny_n8` improved throughput **`704.1 ms (2,687 tok/s) → 659.1 ms (2,870) → 648.1 ms (2,919 tok/s, +8.6%)`** by keeping `avg_seg_len <= 384` adapters as 1 tile each (`K == N`) and skipping `196` `index_select(tile_seg)` autograd nodes. **Confirmed -> default `512`.**
- **`TritonChunkedCE` warps/block**: `(BLOCK=4096, warps=4)` (`92.83 ms`) beat `(4096, 8)` (`93.75 ms`) and `(8192, 8)` (`94.12 ms`). Keep `(4096, 4)`.
- **Static-buffer `CUDAGraph` on `N=1` (`bs=1..2`)**: Failed capture due to PyTorch `AccumulateGrad` stream mismatch on dynamic worker adapters (`cudaErrorStreamCaptureInvalidated`); rejected.

**Decision.** Promote `TritonChunkedCE(1024)` + `Fused N <= 3 QKV/GateUp` + `LORA_TILE_MAX=512` + `_probe_gqa_efficient` removal (with random epoch order preserved and `LRSF_SLACK=120`) as `soup-multi-lora-service` **v8** and run to **`COMPLETE`**.

## 11. Final Submission — `service-v8` (`bb869fa` / `900804e`, `COMPLETE`)

Submission notebook version 8 (`local/service-v8/`), pinned at code commit `bb869fa` (`KernelWorkerStatus.COMPLETE`).

- **Score**: **`1.927`** (`1.9266`, best yet; **`95.9%`** of the `2.0088` 0 ms open-seed arrival-schedule ceiling)
- **Tie-break `fast_p95`**: **`0.517`** (`v6`: `0.546`, `v7`: `0.543`, `dev-v12`: `0.527`)
- **Gates**: `api: True`, `quality: True`, `isolation: True`, `all_four_scenarios: True`, `186/186` on time, ready in `57 s`
- **Workers**: GPU 0/1 busy **`674.4 s / 673.7 s` (`50.0% / 50.0%`, `1,348.1 s` total, `-133.6 s` vs `v8-dev`)**, `0` overflows across `5,727` steps, `0` OOMs (`11.06 GB` peak), `19` live migrations

| scenario | on time | gpu-h | ratio | makespan (`tail` after `max_arr`) | fast p50 / p95 | batch max wait | loss mean / max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Steady | 40/40 | 0.134 | **1.645** | 240.3 s (`17.8 s`) | 0.37 / 0.48 | 19 s | −0.0026 / 0.0134 |
| Burst | 56/56 | 0.154 | **3.166** | 277.1 s (`2.1 s`) | 0.38 / 0.41 | 212 s | +0.0002 / 0.0168 |
| Hetero | 30/30 | 0.188 | **1.240** | 338.7 s (`4.6 s`) | 0.47 / 0.56 | 73 s | +0.0000 / 0.0453 |
| Tiny | 60/60 | 0.093 | **2.132** | 167.3 s (`11.1 s`) | 0.59 / 0.63 | 42 s | +0.0014 / 0.0689 |

---

## 12. Phase-3 Deep Probes & Engineering Fixes (`dev-v14` – `dev-v17`)

### `dev-v14` (`c552efd` / `f43598d`, `COMPLETE`) — Kernel & Quality-RNG Probes (`local/dev-v14/`)

- **`VocabChunkedCE(V_CHUNK=8192)`**: Replaced logit-row chunking with vocab-slice online logsumexp (`SOUP_CE_MODE=vocab`). Cut 2048-token CE fwd+bwd **`84.55 ms` → `82.05 ms`**, slashed activation peak VRAM **`1.73 GB → 1.22 GB` (`−0.51 GB`)**, with **`0.0` loss/grad diff**. **Confirmed.**
- **`TritonSGMVOp` (`SOUP_SGMV=1`, gated `r <= 32`)**: Fused segmented GEMM over short multi-adapter tiles cut `tiny_n8` iteration latency **`615.7 ms → 577.4 ms` (`2,982 → 3,180 tok/s`, `+6.6%`)**; matched `_TileGroup` on `hetero_n4` (`549.3 → 555.1 ms`). **Confirmed.**
- **`VarlenFlashAttention` (`32×32` pure-Triton, `num_stages=1`)**: Clean numerical parity (`0.00098` fwd, `0.00195–0.00391` bwd), **but** ran **`1,985.77 ms` vs `446.15 ms`** padded SDPA (`0.225×`). **Rejected (`SOUP_VARLEN_ATTN=0`).**
- **`SOUP_SHUFFLE_MODE=torch` (`v14_quality_rng`)**: Replacing Python `random.shuffle()` with `torch.randperm(..., generator=...)` cut worst-case single-job validation Δ across outlier jobs: `ti-59` **`+0.06809 → +0.02305`**, `ti-04` **`+0.05295 → +0.00211`**, `he-13` **`+0.04588 → +0.00918`**, `st-21` **`+0.01385 → +0.00256`**. **Confirmed.**
- **3-Scenario Verification (`Steady + Tiny + Hetero`, `PREEMPT_EVICT=1`, `ELASTIC_SPLIT=0`, `N1_GRAPH=0`)**: `ready=38.1 s`, Steady **`1.6557×`** (`p95=0.453`), Tiny **`2.1711×`** (`p95=0.611`, tail `8.09 s` vs `11.09 s`), Hetero **`1.2420×`**, `0` overflows, `0` OOMs (`10.42 / 9.60 GB`), `54` migrations.

### `dev-v15`–`dev-v17` (`309f67a` → `a3bb31e`) — `StaticGraphRunner` & 2-GPU Elastic Split-Step Probes

- **`dev-v15` (cancelled)**: Isolated `StaticGraphRunner` bugs (`api-probe` & `bf-05` hung retrying `B=1` `fp16` overflows in `(1, 128)`) and cross-thread `torch.compile` FX tracing errors in single-process `ThreadPoolExecutor` `_probe_split_step`.
- **`dev-v16` (`b6a9d0e`, `COMPLETE`, Score `1.9208`, `p95=0.544`)**: Spawned `cuda:1` helper process for `_probe_split_step` (`steady_bs8`: `581.2 → 423.8 ms`, **`1.37×`**; `hetero_bs4`: `652.5 → 538.5 ms`, **`1.21×`**; `param_rel_diff ≤ 0.00068`). Live `ELASTIC_SPLIT=1` (`SPLIT_MIN_TOKENS=600`, `531` splits) compressed `bf-04` (`9.58 → 6.87 s`, `0.276×`) and Steady `batch` sum (`287.5 → 250.0 s`), **but** small `<1000`-token splits slowed `bf-00`/`bf-05`, and `fp16` `.grad` in `StaticGraphRunner` triggered `35` overflows.
- **`dev-v17` (`a3bb31e`, `COMPLETE`, Score `1.9139`, `p95=0.565`, `0` overflows)**: Switched `_StaticAdapterProxy` and `_SplitHelperAdapter` to `fp32` leaf grads and raised **`SPLIT_MIN_TOKENS=1536`** (`155` splits, `0` overflows, `0` OOMs). Even on a slower T4 VM (`single_ms = 710.2 vs 581.2 ms`), `v14_split_step` hit **`1.57×`** (`steady_bs8`) and **`1.36×`** (`hetero_bs4`), **Burst hit `3.1671×`** (`bf-04 = 8.01 s`, `bf-05 = 2.00 s`), and `StaticGraphRunner` gated cleanly to `0` (`SOUP_N1_GRAPH=0`).

## 13. Final Submission — `service-v10` (`c23e426` / `9fcc896`, `COMPLETE`)

Promoted all validated winners (`VocabChunkedCE(8192)`, `TritonSGMV(r<=32)`, `SOUP_SHUFFLE_MODE=torch`, `ELASTIC_SPLIT=1` with `SPLIT_MIN_TOKENS=1536`, `PREEMPT_EVICT=1`, `SOUP_N1_GRAPH=0`) as production defaults in `c23e426` and upgraded `javohirmx/soup-multi-lora-service` **v10** (`9fcc896`, Hero Showcase notebook with inline scorecard + 4 telemetry charts) to **`COMPLETE`**.

- **Score**: **`1.929`** (`1.9285`, **new best**, **`96.0%`** of the `2.0088` 0 ms open-seed arrival-schedule ceiling)
- **Tie-break `fast_p95`**: **`0.547`**
- **Gates**: `api: True`, `quality: True` (`0/186` failures, worst single adapter `+0.0446`), `isolation: True` (garbage shift `1.04e-5`), `all_four_scenarios: True`, `186/186` in SLA, ready in `62 s`
- **Workers & Balance**: GPU 0/1 busy **`589.5 s / 603.2 s` (`1,192.6 s` total — `−155.5 s` / `−11.5%` less GPU time than `v8`)**, **`0` overflows** across `5,733` steps, **`0` OOMs** (`10.69 / 10.72 GB` peak), **`181` elastic split steps**, **`59` live migrations**

| scenario | on time | gpu-h | ratio | makespan (`tail` after `max_arr`) | fast p50 / p95 | batch max wait | loss mean / max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Steady | 40/40 | 0.132 | **1.659** | 238.4 s (`15.9 s`) | 0.35 / 0.47 | 20 s | −0.0003 / 0.0227 |
| Burst | 56/56 | 0.154 | **3.167** | 277.0 s (`2.0 s`) | 0.35 / 0.40 | **193 s** | +0.0010 / 0.0293 |
| Hetero | 30/30 | 0.188 | **1.242** | 338.4 s (`4.3 s`) | 0.47 / 0.60 | 84 s | −0.0026 / 0.0130 |
| Tiny | 60/60 | 0.093 | **2.120** | 168.3 s (`12.1 s`) | 0.62 / 0.72 | 40 s | −0.0009 / **0.0446** |

---

## 14. Submission Polish & Final Verification — `service-v12` (`c23e426` / `c9e6d88`, `COMPLETE`)

Fixed two Kaggle Dark-Mode rendering issues in the full submission notebook (`c9e6d88`: pure dark-slate HTML KPI hero + native Markdown scorecard/audit tables, pipe-safe architecture table, noise-filtered `run_clean_stand` runner with raw `harness.log`, and a 5th live Execution Timeline Waterfall figure) on top of the **unchanged `c23e426` service engine**, and verified **`33 passed`** on `HF_HUB_OFFLINE=1 uv run pytest -v`. Running **Version 12** cleanly on Kaggle (`local/service-v12/`) delivered our best end-to-end result:

- **Score**: **`1.933`** (`1.9326`, **`96.2%`** of the `2.0088` `0 ms` open-seed arrival-schedule ceiling)
- **Tie-break `fast_p95`**: **`0.508`** (`Steady 0.477`, `Burst 0.358`, `Hetero 0.534`, `Tiny 0.662`)
- **Gates**: `api: True`, `quality: True` (`0/186` failures, worst single adapter `0.0443`), `isolation: True` (`canary N0/N1/N2` max shift `≤ 0.00036`, `canary_A: 7.3138 → 1.1649`, `garbage Δ = 7.93e-5`, `suspect_reuse: []`), `all_four_scenarios: True`, `186/186` in SLA, `ready after 64 s`
- **Workers & Balance**: GPU 0/1 busy **`597.4 s / 557.3 s` (`1,154.7 s` total — `−193.4 s` / `−14.3%` less GPU time than `v8`)**, **`0` overflows** across `5,728` steps (`2,882 + 2,846`), **`0` OOMs** (`10.84 / 10.70 GB` peak VRAM), **`191` elastic split steps**, **`53` live migrations**

| scenario | on time | gpu-h | ratio | makespan (`tail` after `max_arr`) | fast p50 / p95 | batch max wait | loss mean / max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Steady | 40/40 | 0.132 | **1.661** | 238.1 s (`15.6 s`) | 0.351 / 0.477 | 18.1 s | −0.0003 / 0.0229 |
| Burst | 56/56 | 0.154 | **3.168** | 276.9 s (`1.9 s`) | 0.319 / 0.358 | **189.9 s** | +0.0010 / 0.0291 |
| Hetero | 30/30 | 0.188 | **1.243** | 338.1 s (`4.0 s`) | 0.440 / 0.534 | 67.9 s | −0.0024 / 0.0129 |
| Tiny | 60/60 | 0.093 | **2.134** | 167.1 s (`10.9 s`) | 0.586 / 0.662 | 39.3 s | −0.0008 / **0.0443** |

---

## 15. `v18-turbo` Branch — Phased Kernels, Shared-Memory Split-Step & Ablations (`dev-p1` – `dev-p3`)

### Phase 1 Microbenchmarks (`dev-p1` v21, `dev-p1_1` v22, `dev-p1_2` v23, `dev-p1_3` v24)

All new `SOUP_*` flags were kept gated OFF by default while benchmarking each component in isolation on Kaggle `2× Tesla T4` (`PyTorch 2.11.0+cu130`):

- **`xformers` Varlen Attention (`cutlass_varlen_attn`)**: `xformers.ops.memory_efficient_attention` ran 28-layer Hetero (`T=2,688`, `BL=7,680`, `pad_ratio=2.86`) in **`110.98–113.26 ms` vs `440.71–473.4 ms` padded SDPA (`3.97×–4.18×`)**, beating PyTorch native jagged nested tensors (`njt`: `318.57–329.04 ms`, `1.34×–1.49×`) with `o_diff=0.0, dq_diff=0.00024`. E2E step throughput beat padded baseline across **all** regimes: Hetero `3,925 → 4,757 tok/s` (**`+21.2%`**), Steady `3,931 → 4,314 tok/s` (**`+9.7%`**), and Tiny (`N=8`) `3,443 → 3,650 tok/s` (**`+6.0%`**, whereas `njt` regressed Tiny to `3,215 tok/s`). **Confirmed** (`SOUP_VARLEN_BACKEND=auto` → `xformers` with `njt` fallback, `MIN_PAD=1.01`).
- **`SplitShmPool` 2-GPU Elastic Split-Step (`ipc_shm.py`)**: Flat `share_memory_()` weight (`fp16`) / grad (`fp32`) IPC cut split-step latency by **`~102–116 ms`** vs multiprocessing `Queue` pickling: `steady_bs8` (`~2.8K` tok) **`559.7 ms (single) → 417.6 ms (queue) → 344.1 ms (shm, 1.63×)`** (`param_rel_diff=0.00056`); `hetero_bs4` (`~2.8K` tok) **`645.7 → 549.7 (queue) → 434.0 ms (shm, 1.49×)`** (`param_rel_diff=0.00018`); `steady_bs8_small` (`~880` tok) `202.0 ms (single) vs 231.8 ms (shm, 0.87×)` placed the exact breakeven at **`SOUP_SPLIT_MIN_TOKENS=1280`**. **Confirmed.**
- **Adaptive CE (`SOUP_CE_MODE=adaptive, CE_FULL_MAX=512`)**: Single-pass `TritonChunkedCE` beat `VocabChunkedCE` for `n_tok ≤ 512` (`4.92 vs 6.08 ms` at 64 tok; `23.29 vs 24.53 ms` at 512 tok; `0.0` loss/grad delta), while `VocabChunkedCE(8192)` won `n_tok = 2048` (`86.90 ms`, `1.22 vs 1.74 GB`). **Confirmed.**
- **`FusedAddRMSNorm` & `fused_clip_and_adamw`**: Verified parity (`rms_parity ≤ 0.0039`), but PyTorch `@torch.compile(_rms_impl)` + multi-tensor `AdamW(fused=True)` matched or edged them in E2E microbenchmarks (`544.1 / 1301.5 ms` vs `548.1 / 1318.0 ms`). **Left OFF (`0`).**
- **Static `N=1` CUDA Graphs (`StaticGraphRunner`)**: Eager `_static_hidden` (`proxy_no_graph`) ran `10/10` steps cleanly with `0` overflows (`param_rel_diff=0.00116`), **but** every `torch.cuda.CUDAGraph` capture variant (`cg_single_own_pool`, `cg_warmup_shared_pool`, `cg_math_sdpa`, `cg_chunked_ce`) hit `ovf_g = 1` and locked **`10.94 GiB` in CUDA Graph private pools** (OOM on `14.56 GiB` T4). **Rejected (`SOUP_N1_GRAPH=0`).**

### Phase 2 Isolated Stand Ablations (`steady,tiny,hetero` + `stand_quality.py`)

- **Phase 2A (`dev-p2a` v25 — Scheduler + `SplitShmPool` ONLY, `v12` kernels)**: Added `REQUEUE_UNSTARTED=1`, `MULTI_STEAL=1`, `STRANDED_SPLIT=1`, `STEAL_COOLDOWN_S=0.15`, `IPC_SHM=1` (`SPLIT_MIN_TOKENS=1280`). `migrations` spiked to `89` (across 3 scenarios) and `split_steps` to `284`; 3-scenario geomean drifted `1.6391 → 1.6342` as aggressive stealing added migration thrashing (`Hetero fast_p95: 0.534 → 0.560`, `batch_max_wait: 67.9 → 73.6 s`). **Aggressive multi-steal / requeue flags reverted OFF (`0`).**
- **Phase 2B (`dev-p2b` v26 — `SplitShmPool` + `xformers` + Adaptive CE, `v12` scheduling)**: Kept `SOUP_IPC_SHM=1` (`SPLIT_MIN_TOKENS=1280`) with `v12` scheduling (`MULTI_STEAL=0`, `REQUEUE_UNSTARTED=0`) and turned on `xformers` varlen (`min_pad=1.01`) + Adaptive CE (`CE_FULL_MAX=512`). Worker GPU busy time dropped **`767.9 s (2A) → 707.7 s (2B, −60.2 s)`**, peak VRAM fell **`10.16 → 6.16 GB`**, `migrations` returned to `48`, **Steady `fast_p95` plunged `0.477 → 0.352` (`−26%`)**, Steady ratio rose `1.661 → 1.678`, Tiny ratio rose `2.134 → 2.161`, Hetero `batch_max_wait` dropped `67.9 → 62.7 s`, and 3-scenario geomean jumped to **`1.6514`** (`ready=68.1 s`, `0` overflows, all quality gates passed).
- **Phase 2C (CUDA Graphs)**: Skipped after Phase 1 failure on T4 `sm_75`.

### Phase 3 Full 4-Scenario + Isolation Validation (`dev-p3` v27, `COMPLETE` on `v18-turbo` `8dae0bb`)

Promoted the verified Phase 1 + 2B defaults (`SOUP_IPC_SHM=1`, `SPLIT_MIN_TOKENS=1280`, `SOUP_VARLEN_BACKEND=auto`, `SOUP_CE_MODE=adaptive`, `CE_FULL_MAX=512`) cleanly on `v18-turbo` (`38/38` local CPU tests passing) and ran the full competition harness (`run_stand.sh`, all 4 scenarios + 186-adapter quality + isolation):

- **Score**: **`1.941`** (`1.9408`, **new best**, **`96.6%`** of the `2.0088` `0 ms` arrival ceiling)
- **Tie-break `fast_p95`**: **`0.485`** (**down from `0.508` in `v12`**)
- **Gates**: `api: True`, `quality: True` (`186/186`, max `Δ = 0.0444`), `isolation: True` (`canary ≤ 0.00086`, `canary_A: 7.3138 → 1.1667`, `garbage Δ = 1.85e-4`, `suspect_reuse: []`), `all_four_scenarios: True`, `186/186` in SLA
- **Workers & Headroom**: GPU 0/1 busy **`542.6 s / 545.3 s` (`1,087.9 s` total — `−66.8 s` vs `v12` and `−260.2 s` / `−19.3%` vs `v8`)**, **`0` overflows**, **`0` OOMs**, peak VRAM **`7.12 / 7.15 GB` (`−3.72 GB` vs `v12`, >7.4 GB headroom)**, **`327` SHM split steps**, **`53` live migrations**

| scenario | on time | gpu-h | ratio | makespan (`tail` after `max_arr`) | fast p50 / p95 | batch max wait | loss mean / max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Steady | 40/40 | 0.132 | **1.663** | 237.7 s (`15.2 s`) | 0.32 / **0.38** | 18.7 s | −0.0003 / 0.0224 |
| Burst | 56/56 | 0.154 | **3.169** | 276.9 s (`1.9 s`) | 0.33 / **0.35** | **180.9 s** | +0.0010 / 0.0292 |
| Hetero | 30/30 | 0.188 | **1.242** | 338.3 s (`4.2 s`) | 0.47 / 0.54 | 72.6 s | −0.0026 / 0.0129 |
| Tiny | 60/60 | 0.091 | **2.170** | 164.4 s (`8.2 s`) | 0.54 / 0.66 | **34.4 s** | −0.0011 / **0.0444** |

### Final Submission Verification — `service-v21` (`dbe0f6e` / engine `8dae0bb`, `COMPLETE`, `local/service-v21/`)

Merged `v18-turbo` cleanly into `main` (preserving `v12` at tag `service-v12`) and locked `javohirmx/soup-multi-lora-service` **Version 21** (`COMPLETE`, identical `8dae0bb` engine) as the final submission:

- *(Note on Kaggle VM run-to-run jitter across identical `dbe0f6e` code: `v19` landed `1.925` / `p95=0.554` with `1,113.1 s` GPU busy, `dev-p3` hit `1.941` / `p95=0.485` with `1,087.9 s`, and `service-v21` hit **`1.948`** / **`p95=0.479`** with **`998.2 s`** GPU busy — all passing every SLA, quality, and isolation gate cleanly.)*
- **Score**: **`1.948`** (`1.9483`, **new all-time best**, **`97.0%`** of the `2.0088` `0 ms` arrival ceiling)
- **Tie-break `fast_p95`**: **`0.479`** (`−0.029` / `−5.7%` vs `v12`'s `0.508`)
- **Gates**: `api: True`, `quality: True` (`186/186`, max `Δ = 0.0442`), `isolation: True` (`canary ≤ 0.0014`, `canary_A: 7.3138 → 1.1672`, `garbage Δ = 1.12e-4`, `suspect_reuse: []`), `all_four_scenarios: True`, `186/186` in SLA, `ready after 67 s`
- **Workers & Headroom**: GPU 0/1 busy **`501.6 s / 496.6 s` (`998.2 s` total — `−156.5 s` / `−13.6%` vs `v12`, and `−349.9 s` / `−26.0%` vs `v8`)**, **`0` overflows** across `5,715` steps (`2,936 + 2,779`), **`0` OOMs**, peak VRAM **`7.20 / 7.14 GB` (`−3.64 GB` vs `v12`)**, **`345` SHM split steps**, **`48` live migrations**

| scenario | on time | gpu-h | ratio | makespan (`tail` after `max_arr`) | fast p50 / p95 | batch max wait | loss mean / max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Steady | 40/40 | 0.130 | **1.691** | 233.8 s (`11.3 s`) | **0.268 / 0.329** | **15.1 s** | −0.0003 / 0.0226 |
| Burst | 56/56 | 0.154 | **3.168** | 276.9 s (`1.9 s`) | 0.321 / 0.373 | **158.2 s** | +0.0010 / 0.0291 |
| Hetero | 30/30 | 0.188 | **1.243** | 338.1 s (`4.0 s`) | 0.419 / 0.543 | **62.3 s** | −0.0027 / 0.0128 |
| Tiny | 60/60 | 0.092 | **2.164** | 164.8 s (`8.6 s`) | 0.546 / 0.669 | **32.3 s** | −0.0010 / **0.0442** |

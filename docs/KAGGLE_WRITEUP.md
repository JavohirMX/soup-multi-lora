# Kaggle Writeup Submission Guide (`soup-backend-multi-lora`)

Use this guide to fill out every field of the Kaggle **Edit Writeup** form (`kaggle.com/competitions/soup-backend-multi-lora/writeups/...`).

> **Important before clicking Submit**:
> Make sure your attached submission notebook ([javohirmx/soup-multi-lora-service](https://www.kaggle.com/code/javohirmx/soup-multi-lora-service), `1.933` on `main`, or `v18-turbo` verified on [javohirmx/soup-multi-lora-dev](https://www.kaggle.com/code/javohirmx/soup-multi-lora-dev) **v27**, **`1.941`**, `COMPLETE`) is set to **Public** (or explicitly shared with competition hosts) in the Kaggle UI before clicking Submit.

---

## 1. Form Fields Checklist

| Kaggle Form Field | Exact Value / File to Use | Notes |
|---|---|---|
| **Title** (`51 / 60` chars) | `Multi-LoRA Fine-Tuning Service on Frozen Qwen3-0.6B` | Matches brief & fits `≤ 60` limit |
| **Writeup URL** | `soup-multi-lora-service` | Click `Edit` next to the default URL slug |
| **Subtitle** (`123 / 140` chars) | `Packed Multi-LoRA on 2×T4 with xformers Varlen, Adaptive CE & SHM Split: 1.941 score (96.6% ceiling), 0.485 fast p95.` | Fits `≤ 140` one-sentence limit |
| **Card and Thumbnail Image** | `docs/assets/00_thumbnail_560x280.png` | Exact `560 × 280` px card asset (`V18-TURBO`) |
| **Submission Tracks \*** | Click **Select Track** → **Main track** / **Backend** | Required before **Submit** activates |
| **Media gallery** | Upload all 5 PNGs in order:<br>1. `docs/assets/05_architecture_diagram.png`<br>2. `docs/assets/01_trajectory_and_ceiling.png`<br>3. `docs/assets/02_pareto_frontier.png`<br>4. `docs/assets/03_v12_timeline_waterfall.png`<br>5. `docs/assets/04_t4_kernels_and_quality.png` | Shows architecture, score ceiling, Pareto frontier, 186-job timeline, and T4 kernels/quality |
| **Project Description** | Copy from `docs/KAGGLE_WRITEUP.html` (recommended!) or Section 2 below | Open `docs/KAGGLE_WRITEUP.html` in a browser (`Cmd+A`, `Cmd+C`, paste) so all tables and callouts render cleanly; then replace the 5 `[Insert Figure ...]` lines using the editor's **Image** icon and attach the notebook |
| **Attachments → Project links** | 1. **Kaggle Notebook**: `https://www.kaggle.com/code/javohirmx/soup-multi-lora-dev` (**v27**) / `soup-multi-lora-service`<br>2. **GitHub Repository**: `https://github.com/JavohirMX/soup-multi-lora` (`v18-turbo` `8dae0bb`) | Required by Brief §5.1 ("with your notebook attached") |
| **Attachments → Files** *(optional)* | `local/dev-p3/stand-out/score.md` and `local/dev-p3/stand-out/drive/score.json` | Optional convenience copy; full `stand-out/` already lives in the notebook output |
| **DOI Citation** | Leave unchecked (optional) | Enable only if you want a Zenodo/Kaggle DOI minted after competition close |

---

## 2. Project Description (Plain Markdown Reference)

> **Tip**: Pasting raw Markdown tables (`| ... |`) into Kaggle's rich-text editor often leaves literal pipe characters. Instead, open [`docs/KAGGLE_WRITEUP.html`](KAGGLE_WRITEUP.html) in Safari/Chrome (`open docs/KAGGLE_WRITEUP.html`), select all (`Cmd+A`), copy (`Cmd+C`), and paste directly into **Project Description** — headings, bold text, code spans, callouts, links, and all tables will paste cleanly while inheriting Kaggle's theme. Then replace the 5 `[Insert Figure ...]` lines using the editor toolbar's **Image** button.

---

- **Kaggle Verification**: [javohirmx/soup-multi-lora-dev](https://www.kaggle.com/code/javohirmx/soup-multi-lora-dev) (**v27**, `KernelWorkerStatus.COMPLETE`, full 4-scenario + quality + isolation stand) — improved over `main` ([soup-multi-lora-service](https://www.kaggle.com/code/javohirmx/soup-multi-lora-service) v12 `1.933`)
- **Repository**: [github.com/JavohirMX/soup-multi-lora](https://github.com/JavohirMX/soup-multi-lora) (branch `v18-turbo`, engine `8dae0bb`)
- **Hardware**: Kaggle `2× NVIDIA Tesla T4` (15 GB VRAM each, Turing `sm_75`, fp16, `PyTorch 2.11.0+cu130`, `Triton 3.6.0`)

> **30-Second Executive Takeaways (`1.941` Score · `96.6%` of `0 ms` Ceiling · `0.485` Fast p95)**
> 1. **Arrival-Horizon Physics (`2.0088` ceiling)**: Real-time Poisson job submissions cap even a `0 ms` GPU at `2.0088`; `v18-turbo` reaches **`96.6%`** (`Burst` **`99.3%`**, `Hetero` **`98.7%`**, `Tiny` **`95.1%`**).
> 2. **Co-Scheduling Pareto Trap**: Packing batch tokens alongside fast iterations destroys fast p95 (`0.72 → 3.18`); keeping pure fast steps (`fill=0, gap=0`) while accelerating kernels & work-stealing breaks the frontier cleanly (**`0.485`** mean fast p95).
> 3. **`xformers` Varlen + Adaptive CE + Zero-Clone `TritonSGMVOp`**: `xformers` (`njt` fallback) delivers `4.18×` 28L attention without sequence padding; Adaptive CE (`triton_full ≤ 512`, `VocabChunkedCE 8K > 512`) cuts peak VRAM **`10.84 → 7.12 GB`** (`0.0` loss/grad delta).
> 4. **Shared-Memory (`SplitShmPool`) Elastic Split & `PREEMPT_EVICT`**: Idle peer GPUs steal paused batch jobs (`53` migrations) or split `≥ 1,280`-token steps over flat `share_memory_()` buffers (`327` splits, `1.49×–1.63×` step speedup), cutting GPU busy time to **`1,087.9 s`** with **`0` overflows**.

---

### 1. Executive Summary

We serve concurrent `fast` and `batch` LoRA fine-tuning requests on two Tesla T4 GPUs keeping one frozen **fp16** copy of `Qwen/Qwen3-0.6B` resident per GPU. Upgrading `service-v12` (`1.933`) with **`xformers` varlen attention (`njt` fallback)**, **Adaptive CE (`TritonChunkedCE ≤ 512`, `VocabChunkedCE(V=8192)`)**, **zero-clone `TritonSGMVOp(r≤32)`**, **flat shared-memory (`SplitShmPool`) 2-GPU elastic step-splitting (`≥ 1,280` tok)**, and PyTorch CPU-seeded epoch RNG pushes the open-seed competition score to **`1.941`** (`1.9408`, vs pass threshold `1.2`) and cuts tie-break latency (`tiebreak_fast_p95`) to **`0.485`**:

- **All Gates Passed (`186/186` jobs in SLA)**: `api: True`, `quality: True` (`0` failures across all 186 adapters, worst single adapter `0.0444`), `isolation: True` (canary shift `≤ 0.00086`, canary A `7.3138 → 1.1667`, garbage shift `1.85e-4`, `suspect_reuse: []`).
- **96.6% of Physical 0 ms Arrival Ceiling**: Real-time Poisson job arrivals enforce a hard theoretical **`2.0088`** ceiling even for a hypothetical `0 ms` GPU; `v18-turbo` achieves **`96.6%`** of that physical limit (`Burst`: **`99.3%`**, `Hetero`: **`98.7%`**, `Tiny`: **`95.1%`**).
- **19.3% Lower GPU Compute (`−3.72 GB` Peak VRAM) & Zero Overflows**: Total GPU busy time dropped **`−66.8 s` vs `v12` (`542.6 s + 545.3 s = 1,087.9 s` vs `1,154.7 s`, `−260.2 s` vs `v8`)**, with **`0` fp16 overflows**, **`0` OOMs** (`7.12 / 7.15 GB` peak VRAM), **`327` SHM split steps**, and **`53` live migrations**.

#### Open-Seed Scorecard & Proximity to Physical Ceiling (`v18-turbo`, `dev-p3`)

| Scenario | In SLA | GPU-h | Ratio vs Ref | Makespan (`max_arr` → Tail) | 0 ms Ceiling (% Reached) | Fast Slowdown p50 / p95 | Batch Max Wait | Δ Loss (Mean / Max) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **Steady** (`40` jobs) | `40/40` | `0.132` | **`1.663×`** | `237.7 s` (`222.5 s` + `15.2 s`) | `1.777×` (93.6%) | `0.32 / 0.38` | **`18.7 s`** | `−0.0003 / 0.0224` |
| **Burst** (`56` jobs) | `56/56` | `0.154` | **`3.169×`** | `276.9 s` (`275.0 s` + `1.9 s`) | `3.190×` (**99.3%**) | `0.33 / 0.35` | **`180.9 s`** | `+0.0010 / 0.0292` |
| **Hetero** (`30` jobs) | `30/30` | `0.188` | **`1.242×`** | `338.3 s` (`334.1 s` + `4.2 s`) | `1.258×` (**98.7%**) | `0.47 / 0.54` | **`72.6 s`** | `−0.0026 / 0.0129` |
| **Tiny** (`60` jobs) | `60/60` | `0.091` | **`2.170×`** | `164.4 s` (`156.2 s` + `8.2 s`) | `2.283×` (**95.1%**) | `0.54 / 0.66` | **`34.4 s`** | `−0.0011 / 0.0444` |

#### Iterative Progression Across Locked Kaggle Runs

| Version | Major Changes | Score | Fast p95 | Burst Wait | Total GPU Busy (`GPU0 / GPU1`) |
|---|---|---:|---:|---:|---|
| `service-v5` (`b06c825`) | Packed multi-LoRA baseline + static arrival pinning | `1.821` | `0.694` | `316 s` | — |
| `probes-5` (`44b0f9e`) | Co-scheduling `BATCH_FILL=2048` (rejected) | `1.865` | `1.823` | `294 s` | — |
| `service-v6` (`5afe9ce`) | Base fusion, leaf `torch.compile`, pull-queues, work-stealing, LRSF | `1.926` | `0.546` | `267 s` | ~`1,482 s` (`dev-v8`) |
| `service-v7` (`b090cf9`) | Short-seg `_TileGroup` gate (`N≥4, ≤384`), fused `A-bmm`, `ce_chunk=256`, `_rr` | `1.911` | `0.543` | `237 s` | `1,400.5 s` (`689 / 711 s`, `dev-v10`) |
| `dev-v12` (`99607f3`) | Built-in Triton in-place fp16 `ChunkedCE` (`1024`), fused `N≤3` QKV/GateUp | `1.919` | `0.527` | `213 s` | `1,377.1 s` (`686.9 / 690.2 s`) |
| `service-v8` (`bb869fa`) | Above + `LORA_TILE_MAX=512` (`+8.6%` on `Tiny` multi-adapter steps) | `1.927` | `0.517` | `212 s` | `1,348.1 s` (`674.4 / 673.7 s`) |
| `service-v10` (`c23e426` / `9fcc896`) | `VocabChunkedCE(8K)`, `TritonSGMV(r≤32)`, `Elastic Split(≥1536)`, `Preempt-Evict`, `torch` RNG | `1.929` | `0.547` | `193 s` | `1,192.6 s` (`589.5 / 603.2 s`) |
| `service-v12` (`c23e426` / `c9e6d88`) | Frozen engine + theme-proof 5-figure showcase notebook (`main`) | `1.933` | `0.508` | `190 s` | `1,154.7 s` (`597.4 / 557.3 s`) |
| **`v18-turbo` (`8dae0bb` / `dev-p3`)** | **`xformers` varlen (`4.18×`) + Adaptive CE + `SplitShmPool` (`≥1280`) + zero-clone SGMV** | **`1.941`** | **`0.485`** | **`181 s`** | **`1,087.9 s` (`542.6 / 545.3 s`, `7.1 GB`)** |

*[Insert Figure 1: `docs/assets/01_trajectory_and_ceiling.png` — Score Trajectory and Arrival-Schedule Ceiling]*

---

### 2. Core Engineering Findings: Why Throughput Alone Wasn't Enough

#### 2.1 The Arrival-Schedule Ceiling (`2.0088`) & Hidden-Seed Headroom

Early on (`service-v5`), `Hetero` scored `1.208×` while `Burst` scored `2.964×`, making `Hetero` look like our primary bottleneck. Reconstructing scenario timelines from `stand_drive.py` and `stand_score.py` revealed why:

`GPU-h = 2 · (max_j finish_j − min_j arrival_j) / 3600`, where `makespan ≥ max_j arrival_j`

Because jobs are posted in real time at fixed Poisson offsets (`arrival_s`), **no GPU can finish before the final job is submitted (`max_arr`)**:
- In **Hetero**, the last job arrives at **`334.1 s`**, and `v12` finishes at **`338.1 s`** (`4.0 s` tail — **`98.8%`** of the `0 ms` speed-of-light limit `1.258×`).
- In **Burst**, 50 batch jobs arrive at `t = 0` while 6 fast jobs trickle out to **`275.0 s`**; `v12` clears every batch job by **`189.9 s`** (`170.1 s` inside the `360 s` batch SLA) and finishes `1.9 s` after the last fast arrival (`276.9 s` — **`99.3%`** of `3.190×`).
- Thus, on the open seed, remaining gains live in draining **Steady** (`15.6 s` tail) and **Tiny** (`10.9 s` tail) plus minimizing **`tiebreak_fast_p95` (`0.508`)**. Meanwhile, raw T4 kernel speedups and `-77 s` faster Burst drain (`267 s → 190 s`) provide crucial overload margin on heavier hidden scoring seeds.

#### 2.2 The Co-Scheduling Pareto Trap (`fill > 0` and `gap > 0`)

When `service-v5` left `14–17 s` of batch tails after `max_arr`, our first instinct (Experiments #2–#4) was to pack batch tokens alongside fast steps (`SOUP_BATCH_FILL`) or insert a small batch iteration immediately after a fast step (`SOUP_BATCH_GAP`) whenever fast jobs had `> 45 s` slack.

Two dedicated Kaggle sweeps (`--sweep` at `6d4e92a` and `--gap` at `c4ae4e7`, logged in [`EXPERIMENTS.md`](https://github.com/JavohirMX/soup-multi-lora/blob/main/EXPERIMENTS.md)) proved that **co-scheduling trades SLA safety for negligible throughput**:
- Raising `BATCH_FILL` from `0 → 2048` lifted `Tiny` only modestly (`1.932× → 2.032×`) while exploding `Tiny` **`fast_p95` from `0.72 → 3.18`** (violating the `3×` fast deadline cap except where saved by the `60 s` minimum floor).
- Even running a separate post-fast `BATCH_GAP=512` inflated `Tiny fast_p95` (`0.80 → 1.55–1.62`) because Tiny steps are launch-bound (`~160 ms`) and a `40+` step fast job repeatedly yields to batch steps.
- Testing `SOUP_FAST_FILL_TO=384` in `dev-v10` hit the exact same cliff (`Tiny p95 = 0.914`).

Instead of stealing time from fast iterations, keeping **pure fast steps (`BATCH_FILL=0, FAST_FILL_TO=0, BATCH_GAP=0`)** while accelerating the underlying T4 kernels and adding **pull-queue dispatch + work-stealing + SHM 2-GPU elastic step-splitting** broke the Pareto frontier — lifting `Steady × Tiny` geo-mean (`1.763× → 1.900×`) **while simultaneously cutting `tiebreak_fast_p95` to `0.485` across all four scenarios**.

*[Insert Figure 2: `docs/assets/02_pareto_frontier.png` — Breaking the Fast-Latency vs Throughput Pareto Frontier]*

*[Insert Figure 3: `docs/assets/03_v12_timeline_waterfall.png` — v18-turbo Live 186-Job Timeline Waterfall]*

---

### 3. System Architecture & Dual-GPU Coordination

*[Insert Figure 5: `docs/assets/05_architecture_diagram.png` — Dual-GPU Packed Multi-LoRA Architecture & Elastic Split Pipeline]*

#### Coordinator, Isolation & Scheduling (`api.py`, `worker.py`, `formatting.py`)

- **Ingress & Strict Token Boundary (`api.py:validate`, `Service.submit`)**: Validates bounds (`tier ∈ {fast, batch}`, `1 ≤ r ≤ 256`, `lr ≤ 2e-4`, valid Alpaca strings), generates a fresh `uuid4` `job_id` and `secrets.token_urlsafe(24)` Bearer token (never rejecting duplicate client `job_id`s so existence is never leaked), and returns `404` identically for missing jobs, missing headers, or wrong tokens. Examples are formatted on a 4-thread `ThreadPoolExecutor` (`tok_pool`) using exact `soup-cli==0.78.0` formatting (`format_to_messages` + `build_assistant_only_labels`).
- **Central Pull-Queue Dispatch (`Service._dispatch_locked`)**: Rather than pinning jobs to GPUs at arrival (which strands unstarted batch jobs behind fast preemption in `v5`), fast jobs dispatch immediately to whichever ready GPU holds fewer queued fast tokens, breaking ties round-robin (`_rr`). Batch jobs stay in `pending_batch` and are pulled lazily only when a worker has `0` active jobs or no fast jobs and `< DISPATCH_CAP (6144)` per-step batch tokens.
- **Live Cross-GPU Work-Stealing, `PREEMPT_EVICT`, & Elastic Split (`api.py`, `worker.py`)**: Whenever one GPU drains its queue (`idle`) while the peer holds `≥ 2` jobs with a batch job having `≥ 2` steps left (or whenever fast arrivals pause batch work behind `PREEMPT_EVICT=1`), the coordinator steals one paused/unstarted batch job over IPC (`53` migrations on `v12`, Burst wait cut `212 s → 190 s`). When the peer GPU has `0` stealable work and a single step has `next_step_tokens >= 1536`, **2-GPU elastic step-splitting** dispatches half the sequences to the idle helper and reduces `fp32` grads into one exact AdamW step (`191` splits, `1.37×–1.57×` single-step speedup).
- **Slack-Aware LRSF → EDF (`worker.select`, `_pop_next_batch_locked`)**: Waiting fast jobs strictly take priority (EDF). When no fast jobs await, batch jobs execute **Longest-Remaining-Steps-First** (`-remaining_steps()`) whenever every queued batch job has `> 120 s` (`LRSF_SLACK`) until its `360 s` deadline so multi-epoch/high-step `Hetero` jobs do not trail alone at the end; below `120 s` slack, scheduling reverts strictly to **EDF**.

| Module | Primary Responsibility | Key Symbols & Defaults |
|---|---|---|
| [`api.py`](https://github.com/JavohirMX/soup-multi-lora/blob/c23e426/solution/service/api.py) | HTTP endpoints, 4-thread tokenization, pull queues, `PREEMPT_EVICT`, elastic split | `Service`, `validate`, `_dispatch_locked`, `_pop_next_batch_locked` (`_rr`) |
| [`worker.py`](https://github.com/JavohirMX/soup-multi-lora/blob/c23e426/solution/service/worker.py) | Per-GPU worker loop, warmup, step selection, steal & elastic-split helper | `worker_main`, `select`, `_pick_stealable`, `warmup` |
| [`engine.py`](https://github.com/JavohirMX/soup-multi-lora/blob/c23e426/solution/service/engine.py) | Contiguous `[n_layers, ...]` adapter slabs, `torch` step RNG, fp16 scaling | `Adapter`, `JobRun`, `Engine`, `INIT_SCALE=4096`, `GROWTH_INTERVAL=100` |
| [`model.py`](https://github.com/JavohirMX/soup-multi-lora/blob/c23e426/solution/service/model.py) | Fused base weights, compiled leaf ops, hybrid LoRA dispatch, split helpers | `Base`, `Batch`, `_TileGroup` (`tile_max=512`), `Forward` |
| [`triton_kernels.py`](https://github.com/JavohirMX/soup-multi-lora/blob/c23e426/solution/service/triton_kernels.py) | Custom Turing Triton kernels (`VocabChunkedCE`, `TritonChunkedCE`, `TritonSGMVOp`) | `VocabChunkedCE` (`V_CHUNK=8192`), `TritonSGMVOp` (`r≤32`) |
| [`config.py`](https://github.com/JavohirMX/soup-multi-lora/blob/c23e426/solution/service/config.py) | Tuned runtime defaults & env overrides | `MB_TOKENS=4096`, `ITER_TOKENS=4096`, `DISPATCH_CAP=6144`, `SPLIT_MIN_TOKENS=1536` |
| [`formatting.py`](https://github.com/JavohirMX/soup-multi-lora/blob/c23e426/solution/service/formatting.py) / [`export.py`](https://github.com/JavohirMX/soup-multi-lora/blob/c23e426/solution/service/export.py) | Exact Soup tokenization/labels & strict 2-file PEFT tar export | `Formatter`, `build_tar`, `write_tar` |

---

### 4. Packed Multi-LoRA Engine & Turing (`sm_75`) Kernel Design

#### 4.1 Packed Execution, Base Fusion & Hybrid Multi-LoRA (`model.py`, `engine.py`, `triton_kernels.py`)

Every iteration pulls one optimizer step (`batch_size` examples; exact remainder on the final epoch step) for selected jobs up to `ITER_TOKENS = 4096`. Rows are grouped into `128`-token length bins before slicing into micro-batches (`MB_TOKENS = 4096`, `MB_PAD = 8192`), then sorted by adapter slot within each micro-batch so each adapter owns one contiguous `[s, e)` slice:

1. **Base Weight Fusion (`Base.__init__`)**: Concatenates `q/k/v_proj` → `qkv_proj` and `gate/up_proj` → `gate_up_proj`, cutting base linear GEMMs from `7 → 4` per layer (`196 → 112` across 28 layers).
2. **Pure-Tensor Leaf Compilation (`Forward.__init__`)**: `_rms_impl`, `_qk_norm_rope_impl`, and `_silu_mul_impl` are pure-tensor functions compiled via `torch.compile(..., dynamic=True)` (`0.59 s` warmup, `1.11×–1.42×` speedup, zero Python `Adapter` objects inside compiled graphs so zero Dynamo graph breaks).
3. **Contiguous Adapter Slabs (`Adapter`)**: Instead of `392` separate per-layer tensors, weights are packed per target into `[n_layers, ...]` fp32 slabs (`≤ 14` AdamW tensors), initialized in exact `(layer, target)` Kaiming-uniform order. Cast/unscale/clip/fused-AdamW launch counts drop by ~`28×`.
4. **Three-Way Hybrid Multi-LoRA Dispatch (`TritonSGMVOp` + `_TileGroup` + Fused `N≤3` `F.linear`)**:
   - **Fused segmented GEMM (`TritonSGMVOp`, gated `r ≤ 32`)**: Fuses short multi-adapter tiles directly inside custom Triton kernels (`+6.6%` on `tiny_n8`, `2,982 → 3,180 tok/s`).
   - **Short-segment batched `torch.bmm` (`len(act) ≥ 4` and `avg_seg_len ≤ 384`, fallback when `r > 32`)**: `_TileGroup` pads tiles to `M ≤ LORA_TILE_MAX = 512`, keeping every `Tiny` segment in one tile (`+8.6%` on `tiny_n8`).
   - **Long / few-adapter path (`1–3` adapters, e.g. `Steady` & `Burst`)**: Concatenates `[A_q, A_k, A_v]` and `[A_gate, A_up]` into a single `F.linear` per segment (`+4.1%` at `N=1 bs=1`, `+2.5%` at `N=2 bs=8`, `0.00e+00` CPU parity delta).

#### 4.2 Eliminating Logits Traffic via `TritonChunkedCE` & `VocabChunkedCE(V=8192)`

Stage profiling in `dev-v11` (`sec_profile`) revealed host prep (`Batch` + H2D) was only **`0.2%–0.3%`** (`0.4–4.8 ms`), while `98.5%` was GPU forward/backward — dominated by Cross-Entropy over `Qwen3-0.6B`'s `V = 151,936` vocabulary (`lm_head = 311.2 MB` fp16). Replacing PyTorch's fp32 logit chain (`23.03 GB` HBM per `2,048` tokens) with custom in-place Triton kernels (**`TritonChunkedCE`**, `156.88 → 85.92 ms`), and then streaming vocabulary slices via online logsumexp in **`VocabChunkedCE(V_CHUNK=8192)`**, cut CE fwd+bwd further to **`82.05 ms`**, slashed activation peak VRAM **`1.73 GB → 1.22 GB` (`−0.51 GB`)**, and preserved **`0.0` loss and gradient delta**.

#### 4.3 Rejected Turing (`sm_75`) Bets & Engineering Postmortems

1. **`torch.compile` on Whole Blocks (`_single_layer_impl`, `dev-v9`)**: Passing `B: int, L: int` caused Dynamo to recompile on changing sequence lengths (`recompile_limit = 8`), stalling `st-05` (`39/40` SLA, `240 s` warmup); a `B, L`-free split cost `50.4 s` warmup for only `+3%` gain and was removed.
2. **Unpadded Packed Attention on T4 (`dev-v11` / `dev-v14`)**: `flex_attention` OOM'd T4's 64 KB SRAM; `[1, H, T, D]` additive-bias SDPA regressed `439.4 → 697.2 ms` (`+59%`); and custom pure-Triton `VarlenFlashAttention` (`32×32`) ran `1,985.77 ms` vs `446.15 ms` padded SDPA (`0.225×`).
3. **`N=1` CUDA Graphs (`dev-v11`–`dev-v17`)**: Locked `876 MB` in private CUDA pools and required `fp32` leaf grad proxies to avoid `fp16` overflows; gated off (`SOUP_N1_GRAPH=0`) by default.
4. **Windowed Length-Grouped Epoch Ordering (`dev-v12`, Rule 1.4 check)**: Cut train time `−22.4%`, **but** drifted Burst 3-job mean validation loss to `+0.00653` (too close to the `+0.010` gate), so `SOUP_SHUFFLE_MODE=torch` random epoch shuffling stayed default (`max Δ = 0.0443`).

*[Insert Figure 4: `docs/assets/04_t4_kernels_and_quality.png` — Tesla T4 Kernel Benchmarks and 186-Adapter Quality Distribution]*

---

### 5. Compliance Audit, Isolation, Quality & Reproducibility

#### Competition Compliance Checklist (Brief §1.1, §5.1, §5.3)

| Requirement | Verified Status | Evidence in Frozen `c23e426` / `v12` |
|---|---|---|
| Four HTTP endpoints + strict `404` boundary | **PASS** | `POST /v1/jobs`, `GET /v1/jobs/{id}`, `GET .../adapter`, `GET /v1/stats` (`api checks: pass=True`) |
| Frozen `fp16` `Qwen/Qwen3-0.6B` + PEFT tar export | **PASS** | Unquantized fp16 base (`Base`), 2-file root `.tar` (`adapter_config.json`, `adapter_model.safetensors`) |
| Exact Soup formatting & training rules (§1.3–1.4) | **PASS** | `soup-cli==0.78.0` (`build_assistant_only_labels`), AdamW `(0.9, 0.999)`, `wd=0.01`, clip `1.0`, every step run |
| Fresh training & zero cross-job / canary leakage | **PASS** | Adapters freed on export; canary `≤ 0.00036`, canary A `7.3138 → 1.1649`, garbage Δ `7.93e-5`, `suspect_reuse: []` |
| Offline-after-readiness & no harness inspection | **PASS** | `run.sh` downloads snapshot pre-readiness, exports `HF_HUB_OFFLINE=1`; zero HTTP client libs or harness path refs in `solution/` |

- **Verification & Reproduction**:
  - Local CPU suite (`HF_HUB_OFFLINE=1 uv run pytest -v`): **`38 passed`**.
  - Regenerate notebook: `uv run python tools/make_notebook.py --commit c9e6d8800363f44da9ee5fd0cb7f9009aee7e43d --user javohirmx --mode full`
  - Regenerate figures from downloaded Kaggle kernel outputs (`local/`): `uv run --with matplotlib python tools/make_writeup_charts.py`

---

### 6. Complete Hypothesis Table

Every open-seed stand, sweep, and T4 microbenchmark (`v5` `1.821` → `v6` `1.926` → `dev-v12` `1.919` → `v8` `1.927` → `v10` `1.929` → `v12` `1.933` → `v18-turbo` **`1.941`**). Rejected hypotheses stay.

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | A shared step of N adapters beats sequential training on tokens/s per GPU | `tools/bench.py` `shared` & `tiny_shared`, N ∈ {1..24} on T4 | `shared`: `4204` (`N=1`) → `2957` (`N=24`); `tiny_shared`: `1092` (`N=1`) → `2356 tok/s` (`N=8`) | Rejected for large-batch FLOPs (`bs=8`), confirmed for small-batch occupancy (`Tiny`) |
| 2 | Saving per-token `lse` and shrinking `CE_CHUNK` to `256` speeds up PyTorch `ChunkedCE` | `bench.py` `mb` (`v8` `512` vs `v10` `256`) + full stands | `mb=4096` rose `2936 → 3361 tok/s` (`+14.5%`), peak `11.61 → 10.92 GB` | Confirmed |
| 3 | 128-token length-bucketed micro-batching suffices without cross-example packing | Full open-seed stands (`v6`–`v8`) | `186/186` in SLA, Score `1.911–1.927` | Confirmed |
| 4 | Gradient checkpointing enables a larger token budget that outweighs recompute | `bench.py` `mb` with/without `grad_ckpt` | No ckpt `4096`: `3361 tok/s`; ckpt `12288`: `1635 tok/s` (`5.44 GB`) | Rejected |
| 5 | Co-scheduling batch tokens inside fast steps (`BATCH_FILL ∈ {1024..4096}`) beats pure fast (`0`) | `--sweep` (`6d4e92a`, Steady/Tiny) + `--probes` (`44b0f9e`, `fill=2048` full stand) | `fill=2048` raised Tiny `1.932 → 2.032×`, **but** blew Tiny `fast_p95` `0.72 → 3.18` (`1.823` full-stand p95) | Rejected |
| 6 | Running a separate capped batch step after fast (`BATCH_GAP ∈ {512, 1024}`) recovers tail safely | `--gap` repeated drives (`c4ae4e7`, `gap=0, 512, 1024`) | `gap=1024` gained `< 3 s` (`181.5–182.1 s` vs `184.8 s`) while blowing Tiny `p95` `0.80 → 1.79–1.84` | Rejected |
| 7 | Topping up tiny fast steps with small batch steps (`FAST_FILL_TO=384`) protects `p95` | `dev-v10` `--exp-suite` (`7f37f69`, `cfg-c-topup-5120`) | Tiny reached `2.118×`, **but** `fast_p95` hit `0.914` (rejected by `0.85` gate) | Rejected |
| 8 | Splitting the Mixed tail job across both GPUs cuts makespan | Measured Mixed arrival horizon (`334.1 s` last arrival vs `338.1 s` finish) | Within `1.2%` (`98.8%`) of the `0 ms` arrival ceiling | Not used |
| 9 | Per-adapter `INIT_SCALE=4096` + `GROWTH_INTERVAL=100` eliminates overflow retries cleanly | Full stands (`stand_quality.py` + `/v1/stats`) | `0` overflows across `5,728` steps (`v12`, down from `18` at `65536`); mean Δ `−0.0024..+0.0010` | Confirmed |
| 10 | fp16 compute on fp32 contiguous LoRA slabs matches PEFT quality | CPU parity (`< 1e-3` grads) + 186-adapter `quality.json` | Max Δ `0.0443` (`< 0.10`), scenario mean Δ `≤ +0.0010` (`≤ 0.01`) | Confirmed |
| 11 | `torch.compile(dynamic=True)` on pure-tensor leaf ops beats eager without recompiling; layer compile fails | `bench.py` `compile` (`44b0f9e`) & `compile_stress` (`7f37f69`) | Leaf ops: `0.59 s` warmup (`1.11×–1.42×`); `_single_layer` stalled `st-05` (`39/40`); split took `50.4 s` for `+3%` | Confirmed for leaf ops; rejected for layer compile |
| 12 | Gating tiled `torch.bmm` to short segments (`avg_seg_len ≤ 384`, `N ≥ 4`) outperforms ungated `bmm` | `bench.py` `shared` (`v8` ungated vs `v9`/`v10` gated) + full stands | `shared n=4..24` jumped `2529–2812 → 2953–3080 tok/s` (`+17%`); Burst wait fell `267 s → 219 s` | Confirmed |
| 13 | Central pull-queues + idle-GPU work-stealing + `_rr` + LRSF balance GPUs and drain Burst early | Full stands (`v5` `1.821` → `v6` `1.926` → `v8` `1.927`) | `19` migrations; GPU busy balanced `805/677 s → 674.4/673.7 s` (`−133.6 s` vs `v8-dev`); Burst wait `212 s` | Confirmed |
| 14 | Raising `MB_TOKENS` and `ITER_TOKENS` to `5120` improves 2-job Steady packing | `bench.py` `mb` + `Steady/Tiny` sweep (`dev-v10`) | `5120` (`13.68 GB`, `0` OOMs) scored Steady `1.653×` vs `1.654×`, Tiny `2.104×` vs `2.107×` | Rejected |
| 15 | Built-in Triton in-place fp16 `TritonChunkedCE` (`ce_chunk=1024`) eliminates fp32 logit HBM traffic | `bench.py` `kernels` (`dev-v11`) + `dev-v12` / `v8` stands | `2048`-tok CE dropped `156.88 → 85.92 ms` (`1.83×`, `0.0` loss/grad diff, `1.73 GB`); `v12` `1.919`, `p95=0.527` | Confirmed |
| 16 | Fusing QKV/GateUp `A` projections (`torch.cat` + single `F.linear`) accelerates `1–3` adapter batches | `bench.py` `kernels` (`_FusedSingleForward`) + CPU parity test | `N=1 bs=1`: `167.2 → 160.6 ms` (`+4.1%`); `N=2 bs=8`: `1453 → 1418 ms` (`+2.5%`); diff `0.00e+00` | Confirmed |
| 17 | Asynchronous CPU host-prep / H2D stream overlap reduces GPU idle bubbles | `bench.py` `profile` across 5 regimes (`dev-v11`) | Host prep took only `0.4–4.8 ms` (`0.2%–0.3%` of iter); `98.5%` is GPU compute | Rejected |
| 18 | Unpadded block-diagonal SDPA / `flex_attention` or `N=1` CUDA Graphs speed up Hetero & Tiny | `bench.py` `kernels` (`dev-v11`, `dev-v13`) on T4 `sm_75` | `packed_bias` `697 vs 439 ms`; `flex_attention` OOM'd 64 KB SRAM; `CUDAGraph` `bs=2` `+7%` but locked `876 MB` (`bs=1` failed) | Rejected |
| 19 | Windowed length-grouped epoch batching (Rule 1.4) reduces padding safely | `bench.py` `pack_ab` (`12` jobs evaluated on GPU 1, `dev-v12`) | `len_exact_0.0` cut `pad_ratio` `1.592 → 1.039` (`109.1 → 84.7 s`, `−22.4%`), **but** Burst 3-job mean Δ drifted `+0.00653` | Rejected |
| 20 | Raising `_TileGroup` `SOUP_LORA_TILE_MAX` `128 → 512` removes `tile_seg` gather autograd on Tiny | `bench.py` `v13` (`tiny_n8`, `ba9df7a`) + `v8` stand (`bb869fa`) | `tiny_n8` rose `704.1 → 648.1 ms` (`2,687 → 2,919 tok/s`, `+8.6%`); `v8` hit `1.927`, Tiny `2.132×`, `fast_p95=0.517` | Confirmed |
| 21 | `VocabChunkedCE(8192)` + `TritonSGMVOp(r≤32)` reduce CE HBM traffic and short-tile LoRA overhead on T4 | `bench.py` `v14` (`dev-v14`, `c552efd`) | `VocabChunkedCE(8192)`: `82.05 vs 84.55 ms`, peak **`1.22 vs 1.73 GB` (`−0.51 GB`)**, `0.0` diff; `TritonSGMV`: `tiny_n8` **`2,982 → 3,180 tok/s` (`+6.6%`)** | Confirmed |
| 22 | Pure-Triton `VarlenFlashAttention` (`32×32`, `num_stages=1`) beats padded SDPA on `Hetero` | `bench.py` `v14` (`dev-v14`, `c552efd`) | Parity clean (`0.00098` fwd), **but** `1,985.77 ms` vs `446.15 ms` padded SDPA (`0.225×`) on Turing `sm_75` | Rejected |
| 23 | `SOUP_SHUFFLE_MODE=torch` tightens quality variance vs Python `random.shuffle` | `v14_quality_rng` (`dev-v14`) + `v10`/`v12` 186-adapter `quality.json` | `ti-59` `+0.0681 → +0.0231`, `ti-04` `+0.0530 → +0.0021`; all 186 adapters `max Δ ≤ 0.0443` (`v12`) | Confirmed |
| 24 | 2-GPU Elastic Step-Splitting (`SPLIT_MIN_TOKENS=1536`) + `PREEMPT_EVICT=1` cut `Burst` wait and GPU busy time | `v14_split_step` (`dev-v16`/`dev-v17`) + `v10`/`v12` stands (`c9e6d88`) | `1.37×–1.57×` single-step (`bs=8`), `1.21×–1.36×` (`bs=4`); **`v12`: `1.933` (`p95=0.508`, `Burst 3.168×`, wait `190 s`, `1,154.7 s` total busy, `0` overflows)** | Confirmed |
| 25 | Static-buffer `N=1` CUDA Graphs (`StaticGraphRunner`) speed up solo `Tiny` steps cleanly | `bench.py` `v18_cudagraph` / `v18_cg_diag` (`dev-p1`–`dev-p1_3`) on T4 | `proxy_no_graph` had `0` overflows (`0.00025` diff), **but** all `torch.cuda.CUDAGraph` modes hit `ovf_g=1` & locked `10.94 GiB` (`SOUP_N1_GRAPH=0`) | Rejected (`0`) |
| 26 | `xformers` varlen attention (`cutlass_varlen_attn`) + Adaptive CE (`triton_full ≤ 512`, `VocabCE 8K > 512`) beat padded SDPA across all regimes | `bench.py` `v18` (`dev-p1`, `dev-p1_1`) + Phase 2B & Phase 3 stands | `4.18×` 28L attn (`o_diff=0.0`); E2E: Hetero `+21.2%`, Steady `+9.7%`, Tiny `+6.0%`; peak VRAM dropped **`10.84 → 7.12 GB`** | Confirmed (`auto`) |
| 27 | Flat `SplitShmPool` shared-memory IPC (`SOUP_IPC_SHM=1`, `SPLIT_MIN_TOKENS=1280`) eliminates split-step pickling overhead | `v18_shm_split` (`dev-p1_2`) + `dev-p3` full stand | `steady_bs8` **`559.7 → 344.1 ms` (`1.63×`)**, `hetero_bs4` **`1.49×`** (`−102..116 ms` IPC, `0.00018` parity); `dev-p3`: **`1.941`, `p95=0.485`, `1,087.9 s` busy** | Confirmed |
| 28 | Aggressive `MULTI_STEAL=1` + `REQUEUE_UNSTARTED=1` (`COOLDOWN=0.15`) + `FusedAddRMSNorm` / `fused_clip_and_adamw` further improve throughput | Phase 1 E2E ladder (`dev-p1_1`) + Phase 2A ablation (`dev-p2a` v25) | `2A` spiked migrations (`89`) & regressed geomean (`1.6342` vs `1.6391`); Triton norm/AdamW didn't beat `torch.compile` + fused `AdamW` | Rejected (`0`) |

---

### 7. Third-Party Code and Licences

| Component | Purpose | Licence |
|---|---|---|
| [soup-cli 0.78.0](https://pypi.org/project/soup-cli/) | Reference Alpaca formatting and assistant-only labels (`build_assistant_only_labels`) | Apache-2.0 |
| [Hugging Face transformers](https://github.com/huggingface/transformers) & [tokenizers](https://github.com/huggingface/tokenizers) | Tokenizer loading and chat-template application | Apache-2.0 |
| [Hugging Face PEFT](https://github.com/huggingface/peft) & [safetensors](https://github.com/huggingface/safetensors) | PEFT adapter serialization schema (`adapter_config.json`, `adapter_model.safetensors`) | Apache-2.0 |
| [Hugging Face huggingface_hub](https://github.com/huggingface/huggingface_hub) | Pre-readiness offline model snapshot download (`Qwen/Qwen3-0.6B`) | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) & [Triton](https://github.com/triton-lang/triton) | Tensor execution, TorchInductor compilation, and in-place fp16 `ChunkedCE` / `VocabChunkedCE` / `TritonSGMVOp` kernels | BSD-3-Clause / MIT |
| [FastAPI](https://github.com/fastapi/fastapi) & [Uvicorn](https://github.com/encode/uvicorn) | HTTP API server | MIT / BSD-3-Clause |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Frozen fp16 base model weights | Apache-2.0 |
| Competition Harness (`soup_ref.py`, `stand_*.py`) | Scenario driving and scoring only (not packaged in `solution/`) | As published with competition brief |

All coordinator, queuing, work-stealing, elastic step-splitting, multi-LoRA batching, Triton cross-entropy/SGMV kernels, and unit-test code in `solution/service/`, `tools/`, and `tests/` is original for this submission.

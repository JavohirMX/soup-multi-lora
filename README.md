# Multi-LoRA fine-tuning service (Soup backend track)

A FastAPI service that keeps **one frozen fp16 Qwen/Qwen3-0.6B** resident per T4 and trains many users' LoRA adapters
together. Score target: ≥ 1.2× the baseline's jobs-on-time per GPU-hour across the four open-seed scenarios.

- Competition: [soup-backend-multi-lora](https://www.kaggle.com/competitions/soup-backend-multi-lora)
- Code: [github.com/JavohirMX/soup-multi-lora](https://github.com/JavohirMX/soup-multi-lora)
- Submission notebook: [javohirmx/soup-multi-lora-service](https://www.kaggle.com/code/javohirmx/soup-multi-lora-service)
- Dev notebook: [javohirmx/soup-multi-lora-dev](https://www.kaggle.com/code/javohirmx/soup-multi-lora-dev)

## Layout

```
solution/          # what run_stand.sh starts (bash run.sh)
  run.sh           # pin deps, download model offline, start the service
  service/         # FastAPI + workers + packed multi-LoRA engine
tools/             # make_notebook.py, bench.py
tests/             # formatting / forward-backward / isolation / export (CPU)
local/             # downloaded notebook, harness kit, brief (machine-local, not in git)
```

## Local (CPU, Mac)

```bash
uv sync --python 3.13
HF_HUB_OFFLINE=1 uv run pytest -q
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
SHA=$(git rev-parse HEAD)
uv run python tools/make_notebook.py --commit "$SHA" --user javohirmx --mode full
kaggle kernels push -p notebook/soup-multi-lora-service          # run full harness
# or save without running, then click Run All in the UI:
kaggle kernels push -p notebook/soup-multi-lora-service --no-run

uv run python tools/make_notebook.py --commit "$SHA" --user javohirmx --mode dev \
  --bench --scenarios steady,tiny --iso
kaggle kernels push -p notebook/soup-multi-lora-dev
```

## Design (short)

- One worker process per GPU; base model loaded once in fp16.
- Tokens of all active jobs are packed into micro-batches; each linear is `y = Wx + scale·B(Ax)` over contiguous
  per-adapter segments. Attention only scatters into a right-padded `[B, L]` layout (causal SDPA, T4-friendly).
- Loss: gather hidden states at answer positions, chunked `lm_head` CE in fp32; each row weighted by
  `1 / N_answer_tokens(step)` so micro-batching matches a full step (confirmed by the organizers).
- Per-adapter fp32 AdamW (0.9, 0.999), wd 0.01, clip 1.0, per-adapter GradScaler-style loss scale with retry.
- Scheduler: fast jobs first, then earliest deadline; continuous joining of new jobs between iterations.
- Export: PEFT `adapter_config.json` + `adapter_model.safetensors` as a two-file tar.

Formatting is bit-identical to `soup-cli==0.78.0` (`build_assistant_only_labels`). See [WRITEUP.md](WRITEUP.md).

#!/usr/bin/env bash
# Starts the multi-LoRA service on 127.0.0.1:8000. Network is used only here, before readiness.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=$(command -v python3 || command -v python)

if ! command -v uv >/dev/null 2>&1; then
  "$PY" -m pip install -q "uv==0.10.8"
fi
# keep the image's CUDA build of torch: pin it so no dependency can pull another one
"$PY" -c 'import torch; print("torch==" + torch.__version__)' > /tmp/soup-constraints.txt
if ! uv pip install --system --python "$PY" -q -r requirements.txt -c /tmp/soup-constraints.txt; then
  "$PY" -m pip install -q -r requirements.txt -c /tmp/soup-constraints.txt
fi
# torchao 0.10 from the image breaks LoRA in current PEFT
uv pip uninstall --system --python "$PY" -q torchao 2>/dev/null || "$PY" -m pip uninstall -y -q torchao 2>/dev/null || true

if [ "${SOUP_VARLEN_BACKEND:-auto}" = "xformers" ] || [ "${SOUP_VARLEN_BACKEND:-auto}" = "auto" ] || [ "${SOUP_INSTALL_XFORMERS:-0}" = "1" ]; then
  if ! "$PY" -c 'import xformers.ops' >/dev/null 2>&1; then
    uv pip install --system --python "$PY" -q --only-binary=:all: xformers mslk --index-url https://download.pytorch.org/whl/cu130 -c /tmp/soup-constraints.txt 2>/dev/null \
      || "$PY" -m pip install -q --only-binary=:all: xformers mslk --index-url https://download.pytorch.org/whl/cu130 -c /tmp/soup-constraints.txt \
      || true
  fi
fi

# The full snapshot, including README/LICENSE/.gitattributes. A partial download makes current
# huggingface_hub reject the cache once HF_HUB_OFFLINE is set.
"$PY" - <<'EOF'
from huggingface_hub import snapshot_download
open("/tmp/soup-model-path", "w").write(snapshot_download("Qwen/Qwen3-0.6B"))
EOF
export SOUP_MODEL_PATH="$(cat /tmp/soup-model-path)"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "${SOUP_ADAPTER_DIR:-/tmp/soup-adapters}"
exec "$PY" -m service.main

"""Adapter export in the exact layout PeftModel.from_pretrained expects: a tar of adapter_config.json and
adapter_model.safetensors at the root, nothing else."""
from __future__ import annotations

import io
import json
import os
import tarfile

from safetensors.torch import save

BASE_MODEL = "Qwen/Qwen3-0.6B"


def adapter_config(r, alpha, targets):
    try:
        from peft import LoraConfig
        cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=sorted(targets), lora_dropout=0.0, bias="none",
                         task_type="CAUSAL_LM", base_model_name_or_path=BASE_MODEL, inference_mode=True)
        d = cfg.to_dict()
        d = {k: (sorted(v) if isinstance(v, set) else v) for k, v in d.items()}
        d["peft_type"] = "LORA"
        if hasattr(d.get("task_type"), "value"):
            d["task_type"] = d["task_type"].value
        return d
    except Exception:
        return {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": BASE_MODEL, "r": r,
                "lora_alpha": alpha, "target_modules": sorted(targets), "lora_dropout": 0.0, "bias": "none",
                "fan_in_fan_out": False, "init_lora_weights": True, "inference_mode": True, "use_rslora": False,
                "use_dora": False, "modules_to_save": None}


def build_tar(state: dict, r, alpha, targets) -> bytes:
    files = {"adapter_config.json": json.dumps(adapter_config(r, alpha, targets), indent=2, default=str).encode(),
             "adapter_model.safetensors": save(state, metadata={"format": "pt"})}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in files.items():
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode = len(data), 0o644
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def write_tar(path, state, r, alpha, targets):
    data = build_tar(state, r, alpha, targets)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return len(data)

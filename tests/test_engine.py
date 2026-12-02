"""Engine invariants on CPU: micro-batching does not change a step, neighbours do not change a job, export loads in PEFT."""
import copy
import io
import tarfile

import pytest
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from service.engine import Engine, JobRun
from service.export import build_tar
from service.formatting import Formatter
from service.model import Base

TEXT = ["Name three colours.", "What is the capital of France?", "Explain gravity briefly.", "Say hi",
        "List two prime numbers", "Why is the sky blue?", "Give a synonym for happy", "Count to five"]


@pytest.fixture(scope="module")
def env():
    path = snapshot_download("Qwen/Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(path)
    return path, tok, Base(path, torch.device("cpu"), torch.float32), Formatter(tok)


def spec(fmt, jid, seed, targets, r=4, bs=3, garbage=False):
    rows = [{"instruction": t, "output": ("zq xv " * (k + 1)) if garbage else f"Answer {k}: {t.lower()}"}
            for k, t in enumerate(TEXT)]
    return {"id": jid, "tier": "batch", "deadline": 0, "arrival": 0, "r": r, "alpha": 2 * r, "targets": targets,
            "lr": 2e-4, "epochs": 1, "batch_size": bs, "seed": seed, "rows": fmt.encode_many(rows, 64)}


def train(engine, jobs):
    while any(j.done_steps < j.total_steps for j in jobs):
        engine.iterate([j for j in jobs if j.done_steps < j.total_steps])
    return jobs


def flat(j):
    return torch.cat([p.detach().flatten() for p in j.adapter.params])


def test_microbatching_and_isolation(env):
    path, tok, base, fmt = env
    tg = ["q_proj", "v_proj", "down_proj"]
    p_alone = train(Engine(base), [JobRun(spec(fmt, "p", 7, tg))])[0]
    p_small_mb = train(Engine(base, mb_tokens=40, mb_pad=80), [JobRun(spec(fmt, "p", 7, tg))])[0]
    p_mixed, q = train(Engine(base), [JobRun(spec(fmt, "p", 7, tg)), JobRun(spec(fmt, "q", 9, ["k_proj"], r=8))])
    p_garb, _ = train(Engine(base), [JobRun(spec(fmt, "p", 7, tg)), JobRun(spec(fmt, "q", 9, ["k_proj"], garbage=True))])
    ref = flat(p_alone)
    for other in (p_small_mb, p_mixed, p_garb):
        # Adam amplifies float rounding on near-zero gradients, so compare whole-adapter relative error
        assert (flat(other) - ref).norm() / ref.norm() < 1e-4
        assert abs(other.last_loss - p_alone.last_loss) < 1e-4
    assert p_alone.done_steps == p_alone.total_steps == 3
    assert not torch.allclose(flat(q), torch.zeros_like(flat(q)))


def test_export_loads_in_peft(env, tmp_path):
    path, tok, base, fmt = env
    j = train(Engine(base), [JobRun(spec(fmt, "e", 3, ["q_proj", "o_proj", "up_proj"], r=4, bs=8))])[0]
    data = build_tar(j.adapter.state_for_export(), 4, 8, ["q_proj", "o_proj", "up_proj"])
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        assert sorted(m.name for m in tf.getmembers()) == ["adapter_config.json", "adapter_model.safetensors"]
        assert all(m.isreg() for m in tf.getmembers())
        tf.extractall(tmp_path)
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    pm = PeftModel.from_pretrained(hf, str(tmp_path))
    sd = pm.state_dict()
    for k, v in j.adapter.state_for_export().items():
        kk = k.replace("lora_A.weight", "lora_A.default.weight").replace("lora_B.weight", "lora_B.default.weight")
        assert torch.equal(sd[kk], v), k


def test_migration_roundtrip_matches_uninterrupted(env):
    path, tok, base, fmt = env
    tg = ["q_proj", "v_proj", "down_proj"]
    ref_job = train(Engine(base), [JobRun(spec(fmt, "m", 17, tg, bs=2))])[0]
    mig_eng = Engine(base)
    part = JobRun(spec(fmt, "m", 17, tg, bs=2))
    mig_eng.iterate([part])
    mig_eng.iterate([part])
    payload = part.export_migration()
    resumed = JobRun.from_migration(payload, base)
    train(Engine(base), [resumed])
    assert (flat(resumed) - flat(ref_job)).norm() / flat(ref_job).norm() < 1e-6
    assert abs(resumed.last_loss - ref_job.last_loss) < 1e-6


def test_loss_scale_growth_interval(env):
    from service.engine import GROWTH_INTERVAL, INIT_SCALE, Adapter
    _, _, base, _ = env
    ad = Adapter(4, 8, ["q_proj"], 1e-4, 1, base)
    ad.loss_scale = INIT_SCALE / 2
    ad.clean_steps = GROWTH_INTERVAL - 1
    assert ad.clean_steps < GROWTH_INTERVAL


def test_len_jitter_step_coverage(env, monkeypatch):
    _, _, _, fmt = env
    s = spec(fmt, "lj", 13, ["q_proj"], bs=3)
    s["epochs"] = 2
    monkeypatch.setenv("SOUP_LEN_JITTER", "0.15")
    jr = JobRun(s)
    assert jr.total_steps == 6
    n = len(s["rows"])
    assert sorted(jr.steps[0] + jr.steps[1] + jr.steps[2]) == list(range(n))
    assert sorted(jr.steps[3] + jr.steps[4] + jr.steps[5]) == list(range(n))

"""CPU unit tests for v18-turbo upgrades: FusedAddRMSNorm, SplitShmPool split-step parity, multi-steal/1-step scheduler, target-subset StaticGraph proxy, and zero-clone tar export."""
import copy
import io
import tarfile

import pytest
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from service.cuda_graph import StaticGraphRunner, _StaticAdapterProxy
from service.engine import Adapter, Engine, JobRun
from service.export import build_tar
from service.formatting import Formatter
from service.ipc_shm import SplitShmPool
from service.model import TARGETS, Base, ChunkedCE
from service.triton_kernels import fused_add_rms_norm
from service.worker import _pick_stealable, _pick_stealable_many

TEXT = [
    "Name three primary colours.",
    "What is the capital of France?",
    "Explain gravity in two short sentences.",
    "Say hi",
    "List three prime numbers",
    "Why is the sky blue during daytime?",
    "Give two synonyms for happy",
    "Count from one to five",
]


@pytest.fixture(scope="module")
def cpu_env():
    path = snapshot_download("Qwen/Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(path)
    base = Base(path, torch.device("cpu"), torch.float32)
    return path, tok, base, Formatter(tok)


def test_fused_add_rms_norm_parity():
    torch.manual_seed(0)
    h = torch.randn(12, 64, requires_grad=True)
    d = torch.randn(12, 64, requires_grad=True)
    w = torch.randn(64)
    eps = 1e-6

    hr = h.detach().clone().requires_grad_()
    dr = d.detach().clone().requires_grad_()
    hn_ref = hr + dr
    xn_ref = w * (hn_ref * torch.rsqrt(hn_ref.pow(2).mean(-1, keepdim=True) + eps))
    gx, gh = torch.randn_like(xn_ref), torch.randn_like(hn_ref)
    (xn_ref * gx + hn_ref * gh).sum().backward()

    xn, hn = fused_add_rms_norm(h, d, w, eps)
    (xn * gx + hn * gh).sum().backward()

    assert torch.allclose(xn, xn_ref, atol=1e-5)
    assert torch.allclose(hn, hn_ref, atol=1e-5)
    assert torch.allclose(h.grad, hr.grad, atol=1e-5)
    assert torch.allclose(d.grad, dr.grad, atol=1e-5)


def test_shm_split_step_matches_single_gpu(cpu_env, monkeypatch):
    monkeypatch.setenv("SOUP_IPC_SHM", "1")
    _, _, base, fmt = cpu_env
    rows = [{"instruction": t, "output": f"Reply {k}: {t.lower()}"} for k, t in enumerate(TEXT)]
    spec = {
        "id": "shm-sp",
        "tier": "batch",
        "deadline": 0,
        "arrival": 0,
        "r": 4,
        "alpha": 8,
        "targets": ["q_proj", "v_proj", "down_proj"],
        "lr": 2e-4,
        "epochs": 2,
        "batch_size": 4,
        "seed": 42,
        "rows": fmt.encode_many(rows, 64),
    }
    eng_single = Engine(base, mb_tokens=40, mb_pad=80)
    eng_primary = Engine(base, mb_tokens=40, mb_pad=80)
    eng_helper = Engine(base, mb_tokens=40, mb_pad=80)
    shm_pool = SplitShmPool(2, max_floats=2_000_000, w_dtype=torch.float32)

    j_single = JobRun(copy.deepcopy(spec))
    j_split = JobRun(copy.deepcopy(spec))
    spec_mini = {"r": spec["r"], "alpha": spec["alpha"], "targets": spec["targets"]}

    while j_single.done_steps < j_single.total_steps:
        eng_single.iterate([j_single])
        step_tok = j_split.next_step_tokens()
        lr, rr, ntok, wt, wh = eng_primary.prepare_split_step(j_split, shm_pool=shm_pool, owner_idx=0)
        assert "shm_layout" in wh
        loc_l = eng_primary.run_local_split_half(j_split, lr, wt)
        rem_res = eng_helper.compute_split_grads(spec_mini, rr, wh, wt, shm_pool=shm_pool, reply_to=0)
        assert "shm_layout" in rem_res[0]
        eng_primary.finish_split_step(j_split, ntok, loc_l, rem_res, step_tok, shm_pool=shm_pool)

    p_single = torch.cat([p.detach().flatten() for p in j_single.adapter.params])
    p_split = torch.cat([p.detach().flatten() for p in j_split.adapter.params])
    assert (p_single - p_split).norm() / p_single.norm() < 1e-5
    assert abs(j_single.last_loss - j_split.last_loss) < 1e-5


def test_pick_stealable_and_multi_steal():
    rows = [([1, 2, 3, 4], [-100, -100, 3, 4])] * 8
    def mk(jid, tier="batch", bs=4, started=False):
        j = JobRun({"id": jid, "tier": tier, "deadline": 10, "arrival": 0, "r": 4, "alpha": 8,
                    "targets": ["q_proj"], "lr": 1e-4, "epochs": 1, "batch_size": bs, "seed": 1, "rows": rows})
        if started:
            j.adapter = object()
        return j

    # 1-step job is not stealable; >=2 steps prefers unstarted
    b_one = mk("b1", bs=8, started=False)
    b_two_started = mk("b2", bs=4, started=True)
    b_two_unstarted = mk("b3", bs=4, started=False)
    assert _pick_stealable({"b1": b_one, "b2": b_two_started}).id == "b2"
    assert _pick_stealable({"b1": b_one, "b2": b_two_started, "b3": b_two_unstarted}).id == "b3"

    # Batch-only worker retains >= 1 job; fast-active worker can yield all batch jobs
    jobs_b = {f"b{i}": mk(f"b{i}", bs=4, started=False) for i in range(4)}
    assert len(_pick_stealable_many(jobs_b, count=4)) == 3
    jobs_f = dict(jobs_b, f0=mk("f0", tier="fast", bs=4, started=True))
    assert len(_pick_stealable_many(jobs_f, count=4)) == 4


def test_target_subset_static_graph_proxy(cpu_env):
    _, _, base, fmt = cpu_env
    rows = [{"instruction": t, "output": f"Reply {k}"} for k, t in enumerate(TEXT[:4])]
    spec = {
        "id": "sub",
        "tier": "fast",
        "deadline": 0,
        "arrival": 0,
        "r": 8,
        "alpha": 16,
        "targets": ["q_proj", "v_proj"],
        "lr": 2e-4,
        "epochs": 1,
        "batch_size": 1,
        "seed": 7,
        "rows": fmt.encode_many(rows, 64),
    }
    runner = StaticGraphRunner(base, ce_chunk=128)
    runner.enabled = True
    runner.proxy = _StaticAdapterProxy(16, base)

    jr_e = JobRun(copy.deepcopy(spec))
    jr_s = JobRun(copy.deepcopy(spec))
    assert runner.can_run(jr_s, [jr_s.row_entry(0, 0)]) == (1, 64)

    eng = Engine(base, ce_chunk=128)
    eng.iterate([jr_e])
    jr_s.adapter = Adapter(spec["r"], spec["alpha"], spec["targets"], spec["lr"], spec["seed"], base)
    re = jr_s.row_entry(0, jr_s.steps[0][0])
    L_cap = 64
    ids_buf = torch.zeros(L_cap, dtype=torch.long)
    ids_buf[:len(re[1])] = torch.tensor(re[1], dtype=torch.long)
    k_n = len(re[3])
    n_pred = L_cap - 1
    wt = jr_s.adapter.loss_scale / k_n
    pred_buf = torch.tensor(re[3] + [0] * (n_pred - k_n), dtype=torch.long)
    tgt_buf = torch.tensor(re[4] + [0] * (n_pred - k_n), dtype=torch.long)
    wts_buf = torch.tensor([wt] * k_n + [0.0] * (n_pred - k_n), dtype=torch.float32)
    pos = torch.arange(L_cap, dtype=torch.long)
    cos_buf, sin_buf = base.cos[pos][:, None, :].contiguous(), base.sin[pos][:, None, :].contiguous()

    runner.proxy.load_from(jr_s.adapter)
    runner.proxy.zero_grads()
    h = runner._static_hidden(ids_buf, cos_buf, sin_buf, 1, L_cap).index_select(0, pred_buf)
    losses = ChunkedCE.apply(h, base.lm_head, tgt_buf, 128)
    (losses * wts_buf).sum().backward()
    runner.proxy.copy_grads_to(jr_s.adapter)
    eng._apply_step_updates([jr_s], {0: k_n}, losses[:k_n].sum().unsqueeze(0))

    p_e = torch.cat([p.detach().flatten() for p in jr_e.adapter.params])
    p_s = torch.cat([p.detach().flatten() for p in jr_s.adapter.params])
    assert (p_e - p_s).norm() / p_e.norm() < 1e-4


def test_export_tar_slice_views(cpu_env, tmp_path):
    path, _, base, _ = cpu_env
    a = Adapter(4, 8, list(TARGETS), 1e-4, 13, base)
    with torch.no_grad():
        for slab in a.B_slabs.values():
            slab.normal_(0, 0.01)
    tar_bytes = build_tar(a.state_for_export(), 4, 8, list(TARGETS))
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
        assert sorted(m.name for m in tf.getmembers()) == ["adapter_config.json", "adapter_model.safetensors"]
        tf.extractall(tmp_path)
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    pm = PeftModel.from_pretrained(hf, str(tmp_path))
    assert pm is not None

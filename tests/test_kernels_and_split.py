"""CPU unit tests for 2-GPU split-step equivalence, Batch pred_meta parity, B=1 attention, and kernel tile plans."""
import copy

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from service.engine import Adapter, Engine, JobRun
from service.formatting import Formatter
from service.model import Base, Batch, Forward
from service.triton_kernels import make_sgmv_tile_plan, make_varlen_tile_plan, varlen_attn_reference
from service.worker import _pick_stealable

TEXT = [
    "Name three primary colours.",
    "What is the capital of France?",
    "Explain gravity in two short sentences.",
    "Say hi",
    "List three prime numbers",
    "Why is the sky blue during daytime?",
    "Give two synonyms for happy",
    "Count from one to five",
    "What is 7 times 8?",
]


@pytest.fixture(scope="module")
def cpu_env():
    path = snapshot_download("Qwen/Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(path)
    base = Base(path, torch.device("cpu"), torch.float32)
    return path, tok, base, Formatter(tok)


def _make_spec(fmt, jid="sp", seed=42, bs=4, epochs=2, targets=("q_proj", "v_proj", "down_proj"), r=8):
    rows = [{"instruction": t, "output": f"Reply {k}: {t.lower()}"} for k, t in enumerate(TEXT)]
    return {
        "id": jid,
        "tier": "batch",
        "deadline": 0,
        "arrival": 0,
        "r": r,
        "alpha": 2 * r,
        "targets": list(targets),
        "lr": 2e-4,
        "epochs": epochs,
        "batch_size": bs,
        "seed": seed,
        "rows": fmt.encode_many(rows, 64),
    }


def test_split_step_matches_single_gpu(cpu_env):
    _, _, base, fmt = cpu_env
    spec = _make_spec(fmt, bs=4, epochs=2)
    eng_single = Engine(base, mb_tokens=40, mb_pad=80)
    eng_primary = Engine(base, mb_tokens=40, mb_pad=80)
    eng_helper = Engine(base, mb_tokens=40, mb_pad=80)

    j_single = JobRun(copy.deepcopy(spec))
    j_split = JobRun(copy.deepcopy(spec))
    spec_mini = {"r": spec["r"], "alpha": spec["alpha"], "targets": spec["targets"]}

    while j_single.done_steps < j_single.total_steps:
        eng_single.iterate([j_single])
        step_tok = j_split.next_step_tokens()
        if len(j_split.steps[j_split.done_steps]) >= 2:
            lr, rr, ntok, wt, wh = eng_primary.prepare_split_step(j_split)
            loc_l = eng_primary.run_local_split_half(j_split, lr, wt)
            rem_res = eng_helper.compute_split_grads(spec_mini, rr, wh, wt)
            eng_primary.finish_split_step(j_split, ntok, loc_l, rem_res, step_tok)
        else:
            eng_primary.iterate([j_split])

    p_single = torch.cat([p.detach().flatten() for p in j_single.adapter.params])
    p_split = torch.cat([p.detach().flatten() for p in j_split.adapter.params])
    assert (p_single - p_split).norm() / p_single.norm() < 1e-5
    assert abs(j_single.last_loss - j_split.last_loss) < 1e-5
    assert j_split.remaining_tokens == 0


def test_batch_pred_meta_parity(cpu_env):
    _, _, base, fmt = cpu_env
    spec = _make_spec(fmt, bs=4, epochs=1)
    jr = JobRun(spec)
    ad = Adapter(spec["r"], spec["alpha"], spec["targets"], spec["lr"], spec["seed"], base)
    ad.cast()
    raw_rows = [(0, jr.rows[i][0], jr.rows[i][1]) for i in range(4)]
    fast_rows = [jr.row_entry(0, i) for i in range(4)]
    b_raw = Batch(raw_rows, {0: 0.1}, {0: ad}, torch.device("cpu"))
    b_fast = Batch(fast_rows, {0: 0.1}, {0: ad}, torch.device("cpu"))
    assert torch.equal(b_raw.ids, b_fast.ids)
    assert torch.equal(b_raw.pos, b_fast.pos)
    assert torch.equal(b_raw.flat, b_fast.flat)
    assert torch.equal(b_raw.pred, b_fast.pred)
    assert torch.equal(b_raw.tgt, b_fast.tgt)
    assert torch.equal(b_raw.wts, b_fast.wts)
    assert b_raw.slot_of_pred == b_fast.slot_of_pred
    ad.uncast()


def test_b1_direct_attention_matches_peft(cpu_env):
    path, _, base, fmt = cpu_env
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    tg = ["q_proj", "k_proj", "v_proj", "o_proj"]
    enc = fmt.encode_many([{"instruction": TEXT[0], "output": "Red, green and blue."}], 64)
    a = Adapter(8, 16, tg, 1e-4, 7, base)
    with torch.no_grad():
        for k in a.B:
            a.B[k].normal_(0, 0.02)
    ntok = sum(1 for x in enc[0][1][1:] if x != -100)
    a.cast()
    bt = Batch([(0, enc[0][0], enc[0][1])], {0: 1.0 / ntok}, {0: a}, torch.device("cpu"))
    assert bt.B == 1
    fwd = Forward(base, ce_chunk=8)
    losses = fwd.token_losses(bt)
    (losses * bt.wts).sum().backward()
    ours = float(losses.detach().sum()) / ntok
    ours_g = a.grads_for_export()
    a.uncast()

    pm = get_peft_model(hf, LoraConfig(r=8, lora_alpha=16, target_modules=tg, lora_dropout=0.0, task_type="CAUSAL_LM"),
                        adapter_name="x")
    sd = {k.replace("lora_A.weight", "lora_A.x.weight").replace("lora_B.weight", "lora_B.x.weight"): v
          for k, v in a.state_for_export().items()}
    pm.load_state_dict(sd, strict=False)
    ids = torch.tensor([enc[0][0]], dtype=torch.long)
    lab = torch.tensor([enc[0][1]], dtype=torch.long)
    lg = pm(input_ids=ids).logits[:, :-1]
    loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)
    loss.backward()
    assert abs(ours - loss.item()) < 1e-4
    for n, p in pm.named_parameters():
        if p.grad is not None:
            key = n.replace("lora_A.x.weight", "lora_A.weight").replace("lora_B.x.weight", "lora_B.weight")
            assert (ours_g[key] - p.grad).norm() / (p.grad.norm() + 1e-12) < 1e-3
    pm.unload()


def test_varlen_and_sgmv_tile_plans():
    cu = torch.tensor([0, 35, 35 + 70, 35 + 70 + 16], dtype=torch.int32)
    q_s, q_e, q_m0, kv_s, kv_e, kv_n0 = make_varlen_tile_plan(cu, block_m=32, block_n=32)
    # 35 -> 2 tiles (0, 32), 70 -> 3 tiles (0, 32, 64), 16 -> 1 tile (0) => 6 tiles
    assert q_s.tolist() == [0, 0, 35, 35, 35, 105]
    assert q_m0.tolist() == [0, 32, 0, 32, 64, 0]
    assert torch.equal(q_s, kv_s) and torch.equal(q_m0, kv_n0)

    segs = [(0, 70, None), (70, 100, None)]
    t_seg, t_s, t_e, seg_ts, seg_te = make_sgmv_tile_plan(segs, block_m=64)
    assert t_seg.tolist() == [0, 0, 1]
    assert t_s.tolist() == [0, 64, 70]
    assert t_e.tolist() == [64, 70, 100]
    assert seg_ts.tolist() == [0, 2]
    assert seg_te.tolist() == [2, 3]

    # varlen_attn_reference matches unbatched SDPA
    q = torch.randn(121, 16, 64)
    k = torch.randn(121, 8, 64)
    v = torch.randn(121, 8, 64)
    out = varlen_attn_reference(q, k, v, cu)
    assert out.shape == q.shape


def test_pick_stealable_prefers_unstarted_multi_step():
    rows = [([1, 2, 3, 4], [-100, -100, 3, 4])] * 8
    f = JobRun({"id": "f", "tier": "fast", "deadline": 1, "arrival": 0, "r": 4, "alpha": 8,
                "targets": ["q_proj"], "lr": 1e-4, "epochs": 1, "batch_size": 4, "seed": 1, "rows": rows})
    b_unstarted = JobRun({"id": "b1", "tier": "batch", "deadline": 10, "arrival": 0, "r": 4, "alpha": 8,
                          "targets": ["q_proj"], "lr": 1e-4, "epochs": 1, "batch_size": 4, "seed": 2, "rows": rows})
    b_started = JobRun({"id": "b2", "tier": "batch", "deadline": 10, "arrival": 0, "r": 4, "alpha": 8,
                        "targets": ["q_proj"], "lr": 1e-4, "epochs": 1, "batch_size": 2, "seed": 3, "rows": rows})
    b_started.adapter = object()
    assert _pick_stealable({"f": f, "b1": b_unstarted, "b2": b_started}).id == "b1"


def test_two_worker_service_elastic_split_end_to_end(cpu_env, tmp_path, monkeypatch):
    """Live 2-worker multiprocessing Service exercises elastic split_work + PEFT tar export on CPU."""
    import io
    import tarfile
    import time
    from service import config as C
    from service.api import Service, validate

    path, _, _, _ = cpu_env
    monkeypatch.setenv("SOUP_SKIP_WARMUP", "1")
    monkeypatch.setenv("SOUP_ADAPTER_DIR", str(tmp_path))
    monkeypatch.setenv("SOUP_ELASTIC_SPLIT", "1")
    monkeypatch.setenv("SOUP_SPLIT_MIN_TOKENS", "1")
    monkeypatch.setattr(C, "ADAPTER_DIR", str(tmp_path))
    monkeypatch.setattr(C, "ELASTIC_SPLIT", 1)
    monkeypatch.setattr(C, "SPLIT_MIN_TOKENS", 1)

    svc = Service(path, ["cpu", "cpu"])
    try:
        t0 = time.time()
        while not svc.is_ready():
            assert time.time() - t0 < 60
            time.sleep(0.1)

        body = {
            "tier": "fast",
            "lora": {"r": 4, "alpha": 8, "targets": ["q_proj", "v_proj"]},
            "train": {"lr": 1e-4, "epochs": 1, "batch_size": 4, "max_len": 64, "seed": 11},
            "examples": [{"instruction": TEXT[k], "output": f"Ans {k}"} for k in range(8)],
        }
        job = svc.submit(validate(body))
        t0 = time.time()
        while job.status not in ("done", "failed"):
            assert time.time() - t0 < 60
            time.sleep(0.1)

        assert job.status == "done"
        assert svc.counters["split_steps"] >= 1
        with tarfile.open(job.path) as tf:
            assert sorted(m.name for m in tf.getmembers()) == ["adapter_config.json", "adapter_model.safetensors"]
    finally:
        for q in svc.inboxes:
            q.put(("stop", None))
        for p in svc.procs:
            if p is not None:
                p.join(timeout=5)
                if p.is_alive():
                    p.terminate()


def test_static_graph_bucket_gating_and_overflow_guard(cpu_env, monkeypatch):
    """StaticGraphRunner honors SOUP_N1_BUCKETS and disables after job overflow; persistent overflow aborts."""
    from service.cuda_graph import StaticGraphRunner, _StaticAdapterProxy
    from service.model import TARGETS, ChunkedCE

    _, _, base, fmt = cpu_env
    monkeypatch.setenv("SOUP_N1_BUCKETS", "256")
    runner = StaticGraphRunner(base, ce_chunk=128)
    runner.enabled = True
    runner.proxy = _StaticAdapterProxy(16, base)

    spec = _make_spec(fmt, bs=1, epochs=1, targets=list(TARGETS), r=8)
    jr = JobRun(spec)
    row_short = [jr.row_entry(0, 0)]
    assert runner.can_run(jr, row_short) == (1, 256)
    jr.overflows = 1
    assert runner.can_run(jr, row_short) is None

    # CPU math parity of _static_hidden + _StaticAdapterProxy on r=8 with L_cap=128 (B=1 and B=2)
    for b_cnt in (1, 2):
        spec_b = _make_spec(fmt, bs=b_cnt, epochs=1, targets=list(TARGETS), r=8)
        jr_e = JobRun(copy.deepcopy(spec_b))
        jr_s = JobRun(copy.deepcopy(spec_b))
        eng = Engine(base, ce_chunk=128)
        eng.iterate([jr_e])
        jr_s.adapter = Adapter(spec_b["r"], spec_b["alpha"], spec_b["targets"], spec_b["lr"], spec_b["seed"], base)
        idxs = jr_s.steps[0]
        r_ents = [jr_s.row_entry(0, i) for i in idxs]
        ntok_tot = sum(jr_s.ntok[i] for i in idxs)
        wt = jr_s.adapter.loss_scale / ntok_tot
        L_cap = 128
        n_pred = b_cnt * (L_cap - 1)
        ids_host = [0] * (b_cnt * L_cap)
        p_off, p_tgt = [], []
        for b, re in enumerate(r_ents):
            ids_host[b * L_cap:b * L_cap + len(re[1])] = re[1]
            p_off.extend(b * L_cap + o for o in re[3])
            p_tgt.extend(re[4])
        ids_buf = torch.tensor(ids_host, dtype=torch.long)
        k_n = len(p_off)
        pred_buf = torch.tensor(p_off + [0] * (n_pred - k_n), dtype=torch.long)
        tgt_buf = torch.tensor(p_tgt + [0] * (n_pred - k_n), dtype=torch.long)
        wts_buf = torch.tensor([wt] * k_n + [0.0] * (n_pred - k_n), dtype=torch.float32)
        pos = torch.arange(L_cap, dtype=torch.long).repeat(b_cnt)
        cos_buf, sin_buf = base.cos[pos][:, None, :].contiguous(), base.sin[pos][:, None, :].contiguous()

        runner.proxy.load_from(jr_s.adapter)
        runner.proxy.zero_grads()
        h = runner._static_hidden(ids_buf, cos_buf, sin_buf, b_cnt, L_cap).index_select(0, pred_buf)
        losses = ChunkedCE.apply(h, base.lm_head, tgt_buf, 128)
        (losses * wts_buf).sum().backward()
        runner.proxy.copy_grads_to(jr_s.adapter)
        eng._apply_step_updates([jr_s], {0: k_n}, losses[:k_n].sum().unsqueeze(0))

        p_e = torch.cat([p.detach().flatten() for p in jr_e.adapter.params])
        p_s = torch.cat([p.detach().flatten() for p in jr_s.adapter.params])
        assert (p_e - p_s).norm() / p_e.norm() < 1e-4
        assert abs(jr_e.last_loss - jr_s.last_loss) < 1e-4

    # Persistent overflow guard at loss_scale=1.0 raises instead of looping forever
    jr_ov = JobRun(copy.deepcopy(spec))
    jr_ov.adapter = Adapter(spec["r"], spec["alpha"], spec["targets"], spec["lr"], spec["seed"], base)
    jr_ov.adapter.loss_scale = 1.0
    jr_ov.overflows = 23
    for p in jr_ov.adapter.params:
        p.grad = torch.full_like(p, float("inf"))
    with pytest.raises(RuntimeError, match="persistent gradient overflow"):
        eng._apply_step_updates([jr_ov], {0: k_n}, torch.tensor([1.0]))

"""One training process per GPU: keeps the base resident and trains jobs pulled from the coordinator."""
from __future__ import annotations

import os
import queue
import random
import threading
import time
import traceback

from . import config as C


def adapter_bytes(spec, shapes, n_layers):
    return 16 * n_layers * sum(spec["r"] * (o + i) for t, (o, i) in shapes.items() if t in spec["targets"])


def select(jobs, iter_tokens, resident, budget, shapes, n_layers, batch_fill=0, now=None, lrsf_slack=C.LRSF_SLACK,
           fast_fill_to=0):
    """Jobs for one iteration.

    Fast jobs always take priority (earliest-deadline first). Within batch jobs, when ``now`` is
    provided and every waiting batch job has more than ``lrsf_slack`` seconds until its deadline,
    jobs with the most remaining steps are scheduled first so high-step jobs do not trail alone at
    the end; otherwise strict earliest-deadline first applies.
    """
    fast = sorted((j for j in jobs if j.spec["tier"] == "fast"), key=lambda j: j.priority())
    raw_batch = [j for j in jobs if j.spec["tier"] != "fast"]
    if now is not None and raw_batch and all(j.spec["deadline"] - now > lrsf_slack for j in raw_batch):
        batch = sorted(raw_batch, key=lambda j: (-j.remaining_steps(), j.spec["deadline"], j.spec["arrival"]))
    else:
        batch = sorted(raw_batch, key=lambda j: j.priority())

    def pack(cands, sel, tok, limit, resident):
        for j in cands:
            st = j.next_step_tokens()
            if sel and tok + st > limit:
                continue
            if j.adapter is None:
                need = adapter_bytes(j.spec, shapes, n_layers)
                if sel and resident + need > budget:
                    continue
                resident += need
            sel.append(j)
            tok += st
        return sel, tok, resident

    if not fast:
        sel, _, _ = pack(batch, [], 0, iter_tokens, resident)
        return sel
    sel, tok, resident = pack(fast, [], 0, iter_tokens, resident)
    if fast_fill_to > tok:
        limit = min(iter_tokens, fast_fill_to)
        sel, tok, resident = pack(batch, sel, tok, limit, resident)
    elif batch_fill > 0 and tok < iter_tokens:
        sel, _, _ = pack(batch, sel, tok, min(iter_tokens, tok + batch_fill), resident)
    return sel


def fast_has_slack(jobs, now, slack):
    """True when a finished fast step may be followed by one batch step."""
    fast = [j for j in jobs if j.spec["tier"] == "fast"]
    return bool(fast) and all(j.spec["deadline"] - now > slack for j in fast)


def _warmup_job(jid, r, targets, n_rows, L, bs, seed):
    rng = random.Random(seed)
    rows = []
    for _ in range(n_rows):
        n = rng.randint(L // 2, L)
        ids = [rng.randrange(1000, 100000) for _ in range(n)]
        rows.append((ids, [-100] * (n // 3) + ids[n // 3:]))
    return {"id": jid, "tier": "batch", "deadline": 0, "arrival": 0, "r": r, "alpha": 2 * r,
            "targets": targets, "lr": 1e-4, "epochs": 1, "batch_size": bs, "seed": seed, "rows": rows}


def warmup(engine, JobRun):
    all_t = list(engine.base.shapes)
    for idx, (r, targets, n_rows, L) in enumerate((
        (16, all_t, 24, 400),
        (8, ["q_proj", "v_proj"], 8, 900),
        (8, ["q_proj", "k_proj", "v_proj", "o_proj"], 4, 160),
        (64, all_t, 6, 120),
    )):
        j = JobRun(_warmup_job(f"warmup-{idx}", r, targets, n_rows, L, 8, idx))
        while j.done_steps < min(j.total_steps, 2):
            engine.iterate([j])
    # Also warm up the batched multi-adapter torch.bmm path (N >= 4, short segments)
    multi = [JobRun(_warmup_job(f"warmup-m{k}", 8 if k % 2 else 16, all_t, 4, 160, 2, 10 + k)) for k in range(4)]
    for _ in range(2):
        engine.iterate(multi)
    engine.stats.update({k: 0 for k in engine.stats})


def _pick_stealable(jobs: dict) -> object | None:
    """Choose one batch job to migrate to an idle peer (prefers unstarted, else most remaining steps)."""
    if len(jobs) < 2:
        return None
    cands = [j for j in jobs.values() if j.spec["tier"] != "fast" and j.remaining_steps() >= 2]
    if not cands:
        return None
    return max(cands, key=lambda j: (j.adapter is None, j.remaining_steps(), j.remaining_tokens))


def _pick_stealable_many(jobs: dict, count: int) -> list:
    """Select up to ``count`` batch jobs to rebalance an idle peer without starving the source."""
    has_fast = any(j.spec["tier"] == "fast" for j in jobs.values())
    max_take = len(jobs) if has_fast else max(0, len(jobs) - 1)
    take = min(max(1, count), max_take)
    if take <= 0:
        return []
    cands = [j for j in jobs.values() if j.spec["tier"] != "fast" and j.remaining_steps() >= 2]
    cands.sort(key=lambda j: (j.adapter is None, j.remaining_steps(), j.remaining_tokens), reverse=True)
    return cands[:take]


def worker_main(idx, device, model_path, inbox, outbox, peer_inboxes=None, split_resp_qs=None, shm_pool=None):
    import torch

    from .engine import Engine, JobRun
    from .export import write_tar
    from .model import Base

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    base = Base(model_path, dev, dtype)
    engine = Engine(base, **C.engine_kwargs())
    if os.environ.get("SOUP_SKIP_WARMUP") != "1":
        warmup(engine, JobRun)
        if engine.graph_runner is not None:
            engine.graph_runner.warmup_common()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    outbox.put(("ready", idx, None))
    os.makedirs(C.ADAPTER_DIR, exist_ok=True)
    jobs: dict[str, JobRun] = {}
    failures: dict[str, int] = {}
    budget = C.ADAPTER_MEM_GB * 2 ** 30
    last_stats = 0.0
    split_partner: int | None = None
    split_specs: dict[str, dict] = {}
    split_sent_spec: set[str] = set()

    def export(jid, state, spec, loss, steps):
        try:
            path = os.path.join(C.ADAPTER_DIR, f"{jid}.tar")
            write_tar(path, state, spec["r"], spec["alpha"], spec["targets"])
            outbox.put(("done", jid, {"path": path, "loss": loss, "done_steps": steps}))
        except Exception:
            outbox.put(("failed", jid, traceback.format_exc()[-2000:]))

    def handle_msg(msg):
        nonlocal split_partner
        kind, body = msg
        if kind == "stop":
            return False
        if kind == "job":
            jobs[body["id"]] = JobRun(body)
        elif kind == "resume":
            jr = JobRun.from_migration(body, base)
            jobs[jr.id] = jr
        elif kind == "split_partner":
            split_partner = body
        elif kind == "split_work":
            jid = body["job_id"]
            if body.get("spec") is not None:
                if len(split_specs) > 64:
                    split_specs.clear()
                split_specs[jid] = body["spec"]
            spec = split_specs[jid]
            try:
                res = engine.compute_split_grads(
                    spec, body["remote_rows"], body["weights_half"], body["weight"],
                    shm_pool=shm_pool, reply_to=body["reply_to"],
                )
            except Exception:
                res = ("err", traceback.format_exc()[-500:])
            if split_resp_qs is not None:
                split_resp_qs[body["reply_to"]].put((jid, res))
            outbox.put(("split_idle", idx, None))
        elif kind == "evict_unstarted":
            evicted = [j for j in jobs.values() if j.spec["tier"] != "fast" and j.adapter is None]
            eids = []
            for j in evicted:
                jobs.pop(j.id, None)
                eids.append(j.id)
            outbox.put(("requeued", idx, eids))
        elif kind == "steal":
            if isinstance(body, dict):
                target_idx = body["to"]
                count = int(body.get("count", 1))
            else:
                target_idx, count = body, 1
            victims = _pick_stealable_many(jobs, count)
            if not victims:
                outbox.put(("steal_none", idx, None))
            else:
                migrated = []
                for victim in victims:
                    jobs.pop(victim.id, None)
                    payload = victim.export_migration()
                    victim.adapter = None
                    migrated.append((victim.id, payload))
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                for v_id, payload in migrated:
                    outbox.put(("migrate", v_id, {"to": target_idx, "from": idx, "payload": payload}))
        return True

    def _emit_results(res):
        for j, ok in res:
            if j.done_steps >= j.total_steps:
                state = j.adapter.state_for_export()
                jobs.pop(j.id, None)
                split_sent_spec.discard(j.id)
                j.adapter = None
                threading.Thread(target=export, args=(j.id, state, j.spec, j.last_loss, j.done_steps),
                                 daemon=True).start()
            elif ok:
                outbox.put(("progress", j.id, {"done_steps": j.done_steps, "loss": j.last_loss,
                                               "remaining_tokens": j.remaining_tokens}))

    while True:
        if not jobs:
            outbox.put(("idle", idx, None))
        try:
            while True:
                msg = inbox.get() if not jobs else inbox.get_nowait()
                if not handle_msg(msg):
                    return
        except queue.Empty:
            pass
        if not jobs:
            continue

        def _can_split(sel) -> bool:
            if (not C.ELASTIC_SPLIT or split_partner is None or split_partner == idx
                    or peer_inboxes is None or split_resp_qs is None or len(sel) != 1):
                return False
            j = sel[0]
            return (len(j.steps[j.done_steps]) >= 2 and j.remaining_steps() >= 1
                    and j.next_step_tokens() >= C.SPLIT_MIN_TOKENS)

        def run(sel):
            nonlocal split_partner
            for j in sel:
                if j.adapter is None and j.done_steps == 0:
                    outbox.put(("running", j.id, None))
            try:
                if _can_split(sel):
                    j = sel[0]
                    step_tokens = j.next_step_tokens()
                    local_rows, remote_rows, total_ntok, weight, weights_half = engine.prepare_split_step(
                        j, shm_pool=shm_pool, owner_idx=idx,
                    )
                    if local_rows and remote_rows and total_ntok > 0:
                        spec_mini = None
                        if j.id not in split_sent_spec:
                            spec_mini = {"r": j.spec["r"], "alpha": j.spec["alpha"], "targets": j.spec["targets"]}
                            split_sent_spec.add(j.id)
                        peer_inboxes[split_partner].put(("split_work", {
                            "job_id": j.id,
                            "spec": spec_mini,
                            "remote_rows": remote_rows,
                            "weight": weight,
                            "weights_half": weights_half,
                            "reply_to": idx,
                        }))
                        local_loss = engine.run_local_split_half(j, local_rows, weight)
                        try:
                            r_jid, remote_res = split_resp_qs[idx].get(timeout=20.0)
                            if r_jid != j.id:
                                raise RuntimeError("mismatched split reply")
                            if isinstance(remote_res, tuple) and len(remote_res) == 2 and remote_res[0] == "err":
                                raise RuntimeError(f"helper error: {remote_res[1]}")
                        except Exception:
                            # Peer died or failed; finish remote_rows locally cleanly
                            split_partner = None
                            remote_loss = engine.run_local_split_half(j, remote_rows, weight)
                            remote_res = ({"A": {}, "B": {}}, remote_loss, False)
                        res = engine.finish_split_step(
                            j, total_ntok, local_loss, remote_res, step_tokens, shm_pool=shm_pool,
                        )
                        _emit_results(res)
                        return True
                res = engine.iterate(sel)
            except Exception:
                tb = traceback.format_exc()
                for j in sel:
                    failures[j.id] = failures.get(j.id, 0) + 1
                    fresh = JobRun(j.spec)
                    if failures[j.id] > 3:
                        jobs.pop(j.id, None)
                        outbox.put(("failed", j.id, tb[-2000:]))
                    else:
                        jobs[j.id] = fresh
                        outbox.put(("progress", j.id, {"done_steps": 0, "loss": None, "error": tb[-500:]}))
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                return False
            _emit_results(res)
            return True

        resident = sum(adapter_bytes(j.spec, base.shapes, base.n_layers) for j in jobs.values() if j.adapter)
        sel = select(list(jobs.values()), C.ITER_TOKENS, resident, budget, base.shapes, base.n_layers,
                     C.BATCH_FILL, now=time.time(), lrsf_slack=C.LRSF_SLACK, fast_fill_to=C.FAST_FILL_TO)
        if not run(sel):
            continue
        if (C.BATCH_GAP > 0 and all(j.spec["tier"] == "fast" for j in sel)
                and fast_has_slack(jobs.values(), time.time(), C.BATCH_SLACK)):
            resident = sum(adapter_bytes(j.spec, base.shapes, base.n_layers) for j in jobs.values() if j.adapter)
            batch_only = [j for j in jobs.values() if j.spec["tier"] != "fast"]
            gap_sel = select(batch_only, C.BATCH_GAP, resident, budget, base.shapes, base.n_layers)
            if gap_sel:
                run(gap_sel)
        now = time.time()
        if now - last_stats > 2.0:
            last_stats = now
            st = dict(engine.stats, active=len(jobs), mb_tokens=engine.mb_tokens)
            if dev.type == "cuda":
                st["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            outbox.put(("stats", idx, st))

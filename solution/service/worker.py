"""One training process per GPU: keeps the base resident and trains the jobs assigned to it in shared iterations."""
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


def select(jobs, iter_tokens, resident, budget, shapes, n_layers, batch_fill=0):
    """Jobs for one iteration, earliest-deadline first within a tier.

    Fast jobs are packed first. Batch jobs join the same iteration only while the extra tokens
    stay within ``batch_fill`` and the iteration still has room. ``batch_fill`` of 0 keeps an
    iteration that already has a fast job free of batch work. A step that does not fit is skipped.
    """
    waiting = sorted(jobs, key=lambda j: j.priority())
    fast = [j for j in waiting if j.spec["tier"] == "fast"]
    batch = [j for j in waiting if j.spec["tier"] != "fast"]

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
    if batch_fill > 0 and tok < iter_tokens:
        sel, _, _ = pack(batch, sel, tok, min(iter_tokens, tok + batch_fill), resident)
    return sel


def fast_has_slack(jobs, now, slack):
    """True when a finished fast step may be followed by one batch step.

    There has to be a fast job still waiting, and every one of them needs more than ``slack``
    seconds until its deadline. With no fast job left, the normal loop already runs batch work.
    """
    fast = [j for j in jobs if j.spec["tier"] == "fast"]
    return bool(fast) and all(j.spec["deadline"] - now > slack for j in fast)


def warmup(engine, JobRun):
    rng = random.Random(0)
    for r, targets, n_rows, L in ((16, list(engine.base.shapes), 24, 400), (8, ["q_proj", "v_proj"], 8, 900),
                                  (64, list(engine.base.shapes), 6, 120)):
        rows = []
        for _ in range(n_rows):
            n = rng.randint(L // 2, L)
            ids = [rng.randrange(1000, 100000) for _ in range(n)]
            rows.append((ids, [-100] * (n // 3) + ids[n // 3:]))
        j = JobRun({"id": "warmup", "tier": "batch", "deadline": 0, "arrival": 0, "r": r, "alpha": 2 * r,
                    "targets": targets, "lr": 1e-4, "epochs": 1, "batch_size": 8, "seed": 0, "rows": rows})
        while j.done_steps < min(j.total_steps, 2):
            engine.iterate([j])
    engine.stats.update({k: 0 for k in engine.stats})


def worker_main(idx, device, model_path, inbox, outbox):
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
    if dev.type == "cuda":
        torch.cuda.synchronize()
    outbox.put(("ready", idx, None))
    os.makedirs(C.ADAPTER_DIR, exist_ok=True)
    jobs: dict[str, JobRun] = {}
    failures: dict[str, int] = {}
    budget = C.ADAPTER_MEM_GB * 2 ** 30
    last_stats = 0.0

    def export(jid, state, spec, loss, steps):
        try:
            path = os.path.join(C.ADAPTER_DIR, f"{jid}.tar")
            write_tar(path, state, spec["r"], spec["alpha"], spec["targets"])
            outbox.put(("done", jid, {"path": path, "loss": loss, "done_steps": steps}))
        except Exception:
            outbox.put(("failed", jid, traceback.format_exc()[-2000:]))

    while True:
        try:
            while True:
                msg = inbox.get() if not jobs else inbox.get_nowait()
                if msg[0] == "stop":
                    return
                if msg[0] == "job":
                    jobs[msg[1]["id"]] = JobRun(msg[1])
        except queue.Empty:
            pass
        if not jobs:
            continue

        def run(sel):
            for j in sel:
                if j.adapter is None and j.done_steps == 0:
                    outbox.put(("running", j.id, None))
            try:
                res = engine.iterate(sel)
            except Exception:
                tb = traceback.format_exc()
                for j in sel:  # restart these jobs from scratch; give up only if they keep failing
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
            for j, ok in res:
                if j.done_steps >= j.total_steps:
                    state = j.adapter.state_for_export()
                    jobs.pop(j.id, None)
                    j.adapter = None
                    threading.Thread(target=export, args=(j.id, state, j.spec, j.last_loss, j.done_steps),
                                     daemon=True).start()
                elif ok:
                    outbox.put(("progress", j.id, {"done_steps": j.done_steps, "loss": j.last_loss,
                                                   "remaining_tokens": j.remaining_tokens}))
            return True

        resident = sum(adapter_bytes(j.spec, base.shapes, base.n_layers) for j in jobs.values() if j.adapter)
        sel = select(list(jobs.values()), C.ITER_TOKENS, resident, budget, base.shapes, base.n_layers,
                     C.BATCH_FILL)
        if not run(sel):
            continue
        # The fast step has already returned. One short batch step may follow while those fast
        # jobs still have slack, so the batch backlog moves without stretching the fast step.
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

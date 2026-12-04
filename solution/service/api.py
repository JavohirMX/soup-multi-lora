"""HTTP API and the main-process coordinator.

The main process validates and tokenizes jobs in parallel, holds unstarted jobs in central priority queues,
dispatches them to workers on demand, and triggers idle-GPU work-stealing of paused batch jobs.
"""
from __future__ import annotations

import hmac
import math
import multiprocessing as mp
import os
import secrets
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from . import config as C
from .ipc_shm import SplitShmPool
from .model import TARGETS

MAX_LR = 2e-4


class Invalid(ValueError):
    pass


def _int(v, name, lo, hi):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise Invalid(f"{name} must be an integer in [{lo}, {hi}]")
    return v


def _num(v, name, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo < v <= hi:
        raise Invalid(f"{name} must be a number in ({lo}, {hi}]")
    return float(v)


def validate(body):
    if not isinstance(body, dict):
        raise Invalid("body must be a JSON object")
    tier = body.get("tier")
    if tier not in ("fast", "batch"):
        raise Invalid("tier must be 'fast' or 'batch'")
    lo, tr, ex = body.get("lora"), body.get("train"), body.get("examples")
    if not isinstance(lo, dict) or not isinstance(tr, dict):
        raise Invalid("lora and train must be objects")
    r = _int(lo.get("r"), "lora.r", 1, 256)
    alpha = _num(lo.get("alpha", 2 * r), "lora.alpha", 0, 4096)
    targets = lo.get("targets")
    if not isinstance(targets, list) or not targets or not all(isinstance(t, str) and t in TARGETS for t in targets):
        raise Invalid(f"lora.targets must be a non-empty list from {list(TARGETS)}")
    lr = _num(tr.get("lr"), "train.lr", 0, MAX_LR * (1 + 1e-9))
    epochs = _int(tr.get("epochs", 1), "train.epochs", 1, 20)
    bs = _int(tr.get("batch_size"), "train.batch_size", 1, 1024)
    max_len = _int(tr.get("max_len"), "train.max_len", 8, 8192)
    seed = tr.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise Invalid("train.seed must be an integer")
    if not isinstance(ex, list) or not 1 <= len(ex) <= 20000:
        raise Invalid("examples must be a non-empty list")
    rows = []
    for k, e in enumerate(ex):
        if not isinstance(e, dict) or not isinstance(e.get("instruction"), str) or not isinstance(e.get("output"), str):
            raise Invalid(f"examples[{k}] needs string instruction and output")
        inp = e.get("input")
        if inp is not None and not isinstance(inp, str):
            raise Invalid(f"examples[{k}].input must be a string")
        rows.append({"instruction": e["instruction"], "input": inp or "", "output": e["output"]})
    return {"tier": tier, "r": r, "alpha": alpha, "targets": [t for t in TARGETS if t in set(targets)], "lr": lr,
            "epochs": epochs, "batch_size": bs, "max_len": max_len, "seed": seed % (2 ** 63), "examples": rows}


class JobState:
    __slots__ = ("id", "token", "tier", "status", "done_steps", "total_steps", "loss", "done_at", "path", "worker",
                 "spec", "arrival", "deadline", "remaining_tokens", "token_count", "submitted_at", "started_at")

    def __init__(self, jid, token, v, arrival):
        self.id, self.token, self.tier = jid, token, v["tier"]
        self.status, self.done_steps, self.loss, self.done_at, self.path = "queued", 0, None, None, None
        n = len(v["examples"])
        self.total_steps = math.ceil(n / v["batch_size"]) * v["epochs"]
        self.worker, self.spec, self.arrival = None, None, arrival
        self.remaining_tokens = 0
        self.token_count = 0
        self.submitted_at = self.started_at = None
        self.deadline = arrival + C.BATCH_WINDOW


def estimate_baseline_s(total_steps, tokens):
    return 2.0 + 0.12 * total_steps + tokens / 2500.0


class Service:
    def __init__(self, model_path, devices):
        self.model_path, self.devices = model_path, devices
        self.jobs: dict[str, JobState] = {}
        self.pending_fast: list[JobState] = []
        self.pending_batch: list[JobState] = []
        self.steal_inflight: float = 0.0
        self._rr: int = 0
        self.lock = threading.Lock()
        self.ctx = mp.get_context("spawn")
        self.outbox = self.ctx.Queue()
        self.inboxes = [self.ctx.Queue() for _ in devices]
        self.split_resp_qs = [self.ctx.Queue() for _ in devices]
        self.shm_pool = SplitShmPool(
            len(devices),
            w_dtype=(__import__("torch").float16 if any("cuda" in str(d) for d in devices) else __import__("torch").float32),
        )
        self.procs = [None for _ in devices]
        self.ready = set()
        self.helper_for: dict[int, int] = {}
        self.worker_stats = {}
        self.counters = {"accepted": 0, "rejected": 0, "done": 0, "failed": 0, "restarts": 0, "migrations": 0,
                         "split_steps": 0}
        self.started = time.time()
        self.tok_pool = ThreadPoolExecutor(min(4, os.cpu_count() or 2), thread_name_prefix="tok")
        from transformers import AutoTokenizer
        from .formatting import Formatter
        self.formatter = Formatter(AutoTokenizer.from_pretrained(model_path))
        for i in range(len(devices)):
            self._spawn(i)
        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=self._watch, daemon=True).start()

    def _spawn(self, i):
        from .worker import worker_main
        p = self.ctx.Process(
            target=worker_main,
            args=(i, self.devices[i], self.model_path, self.inboxes[i], self.outbox,
                  self.inboxes, self.split_resp_qs, self.shm_pool),
            daemon=True,
        )
        p.start()
        self.procs[i] = p

    def _watch(self):
        while True:
            time.sleep(1.0)
            for i, p in enumerate(self.procs):
                if p is not None and not p.is_alive():
                    with self.lock:
                        self.counters["restarts"] += 1
                        self.ready.discard(i)
                        self.helper_for.pop(i, None)
                        for h, prim in list(self.helper_for.items()):
                            if prim == i:
                                self.helper_for.pop(h, None)
                        orphans = [s for s in self.jobs.values() if s.worker == i and s.status in ("queued", "running")
                                   and s.spec is not None]
                        for s in orphans:
                            s.done_steps, s.status, s.worker = 0, "queued", None
                            s.remaining_tokens = s.token_count
                            if s.tier == "fast":
                                self.pending_fast.append(s)
                            else:
                                self.pending_batch.append(s)
                    for q in (self.inboxes[i], self.split_resp_qs[i]):
                        while True:
                            try:
                                q.get_nowait()
                            except Exception:
                                break
                    self._spawn(i)
                    with self.lock:
                        self._dispatch_locked()

    def _worker_loads_locked(self):
        n = len(self.devices)
        fast_tok = [0] * n
        batch_tok = [0] * n
        batch_step_tok = [0] * n
        fast_cnt = [0] * n
        batch_cnt = [0] * n
        stealable = [0] * n
        unstarted_batch = [0] * n
        splittable = [0] * n
        for s in self.jobs.values():
            w = s.worker
            if w is None or s.status not in ("queued", "running"):
                continue
            rem_steps = s.total_steps - s.done_steps
            if s.tier == "fast":
                fast_tok[w] += s.remaining_tokens
                fast_cnt[w] += 1
            else:
                batch_tok[w] += s.remaining_tokens
                batch_step_tok[w] += s.token_count / max(s.total_steps, 1)
                batch_cnt[w] += 1
                if s.status == "queued":
                    unstarted_batch[w] += 1
                if rem_steps >= 2:
                    stealable[w] += 1
            if (s.spec is not None and s.spec["batch_size"] >= 2 and rem_steps >= 1
                    and s.remaining_tokens >= C.SPLIT_MIN_TOKENS):
                splittable[w] += 1
        return fast_tok, batch_tok, batch_step_tok, fast_cnt, batch_cnt, stealable, unstarted_batch, splittable

    def _revoke_helper_locked(self, helper_w: int):
        prim = self.helper_for.pop(helper_w, None)
        if prim is not None and prim in self.ready:
            self.inboxes[prim].put(("split_partner", None))

    def _pop_next_batch_locked(self, now: float) -> JobState:
        if all(s.deadline - now > C.LRSF_SLACK for s in self.pending_batch):
            idx = max(range(len(self.pending_batch)),
                      key=lambda k: (self.pending_batch[k].total_steps, -self.pending_batch[k].deadline,
                                     -self.pending_batch[k].arrival))
        else:
            idx = min(range(len(self.pending_batch)),
                      key=lambda k: (self.pending_batch[k].deadline, self.pending_batch[k].arrival))
        return self.pending_batch.pop(idx)

    def _dispatch_locked(self):
        if not self.ready:
            return
        fast_tok, batch_tok, batch_step_tok, fast_cnt, batch_cnt, stealable, unstarted_batch, splittable = self._worker_loads_locked()
        ready_list = sorted(self.ready)

        # 1. Fast jobs always dispatch immediately to the ready worker with least fast load
        n_dev = len(self.devices)
        self.pending_fast.sort(key=lambda s: (s.deadline, s.arrival))
        while self.pending_fast:
            s = self.pending_fast.pop(0)
            i = min(ready_list, key=lambda w: (fast_tok[w], batch_tok[w] + fast_tok[w], (w - self._rr) % n_dev))
            self._rr = (i + 1) % n_dev
            self._revoke_helper_locked(i)
            s.worker = i
            fast_tok[i] += s.remaining_tokens
            fast_cnt[i] += 1
            if (s.spec is not None and s.spec["batch_size"] >= 2
                    and s.remaining_tokens >= C.SPLIT_MIN_TOKENS):
                splittable[i] += 1
            self.inboxes[i].put(("job", s.spec))

        # 2. Batch jobs pull on demand up to DISPATCH_CAP per-step tokens (or when a ready worker is idle)
        now = time.time()
        while self.pending_batch:
            cands = [w for w in ready_list if fast_cnt[w] + batch_cnt[w] == 0
                     or (fast_cnt[w] == 0 and batch_step_tok[w] < C.DISPATCH_CAP and batch_cnt[w] < 28)]
            if not cands:
                break
            i = min(cands, key=lambda w: (fast_cnt[w] + batch_cnt[w] > 0, batch_step_tok[w], batch_tok[w],
                                          (w - self._rr) % n_dev))
            self._rr = (i + 1) % n_dev
            self._revoke_helper_locked(i)
            s = self._pop_next_batch_locked(now)
            s.worker = i
            batch_tok[i] += s.remaining_tokens
            batch_step_tok[i] += s.token_count / max(s.total_steps, 1)
            batch_cnt[i] += 1
            unstarted_batch[i] += 1
            if s.total_steps - s.done_steps >= 2:
                stealable[i] += 1
            if (s.spec is not None and s.spec["batch_size"] >= 2
                    and s.remaining_tokens >= C.SPLIT_MIN_TOKENS):
                splittable[i] += 1
            self.inboxes[i].put(("job", s.spec))

        # 2b. Validate active elastic helpers
        for h, prim in list(self.helper_for.items()):
            prim_active = fast_cnt[prim] + batch_cnt[prim]
            can_keep = prim_active == 1 or (C.STRANDED_SPLIT and prim_active >= 2 and stealable[prim] == 0)
            if (fast_cnt[h] + batch_cnt[h] > 0 or not can_keep
                    or splittable[prim] == 0 or h not in self.ready or prim not in self.ready):
                self._revoke_helper_locked(h)

        # 3. Pre-emptive fast-eviction + idle-GPU work-stealing + elastic 2-GPU step splitting
        if len(ready_list) > 1 and time.time() - self.steal_inflight > C.STEAL_COOLDOWN_S:
            # 3a. Evict batch jobs stranded behind a fast job
            if C.PREEMPT_EVICT:
                if C.REQUEUE_UNSTARTED:
                    unstarted_paused = [w for w in ready_list if fast_cnt[w] >= 1 and unstarted_batch[w] >= 1]
                    if unstarted_paused:
                        src = max(unstarted_paused, key=lambda w: (unstarted_batch[w], batch_tok[w]))
                        self.steal_inflight = time.time()
                        self.inboxes[src].put(("evict_unstarted", None))
                        return
                fast_paused = [w for w in ready_list if fast_cnt[w] >= 1 and stealable[w] >= 1]
                receivers = [w for w in ready_list if fast_cnt[w] == 0 and batch_step_tok[w] < C.DISPATCH_CAP
                             and batch_cnt[w] < 28]
                if fast_paused and receivers:
                    src = max(fast_paused, key=lambda w: (batch_cnt[w], batch_tok[w]))
                    dst = min(receivers, key=lambda w: (batch_cnt[w] > 0, batch_step_tok[w], batch_tok[w]))
                    self._revoke_helper_locked(dst)
                    self.steal_inflight = time.time()
                    cnt = min(4, max(1, stealable[src])) if C.MULTI_STEAL else 1
                    self.inboxes[src].put(("steal", {"to": dst, "count": cnt} if cnt > 1 else dst))
                    return

            # 3b. Idle-GPU steal or elastic step-splitting when pending queues are empty
            if not self.pending_fast and not self.pending_batch:
                idle = [w for w in ready_list if fast_cnt[w] + batch_cnt[w] == 0]
                if idle:
                    busy = [w for w in ready_list if (fast_cnt[w] + batch_cnt[w] >= 2) and stealable[w] >= 1]
                    if busy:
                        src = max(busy, key=lambda w: (fast_cnt[w] > 0, batch_cnt[w], batch_tok[w]))
                        dst = idle[0]
                        self._revoke_helper_locked(dst)
                        self.steal_inflight = time.time()
                        take = min(4, max(1, stealable[src] // 2)) if C.MULTI_STEAL else 1
                        self.inboxes[src].put(("steal", {"to": dst, "count": take} if take > 1 else dst))
                    elif C.ELASTIC_SPLIT:
                        dst = idle[0]
                        if dst not in self.helper_for:
                            split_cands = [
                                w for w in ready_list
                                if w != dst
                                and (fast_cnt[w] + batch_cnt[w] == 1
                                     or (C.STRANDED_SPLIT and fast_cnt[w] + batch_cnt[w] >= 2 and stealable[w] == 0))
                                and splittable[w] >= 1 and w not in self.helper_for.values()
                            ]
                            if split_cands:
                                src = split_cands[0]
                                self.helper_for[dst] = src
                                self.inboxes[src].put(("split_partner", dst))

    def _pump(self):
        while True:
            kind, a, b = self.outbox.get()
            with self.lock:
                if kind == "ready":
                    self.ready.add(a)
                    self._dispatch_locked()
                    continue
                if kind == "stats":
                    self.worker_stats[a] = b
                    continue
                if kind == "idle":
                    for h, prim in list(self.helper_for.items()):
                        if prim == a:
                            self._revoke_helper_locked(h)
                    self._dispatch_locked()
                    continue
                if kind == "split_idle":
                    self.counters["split_steps"] += 1
                    self._dispatch_locked()
                    continue
                if kind == "steal_none":
                    self.steal_inflight = 0.0
                    continue
                if kind == "requeued":
                    self.steal_inflight = 0.0
                    for jid in b:
                        s = self.jobs.get(jid)
                        if s is not None and s.spec is not None and s.status in ("queued", "running"):
                            s.worker = None
                            s.status = "queued"
                            self.pending_batch.append(s)
                    self._dispatch_locked()
                    continue
                if kind == "migrate":
                    self.steal_inflight = 0.0
                    s = self.jobs.get(a)
                    if s is not None:
                        dst = b["to"]
                        s.worker = dst
                        self.counters["migrations"] += 1
                        self.inboxes[dst].put(("resume", b["payload"]))
                    self._dispatch_locked()
                    continue
                s = self.jobs.get(a)
                if s is None:
                    continue
                if kind == "running":
                    s.status = "running"
                    s.started_at = s.started_at or time.time()
                elif kind == "progress":
                    s.status = "running"
                    s.done_steps = b["done_steps"]
                    s.loss = b["loss"]
                    s.remaining_tokens = b.get("remaining_tokens", s.remaining_tokens)
                    self._dispatch_locked()
                elif kind == "done":
                    s.path, s.loss, s.done_steps = b["path"], b["loss"], b["done_steps"]
                    s.done_at = time.time()
                    s.status = "done"
                    s.remaining_tokens = 0
                    s.spec = None
                    self.counters["done"] += 1
                    print(f"JOB done {s.id} gpu={s.worker} tier={s.tier} tokens={s.token_count} steps={s.done_steps}",
                          flush=True)
                    self._dispatch_locked()
                elif kind == "failed":
                    s.status = "failed"
                    s.remaining_tokens = 0
                    s.spec = None
                    self.counters["failed"] += 1
                    print(f"job {a} failed: {b}", flush=True)
                    self._dispatch_locked()

    def is_ready(self):
        return len(self.ready) == len(self.devices)

    def submit(self, v):
        jid, token = uuid.uuid4().hex, secrets.token_urlsafe(24)
        now = time.time()
        s = JobState(jid, token, v, now)
        tokens_est = len(v["examples"]) * v["max_len"] * v["epochs"]
        if s.tier == "fast":
            s.deadline = now + max(C.FAST_MIN, 3 * estimate_baseline_s(s.total_steps, tokens_est))
        with self.lock:
            self.jobs[jid] = s
            self.counters["accepted"] += 1
        self.tok_pool.submit(self._prepare, s, v)
        return s

    def _prepare(self, s, v):
        try:
            rows = self.formatter.encode_many(v["examples"], v["max_len"])
            tokens = sum(len(i) for i, _ in rows) * v["epochs"]
            if s.tier == "fast":
                s.deadline = s.arrival + max(C.FAST_MIN, 3 * estimate_baseline_s(s.total_steps, tokens))
            spec = {"id": s.id, "tier": s.tier, "deadline": s.deadline, "arrival": s.arrival, "r": v["r"],
                    "alpha": v["alpha"], "targets": v["targets"], "lr": v["lr"], "epochs": v["epochs"],
                    "batch_size": v["batch_size"], "seed": v["seed"], "rows": rows}
            with self.lock:
                s.spec, s.remaining_tokens, s.token_count = spec, tokens, tokens
                s.submitted_at = time.time()
                if s.tier == "fast":
                    self.pending_fast.append(s)
                else:
                    self.pending_batch.append(s)
                self._dispatch_locked()
            print(f"JOB prep {s.id} gpu={s.worker} tier={s.tier} tokens={tokens} steps={s.total_steps}", flush=True)
        except Exception:
            with self.lock:
                s.status = "failed"
                self.counters["failed"] += 1
            print(f"job {s.id} could not be prepared: {traceback.format_exc()}", flush=True)

    def stats(self):
        with self.lock:
            by = {}
            for s in self.jobs.values():
                by[s.status] = by.get(s.status, 0) + 1
            return {"ready": self.is_ready(), "uptime_s": round(time.time() - self.started, 1),
                    "devices": self.devices, "jobs": by, "counters": dict(self.counters),
                    "pending": {"fast": len(self.pending_fast), "batch": len(self.pending_batch)},
                    "workers": {str(k): v for k, v in self.worker_stats.items()}}


NOT_FOUND = JSONResponse({"detail": "not found"}, status_code=404)


def create_app(svc_holder: dict) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def svc() -> Service:
        return svc_holder.get("svc")

    def authorized(job_id, request):
        s = svc().jobs.get(job_id) if svc() else None
        h = request.headers.get("authorization", "")
        tok = h[7:].strip() if h[:7].lower() == "bearer " else ""
        ok = s is not None and tok and hmac.compare_digest(s.token.encode(), tok.encode())
        return s if ok else None

    @app.post("/v1/jobs")
    async def post_job(request: Request):
        if svc() is None:
            return JSONResponse({"detail": "starting"}, status_code=503)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"detail": "invalid JSON"}, status_code=400)
        try:
            v = validate(body)
        except Invalid as e:
            svc().counters["rejected"] += 1
            return JSONResponse({"detail": str(e)}, status_code=400)
        s = svc().submit(v)
        return {"job_id": s.id, "token": s.token, "tier": s.tier, "deadline": round(s.deadline, 3)}

    @app.get("/v1/jobs/{job_id}")
    async def get_job(job_id: str, request: Request):
        s = authorized(job_id, request)
        if s is None:
            return NOT_FOUND
        return {"status": s.status, "done_steps": s.done_steps, "total_steps": s.total_steps, "loss": s.loss,
                "done_at": s.done_at}

    @app.get("/v1/jobs/{job_id}/adapter")
    async def get_adapter(job_id: str, request: Request):
        s = authorized(job_id, request)
        if s is None:
            return NOT_FOUND
        if s.status != "done" or not s.path or not os.path.exists(s.path):
            return JSONResponse({"detail": "adapter not ready", "status": s.status}, status_code=409)
        return FileResponse(s.path, media_type="application/x-tar", filename="adapter.tar")

    @app.get("/v1/stats")
    async def get_stats():
        if svc() is None or not svc().is_ready():
            return JSONResponse({"ready": False}, status_code=503)
        return svc().stats()

    return app

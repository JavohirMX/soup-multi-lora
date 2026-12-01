"""Shared training step of many LoRA adapters over one frozen base.

An iteration takes the next optimizer step of every selected job, packs all their rows into micro-batches, runs one
backward per micro-batch and then steps each adapter on its own. Adapter parameters are disjoint and every row only
reaches its own adapter, so the gradient each adapter receives is exactly the gradient of its own step loss:
sum over its answer tokens / their count over the whole step (micro-batching does not change it).
"""
from __future__ import annotations

import math
import random
import time

import torch

from .model import TARGETS, Base, Batch, Forward

INIT_SCALE = 2.0 ** 16


class Adapter:
    def __init__(self, r, alpha, targets, lr, seed, base: Base):
        self.r, self.alpha, self.targets = r, alpha, set(targets)
        self.scale = alpha / r
        self.dtype = base.dtype
        g = torch.Generator().manual_seed(seed)
        self.A, self.B, self.params = {}, {}, []
        dev = base.device
        for li in range(base.n_layers):
            for t in TARGETS:
                if t not in self.targets:
                    continue
                out, inn = base.shapes[t]
                bound = 1.0 / math.sqrt(inn)  # kaiming_uniform_(a=sqrt(5)), PEFT's default for lora_A
                a = ((torch.rand(r, inn, generator=g) * 2 - 1) * bound).to(dev).requires_grad_()
                b = torch.zeros(out, r, device=dev, requires_grad=True)
                self.A[li, t], self.B[li, t] = a, b
                self.params += [a, b]
        cuda = dev.type == "cuda"
        self.opt = torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                                     fused=cuda, foreach=None if cuda else False)
        self.loss_scale = INIT_SCALE if cuda else 1.0
        self._half = None

    def cast(self):
        self._half = {k: (self.A[k].to(self.dtype), (self.B[k] * self.scale).to(self.dtype)) for k in self.A}

    def uncast(self):
        self._half = None

    def half_weights(self, li, name):
        return self._half.get((li, name)) if self._half is not None else None

    def nbytes(self):
        return sum(p.numel() for p in self.params) * 16

    def state_for_export(self):
        """PEFT key -> fp32 CPU tensor."""
        out = {}
        for (li, t), a in self.A.items():
            mod = "self_attn" if t in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            p = f"base_model.model.model.layers.{li}.{mod}.{t}"
            out[f"{p}.lora_A.weight"] = a.detach().float().cpu().contiguous()
            out[f"{p}.lora_B.weight"] = self.B[li, t].detach().float().cpu().contiguous()
        return out


class JobRun:
    """Worker-side state of one job: its rows, the step plan and, once started, its adapter."""

    def __init__(self, spec):
        self.spec = spec
        self.id = spec["id"]
        self.rows = spec["rows"]
        self.ntok = [sum(1 for x in lab[1:] if x != -100) for _, lab in self.rows]
        self.lens = [len(ids) for ids, _ in self.rows]
        n, bs = len(self.rows), spec["batch_size"]
        rng = random.Random(spec["seed"])
        self.steps = []
        for _ in range(spec["epochs"]):
            perm = list(range(n))
            rng.shuffle(perm)
            self.steps += [perm[k:k + bs] for k in range(0, n, bs)]
        self.total_steps = len(self.steps)
        self.done_steps = 0
        self.adapter: Adapter | None = None
        self.last_loss = None
        self.overflows = 0
        self.remaining_tokens = sum(self.lens[i] for s in self.steps for i in s)

    def next_step_tokens(self):
        return sum(self.lens[i] for i in self.steps[self.done_steps])

    def priority(self):
        s = self.spec
        return (0 if s["tier"] == "fast" else 1, s["deadline"], s["arrival"])


class Engine:
    def __init__(self, base: Base, mb_tokens=8192, mb_pad=12288, ce_chunk=1024, grad_ckpt=False):
        self.base = base
        self.fwd = Forward(base, ce_chunk=ce_chunk, grad_ckpt=grad_ckpt)
        self.mb_tokens, self.mb_pad = mb_tokens, mb_pad
        self.stats = {"iterations": 0, "tokens": 0, "steps": 0, "overflows": 0, "oom": 0, "busy_s": 0.0}

    def _microbatches(self, rows):
        """rows: [(slot, ids, labels)] grouped by slot -> list of row lists within the token budgets."""
        mbs, cur, real, L = [], [], 0, 0
        for r in rows:
            n = len(r[1])
            nl = max(L, n)
            if cur and (real + n > self.mb_tokens or (len(cur) + 1) * nl > self.mb_pad):
                mbs.append(cur)
                cur, real, nl = [], 0, n
            cur.append(r)
            real += n
            L = nl
        if cur:
            mbs.append(cur)
        return mbs

    def iterate(self, jobs: list[JobRun]):
        """One optimizer step for each job (or a retry at half the loss scale on overflow). -> per-job results."""
        t0 = time.time()
        rows, weight_of, ntok = [], {}, {}
        for slot, j in enumerate(jobs):
            if j.adapter is None:
                s = j.spec
                j.adapter = Adapter(s["r"], s["alpha"], s["targets"], s["lr"], s["seed"], self.base)
            idx = sorted(j.steps[j.done_steps], key=lambda i: j.lens[i])
            n = sum(j.ntok[i] for i in idx)
            ntok[slot] = n
            weight_of[slot] = j.adapter.loss_scale / n if n else 0.0
            rows += [(slot, j.rows[i][0], j.rows[i][1]) for i in idx]
        adapters = {slot: j.adapter for slot, j in enumerate(jobs)}
        dev = self.base.device
        loss_sum = torch.zeros(len(jobs), dtype=torch.float32, device=dev)
        while True:
            try:
                self._run_microbatches(rows, weight_of, adapters, loss_sum)
                break
            except torch.OutOfMemoryError:
                for j in jobs:
                    j.adapter.opt.zero_grad(set_to_none=True)
                    j.adapter.uncast()
                loss_sum.zero_()
                torch.cuda.empty_cache()
                self.stats["oom"] += 1
                if self.mb_tokens <= 256:
                    raise
                self.mb_tokens, self.mb_pad = self.mb_tokens // 2, self.mb_pad // 2
        found = []
        for slot, j in enumerate(jobs):
            a = j.adapter
            for p in a.params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            f = torch.zeros(1, device=dev)
            grads = [p.grad for p in a.params]
            if ntok[slot] == 0:
                found.append(f)  # no answer tokens: do not unscale / step (AdamW would still apply weight decay)
                continue
            if dev.type == "cuda":
                torch._amp_foreach_non_finite_check_and_unscale_(grads, f, torch.full((1,), 1.0 / a.loss_scale,
                                                                                      device=dev))
            else:
                f += sum(float(~torch.isfinite(g).all()) for g in grads)
                torch._foreach_mul_(grads, 1.0 / a.loss_scale)
            found.append(f)
        found = torch.cat(found).cpu().tolist()
        losses = loss_sum.cpu().tolist()
        results = []
        for slot, j in enumerate(jobs):
            a = j.adapter
            if ntok[slot] == 0:
                a.opt.zero_grad(set_to_none=True)
                j.remaining_tokens -= sum(j.lens[i] for i in j.steps[j.done_steps])
                j.done_steps += 1
                j.last_loss = 0.0
                self.stats["steps"] += 1
                results.append((j, True))
                continue
            if found[slot] > 0:
                a.opt.zero_grad(set_to_none=True)
                a.loss_scale = max(a.loss_scale / 2, 1.0)
                j.overflows += 1
                self.stats["overflows"] += 1
                results.append((j, False))
                continue
            torch.nn.utils.clip_grad_norm_(a.params, 1.0, foreach=dev.type == "cuda")
            a.opt.step()
            a.opt.zero_grad(set_to_none=True)
            if a.loss_scale < INIT_SCALE:
                a.loss_scale = min(a.loss_scale * 2, INIT_SCALE)
            j.remaining_tokens -= sum(j.lens[i] for i in j.steps[j.done_steps])
            j.done_steps += 1
            j.last_loss = losses[slot] / ntok[slot]
            self.stats["steps"] += 1
            results.append((j, True))
        self.stats["iterations"] += 1
        self.stats["tokens"] += sum(len(r[1]) for r in rows)
        self.stats["busy_s"] += time.time() - t0
        return results

    def _run_microbatches(self, rows, weight_of, adapters, loss_sum):
        dev = self.base.device
        for mb in self._microbatches(rows):
            present = {r[0] for r in mb}
            for s in present:
                adapters[s].cast()
            bt = Batch(mb, weight_of, adapters, dev)
            if bt.pred.numel():
                losses = self.fwd.token_losses(bt)
                (losses * bt.wts).sum().backward()
                slots = torch.tensor(bt.slot_of_pred, dtype=torch.long, device=dev)
                loss_sum.index_add_(0, slots, losses.detach())
            for s in present:
                adapters[s].uncast()

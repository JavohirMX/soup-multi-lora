"""Shared training step of many LoRA adapters over one frozen base.

Each Adapter packs its weights across all layers into contiguous per-target slabs [n_layers, ...], cutting
cast/unscale/clip/AdamW launches by ~28x. Micro-batches are bucketed by sequence length before slicing
(then sorted by adapter slot inside each micro-batch) to cut attention padding in heterogeneous runs.
"""
from __future__ import annotations

import math
import os
import random
import time

import torch

from .model import TARGETS, Base, Batch, Forward
from .triton_kernels import _HAS_TRITON, fused_clip_and_adamw, fused_unscale_and_norm

INIT_SCALE = float(os.environ.get("SOUP_INIT_SCALE", "4096.0"))
GROWTH_INTERVAL = int(os.environ.get("SOUP_GROWTH_INTERVAL", "100"))
LEN_BUCKET_SIZE = 128


def _move_opt_state_to_cpu(state: dict) -> dict:
    out = {}
    for k, v in state.items():
        if isinstance(v, torch.Tensor):
            out[k] = (v.detach().cpu().clone(), v.device.type)
        else:
            out[k] = (v, None)
    return out


class Adapter:
    def __init__(self, r, alpha, targets, lr, seed, base: Base, _empty=False):
        self.r, self.alpha, self.targets = r, alpha, set(targets)
        self.scale = alpha / r
        self.lr = lr
        self.dtype = base.dtype
        self.n_layers = base.n_layers
        self.device = base.device
        self.A_slabs: dict[str, torch.Tensor] = {}
        self.B_slabs: dict[str, torch.Tensor] = {}
        self.A: dict[tuple[int, str], torch.Tensor] = {}
        self.B: dict[tuple[int, str], torch.Tensor] = {}
        self.params: list[torch.Tensor] = []
        dev = base.device
        if not _empty:
            a_buf = {t: torch.empty(base.n_layers, r, base.shapes[t][1], dtype=torch.float32)
                     for t in TARGETS if t in self.targets}
            g = torch.Generator().manual_seed(seed)
            for li in range(base.n_layers):
                for t in TARGETS:
                    if t not in self.targets:
                        continue
                    _, inn = base.shapes[t]
                    bound = 1.0 / math.sqrt(inn)  # kaiming_uniform_(a=sqrt(5)), PEFT's default for lora_A
                    a_buf[t][li].copy_((torch.rand(r, inn, generator=g) * 2 - 1) * bound)
            for t in TARGETS:
                if t not in self.targets:
                    continue
                out, _ = base.shapes[t]
                a_slab = a_buf[t].to(dev).requires_grad_()
                b_slab = torch.zeros(base.n_layers, out, r, device=dev, dtype=torch.float32, requires_grad=True)
                self.A_slabs[t] = a_slab
                self.B_slabs[t] = b_slab
                self.params += [a_slab, b_slab]
                for li in range(base.n_layers):
                    self.A[li, t] = a_slab[li]
                    self.B[li, t] = b_slab[li]
            self._init_opt(lr)
        cuda = dev.type == "cuda"
        self.loss_scale = INIT_SCALE if cuda else 1.0
        self.clean_steps = 0
        self._half_A: dict[str, torch.Tensor] | None = None
        self._half_B: dict[str, torch.Tensor] | None = None
        self._half_A_qkv: torch.Tensor | None = None
        self._half_A_gu: torch.Tensor | None = None

    def _init_opt(self, lr: float):
        cuda = self.device.type == "cuda"
        self.opt = torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                                     fused=cuda, foreach=None if cuda else False)

    def cast(self):
        self._half_A = {t: slab.to(self.dtype) for t, slab in self.A_slabs.items()}
        self._half_B = {t: (slab * self.scale).to(self.dtype) for t, slab in self.B_slabs.items()}
        if "q_proj" in self._half_A and "k_proj" in self._half_A and "v_proj" in self._half_A:
            self._half_A_qkv = torch.cat(
                [self._half_A["q_proj"], self._half_A["k_proj"], self._half_A["v_proj"]], dim=1
            )
        else:
            self._half_A_qkv = None
        if "gate_proj" in self._half_A and "up_proj" in self._half_A:
            self._half_A_gu = torch.cat([self._half_A["gate_proj"], self._half_A["up_proj"]], dim=1)
        else:
            self._half_A_gu = None

    def uncast(self):
        self._half_A = None
        self._half_B = None
        self._half_A_qkv = None
        self._half_A_gu = None

    def half_weights(self, li: int, name: str):
        if self._half_A is None or name not in self._half_A:
            return None
        return self._half_A[name][li], self._half_B[name][li]

    def half_slab(self, name: str):
        return self._half_A[name], self._half_B[name]

    def nbytes(self):
        return sum(p.numel() for p in self.params) * 16

    def state_for_export(self):
        """PEFT key -> fp32 CPU tensor."""
        out = {}
        for t in TARGETS:
            if t not in self.A_slabs:
                continue
            mod = "self_attn" if t in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            a_cpu = self.A_slabs[t].detach().float().cpu().contiguous()
            b_cpu = self.B_slabs[t].detach().float().cpu().contiguous()
            for li in range(self.n_layers):
                p = f"base_model.model.model.layers.{li}.{mod}.{t}"
                out[f"{p}.lora_A.weight"] = a_cpu[li]
                out[f"{p}.lora_B.weight"] = b_cpu[li]
        return out

    def grads_for_export(self):
        """PEFT key -> fp32 CPU grad tensor (used for parity verification)."""
        out = {}
        for t in TARGETS:
            if t not in self.A_slabs:
                continue
            mod = "self_attn" if t in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            ag = self.A_slabs[t].grad.detach().float().cpu()
            bg = self.B_slabs[t].grad.detach().float().cpu()
            for li in range(self.n_layers):
                p = f"base_model.model.model.layers.{li}.{mod}.{t}"
                out[f"{p}.lora_A.weight"] = ag[li]
                out[f"{p}.lora_B.weight"] = bg[li]
        return out

    def export_split_weights(self, on_device: bool = False) -> dict:
        """Lightweight half-precision weights for 2-GPU split-step helper."""
        if on_device:
            return {
                "A": {t: w.detach().to(self.dtype) for t, w in self.A_slabs.items()},
                "B": {t: (w.detach() * self.scale).to(self.dtype) for t, w in self.B_slabs.items()},
            }
        return {
            "A": {t: w.detach().to(self.dtype).cpu().contiguous() for t, w in self.A_slabs.items()},
            "B": {t: (w.detach() * self.scale).to(self.dtype).cpu().contiguous() for t, w in self.B_slabs.items()},
        }

    def add_split_grads(self, remote_grads: dict):
        """Accumulate fp32 CPU gradients returned by a 2-GPU split-step helper."""
        dev = self.device
        with torch.no_grad():
            for t in TARGETS:
                if t not in self.A_slabs:
                    continue
                ag = remote_grads["A"].get(t)
                bg = remote_grads["B"].get(t)
                if ag is not None:
                    a_p = self.A_slabs[t]
                    ag_d = ag.to(device=dev, dtype=torch.float32)
                    a_p.grad = ag_d if a_p.grad is None else a_p.grad + ag_d
                if bg is not None:
                    b_p = self.B_slabs[t]
                    bg_d = bg.to(device=dev, dtype=torch.float32)
                    b_p.grad = bg_d if b_p.grad is None else b_p.grad + bg_d

    def export_migration(self) -> dict:
        """Serialize weights, optimizer state, and loss scale to CPU for cross-GPU migration."""
        sd = self.opt.state_dict()
        cpu_state = {k: _move_opt_state_to_cpu(v) for k, v in sd["state"].items()}
        return {
            "A": {t: w.detach().cpu().contiguous() for t, w in self.A_slabs.items()},
            "B": {t: w.detach().cpu().contiguous() for t, w in self.B_slabs.items()},
            "opt_state": {"state": cpu_state, "param_groups": sd["param_groups"]},
            "loss_scale": self.loss_scale,
            "clean_steps": self.clean_steps,
        }

    @classmethod
    def from_migration(cls, spec: dict, payload: dict, base: Base) -> "Adapter":
        ad = cls(spec["r"], spec["alpha"], spec["targets"], spec["lr"], spec["seed"], base, _empty=True)
        dev = base.device
        for t in TARGETS:
            if t not in ad.targets:
                continue
            a_slab = payload["A"][t].to(device=dev, dtype=torch.float32).requires_grad_()
            b_slab = payload["B"][t].to(device=dev, dtype=torch.float32).requires_grad_()
            ad.A_slabs[t] = a_slab
            ad.B_slabs[t] = b_slab
            ad.params += [a_slab, b_slab]
            for li in range(base.n_layers):
                ad.A[li, t] = a_slab[li]
                ad.B[li, t] = b_slab[li]
        ad._init_opt(spec["lr"])
        osd = payload["opt_state"]
        dev_state = {}
        for k, v in osd["state"].items():
            st = {}
            for sk, (sv, orig_dev) in v.items():
                if isinstance(sv, torch.Tensor):
                    target_dev = dev if orig_dev == "cuda" and dev.type == "cuda" else torch.device("cpu")
                    st[sk] = sv.to(device=target_dev)
                else:
                    st[sk] = sv
            dev_state[k] = st
        ad.opt.load_state_dict({"state": dev_state, "param_groups": osd["param_groups"]})
        ad.loss_scale = payload["loss_scale"]
        ad.clean_steps = payload["clean_steps"]
        return ad


class _SplitHelperAdapter:
    """Ephemeral optimizer-free adapter view used by a helper GPU during a 2-GPU split step."""

    def __init__(self, spec: dict, weights_half: dict, base: Base):
        self.r = spec["r"]
        self.scale = spec["alpha"] / spec["r"]
        self.targets = set(spec["targets"])
        self.dtype = base.dtype
        self.device = base.device
        self.A_slabs: dict[str, torch.Tensor] = {}
        self.B_slabs: dict[str, torch.Tensor] = {}
        self._half_A: dict[str, torch.Tensor] | None = None
        self._half_B: dict[str, torch.Tensor] | None = None
        self._half_A_qkv: torch.Tensor | None = None
        self._half_A_gu: torch.Tensor | None = None
        for t in TARGETS:
            if t not in self.targets:
                continue
            wa = weights_half["A"][t].to(device=self.device, dtype=torch.float32)
            wb = weights_half["B"][t].to(device=self.device, dtype=torch.float32)
            self.A_slabs[t] = (wa if wa.is_leaf else wa.clone()).requires_grad_()
            self.B_slabs[t] = (wb if wb.is_leaf else wb.clone()).requires_grad_()

    def cast(self):
        self._half_A = {t: slab.to(self.dtype) for t, slab in self.A_slabs.items()}
        self._half_B = {t: slab.to(self.dtype) for t, slab in self.B_slabs.items()}
        if "q_proj" in self._half_A and "k_proj" in self._half_A and "v_proj" in self._half_A:
            self._half_A_qkv = torch.cat(
                [self._half_A["q_proj"], self._half_A["k_proj"], self._half_A["v_proj"]], dim=1
            )
        else:
            self._half_A_qkv = None
        if "gate_proj" in self._half_A and "up_proj" in self._half_A:
            self._half_A_gu = torch.cat([self._half_A["gate_proj"], self._half_A["up_proj"]], dim=1)
        else:
            self._half_A_gu = None

    def uncast(self):
        self._half_A = None
        self._half_B = None
        self._half_A_qkv = None
        self._half_A_gu = None

    def half_weights(self, li: int, name: str):
        if name not in self._half_A:
            return None
        return self._half_A[name][li], self._half_B[name][li]

    def half_slab(self, name: str):
        return self._half_A[name], self._half_B[name]


class JobRun:
    """Worker-side state of one job: its rows, the step plan and, once started, its adapter."""

    def __init__(self, spec):
        self.spec = spec
        self.id = spec["id"]
        self.rows = spec["rows"]
        self.pred_meta = []
        self.ntok = []
        for _, lab in self.rows:
            offs, tgts = [], []
            for j in range(len(lab) - 1):
                yt = lab[j + 1]
                if yt != -100:
                    offs.append(j)
                    tgts.append(yt)
            self.pred_meta.append((offs, tgts))
            self.ntok.append(len(offs))
        self.lens = [len(ids) for ids, _ in self.rows]
        n, bs = len(self.rows), spec["batch_size"]
        rng = random.Random(spec["seed"])
        len_jitter = float(os.environ.get("SOUP_LEN_JITTER", "-1.0"))
        shuffle_mode = os.environ.get("SOUP_SHUFFLE_MODE", "torch")
        self.steps = []
        for ep in range(spec["epochs"]):
            if shuffle_mode == "torch":
                g = torch.Generator().manual_seed((spec["seed"] + ep) % (2**63))
                perm = torch.randperm(n, generator=g).tolist()
            else:
                perm = list(range(n))
                rng.shuffle(perm)
            if len_jitter >= 0.0:
                perm.sort(key=lambda i: self.lens[i] * (1.0 + rng.uniform(-len_jitter, len_jitter)))
                ep_steps = [perm[k:k + bs] for k in range(0, n, bs)]
                rng.shuffle(ep_steps)
                self.steps += ep_steps
            else:
                self.steps += [perm[k:k + bs] for k in range(0, n, bs)]
        self.total_steps = len(self.steps)
        self.done_steps = 0
        self.adapter: Adapter | None = None
        self.last_loss = None
        self.overflows = 0
        self.remaining_tokens = sum(self.lens[i] for s in self.steps for i in s)

    def next_step_tokens(self):
        return sum(self.lens[i] for i in self.steps[self.done_steps])

    def remaining_steps(self):
        return self.total_steps - self.done_steps

    def priority(self):
        s = self.spec
        return (0 if s["tier"] == "fast" else 1, s["deadline"], s["arrival"])

    def row_entry(self, slot: int, idx: int):
        ids, lab = self.rows[idx]
        p_off, p_tgt = self.pred_meta[idx]
        return (slot, ids, lab, p_off, p_tgt)

    def export_migration(self) -> dict:
        return {
            "spec": self.spec,
            "done_steps": self.done_steps,
            "last_loss": self.last_loss,
            "overflows": self.overflows,
            "remaining_tokens": self.remaining_tokens,
            "adapter": self.adapter.export_migration() if self.adapter is not None else None,
        }

    @classmethod
    def from_migration(cls, payload: dict, base: Base) -> "JobRun":
        jr = cls(payload["spec"])
        jr.done_steps = payload["done_steps"]
        jr.last_loss = payload["last_loss"]
        jr.overflows = payload["overflows"]
        jr.remaining_tokens = payload["remaining_tokens"]
        if payload["adapter"] is not None:
            jr.adapter = Adapter.from_migration(payload["spec"], payload["adapter"], base)
        return jr


class Engine:
    def __init__(self, base: Base, mb_tokens=8192, mb_pad=12288, ce_chunk=512, grad_ckpt=False):
        self.base = base
        self.fwd = Forward(base, ce_chunk=ce_chunk, grad_ckpt=grad_ckpt)
        self.mb_tokens, self.mb_pad = mb_tokens, mb_pad
        self.stats = {"iterations": 0, "tokens": 0, "steps": 0, "overflows": 0, "oom": 0, "busy_s": 0.0}
        self.graph_runner = None
        if (not grad_ckpt) and base.device.type == "cuda" and os.environ.get("SOUP_N1_GRAPH", "1") == "1":
            from .cuda_graph import StaticGraphRunner
            self.graph_runner = StaticGraphRunner(base, ce_chunk=ce_chunk)

    def _microbatches(self, rows):
        """rows: [(slot, ids, labels, ...)]. Bucketed by length before slicing, then sorted by slot per micro-batch."""
        bucketed = sorted(rows, key=lambda r: ((len(r[1]) - 1) // LEN_BUCKET_SIZE, r[0], len(r[1])))
        mbs, cur, real, L = [], [], 0, 0
        for r in bucketed:
            n = len(r[1])
            nl = max(L, n)
            if cur and (real + n > self.mb_tokens or (len(cur) + 1) * nl > self.mb_pad):
                cur.sort(key=lambda x: (x[0], len(x[1])))
                mbs.append(cur)
                cur, real, nl = [], 0, n
            cur.append(r)
            real += n
            L = nl
        if cur:
            cur.sort(key=lambda x: (x[0], len(x[1])))
            mbs.append(cur)
        return mbs

    def _apply_step_updates(self, jobs: list[JobRun], ntok: dict[int, int], loss_sum: torch.Tensor,
                            extra_found: list[bool] | None = None):
        dev = self.base.device
        n_jobs = len(jobs)
        use_fused = (
            _HAS_TRITON
            and dev.type == "cuda"
            and os.environ.get("SOUP_FUSED_ADAMW", "1") != "0"
        )
        if use_fused:
            inf_buf = torch.zeros(n_jobs, dtype=torch.int32, device=dev)
            norm_sq_buf = torch.zeros(n_jobs, dtype=torch.float32, device=dev)
            for slot, j in enumerate(jobs):
                if ntok[slot] == 0:
                    continue
                fused_unscale_and_norm(
                    j.adapter,
                    1.0 / j.adapter.loss_scale,
                    inf_buf[slot:slot + 1],
                    norm_sq_buf[slot:slot + 1],
                )
            sync_vec = torch.cat([inf_buf.float(), loss_sum]).cpu().tolist()
            found_vals = sync_vec[:n_jobs]
            losses = sync_vec[n_jobs:]
        else:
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
            # Single consolidated GPU->CPU sync for both non-finite flags and step losses
            sync_vec = torch.cat([torch.cat(found), loss_sum]).cpu().tolist()
            found_vals = sync_vec[:n_jobs]
            losses = sync_vec[n_jobs:]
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
            ovf = found_vals[slot] > 0 or (extra_found is not None and extra_found[slot])
            if ovf:
                a.opt.zero_grad(set_to_none=True)
                a.loss_scale = max(a.loss_scale / 2, 1.0)
                a.clean_steps = 0
                j.overflows += 1
                self.stats["overflows"] += 1
                if a.loss_scale <= 1.0 and j.overflows >= 24:
                    raise RuntimeError(f"persistent gradient overflow on job {j.id} at scale={a.loss_scale}")
                results.append((j, False))
                continue
            if use_fused:
                fused_clip_and_adamw(a, norm_sq_buf[slot:slot + 1], max_norm=1.0)
            else:
                torch.nn.utils.clip_grad_norm_(a.params, 1.0, foreach=dev.type == "cuda")
                a.opt.step()
                a.opt.zero_grad(set_to_none=True)
            a.clean_steps += 1
            if a.loss_scale < INIT_SCALE and a.clean_steps >= GROWTH_INTERVAL:
                a.loss_scale = min(a.loss_scale * 2, INIT_SCALE)
                a.clean_steps = 0
            j.remaining_tokens -= sum(j.lens[i] for i in j.steps[j.done_steps])
            j.done_steps += 1
            j.last_loss = losses[slot] / ntok[slot]
            self.stats["steps"] += 1
            results.append((j, True))
        return results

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
            rows += [j.row_entry(slot, i) for i in idx]
        adapters = {slot: j.adapter for slot, j in enumerate(jobs)}
        dev = self.base.device
        loss_sum = torch.zeros(len(jobs), dtype=torch.float32, device=dev)
        ran_graph = False
        if len(jobs) == 1 and jobs[0].overflows == 0 and self.graph_runner is not None and ntok[0] > 0:
            raw_loss = self.graph_runner.run_step(jobs[0], rows, weight_of[0])
            if raw_loss is not None:
                loss_sum[0] = raw_loss
                ran_graph = True
        if not ran_graph:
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
        results = self._apply_step_updates(jobs, ntok, loss_sum)
        self.stats["iterations"] += 1
        self.stats["tokens"] += sum(len(r[1]) for r in rows)
        self.stats["busy_s"] += time.time() - t0
        return results

    def prepare_split_step(self, job: JobRun, shm_pool=None, owner_idx: int = 0):
        """Partition one job's next step across 2 GPUs balanced by sequence length."""
        if job.adapter is None:
            s = job.spec
            job.adapter = Adapter(s["r"], s["alpha"], s["targets"], s["lr"], s["seed"], self.base)
        idx = sorted(job.steps[job.done_steps], key=lambda i: -job.lens[i])
        idx_local, idx_remote = [], []
        tok_l = tok_r = 0
        for i in idx:
            if tok_l <= tok_r:
                idx_local.append(i)
                tok_l += job.lens[i]
            else:
                idx_remote.append(i)
                tok_r += job.lens[i]
        idx_local.sort(key=lambda i: job.lens[i])
        idx_remote.sort(key=lambda i: job.lens[i])
        total_ntok = sum(job.ntok[i] for i in idx)
        weight = job.adapter.loss_scale / total_ntok if total_ntok else 0.0
        local_rows = [job.row_entry(0, i) for i in idx_local]
        remote_rows = [(0, job.rows[i][0], job.rows[i][1], job.pred_meta[i][0], job.pred_meta[i][1]) for i in idx_remote]
        if shm_pool is not None and shm_pool.enabled:
            layout = shm_pool.pack_weights(owner_idx, job.adapter.export_split_weights(on_device=True))
            if layout is not None:
                return local_rows, remote_rows, total_ntok, weight, {"shm_layout": layout, "owner_idx": owner_idx}
        return local_rows, remote_rows, total_ntok, weight, job.adapter.export_split_weights(on_device=False)

    def run_local_split_half(self, job: JobRun, local_rows, weight: float) -> float:
        dev = self.base.device
        loss_sum = torch.zeros(1, dtype=torch.float32, device=dev)
        if local_rows:
            self._run_microbatches(local_rows, {0: weight}, {0: job.adapter}, loss_sum)
        return float(loss_sum.item())

    def compute_split_grads(self, spec: dict, remote_rows, weights_half: dict, weight: float,
                            shm_pool=None, reply_to: int | None = None):
        """Helper-GPU side of a 2-GPU split step: compute fp32 gradients for remote_rows only."""
        dev = self.base.device
        if shm_pool is not None and isinstance(weights_half, dict) and "shm_layout" in weights_half:
            weights_half = shm_pool.unpack_weights(weights_half["owner_idx"], weights_half["shm_layout"], dev)
        helper = _SplitHelperAdapter(spec, weights_half, self.base)
        loss_sum = torch.zeros(1, dtype=torch.float32, device=dev)
        if remote_rows:
            self._run_microbatches(remote_rows, {0: weight}, {0: helper}, loss_sum)
        ovf = False
        scale = helper.scale
        if shm_pool is not None and shm_pool.enabled and reply_to is not None:
            flat_grads = []
            with torch.no_grad():
                for t in TARGETS:
                    if t not in helper.targets:
                        continue
                    ag = helper.A_slabs[t].grad
                    bg = helper.B_slabs[t].grad
                    if ag is not None:
                        if not torch.isfinite(ag).all():
                            ovf = True
                        flat_grads.append(("A", t, ag))
                    if bg is not None:
                        if not torch.isfinite(bg).all():
                            ovf = True
                        flat_grads.append(("B", t, bg * scale))
            g_layout = shm_pool.pack_grads(reply_to, flat_grads)
            if g_layout is not None:
                return {"shm_layout": g_layout, "owner_idx": reply_to}, float(loss_sum.item()), ovf
        grads_cpu = {"A": {}, "B": {}}
        with torch.no_grad():
            for t in TARGETS:
                if t not in helper.targets:
                    continue
                ag = helper.A_slabs[t].grad
                bg = helper.B_slabs[t].grad
                if ag is not None:
                    if not torch.isfinite(ag).all():
                        ovf = True
                    grads_cpu["A"][t] = ag.detach().float().cpu().contiguous()
                if bg is not None:
                    if not torch.isfinite(bg).all():
                        ovf = True
                    grads_cpu["B"][t] = (bg.detach().float() * scale).cpu().contiguous()
        return grads_cpu, float(loss_sum.item()), ovf

    def finish_split_step(self, job: JobRun, total_ntok: int, local_loss: float, remote_res: tuple,
                          step_tokens: int, shm_pool=None):
        """Primary-GPU side: merge helper grads and execute the single exact AdamW step."""
        t0 = time.time()
        remote_grads, remote_loss, remote_ovf = remote_res
        if shm_pool is not None and isinstance(remote_grads, dict) and "shm_layout" in remote_grads:
            remote_grads = shm_pool.unpack_grads(remote_grads["owner_idx"], remote_grads["shm_layout"], self.base.device)
        job.adapter.add_split_grads(remote_grads)
        loss_sum = torch.tensor([local_loss + remote_loss], dtype=torch.float32, device=self.base.device)
        res = self._apply_step_updates([job], {0: total_ntok}, loss_sum, extra_found=[remote_ovf])
        self.stats["iterations"] += 1
        self.stats["tokens"] += step_tokens
        self.stats["busy_s"] += time.time() - t0
        return res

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

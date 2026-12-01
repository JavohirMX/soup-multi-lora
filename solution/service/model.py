"""Frozen Qwen3 base with a packed multi-adapter LoRA forward.

Tokens of all rows in a micro-batch are packed into one [T, hidden] tensor, rows of one adapter contiguous, so every
linear layer (the bulk of the FLOPs) runs without padding and each adapter's LoRA runs on its own token range.
Only attention scatters the tokens into a right-padded [B, L] layout: with a causal mask, padding at the end of a row
is never attended to by that row's real tokens, so no padding mask is needed and the memory-efficient SDPA kernel
(the one that runs on T4) is used.
"""
from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
TARGETS = ATTN + MLP


class Base:
    def __init__(self, path: str, device: torch.device, dtype: torch.dtype):
        cfg = json.load(open(os.path.join(path, "config.json")))
        self.device, self.dtype = device, dtype
        self.hidden = cfg["hidden_size"]
        self.n_layers = cfg["num_hidden_layers"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = cfg.get("head_dim") or self.hidden // self.n_heads
        self.eps = cfg["rms_norm_eps"]
        theta = cfg.get("rope_theta") or (cfg.get("rope_parameters") or {}).get("rope_theta", 1e6)
        sd = load_file(os.path.join(path, "model.safetensors"))
        w = lambda k: sd[k].to(device=device, dtype=dtype)  # noqa: E731
        self.embed = w("model.embed_tokens.weight")
        self.lm_head = self.embed if cfg.get("tie_word_embeddings", False) or "lm_head.weight" not in sd \
            else w("lm_head.weight")
        self.norm = w("model.norm.weight")
        self.layers = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            self.layers.append({
                "in_norm": w(p + "input_layernorm.weight"), "post_norm": w(p + "post_attention_layernorm.weight"),
                "q_norm": w(p + "self_attn.q_norm.weight"), "k_norm": w(p + "self_attn.k_norm.weight"),
                **{t: w(p + f"self_attn.{t}.weight") for t in ATTN}, **{t: w(p + f"mlp.{t}.weight") for t in MLP}})
        del sd
        self.shapes = {t: tuple(self.layers[0][t].shape) for t in TARGETS}  # (out, in)
        inv = 1.0 / (theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.max_pos = 8192
        f = torch.outer(torch.arange(self.max_pos, dtype=torch.float32), inv)
        emb = torch.cat([f, f], dim=-1)
        self.cos = emb.cos().to(device=device, dtype=dtype)
        self.sin = emb.sin().to(device=device, dtype=dtype)


def rms(x, w, eps):
    dt = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return w * x.to(dt)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Batch:
    """One packed micro-batch. rows: [(slot, ids, labels)] with rows of one slot contiguous.
    weight_of: slot -> loss weight per answer token (loss scale / answer tokens of the slot's whole step)."""

    def __init__(self, rows, weight_of, adapters, device):
        ids, pos, flat, pred, tgt, wts, slot_of_pred = [], [], [], [], [], [], []
        self.segments = []  # (start, end, adapter)
        L = max(len(r[1]) for r in rows)
        t = 0
        for b, (slot, x, lab) in enumerate(rows):
            n = len(x)
            if self.segments and self.segments[-1][2] is adapters[slot]:
                s, _, a = self.segments[-1]
                self.segments[-1] = (s, t + n, a)
            else:
                self.segments.append((t, t + n, adapters[slot]))
            ids.extend(x)
            pos.extend(range(n))
            flat.extend(range(b * L, b * L + n))
            for j in range(n - 1):
                if lab[j + 1] != -100:
                    pred.append(t + j)
                    tgt.append(lab[j + 1])
                    wts.append(weight_of[slot])
                    slot_of_pred.append(slot)
            t += n
        self.B, self.L, self.T = len(rows), L, t
        dev = device
        self.ids = torch.tensor(ids, dtype=torch.long, device=dev)
        self.pos = torch.tensor(pos, dtype=torch.long, device=dev)
        self.flat = torch.tensor(flat, dtype=torch.long, device=dev)
        self.pred = torch.tensor(pred, dtype=torch.long, device=dev)
        self.tgt = torch.tensor(tgt, dtype=torch.long, device=dev)
        self.wts = torch.tensor(wts, dtype=torch.float32, device=dev)
        self.slot_of_pred = slot_of_pred


class ChunkedCE(torch.autograd.Function):
    """Per-token cross entropy of h @ W^T without keeping the [N, vocab] logits: the backward recomputes them chunk by
    chunk. W is frozen, so only the gradient with respect to h is produced."""

    @staticmethod
    def forward(ctx, h, W, tgt, chunk):
        out = torch.empty(h.shape[0], dtype=torch.float32, device=h.device)
        for s in range(0, h.shape[0], chunk):
            lg = (h[s:s + chunk] @ W.t()).float()
            out[s:s + chunk] = torch.logsumexp(lg, -1) - lg.gather(1, tgt[s:s + chunk, None]).squeeze(1)
        ctx.save_for_backward(h, W, tgt)
        ctx.chunk = chunk
        return out

    @staticmethod
    def backward(ctx, g):
        h, W, tgt = ctx.saved_tensors
        gh = torch.empty_like(h)
        for s in range(0, h.shape[0], ctx.chunk):
            p = torch.softmax((h[s:s + ctx.chunk] @ W.t()).float(), -1)
            p[torch.arange(p.shape[0], device=p.device), tgt[s:s + ctx.chunk]] -= 1.0
            p.mul_(g[s:s + ctx.chunk, None])
            gh[s:s + ctx.chunk] = p.to(h.dtype) @ W
        return gh, None, None, None


class Forward:
    def __init__(self, base: Base, ce_chunk=1024, grad_ckpt=False):
        self.m, self.ce_chunk, self.grad_ckpt = base, ce_chunk, grad_ckpt

    def _lin(self, x, li, name, segs, W):
        y = F.linear(x, W)
        pieces, any_lora = [], False
        for s, e, a in segs:
            ab = a.half_weights(li, name)
            if ab is None:
                pieces.append(None)
                continue
            any_lora = True
            pieces.append(F.linear(F.linear(x[s:e], ab[0]), ab[1]))
        if not any_lora:
            return y
        out = y.shape[1]
        delta = [p if p is not None else y.new_zeros(e - s, out) for p, (s, e, _) in zip(pieces, segs)]
        return y + (delta[0] if len(delta) == 1 else torch.cat(delta, 0))

    def _layer(self, h, li, bt: Batch):
        m, P = self.m, self.m.layers[li]
        segs, T = bt.segments, bt.T
        x = rms(h, P["in_norm"], m.eps)
        q = self._lin(x, li, "q_proj", segs, P["q_proj"]).view(T, m.n_heads, m.head_dim)
        k = self._lin(x, li, "k_proj", segs, P["k_proj"]).view(T, m.n_kv, m.head_dim)
        v = self._lin(x, li, "v_proj", segs, P["v_proj"]).view(T, m.n_kv, m.head_dim)
        q, k = rms(q, P["q_norm"], m.eps), rms(k, P["k_norm"], m.eps)
        cos, sin = m.cos[bt.pos][:, None, :], m.sin[bt.pos][:, None, :]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        rep = m.n_heads // m.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        BL = bt.B * bt.L

        def pad(z):
            zp = z.new_zeros(BL, z.shape[1], z.shape[2]).index_copy(0, bt.flat, z)
            return zp.view(bt.B, bt.L, z.shape[1], z.shape[2]).transpose(1, 2)

        o = F.scaled_dot_product_attention(pad(q), pad(k), pad(v), is_causal=True)
        o = o.transpose(1, 2).reshape(BL, m.n_heads * m.head_dim).index_select(0, bt.flat)
        h = h + self._lin(o, li, "o_proj", segs, P["o_proj"])
        x = rms(h, P["post_norm"], m.eps)
        g = self._lin(x, li, "gate_proj", segs, P["gate_proj"])
        u = self._lin(x, li, "up_proj", segs, P["up_proj"])
        return h + self._lin(F.silu(g) * u, li, "down_proj", segs, P["down_proj"])

    def hidden(self, bt: Batch):
        h = F.embedding(bt.ids, self.m.embed)
        for li in range(self.m.n_layers):
            if self.grad_ckpt and torch.is_grad_enabled():
                h = checkpoint(self._layer, h, li, bt, use_reentrant=False)
            else:
                h = self._layer(h, li, bt)
        return rms(h, self.m.norm, self.m.eps)

    def token_losses(self, bt: Batch):
        """Per answer-token loss (fp32), aligned with bt.pred / bt.tgt / bt.wts."""
        h = self.hidden(bt).index_select(0, bt.pred)
        return ChunkedCE.apply(h, self.m.lm_head, bt.tgt, self.ce_chunk)

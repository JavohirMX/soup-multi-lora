"""Flat shared-memory IPC buffers for zero-pickle 2-GPU elastic split-step and migration.

Each worker index ``i`` owns one outgoing fp16 weight buffer (``w_bufs[i]``) and one incoming
fp32 gradient buffer (``g_bufs[i]``) allocated via ``torch.empty(...).share_memory_()``. Because at
most one split request per primary worker is ever in flight at a time, channels are race-free.
"""
from __future__ import annotations

import os
import torch


DEFAULT_MAX_FLOATS = int(os.environ.get("SOUP_SHM_MAX_FLOATS", str(42_000_000)))


class SplitShmPool:
    """Pre-allocated flat shared-memory buffers for tensor transfer across spawned GPU workers."""

    def __init__(self, n_workers: int, max_floats: int = DEFAULT_MAX_FLOATS, w_dtype: torch.dtype = torch.float16):
        self.n_workers = n_workers
        self.max_floats = max_floats
        self.w_dtype = w_dtype
        self.w_bufs: list[torch.Tensor] = []
        self.g_bufs: list[torch.Tensor] = []
        self.enabled = n_workers > 1 and os.environ.get("SOUP_IPC_SHM", "0") == "1"
        if not self.enabled:
            return
        try:
            for _ in range(n_workers):
                self.w_bufs.append(torch.empty(max_floats, dtype=w_dtype).share_memory_())
                self.g_bufs.append(torch.empty(max_floats, dtype=torch.float32).share_memory_())
        except Exception:
            # Fall back gracefully to standard queue serialization if /dev/shm is constrained
            self.w_bufs.clear()
            self.g_bufs.clear()
            self.enabled = False

    def pack_weights(self, owner_idx: int, weights_half: dict) -> list[tuple[str, str, tuple[int, ...], int, int]] | None:
        """Pack GPU/CPU half-precision weight slabs into ``w_bufs[owner_idx]``; return layout or None."""
        if not self.enabled:
            return None
        tensors, layout = [], []
        off = 0
        for kind in ("A", "B"):
            for t, w in weights_half[kind].items():
                flat = w.detach().contiguous().view(-1)
                n = flat.numel()
                if off + n > self.max_floats:
                    return None
                tensors.append(flat)
                layout.append((kind, t, tuple(w.shape), off, off + n))
                off += n
        if not tensors:
            return []
        cat = torch.cat(tensors, dim=0)
        self.w_bufs[owner_idx][:off].copy_(cat)
        return layout

    def unpack_weights(self, owner_idx: int, layout: list[tuple[str, str, tuple[int, ...], int, int]], device: torch.device) -> dict:
        """Copy flat shared buffer once to ``device`` and slice into A/B slab views."""
        out = {"A": {}, "B": {}}
        if not layout:
            return out
        total = layout[-1][4]
        flat_dev = self.w_bufs[owner_idx][:total].to(device=device, dtype=torch.float32)
        for kind, t, shape, s, e in layout:
            out[kind][t] = flat_dev[s:e].view(shape)
        return out

    def pack_grads(self, reply_to_idx: int, flat_grads: list[tuple[str, str, torch.Tensor]]) -> list[tuple[str, str, tuple[int, ...], int, int]] | None:
        """Pack fp32 grad tensors into ``g_bufs[reply_to_idx]``; return layout or None."""
        if not self.enabled:
            return None
        tensors, layout = [], []
        off = 0
        for kind, t, g in flat_grads:
            flat = g.detach().float().contiguous().view(-1)
            n = flat.numel()
            if off + n > self.max_floats:
                return None
            tensors.append(flat)
            layout.append((kind, t, tuple(g.shape), off, off + n))
            off += n
        if not tensors:
            return []
        cat = torch.cat(tensors, dim=0)
        self.g_bufs[reply_to_idx][:off].copy_(cat)
        return layout

    def unpack_grads(self, owner_idx: int, layout: list[tuple[str, str, tuple[int, ...], int, int]], device: torch.device) -> dict:
        """Copy flat fp32 grads once from ``g_bufs[owner_idx]`` to ``device`` and return A/B dict."""
        out = {"A": {}, "B": {}}
        if not layout:
            return out
        total = layout[-1][4]
        flat_dev = self.g_bufs[owner_idx][:total].to(device=device, dtype=torch.float32)
        for kind, t, shape, s, e in layout:
            out[kind][t] = flat_dev[s:e].view(shape)
        return out

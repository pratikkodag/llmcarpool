"""Slot-based key/value cache.

One pre-allocated tensor holds the attention keys (and another the values) of
every sequence the engine is running. A sequence owns one slot from admission
until it finishes, so memory is reserved once and never reallocated while
serving.

Shape: [n_layers, max_slots, n_kv_heads, max_ctx, head_dim]
"""

from __future__ import annotations

import torch


class KVCache:
    def __init__(
        self,
        n_layers: int,
        max_slots: int,
        n_kv_heads: int,
        max_ctx: int,
        head_dim: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        shape = (n_layers, max_slots, n_kv_heads, max_ctx, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_slots = max_slots
        self.max_ctx = max_ctx
        self._free = list(range(max_slots - 1, -1, -1))

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2

    def alloc(self) -> int | None:
        """Take a free slot, or None when every slot is in use."""
        return self._free.pop() if self._free else None

    def free(self, slot: int) -> None:
        # Stale keys are left in place: a new owner overwrites each position
        # before the attention mask lets anything read it.
        self._free.append(slot)

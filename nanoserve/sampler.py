"""Batched next-token sampling where every row has its own settings."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0  # 0 means greedy
    top_p: float = 1.0
    top_k: int = 0  # 0 means no limit
    stop: list[str] = field(default_factory=list)
    seed: int | None = None
    ignore_eos: bool = False  # keep generating to max_tokens; used by benchmarks

    def __post_init__(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be non-negative")


def sample(
    logits: torch.Tensor,  # [B, V]
    params: list[SamplingParams],
    generators: list[torch.Generator | None],
) -> list[int]:
    greedy_ids = logits.argmax(dim=-1)
    rows = [i for i, p in enumerate(params) if p.temperature > 0]
    if not rows:
        return greedy_ids.tolist()

    out = greedy_ids.tolist()
    idx = torch.tensor(rows, device=logits.device)
    sub = logits[idx].float()
    vocab = sub.shape[-1]

    temps = torch.tensor([params[i].temperature for i in rows], device=sub.device)
    top_k = torch.tensor([params[i].top_k or vocab for i in rows], device=sub.device)
    top_p = torch.tensor([params[i].top_p for i in rows], device=sub.device)

    sorted_logits, sorted_ids = (sub / temps[:, None]).sort(dim=-1, descending=True)
    rank = torch.arange(vocab, device=sub.device)
    sorted_logits.masked_fill_(rank[None, :] >= top_k[:, None], float("-inf"))
    probs = sorted_logits.softmax(dim=-1)
    # Drop tokens once the probability mass before them already exceeds top_p;
    # the most likely token always survives.
    before = probs.cumsum(dim=-1) - probs
    probs.masked_fill_(before > top_p[:, None], 0.0)

    for j, i in enumerate(rows):
        choice = torch.multinomial(probs[j], 1, generator=generators[i])
        out[i] = int(sorted_ids[j, choice])
    return out

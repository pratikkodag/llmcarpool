"""Synthetic load: a fixed set of varied chat prompts and a result summary.

Shared by the benchmark script, the dashboard's load test button and the MCP
``run_load_test`` tool, so all three measure the same workload.
"""

from __future__ import annotations

import statistics

TOPICS = [
    "the ocean",
    "a mountain village",
    "how bread is made",
    "the history of the bicycle",
    "why leaves change colour",
    "a day in the life of a lighthouse keeper",
    "the rules of chess",
    "how rainbows form",
    "a small robot learning to paint",
    "the benefits of walking",
    "how bees make honey",
    "the first day at a new school",
    "why we sleep",
    "a trip by train",
    "how a compass works",
    "the life of a river",
]


def build_prompts(tokenizer, n: int) -> list[list[int]]:
    prompts = []
    for i in range(n):
        # Vary the length so prefill batches need padding, as real traffic does.
        detail = " Include specific details and examples." * (i % 4)
        question = f"Write a short paragraph about {TOPICS[i % len(TOPICS)]}.{detail}"
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
            )
            prompts.append(tokenizer(text, add_special_tokens=False).input_ids)
        else:
            prompts.append(tokenizer(question).input_ids)
    return prompts


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def summarize(name: str, wall: float, ttfts: list[float], latencies: list[float], tokens: int) -> dict:
    return {
        "mode": name,
        "wall_s": round(wall, 2),
        "tokens": tokens,
        "throughput_tok_s": round(tokens / wall, 1),
        "ttft_mean_s": round(statistics.mean(ttfts), 2),
        "ttft_p95_s": round(percentile(ttfts, 0.95), 2),
        "latency_mean_s": round(statistics.mean(latencies), 2),
        "latency_p95_s": round(percentile(latencies, 0.95), 2),
    }

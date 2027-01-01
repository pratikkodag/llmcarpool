"""In-memory metrics recorded by the engine and read by the dashboard and MCP.

Two kinds of data are kept: one bucket per second of activity (tokens, steps,
step time, peak running and waiting requests) and a record per finished
request. Both are bounded, so a long-running server does not grow.
"""

from __future__ import annotations

import threading
import time
from collections import deque


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


class Metrics:
    def __init__(self, window_s: int = 900, max_requests: int = 200) -> None:
        self.window_s = window_s
        self.started = time.time()
        self._lock = threading.Lock()
        # second -> [generated tokens, prompt tokens, steps, step seconds, running, waiting]
        self._buckets: dict[int, list[float]] = {}
        self._requests: deque[dict] = deque(maxlen=max_requests)
        self._totals = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._by_reason: dict[str, int] = {}

    def _bucket(self, second: int) -> list[float]:
        bucket = self._buckets.get(second)
        if bucket is None:
            bucket = self._buckets[second] = [0, 0, 0, 0.0, 0, 0]
            if len(self._buckets) > self.window_s + 60:
                cutoff = second - self.window_s
                for old in [s for s in self._buckets if s < cutoff]:
                    del self._buckets[old]
        return bucket

    def on_step(
        self,
        started: float,
        ended: float,
        generated: int,
        prompt_tokens: int,
        running: int,
        waiting: int,
    ) -> None:
        """Record one engine step. Times are wall-clock seconds."""
        with self._lock:
            # A step longer than a second still shows as busy for its whole span.
            for second in range(int(started), int(ended) + 1):
                bucket = self._bucket(second)
                bucket[4] = max(bucket[4], running)
                bucket[5] = max(bucket[5], waiting)
            bucket = self._bucket(int(ended))
            bucket[0] += generated
            bucket[1] += prompt_tokens
            bucket[2] += 1
            bucket[3] += ended - started

    def on_finish(self, req, reason: str) -> None:
        done = req.finish_time
        first = req.first_token_time
        n = len(req.output_ids)
        record = {
            "id": req.request_id,
            "finished_at": round(time.time(), 3),
            "prompt_tokens": len(req.prompt_ids),
            "completion_tokens": n,
            "queue_s": _round(req.admit_time - req.arrival_time) if req.admit_time else None,
            "ttft_s": _round(first - req.arrival_time) if first else None,
            "total_s": _round(done - req.arrival_time),
            # Mean gap between tokens after the first one.
            "per_token_ms": _round((done - first) / (n - 1) * 1000, 2) if first and n > 1 else None,
            "finish_reason": reason,
        }
        with self._lock:
            self._requests.append(record)
            self._totals["requests"] += 1
            self._totals["prompt_tokens"] += record["prompt_tokens"]
            self._totals["completion_tokens"] += n
            self._by_reason[reason] = self._by_reason.get(reason, 0) + 1

    def snapshot(self, window: int = 120, recent: int = 50) -> dict:
        window = max(10, min(window, self.window_s))
        # The current second is still filling, so the series ends one second back.
        end = int(time.time()) - 1
        seconds = range(end - window + 1, end + 1)
        with self._lock:
            rows = [self._buckets.get(s) for s in seconds]
            requests = list(self._requests)
            totals = dict(self._totals)
            by_reason = dict(self._by_reason)

        series = {
            "t": list(seconds),
            "tokens": [int(r[0]) if r else 0 for r in rows],
            "prompt_tokens": [int(r[1]) if r else 0 for r in rows],
            "step_ms": [round(r[3] / r[2] * 1000, 1) if r and r[2] else None for r in rows],
            "running": [int(r[4]) if r else 0 for r in rows],
            "waiting": [int(r[5]) if r else 0 for r in rows],
        }
        served = [r for r in requests if r["finish_reason"] != "cancelled"]

        def values(key: str) -> list[float]:
            return [r[key] for r in served if r[key] is not None]

        summary = {
            "tokens_per_s_10s": round(sum(series["tokens"][-10:]) / 10, 1),
            "tokens_per_s_peak": max(series["tokens"]),
            "ttft_p50_s": _round(_pct(values("ttft_s"), 0.5)),
            "ttft_p95_s": _round(_pct(values("ttft_s"), 0.95)),
            "latency_p50_s": _round(_pct(values("total_s"), 0.5)),
            "latency_p95_s": _round(_pct(values("total_s"), 0.95)),
            "queue_p50_s": _round(_pct(values("queue_s"), 0.5)),
            "queue_p95_s": _round(_pct(values("queue_s"), 0.95)),
            "per_token_p50_ms": _round(_pct(values("per_token_ms"), 0.5), 1),
            "per_token_p95_ms": _round(_pct(values("per_token_ms"), 0.95), 1),
            "sample_requests": len(served),
        }
        return {
            "uptime_s": round(time.time() - self.started),
            "summary": summary,
            "totals": {**totals, "by_finish_reason": by_reason},
            "series": series,
            "requests": requests[-recent:][::-1],
        }

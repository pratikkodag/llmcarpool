"""In-memory metrics recorded by the engine and read by the dashboard and MCP.

Three kinds of data are kept: one bucket per second of activity (tokens,
steps, step time, peak running and waiting requests, estimated compute), a
record per finished request, and one memory and CPU sample per second. All are
bounded, so a long-running server does not grow.
"""

from __future__ import annotations

import threading
import time
from collections import deque

from llmcarpool.sysinfo import CpuMeter, rss_bytes

SOURCES = ("api", "loadtest", "dashboard")
GEN, PROMPT, STEPS, STEP_S, RUNNING, WAITING, FLOPS, BY_SOURCE = range(8)


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


class Metrics:
    def __init__(self, window_s: int = 900, max_requests: int = 500) -> None:
        self.window_s = window_s
        self.started = time.time()
        self._lock = threading.Lock()
        # second -> [generated, prompt tokens, steps, step seconds, running, waiting, flops, {source: generated}]
        self._buckets: dict[int, list] = {}
        self._system: dict[int, tuple[int | None, float | None]] = {}
        self._cpu = CpuMeter()
        self._requests: deque[dict] = deque(maxlen=max_requests)
        self._totals = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._by_reason: dict[str, int] = {}
        self._by_source: dict[str, int] = {}
        # What counts as good service. None means no target for that measure.
        self.targets: dict[str, float | None] = {"ttft_s": None, "tokens_per_s": None}

    def _bucket(self, second: int) -> list:
        bucket = self._buckets.get(second)
        if bucket is None:
            bucket = self._buckets[second] = [0, 0, 0, 0.0, 0, 0, 0.0, None]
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
        flops: float = 0.0,
        by_source: dict[str, int] | None = None,
    ) -> None:
        """Record one engine step. Times are wall-clock seconds."""
        with self._lock:
            # A step longer than a second still shows as busy for its whole span.
            for second in range(int(started), int(ended) + 1):
                bucket = self._bucket(second)
                bucket[RUNNING] = max(bucket[RUNNING], running)
                bucket[WAITING] = max(bucket[WAITING], waiting)
            bucket = self._bucket(int(ended))
            bucket[GEN] += generated
            bucket[PROMPT] += prompt_tokens
            bucket[STEPS] += 1
            bucket[STEP_S] += ended - started
            bucket[FLOPS] += flops
            if by_source:
                per_source = bucket[BY_SOURCE]
                if per_source is None:
                    per_source = bucket[BY_SOURCE] = {}
                for source, count in by_source.items():
                    per_source[source] = per_source.get(source, 0) + count
        self.sample_system()

    def sample_system(self) -> None:
        """Record memory and CPU for the current second, at most once per second."""
        second = int(time.time())
        if second in self._system:
            return
        cpu = self._cpu.read()
        if cpu is None:
            return
        with self._lock:
            self._system[second] = (rss_bytes(), cpu)
            if len(self._system) > self.window_s + 60:
                cutoff = second - self.window_s
                for old in [s for s in self._system if s < cutoff]:
                    del self._system[old]

    def set_targets(self, ttft_s: float | None, tokens_per_s: float | None) -> dict[str, float | None]:
        for name, value in (("ttft_s", ttft_s), ("tokens_per_s", tokens_per_s)):
            if value is not None and not value > 0:
                raise ValueError(f"{name} must be greater than zero, or null for no target")
        self.targets = {"ttft_s": ttft_s, "tokens_per_s": tokens_per_s}
        return dict(self.targets)

    def on_finish(self, req, reason: str) -> None:
        done = req.finish_time
        first = req.first_token_time
        admitted = req.admit_time
        n = len(req.output_ids)
        record = {
            "id": req.request_id,
            "source": getattr(req, "source", "api"),
            "finished_at": round(time.time(), 3),
            "prompt_tokens": len(req.prompt_ids),
            "completion_tokens": n,
            # The three parts of a request's life: waiting for a slot, reading the prompt, generating.
            "queue_s": _round(admitted - req.arrival_time) if admitted else None,
            "prefill_s": _round(first - admitted) if first and admitted else None,
            "decode_s": _round(done - first) if first else None,
            "ttft_s": _round(first - req.arrival_time) if first else None,
            "total_s": _round(done - req.arrival_time),
            # Mean gap between tokens after the first one, and the same thing as a speed.
            "per_token_ms": _round((done - first) / (n - 1) * 1000, 2) if first and n > 1 else None,
            "tokens_per_s": _round((n - 1) / (done - first), 1) if first and n > 1 and done > first else None,
            "finish_reason": reason,
        }
        with self._lock:
            self._requests.append(record)
            self._totals["requests"] += 1
            self._totals["prompt_tokens"] += record["prompt_tokens"]
            self._totals["completion_tokens"] += n
            self._by_reason[reason] = self._by_reason.get(reason, 0) + 1
            self._by_source[record["source"]] = self._by_source.get(record["source"], 0) + 1

    def _meets(self, record: dict) -> bool | None:
        """Whether a request met every target that is set. None when no target is set."""
        ttft, speed = self.targets["ttft_s"], self.targets["tokens_per_s"]
        if ttft is None and speed is None:
            return None
        if ttft is not None and (record["ttft_s"] is None or record["ttft_s"] > ttft):
            return False
        # A one-token answer has no speed to judge, so it can only fail on time to first token.
        if speed is not None and record["tokens_per_s"] is not None and record["tokens_per_s"] < speed:
            return False
        return True

    def snapshot(self, window: int = 120, recent: int = 200, source: str | None = None) -> dict:
        """Everything recorded, over the last `window` seconds. `source` narrows requests and tokens."""
        self.sample_system()
        window = max(10, min(window, self.window_s))
        # The current second is still filling, so the series ends one second back.
        end = int(time.time()) - 1
        seconds = range(end - window + 1, end + 1)
        with self._lock:
            rows = [self._buckets.get(s) for s in seconds]
            system = [self._system.get(s) for s in seconds]
            requests = list(self._requests)
            totals = dict(self._totals)
            by_reason = dict(self._by_reason)
            by_source = dict(self._by_source)
            latest_system = self._system[max(self._system)] if self._system else (None, None)

        def generated(row) -> int:
            if not row:
                return 0
            if source is None:
                return int(row[GEN])
            return int((row[BY_SOURCE] or {}).get(source, 0))

        series = {
            "t": list(seconds),
            "tokens": [generated(r) for r in rows],
            "prompt_tokens": [int(r[PROMPT]) if r else 0 for r in rows],
            "step_ms": [round(r[STEP_S] / r[STEPS] * 1000, 1) if r and r[STEPS] else None for r in rows],
            "running": [int(r[RUNNING]) if r else 0 for r in rows],
            "waiting": [int(r[WAITING]) if r else 0 for r in rows],
            "gflops": [round(r[FLOPS] / 1e9, 2) if r else 0 for r in rows],
            "memory_mb": [round(s[0] / 2**20) if s and s[0] else None for s in system],
            "cpu_percent": [s[1] if s else None for s in system],
        }
        if source is not None:
            requests = [r for r in requests if r["source"] == source]
        for record in requests:
            record["met_targets"] = self._meets(record)
        served = [r for r in requests if r["finish_reason"] != "cancelled"]

        def values(key: str) -> list[float]:
            return [r[key] for r in served if r[key] is not None]

        def mean(key: str) -> float | None:
            found = values(key)
            return _round(sum(found) / len(found)) if found else None

        judged = [r["met_targets"] for r in served if r["met_targets"] is not None]
        summary = {
            "tokens_per_s_10s": round(sum(series["tokens"][-10:]) / 10, 1),
            "tokens_per_s_peak": max(series["tokens"]),
            "gflops_per_s_10s": round(sum(series["gflops"][-10:]) / 10, 2),
            "ttft_p50_s": _round(_pct(values("ttft_s"), 0.5)),
            "ttft_p95_s": _round(_pct(values("ttft_s"), 0.95)),
            "latency_p50_s": _round(_pct(values("total_s"), 0.5)),
            "latency_p95_s": _round(_pct(values("total_s"), 0.95)),
            "queue_p50_s": _round(_pct(values("queue_s"), 0.5)),
            "queue_p95_s": _round(_pct(values("queue_s"), 0.95)),
            "per_token_p50_ms": _round(_pct(values("per_token_ms"), 0.5), 1),
            "per_token_p95_ms": _round(_pct(values("per_token_ms"), 0.95), 1),
            "request_tokens_per_s_p50": _round(_pct(values("tokens_per_s"), 0.5), 1),
            "mean_queue_s": mean("queue_s"),
            "mean_prefill_s": mean("prefill_s"),
            "mean_decode_s": mean("decode_s"),
            "sample_requests": len(served),
            # Share of judged requests that met every target; None until a target is set.
            "attainment": round(sum(judged) / len(judged), 3) if judged else None,
            "requests_meeting_targets": sum(judged) if judged else 0,
            "requests_judged": len(judged),
        }
        return {
            "uptime_s": round(time.time() - self.started),
            "summary": summary,
            "targets": dict(self.targets),
            "totals": {**totals, "by_finish_reason": by_reason, "by_source": by_source},
            "system": {
                "memory_mb": round(latest_system[0] / 2**20) if latest_system[0] else None,
                "cpu_percent": latest_system[1],
            },
            "series": series,
            "requests": requests[-recent:][::-1],
        }

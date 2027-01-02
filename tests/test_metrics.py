"""Metrics bookkeeping, checked with a controlled clock and no model."""

from types import SimpleNamespace

import pytest

from llmcarpool import metrics as metrics_module
from llmcarpool.metrics import Metrics


@pytest.fixture
def clock(monkeypatch):
    state = SimpleNamespace(now=1_000_000.0)
    monkeypatch.setattr(metrics_module.time, "time", lambda: state.now)
    return state


def finished(rid, arrival=0.0, admit=0.5, first=1.0, done=3.0, prompt=10, tokens=5):
    return SimpleNamespace(
        request_id=rid,
        prompt_ids=[0] * prompt,
        output_ids=[0] * tokens,
        arrival_time=arrival,
        admit_time=admit,
        first_token_time=first,
        finish_time=done,
    )


def test_tokens_land_in_the_second_the_step_ended(clock):
    m = Metrics()
    m.on_step(clock.now, clock.now + 0.2, generated=8, prompt_tokens=30, running=4, waiting=2)
    clock.now += 5
    series = m.snapshot(window=10)["series"]
    at = series["t"].index(1_000_000)
    assert series["tokens"][at] == 8
    assert series["prompt_tokens"][at] == 30
    assert series["step_ms"][at] == pytest.approx(200, abs=1)
    assert (series["running"][at], series["waiting"][at]) == (4, 2)
    assert sum(series["tokens"]) == 8


def test_a_long_step_counts_as_busy_for_its_whole_span(clock):
    m = Metrics()
    m.on_step(clock.now, clock.now + 2.5, generated=3, prompt_tokens=0, running=3, waiting=1)
    clock.now += 6
    series = m.snapshot(window=10)["series"]
    start = series["t"].index(1_000_000)
    assert series["running"][start : start + 3] == [3, 3, 3]
    assert series["waiting"][start : start + 3] == [1, 1, 1]
    # The tokens are counted once, when the step finished.
    assert series["tokens"][start : start + 3] == [0, 0, 3]


def test_idle_seconds_are_zero_with_no_step_time(clock):
    m = Metrics()
    clock.now += 30
    series = m.snapshot(window=20)["series"]
    assert len(series["t"]) == 20
    assert set(series["tokens"]) == {0}
    assert set(series["step_ms"]) == {None}


def test_the_current_second_is_left_out(clock):
    m = Metrics()
    m.on_step(clock.now, clock.now, generated=5, prompt_tokens=0, running=1, waiting=0)
    series = m.snapshot(window=10)["series"]
    assert series["t"][-1] == int(clock.now) - 1
    assert sum(series["tokens"]) == 0


def test_window_is_clamped(clock):
    m = Metrics(window_s=100)
    assert len(m.snapshot(window=1)["series"]["t"]) == 10
    assert len(m.snapshot(window=5000)["series"]["t"]) == 100


def test_old_buckets_are_dropped(clock):
    m = Metrics(window_s=30)
    for _ in range(500):
        m.on_step(clock.now, clock.now, generated=1, prompt_tokens=0, running=1, waiting=0)
        clock.now += 1
    assert len(m._buckets) <= 30 + 60 + 1


def test_request_record_and_summary(clock):
    m = Metrics()
    m.on_finish(finished("a", first=1.0, done=3.0, tokens=5), "stop")
    m.on_finish(finished("b", first=2.0, done=6.0, tokens=9), "length")
    snap = m.snapshot()

    newest, oldest = snap["requests"]
    assert (newest["id"], oldest["id"]) == ("b", "a")
    assert oldest["queue_s"] == 0.5 and oldest["ttft_s"] == 1.0 and oldest["total_s"] == 3.0
    assert oldest["per_token_ms"] == 500.0  # 2 s over the 4 tokens after the first

    assert snap["totals"] == {
        "requests": 2,
        "prompt_tokens": 20,
        "completion_tokens": 14,
        "by_finish_reason": {"stop": 1, "length": 1},
        "by_source": {"api": 2},
    }
    assert snap["summary"]["ttft_p50_s"] in (1.0, 2.0)
    assert snap["summary"]["ttft_p95_s"] == 2.0
    assert snap["summary"]["sample_requests"] == 2


def test_cancelled_and_single_token_requests(clock):
    m = Metrics()
    never_started = finished("c", admit=None, first=None, done=4.0, tokens=0)
    m.on_finish(never_started, "cancelled")
    m.on_finish(finished("d", tokens=1), "length")
    snap = m.snapshot()

    cancelled = next(r for r in snap["requests"] if r["id"] == "c")
    assert cancelled["queue_s"] is None and cancelled["ttft_s"] is None and cancelled["per_token_ms"] is None
    single = next(r for r in snap["requests"] if r["id"] == "d")
    assert single["per_token_ms"] is None  # one token has no gap to measure

    # Cancelled requests count in the totals but not in the latency summary.
    assert snap["totals"]["requests"] == 2
    assert snap["summary"]["sample_requests"] == 1
    assert snap["summary"]["per_token_p50_ms"] is None


def test_request_history_is_bounded(clock):
    m = Metrics(max_requests=5)
    for i in range(12):
        m.on_finish(finished(f"r{i}"), "stop")
    snap = m.snapshot()
    assert [r["id"] for r in snap["requests"]] == ["r11", "r10", "r9", "r8", "r7"]
    assert snap["totals"]["requests"] == 12

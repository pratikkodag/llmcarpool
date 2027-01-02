"""Request sources, latency targets, the compute estimate, and memory and CPU readings."""

from types import SimpleNamespace

import pytest
from conftest import MODEL_ID
from fastapi.testclient import TestClient

from llmcarpool import metrics as metrics_module
from llmcarpool.engine import Engine
from llmcarpool.metrics import Metrics
from llmcarpool.sampler import SamplingParams
from llmcarpool.server import create_app
from llmcarpool.sysinfo import CpuMeter, rss_bytes


def finished(rid, source="api", admit=0.5, first=1.0, done=3.0, tokens=5):
    return SimpleNamespace(
        request_id=rid, source=source, prompt_ids=[0] * 10, output_ids=[0] * tokens,
        arrival_time=0.0, admit_time=admit, first_token_time=first, finish_time=done,
    )  # fmt: skip


def make(loaded, slots=2):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=slots, max_ctx=128)
    return TestClient(create_app(engine, tokenizer, MODEL_ID)), engine


# ---- time split and per-request speed


def test_request_time_is_split_into_queue_prompt_and_generation():
    m = Metrics()
    m.on_finish(finished("a", admit=0.5, first=1.25, done=3.25, tokens=5), "stop")
    record = m.snapshot()["requests"][0]
    assert (record["queue_s"], record["prefill_s"], record["decode_s"]) == (0.5, 0.75, 2.0)
    assert record["queue_s"] + record["prefill_s"] + record["decode_s"] == record["total_s"]
    assert record["tokens_per_s"] == 2.0  # four tokens after the first, over two seconds
    summary = m.snapshot()["summary"]
    assert (summary["mean_queue_s"], summary["mean_prefill_s"], summary["mean_decode_s"]) == (0.5, 0.75, 2.0)


# ---- targets


def test_no_targets_means_nothing_is_judged():
    m = Metrics()
    m.on_finish(finished("a"), "stop")
    snap = m.snapshot()
    assert snap["targets"] == {"ttft_s": None, "tokens_per_s": None}
    assert snap["summary"]["attainment"] is None and snap["summary"]["requests_judged"] == 0
    assert snap["requests"][0]["met_targets"] is None


def test_attainment_counts_requests_meeting_every_target():
    m = Metrics()
    m.on_finish(finished("fast", first=1.0, done=2.0, tokens=21), "stop")  # 20 tokens/s
    m.on_finish(finished("slow-start", first=4.0, done=5.0, tokens=21), "stop")  # late first token
    m.on_finish(finished("slow-tokens", first=1.0, done=11.0, tokens=21), "stop")  # 2 tokens/s
    m.on_finish(finished("gone", first=1.0, done=2.0, tokens=21), "cancelled")  # the client left
    m.set_targets(ttft_s=2.0, tokens_per_s=10.0)
    snap = m.snapshot()
    met = {r["id"]: r["met_targets"] for r in snap["requests"]}
    assert met["fast"] is True and met["slow-start"] is False and met["slow-tokens"] is False
    # A cancelled request is not the server's failure and is left out of the share.
    assert snap["summary"]["requests_judged"] == 3
    assert snap["summary"]["requests_meeting_targets"] == 1
    assert snap["summary"]["attainment"] == pytest.approx(1 / 3, abs=0.001)


def test_one_target_alone_is_enough_to_judge():
    m = Metrics()
    m.on_finish(finished("a", first=1.0, done=11.0, tokens=21), "stop")
    m.set_targets(ttft_s=2.0, tokens_per_s=None)
    assert m.snapshot()["summary"]["attainment"] == 1.0


@pytest.mark.parametrize("bad", [{"ttft_s": 0, "tokens_per_s": None}, {"ttft_s": None, "tokens_per_s": -1}])
def test_targets_must_be_positive(bad):
    m = Metrics()
    with pytest.raises(ValueError, match="greater than zero"):
        m.set_targets(**bad)
    assert m.targets == {"ttft_s": None, "tokens_per_s": None}


def test_targets_endpoint(loaded):
    client, engine = make(loaded)
    with client:
        assert client.get("/api/targets").json() == {"ttft_s": None, "tokens_per_s": None}
        r = client.post("/api/targets", json={"ttft_s": 1.5, "tokens_per_s": 8})
        assert r.status_code == 200 and r.json() == {"ttft_s": 1.5, "tokens_per_s": 8.0}
        assert client.get("/api/stats").json()["targets"] == {"ttft_s": 1.5, "tokens_per_s": 8.0}
        assert client.post("/api/targets", json={"ttft_s": -1}).status_code == 400
        assert client.post("/api/targets", json={}).json() == {"ttft_s": None, "tokens_per_s": None}
    assert engine.metrics.targets == {"ttft_s": None, "tokens_per_s": None}


# ---- sources


def test_requests_carry_their_source_and_can_be_filtered(loaded):
    client, _ = make(loaded)
    prompt = {"prompt": "The sea is", "max_tokens": 3, "temperature": 0, "ignore_eos": True}
    with client:
        client.post("/v1/completions", json=prompt)
        client.post("/v1/completions", json=prompt, headers={"X-Llmcarpool-Source": "dashboard"})
        client.post("/v1/completions", json=prompt, headers={"X-Llmcarpool-Source": "something-else"})
        client.post("/api/loadtest", json={"requests": 2, "max_tokens": 3})
        everything = client.get("/api/stats").json()
        api = client.get("/api/stats", params={"source": "api"}).json()
        load = client.get("/api/stats", params={"source": "loadtest"}).json()
        assert client.get("/api/stats", params={"source": "nope"}).status_code == 400

    assert everything["totals"]["by_source"] == {"api": 2, "dashboard": 1, "loadtest": 2}
    assert [r["source"] for r in api["requests"]] == ["api", "api"]
    assert [r["source"] for r in load["requests"]] == ["loadtest", "loadtest"]
    # The latency figures follow the filter; the lifetime totals do not.
    assert api["summary"]["sample_requests"] == 2 and load["summary"]["sample_requests"] == 2
    assert api["totals"]["requests"] == 5


def test_tokens_per_second_follow_the_source_filter(monkeypatch):
    now = SimpleNamespace(value=1_000_000.0)
    monkeypatch.setattr(metrics_module.time, "time", lambda: now.value)
    m = Metrics()
    m.on_step(now.value, now.value, generated=5, prompt_tokens=0, running=2, waiting=0,
              by_source={"api": 2, "loadtest": 3})  # fmt: skip
    now.value += 5
    assert sum(m.snapshot(window=10)["series"]["tokens"]) == 5
    assert sum(m.snapshot(window=10, source="api")["series"]["tokens"]) == 2
    assert sum(m.snapshot(window=10, source="loadtest")["series"]["tokens"]) == 3
    assert sum(m.snapshot(window=10, source="dashboard")["series"]["tokens"]) == 0


def test_active_requests_show_their_source(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=1, max_ctx=64)
    engine.submit(tokenizer("Hello").input_ids, SamplingParams(max_tokens=4, ignore_eos=True),
                  lambda out: None, source="loadtest")  # fmt: skip
    engine.step()
    assert engine.active_requests()[0]["source"] == "loadtest"
    while engine.has_work():
        engine.step()


# ---- compute estimate


def test_flops_estimate_matches_a_hand_calculation(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=1, max_ctx=64)
    cfg = model.cfg
    layer_weights = sum(p.numel() for p in model.model.layers.parameters())
    head = cfg.vocab_size * cfg.hidden_size
    attention = 4 * cfg.num_hidden_layers * cfg.hidden_size

    assert engine.flops_for(1, 0, 1) == 2 * layer_weights + 2 * head
    assert engine.flops_for(0, 1, 0) == attention
    # Three tokens through the layers, looking back over 0 + 1 + 2 tokens, one of them sampled.
    assert engine.flops_for(3, 3, 1) == 2 * layer_weights * 3 + 2 * head + attention * 3


def test_a_run_records_the_estimated_compute(loaded, monkeypatch):
    model, tokenizer, _ = loaded
    now = SimpleNamespace(value=2_000_000.0)
    monkeypatch.setattr(metrics_module.time, "time", lambda: now.value)
    engine = Engine(model, tokenizer, max_slots=1, max_ctx=64)
    ids = tokenizer("The sea is").input_ids
    n = len(ids)
    engine.submit(ids, SamplingParams(max_tokens=3, ignore_eos=True), lambda out: None)
    while engine.has_work():
        engine.step()
    now.value += 3
    # Prefill: n tokens looking back over 0..n-1, one sampled. Then two decode
    # steps, each one token looking back over n and n+1, each sampling one.
    expected = (
        engine.flops_for(n, n * (n - 1) // 2, 1) + engine.flops_for(1, n, 1) + engine.flops_for(1, n + 1, 1)
    )
    recorded = sum(engine.metrics.snapshot(window=10)["series"]["gflops"])
    assert recorded == pytest.approx(expected / 1e9, abs=0.02)


def test_stats_expose_the_estimate_constants(loaded):
    client, engine = make(loaded)
    with client:
        server = client.get("/api/stats").json()["server"]
    assert server["flops_per_token_base"] == engine.flops_for(1, 0, 1)
    assert server["flops_per_context_token"] == engine.flops_for(0, 1, 0)
    assert server["parameters"] == sum(p.numel() for p in engine.model.parameters())


# ---- memory and CPU


def test_memory_reading_is_plausible():
    rss = rss_bytes()
    assert rss is not None and 10 * 2**20 < rss < 64 * 2**30


def test_cpu_meter_reports_a_share_of_the_machine():
    meter = CpuMeter()
    assert meter.read() is None  # too soon after the previous reading
    import time

    end = time.perf_counter() + 0.3
    while time.perf_counter() < end:
        sum(range(2000))
    value = meter.read()
    assert value is not None and 0 <= value <= 100


def test_memory_and_cpu_history_holds_each_reading(monkeypatch):
    """A reading taken in one second shows in the history once that second has closed."""
    now = SimpleNamespace(value=3_000_000.0)
    monkeypatch.setattr(metrics_module.time, "time", lambda: now.value)
    monkeypatch.setattr(metrics_module, "rss_bytes", lambda: 300 * 2**20)
    m = Metrics()
    monkeypatch.setattr(m._cpu, "read", lambda: 37.5)

    m.sample_system()
    m.sample_system()  # a second reading in the same second is ignored
    now.value += 2
    snap = m.snapshot(window=10)
    at = snap["series"]["t"].index(3_000_000)
    assert snap["series"]["memory_mb"][at] == 300 and snap["series"]["cpu_percent"][at] == 37.5
    assert sum(v is not None for v in snap["series"]["memory_mb"]) == 1
    assert snap["system"] == {"memory_mb": 300, "cpu_percent": 37.5}


def test_no_reading_is_recorded_when_the_cpu_meter_has_none(monkeypatch):
    """The meter gives nothing when asked again too soon; that must not store an empty reading."""
    now = SimpleNamespace(value=3_100_000.0)
    monkeypatch.setattr(metrics_module.time, "time", lambda: now.value)
    m = Metrics()
    monkeypatch.setattr(m._cpu, "read", lambda: None)
    m.sample_system()
    now.value += 2
    snap = m.snapshot(window=10)
    assert set(snap["series"]["memory_mb"]) == {None}
    assert snap["system"] == {"memory_mb": None, "cpu_percent": None}


def test_stats_include_memory_and_cpu(loaded):
    """The live server reports its own memory and processor use."""
    import time

    client, _ = make(loaded)
    with client:
        client.post("/api/loadtest", json={"requests": 2, "max_tokens": 4})
        # The processor meter needs a fifth of a second between readings. Wait longer
        # than that, so this request is guaranteed to take one.
        time.sleep(0.3)
        stats = client.get("/api/stats", params={"window": 30}).json()
    assert stats["system"]["memory_mb"] > 50
    assert 0 <= stats["system"]["cpu_percent"] <= 100
    assert len(stats["series"]["memory_mb"]) == 30 and len(stats["series"]["cpu_percent"]) == 30

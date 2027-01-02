"""Metrics, dashboard, runtime settings and the MCP tools."""

import asyncio
import time

import pytest
from conftest import MODEL_ID
from fastapi.testclient import TestClient

from llmcarpool.engine import Engine
from llmcarpool.sampler import SamplingParams
from llmcarpool.server import create_app


def make(loaded, slots=3):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=slots, max_ctx=128)
    return TestClient(create_app(engine, tokenizer, MODEL_ID)), engine


def test_dashboard_is_served(loaded):
    client, _ = make(loaded)
    with client:
        r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "api/stats" in r.text


def test_load_test_and_stats_agree(loaded):
    client, engine = make(loaded)
    with client:
        result = client.post("/api/loadtest", json={"requests": 5, "max_tokens": 6}).json()
        stats = client.get("/api/stats", params={"window": 60}).json()
        # The per-second series leaves out the second still in progress, and a
        # fast machine finishes this load test inside one second. Read it again
        # once that second has closed.
        time.sleep(1.2)
        series = client.get("/api/stats", params={"window": 60}).json()["series"]

    assert result["tokens"] == 30 and result["requests"] == 5
    assert result["throughput_tok_s"] > 0

    assert stats["totals"]["requests"] == 5
    assert stats["totals"]["completion_tokens"] == 30
    assert stats["totals"]["by_finish_reason"] == {"length": 5}
    assert stats["now"] == {
        "running": 0,
        "waiting": 0,
        "free_slots": 3,
        "context_tokens_used": 0,
        "context_tokens_total": 3 * 128,
    }
    assert len(stats["requests"]) == 5
    record = stats["requests"][0]
    assert 0 <= record["queue_s"] <= record["ttft_s"] <= record["total_s"]
    assert record["per_token_ms"] > 0
    assert stats["summary"]["ttft_p50_s"] <= stats["summary"]["ttft_p95_s"]
    assert len(series["t"]) == 60
    assert sum(series["tokens"]) == 30
    assert max(series["running"]) == 3


def test_load_test_rejects_bad_input(loaded):
    client, _ = make(loaded)
    with client:
        assert client.post("/api/loadtest", json={"requests": 0}).status_code == 422
        assert client.post("/api/loadtest", json={"requests": 1, "max_tokens": 9999}).status_code == 422


def test_active_requests_are_visible_mid_flight(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=2, max_ctx=128)
    ids = tokenizer("The sea is").input_ids
    for _ in range(3):
        engine.submit(ids, SamplingParams(max_tokens=5, ignore_eos=True), lambda out: None)
    engine.step()
    active = engine.active_requests()
    assert sorted(a["slot"] for a in active) == [0, 1]
    assert all(a["generated"] == 2 and a["prompt_tokens"] == len(ids) for a in active)
    assert len(engine.waiting) == 1
    while engine.has_work():
        engine.step()
    assert engine.active_requests() == []


def test_max_active_limits_parallel_requests(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=4, max_ctx=128)
    engine.configure(max_active=2)
    ids = tokenizer("The sea is").input_ids
    for _ in range(4):
        engine.submit(ids, SamplingParams(max_tokens=4, ignore_eos=True), lambda out: None)
    peak = 0
    while engine.has_work():
        engine.step()
        peak = max(peak, len(engine.running))
    assert peak == 2
    assert engine.metrics.snapshot()["totals"]["requests"] == 4


def test_config_endpoint_validates_and_applies(loaded):
    client, engine = make(loaded)
    with client:
        spec = client.get("/api/config").json()
        assert spec["max_active"] == {**spec["max_active"], "value": 3, "min": 1, "max": 3}

        ok = client.post("/api/config", json={"max_active": 1, "max_prefill_tokens": 64})
        assert ok.status_code == 200 and ok.json()["max_active"]["value"] == 1

        for bad in ({"max_active": 99}, {"max_active": 0}, {"nope": 1}):
            r = client.post("/api/config", json=bad)
            assert r.status_code == 400, bad

        client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 2})
        assert (engine.max_active, engine.max_prefill_tokens) == (1, 64)


def test_mcp_tools_are_registered():
    pytest.importorskip("mcp")
    from llmcarpool import mcp_server

    tools = {t.name: t for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert set(tools) == {
        "get_status",
        "get_metrics_history",
        "list_recent_requests",
        "run_load_test",
        "get_tunables",
        "set_tunables",
        "generate",
    }
    assert all(t.description for t in tools.values())


def test_mcp_reports_unreachable_server(monkeypatch):
    pytest.importorskip("mcp")
    from llmcarpool import mcp_server

    monkeypatch.setattr(mcp_server, "_base_url", "http://127.0.0.1:9")
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="no llmcarpool server answered"):
        asyncio.run(mcp_server.get_status())

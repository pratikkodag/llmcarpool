"""The MCP tools against a real running server."""

import asyncio

import pytest

pytest.importorskip("mcp")

from conftest import MODEL_ID  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from llmcarpool import mcp_server  # noqa: E402


@pytest.fixture
def server(start_server, monkeypatch):
    handle = start_server(max_slots=3)
    monkeypatch.setattr(mcp_server, "_base_url", handle.url)
    return handle


def call(coro):
    return asyncio.run(coro)


def test_status_on_a_fresh_server(server):
    status = call(mcp_server.get_status())
    assert set(status) == {"server", "now", "system", "slots", "summary", "targets", "totals", "uptime_s"}
    assert status["server"]["model"] == MODEL_ID and status["server"]["max_slots"] == 3
    assert status["now"]["running"] == 0 and status["totals"]["requests"] == 0


def test_load_test_then_history_and_requests(server):
    result = call(mcp_server.run_load_test(requests=4, max_tokens=5))
    assert result["requests"] == 4 and result["tokens"] == 20
    assert result["throughput_tok_s"] > 0 and result["ttft_mean_s"] <= result["latency_mean_s"]

    requests = call(mcp_server.list_recent_requests(limit=3))
    assert len(requests) == 3
    assert all(r["completion_tokens"] == 5 and r["finish_reason"] == "length" for r in requests)

    history = call(mcp_server.get_metrics_history(window_seconds=30))
    assert len(history["t"]) == 30
    assert set(history) == {
        "t",
        "tokens",
        "prompt_tokens",
        "step_ms",
        "running",
        "waiting",
        "gflops",
        "memory_mb",
        "cpu_percent",
    }
    assert call(mcp_server.get_status())["totals"]["requests"] == 4


def test_settings_round_trip(server):
    before = call(mcp_server.get_tunables())
    assert before["max_active"]["value"] == 3 and before["max_active"]["max"] == 3

    after = call(mcp_server.set_tunables(max_active=1))
    assert after["max_active"]["value"] == 1
    # The other settings keep their values.
    assert after["max_prefill_tokens"]["value"] == before["max_prefill_tokens"]["value"]

    call(mcp_server.run_load_test(requests=2, max_tokens=2))
    assert server.engine.max_active == 1
    assert call(mcp_server.get_tunables())["max_active"]["value"] == 1


def test_bad_settings_come_back_as_readable_tool_errors(server):
    with pytest.raises(ToolError, match="must be a whole number from 1 to 3"):
        call(mcp_server.set_tunables(max_active=99))
    with pytest.raises(ToolError, match="at least one setting"):
        call(mcp_server.set_tunables())
    assert server.engine.max_active == 3


def test_bad_load_test_size_is_a_tool_error(server):
    with pytest.raises(ToolError, match="422"):
        call(mcp_server.run_load_test(requests=0))


def test_generate_returns_text_and_usage(server):
    out = call(mcp_server.generate(prompt="Name one colour.", max_tokens=8))
    assert out["text"].strip()
    assert out["finish_reason"] in ("stop", "length")
    assert out["usage"]["completion_tokens"] <= 8


def test_oversized_prompt_is_a_tool_error(server):
    with pytest.raises(ToolError, match="context limit"):
        call(mcp_server.generate(prompt="word " * 400))

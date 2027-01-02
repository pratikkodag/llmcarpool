"""MCP server that lets an agent inspect and exercise a running llmcarpool.

It is a thin client of the HTTP API, so it reports exactly what the dashboard
shows. Start llmcarpool first, then point an MCP client at:

    llmcarpool-mcp --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer(
    "llmcarpool",
    instructions=(
        "Tools for a running llmcarpool inference server: read its live performance "
        "metrics, see what each cache slot is doing, list recent requests with their "
        "timings, run a synthetic load test, change engine settings while it runs, "
        "and send a test prompt."
    ),
)

_base_url = os.environ.get("LLMCARPOOL_URL", "http://127.0.0.1:8000")


async def _call(method: str, path: str, timeout: float = 30.0, **kwargs: Any) -> Any:
    try:
        async with httpx.AsyncClient(base_url=_base_url, timeout=timeout) as client:
            response = await client.request(method, path, **kwargs)
    except httpx.ConnectError as exc:
        raise ToolError(
            f"no llmcarpool server answered at {_base_url}; start one with `llmcarpool <model>` or pass --url"
        ) from exc
    except httpx.TimeoutException as exc:
        raise ToolError(f"llmcarpool at {_base_url} did not answer within {timeout:.0f} seconds") from exc
    except httpx.HTTPError as exc:
        raise ToolError(f"request to llmcarpool at {_base_url} failed: {exc}") from exc
    if response.status_code >= 400:
        # ToolError text reaches the agent, so it can correct the call.
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text or response.reason_phrase
        raise ToolError(f"llmcarpool returned {response.status_code}: {detail}")
    return response.json()


@mcp.tool()
async def get_status() -> dict:
    """Current state of the server: model and configuration, requests running and
    waiting, memory and CPU use, what each busy slot is doing, throughput over
    the last 10 seconds, latency percentiles over recent requests, the latency
    targets and the share of requests meeting them, and lifetime totals."""
    stats = await _call("GET", "/api/stats", params={"window": 10})
    keys = ("server", "now", "system", "slots", "summary", "targets", "totals", "uptime_s")
    return {key: stats[key] for key in keys}


@mcp.tool()
async def get_metrics_history(window_seconds: int = 120) -> dict:
    """Per-second history for the last `window_seconds` (10 to 900): tokens
    generated, prompt tokens processed, mean engine step time in milliseconds,
    peak running and waiting requests, estimated compute in GFLOPs, and the
    server process's memory in MB and CPU use in percent. `t` holds Unix
    timestamps."""
    stats = await _call("GET", "/api/stats", params={"window": window_seconds})
    return stats["series"]


@mcp.tool()
async def list_recent_requests(limit: int = 20) -> list[dict]:
    """Most recent finished requests, newest first, each with prompt and
    completion token counts, queue time, time to first token, total time,
    mean milliseconds per token and finish reason."""
    stats = await _call("GET", "/api/stats", params={"window": 10})
    return stats["requests"][: max(1, min(limit, 50))]


@mcp.tool()
async def run_load_test(requests: int = 16, max_tokens: int = 64) -> dict:
    """Send `requests` synthetic chat prompts (1 to 256) at once, each generating
    exactly `max_tokens` tokens (1 to 512), and return throughput in tokens per
    second plus time-to-first-token and latency statistics. This occupies the
    server until it finishes, which can take minutes on CPU."""
    return await _call(
        "POST",
        "/api/loadtest",
        timeout=1800.0,
        json={"requests": requests, "max_tokens": max_tokens},
    )


@mcp.tool()
async def get_tunables() -> dict:
    """Engine settings that can be changed while serving. Each entry gives the
    current value, the allowed minimum and maximum, and what the setting trades
    off."""
    return await _call("GET", "/api/config")


@mcp.tool()
async def set_tunables(
    max_active: int | None = None,
    max_prefill_tokens: int | None = None,
    threads: int | None = None,
) -> dict:
    """Change one or more engine settings on the running server; omitted ones
    keep their value. Takes effect at the next engine step, for all clients.
    To judge a change, run the same load test before and after and compare.
    Settings are not saved: a server restart returns to its launch values."""
    changes = {
        name: value
        for name, value in (
            ("max_active", max_active),
            ("max_prefill_tokens", max_prefill_tokens),
            ("threads", threads),
        )
        if value is not None
    }
    if not changes:
        raise ToolError("pass at least one setting to change")
    return await _call("POST", "/api/config", json=changes)


@mcp.tool()
async def generate(prompt: str, max_tokens: int = 64, temperature: float = 0.0) -> dict:
    """Send one chat message to the model and return its reply with token usage.
    Useful to check that the server answers sensibly."""
    body = await _call(
        "POST",
        "/v1/chat/completions",
        timeout=600.0,
        json={
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
    )
    choice = body["choices"][0]
    return {
        "text": choice["message"]["content"],
        "finish_reason": choice["finish_reason"],
        "usage": body["usage"],
    }


def main() -> None:
    global _base_url
    parser = argparse.ArgumentParser(prog="llmcarpool-mcp", description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=_base_url, help="address of the running llmcarpool server")
    args = parser.parse_args()
    _base_url = args.url.rstrip("/")
    mcp.run()  # stdio transport


if __name__ == "__main__":
    main()

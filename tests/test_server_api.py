"""HTTP API details not covered by test_server.py."""

import json

from conftest import MODEL_ID
from fastapi.testclient import TestClient

from llmcarpool.engine import Engine
from llmcarpool.server import create_app


def make(loaded, slots=2):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=slots, max_ctx=160)
    return TestClient(create_app(engine, tokenizer, MODEL_ID)), engine


def sse(response):
    lines = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    return [json.loads(line) for line in lines[:-1]]


def test_health_and_model_list(loaded):
    client, _ = make(loaded)
    with client:
        assert client.get("/health").json() == {"status": "ok"}
        models = client.get("/v1/models").json()
    assert models["object"] == "list"
    assert [m["id"] for m in models["data"]] == [MODEL_ID]


def test_chat_stream_shape(loaded):
    client, _ = make(loaded)
    payload = {
        "messages": [{"role": "user", "content": "Count to three."}],
        "max_tokens": 10,
        "temperature": 0,
        "stream": True,
    }
    with client:
        with client.stream("POST", "/v1/chat/completions", json=payload) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            chunks = sse(r)
        whole = client.post("/v1/chat/completions", json={**payload, "stream": False}).json()

    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert len({c["id"] for c in chunks}) == 1 and chunks[0]["id"].startswith("chatcmpl-")
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert all("role" not in c["choices"][0]["delta"] for c in chunks[1:])
    # Only the last chunk carries a finish reason and the usage.
    assert [c["choices"][0]["finish_reason"] for c in chunks[:-1]] == [None] * (len(chunks) - 1)
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    assert "usage" in chunks[-1] and all("usage" not in c for c in chunks[:-1])

    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert streamed == whole["choices"][0]["message"]["content"]
    assert chunks[-1]["usage"] == whole["usage"]


def test_usage_adds_up(loaded):
    client, _ = make(loaded)
    with client:
        body = client.post(
            "/v1/completions",
            json={"prompt": "The sea is", "max_tokens": 5, "temperature": 0, "ignore_eos": True},
        ).json()
    usage = body["usage"]
    assert usage["completion_tokens"] == 5
    assert usage["total_tokens"] == usage["prompt_tokens"] + 5
    assert body["object"] == "text_completion" and body["id"].startswith("cmpl-")


def test_max_completion_tokens_is_honoured(loaded):
    client, _ = make(loaded)
    with client:
        body = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Tell me a long story."}],
                "max_completion_tokens": 4,
                "temperature": 0,
                "ignore_eos": True,
            },
        ).json()
    assert body["usage"]["completion_tokens"] == 4
    assert body["choices"][0]["finish_reason"] == "length"


def test_stop_accepts_a_string_or_a_list(loaded):
    client, _ = make(loaded)
    base = {"prompt": "The sea is", "max_tokens": 16, "temperature": 0}
    with client:
        free = client.post("/v1/completions", json=base).json()["choices"][0]["text"]
        stop = free[4:7]
        as_string = client.post("/v1/completions", json={**base, "stop": stop}).json()
        as_list = client.post("/v1/completions", json={**base, "stop": ["\u0000never", stop]}).json()
    expected = free[: free.find(stop)]
    for body in (as_string, as_list):
        assert body["choices"][0]["text"] == expected
        assert body["choices"][0]["finish_reason"] == "stop"


def test_system_message_reaches_the_prompt(loaded):
    client, _ = make(loaded)
    user = {"role": "user", "content": "Hi"}

    def prompt_tokens(system):
        messages = [{"role": "system", "content": system}, user] if system else [user]
        return client.post("/v1/chat/completions", json={"messages": messages, "max_tokens": 1}).json()[
            "usage"
        ]["prompt_tokens"]

    with client:
        short = prompt_tokens("Be brief.")
        long = prompt_tokens("Be brief. " * 10)
        default = prompt_tokens(None)
    assert long > short
    # This model's template supplies its own system prompt when none is given.
    assert default != short


def test_malformed_requests_get_422(loaded):
    client, _ = make(loaded)
    with client:
        for path, payload in [
            ("/v1/chat/completions", {"messages": []}),
            ("/v1/chat/completions", {"messages": [{"role": "robot", "content": "hi"}]}),
            ("/v1/chat/completions", {}),
            ("/v1/completions", {}),
            ("/v1/completions", {"prompt": "hi", "max_tokens": 0}),
            ("/v1/completions", {"prompt": "hi", "temperature": -1}),
        ]:
            assert client.post(path, json=payload).status_code == 422, payload


def test_concurrent_requests_share_the_engine(loaded):
    """More requests than slots, sent at once, all finish with their own answer."""
    from concurrent.futures import ThreadPoolExecutor

    client, engine = make(loaded, slots=2)
    prompts = ["The sea is", "A mountain is", "Bread is made", "Bees make", "Rain falls"]
    with client:

        def ask(prompt):
            return client.post(
                "/v1/completions",
                json={"prompt": prompt, "max_tokens": 6, "temperature": 0, "ignore_eos": True},
            ).json()

        alone = [ask(p)["choices"][0]["text"] for p in prompts]
        with ThreadPoolExecutor(max_workers=5) as pool:
            together = [b["choices"][0]["text"] for b in pool.map(ask, prompts)]
    assert together == alone
    assert engine.cache.num_free == 2 and not engine.has_work()

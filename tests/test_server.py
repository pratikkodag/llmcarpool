import json

from conftest import MODEL_ID
from fastapi.testclient import TestClient

from llmcarpool.engine import Engine
from llmcarpool.server import create_app


def client_for(loaded, **engine_kwargs):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=2, max_ctx=128, **engine_kwargs)
    return TestClient(create_app(engine, tokenizer, MODEL_ID)), engine


def test_chat_completion(loaded):
    client, _ = client_for(loaded)
    with client:
        r = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Name a colour."}],
                "max_tokens": 8,
                "temperature": 0,
            },
        )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"]
    assert body["usage"]["completion_tokens"] <= 8


def test_streaming_matches_non_streaming(loaded):
    client, engine = client_for(loaded)
    payload = {"prompt": "The sea is", "max_tokens": 12, "temperature": 0}
    with client:
        whole = client.post("/v1/completions", json=payload).json()["choices"][0]["text"]
        with client.stream("POST", "/v1/completions", json={**payload, "stream": True}) as r:
            lines = [line[6:] for line in r.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(line) for line in lines[:-1]]
    assert "".join(c["choices"][0]["text"] for c in chunks) == whole
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assert chunks[-1]["usage"]["completion_tokens"] == 12
    assert engine.cache.num_free == 2


def test_oversized_prompt_is_rejected(loaded):
    client, _ = client_for(loaded)
    with client:
        for stream in (False, True):
            r = client.post("/v1/completions", json={"prompt": "word " * 400, "stream": stream})
            assert r.status_code == 400
            assert "context limit" in r.json()["detail"]


def test_invalid_parameters_are_rejected(loaded):
    client, _ = client_for(loaded)
    with client:
        r = client.post("/v1/completions", json={"prompt": "hi", "top_p": 0})
    assert r.status_code == 422

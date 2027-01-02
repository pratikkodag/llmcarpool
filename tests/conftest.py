import socket
import threading
import time
from types import SimpleNamespace

import pytest
import torch

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="session")
def loaded():
    from transformers import AutoTokenizer

    from llmcarpool.model import load_model

    torch.manual_seed(0)
    model, model_dir = load_model(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    return model, tokenizer, model_dir


@pytest.fixture
def start_server(loaded):
    """Start a real HTTP server on a free local port; stopped after the test.

    Returns a function so a test can choose the model name and slot count,
    and can stop the server itself through the returned handle.
    """
    import uvicorn

    from llmcarpool.engine import Engine
    from llmcarpool.server import create_app

    model, tokenizer, _ = loaded
    running = []

    def start(model_name: str = MODEL_ID, max_slots: int = 3, max_ctx: int = 128):
        engine = Engine(model, tokenizer, max_slots=max_slots, max_ctx=max_ctx)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(
                create_app(engine, tokenizer, model_name), host="127.0.0.1", port=port, log_level="warning"
            )
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.time() + 20
        while not server.started:
            if time.time() > deadline or not thread.is_alive():
                raise RuntimeError("test server did not start")
            time.sleep(0.05)

        def stop():
            server.should_exit = True
            thread.join(timeout=15)

        handle = SimpleNamespace(url=f"http://127.0.0.1:{port}", engine=engine, stop=stop)
        running.append(handle)
        return handle

    yield start
    for handle in running:
        handle.stop()

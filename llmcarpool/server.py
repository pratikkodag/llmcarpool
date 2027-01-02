"""OpenAI-compatible HTTP server in front of the engine.

The engine runs on its own thread. Each HTTP request gets an asyncio queue;
the engine thread pushes outputs onto it through the event loop, so request
handlers never block on the model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi import Request as HTTPRequest
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from llmcarpool._version import __version__
from llmcarpool.engine import Engine, RequestOutput
from llmcarpool.loadgen import build_prompts, summarize
from llmcarpool.metrics import SOURCES
from llmcarpool.sampler import SamplingParams

DASHBOARD = Path(__file__).parent / "static" / "dashboard.html"


class Targets(BaseModel):
    ttft_s: float | None = None
    tokens_per_s: float | None = None


class LoadTestRequest(BaseModel):
    requests: int = Field(default=16, ge=1, le=256)
    max_tokens: int = Field(default=64, ge=1, le=512)


class _Sampling(BaseModel):
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=1.0, ge=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int = Field(default=0, ge=0)
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    ignore_eos: bool = False

    def to_params(self, default_max_tokens: int) -> SamplingParams:
        stop = [self.stop] if isinstance(self.stop, str) else list(self.stop or [])
        return SamplingParams(
            max_tokens=self.max_tokens or default_max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            stop=[s for s in stop if s],
            seed=self.seed,
            ignore_eos=self.ignore_eos,
        )


class CompletionRequest(_Sampling):
    prompt: str


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(_Sampling):
    messages: list[ChatMessage] = Field(min_length=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)

    def to_params(self, default_max_tokens: int) -> SamplingParams:
        if self.max_tokens is None:
            self.max_tokens = self.max_completion_tokens
        return super().to_params(default_max_tokens)


def create_app(engine: Engine, tokenizer, model_name: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        engine.start()
        try:
            yield
        finally:
            engine.stop()

    app = FastAPI(title="llmcarpool", lifespan=lifespan)

    async def outputs(
        prompt_ids: list[int], params: SamplingParams, source: str
    ) -> AsyncIterator[RequestOutput]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[RequestOutput] = asyncio.Queue()
        try:
            req = engine.submit(
                prompt_ids,
                params,
                lambda out: loop.call_soon_threadsafe(queue.put_nowait, out),
                source=source,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            while True:
                out = await queue.get()
                yield out
                if out.finished:
                    return
        finally:
            # Reached on client disconnect too: stop spending compute on it.
            req.cancel()

    def sse(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def usage(out: RequestOutput) -> dict[str, int]:
        return {
            "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens,
            "total_tokens": out.prompt_tokens + out.completion_tokens,
        }

    def source_of(http: HTTPRequest) -> str:
        """The dashboard marks its own test prompts, so they can be told from real traffic."""
        return "dashboard" if http.headers.get("x-llmcarpool-source") == "dashboard" else "api"

    async def respond(
        prompt_ids: list[int], params: SamplingParams, stream: bool, chat: bool, source: str = "api"
    ):
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"
        base = {"id": rid, "created": created, "model": model_name}
        gen = outputs(prompt_ids, params, source)

        if not stream:
            text, last = "", None
            async for out in gen:
                text += out.text
                last = out
            body = {"message": {"role": "assistant", "content": text}} if chat else {"text": text}
            return JSONResponse(
                {
                    **base,
                    "object": obj,
                    "choices": [{"index": 0, **body, "finish_reason": last.finish_reason}],
                    "usage": usage(last),
                }
            )

        # Pull the first output before starting the stream, so a rejected
        # request returns a proper HTTP error instead of a broken stream.
        first = await anext(gen)

        async def events() -> AsyncIterator[str]:
            chunk_obj = obj + ".chunk" if chat else obj

            def chunk(out: RequestOutput, role: bool = False) -> str:
                if chat:
                    delta: dict[str, Any] = {"role": "assistant"} if role else {}
                    if out.text:
                        delta["content"] = out.text
                    body = {"delta": delta}
                else:
                    body = {"text": out.text}
                payload = {
                    **base,
                    "object": chunk_obj,
                    "choices": [{"index": 0, **body, "finish_reason": out.finish_reason}],
                }
                if out.finished:
                    payload["usage"] = usage(out)
                return sse(payload)

            try:
                yield chunk(first, role=True)
                if not first.finished:
                    async for out in gen:
                        if out.text or out.finished:
                            yield chunk(out)
                yield "data: [DONE]\n\n"
            finally:
                await gen.aclose()

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "llmcarpool"}]}

    @app.get("/", include_in_schema=False)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(DASHBOARD.read_text(encoding="utf-8"))

    @app.get("/api/stats")
    async def stats(window: int = 120, source: str | None = None) -> dict[str, Any]:
        """Everything the dashboard and the MCP tools show, in one snapshot.

        `source` narrows the requests, latency figures and token counts to
        "api", "loadtest" or "dashboard".
        """
        if source is not None and source not in SOURCES:
            raise HTTPException(status_code=400, detail=f"source must be one of {', '.join(SOURCES)}")
        weight = engine.model.lm_head.weight
        slots = engine.active_requests()
        return {
            "server": {
                "model": model_name,
                "version": __version__,
                "device": str(weight.device),
                "dtype": str(weight.dtype).replace("torch.", ""),
                "threads": torch.get_num_threads(),
                "max_slots": engine.max_slots,
                "max_active": engine.max_active,
                "max_prefill_tokens": engine.max_prefill_tokens,
                "max_ctx": engine.max_ctx,
                "kv_cache_bytes": engine.cache.nbytes,
                "parameters": sum(p.numel() for p in engine.model.parameters()),
                # Estimated operations for one generated token with no context, and
                # the extra for each token of context it looks back over.
                "flops_per_token_base": engine.flops_for(1, 0, 1),
                "flops_per_context_token": engine.flops_for(0, 1, 0),
            },
            "now": {
                "running": len(slots),
                "waiting": len(engine.waiting),
                "free_slots": engine.cache.num_free,
                "context_tokens_used": sum(s["context_used"] for s in slots),
                "context_tokens_total": engine.max_slots * engine.max_ctx,
            },
            "slots": slots,
            **engine.metrics.snapshot(window=window, source=source),
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        """Settings that can be changed while serving, with allowed ranges."""
        return engine.tunables()

    @app.post("/api/config")
    async def set_config(changes: dict[str, int]) -> dict[str, Any]:
        """Change settings, e.g. {"max_active": 4}. Applied at the next engine step."""
        try:
            engine.configure(**changes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            name: {**spec, "value": changes.get(name, spec["value"])}
            for name, spec in engine.tunables().items()
        }

    @app.get("/api/targets")
    async def get_targets() -> dict[str, float | None]:
        """The latency targets a request must meet to count as good service."""
        return dict(engine.metrics.targets)

    @app.post("/api/targets")
    async def set_targets(body: Targets) -> dict[str, float | None]:
        """Set targets, e.g. {"ttft_s": 2, "tokens_per_s": 10}. Use null for no target."""
        try:
            return engine.metrics.set_targets(body.ttft_s, body.tokens_per_s)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    load_lock = asyncio.Lock()

    @app.post("/api/loadtest")
    async def loadtest(body: LoadTestRequest) -> dict[str, Any]:
        """Send synthetic requests through the engine and report the timings."""
        if load_lock.locked():
            raise HTTPException(status_code=409, detail="a load test is already running")
        async with load_lock:
            loop = asyncio.get_running_loop()
            prompts = await asyncio.to_thread(build_prompts, tokenizer, body.requests)
            params = SamplingParams(max_tokens=body.max_tokens, ignore_eos=True)
            pending = []
            start = time.perf_counter()
            try:
                for ids in prompts:
                    done: asyncio.Future[None] = loop.create_future()

                    def emit(out: RequestOutput, done=done) -> None:
                        if out.finished:
                            loop.call_soon_threadsafe(done.set_result, None)

                    pending.append((engine.submit(ids, params, emit, source="loadtest"), done))
            except ValueError as exc:
                for req, _ in pending:
                    req.cancel()
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            try:
                await asyncio.gather(*(done for _, done in pending))
            finally:
                for req, _ in pending:
                    req.cancel()  # no effect once finished; stops work if the caller left
            wall = time.perf_counter() - start
            reqs = [req for req, _ in pending]
            result = summarize(
                "loadtest",
                wall,
                [r.first_token_time - start for r in reqs],
                [r.finish_time - start for r in reqs],
                sum(len(r.output_ids) for r in reqs),
            )
            del result["mode"]
            return {
                "requests": body.requests,
                "max_tokens": body.max_tokens,
                "max_slots": engine.max_slots,
                **result,
            }

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, http: HTTPRequest):
        prompt_ids = await asyncio.to_thread(lambda: tokenizer(body.prompt).input_ids)
        return await respond(
            prompt_ids, body.to_params(engine.max_ctx), body.stream, chat=False, source=source_of(http)
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatRequest, http: HTTPRequest):
        def render() -> list[int]:
            text = tokenizer.apply_chat_template(
                [m.model_dump() for m in body.messages], tokenize=False, add_generation_prompt=True
            )
            return tokenizer(text, add_special_tokens=False).input_ids

        try:
            prompt_ids = await asyncio.to_thread(render)
        except Exception as exc:  # a template can reject a message sequence
            raise HTTPException(status_code=400, detail=f"could not render chat prompt: {exc}") from exc
        return await respond(
            prompt_ids, body.to_params(engine.max_ctx), body.stream, chat=True, source=source_of(http)
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="llmcarpool", description="Serve a model over an OpenAI-compatible API."
    )
    parser.add_argument("model", help="Hugging Face repo id or local directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-slots", type=int, default=8, help="requests generated in parallel")
    parser.add_argument("--max-ctx", type=int, default=1024, help="prompt + answer tokens per request")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for PyTorch")
    args = parser.parse_args()

    import uvicorn
    from transformers import AutoTokenizer

    from llmcarpool.model import load_model

    if args.threads:
        torch.set_num_threads(args.threads)
    model, model_dir = load_model(args.model, device=args.device, dtype=getattr(torch, args.dtype))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    engine = Engine(model, tokenizer, max_slots=args.max_slots, max_ctx=args.max_ctx)
    print(
        f"llmcarpool: {args.model} on {args.device}, {args.max_slots} slots x {args.max_ctx} tokens, "
        f"KV cache {engine.cache.nbytes / 2**20:.0f} MiB"
    )
    print(f"llmcarpool: dashboard at http://{args.host}:{args.port}/")
    uvicorn.run(create_app(engine, tokenizer, args.model), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

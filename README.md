# llmcarpool

A small LLM inference engine with continuous batching, written from scratch on PyTorch. Requests share one pass through the model and hop in and out at different times, like a carpool. It serves a model over an OpenAI-compatible API and is short enough to read in an afternoon.

It runs on CPU today, on Windows, Linux and macOS. The code is device-neutral, but GPU runs have not been tested yet.

## Status

Early. One model family is supported: Llama-architecture checkpoints in Hugging Face safetensors format (for example SmolLM2 and other Llama-style models). See [Roadmap](#roadmap) for what comes next.

## Install

```bash
pip install llmcarpool
```

If the `llmcarpool` command is not found afterwards, Python's scripts folder is not on your `PATH`. Run it as `python -m llmcarpool.server <model>`, or install with `pipx install llmcarpool`.

From source:

```bash
git clone https://github.com/pratikkodag/llmcarpool
cd llmcarpool
pip install -e ".[dev]"
```

## Use

Start a server:

```bash
llmcarpool HuggingFaceTB/SmolLM2-135M-Instruct --max-slots 8 --max-ctx 1024
```

Call it with any OpenAI client:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Name three colours."}],
  "max_tokens": 32,
  "stream": true
}'
```

Or use the engine directly:

```python
from transformers import AutoTokenizer
from llmcarpool import Engine, SamplingParams, load_model

model, model_dir = load_model("HuggingFaceTB/SmolLM2-135M-Instruct")
tokenizer = AutoTokenizer.from_pretrained(model_dir)
engine = Engine(model, tokenizer, max_slots=8, max_ctx=1024)

engine.submit(
    tokenizer("The sea is").input_ids,
    SamplingParams(max_tokens=20),
    lambda out: print(out.text, end="", flush=True),
)
while engine.has_work():
    engine.step()
```

Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`.

## Dashboard

Open `http://127.0.0.1:8000/` while the server runs. It refreshes every second and has four tabs.

| Tab | What it is for |
|---|---|
| Overview | Throughput, running and waiting requests, time to first token, speed per request, the share of requests meeting your latency targets, estimated compute, memory and processor use, where request time goes, and what each cache slot is doing |
| Requests | Every recent request with its source and timings. Select one to see its timeline: waiting, reading the prompt, generating |
| Playground | Send one prompt and watch the answer stream, with its timings |
| Settings | Change engine settings while it runs, set latency targets, run a load test |

A filter at the top separates real API traffic from load tests and playground prompts, and "Export data" downloads what is on screen as JSON.

![Dashboard](https://raw.githubusercontent.com/pratikkodag/llmcarpool/main/docs/dashboard.png)

The compute figure is an estimate from the model's shape (two operations per weight per token, plus an attention term that grows with context), for comparing models and machines. It is not a measurement.

The same data is available as JSON from `GET /api/stats`, which takes `window` (seconds) and `source` (`api`, `loadtest` or `dashboard`). Latency targets are read and set at `/api/targets`.

## Tuning while it runs

Three settings can change without a restart:

| Setting | Effect |
|---|---|
| `max_active` | Requests generated in parallel, up to `--max-slots`. Higher raises total throughput and slows each request's tokens. |
| `max_prefill_tokens` | Prompt tokens admitted per step. Lower keeps running requests streaming smoothly when new prompts arrive. |
| `threads` | CPU threads PyTorch uses. |

```bash
curl http://127.0.0.1:8000/api/config
curl -X POST http://127.0.0.1:8000/api/config -H "Content-Type: application/json" -d '{"max_active": 4}'
```

Changes are not saved across restarts.

## For agents: MCP server

`llmcarpool-mcp` exposes a running server to any MCP client, so an agent can read the metrics, run a load test, change a setting and measure again.

```bash
pip install -e ".[mcp]"
llmcarpool-mcp --url http://127.0.0.1:8000
```

Example client configuration:

```json
{
  "mcpServers": {
    "llmcarpool": { "command": "llmcarpool-mcp", "args": ["--url", "http://127.0.0.1:8000"] }
  }
}
```

Tools: `get_status`, `get_metrics_history`, `list_recent_requests`, `run_load_test`, `get_tunables`, `set_tunables`, `generate`.

The server has no authentication. Keep it on `127.0.0.1` unless you put your own access control in front of it.

## How it works

| Module | What it does |
|---|---|
| `llmcarpool/model.py` | Llama-family decoder. Each sequence in a batch has its own cache slot and start position, so sequences of different lengths that arrived at different times share one forward pass. |
| `llmcarpool/kv_cache.py` | One pre-allocated tensor of attention keys and values. A request owns a slot from admission until it finishes. |
| `llmcarpool/engine.py` | The scheduler. Each step admits waiting requests into free slots, runs their prompts, then generates one token for every running request. A finished request frees its slot immediately. |
| `llmcarpool/sampler.py` | Greedy, temperature, top-k, top-p and seeded sampling, with different settings per request in one batch. |
| `llmcarpool/server.py` | FastAPI server. The engine runs on its own thread and pushes outputs to each request's queue. |
| `llmcarpool/metrics.py` | Per-second activity and per-request timings, kept in memory with a fixed bound. |
| `llmcarpool/sysinfo.py` | Memory and processor use of the server process, with no extra dependency. |
| `llmcarpool/static/dashboard.html` | The dashboard: one self-contained page, no external assets. |
| `llmcarpool/mcp_server.py` | MCP tools over the HTTP API. |
| `llmcarpool/loadgen.py` | The synthetic workload shared by the benchmark, the dashboard and the MCP load test. |

## Correctness

The tests check that:

- logits match the Hugging Face reference implementation,
- decoding through the cache matches a full forward pass,
- a request gets the same tokens batched as it gets alone.

```bash
pytest
```

## Benchmark

16 chat requests arriving at once, 64 tokens each, greedy. SmolLM2-135M-Instruct, float32, Intel Core Ultra 7 155U (12 threads), PyTorch 2.16 CPU. Single run.

| Mode | Tokens/s | Mean time to first token | Mean latency |
|---|---:|---:|---:|
| Hugging Face `generate`, one at a time | 18.3 | 27.2 s | 30.6 s |
| llmcarpool, 1 slot | 18.7 | 26.1 s | 29.4 s |
| llmcarpool, 4 slots | 55.3 | 7.6 s | 11.8 s |
| llmcarpool, 8 slots | 92.2 | 3.4 s | 8.4 s |
| llmcarpool, 16 slots | 119.5 | 1.5 s | 8.6 s |

Reproduce with:

```bash
python bench/run.py --requests 16 --max-tokens 64 --slots 1 4 8 16
```

The comparison is against sequential Hugging Face generation, not against another batching server.

## Roadmap

- More model families through one configurable decoder (Qwen, Mistral, Phi-3, Gemma), each verified against reference outputs
- More weight formats behind a loader interface (PyTorch `.bin`, GGUF)
- Chunked prefill, so a long prompt does not stall other requests
- Paged cache with prefix caching for shared prompt prefixes
- GPU testing and benchmarks

## Contributing

Work happens on branches cut from `staging` and arrives through pull requests; tests, lint and a short description check must pass before a merge. [AGENTS.md](AGENTS.md) has the rules, the setup commands and the branch flow. The [roadmap](https://github.com/pratikkodag/llmcarpool/issues/39) lists what is planned.

## Licence

Apache 2.0. See [LICENSE](LICENSE).

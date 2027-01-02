# Changelog

## 0.2.0 (2 January 2027)

### Dashboard

- Rebuilt as four tabs: Overview, Requests, Playground and Settings.
- New measurements: each request's source (API, load test or playground), its time split into waiting, reading the prompt and generating, generation speed per request, estimated compute, and memory and processor use of the server.
- Latency targets: set a limit for time to first token and a floor for generation speed, and see the share of requests that met them.
- Change engine settings from the page, send a test prompt and watch it stream, select a request for its timeline, filter everything by source, and export the current view as JSON.

### Engine

- Attention uses two batched matrix products. Generation with 2,000-token prompts is about 1.7 times faster on a laptop CPU; short contexts are unchanged. See `experiments/attn-routine/`.
- The prefill budget can no longer start above what the cache holds.

### API

- `GET /api/stats` takes `source` and returns the new measurements.
- `GET` and `POST /api/targets` read and set the latency targets.
- A request sent with the header `X-Llmcarpool-Source: dashboard` is recorded as a playground request.

### Project

- Tests run on Linux and Windows for every pull request, with lint and a description check. The suite grew from 20 to 133 tests, including the dashboard in a real browser.

## 0.1.0 (1 January 2027)

First release: a Llama-family decoder with a slot-based cache, a continuous-batching engine, an OpenAI-compatible server, a dashboard and an MCP server.

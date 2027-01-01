# AGENTS.md: rules for working on llmcarpool

Read by AI coding agents and by people. `CLAUDE.md` imports this file, so there is one set of rules.

## What this is

A small LLM inference engine with continuous batching, built on PyTorch. It is meant to stay small enough to read, to show what it is doing (the dashboard), and to be tunable by an agent (the MCP server). Every speed-up is backed by a measurement.

| Path | Holds |
|---|---|
| `llmcarpool/model.py`, `kv_cache.py` | The decoder and the per-request cache slots |
| `llmcarpool/engine.py`, `sampler.py` | The scheduler (admit, prefill, decode) and sampling |
| `llmcarpool/server.py`, `metrics.py` | The HTTP API and the numbers behind the dashboard |
| `llmcarpool/static/dashboard.html` | The dashboard: one file, script inline |
| `llmcarpool/mcp_server.py` | MCP tools over the HTTP API |
| `bench/` | The benchmark and its recorded results |
| `tests/` | The test suite |

## Setup and checks

```bash
pip install -e ".[dev,mcp]"
pre-commit install                      # formats and lints on commit
pytest                                  # the whole suite, about two minutes on CPU
ruff format --check . && ruff check .   # what the Lint workflow runs
python scripts/check_dashboard_js.py    # needs Node
```

The dashboard tests need a Chromium-family browser: `playwright install chromium`, or an installed Edge or Chrome. Without one they are skipped locally and fail in CI.

## Rules

1. **Outputs must match the reference.** `tests/test_model.py` compares logits with Hugging Face, and `tests/test_engine.py` checks that a request gets the same tokens batched as alone. A change that breaks either is wrong. Never loosen a tolerance to make a change pass.
2. **A speed or memory claim needs a measurement.** Run `bench/run.py` before and after on the same machine and put both in the pull request. "Should be faster" is not a result. A change that turns out not to help is still worth recording.
3. **Test the real thing.** Tests load the real model and call the real code. Do not build a stand-in object shaped to fit the code under test: it will agree with the bug.
4. **No test may depend on timing luck.** Do not assert on something that is only true if the machine is slow or fast enough. Wait for the condition, or control the clock as `tests/test_metrics.py` does.
5. **Fail loudly.** An unsupported model setting raises an error that names it. Never ignore a setting and produce plausible wrong output. "Could not look" and "nothing there" must not return the same value.
6. **Keep it small.** Add a layer, an option or a dependency only for a need that exists today. Prefer what PyTorch or the standard library already does.
7. **The dashboard stays one self-contained file.** No external scripts, fonts or styles: it must work offline. Put any text that comes from the server into the page with `textContent`, never `innerHTML`.
8. **Comparisons with other engines are sourced or measured.** Say where a statement about another engine comes from and whether it was measured. Do not claim to be faster without numbers from the same hardware.
9. **Check current documentation before using a library API.** PyTorch, Transformers, FastAPI and the MCP SDK change between versions. Do not write an integration from memory.
10. **No secrets in the repository.** Publishing to PyPI uses trusted publishing from the release workflow; no token exists or is needed.

## Branches and pull requests

- Work on a branch cut from `staging`, named with a type prefix: `feat/`, `fix/`, `perf/`, `docs/`, `ci/`, `test/`, `refactor/`, `chore/` or `research/`.
- Open the pull request into `staging`. Say why in the description: `Fixes #N`, `Part of #N`, or `No issue: <reason>`. The `pr-hygiene` check enforces this.
- `staging` and `main` take changes only through a pull request whose `tests`, `lint` and `pr-hygiene` checks pass on a branch that is up to date.
- Only the maintainer merges. Agents open pull requests and do not merge them.
- Never put `[skip ci]` in a commit message on a branch that will become a pull request: GitHub then skips the checks and the change merges untested.
- Before pushing more commits to a pull request, check that it is still open. Commits pushed to a merged branch go nowhere.
- A release is a pull request from `staging` into `main`, then a GitHub release from `main`. The maintainer approves the upload to PyPI.

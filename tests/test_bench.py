"""The benchmark script and the synthetic workload it shares with the server."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from llmcarpool.loadgen import build_prompts, percentile, summarize

ROOT = Path(__file__).resolve().parents[1]


def test_prompts_vary_in_length_and_are_repeatable(loaded):
    _, tokenizer, _ = loaded
    prompts = build_prompts(tokenizer, 20)
    assert len(prompts) == 20
    assert len({len(p) for p in prompts}) >= 4  # padding gets exercised
    assert prompts == build_prompts(tokenizer, 20)
    assert build_prompts(tokenizer, 0) == []


def test_prompts_without_a_chat_template(loaded):
    _, tokenizer, _ = loaded

    class Plain:
        chat_template = None

        def __call__(self, text):
            return tokenizer(text)

    prompts = build_prompts(Plain(), 3)
    assert len(prompts) == 3 and all(prompts)
    assert "paragraph" in tokenizer.decode(prompts[0])


def test_percentile():
    values = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 0.5) == 3.0
    assert percentile(values, 1) == 5.0
    assert percentile([7.0], 0.95) == 7.0


def test_summarize():
    out = summarize("x", wall=4.0, ttfts=[1.0, 3.0], latencies=[2.0, 4.0], tokens=100)
    assert out == {
        "mode": "x",
        "wall_s": 4.0,
        "tokens": 100,
        "throughput_tok_s": 25.0,
        "ttft_mean_s": 2.0,
        "ttft_p95_s": 3.0,
        "latency_mean_s": 3.0,
        "latency_p95_s": 4.0,
    }


def test_benchmark_script_runs_end_to_end(tmp_path):
    out = tmp_path / "result.json"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "bench" / "run.py"),
            "--requests",
            "3",
            "--max-tokens",
            "4",
            "--slots",
            "1",
            "3",
            "--max-ctx",
            "128",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-2000:]

    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["requests"] == 3 and report["max_tokens"] == 4
    assert len(report["prompt_tokens"]) == 3
    modes = [r["mode"] for r in report["results"]]
    assert modes == ["hf-sequential", "engine slots=1", "engine slots=3"]
    for result in report["results"]:
        # Every mode did the same work: 3 requests of exactly 4 tokens.
        assert result["tokens"] == 12
        assert result["throughput_tok_s"] > 0
        assert 0 < result["ttft_mean_s"] <= result["latency_mean_s"] <= result["wall_s"] + 0.01
    assert report["results"][1]["mean_decode_batch"] == pytest.approx(1.0)
    assert report["results"][2]["mean_decode_batch"] > 1.0
    # The summary table is printed for people reading the terminal.
    assert "tok/s" in run.stdout and "engine slots=3" in run.stdout

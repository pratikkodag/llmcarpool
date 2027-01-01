"""Throughput and latency benchmark.

Sends the same set of chat prompts, all arriving at once, through:
  * hf-sequential   Hugging Face ``generate``, one request at a time
  * engine slots=1  this engine without batching
  * engine slots=N  this engine with continuous batching

Every request generates exactly ``--max-tokens`` tokens (greedy, end-of-text
ignored) so the modes do the same amount of work.

    python bench/run.py --requests 16 --max-tokens 64 --slots 1 4 8 16
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch

from llmcarpool.engine import Engine
from llmcarpool.loadgen import build_prompts, summarize
from llmcarpool.model import load_model
from llmcarpool.sampler import SamplingParams


def run_engine(model, tokenizer, prompts, max_tokens: int, slots: int, max_ctx: int) -> dict:
    engine = Engine(model, tokenizer, max_slots=slots, max_ctx=max_ctx)
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    start = time.perf_counter()
    reqs = [engine.submit(p, params, lambda out: None) for p in prompts]
    while engine.has_work():
        engine.step()
    wall = time.perf_counter() - start
    result = summarize(
        f"engine slots={slots}",
        wall,
        [r.first_token_time - start for r in reqs],
        [r.finish_time - start for r in reqs],
        sum(len(r.output_ids) for r in reqs),
    )
    result["mean_decode_batch"] = round(engine.stats.mean_decode_batch, 2)
    result["prefill_s"] = round(engine.stats.prefill_seconds, 2)
    result["decode_s"] = round(engine.stats.decode_seconds, 2)
    return result


@torch.inference_mode()
def run_hf(model_dir, prompts, max_tokens: int) -> dict:
    from transformers import AutoModelForCausalLM, TextStreamer

    hf = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).eval()

    class FirstToken(TextStreamer):
        def __init__(self):
            self.first = None
            self.seen_prompt = False

        def put(self, value):
            if not self.seen_prompt:
                self.seen_prompt = True
            elif self.first is None:
                self.first = time.perf_counter()

        def end(self):
            pass

    start = time.perf_counter()
    ttfts, latencies, tokens = [], [], 0
    for ids in prompts:
        streamer = FirstToken()
        out = hf.generate(
            torch.tensor([ids]),
            max_new_tokens=max_tokens,
            min_new_tokens=max_tokens,
            do_sample=False,
            streamer=streamer,
            pad_token_id=0,
        )
        tokens += out.shape[1] - len(ids)
        ttfts.append(streamer.first - start)
        latencies.append(time.perf_counter() - start)
    return summarize("hf-sequential", time.perf_counter() - start, ttfts, latencies, tokens)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--slots", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--max-ctx", type=int, default=256)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--out", default=None, help="write results as JSON to this path")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    from transformers import AutoTokenizer

    model, model_dir = load_model(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    prompts = build_prompts(tokenizer, args.requests)

    # Warm up allocator and thread pool so the first mode is not penalised.
    run_engine(model, tokenizer, prompts[:2], 4, 2, args.max_ctx)

    results = []
    if not args.skip_hf:
        results.append(run_hf(model_dir, prompts, args.max_tokens))
        print(results[-1])
    for slots in args.slots:
        results.append(run_engine(model, tokenizer, prompts, args.max_tokens, slots, args.max_ctx))
        print(results[-1])

    report = {
        "model": args.model,
        "requests": args.requests,
        "max_tokens": args.max_tokens,
        "prompt_tokens": [len(p) for p in prompts],
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "machine": platform.processor() or platform.machine(),
        "results": results,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n{'mode':<18}{'tok/s':>8}{'wall s':>8}{'TTFT mean':>11}{'TTFT p95':>10}{'lat mean':>10}{'lat p95':>9}"
    )
    for r in results:
        print(
            f"{r['mode']:<18}{r['throughput_tok_s']:>8}{r['wall_s']:>8}{r['ttft_mean_s']:>11}"
            f"{r['ttft_p95_s']:>10}{r['latency_mean_s']:>10}{r['latency_p95_s']:>9}"
        )


if __name__ == "__main__":
    main()

"""Decode speed with long prompts, where attention is most of the work.

Four requests, each with a prompt of about 2,000 tokens, generate 24 tokens.
Prints prompt-processing time and decode tokens per second.
"""

import json
import sys
import time

import torch
from transformers import AutoTokenizer

from llmcarpool.engine import Engine
from llmcarpool.model import load_model
from llmcarpool.sampler import SamplingParams

model, model_dir = load_model("HuggingFaceTB/SmolLM2-135M-Instruct")
tokenizer = AutoTokenizer.from_pretrained(model_dir)
base = tokenizer("The sea is wide and the river runs to it through the valley. " * 400).input_ids
prompts = [base[i : i + 2000] for i in (0, 7, 13, 21)]
results = []
for _ in range(2):  # the second pass is the one to read; the first warms up
    engine = Engine(model, tokenizer, max_slots=4, max_ctx=2048, max_prefill_tokens=16000)
    outs = [[] for _ in prompts]
    for i, ids in enumerate(prompts):
        engine.submit(
            ids,
            SamplingParams(max_tokens=24, ignore_eos=True),
            lambda o, i=i, outs=outs: outs[i].extend(o.token_ids),
        )
    start = time.perf_counter()
    while engine.has_work():
        engine.step()
    s = engine.stats
    results.append(
        {
            "prefill_s": round(s.prefill_seconds, 2),
            "decode_s": round(s.decode_seconds, 2),
            "decode_tok_s": round(s.decode_tokens / s.decode_seconds, 1),
            "wall_s": round(time.perf_counter() - start, 2),
            "first_tokens": outs[0][:6],
        }
    )
print(json.dumps({"label": sys.argv[1], "threads": torch.get_num_threads(), "runs": results}))

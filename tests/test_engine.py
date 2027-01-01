"""Batching must not change what any single request gets back."""

import torch

from llmcarpool.engine import Engine
from llmcarpool.sampler import SamplingParams, sample

PROMPTS = [
    "Write one sentence about the sea.",
    "List three colours.",
    "What is 2 + 2? Answer briefly.",
    "Name a planet.",
    "Explain in a few words why the sky looks blue during the day.",
]


def chat_ids(tokenizer, prompt):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    return tokenizer(text, add_special_tokens=False).input_ids


def run(engine, tokenizer, prompts, params):
    results = {}

    def collector(i):
        results[i] = {"text": "", "ids": [], "reason": None}

        def emit(out):
            results[i]["text"] += out.text
            results[i]["ids"] += out.token_ids
            if out.finished:
                results[i]["reason"] = out.finish_reason

        return emit

    for i, p in enumerate(prompts):
        engine.submit(chat_ids(tokenizer, p), params[i] if isinstance(params, list) else params,
                      collector(i))
    while engine.has_work():
        engine.step()
    return [results[i] for i in range(len(prompts))]


def test_batched_matches_sequential(loaded):
    model, tokenizer, _ = loaded
    params = SamplingParams(max_tokens=24)
    one_by_one = run(Engine(model, tokenizer, max_slots=1, max_ctx=256), tokenizer, PROMPTS, params)
    # Fewer slots than requests, so requests join while others are mid-answer.
    batched = run(Engine(model, tokenizer, max_slots=3, max_ctx=256), tokenizer, PROMPTS, params)
    for a, b in zip(one_by_one, batched):
        assert a["ids"] == b["ids"]
        assert a["text"] == b["text"]
        assert a["reason"] == b["reason"]


def test_limits_and_slot_reuse(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=2, max_ctx=256)
    params = [SamplingParams(max_tokens=n, ignore_eos=True) for n in (3, 9, 5, 1, 7)]
    out = run(engine, tokenizer, PROMPTS, params)
    assert [len(o["ids"]) for o in out] == [3, 9, 5, 1, 7]
    assert all(o["reason"] == "length" for o in out)
    assert engine.cache.num_free == 2 and not engine.running


def test_stop_string_is_not_emitted(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=1, max_ctx=256)
    free_run = run(engine, tokenizer, PROMPTS[:1], SamplingParams(max_tokens=24))[0]["text"]
    assert len(free_run) > 8
    stop = free_run[5:8]
    stopped = run(engine, tokenizer, PROMPTS[:1], SamplingParams(max_tokens=24, stop=[stop]))[0]
    assert stopped["reason"] == "stop"
    assert stopped["text"] == free_run[: free_run.find(stop)]


def test_context_limit_finishes_request(loaded):
    model, tokenizer, _ = loaded
    ids = chat_ids(tokenizer, PROMPTS[0])
    engine = Engine(model, tokenizer, max_slots=1, max_ctx=len(ids) + 4)
    done = []
    engine.submit(ids, SamplingParams(max_tokens=100, ignore_eos=True), done.append)
    while engine.has_work():
        engine.step()
    assert done[-1].finish_reason == "length"
    assert done[-1].completion_tokens == 5  # 4 fed back through the cache + 1 final


def test_seeded_sampling_is_reproducible():
    logits = torch.randn(3, 50, generator=torch.Generator().manual_seed(1))
    params = [
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=0.8, top_k=5, seed=7),
        SamplingParams(temperature=1.2, top_p=0.5, seed=7),
    ]

    def draw():
        gens = [None, torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)]
        return sample(logits, params, gens)

    first = draw()
    assert first == draw()
    assert first[0] == int(logits[0].argmax())
    assert first[1] in logits[1].topk(5).indices.tolist()

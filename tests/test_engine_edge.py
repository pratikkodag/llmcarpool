"""Engine behaviour at the edges: cancelling, limits, seeds, odd text."""

import pytest
import torch

from llmcarpool.engine import Engine, IncrementalDetokenizer
from llmcarpool.sampler import SamplingParams


def collect():
    box = {"text": "", "ids": [], "reason": None, "outputs": 0}

    def emit(out):
        box["text"] += out.text
        box["ids"] += out.token_ids
        box["outputs"] += 1
        if out.finished:
            box["reason"] = out.finish_reason

    return box, emit


def drain(engine):
    while engine.has_work():
        engine.step()


def test_empty_and_oversized_prompts_are_rejected(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=1, max_ctx=16)
    with pytest.raises(ValueError, match="empty"):
        engine.submit([], SamplingParams(), lambda out: None)
    with pytest.raises(ValueError, match="context limit"):
        engine.submit([1] * 16, SamplingParams(), lambda out: None)
    assert not engine.has_work()


def test_cancelling_a_running_request_frees_its_slot(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=1, max_ctx=128)
    ids = tokenizer("The sea is").input_ids
    first, emit_first = collect()
    second, emit_second = collect()
    req = engine.submit(ids, SamplingParams(max_tokens=50, ignore_eos=True), emit_first)
    engine.submit(ids, SamplingParams(max_tokens=3, ignore_eos=True), emit_second)

    engine.step()
    engine.step()
    assert len(engine.running) == 1 and len(engine.waiting) == 1
    req.cancel()
    drain(engine)

    assert first["reason"] == "cancelled" and 0 < len(first["ids"]) < 50
    # The waiting request took over the freed slot and ran to its limit.
    assert second["reason"] == "length" and len(second["ids"]) == 3
    assert engine.cache.num_free == 1


def test_cancelling_a_waiting_request_never_runs_it(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=1, max_ctx=128)
    ids = tokenizer("The sea is").input_ids
    engine.submit(ids, SamplingParams(max_tokens=3, ignore_eos=True), lambda out: None)
    queued, emit = collect()
    req = engine.submit(ids, SamplingParams(max_tokens=3, ignore_eos=True), emit)
    req.cancel()
    drain(engine)
    assert queued["reason"] == "cancelled" and queued["ids"] == [] and queued["outputs"] == 1
    assert engine.metrics.snapshot()["totals"]["by_finish_reason"] == {"cancelled": 1, "length": 1}


def test_model_end_of_text_finishes_with_stop(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=1, max_ctx=256)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Name one colour."}], tokenize=False, add_generation_prompt=True
    )
    box, emit = collect()
    engine.submit(tokenizer(text, add_special_tokens=False).input_ids, SamplingParams(max_tokens=60), emit)
    drain(engine)
    assert box["reason"] == "stop"
    assert 0 < len(box["ids"]) < 60
    # The end-of-text token itself is never handed to the caller.
    assert not set(box["ids"]) & engine.eos_ids


def test_same_seed_reproduces_and_different_seeds_differ(loaded):
    model, tokenizer, _ = loaded
    ids = tokenizer("Once upon a time").input_ids

    def run(seeds):
        engine = Engine(model, tokenizer, max_slots=len(seeds), max_ctx=128)
        boxes = []
        for seed in seeds:
            box, emit = collect()
            boxes.append(box)
            engine.submit(
                ids, SamplingParams(max_tokens=12, temperature=1.0, seed=seed, ignore_eos=True), emit
            )
        drain(engine)
        return [b["ids"] for b in boxes]

    a, b, a_again = run([11, 22, 11])
    assert a == a_again
    assert a != b
    # A seeded request gives the same tokens whatever else shares the batch.
    assert run([11])[0] == a


def test_prefill_budget_limits_how_many_prompts_start_together(loaded):
    model, tokenizer, _ = loaded
    ids = tokenizer("The sea is").input_ids
    engine = Engine(model, tokenizer, max_slots=4, max_ctx=128, max_prefill_tokens=len(ids) * 2)
    for _ in range(4):
        engine.submit(ids, SamplingParams(max_tokens=8, ignore_eos=True), lambda out: None)
    engine.step()
    assert len(engine.running) == 2 and len(engine.waiting) == 2
    engine.step()
    assert len(engine.running) == 4

    # A prompt larger than the whole budget is still admitted, alone.
    tight = Engine(model, tokenizer, max_slots=2, max_ctx=128, max_prefill_tokens=1)
    for _ in range(2):
        tight.submit(ids, SamplingParams(max_tokens=6, ignore_eos=True), lambda out: None)
    tight.step()
    assert len(tight.running) == 1
    drain(tight)


def test_settings_are_validated_and_applied(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=4, max_ctx=64)
    before = torch.get_num_threads()
    try:
        for bad in (
            {"max_active": 0},
            {"max_active": 5},
            {"max_active": True},
            {"max_active": 2.0},
            {"threads": 0},
            {"nope": 1},
        ):
            with pytest.raises(ValueError):
                engine.configure(**bad)
        assert engine.max_active == 4  # a rejected change leaves everything as it was

        result = engine.configure(max_active=2, max_prefill_tokens=10, threads=1)
        assert (engine.max_active, engine.max_prefill_tokens, torch.get_num_threads()) == (2, 10, 1)
        assert result["max_active"]["value"] == 2 and result["threads"]["value"] == 1
    finally:
        torch.set_num_threads(before)


def test_settings_change_applies_while_the_loop_is_idle(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=3, max_ctx=64)
    engine.start()
    try:
        engine.configure(max_active=1)
        for _ in range(200):
            if engine.max_active == 1:
                break
            torch.ones(1).sum()  # yield briefly
            __import__("time").sleep(0.01)
        assert engine.max_active == 1
    finally:
        engine.stop()


def test_streamed_text_equals_full_decode_for_multibyte_characters(loaded):
    _, tokenizer, _ = loaded
    text = "Café ☕ costs 5€ — naïve? 日本語 🙂 done"
    ids = tokenizer(text, add_special_tokens=False).input_ids
    detok = IncrementalDetokenizer(tokenizer, prompt_ids=[])
    pieces = [detok.push(t) for t in ids]
    assert "".join(pieces) == tokenizer.decode(ids, skip_special_tokens=True)
    # No piece may end in the middle of a character.
    assert all("\ufffd" not in p for p in pieces)


def test_one_token_budget(loaded):
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=2, max_ctx=64)
    box, emit = collect()
    engine.submit(tokenizer("Hello").input_ids, SamplingParams(max_tokens=1, ignore_eos=True), emit)
    drain(engine)
    assert len(box["ids"]) == 1 and box["reason"] == "length" and box["outputs"] == 1
    assert box["text"] == tokenizer.decode(box["ids"], skip_special_tokens=True)


def test_prefill_budget_never_exceeds_what_the_cache_holds(loaded):
    """A default larger than the cache would sit outside the setting's own allowed range."""
    model, tokenizer, _ = loaded
    engine = Engine(model, tokenizer, max_slots=2, max_ctx=64, max_prefill_tokens=5000)
    spec = engine.tunables()["max_prefill_tokens"]
    assert engine.max_prefill_tokens == 128
    assert spec["min"] <= spec["value"] <= spec["max"]

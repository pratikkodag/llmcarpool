"""Configuration checks, cache bookkeeping and limits."""

import json

import pytest
import torch

from llmcarpool.kv_cache import KVCache
from llmcarpool.model import ModelConfig

LLAMA_CONFIG = {
    "model_type": "llama",
    "vocab_size": 100,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 128,
    "eos_token_id": 2,
}


def write_config(tmp_path, **changes):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**LLAMA_CONFIG, **changes}), encoding="utf-8")
    return path


def test_config_reads_fields_and_defaults(tmp_path):
    cfg = ModelConfig.from_json(write_config(tmp_path))
    assert cfg.head_dim == 8
    assert cfg.eos_token_ids == (2,)
    assert cfg.rope_theta == 10000.0 and cfg.tie_word_embeddings is False


def test_config_accepts_a_list_of_end_tokens(tmp_path):
    assert ModelConfig.from_json(write_config(tmp_path, eos_token_id=[2, 7])).eos_token_ids == (2, 7)
    assert ModelConfig.from_json(write_config(tmp_path, eos_token_id=None)).eos_token_ids == ()


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"model_type": "gpt2"}, "unsupported model_type"),
        ({"hidden_act": "gelu"}, "unsupported hidden_act"),
        ({"attention_bias": True}, "biases are not supported"),
        ({"mlp_bias": True}, "biases are not supported"),
    ],
)
def test_unsupported_models_fail_loudly(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        ModelConfig.from_json(write_config(tmp_path, **changes))


def test_cache_slots_are_handed_out_and_returned():
    cache = KVCache(n_layers=2, max_slots=3, n_kv_heads=2, max_ctx=16, head_dim=8)
    assert cache.k.shape == (2, 3, 2, 16, 8)
    assert cache.nbytes == 2 * 2 * 3 * 2 * 16 * 8 * 4

    taken = [cache.alloc() for _ in range(3)]
    assert sorted(taken) == [0, 1, 2]
    assert cache.alloc() is None and cache.num_free == 0

    cache.free(taken[1])
    assert cache.num_free == 1
    assert cache.alloc() == taken[1]


def test_cache_larger_than_the_model_limit_is_refused(loaded):
    model, _, _ = loaded
    with pytest.raises(ValueError, match="exceeds the model limit"):
        model.new_cache(max_slots=1, max_ctx=model.cfg.max_position_embeddings + 1)


@torch.inference_mode()
def test_forward_refuses_to_run_past_the_cache(loaded):
    model, _, _ = loaded
    cache = model.new_cache(max_slots=1, max_ctx=8)
    tokens = torch.ones((1, 9), dtype=torch.long)
    with pytest.raises(ValueError, match="exceeds cache context"):
        model(tokens, torch.tensor([0]), torch.tensor([0]), cache)


@torch.inference_mode()
def test_a_reused_slot_is_not_affected_by_its_previous_owner(loaded):
    """Stale keys left in a freed slot must not leak into the next request."""
    model, tokenizer, _ = loaded
    short = tokenizer("Hello", return_tensors="pt").input_ids
    long = tokenizer(
        "The quick brown fox jumps over the lazy dog again and again", return_tensors="pt"
    ).input_ids
    slot, start = torch.tensor([0]), torch.tensor([0])

    clean = model(short, slot, start, model.new_cache(1, 64))

    cache = model.new_cache(1, 64)
    model(long, slot, start, cache)  # fills the slot well past the short prompt
    reused = model(short, slot, start, cache)
    assert torch.allclose(reused, clean, atol=1e-4, rtol=1e-4)

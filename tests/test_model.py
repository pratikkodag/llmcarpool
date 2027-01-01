"""The model must agree with the Hugging Face reference implementation."""

import torch

PROMPT = "The capital of France is Paris, and the capital of Japan is"


@torch.inference_mode()
def test_logits_match_reference(loaded):
    from transformers import AutoModelForCausalLM

    model, tokenizer, model_dir = loaded
    ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    reference = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    expected = reference(ids).logits

    cache = model.new_cache(max_slots=1, max_ctx=64)
    got = model(ids, torch.tensor([0]), torch.tensor([0]), cache, all_logits=True)

    assert torch.allclose(got, expected, atol=1e-3, rtol=1e-3)
    assert got[0, -1].argmax() == expected[0, -1].argmax()


@torch.inference_mode()
def test_cached_decode_matches_full_forward(loaded):
    """Feeding tokens one at a time through the cache gives the same logits."""
    model, tokenizer, _ = loaded
    ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    n = ids.shape[1]
    slot = torch.tensor([0])

    full = model(ids, slot, torch.tensor([0]), model.new_cache(1, 64), all_logits=True)

    cache = model.new_cache(1, 64)
    split = n // 2
    steps = [model(ids[:, :split], slot, torch.tensor([0]), cache)]
    for p in range(split, n):
        steps.append(model(ids[:, p : p + 1], slot, torch.tensor([p]), cache))

    for offset, logits in enumerate(steps):
        assert torch.allclose(logits[0], full[0, split - 1 + offset], atol=1e-3, rtol=1e-3)


@torch.inference_mode()
def test_padded_batch_matches_single(loaded):
    """A short prompt padded next to a long one gets the logits it gets alone."""
    model, tokenizer, _ = loaded
    short = tokenizer("Hello there", return_tensors="pt").input_ids
    long = tokenizer(PROMPT, return_tensors="pt").input_ids
    width = long.shape[1]

    alone = model(short, torch.tensor([0]), torch.tensor([0]), model.new_cache(1, 64))

    batch = torch.zeros((2, width), dtype=torch.long)
    batch[0] = long[0]
    batch[1, : short.shape[1]] = short[0]
    # Slots deliberately out of order to exercise the slot indexing.
    both = model(
        batch,
        torch.tensor([2, 0]),
        torch.tensor([0, 0]),
        model.new_cache(3, 64),
        lengths=torch.tensor([width, short.shape[1]]),
    )
    assert torch.allclose(both[1], alone[0], atol=1e-3, rtol=1e-3)

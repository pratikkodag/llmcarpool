"""Sampling rules, on hand-made logits with no model."""

import pytest
import torch

from llmcarpool.sampler import SamplingParams, sample


def logits_favouring(*order, vocab=20):
    """Logits where token order[0] is most likely, order[1] next, and so on."""
    out = torch.full((vocab,), -10.0)
    for rank, token in enumerate(order):
        out[token] = 5.0 - rank
    return out


def draws(logits, params, n=200, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [sample(logits[None], [params], [gen])[0] for _ in range(n)]


def test_zero_temperature_is_argmax():
    logits = torch.stack([logits_favouring(7, 3), logits_favouring(2, 9)])
    assert sample(logits, [SamplingParams(), SamplingParams()], [None, None]) == [7, 2]


def test_top_k_one_always_picks_the_best_token():
    logits = logits_favouring(4, 11, 6)
    assert set(draws(logits, SamplingParams(temperature=2.0, top_k=1))) == {4}


def test_top_k_never_samples_outside_the_k_best():
    logits = logits_favouring(4, 11, 6, 1, 15)
    seen = set(draws(logits, SamplingParams(temperature=3.0, top_k=3)))
    assert seen <= {4, 11, 6}
    assert len(seen) > 1  # it does sample, not just take the best


def test_tiny_top_p_keeps_only_the_best_token():
    logits = logits_favouring(8, 2, 5)
    assert set(draws(logits, SamplingParams(temperature=1.5, top_p=0.01))) == {8}


def test_top_p_cuts_the_unlikely_tail():
    # Two tokens share almost all the probability; the rest is the tail.
    logits = torch.full((20,), -20.0)
    logits[3] = logits[12] = 4.0
    seen = set(draws(logits, SamplingParams(temperature=1.0, top_p=0.9)))
    assert seen == {3, 12}


def test_higher_temperature_spreads_the_choice():
    logits = logits_favouring(0, 1, 2, 3, 4, 5)
    cold = len(set(draws(logits, SamplingParams(temperature=0.2))))
    hot = len(set(draws(logits, SamplingParams(temperature=5.0))))
    assert hot > cold


def test_each_row_uses_its_own_settings():
    logits = torch.stack([logits_favouring(1, 2, 3)] * 3)
    params = [
        SamplingParams(),
        SamplingParams(temperature=4.0, top_k=1),
        SamplingParams(temperature=4.0, top_k=3),
    ]
    seen = [set(), set(), set()]
    gens = [None, torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)]
    for _ in range(100):
        for row, token in enumerate(sample(logits, params, gens)):
            seen[row].add(token)
    assert seen[0] == {1} and seen[1] == {1}
    assert seen[2] <= {1, 2, 3} and len(seen[2]) > 1


def test_same_seed_gives_the_same_sequence():
    logits = logits_favouring(0, 1, 2, 3, 4, 5)
    params = SamplingParams(temperature=2.0, seed=42)
    assert draws(logits, params, n=30, seed=42) == draws(logits, params, n=30, seed=42)
    assert draws(logits, params, n=30, seed=42) != draws(logits, params, n=30, seed=43)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tokens": 0},
        {"temperature": -0.1},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"top_k": -1},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        SamplingParams(**kwargs)

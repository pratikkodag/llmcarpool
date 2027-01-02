# Attention routine, and whether sharing a prefix pays

Date: 2 January 2027. Machine: Intel Core Ultra 7 155U laptop, 12 threads, PyTorch 2.16 CPU, float32. Model: SmolLM2-135M-Instruct.

## Verdict

- **Kept:** attention now uses two batched matrix products in place of `scaled_dot_product_attention` with keys and values expanded across each head group. Generation with 2,000-token prompts is about 1.7 times faster. With contexts of a few hundred tokens there is no measurable change.
- **Not built:** prefix-grouped attention. Measured on attention alone, sharing a prefix gains up to 2.6 times for long shared text and is slower for short text. Worth revisiting once prefix caching exists (#12, #66).

## 1. Isolated test of attention

`bench/prefix_grouping.py` times one decode step of attention in one layer, for B requests that share a prefix of P tokens. Results: `bench/results/prefix-grouping.json`.

| Shape | Requests | Prefix | Routine change alone | Sharing alone |
|---|---:|---:|---:|---:|
| SmolLM2-135M | 4 | 256 | 5.5x | 0.4x |
| SmolLM2-135M | 16 | 1,024 | 6.9x | 1.3x |
| SmolLM2-135M | 16 | 4,096 | 8.0x | 2.2x |
| SmolLM2-135M | 16 | 16,384 | 10.5x | 2.6x |
| 8B-like (32 heads, 8 KV heads, dim 128) | 4 | 16,384 | 17.8x | 2.2x |
| 8B-like | 16 | 1,024 | 13.3x | 1.0x |
| 8B-like | 16 | 4,096 | 19.1x | 1.8x |

- "Routine change alone" compares the old call with the same work done as two `bmm` calls, nothing shared.
- "Sharing alone" compares that `bmm` version with one that stores the prefix once and multiplies every request's queries against it together.
- All versions agree to about 1e-7.

**A mistake worth recording.** The first run of this test had no same-routine baseline and showed grouped attention 20 to 50 times faster. Most of that was the routine, not the sharing. The fair baseline was added before any conclusion was drawn.

## 2. In the engine

Old and new code measured back to back in one session. Figures are tokens per second.

**Standard benchmark** (`bench/run.py`, 16 requests; contexts stay under about 450 tokens):

| Workload | Slots | Before | After |
|---|---:|---:|---:|
| 64 tokens each | 1 | 17.3 | 17.4 |
| 64 tokens each | 4 | 46.5 | 45.9 |
| 64 tokens each | 8 | 62.3 | 72.1 |
| 64 tokens each | 16 | 88.7 | 106.7 |
| 384 tokens each | 8 | 71.4 | 76.6 |
| 384 tokens each | 16 | 106.7 | 107.6 |

No claim is made from this table. The same unchanged code gave 88.7 and 106.7 at 16 slots in two runs of this session, so the larger differences are inside the noise.

**Long prompts** (`long_context.py`, 4 requests of about 2,000 prompt tokens, 24 tokens generated, two runs each):

| | Before | After |
|---|---:|---:|
| Generation, tokens per second | 12.8, 13.2 | 22.6, 22.2 |
| Prompt processing, seconds | 43.8, 43.5 | 36.0, 40.9 |

Both versions generated the same tokens.

## What this does not show

- Where time goes at short contexts. An estimate made before measuring, that attention was about half of each step, was wrong. Profiling (#2) is the way to find out.
- Anything about another machine, a GPU, or a larger model run end to end.
- A comparison with any other engine.

## Follow-ups

- Prompt processing ran at about 200 tokens per second here, which is slow and now the larger cost for long prompts.
- The fast routine needs each request's keys and values contiguous. The engine gets that from the per-step copy out of the cache, which #3 aims to remove; the two changes need to be designed together.

## Reproduce

```bash
python bench/prefix_grouping.py --out bench/results/prefix-grouping.json
python bench/run.py --requests 16 --max-tokens 64 --slots 1 4 8 16 --skip-hf
python bench/run.py --requests 16 --max-tokens 384 --max-ctx 512 --slots 8 16 --skip-hf
python experiments/attn-routine/long_context.py after
```

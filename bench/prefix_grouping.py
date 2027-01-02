"""Does reading a shared prefix once for a whole group beat reading it per request?

Measures one decode step of attention in one layer, for B requests that share
a prefix of P tokens and each have their own suffix of S tokens. Three ways:

  gather      what the engine does today: copy each request's keys and values
              out of the slot cache, then attend. The prefix exists B times.
  contiguous  the same attention with the copy removed (issue #3). The prefix
              still exists B times and is read B times.
  grouped     the prefix is stored once. Every request's query is multiplied
              against it in one matrix product, each request's own suffix is
              handled separately, and the two parts are merged before the
              softmax. Exact, not an approximation.

Only attention is timed: no MLP, no other layers, no sampling. So the numbers
say how attention scales, not how much a whole step would gain.

    python bench/prefix_grouping.py --out bench/results/prefix-grouping.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import torch
import torch.nn.functional as F

SHAPES = {
    # name: (query heads, key/value heads, head dim)
    "smollm2-135m": (9, 3, 64),
    "llama-8b-like": (32, 8, 128),
}


def make(b, hq, hkv, d, p, s, max_ctx, seed=0):
    g = torch.Generator().manual_seed(seed)
    groups = hq // hkv
    q = torch.randn(b, hkv, groups, 1, d, generator=g)
    k_prefix = torch.randn(hkv, p, d, generator=g)
    v_prefix = torch.randn(hkv, p, d, generator=g)
    k_suffix = torch.randn(b, hkv, s, d, generator=g)
    v_suffix = torch.randn(b, hkv, s, d, generator=g)
    # The slot cache as the engine holds it: one full-length region per request.
    slots_k = torch.zeros(b, hkv, max_ctx, d)
    slots_v = torch.zeros(b, hkv, max_ctx, d)
    slots_k[:, :, :p] = k_prefix
    slots_v[:, :, :p] = v_prefix
    slots_k[:, :, p : p + s] = k_suffix
    slots_v[:, :, p : p + s] = v_suffix
    return q, k_prefix, v_prefix, k_suffix, v_suffix, slots_k, slots_v


def attend(q, keys, vals):
    b, hkv, groups, t, d = q.shape
    length = keys.shape[2]
    keys = keys[:, :, None].expand(b, hkv, groups, length, d)
    vals = vals[:, :, None].expand(b, hkv, groups, length, d)
    return F.scaled_dot_product_attention(q, keys, vals)


def gather(q, slots_k, slots_v, length, index):
    return attend(q, slots_k[index, :, :length], slots_v[index, :, :length])  # advanced indexing copies


def contiguous(q, slots_k, slots_v, length):
    return attend(q, slots_k[:, :, :length], slots_v[:, :, :length])  # slicing is a view


def grouped(q, k_prefix, v_prefix, k_suffix, v_suffix):
    b, hkv, groups, t, d = q.shape
    scale = d**-0.5
    # Every request's queries against the one shared prefix: [hkv, b*groups, d] x [hkv, d, p].
    q_by_head = q.permute(1, 0, 2, 3, 4).reshape(hkv, b * groups * t, d)
    scores_p = torch.bmm(q_by_head, k_prefix.transpose(1, 2))  # [hkv, b*g, p]
    # Each request against its own suffix.
    scores_s = torch.matmul(q, k_suffix[:, :, None].transpose(-1, -2))  # [b, hkv, g, 1, s]
    scores_s = scores_s.permute(1, 0, 2, 3, 4).reshape(hkv, b * groups * t, -1)
    probs = torch.softmax(torch.cat((scores_p, scores_s), dim=-1) * scale, dim=-1)
    p = k_prefix.shape[1]
    out = torch.bmm(probs[:, :, :p], v_prefix)  # [hkv, b*g, d]
    probs_s = probs[:, :, p:].reshape(hkv, b, groups, t, -1).permute(1, 0, 2, 3, 4)
    out_s = torch.matmul(probs_s, v_suffix[:, :, None])  # [b, hkv, g, 1, d]
    return out.reshape(hkv, b, groups, t, d).permute(1, 0, 2, 3, 4) + out_s


def ungrouped_same_routine(q, slots_k, slots_v, length):
    """The fair baseline: the same matrix routine as `grouped`, but every request
    reads its own full copy of the keys and values. Nothing is shared."""
    b, hkv, groups, t, d = q.shape
    keys = slots_k[:, :, :length].reshape(b * hkv, length, d)
    vals = slots_v[:, :, :length].reshape(b * hkv, length, d)
    scores = torch.bmm(q.reshape(b * hkv, groups * t, d), keys.transpose(1, 2))
    probs = torch.softmax(scores * d**-0.5, dim=-1)
    return torch.bmm(probs, vals).reshape(b, hkv, groups, t, d)


def time_ms(repeats, fn, *inputs):
    fn(*inputs)  # warm up
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*inputs)
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", type=int, nargs="+", default=[256, 1024, 4096, 16384])
    ap.add_argument("--batch", type=int, nargs="+", default=[4, 16])
    ap.add_argument("--suffix", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    rows = []
    print(
        f"{'shape':<15}{'batch':>6}{'prefix':>8}{'gather':>10}{'contig':>10}{'fair':>10}{'grouped':>10}"
        f"{'routine':>10}{'sharing':>10}{'max diff':>10}"
    )
    for name, (hq, hkv, d) in SHAPES.items():
        for b in args.batch:
            for p in args.prefix:
                length = p + args.suffix
                q, kp, vp, ks, vs, sk, sv = make(b, hq, hkv, d, p, args.suffix, max_ctx=length)
                index = torch.arange(b)
                reference = contiguous(q, sk, sv, length)
                diff = float((grouped(q, kp, vp, ks, vs) - reference).abs().max())
                t_gather = time_ms(args.repeats, gather, q, sk, sv, length, index)
                t_contig = time_ms(args.repeats, contiguous, q, sk, sv, length)
                t_grouped = time_ms(args.repeats, grouped, q, kp, vp, ks, vs)
                t_fair = time_ms(args.repeats, ungrouped_same_routine, q, sk, sv, length)
                diff_fair = float((ungrouped_same_routine(q, sk, sv, length) - reference).abs().max())
                row = {
                    "ungrouped_same_routine_ms": round(t_fair, 3),
                    # contiguous -> fair: the gain from changing the maths routine alone.
                    "routine_change_alone": round(t_contig / t_fair, 2),
                    # fair -> grouped: the gain from sharing the prefix, same routine on both sides.
                    "sharing_alone": round(t_fair / t_grouped, 2),
                    "max_abs_diff_ungrouped_same_routine": diff_fair,
                    "shape": name,
                    "batch": b,
                    "prefix": p,
                    "suffix": args.suffix,
                    "gather_ms": round(t_gather, 3),
                    "contiguous_ms": round(t_contig, 3),
                    "grouped_ms": round(t_grouped, 3),
                    "grouped_vs_contiguous": round(t_contig / t_grouped, 2),
                    "grouped_vs_gather": round(t_gather / t_grouped, 2),
                    "max_abs_diff": diff,
                    "prefix_mib_once": round(2 * hkv * p * d * 4 / 2**20, 1),
                    "prefix_mib_per_request_copies": round(2 * b * hkv * p * d * 4 / 2**20, 1),
                }
                rows.append(row)
                print(
                    f"{name:<15}{b:>6}{p:>8}{t_gather:>10.3f}{t_contig:>10.3f}{t_fair:>10.3f}{t_grouped:>10.3f}"
                    f"{row['routine_change_alone']:>9.2f}x{row['sharing_alone']:>9.2f}x{max(diff, diff_fair):>10.1e}"
                )

    report = {
        "what": "median milliseconds for one decode step of attention in one layer",
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "machine": platform.processor() or platform.machine(),
        "repeats": args.repeats,
        "rows": rows,
    }
    if args.out:
        from pathlib import Path

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Measure two claims the part makes: SDPA beats a naive attention loop, and KV cache grows linearly.

    python bench.py
"""
import json
import time
from pathlib import Path

import torch

from model import Attention, GPT, rope_cache


def timeit(fn, warmup=3, reps=10):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return round((time.perf_counter() - t0) / reps * 1000, 3)  # ms


def bench_attention(lengths=(128, 256, 512, 1024), batch=8, d_model=128, heads=4, kv_heads=2):
    cos, sin = rope_cache(max(lengths), d_model // heads)
    rows = []
    for T in lengths:
        x = torch.randn(batch, T, d_model)
        row = {"seq_len": T}
        for name, sdpa in (("manual", False), ("sdpa", True)):
            attn = Attention(d_model, heads, kv_heads, use_sdpa=sdpa).eval()
            with torch.no_grad():
                row[name + "_ms"] = timeit(lambda: attn(x, cos[:T], sin[:T]))
        row["speedup"] = round(row["manual_ms"] / row["sdpa_ms"], 2)
        rows.append(row)
    return rows


def kv_cache_bytes(n_layers, n_kv_heads, head_dim, tokens, batch=1, dtype_bytes=4):
    """2 (K and V) * layers * kv_heads * head_dim * tokens * batch * bytes."""
    return 2 * n_layers * n_kv_heads * head_dim * tokens * batch * dtype_bytes


def bench_kv_cache(tokens=1024):
    model = GPT(vocab_size=65, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, block_size=tokens).eval()
    with torch.no_grad():
        model(torch.randint(0, 65, (1, tokens)), use_cache=True)
    actual = sum(t.numel() * t.element_size() for b in model.blocks for t in b.attn.cache)
    formula = kv_cache_bytes(4, 2, 32, tokens)
    projected = {}
    for name, kv_heads in (("MHA (12 kv heads)", 12), ("GQA (4 kv heads)", 4), ("MQA (1 kv head)", 1)):
        projected[name] = round(kv_cache_bytes(12, kv_heads, 64, 2048, dtype_bytes=2) / 2**20, 1)
    return {
        "measured_tokens": tokens,
        "actual_bytes_fp32": actual,
        "formula_bytes_fp32": formula,
        "formula_matches": actual == formula,
        "projected_MiB_12L_768d_2k_ctx_fp16": projected,
    }


def bench_decode(tokens=64, prompt=16):
    """KV cache trades memory for compute: measure it on a tiny and a medium model."""
    from sample import generate

    rows = []
    for name, cfg in (
        ("tiny (4L, 128d, 4h, 2kv)", dict(d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, block_size=256)),
        ("medium (8L, 512d, 8h, 2kv)", dict(d_model=512, n_layers=8, n_heads=8, n_kv_heads=2, block_size=256)),
    ):
        model = GPT(vocab_size=65, **cfg).eval()
        idx = torch.randint(0, 65, (1, prompt))
        row = {"model": name}
        for use_cache in (False, True):
            torch.manual_seed(0)
            t0 = time.perf_counter()
            generate(model, idx, tokens, use_cache=use_cache, top_p=None)
            row["cached_s" if use_cache else "no_cache_s"] = round(time.perf_counter() - t0, 3)
        row["speedup"] = round(row["no_cache_s"] / row["cached_s"], 2)
        rows.append(row)
    return rows


def main():
    result = {"attention": bench_attention(), "kv_cache": bench_kv_cache(), "decode": bench_decode()}
    Path("results").mkdir(exist_ok=True)
    Path("results/bench.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

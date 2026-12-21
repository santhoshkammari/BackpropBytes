# Starter skeleton

Fill the `TODO`s, then check yourself with the reference tests:

```bash
cp ../reference-solution/tests/test_model.py tests/   # expected behaviour
pytest tests -q
```

Suggested order matches the milestones on the Capstone page:

1. `model.py` — `Attention` (causal mask first, then GQA, then RoPE, then the KV cache), `Block`, `GPT`.
2. `train.py` — batches, cross-entropy, warmup + cosine, clipping, eval.
3. `bpe.py` — merge the most frequent pair until the vocab is full.
4. `serve.py` — stream tokens as server-sent events.

Shape contract for `Attention.forward(x)`: `x` is `(batch, seq, d_model)`, the return is the same shape.
For GQA, `q` has `n_heads` heads and `k`/`v` have `n_kv_heads`; repeat k/v across each group only at the matmul.

Use `data/tinyshakespeare.txt` (download URL in `../reference-solution/data.py`) and keep everything on CPU:
the whole reference solution trains in under two minutes.

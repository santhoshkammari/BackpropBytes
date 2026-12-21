# Reference solution

A complete, runnable version of the capstone lives in
[`reference-solution/`](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/deepdives/capstone-06/reference-solution).
It is deliberately small: about 500 lines of Python, CPU-friendly, with measured numbers below.

```mermaid
flowchart LR
    subgraph SRC["source"]
        DATA["data.py<br/>tokenizer + batches"]
        BPE["bpe.py<br/>BPE, toy and fast"]
        MODEL["model.py<br/>GPT + LSTM"]
        TRAIN["train.py<br/>loop + schedule"]
        SAMPLE["sample.py<br/>decoding"]
        BENCH["bench.py<br/>attention + KV"]
        SERVE["serve.py<br/>FastAPI SSE"]
        TESTS["tests/test_model.py"]
    end
    DATA --> TRAIN
    MODEL --> TRAIN
    MODEL --> SAMPLE
    MODEL --> BENCH
    MODEL --> SERVE
    SAMPLE --> SERVE
    DATA --> TESTS
    MODEL --> TESTS
    SAMPLE --> TESTS
    BPE --> DATA
    TRAIN --> CKPT["results/*.json<br/>gpt.pt"]
    CKPT --> SAMPLE
    CKPT --> SERVE
```

| File | What it does |
|---|---|
| `data.py` | downloads Tiny Shakespeare, char tokenizer, 90/10 split, random batches |
| `bpe.py` | byte-level BPE: a pure-Python trainer and a fast `tokenizers` version |
| `model.py` | `GPT` (RMSNorm, RoPE or learned positions, GQA, KV cache, SDPA or manual) and `RNNLM` |
| `train.py` | AdamW, warmup + cosine, clipping, evaluation, checkpoint + JSON |
| `sample.py` | temperature, top-k, top-p, cached vs uncached generation timing |
| `bench.py` | attention kernel timing, KV-cache memory formula check |
| `serve.py` | FastAPI `/health` and streaming `/generate` (SSE) |
| `tests/test_model.py` | causality, cache equivalence, RoPE relativity, GQA shapes, SDPA vs manual, sampling |

## Attention with GQA and a KV cache

The core of the model. Queries keep `n_heads` heads; keys and values keep `n_kv_heads` and are
repeated only at the matmul. The cache stores the unrepeated tensors, which is where the memory
saving comes from.

```python
q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
k = self.k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
v = self.v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
if use_cache:
    if self.cache is not None:
        k = torch.cat([self.cache[0], k], dim=2)
        v = torch.cat([self.cache[1], v], dim=2)
    self.cache = (k, v)
if self.n_kv_heads != self.n_heads:          # GQA: share each kv head across a group
    rep = self.n_heads // self.n_kv_heads
    k = k.repeat_interleave(rep, dim=1)
    v = v.repeat_interleave(rep, dim=1)
y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
```

Two details that bite:

- `is_causal` is only correct when the query and key lengths are equal. After prefill we feed
  one token at a time (`T=1`), so every cached key is in the past and `is_causal=False` is right.
- With a cache and a query chunk longer than one token you need an offset mask, not a plain
  triangular one. The reference raises an error instead of guessing.

## RoPE

```python
def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
```

`cos` and `sin` come from a precomputed table of shape `(block_size, head_dim/2)`; the GPT
slices the rows for the current positions, which is also what makes the cache offset easy.

## Training recipe

```python
def lr_at(step, total, warmup, lr, min_lr):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * p))
```

AdamW with `betas=(0.9, 0.95)`, weight decay `0.01`, gradient norm clipped at `1.0`, and 20
random batches for each evaluation.

## Decoding

```python
def filter_logits(logits, temperature=1.0, top_k=None, top_p=None):
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < kth] = float("-inf")
    if top_p is not None:
        ordered, index = torch.sort(logits, descending=True)
        probs = ordered.softmax(-1)
        drop = (probs.cumsum(-1) - probs) > top_p   # keep the token that crosses p
        ordered[drop] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(0, index, ordered)
    return logits
```

## Serving

```python
@app.post("/generate")
def generate(req: Request):
    def sse():
        for event in token_stream(req):
            yield f"data: {json.dumps(event)}\n\n"
    return StreamingResponse(sse(), media_type="text/event-stream")
```

`token_stream` prefills the prompt once, then feeds one token at a time through the cache and
yields `{"token": piece}`; the client sees each piece as it is produced.

## Measured results

One CPU-only Linux box (PyTorch 2.13, Python 3.10). Every row comes from the scripts in this
folder; `results/` keeps the JSON. Rerun and the milliseconds will move, the comparisons
should not.

Training: 500 steps, batch 32 x context 128 (2,048,000 tokens), the same split for every model.

| Model | Params | Val loss | Perplexity | Bits/char |
|---|---:|---:|---:|---:|
| LSTM baseline (hidden 256) | 1,999,297 | 2.3298 | 10.276 | 3.3612 |
| GPT, RoPE, MHA | 798,464 | 1.7561 | 5.790 | 2.5335 |
| GPT, RoPE, GQA (2 KV heads) | 732,928 | **1.7507** | **5.759** | **2.5257** |
| GPT, RoPE, MQA (1 KV head) | 700,160 | 1.7594 | 5.809 | 2.5383 |
| GPT, learned positions, MHA | 814,848 | 2.0062 | 7.435 | 2.8943 |

Benchmarks (forward pass, batch 8, 4 heads, head_dim 32):

| Measurement | Result |
|---|---|
| SDPA vs manual attention, 128 tokens | 0.91 ms vs 0.87 ms (0.95x: no win yet) |
| SDPA vs manual attention, 1024 tokens | 8.6 ms vs 54.6 ms (**6.34x**) |
| KV cache after 1024-token prefill, fp32 | 2,097,152 bytes, exactly the formula |
| Decode 64 tokens, tiny model, cache vs no cache | 0.247 s vs 0.151 s (**0.61x**) |
| Decode 64 tokens, 8-layer 512-wide model | 0.315 s vs 0.542 s (**1.72x**) |
| Projected 2k-context fp16 cache, 12 layers, 768 wide | MHA 72 MiB, GQA 24 MiB, MQA 6 MiB |

Three things the numbers say, honestly:

- The transformer wins: 5.76 vs 10.28 perplexity over the LSTM, with 2.7x fewer parameters.
- GQA and MQA matched MHA here, but this is one tiny run: the reason to use them is the
  cache table, not a quality claim from 500 steps.
- The KV cache is not automatically faster. On the tiny model the per-step overhead beats the
  saved FLOPs (0.61x); on the 8-layer model it wins 1.72x. Report what you measure.

A sample after 500 steps (GQA, temperature 0.8, top-p 0.95):

```text
ROMEO:
O doth silly, and the best, your steed leaves,
And the king is the true far all stright
A have what for their and be mi
```

## Reproduce it

```bash
cd reference-solution
python -m pytest tests -q        # 7 property tests
python bench.py                 # attention timing + KV-cache memory
python train.py --model rnn --steps 500 --out results/train_rnn.json --ckpt results/rnn.pt
python train.py --model gpt --steps 500 --out results/train_gpt_rope.json --ckpt results/gpt.pt
python sample.py --ckpt results/gpt.pt --prompt "ROMEO:" --tokens 120 --compare-cache
uvicorn serve:app --port 8000    # then curl -N the /generate endpoint
```

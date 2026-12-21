# Milestones

Nine milestones, from raw text to a streaming server. Each one has a deliverable and a
done-check you can run. Do them in order: every later milestone assumes the earlier ones.

```mermaid
flowchart TD
    M0["M0 · Setup, tokenizer, batches"] --> M1["M1 · LSTM baseline"]
    M1 --> M2["M2 · Attention from scratch"]
    M2 --> M3["M3 · Block and GPT"]
    M3 --> M4["M4 · Positions: learned vs RoPE"]
    M4 --> M5["M5 · GQA and KV cache"]
    M5 --> M6["M6 · Training recipe"]
    M6 --> M7["M7 · Decoding"]
    M7 --> M8["M8 · Serve it"]
    M8 --> S["Stretch: ViT, MoE, quantize, spec-decode"]
```

Suggested pace: M0–M2 in one sitting, M3–M4 in the next, M5–M8 in a third. The reference
solution runs each training job in under two minutes on CPU, so iterate often.

## M0 · Setup, tokenizer, batches

**Build** a `CharTokenizer` (sorted vocabulary, `encode`, `decode`, save/load) and a batching
function that returns `x` and `y` where `y` is `x` shifted one token to the left.

**Done when**
- `decode(encode(text)) == text` on the whole corpus.
- For one batch, `y[:, :-1] == x[:, 1:]` and both have shape `(batch, block_size)`.

## M1 · LSTM baseline

**Build** an `RNNLM`: embedding, one-layer LSTM, linear head. Train it with the same data and
the same budget as your GPT later.

**Done when** you have a validation loss and perplexity number, and a sample of generated
Shakespeare. This is the bar your transformer must beat. Write the number down; you will
need it in the results table.

## M2 · Attention from scratch

**Build** causal self-attention twice: once as an explicit masked softmax, once with
`F.scaled_dot_product_attention`. Then make the two agree numerically.

```mermaid
flowchart LR
    X["x (B, T, d)"] --> QKV["q, k, v projections"]
    QKV --> H["split heads<br/>(B, H, T, dh)"]
    H --> S["scores = qkᵀ / √dh"]
    S --> M["mask future<br/>j > i"]
    M --> SM["softmax"]
    SM --> O["o = scores · v"]
    O --> P["merge heads + projection"]
```

**Done when** these hold:
- Changing tokens at positions `>= t` never changes the logits at positions `< t`.
- Manual attention and SDPA match within `1e-5` with the same weights.
- Attention at 1024 tokens is measurably faster with SDPA than with the manual loop.

## M3 · Block and GPT

**Build** a pre-norm block (`x + attn(norm(x))`, `x + mlp(norm(x))`) with RMSNorm, a GELU
MLP at 4x width, residual connections, a final norm and a tied output head. Stack four of them.

**Done when**
- The model overfits a single batch: loss drops below `0.5` in a few hundred steps.
- You can account for every parameter: the printed count equals the formula you derive by hand.
- A 500-step run beats the LSTM baseline's validation perplexity.

## M4 · Positions: learned vs RoPE

**Build** both positional schemes behind one flag. RoPE rotates each `(x0, x1)` pair of a head
by an angle that depends on the position, so `q · k` depends only on `m - n`.

**Done when**
- Shifting both `q` and `k` by the same offset leaves their dot product unchanged.
- You have an A/B table: same seed, same budget, learned vs RoPE validation loss.
  Report which won and by how much; do not hide the loser.

## M5 · GQA and KV cache

**Build** grouped-query attention (`n_kv_heads < n_heads`, each K/V head shared by a group) and
an incremental KV cache: prefill the prompt, then feed one token at a time. Keep the cache at
`n_kv_heads` heads and repeat only for the matmul.

**Done when**
- Cached logits match a full forward pass, token by token, within `1e-5`.
- `MHA`, `GQA` and `MQA` all run with the same query head count.
- Measured cache bytes equal `2 × layers × kv_heads × head_dim × tokens × batch × dtype_bytes`.
- You measure cached vs uncached generation and report the speedup; it can be below 1 on a
  tiny model, in which case explain why instead of hiding it.

## M6 · Training recipe

**Build** the full loop: AdamW, linear warmup then cosine decay, gradient clipping, periodic
evaluation, best-checkpoint saving, and a JSON results file.

**Done when** the loss curve falls smoothly (no spikes you cannot explain), the best
validation checkpoint is saved with its tokenizer and config, and the JSON records
parameters, tokens seen, wall time and best perplexity.

## M7 · Decoding

**Build** temperature, top-k and top-p sampling on top of the logits.

**Done when**
- `top_k=1` produces exactly the greedy sequence.
- You show the same prompt at temperature `0.5`, `0.8` and `1.2`, and with/without top-p.
- You can explain why top-p adapts to the distribution and top-k does not.

## M8 · Serve it

**Build** a FastAPI app: `GET /health`, and `POST /generate` that streams tokens as
server-sent events, using the KV cache.

```bash
uvicorn serve:app --port 8000
curl -N -X POST localhost:8000/generate -H 'content-type: application/json' \
     -d '{"prompt": "ROMEO:", "max_tokens": 40}'
```

**Done when** `curl` prints one `data: {...}` event per token as it is produced (not all at
the end), and a second request works after the first.

## Stretch goals

Pick one or two; each maps to a later section of the part or a later part:

| Stretch | What it proves |
|---|---|
| Byte-level BPE tokenizer, compare bits-per-char with the char model | tokenization changes what perplexity means |
| ViT: split 8x8 patches of MNIST digits, classify with the same block | the transformer is modality-agnostic |
| Mixture-of-experts FFN with 4 experts, top-2 routing | conditional compute |
| int8 dynamic quantization of the linear layers, measure size and speed | inference optimization |
| Speculative decoding with a small draft model | decoding can be parallel |
| Paged KV cache with block tables | serving many requests at once |

## Self-check

Run the reference tests against your implementation:

```bash
cd reference-solution   # or copy tests/ into your project
pytest tests -q
```

# Measured results

All numbers below were produced on one CPU-only Linux box (Python 3.10, PyTorch 2.13, many
threads) by the scripts in this folder. Rerun them and you will get slightly different
milliseconds; the comparisons should hold.

## Training, 500 steps each (2,048,000 tokens, batch 32 x context 128)

| Model | Params | Val loss | Perplexity | Bits/char | Tokens/s | Wall |
|---|---:|---:|---:|---:|---:|---:|
| LSTM baseline (1 layer, hidden 256) | 1,999,297 | 2.3298 | 10.276 | 3.3612 | 14,640 | 140 s |
| GPT, RoPE, MHA (4 KV heads) | 798,464 | 1.7561 | 5.790 | 2.5335 | 48,620 | 42 s |
| GPT, RoPE, GQA (2 KV heads) | 732,928 | **1.7507** | **5.759** | **2.5257** | 32,271 | 63 s |
| GPT, RoPE, MQA (1 KV head) | 700,160 | 1.7594 | 5.809 | 2.5383 | 30,795 | 67 s |
| GPT, learned positions, MHA | 814,848 | 2.0062 | 7.435 | 2.8943 | 52,677 | 39 s |

Reading:

- The transformer beats the LSTM baseline by a wide margin (5.76 vs 10.28 perplexity) with
  2.7x fewer parameters and 2.2x more tokens/s.
- GQA and MQA match MHA quality here while shrinking the model and the KV cache.
  This is a tiny model on a tiny dataset: do not read it as "MQA is always as good".
- Learned positions lost to RoPE at this budget (2.006 vs 1.756), which is a fair result to
  report, not a bug to hide.

Parameter breakdown of the GQA model: embedding 8,320 + attention 196,608 + MLP 526,848 +
norms 1,152 = 732,928. The output head is tied to the embedding (0 extra parameters).

## Attention kernel: SDPA vs a manual masked-softmax loop

Forward pass, batch 8, 4 heads, head_dim 32, CPU:

| Sequence | Manual (ms) | SDPA (ms) | Speedup |
|---:|---:|---:|---:|
| 128 | 0.872 | 0.914 | 0.95x |
| 256 | 2.866 | 1.408 | 2.04x |
| 512 | 15.071 | 2.992 | 5.04x |
| 1024 | 54.581 | 8.612 | 6.34x |

The fused kernel only wins once the sequence is long enough to pay for its overhead, and the
gap grows with length: that is the IO-aware story, measured instead of quoted.

## KV cache

- Measured cache after a 1024-token prefill (4 layers, 2 KV heads, head_dim 32, fp32):
  **2,097,152 bytes**, exactly the formula `2 x layers x kv_heads x head_dim x tokens x batch x bytes`.
- Formula projection for a 12-layer, 768-wide, 2k-context, fp16 model: MHA 72 MiB,
  GQA 24 MiB, MQA 6 MiB.

Decode speed (64 new tokens, batch 1):

| Model | No cache | Cache | Speedup |
|---|---:|---:|---:|
| tiny (4L, 128d, 4 heads, 2 KV) | 0.151 s | 0.247 s | 0.61x |
| medium (8L, 512d, 8 heads, 2 KV) | 0.542 s | 0.315 s | 1.72x |

On the tiny model the cache is slower: per-step Python overhead and the growing
concatenation cost more than the FLOPs it saves. On the medium model it wins 1.72x. That is
the real trade: the cache buys compute with memory, and at small scale the overhead wins.
The trained GQA checkpoint showed the same: 0.405 s cached vs 0.146 s uncached (0.36x) for
120 tokens.

## Tokenizer

| Tokenizer | Vocab | Tokens for 1,115,394 chars | Chars/token |
|---|---:|---:|---:|
| Character-level (the training runs) | 65 | 1,115,394 | 1.000 |
| Byte-level BPE (`tokenizers`) | 1024 | 460,035 | 2.425 |
| Pure-Python BPE (toy, 20k-char slice) | 1024 | 6,502 | 3.076 |

The byte-level round trip is exact (`decode(encode(text)) == text`). BPE shortens the sequence
2.4x, which is 2.4x less attention work per character. Perplexity is per token, so across
tokenizers compare bits per character, never perplexity.

## A sample after 500 steps (GQA model, temperature 0.8, top-p 0.95)

```text
ROMEO:
O doth silly, and the best, your steed leaves,
And the king is the true far all stright
A have what for their and be mi
```

Not Shakespeare, but it has learned the character vocabulary, line breaks, speaker labels and
some word shapes. More steps and a bigger model improve it; the pipeline is what matters here.

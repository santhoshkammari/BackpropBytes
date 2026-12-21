# Rubric

100 points, plus up to 10 bonus for stretch work. Grade yourself honestly before someone
else does: each row has what "meets" looks like and what "exceeds" looks like.

```mermaid
pie title Where the points are
    "Correctness and tests" : 30
    "Training and evaluation" : 20
    "Efficiency: attention, GQA, KV cache" : 20
    "Serving" : 15
    "Write-up and honesty" : 15
```

## The rows

| # | Criterion | Points | Meets | Exceeds |
|---|---|---:|---|---|
| 1 | **Attention correctness** | 15 | causal mask is right; manual and SDPA paths agree; GQA/MQA shapes correct | you explain why the mask offset changes with a KV cache, and test it |
| 2 | **Tests** | 15 | the provided tests pass against your code | you add tests for the tokenizer, sampling and SSE endpoint |
| 3 | **Baseline and comparison** | 10 | LSTM trained and evaluated on the same split and budget | you also ablate block size or model width, one variable at a time |
| 4 | **Training run** | 10 | loss falls, best checkpoint saved with config and tokenizer, results JSON | the curve is explained (warmup, clipping, any spike) and seeds are reported |
| 5 | **Positions** | 5 | learned and RoPE both work, relative property tested | A/B table at a fixed budget with an interpretation |
| 6 | **KV cache** | 10 | cached logits match full forward; memory formula verified | measured decode speedup (or a measured explanation of why it is below 1 at this scale) and a GQA vs MQA memory table |
| 7 | **Attention benchmark** | 5 | SDPA is timed against the manual path at several lengths | you explain the gap with arithmetic intensity, not just "SDPA is faster" |
| 8 | **Decoding** | 5 | temperature, top-k, top-p; `top_k=1` equals greedy | you show how top-p changes the number of candidates per step |
| 9 | **Serving** | 15 | `/health` and streaming `/generate`; tokens arrive incrementally; KV cache used | concurrent requests, a timeout, and a client script that prints the stream |
| 10 | **Write-up** | 10 | half a page: what helped, what did not, what you would do next | every claim has a number from your own run |

## Automatic deductions

- **-20** training on the validation split, or tuning on the split you report as test.
- **-20** any invented number (a loss, a speedup, a parameter count that no run produced).
- **-15** copied code you cannot explain when asked.
- **-10** no reproducible command for a claimed result.
- **0 for a milestone** that "works" only in a notebook cell that was never rerun top to bottom.

## Bonus (max 10)

| Stretch | Bonus |
|---|---:|
| Byte-level BPE with a bits-per-char comparison | +3 |
| ViT on a small image set, same block | +3 |
| Mixture-of-experts FFN with top-2 routing | +2 |
| int8 quantization with measured size/speed | +2 |
| Speculative decoding | +3 |
| Paged KV cache | +3 |

## Grade bands

| Band | Points | Meaning |
|---|---:|---|
| Excellent | 90–100 | every milestone done, numbers measured, you can defend each design choice |
| Good | 75–89 | the core works; one or two sections thin |
| Pass | 60–74 | the model trains and serves, but the evidence is weak |
| Needs work | < 60 | something central is missing or unverified |

# Reference solution: a small language model, end to end

This is a worked answer to the [capstone brief](index.html), run at toy scale
so it finishes in about twenty seconds on a CPU. It is not what your submission should look
like in size. It is what it should look like in shape: every stage has code, a test, and a
measured number, and the numbers that are not flattering are still printed.

The run below uses 400 TinyStories, a 512-token BPE vocabulary, and a 106,816-parameter
GPT. Everything is PyTorch, CPU only. `solution/` holds the code, the tests, and the demo.

## Run it

```bash
cd solution
python -m pytest -q     # 36 passed
python demo.py          # 56 numbered rows, about 23 seconds
```

`demo.py` is the whole project in one file: it prints each section, and every number in
this page is copied from its output.

## The numbers

| Stage | What was measured | Value |
|---|---|---|
| Tokenizer | vocab, bytes per token on validation | 512, 2.284 |
| Pretraining | parameters, tokens seen | 106,816, 409,600 |
| Pretraining | train loss first -> last-20 mean | 6.253 -> 3.289 |
| Pretraining | validation loss, perplexity, bits per byte | 3.328, 27.9, 2.102 |
| Scaling | three sizes -> validation loss | 25,696 -> 4.165, 66,288 -> 3.942, 106,816 -> 3.792 |
| Scaling | fit, prediction at 214,320 params, actual, error | E=0.000, A=8.1, alpha=0.065, 3.636, 3.574, 1.7% |
| Retrieval | recall@5, TF-IDF vs hidden states | 1.00 vs 0.95 |
| Post-training | LoRA trainable / total | 1,792 / 108,608 (1.65%) |
| Post-training | SFT loss, train (fixed set) and held-out | 3.971 -> 3.580, 4.762 -> 4.494 |
| Post-training | DPO loss, held-out margin, held-out preference accuracy | 0.693 -> 0.003, -31.49 -> -30.47, 0.33 -> 0.33 |
| Compression | int8 packed weight bytes | 427,264 -> 77,824 |
| Compression | distillation loss, student perplexity | 230.5 -> 42.6, 518.4 -> 87.3 |
| Serving | cached vs recomputed, 96 tokens | 866 vs 1,357 tokens/s |
| Serving | batch of 4 vs sequential | 0.01 s vs 0.05 s |
| Serving | speculative exactness, acceptance, target forwards | yes, 0.12, 35 vs 25 |
| App | citation verified against the source span | yes |
| App | constrained JSON valid / unconstrained valid | yes / no |
| Evaluation | validation perplexity, 4-way continuation accuracy | 40.3, 0.20 (chance 0.25) |

## The model

<figure class="dg"><svg viewBox="0 0 600 250" role="img" aria-label="The TinyLM architecture and where the KV cache lives">
  <rect class="bx" x="200" y="8" width="200" height="30" rx="4"/>
  <text class="h" x="300" y="28" text-anchor="middle">token ids [B, T]</text>
  <rect class="bx" x="200" y="52" width="200" height="30" rx="4"/>
  <text class="h" x="300" y="72" text-anchor="middle">embedding, tied with the head</text>
  <rect class="bxa" x="170" y="100" width="260" height="82" rx="4"/>
  <text class="h" x="300" y="120" text-anchor="middle">block x N</text>
  <rect class="bx" x="190" y="130" width="110" height="26" rx="3"/>
  <text class="s" x="245" y="147" text-anchor="middle">RMSNorm + attention</text>
  <rect class="bx" x="310" y="130" width="100" height="26" rx="3"/>
  <text class="s" x="360" y="147" text-anchor="middle">RoPE, GQA</text>
  <text class="s" x="300" y="172" text-anchor="middle">residual, then RMSNorm + SwiGLU MLP</text>
  <rect class="bxo" x="440" y="116" width="130" height="52" rx="4"/>
  <text class="h" x="505" y="136" text-anchor="middle">KV cache</text>
  <text class="s" x="505" y="153" text-anchor="middle">one K, V per layer</text>
  <rect class="bx" x="200" y="200" width="200" height="30" rx="4"/>
  <text class="h" x="300" y="220" text-anchor="middle">final RMSNorm, lm head</text>
  <line class="ln" x1="300" y1="38" x2="300" y2="52"/>
  <line class="ln" x1="300" y1="82" x2="300" y2="100"/>
  <line class="ln" x1="300" y1="182" x2="300" y2="200"/>
  <line class="lo" x1="430" y1="142" x2="440" y2="142"/>
  <text class="s" x="100" y="245" text-anchor="middle">positions come from the caller, so padding and cached steps stay correct</text>
</svg>
<figcaption>The model is small but not simplified away: RMSNorm, RoPE, SwiGLU, grouped-query attention, tied embeddings, and a real KV cache.</figcaption></figure>

`tinylm/model.py` is a decoder-only transformer in about 160 lines. The choices are the ones
the part 09 architecture section argues for: pre-norm RMSNorm, rotary positions, SwiGLU
feed-forward, grouped-query attention (4 query heads over 2 KV heads), tied embeddings, and
a cache that stores the raw K and V before the query-head repeat. `n_params()` matches a
hand-written formula in `tests/test_model.py`, including the non-embedding count.

Two details are worth copying into your own project. Positions are passed in, not inferred:
that is what makes left-padded batches and cached decoding agree. And a query is always
allowed to attend to itself even when it is a padding token, which keeps a padded row from
softmaxing over all `-inf` and poisoning the cache with NaNs. The demo's `batched == one by
one` row is the proof that both details are right.

## Pretraining

The base model trains for 400 steps of 16 x 64 tokens, about five seconds. Loss falls from
6.25 to 3.29 and validation settles at 3.328 nats (perplexity 27.9, 2.102 bits per byte).
That is a real, if small, language model:

> `"Once upon a times were were were could. The little girl was very happy was very happy..."`

It is repetitive and ungrammatical at this size, and the page says so. The useful signal is
the BPB: 2.10 against 8 bits per raw byte means the model has learned a lot about English
for its size. The bits-per-byte conversion matters because it lets you compare a BPE model
with a character model fairly.

## Scaling

Three sizes are trained under the same 300-step budget, then a fourth is predicted and
measured:

| Parameters | Validation loss |
|---:|---:|
| 25,696 | 4.165 |
| 66,288 | 3.942 |
| 106,816 | 3.792 |
| 214,320 | predicted 3.636, measured 3.574 |

The fit is `L(N) = 0.000 + 8.1 * N^-0.065`. The 1.7 percent error is luckier than the method
deserves: with three points and three free parameters the curve passes exactly through the
training points, so the held-out size is the only real test, and one seed is not a study.
The irreducible-loss term came out at zero, which usually means the points are too close
together to identify it. A serious version trains more sizes, holds tokens per parameter
fixed, and repeats seeds.

## Retrieval

Forty validation stories become documents, and the first sentence of each is the query.
TF-IDF gets recall@5 of 1.00; mean-pooled hidden states from the trained base model get 0.95.
The lexical baseline wins, and that is the expected result at this scale: a 100k-parameter
model has not learned embeddings that beat exact word overlap. The milestone asks you to
say why, not to force the neural number to win. `tinylm/rag.py` also has the extractive
answerer: it retrieves, picks the best-overlapping sentence, and returns the character span.
The demo verifies that `text[start:end]` equals the quoted answer.

## Alignment

LoRA wraps the query and value projections: 1,792 trainable parameters out of 108,608
(1.65%). Supervised fine-tuning on programmatically generated instruction pairs cuts the
fixed-set loss from 3.971 to 3.580 and the held-out loss from 4.762 to 4.494. Then DPO runs
against a frozen copy:

- DPO loss: 0.693 -> 0.003 (it has memorized 12 pairs).
- Held-out implicit-reward margin: -31.49 -> -30.47.
- Held-out preference accuracy: 0.33 -> 0.33 on six pairs.

The honest reading: the preference signal moved in the right direction, and the held-out
accuracy did not move at all. A lower training loss is not alignment. `merge_lora` folds the
adapter back into plain `Linear` layers and a test checks the logits are unchanged.

## Compression

| Model | Params | Stored | Val ppl | Tokens/s |
|---|---:|---:|---:|---:|
| aligned fp32 | 106,816 | 417 KB | 40.3 | 503 |
| int8 weights | 106,816 | 76 KB | 40.3 | 990 |
| 40% pruned | 106,816 | 417 KB | 38.1 | 845 |
| distilled student | 66,288 | 259 KB | 87.3 | 1,535 |

Three honest notes. The int8 row is simulated: weights are quantized and immediately dequantized to fp32, so the 76 KB is the *packed* size, and the speed column is fp32 speed, not an int8 kernel. The pruned model scoring better than the original is regularization plus eval noise, not a free win. The student is three times better after distillation (518 -> 87) but nowhere near its teacher (40), because it is smaller and trained for 300 steps.

## Serving

The exactness checks all pass: cached generation equals recomputation, batched generation
equals one-by-one, and speculative decoding returns exactly the target's greedy sequence
with both a base-model draft and a distilled draft.

The performance numbers are the opposite of the usual claim:

- KV cache: 866 tokens/s, recomputation: 1,357 tokens/s. At 96 tokens on a 107k-parameter
  model, the per-step Python and small-op overhead is larger than the FLOPs the cache saves.
- Batch of 4: 0.01 s, four single runs: 0.05 s. Batching wins immediately.
- Speculative decoding: 12% acceptance with the base draft, 0% with the distilled draft,
  and 35 or 49 target forwards instead of 25. It loses until the draft predicts the target's
  argmax often enough.

That is what "measure it" means. Your project should report the crossover point where the
cache starts to win (longer contexts, bigger models), not assume it.

## App, structured output, evaluation

The grounded app answers a cloze question over the retrieved document, quotes the sentence,
and verifies the citation span. An unrelated query returns `None` instead of a guess. The
constrained decoder compiles the JSON schema to a character-level NFA and masks every token
that cannot extend it. The same aligned model produced valid JSON 1 out of 1 times when
constrained and 0 out of 1 when unconstrained; the unconstrained sample is
`"to gaaby was very happy..."`, which is not JSON.

The evaluation probes report what a small model can and cannot do: perplexity 40.3, a
four-way continuation task at 0.20 (chance is 0.25, so: no skill yet), two prompt-injection
patterns flagged, attention entropy `[0.46, 0.39]` (focused, not diffuse), and a logit lens
that reads out single characters because the model is tiny.

## The tests

| File | Proves |
|---|---|
| `test_tokenizer.py` | Unicode round trip, determinism, compression, save/load |
| `test_model.py` | Shapes, causality, KV-cache equivalence, padding safety, parameter count |
| `test_train_scaling.py` | Loss falls, checkpoints round trip, power-law recovery |
| `test_posttrain_compress.py` | LoRA size, merge exactness, SFT improvement, DPO math, quantization bound, pruning, distillation |
| `test_generate_app.py` | Greedy, batching, speculative exactness, RAG, JSON schema, eval helpers, safety |

## What this does not prove

This is a reference for mechanics, not a competitive model. A real submission needs the
full datasets, a bigger model and budget, several seeds, and a draft model that makes
speculative decoding actually win. It also needs what this toy run cannot give: a
multiple-choice score above chance, a DPO gain that survives held-out pairs, and a student
that closes more of the gap to its teacher. If your report shows these same weaknesses
honestly and explains them, you are doing the project right.

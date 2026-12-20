# 503 — Long context: RoPE scaling, YaRN and attention sinks

**Part:** Large Language Models > Architecture & Model Families > The converged decoder block
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

## 1. What "long context" actually costs

A longer window looks like a free upgrade until you count the bills.

- **Attention compute grows quadratically.** Every token compares with every earlier token, so doubling the context roughly quadruples the work per layer.
- **The KV cache grows linearly.** For every token and layer you keep a key and a value vector. H2O (arXiv:2306.14048) opens with exactly this: the KV cache "scales linearly with the sequence length and batch size".
- **Position encodings leave their training range.** RoPE was trained on positions 0..L; at 4L the rotations are ones the model never saw (Position Interpolation, arXiv:2306.15595).
- **Attention gets diluted.** Softmax has to spread mass over more candidates, and the entropy of the attention distribution rises with length (YaRN, arXiv:2309.00071).
- **Evaluation lies.** A model can keep a low loss at 128k while using only a small slice of the input (BABILong, arXiv:2406.10149; Base of RoPE, arXiv:2405.14591).

Concrete KV number: Llama 3 8B has 32 layers, 8 KV heads and head size 128. In fp16 that is `2 × 32 × 8 × 128 × 2 = 131,072` bytes per token, i.e. 128 KiB, so a 128k-token conversation holds about 16 GiB of KV cache before any weights. That is why long context is an inference-memory problem as much as a modeling problem.

## 2. RoPE in one screen

RoFormer (arXiv:2104.09864) rotates queries and keys in 2D pairs. For pair `i` of a `d`-dimensional head:

```
theta_i = base ^ (-2i / d)        base = 10,000 by default
q_m     = R(m * theta_i) q
k_n     = R(n * theta_i) k
```

`R(angle)` is a 2D rotation. The dot product then obeys

```
(R_m q)^T (R_n k) = q^T R_(n-m) k
```

so the score depends only on the relative distance `n-m`, not on the absolute positions (Base of RoPE, arXiv:2405.14591, eq. 3; YaRN §2.1).

Each pair is a clock hand. Its **wavelength** is

```
lambda_i = 2*pi / theta_i = 2*pi * base ^ (2i/d)
```

Small `i` → large `theta` → short wavelength → fast hand → local order. Large `i` → tiny `theta` → huge wavelength → slow hand → absolute position. The attention score is a sum of cosines of `(n-m) * theta_i`, one per hand.

<figure class="dg">
<svg viewBox="0 0 420 250" role="img" aria-label="A query vector at angle m times theta and a key vector at angle n times theta on a circle. The angle between them is delta equals (n minus m) times theta, and the dot product depends only on delta.">
<defs><marker id="r503aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r503ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One RoPE pair is a clock hand</text>
<circle class="gr" cx="110" cy="130" r="70"/>
<circle class="fm" cx="110" cy="130" r="3"/>
<path class="la" d="M110,130 L175.8,106.1" marker-end="url(#r503aa)"/>
<path class="lo" d="M110,130 L116.1,60.3" marker-end="url(#r503ab)"/>
<path class="ln" d="M147.6,116.3 A40,40 0 0 0 113.5,90.2"/>
<text class="s ac" x="182" y="102">q at m·θ</text>
<text class="s ok" x="122" y="52">k at n·θ</text>
<text class="s m" x="152" y="80">Δ = (n−m)·θ</text>
<text class="s m" x="20" y="226">score = q·k depends only on Δ</text>
<text class="s m" x="20" y="244">fast pair: θ big · slow pair: θ small</text>
</svg>
<figcaption>Rotating q by mθ and k by nθ leaves only the relative angle Δ, which is why RoPE is called a relative position encoding.</figcaption>
</figure>

RoFormer also proves the useful side effect: inter-token dependency decays as the distance grows, so far tokens interfere less.

## 3. Why extrapolation breaks

Trained on 4k tokens, a model has seen angles only up to `4000 * theta_i` per pair. Past that:

1. **Unseen angles.** Scores go out of distribution. Position Interpolation describes the failure as "catastrophically high attention scores that completely ruin the self-attention mechanism"; its theoretical bound for interpolation is at least ~600× smaller than for extrapolation.
2. **High-frequency aliasing.** Once `position > lambda_i`, the phase wraps. Two different positions can produce nearly the same rotation, so the fast hands stop being a unique address.
3. **Low-frequency dimensions are absolute.** In YaRN's words, a dimension whose wavelength exceeds the training length never completes a rotation, so it behaves as absolute position. Those dimensions are the first to break outside the window.
4. **A critical dimension exists.** Scaling Laws of RoPE-based Extrapolation (arXiv:2310.05209) frames extrapolation per dimension and shows that changing the base can help or hurt depending on tuning length; both smaller and larger bases improved extrapolation in their experiments.
5. **The base is a hard bound.** Base of RoPE (arXiv:2405.14591) derives an absolute lower bound on the base for a target context length. Below it, a model can keep a low perplexity but lose the ability to retrieve from long input: "superficial long-context ability".
6. **Loss is not the metric.** Same Task, More Tokens (arXiv:2402.14848) finds reasoning degrades at lengths far below the technical maximum, and that next-word-prediction loss correlates *negatively* with performance in their setup.

## 4. The scaling family

YaRN's notation is the cleanest way to compare methods. A change is a pair of maps: `g(m)` moves positions, `h(theta)` moves frequencies. The scale is `s = L' / L` (new length over trained length).

| Method | `g(m)` | `h(theta)` | Training | Core idea |
|---|---|---|---|---|
| Position Interpolation (PI) | `m/s` | `theta` | brief fine-tune | squeeze new positions into the old range |
| NTK-aware | `m` | base `b → b·s^(d/(d−2))` | optional | spread the stretch across dimensions |
| NTK-by-parts | `m` | ramp from `theta/s` to `theta` | fine-tune | treat fast and slow dimensions differently |
| YaRN | `m` | by-parts | fine-tune | by-parts + attention temperature |
| Dynamic NTK | `m` | base depends on current length | none | `s = max(1, l'/L)` at each forward pass |
| ABF (adjusted base) | `m` | fixed larger base | pretrain/continue | Code Llama 1M, Llama 3 500k |
| LongRoPE | per-dim factor | searched per dimension | fine-tune | non-uniform interpolation, progressive |
| Llama 3 rope type | `m` | piecewise per band | pretrain | low frequencies scaled, high kept |

**Position Interpolation** (arXiv:2306.15595) extends LLaMA to 32,768 with "minimal fine-tuning (within 1000 steps)". It linearly down-scales positions, which is exactly dividing every frequency by `s`.

**NTK-aware** scaling (bloc97, described in YaRN Appendix A.2) instead raises the base. Matching the slowest dimension's wavelength to PI gives

```
b'^(d−2)/d = s · b^(d−2)/d      =>      b' = b · s^(d/(d−2))
```

The effect is uneven by design: high-frequency dimensions barely move, low-frequency ones are compressed the most. The cost is that the best base has to be found empirically.

**NTK-by-parts** makes the choice explicit. For each dimension compute `r(d) = L / lambda_d`, the number of turns it makes in the training window. With `alpha = 1` and `beta = 32` for the Llama family:

- `r < alpha` (fast): do not interpolate.
- `r > beta` (slow): interpolate fully, to `theta/s`.
- in between: linearly blend, using the ramp `gamma(r) = (r−alpha)/(beta−alpha)`.

**YaRN** adds one more piece: a temperature on the attention logits,

```
softmax(q_m^T k_n / (t * sqrt(d)))
```

with `1/sqrt(t) = 0.1 ln(s) + 1` fitted on Llama and Llama 2. The reason is that attention entropy grows with context length; sharpening the distribution compensates. YaRN reports needing 10× fewer tokens and 2.5× fewer training steps than previous methods: 400 steps to extend Llama 2 to 64k, 200 more to reach 128k, on less than ~0.1% of pretraining data.

**Dynamic scaling** recomputes `s = max(1, l'/L)` from the current sequence length at every forward pass, so short inputs keep their original behaviour. Combined with YaRN it gives more than 2× extension without fine-tuning.

**ABF** simply trains with a bigger base: Code Llama used 1,000,000, Llama 3 uses 500,000 ("We increase the RoPE base frequency hyperparameter to 500,000", The Llama 3 Herd, arXiv:2407.21783). A larger base lengthens every wavelength, so slow dimensions get more room before they alias. Llama 3 then extended to 128K through staged long-context pretraining.

**LongRoPE** (arXiv:2402.13753) searches per-dimension interpolation factors instead of using one global factor, exploiting two kinds of non-uniformity. It reaches 2,048k tokens with about 1k fine-tuning steps at 256k, by extending progressively (256k first, then a second interpolation), and then readjusts at 8k to recover short-context quality. It gives an 8× extension even without fine-tuning.

**LongRoPE2** (arXiv:2502.20082) adds the hypothesis that high RoPE dimensions are under-trained, uses needle-driven perplexity with an evolutionary search for the rescaling, and mixes short and long training. It reports a 128K effective context on Llama 3 8B while preserving short-context performance.

**Llama 3-style scaling** (`llama3` in Hugging Face) is a piecewise frequency blend: low-frequency components are divided by the factor, high-frequency ones are kept, with a smooth transition controlled by `low_freq_factor` and `high_freq_factor` (HF RoPE docs).

<figure class="dg">
<svg viewBox="0 0 460 210" role="img" aria-label="A wavelength number line split at L, the trained context length. Wavelengths shorter than L complete many turns and carry relative position, so they are kept. Wavelengths longer than L never complete a turn and carry absolute position, so they are interpolated.">
<defs><marker id="r503ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Wavelength decides the treatment</text>
<path class="ln" d="M30,120 H430" marker-end="url(#r503ba)"/>
<path class="la" d="M220,56 V150"/>
<text class="s ac" x="220" y="46" text-anchor="middle">L = trained context</text>
<text class="s" x="120" y="92" text-anchor="middle">λ &lt; L</text>
<text class="s m" x="120" y="110" text-anchor="middle">many turns</text>
<text class="s m" x="120" y="128" text-anchor="middle">relative → keep</text>
<text class="s" x="330" y="92" text-anchor="middle">λ &gt; L</text>
<text class="s m" x="330" y="110" text-anchor="middle">never a full turn</text>
<text class="s m" x="330" y="128" text-anchor="middle">absolute → interpolate</text>
<path class="gr" d="M60,116 V124 M100,116 V124 M140,116 V124 M180,116 V124 M260,116 V124 M300,116 V124 M340,116 V124 M380,116 V124"/>
<text class="s m" x="60" y="142" text-anchor="middle">λ0</text>
<text class="s m" x="140" y="142" text-anchor="middle">λ2</text>
<text class="s m" x="260" y="142" text-anchor="middle">λ4</text>
<text class="s m" x="340" y="142" text-anchor="middle">λ6</text>
<text class="s m" x="30" y="182">short λ: local order · long λ: absolute position</text>
<text class="s m" x="30" y="200">by-parts: keep the left, interpolate the right</text>
</svg>
<figcaption>Each RoPE dimension has a wavelength. Dimensions that turn many times inside the trained window encode relative position; dimensions that never finish a turn encode absolute position and break first when the window grows.</figcaption>
</figure>

## 5. What the math is doing, in one picture

Think of each dimension as a clock.

- **PI** slows every clock by `s`. The fast clocks now stay in range, but two neighbouring tokens can land on the same phase, so local resolution is lost.
- **NTK-aware** speeds up only the slow clocks by raising the base, leaving fast clocks alone.
- **By-parts** states the rule per clock: fast untouched, slow slowed, middle blended.
- **YaRN** then sharpens the softmax to compensate for the extra candidates.

The practical summary: context extension is mostly about the slow dimensions, and the fast dimensions are what you must not damage.

## 6. Attention sinks

The attention softmax forces weights to sum to 1. A head with nothing relevant to attend to cannot emit zero; it must put the mass somewhere. The first token is visible to every later token and carries little semantic content, so it becomes the dump: an **attention sink** (StreamingLLM, arXiv:2309.17453).

Evidence collected from the papers:

- In Llama-2-7B at 4,096 tokens, attention on the first token often exceeds half of the total in most layers, except the two bottom layers (StreamingLLM, Appendix F).
- BERT shows the same pattern on its `[SEP]` token (StreamingLLM).
- A few activations can be ~100,000× larger than the rest, stay nearly constant across inputs, and act as bias terms that concentrate attention (Massive Activations, arXiv:2402.17762).
- The sink behaves like a key bias that stores non-informative score. Replacing softmax with sigmoid attention (no normalization) prevents sinks from emerging up to 1B parameters (When Attention Sink Emerges, arXiv:2410.10781).

Why it matters for streaming:

- Window attention evicts the first tokens. That removes a large part of the softmax denominator, and perplexity explodes once the sequence passes the cache size (StreamingLLM).
- Keeping **4 initial tokens** plus the recent window restores stable perplexity, with no fine-tuning, up to 4 million tokens and beyond; it is up to 22.2× faster than sliding-window recomputation.
- A dedicated learnable sink token during pretraining lets the model need only one sink later.

The same hazard applies to any KV-cache eviction policy: whatever you keep, the sink must survive, or the attention denominator changes under the model.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two stacked attention bars. With a relevant document, the sink gets 30 percent, the document 60 and the rest 10. When nothing is relevant, the sink gets 95 percent. Below, a streaming KV cache keeps four sink tokens plus a recent window and evicts the middle.">
<text class="h" x="20" y="22">Where the attention mass goes</text>
<text class="s" x="20" y="62">relevant doc</text>
<rect class="bxa" x="120" y="44" width="99" height="26"/>
<rect class="bxo" x="219" y="44" width="198" height="26"/>
<rect class="bx" x="417" y="44" width="33" height="26"/>
<text class="s ac" x="169" y="62" text-anchor="middle">sink 30%</text>
<text class="s ok" x="318" y="62" text-anchor="middle">doc 60%</text>
<text class="s" x="20" y="112">nothing relevant</text>
<rect class="bxa" x="120" y="94" width="314" height="26"/>
<rect class="bx" x="434" y="94" width="16" height="26"/>
<text class="s ac" x="277" y="112" text-anchor="middle">sink 95%</text>
<text class="s m" x="20" y="140">softmax must sum to 1 → the spare mass lands on token 1</text>
<text class="h" x="20" y="174">streaming KV cache</text>
<rect class="bxo" x="30" y="188" width="100" height="44"/>
<text class="s" x="80" y="215" text-anchor="middle">sinks 1–4</text>
<rect class="bx dash" x="130" y="188" width="150" height="44"/>
<text class="s m" x="205" y="215" text-anchor="middle">evicted middle</text>
<rect class="bxa" x="280" y="188" width="170" height="44"/>
<text class="s" x="365" y="215" text-anchor="middle">recent window</text>
<text class="s m" x="20" y="252">keep sinks + window: stable language modeling to 4M tokens</text>
<text class="s m" x="20" y="270">drop the sinks: denominator changes, perplexity explodes</text>
</svg>
<figcaption>Softmax has no zero option, so unused attention mass parks on the first token. StreamingLLM keeps four sink tokens plus a sliding window and stays stable over millions of tokens.</figcaption>
</figure>

## 7. Lost in the middle

Liu et al. (Lost in the Middle, arXiv:2307.03172, TACL) test multi-document QA and synthetic key-value retrieval while moving the relevant passage through the context. The result is a **U-shaped curve**: best when the answer is at the very start (primacy) or very end (recency), worst in the middle.

Key findings:

- It happens even for models explicitly built for long context, and for base models without instruction tuning.
- GPT-3.5-Turbo placed in the middle scored below its closed-book accuracy of 56.1% on multi-document QA.
- Adding more retrieved documents can hurt when the answer sits in the middle: more context is not automatically better context.
- The cause is not only imperfect retrieval. Found in the Middle (arXiv:2406.16008) links it to an intrinsic U-shaped attention bias that favours the edges regardless of relevance, and shows a calibration method that reduces it.

Practical responses: put the material that matters at the edges; reorder retrieved documents so the best ones are first or last; repeat the question before and after the context; and always evaluate the worst position, not the average.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Accuracy against the position of the relevant fact. The curve is U-shaped: high at the start, lowest in the middle, high again at the end. A dashed closed-book baseline shows the middle can fall below it.">
<text class="h" x="20" y="22">Position of the relevant fact</text>
<path class="gr" d="M50,40 V215 M50,215 H450"/>
<text class="s m" x="54" y="34">accuracy</text>
<path class="gr dash" d="M50,150 H450"/>
<text class="s m" x="446" y="144" text-anchor="end">closed-book</text>
<path class="la" d="M60,72 C150,205 230,208 440,84"/>
<circle class="fa" cx="60" cy="72" r="4"/>
<circle class="fa" cx="250" cy="207" r="4"/>
<circle class="fa" cx="440" cy="84" r="4"/>
<text class="s m" x="60" y="232" text-anchor="middle">start</text>
<text class="s m" x="250" y="232" text-anchor="middle">middle</text>
<text class="s m" x="440" y="232" text-anchor="middle">end</text>
<text class="s m" x="60" y="52">primacy</text>
<text class="s m" x="420" y="60" text-anchor="end">recency</text>
<text class="s m" x="60" y="254">even long-context models dip in the middle</text>
</svg>
<figcaption>Accuracy is highest when the answer is at the beginning or the end of the prompt and lowest in the middle, sometimes below the no-context baseline.</figcaption>
</figure>

## 8. How to test long-context quality

Use a ladder, from cheap and weak to expensive and meaningful.

**Rung 0 — perplexity.** Sliding-window perplexity (YaRN uses a stride of 256) is cheap and necessary, but a model can have good perplexity and fail retrieval (Base of RoPE; Same Task, More Tokens).

**Rung 1 — needle in a haystack.** Put one fact at depth `p` in a long distractor text and ask for it. Sweep `(context length × depth)` and report the worst cell, not the average. Modern NIAH harnesses support single-fact, multi-fact, UUID and UUID-chain tasks. NIAH is easy to saturate and easy to game.

**Rung 2 — RULER.** RULER (arXiv:2404.06654) has 13 tasks in 4 families: retrieval (including multi-needle variants), multi-hop tracing, aggregation, and question answering. It defines **effective context length** as the longest length that passes a fixed threshold, using Llama-2-7B's score at 4K. In its evaluation of 17 long-context models, almost all were near-perfect on vanilla NIAH, yet only half stayed above the threshold at 32K, despite claiming 32K or more.

**Rung 3 — real tasks.**

| Benchmark | Shape | What it catches |
|---|---|---|
| LongBench (arXiv:2308.14508) | 21 datasets, 6 categories, English + Chinese, avg 6,711 words | practical multi-task long-context ability |
| LongBench v2 (arXiv:2412.15204) | 503 multiple-choice, 8k–2M words, 6 categories | deep understanding and reasoning, not lookup |
| ∞Bench (arXiv:2402.13718) | average >100K tokens, English + Chinese | tasks where retrieving a few passages is not enough |
| BABILong (arXiv:2406.10149) | 20 reasoning tasks in a haystack | reasoning over scattered facts; models used only 10–20% of context |
| HELMET (arXiv:2410.02694) | 7 application categories, up to 128K, 59 models | NIAH does not predict downstream performance |

**A protocol that survives review:**

1. Count tokens with the model's own tokenizer, never characters.
2. Sweep at least four lengths, including one beyond the target.
3. Place the fact at 0, 25, 50, 75 and 100% depth, several seeds each.
4. Score with exact match or F1, and log every cell.
5. Define the pass threshold before seeing results.
6. Report **effective length** next to **claimed length**.
7. Include multi-hop, aggregation and "answer is absent" cases.
8. Measure memory and latency at the same lengths.
9. Re-run a short-context suite to catch regressions from extension.

## 9. The practical recipe

1. Decide the length you actually need. Many products are better off retrieving five chunks than stuffing 200k tokens.
2. Prefer a model already trained for the length (Llama 3 at 128K with base 500k) over a pure inference-time hack.
3. If you must extend, use YaRN with `factor = target / original`, fine-tune a few hundred steps on long data, and keep evaluating the short window.
4. At serving time set both the RoPE parameters and the maximum model length. In current vLLM:

```bash
vllm serve Qwen/Qwen3-0.6B \
  --hf-overrides '{"rope_parameters": {"factor": 4.0, "original_max_position_embeddings": 32768, "rope_theta": 1000000, "rope_type": "yarn"}}' \
  --max-model-len 131072
```

5. Keep sink tokens in any streaming or eviction setup.
6. Measure effective length with RULER-style tasks; never ship on NIAH alone.
7. If only a few facts matter, retrieve first and place the best chunks at the edges of the prompt.

## 10. Numbers to remember

| Number | Meaning |
|---|---|
| 10,000 | default RoPE base |
| 500,000 | Llama 3 RoPE base |
| 1,000,000 | Code Llama base (ABF) |
| < 1,000 | PI fine-tuning steps to reach 32k |
| 10× / 2.5× | YaRN savings in tokens / training steps |
| `0.1 ln(s) + 1` | YaRN's `1/sqrt(t)` attention scale |
| 4 | sink tokens that suffice in StreamingLLM |
| 22.2× | StreamingLLM speedup over sliding-window recompute |
| 4M | tokens with stable perplexity in StreamingLLM |
| 13 | RULER tasks |
| 21 | LongBench datasets |
| 59 | models studied in HELMET |
| 10–20% | context actually used by models on BABILong |
| 56.1% | GPT-3.5-Turbo closed-book accuracy, beaten by middle placement |

## 11. Sources

- RoFormer: Enhanced Transformer with Rotary Position Embedding — arXiv:2104.09864
- Extending Context Window of Large Language Models via Positional Interpolation — arXiv:2306.15595
- YaRN: Efficient Context Window Extension of Large Language Models — arXiv:2309.00071
- Efficient Streaming Language Models with Attention Sinks (StreamingLLM) — arXiv:2309.17453
- Lost in the Middle: How Language Models Use Long Contexts — arXiv:2307.03172
- RULER: What's the Real Context Size of Your Long-Context Language Models? — arXiv:2404.06654
- LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding — arXiv:2308.14508
- LongBench v2 — arXiv:2412.15204
- ∞Bench: Extending Long Context Evaluation Beyond 100K Tokens — arXiv:2402.13718
- BABILong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack — arXiv:2406.10149
- HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly — arXiv:2410.02694
- LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens — arXiv:2402.13753
- LongRoPE2: Near-Lossless LLM Context Window Scaling — arXiv:2502.20082
- Base of RoPE Bounds Context Length — arXiv:2405.14591
- Scaling Laws of RoPE-based Extrapolation — arXiv:2310.05209
- Round and Round We Go! What makes Rotary Positional Encodings useful? — arXiv:2410.06205
- The Llama 3 Herd of Models — arXiv:2407.21783
- Massive Activations in Large Language Models — arXiv:2402.17762
- When Attention Sink Emerges in Language Models: An Empirical View — arXiv:2410.10781
- Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization — arXiv:2406.16008
- Same Task, More Tokens: the Impact of Input Length on the Reasoning Performance of LLMs — arXiv:2402.14848
- Data Engineering for Scaling Language Models to 128K Context — arXiv:2402.10171
- Effective Long-Context Scaling of Foundation Models — arXiv:2309.16039
- H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models — arXiv:2306.14048
- SnapKV: LLM Knows What You are Looking for Before Generation — arXiv:2404.14469
- SelfExtend: LLM Maybe LongLM: Self-Extend LLM Context Window Without Tuning — arXiv:2401.01325
- Hugging Face Transformers, RoPE utilities and `rope_parameters` docs
- vLLM docs, "Context Extension" (docs/features/context_extension.md)
- Needle In A Haystack harness (gkamradt), README

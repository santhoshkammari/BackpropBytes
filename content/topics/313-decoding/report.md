# 313 — Decoding

**Part:** 08 NLP & Applications
**Section:** Generation and Machine Translation
**Status:** done
**Started:** 2026-12-22
**Method:** Read the primary papers → cross-check the numbers → point notes → draw the diagrams

## What we are looking at

A decoder-only language model does one thing: given a prefix, it returns one score (a logit) per vocabulary token. **Decoding** is everything after that: turning scores into a next token, appending it, and running the model again. The weights are the same at every step; the decoder decides whether the output is a greedy, repetitive loop or a varied sample.

This topic covers the loop and its standard knobs (temperature, top-k, top-p, repetition penalties), the bridge to inference work (beam search, KV cache, speculative decoding), and two cases where decoding has a job beyond fluency: **constrained generation** and **watermarking**.

## The Autoregressive Loop

- A causal LM defines a joint distribution by the chain rule: `p(x_1 .. x_n) = ∏ p(x_t | x_<t)`.
- One step: `z = model(x_<t)` with shape `(1, |V|)`, then `p = softmax(z)`, then pick `x_t`, append, repeat.
- **Greedy** decoding picks `argmax p`; **sampling** draws `x_t ~ p`.
- Training uses teacher forcing (the true prefix); inference feeds the model its own output. That mismatch is **exposure bias**, and it is why a model that scores well on next-token loss can still drift once it is talking to itself.
- The **KV cache** is the optimization that makes the loop affordable. At each layer the model stores the keys and values of every past token, so step `t` only computes `q, k, v` for the new token and attends over the cache. Without it every step would rerun the whole prefix: quadratic work per sequence.
- Cache memory is roughly `2 × layers × heads × d_head × context × batch` values, times the bytes per value. At long context and large batch this cache, not the weights, is what fills the GPU.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="One decoding step: a prefix goes through the model to logits, then softmax and the sampling knobs, then a token is sampled, appended to the prefix and fed back. The model box notes the KV cache.">
<defs><marker id="r313a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="26" y="22">One decoding step, repeated</text>
<rect class="bxa" x="26" y="44" width="70" height="40" rx="6"/>
<text class="s" x="61" y="69" text-anchor="middle">prefix</text>
<rect class="bx" x="108" y="44" width="80" height="40" rx="6"/>
<text class="s" x="148" y="63" text-anchor="middle">model</text>
<text class="s m" x="148" y="77" text-anchor="middle">KV cache</text>
<rect class="bx" x="200" y="44" width="70" height="40" rx="6"/>
<text class="s mono" x="235" y="69" text-anchor="middle">logits</text>
<rect class="bx" x="282" y="44" width="90" height="40" rx="6"/>
<text class="s" x="327" y="63" text-anchor="middle">softmax +</text>
<text class="s" x="327" y="77" text-anchor="middle">knobs</text>
<rect class="bxo" x="384" y="44" width="70" height="40" rx="6"/>
<text class="s" x="419" y="69" text-anchor="middle">sample</text>
<path class="ln" d="M96,64 H108" marker-end="url(#r313a)"/>
<path class="ln" d="M188,64 H200" marker-end="url(#r313a)"/>
<path class="ln" d="M270,64 H282" marker-end="url(#r313a)"/>
<path class="ln" d="M372,64 H384" marker-end="url(#r313a)"/>
<path class="ln" d="M419,84 V120" marker-end="url(#r313a)"/>
<rect class="bxo" x="384" y="120" width="70" height="36" rx="6"/>
<text class="s" x="419" y="143" text-anchor="middle">new token</text>
<path class="ln" d="M384,138 H148 V84" marker-end="url(#r313a)"/>
<text class="s m" x="266" y="160" text-anchor="middle">append and repeat</text>
<text class="s m" x="26" y="198">Each token is one forward pass. The cache holds past keys</text>
<text class="s m" x="26" y="216">and values, so the next step does not recompute them.</text>
<text class="s m" x="26" y="240">Cost per token grows with context length, not with its square.</text>
</svg>
<figcaption>The loop that defines autoregressive generation: predict one token, append it, feed the longer prefix back in.</figcaption>
</figure>

- Each step is **memory-bandwidth bound**: producing one token reads all the weights and the whole cache. That is why batching (many sequences share one weight read) and speculative decoding (verify several draft tokens in one pass) pay off. The serving side is covered by 09 LLMs › Inference & Serving (topics 341–346); KV cache, continuous batching and PagedAttention are the same loop at scale.
- vLLM's **PagedAttention** stores the cache in fixed-size blocks with a block table, like virtual memory paging, which removes fragmentation and lets sequences share blocks (Kwon et al., 2023, arXiv:2309.06180).

> **Cross-reference note.** The syllabus line `↪ see: 11 LLMs › decoding and inference` predates the current part list: part 11 is now *Retrieval, Search & Generative Models*. The live related material on this site is 06 Sequence Models › Decoding strategies (topic 240) and 09 Large Language Models › Inference & Serving (topics 341–346). Speculative decoding in particular is an inference-side decoder: a cheap draft model proposes γ tokens, the target model scores them in one pass, and the accepted prefix is provably distributed exactly like the target model's own samples (Leviathan et al., 2023, arXiv:2211.17192; 2×–3× speedup on T5-XXL).

## Temperature

Temperature rescales the logits before the softmax:

```
p_i = exp(z_i / T) / sum_j exp(z_j / T)
```

- `T = 1`: the model's own distribution.
- `T < 1`: sharper. Gaps between logits grow, the top token takes more mass.
- `T > 1`: flatter. Gaps shrink, low-probability tokens get a real chance.
- `T → 0`: the distribution becomes one-hot on the argmax, i.e. greedy decoding. `T → ∞`: uniform.
- Temperature **does not change the ranking** of tokens, only the gaps. It cannot make a token that was second become first.

Toy example, logits `[2, 1, 0]` for tokens A, B, C:

| token | T = 0.5 | T = 1 | T = 2 |
|---|---|---|---|
| A (2) | 0.867 | 0.665 | 0.506 |
| B (1) | 0.117 | 0.245 | 0.307 |
| C (0) | 0.016 | 0.090 | 0.186 |

At `T = 0.5` A has 87% of the mass; at `T = 2` it has barely half and C grows from 1.6% to 18.6%.

<figure class="dg">
<svg viewBox="0 0 480 265" role="img" aria-label="Grouped bars for five tokens with logits 3, 2, 1, 0, minus 1 at temperatures 0.5, 1 and 2. Low temperature concentrates mass on the first token; high temperature spreads it out.">
<text class="h" x="20" y="22">Temperature reshapes the same logits</text>
<rect class="fa" x="20" y="36" width="12" height="12"/><text class="s" x="38" y="47">T = 0.5</text>
<rect class="fo" x="120" y="36" width="12" height="12"/><text class="s" x="138" y="47">T = 1</text>
<rect class="fm" x="200" y="36" width="12" height="12"/><text class="s" x="218" y="47">T = 2</text>
<path class="gr" d="M50,210 H450"/>
<path class="gr" d="M50,70 V210"/>
<text class="s m" x="42" y="214" text-anchor="end">0</text>
<text class="s m" x="42" y="144" text-anchor="end">0.5</text>
<text class="s m" x="42" y="74" text-anchor="end">1.0</text>
<rect class="fa" x="67" y="89" width="14" height="121"/>
<rect class="fo" x="83" y="121" width="14" height="89"/>
<rect class="fm" x="99" y="150" width="14" height="60"/>
<rect class="fa" x="137" y="194" width="14" height="16"/>
<rect class="fo" x="153" y="177" width="14" height="33"/>
<rect class="fm" x="169" y="174" width="14" height="36"/>
<rect class="fa" x="207" y="208" width="14" height="2"/>
<rect class="fo" x="223" y="198" width="14" height="12"/>
<rect class="fm" x="239" y="188" width="14" height="22"/>
<rect class="fa" x="277" y="210" width="14" height="1"/>
<rect class="fo" x="293" y="206" width="14" height="4"/>
<rect class="fm" x="309" y="197" width="14" height="13"/>
<rect class="fa" x="347" y="210" width="14" height="1"/>
<rect class="fo" x="363" y="208" width="14" height="2"/>
<rect class="fm" x="379" y="202" width="14" height="8"/>
<text class="s mono m" x="90" y="232" text-anchor="middle">A</text>
<text class="s mono m" x="160" y="232" text-anchor="middle">B</text>
<text class="s mono m" x="230" y="232" text-anchor="middle">C</text>
<text class="s mono m" x="300" y="232" text-anchor="middle">D</text>
<text class="s mono m" x="370" y="232" text-anchor="middle">E</text>
<text class="s m" x="20" y="256">logits: 3, 2, 1, 0, −1</text>
</svg>
<figcaption>Same logits, three temperatures: low T concentrates mass on A, high T spreads it across the tail.</figcaption>
</figure>

- Defaults: OpenAI's `temperature` is 0–2 with default 1; Hugging Face `GenerationConfig` defaults to 1.0; vLLM `SamplingParams` defaults to 1.0. Many APIs treat `temperature = 0` as greedy.
- Practical advice: change temperature **or** top-p, not both at once, or you are tuning two knobs that interact (see below).

## Top-K

Top-k keeps the `k` tokens with the highest scores, sets the rest to zero, and renormalizes:

```
V(k) = the k tokens with the largest p_i
p'_i = p_i / sum_{j in V(k)} p_j   for i in V(k), else 0
```

- `k = 1` is greedy. `k = |V|` is plain sampling.
- Fan et al. (2018, arXiv:1805.04833) popularized it for story generation with `k = 10`.
- The weakness is that `k` is fixed while the distribution is not. On a peaked step, `k = 50` drags in 49 nearly impossible tokens; on a flat step, 50 tokens may cut off real mass. Holtzman et al. (2020) made exactly this argument in *The Curious Case of Neural Text Degeneration* (arXiv:1904.09751).
- Defaults: Hugging Face uses `top_k = 50`; vLLM uses `top_k = 0`, which means **disabled** (keep the whole vocabulary); OpenAI's API does not expose `top_k`.

## Top-P (Nucleus Sampling)

Top-p keeps the smallest set of tokens whose cumulative probability reaches `p`, then renormalizes:

```
V(p) = the smallest set such that sum_{i in V(p)} p_i >= p
```

This is Holtzman et al.'s **nucleus sampling** (arXiv:1904.09751, Eq. 2). It adapts the cutoff to the shape of the distribution: a few tokens when the model is confident, many when it is uncertain.

- `p = 1` is a no-op; `p = 0.9`–`0.95` is the common range. The paper's examples use `p = 0.95`.
- Worked example, sorted probabilities `[0.35, 0.25, 0.18, 0.10, 0.07, 0.05]`:
  - cumulative: `0.35, 0.60, 0.78, 0.88, 0.95, 1.00`.
  - `p = 0.8` keeps 4 tokens (mass 0.88); `p = 0.9` also keeps 4; `p = 0.95` keeps 5.
  - top-k with `k = 3` keeps 3 tokens (mass 0.78).
- Top-p is **not** invariant to temperature: temperature changes the probabilities, so it changes where the cumulative cutoff falls. Top-k is invariant to temperature because it only depends on the ranking.
- Variants worth knowing:
  - **Typical sampling** (Meister et al., 2022, arXiv:2202.00666): keep tokens whose information content `−log p` is close to the model's conditional entropy `H`, rather than the most probable ones. It targets the "typical set" of the distribution and is argued to be more human-like.
  - **min-p**: keep tokens with `p_i >= min_p × max p`, a relative floor. vLLM supports it (`min_p`, default 0). It adapts even more aggressively than top-p when the top token dominates.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The same sorted distribution under two rules. Top-k with k=3 keeps the first three bars, mass 0.78. Top-p with p=0.8 keeps the first four bars, mass 0.88, because the fourth bar is needed to reach 0.8.">
<text class="h" x="20" y="22">top-k, k = 3: a fixed count</text>
<path class="gr" d="M50,118 H450"/>
<rect class="fa" x="58" y="48" width="44" height="70"/>
<rect class="fa" x="118" y="68" width="44" height="50"/>
<rect class="fa" x="178" y="82" width="44" height="36"/>
<rect class="fm" x="238" y="98" width="44" height="20"/>
<rect class="fm" x="298" y="104" width="44" height="14"/>
<rect class="fm" x="358" y="108" width="44" height="10"/>
<path class="ln dash" d="M231,40 V118"/>
<text class="s m" x="231" y="34" text-anchor="middle">cut here</text>
<text class="s mono m" x="80" y="42" text-anchor="middle">.35</text>
<text class="s mono m" x="140" y="62" text-anchor="middle">.60</text>
<text class="s mono m" x="200" y="76" text-anchor="middle">.78</text>
<text class="s mono m" x="260" y="92" text-anchor="middle">.88</text>
<text class="s mono m" x="320" y="98" text-anchor="middle">.95</text>
<text class="s mono m" x="380" y="102" text-anchor="middle">1.0</text>
<text class="s mono m" x="80" y="138" text-anchor="middle">A</text>
<text class="s mono m" x="140" y="138" text-anchor="middle">B</text>
<text class="s mono m" x="200" y="138" text-anchor="middle">C</text>
<text class="s mono m" x="260" y="138" text-anchor="middle">D</text>
<text class="s mono m" x="320" y="138" text-anchor="middle">E</text>
<text class="s mono m" x="380" y="138" text-anchor="middle">F</text>
<text class="s ok" x="450" y="138" text-anchor="end">kept mass 0.78</text>
<text class="h" x="20" y="172">top-p, p = 0.8: the smallest set that reaches p</text>
<path class="gr" d="M50,266 H450"/>
<rect class="fa" x="58" y="196" width="44" height="70"/>
<rect class="fa" x="118" y="216" width="44" height="50"/>
<rect class="fa" x="178" y="230" width="44" height="36"/>
<rect class="fa" x="238" y="246" width="44" height="20"/>
<rect class="fm" x="298" y="252" width="44" height="14"/>
<rect class="fm" x="358" y="256" width="44" height="10"/>
<path class="ln dash" d="M291,190 V266"/>
<text class="s m" x="291" y="184" text-anchor="middle">cut here</text>
<text class="s mono m" x="80" y="190" text-anchor="middle">.35</text>
<text class="s mono m" x="140" y="210" text-anchor="middle">.60</text>
<text class="s mono m" x="200" y="224" text-anchor="middle">.78</text>
<text class="s mono m" x="260" y="240" text-anchor="middle">.88</text>
<text class="s mono m" x="320" y="246" text-anchor="middle">.95</text>
<text class="s mono m" x="380" y="250" text-anchor="middle">1.0</text>
<text class="s mono m" x="80" y="286" text-anchor="middle">A</text>
<text class="s mono m" x="140" y="286" text-anchor="middle">B</text>
<text class="s mono m" x="200" y="286" text-anchor="middle">C</text>
<text class="s mono m" x="260" y="286" text-anchor="middle">D</text>
<text class="s mono m" x="320" y="286" text-anchor="middle">E</text>
<text class="s mono m" x="380" y="286" text-anchor="middle">F</text>
<text class="s ok" x="450" y="286" text-anchor="end">kept mass 0.88</text>
</svg>
<figcaption>Top-k keeps a fixed number of tokens; top-p keeps however many are needed to cover p, so the count moves with the distribution.</figcaption>
</figure>

## Repetition Penalties

The model has no memory of "I already said this"; the decoder can add one. These are logit processors applied before softmax/sampling.

- **CTRL's penalized sampling** (Keskar et al., 2019, arXiv:1909.05858): for tokens already in the generated set `g`, divide the logit by `θ` before temperature:
  ```
  p_i ∝ exp( z_i / (T · θ) )  if i in g,  else exp( z_i / T )
  ```
  with `θ ≈ 1.2`. This is the ancestor of the modern `repetition_penalty`.
- **Hugging Face `repetition_penalty`** (default 1.0): for seen tokens, `z > 0 → z / θ`, `z < 0 → z · θ`. Both branches pull the logit toward zero, which is why a negative logit becomes *more* negative.
- **Frequency penalty** (OpenAI, range −2..2): `z_i ← z_i − α · count_i`. **Presence penalty**: `z_i ← z_i − α · [count_i > 0]`. Positive values discourage repeats; negative values encourage them.
- **`no_repeat_ngram_size`**: a hard block on any n-gram already generated. Blunt but effective; can break code and legal text that legitimately repeats.
- **DRY** (Weidmann et al., 2026, arXiv:2608.22761): penalize a candidate only when it would extend the current suffix into an exact continuation of a span seen earlier in the context. Sequence breakers protect chat templates and formatting. The paper reports a 47% reduction in suffix-extension rate, roughly half the loop rate on AWQ-quantized 70B and 120B models while preserving MT-Bench, MMLU and GSM8K, and it is now in llama.cpp, ExLlamaV2 and text-generation-webui.
- **Contrastive search** (Su et al., 2022, arXiv:2202.06417) is a deterministic alternative: score `(1 − α) · p(v | x_<t) − α · max_j cos(h_v, h_xj)` with `α = 0.6`, i.e. subtract similarity to the context. **Unlikelihood training** (Welleck et al., 2019, arXiv:1908.04319) attacks the same problem at training time instead of sampling time.

Worked example with `θ = 1.2` on logits `the = 2.0` (seen), `cat = 1.2` (seen), `sat = 0.8` (new):

| token | before | after | p before | p after |
|---|---|---|---|---|
| the | 2.00 | 1.67 | 0.571 | 0.517 |
| cat | 1.20 | 1.00 | 0.257 | 0.265 |
| sat | 0.80 | 0.80 | 0.172 | 0.217 |

The repeated top token loses mass; the others gain. A negative seen logit, say `dog = −1.0`, becomes `−1.2`.

Gotchas: the penalty hits *all* repeats, including names, numbers, code delimiters and quoted text; a strong frequency penalty can make the model avoid a correct repeated answer. And the order of processors is implementation-defined: temperature before truncation and temperature after truncation are different distributions, so "same parameters" across APIs does not guarantee the same sampler.

## Beam Search and the Inference Bridge

- Beam search keeps the `B` highest-scoring prefixes. Score is the sum of log-probabilities; at each step expand each beam over the vocabulary, then keep the best `B`. `B = 1` is greedy.
- The sum of log-probs favors short sequences, so it needs **length normalization**. GNMT (Wu et al., 2016, arXiv:1609.08144) uses `LP(Y) = (5 + |Y|)^α / (5 + 1)^α` with `α = 0.2`, plus a coverage penalty `β = 0.2` that rewards attending to the whole source. Earlier they used plain `length^α` with `α ≈ 0.6–0.7`.
- Beam search returns a high-likelihood sequence, not a sample. It is the right default for translation, speech and other tasks with a narrow correct answer; for open-ended writing it tends to produce bland or repetitive text, which is why sampling took over.
- The inference-side decoder: **speculative decoding** proposes with a small model and verifies with the big one, preserving the big model's distribution exactly (Leviathan et al., 2023, arXiv:2211.17192). It is the same autoregressive loop with several positions of work per pass.
- On this site, go deeper with 06 Sequence Models › Decoding strategies (topic 240) and 09 Large Language Models › Inference & Serving (topics 341–346).

## Constrained Generation and Structured Output

The idea: at each step, set the logits of tokens that would violate a constraint to `−∞` (or a large negative number) before softmax. The model still ranks the legal options; it just cannot pick an illegal one.

- **Grammar as a state machine.** A regular expression or JSON schema compiles to a finite-state machine (FSM) over characters. Because the model emits *tokens*, the FSM is lifted to a token-level FSM: a state is "where the character automaton can be after this token", and each transition consumes one whole token.
- **Outlines** (Willard & Louf, 2023, arXiv:2307.09702) builds that FSM, precomputes an index from each state to the set of allowed token ids, and masks everything else at each step. The same trick works for context-free grammars with an index over the vocabulary. Generation cost stays close to unconstrained decoding because the mask lookup is O(1)-ish per step instead of scanning the vocabulary against the grammar.
- **XGrammar** (Dong et al., 2024, arXiv:2411.15100) splits the vocabulary into **context-independent** tokens (their validity depends only on the automaton state, so they can be precomputed and cached) and **context-dependent** tokens (their validity depends on the stack, e.g. nested JSON or parentheses). A persistent stack makes the second class cheap. The paper reports up to 100× speedup over existing solutions and near-zero end-to-end overhead when co-designed with the serving engine.
- **llama.cpp** ships GBNF grammars for the same purpose; OpenAI's Chat Completions API supports JSON-schema structured outputs; vLLM exposes `StructuredOutputsParams` (JSON, regex, choice, grammar, structural tag).
- **Lexical constraints** are the older cousin: force a phrase or a set of phrases to appear. Grid beam search (Hokamp & Liu, 2017, arXiv:1704.07138) tracks how many constraints each beam has covered; NeuroLogic (Lu et al., 2021, arXiv:2010.12884) handles predicate-logic constraints with beam-search-equivalent runtime.

<figure class="dg">
<svg viewBox="0 0 480 275" role="img" aria-label="The model produces logits, a grammar state masks invalid tokens, and only allowed tokens are sampled. At one JSON grammar state the quote and closing brace are allowed while a letter, a digit and a comma are masked to minus infinity.">
<defs><marker id="r313d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="90" height="40" rx="6"/>
<text class="s" x="65" y="55" text-anchor="middle">model</text>
<rect class="bx" x="140" y="30" width="80" height="40" rx="6"/>
<text class="s mono" x="180" y="55" text-anchor="middle">logits</text>
<rect class="bxa" x="250" y="30" width="90" height="40" rx="6"/>
<text class="s" x="295" y="55" text-anchor="middle">mask</text>
<rect class="bxo" x="370" y="30" width="90" height="40" rx="6"/>
<text class="s" x="415" y="55" text-anchor="middle">sample</text>
<path class="ln" d="M110,50 H140" marker-end="url(#r313d)"/>
<path class="ln" d="M220,50 H250" marker-end="url(#r313d)"/>
<path class="ln" d="M340,50 H370" marker-end="url(#r313d)"/>
<rect class="bx" x="230" y="120" width="130" height="44" rx="6"/>
<text class="s" x="295" y="146" text-anchor="middle">grammar state 7</text>
<path class="ln" d="M295,120 V70" marker-end="url(#r313d)"/>
<text class="s m" x="20" y="200">next-token candidates at that state:</text>
<rect class="bxo" x="20" y="212" width="70" height="34" rx="4"/>
<text class="s mono" x="55" y="234" text-anchor="middle">"</text>
<rect class="bxo" x="110" y="212" width="70" height="34" rx="4"/>
<text class="s mono" x="145" y="234" text-anchor="middle">}</text>
<rect class="bxw dash" x="200" y="212" width="70" height="34" rx="4"/>
<text class="s mono wa" x="235" y="234" text-anchor="middle">a</text>
<rect class="bxw dash" x="290" y="212" width="70" height="34" rx="4"/>
<text class="s mono wa" x="325" y="234" text-anchor="middle">1</text>
<rect class="bxw dash" x="380" y="212" width="70" height="34" rx="4"/>
<text class="s mono wa" x="415" y="234" text-anchor="middle">,</text>
<text class="s ok" x="55" y="264" text-anchor="middle">allowed</text>
<text class="s ok" x="145" y="264" text-anchor="middle">allowed</text>
<text class="s wa" x="235" y="264" text-anchor="middle">−inf</text>
<text class="s wa" x="325" y="264" text-anchor="middle">−inf</text>
<text class="s wa" x="415" y="264" text-anchor="middle">−inf</text>
</svg>
<figcaption>Masking is filtering: the grammar state decides which token logits survive, and the sampler only sees the legal ones.</figcaption>
</figure>

Two cautions, both well documented:

1. **Masking is not conditioning.** Naive masking samples from `p` restricted to legal *next tokens*, but the distribution you want is `p(y | y ∈ L)` over whole strings. Those differ because a legal prefix can have almost no legal completions, so the mask over-samples strings whose prefixes are allowed but whose futures are unlikely. Park et al. (2024, arXiv:2405.21047) call this out and propose ASAp to sample from the grammar-constrained distribution.
2. **Format restrictions can hurt reasoning.** Tam et al. (2024, arXiv:2408.02442) find a significant drop in reasoning accuracy when outputs must be JSON, and stricter formats degrade more. Constrained decoding is best for extraction, tool calls and data fields; for reasoning, let the model think in free text and constrain only the final answer.

## Watermarking Generated Text

A watermark biases generation with a secret key so a detector can later say "this text came from the keyed model" with a statistical guarantee. It is not a provenance system: it detects the key, not the author.

**Kirchenbauer et al. (2023, arXiv:2301.10226)** — the green-list watermark:

- Before step `t`, hash the previous token (or a window of them) together with a secret key, seed a PRNG, and shuffle the vocabulary. The first `γ` fraction becomes the **green list** `G`; the rest is red.
- Add `δ` to the logits of green tokens, then sample normally. `γ` is the green fraction and `δ` the boost; the paper uses `γ = 0.25` or `0.5` and `δ = 2`.
- Detection: count green tokens `|s|_G` among `T` generated tokens. Under the null (human text) each token is green with probability `γ`, so
  ```
  z = (|s|_G − γT) / sqrt(T γ (1 − γ))
  ```
  and the one-sided p-value comes from the normal tail. `z > 4` corresponds to `p ≈ 3e-5`, their working threshold. Example: `T = 100`, `γ = 0.25` (expect 25 green), observed 45 → `z = 20 / 4.33 ≈ 4.6`, `p < 1e-5`.
- The watermark is **biased**: it changes the token distribution, which is why later work pursued distortion-free schemes.

<figure class="dg">
<svg viewBox="0 0 480 285" role="img" aria-label="Watermarking: the last token and a secret key are hashed to pick a green list of a fraction gamma of the vocabulary, green logits get a boost, and detection counts green tokens with a z-test. The vocabulary strip has 16 cells, 4 of them green.">
<defs><marker id="r313e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="80" height="36" rx="6"/>
<text class="s" x="60" y="53" text-anchor="middle">last token</text>
<rect class="bx" x="120" y="30" width="90" height="36" rx="6"/>
<text class="s" x="165" y="53" text-anchor="middle">hash + key</text>
<rect class="bxo" x="230" y="30" width="100" height="36" rx="6"/>
<text class="s" x="280" y="53" text-anchor="middle">green list γ</text>
<rect class="bxa" x="350" y="30" width="110" height="36" rx="6"/>
<text class="s" x="405" y="53" text-anchor="middle">sample (+δ green)</text>
<path class="ln" d="M100,48 H120" marker-end="url(#r313e)"/>
<path class="ln" d="M210,48 H230" marker-end="url(#r313e)"/>
<path class="ln" d="M330,48 H350" marker-end="url(#r313e)"/>
<text class="s m" x="20" y="92">vocabulary split: green fraction γ = 0.25</text>
<rect class="bx" x="33" y="100" width="24" height="24"/>
<rect class="bx" x="59" y="100" width="24" height="24"/>
<rect class="bxo" x="85" y="100" width="24" height="24"/>
<rect class="bx" x="111" y="100" width="24" height="24"/>
<rect class="bx" x="137" y="100" width="24" height="24"/>
<rect class="bx" x="163" y="100" width="24" height="24"/>
<rect class="bx" x="189" y="100" width="24" height="24"/>
<rect class="bxo" x="215" y="100" width="24" height="24"/>
<rect class="bx" x="241" y="100" width="24" height="24"/>
<rect class="bx" x="267" y="100" width="24" height="24"/>
<rect class="bx" x="293" y="100" width="24" height="24"/>
<rect class="bxo" x="319" y="100" width="24" height="24"/>
<rect class="bx" x="345" y="100" width="24" height="24"/>
<rect class="bx" x="371" y="100" width="24" height="24"/>
<rect class="bxo" x="397" y="100" width="24" height="24"/>
<rect class="bx" x="423" y="100" width="24" height="24"/>
<text class="s m" x="20" y="152">detect: count green tokens |s|G among T tokens</text>
<text class="s mono" x="20" y="176">z = (|s|G − γT) / sqrt(T γ (1 − γ))</text>
<text class="s ok" x="20" y="200">z &gt; 4  →  p ≈ 3e-5</text>
<path class="gr" d="M40,250 H440"/>
<path class="ln" d="M200,240 V260"/>
<path class="ln" d="M340,240 V260"/>
<text class="s m" x="200" y="234" text-anchor="middle">expected γT</text>
<text class="s m" x="340" y="234" text-anchor="middle">z = 4</text>
<circle class="fo" cx="390" cy="250" r="5"/>
<text class="s ok" x="390" y="272" text-anchor="middle">observed</text>
</svg>
<figcaption>The key decides the green list each step; detection is a one-sided z-test on how many green tokens appeared.</figcaption>
</figure>

- **Distortion-free watermarks** (Kuditipudi et al., 2024, arXiv:2307.15593): give each position a key-derived random number and invert the CDF, so the output distribution is unchanged. Detection aligns the text with the key's random sequence and scores the alignment, which also works without the original text and survives substantial edits.
- **SynthID-Text** (Dathathri et al., 2024, *Nature* 634, 818–823): tournament sampling. A hash of a context window (H = 4 tokens) produces g-values for the next token; m = 30 tournament layers pick a winner. It can be configured to be distortion-free, and Google reports human evaluations over roughly 20 million Gemini responses with no quality loss and 0.57% latency overhead.
- **Attacks**: paraphrasing is the main one. Kirchenbauer et al. (2023, arXiv:2306.04634) show machine paraphrase removes most of the signal, human paraphrase dilutes it, and mixing watermarked text with human text weakens detection. Translation, editing and code transformation also attack it.
- Watermarks are a statistical signal with a false-positive rate you choose; they are not proof of authorship and they do not survive arbitrary rewriting.

## Evaluating Open-Ended Generation

Short version, because this is its own syllabus sibling:

- Perplexity and likelihood reward the model's own distribution, not human-likeness. A model can be confident and still write repetitive or generic text.
- Human evaluation is the gold standard but slow, expensive and noisy.
- **MAUVE** (Pillutla et al., 2021, arXiv:2102.01454) compares the model and human text distributions on a divergence frontier and returns a scalar; it correlates with human judgments better than earlier proxies.
- LLM-as-judge is the scalable modern option, with known biases (length, position, self-preference). Contamination and prompt sensitivity are still unsolved.

## Defaults in the Wild

| knob | OpenAI Chat Completions | Hugging Face `GenerationConfig` | vLLM `SamplingParams` |
|---|---|---|---|
| temperature | 0–2, default 1 | 1.0 | 1.0 |
| top_p | default 1 | 1.0 | 1.0 |
| top_k | not exposed | 50 | 0 = disabled |
| repetition_penalty | not exposed | 1.0 | 1.0 |
| frequency / presence penalty | −2..2, default 0 | n/a | 0.0 / 0.0 |
| min_p | not exposed | n/a | 0.0 |
| notes | `logit_bias`, `seed`, JSON-schema structured outputs | sampling only when `do_sample=True`; else greedy | `temperature=0` → greedy |

Sources: OpenAI Chat Completions API reference, Hugging Face generation docs, vLLM `SamplingParams`.

## Sources

- Holtzman et al., *The Curious Case of Neural Text Degeneration*, ICLR 2020 — https://arxiv.org/abs/1904.09751
- Fan et al., *Hierarchical Neural Story Generation*, ACL 2018 — https://arxiv.org/abs/1805.04833
- Keskar et al., *CTRL: A Conditional Transformer Language Model for Controllable Generation*, 2019 — https://arxiv.org/abs/1909.05858
- Meister et al., *Locally Typical Sampling*, TACL 2022 — https://arxiv.org/abs/2202.00666
- Su et al., *A Contrastive Framework for Neural Text Generation*, NeurIPS 2022 — https://arxiv.org/abs/2202.06417
- Welleck et al., *Don't Say That! Making Inconsistent Dialogue Unlikely with Unlikelihood Training*, ACL 2019 — https://arxiv.org/abs/1908.04319
- Weidmann et al., *Don't Repeat Yourself: Stopping Verbatim Loops at Sampling Time*, 2026 — https://arxiv.org/abs/2608.22761
- Wu et al., *Google's Neural Machine Translation System*, 2016 — https://arxiv.org/abs/1609.08144
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023 — https://arxiv.org/abs/2309.06180
- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023 — https://arxiv.org/abs/2211.17192
- Willard & Louf, *Efficient Guided Generation for Large Language Models*, 2023 — https://arxiv.org/abs/2307.09702
- Dong et al., *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models*, 2024 — https://arxiv.org/abs/2411.15100
- Hokamp & Liu, *Lexically Constrained Decoding for Sequence Generation Using Grid Beam Search*, ACL 2017 — https://arxiv.org/abs/1704.07138
- Lu et al., *NeuroLogic Decoding*, NAACL 2021 — https://arxiv.org/abs/2010.12884
- Park et al., *Grammar-Aligned Decoding*, NeurIPS 2024 — https://arxiv.org/abs/2405.21047
- Tam et al., *Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models*, 2024 — https://arxiv.org/abs/2408.02442
- Kirchenbauer et al., *A Watermark for Large Language Models*, ICML 2023 — https://arxiv.org/abs/2301.10226
- Kirchenbauer et al., *On the Reliability of Watermarks for Large Language Models*, 2023 — https://arxiv.org/abs/2306.04634
- Kuditipudi et al., *Robust Distortion-free Watermarks for Language Models*, TMLR 2024 — https://arxiv.org/abs/2307.15593
- Dathathri et al., *Scalable watermarking for identifying large language model outputs*, Nature 634, 818–823, 2024 — https://www.nature.com/articles/s41586-024-08025-4
- Pillutla et al., *MAUVE: Measuring the Gap Between Neural Text and Human Text using Divergence Frontiers*, NeurIPS 2021 — https://arxiv.org/abs/2102.01454
- OpenAI, Chat Completions API reference — https://platform.openai.com/docs/api-reference/chat/create
- Hugging Face, Generation / `GenerationConfig` docs — https://huggingface.co/docs/transformers/main/en/main_classes/text_generation
- vLLM, `SamplingParams` docs — https://docs.vllm.ai/en/latest/api/vllm/sampling_params.html
- llama.cpp, GBNF grammar docs — https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md

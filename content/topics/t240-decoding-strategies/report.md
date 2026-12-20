# 240 — Decoding strategies

**Part:** 06 Sequence Models & Transformers > Pretraining Paradigms: Encoder, Decoder, Encoder-Decoder
**Status:** done
**Started:** 2026-12-21
**Method:** Primary papers (arXiv) → library documentation (Hugging Face, vLLM) → source code → report

## The shape of the problem

A trained language model is a function `p_θ(x_t | x_<t)`: context in, one probability per vocabulary token out. Decoding is the rule that turns that distribution into a single token; the token is appended and the loop runs again, so a sequence is built by the chain rule:

```text
p(x_1:T) = ∏_t p(x_t | x_<t)
```

The model weights never change during decoding. Every method below is therefore a different answer to one question: *given this distribution (and the tokens already generated), which token do we take?* That makes decoding cheap to experiment with and surprisingly powerful. Holtzman et al. (2019) found that decoding alone "can dramatically effect the quality of machine text, even when generated from exactly the same neural language model" (https://arxiv.org/abs/1904.09751).

A modern library splits one decode step into three stages:

1. **Shaping** — change scores before normalizing: repetition penalty, frequency/presence penalty, no-repeat n-gram bans, logit bias.
2. **Truncation** — keep a subset of the vocabulary: top-k, top-p (nucleus), typical, min-p, η, ε.
3. **Selection** — argmax (greedy), multinomial sampling, or search over whole sequences (beam search).

In Hugging Face `transformers`, the order is: logits processors (repetition penalty, no-repeat n-gram, …), then warpers: temperature → top-k → top-p → min-p → typical → ε → η, then renormalization and sampling (`_get_logits_warper` in `generation/utils.py`, https://github.com/huggingface/transformers/blob/main/src/transformers/generation/utils.py). The order matters: temperature rescales the distribution *before* the truncation thresholds are computed, so it changes the size of the nucleus.

## 1. Probability and quality

The central confusion: **likelihood is the training objective, but it is not the generation objective.**

- A model is trained to maximize `Σ log p(x_t | x_<t)` on data. That makes it a good *model* of text. It does not follow that the highest-probability sequence is good *text*.
- Holtzman et al. (2019) show that maximization-based decoding (greedy, beam search) produces text that is "bland and strangely repetitive", and that the probability distribution of beam-search text is sharply different from human text: machine text is *too probable*. Human writing has higher variance in per-token probability (https://arxiv.org/abs/1904.09751).
- The opposite failure is pure sampling: sampling from the raw distribution lets the "unreliable tail" of tens of thousands of low-probability tokens accumulate, producing incoherence (same paper).
- Perplexity is a *model* metric, but it is also a useful check on a decoder: the best decoder should produce text whose perplexity is close to human text, not as low as possible. A decoder that minimizes perplexity will be repetitive; one that maximizes it will be noise (Holtzman et al., §4.2).
- The right trade-off is task-dependent. A large 2024 study over many LLMs and tasks concludes: "closed-ended tasks favor deterministic methods, while open-ended tasks prefer stochastic methods", especially with unaligned models; alignment narrows the gap (Shi et al., *A Thorough Examination of Decoding Methods in the Era of LLMs*, https://arxiv.org/abs/2402.06925).
- Decoding can only reweight what the model already knows. As Raschka puts it, these controls "cannot add factual knowledge or reasoning ability" (https://sebastianraschka.com/faq/docs/temperature-topk-topp-sampling.html).
- Metrics used in the literature: human evaluation, perplexity, Self-BLEU, distinct-n / rep-n, MAUVE, and HUSE (Holtzman et al., 2019; Meister et al., 2022).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A quality curve over diversity. Quality is low when text is too predictable, peaks in the middle, and falls when text is too random.">
<defs><marker id="p240r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Quality vs. randomness</text>
<path class="ln" d="M60,230 H450" marker-end="url(#p240r1a)"/>
<path class="ln" d="M60,230 V40" marker-end="url(#p240r1a)"/>
<text class="s m" x="450" y="252" text-anchor="end">diversity / entropy</text>
<text class="s m" x="52" y="50" text-anchor="end">quality</text>
<path class="lo" d="M70,210 C130,190 160,90 230,80 C300,70 350,110 430,215"/>
<line class="gr dash" x1="230" y1="80" x2="230" y2="230"/>
<text class="s ac" x="90" y="120">too predictable</text>
<text class="s m" x="90" y="138">bland, loops</text>
<text class="s ok" x="240" y="62">human-like</text>
<text class="s wa" x="340" y="130">too random</text>
<text class="s m" x="340" y="148">incoherent</text>
<text class="s m" x="70" y="262">greedy / beam sit left; raw sampling sits right; truncation aims for the middle</text>
</svg>
<figcaption>Likelihood maximization and raw sampling fail in opposite directions; the useful decoders sit between them.</figcaption>
</figure>

## 2. Greedy decoding

At each step take the argmax:

```text
x_t = argmax_w p(w | x_<t)
```

- **Cost:** one vocabulary scan per token (plus the forward pass). No branching, no cache for alternative hypotheses. It is beam search with `num_beams = 1` (Hugging Face docs, https://huggingface.co/docs/transformers/en/generation_strategies).
- **Deterministic:** same prompt, same output. Good for tests and reproducible pipelines.
- **Myopic:** a locally best token can hide a much better continuation. The classic toy example (Hugging Face blog, https://huggingface.co/blog/how-to-generate): after "The", "nice" has probability 0.5 and "dog" 0.4, so greedy picks "nice"; but "The nice woman" scores 0.5 × 0.4 = 0.20 while "The dog has" scores 0.4 × 0.9 = 0.36.
- **Degenerate:** it tends to repeat itself on long outputs (Hugging Face docs; Holtzman et al., 2019). The reason is the positive feedback loop: the probability of a repeated phrase rises with each repetition (Holtzman et al., Fig. 4).
- **When it is fine:** short, closed-ended outputs, classification-like tasks, code completion at low temperature, and as a baseline before adding randomness.

## 3. Beam search

Keep the `B` best partial sequences ("beams") instead of one. At each step, expand every beam over the vocabulary, score each candidate by its cumulative log-probability, and keep the best `B`:

```text
score(x_1:t) = Σ_{i=1..t} log p(x_i | x_<i)
```

- **Cost:** `B × |V|` candidates scored per step, `B` KV caches in memory (Hugging Face docs).
- **Not exact:** it is a heuristic. It "will always find an output sequence with higher probability than greedy search, but is not guaranteed to find the most likely output" (Hugging Face blog). The search space is exponential in length.
- **Length bias:** the sum of log-probabilities decreases with length, so raw beam search prefers short sequences. The standard fix is a length penalty: `score / L^α` (Hugging Face `GenerationConfig.length_penalty`; vLLM `BeamSearchParams.length_penalty` defaults to 1.0). Murray & Chiang (2018) trace the brevity problem and the beam problem to the same label bias (https://arxiv.org/abs/1808.10006).
- **The beam search curse:** bigger beams can hurt. Yang et al. (2018) report that "beam sizes larger than 5 hurt translation quality" in NMT and propose better scoring/stopping criteria (https://arxiv.org/abs/1808.09582). See also Murray & Chiang (2018).
- **Diverse beam search:** plain beams are nearly identical to each other. DBS splits the `B` beams into groups and adds a diversity penalty between groups (Vijayakumar et al., 2018, https://arxiv.org/abs/1610.02424).
- **Stochastic beam search:** the Gumbel-top-k trick turns beam search into exact sampling without replacement, connecting the deterministic and stochastic families (Kool et al., 2019, https://arxiv.org/abs/1903.06059).
- **Stopping:** a finished beam (EOS) must be kept in a separate pool and compared with running beams; `early_stopping=True` stops when `B` candidates are complete, `"never"` runs the canonical algorithm (Hugging Face docs).
- **When to use:** translation, speech recognition, captioning, constrained generation, and any task where a few good sequences matter more than novelty.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Sketch of quality against beam width. Quality rises up to beam width 5 and falls after it, the beam search curse.">
<text class="h" x="20" y="22">The beam search curse</text>
<path class="ln" d="M60,200 H440"/>
<path class="ln" d="M60,200 V40"/>
<text class="s m" x="440" y="222" text-anchor="end">beam width</text>
<text class="s m" x="52" y="50" text-anchor="end">quality</text>
<path class="lo" d="M70,180 C110,120 140,70 190,62 C250,55 300,100 420,185"/>
<line class="gr dash" x1="190" y1="62" x2="190" y2="200"/>
<text class="s ac" x="190" y="222" text-anchor="middle">about 5</text>
<text class="s m" x="70" y="222" text-anchor="middle">1</text>
<text class="s m" x="420" y="222" text-anchor="middle">large</text>
<text class="s ok" x="200" y="52">best</text>
<text class="s wa" x="300" y="120">worse again</text>
</svg>
<figcaption>Wider is not better: NMT quality peaks at a small beam and then drops (Yang et al., 2018).</figcaption>
</figure>

## 4. Temperature sampling

Temperature rescales the logits before the softmax:

```text
p_i(T) = exp(z_i / T) / Σ_j exp(z_j / T)
```

- `T = 1`: unchanged distribution.
- `0 < T < 1`: sharper. Ratios between tokens widen, the top token gets more mass.
- `T > 1`: flatter, closer to uniform.
- `T → 0`: the distribution collapses onto the argmax, so temperature-0 sampling becomes greedy decoding. vLLM documents `temperature = 0` as greedy (https://docs.vllm.ai/en/latest/api/vllm/sampling_params.html).
- `T → ∞`: uniform.
- It **does not change the ranking** of tokens (dividing all logits by the same positive number is monotone), only the ratios (Raschka, https://sebastianraschka.com/faq/docs/temperature-topk-topp-sampling.html).
- It is not a truncation: every token keeps positive probability unless another filter removes it.
- Interaction: because HF applies temperature first, lowering T shrinks the nucleus for a fixed `p`; raising T grows it.

Example on `[0.50, 0.25, 0.15, 0.07, 0.03]`: at `T = 0.5` the top token becomes 0.73; at `T = 2` it becomes 0.35 (squaring / square-rooting the probabilities and renormalizing is exact for T = 0.5 / 2).

## 5. Top-k sampling

Keep the `k` tokens with the highest probability and renormalize:

```text
V^(k) = the k tokens with largest p
p'(w) = p(w) / Σ_{w' in V^(k)} p(w')
```

- Introduced in the story-generation setting by Fan et al. (2018), who sampled from the `k = 10` most likely tokens (https://arxiv.org/abs/1805.04833). GPT-2 popularized it with `k = 40` (Radford et al., 2019, https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- `k = 1` is greedy; `k ≥ |V|` is a no-op.
- **The weakness:** `k` is fixed while the distribution is not. In a flat context (many plausible nouns) a small `k` removes good options; in a peaked context a large `k` admits junk and renormalization amplifies it (Holtzman et al., 2019, Fig. 5; Hugging Face blog).

## 6. Nucleus (top-p) sampling

Keep the smallest set of tokens whose cumulative probability reaches `p`, then renormalize:

```text
V(p) = smallest set with Σ_{w in V(p)} p(w) ≥ p
p'(w) = p(w) / p0,   p0 = Σ_{w in V(p)} p(w)
```

- From Holtzman et al. (2019), who used `p = 0.95` in their main experiments (https://arxiv.org/abs/1904.09751). `p = 0.9` to `0.95` is the common range.
- The candidate count adapts: small in a peaked distribution, large in a flat one. Holtzman et al. describe the nucleus as "a small subset of the vocabulary that tends to range between one and a thousand candidates".
- Algorithm: sort descending, cumulative sum, cut at the first index where the sum is `≥ p`, renormalize.
- `p = 1` disables the filter (vLLM docs).
- It is not magic: with a flat head, a high `p` still admits many tokens; with a peaked head, it can reduce to one. Hewitt et al. (2022) show top-p can unnecessarily truncate high-probability words, e.g. after "Donald" it may keep only "Trump" (https://arxiv.org/abs/2210.15191).

## 7. Typical sampling

Typical sampling (Meister et al., 2022, TACL; https://arxiv.org/abs/2202.00666) is an information-theoretic alternative. Define the model entropy at this step:

```text
H = −Σ_w p(w) log p(w)          (nats)
```

and score each token by how far its surprisal is from that expected surprisal:

```text
d(w) = | −log p(w) − H |
```

Sort ascending by `d(w)` and keep the smallest prefix whose probability mass reaches `τ`. The intuition: human language uses words whose information content stays near the expected content; tokens that are far too likely (boring) or far too unlikely (noise) are both atypical.

- Unlike top-p, the sort key is not probability. A token with `p = 0.30` can rank before one with `p = 0.45` if its surprisal is closer to `H`. Example: on `[0.45, 0.30, 0.15, 0.07, 0.03]`, `H ≈ 1.30` nats; distances are 0.50, 0.09, 0.60, …; at `τ = 0.3` typical keeps only the 0.30 token.
- Hyperparameters in the paper: `τ = 0.2` was best for story generation and `τ = 0.95` for abstractive summarization (§7).
- Results: competitive with nucleus and top-k on quality, while "consistently reducing degenerate repetitions" (abstract).
- Hugging Face: `typical_p = 1.0` is off; the warper's own default mass is 0.9 (https://huggingface.co/docs/transformers/en/main_classes/text_generation).

## 8. Repetition penalty

CTRL (Keskar et al., 2019, https://arxiv.org/abs/1909.05858) discounts the scores of tokens that already appeared:

```text
p_i = exp(x_i / (T · I(i ∈ g))) / Σ_j exp(x_j / (T · I(j ∈ g)))
I(c) = θ if c is true else 1
```

where `g` is the set of already-generated tokens. The paper finds `θ ≈ 1.2` with greedy sampling "yields a good balance between truthful generation and lack of repetition"; `θ = 1` is no penalty.

Implementation details matter:

- **Hugging Face:** for every token id present in `input_ids` (prompt *and* generated), `score = score * θ` if `score < 0`, else `score / θ` (https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py). This is a different sign convention from CTRL's plain division, but it has the same intent: push seen tokens down.
- **vLLM:** penalizes tokens that appear "in the prompt and the generated text so far"; default 1.0; values below 1 encourage repetition (https://docs.vllm.ai/en/latest/api/vllm/sampling_params.html).
- **Bluntness:** the penalty is binary (seen or not) and hits every repeated token, including "the", commas, digits, variable names and proper nouns. At high θ it can distort grammar or facts to avoid a word. Apply it mildly and measure.
- **Relatives:**
  - *Frequency penalty*: subtract `α · count(w)` from the logit (vLLM docs).
  - *Presence penalty*: subtract a fixed `α` once if `w` appeared (vLLM docs).
  - *No-repeat n-gram*: hard-ban any n-gram already generated (Hugging Face `no_repeat_ngram_size`; the n-gram blocking idea is from summarization work by Paulus et al., 2017, https://arxiv.org/abs/1705.04304).

## 9. Combining them in practice

The order used by Hugging Face on a sampling step:

```text
repetition / frequency / presence / no-repeat / bad-words / bias
  → temperature
  → top-k
  → top-p
  → min-p
  → typical
  → ε / η
  → renormalize
  → multinomial sample (or argmax if do_sample=False)
```

Consequences:

- `do_sample=False` means greedy (or beam if `num_beams > 1`); temperature and top-p are then ignored (Hugging Face docs).
- Hugging Face's default `top_k = 50` still applies when you enable sampling, even if you only set `top_p`. Set `top_k = 0` if you want pure nucleus.
- Applying top-k and top-p together keeps the intersection of both sets.
- Temperature before truncation means `T` and `p` are not independent knobs.

Library defaults (verified):

| Knob | Hugging Face `GenerationConfig` | vLLM `SamplingParams` |
|---|---|---|
| `temperature` | 1.0 | 1.0 (0 = greedy) |
| `top_k` | 50 | 0 (all) |
| `top_p` | 1.0 | 1.0 |
| `min_p` | none | 0.0 |
| `typical_p` | 1.0 | not exposed |
| `repetition_penalty` | 1.0 | 1.0 |
| `frequency_penalty` | none | 0.0 |
| `presence_penalty` | none | 0.0 |
| `do_sample` / beams | `False`, 1 | beam search via `BeamSearchParams` |

Rules of thumb (not laws — the 2024 study above found heavy task/model dependence):

- Open-ended chat: `T = 0.7–0.8`, `top_p = 0.9–0.95`.
- Factual / extraction / code: `T = 0–0.3`, or beam search for translation-like tasks.
- Creative writing: `T = 0.9–1.0`, `top_p = 0.95`, mild repetition penalty.
- Long outputs: prefer top-p or typical over top-k; consider a repetition penalty or no-repeat n-gram.
- Always set a seed when you need reproducibility.

## 10. The wider family

| Method | Source | Knob | One-line idea |
|---|---|---|---|
| min-p | Nguyen et al., ICLR 2025, https://arxiv.org/abs/2407.01082 | `min_p` | keep tokens with `p ≥ min_p · p_max`; scales with confidence |
| ε-sampling | Hewitt et al., 2022, https://arxiv.org/abs/2210.15191 | `ε` | drop tokens with `p < ε` |
| η-sampling | same paper | `η` | drop tokens below `min(η, sqrt(η) · exp(−H))` |
| Mirostat | Basu et al., 2020, https://arxiv.org/abs/2007.14966 | target perplexity | feedback control of the output's surprise |
| Contrastive search | Su et al., 2022, https://arxiv.org/abs/2202.06417 | `α` | reward probability, penalize similarity to context |
| Contrastive decoding | Li et al., 2023, https://arxiv.org/abs/2210.15097 | `α` | expert logits minus amateur logits, with a plausibility constraint |
| DoLa | Chuang et al., 2024, https://arxiv.org/abs/2309.03883 | layer choice | contrast later-layer vs earlier-layer logits |
| Classifier-free guidance | Sanchez et al., 2023, https://arxiv.org/abs/2306.17806 | guidance scale | extrapolate away from an unconditional distribution |
| Speculative decoding | Leviathan et al., 2023, https://arxiv.org/abs/2211.17192 | draft length | draft then verify; same output distribution, faster |
| Constrained decoding | grammar/JSON libraries | schema | mask tokens that would break the grammar |

Note that these are layers, not rivals: speculative decoding changes *speed*, truncation changes *which tokens are eligible*, and penalties change *the scores*. A production request often uses several at once.

## 11. What to use when

| Goal | Start with | Knob |
|---|---|---|
| Reproducible, short, closed-ended | greedy | `do_sample=False` |
| Translation, ASR, captioning | beam search | `B = 4–5`, `length_penalty = 1.0` |
| Chat, story, brainstorming | top-p + temperature | `T = 0.7–0.9`, `p = 0.9–0.95` |
| Avoid loops | repetition penalty / no-repeat n-gram | `θ = 1.1–1.2`, `n = 3–4` |
| Creative at high temperature | min-p | `0.05–0.1` |
| Control output perplexity | Mirostat | target `τ` |
| Many diverse candidates | sampling with `n > 1`, or DBS | `n`, `G` |

## 12. Gotchas worth remembering

1. **Maximum likelihood is not maximum quality.** The most probable sequence is often boring or repetitive (Holtzman et al., 2019).
2. **There is no universal best decoder.** The 2024 study found the optimum depends on task, model, alignment, quantization and the metric (https://arxiv.org/abs/2402.06925).
3. **Truncation can remove the right token.** Top-p kept only "Trump" after "Donald" in Hewitt et al.'s example; the fix is a better criterion (η/ε), not a bigger `p`.
4. **Temperature and truncation interact.** Lower T before top-p shrinks the nucleus.
5. **Repetition penalties are blind.** They punish necessary function words, code punctuation and names; the penalty applies to the prompt too.
6. **`top_k` has a non-zero default in Hugging Face (50)**, so "top-p only" needs `top_k=0`.
7. **Beam search is not exact** and raw beam scores favor short outputs; always check the length penalty.
8. **Decoding cannot add knowledge.** It can only redistribute probability over what the model learned.

## Sources

- Holtzman, Buys, Du, Forbes, Choi. *The Curious Case of Neural Text Degeneration.* ICLR 2020. https://arxiv.org/abs/1904.09751
- Fan, Lewis, Dauphin. *Hierarchical Neural Story Generation.* ACL 2018. https://arxiv.org/abs/1805.04833
- Meister, Pimentel, Wiher, Cotterell. *Locally Typical Sampling.* TACL 2022. https://arxiv.org/abs/2202.00666
- Keskar, McCann, Varshney, Xiong, Socher. *CTRL: A Conditional Transformer Language Model for Controllable Generation.* 2019. https://arxiv.org/abs/1909.05858
- Freitag, Al-Onaizan. *Beam Search Strategies for Neural Machine Translation.* NMT Workshop 2017. https://arxiv.org/abs/1702.01806
- Vijayakumar et al. *Diverse Beam Search.* AAAI 2018. https://arxiv.org/abs/1610.02424
- Yang, Huang, Ma. *Breaking the Beam Search Curse.* EMNLP 2018. https://arxiv.org/abs/1808.09582
- Murray, Chiang. *Correcting Length Bias in Neural Machine Translation.* WMT 2018. https://arxiv.org/abs/1808.10006
- Kool, van Hoof, Welling. *Stochastic Beams and Where to Find Them.* ICML 2019. https://arxiv.org/abs/1903.06059
- Hewitt, Manning, Liang. *Truncation Sampling as Language Model Desmoothing.* EMNLP Findings 2022. https://arxiv.org/abs/2210.15191
- Basu, Ramachandran, Keskar, Varshney. *Mirostat.* 2020. https://arxiv.org/abs/2007.14966
- Nguyen et al. *Min-p Sampling.* ICLR 2025. https://arxiv.org/abs/2407.01082
- Su et al. *A Contrastive Framework for Neural Text Generation.* NeurIPS 2022. https://arxiv.org/abs/2202.06417
- Li et al. *Contrastive Decoding.* ACL 2023. https://arxiv.org/abs/2210.15097
- Chuang et al. *DoLa: Decoding by Contrasting Layers.* ICLR 2024. https://arxiv.org/abs/2309.03883
- Sanchez et al. *Stay on topic with Classifier-Free Guidance.* 2023. https://arxiv.org/abs/2306.17806
- Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023. https://arxiv.org/abs/2211.17192
- Shi et al. *A Thorough Examination of Decoding Methods in the Era of LLMs.* EMNLP 2024. https://arxiv.org/abs/2402.06925
- Radford et al. *Language Models are Unsupervised Multitask Learners (GPT-2).* 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Welleck et al. *Neural Text Generation with Unlikelihood Training.* ICLR 2020. https://arxiv.org/abs/1908.04319
- Paulus, Xiong, Socher. *A Deep Reinforced Model for Abstractive Summarization.* ICLR 2018. https://arxiv.org/abs/1705.04304
- Hugging Face. *Generation strategies.* https://huggingface.co/docs/transformers/en/generation_strategies
- Hugging Face. *GenerationConfig / GenerationMixin.* https://huggingface.co/docs/transformers/en/main_classes/text_generation
- Hugging Face. *How to generate text.* https://huggingface.co/blog/how-to-generate
- Hugging Face. `logits_process.py` and `generation/utils.py`. https://github.com/huggingface/transformers
- vLLM. *SamplingParams.* https://docs.vllm.ai/en/latest/api/vllm/sampling_params.html
- Raschka, S. *How do temperature, top-k, and top-p sampling differ?* https://sebastianraschka.com/faq/docs/temperature-topk-topp-sampling.html
- Weng, L. *Controllable Neural Text Generation.* https://lilianweng.github.io/posts/2021-01-02-controllable-text-generation/

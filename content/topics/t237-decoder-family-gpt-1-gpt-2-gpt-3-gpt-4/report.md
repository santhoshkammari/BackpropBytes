# 237 — Decoder family: GPT-1 → GPT-2 → GPT-3 → GPT-4

**Part:** 06 Sequence Models & Transformers > Pretraining Paradigms: Encoder, Decoder, Encoder-Decoder > Decoder family: GPT-1 → GPT-2 → GPT-3 → GPT-4
**Status:** done
**Started:** 2026-12-21
**Method:** Read the primary reports (GPT-1, GPT-2, GPT-3, GPT-4, Kaplan scaling laws, Chinchilla) → cross-check numbers against OpenAI's model pages, the Hugging Face GPT-2 model card and Wikipedia → write notes.

## The one idea

A decoder-only Transformer is trained on a single objective: given tokens `1 … i−1`, predict token `i`. Everything that looks like a different idea in the GPT family is that same objective with more parameters, more data, a longer context, or extra post-training. GPT-1 fine-tuned the result on each task. GPT-2 prompted it. GPT-3 put examples in the prompt. GPT-4 accepted images and was aligned with human feedback. The block and the loss barely moved.

That is why this topic sits under "pretraining paradigms": the decoder is not a different mechanism from the encoder, it is a different **mask** plus the objective that mask makes possible.

## GPT: the storyteller who can't peek ahead

A GPT is a Transformer decoder used on its own: no encoder, no cross-attention, just a stack of masked self-attention and feed-forward blocks. When it reads the fifth token it can attend to tokens 1 to 5 and nothing later. Positions 6 and beyond are set to `−∞` before the softmax, so their weight is exactly zero.

The analogy is a novelist writing a sentence. Everything already written is available: characters, tone, plot threads. The next word is not. GPT is trained the same way it is later used, which is one of its deepest strengths: there is no gap between the training-time input distribution and the generation-time input distribution in terms of *what is visible*.

Compare the three mask choices:

| Model | Mask | Sees |
| --- | --- | --- |
| Encoder (BERT) | none | every token, left and right |
| Decoder (GPT) | causal, lower-triangular | token `i` sees `1 … i` |
| Encoder-decoder (T5) | encoder none, decoder causal | encoder sees the input; decoder sees its past output and cross-attends to the input |

The GPT-1 report describes the model as a multi-layer Transformer decoder and fine-tunes it on downstream tasks (Radford et al., 2018: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf; OpenAI summary: https://openai.com/index/language-unsupervised/). The GPT-2 report notes that the model is a direct scale-up and keeps the same decoder-only design (Radford et al., 2019: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).

## Autoregressive left-to-right

Autoregressive means "one token at a time, conditioned on what came before". The chain rule makes this exact, not an approximation:

```text
p(x₁, x₂, …, x_T) = p(x₁) · p(x₂ | x₁) · p(x₃ | x₁, x₂) · … · p(x_T | x₁ … x_{T−1})
                  = ∏ p(x_t | x_<t)
```

The model is parameterised as `p_θ(x_t | x_<t)`, one softmax distribution over the vocabulary at every position. Training maximises the log-likelihood of real text, which is the same as minimising the sum of negative log-probabilities of the actual next token.

Two consequences:

- The factorisation is exact for the given order. A model trained this way is a full distribution over sequences, not only a sentence scorer. Sampling from it produces text; summing probabilities scores text.
- The order is a choice. Reading left to right is the natural one for text and the one that matches generation. Permutation language models (XLNet) train on other orders to get bidirectional context while staying autoregressive, but they need a special objective to do it.

Autoregressive also means the model is a *sequence extender*: give it a prefix, it returns a distribution over the next token; feed the chosen token back, repeat. That loop is generation.

## Decoder-only transformer

The block is the same one from "Attention Is All You Need", with one change in the attention matrix:

```text
scores = Q Kᵀ / √d_k          (B, T, T)
scores = scores + M          M[i, j] = 0 if j ≤ i, else −∞
A      = softmax(scores)     rows sum to 1, future weights are 0
out    = A V                (B, T, d_v)
```

Everything else is standard: residual stream, LayerNorm, feed-forward network, learned position embeddings (GPT-1/2/3), and a linear head back to the vocabulary.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="A GPT-1 decoder stack: token ids of shape batch by tokens, an embedding to batch by tokens by 768, twelve blocks of causal attention and feed-forward with residual and LayerNorm, a final LayerNorm, a linear head to 50257 logits, and a softmax to probabilities.">
<defs><marker id="r237d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The decoder-only stack (GPT-1 shapes)</text>
<rect class="bx" x="100" y="36" width="240" height="28" rx="4"/><text class="s" x="220" y="55" text-anchor="middle">token ids</text>
<text class="s m mono" x="352" y="55">(B, T)</text>
<path class="ln" d="M220,64 V76" marker-end="url(#r237d2)"/>
<rect class="bx" x="100" y="78" width="240" height="28" rx="4"/><text class="s" x="220" y="97" text-anchor="middle">token + position embedding</text>
<text class="s m mono" x="352" y="97">(B, T, 768)</text>
<path class="ln" d="M220,106 V118" marker-end="url(#r237d2)"/>
<rect class="bx dash" x="90" y="118" width="260" height="96" rx="6"/>
<text class="s m" x="220" y="136" text-anchor="middle">× 12 blocks</text>
<rect class="bxa" x="110" y="144" width="220" height="24" rx="3"/><text class="s" x="220" y="161" text-anchor="middle">causal self-attention</text>
<rect class="bx" x="110" y="176" width="220" height="24" rx="3"/><text class="s" x="220" y="193" text-anchor="middle">feed-forward 768 → 3072 → 768</text>
<path class="ln" d="M220,214 V226" marker-end="url(#r237d2)"/>
<rect class="bx" x="100" y="228" width="240" height="28" rx="4"/><text class="s" x="220" y="247" text-anchor="middle">final LayerNorm</text>
<text class="s m mono" x="352" y="247">(B, T, 768)</text>
<path class="ln" d="M220,256 V268" marker-end="url(#r237d2)"/>
<rect class="bx" x="100" y="270" width="240" height="28" rx="4"/><text class="s" x="220" y="289" text-anchor="middle">linear head</text>
<text class="s m mono" x="352" y="289">(B, T, 50257)</text>
<path class="ln" d="M220,298 V310" marker-end="url(#r237d2)"/>
<rect class="bxo" x="100" y="312" width="240" height="28" rx="4"/><text class="s" x="220" y="331" text-anchor="middle">softmax → next-token probabilities</text>
<text class="s m mono" x="352" y="331">(B, T, 50257)</text>
<text class="s m" x="20" y="352">B = batch, T = tokens, 768 = width, 50257 = GPT-2/3 vocabulary</text>
</svg>
<figcaption>Every position produces a distribution over the vocabulary; the causal mask is what makes each distribution depend only on the past.</figcaption>
</figure>

Details that matter when reading the papers:

- **Normalisation moved.** GPT-1 was post-LN. GPT-2 moved LayerNorm to the input of each sub-block (pre-LN) and added a final LayerNorm; GPT-3 says it kept GPT-2's "modified initialization, pre-normalization, and reversible tokenization" (GPT-3 report, §2.1: https://arxiv.org/abs/2005.14165). Pre-LN is why very deep stacks train without warm-up heroics.
- **Context length grew with the stack:** 512 (GPT-1), 1024 (GPT-2), 2048 (GPT-3), 8192 and 32768 (GPT-4) (OpenAI GPT-4 page: https://openai.com/index/gpt-4-research/).
- **Position information** was learned in GPT-1/2/3. Later models in the family moved to relative or rotary schemes, but that is outside this topic's four models.
- **The head is part of the model.** During pre-training it projects to the vocabulary. During fine-tuning GPT-1 replaced it with a task head; GPT-2 and GPT-3 kept the language-model head and expressed tasks as text.

## Next-token prediction: the deceptively powerful objective

The objective in one line:

```text
L(θ) = − (1/T) Σ_t log p_θ(x_t | x_<t)
```

Every position is a training example with a label that comes free from the text: the next token. No human annotation, no contrastive pairs, no auxiliary sentence-order task. A 1,000-token document yields 999 labelled prediction problems, all scored in one forward pass.

Why so powerful? A good next-token predictor has to represent whatever generated the text: grammar, entities, facts, style, code syntax, arithmetic patterns, dialogue structure. The GPT-3 report makes the point that the pre-training distribution contains many tasks in natural form, so the model is effectively meta-trained: it can recognise a task from a few examples in the context without any weight update (Brown et al., 2020: https://arxiv.org/abs/2005.14165).

This is also the compression view. A model that assigns high probability to real text is a good compressor of it, and a good compressor has to capture regularity. That does not prove reasoning, but it explains why a single objective transfers so widely.

The honest limits:

- It optimises likelihood, not truth or helpfulness. A fluent falsehood can have high likelihood.
- It rewards memorisation of the training data where that lowers loss, which is why contamination studies matter (the GPT-3 report dedicates §4 to it).
- It is only as good as the data distribution. Toxicity, bias and gaps in the corpus show up in the model.

## Training loss mechanics

The implementation is a shift and a cross-entropy:

```python
logits = model(tokens)                 # (B, T, V)
logits = logits[:, :-1]                # position t predicts token t+1
target = tokens[:, 1:]                # (B, T-1)
loss = F.cross_entropy(logits.reshape(-1, V), target.reshape(-1))
```

- **The shift.** Input and target are the same sequence offset by one. The first token is only context, the last token is only a target. T tokens give T−1 losses.
- **Per position.** `softmax` over the V logits, take the probability of the correct token, negate its log. Values: `p = 0.8 → 0.223`; `p = 0.1 → 2.303`; `p = 1/50257 → 10.82`.
- **Averaging.** The mean over positions (and batch) makes the loss comparable across sequence lengths. `perplexity = exp(loss)` is the "effective number of equally likely choices"; a loss of 3.0 is a perplexity of about 20.
- **One pass, all gradients.** The causal mask guarantees that position `t`'s loss depends only on positions `≤ t`. So the T losses are computed in parallel and their gradients still flow in the right direction. That parallelism is the training advantage of the Transformer over an RNN.
- **No leakage.** Without the mask, position `t` could read token `t+1` and the loss would go to zero by copying. The mask is what forces the model to model the conditional distribution.
- **Optimisation.** Adam with a warm-up and cosine decay, large batches, mixed precision, gradient accumulation. GPT-1 used Adam, a linear warm-up over the first 2,000 updates to a peak of 2.5e-4, then cosine decay (GPT-1 report; summarised at https://en.wikipedia.org/wiki/GPT-1).

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="One position's loss: logits over the vocabulary go through softmax to probabilities; the probability of the correct token sat, 0.62, is picked and its negative log is 0.48; the sequence loss is the mean over positions.">
<defs><marker id="r237d3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One position's loss</text>
<rect class="bx" x="100" y="34" width="280" height="28" rx="4"/><text class="s" x="240" y="53" text-anchor="middle">logits for position t: V numbers</text>
<path class="ln" d="M240,62 V74" marker-end="url(#r237d3)"/>
<text class="s m" x="248" y="72">softmax</text>
<rect class="bx" x="80" y="76" width="40" height="30"/><text class="s m" x="100" y="96" text-anchor="middle">…</text>
<rect class="bx" x="120" y="76" width="40" height="30"/><text class="s m" x="140" y="96" text-anchor="middle">…</text>
<rect class="bx" x="160" y="76" width="40" height="30"/><text class="s m" x="180" y="96" text-anchor="middle">…</text>
<rect class="bx" x="200" y="76" width="40" height="30"/><text class="s m" x="220" y="96" text-anchor="middle">…</text>
<rect class="bxa" x="240" y="76" width="40" height="30"/><text class="s" x="260" y="96" text-anchor="middle">sat</text>
<rect class="bx" x="280" y="76" width="40" height="30"/><text class="s m" x="300" y="96" text-anchor="middle">…</text>
<rect class="bx" x="320" y="76" width="40" height="30"/><text class="s m" x="340" y="96" text-anchor="middle">…</text>
<rect class="bx" x="360" y="76" width="40" height="30"/><text class="s m" x="380" y="96" text-anchor="middle">…</text>
<path class="ln" d="M240,106 V122" marker-end="url(#r237d3)"/>
<text class="s m" x="248" y="120">softmax over V</text>
<text class="s mono" x="100" y="143" text-anchor="middle">0.01</text>
<text class="s mono" x="140" y="143" text-anchor="middle">0.02</text>
<text class="s mono" x="180" y="143" text-anchor="middle">0.05</text>
<text class="s mono" x="220" y="143" text-anchor="middle">0.10</text>
<text class="s mono ok" x="260" y="143" text-anchor="middle">0.62</text>
<text class="s mono" x="300" y="143" text-anchor="middle">0.08</text>
<text class="s mono" x="340" y="143" text-anchor="middle">0.06</text>
<text class="s mono" x="380" y="143" text-anchor="middle">0.06</text>
<text class="s" x="240" y="176" text-anchor="middle">−log 0.62 = 0.48</text>
<text class="s m" x="240" y="200" text-anchor="middle">L = mean of this over all T positions</text>
<text class="s m" x="240" y="224" text-anchor="middle">every token is a labelled example: the text labels itself</text>
</svg>
<figcaption>The vocabulary distribution is the model's guess; the loss only reads the probability it gave to the token that actually came next.</figcaption>
</figure>

## Generation reuses training

Generation is the same function in a loop:

```python
ids = tokens(prompt)
for _ in range(n):
    logits = model(ids)[:, -1]      # only the last position is needed
    p = softmax(logits / temperature)
    nxt = sample(p)                # or argmax, top-k, top-p, beam
    ids = cat([ids, nxt])           # the sample becomes the next input
```

Nothing new is trained. The weights, the mask and the softmax are identical to training; the only additions are the loop and a policy for choosing a token from the distribution.

- **Greedy** takes `argmax`: deterministic, often repetitive.
- **Temperature** `τ` reshapes the distribution: `p_i^(1/τ) / Σ p_j^(1/τ)`. `τ < 1` sharpens, `τ > 1` flattens, `τ → 0` is greedy.
- **Top-k** keeps the k most likely tokens and renormalises. GPT-2's samples used top-k truncated sampling (GPT-2 page: https://openai.com/index/better-language-models/).
- **Top-p (nucleus)** keeps the smallest set whose mass reaches p, so the cut adapts to how confident the model is (Holtzman et al., 2019: https://arxiv.org/abs/1904.09751).
- **Beam search** keeps several sequences and picks the highest-scoring; GPT-3 used beam width 4 for some free-form tasks (GPT-3 report, §2.4).

**The KV cache.** A Transformer generating token `t+1` does not need to recompute the keys and values of tokens `1 … t`; they are stored per layer. Each step becomes one token's worth of work: attention over a growing cache is `O(t)`, the new key/value is `O(1)`. Total cost for T generated tokens is `O(T²)` instead of `O(T³)` for naive recomputation. Cache memory grows with `T × layers × heads × d_head`.

**Exposure bias.** Training always conditions on real prefixes. Generation conditions on the model's own samples. A single early error changes every later prefix, and the model never saw such prefixes in training. This is a property of the objective, not a bug in the code; it is why sampling quality is a separate research topic from likelihood.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Training: five real tokens The cat sat on the, with each prefix predicting the next token. Generation: The cat sat on, where on was sampled and is highlighted, followed by an unknown dashed slot.">
<text class="h" x="20" y="22">Training: every prefix is real text</text>
<rect class="bx" x="20" y="36" width="70" height="30" rx="4"/><text class="s" x="55" y="56" text-anchor="middle">The</text>
<rect class="bx" x="96" y="36" width="70" height="30" rx="4"/><text class="s" x="131" y="56" text-anchor="middle">cat</text>
<rect class="bx" x="172" y="36" width="70" height="30" rx="4"/><text class="s" x="207" y="56" text-anchor="middle">sat</text>
<rect class="bx" x="248" y="36" width="70" height="30" rx="4"/><text class="s" x="283" y="56" text-anchor="middle">on</text>
<rect class="bx" x="324" y="36" width="70" height="30" rx="4"/><text class="s" x="359" y="56" text-anchor="middle">the</text>
<rect class="bxo" x="96" y="96" width="70" height="30" rx="4"/><text class="s" x="131" y="116" text-anchor="middle">cat</text>
<rect class="bxo" x="172" y="96" width="70" height="30" rx="4"/><text class="s" x="207" y="116" text-anchor="middle">sat</text>
<rect class="bxo" x="248" y="96" width="70" height="30" rx="4"/><text class="s" x="283" y="116" text-anchor="middle">on</text>
<rect class="bxo" x="324" y="96" width="70" height="30" rx="4"/><text class="s" x="359" y="116" text-anchor="middle">the</text>
<path class="lo" d="M55,66 L127,92"/>
<path class="lo" d="M131,66 L203,92"/>
<path class="lo" d="M207,66 L279,92"/>
<path class="lo" d="M283,66 L355,92"/>
<text class="s m" x="20" y="116">next</text>
<text class="s m" x="240" y="146" text-anchor="middle">one masked pass gives all four losses</text>
<text class="h" x="20" y="190">Generation: the prefix contains samples</text>
<rect class="bx" x="20" y="204" width="70" height="30" rx="4"/><text class="s" x="55" y="224" text-anchor="middle">The</text>
<rect class="bx" x="96" y="204" width="70" height="30" rx="4"/><text class="s" x="131" y="224" text-anchor="middle">cat</text>
<rect class="bx" x="172" y="204" width="70" height="30" rx="4"/><text class="s" x="207" y="224" text-anchor="middle">sat</text>
<rect class="bxa" x="248" y="204" width="70" height="30" rx="4"/><text class="s" x="283" y="224" text-anchor="middle">on</text>
<rect class="bx dash" x="324" y="204" width="70" height="30" rx="4"/><text class="s m" x="359" y="224" text-anchor="middle">?</text>
<text class="s ok" x="283" y="252" text-anchor="middle">sampled</text>
<text class="s m" x="359" y="252" text-anchor="middle">next</text>
<text class="s m" x="240" y="282" text-anchor="middle">same weights; only the prefix changes</text>
</svg>
<figcaption>Training conditions on ground-truth text; generation conditions on its own samples, which is why the loop and the sampling policy matter.</figcaption>
</figure>

## The GPT scaling story: 117M to ??? parameters

| | GPT-1 | GPT-2 | GPT-3 | GPT-4 |
| --- | --- | --- | --- | --- |
| Released | Jun 2018 | Feb 2019 | May 2020 | Mar 2023 |
| Parameters | 117M | 1.5B (XL) | 175B | not published |
| Layers | 12 | 48 (XL) | 96 | not published |
| Width `d_model` | 768 | 1600 (XL) | 12288 | not published |
| Heads | 12 | — | 96 | not published |
| Context | 512 | 1024 | 2048 | 8192 / 32768 |
| Pretraining data | BookCorpus | WebText | mixed web + books | not published |
| Training tokens | — | — | 300B | not published |
| Headline | fine-tune | zero-shot | few-shot | multimodal + aligned |

### GPT-1 (2018): pre-train, then fine-tune

GPT-1 is a 12-block decoder, 768 wide, 12 heads, 512 tokens of context, 117M parameters (GPT-1 report, p. 12, as summarised at https://en.wikipedia.org/wiki/GPT-1). It is trained on BookCorpus: about 7,000 unpublished books, roughly 4.5–5 GB of text (https://en.wikipedia.org/wiki/GPT-2; OpenAI: "a few thousand books (~5GB)"). Training took about a month on 8 GPUs, 0.96 petaflop/s-days (https://openai.com/index/language-unsupervised/).

The important part is the recipe: unsupervised next-token pre-training, then supervised fine-tuning with a small task head. For each task the input is reshaped into one text sequence with delimiters, so entailment, similarity and multiple-choice all use the same body. GPT-1 reached 72.8 on GLUE against 68.9 for the previous best (OpenAI summary table). BERT arrived months later with the opposite mask and a different objective, and both shared the same pre-train-then-fine-tune idea.

### GPT-2 (2019): zero-shot multitasking

GPT-2 XL is 1.5B parameters, 48 blocks, 1600 wide, 1024 context (https://en.wikipedia.org/wiki/GPT-2). Four sizes were trained: 117M, 345M, 762M and 1.5B (same table; Hugging Face card: https://huggingface.co/openai-community/gpt2). The training set is WebText: 40 GB, 8 million documents, scraped from outbound Reddit links with at least 3 karma, Wikipedia removed to avoid contamination (GPT-2 page: https://openai.com/index/better-language-models/).

The claim in the title, "Language Models are Unsupervised Multitask Learners", is that a language model trained on a broad enough distribution contains many tasks. No fine-tuning: the task is described in the prompt. Zero-shot results were state of the art on several language-modeling benchmarks: Winograd 70.7%, LAMBADA accuracy 63.24% (perplexity 8.6), CBT-CN 93.3%, WikiText-2 perplexity 18.34, WikiText-103 17.48 (GPT-2 page table). It was still short of specialised systems on translation, summarisation and question answering. OpenAI released it in stages (117M, 345M, 762M, 1.5B) because of misuse concerns.

Note on the size: OpenAI's release notes call the smallest model 117M, while the Hugging Face card calls the released small model 124M. They count tied parameters differently. Treat it as about 120M.

### GPT-3 (2020): in-context few-shot learning

GPT-3 is the same architecture at 175B parameters: 96 layers, `d_model` 12288, 96 heads, 2048 context, 300B training tokens. Eight sizes were trained from 125M to 175B to measure scaling (Table 2.1 of https://arxiv.org/abs/2005.14165). The 175B model used alternating dense and locally banded sparse attention layers, and was 10× larger than any previous non-sparse language model.

The training mix (Table 2.2): 410B tokens of filtered Common Crawl at 60% weight, 19B WebText2 at 22%, 12B Books1 at 8%, 55B Books2 at 8%, 3B Wikipedia at 3%. Training compute was 3.14e23 FLOPs, or 3,640 petaflop/s-days (Appendix D of the report).

The headline is not a benchmark number but a usage mode: zero-shot, one-shot and few-shot evaluation with no gradient updates. For a typical dataset, 10–100 demonstrations fit in the 2048-token context (report §2). Performance improved smoothly with model size, and few-shot curves rose faster than zero-shot ones, which the authors interpret as more efficient in-context learning at larger scale. It still struggled on some NLI and reading-comprehension sets (ANLI, RACE, QuAC).

### GPT-4 (2023): multimodal, aligned, undisclosed

GPT-4's technical report is explicit about what it is: "GPT-4 is a Transformer-based model pre-trained to predict the next token in a document", with a post-training alignment stage (https://arxiv.org/abs/2303.08774). It accepts image and text inputs and emits text. It passes a simulated bar exam around the top 10% of test takers, against roughly the bottom 10% for GPT-3.5 (https://openai.com/index/gpt-4-research/).

What was published: 8,192-token context, a 32,768-token variant, multimodal input, RLHF post-training, and "predictable scaling" (final loss predicted from models trained with far less compute). What was not published: parameter count, layer count, width, heads, data, and training compute. The report says the decision reflects "the competitive landscape and the safety implications of large-scale models" (as quoted at https://en.wikipedia.org/wiki/GPT-4). Any specific parameter count you see for GPT-4 is an outside estimate, not an OpenAI disclosure.

So the "???" in the title is the honest answer for GPT-4. The curve is 117M → 1.5B → 175B → unknown.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Log-scale parameter curve: GPT-1 117 million in 2018, GPT-2 1.5 billion in 2019, GPT-3 175 billion in 2020, then a dashed line to a question mark for GPT-4 in 2023, whose size was not published.">
<text class="s m" x="20" y="26">parameters, log scale</text>
<path class="ln" d="M70,30 V250"/>
<path class="ln" d="M70,250 H460"/>
<path class="gr dash" d="M70,250 H460"/>
<path class="gr dash" d="M70,197.5 H460"/>
<path class="gr dash" d="M70,145 H460"/>
<path class="gr dash" d="M70,92.5 H460"/>
<path class="gr dash" d="M70,40 H460"/>
<text class="s m" x="64" y="254" text-anchor="end">100M</text>
<text class="s m" x="64" y="201.5" text-anchor="end">1B</text>
<text class="s m" x="64" y="149" text-anchor="end">10B</text>
<text class="s m" x="64" y="96.5" text-anchor="end">100B</text>
<text class="s m" x="64" y="44" text-anchor="end">1T</text>
<text class="s m" x="90" y="270" text-anchor="middle">2018</text>
<text class="s m" x="160" y="270" text-anchor="middle">2019</text>
<text class="s m" x="230" y="270" text-anchor="middle">2020</text>
<text class="s m" x="300" y="270" text-anchor="middle">2021</text>
<text class="s m" x="370" y="270" text-anchor="middle">2022</text>
<text class="s m" x="440" y="270" text-anchor="middle">2023</text>
<text class="s m" x="20" y="270">year</text>
<path class="la" d="M90,246.4 L160,188.3 L230,79.7"/>
<path class="la dash" d="M230,79.7 L440,50"/>
<circle class="fa" cx="90" cy="246.4" r="4"/>
<circle class="fa" cx="160" cy="188.3" r="4"/>
<circle class="fa" cx="230" cy="79.7" r="4"/>
<circle class="fm" cx="440" cy="50" r="5"/>
<text class="s" x="90" y="232" text-anchor="middle">GPT-1 117M</text>
<text class="s" x="160" y="174" text-anchor="middle">GPT-2 1.5B</text>
<text class="s" x="230" y="65" text-anchor="middle">GPT-3 175B</text>
<text class="s" x="440" y="34" text-anchor="middle">GPT-4 ?</text>
<text class="s m" x="440" y="22" text-anchor="middle">size not published</text>
<text class="s ok" x="90" y="288" text-anchor="middle">fine-tune</text>
<text class="s ok" x="160" y="288" text-anchor="middle">zero-shot</text>
<text class="s ok" x="230" y="288" text-anchor="middle">few-shot</text>
<text class="s ok" x="440" y="288" text-anchor="middle">multimodal</text>
</svg>
<figcaption>Each generation multiplied the parameter count by about 10–120 and changed how the model was used; GPT-4's size was never disclosed.</figcaption>
</figure>

## Scaling laws: why the curve was predictable

Two papers bracket GPT-3's design.

**Kaplan et al. (2020)** measured cross-entropy loss for Transformer language models across many sizes and found power laws in parameters `N`, data `D` and compute `C` (https://arxiv.org/abs/2001.08361). Two practical conclusions: bigger models are more sample-efficient, and under a fixed compute budget you should train a very large model on a modest amount of data and stop before convergence. GPT-3 followed that advice: 175B parameters on 300B tokens.

**Hoffmann et al. (2022), "Chinchilla"**, retrained more than 400 models from 70M to 16B parameters on 5B to 500B tokens and found the scaling coefficients were misallocated (https://arxiv.org/abs/2203.15556). For compute-optimal training, parameters and tokens should grow equally: about 20 tokens per parameter. Their 70B model on 1.4T tokens beat Gopher (280B), GPT-3 (175B), Jurassic-1 and Megatron-Turing NLG.

The arithmetic for GPT-3: 175B × 20 = 3.5T tokens, versus the 300B it saw. By the Chinchilla rule GPT-3 was undertrained by more than 10×. That does not erase GPT-3's result; it says the same compute could have produced a better model. Later models in the family are widely believed to have followed the data-heavy direction, but GPT-4's numbers are not public.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A four column summary: GPT-1 117 million parameters, 512 context, fine-tune; GPT-2 1.5 billion, 1024, zero-shot; GPT-3 175 billion, 2048, few-shot; GPT-4 not published, 8192 or 32768, chat with RLHF. The next-token objective row is the same for all four.">
<text class="s m" x="92" y="30" text-anchor="end"></text>
<text class="s h" x="145" y="30" text-anchor="middle">GPT-1</text>
<text class="s h" x="235" y="30" text-anchor="middle">GPT-2</text>
<text class="s h" x="325" y="30" text-anchor="middle">GPT-3</text>
<text class="s h" x="415" y="30" text-anchor="middle">GPT-4</text>
<text class="s m" x="92" y="64" text-anchor="end">params</text>
<rect class="bx" x="100" y="44" width="90" height="32"/><text class="s" x="145" y="64" text-anchor="middle">117M</text>
<rect class="bx" x="190" y="44" width="90" height="32"/><text class="s" x="235" y="64" text-anchor="middle">1.5B</text>
<rect class="bx" x="280" y="44" width="90" height="32"/><text class="s" x="325" y="64" text-anchor="middle">175B</text>
<rect class="bxw dash" x="370" y="44" width="90" height="32"/><text class="s wa" x="415" y="64" text-anchor="middle">?</text>
<text class="s m" x="92" y="100" text-anchor="end">context</text>
<rect class="bx" x="100" y="80" width="90" height="32"/><text class="s" x="145" y="100" text-anchor="middle">512</text>
<rect class="bx" x="190" y="80" width="90" height="32"/><text class="s" x="235" y="100" text-anchor="middle">1024</text>
<rect class="bx" x="280" y="80" width="90" height="32"/><text class="s" x="325" y="100" text-anchor="middle">2048</text>
<rect class="bx" x="370" y="80" width="90" height="32"/><text class="s" x="415" y="100" text-anchor="middle">8K / 32K</text>
<text class="s m" x="92" y="136" text-anchor="end">usage</text>
<rect class="bx" x="100" y="116" width="90" height="32"/><text class="s" x="145" y="136" text-anchor="middle">fine-tune</text>
<rect class="bx" x="190" y="116" width="90" height="32"/><text class="s" x="235" y="136" text-anchor="middle">zero-shot</text>
<rect class="bx" x="280" y="116" width="90" height="32"/><text class="s" x="325" y="136" text-anchor="middle">few-shot</text>
<rect class="bx" x="370" y="116" width="90" height="32"/><text class="s" x="415" y="136" text-anchor="middle">chat + RLHF</text>
<text class="s m" x="92" y="172" text-anchor="end">data</text>
<rect class="bx" x="100" y="152" width="90" height="32"/><text class="s" x="145" y="172" text-anchor="middle">books</text>
<rect class="bx" x="190" y="152" width="90" height="32"/><text class="s" x="235" y="172" text-anchor="middle">web text</text>
<rect class="bx" x="280" y="152" width="90" height="32"/><text class="s" x="325" y="172" text-anchor="middle">web + books</text>
<rect class="bxw dash" x="370" y="152" width="90" height="32"/><text class="s wa" x="415" y="172" text-anchor="middle">not published</text>
<text class="s m" x="92" y="208" text-anchor="end">objective</text>
<rect class="bxo" x="100" y="188" width="90" height="32"/><text class="s ok" x="145" y="208" text-anchor="middle">next-token</text>
<rect class="bxo" x="190" y="188" width="90" height="32"/><text class="s ok" x="235" y="208" text-anchor="middle">next-token</text>
<rect class="bxo" x="280" y="188" width="90" height="32"/><text class="s ok" x="325" y="208" text-anchor="middle">next-token</text>
<rect class="bxo" x="370" y="188" width="90" height="32"/><text class="s ok" x="415" y="208" text-anchor="middle">next-token</text>
<text class="s m" x="240" y="246" text-anchor="middle">the objective is the one row that never changed</text>
<text class="s m" x="240" y="262" text-anchor="middle">scale, context, data and post-training did the rest</text>
</svg>
<figcaption>Four generations: the loss stayed next-token cross-entropy while parameters, context, data and usage changed.</figcaption>
</figure>

## What actually changed

- **Scale.** 117M → 1.5B is about 13×; 1.5B → 175B is about 117×. Each step cost roughly 10× to 100× more compute.
- **Data.** Books (5 GB) → web text (40 GB) → mixed web, books and Wikipedia (300B tokens seen) → undisclosed web-scale plus licensed data.
- **Context.** 512 → 1024 → 2048 → 8192/32768. Longer context is what makes in-context learning practical: more demonstrations and longer prompts fit.
- **Usage.** Fine-tune → prompt → in-context examples → conversation and alignment. GPT-4's capability still comes mostly from pre-training; the GPT-4 page notes that RLHF steers the model and does not improve exam performance.
- **Architecture.** The decoder block stayed. Normalisation moved, attention variants appeared (sparse attention in GPT-3), and later models likely changed more, but none of that is needed to explain the family's trajectory.

## Common confusions

- **GPT-2 is not one model.** The family is 117M, 345M, 762M and 1.5B; "GPT-2" in a paper usually means the 1.5B XL.
- **GPT-3 is not ChatGPT.** ChatGPT is a later instruct-tuned and RLHF-aligned model built on the GPT-3 line. In-context learning and alignment are different steps.
- **GPT-4's parameter count is unknown.** The technical report deliberately omits it. Estimates (1T, 1.76T, others) come from outside analyses and are not confirmed.
- **"Decoder-only" is about the mask, not about being unable to understand.** A causal model can still classify, extract and answer; it just cannot attend forward.
- **Few-shot is not learning in the gradient sense.** No weights change during a prompt; the model conditions on the demonstrations.
- **Bigger is not automatically better per unit of compute.** Chinchilla showed that the parameter/token split matters, and GPT-3 was on the parameter-heavy side.

## Self-check

1. Why must the mask be causal during training, when the model could see the whole sentence?
2. For a 1,000-token sequence, how many next-token losses does one forward pass produce?
3. GPT-2 XL has 48 layers and 1600 width; GPT-3 has 96 layers and 12288. Roughly how much bigger is GPT-3 in parameters?
4. Why does generation need a loop while training does not?
5. What did Chinchilla change about the scaling recipe?

Answers: (1) to match generation, where the future does not exist, and to prevent copying the target; (2) 999; (3) about 117× (175B / 1.5B); (4) each sampled token becomes part of the next input, so the steps are dependent, while training knows all targets at once; (5) scale tokens with parameters (about 20 tokens per parameter), not parameters alone.

## Sources

- Radford et al., *Improving Language Understanding by Generative Pre-Training* (GPT-1), 2018: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
- OpenAI, "Improving language understanding with unsupervised learning", 2018: https://openai.com/index/language-unsupervised/
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- OpenAI, "Better language models and their implications", 2019: https://openai.com/index/better-language-models/
- Hugging Face, GPT-2 model card: https://huggingface.co/openai-community/gpt2
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3), 2020: https://arxiv.org/abs/2005.14165
- OpenAI, *GPT-4 Technical Report*, 2023: https://arxiv.org/abs/2303.08774
- OpenAI, "GPT-4", 2023: https://openai.com/index/gpt-4-research/
- Kaplan et al., *Scaling Laws for Neural Language Models*, 2020: https://arxiv.org/abs/2001.08361
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla), 2022: https://arxiv.org/abs/2203.15556
- Holtzman et al., *The Curious Case of Neural Text Degeneration* (nucleus sampling), 2019: https://arxiv.org/abs/1904.09751
- Wikipedia, GPT-1 / GPT-2 / GPT-3 / GPT-4 (cross-checks for size tables and release history): https://en.wikipedia.org/wiki/GPT-1

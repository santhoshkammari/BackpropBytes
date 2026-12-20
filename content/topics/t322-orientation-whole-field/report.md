# 322 — Orientation: the whole field in one place

**Part:** 09 Large Language Models > Pretraining — Data, Objective & Scaling > Orientation
**Status:** done
**Started:** 2026-12-20
**Method:** textbook map → primary sources → notes

## What an LLM is

A large language model is a neural network trained to predict the next token of text, at a scale where the same network also learns grammar, facts, style, code and a good deal of reasoning. Three ingredients do the work:

1. **Architecture** — almost always a decoder-only Transformer: stacked blocks of causal self-attention and a feed-forward network, with residual connections and normalization ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)).
2. **Objective** — cross-entropy on the next token, averaged over every position. No labels are needed: the text supplies them.
3. **Scale** — data, parameters and compute together. GPT-3 had 175B parameters and 300B training tokens ([Brown et al., 2020](https://arxiv.org/abs/2005.14165)); Llama 3 405B used 15.6T tokens ([Dubey et al., 2024](https://arxiv.org/abs/2407.21783)); DeepSeek-V3 has 671B total parameters (37B active per token) and 14.8T tokens ([DeepSeek-AI, 2024](https://arxiv.org/abs/2412.19437)).

Everything else in Part 09 modifies, compresses, serves or prompts that pretrained base model. Keeping that sentence in mind is the point of this page.

## The textbook map: six chapters

The topic is anchored on *Foundations of Large Language Models* by Tong Xiao and Jingbo Zhu ([arXiv:2501.09223](https://arxiv.org/abs/2501.09223)). Its preface says the book is deliberately foundational rather than a survey of every frontier method, and it is organized into six chapters. Each chapter answers one question, and those six questions are a good map of the whole field.

| Chapter | Question it answers | Core material | Where this part covers it |
|---|---|---|---|
| 1. Pre-training | What is the model trained on before any task? | unsupervised / supervised / self-supervised pretraining; decoder-only CLM; encoder-only MLM; encoder-decoder pretraining; BERT as the worked example | Topics 323, 324 |
| 2. Generative models | How is an LLM built and scaled? | decoder-only Transformers; training; fine-tuning and application; alignment; prompting; distributed training; scaling laws; long-sequence modeling | Topics 325, 326, 327 |
| 3. Prompting | How do we steer it? | prompt design; in-context learning; chain of thought; problem decomposition; self-refinement; ensembling; automatic prompt optimization | Building With LLMs |
| 4. Alignment | How do we make it follow us? | instruction alignment and SFT; data construction; RLHF and reward models; DPO; automatic preference data; inference-time alignment | Post-Training |
| 5. Inference | How do we run it? | prefilling and decoding; decoding algorithms; metrics; prefix caching, batching, parallelism; inference-time scaling | Inference & Serving |
| 6. Reasoning | How do we make it think? | reasoning via prompting; inference-time compute; sampling and search; verification; learning to reason; evaluation; open issues | Reasoning & Frontiers |

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Six boxes, one per chapter of the textbook: pre-training asks what the objective is; generative models asks how we train and scale; prompting asks how we steer; alignment asks how we align; inference asks how we run it fast; reasoning asks how we make it reason.">
<text class="h" x="20" y="22">Foundations of LLMs: six chapters</text>
<rect class="bxa" x="20" y="44" width="210" height="64" rx="6"/>
<text x="32" y="68">1 · Pre-training</text>
<text class="s m" x="32" y="90">what is the objective?</text>
<rect class="bx" x="250" y="44" width="210" height="64" rx="6"/>
<text x="262" y="68">2 · Generative models</text>
<text class="s m" x="262" y="90">how do we train and scale?</text>
<rect class="bx" x="20" y="126" width="210" height="64" rx="6"/>
<text x="32" y="150">3 · Prompting</text>
<text class="s m" x="32" y="172">how do we steer it?</text>
<rect class="bx" x="250" y="126" width="210" height="64" rx="6"/>
<text x="262" y="150">4 · Alignment</text>
<text class="s m" x="262" y="172">how do we align it?</text>
<rect class="bx" x="20" y="208" width="210" height="64" rx="6"/>
<text x="32" y="232">5 · Inference</text>
<text class="s m" x="32" y="254">how do we run it fast?</text>
<rect class="bxo" x="250" y="208" width="210" height="64" rx="6"/>
<text x="262" y="232">6 · Reasoning</text>
<text class="s m" x="262" y="254">how do we make it reason?</text>
</svg>
<figcaption>Six questions, one per chapter: they run from building the model to steering, aligning, serving and finally making it reason.</figcaption>
</figure>

The book's own arc is the same as the site's: pretraining first, then the model, then how you talk to it, then how you correct it, then how you run it, then how you push it to think longer.

## One objective, three flavors

Chapter 1 of the textbook makes the central design choice explicit: pretraining is self-supervised, and the architecture decides what the mask looks like ([Xiao & Zhu, 2026](https://arxiv.org/abs/2501.09223)).

| Architecture | Objective | Attention | Strength | Examples |
|---|---|---|---|---|
| Encoder-only | masked language modeling (MLM) | bidirectional | classification, retrieval, embeddings | BERT, RoBERTa |
| Decoder-only | causal language modeling (CLM) | causal, left to right | generation, chat, code, reasoning | GPT, LLaMA, DeepSeek |
| Encoder-decoder | span corruption / prefix LM | bidirectional encoder + causal decoder | translation, summarization | T5, BART |

CLM trains position `t` to predict token `t+1` while attending only to `≤ t`; the shift trick drops the last logit and the first label so predictions and labels line up. MLM hides a fraction of tokens (BERT: 15%, split 80/10/10 between `[MASK]`, a random token and the original) and predicts them from both sides; only the masked positions produce loss. Span corruption, used by T5, masks contiguous spans and makes the decoder reconstruct them, so the encoder input is short and the target is compact ([Devlin et al., 2018](https://arxiv.org/abs/1810.04805); [Raffel et al., 2019](https://arxiv.org/abs/1910.10683)).

<figure class="dg">
<svg viewBox="0 0 480 206" role="img" aria-label="Three five by five attention masks. Causal LM is lower triangular, masked LM is fully filled, and prefix or encoder-decoder is fully filled inside a two-token prefix and causal after it.">
<text class="h" x="20" y="22">The mask is the objective</text>
<text class="s" x="70" y="44" text-anchor="middle">CLM</text>
<text class="s" x="230" y="44" text-anchor="middle">MLM</text>
<text class="s" x="390" y="44" text-anchor="middle">Prefix / enc-dec</text>
<rect class="fa" x="30" y="54" width="14" height="14"/><rect class="bx" x="46" y="54" width="14" height="14"/><rect class="bx" x="62" y="54" width="14" height="14"/><rect class="bx" x="78" y="54" width="14" height="14"/><rect class="bx" x="94" y="54" width="14" height="14"/>
<rect class="fa" x="30" y="70" width="14" height="14"/><rect class="fa" x="46" y="70" width="14" height="14"/><rect class="bx" x="62" y="70" width="14" height="14"/><rect class="bx" x="78" y="70" width="14" height="14"/><rect class="bx" x="94" y="70" width="14" height="14"/>
<rect class="fa" x="30" y="86" width="14" height="14"/><rect class="fa" x="46" y="86" width="14" height="14"/><rect class="fa" x="62" y="86" width="14" height="14"/><rect class="bx" x="78" y="86" width="14" height="14"/><rect class="bx" x="94" y="86" width="14" height="14"/>
<rect class="fa" x="30" y="102" width="14" height="14"/><rect class="fa" x="46" y="102" width="14" height="14"/><rect class="fa" x="62" y="102" width="14" height="14"/><rect class="fa" x="78" y="102" width="14" height="14"/><rect class="bx" x="94" y="102" width="14" height="14"/>
<rect class="fa" x="30" y="118" width="14" height="14"/><rect class="fa" x="46" y="118" width="14" height="14"/><rect class="fa" x="62" y="118" width="14" height="14"/><rect class="fa" x="78" y="118" width="14" height="14"/><rect class="fa" x="94" y="118" width="14" height="14"/>
<rect class="fa" x="190" y="54" width="14" height="14"/><rect class="fa" x="206" y="54" width="14" height="14"/><rect class="fa" x="222" y="54" width="14" height="14"/><rect class="fa" x="238" y="54" width="14" height="14"/><rect class="fa" x="254" y="54" width="14" height="14"/>
<rect class="fa" x="190" y="70" width="14" height="14"/><rect class="fa" x="206" y="70" width="14" height="14"/><rect class="fa" x="222" y="70" width="14" height="14"/><rect class="fa" x="238" y="70" width="14" height="14"/><rect class="fa" x="254" y="70" width="14" height="14"/>
<rect class="fa" x="190" y="86" width="14" height="14"/><rect class="fa" x="206" y="86" width="14" height="14"/><rect class="fa" x="222" y="86" width="14" height="14"/><rect class="fa" x="238" y="86" width="14" height="14"/><rect class="fa" x="254" y="86" width="14" height="14"/>
<rect class="fa" x="190" y="102" width="14" height="14"/><rect class="fa" x="206" y="102" width="14" height="14"/><rect class="fa" x="222" y="102" width="14" height="14"/><rect class="fa" x="238" y="102" width="14" height="14"/><rect class="fa" x="254" y="102" width="14" height="14"/>
<rect class="fa" x="190" y="118" width="14" height="14"/><rect class="fa" x="206" y="118" width="14" height="14"/><rect class="fa" x="222" y="118" width="14" height="14"/><rect class="fa" x="238" y="118" width="14" height="14"/><rect class="fa" x="254" y="118" width="14" height="14"/>
<rect class="fa" x="350" y="54" width="14" height="14"/><rect class="fa" x="366" y="54" width="14" height="14"/><rect class="bx" x="382" y="54" width="14" height="14"/><rect class="bx" x="398" y="54" width="14" height="14"/><rect class="bx" x="414" y="54" width="14" height="14"/>
<rect class="fa" x="350" y="70" width="14" height="14"/><rect class="fa" x="366" y="70" width="14" height="14"/><rect class="bx" x="382" y="70" width="14" height="14"/><rect class="bx" x="398" y="70" width="14" height="14"/><rect class="bx" x="414" y="70" width="14" height="14"/>
<rect class="fa" x="350" y="86" width="14" height="14"/><rect class="fa" x="366" y="86" width="14" height="14"/><rect class="fa" x="382" y="86" width="14" height="14"/><rect class="bx" x="398" y="86" width="14" height="14"/><rect class="bx" x="414" y="86" width="14" height="14"/>
<rect class="fa" x="350" y="102" width="14" height="14"/><rect class="fa" x="366" y="102" width="14" height="14"/><rect class="fa" x="382" y="102" width="14" height="14"/><rect class="fa" x="398" y="102" width="14" height="14"/><rect class="bx" x="414" y="102" width="14" height="14"/>
<rect class="fa" x="350" y="118" width="14" height="14"/><rect class="fa" x="366" y="118" width="14" height="14"/><rect class="fa" x="382" y="118" width="14" height="14"/><rect class="fa" x="398" y="118" width="14" height="14"/><rect class="fa" x="414" y="118" width="14" height="14"/>
<text class="s m" x="70" y="156" text-anchor="middle">left side only</text>
<text class="s m" x="230" y="156" text-anchor="middle">both sides</text>
<text class="s m" x="390" y="156" text-anchor="middle">prefix sees both, then causal</text>
<text class="s m" x="20" y="184">rows = position that predicts; columns = position it may attend to;</text>
<text class="s m" x="20" y="200">filled = visible, empty = masked to −∞ before softmax.</text>
</svg>
<figcaption>The mask decides what each position may see, and that single choice separates the three pretraining families.</figcaption>
</figure>

Decoder-only CLM won for LLMs because generation is the product and one architecture scales cleanly: one objective, one pipeline ([Xiao & Zhu, 2026](https://arxiv.org/abs/2501.09223)). Encoder-only models still own embeddings and classification, and encoder-decoder models remain strong for translation and other structured sequence-to-sequence work.

## The scaling story

For a fixed compute budget `C`, training cost is roughly

```text
C ≈ 6 · N · D        N = parameters, D = training tokens
```

(the factor 6 is forward plus backward, roughly 2 + 4 FLOPs per parameter per token).

Kaplan et al. found clean power laws: loss falls as `N^-0.076`, `D^-0.095` and `C^-0.050`, with no sign of a ceiling ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361)). Their recommendation was to grow parameters faster than data. Two years later, Hoffmann et al. trained over 400 models from 70M to 16B parameters and concluded the opposite: parameters and tokens should grow in equal proportion, at roughly **20 tokens per parameter** ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)).

```text
Chinchilla rule:  D ≈ 20 · N
with C ≈ 6ND  →  N ∝ √C  and  D ∝ √C
```

The proof was Chinchilla itself: 70B parameters on 1.4T tokens, using the same compute as Gopher (280B parameters, 300B tokens), and it beat Gopher nearly everywhere ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)). GPT-3, at 175B parameters and 300B tokens, was trained on about 12× fewer tokens than the rule recommends.

| Run | Parameters | Tokens | Tokens / parameter |
|---|---:|---:|---:|
| GPT-3 | 175B | 300B | 1.7 |
| Gopher | 280B | 300B | 1.1 |
| Chinchilla | 70B | 1.4T | 20 |
| Llama 3 (flagship) | 405B | 15.6T | ~38 |
| Llama 3 8B (arithmetic from 15T tokens) | 8B | 15T | ~1,875 |

The right-hand column is not a mistake. Once inference cost matters, the optimal point moves: a smaller model trained far past Chinchilla is cheaper to serve, so Meta deliberately overtrained Llama 3 (about 15T tokens) ([Dubey et al., 2024](https://arxiv.org/abs/2407.21783)). The syllabus calls this "beyond Chinchilla-optimal": you pay extra training FLOPs once to save inference FLOPs forever.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Log-log sketch of training tokens against parameters. The line D equals 20 N is compute-optimal. GPT-3 at 175B parameters and 300B tokens sits far below it; Chinchilla at 70B and 1.4T sits on it; Llama 3 8B at 15T tokens sits far above it on purpose.">
<text class="h" x="20" y="22">Compute-optimal, then deliberately overtrained</text>
<path class="ln" d="M70,250 V60 H450"/>
<text class="s m" x="70" y="270" text-anchor="middle">small N</text>
<text class="s m" x="260" y="270" text-anchor="middle">parameters N (log)</text>
<text class="s m" x="450" y="270" text-anchor="middle">large N</text>
<text class="s m" x="20" y="56">tokens D (log)</text>
<text class="s m" x="20" y="244">few</text>
<text class="s m" x="20" y="76">many</text>
<path class="la" d="M100,232 L440,88"/>
<text class="s ac" x="108" y="242">D = 20 · N</text>
<circle class="fw" cx="350" cy="232" r="5"/>
<text class="s wa" x="340" y="222" text-anchor="end">GPT-3: 175B / 300B</text>
<circle class="fo" cx="240" cy="173" r="5"/>
<text class="s ok" x="252" y="196">Chinchilla: 70B / 1.4T</text>
<circle class="fa" cx="140" cy="86" r="5"/>
<text class="s ac" x="152" y="82">Llama 3 8B: 15T</text>
<text class="s m" x="152" y="98">about 1,875 tokens per parameter</text>
<text class="s m" x="100" y="290">below: undertrained · above: paying training to save inference</text>
</svg>
<figcaption>The same budget line, read three ways: Kaplan-era models sat below it, Chinchilla sat on it, and modern open models sit far above it on purpose.</figcaption>
</figure>

Once data is the constraint, the game changes again: the public text supply is finite, so labs repeat epochs, add code and multimodal data, or generate synthetic data, with diminishing returns (and, for synthetic data, the risk of model collapse) ([Muennighoff et al., 2023](https://arxiv.org/abs/2305.16264)).

## Architecture in one screen

The converged decoder block is small enough to write down:

```text
tokens → embedding + position
  × L blocks:
    x = x + Attention(Norm(x))      # causal; RoPE on q,k; GQA/MLA for fewer KV heads
    x = x + SwiGLU(Norm(x))         # feed-forward, often MoE instead of dense
  → final Norm → LM head (often tied to the embedding) → logits over V
```

- **RoPE** rotates query and key vectors by an angle proportional to position, so attention scores depend on relative distance ([Su et al., 2021](https://arxiv.org/abs/2104.09864)).
- **GQA** keeps several query heads per key/value head, cutting the KV cache and decode bandwidth versus multi-head attention; MQA is the extreme case with one KV head ([Ainslie et al., 2023](https://arxiv.org/abs/2305.13245)).
- **MoE** replaces the dense feed-forward with a router and many experts, so total parameters grow while active parameters per token stay small: DeepSeek-V3 has 671B total and 37B active ([DeepSeek-AI, 2024](https://arxiv.org/abs/2412.19437)).
- **MLA** (DeepSeek) compresses keys and values into a latent vector, which is another way to shrink the KV cache ([DeepSeek-AI, 2024](https://arxiv.org/abs/2412.19437)).

## Making it cheap and fast

Two different problems: fit the model, then run it.

**Fit it (compression).** Post-training quantization stores weights in fewer bits: GPTQ quantizes layer by layer using a second-order reconstruction objective ([Frantar et al., 2022](https://arxiv.org/abs/2210.17323)), AWQ protects the small set of activation-salient weights ([Lin et al., 2023](https://arxiv.org/abs/2306.00978)), and FP8/NVFP4 are now native hardware formats. Pruning removes weights or structures; distillation trains a small student on a large teacher's outputs.

**Run it (serving).** Decoding is memory-bound: each new token reads all weights and the whole KV cache to produce one token. The KV cache size for one sequence is

```text
KV bytes = 2 · L · H_kv · d_head · T · bytes_per_element
```

For `L = 32` layers, `H_kv = 8` KV heads, `d_head = 128`, `T = 8192` tokens and bf16 (2 bytes):

```text
2 · 32 · 8 · 128 · 8192 · 2 = 1,073,741,824 bytes ≈ 1 GiB per sequence
```

That number is why the serving section exists. PagedAttention stores the KV cache in fixed-size blocks with a page table, the way an OS manages virtual memory, so it can be allocated on demand and shared; vLLM reports near-zero KV memory waste and much higher throughput ([Kwon et al., 2023](https://arxiv.org/abs/2309.06180)). Continuous batching keeps the GPU busy across requests, and speculative decoding drafts several tokens and verifies them in one pass, which is exact (same output distribution) but faster when the draft is good ([Leviathan et al., 2022](https://arxiv.org/abs/2211.17192)).

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="A request's logical KV blocks 0, 1 and 2 map through a block table to physical pages 7, 1 and 4, which are not next to each other. Physical memory has eight equal pages: three used by request A, one shared with request B, and four free.">
<text class="h" x="20" y="22">PagedAttention: logical blocks, physical pages</text>
<rect class="bx" x="20" y="46" width="70" height="32" rx="4"/><text class="s" x="55" y="67" text-anchor="middle">block 0</text>
<rect class="bx" x="20" y="90" width="70" height="32" rx="4"/><text class="s" x="55" y="111" text-anchor="middle">block 1</text>
<rect class="bx" x="20" y="134" width="70" height="32" rx="4"/><text class="s" x="55" y="155" text-anchor="middle">block 2</text>
<text class="s m" x="55" y="188" text-anchor="middle">logical</text>
<path class="ln" d="M90,62 H150" marker-end="url(#t322p1a)"/>
<path class="ln" d="M90,106 H150" marker-end="url(#t322p1a)"/>
<path class="ln" d="M90,150 H150" marker-end="url(#t322p1a)"/>
<text class="s mono" x="155" y="67">page 7</text>
<text class="s mono" x="155" y="111">page 1</text>
<text class="s mono" x="155" y="155">page 4</text>
<text class="s m" x="120" y="188" text-anchor="middle">block table</text>
<rect class="bx dash" x="250" y="46" width="50" height="38" rx="3"/><text class="s m" x="275" y="69" text-anchor="middle">p0</text>
<rect class="bxa" x="304" y="46" width="50" height="38" rx="3"/><text class="s" x="329" y="69" text-anchor="middle">p1</text>
<rect class="bxo" x="358" y="46" width="50" height="38" rx="3"/><text class="s" x="383" y="69" text-anchor="middle">p2</text>
<rect class="bx dash" x="412" y="46" width="50" height="38" rx="3"/><text class="s m" x="437" y="69" text-anchor="middle">p3</text>
<rect class="bxa" x="250" y="90" width="50" height="38" rx="3"/><text class="s" x="275" y="113" text-anchor="middle">p4</text>
<rect class="bx dash" x="304" y="90" width="50" height="38" rx="3"/><text class="s m" x="329" y="113" text-anchor="middle">p5</text>
<rect class="bx dash" x="358" y="90" width="50" height="38" rx="3"/><text class="s m" x="383" y="113" text-anchor="middle">p6</text>
<rect class="bxa" x="412" y="90" width="50" height="38" rx="3"/><text class="s" x="437" y="113" text-anchor="middle">p7</text>
<text class="s m" x="250" y="150">blue = request A · green = shared</text>
<text class="s m" x="250" y="168">dashed = free</text>
<text class="s m" x="20" y="218">Logical blocks stay contiguous; physical pages do not.</text>
<text class="s m" x="20" y="240">Every page is one size, so there is no external fragmentation,</text>
<text class="s m" x="20" y="262">and pages can be shared between requests.</text>
<defs><marker id="t322p1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The block table is the indirection: a request sees contiguous blocks, while physical memory is allocated page by page and can be shared.</figcaption>
</figure>

## Putting it to work

Once a model is served, the application layer is about controlling the token stream: prompting, structured output, context management, retrieval and tool use. Prompting starts with anatomy (system, user, assistant, examples) and moves to chain of thought, decomposition, self-refinement and automatic prompt optimization ([Wei et al., 2022](https://arxiv.org/abs/2201.11903); [Xiao & Zhu, 2026](https://arxiv.org/abs/2501.09223)). RAG grounds answers in retrieved documents instead of weights ([Lewis et al., 2020](https://arxiv.org/abs/2005.11401)), and structured output constrains decoding to a schema so the result is machine-readable. Code, long-form writing, multilingual and multimodal inputs are the same problem with different constraints on the token stream.

## Judging and trusting it

Evaluation is how any of this is believed. Perplexity is the original metric; MMLU and friends are the standard benchmarks ([Hendrycks et al., 2020](https://arxiv.org/abs/2009.03300)); human preference and LLM-as-judge fill the gaps. Two failure modes deserve their own sections: contamination (test items leaked into training data) and Goodhart's law (optimizing a benchmark stops optimizing the thing it measured). Safety work red-teams, mitigates toxicity and bias, and sets deployment policies; interpretability tries to open the box, with sparse autoencoders one attack on superposition ([Cunningham et al., 2023](https://arxiv.org/abs/2309.08600)).

## Reasoning and the frontier

Reasoning is the last chapter because it changes the cost model. Prompting first: chain of thought asks for intermediate steps ([Wei et al., 2022](https://arxiv.org/abs/2201.11903)), self-consistency samples many paths and votes ([Wang et al., 2022](https://arxiv.org/abs/2203.11171)), tree of thoughts searches over them ([Yao et al., 2023](https://arxiv.org/abs/2305.10601)). Then training: process supervision, RL with verifiable rewards, and GRPO, which normalizes rewards within a group of sampled answers so no value model is needed ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)); DeepSeek-R1 showed reasoning can emerge from RL ([DeepSeek-AI, 2025](https://arxiv.org/abs/2501.12948)); DAPO adds decoupled clipping and dynamic sampling ([Yu et al., 2025](https://arxiv.org/abs/2503.14476)). At inference time, models that think longer convert compute into accuracy. The open questions are real: is the reasoning in the model or in the search, does it memorize or reason, and can it be verified.

<figure class="dg">
<svg viewBox="0 0 480 196" role="img" aria-label="Timeline from 2017 to 2025. Above the line: Transformer in 2017 and DPO in 2023. Below the line: RLHF with a reward model and PPO in 2022, GRPO with verifiable rewards in 2024, and reasoning models with test-time compute in 2025.">
<text class="h" x="20" y="22">How the field's center of gravity moved</text>
<path class="ln" d="M30,100 H456" marker-end="url(#t322p2a)"/>
<circle class="fa" cx="70" cy="100" r="5"/>
<text class="s ac" x="70" y="80" text-anchor="middle">2017</text>
<text class="s" x="70" y="62" text-anchor="middle">Transformer</text>
<circle class="fa" cx="170" cy="100" r="5"/>
<text class="s ac" x="170" y="126" text-anchor="middle">2022</text>
<text class="s" x="170" y="144" text-anchor="middle">RLHF: reward model</text>
<text class="s" x="170" y="160" text-anchor="middle">+ PPO</text>
<circle class="fa" cx="255" cy="100" r="5"/>
<text class="s ac" x="255" y="80" text-anchor="middle">2023</text>
<text class="s" x="255" y="62" text-anchor="middle">DPO: no reward</text>
<text class="s" x="255" y="46" text-anchor="middle">model, no RL loop</text>
<circle class="fa" cx="345" cy="100" r="5"/>
<text class="s ac" x="345" y="126" text-anchor="middle">2024</text>
<text class="s" x="345" y="144" text-anchor="middle">GRPO + RLVR:</text>
<text class="s" x="345" y="160" text-anchor="middle">reward from a checker</text>
<circle class="fo" cx="430" cy="100" r="5"/>
<text class="s ok" x="472" y="80" text-anchor="end">2025</text>
<text class="s" x="472" y="62" text-anchor="end">reasoning models,</text>
<text class="s" x="472" y="46" text-anchor="end">test-time compute</text>
<defs><marker id="t322p2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Pretraining got the capability, then alignment learned to steer it, then preference methods simplified it, then RL on verifiable rewards turned compute at inference into reasoning.</figcaption>
</figure>

## The lineages to know cold

The part's introduction lists six lineages. This is the orientation version of each.

| Lineage | Start | Middle | Today |
|---|---|---|---|
| Scaling laws | Kaplan 2020: power laws, grow parameters | Chinchilla 2022: grow both, ~20 tokens/param | inference-aware overtraining, data wall |
| Alignment | RLHF: reward model + PPO | DPO: preference loss without RL | GRPO/RLVR, verifiable rewards |
| Inference | KV cache | PagedAttention, continuous batching | speculative decoding (EAGLE-3), disaggregated prefill/decode |
| Quantization | GPTQ / AWQ 4-bit weights | FP8 on Hopper | NVFP4 / MXFP4 on Blackwell |
| Prompting | zero/few-shot | chain of thought, self-consistency | structured outputs, context engineering |
| Reasoning | CoT prompting | self-consistency, tree search | reasoning models trained with RL, inference-time scaling |

## How to read this part

- **New to LLMs:** read the long read in this section (*LLM Training — Pretraining, Scaling & Fundamentals*), then topics 323–327 in order. That is pretraining end to end.
- **Here for one question:** the section titles are the map. Data → objective → scaling → training → a model you built yourself.
- **Here for the whole field:** this page plus the six-chapter table is the shortest path. The textbook is the long version, and the site's other parts fill in each chapter.
- **Every topic page** has the same shape: idea, picture, small code, recall questions, key facts. Deep dives like this one hold the longer notes and sources.

## Recall

1. What three ingredients define an LLM, and which one does the pretraining section focus on?
2. What are the three pretraining objectives in the textbook's Chapter 1, and which architecture uses each?
3. What does the Chinchilla rule say, and why do modern models deliberately break it?
4. Why is decoding memory-bound while prefill is compute-bound?
5. Name the six chapters of *Foundations of Large Language Models*.

<details><summary>Answers</summary>

1. Architecture (decoder-only Transformer), objective (next-token cross-entropy) and scale (data, parameters, compute). Pretraining is mostly about the objective and the data/compute.
2. Causal LM for decoder-only, masked LM for encoder-only, span corruption / prefix LM for encoder-decoder.
3. `D ≈ 20N`: scale parameters and tokens equally for compute-optimal training. Serving cost depends on model size, so a smaller model trained on far more tokens is cheaper to run (Llama 3 8B at ~1,875 tokens/parameter).
4. Prefill processes all prompt tokens in parallel, so big matrix multiplies dominate. Decode produces one token at a time and must read all weights plus the KV cache for each token, so memory bandwidth dominates.
5. Pre-training, generative models, prompting, alignment, inference, reasoning.

</details>

## Sources

- Xiao & Zhu, *Foundations of Large Language Models* — https://arxiv.org/abs/2501.09223
- Vaswani et al., *Attention Is All You Need* (2017) — https://arxiv.org/abs/1706.03762
- Devlin et al., *BERT* (2018) — https://arxiv.org/abs/1810.04805
- Raffel et al., *T5* (2019) — https://arxiv.org/abs/1910.10683
- Brown et al., *GPT-3: Language Models are Few-Shot Learners* (2020) — https://arxiv.org/abs/2005.14165
- Kaplan et al., *Scaling Laws for Neural Language Models* (2020) — https://arxiv.org/abs/2001.08361
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022) — https://arxiv.org/abs/2203.15556
- Muennighoff et al., *Scaling Data-Constrained Language Models* (2023) — https://arxiv.org/abs/2305.16264
- Dubey et al., *The Llama 3 Herd of Models* (2024) — https://arxiv.org/abs/2407.21783
- Touvron et al., *LLaMA* (2023) — https://arxiv.org/abs/2302.13971
- DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024) — https://arxiv.org/abs/2412.19437
- Su et al., *RoFormer / RoPE* (2021) — https://arxiv.org/abs/2104.09864
- Ainslie et al., *GQA* (2023) — https://arxiv.org/abs/2305.13245
- Ouyang et al., *InstructGPT / RLHF* (2022) — https://arxiv.org/abs/2203.02155
- Rafailov et al., *Direct Preference Optimization* (2023) — https://arxiv.org/abs/2305.18290
- Bai et al., *Constitutional AI* (2022) — https://arxiv.org/abs/2212.08073
- Hu et al., *LoRA* (2021) — https://arxiv.org/abs/2106.09685
- Dettmers et al., *QLoRA* (2023) — https://arxiv.org/abs/2305.14314
- Shao et al., *DeepSeekMath / GRPO* (2024) — https://arxiv.org/abs/2402.03300
- DeepSeek-AI, *DeepSeek-R1* (2025) — https://arxiv.org/abs/2501.12948
- Yu et al., *DAPO* (2025) — https://arxiv.org/abs/2503.14476
- Lambert et al., *Tülu 3* (2024) — https://arxiv.org/abs/2411.15124
- Wei et al., *Chain-of-Thought Prompting* (2022) — https://arxiv.org/abs/2201.11903
- Wang et al., *Self-Consistency* (2022) — https://arxiv.org/abs/2203.11171
- Yao et al., *Tree of Thoughts* (2023) — https://arxiv.org/abs/2305.10601
- Kwon et al., *PagedAttention / vLLM* (2023) — https://arxiv.org/abs/2309.06180
- Dao et al., *FlashAttention* (2022) — https://arxiv.org/abs/2205.14135
- Frantar et al., *GPTQ* (2022) — https://arxiv.org/abs/2210.17323
- Lin et al., *AWQ* (2023) — https://arxiv.org/abs/2306.00978
- Leviathan et al., *Speculative Decoding* (2022) — https://arxiv.org/abs/2211.17192
- Lewis et al., *RAG* (2020) — https://arxiv.org/abs/2005.11401
- Hendrycks et al., *MMLU* (2020) — https://arxiv.org/abs/2009.03300
- Cunningham et al., *Sparse Autoencoders* (2023) — https://arxiv.org/abs/2309.08600
- Rajbhandari et al., *ZeRO* (2019) — https://arxiv.org/abs/1910.02054
- Shoeybi et al., *Megatron-LM* (2019) — https://arxiv.org/abs/1909.08053
- Huang et al., *GPipe* (2018) — https://arxiv.org/abs/1811.06965
- Radford et al., *CLIP* (2021) — https://arxiv.org/abs/2103.00020
- Reimers & Gurevych, *Sentence-BERT* (2019) — https://arxiv.org/abs/1908.10084
- Wang et al., *E5* (2022) — https://arxiv.org/abs/2212.03533
- Malkov & Yashunin, *HNSW* (2016) — https://arxiv.org/abs/1603.09320
- Besiroglu et al., *Chinchilla Scaling: A Replication Attempt* (2024) — https://arxiv.org/abs/2404.10102
- Zheng et al., *SGLang* (2023) — https://arxiv.org/abs/2312.07104
- OpenAI, *GPT-4 Technical Report* (2023) — https://arxiv.org/abs/2303.08774

# 329 — Family lineages

**Part:** 09 Large Language Models > Architecture & Model Families > Family lineages
**Status:** done
**Method:** read the primary papers (arXiv), pull the numbers from the text, cross-check against model cards and official blogs.

## What a lineage is

A model family is a name plus a design DNA. A **lineage** is the sequence of models that carry it, and the interesting part is the delta between generations: what each release changed, what it kept, and who copied it.

Since 2017 nearly every family has kept the same decoder-only engine: a stack of blocks with causal attention, a feed-forward network, and residual connections. The lineages diverge on everything around the engine:

- **how much data** and how many parameters (the scaling question),
- **what attention does** (full, grouped, latent, sparse, compressed),
- **how the FFN is sparsified** (dense, MoE),
- **how the model is post-trained** (fine-tuning, RLHF, RL with verifiable rewards),
- and **who gets the weights**.

Five lineages carry most of the teaching:

| Family | Maker | The question it answers |
|---|---|---|
| **GPT** | OpenAI | What new capability does scale or a new training signal unlock? |
| **PaLM** | Google | How far does a dense model go at the frontier? |
| **LLaMA** | Meta | What happens when the recipe is open? |
| **DeepSeek** | DeepSeek | How much architecture can you invent on a small budget? |
| **Qwen** | Alibaba | What does a well-engineered open family look like at every size? |

Each family below gets its line: the releases, the numbers from the papers, and the one or two ideas it contributed that everyone else now uses.

## GPT: scale, then alignment, then multimodality

### GPT-1 (June 2018): pre-train, then fine-tune

The first GPT was a proof of transfer. A 12-layer, 768-dim, 12-head decoder-only transformer (117M parameters, 512-token context) was pre-trained on books with a next-token objective, then fine-tuned on each downstream task. Two stages, one architecture. The lesson was that generative pre-training gives a better starting point than training each task from scratch.

### GPT-2 (February 2019): zero-shot

GPT-2 scaled the same recipe 13× to **1.5B parameters** and trained on **WebText**, about 40GB of text scraped from outbound Reddit links. The paper's title is the thesis: *Language Models are Unsupervised Multitask Learners*. With no gradient updates on task data, a prompt alone got summarization, translation and question answering of respectable quality. OpenAI released the weights in stages (117M first, 1.5B months later) because of misuse concerns, which started the public conversation about responsible release.

### GPT-3 (2020): few-shot in-context learning

GPT-3 is the scale jump that changed how people used language models: **175B parameters, 96 layers, 96 heads, d_model 12,288, 2,048-token context, 300B training tokens**, with a family of eight sizes from 125M to 175B. The discovery was **in-context learning**: put a few examples in the prompt and the model infers the task, with no parameter updates. The API-as-product era starts here.

Note the ratio: 300B tokens for 175B parameters is about **1.7 tokens per parameter**. By the Chinchilla standard a year and a half later, GPT-3 was badly undertrained. It was also trained with alternating dense and locally banded sparse attention layers, one of the early sparse-attention bets.

### InstructGPT (2022): alignment as a separate axis

Raw GPT-3 was capable and erratic. InstructGPT added the three-stage RLHF recipe: supervised fine-tuning on demonstrations, a reward model trained on human rankings, then PPO against that reward. The headline result is about preference, not capability: outputs from the **1.3B** InstructGPT were preferred to the **175B** GPT-3. ChatGPT (November 2022) turned that into a product. Following intent is a different axis from raw benchmark score.

### GPT-4, GPT-4o, GPT-5 (2023–2025)

**GPT-4** (March 2023) accepted images as well as text, scored around the top 10% on a simulated bar exam, and was the first GPT whose report said almost nothing: no size, no architecture, no compute, no data. The report explicitly states it contains no further details. Its "predictable scaling" section fit loss from models trained with up to 1,000× less compute.

**GPT-4o** (May 2024) was trained end-to-end across text, vision and audio: one omni model instead of a pipeline of separate encoders. It was faster and cheaper than GPT-4 Turbo and became the default ChatGPT model.

**GPT-5** (August 2025) is a *system*, not a single network: a router decides whether to answer fast or think longer, and specialists do the hard work. OpenAI reported **94.6** on AIME 2025 and **74.9** on SWE-bench Verified. By December 2026 the line is GPT-6.x (GPT-6.3 Astra at the time of writing).

The throughline: the decoder block barely changed across eight years. Each generation added scale, a training signal (fine-tune → in-context → RLHF → reasoning RL), or a modality. Architecture was rarely the headline.

<figure class="dg">
<svg viewBox="0 0 480 288" role="img" aria-label="GPT generations on a vertical spine: GPT-1 adds fine-tuning, GPT-2 zero-shot prompting, GPT-3 few-shot in-context learning, InstructGPT RLHF, and GPT-4 and later multimodality and reasoning.">
<defs><marker id="r329g1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">GPT: same block, new signal each time</text>
<path class="ln" d="M105,34 V262" marker-end="url(#r329g1)"/>
<circle class="fa" cx="105" cy="48" r="5"/>
<text class="s" x="8" y="44">GPT-1</text>
<text class="s m" x="8" y="58">2018</text>
<rect class="bx" x="125" y="33" width="210" height="30" rx="5"/>
<text class="s" x="137" y="52">pre-train, then fine-tune</text>
<text class="s ac" x="348" y="52">117M</text>
<circle class="fa" cx="105" cy="98" r="5"/>
<text class="s" x="8" y="94">GPT-2</text>
<text class="s m" x="8" y="108">2019</text>
<rect class="bx" x="125" y="83" width="210" height="30" rx="5"/>
<text class="s" x="137" y="102">zero-shot prompting</text>
<text class="s ac" x="348" y="102">1.5B</text>
<circle class="fa" cx="105" cy="148" r="5"/>
<text class="s" x="8" y="144">GPT-3</text>
<text class="s m" x="8" y="158">2020</text>
<rect class="bx" x="125" y="133" width="210" height="30" rx="5"/>
<text class="s" x="137" y="152">few-shot in-context</text>
<text class="s ac" x="348" y="152">175B</text>
<circle class="fa" cx="105" cy="198" r="5"/>
<text class="s" x="8" y="194">InstructGPT</text>
<text class="s m" x="8" y="208">2022</text>
<rect class="bx" x="125" y="183" width="210" height="30" rx="5"/>
<text class="s" x="137" y="202">RLHF: follow intent</text>
<text class="s ac" x="348" y="202">1.3B beats 175B</text>
<circle class="fa" cx="105" cy="248" r="5"/>
<text class="s" x="8" y="244">GPT-4/4o/5</text>
<text class="s m" x="8" y="258">2023–25</text>
<rect class="bx" x="125" y="233" width="210" height="30" rx="5"/>
<text class="s" x="137" y="252">multimodal + reasoning</text>
<text class="s m" x="348" y="252">not public</text>
</svg>
<figcaption>Each GPT kept the decoder block and added one training signal; the counts are the ones the papers report.</figcaption>
</figure>

## Scaling laws: why the field changed its mind

The lineage story only makes sense with the two scaling papers in between.

**Kaplan et al. (2020)** measured loss as a power law in parameters `N`, data `D` and compute `C`, across models up to 1.5B parameters. Two conclusions drove the next two years: performance depends strongly on scale and only weakly on shape (aspect ratio, depth/width, heads), so the job is to scale; and `N` should grow faster than `D`. That is the reasoning behind GPT-3 and Gopher (280B).

**Chinchilla (Hoffmann et al., 2022)** trained over 400 models from 70M to 16B parameters on 5B to 500B tokens and redid the allocation: for a fixed compute budget, parameters and training tokens should grow in **equal proportion**. Their 70B Chinchilla, trained on 1.4T tokens, beat Gopher (280B), GPT-3 (175B), Jurassic-1 (178B) and Megatron-Turing NLG (530B). The practical rule became "about 20 tokens per parameter".

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Schematic plane of parameters against training tokens. Kaplan's line climbs steeply, GPT-3 and Gopher sit high with few tokens. Chinchilla's line is shallow, and Chinchilla 70B and LLaMA 65B sit far to the right with 1.4 trillion tokens.">
<defs><marker id="r329s1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">Two answers to "what should grow?"</text>
<path class="ln" d="M60,250 H450" marker-end="url(#r329s1)"/>
<path class="ln" d="M60,250 V40" marker-end="url(#r329s1)"/>
<text class="s m" x="320" y="270">training tokens (log)</text>
<text class="s m" x="16" y="34">parameters (log)</text>
<path class="la" d="M60,250 L160,60"/>
<text class="s ac" x="166" y="58">Kaplan 2020: N grows faster</text>
<path class="lo" d="M60,250 L450,130"/>
<text class="s ok" x="270" y="122">Chinchilla: N and D equally</text>
<circle class="fa" cx="112" cy="150" r="4"/>
<text class="s" x="122" y="155">GPT-3 175B / 300B</text>
<circle class="fa" cx="112" cy="118" r="4"/>
<text class="s" x="122" y="115">Gopher 280B / 300B</text>
<circle class="fo" cx="330" cy="180" r="4"/>
<text class="s" x="280" y="200">Chinchilla 70B · LLaMA 65B</text>
<text class="s m" x="280" y="215">both 1.4T tokens</text>
</svg>
<figcaption>Schematic, not to scale: Kaplan pushed parameters up, Chinchilla and LLaMA pushed tokens up.</figcaption>
</figure>

Google then re-derived the laws at much larger scale for PaLM 2 and got the same 1:1 answer. LLaMA applied it to open models. The field's habit of training huge models on small data ended in about a year, and the modern habit of scraping ever more tokens began.

## PaLM: the dense-scaling apex

**PaLM** (Chowdhery et al., April 2022) is a 540B decoder-only transformer and the high-water mark of the "one dense model, as big as possible" strategy:

- **540B parameters, 118 layers, 48 attention heads, d_model 18,432, head dimension 256**, 256k-token vocabulary, shared input/output embeddings.
- **SwiGLU** activation in the MLP (three matrices instead of two, better quality per FLOP).
- **Multi-query attention (MQA)**: all query heads share one key/value head, so the KV cache is tiny at inference.
- **RoPE** for position.
- **Parallel layers**: attention and MLP both read the same normalized input and their outputs are summed into one residual add, `y = x + MLP(LN(x)) + Attention(LN(x))`, instead of the usual serial stack. It is faster and was stable at 540B.
- Trained on **780 billion tokens** using **6,144 TPU v4** chips with Pathways.

That is 780B/540B ≈ **1.4 tokens per parameter**: PaLM was chinchilla-undertrained before the word existed. It still set records on reasoning benchmarks, which is why it is worth reading: it shows what dense scale alone buys, and its components (SwiGLU, RoPE, MQA, parallel layers) are now in almost every model.

<figure class="dg">
<svg viewBox="0 0 480 275" role="img" aria-label="PaLM block: one LayerNorm feeds attention with multi-query attention and RoPE and a SwiGLU MLP in parallel; both outputs are summed into one residual add. Numbers: 540B parameters, 118 layers, 48 heads, d model 18432, 780B tokens, 6144 TPU v4.">
<defs><marker id="r329p1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">PaLM block: parallel branches</text>
<text x="105" y="44" text-anchor="middle">x</text>
<path class="ln" d="M105,50 V62" marker-end="url(#r329p1)"/>
<rect class="bx" x="45" y="64" width="120" height="26" rx="5"/>
<text class="s" x="105" y="81" text-anchor="middle">LayerNorm</text>
<path class="ln" d="M105,90 V102 H80 V112" marker-end="url(#r329p1)"/>
<path class="ln" d="M105,90 V102 H230 V112" marker-end="url(#r329p1)"/>
<rect class="bxa" x="15" y="116" width="130" height="38" rx="5"/>
<text class="s" x="80" y="132" text-anchor="middle">Attention</text>
<text class="s m" x="80" y="147" text-anchor="middle">MQA + RoPE</text>
<rect class="bxa" x="165" y="116" width="130" height="38" rx="5"/>
<text class="s" x="230" y="132" text-anchor="middle">SwiGLU MLP</text>
<text class="s m" x="230" y="147" text-anchor="middle">3 matrices</text>
<path class="ln" d="M80,154 V184 H94" marker-end="url(#r329p1)"/>
<path class="ln" d="M230,154 V184 H116" marker-end="url(#r329p1)"/>
<circle class="bxa" cx="105" cy="184" r="9"/>
<text x="105" y="189" text-anchor="middle">+</text>
<path class="ln" d="M105,193 V215" marker-end="url(#r329p1)"/>
<text class="s" x="105" y="231" text-anchor="middle">out</text>
<text class="l" x="320" y="60">540B</text>
<text class="s m" x="320" y="78">parameters</text>
<text class="s" x="320" y="108">118 layers</text>
<text class="s" x="320" y="130">48 heads</text>
<text class="s" x="320" y="152">d_model 18,432</text>
<text class="s" x="320" y="174">780B tokens</text>
<text class="s" x="320" y="196">6,144 TPU v4</text>
<text class="s m" x="16" y="263">SwiGLU, RoPE, MQA, parallel layers: all now standard.</text>
</svg>
<figcaption>PaLM runs attention and the MLP side by side off one norm, then adds both to the residual.</figcaption>
</figure>

**PaLM 2** (May 2023) is the correction. The largest PaLM 2 is **significantly smaller than PaLM but trained on more compute**, per the report, which independently derived equal scaling for `N` and `D`. It also trains with a tuned mixture of objectives (UL2-style) instead of a single causal objective, and on a much more multilingual corpus. It ships as PaLM 2-S / M / L. Less model, more data, more compute: better on nearly everything and much cheaper to serve.

## The LLaMA revolution: open weights

**LLaMA-1** (Meta, February 2023) is the field's Chinchilla moment in the open. Sizes 7B, 13B, 33B, 65B, trained on **1.0T tokens** (the 65B on **1.4T**), with a 2K context. It was not a new architecture; it was a new recipe: pre-norm **RMSNorm**, **SwiGLU**, **RoPE**, and far more tokens per parameter than GPT-3. The results: LLaMA-13B beat GPT-3 (175B) on most benchmarks, and LLaMA-65B was competitive with Chinchilla-70B and PaLM-540B.

Meta released the weights only to researchers. They leaked within a week. That leak is the start of the open-weight ecosystem: a 7B model could be fine-tuned on one GPU instead of paying an API forever.

**LLaMA-2** (July 2023) made it official with a commercial license: 7B, 13B, 70B, **2T tokens**, **4K context**, **GQA** on the larger models, and RLHF-tuned chat variants shipped with the base models. It turned open weights from a research artifact into a product ingredient.

**LLaMA-3** (April 2024) and **LLaMA-3.1** (July 2024) went to **15T+ tokens**, a **128K vocabulary** (up from 32K), GQA everywhere and a 128K context. The flagship 405B is dense: **126 layers, d_model 16,384, 8 KV heads**. The 8B release rivaled the previous 70B.

**LLaMA-4** (April 2025) is the herd, and it switches to MoE and multimodality:

- **Scout**: 109B total, 17B active, 16 experts, built for a **10M-token** context.
- **Maverick**: 400B total, 17B active, 128 experts.
- **Behemoth**: about 2T total, 288B active, previewed as the teacher model.
- **Early-fusion** multimodality: text and images from pre-training, not bolted on.
- **iRoPE**: interleaved RoPE layers and layers without positions, for length generalization.
- Trained on **30T+ tokens**; post-training is SFT → online RL → DPO.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Training tokens per LLaMA generation: LLaMA-1 1.4 trillion, LLaMA-2 2 trillion, LLaMA-3 15 trillion, LLaMA-4 30 trillion or more.">
<text class="h" x="16" y="20">Training tokens per generation</text>
<text class="s" x="12" y="61">LLaMA-1</text>
<rect class="fa" x="100" y="46" width="14" height="22" rx="2"/>
<text class="s" x="122" y="61">1.4T</text>
<text class="s m" x="100" y="85">dense · 2K context</text>
<text class="s" x="12" y="119">LLaMA-2</text>
<rect class="fa" x="100" y="104" width="20" height="22" rx="2"/>
<text class="s" x="128" y="119">2T</text>
<text class="s m" x="100" y="143">GQA · 4K context · RLHF chat</text>
<text class="s" x="12" y="177">LLaMA-3</text>
<rect class="fa" x="100" y="162" width="150" height="22" rx="2"/>
<text class="s" x="258" y="177">15T</text>
<text class="s m" x="100" y="201">128K vocab · 128K context</text>
<text class="s" x="12" y="235">LLaMA-4</text>
<rect class="fa" x="100" y="220" width="300" height="22" rx="2"/>
<text class="s" x="408" y="235">30T+</text>
<text class="s m" x="100" y="259">MoE · multimodal · 10M context</text>
</svg>
<figcaption>Each generation bought capability with more tokens, not a new block; bars start at zero and 10px is 1T.</figcaption>
</figure>

### The Mistral branch

A short European branch of the open-weights tree is worth naming. **Mistral 7B** (September 2023) combined GQA with **sliding-window attention** (window 4096, context 8192), so each token looks only at recent neighbors and cost stops growing linearly with context. **Mixtral 8x7B** (December 2023) replaced each FFN with a **sparse mixture of 8 experts, top-2 routing**: 47B parameters in the model, 13B active per token, 32K context. It matched or beat LLaMA-2 70B and GPT-3.5 on several benchmarks. The MoE lesson moved from there into DeepSeek, Qwen-MoE and LLaMA-4.

## DeepSeek: the architecture lineage

DeepSeek is the family that most consistently traded parameter count for architecture. Each generation adds one idea, keeps the last ones, and reports the efficiency it bought.

### The line at a glance

- **DeepSeek LLM** (January 2024): the first generation, 7B and **67B dense** models trained on **2 trillion tokens**. The 67B has 95 layers and uses **GQA**. LLaMA-shaped, with a scaling-law study of its own.
- **DeepSeek-V2** (May 2024): **236B total, 21B active**. Introduces **MLA** and **DeepSeekMoE**. Reported: KV cache **−93.3%** and maximum generation throughput **5.76×** versus its dense baseline.
- **DeepSeek-V3** (December 2024): **671B total, 37B active**, **MTP**, **FP8** training, auxiliary-loss-free load balancing, **14.8T tokens**, and **2.788M H800 GPU-hours** (~$5.6M at $2/GPU-hour).
- **DeepSeek-R1** (January 2025): the reasoning branch, trained with RL on top of V3-Base.
- **DeepSeek-V3.1** (August 2025): one model with hybrid thinking / non-thinking modes, 128K context.
- **DeepSeek-V3.2** (December 2025): **DSA**, DeepSeek Sparse Attention.
- **DeepSeek-V4** (April 2026): the 1M-context generation, **CSA + HCA**.

<figure class="dg">
<svg viewBox="0 0 480 372" role="img" aria-label="DeepSeek timeline: DeepSeek LLM 67B dense in January 2024, V2 with MLA and MoE in May 2024, V3 with MTP and FP8 in December 2024, R1 with pure RL in January 2025, V3.1 hybrid thinking in August 2025, V3.2 sparse attention in December 2025, V4 with CSA and HCA in April 2026.">
<defs><marker id="r329d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">DeepSeek: one new idea per release</text>
<path class="ln" d="M105,32 V364" marker-end="url(#r329d1)"/>
<circle class="fa" cx="105" cy="52" r="5"/>
<text class="s m" x="8" y="56">Jan 2024</text>
<text x="125" y="50">DeepSeek LLM</text>
<text class="s m" x="125" y="68">67B dense · 2T tokens</text>
<circle class="fa" cx="105" cy="102" r="5"/>
<text class="s m" x="8" y="106">May 2024</text>
<text x="125" y="100">DeepSeek-V2</text>
<text class="s m" x="125" y="118">MLA + DeepSeekMoE · 236B/21B</text>
<circle class="fa" cx="105" cy="152" r="5"/>
<text class="s m" x="8" y="156">Dec 2024</text>
<text x="125" y="150">DeepSeek-V3</text>
<text class="s m" x="125" y="168">MTP + FP8 · 671B/37B · 14.8T</text>
<circle class="fo" cx="105" cy="202" r="5"/>
<text class="s m" x="8" y="206">Jan 2025</text>
<text x="125" y="200">DeepSeek-R1</text>
<text class="s m" x="125" y="218">pure RL reasoning · GRPO</text>
<circle class="fa" cx="105" cy="252" r="5"/>
<text class="s m" x="8" y="256">Aug 2025</text>
<text x="125" y="250">DeepSeek-V3.1</text>
<text class="s m" x="125" y="268">thinking + non-thinking modes</text>
<circle class="fa" cx="105" cy="302" r="5"/>
<text class="s m" x="8" y="306">Dec 2025</text>
<text x="125" y="300">DeepSeek-V3.2</text>
<text class="s m" x="125" y="318">DSA sparse attention</text>
<circle class="fa" cx="105" cy="352" r="5"/>
<text class="s m" x="8" y="356">Apr 2026</text>
<text x="125" y="350">DeepSeek-V4</text>
<text class="s m" x="125" y="368">CSA + HCA · 1M context</text>
</svg>
<figcaption>The green node is the reasoning branch; every later release inherits the tricks above it.</figcaption>
</figure>

### MLA: cache the latent, not the keys

Standard multi-head attention caches a key and a value per head per token: `2 × n_h × d_h` numbers per token per layer. DeepSeek-V3 has 128 heads of dimension 128, so that is `2 × 128 × 128 = 32,768`. GQA with 8 shared KV heads cuts it to `2 × 8 × 128 = 2,048`.

**Multi-head Latent Attention (MLA)** does something different: it projects the hidden state down to a small latent vector, caches only that, and projects back up to K and V when needed.

- `c_t = W_DKV h_t`, with the KV compression dimension `d_c = 512` in V3.
- `k_t = W_UK c_t`, `v_t = W_UV c_t` reconstruct the per-head keys and values.
- RoPE cannot go through that path: a position-rotated key cannot be folded into the query projection at inference. So MLA adds a **decoupled RoPE key** `k_t^R` of 64 dimensions, shared across heads, and caches it alongside the latent.
- Cache per token per layer: `512 + 64 = 576` numbers, against 32,768 for MHA (about **57× smaller**) or 2,048 for GQA-8 (about **3.6× smaller**).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="MLA data flow: hidden state h t projects down to latent c t of 512, and a separate branch makes a 64-dimension RoPE key. Both go in the cache; K and V are up-projected from the latent. Comparison: MHA caches 32768, GQA-8 2048, MLA 576.">
<defs><marker id="r329m1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">MLA: one latent in the cache</text>
<rect class="bx" x="30" y="30" width="120" height="28" rx="5"/>
<text class="s" x="90" y="48" text-anchor="middle">h_t (7168)</text>
<path class="ln" d="M90,58 V68" marker-end="url(#r329m1)"/>
<rect class="bx" x="45" y="72" width="90" height="24" rx="5"/>
<text class="s" x="90" y="88" text-anchor="middle">W_DKV</text>
<path class="ln" d="M90,96 V112" marker-end="url(#r329m1)"/>
<path class="ln" d="M150,44 H305 V68" marker-end="url(#r329m1)"/>
<rect class="bx" x="270" y="72" width="70" height="24" rx="5"/>
<text class="s" x="305" y="88" text-anchor="middle">W_KR</text>
<path class="ln" d="M305,96 V112" marker-end="url(#r329m1)"/>
<rect class="gr dash" x="16" y="110" width="360" height="40" rx="5"/>
<rect class="bxa" x="30" y="114" width="120" height="28" rx="5"/>
<text class="s" x="90" y="132" text-anchor="middle">c_t (512)</text>
<rect class="bxa" x="250" y="114" width="110" height="28" rx="5"/>
<text class="s" x="305" y="132" text-anchor="middle">kR (64) + RoPE</text>
<text class="s m" x="180" y="166">cache: 576 per token per layer</text>
<path class="ln" d="M90,142 V160 H50 V184" marker-end="url(#r329m1)"/>
<path class="ln" d="M90,142 V160 H140 V184" marker-end="url(#r329m1)"/>
<rect class="bx" x="10" y="190" width="80" height="24" rx="5"/>
<text class="s" x="50" y="206" text-anchor="middle">W_UK → K</text>
<rect class="bx" x="100" y="190" width="80" height="24" rx="5"/>
<text class="s" x="140" y="206" text-anchor="middle">W_UV → V</text>
<text class="h" x="16" y="240">Cached per token, per layer</text>
<text class="s" x="16" y="264">MHA (128 heads)</text>
<text class="s" x="190" y="264">32,768</text>
<text class="s m" x="270" y="264">2 × 128 × 128</text>
<text class="s" x="16" y="286">GQA (8 KV heads)</text>
<text class="s" x="190" y="286">2,048</text>
<text class="s m" x="270" y="286">2 × 8 × 128</text>
<text class="s" x="16" y="308">MLA</text>
<text class="s ac" x="190" y="308">576</text>
<text class="s m" x="270" y="308">512 + 64</text>
</svg>
<figcaption>Only the latent and the decoupled RoPE key are cached; K and V are rebuilt from the latent.</figcaption>
</figure>

The clever part is what happens at inference: `W_UK` can be absorbed into the query projection and `W_UV` into the output projection. The model then attends directly in the latent space: one 512-dim latent per token instead of a K and a V per head. The KV cache shrinks, the FLOPs stay comparable, and quality is at least as good as MHA in DeepSeek's ablations. This is why the paper's headline is 93.3% less cache: most of the win is against full MHA.

### DeepSeekMoE: many small experts, one shared expert

The FFN is a sparse mixture. Two design choices matter:

- **Fine-grained experts**: many small experts instead of few large ones, with top-k routing (V3: **256 routed experts, 8 activated per token**, expert intermediate size 2,048). More experts means more specialization for the same active FLOPs.
- **Shared experts**: at least one expert is always on (V3: exactly **1 shared**). It absorbs the common knowledge every token needs, so the routed experts are free to specialize.

V3 also balances load **without an auxiliary loss**: a per-expert bias is added to the affinity score and nudged up or down according to how loaded each expert is. Balance stops fighting the language-modeling objective. V4 later adds a light sequence-wise loss on top and switches the affinity to `sqrt(softplus(·))`.

The payoff: 671B parameters of capacity, 37B parameters of compute per token.

### MTP: predict more than one token

**Multi-token prediction** attaches `D` sequential modules after the main model. Module `k` takes the representation from depth `k−1`, concatenates it with the embedding of the token `k` positions ahead, projects `2d → d`, runs its own transformer block, and shares the main output head. V3 sets `D = 1`, so each position predicts the next **two** tokens.

The causal chain is kept: each depth only sees the true token embeddings up to its own target. Two benefits: a denser training signal (more supervised tokens per forward pass), and at inference the extra module can propose a token for **speculative decoding**. V4 keeps the same depth-1 configuration.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="MTP chain: input tokens feed the main block, which predicts the next token through the head. The main state plus the embedding of the next token feed MTP block 1, which predicts one more token through the same head.">
<defs><marker id="r329t1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">MTP: predict two tokens, keep the chain</text>
<rect class="bx" x="30" y="32" width="36" height="24" rx="4"/>
<text class="s" x="48" y="48" text-anchor="middle">t1</text>
<rect class="bx" x="80" y="32" width="36" height="24" rx="4"/>
<text class="s" x="98" y="48" text-anchor="middle">t2</text>
<rect class="bx" x="130" y="32" width="36" height="24" rx="4"/>
<text class="s" x="148" y="48" text-anchor="middle">t3</text>
<rect class="bx" x="180" y="32" width="36" height="24" rx="4"/>
<text class="s" x="198" y="48" text-anchor="middle">t4</text>
<path class="ln" d="M48,56 V82" marker-end="url(#r329t1)"/>
<rect class="bxa" x="30" y="86" width="130" height="32" rx="5"/>
<text class="s" x="95" y="106" text-anchor="middle">main block</text>
<path class="ln" d="M160,102 H196" marker-end="url(#r329t1)"/>
<rect class="bx" x="200" y="86" width="70" height="32" rx="5"/>
<text class="s" x="235" y="106" text-anchor="middle">head</text>
<path class="ln" d="M270,102 H306" marker-end="url(#r329t1)"/>
<text class="s ok" x="312" y="106">predicts t2</text>
<path class="ln" d="M95,118 V136 H205 V142" marker-end="url(#r329t1)"/>
<rect class="bx" x="30" y="150" width="90" height="26" rx="5"/>
<text class="s" x="75" y="167" text-anchor="middle">emb(t2)</text>
<path class="ln" d="M120,163 H146" marker-end="url(#r329t1)"/>
<rect class="bxa" x="150" y="146" width="110" height="34" rx="5"/>
<text class="s" x="205" y="167" text-anchor="middle">MTP block 1</text>
<path class="ln" d="M260,163 H296" marker-end="url(#r329t1)"/>
<rect class="bx" x="300" y="146" width="70" height="34" rx="5"/>
<text class="s" x="335" y="167" text-anchor="middle">head</text>
<text class="s ok" x="335" y="196" text-anchor="middle">predicts t3</text>
<text class="s m" x="16" y="226">D = 1 in V3 and V4: one extra prediction per position.</text>
</svg>
<figcaption>Depth 1 adds a block that sees the main state and the next true embedding, then reuses the head.</figcaption>
</figure>

### GRPO: drop the critic

PPO needs a value network as the baseline for its advantage, and that critic is a second model to train. **Group Relative Policy Optimization** (DeepSeekMath, February 2024) replaces it with a group:

1. Sample `G` answers to one prompt.
2. Score each with the reward (say, 0/1 for a correct final answer).
3. Use the group's own statistics as the baseline: `Â_i = (r_i − mean(r)) / std(r)`.
4. Optimize the usual clipped ratio objective, with a KL penalty to the reference policy inside the loss.

No value model, no separate critic training, and the baseline is per-prompt, so easy prompts and hard prompts are judged on their own scale. On DeepSeekMath-7B it lifted MATH from **46.8% to 51.7%**, and the same algorithm is the RL core of R1 and of V4's domain experts.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="GRPO: one prompt, four sampled answers scored 1, 1, 0, 0. Their mean and standard deviation give advantages plus 1, plus 1, minus 1, minus 1 for the policy update. A crossed-out value critic shows PPO's extra model, which GRPO does not need.">
<defs><marker id="r329r1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">GRPO: the group is the baseline</text>
<rect class="bx" x="16" y="36" width="90" height="28" rx="5"/>
<text class="s" x="61" y="54" text-anchor="middle">prompt</text>
<path class="ln" d="M106,50 H134" marker-end="url(#r329r1)"/>
<rect class="bx" x="140" y="28" width="140" height="22" rx="4"/>
<text class="s" x="150" y="43">answer 1  r = 1</text>
<rect class="bx" x="140" y="60" width="140" height="22" rx="4"/>
<text class="s" x="150" y="75">answer 2  r = 1</text>
<rect class="bx" x="140" y="92" width="140" height="22" rx="4"/>
<text class="s" x="150" y="107">answer 3  r = 0</text>
<rect class="bx" x="140" y="124" width="140" height="22" rx="4"/>
<text class="s" x="150" y="139">answer 4  r = 0</text>
<path class="ln" d="M284,39 H296 V135 H284"/>
<path class="ln" d="M296,87 H310" marker-end="url(#r329r1)"/>
<rect class="bx" x="312" y="73" width="152" height="28" rx="5"/>
<text class="s" x="388" y="91" text-anchor="middle">mean 0.5, std 0.5</text>
<path class="ln" d="M388,101 V114" marker-end="url(#r329r1)"/>
<rect class="bxa" x="312" y="118" width="152" height="28" rx="5"/>
<text class="s" x="388" y="136" text-anchor="middle">Â: +1 +1 −1 −1</text>
<path class="ln" d="M388,146 V158" marker-end="url(#r329r1)"/>
<rect class="bxo" x="312" y="162" width="152" height="28" rx="5"/>
<text class="s" x="388" y="180" text-anchor="middle">policy update</text>
<rect class="bxw" x="16" y="150" width="120" height="30" rx="5"/>
<text class="s" x="76" y="169" text-anchor="middle">value critic</text>
<path class="lw" d="M22,154 L130,176"/>
<path class="lw" d="M130,154 L22,176"/>
<text class="s m" x="16" y="202">PPO needs it; GRPO does not.</text>
</svg>
<figcaption>Four answers, scores 1, 1, 0, 0: their own mean is the baseline, so no value model is trained.</figcaption>
</figure>

### R1: the reasoning branch

**DeepSeek-R1-Zero** took V3-Base and applied GRPO with rule-based rewards (answer correctness plus a format reward), with **no supervised cold start**. On AIME 2024, pass@1 rose from **15.6% to 77.9%**, and to **86.7%** with self-consistency. The model learned to re-check itself and to spend more tokens on hard problems. It also produced messy, language-mixed reasoning.

**DeepSeek-R1** fixed that with a pipeline: a small cold-start SFT set, RL, rejection-sampling SFT, and a final RL round. The R1 paper also distilled R1 into smaller Qwen and LLaMA models, which is how the reasoning recipe spread beyond the family. By V3.1 the separate R line had become a **mode**: one model with thinking and non-thinking behavior.

### V3.2: sparse attention

**DeepSeek Sparse Attention (DSA)** attacks the quadratic cost of attention with two pieces:

- a **lightning indexer**: a cheap, few-head, FP8-friendly scorer that computes an index score for every query-key pair;
- **fine-grained token selection**: keep only the top-k keys per query (**2,048** in the main experiments), then run the real (MLA) attention on those.

Attention cost goes from `O(L²)` to `O(Lk)`. The model was continued from V3.1-Terminus (128K context) in two stages: a dense warm-up that trains the indexer, then a sparse stage that trains the rest. DSA is designed to slot under the existing MLA/MQA machinery, so it is an edit to the attention block, not a new model.

### V4: one million tokens

**DeepSeek-V4** (April 2026) is a preview of two models: **Pro** with **1.6T total / 49B active** and **Flash** with **284B total / 13B active**, both supporting a **1M-token context**. Three architecture changes:

- **CSA (Compressed Sparse Attention)**: compress every `m = 4` KV entries into one, then run DSA over the compressed entries (top-k **1,024** on Pro, **512** on Flash), plus a small sliding-window branch (128 tokens) for local detail.
- **HCA (Heavily Compressed Attention)**: much heavier compression (`m' = 128`) and dense attention over the compressed entries. CSA and HCA layers are interleaved (Pro opens with two HCA layers), so the model gets both cheap global coverage and selective detail.
- **mHC (Manifold-Constrained Hyper-Connections)**: the single residual stream becomes `n_hc = 4` parallel streams mixed by learned matrices, constrained to be bounded and doubly stochastic (Sinkhorn-Knopp, 20 iterations) so deep training stays stable. The optimizer is **Muon**.

The efficiency headline, at 1M tokens: Pro needs only **27%** of V3.2's single-token inference FLOPs and **10%** of its KV cache; Flash needs **10%** and **7%**.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="At one million tokens, bars against DeepSeek-V3.2 at 100 percent: V4-Pro uses 27 percent of the single-token FLOPs and 10 percent of the KV cache; V4-Flash uses 10 percent and 7 percent.">
<text class="h" x="16" y="20">At 1M tokens: cost against V3.2</text>
<text class="h" x="16" y="48">single-token FLOPs</text>
<text class="s" x="16" y="72">V3.2</text>
<rect class="fm" x="110" y="58" width="300" height="18" rx="2"/>
<text class="s" x="418" y="72">100%</text>
<text class="s" x="16" y="100">V4-Pro</text>
<rect class="fa" x="110" y="86" width="81" height="18" rx="2"/>
<text class="s" x="199" y="100">27%</text>
<text class="s" x="16" y="128">V4-Flash</text>
<rect class="fo" x="110" y="114" width="30" height="18" rx="2"/>
<text class="s" x="148" y="128">10%</text>
<text class="h" x="16" y="160">KV cache</text>
<text class="s" x="16" y="184">V3.2</text>
<rect class="fm" x="110" y="170" width="300" height="18" rx="2"/>
<text class="s" x="418" y="184">100%</text>
<text class="s" x="16" y="212">V4-Pro</text>
<rect class="fa" x="110" y="198" width="30" height="18" rx="2"/>
<text class="s" x="148" y="212">10%</text>
<text class="s" x="16" y="240">V4-Flash</text>
<rect class="fo" x="110" y="226" width="21" height="18" rx="2"/>
<text class="s" x="139" y="240">7%</text>
</svg>
<figcaption>Percentages of DeepSeek-V3.2 at the same 1M-token context; shorter is better.</figcaption>
</figure>

Pre-training used **32T tokens** for Flash and **33T** for Pro, with the same 128K vocabulary as V3.

Post-training is a two-stage pipeline: first train a separate domain expert per area (math, code, agent, instruction following) with SFT then **GRPO** against domain reward models; then consolidate them into one model by **on-policy distillation**. The result ships with three reasoning modes: **non-think**, **high**, and **max** (Pro-Max is the max mode). The V line (architecture and pre-training) and the R line (RL for reasoning) are now one model with a dial.

## Qwen2.5: the open workhorse

**Qwen2.5** (Alibaba, December 2024) is the reference example of a family that covers every size instead of chasing one frontier. The open dense models are 0.5B, 1.5B, 3B, 7B, 14B, 32B and 72B, plus two MoE models for the API (Qwen2.5-Turbo and Qwen2.5-Plus).

| Model | Layers | Heads (Q / KV) | Context (gen) | License |
|---|---|---|---|---|
| 0.5B | 24 | 14 / 2 | 32K (8K) | Apache 2.0 |
| 1.5B | 28 | 12 / 2 | 32K (8K) | Apache 2.0 |
| 3B | 36 | 16 / 2 | 32K (8K) | Qwen Research |
| 7B | 28 | 28 / 4 | 128K (8K) | Apache 2.0 |
| 14B | 48 | 40 / 8 | 128K (8K) | Apache 2.0 |
| 32B | 64 | 40 / 8 | 128K (8K) | Apache 2.0 |
| 72B | 80 | 64 / 8 | 128K (8K) | Qwen |

The architecture is a modern decoder: **GQA**, **SwiGLU**, **RoPE**, **QKV bias** in attention, pre-norm **RMSNorm**, a **151,643-token** BBPE vocabulary with 22 control tokens. Pre-training grew from Qwen2's 7T to **18T tokens**. The 0.5B/1.5B/3B tie their embeddings; the larger models do not. Small models cap at 32K context, the 7B and up reach 128K, and generation is capped at 8K for all.

Two things make it a lineage rather than one model: the same recipe is repeated at seven sizes (so the family spans a phone and a server), and the per-size GQA ratios (2 KV heads on the small models) keep the KV cache small where memory is tightest. Qwen's weights also became the default base for fine-tuners, including DeepSeek's R1 distillation targets.

## What the lineages share, and where they split

| Axis | GPT | PaLM | LLaMA | DeepSeek | Qwen2.5 |
|---|---|---|---|---|---|
| Positions | learned | RoPE | RoPE | RoPE | RoPE |
| Norm | LayerNorm | LayerNorm | RMSNorm | RMSNorm | RMSNorm |
| Activation | GELU | SwiGLU | SwiGLU | SwiGLU | SwiGLU |
| Attention | MHA (dense/sparse alternating) | MQA | MHA → GQA | MLA → DSA → CSA/HCA | GQA |
| FFN | dense | dense | dense (LLaMA-4 MoE) | MoE from V2 | dense + MoE API |
| Data scale | 300B (GPT-3) | 780B (PaLM) | 1.4T → 15T → 30T+ | 14.8T (V3) → 32T+ (V4) | 18T |
| Post-training | SFT + RLHF | not detailed | RLHF, then SFT/RL/DPO | GRPO RL | alignment tuning |

The split is remarkably narrow. Everyone converged on the decoder block, pre-norm, RoPE and SwiGLU. The real differences are the attention/memory trick (GQA, MLA, DSA, CSA/HCA), the sparsity of the FFN, how much data went in, and what the post-training did. That is the practical lesson of the whole tree: when a new model drops, read the config for attention and experts, read the data and token count, then read the post-training section. The block will be the same one you already know.

## How to read the next release

A four-question checklist that works on any family:

1. **What is the attention shape?** Query heads, KV heads or latent dim, context length. This decides inference memory.
2. **How sparse is the FFN?** Total vs active parameters, shared experts, top-k.
3. **What went in?** Token count, data mix, precision (FP8?), and reported hardware-hours.
4. **What came after?** SFT, preference tuning, RL algorithm, reasoning modes, distillation.

Everything else is usually inherited. Lineages evolve by one changed variable at a time, and the papers say which one.

## Sources

- GPT-1, GPT-2, GPT-3: [openai.com/research/language-unsupervised](https://openai.com/research/language-unsupervised), [openai.com/index/better-language-models](https://openai.com/index/better-language-models/), [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
- InstructGPT: [arXiv:2203.02155](https://arxiv.org/abs/2203.02155); GPT-4: [arXiv:2303.08774](https://arxiv.org/abs/2303.08774); GPT-5: [openai.com/index/introducing-gpt-5](https://openai.com/index/introducing-gpt-5/)
- Scaling laws: Kaplan et al. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361); Chinchilla [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
- PaLM: [arXiv:2204.02311](https://arxiv.org/abs/2204.02311); PaLM 2: [arXiv:2305.10403](https://arxiv.org/abs/2305.10403)
- LLaMA: [arXiv:2302.13971](https://arxiv.org/abs/2302.13971); LLaMA-2: [arXiv:2307.09288](https://arxiv.org/abs/2307.09288); LLaMA-3: [arXiv:2407.21783](https://arxiv.org/abs/2407.21783); LLaMA-4: [ai.meta.com/blog/llama-4-multimodal-intelligence](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- Mistral: [arXiv:2310.06825](https://arxiv.org/abs/2310.06825); Mixtral: [arXiv:2401.04088](https://arxiv.org/abs/2401.04088)
- DeepSeek LLM: [arXiv:2401.02954](https://arxiv.org/abs/2401.02954); V2: [arXiv:2405.04434](https://arxiv.org/abs/2405.04434); Math/GRPO: [arXiv:2402.03300](https://arxiv.org/abs/2402.03300); V3: [arXiv:2412.19437](https://arxiv.org/abs/2412.19437); R1: [arXiv:2501.12948](https://arxiv.org/abs/2501.12948); V3.2: [arXiv:2512.02556](https://arxiv.org/abs/2512.02556); V4: [arXiv:2606.19348](https://arxiv.org/abs/2606.19348); V3.1 model card: [huggingface.co/deepseek-ai/DeepSeek-V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1)
- Qwen2.5: [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)

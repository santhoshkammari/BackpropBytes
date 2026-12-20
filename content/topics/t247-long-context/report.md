# Long context

**Part:** 06 Sequence Models & Transformers
**Section:** Efficient Attention and Long Context
**Status:** done
**Started:** 2026-12-21
**Method:** Read the section's long reads (`ch10/05`, `ch10/06`) → hunt primary sources → cross-check every number → point notes → grow report

↪ See also: 11 Retrieval, Search & Generative Models › Question Answering & RAG.

## What we are looking at

A "long context" model conditions on hundreds of thousands to millions of tokens. Nothing in the Transformer makes that free: attention compares every token with every other token, and every generated token re-reads a cache that grows with the text. The field's answer is a stack of independent fixes, each attacking a different curve:

- **positions** that still mean something past the training length (RoPE scaling, NoPE layers),
- **attention patterns** that skip most of the T×T matrix (window, sparse, linear/hybrid),
- **memory** that keeps history compactly (segment recurrence, KV compression, paging),
- **serving** that splits a huge prompt into schedulable chunks (chunked prefill, prefix caching),
- **distribution** that puts one sequence's blocks on many devices (ring attention, Ulysses),
- **retrieval** that keeps the window small and fetches only what matters (RAG),
- **evaluation** that separates a claimed window from a usable one (RULER, HELMET, ∞Bench, ...).

The rest of this note takes them in that order and ends with a worked example that combines them.

## 1. The context window problem

### Two curves, not one

Full self-attention computes `softmax(QKᵀ/√d)·V`. The score matrix is T×T, so both the score matmul and the value matmul cost O(T²·d) per layer; that is the **compute** curve. At inference the model also stores K and V for every past token: the **memory** curve is linear in T but with a large constant:

```
KV bytes = 2 · layers · kv_heads · head_dim · T · bytes_per_element
```

For a Llama-3-8B shape (32 layers, 8 KV heads, head_dim 128, fp16) that is **128 KiB per token**: 16 GiB at 128K tokens, and ~122 GiB at 1M tokens. A 1M-token window does not fit next to the weights on one 80 GB GPU. Meanwhile the score count (one head, one layer) goes from 128K² ≈ **17.2 billion** to 1M² = **1 trillion**: 8× the tokens is 64× the score work.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Transformer-XL segment recurrence. Segment 1 is processed and its hidden states are cached as memory with the gradient stopped. Segment 2 attends to that memory plus its own tokens, so information crosses the segment boundary at linear cost.">
<defs><marker id="r247a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Transformer-XL: carry the past as memory</text>
<text class="s m" x="20" y="46">segment 1</text>
<rect class="bx" x="30" y="52" width="34" height="26"/><text class="s mono" x="47" y="70" text-anchor="middle">x0</text>
<rect class="bx" x="70" y="52" width="34" height="26"/><text class="s mono" x="87" y="70" text-anchor="middle">x1</text>
<rect class="bx" x="110" y="52" width="34" height="26"/><text class="s mono" x="127" y="70" text-anchor="middle">x2</text>
<rect class="bx" x="150" y="52" width="34" height="26"/><text class="s mono" x="167" y="70" text-anchor="middle">x3</text>
<path class="ln" d="M107,78 V98" marker-end="url(#r247a)"/>
<rect class="bxa" x="30" y="100" width="154" height="30"/>
<text class="s mono" x="107" y="119" text-anchor="middle">cached hidden states</text>
<path class="ln" d="M107,130 V168" marker-end="url(#r247a)"/>
<path class="lw" d="M96,140 H118"/>
<text class="s m" x="20" y="164">segment 2</text>
<rect class="bx" x="30" y="170" width="34" height="26"/><text class="s mono" x="47" y="188" text-anchor="middle">x4</text>
<rect class="bx" x="70" y="170" width="34" height="26"/><text class="s mono" x="87" y="188" text-anchor="middle">x5</text>
<rect class="bx" x="110" y="170" width="34" height="26"/><text class="s mono" x="127" y="188" text-anchor="middle">x6</text>
<rect class="bx" x="150" y="170" width="34" height="26"/><text class="s mono" x="167" y="188" text-anchor="middle">x7</text>
<text class="s" x="230" y="58">1. run the segment</text>
<text class="s" x="230" y="78">2. cache them (no gradient)</text>
<text class="s" x="230" y="98">3. next segment attends</text>
<text class="s" x="230" y="114">to cache + itself</text>
<text class="s" x="230" y="134">4. gradient stops</text>
<text class="s" x="230" y="150">at the cache</text>
<text class="s mono ok" x="20" y="222">cost per segment: O(L² + L·M)</text>
<text class="s m" x="20" y="240">L = segment length, M = memory length</text>
</svg>
<figcaption>Segment-level recurrence: the previous segment's hidden states become memory for the next one, so information crosses the boundary at linear, not quadratic, cost.</figcaption>
</figure>

### Context fragmentation

A vanilla Transformer trained on fixed-length segments has no path for information between segments, in the forward or the backward pass. Dependencies longer than the segment cannot be learned, and each segment starts cold, as if the text began there. Transformer-XL calls this **context fragmentation** and fixes it with two pieces:

- **Segment-level recurrence (state reuse):** cache the hidden states of the previous segment and prepend them as extended context for the next. Gradients do not flow into the cache, so the cost per segment is O(L² + L·M) for segment length L and memory M, instead of O((L+M)²).
- **Relative positional encoding:** once memory is prepended, absolute positions shift and a cached token's absolute index changes every step. Transformer-XL therefore scores pairs with a learned relative distance `R(i−j)` (content-content, content-position, position-content and position-position terms), which has no absolute anchor to drift.

The paper reports dependencies **80% longer than RNNs and 450% longer than vanilla Transformers**, up to **1,800+× faster evaluation**, and bpc/perplexity of 0.99 (enwiki8), 1.08 (text8), 18.3 (WikiText-103), 21.8 (One Billion Word) and 54.5 (Penn Treebank). The mechanism, not the particular architecture, is the ancestor of every chunked, streaming and ring scheme below.

## 2. Positional scaling for RoPE

### RoPE in one paragraph

RoPE rotates each query and key in 2-D pairs by an angle proportional to position: for pair *i*, `q_m ← q_m · e^{i m θ_i}` with `θ_i = base^(−2i/d)` (base 10,000 by default). A dot product then depends only on the **difference** `m − n`, so attention gets relative behaviour from absolute rotations, and no extra parameters. Each pair is a clock with wavelength `2π/θ_i`: early pairs (fast clocks) encode local order, late pairs (slow clocks) encode long range. The slow clocks are the ones that run out of training range first.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="RoPE dimension pairs as clocks of different speeds on a log wavelength axis. Fast pairs repeat many times inside the 4K training window; slow pairs have wavelengths beyond 32K, so they never complete a rotation there.">
<text class="h" x="20" y="22">RoPE pairs are clocks of different speeds</text>
<text class="s m" x="20" y="44">wavelength 2π/θ (tokens, log scale) →</text>
<path class="gr" d="M70,58 V250"/>
<text class="s m" x="70" y="268" text-anchor="middle">1</text>
<text class="s m" x="140" y="268" text-anchor="middle">10</text>
<text class="s m" x="210" y="268" text-anchor="middle">100</text>
<text class="s m" x="280" y="268" text-anchor="middle">1K</text>
<text class="s m" x="350" y="268" text-anchor="middle">10K</text>
<text class="s m" x="420" y="268" text-anchor="middle">100K</text>
<rect class="bxo" x="70" y="62" width="56" height="14"/>
<rect class="bxo" x="70" y="84" width="95" height="14"/>
<rect class="bxo" x="70" y="106" width="134" height="14"/>
<rect class="bxo" x="70" y="128" width="174" height="14"/>
<rect class="bxo" x="70" y="150" width="213" height="14"/>
<rect class="bxa" x="70" y="172" width="253" height="14"/>
<rect class="bxa" x="70" y="194" width="293" height="14"/>
<rect class="bxw" x="70" y="216" width="332" height="14"/>
<text class="s m" x="64" y="73" text-anchor="end">fast</text>
<text class="s m" x="64" y="227" text-anchor="end">slow</text>
<path class="gr dash" d="M322,52 V250"/>
<text class="s ac" x="318" y="48" text-anchor="end">4K trained</text>
<path class="gr dash" d="M385,52 V250"/>
<text class="s wa" x="389" y="48" text-anchor="start">32K target</text>
<text class="s m" x="20" y="288">green = inside training · blue = barely seen · red = never turns</text>
</svg>
<figcaption>Each RoPE pair is a clock. Fast pairs repeat many times inside the training window; slow pairs may not finish one turn before the target length, so their angles there were never trained.</figcaption>
</figure>

### Why naive extrapolation breaks

Past the trained length, the slow pairs land on angles the model never saw. Attention logits drift, softmax sharpens on the wrong tokens, and perplexity explodes. The Position Interpolation paper proves the interpolation bound is at least **~600× smaller** than the extrapolation bound, which is why every practical method below rescales rather than extrapolates.

### The family

- **Position Interpolation (PI, 2023).** Map position `m → m · L/L'` so a 32K input looks like a 4K one. LLaMA 7B–65B reached **32,768 tokens with < 1,000 fine-tuning steps** while keeping most short-context quality. Cheap and stable, but it squeezes *all* pairs equally, so local resolution suffers.
- **NTK-aware.** Instead of interpolating every frequency equally, raise the RoPE base so fast dimensions barely change while slow dimensions are stretched (YaRN §3.1). No fine-tuning needed for a small extension.
- **NTK-by-parts.** Keep dimensions whose wavelength is shorter than the context untouched, fully interpolate those whose wavelength is longer, and ramp in between (YaRN §3.2). This protects local order.
- **YaRN (2023).** NTK-by-parts plus a temperature on the attention logits (a uniform effect on perplexity across positions), and dynamic scaling at inference. It needs **10× fewer tokens and 2.5× fewer training steps** than previous methods.
- **LongRoPE (2024).** Search per-dimension, non-uniform interpolation factors instead of hand-setting them; extend **progressively** (256K → 2048K) and re-adjust on 8K to recover short-context quality. It reaches **2M tokens with ~1K fine-tuning steps** at 256K training length, and 8× extension without fine-tuning.
- **Base-frequency scaling (ABF).** Simply raise the base and keep pretraining. Llama 3 uses **θ = 500,000**. Qwen2.5-1M goes 10,000 → 1,000,000 at 32K, then 5,000,000 at 131K and 10,000,000 at 262K.
- **Dual Chunk Attention (DCA).** Remap *relative* positions into chunk-local and chunk-to-chunk ranges so no query-key pair exceeds the distances seen in training; Qwen2.5-1M uses it together with YaRN attention scaling for 4×+ extrapolation.
- **NoPE layers.** Llama 4's iRoPE alternates RoPE layers with layers that carry no positional embedding at all: causal attention alone still gives order, and the NoPE layers generalize better to unseen lengths. Llama 4 also scales attention temperature at inference to sharpen long-context attention.

Three lessons from the lineage: (1) rescaling changes *which* frequencies are stretched, not whether the model has seen the data; (2) every method above needs continued pretraining on long sequences to actually work at the target length; (3) attention logits, not just positions, need calibration (temperature).

## 3. Chunked processing strategies

"Chunking" means four different things in four different parts of the stack. Keeping them apart removes most of the confusion.

### 3a. Time chunks with memory (the recurrence family)

Split the sequence along time, process one chunk, keep a summary, continue. Transformer-XL's memory is the prototype. Later variants change what is kept:

- **Recurrent Memory Transformer:** special memory tokens carry information between segments; no weights change, only the input sequence.
- **Memorizing Transformers:** an approximate kNN lookup over a non-differentiable memory of past (key, value) pairs; the paper scales memory to 262K tokens and improves language modelling on code, math and books.
- **StreamingLLM:** keep the first few tokens as **attention sinks** (models dump excess attention on them) plus a sliding window of recent KVs. With this, Llama-2, MPT, Falcon and Pythia generate stably for **up to 4 million tokens** with no fine-tuning, at up to **22.2× speedup** over sliding-window recomputation.

### 3b. Space chunks inside attention (the pattern family)

Split the T×T matrix into blocks and compute only some of them:

- **Longformer:** local sliding window plus a few global tokens (task-specific ones such as CLS or question tokens) → linear in T.
- **BigBird:** local + global + random blocks; the paper proves this pattern keeps the expressiveness of full attention (a universal approximator, Turing complete) while handling sequences 8× longer.
- **Gemma 2:** every other layer uses a 4,096-token sliding window, alternating with global layers of 8,192 span.
- **NSA / MoBA (2025):** learned sparsity instead of a fixed pattern. NSA combines coarse token compression, fine-grained selection and a local window in one natively trainable kernel; MoBA routes blocks like a mixture of experts, so the model chooses where to attend.

### 3c. Serving chunks (the scheduler family)

A 128K-token prompt is one huge prefill step. **Chunked prefill** splits it into near-equal chunks and packs each chunk with ongoing decodes under a token budget (`max_num_batched_tokens`):

- decodes are scheduled first, then pending prefill chunks,
- compute-bound prefill and memory-bound decode share the GPU, so throughput rises,
- inter-token latency (ITL) is protected at the cost of a slightly later first token (TTFT).

Sarathi-Serve reports **2.6× capacity for Mistral-7B on one A100**, **3.7× for Yi-34B on two A100s**, and **5.6× for Falcon-180B** with pipeline parallelism versus vLLM. vLLM V1 enables chunked prefill by default whenever possible.

### 3d. Memory chunks (the cache family)

The KV cache can be paged in fixed blocks (vLLM's block tables), evicted (H2O's heavy hitters: a small fraction of tokens carries most attention value), compressed (SnapKV: 3.6× faster generation and 8.2× memory efficiency at 16K, and 380K tokens on one A100-80GB), or compressed layer-wise (PyramidInfer keeps fewer KVs in upper layers).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two serving timelines. Without chunking a 32K-token prefill occupies the batch and decodes wait. With chunked prefill each step carries one prefill chunk plus decodes, keeping inter-token latency low.">
<text class="h" x="20" y="22">Chunked prefill: who runs in each step</text>
<text class="s m" x="20" y="48">no chunking</text>
<text class="s m" x="140" y="48" text-anchor="middle">step 1</text>
<text class="s m" x="206" y="48" text-anchor="middle">step 2</text>
<text class="s m" x="272" y="48" text-anchor="middle">step 3</text>
<text class="s m" x="338" y="48" text-anchor="middle">step 4</text>
<text class="s m" x="404" y="48" text-anchor="middle">step 5</text>
<text class="s m" x="20" y="76">prefill</text>
<rect class="bxa" x="110" y="60" width="260" height="26"/>
<text class="s mono" x="240" y="78" text-anchor="middle">P = 32K tokens</text>
<text class="s m" x="20" y="118">decode</text>
<rect class="bx dash" x="110" y="102" width="60" height="26"/><text class="s m" x="140" y="120" text-anchor="middle">wait</text>
<rect class="bx dash" x="176" y="102" width="60" height="26"/><text class="s m" x="206" y="120" text-anchor="middle">wait</text>
<rect class="bx dash" x="242" y="102" width="60" height="26"/><text class="s m" x="272" y="120" text-anchor="middle">wait</text>
<rect class="bx dash" x="308" y="102" width="60" height="26"/><text class="s m" x="338" y="120" text-anchor="middle">wait</text>
<rect class="bxo" x="374" y="102" width="60" height="26"/><text class="s" x="404" y="120" text-anchor="middle">D</text>
<path class="lw" d="M110,140 H368"/>
<text class="s wa" x="110" y="158">decodes stall: inter-token latency spikes</text>
<text class="h" x="20" y="186">chunked prefill</text>
<text class="s m" x="140" y="186" text-anchor="middle">step 1</text>
<text class="s m" x="206" y="186" text-anchor="middle">step 2</text>
<text class="s m" x="272" y="186" text-anchor="middle">step 3</text>
<text class="s m" x="338" y="186" text-anchor="middle">step 4</text>
<text class="s m" x="404" y="186" text-anchor="middle">step 5</text>
<text class="s m" x="20" y="214">prefill</text>
<rect class="bxa" x="110" y="198" width="60" height="26"/><text class="s mono" x="140" y="216" text-anchor="middle">P/4</text>
<rect class="bxa" x="176" y="198" width="60" height="26"/><text class="s mono" x="206" y="216" text-anchor="middle">P/4</text>
<rect class="bxa" x="242" y="198" width="60" height="26"/><text class="s mono" x="272" y="216" text-anchor="middle">P/4</text>
<rect class="bxa" x="308" y="198" width="60" height="26"/><text class="s mono" x="338" y="216" text-anchor="middle">P/4</text>
<text class="s m" x="20" y="256">decode</text>
<rect class="bxo" x="110" y="240" width="60" height="26"/><text class="s" x="140" y="258" text-anchor="middle">D</text>
<rect class="bxo" x="176" y="240" width="60" height="26"/><text class="s" x="206" y="258" text-anchor="middle">D</text>
<rect class="bxo" x="242" y="240" width="60" height="26"/><text class="s" x="272" y="258" text-anchor="middle">D</text>
<rect class="bxo" x="308" y="240" width="60" height="26"/><text class="s" x="338" y="258" text-anchor="middle">D</text>
<rect class="bxo" x="374" y="240" width="60" height="26"/><text class="s" x="404" y="258" text-anchor="middle">D</text>
<text class="s m" x="20" y="288">token budget = max_num_batched_tokens; decodes go first</text>
</svg>
<figcaption>Chunked prefill keeps the decode stream moving by paying the prefill in slices; the first token arrives later, but every token after it arrives on time.</figcaption>
</figure>

## 4. Retrieval-augmented long context

Retrieval and long context solve the same problem from opposite ends: which tokens should reach the model? RAG fetches a few passages; a long window brings everything.

- **RAG (Lewis et al., 2020)** combines a parametric seq2seq generator with a non-parametric dense index (Wikipedia) and a neural retriever, giving provenance and knowledge that can be updated without retraining.
- **RETRO (2021)** scales the idea: a 2-trillion-token database, chunked cross-attention into retrieved neighbours, and performance comparable to GPT-3 and Jurassic-1 on the Pile with **25× fewer parameters**.
- **Lost in the Middle (2023)** shows that a long window is not uniform access: accuracy is highest when the relevant passage is at the beginning or end of the context and degrades in the middle.
- **RAG vs long context (2024)**: with sufficient resources, long-context models beat RAG on average quality, but RAG is far cheaper. **Self-Route** lets the model decide per query, getting near long-context quality at a fraction of the cost.

The practical split: use retrieval when the corpus is much larger than the window, changes often, or needs citations; use the long window when the task needs reasoning across the whole document (or across many documents at once); use both when the question is "find it, then reason over it".

## 5. Ring attention and distributed training

### Why model parallelism is not enough

Tensor parallelism splits weights by head or feature, pipeline parallelism splits layers, data parallelism replicates the model. None of them splits the **sequence**. Activation memory for T tokens grows with T, and at 1M tokens no single device holds even one layer's activations for a full forward pass. **Sequence parallelism** (context parallelism) splits T across devices instead.

### Ring Attention

Each device owns one Q block and starts with the matching K/V block. At every step a device computes blockwise attention for its Q against the K/V it holds, then sends that K/V block to the next device while receiving the next one. Communication of K/V overlaps with the attention and feed-forward compute, so the ring costs no extra time when blocks are large enough. Memory per device is O(block), not O(T²) or even O(T). The result is exact attention, not an approximation, and context grows with device count (millions of tokens demonstrated).

The block size must be big enough that the transfer hides under the compute. In the paper's own table, an A100 over NVLink needs a minimum block of about **1K tokens**, while an A100 over InfiniBand needs about **24.5K** (minimum sequence length ~6.2K vs ~149.5K). On a slow network, small blocks simply do not overlap.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A four-step ring schedule. Each row is a device, each column a step; the K/V block a device holds moves one place around the ring each step, so after four steps every query block has met every key block.">
<text class="h" x="20" y="22">Ring schedule: K/V blocks rotate, every pair meets</text>
<text class="s m" x="167" y="52" text-anchor="middle">step 1</text>
<text class="s m" x="225" y="52" text-anchor="middle">step 2</text>
<text class="s m" x="283" y="52" text-anchor="middle">step 3</text>
<text class="s m" x="341" y="52" text-anchor="middle">step 4</text>
<text class="s m" x="134" y="82" text-anchor="end">GPU 0</text>
<text class="s m" x="134" y="114" text-anchor="end">GPU 1</text>
<text class="s m" x="134" y="146" text-anchor="end">GPU 2</text>
<text class="s m" x="134" y="178" text-anchor="end">GPU 3</text>
<rect class="bxa" x="140" y="64" width="54" height="26"/><text class="s mono" x="167" y="82" text-anchor="middle">K0</text>
<rect class="bx" x="198" y="64" width="54" height="26"/><text class="s mono" x="225" y="82" text-anchor="middle">K3</text>
<rect class="bx" x="256" y="64" width="54" height="26"/><text class="s mono" x="283" y="82" text-anchor="middle">K2</text>
<rect class="bx" x="314" y="64" width="54" height="26"/><text class="s mono" x="341" y="82" text-anchor="middle">K1</text>
<rect class="bx" x="140" y="96" width="54" height="26"/><text class="s mono" x="167" y="114" text-anchor="middle">K1</text>
<rect class="bxa" x="198" y="96" width="54" height="26"/><text class="s mono" x="225" y="114" text-anchor="middle">K0</text>
<rect class="bx" x="256" y="96" width="54" height="26"/><text class="s mono" x="283" y="114" text-anchor="middle">K3</text>
<rect class="bx" x="314" y="96" width="54" height="26"/><text class="s mono" x="341" y="114" text-anchor="middle">K2</text>
<rect class="bx" x="140" y="128" width="54" height="26"/><text class="s mono" x="167" y="146" text-anchor="middle">K2</text>
<rect class="bx" x="198" y="128" width="54" height="26"/><text class="s mono" x="225" y="146" text-anchor="middle">K1</text>
<rect class="bxa" x="256" y="128" width="54" height="26"/><text class="s mono" x="283" y="146" text-anchor="middle">K0</text>
<rect class="bx" x="314" y="128" width="54" height="26"/><text class="s mono" x="341" y="146" text-anchor="middle">K3</text>
<rect class="bx" x="140" y="160" width="54" height="26"/><text class="s mono" x="167" y="178" text-anchor="middle">K3</text>
<rect class="bx" x="198" y="160" width="54" height="26"/><text class="s mono" x="225" y="178" text-anchor="middle">K2</text>
<rect class="bx" x="256" y="160" width="54" height="26"/><text class="s mono" x="283" y="178" text-anchor="middle">K1</text>
<rect class="bxa" x="314" y="160" width="54" height="26"/><text class="s mono" x="341" y="178" text-anchor="middle">K0</text>
<text class="s m" x="20" y="216">at step t, GPU r holds block (r − t) mod 4; blue = its own block</text>
<text class="s" x="20" y="236">after 4 steps every Q block has met every K block: exact attention.</text>
<text class="s wa" x="20" y="256">causal masking skips half the blocks, so devices finish at different times.</text>
<text class="s ok" x="20" y="276">striped attention spreads tokens so every device does equal work.</text>
</svg>
<figcaption>The ring pass covers every query-key pair exactly once; the only question is whether the next block arrives before the current one is finished.</figcaption>
</figure>

### Variants

- **Striped Attention** fixes the causal load imbalance: instead of contiguous subsequences, each device gets every k-th token, so the triangular work is spread evenly. It reports **1.45× at 256K** on A100/TPUv4 and **1.65× at 786K** on 16 TPUv4.
- **DeepSpeed-Ulysses** uses an all-to-all instead of point-to-point: split by sequence, exchange so each device owns whole heads, compute, exchange back. Communication volume stays constant as sequence length and device count grow together, and it reports **2.5× faster training at 4× longer sequence** than the prior state of the art.
- **USP** unifies ring and Ulysses and reports **47% MFU on two 8×A800 nodes at 208K tokens** with Llama-3-8B.
- **LoongTrain** combines head-parallel and context-parallel "2D attention" with a Double-Ring-Attention schedule, beating both Ulysses and Megatron context parallelism in its experiments.

In practice a long-context training job is hybrid: FSDP or ZeRO across nodes, tensor parallel within a node, context parallel (ring or Ulysses) across the sequence, activation checkpointing to keep the rest alive, and a block size chosen from the interconnect bandwidth.

## 6. Long-context benchmarks

What should a benchmark measure? At least: single-fact retrieval, multi-fact and multi-hop reasoning, aggregation and counting, tracking, code and structured data, summarization, instruction following, and robustness to distractors and position. Each published test covers a slice:

- **Needle in a Haystack (NIAH):** hide one sentence in irrelevant text, ask for it. Cheap, popular, and saturating; it tests retrieval only.
- **RULER:** extends NIAH with multiple needles, multi-hop tracing and aggregation across 13 task types. Of 17 long-context LMs, **only half maintained satisfactory performance at 32K tokens even though all claimed at least 32K**.
- **LongBench:** 21 datasets, 6 task categories, English and Chinese; average 6,711 words (English).
- **∞Bench:** the first benchmark averaging **over 100K tokens**, mixing synthetic and realistic tasks in English and Chinese.
- **LongBench v2:** 503 multiple-choice questions over 8K to 2M words, from single-doc QA to code repositories; human experts score **53.7%** and the best model answering directly **50.1%**, while o1-preview reaches **57.7%**.
- **HELMET:** seven application-centric categories up to 128K, with model-based metrics, evaluated on **59 models**. It finds that **NIAH does not reliably predict downstream performance** and that open models lag closed ones on full-context reasoning.
- **NoLiMa:** removes literal overlap between question and needle, forcing latent association. Of 13 models claiming ≥128K, **11 drop below 50% of their short-context baseline at 32K**; GPT-4o falls from 99.3% to 69.7%.
- **BABILong:** reasoning-in-a-haystack; popular LLMs effectively use only **10–20% of their context**, RAG gets ~60% on single-fact QA regardless of length, and a fine-tuned recurrent memory Transformer handles up to 50M tokens.
- **Lost in the Middle:** the position effect; see above.
- **MRCR / Graphwalks (OpenAI):** multi-needle coreference and multi-hop graph walking, closer to real retrieval workloads than a single needle.
- **Gemini 1.5's own study:** near-perfect retrieval (>99%) up to at least 10M tokens, the high-water mark for a published retrieval test.

Evaluation traps worth remembering: a claimed window is not an effective window; a single needle is not understanding; position matters; exact-match and LLM judges can disagree; benchmarks leak into training data; and base models must be tested with the prompt format they expect.

## 7. Combining techniques in practice

No single trick gives 1M tokens. Production stacks combine independent layers, each buying a factor:

| Layer | What it buys | Examples |
|---|---|---|
| Positions | a few × extrapolation, then finetuning | PI, NTK/YaRN, LongRoPE, ABF, DCA, NoPE layers |
| Attention pattern | fewer scores per token | window + global (Longformer, Gemma 2), learned sparse (NSA, MoBA), linear/hybrid (MiniMax-01, Jamba) |
| KV memory | constant or sublinear cache | GQA/MLA, paging, quantization, eviction (H2O, SnapKV) |
| Kernels | removes the memory round-trips | FlashAttention, fused RoPE
| Serving | keeps latency flat | chunked prefill, prefix caching, prefill/decode disaggregation |
| Training | makes T fit at all | long-data mix, progressive length, ring/Ulysses, checkpointing |
| Retrieval | handles corpora larger than any window | RAG, vector index, reranker, citations |
| Evaluation | tells you what actually works | NIAH, RULER, HELMET, LongBench v2, ∞Bench, NoLiMa |

Worked examples:

- **Qwen2.5-1M** is the clearest full stack: ABF (base 10K → 1M → 5M → 10M), continued pretraining through 262K, DCA plus YaRN attention scaling for extrapolation, MInference sparse attention, and chunked prefill in its own inference engine, for **3–7× prefill speedup at 1M tokens**.
- **Llama 3.1** uses θ = 500,000, GQA with 8 KV heads, and continued pretraining to 128K.
- **Llama 4 Scout** claims **10M** with iRoPE (NoPE layers interleaved with RoPE) and inference-time attention temperature scaling.
- **Gemini 1.5** is a sparse MoE trained for multimodality; its report demonstrates retrieval up to 10M tokens, with API context limits below that.
- **MiniMax-01** interleaves lightning (linear) attention with softmax attention every seven blocks, training at 1M and extrapolating to 4M at inference.
- **DeepSeek-V3** extends in two stages, 32K then 128K, after pretraining.
- **Claude Sonnet 4** offers a 1M-token beta (5× its standard window); **GPT-4.1** offers 1M with an emphasis on multi-needle retrieval.

A decision guide:

- Corpus much bigger than the window, or changing daily → retrieval first.
- Whole-document or whole-repo reasoning → long window, with retrieval to choose the documents.
- One GPU, many concurrent long requests → GQA/MLA, paged KV, chunked prefill, prefix caching.
- Training at T ≥ 128K → context parallelism (ring or Ulysses), not more tensor parallelism.
- Benchmarking → RULER and HELMET, not just NIAH, and always at your own task lengths.

## Traps

- **Claimed vs effective context.** RULER and NoLiMa both show large gaps. Measure at length.
- **"It fits" is not "it attends".** Lost in the Middle applies even to models built for long input.
- **Position tricks without finetuning plateau.** PI/YaRN/LongRoPE all report the finetuning stage as the part that makes it real.
- **Ring attention on a slow network.** If the block is too small to hide the transfer, the ring is slower than recomputation.
- **Chunked prefill is a latency trade.** ITL improves, TTFT can worsen.
- **Retrieval can break reasoning.** Chunk boundaries cut the evidence a multi-hop question needs.
- **Saturated benchmarks.** If a model scores 100% on NIAH, it tells you nothing; move to RULER/HELMET/LongBench v2.

## Recall

1. Why does the KV cache scale linearly while attention compute scales quadratically?
2. What does Position Interpolation change, and what does NTK-aware scaling change instead?
3. Why does ring attention need a minimum block size, and why does causal masking need striping?
4. Why can a model with a 128K window fail on a 32K task?

<details><summary>Answers</summary>

1. Every token's K and V are stored once (linear in T), but every token's query is compared with every key (T² comparisons).
2. PI compresses all position indices uniformly (`m·L/L'`); NTK-aware raises the RoPE base so fast dimensions stay nearly unchanged while slow ones are interpolated.
3. K/V transfer must be hidden under the block's compute; a block that is too small finishes before the next arrives. With causal attention the work is triangular, so contiguous blocks leave some devices idle; striping spreads the tokens evenly.
4. The window is a capability limit, not a guarantee: position effects (lost in the middle), weak retrieval, distractor sensitivity and insufficient long-context training all reduce the effective length (RULER, NoLiMa).

</details>

## Sources

- Dai et al., *Transformer-XL*, arXiv:1901.02860.
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv:2104.09864.
- Chen et al., *Extending Context Window of Large Language Models via Positional Interpolation*, arXiv:2306.15595.
- Peng et al., *YaRN*, arXiv:2309.00071.
- Ding et al., *LongRoPE*, arXiv:2402.13753.
- Liu et al., *Ring Attention with Blockwise Transformers*, arXiv:2310.01889.
- Brandon et al., *Striped Attention*, arXiv:2311.09431.
- Jacobs et al., *DeepSpeed Ulysses*, arXiv:2309.14509.
- Fang et al., *USP: A Unified Sequence Parallelism Approach*, arXiv:2405.07719.
- Gu et al., *LoongTrain*, arXiv:2406.18485.
- Agrawal et al., *Sarathi-Serve*, arXiv:2403.02310.
- Xiao et al., *StreamingLLM / attention sinks*, arXiv:2309.17453.
- Zhang et al., *H2O*, arXiv:2306.14048.
- Li et al., *SnapKV*, arXiv:2404.14469.
- Lewis et al., *RAG*, arXiv:2005.11401.
- Borgeaud et al., *RETRO*, arXiv:2112.04426.
- Liu et al., *Lost in the Middle*, arXiv:2307.03172.
- Li et al., *Retrieval Augmented Generation or Long-Context LLMs?*, arXiv:2407.16833.
- Hsieh et al., *RULER*, arXiv:2404.06654.
- Bai et al., *LongBench*, arXiv:2308.14508.
- Zhang et al., *∞Bench*, arXiv:2402.13718.
- Bai et al., *LongBench v2*, arXiv:2412.15204.
- Yen et al., *HELMET*, arXiv:2410.02694.
- Modarressi et al., *NoLiMa*, arXiv:2502.05167.
- Kuratov et al., *BABILong*, arXiv:2406.10149.
- Gemma Team, *Gemma 2*, arXiv:2408.00118.
- Qwen Team, *Qwen2.5-1M Technical Report*, arXiv:2501.15383.
- Gemini Team, *Gemini 1.5*, arXiv:2403.05530.
- Grattafiori et al., *The Llama 3 Herd of Models*, arXiv:2407.21783.
- MiniMax, *MiniMax-01*, arXiv:2501.08313.
- DeepSeek-AI, *DeepSeek-V3*, arXiv:2412.19437.
- Beltagy et al., *Longformer*, arXiv:2004.05150; Zaheer et al., *BigBird*, arXiv:2007.14062.
- Bulatov et al., *Recurrent Memory Transformer*, arXiv:2207.06881; Wu et al., *Memorizing Transformers*, arXiv:2203.08913.
- Yuan et al., *Native Sparse Attention*, arXiv:2502.11089; Lu et al., *MoBA*, arXiv:2502.13189.
- Chen et al., *LongLoRA*, arXiv:2309.12307; Jin et al., *Self-Extend*, arXiv:2401.01325.
- vLLM docs, *Optimization and Tuning* (chunked prefill): https://docs.vllm.ai/en/latest/configuration/optimization.html
- Anthropic, *Claude Sonnet 4 now supports 1M tokens of context* (Aug 2025): https://www.anthropic.com/news/1m-context
- OpenAI, *Introducing GPT-4.1* (Apr 2025): https://openai.com/index/gpt-4-1/
- Meta, *Llama 4 multimodal intelligence* (10M for Scout): https://ai.meta.com/blog/llama-4-multimodal-intelligence/

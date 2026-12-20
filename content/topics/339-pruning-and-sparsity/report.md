# 339 — Pruning and Sparsity

**Part:** 09 Large Language Models > Efficient Models — Quantization, Pruning & Distillation > Pruning and sparsity
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read primary sources → notes → report

A model that answers well but does not fit is not deployable. Pruning is the oldest compression trick in deep learning: delete what the network barely uses, then repair the damage.

## The mask view

Every pruning method, from 1989 to SparseGPT, can be written as a binary mask over the weights:

```text
W' = W ⊙ M          sparsity s = 1 - nnz(M) / numel(M)
```

The forward pass keeps its shape: the same matrices, the same FLOPs, unless the kernel skips the zeros. What changes is what must be stored, what can be skipped, and therefore which hardware can go faster. Two models at the same sparsity can behave completely differently, because the *pattern* of zeros decides whether a GPU can skip them.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="A 4 by 4 weight matrix is multiplied element by element with a 0/1 mask. The result keeps three nonzeros in each row of four. The sparsity is one minus the number of ones divided by sixteen, here 25 percent pruned.">
<text class="h" x="16" y="22">Pruning = a mask, not a new shape</text>
<text class="s m" x="16" y="48">W (weights)</text>
<rect class="bx" x="16" y="58" width="34" height="30"/><text class="mono s" x="33" y="77" text-anchor="middle">.4</text>
<rect class="bx" x="50" y="58" width="34" height="30"/><text class="mono s" x="67" y="77" text-anchor="middle">-.9</text>
<rect class="bx" x="84" y="58" width="34" height="30"/><text class="mono s" x="101" y="77" text-anchor="middle">.1</text>
<rect class="bx" x="118" y="58" width="34" height="30"/><text class="mono s" x="135" y="77" text-anchor="middle">.7</text>
<rect class="bx" x="16" y="88" width="34" height="30"/><text class="mono s" x="33" y="107" text-anchor="middle">.2</text>
<rect class="bx" x="50" y="88" width="34" height="30"/><text class="mono s" x="67" y="107" text-anchor="middle">.5</text>
<rect class="bx" x="84" y="88" width="34" height="30"/><text class="mono s" x="101" y="107" text-anchor="middle">-.3</text>
<rect class="bx" x="118" y="88" width="34" height="30"/><text class="mono s" x="135" y="107" text-anchor="middle">.8</text>
<rect class="bx" x="16" y="118" width="34" height="30"/><text class="mono s" x="33" y="137" text-anchor="middle">.6</text>
<rect class="bx" x="50" y="118" width="34" height="30"/><text class="mono s" x="67" y="137" text-anchor="middle">-.1</text>
<rect class="bx" x="84" y="118" width="34" height="30"/><text class="mono s" x="101" y="137" text-anchor="middle">.4</text>
<rect class="bx" x="118" y="118" width="34" height="30"/><text class="mono s" x="135" y="137" text-anchor="middle">.2</text>
<rect class="bx" x="16" y="148" width="34" height="30"/><text class="mono s" x="33" y="167" text-anchor="middle">-.2</text>
<rect class="bx" x="50" y="148" width="34" height="30"/><text class="mono s" x="67" y="167" text-anchor="middle">.3</text>
<rect class="bx" x="84" y="148" width="34" height="30"/><text class="mono s" x="101" y="167" text-anchor="middle">.9</text>
<rect class="bx" x="118" y="148" width="34" height="30"/><text class="mono s" x="135" y="167" text-anchor="middle">-.5</text>
<text class="mono s m" x="162" y="100">⊙</text>
<text class="s m" x="180" y="48">M (mask)</text>
<rect class="bxa" x="180" y="58" width="34" height="30"/><text class="mono s" x="197" y="77" text-anchor="middle">1</text>
<rect class="bxa" x="214" y="58" width="34" height="30"/><text class="mono s" x="231" y="77" text-anchor="middle">1</text>
<rect class="bx dash" x="248" y="58" width="34" height="30"/><text class="mono s m" x="265" y="77" text-anchor="middle">0</text>
<rect class="bxa" x="282" y="58" width="34" height="30"/><text class="mono s" x="299" y="77" text-anchor="middle">1</text>
<rect class="bxa" x="180" y="88" width="34" height="30"/><text class="mono s" x="197" y="107" text-anchor="middle">1</text>
<rect class="bxa" x="214" y="88" width="34" height="30"/><text class="mono s" x="231" y="107" text-anchor="middle">1</text>
<rect class="bxa" x="248" y="88" width="34" height="30"/><text class="mono s" x="265" y="107" text-anchor="middle">1</text>
<rect class="bx dash" x="282" y="88" width="34" height="30"/><text class="mono s m" x="299" y="107" text-anchor="middle">0</text>
<rect class="bx dash" x="180" y="118" width="34" height="30"/><text class="mono s m" x="197" y="137" text-anchor="middle">0</text>
<rect class="bxa" x="214" y="118" width="34" height="30"/><text class="mono s" x="231" y="137" text-anchor="middle">1</text>
<rect class="bxa" x="248" y="118" width="34" height="30"/><text class="mono s" x="265" y="137" text-anchor="middle">1</text>
<rect class="bxa" x="282" y="118" width="34" height="30"/><text class="mono s" x="299" y="137" text-anchor="middle">1</text>
<rect class="bxa" x="180" y="148" width="34" height="30"/><text class="mono s" x="197" y="167" text-anchor="middle">1</text>
<rect class="bx dash" x="214" y="148" width="34" height="30"/><text class="mono s m" x="231" y="167" text-anchor="middle">0</text>
<rect class="bxa" x="248" y="148" width="34" height="30"/><text class="mono s" x="265" y="167" text-anchor="middle">1</text>
<rect class="bxa" x="282" y="148" width="34" height="30"/><text class="mono s" x="299" y="167" text-anchor="middle">1</text>
<path class="la" d="M322,103 H342" marker-end="url(#p339ra)"/>
<defs><marker id="p339ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="352" y="48">W ⊙ M</text>
<rect class="bxo" x="352" y="58" width="34" height="30"/><text class="mono s" x="369" y="77" text-anchor="middle">.4</text>
<rect class="bxo" x="386" y="58" width="34" height="30"/><text class="mono s" x="403" y="77" text-anchor="middle">-.9</text>
<rect class="bx dash" x="420" y="58" width="34" height="30"/><text class="mono s m" x="437" y="77" text-anchor="middle">0</text>
<rect class="bxo" x="352" y="88" width="34" height="30"/><text class="mono s" x="369" y="107" text-anchor="middle">.7</text>
<rect class="bxo" x="386" y="88" width="34" height="30"/><text class="mono s" x="403" y="107" text-anchor="middle">.2</text>
<rect class="bxo" x="420" y="88" width="34" height="30"/><text class="mono s" x="437" y="107" text-anchor="middle">.5</text>
<text class="mono s ok" x="16" y="200">nnz = 12 of 16  →  sparsity = 25%</text>
</svg>
<figcaption>Pruning only ever multiplies by a 0/1 mask: the tensor keeps its shape, and the count of ones fixes the sparsity.</figcaption>
</figure>

Why bother?

- **Memory.** Fewer bytes to store and to load. Token generation is memory-bandwidth-bound, so reading fewer weight bytes can mean faster tokens even when the FLOP count is unchanged.
- **Compute.** Only if the hardware can skip the zeros: 2:4 Sparse Tensor Cores, sparse kernels.
- **Structure.** Pruning exposes which parts of the model were doing little, which is also a form of architecture search.

## A short history

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="Timeline of pruning: 1989 Optimal Brain Damage, 1993 Optimal Brain Surgeon, 2015 magnitude pruning with retraining, 2016 Deep Compression, 2017 gradual pruning, 2019 lottery ticket hypothesis, 2020 movement pruning, 2021 2:4 Sparse Tensor Cores, 2023 SparseGPT and Wanda, 2024 structured and layer pruning for LLMs.">
<path class="gr" d="M92,34 V300"/>
<circle class="fa" cx="92" cy="42" r="4"/>
<text class="s mono" x="84" y="46" text-anchor="end">1989</text>
<text class="s" x="104" y="46">Optimal Brain Damage: score by second derivative</text>
<circle class="fa" cx="92" cy="68" r="4"/>
<text class="s mono" x="84" y="72" text-anchor="end">1993</text>
<text class="s" x="104" y="72">Optimal Brain Surgeon: Hessian inverse, weight update</text>
<circle class="fa" cx="92" cy="94" r="4"/>
<text class="s mono" x="84" y="98" text-anchor="end">2015</text>
<text class="s" x="104" y="98">Magnitude pruning + retrain (Han et al.)</text>
<circle class="fa" cx="92" cy="120" r="4"/>
<text class="s mono" x="84" y="124" text-anchor="end">2016</text>
<text class="s" x="104" y="124">Deep Compression: prune, quantize, Huffman</text>
<circle class="fa" cx="92" cy="146" r="4"/>
<text class="s mono" x="84" y="150" text-anchor="end">2017</text>
<text class="s" x="104" y="150">Gradual magnitude pruning during training</text>
<circle class="fa" cx="92" cy="172" r="4"/>
<text class="s mono" x="84" y="176" text-anchor="end">2019</text>
<text class="s" x="104" y="176">Lottery ticket hypothesis: iterative pruning</text>
<circle class="fa" cx="92" cy="198" r="4"/>
<text class="s mono" x="84" y="202" text-anchor="end">2020</text>
<text class="s" x="104" y="202">Movement pruning: first-order, during fine-tuning</text>
<circle class="fa" cx="92" cy="224" r="4"/>
<text class="s mono" x="84" y="228" text-anchor="end">2021</text>
<text class="s" x="104" y="228">2:4 Sparse Tensor Cores (NVIDIA Ampere)</text>
<circle class="fa" cx="92" cy="250" r="4"/>
<text class="s mono" x="84" y="254" text-anchor="end">2023</text>
<text class="s" x="104" y="254">SparseGPT and Wanda: one-shot LLM pruning</text>
<circle class="fa" cx="92" cy="276" r="4"/>
<text class="s mono" x="84" y="280" text-anchor="end">2024</text>
<text class="s" x="104" y="280">Structured and layer pruning for LLMs</text>
<text class="s m" x="104" y="304">the pattern, not the sparsity, decides what speeds up</text>
</svg>
<figcaption>The same idea, rediscovered for each hardware generation: score, remove, recover.</figcaption>
</figure>

## The four questions every pruning method answers

1. **What is removed?** A single weight, a row or channel, an attention head, an entire layer, an embedding row (a vocabulary token), or a block of weights.
2. **What pattern?** Unstructured (any weight), semi-structured (N:M groups), or structured (whole units).
3. **When?** During pretraining, after training, or while fine-tuning.
4. **How is importance scored, and how is the damage repaired?** Magnitude, movement, second-order; then nothing, fine-tuning, distillation, or retraining.

Most names in the literature are just one answer to each question. "SparseGPT" is unstructured + post-training + Hessian score + weight reconstruction + optional quantization. "LLM-Pruner" is structured + post-training + gradient score + LoRA recovery.

## Unstructured pruning

Remove individual weights, keep the shape. The result is a sparse matrix, stored as values plus indices (CSR, or a compressed 2:4 layout).

The classical recipe is Han et al.'s three steps (2015: https://arxiv.org/abs/1506.02626): train, prune the small weights, retrain the survivors. On ImageNet it cut AlexNet from 61M to 6.7M parameters (9x) and VGG-16 from 138M to 10.3M (13x) with no accuracy loss. Deep Compression then stacked quantization and Huffman coding on top (https://arxiv.org/abs/1510.00149): 9-13x fewer connections, 5 bits per connection, 35x smaller AlexNet (240 MB to 6.9 MB) and 49x smaller VGG-16 (552 MB to 11.3 MB), with 3-4x layerwise speedup on the CPU/GPU/mobile benchmarks they measured.

The surprising part is how hard it is to beat plain magnitude pruning. Gale et al. ran thousands of experiments at scale and found complex pruning methods "perform inconsistently", while simple magnitude pruning achieved comparable or better results (2019: https://arxiv.org/abs/1902.09574).

Unstructured sparsity, however, rarely speeds anything up by itself. As the movement-pruning authors put it, "current hardware does not support optimized inference for sparse models" (2020: https://arxiv.org/abs/2005.07683). A 50% sparse matrix still multiplies dense unless the kernel knows how to skip. That gap is what semi-structured and structured pruning close.

## Structured pruning

Remove whole units: neurons, channels, heads, layers. The result is a *smaller dense* model, so every GPU, CPU and phone gets the speedup with no special kernel.

- **LLM-Pruner** scores coupled structures by gradient information, prunes them task-agnostically, and recovers with LoRA in about 3 hours on 50K samples. At 20% parameters removed it kept 94.97% of the original performance; at 50% accuracy degrades badly (2023: https://arxiv.org/abs/2305.11627).
- **FLAP** is retraining-free: it scores a column by how much the output feature map fluctuates when that column is removed, adapts the compression ratio per layer, and adds bias terms to compensate. It beats LLM-Pruner and a structured Wanda variant at the same pruning ratio (2023: https://arxiv.org/abs/2312.11983).
- **SliceGPT** uses computational invariance: rotating the hidden space lets it delete whole rows and columns of every weight matrix, embeddings included, so the model is genuinely smaller and runs faster without kernel tricks. It removed up to 25% of the parameters of LLaMA2-70B, OPT-66B and Phi-2 while keeping 99%, 99% and 90% of zero-shot performance (2024: https://arxiv.org/abs/2401.15024).
- **Sheared LLaMA** prunes LLaMA2-7B to a target shape (layers, heads, intermediate and hidden dims) and continues pretraining with dynamic data mixing, producing 1.3B and 2.7B models at about 3% of the compute of training them from scratch (2023: https://arxiv.org/abs/2310.06694).

Structured pruning is the one that actually shrinks latency, but it needs a recovery phase, and aggressive ratios collapse without one.

## Semi-structured: 2:4 sparsity

The one pattern the hardware loves: in every group of four contiguous weights, keep at most two. That is 50% sparsity, and NVIDIA's Ampere Tensor Cores can execute it at **twice the math throughput** of dense matrix units (Mishra et al., 2021: https://arxiv.org/abs/2104.08378).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="One group of four fp16 weights keeps two values and a two-bit mask. Dense storage is 64 bits, 2:4 storage is 32 bits of values plus 4 bits of metadata, 36 bits, which is 56.25 percent of dense. The Sparse Tensor Core does twice the multiply-accumulate throughput in theory.">
<text class="h" x="16" y="22">2:4: two of every four</text>
<text class="s m" x="16" y="50">one group (fp16)</text>
<rect class="bxa" x="16" y="60" width="44" height="32"/><text class="mono s" x="38" y="81" text-anchor="middle">0.7</text>
<rect class="bx dash" x="60" y="60" width="44" height="32"/><text class="mono s m" x="82" y="81" text-anchor="middle">0</text>
<rect class="bx dash" x="104" y="60" width="44" height="32"/><text class="mono s m" x="126" y="81" text-anchor="middle">0</text>
<rect class="bxa" x="148" y="60" width="44" height="32"/><text class="mono s" x="170" y="81" text-anchor="middle">-1.2</text>
<text class="mono s ac" x="204" y="81">mask 1001</text>
<text class="s m" x="16" y="124">bits stored</text>
<rect class="bxw" x="16" y="134" width="256" height="26"/><text class="s" x="144" y="152" text-anchor="middle">dense: 4 × 16 = 64 bits</text>
<rect class="bxo" x="16" y="166" width="144" height="26"/><text class="s" x="88" y="184" text-anchor="middle">2:4: 32 + 4 = 36 bits</text>
<text class="s ok" x="168" y="184">36 / 64 = 56.25% of dense</text>
<text class="h" x="16" y="222">throughput, in theory</text>
<text class="s" x="16" y="242">sparse Tensor Core: 2× the math per cycle, 44% less weight memory</text>
</svg>
<figcaption>2:4 keeps half the values plus a 2-bit mask per kept value: 56.25% of dense fp16 memory, and 2x math throughput on Sparse Tensor Cores.</figcaption>
</figure>

The memory saving is smaller than the sparsity suggests. PyTorch's docs give the formula: compressed size over dense size is `1/2 + 1/e` for bit width `e`, which is 56.25% for fp16 or bf16 and 62.5% for int8 (https://pytorch.org/docs/2.16/sparse.html). The metadata is 2 bits per specified element, and the tensor must be 2D with dimensions that are multiples of 64 (fp16/bf16) or 128 (int8).

On the software side: TensorRT 8.0+ supports sparse convolution (`--sparsity=enable`, `BuilderFlag::kSPARSE_WEIGHTS`), and cuSPARSELt supplies sparse GEMM when TensorRT's shapes are not ideal (NVIDIA, 2023: https://developer.nvidia.com/blog/structured-sparsity-in-the-nvidia-ampere-architecture-and-applications-in-search-engines/). PyTorch exposes it through `torch.sparse.to_sparse_semi_structured` and a Tensor subclass that dispatches to the fast kernels.

The catch: 2:4 only helps if the model was trained or fine-tuned for it. NVIDIA's recipe is train dense → prune to 2:4 → retrain with the mask fixed, optionally progressively, then optionally quantize and distill.

## Iterative magnitude pruning

One-shot pruning at a high ratio destroys a model. Iterating a little at a time works far better:

1. Train to convergence.
2. Score weights by `|w|` and mask the smallest fraction.
3. Retrain (or fine-tune) the survivors.
4. Repeat until the target sparsity.

Han et al. used exactly this loop (prune, retrain, repeat). Zhu & Gupta turned it into a smooth *gradual pruning* schedule inside one training run: sparsity rises along a cubic curve while the learning rate is still high, so the network has time to adapt at every level (2017: https://arxiv.org/abs/1710.01878). They showed large-sparse models consistently beat small-dense models with the same memory footprint, and reached up to 10x fewer nonzero parameters with minimal accuracy loss.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Iterative pruning loop: train, mask the smallest weights, retrain, repeat. Beside it, a staircase curve of remaining weights on a log axis falls from 100 percent to about 10 percent over four rounds, against a dashed target line at 10 percent.">
<text class="h" x="16" y="22">Iterate, do not amputate</text>
<rect class="bxa" x="16" y="40" width="130" height="34" rx="5"/><text class="s" x="81" y="62" text-anchor="middle">train</text>
<rect class="bx" x="16" y="94" width="130" height="34" rx="5"/><text class="s" x="81" y="116" text-anchor="middle">mask smallest |w|</text>
<rect class="bx" x="16" y="148" width="130" height="34" rx="5"/><text class="s" x="81" y="170" text-anchor="middle">retrain survivors</text>
<path class="la" d="M81,74 V92" marker-end="url(#p339ia)"/>
<path class="la" d="M81,128 V146" marker-end="url(#p339ia)"/>
<path class="la dash" d="M16,165 H6 V57 H14" marker-end="url(#p339ia)"/>
<text class="s m" x="6" y="200">repeat with</text>
<text class="s m" x="6" y="214">a bigger mask</text>
<defs><marker id="p339ia" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M190,190 V40"/>
<path class="ln" d="M190,190 H440"/>
<text class="s m" x="190" y="28" text-anchor="middle">weights left (log)</text>
<text class="s m" x="440" y="212" text-anchor="end">training steps</text>
<text class="s mono" x="182" y="46" text-anchor="end">100%</text>
<text class="s mono" x="182" y="194" text-anchor="end">10%</text>
<path class="lo dash" d="M190,46 H436"/>
<text class="s ok" x="436" y="42" text-anchor="end">target</text>
<path class="lw" d="M190,46 H250 V110 H310 V150 H370 V180 H430"/>
<text class="s m" x="250" y="106" text-anchor="middle">round 1</text>
<text class="s m" x="310" y="146" text-anchor="middle">2</text>
<text class="s m" x="370" y="176" text-anchor="middle">3</text>
<text class="s m" x="430" y="198" text-anchor="middle">4</text>
</svg>
<figcaption>Each round removes a slice and retrains; the mask only ever grows, so the model never has to recover from one huge cut.</figcaption>
</figure>

The lottery-ticket hypothesis gave this loop a second life (Frankle & Carbin, 2019: https://arxiv.org/abs/1803.03635). Train, prune, and *reset the survivors to their original initialization*; the resulting subnetwork ("winning ticket") can be trained from scratch to full accuracy. Iterative pruning found tickets at 10-20% of the original size on MNIST and CIFAR-10, and iterated tickets beat one-shot ones.

Two important counterpoints:

- Liu et al. (2018: https://arxiv.org/abs/1810.05270) found that for structured pruning, training the pruned architecture from scratch reaches the same accuracy as fine-tuning the pruned weights. What matters is the *architecture* the pruning found, not the weights it kept.
- Gale et al. (2019) replicated this at scale: sparse architectures found by pruning could not be trained from scratch to the same performance as joint sparsification and optimization.

So "pruning finds a magic subnetwork" is still contested; "pruning is a slow architecture search" is the safer reading.

## Movement pruning

Magnitude pruning scores a weight by how big it already is. Movement pruning scores it by how fast it is *growing* during fine-tuning (Sanh et al., 2020: https://arxiv.org/abs/2005.07683).

The importance score accumulates the first-order movement over training steps:

```text
S = Σ_t  -W_t ⊙ ∇_W L_t          (weights moving away from zero gain score)
```

- **Hard movement pruning:** keep the top-v weights by `S`, with a straight-through estimator so masked weights keep receiving gradients.
- **Soft movement pruning:** mask by `S > τ` for a global threshold τ, and add a penalty `λ Σ σ(S)` to push scores down and control sparsity.

The difference from magnitude is philosophical and practical: a pretrained weight near zero can have a huge score if fine-tuning keeps pushing it up, while a large pretrained weight that is not useful gets pruned. At low sparsity (more than ~70% weights left) magnitude pruning still wins; at high sparsity movement pruning dominates. With BERT-base on SQuAD at 3% of weights, F1 was 54.5 for magnitude, 73.3 for L0 regularization, 76.3 for hard movement, and 79.9 for soft movement, against 88.1 dense. Adding distillation makes 3% of the parameters usable.

## SparseGPT

SparseGPT (Frantar & Alistarh, 2023: https://arxiv.org/abs/2301.00774) was the first method to prune 100B+ models in one shot, with no retraining.

The idea is layer-wise reconstruction. For each linear layer, find a sparse `Ŵ` that keeps the layer's output on calibration data:

```text
minimize  || W X - Ŵ X ||²     subject to  Ŵ masked at s% sparsity
```

This is the Optimal Brain Surgeon problem, solved greedily column by column: when you prune a weight, you compensate by updating the remaining weights in that row using the inverse Hessian `H⁻¹ = (X Xᵀ + λI)⁻¹`. SparseGPT's contributions are making that tractable and accurate at GPT scale:

- **Row-Hessian challenge.** Rows share `X`, but each row has its own mask, so the masked inverse Hessian differs per row. Recomputing it is far too expensive.
- **Optimal partial updates.** Prune within a block of columns, update only the not-yet-pruned weights using the current inverse Hessian, and reuse it across rows.
- **Iterative blocking.** Choose the mask for a block of columns adaptively, interleaved with reconstruction, instead of fixing the whole mask first.
- **Cholesky + lazy batching.** The same numerical machinery as GPTQ, which also lets it quantize and prune jointly in one pass: a frozen weight is quantized, and the error is compensated like a pruning error.

Results: OPT and BLOOM up to 175B, 50% and 60% unstructured sparsity, 2:4 and 4:8 patterns, run in about 4-4.5 hours on a single A100-80GB. At 60% sparsity perplexity barely moves; on OPT-125M at 50%, perplexity was 36.85 versus 27.66 dense, while plain magnitude pruning blew up to 193. At 2:4 on OPT-66B, perplexity was 8.74 versus 9.34 dense.

## Wanda

Wanda (Sun et al., 2023: https://arxiv.org/abs/2306.11695) asks how much of SparseGPT's cost is actually needed. Its importance score is:

```text
S_ij = |W_ij| · ||X_j||₂
```

the weight magnitude times the L2 norm of the input feature it multiplies, computed from a small calibration set. Two design choices matter:

- **Per-output comparison.** Weights are compared within each output row (all weights feeding output `i`), not across the whole layer. This keeps every output neuron at the same sparsity. The authors found it consistently better than layer-wise comparison for LLMs, and notably did *not* observe the same for image classifiers.
- **No weight update and no Hessian.** One forward pass over calibration data, then prune. That makes the metric computation about 300x faster than SparseGPT's, according to the paper.

Seen from the second-order family, Wanda is Optimal Brain Damage reborn: start from SparseGPT's score `|W|² / diag(H⁻¹)`, drop the inverse (`λ = 0`), keep only the diagonal of `XᵀX`, and the score reduces to `|W_ij| · ||X_j||₂` (the paper walks through exactly this reduction). It works because LLMs have "emergent large magnitude features": a few hidden dimensions have values ~100x larger than typical, so a small weight on one of those features matters a lot.

Quality: Wanda beats magnitude pruning by a wide margin and comes close to SparseGPT, though it is usually slightly behind it. On LLaMA-2 7B zero-shot average at 50% unstructured sparsity: dense 59.99, magnitude 46.94, SparseGPT 54.94, Wanda 54.21. At 2:4: magnitude 44.73, SparseGPT 50.60, Wanda 48.53. Wanda also extends naturally to N:M by comparing inside each group of M consecutive weights.

## SparseGPT vs Wanda, side by side

| | SparseGPT (2023) | Wanda (2023) |
|---|---|---|
| Score | `|W|² / diag(H⁻¹)` | `|W| · ||X||₂` (per output) |
| Weight update | yes, OBS-style reconstruction | none |
| Cost | Hessian inverse + iterative blocking | one forward pass |
| Calibration data | yes (128 × 2048 tokens) | yes, same set |
| Structured N:M | 2:4 and 4:8 | 2:4 and 4:8 |
| Quality at 50% | best one-shot baseline | close, usually a bit worse |
| Speed | hours for 175B | minutes |

Both are post-training, both are one-shot, both need calibration data, and both prune only linear layers (skipping the embedding and the head, which are about 1% of the parameters in an LLM).

## Layer pruning and sharing

Whole layers are the coarsest structured unit, and LLMs turn out to have far more depth redundancy than width redundancy.

- **Attention heads.** Voita et al. (2019: https://arxiv.org/abs/1905.09418) pruned 38 of 48 encoder heads on WMT En-Ru for a 0.15 BLEU drop; important heads are the specialized ones. Michel et al. (2019: https://arxiv.org/abs/1905.10650) showed many heads can be removed at test time, and some layers reduce to a single head.
- **Layers by transformation size.** ShortGPT (Men et al., 2024: https://arxiv.org/abs/2403.03853) defines Block Influence as `BI_i = 1 - E[cos(X_i, X_{i+1})]`: how much a layer rotates its own input. Layers with low BI are nearly identity and can be deleted. It maintains about 90% performance at roughly a quarter of the parameters removed, and finds that deleting layers beats shrinking width (SliceGPT, LLM-Pruner) at the same budget.
- **Layers by representation similarity.** Gromov et al. (2024: https://arxiv.org/abs/2403.17887) measure angular distance between the input of layer ℓ and the input of layer ℓ+n, pick the block of n layers whose removal changes the representation least, delete it, then "heal" with a small amount of QLoRA fine-tuning. Up to about half the layers could go for some open-weight models with minimal QA degradation, using a single 40GB A100.
- **Layers by collapse.** LayerCollapse (2023: https://arxiv.org/abs/2311.17943) regularizes the nonlinearities between fully connected layers toward linearity; a linear activation lets consecutive matrices collapse into one, compressing depth without fine-tuning.
- **Sharing instead of deleting.** ALBERT (Lan et al., 2019: https://arxiv.org/abs/1909.11942) shares parameters across layers rather than removing them: cross-layer sharing plus a factorized embedding (V×E then E×H instead of V×H) gives a BERT-large-sized model with 18x fewer parameters (18M vs 334M) trained 1.7x faster. Sharing attention is nearly free; sharing the FFN costs the most accuracy. MiniLM (2020: https://arxiv.org/abs/2002.10957) takes the related route of distilling the last layer's self-attention into a 6-layer student, 2x faster with >99% of BERT-base accuracy on SQuAD 2.0 and GLUE at 50% of the parameters.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="A stack of transformer blocks. The angular distance between the input of layer l and the input of layer l plus n is measured for each candidate block. The block with the smallest distance is removed and the gap is healed with a little fine-tuning, leaving a shallower stack.">
<text class="h" x="16" y="22">Which layers to delete?</text>
<rect class="bx" x="16" y="40" width="34" height="34"/><text class="s m" x="33" y="62" text-anchor="middle">ℓ</text>
<rect class="bx" x="16" y="78" width="34" height="34"/><text class="s m" x="33" y="100" text-anchor="middle">ℓ+1</text>
<rect class="bxw" x="16" y="116" width="34" height="34"/><text class="s m" x="33" y="138" text-anchor="middle">…</text>
<rect class="bxw" x="16" y="154" width="34" height="34"/><text class="s m" x="33" y="176" text-anchor="middle">ℓ+n</text>
<path class="lw dash" d="M50,133 H96" marker-end="url(#p339la)"/>
<defs><marker id="p339la" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="98" y="116" width="96" height="34" rx="4"/><text class="s" x="146" y="138" text-anchor="middle">block of n</text>
<text class="s m" x="98" y="108">smallest angular distance</text>
<path class="la" d="M194,133 H224" marker-end="url(#p339lab)"/>
<defs><marker id="p339lab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="226" y="116" width="86" height="34" rx="4"/><text class="s" x="269" y="138" text-anchor="middle">heal (LoRA)</text>
<path class="la" d="M312,133 H342" marker-end="url(#p339lac)"/>
<defs><marker id="p339lac" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="344" y="40" width="34" height="34"/><text class="s m" x="361" y="62" text-anchor="middle">1</text>
<rect class="bxo" x="344" y="78" width="34" height="34"/><text class="s m" x="361" y="100" text-anchor="middle">2</text>
<rect class="bxo" x="344" y="116" width="34" height="34"/><text class="s m" x="361" y="138" text-anchor="middle">3</text>
<rect class="bxo" x="344" y="154" width="34" height="34"/><text class="s m" x="361" y="176" text-anchor="middle">4</text>
<text class="s ok" x="400" y="100">shallower</text>
<text class="s ok" x="400" y="116">stack,</text>
<text class="s ok" x="400" y="132">same job</text>
</svg>
<figcaption>Layer pruning picks the block whose removal changes the representation least, then repairs with a little fine-tuning.</figcaption>
</figure>

## Vocabulary pruning

The embedding matrix and the output head are `V × d` each, where `V` is the vocabulary size. Pruning the vocabulary is just structured pruning applied to those rows: delete token rows, remap the ids, and (optionally) retrain.

The trade-off is not the same as for other structured pruning, because the vocabulary is also the tokenizer. Removing tokens makes text encode into *more* tokens, which lengthens every sequence and costs attention time and KV cache. You save embedding parameters but pay per-token compute. That is why vocabulary pruning is mostly a small-model and edge technique, or a multilingual one (drop tokens of languages you will not serve). For 7B+ LLMs the embeddings are a small slice of the parameters, which is exactly why SparseGPT and Wanda skip them and prune only linear layers. ALBERT's factorized embedding is the alternative when the goal is only to shrink `V × d` without touching the tokenizer.

## What sparsity actually buys

Sparsity is a promise about zeros; hardware decides whether the promise is kept.

- **Dense GPU, unstructured zeros:** no speedup unless a sparse kernel is used. Memory still drops if you store the sparse format.
- **2:4 on Ampere/Hopper:** 2x theoretical math throughput and ~44% weight memory saved, but only with Sparse Tensor Cores and the right shapes. PyTorch's docs note that sparse formats can make execution *slower* if the shape or kernel does not fit.
- **Custom sparse layers:** the gain can be large. "Sparse is Enough in Scaling Transformers" (2021: https://arxiv.org/abs/2111.12763) built fully sparse Transformers and reported up to 2x faster decoding at 800M parameters and 20x at 17B, with sparse layers matching dense quality.

The practical rule: choose the pattern by the hardware you will deploy on, then choose the pruning method.

## Combining pruning with quantization and distillation

These methods compose, and the best LLM compression pipelines use all three.

- **Pruning + quantization.** SparseGPT can prune and quantize jointly in one pass; the paper reports 50% weight sparsity with 4-bit quantization at negligible perplexity increase on OPT-175B. TensorRT supports sparse INT8 weights, and Tencent reported 1.3-1.8x acceleration in production with the sparse-INT8 pipeline (NVIDIA, 2023).
- **Sparse outliers + quantization.** SpQR (Dettmers et al., 2023: https://arxiv.org/abs/2306.03078) keeps outlier weights at higher precision, compresses the rest to 3-4 bits, and achieves under 1% relative perplexity loss, running a 33B model on a single 24GB consumer GPU with 15% speedup and more than 4x memory compression.
- **Pruning + distillation.** Movement pruning plus distillation reaches 3% of the parameters with minimal accuracy loss. LLM-Pruner recovers with LoRA. Gromov et al. heal removed layers with QLoRA. Sheared LLaMA continues pretraining the pruned model.

## A decision guide

| Goal | Start with | Why |
|---|---|---|
| Fastest real speedup on a normal GPU | structured pruning (heads, channels, layers) | smaller dense matrices run everywhere |
| Speedup on Ampere+ with minimal accuracy loss | 2:4 + sparse Tensor Cores | 2x math throughput, hardware support |
| One-shot compression of a 70B+ model | Wanda first, SparseGPT if you can afford it | no retraining, minutes vs hours |
| Maximum compression with a training budget | iterative magnitude pruning, then quantization, then distillation | each round repairs the last |
| Fine-tuning an already-trained model | movement pruning | adapts to the task while pruning |
| Understanding which layers matter | ShortGPT BI or angular distance | measures the layer, not the weights |

## Common traps

- **50% zeros is not 2x faster.** It is 0% faster without a kernel that skips zeros.
- **2:4 saves 44% of memory, not 50%**, because of the metadata (56.25% of dense fp16 remains).
- **Retraining-free still needs data.** SparseGPT and Wanda both calibrate on 128 sequences from C4.
- **Perplexity hides damage.** Gromov et al. found QA benchmarks are far more sensitive to layer removal than perplexity, which degrades smoothly.
- **Compare at the same budget.** Same parameter count, same sparsity, same fine-tuning tokens, or the comparison means nothing.
- **The architecture may be the real prize.** Liu et al. and Gale et al. both suggest pruned structure matters more than the surviving weights.
- **Comparison group matters.** Wanda's per-output choice helps LLMs and did not help image classifiers; do not generalize it blindly.

## Check yourself

1. Why can a 50% sparse model be slower than the dense one?
2. What does Wanda multiply together, and which Hessian approximation does it correspond to?
3. Why is 2:4 sparsity more useful to hardware than random 50% sparsity?
4. What does iterative magnitude pruning do that one-shot pruning does not?

## Sources

- Han et al., Learning both Weights and Connections, NeurIPS 2015: https://arxiv.org/abs/1506.02626
- Han et al., Deep Compression, ICLR 2016: https://arxiv.org/abs/1510.00149
- Zhu & Gupta, To prune, or not to prune, 2017: https://arxiv.org/abs/1710.01878
- Frankle & Carbin, The Lottery Ticket Hypothesis, ICLR 2019: https://arxiv.org/abs/1803.03635
- Liu et al., Rethinking the Value of Network Pruning, ICLR 2019: https://arxiv.org/abs/1810.05270
- Gale et al., The State of Sparsity in Deep Neural Networks, 2019: https://arxiv.org/abs/1902.09574
- Sanh et al., Movement Pruning, NeurIPS 2020: https://arxiv.org/abs/2005.07683
- Mishra et al., Accelerating Sparse Deep Neural Networks, 2021: https://arxiv.org/abs/2104.08378
- Frantar & Alistarh, SparseGPT, 2023: https://arxiv.org/abs/2301.00774
- Sun et al., Wanda, ICLR 2024: https://arxiv.org/abs/2306.11695
- Ma et al., LLM-Pruner, NeurIPS 2023: https://arxiv.org/abs/2305.11627
- An et al., FLAP, AAAI 2024: https://arxiv.org/abs/2312.11983
- Ashkboos et al., SliceGPT, ICLR 2024: https://arxiv.org/abs/2401.15024
- Xia et al., Sheared LLaMA, 2023: https://arxiv.org/abs/2310.06694
- Men et al., ShortGPT, 2024: https://arxiv.org/abs/2403.03853
- Gromov et al., The Unreasonable Ineffectiveness of the Deeper Layers, ICLR 2025: https://arxiv.org/abs/2403.17887
- Shabgahi et al., LayerCollapse, 2023: https://arxiv.org/abs/2311.17943
- Lan et al., ALBERT, ICLR 2020: https://arxiv.org/abs/1909.11942
- Voita et al., Analyzing Multi-Head Self-Attention, ACL 2019: https://arxiv.org/abs/1905.09418
- Michel et al., Are Sixteen Heads Really Better than One?, NeurIPS 2019: https://arxiv.org/abs/1905.10650
- Xu et al., MiniLM, 2020: https://arxiv.org/abs/2002.10957
- Dettmers et al., SpQR, 2023: https://arxiv.org/abs/2306.03078
- Evci et al., Rigging the Lottery (RigL), ICML 2020: https://arxiv.org/abs/1911.11134
- NVIDIA, Structured Sparsity in the NVIDIA Ampere Architecture, 2023: https://developer.nvidia.com/blog/structured-sparsity-in-the-nvidia-ampere-architecture-and-applications-in-search-engines/
- PyTorch, Sparse tensors and semi-structured sparsity: https://pytorch.org/docs/2.16/sparse.html
- LeCun et al., Optimal Brain Damage, NeurIPS 1989
- Hassibi & Stork, Optimal Brain Surgeon, NeurIPS 1993
- "Sparse is Enough in Scaling Transformers", 2021: https://arxiv.org/abs/2111.12763

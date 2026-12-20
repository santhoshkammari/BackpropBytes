# Exact but IO-aware: FlashAttention 1 → 2 → 3 → 4

*Same attention math · tiles through SRAM · online softmax · one rewrite per GPU generation*

## Idea

Attention is usually described as a compute problem: the score matrix is N × N, so cost grows with N². On real hardware it is first a **memory** problem. The N × N matrix is huge, the fast memory is tiny, and moving the matrix between them costs more time than the arithmetic. FlashAttention keeps the standard attention formula but changes the schedule: Q, K and V tiles stream through on-chip SRAM, a running softmax (row max, row sum, output) is updated in place, and the N × N matrix is never written to HBM. The result is mathematically the same attention, computed in far fewer memory reads and writes.

Four papers rewrote that schedule for four GPU generations: FA-1 (A100, 2022), FA-2 (A100, 2023), FA-3 (Hopper H100, 2024), FA-4 (Blackwell B200, 2026). This note covers the memory argument, the online-softmax math, and what each version changed.

## The memory wall: why attention is IO-bound

A GPU has two very different memories:

- **HBM** (global memory): 40–80 GB on an A100, ~2 TB/s. Large but slow.
- **SRAM** (shared memory / L1, on-chip): ~20 MB in total across all SMs (108 SMs × 192 KB on an A100), tens of TB/s aggregate. Tiny but fast.

The gap is the whole story. The A100 can do 312 TFLOP/s of BF16 math but move only ~2 TB/s, so it can do about **156 FLOPs per byte** moved. Any kernel below that ratio (the "ridge point") is limited by memory bandwidth, not math.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two boxes: HBM with 40 to 80 gigabytes at 2 to 8 terabytes per second, and SRAM with about 20 megabytes at about 19 terabytes per second. Two arrows between them labelled move tiles, not whole matrices.">
<defs><marker id="p244r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two kinds of memory</text>
<rect class="bxw" x="20" y="44" width="190" height="100" rx="6"/>
<text class="l" x="115" y="72" text-anchor="middle">HBM</text>
<text class="s m" x="115" y="94" text-anchor="middle">40–80 GB</text>
<text class="s m" x="115" y="112" text-anchor="middle">2–8 TB/s</text>
<text class="s m" x="115" y="130" text-anchor="middle">big, slow</text>
<rect class="bxo" x="270" y="44" width="190" height="100" rx="6"/>
<text class="l" x="365" y="72" text-anchor="middle">SRAM</text>
<text class="s m" x="365" y="94" text-anchor="middle">~20 MB in total</text>
<text class="s m" x="365" y="112" text-anchor="middle">~19 TB/s</text>
<text class="s m" x="365" y="130" text-anchor="middle">small, fast</text>
<path class="ln" d="M210,84 H270" marker-end="url(#p244r1a)"/>
<path class="ln" d="M270,110 H210" marker-end="url(#p244r1a)"/>
<text class="s m" x="240" y="170" text-anchor="middle">move tiles, not whole matrices</text>
<text class="s" x="20" y="198">A100: 108 SMs × 192 KB = 20.7 MB of SRAM</text>
<text class="s" x="20" y="218">vs 80 GB of HBM: 4000× bigger, ~10× slower</text>
<text class="s ok" x="20" y="240">so the goal is: touch HBM as little as possible</text>
</svg>
<figcaption>The fast memory is thousands of times smaller than HBM, so a good kernel moves small tiles often and big matrices never.</figcaption>
</figure>

### Standard attention moves the big matrix

For one head with sequence length N and head dim d:

- S = QKᵀ: 2N²d FLOPs, and S is N × N.
- P = softmax(S): reads N², writes N².
- O = PV: 2N²d FLOPs, reads N².

If S and P are materialized in HBM (the naive implementation, and what `torch.matmul` chains do), the FLOPs are about 4N²d and the bytes moved are about 8N² (fp16, written and read a few times). Arithmetic intensity:

    AI = 4N²d / 8N² = d/2  FLOPs/byte

For d = 64 that is 32 FLOPs/byte, for d = 128 it is 64: two to five times **below** the A100's 156. The kernel is memory-bound, and the bigger N is, the more hopeless it gets, because the N² traffic grows faster than the N²d math can hide it.

The paper's measured example is blunt. GPT-2 medium (seq 1024, head dim 64, 16 heads, batch 64), forward + backward on an A100:

| | standard | FlashAttention |
|---|---:|---:|
| GFLOPs | 66.6 | 75.2 |
| HBM read/write (GB) | 40.3 | 4.4 |
| runtime (ms) | 41.7 | 7.3 |

FlashAttention does **more** arithmetic (recomputation) and finishes 5.7× sooner, because it moves 9× fewer bytes. That table is the argument for IO-awareness in one line.

## Online softmax: the math that makes tiling exact

The softmax of a row needs the max and the sum before it can produce any output, and both depend on the whole row. A naive implementation therefore makes two passes over the scores. The online softmax removes the second pass: it maintains a running max m, a running normalizer l, and a running (unnormalized) output O, and updates them block by block.

For a new block of scores x (one row, one block):

    m_new = max(m, max(x))
    l     = l · exp(m − m_new) + Σ exp(x − m_new)
    O     = O · exp(m − m_new) + exp(x − m_new) · V
    m     = m_new

At the end, O / l is exactly softmax(x) · V. The max is only there for numerical stability: any common shift c would give the same final result after dividing by the sum, so skipping a rescale is allowed as long as nothing overflows (FA-4 exploits this later).

Worked example, scores [1, 2, 3] processed one per block:

| block | score | m | l | rescale O |
|---|---:|---:|---:|---|
| K1 | 1 | 1 | 1 | 1 |
| K2 | 2 | 2 | 1 + e⁻¹ = 1.368 | × e⁻¹ |
| K3 | 3 | 3 | 1.368·e⁻¹ + 1 = 1.503 | × e⁻¹ |

Final weights: e^(1−3)/1.503 = 0.090, e^(2−3)/1.503 = 0.245, e^(3−3)/1.503 = 0.665, which sums to 1.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A table of three score blocks. Block K1 has score 1, m 1, l 1. Block K2 has score 2, m 2, l 1.368, rescale O by e to the minus one. Block K3 has score 3, m 3, l 1.503, rescale O by e to the minus one. Final weights are 0.090, 0.245 and 0.665, which sum to 1.">
<text class="h" x="20" y="22">Online softmax: one pass, running state</text>
<text class="s m" x="20" y="42">one row, one score per block, to keep the numbers small</text>
<text class="s m" x="50" y="70" text-anchor="middle">block</text>
<text class="s m" x="140" y="70" text-anchor="middle">score</text>
<text class="s m" x="220" y="70" text-anchor="middle">m</text>
<text class="s m" x="300" y="70" text-anchor="middle">l</text>
<text class="s m" x="395" y="70" text-anchor="middle">rescale O</text>
<rect class="bx" x="20" y="84" width="60" height="28" rx="3"/>
<text class="s mono" x="50" y="103" text-anchor="middle">K1</text>
<text class="s mono" x="140" y="103" text-anchor="middle">1</text>
<text class="s mono" x="220" y="103" text-anchor="middle">1</text>
<text class="s mono" x="300" y="103" text-anchor="middle">1</text>
<text class="s mono" x="380" y="103">1</text>
<rect class="bx" x="20" y="124" width="60" height="28" rx="3"/>
<text class="s mono" x="50" y="143" text-anchor="middle">K2</text>
<text class="s mono" x="140" y="143" text-anchor="middle">2</text>
<text class="s mono" x="220" y="143" text-anchor="middle">2</text>
<text class="s mono" x="300" y="143" text-anchor="middle">1.368</text>
<text class="s mono" x="380" y="143">× e⁻¹</text>
<rect class="bx" x="20" y="164" width="60" height="28" rx="3"/>
<text class="s mono" x="50" y="183" text-anchor="middle">K3</text>
<text class="s mono" x="140" y="183" text-anchor="middle">3</text>
<text class="s mono" x="220" y="183" text-anchor="middle">3</text>
<text class="s mono" x="300" y="183" text-anchor="middle">1.503</text>
<text class="s mono" x="380" y="183">× e⁻¹</text>
<path class="gr" d="M20,212 H460"/>
<text class="s" x="20" y="236">p = e^(x − m) / l = 0.090, 0.245, 0.665</text>
<text class="s ok" x="20" y="258">sum = 1.000: no second pass over the scores</text>
</svg>
<figcaption>The max and the sum are updated as blocks arrive; the old output is rescaled only when the max grows.</figcaption>
</figure>

The trick is not new. Milakov & Gimelshein described the online normalizer for softmax in 2018 ([arXiv 1805.02867](https://arxiv.org/abs/1805.02867)), and Rabe & Staats used a similar recurrence to compute attention in O(N) memory in 2021 ([arXiv 2112.05682](https://arxiv.org/abs/2112.05682)). FlashAttention's contribution was to combine it with tiling, an IO analysis, a fused kernel and a backward pass that recomputes instead of storing.

## FlashAttention-1 (2022): tiling + recomputation

Paper: Dao, Fu, Ermon, Rudra, Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022 ([arXiv 2205.14135](https://arxiv.org/abs/2205.14135)).

### Forward

Split Q into row blocks of size Br and K/V into column blocks of size Bc, chosen so the tiles fit in SRAM. For each Q block:

1. Load Q block into SRAM. Initialize O = 0, l = 0, m = −∞.
2. For each K/V block: load it, compute S = QKᵀ in SRAM, update m and l with the online rule, rescale O, and accumulate O += P V. S and P never leave SRAM.
3. Write only O (N × d) and L = m + log l (N values) to HBM.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A six by six grid of tiles representing the N by N score matrix. Row three is highlighted as one Q block. An arrow points to a box listing what stays in SRAM: one Q tile, streaming K and V tiles, the score tile, and the running output.">
<defs><marker id="p244r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The N×N matrix, cut into tiles</text>
<text class="s m" x="64" y="56" text-anchor="middle">K1</text>
<text class="s m" x="92" y="56" text-anchor="middle">K2</text>
<text class="s m" x="120" y="56" text-anchor="middle">K3</text>
<text class="s m" x="148" y="56" text-anchor="middle">K4</text>
<text class="s m" x="176" y="56" text-anchor="middle">K5</text>
<text class="s m" x="204" y="56" text-anchor="middle">K6</text>
<text class="s m" x="44" y="82" text-anchor="end">Q1</text>
<rect class="bx" x="50" y="64" width="28" height="28"/>
<rect class="bx" x="78" y="64" width="28" height="28"/>
<rect class="bx" x="106" y="64" width="28" height="28"/>
<rect class="bx" x="134" y="64" width="28" height="28"/>
<rect class="bx" x="162" y="64" width="28" height="28"/>
<rect class="bx" x="190" y="64" width="28" height="28"/>
<text class="s m" x="44" y="110" text-anchor="end">Q2</text>
<rect class="bx" x="50" y="92" width="28" height="28"/>
<rect class="bx" x="78" y="92" width="28" height="28"/>
<rect class="bx" x="106" y="92" width="28" height="28"/>
<rect class="bx" x="134" y="92" width="28" height="28"/>
<rect class="bx" x="162" y="92" width="28" height="28"/>
<rect class="bx" x="190" y="92" width="28" height="28"/>
<text class="s m" x="44" y="138" text-anchor="end">Q3</text>
<rect class="bxa" x="50" y="120" width="28" height="28"/>
<rect class="bxa" x="78" y="120" width="28" height="28"/>
<rect class="bxa" x="106" y="120" width="28" height="28"/>
<rect class="bxa" x="134" y="120" width="28" height="28"/>
<rect class="bxa" x="162" y="120" width="28" height="28"/>
<rect class="bxa" x="190" y="120" width="28" height="28"/>
<text class="s m" x="44" y="166" text-anchor="end">Q4</text>
<rect class="bx" x="50" y="148" width="28" height="28"/>
<rect class="bx" x="78" y="148" width="28" height="28"/>
<rect class="bx" x="106" y="148" width="28" height="28"/>
<rect class="bx" x="134" y="148" width="28" height="28"/>
<rect class="bx" x="162" y="148" width="28" height="28"/>
<rect class="bx" x="190" y="148" width="28" height="28"/>
<text class="s m" x="44" y="194" text-anchor="end">Q5</text>
<rect class="bx" x="50" y="176" width="28" height="28"/>
<rect class="bx" x="78" y="176" width="28" height="28"/>
<rect class="bx" x="106" y="176" width="28" height="28"/>
<rect class="bx" x="134" y="176" width="28" height="28"/>
<rect class="bx" x="162" y="176" width="28" height="28"/>
<rect class="bx" x="190" y="176" width="28" height="28"/>
<text class="s m" x="44" y="222" text-anchor="end">Q6</text>
<rect class="bx" x="50" y="204" width="28" height="28"/>
<rect class="bx" x="78" y="204" width="28" height="28"/>
<rect class="bx" x="106" y="204" width="28" height="28"/>
<rect class="bx" x="134" y="204" width="28" height="28"/>
<rect class="bx" x="162" y="204" width="28" height="28"/>
<rect class="bx" x="190" y="204" width="28" height="28"/>
<path class="ln" d="M218,134 H250" marker-end="url(#p244r2a)"/>
<rect class="bx" x="250" y="88" width="210" height="120" rx="6"/>
<text class="s" x="262" y="112">one Q tile stays in SRAM</text>
<text class="s" x="262" y="134">K, V tiles stream past it</text>
<text class="s" x="262" y="156">S tile = Q Kᵀ, never stored</text>
<text class="s" x="262" y="178">O, m, l updated in place</text>
<text class="s ok" x="262" y="200">write O and L once</text>
<text class="s m" x="20" y="262">standard attention writes all 36 tiles to HBM;</text>
<text class="s m" x="20" y="280">FlashAttention writes only O (N×d) and L (N).</text>
<text class="s m" x="20" y="298">causal: skip tiles above the diagonal, about half the work.</text>
</svg>
<figcaption>One row of Q blocks against every K/V block: the score tile is consumed where it is produced.</figcaption>
</figure>

### IO complexity

Let M be the SRAM size (in elements), with d ≤ M ≤ Nd. The paper proves:

- standard attention: **Θ(Nd + N²)** HBM accesses,
- FlashAttention: **Θ(N²d² / M)** HBM accesses,

and that the latter is optimal for a range of SRAM sizes. Intuition: each Q tile (Br × d) is read once but reused for all N/Bc K/V blocks, so K and V are re-read N/Br times. With Br ≈ M/(2d) the traffic becomes ~4N²d²/M. For d = 64–128 and M ≈ 100K elements, d²/M is small, so this is far below N². The reads of Q, K, V, O themselves are only Θ(Nd), linear in the sequence.

### Backward: recompute, don't store

Storing S and P for the backward pass would cost O(N²) memory, which is exactly what we are trying to avoid. Instead FlashAttention saves only O (the output) and L (the logsumexp per row), and recomputes S and P tile by tile from Q, K, V, O, L and dO during the backward pass. That is more FLOPs, fewer HBM bytes, and it is why the GFLOP count above goes up while the runtime goes down. The backward pass is where most training time goes, so this matters.

The same tiling applies to block-sparse attention: skip the tiles the mask zeroes and you get exact attention on the sparse pattern, with the same IO savings. That is the origin of FlashAttention's mask support.

### Results and limits

End-to-end training speedups: 15% on BERT-large (seq 512), 3× on GPT-2 (seq 1K), 2.4× on long-range arena, with up to 7.6× on the attention layer itself, and attention memory linear instead of quadratic in N.

What FA-1 left on the table: its grid is only (batch × heads) blocks. For long sequences with small batch or few heads, the GPU is under-filled. Inside a block it splits K/V across warps ("split-K"), so every warp keeps a full copy of Q and partial outputs must be reduced through shared memory. And it does a lot of scalar (non-matmul) work per iteration. On the A100 it reached only 25–40% of peak.

## FlashAttention-2 (2023): better work partitioning

Paper: Tri Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, ICLR 2024 ([arXiv 2307.08691](https://arxiv.org/abs/2307.08691)).

FA-2 is not a new algorithm; it is a careful fix of where the work lands.

1. **Fewer non-matmul FLOPs.** FA-1 rescaled and normalized the output at every iteration. FA-2 keeps O unnormalized and divides once at the end, and it stores only the logsumexp L = m + log l instead of both m and l. The per-element multiplies move off the critical path. This matters because non-matmul ops run on the CUDA cores at a fraction of the tensor-core rate.
2. **Parallelize over sequence length.** The grid gains a sequence dimension: each thread block owns a slice of Q rows and loops over K/V. Even one head with a long sequence can now fill the GPU.
3. **Split Q, not K, across warps.** In FA-1 each warp owned a slice of K/V and needed a full copy of Q, then partial O results were written to shared memory and summed. In FA-2 each warp owns a slice of Q rows, reads the shared K/V, and produces its own slice of O: no cross-warp reduction.

Results: about 2× FA-1, 50–73% of the A100's theoretical peak (up from 25–40%), and 225 TFLOP/s (72% model FLOPs utilization) when training GPT-style models end to end. FA-2 also extended head dim to 256 and added multi-query / grouped-query attention support (K/V heads shared by several Q heads).

This is the version that became ubiquitous: it is the flash backend of PyTorch's `scaled_dot_product_attention` (since 2.x), of Hugging Face Transformers (`attn_implementation="flash_attention_2"`), and of many serving stacks.

## FlashAttention-3 (2024): Hopper asynchrony + FP8

Paper: Shah, Bikshandi, Zhang, Thakkar, Ramani, Dao, *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*, NeurIPS 2024 ([arXiv 2407.08608](https://arxiv.org/abs/2407.08608)).

On an H100 (989 TFLOP/s BF16, 3.35 TB/s, 132 SMs), FA-2 reached only ~35% of peak. Hopper's new hardware needs a different schedule:

- **TMA** (Tensor Memory Accelerator): a dedicated engine copies tiles between HBM and shared memory asynchronously, with descriptors instead of per-thread address math.
- **WGMMA**: warpgroup-wide matrix multiply (4 warps) that is asynchronous and reads its operands directly from shared memory.

FA-3's three techniques:

1. **Warp specialization.** Producer warps issue TMA loads; consumer warpgroups do the MMA and the softmax. Data movement and math overlap instead of alternating.
2. **Overlap matmul and softmax.** Within a warpgroup, split the softmax into stages so the next WGMMA can start earlier. Across two consumer warpgroups, use a **ping-pong** schedule: while one warpgroup does softmax, the other does MMA. The paper measures 570 → 620–640 TFLOP/s from ping-pong alone.
3. **FP8 with block quantization and incoherent processing.** Quantize per tile with local scales (outliers stay local instead of setting a global scale), and multiply Q and K by a random Hadamard matrix before quantizing: it is orthogonal, so it spreads energy across coordinates and shrinks the error. The paper reports 2.6× lower numerical error than baseline FP8 attention. The FP8 path is forward-only; the backward stays in FP16/BF16.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Three timelines. TMA load runs K0, K1, K2 in sequence. WGMMA starts QK0 when K0 is loaded, then QK1, then QK2. Softmax for tile 0 starts when QK1 starts, so it overlaps the next matmul.">
<defs><marker id="p244r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Hopper: overlap instead of waiting</text>
<text class="s m" x="20" y="63">TMA load</text>
<text class="s m" x="20" y="113">WGMMA</text>
<text class="s m" x="20" y="163">softmax</text>
<rect class="bx" x="100" y="44" width="70" height="28"/>
<text class="s mono" x="135" y="63" text-anchor="middle">K0</text>
<rect class="bx" x="190" y="44" width="70" height="28"/>
<text class="s mono" x="225" y="63" text-anchor="middle">K1</text>
<rect class="bx" x="280" y="44" width="70" height="28"/>
<text class="s mono" x="315" y="63" text-anchor="middle">K2</text>
<rect class="bxa" x="190" y="94" width="70" height="28"/>
<text class="s mono" x="225" y="113" text-anchor="middle">QK0</text>
<rect class="bxa" x="280" y="94" width="70" height="28"/>
<text class="s mono" x="315" y="113" text-anchor="middle">QK1</text>
<rect class="bxa" x="370" y="94" width="70" height="28"/>
<text class="s mono" x="405" y="113" text-anchor="middle">QK2</text>
<rect class="bxo" x="280" y="144" width="70" height="28"/>
<text class="s mono" x="315" y="163" text-anchor="middle">sm0</text>
<rect class="bxo" x="370" y="144" width="70" height="28"/>
<text class="s mono" x="405" y="163" text-anchor="middle">sm1</text>
<path class="ln" d="M40,200 H460" marker-end="url(#p244r4a)"/>
<text class="s m" x="20" y="228">softmax of tile i runs while the tensor core does tile i+1</text>
<text class="s m" x="20" y="250">two consumer warpgroups ping-pong, so the MMA unit never idles</text>
</svg>
<figcaption>With asynchronous copies and MMA, the softmax of one tile hides under the matmul of the next; FA-2 on Hopper had to wait between them.</figcaption>
</figure>

Results: 1.5–2.0× FA-2 in the forward pass and 1.5–1.75× in the backward; 740 TFLOP/s in FP16 (75% of H100 peak) and close to 1.2 PFLOP/s in FP8.

## FlashAttention-4 (2026): Blackwell's asymmetric scaling

Paper: Zadouri, Hoehnerbach, Shah, Liu, Thakkar, Dao, *FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*, MLSys 2026 ([arXiv 2603.05451](https://arxiv.org/abs/2603.05451)).

On a B200 the tensor cores doubled again (2.25 PFLOP/s BF16, 148 SMs) but the rest of the SM did not scale with them:

- the **exponential unit (MUFU)** still does 16 ops/clock/SM, the same as Hopper (B300/GB300 later double it);
- **shared memory bandwidth** stays at 128 bytes/clock/SM;
- the integer and FP ALUs scale slowly too.

So the softmax, not the matmul, becomes the bottleneck: the paper reports exponential and memory operations exceeding MMA time by 25–60% for some shapes. This is "asymmetric hardware scaling", and FA-4 is designed around it.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Bar chart relative to Hopper: BF16 MMA is 2.25 times, exp on the MUFU unit is 1 times, shared memory read bandwidth is 1 times. Below, three boxes: emulate exp on FMA units, rescale only when m jumps, TMEM plus 2-CTA MMA.">
<text class="h" x="20" y="22">Blackwell: MMA doubled, exp didn't</text>
<text class="s m" x="20" y="56">BF16 MMA</text>
<rect class="bxa" x="150" y="40" width="225" height="24"/>
<text class="s mono" x="385" y="56">2.25×</text>
<text class="s m" x="20" y="96">exp (MUFU)</text>
<rect class="bxw" x="150" y="80" width="100" height="24"/>
<text class="s mono" x="260" y="96">1×</text>
<text class="s m" x="20" y="136">SMEM read</text>
<rect class="bxw" x="150" y="120" width="100" height="24"/>
<text class="s mono" x="260" y="136">1×</text>
<path class="gr" d="M20,172 H460"/>
<text class="h" x="20" y="196">FA-4's response</text>
<rect class="bx" x="20" y="210" width="140" height="60" rx="5"/>
<text class="s" x="90" y="234" text-anchor="middle">emulate exp</text>
<text class="s m" x="90" y="254" text-anchor="middle">on FMA units</text>
<rect class="bx" x="180" y="210" width="140" height="60" rx="5"/>
<text class="s" x="250" y="234" text-anchor="middle">rescale only</text>
<text class="s m" x="250" y="254" text-anchor="middle">when m jumps</text>
<rect class="bx" x="340" y="210" width="140" height="60" rx="5"/>
<text class="s" x="410" y="234" text-anchor="middle">TMEM + 2-CTA</text>
<text class="s m" x="410" y="254" text-anchor="middle">less SMEM traffic</text>
<text class="s ok" x="20" y="292">1613 TFLOPs/s on B200 = 71% of peak</text>
</svg>
<figcaption>Tensor-core throughput grew 2.25× over Hopper while the exp unit and shared memory stayed put, so FA-4 attacks the softmax and the data movement.</figcaption>
</figure>

What Blackwell adds, and what FA-4 does with it:

- **TMEM** (tensor memory): 256 KB per SM for MMA accumulators. `tcgen05` MMA is fully asynchronous and writes results straight to TMEM, freeing registers, and 128×128 MMA tiles are twice Hopper's area.
- **2-CTA MMA**: two thread blocks cooperate on one MMA, each staging half of an operand. Shared memory traffic drops, and in the backward pass the dQ reduction needs fewer atomics.
- **Pipelines for async MMA**: FA-4 keeps two output tiles in flight (ping-pong) and moves P through TMEM instead of the register file, which lets a dedicated **correction warpgroup** apply the output rescale off the critical path.
- **Emulated exp**: evaluate exp2 with a polynomial on the FMA units for 10–25% of each softmax row and leave the rest to MUFU, tuned so both pipelines are busy. (Accuracy is checked against the hardware exp in the paper.)
- **Conditional rescaling**: skip the O rescale unless the block max has grown by more than τ = log2(256) = 8, i.e. a scale factor of 256. Since the max is only a numerical-stability shift, the final result is unchanged; the tracked statistics still normalize correctly. Most blocks skip the rescale entirely.
- **Deterministic backward**: an optional reproducible mode with minimal overhead, aimed at RL training.

Results: 1613 TFLOP/s in BF16 on B200 (71% of peak), 1.3× over cuDNN 9.13 and 2.7× over Triton. FA-4 is written in CuTe-DSL (Python-embedded), which the paper reports compiles 20–30× faster than traditional C++ template code. The released kernels run on Hopper too, but the design targets Blackwell.

## What "exact" means, and what it doesn't

FlashAttention computes the same function as the textbook formula:

    O = softmax(Q Kᵀ / √d) V

It does not approximate the softmax, drop scores, or sparsify anything. But *exact* here means "same math", not "same bits":

- Floating-point addition is not associative: (a + b) + c ≠ a + (b + c). Tiling changes the order in which partial sums are combined, so the last bits differ from a naive implementation.
- Different kernel tile sizes, split counts or context-parallel splits can produce slightly different results for the same input; the maintainers say so explicitly (flash-attention GitHub issues [#1178](https://github.com/Dao-AILab/flash-attention/issues/1178), [#1772](https://github.com/Dao-AILab/flash-attention/issues/1772)).
- The FP8 variants are a real precision tradeoff, validated for accuracy but not exact.

So expect agreement to within floating-point rounding (roughly 1e-3 relative for BF16), not bitwise equality. If you need reproducibility, fix the kernel, the shapes and the split, or use a deterministic backward mode (FA-4 has one).

## Practical notes

- **PyTorch**: `torch.nn.functional.scaled_dot_product_attention` picks flash, memory-efficient or math attention per input. Flash needs fp16/bf16, a supported head dim (up to 256 in recent builds), and a supported mask (causal or none for the fastest path).
- **Transformers**: `attn_implementation="flash_attention_2"` (or `"flash_attention_3"` where available). vLLM and other servers use flash kernels under PagedAttention.
- **Decode is a different shape**: one query per sequence, many keys. There is little parallelism across Q, so the trick is to split the KV cache across blocks and combine the partial softmaxes (Flash-Decoding, [PyTorch blog](https://pytorch.org/blog/flash-decoding/)).
- **KV cache**: PagedAttention ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)) stores K/V in non-contiguous pages; flash kernels take a block table instead of assuming contiguous rows.
- **Long-context training**: ring attention and context parallelism shard the sequence across devices, each computing a partial attention and passing K/V around the ring ([arXiv 2310.01889](https://arxiv.org/abs/2310.01889)).
- **The quadratic wall is still there**: FlashAttention lowers HBM traffic and memory, not the O(N²d) FLOP count. Sparse, linear and state-space attention (topics 242–243) attack the FLOPs; FlashAttention attacks the data movement, and the two compose.

## Lineage at a glance

| | paper | GPU target | main change | headline |
|---|---|---|---|---|
| FA-1 | 2022, NeurIPS | A100 (Ampere) | tiling + online softmax + recomputation | 15% BERT-large, 3× GPT-2, 7.6× attention |
| FA-2 | 2023, ICLR 2024 | A100 (Ampere) | fewer non-matmul FLOPs, sequence parallelism, split-Q warps | 2× FA-1, 50–73% of peak, 225 TFLOP/s |
| FA-3 | 2024, NeurIPS | H100 (Hopper) | warp specialization, TMA + WGMMA, ping-pong, FP8 | 1.5–2× FA-2, 740 TFLOP/s (75%), ~1.2 PFLOP/s FP8 |
| FA-4 | 2026, MLSys | B200 (Blackwell) | async tcgen05 MMA, TMEM, 2-CTA MMA, emulated exp, conditional rescale | 1613 TFLOP/s (71%), 1.3× cuDNN, 2.7× Triton |

The through-line: each paper finds the resource that became the bottleneck on the newest GPU (HBM on Ampere, work partitioning on Ampere, asynchrony on Hopper, non-MMA units and shared memory on Blackwell) and reorganizes the same attention around it.

## Sources

- FlashAttention (FA-1): Dao et al., [arXiv 2205.14135](https://arxiv.org/abs/2205.14135) · code: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
- FlashAttention-2: Tri Dao, [arXiv 2307.08691](https://arxiv.org/abs/2307.08691) · [Hazy Research blog, July 2023](https://hazyresearch.stanford.edu/blog/2023-07-17-flash2)
- FlashAttention-3: Shah et al., [arXiv 2407.08608](https://arxiv.org/abs/2407.08608) · [PyTorch blog](https://pytorch.org/blog/flashattention-3/)
- FlashAttention-4: Zadouri et al., [arXiv 2603.05451](https://arxiv.org/abs/2603.05451) · [Together AI blog](https://www.together.ai/blog/flashattention-4)
- Online softmax: Milakov & Gimelshein, [arXiv 1805.02867](https://arxiv.org/abs/1805.02867)
- Memory-efficient attention: Rabe & Staats, [arXiv 2112.05682](https://arxiv.org/abs/2112.05682)
- Flash-Decoding: [PyTorch blog](https://pytorch.org/blog/flash-decoding/)
- PagedAttention / vLLM: [arXiv 2309.06180](https://arxiv.org/abs/2309.06180)
- Ring attention: [arXiv 2310.01889](https://arxiv.org/abs/2310.01889)
- Reference kernel to read: [Triton fused attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)

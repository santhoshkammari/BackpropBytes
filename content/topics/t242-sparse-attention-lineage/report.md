# 242 — Sparse attention lineage: fixed patterns → LSH → sliding window → learned sparse

**Part:** 06 Sequence Models & Transformers
**Section:** Efficient Attention and Long Context
**Status:** done
**Method:** primary papers first, cross-confirmed in a second source, unconfirmed numbers dropped

## The problem: don't look at everything

Softmax attention compares every query with every key. For a sequence of L tokens the score matrix is L×L: time O(L²d), and without fusion the memory for the scores is O(L²). The KV cache grows by one entry per generated token on top of that.

Sparse attention keeps the same softmax formula but restricts each query t to a subset S(t) of keys:

```
attn(q_t) = Σ_{s ∈ S(t)} softmax_s(q_t·k_s / √d) · v_s
```

Everything in this lineage answers two questions:

1. **Which keys are in S(t)?** the *pattern*.
2. **How is the set chosen?** by hand, by hash, by locality, or learned from the data.

The lineage runs: hand-designed fixed patterns → data-dependent hashing → sliding windows in shipped models (with global and sink tokens) → learned, hardware-aligned selection inside the model, down to token-level top-k.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four causal attention masks on a 12 by 12 grid: full attention fills the whole lower triangle; a strided pattern keeps a diagonal band plus every fourth column; a fixed pattern keeps diagonal blocks plus summarizer columns; sliding window keeps only the diagonal band.">
<text class="h" x="20" y="24">Which keys may each query see? (causal, 12 tokens)</text>
<text class="s m" x="128" y="44" text-anchor="middle">full: O(L²)</text>
<text class="s m" x="348" y="44" text-anchor="middle">strided: band + every 4th</text>
<text class="s m" x="128" y="180" text-anchor="middle">fixed: blocks + summarizers</text>
<text class="s m" x="348" y="180" text-anchor="middle">sliding window: O(L·w)</text>
<g class="fa">
<rect x="30" y="56" width="8" height="8"/><rect x="38" y="56" width="8" height="8"/><rect x="46" y="56" width="8" height="8"/><rect x="54" y="56" width="8" height="8"/><rect x="62" y="56" width="8" height="8"/><rect x="70" y="56" width="8" height="8"/><rect x="78" y="56" width="8" height="8"/><rect x="86" y="56" width="8" height="8"/><rect x="94" y="56" width="8" height="8"/><rect x="102" y="56" width="8" height="8"/><rect x="110" y="56" width="8" height="8"/><rect x="118" y="56" width="8" height="8"/>
<rect x="30" y="64" width="8" height="8"/><rect x="38" y="64" width="8" height="8"/><rect x="46" y="64" width="8" height="8"/><rect x="54" y="64" width="8" height="8"/><rect x="62" y="64" width="8" height="8"/><rect x="70" y="64" width="8" height="8"/><rect x="78" y="64" width="8" height="8"/><rect x="86" y="64" width="8" height="8"/><rect x="94" y="64" width="8" height="8"/><rect x="102" y="64" width="8" height="8"/><rect x="110" y="64" width="8" height="8"/>
<rect x="30" y="72" width="8" height="8"/><rect x="38" y="72" width="8" height="8"/><rect x="46" y="72" width="8" height="8"/><rect x="54" y="72" width="8" height="8"/><rect x="62" y="72" width="8" height="8"/><rect x="70" y="72" width="8" height="8"/><rect x="78" y="72" width="8" height="8"/><rect x="86" y="72" width="8" height="8"/><rect x="94" y="72" width="8" height="8"/><rect x="102" y="72" width="8" height="8"/>
<rect x="30" y="80" width="8" height="8"/><rect x="38" y="80" width="8" height="8"/><rect x="46" y="80" width="8" height="8"/><rect x="54" y="80" width="8" height="8"/><rect x="62" y="80" width="8" height="8"/><rect x="70" y="80" width="8" height="8"/><rect x="78" y="80" width="8" height="8"/><rect x="86" y="80" width="8" height="8"/><rect x="94" y="80" width="8" height="8"/>
<rect x="30" y="88" width="8" height="8"/><rect x="38" y="88" width="8" height="8"/><rect x="46" y="88" width="8" height="8"/><rect x="54" y="88" width="8" height="8"/><rect x="62" y="88" width="8" height="8"/><rect x="70" y="88" width="8" height="8"/><rect x="78" y="88" width="8" height="8"/><rect x="86" y="88" width="8" height="8"/>
<rect x="30" y="96" width="8" height="8"/><rect x="38" y="96" width="8" height="8"/><rect x="46" y="96" width="8" height="8"/><rect x="54" y="96" width="8" height="8"/><rect x="62" y="96" width="8" height="8"/><rect x="70" y="96" width="8" height="8"/><rect x="78" y="96" width="8" height="8"/>
<rect x="30" y="104" width="8" height="8"/><rect x="38" y="104" width="8" height="8"/><rect x="46" y="104" width="8" height="8"/><rect x="54" y="104" width="8" height="8"/><rect x="62" y="104" width="8" height="8"/><rect x="70" y="104" width="8" height="8"/>
<rect x="30" y="112" width="8" height="8"/><rect x="38" y="112" width="8" height="8"/><rect x="46" y="112" width="8" height="8"/><rect x="54" y="112" width="8" height="8"/><rect x="62" y="112" width="8" height="8"/>
<rect x="30" y="120" width="8" height="8"/><rect x="38" y="120" width="8" height="8"/><rect x="46" y="120" width="8" height="8"/><rect x="54" y="120" width="8" height="8"/>
<rect x="30" y="128" width="8" height="8"/><rect x="38" y="128" width="8" height="8"/><rect x="46" y="128" width="8" height="8"/>
<rect x="30" y="136" width="8" height="8"/><rect x="38" y="136" width="8" height="8"/>
<rect x="30" y="144" width="8" height="8"/>
</g>
<g class="fa">
<rect x="250" y="56" width="8" height="8"/><rect x="282" y="56" width="8" height="8"/><rect x="314" y="56" width="8" height="8"/><rect x="346" y="56" width="8" height="8"/><rect x="378" y="56" width="8" height="8"/><rect x="410" y="56" width="8" height="8"/><rect x="442" y="56" width="8" height="8"/>
<rect x="250" y="64" width="8" height="8"/><rect x="258" y="64" width="8" height="8"/><rect x="282" y="64" width="8" height="8"/><rect x="314" y="64" width="8" height="8"/><rect x="346" y="64" width="8" height="8"/><rect x="378" y="64" width="8" height="8"/><rect x="410" y="64" width="8" height="8"/>
<rect x="250" y="72" width="8" height="8"/><rect x="258" y="72" width="8" height="8"/><rect x="266" y="72" width="8" height="8"/><rect x="282" y="72" width="8" height="8"/><rect x="314" y="72" width="8" height="8"/><rect x="346" y="72" width="8" height="8"/><rect x="378" y="72" width="8" height="8"/>
<rect x="250" y="80" width="8" height="8"/><rect x="258" y="80" width="8" height="8"/><rect x="266" y="80" width="8" height="8"/><rect x="274" y="80" width="8" height="8"/><rect x="282" y="80" width="8" height="8"/><rect x="314" y="80" width="8" height="8"/><rect x="346" y="80" width="8" height="8"/>
<rect x="250" y="88" width="8" height="8"/><rect x="258" y="88" width="8" height="8"/><rect x="266" y="88" width="8" height="8"/><rect x="274" y="88" width="8" height="8"/><rect x="282" y="88" width="8" height="8"/><rect x="314" y="88" width="8" height="8"/>
<rect x="250" y="96" width="8" height="8"/><rect x="258" y="96" width="8" height="8"/><rect x="266" y="96" width="8" height="8"/><rect x="274" y="96" width="8" height="8"/><rect x="282" y="96" width="8" height="8"/>
<rect x="250" y="104" width="8" height="8"/><rect x="258" y="104" width="8" height="8"/><rect x="266" y="104" width="8" height="8"/><rect x="274" y="104" width="8" height="8"/>
<rect x="250" y="112" width="8" height="8"/><rect x="258" y="112" width="8" height="8"/><rect x="266" y="112" width="8" height="8"/>
<rect x="250" y="120" width="8" height="8"/><rect x="258" y="120" width="8" height="8"/>
<rect x="250" y="128" width="8" height="8"/>
</g>
<g class="fa">
<rect x="30" y="192" width="8" height="8"/><rect x="38" y="192" width="8" height="8"/><rect x="46" y="192" width="8" height="8"/><rect x="54" y="192" width="8" height="8"/><rect x="62" y="192" width="8" height="8"/><rect x="70" y="192" width="8" height="8"/><rect x="78" y="192" width="8" height="8"/><rect x="86" y="192" width="8" height="8"/><rect x="94" y="192" width="8" height="8"/><rect x="102" y="192" width="8" height="8"/><rect x="110" y="192" width="8" height="8"/>
<rect x="30" y="200" width="8" height="8"/><rect x="38" y="200" width="8" height="8"/><rect x="46" y="200" width="8" height="8"/><rect x="54" y="200" width="8" height="8"/><rect x="62" y="200" width="8" height="8"/><rect x="70" y="200" width="8" height="8"/><rect x="78" y="200" width="8" height="8"/><rect x="86" y="200" width="8" height="8"/><rect x="94" y="200" width="8" height="8"/><rect x="102" y="200" width="8" height="8"/>
<rect x="30" y="208" width="8" height="8"/><rect x="38" y="208" width="8" height="8"/><rect x="46" y="208" width="8" height="8"/><rect x="54" y="208" width="8" height="8"/><rect x="62" y="208" width="8" height="8"/><rect x="70" y="208" width="8" height="8"/><rect x="78" y="208" width="8" height="8"/><rect x="86" y="208" width="8" height="8"/><rect x="94" y="208" width="8" height="8"/>
<rect x="30" y="216" width="8" height="8"/><rect x="38" y="216" width="8" height="8"/><rect x="46" y="216" width="8" height="8"/><rect x="54" y="216" width="8" height="8"/><rect x="62" y="216" width="8" height="8"/><rect x="70" y="216" width="8" height="8"/><rect x="78" y="216" width="8" height="8"/><rect x="86" y="216" width="8" height="8"/>
<rect x="30" y="224" width="8" height="8"/><rect x="38" y="224" width="8" height="8"/><rect x="46" y="224" width="8" height="8"/><rect x="54" y="224" width="8" height="8"/><rect x="62" y="224" width="8" height="8"/><rect x="70" y="224" width="8" height="8"/><rect x="78" y="224" width="8" height="8"/>
<rect x="30" y="232" width="8" height="8"/><rect x="38" y="232" width="8" height="8"/><rect x="46" y="232" width="8" height="8"/><rect x="54" y="232" width="8" height="8"/><rect x="62" y="232" width="8" height="8"/><rect x="70" y="232" width="8" height="8"/>
<rect x="30" y="240" width="8" height="8"/><rect x="38" y="240" width="8" height="8"/><rect x="46" y="240" width="8" height="8"/><rect x="54" y="240" width="8" height="8"/><rect x="62" y="240" width="8" height="8"/>
<rect x="30" y="248" width="8" height="8"/><rect x="38" y="248" width="8" height="8"/><rect x="46" y="248" width="8" height="8"/><rect x="54" y="248" width="8" height="8"/>
<rect x="30" y="256" width="8" height="8"/><rect x="38" y="256" width="8" height="8"/><rect x="46" y="256" width="8" height="8"/>
<rect x="30" y="264" width="8" height="8"/><rect x="38" y="264" width="8" height="8"/>
<rect x="30" y="272" width="8" height="8"/>
</g>
<g class="fa">
<rect x="250" y="192" width="8" height="8"/><rect x="258" y="192" width="8" height="8"/><rect x="266" y="192" width="8" height="8"/><rect x="274" y="192" width="8" height="8"/>
<rect x="250" y="200" width="8" height="8"/><rect x="258" y="200" width="8" height="8"/><rect x="266" y="200" width="8" height="8"/><rect x="274" y="200" width="8" height="8"/>
<rect x="250" y="208" width="8" height="8"/><rect x="258" y="208" width="8" height="8"/><rect x="266" y="208" width="8" height="8"/><rect x="274" y="208" width="8" height="8"/>
<rect x="250" y="216" width="8" height="8"/><rect x="258" y="216" width="8" height="8"/><rect x="266" y="216" width="8" height="8"/><rect x="274" y="216" width="8" height="8"/>
<rect x="250" y="224" width="8" height="8"/><rect x="258" y="224" width="8" height="8"/><rect x="266" y="224" width="8" height="8"/><rect x="274" y="224" width="8" height="8"/>
<rect x="250" y="232" width="8" height="8"/><rect x="258" y="232" width="8" height="8"/><rect x="266" y="232" width="8" height="8"/><rect x="274" y="232" width="8" height="8"/>
<rect x="250" y="240" width="8" height="8"/><rect x="258" y="240" width="8" height="8"/><rect x="266" y="240" width="8" height="8"/><rect x="274" y="240" width="8" height="8"/>
<rect x="250" y="248" width="8" height="8"/><rect x="258" y="248" width="8" height="8"/><rect x="266" y="248" width="8" height="8"/><rect x="274" y="248" width="8" height="8"/>
<rect x="250" y="256" width="8" height="8"/><rect x="258" y="256" width="8" height="8"/><rect x="266" y="256" width="8" height="8"/><rect x="274" y="256" width="8" height="8"/>
<rect x="250" y="264" width="8" height="8"/><rect x="258" y="264" width="8" height="8"/><rect x="266" y="264" width="8" height="8"/><rect x="274" y="264" width="8" height="8"/>
<rect x="250" y="272" width="8" height="8"/><rect x="258" y="272" width="8" height="8"/><rect x="266" y="272" width="8" height="8"/>
</g>
<text class="s m" x="20" y="292">row = query, column = key; filled = allowed. Sparse patterns keep a small fraction of each row.</text>
</svg>
<figcaption>Every sparse pattern is a mask on the same score matrix: the art is choosing a mask that is cheap, trainable and still expressive.</figcaption>
</figure>

## Fixed patterns: attention as a hand-drawn mask

### Sparse Transformer (Child et al., 2019)

The first widely cited sparse-attention transformer factorizes attention into p heads, each looking at a different subset of positions, and proposes two patterns:

- **Strided attention**: a token attends to the previous `l` tokens plus every `l`-th token going further back. The receptive field of two such layers covers the whole sequence, and it suits data whose structure aligns with the stride (images, audio).
- **Fixed attention**: tokens in a block attend to the block itself, and a small set of "summarizer" positions attend to everything and are attended by everything. It suits text, where locality alone is not enough.

With `l ≈ √n` each head costs O(n√n), and the 2019 paper reported Enwik8 at 0.99 bits/dim with the fixed pattern for text and strided attention for images (CIFAR-10). The lesson that outlived the paper: a pattern that matches the data's structure can beat dense attention per FLOP, but the pattern is a guess made before seeing the data.

### Longformer (Beltagy et al., 2020)

Longformer turns the pattern into a stack of complementary ideas:

- **Local sliding window**: each token attends to `w/2` on each side, cost O(n·w).
- **Dilated sliding window**: a window with gaps, so the receptive field grows without more compute (used in lower layers of some variants).
- **Global attention**: a few tokens attend to everyone and everyone attends to them, cost O(n·g), with their own Q/K/V projections.

The total is O(n(w+g)): linear in sequence length. The base model used a window of 512 (256 per side) and a max length of 4096, initialized from RoBERTa. Which tokens are global is task knowledge: `[CLS]` for classification, every question token for QA.

### BigBird (Zaheer et al., 2020)

BigBird combines three components: local windows, global tokens, and random connections. Random links matter because they act like a shortcut between distant tokens, letting information travel in few hops.

Its real contribution is theory: the paper proves that a BigBird block is a universal approximator of sequence-to-sequence functions and is Turing complete (with enough blocks and heads), so sparsity does not by itself cost expressiveness. A base configuration used blocks of 64 with 2 global, 3 window and 3 random blocks, and handled 8× longer inputs than a dense BERT of the same cost.

## Data-dependent patterns: hashing and clustering

Fixed masks spend compute where the designer guessed. The next step is to let the content of q and k decide which keys are relevant. The catch, already visible here, is that data-dependent selection is hard to do on tensor cores.

### Reformer and LSH attention (Kitaev et al., 2020)

Reformer's LSH attention is the sharpest version of the idea:

1. **Tie Q and K** (use the same vector for a token's query and key). Then attention is symmetric and a query only ever needs keys that are *similar to it*.
2. **Hash with a random projection** for angular distance: `h(x) = argmax([xR; -xR])` with `R` a random matrix of shape `[d_k, b/2]`, giving `b` buckets.
3. **Sort tokens by bucket** and cut the sorted sequence into chunks (128 tokens in the paper's setting). Similar tokens land next to each other, so a chunk contains mostly relevant keys.
4. **Attend within a chunk and the previous chunk**, so a bucket split across a chunk boundary is not lost.
5. **Repeat with several hash rounds** and average; more rounds approximate full attention better (8 rounds nearly matches dense attention in the paper's experiments).

Cost: O(L log L) instead of O(L²) (the sort dominates), and the L×L matrix is never materialized. Reformer pairs this with reversible residual layers, which recompute activations in the backward pass instead of storing them, so memory stays flat per layer. The weaknesses: tied Q/K loses expressiveness, hashing is approximate and irregular, and the gather/scatter is not what GPUs do best.

### Routing Transformer (Roy et al., 2021)

Routing Transformer replaces hashing with **online k-means clustering** over queries and keys: each token is assigned to the nearest of k centroids, centroids update as tokens stream in, and a query attends only to keys in its own cluster. With `k = √n` clusters the expected cluster size is `√n`, so cost is O(n√n·d) = O(n^1.5·d). One head can also run local attention while another runs routed attention. It is content-based and differentiable-ish (the assignments are hard, the centroids are learned), but it still produces irregular, hardware-unfriendly gathers.

## Sliding windows and global tokens: the pattern that shipped

Sliding window attention won in production for a simple reason: it needs no sorting, no gather, and its KV cache has a fixed size.

### Mistral 7B

Mistral 7B (2023) uses a window W = 4096 over 32 layers. Information still moves further than one window, because layer 2 can see what layer 1 gathered: the theoretical span is about W × 32 ≈ 131K tokens. The KV cache becomes a **rolling buffer** of size W: new tokens overwrite the oldest slots, so memory is constant in sequence length. Attention cost per token is O(W), not O(L).

### Gemma 2

Gemma 2 (2024) alternates layers 1:1: local layers with a 4096 sliding window and global layers with full attention over the 8192 context. Half the layers get the cheap local pattern, half keep global reach; the KV cache shrinks accordingly.

### StreamingLLM: windows need sinks

A pure sliding window has a failure mode when used for streaming: as soon as the first token is evicted, perplexity explodes. StreamingLLM (2023) traced it to **attention sinks** — the first few tokens absorb a large share of attention, and the softmax denominator is unstable without them. Keeping just 4 initial tokens alongside the rolling window fixes it: Llama-2-13B on PG-19 goes from 5158.07 perplexity (window only, token 0 evicted) to 5.40 with 4 sink tokens (5.60 with 4 newline tokens). The same setup is up to 22.2× faster than sliding-window recomputation and stays stable past 4M tokens, with positions re-indexed inside the cache.

So the modern local pattern is not just "the last w tokens": it is **sinks + window**, and optionally **global tokens** for the task (Longformer's idea, still alive).

## Learned sparse: selection inside the model

Hand-designed patterns and hashing both leave accuracy on the table. The current step learns *which* blocks or tokens to attend to, jointly with the model, while keeping the kernels hardware-aligned.

### Native Sparse Attention (NSA), DeepSeek 2025

NSA runs three branches in parallel and mixes them with learned gates:

1. **Compressed**: keys and values are summarized into coarse blocks (block length 32, stride 16), giving a cheap global view.
2. **Selected**: the attention scores from the compressed branch score each key block; the top-n blocks (block size 64, top 16) are kept, always including 1 initial block and 2 local blocks.
3. **Sliding window**: a 512-token local window.

The final output is `g_cmp·out_cmp + g_slc·out_slc + g_win·out_win` with sigmoid gates learned per position. Selection reuses scores already computed by the compression branch, so the extra cost is small, and importance is summed over a GQA group so one score serves several query heads. Blocks, not individual tokens, keep the matmuls dense.

It was trained from scratch (27B-parameter MoE with 3B active, 270B tokens, 8K context extended to 32K with YaRN), and the paper reports 9.0× forward, 6.0× backward and 11.6× decode speedups at 64K on A100 Triton kernels.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Two learned sparse schemes compared. NSA runs three branches in parallel: a compressed branch over coarse blocks, a selected branch over the top blocks scored by the compressed branch, and a 512-token sliding window; sigmoid gates mix the three outputs. DSA uses a small FP8 lightning indexer to score all earlier tokens, keeps the top 2048, and runs the main attention only over those.">
<defs><marker id="t242c1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t242c1o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">NSA: three branches, learned gates (block-level)</text>
<rect class="bxa" x="20" y="40" width="90" height="34" rx="5"/>
<text class="s mono" x="65" y="61" text-anchor="middle">hidden h_t</text>
<path class="la" d="M110,57 H140" marker-end="url(#t242c1a)"/>
<rect class="bx" x="142" y="36" width="130" height="28" rx="5"/>
<text class="s mono" x="207" y="54" text-anchor="middle">compressed (32/16)</text>
<rect class="bx" x="142" y="72" width="130" height="28" rx="5"/>
<text class="s mono" x="207" y="90" text-anchor="middle">selected (64, top 16)</text>
<rect class="bx" x="142" y="108" width="130" height="28" rx="5"/>
<text class="s mono" x="207" y="126" text-anchor="middle">window (512)</text>
<path class="la" d="M272,50 H300" marker-end="url(#t242c1a)"/>
<path class="la" d="M272,86 H300" marker-end="url(#t242c1a)"/>
<path class="la" d="M272,122 H300" marker-end="url(#t242c1a)"/>
<rect class="bxw" x="302" y="36" width="46" height="28" rx="5"/>
<text class="s mono" x="325" y="54" text-anchor="middle">g_cmp</text>
<rect class="bxw" x="302" y="72" width="46" height="28" rx="5"/>
<text class="s mono" x="325" y="90" text-anchor="middle">g_slc</text>
<rect class="bxw" x="302" y="108" width="46" height="28" rx="5"/>
<text class="s mono" x="325" y="126" text-anchor="middle">g_win</text>
<path class="la" d="M348,50 H370 V76" marker-end="url(#t242c1a)"/>
<path class="la" d="M348,86 H370" marker-end="url(#t242c1a)"/>
<path class="la" d="M348,122 H370 V96" marker-end="url(#t242c1a)"/>
<rect class="bxo" x="372" y="72" width="88" height="28" rx="5"/>
<text class="s mono" x="416" y="90" text-anchor="middle">Σ g · out</text>
<path class="la dash" d="M207,64 V72" marker-end="url(#t242c1a)"/>
<text class="s m" x="214" y="70">scores reused</text>
<text class="s m" x="20" y="156">each branch has its own K, V; the gate is a sigmoid per position</text>
<path class="gr" d="M20,170 H460"/>
<text class="h" x="20" y="194">DSA: one cheap indexer, then token-level top-k</text>
<rect class="bxa" x="20" y="212" width="70" height="30" rx="5"/>
<text class="s mono" x="55" y="231" text-anchor="middle">q_t</text>
<rect class="bxa" x="20" y="258" width="70" height="30" rx="5"/>
<text class="s mono" x="55" y="277" text-anchor="middle">K, V (cache)</text>
<rect class="bxw" x="130" y="230" width="130" height="40" rx="5"/>
<text class="s mono" x="195" y="247" text-anchor="middle">lightning indexer</text>
<text class="s mono" x="195" y="263" text-anchor="middle">FP8, few heads</text>
<path class="la" d="M90,227 H128" marker-end="url(#t242c1a)"/>
<path class="la" d="M90,273 H108 V248 H128" marker-end="url(#t242c1a)"/>
<rect class="bx" x="300" y="230" width="90" height="40" rx="5"/>
<text class="s mono" x="345" y="247" text-anchor="middle">top-k = 2048</text>
<text class="s mono" x="345" y="263" text-anchor="middle">indices</text>
<path class="la" d="M260,250 H298" marker-end="url(#t242c1a)"/>
<rect class="bxo" x="130" y="290" width="130" height="30" rx="5"/>
<text class="s mono" x="195" y="309" text-anchor="middle">main attention O(L·k)</text>
<path class="lo" d="M345,270 V305 H262" marker-end="url(#t242c1o)"/>
<path class="lo" d="M55,288 V305 H128" marker-end="url(#t242c1o)"/>
<text class="s m" x="270" y="322">only the 2048 kept keys</text>
</svg>
<figcaption>NSA selects blocks with scores it already computed; DSA scores every token with a tiny indexer, then attends to the top 2048.</figcaption>
</figure>

### DeepSeek Sparse Attention (DSA), DeepSeek-V3.2 2025

DSA pushes selection down to the token level. A **lightning indexer** with few heads and FP8 scores every earlier token s for the current query t:

```
I_{t,s} = Σ_j w_{t,j} · ReLU(q_{t,j} · k_s)
```

The weights `w` are learned per query head, and the indexer shares one key per position (MQA style, matching MLA's compressed key). The main attention then runs only over the top-k = 2048 tokens:

- indexer: O(L²) but tiny (few heads, FP8, short dot products);
- main attention: O(L·k), linear in L for fixed k;
- every layer has its own indexer.

Training is two-stage continued pretraining from DeepSeek-V3.1-Terminus: a dense warm-up (2.1B tokens) to initialize the indexer, then 943.7B tokens with sparse attention at 128K context. The difference from NSA is the granularity and the mechanism: NSA keeps 64-token blocks chosen by compression scores, DSA keeps individual tokens chosen by a learned indexer.

## Selection at inference time

The same "score first, attend rarely" idea also runs outside training, on an unchanged model:

- **Quest** (2024): query-aware page selection for decoding. Keys are kept in pages of 16 tokens with per-page min/max metadata; for a query, the min/max bound gives an upper estimate of every page's score, and only the top pages are loaded. It reports 7.03× self-attention speedup.
- **MInference** (2024): for long-context prefill, it classifies each head's pattern dynamically (A-shape with sink + local window, vertical-slash columns, block-sparse) and runs the corresponding kernel, up to 10× prefill speedup at 1M tokens.

These are the same masks as the left side of the timeline, but chosen per head and per input instead of drawn by hand.

## The lineage in one table

| Era | Who decides S(t) | Cost | Strength | Weakness |
|---|---|---|---|---|
| Fixed (Sparse Transformer, Longformer, BigBird) | designer | O(n√n) / O(n·w) | cheap, simple, provable expressiveness | pattern is a guess |
| Hashing / clustering (Reformer, Routing) | content, via hash or k-means | O(L log L) / O(n^1.5 d) | data-dependent | irregular gathers, approximate, tied Q/K |
| Sliding window (Mistral, Gemma 2, StreamingLLM) | position | O(n·W) | fixed KV cache, fast kernels | local only; needs sinks/global tokens |
| Learned sparse (NSA, DSA) | the model | O(n·k) main + cheap selection | accurate and hardware-aligned | selection cost and training complexity |
| Inference selection (Quest, MInference) | the model, at run time | page/block loads | no retraining | best-effort bounds |

## What to remember

- Sparse attention is a mask on the same softmax: the whole lineage is about choosing the mask well.
- Fixed patterns (strided, fixed, local+global, random) are cheap and provably expressive (BigBird), but data-independent.
- LSH (Reformer) made the mask content-dependent at O(L log L), at the cost of tied Q/K and irregular memory access.
- Sliding windows won deployment because KV memory is constant and kernels are dense; sinks (StreamingLLM) and global tokens (Longformer) restore what the window loses.
- Learned sparse brings selection back into the model: NSA selects blocks with three gated branches, DSA selects 2048 tokens per query with a tiny FP8 indexer, making attention O(L·k).

## Sources

- Sparse Transformer: https://arxiv.org/abs/1904.10509
- Longformer: https://arxiv.org/abs/2004.05150
- BigBird: https://arxiv.org/abs/2007.14062
- Reformer: https://arxiv.org/abs/2001.04451
- Routing Transformer: https://arxiv.org/abs/2003.05997
- Efficient Transformers survey: https://arxiv.org/abs/2009.06732
- Mistral 7B: https://arxiv.org/abs/2310.06825
- Gemma 2: https://arxiv.org/abs/2408.00118
- StreamingLLM: https://arxiv.org/abs/2309.17453
- Native Sparse Attention: https://arxiv.org/abs/2502.11089
- DeepSeek-V3.2 (DSA): https://arxiv.org/abs/2512.02556
- Quest: https://arxiv.org/abs/2406.10774
- MInference: https://arxiv.org/abs/2407.02490

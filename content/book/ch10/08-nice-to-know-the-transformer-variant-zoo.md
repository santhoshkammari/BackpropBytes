# Nice to Know — The Transformer Variant Zoo

*Tangential but fascinating — the ideas that shaped and challenged the Transformer*

## Idea
A tour of ideas that grew around the standard Transformer. Each one attacks one limit: short context, the masking gap, quadratic cost, memory mixed with compute, full compute per token, or the growing KV cache.

## Picture
```mermaid
flowchart LR
    accTitle: Nice to Know — The Transformer Variant Zoo
    accDescr: Flowchart: Short context window; Transformer-XL: cached segments + relative positions; MLM vs left-to-right gap; XLNet: permutation language modeling; Quadratic attention cost; ...
  P1["Short context window"] --> S1["Transformer-XL: cached segments + relative positions"]
  P2["MLM vs left-to-right gap"] --> S2["XLNet: permutation language modeling"]
  P3["Quadratic attention cost"] --> S3["Reformer: LSH attention + reversible layers"]
  P4["Memory lives in hidden state"] --> S4["NTM and DNC: external differentiable memory"]
  P5["Every parameter on every token"] --> S5["Mixture of Experts: router picks top-k"]
  P6["KV cache keeps growing"] --> S6["RetNet and RWKV: parallel or recurrent form"]
```

Next: tour of important ideas beside standard Transformer. Some became stepping stones to modern LLMs. Others dead ends. Few still fight for throne. None required for core chapter, but spotting them fast saves hours and helps in architecture discussion.

## The Context Window Problem — Transformer-XL

Imagine system summarizing long documents — legal contracts. Transformer has context window of 512 tokens. Contract has 4,000 tokens. Standard move: chop contract into eight 512-token segments, process each alone. Segment one gets summary. Segment two gets summary. But segment two knows nothing from segment one. If contract says "the party defined in Section 1" in segment five, segment five never saw Section 1. Name: **context fragmentation**.

Like reading novel while someone tears out each chapter after you finish. You understand paragraphs, but cannot track plot across chapters. Model stuck there.

**Transformer-XL** (Dai et al., 2019) fixed this with **segment-level recurrence**. Model finishes segment one, keeps hidden states instead of discarding them. Caches them. When segment two arrives, attention reaches back into cache and attends to segment one's representations. Effective context window grows — not by enlarging attention matrix, but by carrying memory forward.

One wrinkle. Standard transformers use **absolute positional encodings** — token at position 47 always gets same positional signal. Concatenate segments, and position 0 of segment two is really position 512 of document. Model gets distance confused. Transformer-XL added **relative positional encoding** to fix this. Instead of encoding "I am at position 47," each attention computation encodes "this key is 3 positions to my left." Model reasons about distances, not absolute coordinates.

Think this way: absolute encoding is GPS coordinate stamped on every word. Relative encoding is knowing "that word was two sentences ago." Second one still works when you move to new document section.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="Two 512-token segments. In the document, segment 2 holds positions 512 to 1023, but absolute encoding stamps it 0 to 511 again. Relative encoding instead says a key is 3 positions to the left of the query."><title>Two 512-token segments. In the document, segment 2 holds positions 512 to 1023, but absolute encoding stamps it 0 to 511 again. Relative encoding instead says a key is 3 positions to the left of the query.</title><desc>Absolute stamps repeat in every segment; a relative distance like 3 to my left means the same thing everywhere.</desc>
<defs><marker id="b1008ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="205" y="38" text-anchor="middle">segment 1</text>
<text class="s m" x="381" y="38" text-anchor="middle">segment 2</text>
<text class="s m" x="110" y="69" text-anchor="end">document</text>
<rect class="bx" x="120" y="50" width="170" height="30" rx="3"/>
<text x="205" y="70" text-anchor="middle">0 … 511</text>
<rect class="bx" x="296" y="50" width="170" height="30" rx="3"/>
<text x="381" y="70" text-anchor="middle">512 … 1023</text>
<text class="s m" x="110" y="115" text-anchor="end">absolute</text>
<rect class="bx" x="120" y="96" width="170" height="30" rx="3"/>
<text x="205" y="116" text-anchor="middle">0 … 511</text>
<rect class="bxw" x="296" y="96" width="170" height="30" rx="3"/>
<text x="381" y="116" text-anchor="middle">0 … 511</text>
<text class="s wa" x="381" y="146" text-anchor="middle">repeats: confusing</text>
<line class="gr" x1="20" y1="160" x2="460" y2="160"/>
<text class="s m" x="110" y="214" text-anchor="end">relative</text>
<circle class="fa" cx="320" cy="210" r="7"/>
<circle class="fm" cx="346" cy="210" r="7"/>
<circle class="fm" cx="372" cy="210" r="7"/>
<circle class="fa" cx="398" cy="210" r="7"/>
<text class="s" x="320" y="234" text-anchor="middle">key</text>
<text class="s" x="398" y="234" text-anchor="middle">query</text>
<path class="la" d="M398,200 C390,176 328,176 322,198" marker-end="url(#b1008ba)"/>
<text class="s ac" x="359" y="180" text-anchor="middle">3 to my left</text>
<text class="s ok" x="120" y="210">works in any segment</text>
</svg>
<figcaption>Absolute stamps repeat in every segment; a relative distance like 3 to my left means the same thing everywhere.</figcaption>
</figure>

Cached hidden states plus relative positions make effective context grow linearly with number of layers. 16-layer Transformer-XL can attend about 16 segments back, giving context hundreds of times longer than raw segment length. No increase in quadratic attention cost per segment. Each segment still does standard attention inside itself; it attends to cache for free because states already exist.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Transformer-XL with 3 layers and 3 segments. The current segment tau attends to cached hidden states of segment tau minus 1, which in turn came from segment tau minus 2, so the reach grows by one segment per layer."><title>Transformer-XL with 3 layers and 3 segments. The current segment tau attends to cached hidden states of segment tau minus 1, which in turn came from segment tau minus 2, so the reach grows by one segment per layer.</title><desc>The current segment reads the cached states of the one before it, and those carry the one before that, so deeper models see further back.</desc>
<defs><marker id="b1008aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx dash" x="70" y="40" width="114" height="164" rx="6"/>
<text class="s m" x="127" y="30" text-anchor="middle">segment τ−2</text>
<circle class="fm" cx="85" cy="60" r="6"/>
<circle class="fm" cx="113" cy="60" r="6"/>
<circle class="fm" cx="141" cy="60" r="6"/>
<circle class="fm" cx="169" cy="60" r="6"/>
<circle class="fm" cx="85" cy="120" r="6"/>
<circle class="fm" cx="113" cy="120" r="6"/>
<circle class="fm" cx="141" cy="120" r="6"/>
<circle class="fm" cx="169" cy="120" r="6"/>
<circle class="fm" cx="85" cy="180" r="6"/>
<circle class="fm" cx="113" cy="180" r="6"/>
<circle class="fm" cx="141" cy="180" r="6"/>
<circle class="fm" cx="169" cy="180" r="6"/>
<rect class="bx dash" x="196" y="40" width="114" height="164" rx="6"/>
<text class="s m" x="253" y="30" text-anchor="middle">segment τ−1</text>
<circle class="fm" cx="211" cy="60" r="6"/>
<circle class="fm" cx="239" cy="60" r="6"/>
<circle class="fm" cx="267" cy="60" r="6"/>
<circle class="fm" cx="295" cy="60" r="6"/>
<circle class="fm" cx="211" cy="120" r="6"/>
<circle class="fm" cx="239" cy="120" r="6"/>
<circle class="fm" cx="267" cy="120" r="6"/>
<circle class="fm" cx="295" cy="120" r="6"/>
<circle class="fm" cx="211" cy="180" r="6"/>
<circle class="fm" cx="239" cy="180" r="6"/>
<circle class="fm" cx="267" cy="180" r="6"/>
<circle class="fm" cx="295" cy="180" r="6"/>
<rect class="bxa" x="322" y="40" width="114" height="164" rx="6"/>
<text class="s ac" x="379" y="30" text-anchor="middle">segment τ (now)</text>
<circle class="fa" cx="337" cy="60" r="6"/>
<circle class="fa" cx="365" cy="60" r="6"/>
<circle class="fa" cx="393" cy="60" r="6"/>
<circle class="fa" cx="421" cy="60" r="6"/>
<circle class="fa" cx="337" cy="120" r="6"/>
<circle class="fa" cx="365" cy="120" r="6"/>
<circle class="fa" cx="393" cy="120" r="6"/>
<circle class="fa" cx="421" cy="120" r="6"/>
<circle class="fa" cx="337" cy="180" r="6"/>
<circle class="fa" cx="365" cy="180" r="6"/>
<circle class="fa" cx="393" cy="180" r="6"/>
<circle class="fa" cx="421" cy="180" r="6"/>
<text class="s m" x="62" y="64" text-anchor="end">layer 3</text>
<text class="s m" x="62" y="124" text-anchor="end">layer 2</text>
<text class="s m" x="62" y="184" text-anchor="end">layer 1</text>
<path class="gr" d="M361.6,112.8 L340.8,68.2"/>
<path class="gr" d="M387.5,114.2 L343.1,66.6"/>
<path class="gr" d="M414.5,115.4 L344.3,65.2"/>
<path class="la" d="M147.8,175.8 L230.5,125.2" marker-end="url(#b1008aa)"/>
<path class="la" d="M245.8,115.8 L328.5,65.2" marker-end="url(#b1008aa)"/>
<text class="s m" x="190" y="224" text-anchor="middle">cached, not recomputed</text>
<text class="s ac" x="379" y="224" text-anchor="middle">attention here</text>
<text class="s" x="240" y="250" text-anchor="middle">each layer reaches one more segment back</text>
</svg>
<figcaption>The current segment reads the cached states of the one before it, and those carry the one before that, so deeper models see further back.</figcaption>
</figure>

Limitation: model still processes segments sequentially during training — cannot cache what does not exist yet — so training is slower than model that parallelizes full sequence. Cache size is fixed. You choose how many previous segments to remember; everything older disappears. Sliding window, not infinite memory.

Still, Transformer-XL was key precursor to XLNet and shaped how modern LLMs handle long contexts. Hear "extending context window" for GPT-style models; intellectual DNA leads back here.

## The Masking Dilemma — XLNet

Transformer-XL handled long contexts. Different problem came next. By 2019, field split into two camps for pretraining language models, and both had blind spots.

GPT camp trains left-to-right: predict each word from earlier words. This is **autoregressive** training. Clean and natural — model generates text same way it trained. But it only sees left context. If word "bank" needs word on right for meaning, model loses.

BERT camp masks random words and predicts them from remaining context. This is **masked language modeling**. Model sees left and right context. Catch: those [MASK] tokens appear during training but never in real use. Model trains on slightly alien input. When multiple tokens are masked, BERT also treats them as independent, often false. If "New" and "York" are both masked, BERT predicts each separately and ignores tight correlation.

First time I read XLNet paper, random prediction order looked useless. Sounded like chaos for no reason. Took three reads to see trick.

**XLNet** (Yang et al., 2019) introduced **permutation language modeling**. Idea: take sentence like "The cat sat on the mat." Normally you predict left-to-right. Instead, randomly shuffle prediction order — maybe position 4 first, then 1, then 5, then 3. For each position, predict it using all positions that came before it in that random order.

Trace tiny example. Sentence has five tokens: [A, B, C, D, E]. One random prediction order might be [3, 1, 5, 2, 4]. First predict C from no context, then A from C, then E from C and A, then B from C, A, and E, then D from everything. Another training step might use [2, 4, 1, 5, 3], where B comes first and contexts shift completely.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="XLNet with prediction order 3, 1, 5, 2, 4. C is predicted first and sees nothing; A sees C; E sees C and A; B sees C, A and E; D sees all other tokens. The input order stays A B C D E."><title>XLNet with prediction order 3, 1, 5, 2, 4. C is predicted first and sees nothing; A sees C; E sees C and A; B sees C, A and E; D sees all other tokens. The input order stays A B C D E.</title><desc>Each row shows which tokens can be used to predict that token under one random order; a new order gives each token a new context.</desc>
<defs><marker id="b1008ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">prediction order [3, 1, 5, 2, 4]</text>
<rect class="bxa" x="20" y="32" width="44" height="28" rx="4"/>
<text x="42" y="51" text-anchor="middle">C</text>
<path class="la" d="M64,46 H78" marker-end="url(#b1008ca)"/>
<rect class="bxa" x="80" y="32" width="44" height="28" rx="4"/>
<text x="102" y="51" text-anchor="middle">A</text>
<path class="la" d="M124,46 H138" marker-end="url(#b1008ca)"/>
<rect class="bxa" x="140" y="32" width="44" height="28" rx="4"/>
<text x="162" y="51" text-anchor="middle">E</text>
<path class="la" d="M184,46 H198" marker-end="url(#b1008ca)"/>
<rect class="bxa" x="200" y="32" width="44" height="28" rx="4"/>
<text x="222" y="51" text-anchor="middle">B</text>
<path class="la" d="M244,46 H258" marker-end="url(#b1008ca)"/>
<rect class="bxa" x="260" y="32" width="44" height="28" rx="4"/>
<text x="282" y="51" text-anchor="middle">D</text>
<text class="s m" x="144" y="92" text-anchor="middle">A</text>
<text class="s m" x="172" y="92" text-anchor="middle">B</text>
<text class="s m" x="200" y="92" text-anchor="middle">C</text>
<text class="s m" x="228" y="92" text-anchor="middle">D</text>
<text class="s m" x="256" y="92" text-anchor="middle">E</text>
<text class="s m" x="200" y="74" text-anchor="middle">tokens it may see</text>
<text class="s" x="122" y="119" text-anchor="end">predict A</text>
<rect class="bx" x="130" y="100" width="28" height="28" rx="0"/>
<text class="s m" x="144" y="119" text-anchor="middle">×</text>
<rect class="bx" x="158" y="100" width="28" height="28" rx="0"/>
<rect class="bx" x="186" y="100" width="28" height="28" rx="0"/>
<rect class="fa" x="189" y="103" width="22" height="22"/>
<rect class="bx" x="214" y="100" width="28" height="28" rx="0"/>
<rect class="bx" x="242" y="100" width="28" height="28" rx="0"/>
<text class="s m" x="280" y="119">step 2</text>
<text class="s" x="122" y="147" text-anchor="end">predict B</text>
<rect class="bx" x="130" y="128" width="28" height="28" rx="0"/>
<rect class="fa" x="133" y="131" width="22" height="22"/>
<rect class="bx" x="158" y="128" width="28" height="28" rx="0"/>
<text class="s m" x="172" y="147" text-anchor="middle">×</text>
<rect class="bx" x="186" y="128" width="28" height="28" rx="0"/>
<rect class="fa" x="189" y="131" width="22" height="22"/>
<rect class="bx" x="214" y="128" width="28" height="28" rx="0"/>
<rect class="bx" x="242" y="128" width="28" height="28" rx="0"/>
<rect class="fa" x="245" y="131" width="22" height="22"/>
<text class="s m" x="280" y="147">step 4</text>
<text class="s" x="122" y="175" text-anchor="end">predict C</text>
<rect class="bx" x="130" y="156" width="28" height="28" rx="0"/>
<rect class="bx" x="158" y="156" width="28" height="28" rx="0"/>
<rect class="bx" x="186" y="156" width="28" height="28" rx="0"/>
<text class="s m" x="200" y="175" text-anchor="middle">×</text>
<rect class="bx" x="214" y="156" width="28" height="28" rx="0"/>
<rect class="bx" x="242" y="156" width="28" height="28" rx="0"/>
<text class="s m" x="280" y="175">step 1</text>
<text class="s" x="122" y="203" text-anchor="end">predict D</text>
<rect class="bx" x="130" y="184" width="28" height="28" rx="0"/>
<rect class="fa" x="133" y="187" width="22" height="22"/>
<rect class="bx" x="158" y="184" width="28" height="28" rx="0"/>
<rect class="fa" x="161" y="187" width="22" height="22"/>
<rect class="bx" x="186" y="184" width="28" height="28" rx="0"/>
<rect class="fa" x="189" y="187" width="22" height="22"/>
<rect class="bx" x="214" y="184" width="28" height="28" rx="0"/>
<text class="s m" x="228" y="203" text-anchor="middle">×</text>
<rect class="bx" x="242" y="184" width="28" height="28" rx="0"/>
<rect class="fa" x="245" y="187" width="22" height="22"/>
<text class="s m" x="280" y="203">step 5</text>
<text class="s" x="122" y="231" text-anchor="end">predict E</text>
<rect class="bx" x="130" y="212" width="28" height="28" rx="0"/>
<rect class="fa" x="133" y="215" width="22" height="22"/>
<rect class="bx" x="158" y="212" width="28" height="28" rx="0"/>
<rect class="bx" x="186" y="212" width="28" height="28" rx="0"/>
<rect class="fa" x="189" y="215" width="22" height="22"/>
<rect class="bx" x="214" y="212" width="28" height="28" rx="0"/>
<rect class="bx" x="242" y="212" width="28" height="28" rx="0"/>
<text class="s m" x="256" y="231" text-anchor="middle">×</text>
<text class="s m" x="280" y="231">step 3</text>
<text class="s" x="350" y="120">input order stays</text>
<text class="s" x="350" y="138">A B C D E;</text>
<text class="s" x="350" y="156">only prediction</text>
<text class="s" x="350" y="174">order changes</text>
<text class="s m" x="350" y="206">× = own token,</text>
<text class="s m" x="350" y="224">never visible</text>
</svg>
<figcaption>Each row shows which tokens can be used to predict that token under one random order; a new order gives each token a new context.</figcaption>
</figure>

Over many training steps, every token sees many subsets of other tokens as context. Position 3 sometimes has left and right context. Sometimes almost everything. Sometimes almost nothing. Model learns prediction from any partial sentence view — effectively bidirectional, like BERT, but without [MASK] hack.

Key insight: actual input tokens never change. Words stay in original input order. What changes is factorization order — which token gets predicted when. Model needs way to know "I'm predicting position 4, and already saw positions 3 and 1 in this permutation." XLNet uses **two-stream self-attention**: *content stream* carries actual token information, *query stream* knows which position is being predicted but cannot peek at token there. Trickiest part of architecture. Two streams stop model from cheating — seeing answer to its own question.

XLNet sits on Transformer-XL, reusing segment-level recurrence and relative positional encoding, so it also handles long contexts. At release, it beat BERT on 20 benchmarks. Early proof that bidirectional context did not require masking.

Limitation: permutation training costs a lot. You must sample many permutations per sentence to cover space well, so training is slower than GPT or BERT. In practice, only subset of positions are predicted per permutation — usually last few in factorization order. Helps, but adds complexity. Field later moved toward scaling simple autoregressive models instead of elaborate pretraining objectives. But insight remains: prediction factorization order is design choice, not fixed constraint.

## The Quadratic Cost — Reformer and LSH Attention

So far we tackled "how much can model see." Transformer-XL extended context with recurrence. XLNet enriched context with permutations. Underneath sits rougher problem: attention itself scales quadratically with sequence length.

For 512 tokens, attention matrix has 512 × 512 = about 262,000 entries. Manageable. For 4,096 tokens, about 16 million entries. For 65,000 tokens, more than 4 billion entries. Per layer. Per attention head. Math turns ugly fast.

**Reformer** (Kitaev et al., 2020) asked sharp question: does every token need attention to every other token? In trained attention matrices, pattern is often sparse — each token strongly attends to few others and ignores rest. What if we could guess which tokens would attend to each other *before* computing full attention matrix?

Answer: **locality-sensitive hashing (LSH) attention**. Core idea: LSH comes from nearest-neighbor search literature. You build hash function with special property: similar vectors land in same bucket with high probability, dissimilar vectors land in different buckets. Like sorting library by topic instead of alphabet — books on same subject share shelf even if titles start with different letters.

In Reformer, queries and keys go through LSH into buckets. Attention is computed only between tokens in same bucket — tokens that likely would have high attention weights anyway. Tokens in different buckets are assumed to have negligible attention and get skipped. Complexity drops from O(n²) to about O(n log n).

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="Reformer LSH attention on 8 tokens. Each token is hashed into bucket 1, 2 or 3; tokens are sorted by bucket; attention is computed only inside each bucket, giving 22 scores instead of 64."><title>Reformer LSH attention on 8 tokens. Each token is hashed into bucket 1, 2 or 3; tokens are sorted by bucket; attention is computed only inside each bucket, giving 22 scores instead of 64.</title><desc>Similar tokens hash to the same bucket, so after sorting, attention only fills small blocks on the diagonal.</desc>
<text class="s m" x="20" y="24">1. hash each token into a bucket</text>
<rect class="bxa" x="20" y="34" width="44" height="28" rx="4"/>
<text x="42" y="53" text-anchor="middle">t1</text>
<text class="s" x="42" y="80" text-anchor="middle">b1</text>
<rect class="bxo" x="74" y="34" width="44" height="28" rx="4"/>
<text x="96" y="53" text-anchor="middle">t2</text>
<text class="s" x="96" y="80" text-anchor="middle">b2</text>
<rect class="bxa" x="128" y="34" width="44" height="28" rx="4"/>
<text x="150" y="53" text-anchor="middle">t3</text>
<text class="s" x="150" y="80" text-anchor="middle">b1</text>
<rect class="bx" x="182" y="34" width="44" height="28" rx="4"/>
<text x="204" y="53" text-anchor="middle">t4</text>
<text class="s" x="204" y="80" text-anchor="middle">b3</text>
<rect class="bxo" x="236" y="34" width="44" height="28" rx="4"/>
<text x="258" y="53" text-anchor="middle">t5</text>
<text class="s" x="258" y="80" text-anchor="middle">b2</text>
<rect class="bxa" x="290" y="34" width="44" height="28" rx="4"/>
<text x="312" y="53" text-anchor="middle">t6</text>
<text class="s" x="312" y="80" text-anchor="middle">b1</text>
<rect class="bx" x="344" y="34" width="44" height="28" rx="4"/>
<text x="366" y="53" text-anchor="middle">t7</text>
<text class="s" x="366" y="80" text-anchor="middle">b3</text>
<rect class="bxo" x="398" y="34" width="44" height="28" rx="4"/>
<text x="420" y="53" text-anchor="middle">t8</text>
<text class="s" x="420" y="80" text-anchor="middle">b2</text>
<text class="s m" x="20" y="108">2. sort by bucket</text>
<rect class="bxa" x="20" y="118" width="44" height="28" rx="4"/>
<text x="42" y="137" text-anchor="middle">t1</text>
<rect class="bxa" x="70" y="118" width="44" height="28" rx="4"/>
<text x="92" y="137" text-anchor="middle">t3</text>
<rect class="bxa" x="120" y="118" width="44" height="28" rx="4"/>
<text x="142" y="137" text-anchor="middle">t6</text>
<path class="ln" d="M20,152 v6 H164 v-6"/>
<text class="s m" x="92.0" y="172" text-anchor="middle">bucket 1</text>
<rect class="bxo" x="192" y="118" width="44" height="28" rx="4"/>
<text x="214" y="137" text-anchor="middle">t2</text>
<rect class="bxo" x="242" y="118" width="44" height="28" rx="4"/>
<text x="264" y="137" text-anchor="middle">t5</text>
<rect class="bxo" x="292" y="118" width="44" height="28" rx="4"/>
<text x="314" y="137" text-anchor="middle">t8</text>
<path class="ln" d="M192,152 v6 H336 v-6"/>
<text class="s m" x="264.0" y="172" text-anchor="middle">bucket 2</text>
<rect class="bx" x="364" y="118" width="44" height="28" rx="4"/>
<text x="386" y="137" text-anchor="middle">t4</text>
<rect class="bx" x="414" y="118" width="44" height="28" rx="4"/>
<text x="436" y="137" text-anchor="middle">t7</text>
<path class="ln" d="M364,152 v6 H458 v-6"/>
<text class="s m" x="411.0" y="172" text-anchor="middle">bucket 3</text>
<text class="s m" x="20" y="198">3. attend only inside a bucket</text>
<rect class="bx" x="19" y="207" width="97" height="97" rx="0"/>
<rect class="fa" x="20" y="208" width="11" height="11"/>
<rect class="fa" x="32" y="208" width="11" height="11"/>
<rect class="fa" x="44" y="208" width="11" height="11"/>
<rect class="fa" x="20" y="220" width="11" height="11"/>
<rect class="fa" x="32" y="220" width="11" height="11"/>
<rect class="fa" x="44" y="220" width="11" height="11"/>
<rect class="fa" x="20" y="232" width="11" height="11"/>
<rect class="fa" x="32" y="232" width="11" height="11"/>
<rect class="fa" x="44" y="232" width="11" height="11"/>
<rect class="fa" x="56" y="244" width="11" height="11"/>
<rect class="fa" x="68" y="244" width="11" height="11"/>
<rect class="fa" x="80" y="244" width="11" height="11"/>
<rect class="fa" x="56" y="256" width="11" height="11"/>
<rect class="fa" x="68" y="256" width="11" height="11"/>
<rect class="fa" x="80" y="256" width="11" height="11"/>
<rect class="fa" x="56" y="268" width="11" height="11"/>
<rect class="fa" x="68" y="268" width="11" height="11"/>
<rect class="fa" x="80" y="268" width="11" height="11"/>
<rect class="fa" x="92" y="280" width="11" height="11"/>
<rect class="fa" x="104" y="280" width="11" height="11"/>
<rect class="fa" x="92" y="292" width="11" height="11"/>
<rect class="fa" x="104" y="292" width="11" height="11"/>
<text class="s m" x="140" y="226">full: 8 × 8 = 64 scores</text>
<text class="s ok" x="140" y="246">buckets: 9 + 9 + 4 = 22 scores</text>
<text class="s ac" x="140" y="266">cost about O(n log n)</text>
<text class="s m" x="140" y="290">more hash rounds: fewer misses</text>
</svg>
<figcaption>Similar tokens hash to the same bucket, so after sorting, attention only fills small blocks on the diagonal.</figcaption>
</figure>

To lower risk of missing important connections — two related tokens landing in different buckets — Reformer runs multiple hashing rounds with different random hash functions and combines results. Probabilistic bet: if two tokens are truly similar, they collide in at least one round.

Reformer had second innovation: **reversible layers**. Normal transformers store every layer's activations for backpropagation — big memory cost in deep models. Reversible layers, borrowed from RevNets, let you recompute any layer's activations from layer above it. Trade compute for memory. Instead of storing activations for all L layers (O(n·L) memory), you store one layer and recompute on fly (O(n) memory).

Outcome time. Reformer was brilliant engineering, but constant factors in LSH attention were large. Hashing, sorting, and bucket management added overhead that ate theoretical gains. Then Flash Attention arrived and attacked same problem from different angle — reorganizing GPU memory access instead of approximating attention itself — and won. Flash Attention gives exact attention, faster, with no approximation error.

Reformer matters historically. It pushed community to ask right questions about attention efficiency. But production use today is rare. When cited, it usually appears in lineage section of papers that carried its ideas further.

## Giving Networks Scratch Paper — Neural Turing Machines

Everything so far stores information in same place: network hidden states. Transformer-XL caches hidden states. XLNet changes prediction order but still computes hidden states. Even attention mostly routes information between hidden states. Network *memory* and *computation* live in same substrate.

But think how you solve hard problem. You do not hold everything in head. You write notes. Make lists. Cross out items. Flip back to page one. Working memory is tiny; notebook is huge. Notebook is *external* storage — you read from it, write to it, and thinking stays separate from storage medium.

In 2014, Graves, Wayne, and Danihelka at DeepMind asked: what if neural network had notebook?

**Neural Turing Machine (NTM)** is neural network plus external memory matrix — think table with N rows and M columns, where each row is memory slot. Controller network, usually LSTM or feedforward net, reads input, decides what to read from memory, what to write, and produces output. Every time step, controller issues read and write instructions.

Critical trick is *how* controller addresses memory. Regular computer uses hard indices: "read slot 47." Hard indexing is not differentiable — you cannot compute gradient through "go to slot 47." Without gradients, end-to-end backpropagation fails.

NTMs fix this with **soft addressing**. Instead of pointing to one slot, controller outputs weight vector over all N slots — distribution saying "pay 60% attention to slot 12, 30% to slot 13, sprinkle rest." Reading from memory becomes weighted sum across rows: r = Σ wᵢ · Mᵢ. Writing works similarly — erase little from every row, weighted by attention, then add new content, also weighted. Every operation stays continuous and differentiable. Gradients flow through memory, addressing, controller, all way back to input.

<figure class="dg">
<svg viewBox="0 0 480 288" role="img" aria-label="Neural Turing Machine soft read. The controller emits weights over memory slots: 0.6 on slot 12, 0.3 on slot 13, 0.05 on slots 11 and 14. The read vector r is the weighted sum of the memory rows and goes back to the controller."><title>Neural Turing Machine soft read. The controller emits weights over memory slots: 0.6 on slot 12, 0.3 on slot 13, 0.05 on slots 11 and 14. The read vector r is the weighted sum of the memory rows and goes back to the controller.</title><desc>Instead of picking one slot, the controller spreads weights over all rows and reads their weighted sum, so gradients can flow.</desc>
<defs><marker id="b1008ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1008eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="140" y="30">weights w</text>
<text class="s m" x="292" y="30">memory: N rows × M cols</text>
<text class="s m" x="140" y="57">0</text>
<text class="s m" x="286" y="57" text-anchor="end">slot 10</text>
<rect class="bx" x="292" y="40" width="24" height="24" rx="0"/>
<rect class="bx" x="316" y="40" width="24" height="24" rx="0"/>
<rect class="bx" x="340" y="40" width="24" height="24" rx="0"/>
<rect class="bx" x="364" y="40" width="24" height="24" rx="0"/>
<rect class="bx" x="388" y="40" width="24" height="24" rx="0"/>
<rect class="bx" x="140" y="72" width="5" height="16" rx="2"/>
<text class="s m" x="151" y="85">0.05</text>
<text class="s m" x="286" y="85" text-anchor="end">slot 11</text>
<rect class="bx" x="292" y="68" width="24" height="24" rx="0"/>
<rect class="bx" x="316" y="68" width="24" height="24" rx="0"/>
<rect class="bx" x="340" y="68" width="24" height="24" rx="0"/>
<rect class="bx" x="364" y="68" width="24" height="24" rx="0"/>
<rect class="bx" x="388" y="68" width="24" height="24" rx="0"/>
<rect class="bxa" x="140" y="100" width="60" height="16" rx="2"/>
<text class="s ac" x="206" y="113">0.6</text>
<text class="s m" x="286" y="113" text-anchor="end">slot 12</text>
<rect class="bxa" x="292" y="96" width="24" height="24" rx="0"/>
<rect class="bxa" x="316" y="96" width="24" height="24" rx="0"/>
<rect class="bxa" x="340" y="96" width="24" height="24" rx="0"/>
<rect class="bxa" x="364" y="96" width="24" height="24" rx="0"/>
<rect class="bxa" x="388" y="96" width="24" height="24" rx="0"/>
<rect class="bxa" x="140" y="128" width="30" height="16" rx="2"/>
<text class="s ac" x="176" y="141">0.3</text>
<text class="s m" x="286" y="141" text-anchor="end">slot 13</text>
<rect class="bxa" x="292" y="124" width="24" height="24" rx="0"/>
<rect class="bxa" x="316" y="124" width="24" height="24" rx="0"/>
<rect class="bxa" x="340" y="124" width="24" height="24" rx="0"/>
<rect class="bxa" x="364" y="124" width="24" height="24" rx="0"/>
<rect class="bxa" x="388" y="124" width="24" height="24" rx="0"/>
<rect class="bx" x="140" y="156" width="5" height="16" rx="2"/>
<text class="s m" x="151" y="169">0.05</text>
<text class="s m" x="286" y="169" text-anchor="end">slot 14</text>
<rect class="bx" x="292" y="152" width="24" height="24" rx="0"/>
<rect class="bx" x="316" y="152" width="24" height="24" rx="0"/>
<rect class="bx" x="340" y="152" width="24" height="24" rx="0"/>
<rect class="bx" x="364" y="152" width="24" height="24" rx="0"/>
<rect class="bx" x="388" y="152" width="24" height="24" rx="0"/>
<text class="s m" x="140" y="197">0</text>
<text class="s m" x="286" y="197" text-anchor="end">slot 15</text>
<rect class="bx" x="292" y="180" width="24" height="24" rx="0"/>
<rect class="bx" x="316" y="180" width="24" height="24" rx="0"/>
<rect class="bx" x="340" y="180" width="24" height="24" rx="0"/>
<rect class="bx" x="364" y="180" width="24" height="24" rx="0"/>
<rect class="bx" x="388" y="180" width="24" height="24" rx="0"/>
<rect class="bx" x="20" y="100" width="100" height="50" rx="6"/>
<text x="70" y="122" text-anchor="middle">controller</text>
<text class="s m" x="70" y="140" text-anchor="middle">LSTM or FFN</text>
<path class="ln" d="M120,112 H136" marker-end="url(#b1008ea)"/>
<path class="la" d="M352,210 V228" marker-end="url(#b1008eb)"/>
<rect class="bxo" x="292" y="230" width="120" height="28" rx="4"/>
<text class="s" x="352" y="249" text-anchor="middle">r = Σ wᵢ·Mᵢ</text>
<path class="la" d="M292,244 H70 V152" marker-end="url(#b1008eb)"/>
<text class="s m" x="80" y="236">read vector back</text>
<text class="s ac" x="240" y="278" text-anchor="middle">soft address: 60% slot 12, 30% slot 13, all differentiable</text>
</svg>
<figcaption>Instead of picking one slot, the controller spreads weights over all rows and reads their weighted sum, so gradients can flow.</figcaption>
</figure>

Addressing mechanism is hard to visualize. NTM combines two addressing types: **content-based** — find memory row that looks most like query vector; sound familiar? It is attention — and **location-based** — shift focus left or right from last read, like moving read head along tape. Combination lets network do things like "find row containing X, then read next three rows in order." Very close to how traditional computer traverses data structure.

Results were striking. NTMs learned sequence copying, list sorting, and associative recall — all from input-output examples, with no explicit programming for those tasks. Network discovered algorithm itself and used memory as scratch space.

In 2016, same team released **Differentiable Neural Computer (DNC)**, improved version. DNC added **usage tracking** — which memory slots are used or free — **temporal links** — order of writes, so sequences can be replayed — and **dynamic memory allocation**. It answered questions about family trees and navigated London Underground map by storing facts in memory and reasoning over them.

Limitation: NTMs and DNCs are hard to train. Soft addressing over large memories creates noisy optimization landscapes full of plateaus. They never scaled to sizes where transformers thrive. But intellectual contribution is deep: memory and computation *can* be separated in neural network, and boundary between "learned program" and "neural network" is blurrier than people thought.

## The Differentiable Everything Insight

NTM trick — making memory operations differentiable so gradient descent can train them — is one case of bigger idea: **differentiable programming**.

Core insight: traditional programming writes explicit instructions — if-else, loops, array indexing. Traditional deep learning stacks layers and trains weights. Differentiable programming asks: what if whole program — control flow, memory access, data structures — were built from differentiable operations? Then you could train *whole program* end-to-end with gradient descent.

NTM external memory is differentiable data structure. Attention is differentiable dictionary lookup. Softmax router in Mixture of Experts, which comes next, is differentiable if-else. Positional encodings are differentiable representations of sequence position. Much of modern transformer is differentiable replacement for hard-coded algorithmic steps.

Yann LeCun called deep learning "a subset of differentiable programming" in 2018. Good call. Field trajectory is not only more layers or more data, though both help. Trajectory is making more of computational pipeline differentiable so optimizer can tune all of it.

**Neural ODEs** (Chen et al., 2018) made network depth differentiable — instead of discrete layers, hidden state evolves under learned differential equation, and you can choose how many "layers" to use at inference time. **Differentiable rendering** lets you train 3D scene representations from 2D images by making rendering pipeline differentiable. **Differentiable sorting** lets you include sorting operations in neural network and backpropagate through them.

Favorite part of differentiable programming: outside high-level explanations like this, nobody fully knows limits. Can whole database engine be differentiable? Compiler? Unknown. Each year, boundary moves.

## Not Every Expert Needs to Show Up — Mixture of Experts

Back to transformers and practical problem. You want bigger model because bigger models learn better representations. But bigger also means slower — more parameters evaluated on every forward pass. Can huge model exist without paying full compute cost on every input?

Answer: **conditional computation**. Activate only model parts relevant to each input. Do not make every parameter work on every token. Let model choose, per token, which parameters to use.

Oldest version of this idea is **Mixture of Experts (MoE)**, from Jacobs et al. in 1991 — long before transformers. Concept: instead of one big neural network, use several smaller "expert" networks plus "gating" network that chooses which experts to consult for each input. Gating network reads input and produces weights: "For this input, Expert 2 gets 70% weight and Expert 5 gets 30%."

In transformer context, MoE layer usually replaces feed-forward network (FFN) in each transformer block. Instead of one FFN for every token, you have, say, 64 expert FFNs plus router. Router examines each token's hidden state and sends it to top-k experts, often k = 1 or k = 2. Experts process token, and outputs are combined using router weights.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Mixture of Experts layer. A token goes to a router that picks the top 2 of 8 expert FFNs, here E2 with weight 0.7 and E5 with weight 0.3. The output is 0.7 times E2 of h plus 0.3 times E5 of h; the other six experts do no work for this token."><title>Mixture of Experts layer. A token goes to a router that picks the top 2 of 8 expert FFNs, here E2 with weight 0.7 and E5 with weight 0.3. The output is 0.7 times E2 of h plus 0.3 times E5 of h; the other six experts do no work for this token.</title><desc>The router sends each token to only k experts and mixes their outputs by its weights, so most parameters stay idle for that token.</desc>
<defs><marker id="b1008fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1008fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="190" y="14" width="100" height="28" rx="4"/>
<text x="240" y="33" text-anchor="middle">token h</text>
<path class="la" d="M240,42 V64" marker-end="url(#b1008fa)"/>
<rect class="bxa" x="170" y="66" width="140" height="32" rx="5"/>
<text x="240" y="87" text-anchor="middle">router: top-2</text>
<rect class="bx dash" x="20" y="150" width="46" height="30" rx="4"/>
<text class="s m" x="43" y="170" text-anchor="middle">E1</text>
<rect class="bxa" x="74" y="150" width="46" height="30" rx="4"/>
<text class="s" x="97" y="170" text-anchor="middle">E2</text>
<rect class="bx dash" x="128" y="150" width="46" height="30" rx="4"/>
<text class="s m" x="151" y="170" text-anchor="middle">E3</text>
<rect class="bx dash" x="182" y="150" width="46" height="30" rx="4"/>
<text class="s m" x="205" y="170" text-anchor="middle">E4</text>
<rect class="bxa" x="236" y="150" width="46" height="30" rx="4"/>
<text class="s" x="259" y="170" text-anchor="middle">E5</text>
<rect class="bx dash" x="290" y="150" width="46" height="30" rx="4"/>
<text class="s m" x="313" y="170" text-anchor="middle">E6</text>
<rect class="bx dash" x="344" y="150" width="46" height="30" rx="4"/>
<text class="s m" x="367" y="170" text-anchor="middle">E7</text>
<rect class="bx dash" x="398" y="150" width="46" height="30" rx="4"/>
<text class="s m" x="421" y="170" text-anchor="middle">E8</text>
<path class="la" d="M238.1,98.7 L98.9,149.3" marker-end="url(#b1008fa)"/>
<text class="s ac" x="150" y="118" text-anchor="middle">0.7</text>
<path class="la" d="M240.7,99.9 L258.3,148.1" marker-end="url(#b1008fa)"/>
<text class="s ac" x="262" y="128">0.3</text>
<text class="s m" x="272" y="206">6 of 8 experts idle</text>
<path class="lo" d="M97,180 V246 H118" marker-end="url(#b1008fb)"/>
<path class="lo" d="M259,180 V230" marker-end="url(#b1008fb)"/>
<rect class="bxo" x="120" y="232" width="260" height="32" rx="5"/>
<text x="250" y="253" text-anchor="middle">y = 0.7·E2(h) + 0.3·E5(h)</text>
<text class="s m" x="240" y="290" text-anchor="middle">e.g. 400B total params, ~12B used per token</text>
</svg>
<figcaption>The router sends each token to only k experts and mixes their outputs by its weights, so most parameters stay idle for that token.</figcaption>
</figure>

Now interesting part. Model can have 400 billion total parameters spread across experts, but each token activates maybe 12 billion — only parameters inside assigned experts. Training touches all parameters because different tokens go to different experts. Inference stays fast because each token evaluates only tiny fraction of full model.

**GShard** (Lepikhin et al., 2020) was Google's framework for training huge MoE models across thousands of TPUs. Each expert lives on different device, and router decides which device receives each token. **Switch Transformer** (Fedus et al., 2021) simplified routing to top-1: each token goes to exactly one expert. Sounds restrictive, but made system much easier to scale and worked very well. Switch Transformers reached trillion-parameter scale with training costs similar to much smaller dense models.

**Mixtral** (Mistral, 2023) brought MoE to open-source world with 8 experts and 2 active per token, showing approach works at practical scales on accessible hardware. GPT-4 is widely believed, though not officially confirmed, to use MoE architecture. Same for Google's Gemini.

Hardest MoE problem is not architecture — it is **load balancing**. If router sends all tokens to Expert 1 and none to Expert 7, parameters sit idle on some experts and hot expert gets overloaded. Models use auxiliary losses that penalize uneven expert utilization — imbalance tax. Setting tax well is art. Too weak, experts collapse and one expert handles everything. Too strong, router makes random useless assignments to stay balanced.

No one fully knows why sparse routing works this well. Intuition says different experts specialize in different token types — some become "syntax experts," others handle "rare words," others specialize in "numbers." But when researchers inspect trained routers, specialization is often messier and less interpretable than story suggests. It works. Exact reason still under investigation.

## The Post-Attention Generation — RetNet and RWKV

Everything so far accepts one premise: attention — quadratic, every-token-looks-at-every-token mechanism — is right foundation for sequence modeling. Reformer tried to make attention cheaper. Flash Attention tried to make it faster on hardware. MoE tried to cut FFN cost. But attention stayed core.

What if attention is not answer?

RNN era had one beautiful property transformers threw away: **constant memory during inference**. LSTM processes sequence token by token and keeps fixed-size hidden state. Thousandth token costs same as first. Transformers must store and attend to whole KV cache, which grows with each new token. For long sequences and real-time applications, this hurts.

Two architectures — **RetNet** and **RWKV** — asked whether transformer-level quality can coexist with RNN-level efficiency. They attack from slightly different angles but share one insight: replace attention with mechanism that can be computed either in parallel, like attention for fast training, or recurrently, like RNN for efficient inference.

**Retentive Networks (RetNet)** (Sun et al., 2023) replace attention with **retention mechanism**. Key idea: exponentially decaying weighted sum over past tokens. At each position, model computes something like: output\_t = Σ (γ^(t-i)) · (query\_t · key\_i) · value\_i, where γ is decay factor between 0 and 1. Recent tokens contribute more; distant tokens fade exponentially.

Beautiful part of this formulation: it has **dual form**. You can write it as matrix multiplication — "parallel" form, like attention with triangular decay mask, great for GPU training — or as recurrence — "recurrent" form, great for inference, where fixed-size state updates token by token. Same math. Two implementations. Each fits its use case.

<figure class="dg">
<svg viewBox="0 0 480 302" role="img" aria-label="RetNet dual form. Parallel form: a 5 by 5 lower-triangular decay mask with 1 on the diagonal, gamma below it, then gamma squared, cubed and to the fourth. Recurrent form: a state S is multiplied by gamma and adds k transpose v at each step."><title>RetNet dual form. Parallel form: a 5 by 5 lower-triangular decay mask with 1 on the diagonal, gamma below it, then gamma squared, cubed and to the fourth. Recurrent form: a state S is multiplied by gamma and adds k transpose v at each step.</title><desc>Retention can run as one masked matrix product for training or as a decaying state updated token by token for inference.</desc>
<defs><marker id="b1008ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1008gb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="30" y="24">parallel (training)</text>
<text class="s m" x="30" y="44">mask D[t,i] = γ^(t−i)</text>
<text class="s m" x="52" y="91" text-anchor="end">t=1</text>
<rect class="bxa" x="60" y="70" width="32" height="32" rx="0"/>
<text class="s" x="76" y="91" text-anchor="middle">1</text>
<rect class="bx" x="92" y="70" width="32" height="32" rx="0"/>
<text class="s m" x="108" y="91" text-anchor="middle">0</text>
<rect class="bx" x="124" y="70" width="32" height="32" rx="0"/>
<text class="s m" x="140" y="91" text-anchor="middle">0</text>
<rect class="bx" x="156" y="70" width="32" height="32" rx="0"/>
<text class="s m" x="172" y="91" text-anchor="middle">0</text>
<rect class="bx" x="188" y="70" width="32" height="32" rx="0"/>
<text class="s m" x="204" y="91" text-anchor="middle">0</text>
<text class="s m" x="52" y="123" text-anchor="end">t=2</text>
<rect class="bxa" x="60" y="102" width="32" height="32" rx="0"/>
<text class="s" x="76" y="123" text-anchor="middle">γ</text>
<rect class="bxa" x="92" y="102" width="32" height="32" rx="0"/>
<text class="s" x="108" y="123" text-anchor="middle">1</text>
<rect class="bx" x="124" y="102" width="32" height="32" rx="0"/>
<text class="s m" x="140" y="123" text-anchor="middle">0</text>
<rect class="bx" x="156" y="102" width="32" height="32" rx="0"/>
<text class="s m" x="172" y="123" text-anchor="middle">0</text>
<rect class="bx" x="188" y="102" width="32" height="32" rx="0"/>
<text class="s m" x="204" y="123" text-anchor="middle">0</text>
<text class="s m" x="52" y="155" text-anchor="end">t=3</text>
<rect class="bxa" x="60" y="134" width="32" height="32" rx="0"/>
<text class="s" x="76" y="155" text-anchor="middle">γ²</text>
<rect class="bxa" x="92" y="134" width="32" height="32" rx="0"/>
<text class="s" x="108" y="155" text-anchor="middle">γ</text>
<rect class="bxa" x="124" y="134" width="32" height="32" rx="0"/>
<text class="s" x="140" y="155" text-anchor="middle">1</text>
<rect class="bx" x="156" y="134" width="32" height="32" rx="0"/>
<text class="s m" x="172" y="155" text-anchor="middle">0</text>
<rect class="bx" x="188" y="134" width="32" height="32" rx="0"/>
<text class="s m" x="204" y="155" text-anchor="middle">0</text>
<text class="s m" x="52" y="187" text-anchor="end">t=4</text>
<rect class="bxa" x="60" y="166" width="32" height="32" rx="0"/>
<text class="s" x="76" y="187" text-anchor="middle">γ³</text>
<rect class="bxa" x="92" y="166" width="32" height="32" rx="0"/>
<text class="s" x="108" y="187" text-anchor="middle">γ²</text>
<rect class="bxa" x="124" y="166" width="32" height="32" rx="0"/>
<text class="s" x="140" y="187" text-anchor="middle">γ</text>
<rect class="bxa" x="156" y="166" width="32" height="32" rx="0"/>
<text class="s" x="172" y="187" text-anchor="middle">1</text>
<rect class="bx" x="188" y="166" width="32" height="32" rx="0"/>
<text class="s m" x="204" y="187" text-anchor="middle">0</text>
<text class="s m" x="52" y="219" text-anchor="end">t=5</text>
<rect class="bxa" x="60" y="198" width="32" height="32" rx="0"/>
<text class="s" x="76" y="219" text-anchor="middle">γ⁴</text>
<rect class="bxa" x="92" y="198" width="32" height="32" rx="0"/>
<text class="s" x="108" y="219" text-anchor="middle">γ³</text>
<rect class="bxa" x="124" y="198" width="32" height="32" rx="0"/>
<text class="s" x="140" y="219" text-anchor="middle">γ²</text>
<rect class="bxa" x="156" y="198" width="32" height="32" rx="0"/>
<text class="s" x="172" y="219" text-anchor="middle">γ</text>
<rect class="bxa" x="188" y="198" width="32" height="32" rx="0"/>
<text class="s" x="204" y="219" text-anchor="middle">1</text>
<text class="s m" x="140" y="250" text-anchor="middle">query t × key i</text>
<text class="h" x="260" y="24">recurrent (inference)</text>
<text class="s m" x="260" y="44">one fixed-size state S</text>
<rect class="bxo" x="280" y="70" width="80" height="32" rx="5"/>
<text x="320" y="91" text-anchor="middle">S_1</text>
<path class="la" d="M420,86 H362" marker-end="url(#b1008ga)"/>
<text class="s" x="424" y="90">k1ᵀv1</text>
<path class="ln" d="M320,102 V134" marker-end="url(#b1008gb)"/>
<text class="s" x="312" y="122" text-anchor="end">×γ</text>
<rect class="bxo" x="280" y="136" width="80" height="32" rx="5"/>
<text x="320" y="157" text-anchor="middle">S_2</text>
<path class="la" d="M420,152 H362" marker-end="url(#b1008ga)"/>
<text class="s" x="424" y="156">k2ᵀv2</text>
<path class="ln" d="M320,168 V200" marker-end="url(#b1008gb)"/>
<text class="s" x="312" y="188" text-anchor="end">×γ</text>
<rect class="bxo" x="280" y="202" width="80" height="32" rx="5"/>
<text x="320" y="223" text-anchor="middle">S_3</text>
<path class="la" d="M420,218 H362" marker-end="url(#b1008ga)"/>
<text class="s" x="424" y="222">k3ᵀv3</text>
<text class="s ac" x="240" y="272" text-anchor="middle">S_t = γ·S_(t−1) + k_tᵀ·v_t,  o_t = q_t·S_t</text>
<text class="s ok" x="240" y="292" text-anchor="middle">both forms give the same outputs</text>
</svg>
<figcaption>Retention can run as one masked matrix product for training or as a decaying state updated token by token for inference.</figcaption>
</figure>

Decay factor γ acts like knob for memory horizon. Different attention heads can use different decay rates — some heads with high γ remember far back, others with low γ focus on recent context. Reminiscent of Clockwork RNNs, where groups updated at different rates, but derived from different mathematical starting point.

**RWKV** (Peng et al., 2023) takes more radical path. Name comes from key parameter matrices: R (receptance), W (weight), K (key), V (value). RWKV replaces attention with mechanism based on **token-shift mixing** and **channel-wise weighted sums**. Each token representation is learned mix of its own embedding and previous token's embedding — "token shift" — followed by recurrent update that looks like weighted moving average.

RWKV recurrence is per-channel: each hidden-state dimension updates independently. No matrix multiply in recurrent step — each channel decays and accumulates on its own. Per-step cost becomes O(d) instead of O(d²), where d is hidden dimension. Stacking multiple RWKV layers provides cross-channel mixing that recurrence alone lacks.

I still build intuition for when these alternatives truly beat transformers and when they trade expressiveness for speed. Empirical results look promising: RWKV models up to 14 billion parameters have been trained and show competitive perplexity with similar-size transformers, at fraction of inference cost for long sequences. RetNet claims "impossible triangle" of parallel training, efficient inference, and strong performance. But "competitive with transformers" keeps moving, and transformers keep improving too.

Most exciting part of RetNet and RWKV is not whether they beat transformers. They forced field to state clearly what attention actually gives — and what it costs. If exponential decay and channel-wise recurrences can approach attention-level performance, maybe quadratic all-pairs comparison does less work than assumed. Or maybe value of attention sits in few important interactions, and well-designed decay can approximate those at fraction of price. Either way, understanding of *why* transformers work is sharper because of these alternatives.

## Recall
1. What is context fragmentation, and how does Transformer-XL fix it?
2. What does XLNet change to get bidirectional context without [MASK]?
3. How does Reformer reduce attention cost, and why did it lose to FlashAttention?
4. How does a Neural Turing Machine make memory access differentiable?
5. What is the hardest practical problem in Mixture of Experts?

<details><summary>Answers</summary>

1. When a long text is cut into segments processed alone, later segments know nothing of earlier ones. Transformer-XL caches the previous segment's hidden states and uses relative positional encoding.
2. It trains on random prediction (factorization) orders while the input order stays the same. Two-stream self-attention stops the model from seeing the token it must predict.
3. LSH puts similar queries and keys in the same bucket and attends only within buckets, about O(n log n). Its constant factors were large; FlashAttention gives exact attention faster.
4. Soft addressing: the controller outputs a weight vector over all memory slots, and a read is the weighted sum r = Σ wᵢ · Mᵢ.
5. Load balancing. An auxiliary loss penalizes uneven expert use; too weak and one expert handles everything, too strong and the router makes random assignments.

</details>

## Related on BackpropBytes
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [Big-O, Big-Theta, Big-Omega notation](../learn/37-big-o-big-theta-big-omega-notation.html)
- [056 — The GPU: A Factory Floor, Not an Office](../topics/056-the-gpu-a-factory-floor-not-an-office.html)
- [09 Large Language Models](../parts/09-large-language-models.html)

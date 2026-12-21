# Self-Attention & the Transformer

*Q/K/V · Multi-head · Positional encoding · The architecture that changed ML*

## Idea
Self-attention lets every word look at every other word in one step, so there is no long chain to forget through. This section builds the Transformer piece by piece: Q/K/V, scaling, multi-head, positions, residual stream, norm, FFN, masks and the full stack.

## Picture
```mermaid
flowchart TD
    accTitle: Self-Attention & the Transformer
    accDescr: Flowchart: Token embedding + position signal; Q = X WQ, K = X WK, V = X WV; Scores = Q times K transpose, divided by sqrt(d_k); Softmax per row (causal mask in decoder); Weights ...
  A["Token embedding + position signal"] --> B["Q = X WQ, K = X WK, V = X WV"]
  B --> C["Scores = Q times K transpose, divided by sqrt(d_k)"]
  C --> D["Softmax per row (causal mask in decoder)"]
  D --> E["Weights times V"]
  E --> F["Multi-head: concat heads, times WO"]
  F --> G["Residual add, Pre-Norm"]
  G --> H["Position-wise FFN"]
  H --> I["Stack N blocks"]
  I --> J["Encoder-only, decoder-only, or both"]
```

Transformer = architecture behind GPT, BERT, LLaMA, Claude. Using transformers easy; building one from scratch, tracing numbers through attention by hand — that's where understanding lives. This section does that trace.

Introduced 2017 by Vaswani et al. — "Attention Is All You Need." Designed for sequence transduction: converting one symbol sequence into another (English → German). Within two years dominated machine translation, language modeling, speech recognition, computer vision. GPT, BERT, LLaMA, Claude — all Transformers or close descendants.

## Why a Sequence Needs to Talk to Itself

Concrete problem. Building small translation system. Input: English sentence "The cat sat on the mat because it was tired." Goal: translate to Spanish.

When model reaches "it," must figure out what "it" refers to. Cat? Mat? Act of sitting? In Spanish, pronoun must agree in gender with referent — *él* for cat (masculine), *ella* for mat (feminine). Wrong choice = grammatically broken translation.

In RNN, information about "cat" must survive chain of hidden states — one hop per word — decaying through "sat," "on," "the," "mat," "because." By time RNN reaches "it," signal from "cat" six words back is faint. Signal from "mat," two words back, stronger. Model picks "mat" not because semantically correct, but because closer. Architecture failure, not learning failure.

**Self-attention** — different approach. Every word directly looks at every other word, all at once. When processing "it," model computes relevance score between "it" and every other word — "cat," "mat," "sat," all of them — single operation. Good learned weights → "cat" gets high relevance score → "it" absorbs information from "cat" directly. One hop. No chain. No decay.

Core idea: replace sequential chain with fully-connected graph where every word attends to every other word in one step. Rest of section makes this precise and practical.

<figure class="dg">
<svg viewBox="0 0 480 275" role="img" aria-label="Top: an RNN passes information from cat to it through six hops. Bottom: in self-attention, it links to every word directly, with a strong link to cat."><title>Top: an RNN passes information from cat to it through six hops. Bottom: in self-attention, it links to every word directly, with a strong link to cat.</title><desc>In an RNN, "cat" reaches "it" only through six fading hops; self-attention links "it" to every word in one step.</desc>
<defs><marker id="b1003aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1003ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">RNN: a chain, one hop per word</text>
<rect class="bxa" x="20" y="36" width="40" height="26" rx="4"/><text class="s" x="40" y="54" text-anchor="middle">cat</text>
<rect class="bx" x="76" y="36" width="40" height="26" rx="4"/><text class="s" x="96" y="54" text-anchor="middle">sat</text>
<rect class="bx" x="132" y="36" width="32" height="26" rx="4"/><text class="s" x="148" y="54" text-anchor="middle">on</text>
<rect class="bx" x="180" y="36" width="40" height="26" rx="4"/><text class="s" x="200" y="54" text-anchor="middle">the</text>
<rect class="bx" x="236" y="36" width="40" height="26" rx="4"/><text class="s" x="256" y="54" text-anchor="middle">mat</text>
<rect class="bx" x="292" y="36" width="58" height="26" rx="4"/><text class="s" x="321" y="54" text-anchor="middle">because</text>
<rect class="bxa" x="366" y="36" width="32" height="26" rx="4"/><text class="s" x="382" y="54" text-anchor="middle">it</text>
<path class="lw" d="M60,49 H74" marker-end="url(#b1003aa)"/>
<path class="lw" d="M116,49 H130" marker-end="url(#b1003aa)"/>
<path class="lw" d="M164,49 H178" marker-end="url(#b1003aa)"/>
<path class="lw" d="M220,49 H234" marker-end="url(#b1003aa)"/>
<path class="lw" d="M276,49 H290" marker-end="url(#b1003aa)"/>
<path class="lw" d="M350,49 H364" marker-end="url(#b1003aa)"/>
<text class="s wa" x="20" y="84">cat → it: 6 hops, the signal fades each hop</text>
<line class="gr" x1="20" y1="98" x2="460" y2="98"/>
<text class="h" x="20" y="122">Self-attention: one hop to any word</text>
<rect class="bxa" x="20" y="134" width="40" height="26" rx="4"/><text class="s" x="40" y="152" text-anchor="middle">cat</text>
<rect class="bx" x="76" y="134" width="40" height="26" rx="4"/><text class="s" x="96" y="152" text-anchor="middle">sat</text>
<rect class="bx" x="132" y="134" width="32" height="26" rx="4"/><text class="s" x="148" y="152" text-anchor="middle">on</text>
<rect class="bx" x="180" y="134" width="40" height="26" rx="4"/><text class="s" x="200" y="152" text-anchor="middle">the</text>
<rect class="bx" x="236" y="134" width="40" height="26" rx="4"/><text class="s" x="256" y="152" text-anchor="middle">mat</text>
<rect class="bx" x="292" y="134" width="58" height="26" rx="4"/><text class="s" x="321" y="152" text-anchor="middle">because</text>
<rect class="bxa" x="366" y="134" width="32" height="26" rx="4"/><text class="s" x="382" y="152" text-anchor="middle">it</text>
<path class="ln" d="M96,162 Q239,305 382,162"/>
<path class="ln" d="M148,162 Q265,279 382,162"/>
<path class="ln" d="M200,162 Q291,253 382,162"/>
<path class="ln" d="M256,162 Q319,225 382,162"/>
<path class="ln" d="M321,162 Q351.5,192.5 382,162"/>
<path class="la" d="M40,162 Q211,333 380,164" marker-end="url(#b1003ab)"/>
<text class="s ac" x="20" y="262">"it" reads "cat" directly: high score</text>
</svg>
<figcaption>In an RNN, "cat" reaches "it" only through six fading hops; self-attention links "it" to every word in one step.</figcaption>
</figure>

## The Filing Cabinet: Query, Key, and Value from First Principles

Physical analogy for attention mechanism — will reference throughout this section.

Room full of filing cabinets. Each drawer has label — "Animals," "Actions," "Locations." Inside: actual documents, data, context. You walk in holding question on slip of paper: "What creature is being discussed?"

Compare question against every drawer label. "Animals" — strong match, pull open. "Locations" — weak match, peek inside. "Weather" — no match, skip. Take weighted mix of contents: mostly from "Animals" drawer, little from "Locations," nothing from "Weather."

In self-attention, every word plays all three roles simultaneously. Every word is drawer with label and contents. Every word also person walking through room with question.

Question = **Query (Q)**. Drawer label = **Key (K)**. Contents inside = **Value (V)**.

Key insight: all three — Q, K, V — come from *same* input. Same word embedding transformed three different ways through three learned weight matrices. Each matrix creates different "view" of same word.

Concrete example with translation sentence. Each word starts as vector — an embedding. Word "cat" = some vector **x_cat**. Create three versions:

```text
q_cat = x_cat × W_Q    (the question "cat" asks of other words)
k_cat = x_cat × W_K    (what "cat" advertises about itself)
v_cat = x_cat × W_V    (what "cat" actually provides when attended to)
```

W\_Q, W\_K, W\_V = weight matrices learned during training. Backpropagation figures out what makes good question (W\_Q), useful label (W\_K), and worth passing along (W\_V). Entire attention mechanism = learned linear projections + dot product. No hand-crafted features. No special rules.

Common misconception: Q, K, V seem like three fundamentally different kinds of information. They're not — they're three *learned perspectives* on same input. Model decides through training what to ask, what to advertise, what to share. That's what makes it flexible.

## Scaled Dot-Product Attention — With Actual Numbers

Full attention equation fits on one line:

```text
Attention(Q, K, V) = softmax(Q K⊤ / √d_k) V
```

Four operations chained. Trace through with actual numbers. Three words — "The," "cat," "sat" — each 4-dimensional embedding. Small enough to work by hand.

Input matrix X: three rows (one per word), four columns (one per dimension):

```text
X = [[1.0, 0.0, 1.0, 0.0],    ← "The"
     [0.0, 2.0, 0.0, 2.0],    ← "cat"
     [1.0, 1.0, 1.0, 1.0]]    ← "sat"
```

Need three weight matrices W\_Q, W\_K, W\_V, each 4×4. Real model learns these. Here we pick specific values for clean math:

```python
import torch, math

X = torch.tensor([[1.,0.,1.,0.], [0.,2.,0.,2.], [1.,1.,1.,1.]])

W_Q = torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,1.],[1.,0.,0.,1.],[0.,1.,1.,0.]])
W_K = torch.tensor([[0.,1.,1.,0.],[1.,0.,0.,1.],[0.,1.,0.,1.],[1.,0.,1.,0.]])
W_V = torch.tensor([[1.,0.,0.,1.],[0.,1.,1.,0.],[1.,1.,0.,0.],[0.,0.,1.,1.]])

Q = X @ W_Q   # each word's "question"
K = X @ W_K   # each word's "label"
V = X @ W_V   # each word's "contents"
```

After matrix multiplications:

```text
Q = [[2, 0, 1, 1],    ← "The" is asking this question
     [0, 4, 2, 2],    ← "cat" is asking this question
     [2, 2, 2, 2]]    ← "sat" is asking this question

K = [[0, 2, 1, 1],    ← "The" advertises this
     [4, 0, 2, 2],    ← "cat" advertises this
     [2, 2, 2, 2]]    ← "sat" advertises this

V = [[2, 1, 0, 1],    ← "The" will provide this
     [0, 2, 4, 2],    ← "cat" will provide this
     [2, 2, 2, 2]]    ← "sat" will provide this
```

First real operation: Q × K⊤. Gives 3×3 matrix where entry (i, j) = dot product of word i's query with word j's key. Large value means "word i looking for something word j has."

```text
scores = Q @ K.T

scores = [[ 2, 12,  8],    ← "The"'s question matched strongly with "cat" (12)
          [12,  8, 16],    ← "cat"'s question matched most strongly with "sat" (16)
          [ 8, 16, 16]]    ← "sat"'s question matched very strongly with "cat" and "sat"
```

Every word compared against every other. Full pairwise comparison — three words = nine scores. 1,000-word document = one million scores. 100,000-token context = ten billion. Both power and cost of self-attention.

Can't feed raw scores into softmax yet. Numbers too large. Here's why that matters.

## Why We Divide by √d\_k

This scaling factor isn't minor detail. Difference between model that learns and model that's frozen.

Problem: dot product magnitude depends on vector dimensionality. Q and K elements drawn from standard normal (mean 0, variance 1) → dot product of two d\_k-dimensional vectors has variance d\_k. Not 1. d\_k.

Concrete: d\_k = 4 (toy example), standard deviation = √4 = 2. Scores range 2–16, manageable. Now d\_k = 64 (typical real model), standard deviation = √64 = 8. Scores might range -20 to +25.

Feed those into softmax:

```text
softmax([20, 1, -15]) ≈ [1.000, 0.000, 0.000]
```

One score dominates completely. Softmax *saturated* — all probability mass on single position. Every other position gets zero weight. Gradient of softmax at these extremes vanishingly small. Model can't learn to redistribute attention. Stuck in whatever pattern it fell into early in training.

Dividing by √d\_k rescales variance back to ~1, regardless of dimension:

```text
Variance of raw dot product:    d_k
Variance after dividing by √d_k: d_k / d_k = 1
```

Now softmax operates in healthy region — multiple positions share attention, gradients flow. With our example:

```text
scaled_scores = scores / √4 = scores / 2

scaled_scores = [[1.0, 6.0, 4.0],
                 [6.0, 4.0, 8.0],
                 [4.0, 8.0, 8.0]]
```

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Score grid Q times K transpose for The, cat, sat: 2, 12, 8; 12, 8, 16; 8, 16, 16. Divided by square root of 4 it becomes 1, 6, 4; 6, 4, 8; 4, 8, 8."><title>Score grid Q times K transpose for The, cat, sat: 2, 12, 8; 12, 8, 16; 8, 16, 16. Divided by square root of 4 it becomes 1, 6, 4; 6, 4, 8; 4, 8, 8.</title><desc>Every word scores every other word; dividing by √d_k = 2 halves all nine scores before softmax.</desc>
<defs><marker id="b1003ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="62" y="82" text-anchor="end">The</text>
<text class="s" x="62" y="116" text-anchor="end">cat</text>
<text class="s" x="62" y="150" text-anchor="end">sat</text>
<text class="h" x="136" y="24" text-anchor="middle">Q·Kᵀ</text>
<text class="s m" x="92" y="52" text-anchor="middle">The</text>
<text class="s m" x="136" y="52" text-anchor="middle">cat</text>
<text class="s m" x="180" y="52" text-anchor="middle">sat</text>
<rect class="fa" x="70" y="60" width="44" height="34" opacity="0.12"/><rect class="gr" x="70" y="60" width="44" height="34"/>
<text class="mono" x="92" y="82" text-anchor="middle">2</text>
<rect class="fa" x="114" y="60" width="44" height="34" opacity="0.43"/><rect class="gr" x="114" y="60" width="44" height="34"/>
<text class="mono" x="136" y="82" text-anchor="middle">12</text>
<rect class="fa" x="158" y="60" width="44" height="34" opacity="0.31"/><rect class="gr" x="158" y="60" width="44" height="34"/>
<text class="mono" x="180" y="82" text-anchor="middle">8</text>
<rect class="fa" x="70" y="94" width="44" height="34" opacity="0.18"/><rect class="gr" x="70" y="94" width="44" height="34"/>
<text class="mono" x="92" y="116" text-anchor="middle">12</text>
<rect class="fa" x="114" y="94" width="44" height="34" opacity="0.31"/><rect class="gr" x="114" y="94" width="44" height="34"/>
<text class="mono" x="136" y="116" text-anchor="middle">8</text>
<rect class="fa" x="158" y="94" width="44" height="34" opacity="0.31"/><rect class="gr" x="158" y="94" width="44" height="34"/>
<text class="mono" x="180" y="116" text-anchor="middle">16</text>
<rect class="fa" x="70" y="128" width="44" height="34" opacity="0.31"/><rect class="gr" x="70" y="128" width="44" height="34"/>
<text class="mono" x="92" y="150" text-anchor="middle">8</text>
<rect class="fa" x="114" y="128" width="44" height="34" opacity="0.56"/><rect class="gr" x="114" y="128" width="44" height="34"/>
<text class="mono" x="136" y="150" text-anchor="middle">16</text>
<rect class="fa" x="158" y="128" width="44" height="34" opacity="0.56"/><rect class="gr" x="158" y="128" width="44" height="34"/>
<text class="mono" x="180" y="150" text-anchor="middle">16</text>
<text class="h" x="386" y="24" text-anchor="middle">÷ √4</text>
<text class="s m" x="342" y="52" text-anchor="middle">The</text>
<text class="s m" x="386" y="52" text-anchor="middle">cat</text>
<text class="s m" x="430" y="52" text-anchor="middle">sat</text>
<rect class="fa" x="320" y="60" width="44" height="34" opacity="0.12"/><rect class="gr" x="320" y="60" width="44" height="34"/>
<text class="mono" x="342" y="82" text-anchor="middle">1</text>
<rect class="fa" x="364" y="60" width="44" height="34" opacity="0.43"/><rect class="gr" x="364" y="60" width="44" height="34"/>
<text class="mono" x="386" y="82" text-anchor="middle">6</text>
<rect class="fa" x="408" y="60" width="44" height="34" opacity="0.31"/><rect class="gr" x="408" y="60" width="44" height="34"/>
<text class="mono" x="430" y="82" text-anchor="middle">4</text>
<rect class="fa" x="320" y="94" width="44" height="34" opacity="0.18"/><rect class="gr" x="320" y="94" width="44" height="34"/>
<text class="mono" x="342" y="116" text-anchor="middle">6</text>
<rect class="fa" x="364" y="94" width="44" height="34" opacity="0.31"/><rect class="gr" x="364" y="94" width="44" height="34"/>
<text class="mono" x="386" y="116" text-anchor="middle">4</text>
<rect class="fa" x="408" y="94" width="44" height="34" opacity="0.31"/><rect class="gr" x="408" y="94" width="44" height="34"/>
<text class="mono" x="430" y="116" text-anchor="middle">8</text>
<rect class="fa" x="320" y="128" width="44" height="34" opacity="0.31"/><rect class="gr" x="320" y="128" width="44" height="34"/>
<text class="mono" x="342" y="150" text-anchor="middle">4</text>
<rect class="fa" x="364" y="128" width="44" height="34" opacity="0.56"/><rect class="gr" x="364" y="128" width="44" height="34"/>
<text class="mono" x="386" y="150" text-anchor="middle">8</text>
<rect class="fa" x="408" y="128" width="44" height="34" opacity="0.56"/><rect class="gr" x="408" y="128" width="44" height="34"/>
<text class="mono" x="430" y="150" text-anchor="middle">8</text>
<path class="ln" d="M210,111 H310" marker-end="url(#b1003ba)"/>
<text class="s" x="260" y="103" text-anchor="middle">÷ 2</text>
<text class="s m" x="240" y="186" text-anchor="middle">row = word asking (query), column = word asked (key)</text>
<text class="s m" x="240" y="206" text-anchor="middle">3 words → 9 scores; 1,000 words → 1,000,000</text>
</svg>
<figcaption>Every word scores every other word; dividing by √d_k = 2 halves all nine scores before softmax.</figcaption>
</figure>

Apply softmax row by row. Each row becomes probability distribution summing to 1:

```text
weights = softmax(scaled_scores, dim=-1)

weights ≈ [[0.006, 0.876, 0.118],    ← "The" puts 88% on "cat," 12% on "sat"
           [0.117, 0.016, 0.867],    ← "cat" puts 87% on "sat," 12% on "The"
           [0.009, 0.496, 0.496]]    ← "sat" splits evenly between "cat" and itself
```

Without scaling, "The"'s raw scores [2, 12, 8] softmax to ~[0.00005, 0.982, 0.018] — nearly 100% on "cat." With scaling, "sat" gets meaningful 12% weight. Gradient now flows to that position too, model learns finer-grained attention patterns.

<figure class="dg">
<svg viewBox="0 0 480 235" role="img" aria-label="Weights for the word The. Raw scores give about 0, 0.98, 0.02. Scaled scores give 0.006, 0.88, 0.12."><title>Weights for the word The. Raw scores give about 0, 0.98, 0.02. Scaled scores give 0.006, 0.88, 0.12.</title><desc>Without scaling, almost all weight goes to "cat"; after dividing by √d_k, "sat" keeps a real share and still gets gradient.</desc>
<text class="h" x="120" y="24" text-anchor="middle">raw scores</text>
<text class="h" x="360" y="24" text-anchor="middle">÷ √d_k first</text>
<text class="mono s m" x="120" y="44" text-anchor="middle">softmax([2, 12, 8])</text>
<text class="mono s m" x="360" y="44" text-anchor="middle">softmax([1, 6, 4])</text>
<line class="ln" x1="40" y1="180" x2="200" y2="180"/>
<line class="ln" x1="280" y1="180" x2="440" y2="180"/>
<line class="gr" x1="240" y1="20" x2="240" y2="230"/>
<rect class="bxw" x="55" y="178.5" width="30" height="1.5"/>
<text class="s" x="70" y="172.5" text-anchor="middle">≈0</text>
<text class="s m" x="70" y="198" text-anchor="middle">The</text>
<rect class="bxw" x="105" y="76.9" width="30" height="103.1"/>
<text class="s" x="120" y="70.9" text-anchor="middle">0.98</text>
<text class="s m" x="120" y="198" text-anchor="middle">cat</text>
<rect class="bxw" x="155" y="178.1" width="30" height="1.9"/>
<text class="s" x="170" y="172.1" text-anchor="middle">0.02</text>
<text class="s m" x="170" y="198" text-anchor="middle">sat</text>
<rect class="bxo" x="295" y="178.5" width="30" height="1.5"/>
<text class="s" x="310" y="172.5" text-anchor="middle">0.006</text>
<text class="s m" x="310" y="198" text-anchor="middle">The</text>
<rect class="bxo" x="345" y="88.0" width="30" height="92.0"/>
<text class="s" x="360" y="82.0" text-anchor="middle">0.88</text>
<text class="s m" x="360" y="198" text-anchor="middle">cat</text>
<rect class="bxo" x="395" y="167.5" width="30" height="12.5"/>
<text class="s" x="410" y="161.5" text-anchor="middle">0.12</text>
<text class="s m" x="410" y="198" text-anchor="middle">sat</text>
<text class="s wa" x="120" y="222" text-anchor="middle">saturated: tiny gradients</text>
<text class="s ok" x="360" y="222" text-anchor="middle">sat keeps real weight</text>
</svg>
<figcaption>Without scaling, almost all weight goes to "cat"; after dividing by √d_k, "sat" keeps a real share and still gets gradient.</figcaption>
</figure>

In real models with d\_k = 64 or 128, effect without scaling is catastrophic. Vaswani et al.: "For large values of d\_k, dot products grow large in magnitude, pushing softmax into regions where it has extremely small gradients."

Last operation: multiply attention weights by V. Each output row = weighted blend of all value vectors:

```text
output = weights @ V

"The" ≈ 0.006·[2,1,0,1] + 0.876·[0,2,4,2] + 0.118·[2,2,2,2]
       ≈ [0.25, 1.99, 3.74, 1.99]

"cat" ≈ 0.117·[2,1,0,1] + 0.016·[0,2,4,2] + 0.867·[2,2,2,2]
       ≈ [1.97, 1.88, 1.80, 1.88]

"sat" ≈ [1.01, 1.99, 2.97, 1.99]
```

"The" started as [1, 0, 1, 0], ended up ~[0.25, 1.99, 3.74, 1.99]. Absorbed information heavily from "cat" — 88% of "cat"'s value vector blended in. Output for "The" no longer about "The" alone. It's **context-aware representation** — blend of entire sentence, weighted by relevance.

That's self-attention. Filing cabinet analogy holds: "The" walked through room, compared question against every drawer label, pulled out weighted mix of contents.

## Multi-Head Attention: Looking in Many Directions at Once

Limitation: single attention computation produces one set of weights — one probability distribution per word. Each word can express only one relevance pattern at a time.

Consider "The cat sat on the mat because it was tired." Processing "it" — model needs several things simultaneously. **Coreference** — "it" refers to "cat." **Syntactic structure** — "it" is subject of "was." **Semantic role** — "tired" predicates about "it." One softmax distribution capturing all relationships = asking one person to look left, right, and behind simultaneously.

**Multi-head attention** solves this — multiple attention operations in parallel, each with own W\_Q, W\_K, W\_V. Each parallel computation = **head**. Each head develops own notion of good question, good label, good response.

Mechanics: instead of one attention with d\_model = 512, split into h = 8 heads, each on d\_k = 512/8 = 64 dimensions. Each head has own projection matrices, runs own attention, produces own output. All head outputs concatenated back to 512-dim vector, multiplied by final weight matrix W\_O.

```text
MultiHead(Q, K, V) = Concat(head₁, head₂, ..., headₕ) × W_O

where headᵢ = Attention(X × Wᵢ_Q, X × Wᵢ_K, X × Wᵢ_V)
```

Filing cabinet analogy: single head = one person searching room with one question. Multi-head = eight people, each with different question. One asks coreference. Another syntactic role. Third asks positional proximity. Each returns findings, results combined.

Research confirms heads specialize. Clark et al. (2019) visualized BERT heads — specific heads consistently track subject-verb agreement, others track coreference chains, others attend to adjacent tokens for local syntax. Specialization is real and measurable.

Important: total compute cost of multi-head ≈ same as single-head with full d\_model dimensions. Not paying more — reorganizing same computation for more expressiveness. Each head works in 64-dim subspace instead of full 512. Eight heads at 64 dims = one head at 512, plus one extra W\_O multiplication. Free expressivity upgrade.

In practice, don't create eight separate weight matrices. Use one big (512, 512) projection, reshape and transpose to split into heads. Mathematically identical, much faster on GPU — one large matmul instead of eight small ones.

<figure class="dg">
<svg viewBox="0 0 480 295" role="img" aria-label="A 512-number query vector is cut into 8 slices of 64. Each slice goes to its own attention head. The 8 outputs are joined back to 512 and multiplied by W_O."><title>A 512-number query vector is cut into 8 slices of 64. Each slice goes to its own attention head. The 8 outputs are joined back to 512 and multiplied by W_O.</title><desc>One 512-wide projection is reshaped into 8 heads of 64; each head attends on its own slice, then the slices are joined and mixed by W_O.</desc>
<defs><marker id="b1003da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1003db" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1003dc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Multi-head: 512 = 8 heads × 64</text>
<rect class="bxa" x="20" y="36" width="40" height="24"/><text class="s" x="40" y="52" text-anchor="middle">64</text>
<path class="la" d="M40,60 V94" marker-end="url(#b1003db)"/>
<rect class="bx" x="23" y="96" width="34" height="34" rx="4"/><text x="40" y="118" text-anchor="middle">1</text>
<path class="ln" d="M40,130 V164" marker-end="url(#b1003da)"/>
<rect class="bxo" x="20" y="166" width="40" height="24"/><text class="s" x="40" y="182" text-anchor="middle">64</text>
<rect class="bxa" x="60" y="36" width="40" height="24"/><text class="s" x="80" y="52" text-anchor="middle">64</text>
<path class="la" d="M80,60 V94" marker-end="url(#b1003db)"/>
<rect class="bx" x="63" y="96" width="34" height="34" rx="4"/><text x="80" y="118" text-anchor="middle">2</text>
<path class="ln" d="M80,130 V164" marker-end="url(#b1003da)"/>
<rect class="bxo" x="60" y="166" width="40" height="24"/><text class="s" x="80" y="182" text-anchor="middle">64</text>
<rect class="bxa" x="100" y="36" width="40" height="24"/><text class="s" x="120" y="52" text-anchor="middle">64</text>
<path class="la" d="M120,60 V94" marker-end="url(#b1003db)"/>
<rect class="bx" x="103" y="96" width="34" height="34" rx="4"/><text x="120" y="118" text-anchor="middle">3</text>
<path class="ln" d="M120,130 V164" marker-end="url(#b1003da)"/>
<rect class="bxo" x="100" y="166" width="40" height="24"/><text class="s" x="120" y="182" text-anchor="middle">64</text>
<rect class="bxa" x="140" y="36" width="40" height="24"/><text class="s" x="160" y="52" text-anchor="middle">64</text>
<path class="la" d="M160,60 V94" marker-end="url(#b1003db)"/>
<rect class="bx" x="143" y="96" width="34" height="34" rx="4"/><text x="160" y="118" text-anchor="middle">4</text>
<path class="ln" d="M160,130 V164" marker-end="url(#b1003da)"/>
<rect class="bxo" x="140" y="166" width="40" height="24"/><text class="s" x="160" y="182" text-anchor="middle">64</text>
<rect class="bxa" x="180" y="36" width="40" height="24"/><text class="s" x="200" y="52" text-anchor="middle">64</text>
<path class="la" d="M200,60 V94" marker-end="url(#b1003db)"/>
<rect class="bx" x="183" y="96" width="34" height="34" rx="4"/><text x="200" y="118" text-anchor="middle">5</text>
<path class="ln" d="M200,130 V164" marker-end="url(#b1003da)"/>
<rect class="bxo" x="180" y="166" width="40" height="24"/><text class="s" x="200" y="182" text-anchor="middle">64</text>
<rect class="bxa" x="220" y="36" width="40" height="24"/><text class="s" x="240" y="52" text-anchor="middle">64</text>
<path class="la" d="M240,60 V94" marker-end="url(#b1003db)"/>
<rect class="bx" x="223" y="96" width="34" height="34" rx="4"/><text x="240" y="118" text-anchor="middle">6</text>
<path class="ln" d="M240,130 V164" marker-end="url(#b1003da)"/>
<rect class="bxo" x="220" y="166" width="40" height="24"/><text class="s" x="240" y="182" text-anchor="middle">64</text>
<rect class="bxa" x="260" y="36" width="40" height="24"/><text class="s" x="280" y="52" text-anchor="middle">64</text>
<path class="la" d="M280,60 V94" marker-end="url(#b1003db)"/>
<rect class="bx" x="263" y="96" width="34" height="34" rx="4"/><text x="280" y="118" text-anchor="middle">7</text>
<path class="ln" d="M280,130 V164" marker-end="url(#b1003da)"/>
<rect class="bxo" x="260" y="166" width="40" height="24"/><text class="s" x="280" y="182" text-anchor="middle">64</text>
<rect class="bxa" x="300" y="36" width="40" height="24"/><text class="s" x="320" y="52" text-anchor="middle">64</text>
<path class="la" d="M320,60 V94" marker-end="url(#b1003db)"/>
<rect class="bx" x="303" y="96" width="34" height="34" rx="4"/><text x="320" y="118" text-anchor="middle">8</text>
<path class="ln" d="M320,130 V164" marker-end="url(#b1003da)"/>
<rect class="bxo" x="300" y="166" width="40" height="24"/><text class="s" x="320" y="182" text-anchor="middle">64</text>
<text class="mono s" x="352" y="53">(B,N,512)</text>
<text class="s m" x="352" y="104">each head:</text>
<text class="s m" x="352" y="120">attention on</text>
<text class="s m" x="352" y="136">64 dims</text>
<text class="mono s" x="352" y="156">(B,8,N,64)</text>
<text class="s m" x="352" y="176">concat back</text>
<text class="mono s" x="352" y="192">(B,N,512)</text>
<path class="lo" d="M180,190 V218" marker-end="url(#b1003dc)"/>
<rect class="bxo" x="110" y="220" width="140" height="32" rx="5"/><text x="180" y="241" text-anchor="middle">× W_O</text>
<path class="lo" d="M250,236 H290" marker-end="url(#b1003dc)"/>
<text class="mono s" x="296" y="240">(B,N,512) out</text>
<text class="s m" x="20" y="282">8 heads × 64 dims ≈ cost of one 512-dim head</text>
</svg>
<figcaption>One 512-wide projection is reshaped into 8 heads of 64; each head attends on its own slice, then the slices are joined and mixed by W_O.</figcaption>
</figure>

## The Order Problem: Positional Encoding

Powerful, but fatal flaw. Look at attention formula: softmax(QK⊤/√d\_k) V. Where does model know "cat" comes before "sat" which comes before "on"?

Nowhere.

Self-attention is **permutation-equivariant**. Shuffle input words → output words shuffle same way, attention weights unchanged. "Cat sat mat" and "mat cat sat" produce identical attention patterns. For language where word order is everything — "dog bites man" vs "man bites dog" — this is disaster.

Fix: inject positional information into word embeddings before attention layers. Input becomes token\_embedding + positional\_encoding — every word carries signal about position in sequence.

Three approaches emerged, each improving on last.

### Sinusoidal Positional Encoding

Original Transformer encoded each position using sine and cosine waves at different frequencies:

```text
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Each dimension oscillates at different frequency. First dimensions change rapidly — like seconds hand. Last dimensions change slowly — like hour hand. Together give every position unique "fingerprint" of wave values.

Why sines and cosines? Elegant property: for any fixed offset k, PE(pos + k) = linear function of PE(pos). Model can learn "word 3 positions to my left" via fixed linear combination of positional dimensions. Relative position encoded as rotation in sine/cosine space — foreshadowing RoPE.

Other advantage: formula works for any position, so model handles sequences longer than anything seen during training. No lookup table to overflow.

```python
import torch, math

def sinusoidal_pe(max_len, d_model):
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe

pe = sinusoidal_pe(100, 16)
# pe[0] and pe[1] have different patterns — every position is unique
# pe[50] - pe[49] ≈ pe[30] - pe[29] — the offset pattern is consistent
```

### Learned Positional Embeddings

BERT and GPT-2 — more direct approach: make positions trainable parameters. Embedding table with one row per position, backprop figures out what each position vector should be.

Works well — often slightly better than sinusoidal when training data plentiful (model learns useful patterns, not constrained to sine waves). Catch: can't extrapolate. Trained with max\_len = 512 → position 513 doesn't exist. Need retrain/fine-tune for longer sequences.

### RoPE — Rotary Position Embeddings

**Rotary Position Embeddings (RoPE)**, Su et al. 2021 — what most modern LLMs use: LLaMA, Mistral, Qwen.

Key insight: instead of *adding* position signal to embedding, RoPE *rotates* query and key vectors by angle depending on position. Dimension pairs treated as 2D coordinates, rotated by pos × θᵢ, where θᵢ varies across dimension pairs.

Complex number notation: treat each dimension pair as complex number z\_k, RoPE at position p computes z\_k' = z\_k · e^(iθ\_k·p). Rotation in complex plane.

Beauty shows in dot product. Attention score between positions m and n: rotation at m and conjugate rotation at n partially cancel, leaving factor e^(iθ\_k(m-n)). Result depends only on *relative distance* (m - n), not absolute positions. RoPE naturally encodes relative position without explicit computation.

Mathematical argument clean — dot product only sees difference in angles. RoPE extrapolates to longer sequences far better than learned embeddings. Default choice for building Transformers today.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Two examples on a circle. q is rotated by m times theta and k by n times theta. For m=3, n=1 and for m=7, n=5 the angle between them is the same 2 theta, so the score is the same."><title>Two examples on a circle. q is rotated by m times theta and k by n times theta. For m=3, n=1 and for m=7, n=5 the angle between them is the same 2 theta, so the score is the same.</title><desc>RoPE turns q and k by angles set by their positions, so their dot product sees only the gap m − n, not where the pair sits.</desc>
<defs><marker id="b1003ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1003eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">RoPE: rotate q and k by position</text>
<circle class="gr" cx="120" cy="150" r="78" fill="none"/>
<line class="gr" x1="36" y1="150" x2="204" y2="150"/>
<path class="la" d="M120,150 L159.0,82.5" marker-end="url(#b1003ea)"/>
<text class="s ac" x="166.0" y="74.3" text-anchor="start">q: 3θ</text>
<path class="ln" d="M120,150 L193.3,123.3" marker-end="url(#b1003eb)"/>
<text class="s" x="206.5" y="122.5" text-anchor="start">k: 1θ</text>
<path class="lo" d="M151.9,138.4 A34,34 0 0 0 137.0,120.6"/>
<text class="s ok" x="155.2" y="124.4" text-anchor="middle">2θ</text>
<text class="s" x="120" y="178" text-anchor="middle">m=3, n=1</text>
<circle class="gr" cx="360" cy="150" r="78" fill="none"/>
<line class="gr" x1="276" y1="150" x2="444" y2="150"/>
<path class="la" d="M360,150 L300.2,99.9" marker-end="url(#b1003ea)"/>
<text class="s ac" x="289.5" y="94.9" text-anchor="end">q: 7θ</text>
<path class="ln" d="M360,150 L346.5,73.2" marker-end="url(#b1003eb)"/>
<text class="s" x="344.0" y="63.4" text-anchor="middle">k: 5θ</text>
<path class="lo" d="M354.1,116.5 A34,34 0 0 0 334.0,128.1"/>
<text class="s ok" x="337.0" y="114.2" text-anchor="middle">2θ</text>
<text class="s" x="360" y="178" text-anchor="middle">m=7, n=5</text>
<line class="gr" x1="240" y1="40" x2="240" y2="232"/>
<text class="s ok" x="240" y="256" text-anchor="middle">same gap m − n = 2 → same angle → same q·k</text>
</svg>
<figcaption>RoPE turns q and k by angles set by their positions, so their dot product sees only the gap m − n, not where the pair sits.</figcaption>
</figure>

## The Residual Stream: How Information Flows Through a Transformer

Mental model that changes how to think about Transformers.

Picture river. Token embeddings enter at headwaters, flow downstream through every layer. This = **residual stream**. Each attention/FFN layer sits on riverbank — scoops out copy of water, processes it, pours result back in. River keeps flowing with original water plus whatever each layer added.

Mechanically = **residual connection**: output of each sub-layer is x + SubLayer(x), not SubLayer(x) alone. Sub-layer doesn't replace representation — adds correction, delta, on top. Original embedding travels through entire network untouched, each layer contributing refinement.

Why matters? Two reasons.

First: during backprop, gradient flows through two paths — through sub-layer (may shrink gradient) and directly through skip connection (preserves perfectly). Even if one tributary dries up, main channel keeps flowing. Why you can stack 96 layers (GPT-3) and still train. Without residual connections, gradients vanish, deep networks collapse.

Second: gives way to understand what each layer *does*. Attention layer reads from stream, identifies relevant info from other positions, writes update back. FFN reads from stream, processes each position independently, writes its update. Each layer = small contribution. Final output = sum of all contributions + original input. "Residual stream" interpretation from mechanistic interpretability community — deeply useful for understanding information flow.

River analogy continues. Now — what sits on the banks.

## Layer Normalization and the Pre-Norm Revolution

Stack many layers, each adding updates to residual stream → activation magnitudes drift (grow larger, oscillate wildly). Something must keep them in check. That's **layer normalization**.

Layer norm works per token independently. Takes d\_model-dimensional vector for single token, computes mean and variance across dimensions, normalizes to zero mean/unit variance. Then applies learned scale (γ) and shift (β) to restore useful scaling.

Unlike batch normalization (normalizes across batch), layer norm doesn't depend on other sentences in same batch. Stable for variable-length sequences and small batch sizes — regime Transformers operate in.

Detail that seems minor but changed Transformer development:

Original 2017 paper: normalization *after* residual addition:

```text
output = LayerNorm(x + SubLayer(x))          ← Post-Norm
```

Most modern models flip it — normalization *before* sub-layer:

```text
output = x + SubLayer(LayerNorm(x))          ← Pre-Norm
```

Pre-Norm: residual connection = clean identity shortcut, gradient flows without passing through normalization. Practical effect dramatic. Pre-Norm trains reliably without warmup tricks, even 100+ layers. Post-Norm notoriously finicky — skip warmup/initialization → NaN losses.

GPT-2, GPT-3, LLaMA — all use Pre-Norm. Original Post-Norm = historically important, but not what you'd choose today.

```python
import torch.nn as nn

class PreNormBlock(nn.Module):
    def __init__(self, d_model, sublayer):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.sublayer = sublayer

    def forward(self, x):
        return x + self.sublayer(self.norm(x))    # clean skip connection
```

Notice: x passes straight through addition untransformed. Normalization only affects what goes *into* sub-layer. Skip connection = unimpeded highway for information and gradients.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Post-Norm: x plus SubLayer of x, then LayerNorm on the main path. Pre-Norm: LayerNorm only on the branch into the SubLayer; the main path from x to the output is a clean identity."><title>Post-Norm: x plus SubLayer of x, then LayerNorm on the main path. Pre-Norm: LayerNorm only on the branch into the SubLayer; the main path from x to the output is a clean identity.</title><desc>Post-Norm puts LayerNorm on the main road; Pre-Norm moves it into the side branch, so x and its gradient pass straight through.</desc>
<defs><marker id="b1003fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1003fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1003fc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="gr" x1="240" y1="20" x2="240" y2="280"/>
<text x="80" y="268" text-anchor="middle">x</text>
<text x="80" y="30" text-anchor="middle">out</text>
<path class="ln" d="M80,254 V146" marker-end="url(#b1003fa)"/>
<path class="ln" d="M80,236 H160 V196" marker-end="url(#b1003fa)"/>
<rect class="bx" x="120" y="160" width="80" height="34" rx="5"/><text class="s" x="160" y="182" text-anchor="middle">SubLayer</text>
<path class="ln" d="M160,160 V130 H96" marker-end="url(#b1003fa)"/>
<circle class="bx" cx="80" cy="130" r="14"/><text x="80" y="135" text-anchor="middle">+</text>
<path class="lw" d="M80,116 V102" marker-end="url(#b1003fb)"/>
<rect class="bxw" x="50" y="70" width="60" height="30" rx="5"/><text x="80" y="90" text-anchor="middle">LN</text>
<path class="lw" d="M80,70 V40" marker-end="url(#b1003fb)"/>
<text class="s wa" x="118" y="90">LN on the</text>
<text class="s wa" x="118" y="106">main path</text>
<text class="h" x="120" y="298" text-anchor="middle">Post-Norm (2017)</text>
<text x="320" y="268" text-anchor="middle">x</text>
<text x="320" y="30" text-anchor="middle">out</text>
<path class="lo" d="M320,254 V116" marker-end="url(#b1003fc)"/>
<path class="ln" d="M320,236 H400 V222" marker-end="url(#b1003fa)"/>
<rect class="bxa" x="370" y="190" width="60" height="30" rx="5"/><text x="400" y="210" text-anchor="middle">LN</text>
<path class="ln" d="M400,190 V162" marker-end="url(#b1003fa)"/>
<rect class="bx" x="360" y="128" width="80" height="32" rx="5"/><text class="s" x="400" y="149" text-anchor="middle">SubLayer</text>
<path class="ln" d="M400,128 V100 H336" marker-end="url(#b1003fa)"/>
<circle class="bxo" cx="320" cy="100" r="14"/><text x="320" y="105" text-anchor="middle">+</text>
<path class="lo" d="M320,86 V40" marker-end="url(#b1003fc)"/>
<text class="s ok" x="312" y="176" text-anchor="end">identity</text>
<text class="s ok" x="312" y="192" text-anchor="end">skip</text>
<text class="h" x="360" y="298" text-anchor="middle">Pre-Norm (today)</text>
</svg>
<figcaption>Post-Norm puts LayerNorm on the main road; Pre-Norm moves it into the side branch, so x and its gradient pass straight through.</figcaption>
</figure>

## The Feed-Forward Network: Where Knowledge Lives

After attention gathers info from across sequence, each token's representation needs processing — transforming, combining, refining. Job of **position-wise feed-forward network (FFN)**.

"Position-wise" = same two-layer network applied independently to each token. No interaction between positions in FFN — that already happened in attention. FFN = per-token operation.

```text
FFN(x) = W₂ · activation(W₁ · x + b₁) + b₂
```

W₁ expands dimension — typically 4×. Original paper: d\_model = 512 → d\_ff = 2048. W₂ projects back to d\_model. Expansion creates high-dimensional space for complex feature combinations; contraction squeezes back down.

Filing cabinet analogy: attention layer = walking through room collecting documents from drawers. FFN = sitting at desk, *reading* them — synthesizing, cross-referencing, extracting useful parts.

Geva et al. (2021): FFN layers act as **key-value memories**. First linear layer (W₁) = set of "keys" (patterns network learned to recognize). Activation selects which keys match. Second linear layer (W₂) = "values" (info associated with matched keys). Meng et al. (2022): factual knowledge ("capital of France = Paris") stored primarily in FFN weights, not attention. Can surgically edit these weights to change specific facts without retraining.

No one fully understands why factual knowledge concentrates in FFN rather than attention. Attention has access to same information. Yet empirically, knowledge gravitates to feed-forward weights. Result we can measure and exploit, even as deeper "why" remains open.

Original paper used ReLU. Modern models moved on. **GELU** (GPT-2, BERT) smoother. **SwiGLU** (LLaMA, PaLM) further — gated mechanism where network learns which dimensions to activate, gate controlled by Swish (x · sigmoid(x)). SwiGLU consistently outperforms ReLU/GELU in practice, modest extra cost. If you see FFN with three weight matrices instead of two → that's SwiGLU.

## Wiring It All Up: The Encoder Block

All pieces ready. Wire them together.

Each encoder block chains four operations. Input → multi-head self-attention → residual add → layer norm → FFN → residual add → layer norm. Using Pre-Norm ordering:

```text
x₁ = x + MultiHeadAttention(LayerNorm(x))
x₂ = x₁ + FFN(LayerNorm(x₁))
```

River analogy: water (token representations) flows past attention station — reaches in, reads water, pours processed result back. Continues to FFN station, same pattern. Main channel (residual stream) keeps flowing, accumulating contributions of each station.

Stack N blocks. Original paper: N = 6. Each block refines representations further — early layers capture syntactic relationships, later layers more abstract semantic ones. Output of final block = **contextualized representations**: every token's vector encodes that token plus its relationship to every other token, refined through six rounds of attention and processing.

## The Decoder Block and Causal Masking

Decoder generates output one token at a time. Needs two things: what it already generated, and what input says. Three sub-layers instead of encoder's two.

```text
x₁ = x + MaskedSelfAttention(LayerNorm(x))          ← look at past output tokens
x₂ = x₁ + CrossAttention(LayerNorm(x₁), encoder_out) ← look at input
x₃ = x₂ + FFN(LayerNorm(x₂))                         ← process everything
```

First sub-layer = self-attention with twist: **causal mask** prevents each position from attending to future positions. Generating 5th output word → model sees words 1–5, not 6 onward (word 6 not generated yet).

Mask = lower-triangular matrix:

```python
import torch

causal_mask = torch.tril(torch.ones(5, 5))
# [[1, 0, 0, 0, 0],   ← word 1 sees only itself
#  [1, 1, 0, 0, 0],   ← word 2 sees words 1-2
#  [1, 1, 1, 0, 0],   ← word 3 sees words 1-3
#  [1, 1, 1, 1, 0],   ← word 4 sees words 1-4
#  [1, 1, 1, 1, 1]]   ← word 5 sees everything so far
```

Zero positions get attention scores set to -∞ before softmax → drives those weights to exactly zero. No information leaks from future.

<figure class="dg">
<svg viewBox="0 0 470 245" role="img" aria-label="Five by five causal mask. Row i can see columns 1 to i; every cell above the diagonal is set to minus infinity, so softmax gives it weight zero."><title>Five by five causal mask. Row i can see columns 1 to i; every cell above the diagonal is set to minus infinity, so softmax gives it weight zero.</title><desc>Each word keeps scores only for itself and earlier words; cells above the diagonal become −∞ and get zero weight.</desc>
<text class="h" x="20" y="22">Causal mask, 5 words</text>
<text class="s m" x="180" y="44" text-anchor="middle">key position (seen)</text>
<text class="s" x="62" y="74" text-anchor="end">w1</text>
<rect class="bxa" x="70" y="54" width="44" height="30"/><text class="s" x="92" y="74" text-anchor="middle">w1</text>
<rect class="bxw" x="114" y="54" width="44" height="30"/><text class="s wa" x="136" y="74" text-anchor="middle">−∞</text>
<rect class="bxw" x="158" y="54" width="44" height="30"/><text class="s wa" x="180" y="74" text-anchor="middle">−∞</text>
<rect class="bxw" x="202" y="54" width="44" height="30"/><text class="s wa" x="224" y="74" text-anchor="middle">−∞</text>
<rect class="bxw" x="246" y="54" width="44" height="30"/><text class="s wa" x="268" y="74" text-anchor="middle">−∞</text>
<text class="s" x="62" y="104" text-anchor="end">w2</text>
<rect class="bxa" x="70" y="84" width="44" height="30"/><text class="s" x="92" y="104" text-anchor="middle">w1</text>
<rect class="bxa" x="114" y="84" width="44" height="30"/><text class="s" x="136" y="104" text-anchor="middle">w2</text>
<rect class="bxw" x="158" y="84" width="44" height="30"/><text class="s wa" x="180" y="104" text-anchor="middle">−∞</text>
<rect class="bxw" x="202" y="84" width="44" height="30"/><text class="s wa" x="224" y="104" text-anchor="middle">−∞</text>
<rect class="bxw" x="246" y="84" width="44" height="30"/><text class="s wa" x="268" y="104" text-anchor="middle">−∞</text>
<text class="s" x="62" y="134" text-anchor="end">w3</text>
<rect class="bxa" x="70" y="114" width="44" height="30"/><text class="s" x="92" y="134" text-anchor="middle">w1</text>
<rect class="bxa" x="114" y="114" width="44" height="30"/><text class="s" x="136" y="134" text-anchor="middle">w2</text>
<rect class="bxa" x="158" y="114" width="44" height="30"/><text class="s" x="180" y="134" text-anchor="middle">w3</text>
<rect class="bxw" x="202" y="114" width="44" height="30"/><text class="s wa" x="224" y="134" text-anchor="middle">−∞</text>
<rect class="bxw" x="246" y="114" width="44" height="30"/><text class="s wa" x="268" y="134" text-anchor="middle">−∞</text>
<text class="s" x="62" y="164" text-anchor="end">w4</text>
<rect class="bxa" x="70" y="144" width="44" height="30"/><text class="s" x="92" y="164" text-anchor="middle">w1</text>
<rect class="bxa" x="114" y="144" width="44" height="30"/><text class="s" x="136" y="164" text-anchor="middle">w2</text>
<rect class="bxa" x="158" y="144" width="44" height="30"/><text class="s" x="180" y="164" text-anchor="middle">w3</text>
<rect class="bxa" x="202" y="144" width="44" height="30"/><text class="s" x="224" y="164" text-anchor="middle">w4</text>
<rect class="bxw" x="246" y="144" width="44" height="30"/><text class="s wa" x="268" y="164" text-anchor="middle">−∞</text>
<text class="s" x="62" y="194" text-anchor="end">w5</text>
<rect class="bxa" x="70" y="174" width="44" height="30"/><text class="s" x="92" y="194" text-anchor="middle">w1</text>
<rect class="bxa" x="114" y="174" width="44" height="30"/><text class="s" x="136" y="194" text-anchor="middle">w2</text>
<rect class="bxa" x="158" y="174" width="44" height="30"/><text class="s" x="180" y="194" text-anchor="middle">w3</text>
<rect class="bxa" x="202" y="174" width="44" height="30"/><text class="s" x="224" y="194" text-anchor="middle">w4</text>
<rect class="bxa" x="246" y="174" width="44" height="30"/><text class="s" x="268" y="194" text-anchor="middle">w5</text>
<text class="s m" x="20" y="232">row = word asking</text>
<text class="s" x="306" y="80">lower part: scores</text>
<text class="s wa" x="306" y="110">upper part: −∞</text>
<text class="s" x="306" y="140">softmax(−∞) = 0</text>
<text class="s ok" x="306" y="170">no info from</text>
<text class="s ok" x="306" y="186">the future</text>
</svg>
<figcaption>Each word keeps scores only for itself and earlier words; cells above the diagonal become −∞ and get zero weight.</figcaption>
</figure>

During training: feed entire target sequence at once (**teacher forcing**), mask enforces causality. All positions computed in parallel, but each only sees past. Preserves autoregressive property while getting full parallelism of self-attention. Generation semantics of RNN + training speed of Transformer.

#### The Most Common Transformer Bug

Forgetting causal mask or applying incorrectly. Model "cheats" during training by seeing future tokens, achieves suspiciously low training loss, produces garbage at inference (future tokens don't exist). Always verify mask — attention weights must form lower-triangular pattern.

## Cross-Attention: The Bridge Between Encoder and Decoder

Second sub-layer of decoder = **cross-attention**. Mechanism identical to self-attention, one difference: where do Q, K, V come from?

Self-attention: all three from same sequence. Cross-attention: queries from decoder ("what does decoder need?"), keys and values from encoder output ("what information available from input?").

Translation example: encoder processed "The cat sat on the mat because it was tired" → contextualized representations. Decoder generating Spanish, has "El gato se sentó en la alfombra porque" so far. Next position uses cross-attention: query (from decoder) routes to encoder representations of "it" and "tired," retrieves needed info, produces "estaba" or "cansado."

Filing cabinet analogy applies, but now person with question (decoder) searches *different* room of cabinets (encoder outputs). Questions about what to generate next. Drawers and contents about what input said.

## The Full Architecture

Stack N encoder blocks + N decoder blocks. Original: N = 6 each. Complete flow:

```text
INPUT TOKENS
  → Token Embedding + Positional Encoding
  → Encoder Block 1 (self-attention → FFN)
  → Encoder Block 2
  → ...
  → Encoder Block N
  → [Encoder output: contextualized representations]
         ↓ (keys & values flow to every decoder cross-attention layer)
OUTPUT TOKENS (shifted right by one)
  → Token Embedding + Positional Encoding
  → Decoder Block 1 (masked self-attn → cross-attn → FFN)
  → Decoder Block 2
  → ...
  → Decoder Block N
  → Linear projection to vocabulary size
  → Softmax
  → Next-token probabilities
```

"Shifted right" matters. During training, decoder input = target sequence shifted by one position. At each step sees correct previous tokens, learns to predict next. Teacher forcing in action.

<figure class="dg">
<svg viewBox="0 0 480 385" role="img" aria-label="Full Transformer: input tokens are embedded and pass through 6 encoder blocks of self-attention and FFN. The encoder output sends keys and values to the cross-attention of every one of the 6 decoder blocks. The decoder reads outputs shifted right and ends in linear and softmax for next-token probabilities."><title>Full Transformer: input tokens are embedded and pass through 6 encoder blocks of self-attention and FFN. The encoder output sends keys and values to the cross-attention of every one of the 6 decoder blocks. The decoder reads outputs shifted right and ends in linear and softmax for next-token probabilities.</title><desc>The encoder runs once; its output feeds keys and values into the cross-attention of every decoder block.</desc>
<defs><marker id="b1003ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1003hb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1003hc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="30" text-anchor="middle">Encoder × 6</text>
<text class="h" x="360" y="30" text-anchor="middle">Decoder × 6</text>
<text class="s" x="120" y="376" text-anchor="middle">input tokens</text>
<text class="s" x="360" y="376" text-anchor="middle">outputs, shifted right</text>
<path class="ln" d="M120,364 V350" marker-end="url(#b1003ha)"/>
<path class="ln" d="M360,364 V350" marker-end="url(#b1003ha)"/>
<rect class="bx" x="30" y="320" width="180" height="28" rx="5"/><text class="s" x="120" y="339" text-anchor="middle">embed + position</text>
<rect class="bx" x="270" y="320" width="180" height="28" rx="5"/><text class="s" x="360" y="339" text-anchor="middle">embed + position</text>
<path class="ln" d="M120,320 V294" marker-end="url(#b1003ha)"/>
<path class="ln" d="M360,320 V296" marker-end="url(#b1003ha)"/>
<rect class="bxa" x="30" y="262" width="180" height="30" rx="5"/><text class="s" x="120" y="282" text-anchor="middle">self-attn → FFN</text>
<text class="m" x="120" y="248" text-anchor="middle">⋮</text>
<rect class="bxa" x="30" y="196" width="180" height="30" rx="5"/><text class="s" x="120" y="216" text-anchor="middle">self-attn → FFN</text>
<path class="lo" d="M120,196 V158" marker-end="url(#b1003hc)"/>
<rect class="bxo" x="30" y="126" width="180" height="30" rx="5"/><text class="s" x="120" y="146" text-anchor="middle">encoder output</text>
<rect class="bx" x="270" y="250" width="180" height="44" rx="5"/><text class="s" x="360" y="268" text-anchor="middle">masked self-attn</text><text class="s" x="360" y="285" text-anchor="middle">cross-attn → FFN</text>
<text class="m" x="360" y="236" text-anchor="middle">⋮</text>
<rect class="bx" x="270" y="170" width="180" height="44" rx="5"/><text class="s" x="360" y="188" text-anchor="middle">masked self-attn</text><text class="s" x="360" y="205" text-anchor="middle">cross-attn → FFN</text>
<path class="ln" d="M360,170 V142" marker-end="url(#b1003ha)"/>
<rect class="bxo" x="270" y="110" width="180" height="30" rx="5"/><text class="s" x="360" y="130" text-anchor="middle">linear → softmax</text>
<path class="lo" d="M360,110 V82" marker-end="url(#b1003hc)"/>
<text class="s ok" x="360" y="72" text-anchor="middle">next-token probs</text>
<path class="la dash" d="M210,141 H240 V272 H268" marker-end="url(#b1003hb)"/>
<path class="la dash" d="M240,192 H268" marker-end="url(#b1003hb)"/>
<text class="s ac" x="120" y="100" text-anchor="middle">K, V to every</text>
<text class="s ac" x="120" y="116" text-anchor="middle">decoder block</text>
</svg>
<figcaption>The encoder runs once; its output feeds keys and values into the cross-attention of every decoder block.</figcaption>
</figure>

Key detail: same encoder output fed as keys/values to every decoder block's cross-attention. Encoder runs once. Decoder reads from it repeatedly, asking different questions at each layer.

#### The Three Variants

Original Transformer has both encoder and decoder. Most modern models use only one half. **BERT** = encoder-only (no decoder, no cross-attention, no causal mask). Good for classification, NER, understanding. **GPT** = decoder-only (no encoder, no cross-attention, only causal self-attention). Good for generation. **T5/BART** = full encoder-decoder. Decoder-only dominates since GPT-3 — unifies understanding and generation. "Transformer" in 2024 almost always means decoder-only with causal masking.

## Putting It Together in PyTorch

All pieces understood — wire up complete Transformer encoder in code. Multi-head attention, FFN, Pre-Norm residuals, positional embeddings. No hidden abstractions.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        # One big projection for all heads, then reshape
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, N, _ = x.shape

        # Project, then split into heads: (B, N, d_model) → (B, n_heads, N, d_k)
        Q = self.W_q(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = self.dropout(F.softmax(scores, dim=-1))

        # Weighted sum, merge heads, final projection
        out = (attn @ V).transpose(1, 2).contiguous().view(B, N, -1)
        return self.W_o(out)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class EncoderBlock(nn.Module):
    """Pre-Norm Transformer encoder block."""
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask)   # attention + residual
        x = x + self.ffn(self.norm2(x))           # FFN + residual
        return x

class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_heads=8, n_layers=6,
                 d_ff=2048, max_len=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([
            EncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids, mask=None):
        B, N = token_ids.shape
        positions = torch.arange(N, device=token_ids.device).unsqueeze(0)

        x = self.tok_emb(token_ids) * math.sqrt(self.d_model)
        x = x + self.pos_emb(positions)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, mask)

        return self.final_norm(x)
```

Every line maps to concept discussed. `view` / `transpose` in attention module split d\_model into separate heads. `* math.sqrt(self.d_model)` scales up embeddings so not dwarfed by positional encodings (detail from original paper). Final LayerNorm after last block = Pre-Norm convention's finishing touch.

```python
encoder = TransformerEncoder(vocab_size=30000)
dummy = torch.randint(0, 30000, (2, 128))
output = encoder(dummy)
print(output.shape)   # torch.Size([2, 128, 512])
total_params = sum(p.numel() for p in encoder.parameters())
print(f"Parameters: {total_params:,}")   # ~39M for this config
```

39M parameters for 6-layer, 512-dimension encoder. GPT-3 has 175B. Architecture identical — difference is scale. More layers, wider dimensions, more heads, more data. That scaling made Transformer foundation of current era.

## Recall
1. Where do Q, K and V come from in self-attention?
2. Why do we divide the scores by √d_k?
3. Why does a Transformer need positional information, and what does RoPE do?
4. What does the causal mask do, and what happens if you forget it?
5. Why do most modern models use Pre-Norm?

<details><summary>Answers</summary>

1. From the same input embeddings, multiplied by three learned matrices W_Q, W_K and W_V. They are three learned views of the same word.
2. The variance of a dot product grows with d_k. Large scores saturate softmax, so gradients become tiny. Dividing by √d_k brings the variance back to about 1.
3. Self-attention is permutation-equivariant, so it cannot see word order. RoPE rotates query and key vectors by an angle that depends on position, so their dot product depends only on the relative distance m − n.
4. It sets scores for future positions to −∞ before softmax, so each token sees only the past. Without it the model cheats in training, gets suspiciously low loss, and produces garbage at inference.
5. In x + SubLayer(LayerNorm(x)) the skip path is a clean identity, so gradients flow freely. It trains reliably without warmup tricks, even with 100+ layers; Post-Norm is finicky.

</details>

## Related on BackpropBytes
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [einsum and tensor contractions](../learn/24-einsum-and-tensor-contractions.html)
- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [045 — einsum — The Universal Tensor Language](../topics/045-einsum-the-universal-tensor-language.html)

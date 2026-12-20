# 228 — Self-attention from first principles

**Part:** 06 Sequence Models & Transformers > The Transformer
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What we are looking at

Self-attention is the operation the Transformer is made of. Every token builds three vectors from itself — a query, a key and a value. It compares its query with every key, turns the scores into weights that sum to one, and returns a weighted average of the values. The whole layer is that sentence written as matrix multiplies, and everything else in a Transformer is plumbing around it.

This note builds the idea from the problem it solves: why a sequence model needs positions to talk to each other, where Q/K/V comes from, the exact layer assembly and shapes, a worked numeric example you can check by hand, the √d_k argument with its gradient story, and multi-head attention. It closes with what attention costs, what the heads turn out to learn, and the modern refinements.

Primary sources: Vaswani et al. 2017 (https://arxiv.org/abs/1706.03762), Bahdanau et al. 2014 (https://arxiv.org/abs/1409.0473), Luong et al. 2015 (https://arxiv.org/abs/1508.04025), Elhage et al. 2021 (https://transformer-circuits.pub/2021/framework), Olsson et al. 2022 (https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html), Voita et al. 2019 (https://aclanthology.org/P19-1580), Bhojanapalli et al. 2020 (https://proceedings.mlr.press/v119/bhojanapalli20a.html), Dong et al. 2021 (https://proceedings.mlr.press/v139/dong21a.html), Xiao et al. 2023 (https://arxiv.org/abs/2309.17453), Shazeer 2019 (https://arxiv.org/abs/1911.02150), Ainslie et al. 2023 (https://arxiv.org/abs/2305.13245), Xiong et al. 2020 (https://proceedings.mlr.press/v119/xiong20b.html), Tsai et al. 2019 (https://aclanthology.org/D19-1443), Dao et al. 2022 (https://arxiv.org/abs/2205.14135), Su et al. 2021 (https://arxiv.org/abs/2104.09864), Dehghani et al. 2023 (https://proceedings.mlr.press/v202/dehghani23a.html). Tutorials used for cross-checking: d2l.ai (https://d2l.ai/chapter_attention-mechanisms-and-transformers/), Lilian Weng (https://lilianweng.github.io/posts/2018-06-24-attention/), Jay Alammar (https://jalammar.github.io/illustrated-transformer/), 3Blue1Brown (https://www.3blue1brown.com/lessons/attention/).

## 1. Transformer motivation

Before 2017, sequence-to-sequence work was recurrent: an RNN encoder compresses the input into hidden states, an RNN decoder produces the output one token at a time. The 2017 paper's abstract states the alternative directly: "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely" (Vaswani et al. 2017: https://arxiv.org/abs/1706.03762).

Two properties made that attractive.

- **It parallelizes.** An RNN must compute step t before step t+1. A self-attention layer computes all positions at once as a few big matrix multiplies, which is exactly what a GPU is good at.
- **Any two positions are one hop apart.** In a chain of n recurrent steps, information from token 1 reaches token n only after n steps; in one attention layer it reaches it immediately. The paper's Table 1 measures this as "maximum path length": O(1) for self-attention, O(n) for recurrence.

The price is a weaker inductive bias: attention knows nothing about order or locality until you tell it, so it needs positional information and usually more data than an RNN to learn the same thing. The Transformer was introduced for machine translation in an encoder–decoder shape, but the same block is the substrate of BERT-style encoders and GPT-style decoders (https://jalammar.github.io/illustrated-transformer/).

## 2. Why a sequence needs to talk to itself

A recurrent layer carries a single state forward: h_t = f(h_{t-1}, x_t). Everything the model knows about the past has to survive inside h_t, and the gradient from step t back to step 1 passes through t multiplications of the same Jacobian. Bengio, Simard and Frasconi showed in 1994 why that makes long-range dependencies hard to learn: the error signal either vanishes or explodes with distance (https://ieeexplore.ieee.org/document/279181). Gated cells (LSTM, GRU) soften the problem but do not remove the sequential chain.

Self-attention removes the chain. Each position builds its own query/key/value, and the output at position i is a weighted sum over *all* positions, computed in one step. Nothing has to be carried; the whole sequence is the state. That is why the same layer can be stacked and trained in parallel, and why the path between any two tokens is one matrix multiply.

The catch is that attention is a **set operation**. If P is a permutation matrix that reorders the tokens, then

```text
Attention(PX) = P · Attention(X)
```

because (PX)(PX)ᵀ = P (XXᵀ) Pᵀ, row-wise softmax commutes with a permutation of rows, and PᵀP = I. Shuffle the tokens and the outputs shuffle the same way; nothing in the layer notices order. Position must be injected: sinusoidal or learned position vectors added to the input in the original paper, RoPE rotations of q and k (Su et al. 2021: https://arxiv.org/abs/2104.09864), or ALiBi-style biases on the scores.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Top: an RNN passes information along a chain, so x1 reaches x4 after three hops. Bottom: self-attention fans x1 out to every other token in one hop.">
<defs><marker id="r228a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">RNN: information travels along a chain</text>
<rect class="bx" x="20" y="34" width="52" height="30" rx="4"/><text class="s" x="46" y="53" text-anchor="middle">x1</text>
<rect class="bx" x="96" y="34" width="52" height="30" rx="4"/><text class="s" x="122" y="53" text-anchor="middle">x2</text>
<rect class="bx" x="172" y="34" width="52" height="30" rx="4"/><text class="s" x="198" y="53" text-anchor="middle">x3</text>
<rect class="bx" x="248" y="34" width="52" height="30" rx="4"/><text class="s" x="274" y="53" text-anchor="middle">x4</text>
<path class="ln" d="M72,49 H90" marker-end="url(#r228a)"/>
<path class="ln" d="M148,49 H166" marker-end="url(#r228a)"/>
<path class="ln" d="M224,49 H242" marker-end="url(#r228a)"/>
<text class="s m" x="320" y="53">x1 reaches x4 in 3 hops</text>
<text class="s m" x="20" y="86">one step per token → n sequential steps</text>
<text class="h" x="20" y="122">Self-attention: every token reads every token</text>
<path class="la" d="M46,176 Q84,110 122,176"/>
<path class="la" d="M46,176 Q122,105 198,176"/>
<path class="la" d="M46,176 Q160,100 274,176"/>
<rect class="bxa" x="20" y="176" width="52" height="30" rx="4"/><text class="s" x="46" y="195" text-anchor="middle">x1</text>
<rect class="bxa" x="96" y="176" width="52" height="30" rx="4"/><text class="s" x="122" y="195" text-anchor="middle">x2</text>
<rect class="bxa" x="172" y="176" width="52" height="30" rx="4"/><text class="s" x="198" y="195" text-anchor="middle">x3</text>
<rect class="bxa" x="248" y="176" width="52" height="30" rx="4"/><text class="s" x="274" y="195" text-anchor="middle">x4</text>
<text class="s m" x="320" y="195">1 hop to any token</text>
<text class="s m" x="20" y="216">the fan is drawn for x1; every token has one</text>
</svg>
<figcaption>A recurrent layer moves information one neighbor at a time; self-attention connects every token to every other token in a single step.</figcaption>
</figure>

## 3. The filing cabinet: Query, Key, and Value from first principles

Start with the plainest lookup there is: a Python dict. `table[key]` returns exactly one value. Two things are wrong for a neural network:

- the match is exact, not graded by similarity;
- the result is one item, not a blend.

Fix both by giving each position three roles and making the lookup soft:

- **query** q: what this position is looking for;
- **key** k: what each position advertises about itself;
- **value** v: what a position hands over if it is selected.

Score every key against the query (dot product), turn the scores into a probability distribution (softmax), and return the expectation of the values under that distribution. That is a differentiable dictionary lookup, the same content-based addressing idea behind Neural Turing Machines (Graves et al. 2014: https://arxiv.org/abs/1410.5401), except that here the "memory" is the sequence itself.

In self-attention, X (n × d_model) produces all three by learned projections:

```text
Q = X W_Q      W_Q: d_model × d_k    →  Q: n × d_k
K = X W_K      W_K: d_model × d_k    →  K: n × d_k
V = X W_V      W_V: d_model × d_v    →  V: n × d_v
```

Why project at all, instead of using X as query, key and value? Because the three roles want different subspaces. A token may need to advertise "I am a noun" (key), search for "the verb that governs me" (query), and return "my meaning" (value). Using the same vector for all three forces those roles to share one geometry. The projections also break symmetry: with W_Q = W_K the score matrix QKᵀ is symmetric, so i's opinion of j equals j's opinion of i; separate weights let attention be directional.

This is where the idea came from. Bahdanau, Cho and Bengio (2014) added attention to an RNN encoder–decoder so the decoder could look back at the encoder instead of squeezing everything into one vector. Their score is additive:

```text
e_tj = v_aᵀ tanh(W_a s_{t-1} + U_a h_j)
```

where s_{t-1} is the decoder state (the query) and h_j are encoder states (keys and values) (https://arxiv.org/abs/1409.0473). Luong, Pham and Manning (2015) tried the dot product instead:

```text
score(h_t, h_s) = h_tᵀ W_a h_s   ("general")      h_tᵀ h_s   ("dot")
```

and found dot-product attention similar in quality but faster and more memory-friendly, because it is one matrix multiply (https://arxiv.org/abs/1508.04025). The Transformer kept the dot product and turned the idea on the sequence itself: Q, K and V all come from the same X.

## 4. Attention layer assembly

The layer is five lines of algebra wrapped in residual connections and normalization.

```text
1. project     Q = X W_Q,  K = X W_K,  V = X W_V
2. score       S = Q Kᵀ / √d_k                  (n × n)
3. mask        S = S + M                        (0 where allowed, −∞ where not)
4. normalize   A = softmax(S)  row by row        (n × n)
5. mix         H = A V                          (n × d_v)
   multi-head  MHA(X) = Concat(H_1 … H_h) W_O    (n × d_model)
```

Shapes for one sequence of n tokens:

| tensor | shape | meaning |
|---|---|---|
| X | n × d_model | one row per token |
| Q, K | n × d_k | what I ask / what I offer |
| V | n × d_v | what I hand over |
| S, A | n × n | every pair, scored then weighted |
| H | n × d_v | mixed content per token |
| concat | n × (h d_v) | heads side by side |
| output | n × d_model | back to the residual stream |

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Vertical pipeline: X projects to Q, K and V; Q and K make the score matrix; the mask is added; softmax gives the weight matrix; weights times V gives each head; concatenation and W_O give the layer output. Shapes are shown on the right.">
<defs><marker id="r228d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="60" y="16" width="240" height="30" rx="4"/><text class="s" x="180" y="36" text-anchor="middle">X</text><text class="s m" x="320" y="36">n × d_model</text>
<path class="ln" d="M180,46 V60" marker-end="url(#r228d)"/>
<rect class="bx" x="60" y="60" width="240" height="30" rx="4"/><text class="s" x="180" y="80" text-anchor="middle">Q = X W_Q · K = X W_K · V = X W_V</text><text class="s m" x="300" y="80">Q, K: n × d_k · V: n × d_v</text>
<path class="ln" d="M180,90 V104" marker-end="url(#r228d)"/>
<rect class="bxa" x="60" y="104" width="240" height="30" rx="4"/><text class="s" x="180" y="124" text-anchor="middle">S = Q Kᵀ / √d_k</text><text class="s m" x="320" y="124">n × n</text>
<path class="ln" d="M180,134 V148" marker-end="url(#r228d)"/>
<rect class="bx" x="60" y="148" width="240" height="30" rx="4"/><text class="s" x="180" y="168" text-anchor="middle">S = S + M  (mask)</text><text class="s m" x="320" y="168">0 or −∞ added</text>
<path class="ln" d="M180,178 V192" marker-end="url(#r228d)"/>
<rect class="bxa" x="60" y="192" width="240" height="30" rx="4"/><text class="s" x="180" y="212" text-anchor="middle">A = softmax(S), row by row</text><text class="s m" x="320" y="212">n × n, rows sum to 1</text>
<path class="ln" d="M180,222 V236" marker-end="url(#r228d)"/>
<rect class="bx" x="60" y="236" width="240" height="30" rx="4"/><text class="s" x="180" y="256" text-anchor="middle">H = A V  (per head)</text><text class="s m" x="320" y="256">n × d_v</text>
<path class="ln" d="M180,266 V280" marker-end="url(#r228d)"/>
<rect class="bxo" x="60" y="280" width="240" height="30" rx="4"/><text class="s" x="180" y="300" text-anchor="middle">Concat(H_1 … H_h) W_O</text><text class="s m" x="320" y="300">n × d_model</text>
<text class="s m" x="20" y="324">then the residual and LayerNorm wrap this sublayer</text>
</svg>
<figcaption>The assembly, top to bottom: project, score, mask, normalize, mix, and project the heads back to the model width.</figcaption>
</figure>

The block around it (Pre-LN form, used by GPT-2 onward):

```text
Y = X + MHA(LayerNorm(X))
Z = Y + FFN(LayerNorm(Y))
```

The original paper put the norm *after* the residual addition (Post-LN). Xiong et al. (2020) showed with mean-field theory why Post-LN needs learning-rate warmup: at initialization the expected gradients near the output are large, so a big early step destabilizes training. Pre-LN keeps the residual path a clean identity, and trains without warmup even at large depth (https://proceedings.mlr.press/v119/xiong20b.html).

**Masking.** M is added before the softmax. In an encoder, M masks padding keys. In a decoder, the causal mask forbids j > i, so token i can only read its past:

```text
M_ij = 0      if j ≤ i
M_ij = −∞     if j > i
```

Adding 0 is a no-op; adding −∞ makes exp(·) = 0, so the forbidden key gets exactly zero weight. A finite large negative number (for example −1e9, or the dtype minimum) is used in practice because −∞ can produce NaN when a whole row is masked, as happens with padding.

## 5. The attention matrix

S = QKᵀ is an n × n matrix: entry (i, j) is q_i · k_j, the match between token i's question and token j's label. Row i is "what token i asks about"; column j is "what token j offers".

The row softmax turns each row into a distribution:

```text
A_ij ≥ 0,      Σ_j A_ij = 1      (over the allowed j)
```

so the output for token i,

```text
h_i = Σ_j A_ij v_j
```

is a **convex combination** of the value rows: it lies inside the convex hull of the values. Attention cannot create a value vector that is not somewhere in that hull; it only chooses a mix. With the causal mask, the mix is restricted to j ≤ i.

The matrix is also where the cost lives: n × n entries per head per layer. Doubling the context quadruples the scores. At n = 4096 that is 16.7 million entries per head, and a base model with 8 heads and 6 layers materializes 800 million of them if nothing is fused.

Two useful readings of A:

- **Kernel smoothing.** A is a row-stochastic kernel matrix, so the layer is a Nadaraya–Watson estimator with a learned kernel; attention = kernel smoother over the sequence (Tsai et al. 2019: https://aclanthology.org/D19-1443).
- **A routing map.** Each row says where a token sends its read. Rows are often sharp (low entropy): a few columns carry most of the mass. Those patterns are what people visualize as "attention maps" — useful, but not a full explanation of what a head does (Jain and Wallace 2019: https://aclanthology.org/N19-1357; Wiegreffe and Pinter 2019: https://aclanthology.org/D19-1437).

## 6. Scaled dot-product attention — with actual numbers

Take three tokens, d_model = 4, d_k = d_v = 4, and set W_Q = W_K = W_V = I so the projections are visible. The rows of X are the tokens:

```text
X = cat  [1, 0, 1, 0]
    sat  [0, 1, 1, 0]
    mat  [0, 1, 0, 1]
```

**Step 1, scores S = X Xᵀ.** Entry (i, j) is the dot product of rows i and j:

```text
S = [2  1  0]
    [1  2  1]
    [0  1  2]
```

**Step 2, scale by √d_k = 2:**

```text
S/2 = [1    0.5  0  ]
      [0.5  1    0.5]
      [0    0.5  1  ]
```

**Step 3, softmax each row.** Row 1: exp(1) = 2.718, exp(0.5) = 1.649, exp(0) = 1; sum = 5.367; weights ≈ 0.5065, 0.3072, 0.1863 (rounded). All rows:

```text
A = [0.5065  0.3072  0.1863]
    [0.2741  0.4519  0.2741]
    [0.1863  0.3072  0.5065]
```

Each row sums to 1 (row 1: 0.5065 + 0.3072 + 0.1863 = 1.0000; the other rows are off by one in the last digit from rounding).

**Step 4, mix: O = A V = A X** (since V = X here):

```text
O = [0.5065  0.4935  0.8137  0.1863]
    [0.2741  0.7259  0.7259  0.2741]
    [0.1863  0.8137  0.4935  0.5065]
```

Row 1 by hand: 0.5065·[1, 0, 1, 0] + 0.3072·[0, 1, 1, 0] + 0.1863·[0, 1, 0, 1] = [0.5065, 0.4935, 0.8137, 0.1863]. Weights are shown rounded to 4 decimals.

What to notice:

- every output row is a blend, not a copy of any input row;
- the diagonal wins because each token matches itself best when the projections are the identity; with learned W's the diagonal has no special status and S is not symmetric;
- the computation is four matrix multiplies plus a softmax, which is why it maps so well onto GPUs.

Reproduce it:

```python
import numpy as np
X = np.array([[1, 0, 1, 0], [0, 1, 1, 0], [0, 1, 0, 1]], float)
A = np.exp(X @ X.T / 2)
A = A / A.sum(axis=1, keepdims=True)
print(A)
print(A @ X)
```

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Three-by-three score matrix with values 2, 1, 0 and its scaled version, then the softmax weight matrix with rows 0.5065, 0.3072, 0.1863 and so on, and the output matrix.">
<defs><marker id="r228b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">3 tokens, d_k = 4: scores → weights → output</text>
<text class="s m" x="40" y="46">S = X Xᵀ</text>
<text class="s m" x="240" y="46">A = softmax(S / 2)</text>
<rect class="bx" x="40" y="56" width="44" height="34"/><text class="mono" x="62" y="78" text-anchor="middle">2</text>
<rect class="bx" x="84" y="56" width="44" height="34"/><text class="mono" x="106" y="78" text-anchor="middle">1</text>
<rect class="bx" x="128" y="56" width="44" height="34"/><text class="mono" x="150" y="78" text-anchor="middle">0</text>
<rect class="bx" x="40" y="90" width="44" height="34"/><text class="mono" x="62" y="112" text-anchor="middle">1</text>
<rect class="bx" x="84" y="90" width="44" height="34"/><text class="mono" x="106" y="112" text-anchor="middle">2</text>
<rect class="bx" x="128" y="90" width="44" height="34"/><text class="mono" x="150" y="112" text-anchor="middle">1</text>
<rect class="bx" x="40" y="124" width="44" height="34"/><text class="mono" x="62" y="146" text-anchor="middle">0</text>
<rect class="bx" x="84" y="124" width="44" height="34"/><text class="mono" x="106" y="146" text-anchor="middle">1</text>
<rect class="bx" x="128" y="124" width="44" height="34"/><text class="mono" x="150" y="146" text-anchor="middle">2</text>
<path class="ln" d="M182,107 H228" marker-end="url(#r228b)"/>
<text class="s" x="205" y="98" text-anchor="middle">÷ 2</text>
<text class="s" x="205" y="126" text-anchor="middle">exp</text>
<text class="s" x="205" y="142" text-anchor="middle">norm</text>
<rect class="bxa" x="240" y="56" width="52" height="34"/><text class="mono" x="266" y="78" text-anchor="middle">.5065</text>
<rect class="bxa" x="292" y="56" width="52" height="34"/><text class="mono" x="318" y="78" text-anchor="middle">.3072</text>
<rect class="bxa" x="344" y="56" width="52" height="34"/><text class="mono" x="370" y="78" text-anchor="middle">.1863</text>
<rect class="bxa" x="240" y="90" width="52" height="34"/><text class="mono" x="266" y="112" text-anchor="middle">.2741</text>
<rect class="bxa" x="292" y="90" width="52" height="34"/><text class="mono" x="318" y="112" text-anchor="middle">.4519</text>
<rect class="bxa" x="344" y="90" width="52" height="34"/><text class="mono" x="370" y="112" text-anchor="middle">.2741</text>
<rect class="bxa" x="240" y="124" width="52" height="34"/><text class="mono" x="266" y="146" text-anchor="middle">.1863</text>
<rect class="bxa" x="292" y="124" width="52" height="34"/><text class="mono" x="318" y="146" text-anchor="middle">.3072</text>
<rect class="bxa" x="344" y="124" width="52" height="34"/><text class="mono" x="370" y="146" text-anchor="middle">.5065</text>
<text class="s m" x="40" y="186">rows: cat, sat, mat · columns: the token being read</text>
<text class="s m" x="40" y="206">each row of A sums to 1</text>
<text class="h" x="20" y="240">O = A V = A X</text>
<rect class="bxo" x="40" y="252" width="44" height="30"/><text class="mono" x="62" y="272" text-anchor="middle">.506</text>
<rect class="bxo" x="84" y="252" width="44" height="30"/><text class="mono" x="106" y="272" text-anchor="middle">.494</text>
<rect class="bxo" x="128" y="252" width="44" height="30"/><text class="mono" x="150" y="272" text-anchor="middle">.814</text>
<rect class="bxo" x="172" y="252" width="44" height="30"/><text class="mono" x="194" y="272" text-anchor="middle">.186</text>
<text class="s m" x="240" y="272">row 1: .506·X1 + .307·X2 + .186·X3</text>
</svg>
<figcaption>The score matrix is divided by √d_k, exponentiated and normalized row by row; the weights then mix the value rows into the output.</figcaption>
</figure>

## 7. Why we divide by √d_k

A score is a sum of d_k products:

```text
q · k = Σ (i = 1..d_k) q_i k_i
```

If the entries of q and k are independent with mean 0 and variance 1, each product q_i k_i has mean 0 and variance 1, so the sum has mean 0 and variance d_k (Vaswani et al. 2017, footnote 4). The standard deviation is therefore √d_k: for d_k = 64 a typical score is ±8, for d_k = 256 it is ±16. The scores are not "small numbers" any more.

Softmax is invariant to adding a constant but not to scaling: softmax(s / √d_k) is softmax with temperature √d_k. When the scores are spread wide, the largest one dominates and the row becomes nearly one-hot. That is where the gradient dies. The softmax Jacobian is

```text
∂a_i / ∂u_j = a_i (δ_ij − a_j)
```

and for the output z = Σ a_i v_i,

```text
∂z / ∂u_j = a_j (v_j − z)
```

If a is one-hot at j, then for that j, v_j = z so the term is zero; for every other j, a_j = 0. Every gradient is zero. The paper says exactly this in words: large dot products "push the softmax function into regions where it has extremely small gradients" (https://arxiv.org/abs/1706.03762).

Dividing by √d_k restores unit variance, keeps the softmax in its responsive range, and costs nothing.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Bar sketch: the spread of q dot k is 2, 4, 8 and 16 for d equal to 4, 16, 64 and 256, while after dividing by the square root of d every spread is 1.">
<text class="h" x="20" y="20">Score spread grows like √d_k</text>
<rect class="fa" x="20" y="36" width="12" height="12"/><text class="s" x="38" y="46">raw q·k (std = √d_k)</text>
<rect class="fo" x="240" y="36" width="12" height="12"/><text class="s" x="258" y="46">after ÷ √d_k</text>
<path class="gr" d="M20,190 H460"/>
<rect class="fa" x="40" y="178" width="28" height="12"/><text class="s" x="54" y="172" text-anchor="middle">2</text>
<rect class="fo" x="74" y="184" width="28" height="6"/><text class="s" x="88" y="178" text-anchor="middle">1</text>
<text class="s m" x="71" y="210" text-anchor="middle">d = 4</text>
<rect class="fa" x="150" y="166" width="28" height="24"/><text class="s" x="164" y="160" text-anchor="middle">4</text>
<rect class="fo" x="184" y="184" width="28" height="6"/><text class="s" x="198" y="178" text-anchor="middle">1</text>
<text class="s m" x="181" y="210" text-anchor="middle">d = 16</text>
<rect class="fa" x="260" y="142" width="28" height="48"/><text class="s" x="274" y="136" text-anchor="middle">8</text>
<rect class="fo" x="294" y="184" width="28" height="6"/><text class="s" x="308" y="178" text-anchor="middle">1</text>
<text class="s m" x="291" y="210" text-anchor="middle">d = 64</text>
<rect class="fa" x="370" y="94" width="28" height="96"/><text class="s" x="384" y="88" text-anchor="middle">16</text>
<rect class="fo" x="404" y="184" width="28" height="6"/><text class="s" x="418" y="178" text-anchor="middle">1</text>
<text class="s m" x="401" y="210" text-anchor="middle">d = 256</text>
<text class="s m" x="20" y="238">theory: std(q·k) = √d_k, so the scaled spread is 1 for every d</text>
</svg>
<figcaption>Each quadrupling of d_k doubles the spread of the raw scores; dividing by √d_k brings every case back to a spread of 1.</figcaption>
</figure>

A simulation agrees with the theory (numpy, `default_rng(0)`, 200k random q/k pairs): the measured standard deviation of q·k is 1.999, 3.988, 7.997 and 15.978 for d = 4, 16, 64, 256, and 0.999, 0.997, 1.000 and 0.999 after scaling. The mean largest softmax weight over 5 keys is 0.593, 0.785, 0.901 and 0.950 without scaling (the row gets sharper as d grows) and 0.431, 0.441, 0.466 and 0.464 with it (roughly constant).

Two caveats. The unit-variance assumption is a heuristic: real q and k are correlated and not unit variance, so 1/√d_k is a principled default, not an optimum. Modern models sometimes control the logits directly instead, for example QK-norm, which applies LayerNorm to q and k before the dot product; ViT-22B adopted it after attention logits grew until the weights had near-zero entropy (Dehghani et al. 2023: https://proceedings.mlr.press/v202/dehghani23a.html).

## 8. Multi-head attention: looking in many directions at once

One attention pattern is one view of the sequence: each token produces one weighted average. A layer instead runs h attentions in parallel, each with its own projections and its own smaller dimension:

```text
head_i = Attention(X W_Q^i, X W_K^i, X W_V^i)        d_k = d_v = d_model / h
MHA(X) = Concat(head_1, …, head_h) W_O
```

With d_model = 512 and h = 8, each head works in 64 dimensions. The parameter count is the same as one big head (four d_model × d_model matrices), but the *patterns* can differ: head 1 can track the previous token while head 2 tracks a matching bracket.

Why it helps, in three frames:

- **Different relations.** Heads specialize. Voita et al. (2019) found a handful of confident, linguistically interpretable heads and pruned 38 of 48 encoder heads in an EN–RU model for a 0.15 BLEU drop (https://aclanthology.org/P19-1580).
- **A rank limit.** The output of one head is A V, whose rank is at most d_v = d_model/h because it is a combination of the value rows. Every token's output therefore lives in a d_v-dimensional subspace: a head cannot preserve more than d_v independent directions of value content at once. Bhojanapalli et al. (2020) call this the low-rank bottleneck and suggest head size at least the input length (https://proceedings.mlr.press/v119/bhojanapalli20a.html).
- **Cheap ensembling.** Heads are independent softmaxes, concatenated and mixed by W_O, which is more expressive than one softmax of the same total width.

The original configuration: d_model = 512, h = 8, d_k = d_v = 64, d_ff = 2048, N = 6 layers (Vaswani et al. 2017).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="X splits into two heads, each computing its own attention in two dimensions, then the heads are concatenated and projected by W_O back to the model width.">
<defs><marker id="r228c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Two heads, then concat and W_O</text>
<rect class="bxa" x="180" y="32" width="120" height="34" rx="4"/><text x="240" y="54" text-anchor="middle">X (3 × 4)</text>
<path class="ln" d="M220,66 V82 H130 V96" marker-end="url(#r228c)"/>
<path class="ln" d="M260,66 V82 H350 V96" marker-end="url(#r228c)"/>
<rect class="bx" x="40" y="96" width="180" height="76" rx="4"/>
<text class="s" x="130" y="116" text-anchor="middle">head 1: Q1, K1, V1 (3 × 2)</text>
<text class="s" x="130" y="136" text-anchor="middle">softmax(Q1K1ᵀ / √2) V1</text>
<text class="s m" x="130" y="156" text-anchor="middle">→ (3 × 2)</text>
<rect class="bx" x="260" y="96" width="180" height="76" rx="4"/>
<text class="s" x="350" y="116" text-anchor="middle">head 2: Q2, K2, V2 (3 × 2)</text>
<text class="s" x="350" y="136" text-anchor="middle">softmax(Q2K2ᵀ / √2) V2</text>
<text class="s m" x="350" y="156" text-anchor="middle">→ (3 × 2)</text>
<path class="ln" d="M130,172 V190 H200 V204" marker-end="url(#r228c)"/>
<path class="ln" d="M350,172 V190 H280 V204" marker-end="url(#r228c)"/>
<rect class="bxo" x="160" y="204" width="160" height="28" rx="4"/><text class="s" x="240" y="223" text-anchor="middle">concat (3 × 4)</text>
<path class="ln" d="M240,232 V248" marker-end="url(#r228c)"/>
<rect class="bx" x="180" y="248" width="120" height="28" rx="4"/><text class="s" x="240" y="267" text-anchor="middle">W_O (4 × 4)</text>
<path class="ln" d="M240,276 V292" marker-end="url(#r228c)"/>
<text class="s" x="240" y="312" text-anchor="middle">output (3 × 4)</text>
</svg>
<figcaption>Each head attends in its own subspace; concatenation puts the pieces side by side and W_O mixes them back into the model dimension.</figcaption>
</figure>

## 9. What attention costs: complexity and the KV cache

The paper's Table 1 compares one layer of each family:

| layer | complexity | sequential ops | max path length |
|---|---|---|---|
| self-attention | O(n² · d) | O(1) | O(1) |
| recurrent | O(n · d²) | O(n) | O(n) |
| convolutional | O(k · n · d²) | O(1) | O(log_k n) |
| restricted self-attention | O(r · n · d) | O(1) | O(n/r) |

Self-attention is *cheaper* than recurrence when n is smaller than d, and much more expensive when n is large: the n² term is the whole story of long context. Memory is the same shape: materializing A costs n² per head.

At **inference** the cost shows up as the KV cache. A decoder only needs the new token's query, but it needs every past key and value, so it stores them:

```text
bytes = 2 × layers × kv_heads × head_dim × bytes_per_element × tokens × batch
```

For Llama-2-7B (32 layers, 32 heads, head dim 128, fp16) that is 2 × 32 × 32 × 128 × 2 = 524,288 bytes per token, half a MiB. A 4096-token context costs 2 GiB, and the cache grows with every request in the batch.

The fixes are architectural and mechanical:

- **MQA** (Shazeer 2019: https://arxiv.org/abs/1911.02150): all query heads share one key/value head. The cache shrinks by a factor of h (to 64 MiB for the example above).
- **GQA** (Ainslie et al. 2023: https://arxiv.org/abs/2305.13245): query heads are grouped, each group sharing a KV head; a middle point between MHA and MQA (8 KV heads → 512 MiB).
- **FlashAttention** (Dao et al. 2022: https://arxiv.org/abs/2205.14135): never materialize the n × n matrix. Tile K and V through fast on-chip memory and keep a running max and sum (online softmax), so memory drops to O(n) and the GPU spends less time moving data. It computes the exact same output, only faster.
- **Sparse, sliding-window and linear attention** change the pattern itself: attend to a window (O(n·w)), to selected positions, or replace softmax with a kernel feature map so that the product can be reassociated into O(n) (see the attention-survey overview: https://attention-survey.github.io/files/Attention_Survey.pdf).

## 10. What the heads actually learn

The interpretability community treats a head as two almost independent circuits (Elhage et al. 2021: https://transformer-circuits.pub/2021/framework):

- the **QK circuit** W_Q W_Kᵀ decides *where* a token looks (the attention pattern);
- the **OV circuit** W_V W_O decides *what* it copies to the output if it looks there.

That split explains **induction heads** (Olsson et al. 2022: https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html). A previous-token head writes "the token before me" into the residual stream; a second head's keys then match the current token against earlier occurrences, and its OV circuit copies whatever followed them. The result is in-context copying: repeat [A][B] … [A] → [B]. Induction heads appear at a particular point in training and track the emergence of in-context learning.

Other findings worth knowing:

- **Attention sinks** (Xiao et al. 2023: https://arxiv.org/abs/2309.17453). Because the weights must sum to 1, a token with nothing relevant to attend to still has to put its mass somewhere; the first token becomes a default "no-op" sink. StreamingLLM keeps a few initial tokens plus a recent window and generates for millions of tokens without retraining.
- **Rank collapse** (Dong et al. 2021: https://proceedings.mlr.press/v139/dong21a.html). Stack pure attention without skip connections or MLPs and the output converges to a rank-1 matrix doubly exponentially in depth: every token's representation becomes the same. Residual connections and the FFN are what stop it.
- **Attention maps are not explanations.** A head can attend to a token without using it, and the weights can be reordered without changing the output; treat them as evidence, not proof (Jain and Wallace 2019; Wiegreffe and Pinter 2019).

## 11. The block, end to end

Put together, one Transformer layer is:

```text
X ──► LayerNorm ──► Multi-head self-attention ──► + X
  ──► LayerNorm ──► feed-forward (d_ff)        ──► + (residual)
```

The residual stream is a shared bus: attention reads from it and writes back into it, the FFN reads it and writes back, and the LayerNorm keeps the scale stable. Stack N of these, add the output head, and you have GPT, BERT or a translation model, depending on the mask.

## 12. Code: attention from scratch

```python
import torch
import torch.nn.functional as F

def attention(x, wq, wk, wv, wo, mask=None, heads=8):
    B, T, C = x.shape
    q, k, v = x @ wq, x @ wk, x @ wv                      # (B, T, C)
    q, k, v = (t.view(B, T, heads, C // heads).transpose(1, 2)
               for t in (q, k, v))                       # (B, h, T, d)
    s = q @ k.transpose(-2, -1) / (q.size(-1) ** 0.5)     # (B, h, T, T)
    if mask is not None:
        s = s.masked_fill(mask == 0, float("-inf"))       # causal / padding
    a = s.softmax(dim=-1)                                # rows sum to 1
    out = (a @ v).transpose(1, 2).reshape(B, T, C)        # (B, T, C)
    return out @ wo                                     # (B, T, C)
```

`minGPT`'s `CausalSelfAttention` is the same math with the projections as `nn.Linear` and the mask registered as a buffer (https://github.com/karpathy/minGPT/blob/master/mingpt/model.py).

## 13. Check yourself

1. Why does self-attention need positional information while an RNN does not?
2. Why divide the scores by √d_k instead of leaving them alone, and what fails if you do not?
3. What do the rows of A sum to, and what does that imply about each output vector?
4. Where do Q, K and V come from, and why use three different projections of the same X?
5. Why is self-attention O(n² d) but still faster than an RNN in practice for moderate n?

<details><summary>Answers</summary>

1. Attention is permutation-equivariant: reordering the tokens reorders the outputs and nothing else changes. An RNN consumes tokens in order, so order is built into its computation. Attention must be told the order via position encodings or relative-position mechanisms.
2. Scores are sums of d_k products of unit-variance entries, so their standard deviation is √d_k. Large scores saturate the softmax into one-hot rows, where the Jacobian diag(a) − aaᵀ vanishes and learning stalls. Dividing by √d_k restores unit spread.
3. Each row sums to 1 (over allowed keys), so each output is a convex combination of the value rows: it lies in their convex hull.
4. All three are X times a learned matrix (W_Q, W_K, W_V). The three roles want different subspaces: what I look for, what I advertise, what I hand over; separate projections also let the score matrix be asymmetric.
5. The n² term is bigger than n d² only when n is large relative to d; for moderate n the layer is a handful of dense matmuls that run in parallel, while an RNN is n forced-sequential steps with low GPU utilization.

</details>

## References

- Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. *Attention Is All You Need.* NeurIPS 2017. https://arxiv.org/abs/1706.03762
- Bahdanau, Cho, Bengio. *Neural Machine Translation by Jointly Learning to Align and Translate.* 2014. https://arxiv.org/abs/1409.0473
- Luong, Pham, Manning. *Effective Approaches to Attention-based Neural Machine Translation.* 2015. https://arxiv.org/abs/1508.04025
- Bengio, Simard, Frasconi. *Learning long-term dependencies with gradient descent is difficult.* IEEE TNN 1994. https://ieeexplore.ieee.org/document/279181
- Elhage et al. *A Mathematical Framework for Transformer Circuits.* 2021. https://transformer-circuits.pub/2021/framework
- Olsson et al. *In-context Learning and Induction Heads.* 2022. https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html
- Voita et al. *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned.* ACL 2019. https://aclanthology.org/P19-1580
- Bhojanapalli et al. *Low-Rank Bottleneck in Multi-head Attention Models.* ICML 2020. https://proceedings.mlr.press/v119/bhojanapalli20a.html
- Dong, Cordonnier, Loukas. *Attention is not all you need: pure attention loses rank doubly exponentially with depth.* ICML 2021. https://proceedings.mlr.press/v139/dong21a.html
- Xiao et al. *Efficient Streaming Language Models with Attention Sinks.* 2023. https://arxiv.org/abs/2309.17453
- Shazeer. *Fast Transformer Decoding: One Write-Head is All You Need.* 2019. https://arxiv.org/abs/1911.02150
- Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* 2023. https://arxiv.org/abs/2305.13245
- Xiong et al. *On Layer Normalization in the Transformer Architecture.* ICML 2020. https://proceedings.mlr.press/v119/xiong20b.html
- Tsai et al. *Transformer Dissection: An Unified Understanding for Transformer's Attention via the Lens of Kernel.* EMNLP 2019. https://aclanthology.org/D19-1443
- Dao et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* 2022. https://arxiv.org/abs/2205.14135
- Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* 2021. https://arxiv.org/abs/2104.09864
- Dehghani et al. *Scaling Vision Transformers to 22 Billion Parameters.* ICML 2023. https://proceedings.mlr.press/v202/dehghani23a.html
- Graves, Wayne, Danihelka. *Neural Turing Machines.* 2014. https://arxiv.org/abs/1410.5401
- Jain, Wallace. *Attention is not Explanation.* NAACL 2019. https://aclanthology.org/N19-1357
- Wiegreffe, Pinter. *Attention is not not Explanation.* EMNLP 2019. https://aclanthology.org/D19-1437
- Zhang et al. *Dive into Deep Learning*, attention chapters. https://d2l.ai/chapter_attention-mechanisms-and-transformers/
- Weng, L. *Attention? Attention!* 2018. https://lilianweng.github.io/posts/2018-06-24-attention/
- Alammar, J. *The Illustrated Transformer.* https://jalammar.github.io/illustrated-transformer/
- Sanderson, G. *Attention in transformers, step-by-step.* 3Blue1Brown, 2024. https://www.3blue1brown.com/lessons/attention/
- Karpathy, A. *minGPT.* https://github.com/karpathy/minGPT

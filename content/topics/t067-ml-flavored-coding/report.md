# ML-flavored coding: softmax, k-means, attention

**Part:** 02 Data Structures & Algorithms (Coding Interviews) > Interview Patterns & Practice
**Prereq:** 04 Classical Machine Learning > Clustering foundations & k-means; 06 Sequence Models & Transformers > Self-attention from first principles
**Status:** done
**Started:** 2026-12-21
**Method:** Read primary sources (Vaswani 2017, Arthur & Vassilvitskii 2007, Goodfellow ch. 6, CS231n, sklearn and PyTorch docs), derived every formula, checked every number with numpy

## The pattern behind the question

"Implement softmax", "write k-means", "code attention" are not three unrelated problems. They are one shape of problem: a short mathematical definition that you must turn into correct, stable, vectorized code, then defend.

The interviewer checks the same five things each time:

1. Do you know the definition exactly, and the shapes of every tensor?
2. Do you handle the numerics: overflow, underflow, empty clusters, fully masked rows?
3. Can you vectorize, instead of looping in Python over samples?
4. Can you state the cost and the convergence story?
5. Can you test your own code on a tiny example you can check by hand?

A strong answer has six beats: restate the definition and shapes → write the brute-force version → vectorize → make it numerically safe → check 2-4 hand numbers → state complexity and edge cases. The three sections below each follow those beats.

## Softmax

### Definition

For a vector z of n scores (logits):

    softmax(z)_i = exp(z_i) / sum_j exp(z_j)

The output is a probability distribution: every entry lies in (0, 1) and the entries sum to 1. The order of the inputs is preserved, so softmax is a smooth version of argmax (Wikipedia, Softmax function: https://en.wikipedia.org/wiki/Softmax_function; Goodfellow, Deep Learning ch. 6.2.2.3: https://www.deeplearningbook.org/contents/mlp.html).

Two properties do all the work in practice:

- **Shift invariance:** softmax(z + c) = softmax(z) for any constant c, because exp(z_i + c) = exp(z_i) exp(c) and the factor cancels top and bottom.
- **Temperature:** softmax(z / T) sharpens toward the one-hot argmax as T → 0 and flattens toward uniform as T → ∞. Distillation trains a student on a teacher's soft targets at a raised temperature (Hinton, Vinyals & Dean 2015: https://arxiv.org/abs/1503.02531).

### Why you subtract the max

If one logit is large, exp overflows to `inf`, and `inf / inf` is `nan`. The limits:

- float64 overflows at z ≈ 709.8 (ln of 1.8e308). `np.exp(700)` is 1.01e304, still fine; `np.exp(710)` is `inf`.
- float32 overflows at z ≈ 88.7 (ln of 3.4e38). `np.exp(np.float32(100))` is already `inf`.

Subtracting the maximum makes the largest exponent exactly 0, so every `exp` lies in (0, 1] and the denominator lies in [1, n]: overflow is impossible, and shift invariance says the answer did not change. Underflow is harmless: `exp(-745)` is 0 in float64, so a tiny probability becomes exactly 0 rather than `nan`. The rule to say out loud: **underflow to 0 is acceptable, overflow to inf is not.**

<figure class="dg">
<svg viewBox="0 0 520 190" role="img" aria-label="Softmax in four steps on logits 2, 1, 0. Subtract the max 2 to get 0, -1, -2. Exponentiate to get 1, 0.368, 0.135. Divide by their sum 1.503 to get 0.665, 0.245, 0.090, which sum to 1.">
<defs><marker id="d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">softmax: shift, exp, normalize</text>
<text class="s m" x="65" y="46" text-anchor="middle">logits z</text>
<text class="s m" x="195" y="46" text-anchor="middle">z - max</text>
<text class="s m" x="325" y="46" text-anchor="middle">exp</text>
<text class="s m" x="455" y="46" text-anchor="middle">divide by sum</text>
<rect class="bx" x="20" y="58" width="90" height="26"/><text class="mono" x="65" y="76" text-anchor="middle">2</text>
<rect class="bx" x="20" y="90" width="90" height="26"/><text class="mono" x="65" y="108" text-anchor="middle">1</text>
<rect class="bx" x="20" y="122" width="90" height="26"/><text class="mono" x="65" y="140" text-anchor="middle">0</text>
<rect class="bx" x="150" y="58" width="90" height="26"/><text class="mono" x="195" y="76" text-anchor="middle">0</text>
<rect class="bx" x="150" y="90" width="90" height="26"/><text class="mono" x="195" y="108" text-anchor="middle">-1</text>
<rect class="bx" x="150" y="122" width="90" height="26"/><text class="mono" x="195" y="140" text-anchor="middle">-2</text>
<rect class="bx" x="280" y="58" width="90" height="26"/><text class="mono" x="325" y="76" text-anchor="middle">1</text>
<rect class="bx" x="280" y="90" width="90" height="26"/><text class="mono" x="325" y="108" text-anchor="middle">0.368</text>
<rect class="bx" x="280" y="122" width="90" height="26"/><text class="mono" x="325" y="140" text-anchor="middle">0.135</text>
<rect class="bxa" x="410" y="58" width="90" height="26"/><text class="mono" x="455" y="76" text-anchor="middle">0.665</text>
<rect class="bxa" x="410" y="90" width="90" height="26"/><text class="mono" x="455" y="108" text-anchor="middle">0.245</text>
<rect class="bxa" x="410" y="122" width="90" height="26"/><text class="mono" x="455" y="140" text-anchor="middle">0.090</text>
<path class="ln" d="M112,103 H146" marker-end="url(#d1a)"/>
<path class="ln" d="M242,103 H276" marker-end="url(#d1a)"/>
<path class="ln" d="M372,103 H406" marker-end="url(#d1a)"/>
<text class="s m" x="195" y="172" text-anchor="middle">max = 2</text>
<text class="s m" x="325" y="172" text-anchor="middle">sum = 1.503</text>
<text class="s m" x="455" y="172" text-anchor="middle">sum = 1</text>
</svg>
<figcaption>The safe pipeline on z = (2, 1, 0): subtracting the max changes nothing mathematically, exp never overflows, and the last column is a probability distribution.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 520 220" role="img" aria-label="Number line of the logit z. In float32 exp stays finite until 88.7 and returns inf after it; in float64 it stays finite until 709.8. Bars for each precision show the finite range and the inf range.">
<defs><marker id="d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">where exp overflows</text>
<path class="ln" d="M60,80 H490" marker-end="url(#d2a)"/>
<path class="ln" d="M275,74 V86"/>
<path class="ln" d="M299,74 V86"/>
<path class="ln" d="M466,74 V86"/>
<text class="s m" x="275" y="102" text-anchor="middle">0</text>
<text class="s m" x="299" y="102" text-anchor="middle">88.7</text>
<text class="s m" x="466" y="102" text-anchor="middle">709.8</text>
<text class="s m" x="488" y="70" text-anchor="end">z</text>
<path class="gr dash" d="M299,108 V204"/>
<path class="gr dash" d="M466,108 V204"/>
<text class="mono s" x="24" y="142">f32</text>
<rect class="bxo" x="60" y="128" width="239" height="20"/>
<rect class="bxw" x="299" y="128" width="191" height="20"/>
<text class="s m" x="180" y="143" text-anchor="middle">finite</text>
<text class="s m" x="395" y="143" text-anchor="middle">inf</text>
<text class="mono s" x="24" y="176">f64</text>
<rect class="bxo" x="60" y="162" width="406" height="20"/>
<rect class="bxw" x="466" y="162" width="24" height="20"/>
<text class="s m" x="263" y="177" text-anchor="middle">finite</text>
</svg>
<figcaption>exp is finite up to about 88.7 in float32 and 709.8 in float64; past the line it returns inf. Far to the left it underflows to 0 instead, which is harmless.</figcaption>
</figure>

### Gradient

The Jacobian is J = diag(p) - p pᵀ. Every row sums to zero because the outputs always sum to 1, so J is singular and only n - 1 directions matter (checked numerically: row sums are 0).

With cross-entropy L = -log p_y on top, the chain rule collapses to a famously clean result:

    dL/dz = p - y        (y is the one-hot label)

This is why frameworks fuse the two: `torch.nn.CrossEntropyLoss` takes raw logits, not probabilities (PyTorch docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html; CS231n: https://cs231n.github.io/linear-classify/). Worked example: z = (2, 1, 0) gives p = (0.6652, 0.2447, 0.0900). With y = 1, the loss is 1.4076 and the gradient is (0.6652, -0.7553, 0.0900).

### Code

```python
import numpy as np

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)   # shift: no overflow, same answer
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)
```

`keepdims=True` is essential: it keeps the (n, 1) shape so the subtraction and division broadcast along rows of a matrix. `axis=-1` means "the class or key axis". For log-probabilities use `logsumexp` instead of taking `log(softmax(z))`, so you never lose small values to underflow (SciPy: https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html).

Edge cases to mention: an empty array; a row of all `-inf` (masked everything) gives `nan` unless you special-case it; very long vectors are fine because the max shift bounds every term.

## k-means

### Objective

Given n points X in R^d and a desired count k, k-means minimizes the **inertia** (within-cluster sum of squares):

    J = sum_i || x_i - mu_{c(i)} ||^2

where c(i) is the cluster of point i and mu_j is its center. The problem is NP-hard in general (Wikipedia, k-means clustering: https://en.wikipedia.org/wiki/K-means_clustering).

### Lloyd's algorithm

1. Seed k centers.
2. Assign every point to its nearest center.
3. Move every center to the mean of the points assigned to it.
4. Repeat until labels (or centers) stop changing.

**Why it stops:** each step can only lower J. The assignment step picks the nearest center, which minimizes each point's term; the update step uses the mean, which is exactly the minimizer of a sum of squares over a fixed group. J is bounded below by 0 and there are finitely many assignments, so Lloyd's algorithm terminates. It only reaches a **local** optimum, which is why the seeding and the restarts matter.

**Cost:** one iteration is O(n k d): every point is compared with every center. T iterations give O(n k T) on average (sklearn user guide: https://scikit-learn.org/stable/modules/clustering.html#k-means). The worst case is far worse: sklearn's KMeans page quotes O(n^(k+2/p)) for n samples and p features (https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html).

**Seeding: k-means++.** Choose the first center uniformly at random. Choose each next center x with probability proportional to D(x)^2, the squared distance to the nearest center chosen so far. Arthur and Vassilvitskii prove E[phi] <= 8 (ln k + 2) phi_OPT, i.e. the result is O(log k)-competitive with the optimum in expectation (k-means++ paper: https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf; Wikipedia: https://en.wikipedia.org/wiki/K-means%2B%2B). The greedy variant draws several candidates per step and keeps the one that lowers the potential most; sklearn does exactly this with `n_local_trials`.

<figure class="dg">
<svg viewBox="0 0 520 320" role="img" aria-label="Two scatter plots of the same four points. On the left, centers sit on two of the points and the inertia is 3.0. On the right, after two assignment and update steps, the centers are at the middle of each pair and the inertia is 1.5.">
<defs><marker id="d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">k-means on 4 points, k = 2</text>
<text class="s m" x="130" y="44" text-anchor="middle">start: centers on 2 points</text>
<text class="s m" x="392" y="44" text-anchor="middle">after 2 steps: converged</text>
<path class="ln" d="M35,250 H225" marker-end="url(#d3a)"/>
<path class="ln" d="M35,250 V60" marker-end="url(#d3a)"/>
<circle class="bxa" cx="65" cy="220" r="7"/>
<circle class="bxa" cx="95" cy="220" r="7"/>
<circle class="bxo" cx="155" cy="160" r="7"/>
<circle class="bxo" cx="185" cy="130" r="7"/>
<path class="la" d="M55,220 H75 M65,210 V230"/>
<path class="lo" d="M175,130 H195 M185,120 V140"/>
<text class="s m" x="78" y="244">c1</text>
<text class="s m" x="198" y="146">c2</text>
<path class="ln" d="M297,250 H487" marker-end="url(#d3a)"/>
<path class="ln" d="M297,250 V60" marker-end="url(#d3a)"/>
<circle class="bxa" cx="327" cy="220" r="7"/>
<circle class="bxa" cx="357" cy="220" r="7"/>
<circle class="bxo" cx="417" cy="160" r="7"/>
<circle class="bxo" cx="447" cy="130" r="7"/>
<path class="la" d="M332,220 H352 M342,210 V230"/>
<path class="lo" d="M422,145 H442 M432,135 V155"/>
<text class="s m" x="355" y="244">c1</text>
<text class="s m" x="445" y="142">c2</text>
<text class="mono" x="130" y="285" text-anchor="middle">J = 3.0</text>
<text class="mono" x="392" y="285" text-anchor="middle">J = 1.5</text>
<text class="s m" x="20" y="310">circles: points (color = cluster), plus: center</text>
</svg>
<figcaption>The same four points before and after Lloyd's steps: assigning to the nearest center and averaging within each cluster cuts the inertia from 3.0 to 1.5, the global optimum here.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Flow of Lloyd's loop: seed centers, assign points to the nearest center, move each center to the mean of its points, check whether the inertia changed. If yes, go back to assignment; if no, stop.">
<defs><marker id="d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Lloyd's loop</text>
<rect class="bxa" x="110" y="40" width="240" height="42" rx="6"/>
<text x="230" y="66" text-anchor="middle">seed k centers (k-means++)</text>
<rect class="bx" x="110" y="106" width="240" height="42" rx="6"/>
<text x="230" y="132" text-anchor="middle">assign to nearest center</text>
<rect class="bx" x="110" y="172" width="240" height="42" rx="6"/>
<text x="230" y="198" text-anchor="middle">center = mean of its points</text>
<rect class="bxw" x="110" y="238" width="240" height="42" rx="6"/>
<text x="230" y="264" text-anchor="middle">inertia changed?</text>
<path class="ln" d="M230,84 V102" marker-end="url(#d4a)"/>
<path class="ln" d="M230,150 V168" marker-end="url(#d4a)"/>
<path class="ln" d="M230,216 V234" marker-end="url(#d4a)"/>
<path class="ln" d="M110,259 H65 V127 H106" marker-end="url(#d4a)"/>
<text class="s m" x="74" y="200">yes</text>
<path class="ln" d="M352,259 H400" marker-end="url(#d4a)"/>
<text class="s m" x="360" y="250">no</text>
<text class="s m" x="404" y="263">done</text>
</svg>
<figcaption>Every pass through the loop lowers the inertia; it ends when an assignment or update changes nothing. Seeding decides which local optimum you land in.</figcaption>
</figure>

### Worked example

Points (1, 1), (2, 1), (4, 3), (5, 4), k = 2, starting centers (1, 1) and (5, 4):

- **Assign:** the first two points are nearest to (1, 1), the last two to (5, 4) → labels (0, 0, 1, 1), and J = 0 + 1 + 2 + 0 = 3.0.
- **Update:** centers become (1.5, 1) and (4.5, 3.5).
- **Assign again:** same labels, and J = 0.25 + 0.25 + 0.5 + 0.5 = 1.5.
- **Update:** the means do not move, so it stops at J = 1.5, the global optimum for these points.

### Code

```python
import numpy as np

def kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        d = ((X[:, None] - C) ** 2).sum(-1)          # (n, k) squared distances
        lab = d.argmin(1)
        new = np.array([X[lab == j].mean(0) for j in range(k)])
        if np.allclose(new, C):
            break
        C = new
    return lab, C, d[np.arange(len(X)), lab].sum()
```

The broadcasting form `(X[:, None] - C)` builds an (n, k, d) temporary: clear and fine in an interview, but memory-hungry. At scale use the identity ||x - c||^2 = ||x||^2 - 2 x·c + ||c||^2, one matrix multiply, or Elkan's triangle-inequality pruning, which is why sklearn can be much faster than the naive loop.

Things to say about production use: run several restarts (`n_init`) and keep the lowest inertia; handle empty clusters by reassigning the farthest point (sklearn relocates points into empty clusters); standardize features first, since Euclidean distance weighs every coordinate the same; pick k with the elbow plot or silhouette score.

## Attention

### Definition and shapes

For one query row q of width d_k against keys K (T_k x d_k) and values V (T_k x d_v):

    s_j = q . k_j / sqrt(d_k)        scores, length T_k
    a   = softmax(s)                weights, sum to 1
    o   = sum_j a_j v_j = a V        output, width d_v

Stacked over all queries:

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

with Q (T_q x d_k), K (T_k x d_k), V (T_k x d_v). The score matrix is (T_q x T_k) and the output is (T_q x d_v). Each head costs O(T_q T_k d_k); self-attention with T_q = T_k = T costs O(T^2 d) time and O(T^2) memory for the score matrix, versus O(T d^2) time for a recurrent layer (Vaswani et al. 2017, Table 1: https://arxiv.org/abs/1706.03762).

### Why sqrt(d_k)

If the entries of q and k are independent with mean 0 and variance 1, then q·k has mean 0 and variance d_k. Large scores saturate the softmax: one weight goes to 1, the rest to 0, and the Jacobian diag(p) - ppᵀ collapses toward zero, so gradients vanish. Dividing by sqrt(d_k) restores unit variance and keeps the softmax in its responsive range (Vaswani et al., section 3.2.1).

### Masking

Additive masks set disallowed scores to -inf before the softmax, so their weights become exactly 0:

- **Causal mask:** s_ij = -inf for j > i. Row i can only see keys 0..i.
- **Padding mask:** -inf on pad positions so they never receive weight.

A row that is entirely masked produces softmax of all -inf, which is `nan`. Guard it (e.g. `torch.nan_to_num`, or skip padded rows).

<figure class="dg">
<svg viewBox="0 0 520 200" role="img" aria-label="Left: a 3 by 3 score grid where cells above the diagonal are minus infinity. Right: the same grid after softmax per row. Row 0 is 1, 0, 0; row 1 is 0.119, 0.881, 0; row 2 is 0.042, 0.114, 0.844.">
<defs><marker id="d5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">causal attention, 3 tokens</text>
<text class="s m" x="129" y="48" text-anchor="middle">S = QK^T / sqrt(dk)</text>
<text class="s m" x="379" y="48" text-anchor="middle">A = softmax per row</text>
<rect class="bx" x="106" y="60" width="46" height="36"/><text class="mono s" x="129" y="83" text-anchor="middle">1</text>
<rect class="bxw" x="152" y="60" width="46" height="36"/><text class="mono s wa" x="175" y="83" text-anchor="middle">-inf</text>
<rect class="bxw" x="198" y="60" width="46" height="36"/><text class="mono s wa" x="221" y="83" text-anchor="middle">-inf</text>
<rect class="bx" x="106" y="96" width="46" height="36"/><text class="mono s" x="129" y="119" text-anchor="middle">2</text>
<rect class="bx" x="152" y="96" width="46" height="36"/><text class="mono s" x="175" y="119" text-anchor="middle">4</text>
<rect class="bxw" x="198" y="96" width="46" height="36"/><text class="mono s wa" x="221" y="119" text-anchor="middle">-inf</text>
<rect class="bx" x="106" y="132" width="46" height="36"/><text class="mono s" x="129" y="155" text-anchor="middle">0</text>
<rect class="bx" x="152" y="132" width="46" height="36"/><text class="mono s" x="175" y="155" text-anchor="middle">1</text>
<rect class="bx" x="198" y="132" width="46" height="36"/><text class="mono s" x="221" y="155" text-anchor="middle">3</text>
<rect class="bxo" x="310" y="60" width="46" height="36"/><text class="mono s" x="333" y="83" text-anchor="middle">1</text>
<rect class="bx" x="356" y="60" width="46" height="36"/><text class="mono s m" x="379" y="83" text-anchor="middle">0</text>
<rect class="bx" x="402" y="60" width="46" height="36"/><text class="mono s m" x="425" y="83" text-anchor="middle">0</text>
<rect class="bxo" x="310" y="96" width="46" height="36"/><text class="mono s" x="333" y="119" text-anchor="middle">0.119</text>
<rect class="bxo" x="356" y="96" width="46" height="36"/><text class="mono s" x="379" y="119" text-anchor="middle">0.881</text>
<rect class="bx" x="402" y="96" width="46" height="36"/><text class="mono s m" x="425" y="119" text-anchor="middle">0</text>
<rect class="bxo" x="310" y="132" width="46" height="36"/><text class="mono s" x="333" y="155" text-anchor="middle">0.042</text>
<rect class="bxo" x="356" y="132" width="46" height="36"/><text class="mono s" x="379" y="155" text-anchor="middle">0.114</text>
<rect class="bxo" x="402" y="132" width="46" height="36"/><text class="mono s" x="425" y="155" text-anchor="middle">0.844</text>
<text class="s m" x="92" y="83" text-anchor="end">i=0</text>
<text class="s m" x="92" y="119" text-anchor="end">i=1</text>
<text class="s m" x="92" y="155" text-anchor="end">i=2</text>
<text class="s m" x="296" y="83" text-anchor="end">i=0</text>
<text class="s m" x="296" y="119" text-anchor="end">i=1</text>
<text class="s m" x="296" y="155" text-anchor="end">i=2</text>
<text class="s m" x="129" y="184" text-anchor="middle">j=0</text>
<text class="s m" x="175" y="184" text-anchor="middle">j=1</text>
<text class="s m" x="221" y="184" text-anchor="middle">j=2</text>
<text class="s m" x="333" y="184" text-anchor="middle">j=0</text>
<text class="s m" x="379" y="184" text-anchor="middle">j=1</text>
<text class="s m" x="425" y="184" text-anchor="middle">j=2</text>
<path class="ln" d="M258,114 H304" marker-end="url(#d5a)"/>
</svg>
<figcaption>Masking sets the future to -inf, so after the row-wise softmax each row is a distribution over the tokens seen so far (row 1 is softmax of (2, 4) = (0.119, 0.881)).</figcaption>
</figure>

### Implementation notes

- **Multi-head:** h heads split d_model into d_k = d_v = d_model / h. The base Transformer uses d_model = 512, h = 8, d_k = d_v = 64.
- **Do not materialize the T x T matrix** when you can fuse. PyTorch exposes `scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, ...)` (https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), which dispatches to an efficient backend; FlashAttention computes exact attention by tiling the matrices in on-chip memory and never writing the full score matrix to HBM, so memory grows linearly in T instead of quadratically (Dao et al. 2022: https://arxiv.org/abs/2205.14135).
- **Batch shapes:** in a real model the tensors are (B, H, T, d_k). Say the shapes out loud before writing code; most bugs in attention are shape or mask-orientation bugs.
- **Lineage:** Bahdanau, Cho and Bengio (2015) added additive attention so a decoder could search over the encoder states instead of squeezing them into one vector (https://arxiv.org/abs/1409.0473); dot-product attention replaced the small MLP with the QK^T product.

### Code

```python
import numpy as np

def softmax(z, axis=-1):
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)

def attention(Q, K, V, causal=False):
    S = Q @ K.T / np.sqrt(Q.shape[-1])              # (Tq, Tk)
    if causal:
        S = np.where(np.tril(np.ones_like(S, bool)), S, -np.inf)
    return softmax(S, axis=-1) @ V                  # (Tq, dv)
```

## The answer checklist

- Restate the definition, the shapes and the units (logits vs probabilities).
- Write the brute-force version first (a loop), then vectorize it.
- Stabilize: subtract the max, mask with -inf, guard empty clusters and all-masked rows.
- Test on tiny numbers you can compute by hand (2 or 3 points, 2 or 3 tokens).
- State the complexity: O(n k d T) for k-means, O(T^2 d) for attention, O(n) for softmax.
- Name the edge cases and the production variant: k-means++ and n_init, FlashAttention and SDPA, logsumexp and fused cross-entropy.

## Sources

- Vaswani et al., *Attention Is All You Need* (2017): https://arxiv.org/abs/1706.03762
- Bahdanau, Cho, Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* (2015): https://arxiv.org/abs/1409.0473
- Dao et al., *FlashAttention* (2022): https://arxiv.org/abs/2205.14135
- Hinton, Vinyals, Dean, *Distilling the Knowledge in a Neural Network* (2015): https://arxiv.org/abs/1503.02531
- Arthur, Vassilvitskii, *k-means++: The Advantages of Careful Seeding* (2007): https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf
- scikit-learn, KMeans API: https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
- scikit-learn, Clustering user guide: https://scikit-learn.org/stable/modules/clustering.html#k-means
- Goodfellow, Bengio, Courville, *Deep Learning*, ch. 6: https://www.deeplearningbook.org/contents/mlp.html
- CS231n, *Linear classification* notes: https://cs231n.github.io/linear-classify/
- PyTorch, `softmax`: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html
- PyTorch, `scaled_dot_product_attention`: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- PyTorch, `CrossEntropyLoss`: https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
- SciPy, `logsumexp`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html
- Wikipedia, *Softmax function*: https://en.wikipedia.org/wiki/Softmax_function
- Wikipedia, *k-means clustering*: https://en.wikipedia.org/wiki/K-means_clustering
- Wikipedia, *k-means++*: https://en.wikipedia.org/wiki/K-means%2B%2B

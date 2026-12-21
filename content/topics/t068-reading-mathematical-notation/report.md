# 68 — Reading mathematical notation

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Mathematical notation in ML papers is a compression scheme. Each symbol is a code word doing one of four jobs: a **font** says what kind of object it is (scalar, vector, matrix, tensor); a **letter** names a role (Greek letters for parameters and hyperparameters); a **sub- or superscript** binds an index or selects a version; an **operator** says what to do with the object. Nobody hands you the decompression table, so `Attention(Q, K, V) = softmax(QKᵀ/√dₖ)V` looks hostile until you decode it token by token.

This note builds the table. It starts from the attention formula and decodes it completely: every symbol, its type, its shape, its job. Then it walks the notation families that cover most of ML: object types, Greek letters, sub- and superscripts, decorators, Σ and Π, functions and optimization, norms. It closes with the adjacent dialects (probability, calculus, fancy fonts, Einstein summation, logs).

The useful habit is to ask four questions of every symbol:

1. **Type and shape** — scalar, vector, matrix, tensor; what are the axes?
2. **Role** — data, parameter, hyperparameter, index, or constant?
3. **Binding** — is this index summed over (bound) or carried along (free)?
4. **Overload** — which of this symbol's several meanings fits this context?

Answer those four and the formula usually reads like code.

## The running example: decoding the attention formula

The formula, from Vaswani et al., *Attention Is All You Need* (2017), equation (1):

```text
Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V
```

Symbol by symbol:

- **Q, K, V** are capital letters, so matrices. The paper stacks a whole set of queries into one matrix: one row per token. The same for keys and values.
- **Kᵀ** is K transposed: rows and columns swap. A transpose is not an exponent. It is there so the inner dimensions line up for the matrix product.
- **QKᵀ** is a matrix product. Entry (i, j) is the dot product of query row i with key row j: `S_ij = Σ_r Q_ir K_jr`. The shared index r is summed away, so the result is n × n: one score for every (query, key) pair.
- **dₖ** is a scalar: the dimension of each key vector (64 in the paper). The subscript k is a *label* ("of the keys"), not an index running over anything.
- **√dₖ** is the square root of that scalar.
- **softmax** is applied to the n × n score matrix, row by row: `softmax(z)_i = e^{z_i} / Σ_j e^{z_j}`. Each row becomes a probability distribution over the keys, so each row sums to 1.
- **× V** multiplies the n × n weights by the n × dᵥ value matrix. Row i of the output is `Σ_j P_ij V_j`: a weighted average of the value vectors, where query i decides the weights.

Shapes make the formula checkable. Toy example with n = 4 tokens, dₖ = 3, dᵥ = 2:

| Step | Expression | Shape |
|---|---|---|
| queries | Q | 4 × 3 |
| keys | K | 4 × 3 |
| transposed keys | Kᵀ | 3 × 4 |
| scores | QKᵀ | 4 × 4 |
| weights | softmax(QKᵀ/√dₖ) | 4 × 4 |
| values | V | 4 × 2 |
| output | weights · V | 4 × 2 |

The inner dimensions 3 and 4 cancel in turn: (4×3)(3×4) → 4×4, then (4×4)(4×2) → 4×2. One row per token survives all the way through. In the real model d_model = 512, h = 8 heads, dₖ = dᵥ = d_model/h = 64.

Why divide by √dₖ? The paper's footnote gives the argument: if the components of q and k are independent with mean 0 and variance 1, then their dot product `q·k = Σ_i q_i k_i` has mean 0 and variance dₖ. Dividing by √dₖ brings the variance back to 1, which keeps softmax out of the saturated region where its gradient is tiny.

The same paper writes multi-head attention with every overload switched on at once:

```text
head_i      = Attention(Q W_i^Q, K W_i^K, V W_i^V)
MultiHead   = Concat(head_1, ..., head_h) W^O
W_i^Q       ∈ ℝ^{d_model × d_k}
```

`W_i^Q` is `(W^Q)_i`: the base matrix W for queries, head i. The superscript labels the role, the subscript selects the head. `∈` means "is an element of", ℝ is the reals (blackboard bold), and the superscript on ℝ is a Cartesian power giving dimension, not an exponent. `Concat` glues the h output matrices side by side along the feature axis, and W^O projects back to d_model.

As code:

```python
def attention(Q, K, V):
    dk = Q.shape[-1]
    S = Q @ K.transpose(-2, -1) / np.sqrt(dk)   # n x n scores
    P = softmax(S, axis=-1)                     # each row sums to 1
    return P @ V                               # n x dv
```

<figure class="dg">
<svg viewBox="0 0 480 430" role="img" aria-label="Attention data flow with toy shapes: Q is 4 by 3 and K transpose is 3 by 4, their product is 4 by 4. Divide by root d k, softmax each row, then multiply by V which is 4 by 2, giving a 4 by 2 output.">
<defs><marker id="p68r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="18">toy: n = 4 tokens, dₖ = 3, dᵥ = 2</text>
<rect class="bxa" x="50" y="34" width="110" height="44" rx="5"/>
<text class="mono" x="105" y="52" text-anchor="middle">Q</text>
<text class="mono" x="105" y="68" text-anchor="middle">4 × 3</text>
<rect class="bxa" x="200" y="34" width="110" height="44" rx="5"/>
<text class="mono" x="255" y="52" text-anchor="middle">Kᵀ</text>
<text class="mono" x="255" y="68" text-anchor="middle">3 × 4</text>
<path class="la" d="M105,78 C105,92 150,90 150,98" marker-end="url(#p68r3a)"/>
<path class="la" d="M255,78 C255,92 210,90 210,98" marker-end="url(#p68r3a)"/>
<rect class="bx" x="90" y="100" width="180" height="44" rx="5"/>
<text class="mono" x="180" y="118" text-anchor="middle">QKᵀ scores</text>
<text class="mono" x="180" y="134" text-anchor="middle">4 × 4</text>
<text class="s m" x="280" y="118">inner 3s match</text>
<text class="s m" x="280" y="134">→ 4 × 4</text>
<path class="la" d="M180,144 V162" marker-end="url(#p68r3a)"/>
<rect class="bx" x="90" y="164" width="180" height="32" rx="5"/>
<text class="mono" x="180" y="184" text-anchor="middle">÷ √dₖ (a scalar)</text>
<path class="la" d="M180,196 V214" marker-end="url(#p68r3a)"/>
<rect class="bxo" x="90" y="216" width="180" height="44" rx="5"/>
<text class="mono" x="180" y="234" text-anchor="middle">softmax, row by row</text>
<text class="mono" x="180" y="250" text-anchor="middle">4 × 4, rows sum to 1</text>
<text class="s m" x="280" y="234">each row is a</text>
<text class="s m" x="280" y="250">distribution over keys</text>
<path class="la" d="M180,260 V278" marker-end="url(#p68r3a)"/>
<rect class="bx" x="90" y="280" width="180" height="32" rx="5"/>
<text class="mono" x="180" y="300" text-anchor="middle">weights × V</text>
<rect class="bxa" x="330" y="280" width="120" height="44" rx="5"/>
<text class="mono" x="390" y="298" text-anchor="middle">V</text>
<text class="mono" x="390" y="314" text-anchor="middle">4 × 2</text>
<path class="la" d="M330,302 H274" marker-end="url(#p68r3a)"/>
<path class="la" d="M180,312 V330" marker-end="url(#p68r3a)"/>
<rect class="bxo" x="90" y="332" width="180" height="44" rx="5"/>
<text class="mono" x="180" y="350" text-anchor="middle">output</text>
<text class="mono" x="180" y="366" text-anchor="middle">4 × 2</text>
<text class="s m" x="280" y="350">one blended value</text>
<text class="s m" x="280" y="366">row per token</text>
<text class="s mono m" x="20" y="408">4×3 · 3×4 → 4×4, then 4×4 · 4×2 → 4×2</text>
</svg>
<figcaption>Follow the shapes: the inner dimensions cancel in turn, and every step keeps one row per token.</figcaption>
</figure>

## The alphabet: scalars, vectors, matrices, tensors

The first convention is typographic: the look of a symbol signals the object.

| Symbol | Object | Order (axes) | Index form | Code shape |
|---|---|---|---|---|
| *x* (italic) | scalar | 0 | none | `()` |
| **x** (bold) | vector | 1 | `x[i]` | `(n,)` |
| **X** (bold cap) | matrix | 2 | `X[i][j]` | `(m, n)` |
| 𝒳 (calligraphic) | tensor | 3+ | `X[b][i][j]` | `(b, m, n)` |

D2L puts it exactly: "Just as scalars are 0th-order tensors and vectors are 1st-order tensors, matrices are 2nd-order tensors. We denote matrices by bold capital letters", and "a tensor's order (rank) is its number of axes". Order, rank and number of dimensions mean the same thing here: how many indices you need to point at one number.

Three words in this area are overloaded, and each overload costs an hour at some point:

- **Rank.** In tensor speak, rank = number of axes. In linear algebra, the rank of a matrix is the number of linearly independent rows or columns. `np.linalg.matrix_rank` returns the second; `x.ndim` returns the first. A 3-axis tensor can have matrix rank 1.
- **Dimension.** It can mean the length of one axis ("hidden dimension 768"), the number of axes ("a 3-dimensional tensor"), or the dimension of a vector space. `(B, T, C)` has three dimensions in the first sense and is 3-dimensional in the second.
- **Tensor.** In ML, any ndarray is a tensor. In mathematics, a tensor is a multilinear map with transformation rules. The ML use is a loosening of the math word, and almost every paper uses the loosened version.

Row versus column is the other trap. In abstract linear algebra a vector is a column, and `xᵀ` is a row. In deep learning, a batch `X ∈ ℝ^{B×n}` usually has samples as rows; in statistics `X ∈ ℝ^{n×p}` also has samples as rows and features as columns. The only reliable fix is to read the shapes the paper states, or to infer them from the multiplication.

```python
import numpy as np
x = np.array(0.5)          # scalar, shape ()
v = np.array([1., 2., 3.]) # vector, shape (3,)
M = np.zeros((2, 3))       # matrix, shape (2, 3)
T = np.zeros((2, 2, 2))    # tensor, shape (2, 2, 2)
T.ndim, M.shape           # 3, (2, 3)
```

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Four object types left to right: a scalar is one number with no axis, a vector is a list of three numbers with one axis, a matrix is a two by three grid with two axes, and a tensor is three stacked grids with three axes. The index form grows from x to x[i] to X[i][j] to X[b][i][j].">
<text class="h" x="62" y="20" text-anchor="middle">scalar</text>
<text class="h" x="182" y="20" text-anchor="middle">vector</text>
<text class="h" x="302" y="20" text-anchor="middle">matrix</text>
<text class="h" x="422" y="20" text-anchor="middle">tensor</text>
<text class="s m mono" x="62" y="40" text-anchor="middle">italic x</text>
<text class="s m mono" x="182" y="40" text-anchor="middle">bold x</text>
<text class="s m mono" x="302" y="40" text-anchor="middle">bold X</text>
<text class="s m mono" x="422" y="40" text-anchor="middle">curly X</text>
<rect class="bxa" x="40" y="70" width="44" height="30" rx="3"/>
<text class="mono" x="62" y="89.9" text-anchor="middle">0.5</text>
<rect class="bxa" x="162" y="58" width="40" height="24"/>
<text class="mono" x="182" y="75.9" text-anchor="middle">1.0</text>
<rect class="bxa" x="162" y="82" width="40" height="24"/>
<text class="mono" x="182" y="99.9" text-anchor="middle">2.0</text>
<rect class="bxa" x="162" y="106" width="40" height="24"/>
<text class="mono" x="182" y="123.9" text-anchor="middle">3.0</text>
<rect class="bx" x="260" y="70" width="26" height="24"/>
<rect class="bx" x="286" y="70" width="26" height="24"/>
<rect class="bx" x="312" y="70" width="26" height="24"/>
<rect class="bx" x="260" y="94" width="26" height="24"/>
<rect class="bx" x="286" y="94" width="26" height="24"/>
<rect class="bx" x="312" y="94" width="26" height="24"/>
<rect class="bx" x="400" y="62" width="54" height="54"/>
<rect class="bx" x="392" y="70" width="54" height="54"/>
<rect class="bxa" x="384" y="78" width="54" height="54"/>
<path class="gr" d="M402,78 H438 M420,78 V132 M402,96 H438 M402,114 H438"/>
<text class="s" x="62" y="160" text-anchor="middle">0 axes</text>
<text class="s" x="182" y="160" text-anchor="middle">1 axis</text>
<text class="s" x="302" y="160" text-anchor="middle">2 axes</text>
<text class="s" x="422" y="160" text-anchor="middle">3 axes</text>
<text class="s ac mono" x="62" y="182" text-anchor="middle">x</text>
<text class="s ac mono" x="182" y="182" text-anchor="middle">x[i]</text>
<text class="s ac mono" x="302" y="182" text-anchor="middle">X[i][j]</text>
<text class="s ac mono" x="422" y="182" text-anchor="middle">X[b][i][j]</text>
<text class="s m mono" x="62" y="204" text-anchor="middle">()</text>
<text class="s m mono" x="182" y="204" text-anchor="middle">(3,)</text>
<text class="s m mono" x="302" y="204" text-anchor="middle">(2, 3)</text>
<text class="s m mono" x="422" y="204" text-anchor="middle">(2, 2, 2)</text>
<text class="s m" x="240" y="234" text-anchor="middle">order (rank) = number of axes = number of indices</text>
</svg>
<figcaption>Each object type adds one axis and one index; the code shape is the tuple of axis lengths.</figcaption>
</figure>

## Greek letters: the ten that cover 90% of ML

Greek letters look exotic, but the reason for using them is the same as using `i` for a loop counter: convention. These are the ones you will meet constantly:

| Letter | Usual meaning in ML | Also means (check context) |
|---|---|---|
| θ | all learnable parameters | canonical parameter of a distribution |
| α | learning rate | significance level; mixing weight |
| λ | regularization strength | eigenvalue; Poisson rate |
| σ | standard deviation; sigmoid | Σ: summation; Σ: covariance matrix |
| μ | mean | chemical potential (physics) |
| η | learning rate (alternative to α) | natural parameter; noise |
| ε | tiny constant for stability | exploration rate; error term |
| β | Adam momentum coefficients | regression coefficients; Beta distribution |
| γ | discount factor (RL) | BatchNorm scale; Euler constant |
| δ | error term; small change | Kronecker delta; Dirac delta |
| τ | temperature | time constant; quantile level |
| π | 3.14159...; policy (RL) | Π: product operator |

Two conventions do a lot of work:

- **Case matters.** `σ` is a scalar (standard deviation, sigmoid output) while `Σ` is an operator (sum) or an object (covariance matrix). `δ` is a small number or the Kronecker delta, `Δ` is a finite change. `λ` is a scalar, `Λ` is often the diagonal matrix of eigenvalues.
- **Subscripts split a family.** Adam's two decay rates are β₁ and β₂; a Gaussian has μ and σ²; regression has β₀ (intercept), β₁, β₂ (slopes). The letter names the family, the subscript names the member.

Letters are reused across fields without warning. In a paper on sparse coding, `λ` next to `‖w‖₁` is a regularization strength; in a paper on PCA, `λ` next to `v` is an eigenvalue. The same symbol, and one is a hyperparameter while the other is a computed number. Context, units, and the surrounding formula decide.

The attention paper uses several in one page: Adam with β₁ = 0.9, β₂ = 0.98, ε = 10⁻⁹; beam-search length penalty α = 0.6; dropout rate P_drop; label smoothing ε_ls. Those are all hyperparameters, not model parameters, and that distinction is exactly the kind of thing the notation hides.

## Subscripts and superscripts: the triple overload

The same typographic slot carries several unrelated meanings. This is the single biggest source of confusion for engineers reading papers.

| Slot | Meaning | Example | Read as |
|---|---|---|---|
| subscript | index | x_i | `x[i]` |
| subscript | label / name | dₖ, μ_B | "the k one", no loop |
| subscript | time step | h_t | `h` at time t |
| subscript | layer | W_l | layer l's weight |
| superscript | exponent | x², σ² | `x * x` |
| superscript | sample index | x⁽ⁱ⁾ | i-th training example |
| superscript | transpose | Xᵀ, x^⊤ | `X.T` |
| superscript | inverse | W⁻¹ | `np.linalg.inv(W)` |
| superscript | conjugate transpose | xᴴ | `x.conj().T` |
| superscript | layer / iteration | a⁽ˡ⁾ | layer l activation |
| superscript | head | W_i^Q | `(W_Q)[i]` |
| both | feature of sample | x_j⁽ⁱ⁾ | `X[i][j]` |

Huyen Chip's ML interview notes state the deep-learning convention plainly: "A superscript is used for a sample's index. The ith element in the dataset is denoted x(i). A subscript is used for dimension."

Parentheses are the usual disambiguator: `x⁽²⁾` is the second sample, `x²` is x squared. But the convention is not guaranteed. `f⁽²⁾` can mean the second derivative (Lagrange) or the second iterate of f, and `a⁽ˡ⁾` in a neural-net paper is a layer while in a stats paper it might be a moment. `X*` is optimal in optimization but conjugate transpose in some linear algebra texts. `∇` with a subscript (`∇_θ`) means "gradient with respect to θ", which is a different kind of subscript again: it names the variable, not an index.

Stacked indices follow a nested order: `x_j⁽ⁱ⁾` is the j-th feature of the i-th sample, matching `X[i][j]`. Slicing conventions from code leak in too: `A_{:,j}` is column j, `A_{i,:}` is row i, and `A_{ij}` is one element. A paper that writes `A_{:j}` expects you to read a colon as "all".

Einstein notation adds one more twist: in physics, an upper index and a lower index are *different kinds of index* (contravariant vs covariant), so `x²` is the second component, not x squared. ML papers almost never use that convention, but the ambiguity is exactly why Einstein notation warns about it.

When the slot is ambiguous, use this order of attack:

1. Find the paper's notation table (often at the end of the introduction or in an appendix).
2. Infer from shapes: a transpose must appear where a dimension needs to flip; a sample index must range over the dataset size.
3. Parentheses usually mean sample or iteration; bare means power.
4. A subscript on a dimension letter (`dₖ`, `d_v`, `d_model`) is a label.
5. If a variance-like quantity must be positive, `σ²` is a square.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="The superscript slot has four meanings: x with parenthesized 3 is the third sample, x squared is a power, X transpose is a transpose, W to the minus one is an inverse. The subscript slot has two: x i is an index, d k is a label.">
<defs><marker id="p68p2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="84" width="140" height="36" rx="5"/>
<text x="90" y="107" text-anchor="middle">superscript</text>
<rect class="bx" x="200" y="30" width="260" height="28" rx="4"/>
<text class="mono ac" x="214" y="49">x⁽³⁾</text>
<text x="280" y="49">3rd sample (index)</text>
<rect class="bx" x="200" y="66" width="260" height="28" rx="4"/>
<text class="mono ac" x="214" y="85">x²</text>
<text x="280" y="85">power: x times x</text>
<rect class="bx" x="200" y="102" width="260" height="28" rx="4"/>
<text class="mono ac" x="214" y="121">Xᵀ</text>
<text x="280" y="121">transpose: swap rows, cols</text>
<rect class="bx" x="200" y="138" width="260" height="28" rx="4"/>
<text class="mono ac" x="214" y="157">W⁻¹</text>
<text x="280" y="157">inverse</text>
<path class="la" d="M160,102 C178,102 178,44 196,44" marker-end="url(#p68p2a)"/>
<path class="la" d="M160,102 C178,102 178,80 196,80" marker-end="url(#p68p2a)"/>
<path class="la" d="M160,102 C178,102 178,116 196,116" marker-end="url(#p68p2a)"/>
<path class="la" d="M160,102 C178,102 178,152 196,152" marker-end="url(#p68p2a)"/>
<line class="gr" x1="20" y1="182" x2="460" y2="182"/>
<rect class="bxa" x="20" y="196" width="140" height="36" rx="5"/>
<text x="90" y="219" text-anchor="middle">subscript</text>
<rect class="bx" x="200" y="196" width="260" height="28" rx="4"/>
<text class="mono ac" x="214" y="215">xᵢ</text>
<text x="280" y="215">index: x[i]</text>
<rect class="bx" x="200" y="232" width="260" height="28" rx="4"/>
<text class="mono ac" x="214" y="251">dₖ</text>
<text x="280" y="251">label: key size</text>
<path class="la" d="M160,214 C178,214 178,210 196,210" marker-end="url(#p68p2a)"/>
<path class="la" d="M160,214 C178,214 178,246 196,246" marker-end="url(#p68p2a)"/>
<text class="s m" x="20" y="282">Parens on top: sample. No parens: power.</text>
</svg>
<figcaption>One slot, many jobs: read the symbol it sits on and the context to know which job it does.</figcaption>
</figure>

## Decorators: what sits on top of variables

Small marks above a symbol act like adjectives on a noun.

| Mark | Meaning | Example | Also seen as |
|---|---|---|---|
| hat | predicted or estimated | ŷ | x̂ |
| bar | mean / average | x̄ | complex conjugate |
| tilde | noisy, approximate, modified | x̃ | "distributed as" (`X ~ N`) |
| star | optimal | θ* | conjugate; dual |
| dot | time derivative | ẋ | (rare in ML) |
| prime | derivative | f′(x) | a different function f′ |
| double prime | second derivative | f″(x) | |
| underline | vector or lower bound | x̲ | |
| arrow | vector | x⃗ | |
| indicator | 1 if true, else 0 | 1[x > 0], [i = j] | |

Rules that keep the marks readable:

- A hat is an **estimate of the same object**: ŷ has the same type and shape as y. It is not an operation. `ŷ = f_θ(x)` says "this is the model's guess", and the loss compares y with ŷ.
- A bar is a **summary**: x̄ = (1/n)Σxᵢ. Over a vector it is the elementwise mean only if the context says so; often it is the mean of a sample.
- A tilde is a **flag that the object changed**: noisy input in a denoising autoencoder, an approximation, or a random variable. When it sits between two objects (`X ~ N(μ, σ²)`) it is a relation, "is distributed as", not a decoration.
- Decorators stack and nest: `ŷ⁽ⁱ⁾` is the prediction for sample i, `x̄_j` is the mean of feature j, and `θ*_t` is the optimum reached at step t. Parse from the base symbol outward.

## Summation and product notation

The summation operator is a compressed for-loop:

```text
Σ_{i=m}^{n} a_i  =  a_m + a_{m+1} + ... + a_n
```

Anatomy: `i` is the **index** (also called the dummy variable), `m` is the **lower bound** (start), `n` is the **upper bound** (stop), and `a_i` is the **body** (what gets added). Wikipedia: "∑ ... is an enlarged form of the upright capital Greek letter sigma", and "i is the index of summation or dummy variable, a_i is an indexed variable representing each term of the sum; m is the lower bound of summation, and n is the upper bound of summation."

The index is **bound**: it is internal to the sum, and renaming it changes nothing. `Σ_i a_i = Σ_j a_j`. This is the same idea as a local variable in a loop.

The **body extends to the end of the term**, not just the next symbol. `Σ_i a_i + b` means `(Σ_i a_i) + b`, not `Σ_i (a_i + b)`. Parentheses, or the layout of the formula, set the scope. When a paper writes a sum with no parentheses, read the whole product or fraction that follows as the body.

Variants you will see:

```text
Σ_{i<j} A_ij            sum over pairs with a condition
Σ_{x ∈ S} f(x)          sum over a set
Σ_{d | n} μ(d)          sum over divisors of n
Σ_i Σ_j A_ij            double sum = sum of all entries
Σ_i Π_j p(x_i | z_j)     nested, mixed operators
```

The algebra of sums is loop refactoring: constants pull out, sums split, indices shift, and the order can swap.

```text
Σ_i (c·a_i + b_i) = c·Σ_i a_i + Σ_i b_i
Σ_{i=1}^{n} a_i  = Σ_{i=0}^{n-1} a_{i+1}
Σ_i Σ_j A_ij     = Σ_j Σ_i A_ij
```

The last swap is free for finite sums; for infinite sums it needs the series to converge (Fubini for integrable functions, Tonelli when the terms are non-negative). A reordered non-convergent series can change its value, which is why "swap the sums" is a step that sometimes needs a justification line in a proof.

`Π` is the multiplicative twin: "the similar notation is used for the product of a sequence, where ∏ ... is used instead of ∑." Empty sums are 0 and empty products are 1, the identities of addition and multiplication. Products underflow, sums do not, which is the entire reason logarithms appear in loss functions: `log Π_i p_i = Σ_i log p_i`.

Worked example, mean squared error:

```text
MSE = (1/n) Σ_{i=1}^{n} (y_i - ŷ_i)²
```

With y = [3.0, 5.0, 2.5, 7.0] and ŷ = [2.8, 5.2, 2.3, 6.8]: the differences are [0.2, −0.2, 0.2, 0.2], the squares are [0.04, 0.04, 0.04, 0.04], the sum is 0.16, and dividing by n = 4 gives 0.04. Note the two scopes: the exponent applies inside the sum, and `1/n` sits outside it.

```python
import numpy as np
y     = np.array([3.0, 5.0, 2.5, 7.0])
y_hat = np.array([2.8, 5.2, 2.3, 6.8])
mse = np.mean((y - y_hat) ** 2)   # 0.04
```

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Mean squared error for four points: y 3, 5, 2.5, 7 and y-hat 2.8, 5.2, 2.3, 6.8. The four squared differences are all 0.04, they sum to 0.16, and dividing by 4 gives 0.04.">
<defs><marker id="p68p3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="20" y="24">MSE = (1/n) Σᵢ₌₁ⁿ (yᵢ − ŷᵢ)²</text>
<text class="s m" x="30" y="58" text-anchor="middle">i</text>
<text class="s m" x="90" y="58" text-anchor="middle">y</text>
<text class="s m" x="160" y="58" text-anchor="middle">ŷ</text>
<text class="s m" x="240" y="58" text-anchor="middle">y − ŷ</text>
<text class="s m" x="330" y="58" text-anchor="middle">(y − ŷ)²</text>
<text class="s m" x="30" y="87" text-anchor="middle">1</text>
<rect class="bx" x="64" y="68" width="52" height="28" rx="3"/>
<text class="mono" x="90" y="86.9" text-anchor="middle">3.0</text>
<rect class="bx" x="136" y="68" width="48" height="28" rx="3"/>
<text class="mono" x="160" y="86.9" text-anchor="middle">2.8</text>
<rect class="bx" x="208" y="68" width="64" height="28" rx="3"/>
<text class="mono" x="240" y="86.9" text-anchor="middle">0.2</text>
<rect class="bxa" x="300" y="68" width="60" height="28" rx="3"/>
<text class="mono" x="330" y="86.9" text-anchor="middle">0.04</text>
<text class="s m" x="30" y="115" text-anchor="middle">2</text>
<rect class="bx" x="64" y="96" width="52" height="28" rx="3"/>
<text class="mono" x="90" y="114.9" text-anchor="middle">5.0</text>
<rect class="bx" x="136" y="96" width="48" height="28" rx="3"/>
<text class="mono" x="160" y="114.9" text-anchor="middle">5.2</text>
<rect class="bx" x="208" y="96" width="64" height="28" rx="3"/>
<text class="mono" x="240" y="114.9" text-anchor="middle">−0.2</text>
<rect class="bxa" x="300" y="96" width="60" height="28" rx="3"/>
<text class="mono" x="330" y="114.9" text-anchor="middle">0.04</text>
<text class="s m" x="30" y="143" text-anchor="middle">3</text>
<rect class="bx" x="64" y="124" width="52" height="28" rx="3"/>
<text class="mono" x="90" y="142.9" text-anchor="middle">2.5</text>
<rect class="bx" x="136" y="124" width="48" height="28" rx="3"/>
<text class="mono" x="160" y="142.9" text-anchor="middle">2.3</text>
<rect class="bx" x="208" y="124" width="64" height="28" rx="3"/>
<text class="mono" x="240" y="142.9" text-anchor="middle">0.2</text>
<rect class="bxa" x="300" y="124" width="60" height="28" rx="3"/>
<text class="mono" x="330" y="142.9" text-anchor="middle">0.04</text>
<text class="s m" x="30" y="171" text-anchor="middle">4</text>
<rect class="bx" x="64" y="152" width="52" height="28" rx="3"/>
<text class="mono" x="90" y="170.9" text-anchor="middle">7.0</text>
<rect class="bx" x="136" y="152" width="48" height="28" rx="3"/>
<text class="mono" x="160" y="170.9" text-anchor="middle">6.8</text>
<rect class="bx" x="208" y="152" width="64" height="28" rx="3"/>
<text class="mono" x="240" y="170.9" text-anchor="middle">0.2</text>
<rect class="bxa" x="300" y="152" width="60" height="28" rx="3"/>
<text class="mono" x="330" y="170.9" text-anchor="middle">0.04</text>
<path class="la" d="M366,84 H378 V164 H366"/>
<path class="la" d="M378,124 H394" marker-end="url(#p68p3a)"/>
<rect class="bxa" x="396" y="108" width="64" height="32" rx="5"/>
<text class="mono" x="428" y="128.9" text-anchor="middle">Σ 0.16</text>
<path class="la" d="M428,140 V158" marker-end="url(#p68p3a)"/>
<text class="s" x="436" y="154">÷ 4</text>
<rect class="bxo" x="396" y="160" width="64" height="32" rx="5"/>
<text class="mono" x="428" y="180.9" text-anchor="middle">0.04</text>
<text class="s ok" x="428" y="208" text-anchor="middle">MSE</text>
<text class="s mono" x="20" y="228">total = 0</text>
<text class="s mono" x="20" y="248">for i in 1..n: total += (y[i] - y_hat[i]) ** 2</text>
<text class="s mono" x="20" y="268">mse = total / n</text>
</svg>
<figcaption>Σ is a loop that adds the last column; dividing by n = 4 turns the total into the mean, 0.04.</figcaption>
</figure>

## Functions, mappings, and optimization notation

`f: A → B` reads "f maps A into B". A is the **domain** (allowed inputs), B is the **codomain** (declared output type), and the **range** is the set of values actually produced, f(A) ⊆ B. A classifier might be written `f: ℝⁿ → {0, 1, ..., k}`: n features in, one class label out.

`f(x)` is overloaded too: it can mean the value at x (a number) or the function itself (an object you can pass around). In optimization, `f` alone is the function, `f(x)` is its value at x.

Composition chains functions: `(g ∘ f)(x) = g(f(x))`, apply f first, then g. A deep network is a composition of layers, `f_L ∘ ... ∘ f_1`, and backpropagation is the chain rule through that composition.

The optimization notation is where people lose the most time:

```text
θ* = argmin_θ L(θ)
```

`argmin` returns the **input** that minimizes, while `min` returns the **minimum value**. In code terms, `np.min` returns the value and `np.argmin` returns the index. For losses [0.9, 0.3, 0.7, 0.1, 0.5], the minimum is 0.1 at index 3, so `argmin` is 3. Wikipedia defines the family as "the arguments of the maxima ... the input points at which a function output value is maximized". `argmax` is the same for maxima.

Details that matter:

- The subscript names the variable being optimized; everything else is held fixed. `argmin_θ L(θ; X)` optimizes θ with data X fixed. This is exactly why a minibatch can stand in for the full dataset.
- If several inputs tie, `argmin` is a set, not one point. Papers assume uniqueness or shrug.
- Constraints appear under the operator (`max_{α ≥ 0}`) or in a `s.t.` ("subject to") line.
- `min` and `max` can be nested, as in a saddle-point problem: `min_w max_α f(w, α)`.
- `1[condition]` or `[condition]` is the indicator: 1 when true, 0 when false. The Kronecker delta is its special case: δ_ij = [i = j].

Expectation is a decorated operator in the same family: `E_{x∼p}[f(x)] = Σ_x p(x)f(x)` (or an integral for continuous x). The subscript names the distribution, and the brackets hold the quantity being averaged. The sample mean is the estimate of it.

The training objective is usually one line:

```text
min_θ  (1/n) Σ_i L(f_θ(x_i), y_i) + λ R(θ)
```

Read it as: choose θ to make the average loss on the data plus a penalty on the parameters small. Then the update `θ ← θ − α ∇_θ L` says: step downhill with step size α.

## Norms: measuring size with double bars

`‖x‖` is a **norm**, a function that measures size or length. Wikipedia: "a norm is a function from a real or complex vector space to the non-negative real numbers that behaves in certain ways like the distance from the origin". The double bars go back to Banach's doctoral thesis (1920); single bars `|x|` are also common for Euclidean length, and they also mean absolute value, determinant or cardinality depending on the argument.

A norm must satisfy three properties:

1. `‖x‖ ≥ 0` and `‖x‖ = 0` only if x = 0 (positive definite);
2. `‖c x‖ = |c| ‖x‖` (homogeneous);
3. `‖x + y‖ ≤ ‖x‖ + ‖y‖` (triangle inequality).

The family is the p-norm:

```text
‖x‖_p = (Σ_i |x_i|^p)^(1/p)
```

- p = 1: sum of absolute values. Manhattan distance. `‖w‖₁` is the Lasso penalty, and it drives weights to exactly zero, giving sparsity.
- p = 2: Euclidean length, `‖x‖₂ = √(xᵀx)`. `‖w‖₂²` is the Ridge penalty (weight decay), and it shrinks weights smoothly toward zero without making them exactly zero.
- p → ∞: the maximum absolute value, `‖x‖∞ = max_i |x_i|`.
- p < 1: not a norm, because the triangle inequality fails.

Matrix versions: the **Frobenius norm** `‖A‖_F = √(Σ_ij a_ij²) = √tr(AᵀA)` is just the L2 norm of the flattened matrix. The **spectral norm** `‖A‖₂ = σ_max(A)` is the largest singular value, an operator norm. Warning: for a matrix, `‖A‖₂` in a math paper means spectral, but `np.linalg.norm(A)` in NumPy defaults to Frobenius. Read the docs before trusting a norm.

Concrete vector w = (3, −4, 0, 2): `‖w‖₁ = 9`, `‖w‖₂ = √29 ≈ 5.385`, `‖w‖∞ = 4`. The "0-norm" (count of nonzeros) is 3, but it is not a norm.

Where norms show up in ML:

- **Distance:** `d(x, y) = ‖x − y‖₂`; nearest neighbours and k-means use it.
- **Regularization:** `λ‖w‖₁` (Lasso) vs `λ‖w‖₂²` (Ridge). The square matters: the gradient of `‖w‖₂²` is `2w`, while `‖w‖₁` has gradient `sign(w)`.
- **Bounding:** the Cauchy–Schwarz inequality `|⟨x, y⟩| ≤ ‖x‖₂‖y‖₂` bounds a dot product by two norms. Attention scores are dot products, so their size is controlled by the norms of the rows.
- **Normalization:** `x/‖x‖₂` is a unit vector.

In the attention formula, `√dₖ` is not a norm (dₖ is a scalar). The notation looks similar because it is a size, but the operation is a plain scalar division that controls variance.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Unit balls for three norms: the 1-norm is a diamond, the 2-norm a circle, the infinity norm a square. For w equal to 3, minus 4, 0, 2 the norms are 9, 5.385 and 4.">
<path class="ln" d="M40,88 H120 M200,88 H280 M360,88 H440"/>
<path class="ln" d="M80,48 V128 M240,48 V128 M400,48 V128"/>
<path class="la" d="M80,50 L118,88 L80,126 L42,88 Z"/>
<circle class="la" cx="240" cy="88" r="38"/>
<rect class="la" x="362" y="50" width="76" height="76"/>
<text class="s" x="80" y="148" text-anchor="middle">‖x‖₁ = 1</text>
<text class="s" x="240" y="148" text-anchor="middle">‖x‖₂ = 1</text>
<text class="s" x="400" y="148" text-anchor="middle">‖x‖∞ = 1</text>
<text class="s m" x="80" y="166" text-anchor="middle">diamond</text>
<text class="s m" x="240" y="166" text-anchor="middle">circle</text>
<text class="s m" x="400" y="166" text-anchor="middle">square</text>
<text class="mono" x="20" y="198">w = (3, −4, 0, 2)</text>
<text class="mono" x="20" y="220">‖w‖₁ = 9     ‖w‖₂ = 5.385     ‖w‖∞ = 4</text>
</svg>
<figcaption>The shape of the unit ball is the personality of the norm: the 1-norm's corners sit on the axes (sparsity), the 2-norm is round, the ∞-norm is square.</figcaption>
</figure>

## The other four dialects

### Probability notation

- `p(y | x)` is conditional probability, read "probability of y given x". The bar is "given". `p(y | x, θ)` conditions on the input and the parameters.
- `p(x, y)` is joint, `p(x)` marginal, `p(x | θ)` likelihood when read as a function of θ.
- Uppercase `X` is a random variable, lowercase `x` a realized value. Papers slip.
- `X ~ N(μ, σ²)` reads "X is distributed as Normal with mean μ and variance σ²". The tilde is a relation here, not a decoration.
- `E[X]` is expectation, `Var(X) = E[(X − E[X])²]`, `Cov(X, Y)`.
- `∝` means proportional to; it hides a normalizing constant: `p(θ | D) ∝ p(D | θ)p(θ)`.
- `P` vs `p`: often discrete vs density, often not.

### Calculus notation

- `∂L/∂w` is a partial derivative: vary w, hold the rest fixed.
- `∇_w L` is the gradient, the vector of all partials, with the same shape as w.
- `J_ij = ∂f_i/∂x_j` is the Jacobian (m outputs × n inputs).
- `H_ij = ∂²L/∂w_i∂w_j` is the Hessian (n × n, symmetric when the second partials are continuous).
- `dL` is the total differential; `∂L` a partial one.
- In a Lagrangian `L = f + λg`, λ is a multiplier, the same letter as regularization but a different job.

### Blackboard bold and calligraphic fonts

- Blackboard bold: ℝ reals, ℤ integers, ℕ naturals, ℚ rationals, ℂ complex, 𝔼 expectation, ℙ probability. The style began on blackboards at Princeton in the early 1960s as a way to write bold by hand; ISO 80000-2 lists R as the standard symbol for the reals and notes that ℝ is also used.
- Calligraphic: 𝒟 dataset or distribution, 𝒩 Normal, ℒ loss, 𝒳 and 𝒴 input/output spaces, ℋ hypothesis class.
- These fonts carry no math content, only type information. Recognizing them is enough; you do not need to pronounce them.

### Einstein summation

"when an index variable appears twice in a single term and is not otherwise defined ... it implies summation of that term over all the values of the index." Repeated index = summed; free index = appears in the output.

```text
C_ik = A_ij B_jk        matrix product (j repeated)
y_i  = A_ij x_j         matrix-vector product
s    = u_i v_i         dot product (all indices repeated)
A_ij = u_i v_j         outer product (no index repeated)
```

NumPy implements it directly: `np.einsum('ij,jk->ik', A, B)`, and attention scores are `np.einsum('bqd,bkd->bqk', Q, K)`. The letters in both inputs but not the output are summed; the letters in the output survive as axes.

### Logs and exponentials

`exp(x) = eˣ`, `ln` is natural log, `log` is natural in ML but base 10 in some sciences and base 2 in information theory. The three identities `log(ab) = log a + log b`, `log(a/b) = log a − log b`, `log(aᵇ) = b log a` are used in essentially every derivation. `softmax(z)_i = e^{z_i}/Σ_j e^{z_j}` is the probability-producing exponential; subtracting the max before exponentiating is the numerically stable version.

## Deep reads

### Source 1: Vaswani et al. — Attention Is All You Need
**URL:** https://arxiv.org/abs/1706.03762
- Equation (1): `Attention(Q, K, V) = softmax(QKᵀ/√dₖ)V`.
- "The input consists of queries and keys of dimension dₖ, and values of dimension dᵥ."
- "We suspect that for large values of dₖ, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients. To counteract this effect, we scale the dot products by 1/√dₖ."
- Footnote: "assume that the components of q and k are independent random variables with mean 0 and variance 1. Then their dot product, q·k = Σ_{i=1}^{dₖ} q_i k_i, has mean 0 and variance dₖ."
- Multi-head: `head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)` and `W_i^Q ∈ ℝ^{d_model×d_k}`.

### Source 2: Wikipedia — Einstein notation
**URL:** https://en.wikipedia.org/wiki/Einstein_notation
- "when an index variable appears twice in a single term and is not otherwise defined ... it implies summation of that term over all the values of the index."
- "The upper indices are not exponents but are indices of coordinates, coefficients or basis vectors."
- "An index that is summed over is a summation index ... It is also called a dummy index"; "An index that is not summed over is a free index".
- Einstein introduced it to physics in 1916; `C_ik = A_ij B_jk` is matrix multiplication.

### Source 3: Wikipedia — Norm (mathematics)
**URL:** https://en.wikipedia.org/wiki/Norm_(mathematics)
- "a norm is a function from a real or complex vector space to the non-negative real numbers that behaves in certain ways like the distance from the origin: it commutes with scaling, obeys a form of the triangle inequality, and is zero only at the origin."
- Notation `‖z‖ = p(z)` was "proposed by Stefan Banach in his doctoral thesis from 1920".
- p-norm `‖x‖_p = (Σ_i |x_i|^p)^{1/p}`; for p = 1 taxicab, p = 2 Euclidean, p → ∞ the maximum norm.
- Equivalent norms satisfy `c‖x‖_α ≤ ‖x‖_β ≤ C‖x‖_α`.

### Source 4: Wikipedia — Summation
**URL:** https://en.wikipedia.org/wiki/Summation
- "∑ ... is an enlarged form of the upright capital Greek letter sigma".
- "i is the index of summation or dummy variable, a_i is an indexed variable representing each term of the sum; m is the lower bound of summation, and n is the upper bound of summation."
- "the similar notation is used for the product of a sequence, where ∏ ... is used instead of ∑".
- Linearity identities: `Σ C·f(n) = C·Σ f(n)` and `Σ (f(n) ± g(n)) = Σ f(n) ± Σ g(n)`.

### Source 5: Dive into Deep Learning — Linear Algebra
**URL:** https://d2l.ai/chapter_preliminaries/linear-algebra.html
- "Just as scalars are 0th-order tensors and vectors are 1st-order tensors, matrices are 2nd-order tensors. We denote matrices by bold capital letters."
- "a tensor's order (rank) is its number of axes."

### Source 6: Huyen Chip — ML Interview Book, Notation
**URL:** https://huyenchip.com/ml-interviews-book/contents/notation.html
- "A superscript is used for a sample's index. The ith element in the dataset is denoted x(i). A subscript is used for dimension."

### Source 7: Wikipedia — Blackboard bold
**URL:** https://en.wikipedia.org/wiki/Blackboard_bold
- "Blackboard bold originated from the attempt to write bold symbols on typewriters and blackboards ... taking hold at the Princeton University mathematics department in the early 1960s."
- "ISO 80000-2:2019 lists R as the symbol for the real numbers but notes 'the symbols IR and ℝ are also used'."

### Source 8: Wikipedia — Arg max
**URL:** https://en.wikipedia.org/wiki/Arg_max
- "the arguments of the maxima (abbreviated arg max or argmax) and arguments of the minima (abbreviated arg min or argmin) are the input points at which a function output value is maximized and minimized, respectively."

### Source 9: Wikipedia — Kronecker delta and Iverson bracket
**URL:** https://en.wikipedia.org/wiki/Kronecker_delta and https://en.wikipedia.org/wiki/Iverson_bracket
- δ_ij = 1 if i = j and 0 otherwise; "δ_ij = [i = j]" using the Iverson bracket, which "generalises the Kronecker delta".

### Source 10: Wikipedia — Hadamard product
**URL:** https://en.wikipedia.org/wiki/Hadamard_product_(matrices)
- Elementwise product, written A ∘ B or A ⊙ B.

### Source 11: NumPy — einsum
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.einsum.html
- "Evaluates the Einstein summation convention on the operands."

### Source 12: Wikipedia — Matrix norm
**URL:** https://en.wikipedia.org/wiki/Matrix_norm
- Frobenius norm `‖A‖_F = √(Σ_ij |a_ij|²) = √tr(A^H A)`; spectral norm is the largest singular value.

### Source 13: This section's long read
**URL:** content/book/ch02/01-mathematical-notation.md
- The starting point for this topic: the same attention formula, decoded in the owner's own words, with sections on Greek letters, sub/superscripts, decorators, sums, functions, norms, probability, calculus, einsum and fonts. This note widens each family and adds the shape checks.

## The single fact

**Every symbol answers four questions: what type and shape it is, what role it plays, whether each index is bound or free, and which of its overloaded meanings the context selects. Decode attention symbol by symbol and the rest of ML notation is the same table applied again.**

## What is still missing

- A worked decode of a second, less familiar formula (e.g., the ELBO or the variational autoencoder objective) as an exercise.
- Layouts in practice: NCHW vs NHWC, row-major vs column-major, and why `reshape` can silently mix axes.
- More on index gymnastics: `einsum` with repeated outputs (diagonal), ellipsis, and `einops` names.
- The measure-theoretic version of Σ (`∫ f dμ`) for anyone continuing into probability theory.

## Next targets

- Topic 69: Functions.
- Topic 70: Vectors.
- Topic 71: Matrices as transformations.

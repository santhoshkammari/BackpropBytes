# 70 — Vectors: Where Everything Starts

**Part:** 03 Mathematical Foundations
**Section:** Linear Algebra: Vectors, Matrices & Structure
**Status:** done

## What we are looking at

A vector is the simplest object that carries more than one number at once. It has two faces:

- **Geometric:** an arrow with a direction and a length, drawn in space.
- **Algebraic / data:** an ordered list of numbers, an element of Rⁿ.

They are the same object: the arrow from the origin to the point (3, 2) *is* the list (3, 2), once axes are chosen. Every tensor in ML is a stack of vectors, every data row is a vector, every embedding is a vector, attention compares vectors, and least squares projects one vector onto a space of others. This note builds the whole vocabulary in order: arrows, adding, scaling, length, dot product, projection, unit vectors.

## 1. Two views of one object

Rⁿ is the set of ordered n-tuples of real numbers:

```
Rⁿ = { (v₁, v₂, …, vₙ) : vᵢ ∈ R }
```

A vector is written bold (`v`) or as a column with a transpose: `v = [3, 2]ᵀ`. Order matters: `(3, 2) ≠ (2, 3)`.

The three readings people use for the same list:

1. **A point** in space: coordinates (3, 2).
2. **An arrow** from the origin to that point: it has a length and a direction.
3. **A feature row**: [height, weight] for one example, or one token's embedding.

<figure class="dg">
<svg viewBox="0 0 440 260" role="img" aria-label="The vector v equal to (3, 2) drawn as an arrow from the origin, 3 units right and 2 units up, next to the same vector written as an ordered list of two numbers.">
<defs><marker id="r70va" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One vector, two views</text>
<path class="ln" d="M40,200 H210"/>
<path class="ln" d="M40,200 V60"/>
<path class="gr dash" d="M160,120 V200 M40,120 H160"/>
<path class="la" d="M40,200 L160,120" marker-end="url(#r70va)"/>
<text class="s" x="30" y="124" text-anchor="end">2</text>
<text class="s" x="160" y="218" text-anchor="middle">3</text>
<text class="s ac" x="96" y="104" text-anchor="middle">v = (3, 2)</text>
<text class="s m" x="120" y="238" text-anchor="middle">arrow: length + direction</text>
<text class="s m" x="265" y="60">v =</text>
<rect class="bxa" x="265" y="70" width="48" height="34" rx="4"/>
<rect class="bxa" x="313" y="70" width="48" height="34" rx="4"/>
<text class="mono" x="289" y="92" text-anchor="middle">3</text>
<text class="mono" x="337" y="92" text-anchor="middle">2</text>
<text class="s m" x="289" y="124" text-anchor="middle">v[0]</text>
<text class="s m" x="337" y="124" text-anchor="middle">v[1]</text>
<text class="s m" x="313" y="170" text-anchor="middle">list: one number per axis</text>
</svg>
<figcaption>The same vector seen as an arrow and as an ordered list: 3 along x, 2 along y.</figcaption>
</figure>

Coordinates are a *recipe*, not the vector itself. The recipe needs a **basis**: a set of vectors that is linearly independent and spans the space. In the standard basis `e₁ = (1, 0)`, `e₂ = (0, 1)`:

```
(3, 2) = 3·e₁ + 2·e₂
```

Change the basis and the list changes while the arrow stays put. That is exactly what a change of coordinates does in ML (PCA rotates the basis; tokenizers map text to another basis).

## 2. Adding and subtracting

Componentwise:

```
(a + b)ᵢ = aᵢ + bᵢ        (2, 1) + (1, 2) = (3, 3)
```

Geometrically: put the tail of `b` on the tip of `a`; the sum runs from the start of `a` to the end of `b`. Equivalently, the diagonal of the parallelogram built on `a` and `b`. Addition is commutative and associative, has a zero vector `0`, and every `a` has an inverse `−a`.

Subtraction is addition of the inverse: `a − b = a + (−b)`. The arrow for `a − b` goes from the tip of `b` to the tip of `a`. Two readings matter:

- **Displacement**: `b` is where you were, `a` is where you are, `a − b` is how you moved.
- **Distance**: `‖a − b‖` is how far apart the two points are.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left panel: a equal to (2, 1) and b equal to (1, 2) added tip to tail give a plus b equal to (3, 3). Right panel: the same two vectors, with a minus b equal to (1, minus 1) drawn from the tip of b to the tip of a.">
<defs><marker id="r70aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r70am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r70ao" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="r70aw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Add: tip to tail</text>
<path class="ln" d="M30,220 H180"/>
<path class="ln" d="M40,230 V90"/>
<path class="gr dash" d="M110,185 L145,115 M75,150 L145,115"/>
<path class="la" d="M40,220 L110,185" marker-end="url(#r70aa)"/>
<path class="lo" d="M40,220 L75,150" marker-end="url(#r70ao)"/>
<path class="ln" d="M40,220 L145,115" marker-end="url(#r70am)"/>
<text class="s ac" x="90" y="208">a</text>
<text class="s ok" x="50" y="180" text-anchor="end">b</text>
<text class="s" x="150" y="108">a+b</text>
<text class="s mono" x="40" y="252">a+b = (3, 3)</text>
<path class="gr" d="M240,50 V250"/>
<text class="h" x="270" y="24">Subtract: b to a</text>
<path class="ln" d="M260,220 H410"/>
<path class="ln" d="M270,230 V90"/>
<path class="gr dash" d="M340,185 L375,115 M305,150 L375,115"/>
<path class="la" d="M270,220 L340,185" marker-end="url(#r70aa)"/>
<path class="lo" d="M270,220 L305,150" marker-end="url(#r70ao)"/>
<path class="lw" d="M305,150 L340,185" marker-end="url(#r70aw)"/>
<text class="s ac" x="320" y="208">a</text>
<text class="s ok" x="280" y="180" text-anchor="end">b</text>
<text class="s wa" x="346" y="168">a − b</text>
<text class="s mono" x="270" y="252">a − b = (1, −1)</text>
</svg>
<figcaption>Adding puts arrows tip to tail; subtracting draws the arrow from the tip of b to the tip of a.</figcaption>
</figure>

## 3. Scalar multiplication

```
(c·a)ᵢ = c·aᵢ         2·(2, 1) = (4, 2)
```

It stretches (`|c| > 1`), shrinks (`|c| < 1`), keeps the direction (`c > 0`), flips it (`c < 0`), or collapses to zero (`c = 0`). Length scales exactly:

```
‖c·a‖ = |c| · ‖a‖
```

The distributive laws hold: `c(a + b) = ca + cb`, `(c + d)a = ca + da`, `c(da) = (cd)a`. The set of all scalar multiples of one nonzero vector is its **span**, a line through the origin.

## 4. Length: the Euclidean norm

```
‖v‖ = √(v₁² + v₂² + … + vₙ²) = √(v·v)
```

For `v = (3, 4)`: `√(9 + 16) = 5`. For `v = (3, 2)`: `√13 ≈ 3.61`. This is Pythagoras, applied one axis at a time. The distance between two points is `‖a − b‖`, which is why the norm is also called a *metric* ingredient.

Other norms show up all over ML:

| Norm | Formula | Shape of the ball | Where it shows up |
|---|---|---|---|
| L1 | `Σ |vᵢ|` | diamond | Lasso, sparse features, robust errors |
| L2 | `√Σ vᵢ²` | circle | Euclidean distance, weight decay, embeddings |
| L∞ | `max |vᵢ|` | square | Worst-case bounds, clipping |
| L0 "norm" | `# {i : vᵢ ≠ 0}` | not a norm | Counting nonzeros; not homogeneous |
| L2² | `v·v` | smooth | Least squares; `‖v‖² = v·v` |

All true norms satisfy: `‖v‖ ≥ 0` with equality only for `v = 0`, `‖cv‖ = |c|‖v‖`, and the triangle inequality `‖a + b‖ ≤ ‖a‖ + ‖b‖`.

## 5. The dot product

Algebraic definition:

```
a·b = Σ aᵢbᵢ        (3, 1)·(1, 2) = 3 + 2 = 5
```

Properties: symmetric (`a·b = b·a`), linear in each argument, and positive definite (`a·a ≥ 0`, zero only for `a = 0`).

Geometric definition:

```
a·b = ‖a‖ ‖b‖ cos θ
```

where θ is the angle between them. **Why:** apply the law of cosines to the triangle with sides `a`, `b`, `a − b`:

```
‖a − b‖² = ‖a‖² + ‖b‖² − 2‖a‖‖b‖ cos θ
(a − b)·(a − b) = a·a − 2a·b + b·b
⇒ a·b = ‖a‖‖b‖ cos θ
```

The sign tells you the angle at a glance:

- `a·b > 0`: acute (same general direction).
- `a·b = 0`: right angle, **orthogonal** (`a ⊥ b`).
- `a·b < 0`: obtuse (pointing apart).

The zero vector is orthogonal to everything, since `0·b = 0`. Orthogonality is the dot product's notion of "unrelated", and it underlies projections, Fourier bases, PCA directions, and independent features.

Two consequences used everywhere:

```
|a·b| ≤ ‖a‖‖b‖              Cauchy–Schwarz (from |cos θ| ≤ 1)
‖a + b‖ ≤ ‖a‖ + ‖b‖         triangle inequality
```

## 6. Projection: the shadow

Projection answers: how much of `a` lies along `b`? Split

```
a = a∥ + a⊥,      a∥ = λb
```

and demand that the remainder be orthogonal to `b`:

```
(a − λb)·b = 0  ⇒  λ = (a·b) / (b·b)
```

So the vector projection and the scalar component are:

```
proj_b a = ((a·b) / (b·b)) · b        vector projection
comp_b a = (a·b) / ‖b‖ = ‖a‖ cos θ    signed length of the shadow
```

`comp` can be negative (the angle is obtuse); `proj` is `comp` times the unit direction `b̂`.

<figure class="dg">
<svg viewBox="0 0 440 290" role="img" aria-label="The vector a equal to (2, 2) and b equal to (4, 0). Dropping a perpendicular from the tip of a to the line of b gives the shadow of length 2. The dot product is 8, divided by the length of b 4 gives the shadow 2, and the projection vector is (2, 0).">
<defs><marker id="r70ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r70cm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Projection: the shadow of a on b</text>
<path class="ln" d="M40,200 H410"/>
<path class="ln" d="M60,220 V80"/>
<path class="ln" d="M60,200 H260" marker-end="url(#r70cm)"/>
<text class="s" x="266" y="204">b = (4, 0)</text>
<path class="la" d="M60,200 L160,100" marker-end="url(#r70ca)"/>
<text class="s ac" x="168" y="92">a = (2, 2)</text>
<path class="lw" d="M60,200 H160"/>
<text class="s wa" x="110" y="218" text-anchor="middle">shadow = 2</text>
<path class="gr dash" d="M160,100 V200"/>
<path class="gr" d="M160,190 H170 V200"/>
<path class="gr" d="M100,200 A40,40 0 0 0 88.3,171.7"/>
<text class="s m" x="104" y="184">θ</text>
<text class="s mono" x="20" y="248">a·b = 8     ‖a‖ = 2.83     ‖b‖ = 4</text>
<text class="s mono" x="20" y="268">comp = a·b / ‖b‖ = 8 / 4 = 2</text>
<text class="s mono" x="20" y="288">proj = (a·b / b·b) b = (8/16)(4, 0) = (2, 0)</text>
</svg>
<figcaption>Drop a perpendicular: the shadow is the part of a along b, and the remainder is orthogonal to b.</figcaption>
</figure>

Useful properties: projection is linear, idempotent (`P(Px) = Px`), and for a line through the origin it is the matrix `P = bbᵀ / (bᵀb)` (symmetric, `P² = P`). Two big uses:

- **Gram–Schmidt**: subtract projections to turn any basis into an orthogonal one.
- **Least squares**: the fitted values `Xβ` are the projection of `y` onto the column space of `X`; the residual is orthogonal to it, which gives the normal equations `XᵀXβ = Xᵀy`.

## 7. Unit vectors and normalization

A unit vector has length 1:

```
â = a / ‖a‖        (a ≠ 0)        ‖â‖ = 1
```

`(3, 4) / 5 = (0.6, 0.8)`, and `0.6² + 0.8² = 1`. Every nonzero vector factors into length times direction: `a = ‖a‖ · â`.

On unit vectors the dot product *is* the cosine:

```
â·b̂ = cos θ ∈ [−1, 1]
```

**Cosine similarity** is that idea without the pre-step:

```
cos(a, b) = (a·b) / (‖a‖ ‖b‖)
```

It is scale-invariant: `cos(a, 100a) = 1`. That is why embeddings are compared by cosine: the magnitude often tracks text length or word frequency, while the direction carries meaning.

<figure class="dg">
<svg viewBox="0 0 440 300" role="img" aria-label="The vector v equal to (3, 4) has length 5. Dividing by 5 gives the unit vector (0.6, 0.8), which lands on the unit circle: same direction, length 1. On unit vectors the dot product equals the cosine of the angle.">
<defs><marker id="r70da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r70do" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Normalization lands on the unit circle</text>
<circle class="ln" cx="110" cy="170" r="80"/>
<path class="ln" d="M20,170 H220"/>
<path class="ln" d="M110,70 V280"/>
<path class="gr dash" d="M110,170 L182,74"/>
<path class="la" d="M110,170 L182,74" marker-end="url(#r70da)"/>
<path class="lo" d="M110,170 L158,106" marker-end="url(#r70do)"/>
<text class="s ac" x="188" y="74">v = (3, 4)</text>
<text class="s ok" x="162" y="124">v̂</text>
<rect class="bx" x="270" y="60" width="150" height="130" rx="6"/>
<text class="s mono" x="284" y="86">v = (3, 4)</text>
<text class="s mono" x="284" y="110">‖v‖ = 5</text>
<text class="s mono" x="284" y="134">v̂ = (0.6, 0.8)</text>
<text class="s mono" x="284" y="158">‖v̂‖ = 1</text>
<text class="s m" x="284" y="180">same direction, length 1</text>
<text class="s m" x="20" y="292">Dividing by the length keeps the direction and throws the length away.</text>
</svg>
<figcaption>Normalizing keeps the direction and sets the length to 1; then dot products are cosines.</figcaption>
</figure>

The zero vector has no direction, so it cannot be normalized. In code, guard the division:

```python
n = np.linalg.norm(v)
u = v / max(n, 1e-12)
```

## 8. Worked examples

**a = (3, 1), b = (1, 2).**

```
a·b = 3·1 + 1·2 = 5
‖a‖ = √10 ≈ 3.162      ‖b‖ = √5 ≈ 2.236
cos θ = 5 / (√10 √5) = 5 / √50 = 1/√2 ≈ 0.707  ⇒  θ = 45°
proj_b a = (5 / 5)(1, 2) = (1, 2) = b
```

Here the projection of `a` onto `b` is exactly `b`, because `a − b = (2, −1)` and `(2, −1)·(1, 2) = 2 − 2 = 0`. So `a = b + (2, −1)` is a clean split into parallel and perpendicular parts.

**v = (3, 4).**

```
‖v‖ = √(9 + 16) = 5
v̂ = (3/5, 4/5) = (0.6, 0.8)
v̂·v̂ = 0.36 + 0.64 = 1
```

## 9. Why ML is built on this

- **Data rows.** A dataset is `X` of shape `(n, d)`: each row is a feature vector. A linear model computes `Xβ`, a dot product per row.
- **Embeddings.** Word2vec learned vectors where `king − man + woman ≈ queen`; relatedness is measured with cosine (Mikolov et al., 2013).
- **Attention.** Scores are `QKᵀ / √d`: one dot product per query–key pair, then a softmax and a weighted average of value vectors (Vaswani et al., 2017).
- **Least squares.** Fitting a line is projecting `y` onto the column space of `X`.
- **Kernels.** `K(x, z) = ⟨φ(x), φ(z)⟩`: the inner product in a feature space, without building the features.
- **Retrieval.** Vector databases do maximum inner-product (or cosine) search over normalized embeddings.
- **PCA / SVD.** Project onto directions of maximum variance; the directions are eigenvectors of the covariance.

Why scale attention by `√d`: if the entries of `q` and `k` are independent with mean 0 and variance 1, then `q·k` has variance `d`. Dividing by `√d` keeps the scores (and the softmax) in a sane range as `d` grows.

## 10. NumPy in practice

```python
import numpy as np
v = np.array([3., 4.])
np.linalg.norm(v)             # 5.0 (L2 is the default)
v / np.linalg.norm(v)         # array([0.6, 0.8])
a, b = np.array([3., 1.]), np.array([1., 2.])
a @ b                        # 5.0, same as np.dot(a, b)
a * b                        # array([3., 2.]): elementwise, NOT the dot
X = np.random.randn(100, 3)
X / np.linalg.norm(X, axis=1, keepdims=True)   # every row has length 1
```

## 11. Gotchas

- `*` is elementwise; `@`/`np.dot` is the contraction. Mixing them up changes shapes silently.
- `np.dot` on 2-D is matrix multiplication; on N-D it sums over the last axis of the first and the second-to-last of the second. Use `@` or `np.einsum` when in doubt.
- `np.linalg.norm(X, axis=1)` returns shape `(n,)`; without `keepdims=True`, `X / lengths` raises or broadcasts wrongly for a 1-column X.
- A zero vector makes cosine undefined: clamp the denominator (`1e-12`) or return 0.
- Dot products grow with dimension and with magnitude; only the normalized version is comparable across vectors.
- Float32 accumulation over millions of terms loses low bits; use float64 if you compare tiny differences.
- `np.dot` of two large 1-D arrays is memory-bound but fast; computing all pairwise dots naively is `O(n²d)`; use the matrix product `X @ Y.T`.

## 12. Recall

1. What does `a·b = 0` tell you about two vectors?
2. How do you normalize a vector, and what happens to its dot product with another vector?
3. What is the projection of `a` onto `b`, and what is orthogonal to what?
4. Why does attention divide the scores by `√d`?

<details><summary>Answers</summary>

1. They are orthogonal (perpendicular), or at least one of them is the zero vector.
2. Divide by its length, `â = a/‖a‖`. Dot products become cosine similarities: bounded in [−1, 1], scale-free, and they measure only direction.
3. `proj_b a = ((a·b)/(b·b)) b`. The remainder `a − proj_b a` is orthogonal to `b`; that is the equation that defines the projection.
4. If `q` and `k` have unit-variance entries, `q·k` has variance `d`; dividing by `√d` keeps the softmax from saturating as the dimension grows.

</details>

## References

- 3Blue1Brown, *Vectors, what even are they?* — https://www.3blue1brown.com/lessons/vectors
- Wikipedia, *Euclidean vector* — https://en.wikipedia.org/wiki/Euclidean_vector
- Wikipedia, *Dot product* — https://en.wikipedia.org/wiki/Dot_product
- Wikipedia, *Cosine similarity* — https://en.wikipedia.org/wiki/Cosine_similarity
- MIT OCW 18.02, *Vectors and dot products* notes — https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/resources/mit18_02sc_notes_1/
- Strang, 18.06 lecture 15, *Projection matrices and least squares* — https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/mit18_06s10_lecture15/
- NumPy, `numpy.dot` — https://numpy.org/doc/stable/reference/generated/numpy.dot.html
- NumPy, `numpy.linalg.norm` — https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html
- Mikolov et al., *Efficient Estimation of Word Representations in Vector Space* (2013) — https://arxiv.org/abs/1301.3781
- Mikolov et al., *Distributed Representations of Words and Phrases and their Compositionality* (2013) — https://arxiv.org/abs/1310.4546
- Vaswani et al., *Attention Is All You Need* (2017) — https://arxiv.org/abs/1706.03762
- Dive into Deep Learning, *Attention scoring functions* — https://d2l.ai/chapter_attention-mechanisms-and-transformers/attention-scoring-functions.html

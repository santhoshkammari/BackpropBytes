# 071 — Matrices as transformations

**Part:** Mathematical Foundations › Linear Algebra: Vectors, Matrices & Structure
**Status:** done
**Started:** 2026-12-21
**Method:** long read (ch02/02-linear-algebra) → primary sources → notes → report

## What we are looking at

A matrix is not a table that happens to hold numbers; it is a function. An `m × n` matrix `A` takes a vector in `ℝⁿ` and returns a vector in `ℝᵐ`, and it does so *linearly*. Everything else in this note follows from that sentence: the columns are where the basis vectors land, matrix-vector multiplication is "scale the columns and add", matrix multiplication is composition of functions, the identity is "do nothing", the inverse is "undo", the transpose is the map that moves a matrix across a dot product, and orthogonal matrices are the ones that only rotate and reflect.

This is the first of the four topics on vectors and matrices. Vectors (topic 70) gave the objects; this topic gives the verbs.

## Matrices: the language of transformation

A **matrix** is a rectangular array of numbers with `m` rows and `n` columns (Strang, *Introduction to Linear Algebra*, §1.4). The same array can be read three ways:

1. **A table of data** — `m` samples, `n` features; rows are samples, columns are features.
2. **A list of columns** — `n` column vectors, each in `ℝᵐ`.
3. **A function** — the rule `x ↦ Ax`, taking `ℝⁿ` to `ℝᵐ`.

Reading 3 is the one that makes linear algebra do work. A matrix is the complete record of what a linear map does to the standard basis, and multiplying by the matrix replays that map on any input. The long read for this section puts it plainly: "A matrix is rectangular grid of numbers with `m` rows and `n` columns... Deeper idea: matrix is also *function*. Multiply matrix by vector, get new vector. Matrix transforms input into output. Every matrix is machine that eats vectors and outputs vectors." (`content/book/ch02/02-linear-algebra.md`)

Why this is the central language of ML:

- A fully connected layer is `y = Wx + b`: one matrix-vector product plus a vector. A batch is `Y = XWᵀ + b`, one matrix-matrix product (PyTorch `nn.Linear` documents exactly `y = xAᵀ + b`).
- Attention scores are `QKᵀ`, a product of two matrices; the output is `softmax(QKᵀ/√d)·V`, a composition of three.
- An embedding table is a matrix used as a lookup: `E[token_id]` picks a row (or column) of `E`.
- PCA and SVD write any matrix as rotate → stretch → rotate, which is only meaningful once a matrix is a transformation.
- Backpropagation is the chain rule written in matrix products; every `grad` in PyTorch has a shape that came from a matrix shape.

## 1. Matrices as functions

### Definition

Fix `A ∈ ℝ^{m×n}`. Define

```
T_A : ℝⁿ → ℝᵐ,    T_A(x) = Ax.
```

`ℝⁿ` is the **domain**, `ℝᵐ` the **codomain**, and `T_A(x)` the **image** of `x`. This is the *matrix transformation* associated with `A` (TU Delft, *Linear Algebra*, §3.1; LibreTexts, *Matrix Transformations*).

A map `T : ℝⁿ → ℝᵐ` is **linear** when it respects the two operations of the vector space:

```
T(u + v) = T(u) + T(v)        (additivity)
T(cu)   = c T(u)             (homogeneity)
```

Every matrix transformation is linear, because matrix multiplication distributes over addition and pulls out scalars: `A(u+v) = Au + Av` and `A(cu) = c(Au)` (LibreTexts, *Properties of Linear Transformations*). Two consequences worth memorizing:

- `T(0) = 0`. A linear map always fixes the origin. This is why a layer with a bias is *not* linear: `W·0 + b = b ≠ 0` when `b ≠ 0`.
- `T(c₁v₁ + c₂v₂) = c₁T(v₁) + c₂T(v₂)`: a linear map is completely determined by what it does to a basis. Engineers call this the **superposition principle**.

### Every linear map is a matrix

The converse is the theorem that makes matrices universal. If `T : ℝⁿ → ℝᵐ` is linear, then

```
T(x) = T(x₁e₁ + ... + xₙeₙ)
     = x₁T(e₁) + ... + xₙT(eₙ)
     = [T(e₁) ... T(eₙ)] x.
```

So there is exactly one matrix that represents `T`, and its `j`-th column is `T(eⱼ)`:

```
A = [T(e₁)  T(e₂)  ...  T(eₙ)].
```

This is the **standard matrix** of `T` (TU Delft §3.1.4; Harvard Math 21b, Lecture 2; ETH Zürich, *Linear Algebra*, Week 3; LibreTexts, *Matrix Representations*). The two objects are the same thing described in two vocabularies: "linear transformation" names the *property*, "matrix multiplication" names the *implementation* (Boston University, *Matrix of a Linear Transformation*).

Concretely: `Aeⱼ = aⱼ`, the `j`-th column of `A`. This single identity is used again and again below.

### Shape tells the story

For `A` of size `m × n`:

- `n` columns = dimension of the input space: there are `n` basis vectors to track.
- `m` rows = dimension of the output space: each landing spot needs `m` coordinates.

So a `3 × 2` matrix maps the plane into 3-D space: its column space is (at most) a plane slicing through the origin of `ℝ³` (3Blue1Brown, *Nonsquare matrices as transformations between dimensions*). A `2 × 3` matrix maps 3-D space onto the plane. A square matrix maps a space to itself, which is why only square matrices can be invertible.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A 3 by 2 matrix A takes a vector x with 2 entries to a vector y = Ax with 3 entries. The 2 columns are the input dimension and the 3 rows are the output dimension.">
<defs><marker id="r71a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A matrix is a function ℝⁿ → ℝᵐ</text>
<rect class="bx" x="30" y="62" width="60" height="26" rx="3"/>
<text class="mono" x="60" y="80" text-anchor="middle">x₁</text>
<rect class="bx" x="30" y="90" width="60" height="26" rx="3"/>
<text class="mono" x="60" y="108" text-anchor="middle">x₂</text>
<text class="s m" x="60" y="136" text-anchor="middle">n = 2</text>
<path class="ln" d="M98,90 H128" marker-end="url(#r71a)"/>
<rect class="bxa" x="132" y="62" width="90" height="54" rx="6"/>
<text class="l" x="177" y="88" text-anchor="middle">A</text>
<text class="s mono" x="177" y="106" text-anchor="middle">m × n</text>
<path class="ln" d="M230,90 H260" marker-end="url(#r71a)"/>
<rect class="bxo" x="264" y="50" width="60" height="26" rx="3"/>
<text class="mono" x="294" y="68" text-anchor="middle">y₁</text>
<rect class="bxo" x="264" y="78" width="60" height="26" rx="3"/>
<text class="mono" x="294" y="96" text-anchor="middle">y₂</text>
<rect class="bxo" x="264" y="106" width="60" height="26" rx="3"/>
<text class="mono" x="294" y="124" text-anchor="middle">y₃</text>
<text class="s m" x="294" y="152" text-anchor="middle">m = 3</text>
<text class="s" x="20" y="180">columns = n = input dim · rows = m = output dim</text>
<text class="s" x="20" y="202">A eⱼ = aⱼ: the j-th column is where eⱼ lands</text>
<text class="s m" x="20" y="222">batch: X (B × n) → X Aᵀ (B × m)</text>
</svg>
<figcaption>A 3 × 2 matrix eats 2 numbers and returns 3: its 2 columns are the input basis, its 3 rows are the output coordinates.</figcaption>
</figure>

### Not every map is linear

- Translation `x ↦ x + b` is not linear when `b ≠ 0` (it moves the origin).
- `Wx + b` is **affine**, not linear. Deep-learning libraries still call it a "linear layer" (`nn.Linear`), but mathematically it is affine; only `b = 0` makes it linear.
- Stacking affine layers without a nonlinearity gains nothing: `W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂)` is still one affine map. That is why activations are needed (Deep Learning Derived, *Nonlinearity and Activations*; Stanford EE104, *Neural Networks*).
- `T(x) = x²`, `T(x) = |x|`, `T(x) = x + 1` are the standard non-examples.

## 2. Matrix-vector multiplication

### Two readings

For `A ∈ ℝ^{m×n}` and `x ∈ ℝⁿ`, the product `y = Ax` has two equivalent readings (Strang, *Highlights of Linear Algebra*, I.1; Strang ILA §1.4):

**Row picture (compute).** Each entry of `y` is one dot product:

```
yᵢ = (row i of A) · x = aᵢ₁x₁ + aᵢ₂x₂ + ... + aᵢₙxₙ.
```

**Column picture (understand).** The same product is a linear combination of the columns of `A`, weighted by the entries of `x`:

```
Ax = x₁a₁ + x₂a₂ + ... + xₙaₙ.
```

Strang: "The vector approach sees `Ax` as a 'linear combination' of `a₁` and `a₂`. This is the fundamental operation of linear algebra! ... `Ax` is a linear combination of the columns of `A`. This is fundamental." He also says the row way is what he uses to compute, but the column way is what he uses to understand.

### Worked example

```
A = [[2, 1],       x = [3]
     [1, 2]]             [1]
```

Row way: `y₁ = 2·3 + 1·1 = 7`, `y₂ = 1·3 + 2·1 = 5`, so `Ax = (7, 5)`.

Column way: `3·(2, 1) + 1·(1, 2) = (6, 3) + (1, 2) = (7, 5)`. Same answer, and the picture below shows why: the output is the parallelogram diagonal of the two scaled columns.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="For A with columns (2,1) and (1,2) and x = (3,1), Ax equals 3 times column 1 plus 1 times column 2. The arrows (2,1) and (1,2) are scaled and added tip to tail to reach (7,5).">
<defs><marker id="r71b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r71ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r71bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Column picture: Ax = x₁a₁ + x₂a₂</text>
<path class="gr" d="M60,260 H450"/>
<path class="gr" d="M60,260 V40"/>
<text class="s m" x="444" y="278" text-anchor="end">x₁</text>
<text class="s m" x="70" y="52">x₂</text>
<path class="ln dash" d="M60,260 L130,225" marker-end="url(#r71b)"/>
<text class="s m" x="142" y="228">a₁ = (2, 1)</text>
<path class="ln dash" d="M60,260 L95,190" marker-end="url(#r71b)"/>
<text class="s m" x="104" y="186">a₂ = (1, 2)</text>
<path class="bx dash" d="M60,260 L270,155 L305,85 L95,190 Z"/>
<path class="la" d="M60,260 L270,155" marker-end="url(#r71ba)"/>
<text class="s ac" x="190" y="200" text-anchor="middle">3a₁ = (6, 3)</text>
<path class="lo" d="M270,155 L305,85" marker-end="url(#r71bo)"/>
<text class="s ok" x="322" y="130">+ 1a₂</text>
<path class="la" d="M60,260 L305,85" marker-end="url(#r71ba)"/>
<text class="s ac" x="330" y="76">Ax = (7, 5)</text>
<text class="s mono" x="20" y="296">A = [[2, 1], [1, 2]]   x = (3, 1)</text>
<text class="s mono ok" x="20" y="316">Ax = 3(2, 1) + 1(1, 2) = (7, 5)</text>
</svg>
<figcaption>Scale each column by its entry of x, add tip to tail: the result is Ax. Rows give the same numbers one dot product at a time.</figcaption>
</figure>

### Shapes and cost

For `A (m × n)` times `x (n × 1)` the inner `n` must match, and the result is `m × 1`:

```
(m × n)(n × 1) = (m × 1)
```

The cost is `mn` multiplications and about `mn` additions. For `AB` with `A (m × n)` and `B (n × p)`, the result is `m × p` and the cost is `mnp` multiplications (Strang ILA §1.4) — the same count whether you go row by row or column by column.

### Code

```python
import numpy as np
A = np.array([[2., 1.], [1., 2.]])
x = np.array([3., 1.])
print(A @ x)                          # [7. 5.]
print(A[:, 0] * x[0] + A[:, 1] * x[1])  # [7. 5.]  column picture
print(A @ np.eye(2))                   # A: columns are A e_j
```

## 3. The column picture and the geometry

### Columns are the landing spots

Because `Aeⱼ = aⱼ`, the matrix is exactly the record of where the basis vectors go. And because every `x` is a combination `x₁e₁ + ... + xₙeₙ`, linearity forces

```
Ax = x₁(where e₁ lands) + ... + xₙ(where eₙ lands).
```

3Blue1Brown's formulation: "It turns out, you only need to record where the two basis vectors î and ĵ go, and everything else will follow... the two-dimensional linear transformation is completely described by just four numbers."

Geometrically a linear map keeps grid lines straight, parallel and evenly spaced. It can stretch, rotate, shear, reflect or project, but it cannot bend or translate.

### Column space, rank, null space

- The **column space** `C(A)` is the span of the columns = the set of all outputs `Ax` = the **range** of `T_A`. It is a subspace of `ℝᵐ`.
- The **rank** is `dim C(A)`, the number of dimensions in the output. For an `m × n` matrix, `rank(A) ≤ min(m, n)`.
- The **null space** `N(A)` is `{x : Ax = 0}`, a subspace of `ℝⁿ`.
- **Rank-nullity:** `rank(A) + nullity(A) = n` (the domain dimension).
- `rank(A) = rank(Aᵀ)`: row rank equals column rank.

(Sources: Strang ILA; 3Blue1Brown, *Inverse matrices, column space and null space*; MIT 18.700 notes; LibreTexts, *The Null Space and Range*.)

A matrix is **injective** (one-to-one) iff `N(A) = {0}` iff the columns are independent. It is **surjective** (onto) iff `C(A) = ℝᵐ` iff `rank(A) = m`. A square matrix is both iff invertible.

### Determinant: the area factor

The determinant of a square matrix is the signed factor by which the map scales area (2-D) or volume (3-D). For `A = [[a, b], [c, d]]`, `det A = ad − bc`, which is the signed area of the parallelogram spanned by the columns `(a, c)` and `(b, d)`.

- `|det A|` = area (or volume) scale factor: `area(A·S) = |det A| · area(S)` (TU Delft §5.4; Math 217 Michigan).
- The sign records orientation: `det > 0` keeps it, `det < 0` flips it (a reflection is involved).
- `det A = 0` means space is squashed to a lower dimension (plane → line → point). That map is not invertible, because a squashed dimension cannot be unsquashed.
- `det(AB) = det(A)det(B)`: area factors multiply when transformations compose.

The determinant classifies the basic 2-D transformations:

| Matrix | Effect | det |
|---|---|---|
| `[[2, 0], [0, 2]]` | scale everything by 2 | 4 |
| `[[cos θ, −sin θ], [sin θ, cos θ]]` | rotate by θ | 1 |
| `[[1, 0], [0, −1]]` | reflect in the x-axis | −1 |
| `[[1, 0], [0, 0]]` | project onto the x-axis | 0 |
| `[[1, 1], [0, 1]]` | shear | 1 |

Rotations have determinant 1, reflections −1, projections 0 (AMSI, *Transformations*; UNSW, *Orthogonal matrices and rotations*).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The unit square under A with columns (3,1) and (1,2) becomes a parallelogram. Its area is the determinant, 3 times 2 minus 1 times 1, which is 5.">
<defs><marker id="r71c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Determinant = area scale factor</text>
<path class="gr" d="M60,240 H450"/>
<path class="gr" d="M60,240 V50"/>
<rect class="bx dash" x="60" y="200" width="40" height="40"/>
<path class="bxa" d="M60,240 L180,200 L220,120 L100,160 Z"/>
<path class="ln" d="M60,240 L180,200" marker-end="url(#r71c)"/>
<path class="ln" d="M60,240 L100,160" marker-end="url(#r71c)"/>
<text class="s ac" x="190" y="205">a₁ = (3, 1)</text>
<text class="s ac" x="84" y="152">a₂ = (1, 2)</text>
<text class="s" x="250" y="100">det A = 3·2 − 1·1 = 5</text>
<text class="s m" x="250" y="124">area × 5</text>
<text class="s m" x="20" y="276">dashed: unit square, area 1</text>
<text class="s m" x="20" y="296">solid: columns of A, area 5</text>
</svg>
<figcaption>The unit square lands on the parallelogram built from the columns; its area is |det A|, so every area is multiplied by 5.</figcaption>
</figure>

### Worked geometry examples

With `v = (1, 1)`:

```
stretch  S = [[2, 0], [0, 0.5]]      →  (2, 0.5)     area factor 1
rotate   R = [[cos45, −sin45],       →  (0, 1.414)   length kept
              [sin45,  cos45]]
project  P = [[1, 0], [0, 0]]        →  (1, 0)       shadow, area 0
```

The rotation result is exact: `R(1,1) = (cos45 − sin45, sin45 + cos45) = (0, √2)`.

## 4. Matrix multiplication as composition

### Definition

If `B : ℝᵖ → ℝⁿ` and `A : ℝⁿ → ℝᵐ`, then applying `B` and then `A` gives a map `ℝᵖ → ℝᵐ`. It is linear, so it has a matrix. Define the **product** `AB` to be that matrix:

```
(AB)x = A(Bx)   for every x.
```

This is the definition, not a convention (UCL MATH0007 §2.2; Clark University, *Composition of linear transformations and matrix multiplication*; D2L, *Matrices as Linear Maps*). The row-column formula `(AB)ᵢⱼ = Σₖ aᵢₖbₖⱼ` is what you get when you expand the composition.

### The column rule

Since `(AB)eⱼ = A(Beⱼ) = A bⱼ`, the `j`-th column of `AB` is `A` applied to the `j`-th column of `B`:

```
AB = A [b₁ b₂ ... bₚ] = [Ab₁ Ab₂ ... Abₚ].
```

That is Strang's "column way" of multiplying matrices, and it is the most useful one for thinking.

### Shapes

```
A (m × n) times B (n × p) = AB (m × p)
```

The inner dimension `n` is the middle space; it must cancel. The outer dimensions give the shape of the result.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A vector x with p = 4 entries goes through B (n × p) to a 3-entry vector, then through A (m × n) to a 2-entry output. The product AB is m × p = 2 × 4.">
<defs><marker id="r71d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Composition: (AB)x = A(Bx)</text>
<rect class="bx" x="24" y="60" width="44" height="18"/>
<text class="s mono" x="46" y="74" text-anchor="middle">x₁</text>
<rect class="bx" x="24" y="78" width="44" height="18"/>
<text class="s mono" x="46" y="92" text-anchor="middle">x₂</text>
<rect class="bx" x="24" y="96" width="44" height="18"/>
<text class="s mono" x="46" y="110" text-anchor="middle">x₃</text>
<rect class="bx" x="24" y="114" width="44" height="18"/>
<text class="s mono" x="46" y="128" text-anchor="middle">x₄</text>
<text class="s m" x="46" y="150" text-anchor="middle">p = 4</text>
<path class="ln" d="M72,105 H108" marker-end="url(#r71d)"/>
<rect class="bxa" x="112" y="64" width="80" height="52" rx="5"/>
<text class="l" x="152" y="88" text-anchor="middle">B</text>
<text class="s mono" x="152" y="106" text-anchor="middle">n × p</text>
<rect class="bx" x="208" y="69" width="44" height="18"/>
<text class="s mono" x="230" y="83" text-anchor="middle">z₁</text>
<rect class="bx" x="208" y="87" width="44" height="18"/>
<text class="s mono" x="230" y="101" text-anchor="middle">z₂</text>
<rect class="bx" x="208" y="105" width="44" height="18"/>
<text class="s mono" x="230" y="119" text-anchor="middle">z₃</text>
<text class="s m" x="230" y="150" text-anchor="middle">n = 3</text>
<path class="ln" d="M256,105 H292" marker-end="url(#r71d)"/>
<rect class="bxa" x="296" y="64" width="80" height="52" rx="5"/>
<text class="l" x="336" y="88" text-anchor="middle">A</text>
<text class="s mono" x="336" y="106" text-anchor="middle">m × n</text>
<rect class="bxo" x="392" y="78" width="44" height="18"/>
<text class="s mono" x="414" y="92" text-anchor="middle">y₁</text>
<rect class="bxo" x="392" y="96" width="44" height="18"/>
<text class="s mono" x="414" y="110" text-anchor="middle">y₂</text>
<text class="s m" x="414" y="150" text-anchor="middle">m = 2</text>
<text class="s" x="20" y="190">AB is m × p = 2 × 4 (the inner n = 3 cancels)</text>
<text class="s" x="20" y="212">column j of AB = A · column j of B</text>
<text class="s m" x="20" y="234">B then A is not A then B: AB ≠ BA in general</text>
</svg>
<figcaption>Composition chains the spaces: p → n → m. The product keeps only the outer sizes, 2 × 4, and each column of AB is A applied to a column of B.</figcaption>
</figure>

### Order matters (non-commutativity)

`AB ≠ BA` in general. The numbers from the rotation/shear example (Upenn CIT 5920; Chabab, *Matrix multiplication as composition*):

```
R = [[0, −1], [1, 0]]     (rotate 90°)
S = [[1,  1], [0, 1]]     (shear)

SR = [[1, −1], [1, 0]]    (rotate, then shear)
RS = [[0, −1], [1, 1]]    (shear, then rotate)
```

They are different matrices because they are different motions. Special pairs do commute: two rotations about the origin, two scalings along the same axes, and any matrix with `I` or with a scalar multiple of `I`.

### Associativity, powers, identities

- `(AB)C = A(BC)`: grouping is free, order is not. This is why writing `ABC` is unambiguous.
- Powers make sense for square matrices: `A² = AA`, `A³ = A²A`. A rotation by `θ` squared is a rotation by `2θ`; a projection satisfies `P² = P` (idempotent).
- `Iₙ` is the identity: `AIₙ = IₘA = A`.
- Product with inverse reverses order: `(AB)⁻¹ = B⁻¹A⁻¹`.
- Transpose reverses order: `(AB)ᵀ = BᵀAᵀ`.
- Determinants multiply: `det(AB) = det(A)det(B)`.

The inverse rule has a physical reading: to undo "put on socks, then shoes", take off the shoes first, then the socks (MIT ES.1803, *Transpose, Inverse, and Determinant*).

### In ML

- Two affine layers with no activation collapse into one: `W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂)`.
- A batch is `Y = XWᵀ + b`: `X (B × d_in)`, `Wᵀ (d_in × d_out)`, `Y (B × d_out)`.
- Attention is a chain of products: `QKᵀ` scores, `softmax` rows, then `(scores)V`.
- A convolution is a structured matrix product (sparse, weight-tied), which is why it can be written as a matmul for analysis but should not be computed as one.

## 5. Identity and inverse

### Identity

The `n × n` **identity matrix** `Iₙ` has 1s on the main diagonal and 0s elsewhere. It is the multiplicative identity:

```
A Iₙ = A  and  Iₘ A = A   for A of size m × n.
```

As a transformation it does nothing: `T_I(x) = x`. It is the matrix analogue of the number 1 (Khan Academy; Statlect; LibreTexts).

### Inverse

For a square matrix `A`, an **inverse** is a matrix `A⁻¹` of the same size with

```
A⁻¹A = I   and   AA⁻¹ = I.
```

If it exists it is unique. Only square matrices can have one, because undoing a map requires the dimensions to match and no information may be lost.

Geometrically `A⁻¹` undoes `A`. The following are equivalent for an `n × n` matrix:

1. `A` is invertible.
2. `det A ≠ 0`.
3. `Ax = 0` has only the solution `x = 0` (trivial null space).
4. `rank(A) = n` (columns are independent; they span `ℝⁿ`).
5. The transformation `T_A` is one-to-one and onto.

(Strang ILA §2.5; LibreTexts, *Matrix Inverses*; MIT ES.1803 notes.)

A matrix with `det A = 0` is **singular**. It squashes space into a lower dimension, and different inputs share an output, so no function can tell which input an output came from.

The 2 × 2 formula:

```
A = [[a, b], [c, d]]      A⁻¹ = 1/(ad − bc) [[d, −b], [−c, a]]      if ad − bc ≠ 0.
```

Example: `A = [[2, 1], [1, 1]]`, `det = 1`, `A⁻¹ = [[1, −1], [−1, 2]]`.

### In practice, never invert

Solving `Ax = b` by `x = A⁻¹b` is mathematically right but computationally wrong:

- computing `A⁻¹` costs `O(n³)` and a solve costs the same order with a smaller constant;
- inversion amplifies floating-point error, especially when `A` is nearly singular (large condition number).

Use `np.linalg.solve(A, b)` (LU with partial pivoting) or a QR/SVD-based solver. In sklearn, `LinearRegression` solves a least-squares problem, not a normal-equation inversion.

The pseudoinverse `A⁺` extends the idea to non-square and singular matrices (via SVD); it gives the least-squares solution of minimum norm.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: A maps v to Av and A inverse brings it back. Bottom: B with determinant zero sends two different inputs, (2,0) and (0,1), to the same output (2,4), so it has no inverse.">
<defs><marker id="r71e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Inverse undoes · singular cannot</text>
<text class="s" x="20" y="50">A = [[2, 1], [1, 1]], det = 1</text>
<rect class="bx" x="20" y="70" width="30" height="22"/>
<text class="s mono" x="35" y="86" text-anchor="middle">1</text>
<rect class="bx" x="20" y="92" width="30" height="22"/>
<text class="s mono" x="35" y="108" text-anchor="middle">1</text>
<path class="ln" d="M56,92 H92" marker-end="url(#r71e)"/>
<rect class="bxa" x="96" y="64" width="50" height="56" rx="5"/>
<text class="l" x="121" y="88" text-anchor="middle">A</text>
<text class="s mono" x="121" y="106" text-anchor="middle">2×2</text>
<rect class="bx" x="154" y="70" width="30" height="22"/>
<text class="s mono" x="169" y="86" text-anchor="middle">3</text>
<rect class="bx" x="154" y="92" width="30" height="22"/>
<text class="s mono" x="169" y="108" text-anchor="middle">2</text>
<path class="ln" d="M190,92 H226" marker-end="url(#r71e)"/>
<rect class="bxo" x="230" y="64" width="50" height="56" rx="5"/>
<text class="l" x="255" y="88" text-anchor="middle">A⁻¹</text>
<text class="s mono" x="255" y="106" text-anchor="middle">2×2</text>
<rect class="bxo" x="288" y="70" width="30" height="22"/>
<text class="s mono" x="303" y="86" text-anchor="middle">1</text>
<rect class="bxo" x="288" y="92" width="30" height="22"/>
<text class="s mono" x="303" y="108" text-anchor="middle">1</text>
<text class="s m" x="20" y="140">A⁻¹(Av) = v · A⁻¹A = AA⁻¹ = I</text>
<line class="gr" x1="20" y1="160" x2="460" y2="160"/>
<text class="s" x="20" y="188">B = [[1, 2], [2, 4]], det = 0</text>
<rect class="bx" x="20" y="210" width="30" height="22"/>
<text class="s mono" x="35" y="226" text-anchor="middle">2</text>
<rect class="bx" x="20" y="232" width="30" height="22"/>
<text class="s mono" x="35" y="248" text-anchor="middle">0</text>
<rect class="bx" x="90" y="210" width="30" height="22"/>
<text class="s mono" x="105" y="226" text-anchor="middle">0</text>
<rect class="bx" x="90" y="232" width="30" height="22"/>
<text class="s mono" x="105" y="248" text-anchor="middle">1</text>
<path class="ln" d="M124,231 H166" marker-end="url(#r71e)"/>
<path class="ln" d="M56,221 C80,221 100,231 166,231" marker-end="url(#r71e)"/>
<rect class="bxw" x="170" y="206" width="60" height="52" rx="5"/>
<text class="l" x="200" y="230" text-anchor="middle">B</text>
<text class="s mono" x="200" y="248" text-anchor="middle">det 0</text>
<path class="ln" d="M234,231 H270" marker-end="url(#r71e)"/>
<rect class="bxw" x="274" y="210" width="30" height="22"/>
<text class="s mono" x="289" y="226" text-anchor="middle">2</text>
<rect class="bxw" x="274" y="232" width="30" height="22"/>
<text class="s mono" x="289" y="248" text-anchor="middle">4</text>
<text class="s wa" x="330" y="220">two inputs,</text>
<text class="s wa" x="330" y="238">one output</text>
<text class="s wa" x="330" y="256">no inverse</text>
<text class="s m" x="20" y="300">B(2, 0) = (2, 4) and B(0, 1) = (2, 4): the map loses information.</text>
<text class="s m" x="20" y="320">A keeps it: det ≠ 0, so the inverse exists.</text>
</svg>
<figcaption>A is invertible and the inverse undoes it; B flattens the plane onto a line, so two inputs collide and no inverse exists.</figcaption>
</figure>

## 6. Transpose

### Definition

The **transpose** `Aᵀ` of an `m × n` matrix is the `n × m` matrix with entries swapped:

```
(Aᵀ)ᵢⱼ = Aⱼᵢ.
```

Rows become columns and columns become rows: it is a flip across the main diagonal. A column vector becomes a row vector and vice versa (Encyclopedia of Mathematics, *Transposed matrix*; Manitoba Math 1220 §3.5).

### Properties

```
(Aᵀ)ᵀ = A
(A + B)ᵀ = Aᵀ + Bᵀ
(cA)ᵀ = cAᵀ
(AB)ᵀ = BᵀAᵀ          (order reverses)
(A⁻¹)ᵀ = (Aᵀ)⁻¹
det(Aᵀ) = det(A)
rank(Aᵀ) = rank(A)
```

The product rule is the one people forget. It follows directly from the entries:

```
((AB)ᵀ)ᵢⱼ = (AB)ⱼᵢ = Σₖ aⱼₖbₖᵢ = Σₖ (Bᵀ)ᵢₖ(Aᵀ)ₖⱼ = (BᵀAᵀ)ᵢⱼ.
```

### Geometric meaning: the adjoint

Write the dot product as `xᵀy`. Then

```
x · (Ay) = xᵀ(Ay) = (Aᵀx)ᵀy = (Aᵀx) · y.
```

The transpose is the matrix that moves from one side of the dot product to the other. It is the **adjoint** of `A` with respect to the Euclidean inner product (MIT 18.06, *Transposes* notes; UCL MATH0005). This is the property that matters in physics and in gradient work, and it is the coordinate-free meaning of "transpose", of which "flip the table" is just the matrix picture.

Consequences:

- **Symmetric matrices** satisfy `A = Aᵀ`. Covariance matrices, Gram matrices `AᵀA` and Hessians of smooth functions are symmetric; symmetric matrices have real eigenvalues and orthogonal eigenvectors (the spectral theorem), which is the engine of PCA.
- `AᵀA` is the Gram matrix of the columns of `A`: `(AᵀA)ᵢⱼ = aᵢ·aⱼ`. It is square, symmetric and positive semidefinite, and it is invertible exactly when the columns are independent.
- The normal equation of least squares is `AᵀAx = Aᵀb`: it says the residual is orthogonal to the column space.

### In ML

- Gradients: for `y = Wx`, `∂y/∂x = W` and `∂L/∂W = (∂L/∂y) xᵀ`; the transpose is what makes the shapes line up.
- Attention: `QKᵀ` computes all pairwise dot products between queries and keys in one product.
- Shape repair: a `(d,)` vector is turned into a `(d, 1)` column or `(1, d)` row with `.T` or `[None, :]`.
- PyTorch's `nn.Linear` stores `W` as `(out, in)` and computes `xAᵀ + b`, which is the same affine map as `Wx + b` with a row-vector convention.

## 7. Orthogonal matrices

### Definition

A real square matrix `Q` is **orthogonal** when

```
QᵀQ = I    (equivalently QQᵀ = I).
```

Since `QᵀQ = I` says `Q` has an inverse and that inverse is `Qᵀ`:

```
Q is orthogonal  ⇔  Q⁻¹ = Qᵀ.
```

The `(i, j)` entry of `QᵀQ` is `qᵢ·qⱼ`, so the definition says exactly: the columns of `Q` are **orthonormal** (unit length, pairwise perpendicular). They form an orthonormal basis of `ℝⁿ` (MathWorld, *Orthogonal Matrix*; MIT OCW RES.18-011 Lecture 12; Rutgers Math 250 Lecture 26).

Note the unfortunate name: "orthogonal matrix" does *not* mean "its columns are merely orthogonal". `[[2, 0], [0, 3]]` has perpendicular columns but is not orthogonal, because the lengths are not 1.

### Equivalent characterizations

For an `n × n` matrix `Q`, all of these are equivalent:

1. `Q` is orthogonal (`QᵀQ = I`).
2. `Q` is invertible and `Q⁻¹ = Qᵀ`.
3. `(Qx)·(Qy) = x·y` for all `x, y`: it preserves the inner product.
4. `‖Qx‖ = ‖x‖` for all `x`: it preserves lengths (an isometry).
5. The columns of `Q` are an orthonormal basis.
6. The rows of `Q` are an orthonormal basis.

Proof sketch: `(Qx)·(Qy) = xᵀQᵀQy = xᵀy` when `QᵀQ = I`; setting `y = x` gives length preservation. Conversely, length preservation plus the polarization identity recovers the inner product, and testing against basis vectors forces `QᵀQ = I` (MIT OCW RES.18-011; Darve, *Numerical Linear Algebra*, §Orthogonal matrices).

Because `det(QᵀQ) = det(Q)² = 1`, an orthogonal matrix has `det Q = ±1`. The sign splits the two families:

- `det Q = +1`: **rotation** (orientation kept).
- `det Q = −1`: **reflection** (orientation flipped; a rotation plus a mirror).

In `ℝ²`, the rotation by `θ` is

```
R(θ) = [[cos θ, −sin θ],
        [sin θ,  cos θ]]
```

and it is orthogonal, with `R(θ)⁻¹ = R(−θ) = R(θ)ᵀ`. Rotations compose by adding angles: `R(θ)R(φ) = R(θ + φ)` (Strang ILA exercise; UNSW Lecture 42).

Projection matrices are *not* orthogonal matrices even though they are symmetric: `P = [[1, 0], [0, 0]]` has `PᵀP = P ≠ I`, `det P = 0`, and it destroys information.

Rectangular matrices with orthonormal columns (`n × k`, `k ≤ n`) satisfy `QᵀQ = Iₖ` but not `QQᵀ = Iₙ`; `QQᵀ` is the orthogonal projection onto the column space instead (Harvard Math 21b, Gram-Schmidt notes).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A 3-4-5 right triangle is rotated 90 degrees. The legs stay 3 and 4 and the hypotenuse stays 5, so lengths and angles are unchanged. The matrix Q of the rotation satisfies Q transpose Q = I and Q inverse = Q transpose.">
<defs><marker id="r71f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r71fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Orthogonal Q: no stretching</text>
<path class="gr" d="M150,210 H270"/>
<path class="gr" d="M150,210 V80"/>
<path class="ln dash" d="M150,210 H234"/>
<path class="ln dash" d="M150,210 V98"/>
<path class="ln dash" d="M234,210 L150,98"/>
<path class="la" d="M150,210 V126"/>
<path class="la" d="M150,210 H38"/>
<path class="la" d="M150,126 L38,210"/>
<text class="s m" x="192" y="228" text-anchor="middle">3</text>
<text class="s ac" x="138" y="174" text-anchor="end">3</text>
<text class="s m" x="204" y="150">5</text>
<text class="s ac" x="86" y="160">5</text>
<text class="s m" x="138" y="120" text-anchor="end">4</text>
<text class="s ac" x="86" y="228" text-anchor="middle">4</text>
<text class="s m" x="192" y="182" text-anchor="middle">unrotated</text>
<text class="s ac" x="94" y="196" text-anchor="middle">rotated 90°</text>
<text class="s mono" x="290" y="70">Q = [[0, −1],</text>
<text class="s mono" x="290" y="90">     [1,  0]]</text>
<text class="s mono ok" x="290" y="124">QᵀQ = I</text>
<text class="s mono ok" x="290" y="148">Q⁻¹ = Qᵀ</text>
<text class="s mono" x="290" y="172">‖Qx‖ = ‖x‖</text>
<text class="s mono" x="290" y="196">det Q = 1</text>
<text class="s m" x="20" y="258">rotation: det 1 · reflection: det −1</text>
<text class="s m" x="20" y="276">both keep lengths and angles</text>
</svg>
<figcaption>A 3-4-5 triangle keeps its side lengths under a 90° rotation: orthogonal matrices move space rigidly, so the transpose is the inverse.</figcaption>
</figure>

### In ML

- **QR decomposition:** every matrix with independent columns is `A = QR`, with `Q` having orthonormal columns and `R` upper triangular. Gram-Schmidt produces it; Householder reflections compute it stably. It is the backbone of least-squares solvers (TU Delft §7.3; Stanford EE263 QR notes).
- **SVD/PCA:** `A = UΣVᵀ` with `U` and `V` orthogonal; PCA's principal axes are the columns of an orthogonal matrix.
- **Orthogonal initialization:** the `Q` from a QR of a random matrix is a random orthogonal matrix, used to keep activations from exploding or vanishing.
- **Normalizing flows and rotations:** orthogonal layers preserve norms exactly, which is why they appear in RoPE-style rotations and in orthogonal weight regularization.
- **Numerical stability:** multiplying by an orthogonal matrix does not amplify error (`‖Qx‖ = ‖x‖`), which is why QR and Householder reflections are preferred over normal equations.

## 8. Common traps

- `AB ≠ BA`. Check the order: `AB` means apply `B` first.
- `AB` is not element-wise. `A * B` in NumPy is the Hadamard product; `A @ B` is the matrix product.
- Shape rule: `(m × n)(n × p) = (m × p)`. The inner sizes must match, and they cancel.
- `(AB)ᵀ = BᵀAᵀ` and `(AB)⁻¹ = B⁻¹A⁻¹`: both reverse the order.
- `det A = 0` means no inverse, not "the inverse is the zero matrix".
- An "orthogonal matrix" needs orthonormal columns, not just perpendicular ones.
- `Wx + b` is affine, not linear, unless `b = 0`.
- Row-vector versus column-vector conventions differ between math and ML code. In PyTorch, `nn.Linear` computes `xAᵀ + b` on the last axis; in the math notes, `Wx + b` is a column vector.

## One-screen recap

A matrix is a linear function. Its columns are where the basis vectors land, so `Ax` is a weighted sum of columns and the output lives in the column space. Composition is matrix multiplication (right matrix first), identity does nothing, and inverse undoes when the determinant is nonzero. The transpose moves a matrix across the dot product, and orthogonal matrices are the ones whose transpose is their inverse, so they preserve lengths and angles and have determinant ±1. Every neural network layer is an affine map `Wx + b`, and every stack of layers is a composition of these maps with nonlinearities in between.

## Sources

1. 3Blue1Brown, *Linear transformations and matrices* — https://www.3blue1brown.com/lessons/linear-transformations
2. 3Blue1Brown, *Matrix multiplication as composition* — https://www.3blue1brown.com/lessons/matrix-multiplication
3. 3Blue1Brown, *The determinant* — https://www.3blue1brown.com/lessons/determinant
4. 3Blue1Brown, *Inverse matrices, column space and null space* — https://www.3blue1brown.com/lessons/inverse-matrices
5. 3Blue1Brown, *Nonsquare matrices as transformations between dimensions* — https://www.3blue1brown.com/lessons/nonsquare-matrices
6. Gilbert Strang, *Introduction to Linear Algebra*, §1.4 Matrix Multiplication AB and CR — https://math.mit.edu/~gs/linearalgebra/ila6/ila6_1_4.pdf
7. Gilbert Strang, *Highlights of Linear Algebra*, I.1 Multiplication Ax Using Columns of A — https://math.mit.edu/classes/18.085/2018FA/highlights.pdf
8. Gilbert Strang, *Introduction to Linear Algebra*, §2.5 Inverse Matrices — https://math.mit.edu/~gs/linearalgebra/ila5/linearalgebra5_2-5.pdf
9. MIT 18.06, *Transposes* — https://web.mit.edu/18.06/www/Spring17/Transposes.pdf
10. MIT OCW RES.18-011, *Lecture 12: Orthogonal Matrices* — https://ocw.mit.edu/courses/res-18-011-algebra-i-student-notes-fall-2021/mit18_701f21_lect12.pdf
11. MIT ES.1803, *Transpose, Inverse, and Determinant* — https://ocw.mit.edu/courses/es-1803-differential-equations-spring-2024/mites_1803_s24_topic15.pdf
12. Wolfram MathWorld, *Orthogonal Matrix* — https://mathworld.wolfram.com/OrthogonalMatrix.html
13. Wolfram MathWorld, *Matrix Inverse* — https://mathworld.wolfram.com/MatrixInverse.html
14. Wolfram MathWorld, *Transpose* — https://mathworld.wolfram.com/Transpose.html
15. Wolfram MathWorld, *Column Space* — https://mathworld.wolfram.com/ColumnSpace.html
16. Rutgers Math 250, *Lecture 26: Orthogonal Matrices* — https://sites.math.rutgers.edu/~cherlin/Courses/250/Lectures/250L26.html
17. TU Delft, *Interactive Linear Algebra*, §3.1 Linear transformations — https://interactivetextbooks.tudelft.nl/linear-algebra/Chapter3/Linear_Transformations.html
18. TU Delft, *Interactive Linear Algebra*, §5.4 Determinants as scale factors — https://interactivetextbooks.tudelft.nl/linear-algebra/Chapter5/DeterminantsExtras.html
19. TU Delft, *Interactive Linear Algebra*, §7.3 Gram-Schmidt and QR — https://interactivetextbooks.tudelft.nl/linear-algebra/Chapter7/GramSchmidt.html
20. ETH Zürich, *Linear Algebra*, Week 3 lecture plan (matrices and linear transformations) — https://ti.inf.ethz.ch/ew/courses/LA24/lecture_plans/week3.pdf
21. UCL MATH0005, *Linear maps* §4.13 — https://www.homepages.ucl.ac.uk/~ucahmto/0005_2024/Ch4.S13.html
22. UCL MATH0007, *Matrix multiplication* §2.2 — https://www.homepages.ucl.ac.uk/~ucahmto/0007/_book/2-2-matrix-multiplication.html
23. Harvard Math 21b, *Lecture 2: Linear transformations* — https://people.math.harvard.edu/~knill/teaching/math22b2019/handouts/lecture02.pdf
24. Harvard Math 21b, *Lecture 13: Gram-Schmidt* — https://people.math.harvard.edu/~knill/teaching/math21b2023/handouts/lecture13.pdf
25. LibreTexts, *Matrix Transformations* (Margalit and Rabinoff) — https://math.libretexts.org/Bookshelves/Linear_Algebra/Interactive_Linear_Algebra_(Margalit_and_Rabinoff)/03:_Linear_Transformations_and_Matrix_Algebra/3.01:_Matrix_Transformations
26. LibreTexts, *Properties of Linear Transformations* (Hartman) — https://math.libretexts.org/Bookshelves/Linear_Algebra/Fundamentals_of_Matrix_Algebra_(Hartman)/05:_Graphical_Explorations_of_Vectors/5.02:_Properties_of_Linear_Transformations
27. LibreTexts, *Matrix Inverses* (Margalit and Rabinoff) — https://math.libretexts.org/Bookshelves/Linear_Algebra/Interactive_Linear_Algebra_(Margalit_and_Rabinoff)/03:_Linear_Transformations_and_Matrix_Algebra/3.05:_Matrix_Inverses
28. LibreTexts, *The Transpose* (Kuttler) — https://math.libretexts.org/Bookshelves/Linear_Algebra/A_First_Course_in_Linear_Algebra_(Kuttler)/02:_Matrices/2.05:_The_Transpose
29. AMSI, *Transformations* (determinants of rotation, reflection, projection) — https://amsi.org.au/ESA_Senior_Years/PDF/PDFvcaa/transformations8a.pdf
30. Upenn CIT 5920, *Matrix Product* (rotation then shear) — https://www.engineering.upenn.edu/~cit5920/knowledge/objects/vectors-and-matrices/matrix-product
31. D2L, *Matrices as Linear Maps* — https://d2l.smola.org/chapter_mdl-linear-algebra/mdl-linear-maps.html
32. Clark University, *Composition of linear transformations and matrix multiplication* — http://aleph0.clarku.edu/~ma130/composition.pdf
33. PyTorch, *torch.nn.Linear* documentation — https://docs.pytorch.org/docs/main/generated/torch.nn.Linear.html
34. Stanford EE263, *QR factorization* notes — https://ee263.stanford.edu/lectures/26q3/original/09_qr.pdf
35. UNSW, *Lecture 42: Orthogonal matrices and rotations* — https://web.maths.unsw.edu.au/~danielch/linear12/lecture42.pdf
36. Eric Darve, *Numerical Linear Algebra*, Orthogonal matrices — https://ericdarve.github.io/NLA/content/orthogonal_matrices.html

# 073 — Hadamard product

**Part:** 03 Mathematical Foundations > Linear Algebra: Vectors, Matrices & Structure  
**Status:** done  
**Started:** 2026-12-21  
**Method:** Fetch sources → deep-read → source notes → report

## What we are looking at

The Hadamard product is the entrywise product of two matrices of the same shape:

`(A ⊙ B)ᵢⱼ = Aᵢⱼ · Bᵢⱼ`

It is also called the Schur product, the entrywise product, the element-wise product or the pointwise product (Wikipedia, *Hadamard product*: https://en.wikipedia.org/wiki/Hadamard_product_(matrices); MathWorld, *Hadamard Matrix Product*: https://mathworld.wolfram.com/HadamardMatrixProduct.html; nLab: https://ncatlab.org/nlab/show/Hadamard+product). Matrix analysis usually writes `A ∘ B`; machine learning usually writes `A ⊙ B` (Wikipedia). The Matrix Cookbook lists `A ⊙ B` as the Hadamard product in its notation table (Petersen & Pedersen: https://www.cse.cuhk.edu.hk/~cslui/CSCI3320_LECTURES/The_Matrix_Cookbook.pdf).

**The shape rule is strict:** `A` and `B` must have the same number of rows *and* the same number of columns. There is no inner dimension that may match up, so for `m×n` and `p×q` with `m ≠ p` or `n ≠ q` the product is simply undefined (Wikipedia; MathWorld). The result has the shape of the inputs.

Worked example from Wikipedia:

`[[2, 3, 1], [0, 8, -2]] ⊙ [[3, 1, 4], [7, 9, 5]] = [[6, 3, 4], [0, 72, -10]]`

A clean way to think about it: the `m×n` matrices over a ring `R` are the same thing as all functions from the index set `[m]×[n]` to `R`, and the Hadamard product is just pointwise multiplication in that function algebra (nLab). Addition of matrices is pointwise too, so matrices with `+` and `⊙` form a commutative semiring, while `+` and the usual product form a non-commutative one.

## A second product: what each one is for

<figure class="dg">
<svg viewBox="0 0 480 302" role="img" aria-label="Two 2 by 2 matrices combined two ways. Hadamard: 2x3=6, 3x1=3, 1x4=4, 0x7=0. Matrix product: 18, 23, 3, 1.">
<rect class="bx" x="20" y="44" width="44" height="30"/>
<text class="mono s" x="42" y="63" text-anchor="middle">2</text>
<rect class="bx" x="64" y="44" width="44" height="30"/>
<text class="mono s" x="86" y="63" text-anchor="middle">3</text>
<rect class="bx" x="20" y="74" width="44" height="30"/>
<text class="mono s" x="42" y="93" text-anchor="middle">1</text>
<rect class="bx" x="64" y="74" width="44" height="30"/>
<text class="mono s" x="86" y="93" text-anchor="middle">0</text>
<text class="l" x="128" y="79">⊙</text>
<rect class="bx" x="140" y="44" width="44" height="30"/>
<text class="mono s" x="162" y="63" text-anchor="middle">3</text>
<rect class="bx" x="184" y="44" width="44" height="30"/>
<text class="mono s" x="206" y="63" text-anchor="middle">1</text>
<rect class="bx" x="140" y="74" width="44" height="30"/>
<text class="mono s" x="162" y="93" text-anchor="middle">4</text>
<rect class="bx" x="184" y="74" width="44" height="30"/>
<text class="mono s" x="206" y="93" text-anchor="middle">7</text>
<text class="l" x="248" y="79">=</text>
<rect class="bx" x="260" y="44" width="44" height="30"/>
<text class="mono s" x="282" y="63" text-anchor="middle">6</text>
<rect class="bx" x="304" y="44" width="44" height="30"/>
<text class="mono s" x="326" y="63" text-anchor="middle">3</text>
<rect class="bx" x="260" y="74" width="44" height="30"/>
<text class="mono s" x="282" y="93" text-anchor="middle">4</text>
<rect class="bx" x="304" y="74" width="44" height="30"/>
<text class="mono s" x="326" y="93" text-anchor="middle">0</text>
<text class="s m" x="20" y="122">A</text>
<text class="s m" x="140" y="122">B</text>
<text class="s m" x="260" y="122">A ⊙ B</text>
<text class="h" x="20" y="170">Matrix product: row times column</text>
<rect class="bxa" x="20" y="190" width="44" height="30"/>
<text class="mono s" x="42" y="209" text-anchor="middle">2</text>
<rect class="bxa" x="64" y="190" width="44" height="30"/>
<text class="mono s" x="86" y="209" text-anchor="middle">3</text>
<rect class="bx" x="20" y="220" width="44" height="30"/>
<text class="mono s" x="42" y="239" text-anchor="middle">1</text>
<rect class="bx" x="64" y="220" width="44" height="30"/>
<text class="mono s" x="86" y="239" text-anchor="middle">0</text>
<rect class="bxa" x="140" y="190" width="44" height="30"/>
<text class="mono s" x="162" y="209" text-anchor="middle">3</text>
<rect class="bx" x="184" y="190" width="44" height="30"/>
<text class="mono s" x="206" y="209" text-anchor="middle">1</text>
<rect class="bxa" x="140" y="220" width="44" height="30"/>
<text class="mono s" x="162" y="239" text-anchor="middle">4</text>
<rect class="bx" x="184" y="220" width="44" height="30"/>
<text class="mono s" x="206" y="239" text-anchor="middle">7</text>
<text class="l" x="248" y="225">=</text>
<rect class="bxa" x="260" y="190" width="44" height="30"/>
<text class="mono s" x="282" y="209" text-anchor="middle">18</text>
<rect class="bx" x="304" y="190" width="44" height="30"/>
<text class="mono s" x="326" y="209" text-anchor="middle">23</text>
<rect class="bx" x="260" y="220" width="44" height="30"/>
<text class="mono s" x="282" y="239" text-anchor="middle">3</text>
<rect class="bx" x="304" y="220" width="44" height="30"/>
<text class="mono s" x="326" y="239" text-anchor="middle">1</text>
<text class="s m" x="20" y="272">row 1 of A · column 1 of B = 2·3 + 3·4 = 18</text>
<text class="s m" x="20" y="292">A ⊙ B keeps the shape; A B mixes rows with columns.</text>
</svg>
<figcaption>The same A and B: the Hadamard product multiplies matching cells; the matrix product combines row 1 with column 1.</figcaption>
</figure>

Matrix product: `(AB)ᵢⱼ = Σₖ Aᵢₖ Bₖⱼ`. The shared index `k` is summed, so the inner dimensions must agree, the result is generally a different shape, and the operation is not commutative. It is the product that composes linear maps: if `A` and `B` are transformations, `AB` is "do `B`, then `A`".

Hadamard product: no index is summed, every dimension must agree, the shape never changes, and it is commutative. It is the product that says *scale each coordinate on its own*. John D. Cook puts it well: the entrywise product "hardly involves the matrix structure" — it treats the matrix as an ordered container of numbers rather than as a linear transformation (https://www.johndcook.com/blog/2018/10/10/hadamard-product). The surprise is that it still interacts cleanly with the linear structure (Frobenius inner product, positive semidefinite cone, Kronecker products).

| | Hadamard `A ⊙ B` | Matrix product `AB` |
|---|---|---|
| shapes | identical `m×n` | `(m×k)(k×n)` |
| entry | `Aᵢⱼ Bᵢⱼ` | `Σₖ Aᵢₖ Bₖⱼ` |
| shape out | `m×n` | `m×n` |
| identity | all-ones `J` | `I` |
| inverse | iff every entry ≠ 0 | iff nonsingular |
| commutative | yes | no |
| cost | `O(mn)` | `O(mnk)` naive |
| job | scale, mask, gate | mix, compose |

The identity under Hadamard multiplication is the all-ones matrix `J`, not `I`, and a matrix has a Hadamard inverse exactly when every entry is invertible (over a field: none is zero) (Wikipedia). If `A` and `B` are both diagonal, the two products coincide.

## Properties to keep

All of these are from the Wikipedia *Hadamard product* page unless another source is named:

- Commutative, associative, distributive over addition: `A⊙B = B⊙A`, `A⊙(B⊙C) = (A⊙B)⊙C`, `A⊙(B+C) = A⊙B + A⊙C`, `(kA)⊙B = k(A⊙B)`, `A⊙0 = 0`.
- `diag(a) = (a 1ᵀ) ⊙ I`, and `a ⊙ b = D_a b = D_b a` (`D_a` is the diagonal matrix).
- Frobenius inner product: `1ᵀ(A⊙B)1 = Σᵢⱼ Aᵢⱼ Bᵢⱼ = tr(ABᵀ) = ⟨A, B⟩_F` (also https://en.wikipedia.org/wiki/Frobenius_inner_product). The sum of the Hadamard product is a dot product.
- Row sums: `Σⱼ (A⊙B)ᵢⱼ = (ABᵀ)ᵢᵢ`, the diagonal of `ABᵀ`.
- `(A⊙B)y = diag(A D_y Bᵀ)`.
- For diagonal `D`, `E`: `D(A⊙B)E = (DAE)⊙B = (DA)⊙(BE) = (AE)⊙(DB) = A⊙(DBE)`.
- Mixed-product property with the Kronecker product: `(A⊗B)⊙(C⊗D) = (A⊙C)⊗(B⊙D)`, and `A⊙B` is a principal submatrix of `A⊗B` (also https://en.wikipedia.org/wiki/Kronecker_product).
- Rank inequality: `rank(A⊙B) ≤ rank(A) rank(B)`, which follows from the Kronecker principal-submatrix fact.
- Vectorization: `vec(A⊙B) = vec(A) ⊙ vec(B)` (https://en.wikipedia.org/wiki/Vectorization_(mathematics)).

## The Schur product theorem: PSD in, PSD out

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Row x sub i of length 2 tensor row y sub i of length 2 gives z sub i of length 4: 3, 4, 6, 8. The dot product of z sub i and z sub j equals the product of the dot products of x and of y.">
<text class="h" x="20" y="24">Gram factors turn ⊙ into a dot product</text>
<rect class="bx" x="20" y="48" width="36" height="30"/>
<text class="mono s" x="38" y="67" text-anchor="middle">1</text>
<rect class="bx" x="56" y="48" width="36" height="30"/>
<text class="mono s" x="74" y="67" text-anchor="middle">2</text>
<text class="l" x="100" y="68">⊗</text>
<rect class="bx" x="120" y="48" width="36" height="30"/>
<text class="mono s" x="138" y="67" text-anchor="middle">3</text>
<rect class="bx" x="156" y="48" width="36" height="30"/>
<text class="mono s" x="174" y="67" text-anchor="middle">4</text>
<text class="l" x="198" y="68">=</text>
<rect class="bx" x="218" y="48" width="36" height="30"/>
<text class="mono s" x="236" y="67" text-anchor="middle">3</text>
<rect class="bx" x="254" y="48" width="36" height="30"/>
<text class="mono s" x="272" y="67" text-anchor="middle">4</text>
<rect class="bx" x="290" y="48" width="36" height="30"/>
<text class="mono s" x="308" y="67" text-anchor="middle">6</text>
<rect class="bx" x="326" y="48" width="36" height="30"/>
<text class="mono s" x="344" y="67" text-anchor="middle">8</text>
<text class="s m" x="20" y="100">xᵢ (2,)</text>
<text class="s m" x="120" y="100">yᵢ (2,)</text>
<text class="s m" x="218" y="100">zᵢ = xᵢ ⊗ yᵢ (4,)</text>
<text class="s m" x="20" y="140">A = X Xᵀ and B = Y Yᵀ, so Aᵢⱼ = (xᵢ · xⱼ) and Bᵢⱼ = (yᵢ · yⱼ).</text>
<text class="s m" x="20" y="162">(xᵢ · xⱼ)(yᵢ · yⱼ) = (xᵢ ⊗ yᵢ) · (xⱼ ⊗ yⱼ) = zᵢ · zⱼ</text>
<text class="s m" x="20" y="184">so A ⊙ B = Z Zᵀ is itself a Gram matrix.</text>
</svg>
<figcaption>zᵢ = xᵢ ⊗ yᵢ makes (zᵢ · zⱼ) = (xᵢ · xⱼ)(yᵢ · yⱼ), which is exactly the entry of A ⊙ B.</figcaption>
</figure>

If `A` and `B` are positive semidefinite, so is `A⊙B`; if both are positive definite, so is the Hadamard product. This is the **Schur product theorem**, proved by Issai Schur in 1911 (Wikipedia, *Schur product theorem*: https://en.wikipedia.org/wiki/Schur_product_theorem; MacTutor on the naming: https://mathshistory.st-andrews.ac.uk/Miller/mathword/h/; lecture notes: https://mathweb.ucsd.edu/~njw/Teaching/Math271C/Lecture_03.pdf).

The Gram proof is the one to remember. Write `A = XXᵀ` and `B = YYᵀ` with rows `xᵢ` and `yᵢ`. Then

`(A⊙B)ᵢⱼ = (xᵢ·xⱼ)(yᵢ·yⱼ) = (xᵢ⊗yᵢ)·(xⱼ⊗yⱼ)`,

so `A⊙B = ZZᵀ` with `zᵢ = xᵢ⊗yᵢ`: it is a Gram matrix, hence PSD. Other proofs, including a trace proof, are collected by Ethan Epperly (https://ethanepperly.com/index.php/2025/02/25/the-schur-product-theorem).

Consequences:

- `det(A⊙B) ≥ det(A) det(B)` for PSD `A`, `B` (Wikipedia).
- **Oppenheim's inequality**: `det(M⊙N) ≥ det(N) ∏ᵢ Mᵢᵢ` for PSD `M`, `N` (https://en.wikipedia.org/wiki/Positive-definite_matrix, citing Horn & Johnson, *Topics in Matrix Analysis*, Theorem 7.8.16).
- Eigenvalue products: `∏ᵢ₌ₖⁿ λᵢ(A⊙B) ≥ ∏ᵢ₌ₖⁿ λᵢ(AB)` for positive-definite `A`, `B`.
- The converse in one direction: if `M` is symmetric and `M⊙N` is positive definite for every positive-definite `N`, then `M` is positive definite.
- Kernel consequence: a PSD kernel is a PSD kernel matrix, and the Hadamard product of two PSD matrices is PSD, so the pointwise product of two kernels is again a kernel.

## Hadamard vs matrix product in backprop

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="A layer: forward z = a Wᵀ (matmul), then h = σ(z) elementwise. Backward: dz = dh ⊙ σ′(z) (Hadamard), then da and dW by matrix products.">
<defs><marker id="h73r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="h73r2b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Forward</text>
<rect class="bx" x="20" y="40" width="120" height="40" rx="6"/>
<text class="mono" x="80" y="58" text-anchor="middle">a</text>
<text class="s m" x="80" y="72" text-anchor="middle">(B, in)</text>
<rect class="bxa" x="180" y="40" width="130" height="40" rx="6"/>
<text class="mono" x="245" y="58" text-anchor="middle">z = a Wᵀ</text>
<text class="s m" x="245" y="72" text-anchor="middle">matmul</text>
<rect class="bx" x="350" y="40" width="110" height="40" rx="6"/>
<text class="mono" x="405" y="58" text-anchor="middle">h = σ(z)</text>
<text class="s m" x="405" y="72" text-anchor="middle">elementwise</text>
<path class="ln" d="M140,60 H176" marker-end="url(#h73r2a)"/>
<path class="ln" d="M310,60 H346" marker-end="url(#h73r2a)"/>
<text class="h" x="20" y="136">Backward</text>
<rect class="bx" x="20" y="152" width="120" height="40" rx="6"/>
<text class="mono" x="80" y="170" text-anchor="middle">da</text>
<text class="s m" x="80" y="184" text-anchor="middle">(B, in)</text>
<rect class="bxo" x="180" y="152" width="130" height="40" rx="6"/>
<text class="mono" x="245" y="170" text-anchor="middle">dz = dh ⊙ σ′(z)</text>
<text class="s m" x="245" y="184" text-anchor="middle">Hadamard</text>
<rect class="bx" x="350" y="152" width="110" height="40" rx="6"/>
<text class="mono" x="405" y="170" text-anchor="middle">dh</text>
<text class="s m" x="405" y="184" text-anchor="middle">(B, out)</text>
<path class="lo" d="M346,172 H314" marker-end="url(#h73r2b)"/>
<path class="lo" d="M176,172 H144" marker-end="url(#h73r2b)"/>
<rect class="bx" x="180" y="230" width="130" height="40" rx="6"/>
<text class="mono" x="245" y="248" text-anchor="middle">dW = dzᵀ a</text>
<text class="s m" x="245" y="262" text-anchor="middle">matmul · (out, in)</text>
<path class="ln dash" d="M245,192 V226" marker-end="url(#h73r2a)"/>
</svg>
<figcaption>One layer, two kinds of product: the matmul mixes features, the Hadamard product applies σ′ element by element.</figcaption>
</figure>

A layer computes `z = W a + b` (in a batch: `Z = A Wᵀ + b`) and then applies a nonlinearity `σ` element by element. The matrix product is where features *mix*; the Hadamard product is where each feature is *reweighted in place*.

The backpropagation formulas for a fully connected network (Wikipedia, *Backpropagation*: https://en.wikipedia.org/wiki/Backpropagation):

- `δᴸ = ∇ₐC ⊙ σ′(zᴸ)`
- `δˡ = (Wˡ⁺¹ᵀ δˡ⁺¹) ⊙ σ′(zˡ)`
- `dWˡ = δˡ (aˡ⁻¹)ᵀ`, `dbˡ = δˡ`, `daˡ⁻¹ = Wˡᵀ δˡ`

The Wikipedia derivation makes the point explicitly: the derivative of an elementwise activation is a *diagonal matrix*, "often represented as the Hadamard product with the vector of derivatives... mathematically identical but better matches the internal representation of the derivatives as a vector rather than a diagonal matrix."

The autodiff view is the same picture. For a multiply gate `y = x ⊙ w`, the backward pass is `dx = dy ⊙ w` and `dw = dy ⊙ x`: each local gradient is the *other* input, and the forward values are cached for it (CS231n, *Backpropagation*: https://cs231n.github.io/optimization-2/). A micrograd-style engine implements exactly this in its `mul` node's `_backward`.

Two more Hadamard products you meet on every transformer backward pass:

- **Softmax.** Its Jacobian is `J = diag(p) − p pᵀ`, and the VJP with incoming `dp` is `dz = p ⊙ (dp − (dp·p) 1)`: a Hadamard product plus one scalar (https://llm.liko.page/learn/attention-backward).
- **Masks and dropout.** A 0/1 mask is applied entrywise (`S ⊙ mask`, or an additive `−∞` mask before softmax), and dropout is `ỹ = (y ⊙ m)/p` forward with `dy = dỹ ⊙ m/p` backward: the same mask, no new random numbers (Srivastava et al., *Dropout*: https://arxiv.org/pdf/1207.0580; explanation: https://prutor.ai/courses/38/read/dropout).

Rule of thumb: **if an operation treats each coordinate independently, its backward pass is a Hadamard product; if it combines coordinates, its backward pass is a matrix product.**

## Broadcasting: one Hadamard product, many shapes

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="A 2 by 3 matrix times a length 3 vector. Forward copies the vector into both rows: y = [[2,2,0],[6,0,3]]. Backward: dX equals dY, and db is the column sums of dY, [5,7,9].">
<text class="h" x="20" y="24">Forward: b is copied into every row</text>
<rect class="bx" x="20" y="46" width="40" height="28"/>
<text class="mono s" x="40" y="64" text-anchor="middle">1</text>
<rect class="bx" x="60" y="46" width="40" height="28"/>
<text class="mono s" x="80" y="64" text-anchor="middle">2</text>
<rect class="bx" x="100" y="46" width="40" height="28"/>
<text class="mono s" x="120" y="64" text-anchor="middle">0</text>
<rect class="bx" x="20" y="74" width="40" height="28"/>
<text class="mono s" x="40" y="92" text-anchor="middle">3</text>
<rect class="bx" x="60" y="74" width="40" height="28"/>
<text class="mono s" x="80" y="92" text-anchor="middle">0</text>
<rect class="bx" x="100" y="74" width="40" height="28"/>
<text class="mono s" x="120" y="92" text-anchor="middle">1</text>
<text class="l" x="146" y="68">⊙</text>
<rect class="bx" x="156" y="46" width="40" height="28"/>
<text class="mono s" x="176" y="64" text-anchor="middle">2</text>
<rect class="bx" x="196" y="46" width="40" height="28"/>
<text class="mono s" x="216" y="64" text-anchor="middle">1</text>
<rect class="bx" x="236" y="46" width="40" height="28"/>
<text class="mono s" x="256" y="64" text-anchor="middle">3</text>
<text class="l" x="284" y="68">=</text>
<rect class="bx" x="296" y="46" width="40" height="28"/>
<text class="mono s" x="316" y="64" text-anchor="middle">2</text>
<rect class="bx" x="336" y="46" width="40" height="28"/>
<text class="mono s" x="356" y="64" text-anchor="middle">2</text>
<rect class="bx" x="376" y="46" width="40" height="28"/>
<text class="mono s" x="396" y="64" text-anchor="middle">0</text>
<rect class="bx" x="296" y="74" width="40" height="28"/>
<text class="mono s" x="316" y="92" text-anchor="middle">6</text>
<rect class="bx" x="336" y="74" width="40" height="28"/>
<text class="mono s" x="356" y="92" text-anchor="middle">0</text>
<rect class="bx" x="376" y="74" width="40" height="28"/>
<text class="mono s" x="396" y="92" text-anchor="middle">3</text>
<text class="s m" x="20" y="116">x (2, 3)</text>
<text class="s m" x="156" y="116">b (3,)</text>
<text class="s m" x="296" y="116">y (2, 3)</text>
<text class="s m" x="20" y="136">b has one row, used twice: it is stretched, not stored twice.</text>
<text class="h" x="20" y="176">Backward: gradients add up over the copies</text>
<rect class="bx" x="20" y="196" width="40" height="28"/>
<text class="mono s" x="40" y="214" text-anchor="middle">1</text>
<rect class="bx" x="60" y="196" width="40" height="28"/>
<text class="mono s" x="80" y="214" text-anchor="middle">2</text>
<rect class="bx" x="100" y="196" width="40" height="28"/>
<text class="mono s" x="120" y="214" text-anchor="middle">3</text>
<rect class="bx" x="20" y="224" width="40" height="28"/>
<text class="mono s" x="40" y="242" text-anchor="middle">4</text>
<rect class="bx" x="60" y="224" width="40" height="28"/>
<text class="mono s" x="80" y="242" text-anchor="middle">5</text>
<rect class="bx" x="100" y="224" width="40" height="28"/>
<text class="mono s" x="120" y="242" text-anchor="middle">6</text>
<text class="l" x="150" y="228">→</text>
<rect class="bx" x="168" y="196" width="40" height="28"/>
<text class="mono s" x="188" y="214" text-anchor="middle">1</text>
<rect class="bx" x="208" y="196" width="40" height="28"/>
<text class="mono s" x="228" y="214" text-anchor="middle">2</text>
<rect class="bx" x="248" y="196" width="40" height="28"/>
<text class="mono s" x="268" y="214" text-anchor="middle">3</text>
<rect class="bx" x="168" y="224" width="40" height="28"/>
<text class="mono s" x="188" y="242" text-anchor="middle">4</text>
<rect class="bx" x="208" y="224" width="40" height="28"/>
<text class="mono s" x="228" y="242" text-anchor="middle">5</text>
<rect class="bx" x="248" y="224" width="40" height="28"/>
<text class="mono s" x="268" y="242" text-anchor="middle">6</text>
<text class="l" x="298" y="228">→</text>
<rect class="bx" x="316" y="196" width="40" height="28"/>
<text class="mono s" x="336" y="214" text-anchor="middle">5</text>
<rect class="bx" x="356" y="196" width="40" height="28"/>
<text class="mono s" x="376" y="214" text-anchor="middle">7</text>
<rect class="bx" x="396" y="196" width="40" height="28"/>
<text class="mono s" x="416" y="214" text-anchor="middle">9</text>
<text class="s m" x="20" y="266">dY (2, 3)</text>
<text class="s m" x="168" y="266">dX = dY</text>
<text class="s m" x="316" y="266">db = column sums</text>
<text class="s m" x="20" y="286">Both rows used b, so db = row 1 + row 2 = [5, 7, 9].</text>
</svg>
<figcaption>Broadcasting forward copies b; backward sums the gradient back down to b’s shape.</figcaption>
</figure>

NumPy's rule: align the shapes from the right; two dimensions are compatible when they are equal or one of them is 1; a size-1 dimension is stretched to the other size; missing leading dimensions count as 1 (https://numpy.org/doc/stable/user/basics.broadcasting.html). PyTorch follows the same semantics (https://docs.pytorch.org/docs/main/notes/broadcasting.html).

For a batch of activations `(B, T, C)`:

| second operand | result shape | meaning |
|---|---|---|
| `(C,)` | `(B, T, C)` | per-channel scale (LayerNorm gain, head scale) |
| `(B, T, 1)` | `(B, T, C)` | per-token scale (mask, gate) |
| `(1, 1, C)` | `(B, T, C)` | same as `(C,)`, written explicitly |
| `(B, 1, C)` | `(B, T, C)` | per-batch, per-channel |
| `(3,)` with `(3, 1)` | `(3, 3)` | the bug: sizes line up the wrong way |

Backward is the adjoint of stretching, and the adjoint of copying is adding: for each operand, sum the incoming gradient over the axes that broadcasting stretched, keeping dimensions so the result matches the operand's shape. In the example, `dX = dY` (X was the large operand) and `db = dY.sum(axis=0)` = column sums = `[5, 7, 9]`. A `(B,T,C)` gradient against a `(C,)` bias is `dY.sum(axis=(0,1))`. PyTorch's autograd does this expansion-and-sum automatically in the backward pass.

Mnemonic: **forward copies, backward adds.** That is also why a broadcast forward is free (no memory is materialized) while its backward is slightly more work (a reduction).

## Why elementwise ops are gradient-efficient

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Five by five Jacobians: for an elementwise function only the diagonal is nonzero, five entries; for a dense linear map all twenty-five entries are nonzero.">
<text class="h" x="20" y="24">Elementwise y = f(x)</text>
<rect class="bxa" x="20" y="44" width="30" height="30"/>
<text class="mono s" x="35" y="63" text-anchor="middle"></text>
<rect class="bx" x="50" y="44" width="30" height="30"/>
<text class="mono s" x="65" y="63" text-anchor="middle"></text>
<rect class="bx" x="80" y="44" width="30" height="30"/>
<text class="mono s" x="95" y="63" text-anchor="middle"></text>
<rect class="bx" x="110" y="44" width="30" height="30"/>
<text class="mono s" x="125" y="63" text-anchor="middle"></text>
<rect class="bx" x="140" y="44" width="30" height="30"/>
<text class="mono s" x="155" y="63" text-anchor="middle"></text>
<rect class="bx" x="20" y="74" width="30" height="30"/>
<text class="mono s" x="35" y="93" text-anchor="middle"></text>
<rect class="bxa" x="50" y="74" width="30" height="30"/>
<text class="mono s" x="65" y="93" text-anchor="middle"></text>
<rect class="bx" x="80" y="74" width="30" height="30"/>
<text class="mono s" x="95" y="93" text-anchor="middle"></text>
<rect class="bx" x="110" y="74" width="30" height="30"/>
<text class="mono s" x="125" y="93" text-anchor="middle"></text>
<rect class="bx" x="140" y="74" width="30" height="30"/>
<text class="mono s" x="155" y="93" text-anchor="middle"></text>
<rect class="bx" x="20" y="104" width="30" height="30"/>
<text class="mono s" x="35" y="123" text-anchor="middle"></text>
<rect class="bx" x="50" y="104" width="30" height="30"/>
<text class="mono s" x="65" y="123" text-anchor="middle"></text>
<rect class="bxa" x="80" y="104" width="30" height="30"/>
<text class="mono s" x="95" y="123" text-anchor="middle"></text>
<rect class="bx" x="110" y="104" width="30" height="30"/>
<text class="mono s" x="125" y="123" text-anchor="middle"></text>
<rect class="bx" x="140" y="104" width="30" height="30"/>
<text class="mono s" x="155" y="123" text-anchor="middle"></text>
<rect class="bx" x="20" y="134" width="30" height="30"/>
<text class="mono s" x="35" y="153" text-anchor="middle"></text>
<rect class="bx" x="50" y="134" width="30" height="30"/>
<text class="mono s" x="65" y="153" text-anchor="middle"></text>
<rect class="bx" x="80" y="134" width="30" height="30"/>
<text class="mono s" x="95" y="153" text-anchor="middle"></text>
<rect class="bxa" x="110" y="134" width="30" height="30"/>
<text class="mono s" x="125" y="153" text-anchor="middle"></text>
<rect class="bx" x="140" y="134" width="30" height="30"/>
<text class="mono s" x="155" y="153" text-anchor="middle"></text>
<rect class="bx" x="20" y="164" width="30" height="30"/>
<text class="mono s" x="35" y="183" text-anchor="middle"></text>
<rect class="bx" x="50" y="164" width="30" height="30"/>
<text class="mono s" x="65" y="183" text-anchor="middle"></text>
<rect class="bx" x="80" y="164" width="30" height="30"/>
<text class="mono s" x="95" y="183" text-anchor="middle"></text>
<rect class="bx" x="110" y="164" width="30" height="30"/>
<text class="mono s" x="125" y="183" text-anchor="middle"></text>
<rect class="bxa" x="140" y="164" width="30" height="30"/>
<text class="mono s" x="155" y="183" text-anchor="middle"></text>
<text class="s m" x="20" y="224">Jacobian has n nonzeros:</text>
<text class="s m" x="20" y="242">one f′(xᵢ) per input.</text>
<text class="h" x="260" y="24">Linear z = W x</text>
<rect class="bxa" x="260" y="44" width="30" height="30"/>
<text class="mono s" x="275" y="63" text-anchor="middle"></text>
<rect class="bxa" x="290" y="44" width="30" height="30"/>
<text class="mono s" x="305" y="63" text-anchor="middle"></text>
<rect class="bxa" x="320" y="44" width="30" height="30"/>
<text class="mono s" x="335" y="63" text-anchor="middle"></text>
<rect class="bxa" x="350" y="44" width="30" height="30"/>
<text class="mono s" x="365" y="63" text-anchor="middle"></text>
<rect class="bxa" x="380" y="44" width="30" height="30"/>
<text class="mono s" x="395" y="63" text-anchor="middle"></text>
<rect class="bxa" x="260" y="74" width="30" height="30"/>
<text class="mono s" x="275" y="93" text-anchor="middle"></text>
<rect class="bxa" x="290" y="74" width="30" height="30"/>
<text class="mono s" x="305" y="93" text-anchor="middle"></text>
<rect class="bxa" x="320" y="74" width="30" height="30"/>
<text class="mono s" x="335" y="93" text-anchor="middle"></text>
<rect class="bxa" x="350" y="74" width="30" height="30"/>
<text class="mono s" x="365" y="93" text-anchor="middle"></text>
<rect class="bxa" x="380" y="74" width="30" height="30"/>
<text class="mono s" x="395" y="93" text-anchor="middle"></text>
<rect class="bxa" x="260" y="104" width="30" height="30"/>
<text class="mono s" x="275" y="123" text-anchor="middle"></text>
<rect class="bxa" x="290" y="104" width="30" height="30"/>
<text class="mono s" x="305" y="123" text-anchor="middle"></text>
<rect class="bxa" x="320" y="104" width="30" height="30"/>
<text class="mono s" x="335" y="123" text-anchor="middle"></text>
<rect class="bxa" x="350" y="104" width="30" height="30"/>
<text class="mono s" x="365" y="123" text-anchor="middle"></text>
<rect class="bxa" x="380" y="104" width="30" height="30"/>
<text class="mono s" x="395" y="123" text-anchor="middle"></text>
<rect class="bxa" x="260" y="134" width="30" height="30"/>
<text class="mono s" x="275" y="153" text-anchor="middle"></text>
<rect class="bxa" x="290" y="134" width="30" height="30"/>
<text class="mono s" x="305" y="153" text-anchor="middle"></text>
<rect class="bxa" x="320" y="134" width="30" height="30"/>
<text class="mono s" x="335" y="153" text-anchor="middle"></text>
<rect class="bxa" x="350" y="134" width="30" height="30"/>
<text class="mono s" x="365" y="153" text-anchor="middle"></text>
<rect class="bxa" x="380" y="134" width="30" height="30"/>
<text class="mono s" x="395" y="153" text-anchor="middle"></text>
<rect class="bxa" x="260" y="164" width="30" height="30"/>
<text class="mono s" x="275" y="183" text-anchor="middle"></text>
<rect class="bxa" x="290" y="164" width="30" height="30"/>
<text class="mono s" x="305" y="183" text-anchor="middle"></text>
<rect class="bxa" x="320" y="164" width="30" height="30"/>
<text class="mono s" x="335" y="183" text-anchor="middle"></text>
<rect class="bxa" x="350" y="164" width="30" height="30"/>
<text class="mono s" x="365" y="183" text-anchor="middle"></text>
<rect class="bxa" x="380" y="164" width="30" height="30"/>
<text class="mono s" x="395" y="183" text-anchor="middle"></text>
<text class="s m" x="260" y="224">Jacobian is dense W:</text>
<text class="s m" x="260" y="242">n² entries, every output</text>
<text class="s m" x="260" y="260">depends on every input.</text>
<text class="s m" x="20" y="260">VJP = one Hadamard product, O(n).</text>
<text class="s m" x="20" y="278">VJP = one matvec, O(n²).</text>
</svg>
<figcaption>An elementwise op touches one input per output; a dense linear map mixes all of them.</figcaption>
</figure>

For `y = f(x)` applied elementwise, the Jacobian is diagonal: `∂yᵢ/∂xⱼ = f′(xᵢ)` when `i = j` and 0 otherwise (CS224n gradient notes: https://web.stanford.edu/class/cs224n/readings/gradient-notes.pdf; MIT 18.S096 notes: https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_lec_full.pdf). The VJP with an incoming gradient `g` is therefore just `g ⊙ f′(x)`: `n` multiplications and `n` stored values, and the `n×n` matrix is never built.

Compare a dense linear map `z = Wx`: its Jacobian is the full `n×n` matrix `W` and its VJP is `Wᵀg`, `n²` multiplications. This is the same observation as `diag(f′(x))` being representable as a vector: the CS224n notes write the activation derivative as `∘ f′(x)` instead of `diag(f′(x))`. The matrix-calculus text d2l makes it concrete for the softmax VJP: "Evaluating the right-hand side requires just 3n multiplications and never builds an n×n matrix" (https://d2l.smola.org/chapter_mdl-calculus/mdl-matrix-calculus-autodiff.html).

There is a second, hardware-level efficiency. An elementwise kernel has *no data reuse*: each element is read, used once or twice, and written, so its arithmetic intensity is tiny (vector add is about `1/12 ≈ 0.083` FLOP/byte: https://moezdil.github.io/CUDA/GPU/Lesson-09/notes) and it is firmly memory-bound on any modern GPU (https://github.com/modular/modular/blob/main/max/docs/design-docs/elementwise-ops.md; https://mlc.ai/modern-gpu-programming-for-mlsys/chapter_performance/index.html). FlashAttention lists "elementwise (e.g., activation, dropout), and reduction" as the canonical memory-bound operations and notes that "compilers can automatically fuse many elementwise operations" (https://arxiv.org/pdf/2205.14135). The practical rule is therefore: don't count elementwise FLOPs, count elementwise *passes over memory*. Fuse them (loop fusion: https://en.wikipedia.org/wiki/Loop_fusion), write them in place when aliasing allows, and never materialize a diagonal matrix.

## Gating, masking, modulation

The Hadamard product is the core of every gated architecture:

- **LSTM:** `cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ`, `hₜ = oₜ ⊙ tanh(cₜ)` (https://en.wikipedia.org/wiki/Long_short-term_memory; PyTorch LSTM docs).
- **GRU:** `hₜ = (1−zₜ) ⊙ hₜ₋₁ + zₜ ⊙ ĥₜ`, `ĥₜ = tanh(Wxₜ + U(rₜ ⊙ hₜ₋₁))` (https://en.wikipedia.org/wiki/Gated_recurrent_unit; Cho et al.: https://arxiv.org/pdf/1412.3555).
- **GLU:** `h = (XW + b) ⊙ σ(XV + c)` (Dauphin et al., *Language Modeling with Gated Convolutional Networks*: https://arxiv.org/pdf/1612.08083, where `⊗` is the elementwise product).
- **SwiGLU:** `SwiGLU(a, b) = SiLU(a) ⊙ b` (Shazeer: https://arxiv.org/html/2002.05202; implementation: https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/pytorch/ops/basic/swiglu.py).
- **Highway networks:** `y = H ⊙ T + x ⊙ (1 − T)` (https://arxiv.org/pdf/1507.06228).
- **LayerNorm:** `h = (g/σ) ⊙ (a − μ) + b` (https://arxiv.org/pdf/1607.06450); **BatchNorm** is an elementwise affine map `γx̂ + β` (https://arxiv.org/pdf/1502.03167).
- **Adam:** `m = β₁m + (1−β₁)g`, `v = β₂v + (1−β₂)g²`, `w ← w − η m̂/(√v̂ + ε)` are all elementwise (https://arxiv.org/pdf/1412.6980).

A 2025 survey organizes the deep-learning uses into four families: higher-order correlation, multimodal fusion, dynamic representation modulation (masking/gating), and efficient pairwise operations. Its thesis line is the reason the operator keeps winning: the Hadamard product models *nonlinear interactions at linear computational cost*, where self-attention pays quadratic cost for its pairwise mixing (https://arxiv.org/html/2504.13112v1).

## Outside deep learning

- **Convolution theorem:** `F{u * v} = F{u} ⊙ F{v}` and `F{u ⊙ v} = F{u} * F{v}` (https://en.wikipedia.org/wiki/Convolution_theorem; https://mathworld.wolfram.com/ConvolutionTheorem.html). Convolution becomes a pointwise product in the Fourier domain, which is why FFT convolution is fast.
- **Signal processing:** window functions are applied by an entrywise product before a Fourier transform.
- **Image processing:** masking, enhancing or suppressing regions by multiplying with a weight matrix (Wikipedia).
- **Statistics:** Hadamard products appear throughout multivariate analysis (Styan 1973, *Hadamard products and multivariate statistical analysis*, cited by Wikipedia).
- **Power series:** Hadamard's 1899 multiplication theorem multiplies two series coefficient by coefficient; this is where the name comes from (MacTutor).

## Code

```python
import numpy as np, torch
A = np.array([[1., 2.], [3., 4.]]); B = np.array([[5., 6.], [7., 8.]])
A * B            # Hadamard: [[ 5., 12.], [21., 32.]]
A @ B            # matrix product: [[19., 22.], [43., 50.]]
np.sum(A * B)    # 70 == np.trace(A @ B.T)
x = np.array([1., 2.]); x[:, None] * A   # column scale == np.diag(x) @ A
X = torch.ones(8, 5, 3, requires_grad=True); b = torch.ones(3, requires_grad=True)
(X * b).sum().backward()   # b.grad == [40., 40., 40.]  (8 * 5 rows added up)
```

## Pitfalls

- **`*` vs `@`.** NumPy and PyTorch use `*` for Hadamard and `@` for the matrix product; MATLAB uses `.*` and `*`; R, Fortran and Mathematica use `*` for Hadamard and `%*%`, `matmul` or `.` for the matrix product (Wikipedia, *In programming languages*).
- **Silent broadcasting.** `(3,) ⊙ (3, 1)` gives `(3, 3)`, not an error. Add assertions on shapes in tensor code.
- **Complex numbers.** The Hadamard product is not the Frobenius inner product unless you conjugate: `⟨A, B⟩_F = Σ conj(Aᵢⱼ) Bᵢⱼ = 1ᵀ(conj(A) ⊙ B)1`.
- **Zeros kill the inverse.** There is a Hadamard inverse only when every entry is nonzero.
- **Rank is only bounded.** `rank(A⊙B) ≤ rank(A)rank(B)` is one-directional; with `A = J` (rank 1), `A⊙B = B` can have any rank.
- **In-place aliasing.** `a *= a.T` on a non-contiguous view updates elements twice; check `a.data_ptr()` overlaps.
- **Sparsity can be lost.** The entrywise product of two sparse matrices is sparse, but masks and broadcasts can turn it dense; use `scipy.sparse.multiply` deliberately.
- **Zero-sized dimensions.** PyTorch does not broadcast `(0,)` against `(2, 2)` (https://docs.pytorch.org/docs/main/notes/broadcasting.html).
- **Fusion is not a free win.** Loop fusion can hurt locality (https://en.wikipedia.org/wiki/Loop_fusion); measure.

## Sources

Primary and deep sources read for this report:

- Wikipedia: *Hadamard product (matrices)*, *Schur product theorem*, *Frobenius inner product*, *Matrix multiplication*, *Kronecker product*, *Trace*, *Diagonal matrix*, *Positive-definite matrix*, *Vectorization*, *Matrix calculus*, *Softmax*, *Backpropagation*, *LSTM*, *GRU*, *Convolution theorem*, *Adam*, *Hadamard's inequality*, *Matrix (mathematics)*.
- MathWorld: *Hadamard Matrix Product*, *Convolution Theorem*.
- nLab: *Hadamard product*.
- Elizabeth Million, *The Hadamard Product* (2007): https://buzzard.pugetsound.edu/courses/2007spring/projects/million-paper.pdf
- Petersen & Pedersen, *The Matrix Cookbook*: https://www.cse.cuhk.edu.hk/~cslui/CSCI3320_LECTURES/The_Matrix_Cookbook.pdf
- MIT 18.S096, *Matrix Calculus for Machine Learning and Beyond*: https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_lec_full.pdf
- Stanford CS224n, *Gradient notes*: https://web.stanford.edu/class/cs224n/readings/gradient-notes.pdf
- Stanford CS231n, *Backpropagation, intuition*: https://cs231n.github.io/optimization-2/
- NumPy: *Broadcasting*, *Universal functions*, `numpy.multiply`; PyTorch: *Broadcasting semantics*, `torch.mul`.
- Ethan Epperly, *The Schur Product Theorem*: https://ethanepperly.com/index.php/2025/02/25/the-schur-product-theorem
- Chrysos et al., *Hadamard product in deep learning: Introduction, Advances and Challenges* (2025): https://arxiv.org/html/2504.13112v1
- FlashAttention (Dao et al.): https://arxiv.org/pdf/2205.14135
- Srivastava et al., *Dropout*: https://arxiv.org/pdf/1207.0580
- Ba et al., *Layer Normalization*: https://arxiv.org/pdf/1607.06450
- Ioffe & Szegedy, *Batch Normalization*: https://arxiv.org/pdf/1502.03167
- Kingma & Ba, *Adam*: https://arxiv.org/pdf/1412.6980
- Cho et al., *GRU*: https://arxiv.org/pdf/1412.3555
- Dauphin et al., *GLU*: https://arxiv.org/pdf/1612.08083
- Shazeer, *SwiGLU*: https://arxiv.org/html/2002.05202
- Srivastava et al., *Highway Networks*: https://arxiv.org/pdf/1507.06228
- MacTutor, *Earliest Known Uses of Mathematical Words (H)*: https://mathshistory.st-andrews.ac.uk/Miller/mathword/h/
- Modular, *Elementwise Operations on GPUs*: https://github.com/modular/modular/blob/main/max/docs/design-docs/elementwise-ops.md
- MLC, *What Makes a Kernel Fast*: https://mlc.ai/modern-gpu-programming-for-mlsys/chapter_performance/index.html
- llm.liko.page, *Backward through attention*: https://llm.liko.page/learn/attention-backward

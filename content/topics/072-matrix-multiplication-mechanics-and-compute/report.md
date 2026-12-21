# 072 — Matrix multiplication: mechanics and compute

**Part:** 03 Mathematical Foundations > Linear Algebra: Vectors, Matrices & Structure
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What we are looking at

Two matrices in, one matrix out. This note covers the rule for the product, four ways to read it (one entry, by rows, by columns, as a sum of outer products), what it inherits from ordinary arithmetic (associativity, distributivity, blocks) and what it does not (commutativity), then the compute side: the naive triple loop, its operation count, Strassen and the exponent race, and why GEMM kernels and memory tiling decide real speed (Wikipedia: https://en.wikipedia.org/wiki/Matrix_multiplication).

Notation throughout: A is m×k, B is k×n, C = AB is m×n, with entries aᵢᵣ, bᵣⱼ, cᵢⱼ.

## One entry: a row times a column

The definition is one entry at a time:

cᵢⱼ = Σᵣ₌₁ᵏ aᵢᵣ bᵣⱼ = (row i of A) · (column j of B).

The dot product needs both sides to have the same length; that length is k. With A = [[1, 2], [3, 4]] and B = [[5, 6], [7, 8]], the entry in row 0, column 1 is 1·6 + 2·8 = 22. Every entry of the product is one such dot product, which is why a matrix product is really m·n dot products of length k.

## The shape rule

(m×k)(k×n) = m×n.

The inner dimensions are a contract: they must be equal, or the product is undefined. The outer dimensions survive into the answer. Write the two shapes side by side and cancel the middle before doing anything else:

- (2×3)(3×4) = 2×4, fine.
- (2×3)(4×2) = undefined, because 3 ≠ 4.

The result has m·n entries, and each entry costs k multiplications and k−1 additions.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Shape rule. A is 2 by 3 and B is 3 by 4, so AB is 2 by 4 because the inner dimensions agree. A is 2 by 3 and B is 4 by 2, so the product is undefined because 3 does not equal 4.">
<text class="h" x="20" y="24">Shapes: the inner dims must match</text>
<rect class="bxa" x="30" y="46" width="96" height="36" rx="5"/>
<text class="mono" x="78" y="69" text-anchor="middle">2 × 3</text>
<text class="l m" x="136" y="70" text-anchor="middle">·</text>
<rect class="bxa" x="146" y="46" width="96" height="36" rx="5"/>
<text class="mono" x="194" y="69" text-anchor="middle">3 × 4</text>
<text class="l m" x="252" y="70" text-anchor="middle">=</text>
<rect class="bxo" x="262" y="46" width="96" height="36" rx="5"/>
<text class="mono" x="310" y="69" text-anchor="middle">2 × 4</text>
<text class="s ok" x="370" y="69">inner 3 = 3</text>
<rect class="bx" x="30" y="116" width="96" height="36" rx="5"/>
<text class="mono" x="78" y="139" text-anchor="middle">2 × 3</text>
<text class="l m" x="136" y="140" text-anchor="middle">·</text>
<rect class="bxw" x="146" y="116" width="96" height="36" rx="5"/>
<text class="mono" x="194" y="139" text-anchor="middle">4 × 2</text>
<text class="l m" x="252" y="140" text-anchor="middle">=</text>
<text class="s wa" x="266" y="139">undefined: 3 ≠ 4</text>
<text class="s m" x="30" y="196">outer dims become the result: (m × k)(k × n) = m × n</text>
</svg>
<figcaption>The inner dimensions are the contract; the outer ones survive into the answer.</figcaption>
</figure>

## Rows view

The i-th row of AB is row i of A times B:

(AB)[i, :] = Σᵣ aᵢᵣ B[r, :].

So each row of AB is a linear combination of the rows of B, with weights from row i of A. Consequence: the row space of AB sits inside the row space of B, so rank(AB) ≤ rank(B).

This is the "saxpy" view: take one row of A, use its entries as weights, and mix the rows of B.

## Columns view

The j-th column of AB is A times column j of B:

(AB)[:, j] = Σᵣ bᵣⱼ A[:, r].

So each column of AB is a linear combination of the columns of A, with weights from column j of B. Consequence: rank(AB) ≤ rank(A); with the rows view, rank(AB) ≤ min(rank A, rank B) (Nick Higham: https://nhigham.com/2021/02/23/matrix-rank-relations/).

This is the view behind Ax = b: a matrix-vector product mixes the columns of A with the weights x (Harvey Mudd Math 40: https://www.math.hmc.edu/~dk/math40/math40-lect06.pdf).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: columns view. Column j of AB equals A times column j of B, so it is a combination of all columns of A with weights from column j of B. Bottom: rows view. Row i of AB equals row i of A times B, so it is a combination of rows of B with weights from row i of A.">
<defs><marker id="d72v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Columns view</text>
<text class="mono s" x="20" y="42">(AB)[:, j] = A · B[:, j]</text>
<rect class="bxa" x="30" y="56" width="26" height="26"/><rect class="bxa" x="56" y="56" width="26" height="26"/>
<rect class="bxa" x="30" y="82" width="26" height="26"/><rect class="bxa" x="56" y="82" width="26" height="26"/>
<rect class="bx" x="130" y="56" width="26" height="26"/><rect class="bxo" x="156" y="56" width="26" height="26"/>
<rect class="bx" x="130" y="82" width="26" height="26"/><rect class="bxo" x="156" y="82" width="26" height="26"/>
<path class="la" d="M196,82 H252" marker-end="url(#d72v)"/>
<rect class="bx" x="270" y="56" width="26" height="26"/><rect class="bxo" x="296" y="56" width="26" height="26"/>
<rect class="bx" x="270" y="82" width="26" height="26"/><rect class="bxo" x="296" y="82" width="26" height="26"/>
<text class="s m" x="56" y="126" text-anchor="middle">A: all columns</text>
<text class="s m" x="156" y="126" text-anchor="middle">B: column j</text>
<text class="s m" x="296" y="126" text-anchor="middle">AB: column j</text>
<text class="h" x="20" y="176">Rows view</text>
<text class="mono s" x="20" y="196">(AB)[i, :] = A[i, :] · B</text>
<rect class="bxa" x="30" y="210" width="26" height="26"/><rect class="bxa" x="56" y="210" width="26" height="26"/>
<rect class="bx" x="30" y="236" width="26" height="26"/><rect class="bx" x="56" y="236" width="26" height="26"/>
<rect class="bxa" x="130" y="210" width="26" height="26"/><rect class="bxa" x="156" y="210" width="26" height="26"/>
<rect class="bxa" x="130" y="236" width="26" height="26"/><rect class="bxa" x="156" y="236" width="26" height="26"/>
<path class="la" d="M196,236 H252" marker-end="url(#d72v)"/>
<rect class="bxo" x="270" y="210" width="26" height="26"/><rect class="bxo" x="296" y="210" width="26" height="26"/>
<rect class="bx" x="270" y="236" width="26" height="26"/><rect class="bx" x="296" y="236" width="26" height="26"/>
<text class="s m" x="56" y="280" text-anchor="middle">A: row i</text>
<text class="s m" x="156" y="280" text-anchor="middle">B: all rows</text>
<text class="s m" x="296" y="280" text-anchor="middle">AB: row i</text>
<text class="s m" x="20" y="312">each output line is a mix of the other matrix's lines</text>
</svg>
<figcaption>Columns of AB mix columns of A; rows of AB mix rows of B.</figcaption>
</figure>

## Outer-product view

Write A by its columns [a₁ … aₖ] and B by its rows [b₁ᵀ; …; bₖᵀ]. Then

AB = Σᵣ aᵣ bᵣᵀ.

Each aᵣ bᵣᵀ is m×n and rank 1: every column is a multiple of aᵣ and every row is a multiple of bᵣᵀ (Nick Higham: https://nhigham.com/2021/02/23/matrix-rank-relations/; Kevin Kircher notes: https://kevinjkircher.com/wp-content/uploads/2023/01/ma.pdf). So AB is a sum of k rank-1 pieces, which proves rank(AB) ≤ k and explains why a low-rank update like LoRA (ΔW = BA with r ≪ min(d, k)) is cheap: it adds a rank-r change to a frozen weight (LoRA paper: https://arxiv.org/html/2106.09685v2).

It is also a loop order: for r in range(k): C += A[:, r] outer B[r, :]. Each step streams two vectors and updates all of C, which is friendlier to the cache than recomputing a dot product per entry.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="The product is a sum of outer products. Column 1 of A times row 1 of B gives a rank-1 matrix with entries 5, 6, 15, 18. Column 2 of A times row 2 of B gives 14, 16, 28, 32. Adding them gives AB equal to 19, 22, 43, 50.">
<text class="h" x="20" y="22">AB = a₁b₁ᵀ + a₂b₂ᵀ</text>
<text class="s m" x="32" y="44" text-anchor="middle">col 1</text>
<text class="s m" x="82" y="44" text-anchor="middle">row 1</text>
<text class="s m" x="150" y="44">rank-1 piece</text>
<rect class="bxa" x="20" y="52" width="24" height="24"/><text class="mono s" x="32" y="68" text-anchor="middle">1</text>
<rect class="bxa" x="20" y="76" width="24" height="24"/><text class="mono s" x="32" y="92" text-anchor="middle">3</text>
<rect class="bxa" x="58" y="52" width="24" height="24"/><text class="mono s" x="70" y="68" text-anchor="middle">5</text>
<rect class="bxa" x="82" y="52" width="24" height="24"/><text class="mono s" x="94" y="68" text-anchor="middle">6</text>
<rect class="bxa" x="150" y="52" width="24" height="24"/><text class="mono s" x="162" y="68" text-anchor="middle">5</text>
<rect class="bxa" x="174" y="52" width="24" height="24"/><text class="mono s" x="186" y="68" text-anchor="middle">6</text>
<rect class="bxa" x="150" y="76" width="24" height="24"/><text class="mono s" x="162" y="92" text-anchor="middle">15</text>
<rect class="bxa" x="174" y="76" width="24" height="24"/><text class="mono s" x="186" y="92" text-anchor="middle">18</text>
<text class="s m" x="32" y="132" text-anchor="middle">col 2</text>
<text class="s m" x="82" y="132" text-anchor="middle">row 2</text>
<text class="s m" x="150" y="132">rank-1 piece</text>
<rect class="bxa" x="20" y="140" width="24" height="24"/><text class="mono s" x="32" y="156" text-anchor="middle">2</text>
<rect class="bxa" x="20" y="164" width="24" height="24"/><text class="mono s" x="32" y="180" text-anchor="middle">4</text>
<rect class="bxa" x="58" y="140" width="24" height="24"/><text class="mono s" x="70" y="156" text-anchor="middle">7</text>
<rect class="bxa" x="82" y="140" width="24" height="24"/><text class="mono s" x="94" y="156" text-anchor="middle">8</text>
<rect class="bxa" x="150" y="140" width="24" height="24"/><text class="mono s" x="162" y="156" text-anchor="middle">14</text>
<rect class="bxa" x="174" y="140" width="24" height="24"/><text class="mono s" x="186" y="156" text-anchor="middle">16</text>
<rect class="bxa" x="150" y="164" width="24" height="24"/><text class="mono s" x="162" y="180" text-anchor="middle">28</text>
<rect class="bxa" x="174" y="164" width="24" height="24"/><text class="mono s" x="186" y="180" text-anchor="middle">32</text>
<text class="l m" x="224" y="126" text-anchor="middle">+</text>
<text class="l m" x="258" y="126" text-anchor="middle">=</text>
<rect class="bxo" x="290" y="100" width="24" height="24"/><text class="mono s" x="302" y="116" text-anchor="middle">19</text>
<rect class="bxo" x="314" y="100" width="24" height="24"/><text class="mono s" x="326" y="116" text-anchor="middle">22</text>
<rect class="bxo" x="290" y="124" width="24" height="24"/><text class="mono s" x="302" y="140" text-anchor="middle">43</text>
<rect class="bxo" x="314" y="124" width="24" height="24"/><text class="mono s" x="326" y="140" text-anchor="middle">50</text>
<text class="s m" x="356" y="112">k terms</text>
<text class="s m" x="356" y="130">rank ≤ k</text>
<text class="s m" x="20" y="218">each term is one column times one row: an m×n rank-1 matrix</text>
<text class="s m" x="20" y="240">so AB is a sum of k rank-1 pieces → rank(AB) ≤ k</text>
<text class="s m" x="20" y="262">loop order r-i-j: one outer product updates all of C</text>
</svg>
<figcaption>The product is a sum of rank-1 pieces, one per shared index r.</figcaption>
</figure>

## Composition: why order matters

If B maps x ↦ Bx and A maps y ↦ Ay, then AB maps x ↦ A(Bx). The product is composition of linear maps, applied right to left (3Blue1Brown: https://www.3blue1brown.com/lessons/matrix-multiplication). That is the reason order matters: rotate-then-shear is not shear-then-rotate.

Matrix product is not commutative: AB ≠ BA in general. With A = [[1, 2], [3, 4]] and B = [[5, 6], [7, 8]]:

- AB = [[19, 22], [43, 50]]
- BA = [[23, 34], [31, 46]]

Even when both products exist they can differ completely: A = [[0, 1], [0, 0]], B = [[1, 0], [0, 0]] gives AB = 0 but BA = [[0, 1], [0, 0]].

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Non-commutativity with numbers. A is 1, 2 over 3, 4. B is 5, 6 over 7, 8. AB is 19, 22 over 43, 50. BA is 23, 34 over 31, 46, so AB and BA differ.">
<text class="h" x="20" y="22">Same matrices, opposite order</text>
<text class="mono s" x="50" y="46" text-anchor="middle">A</text>
<text class="mono s" x="130" y="46" text-anchor="middle">B</text>
<text class="mono s" x="240" y="46" text-anchor="middle">AB</text>
<text class="mono s" x="360" y="46" text-anchor="middle">BA</text>
<rect class="bxa" x="20" y="54" width="30" height="30"/><text class="mono s" x="35" y="74" text-anchor="middle">1</text>
<rect class="bxa" x="50" y="54" width="30" height="30"/><text class="mono s" x="65" y="74" text-anchor="middle">2</text>
<rect class="bxa" x="20" y="84" width="30" height="30"/><text class="mono s" x="35" y="104" text-anchor="middle">3</text>
<rect class="bxa" x="50" y="84" width="30" height="30"/><text class="mono s" x="65" y="104" text-anchor="middle">4</text>
<rect class="bxa" x="100" y="54" width="30" height="30"/><text class="mono s" x="115" y="74" text-anchor="middle">5</text>
<rect class="bxa" x="130" y="54" width="30" height="30"/><text class="mono s" x="145" y="74" text-anchor="middle">6</text>
<rect class="bxa" x="100" y="84" width="30" height="30"/><text class="mono s" x="115" y="104" text-anchor="middle">7</text>
<rect class="bxa" x="130" y="84" width="30" height="30"/><text class="mono s" x="145" y="104" text-anchor="middle">8</text>
<rect class="bxo" x="210" y="54" width="30" height="30"/><text class="mono s" x="225" y="74" text-anchor="middle">19</text>
<rect class="bxo" x="240" y="54" width="30" height="30"/><text class="mono s" x="255" y="74" text-anchor="middle">22</text>
<rect class="bxo" x="210" y="84" width="30" height="30"/><text class="mono s" x="225" y="104" text-anchor="middle">43</text>
<rect class="bxo" x="240" y="84" width="30" height="30"/><text class="mono s" x="255" y="104" text-anchor="middle">50</text>
<rect class="bxw" x="330" y="54" width="30" height="30"/><text class="mono s" x="345" y="74" text-anchor="middle">23</text>
<rect class="bxw" x="360" y="54" width="30" height="30"/><text class="mono s" x="375" y="74" text-anchor="middle">34</text>
<rect class="bxw" x="330" y="84" width="30" height="30"/><text class="mono s" x="345" y="104" text-anchor="middle">31</text>
<rect class="bxw" x="360" y="84" width="30" height="30"/><text class="mono s" x="375" y="104" text-anchor="middle">46</text>
<text class="s m" x="20" y="152">AB and BA are both 2×2 here, but their entries differ.</text>
<text class="s m" x="20" y="174">AB means “do B, then A”: order is part of the meaning.</text>
</svg>
<figcaption>Order changes the map, so it changes the matrix.</figcaption>
</figure>

What does survive:

- Associative: (AB)C = A(BC), when the shapes conform.
- Distributive: A(B + C) = AB + AC.
- Identity: AI = IA = A.
- Transpose reverses order: (AB)ᵀ = BᵀAᵀ.
- Trace cycles: tr(AB) = tr(BA), even though AB and BA are different shapes (University of Manitoba: https://mblinalg.math.umanitoba.ca/section-12.html).
- Determinant multiplies: det(AB) = det(A)det(B) for square A, B.
- Powers: A² = AA only makes sense for square A (University of Manitoba: https://linearalgebra.math.umanitoba.ca/math1220/section-20.html).

## Associativity is free; parenthesization is not

(AB)C and A(BC) are the same matrix, but they do not cost the same. For A 10×100, B 100×5, C 5×50:

- (AB)C: 10·100·5 + 10·5·50 = 5000 + 2500 = 7500 multiply-adds.
- A(BC): 100·5·50 + 10·100·50 = 25000 + 50000 = 75000 multiply-adds.

Ten times the work for the same answer. Picking the order is the matrix-chain multiplication problem, solved by interval DP in O(n³) for a chain of n matrices (Medium, Matrix Chain Multiplication: https://medium.com/@prajun_t/dynamic-programming-matrix-chain-multiplication-mcm-7d561dfd569d). Rule of thumb: do the cheapest product first, and keep the skinny dimension in the middle.

## Block matrices

Cut A and B into blocks that conform (the cut across A's columns matches the cut across B's rows). Then blocks multiply like scalars:

```
[A11 A12] [B11 B12]   [A11B11 + A12B21   A11B12 + A12B22]
[A21 A22] [B21 B22] = [A21B11 + A22B21   A21B12 + A22B22]
```

This is the same row-by-column rule one level up (Statlect: https://statlect.com/matrix-algebra/properties-of-block-matrices). It matters because it justifies:

- Tiling: each tile is an entry, each tile product is a small matrix product. Cache blocking is just block multiplication with the block size chosen for the memory hierarchy.
- Block-diagonal shortcuts: independent blocks can be computed independently.
- Recursive algorithms: naive divide and conquer does 8 half-size products (still O(n³)); Strassen does 7.

## The naive algorithm

```python
def matmul(A, B):            # A: m×k, B: k×n
    C = [[0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            for r in range(k):
                C[i][j] += A[i][r] * B[r][j]
    return C
```

Three nested loops over m, n and k: O(mnk) time, O(n³) for square matrices, O(mn) extra space for C (AussieAI: https://www.aussieai.com/book/ch34-rectangular-matrix-multiplication).

The loop order is free to change, and it matters for speed:

- i-j-r: one dot product per output entry (row of A against column of B).
- i-r-j: update row i of C with row r of B scaled by aᵢᵣ.
- r-i-j: one outer product per r, updating all of C.

All three do the same m·n·k multiply-adds; they differ in how many times each matrix is pulled through memory.

## Counting operations

For A m×k and B k×n: m·n·k multiplications and m·n·(k−1) additions. Counting one multiply and one add as one FLOP each, the usual figure is 2mnk FLOPs (scaling-laws appendix: https://www.waylandz.com/llm-transformer-book-en/appendix-a-scaling-laws-compute).

For n×n: n³ multiplications and n²(n−1) = n³ − n² additions, so 2n³ − n² scalar operations (CMU 15-451: https://www.cs.cmu.edu/~15451-f20/LectureNotes/lec01-strassen.pdf; MathWorld: https://mathworld.wolfram.com/StrassenFormulas.html). Doubling n multiplies the work by about 8: n = 1000 is a billion multiply-adds, n = 10000 is a trillion.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Top: the naive triple loop. For each i and j a dot product over r, so m times n times k multiply-adds, which is 2mnk FLOPs; for a square n by n matrix that is n cubed multiplications and n cubed minus n squared additions. Bottom: tiling. The output tile at row i, column j needs row i of A tiles and column j of B tiles, so blocks held in cache are reused.">
<text class="h" x="20" y="22">Naive: three nested loops</text>
<text class="mono s" x="20" y="46">for i in range(m):</text>
<text class="mono s" x="20" y="64">  for j in range(n):</text>
<text class="mono s" x="20" y="82">    for r in range(k):</text>
<text class="mono s" x="20" y="100">      C[i, j] += A[i, r] * B[r, j]</text>
<text class="s m" x="310" y="46">m · n · k multiply-adds</text>
<text class="s m" x="310" y="64">= 2mnk FLOPs</text>
<text class="s m" x="310" y="82">square n: n³ mults,</text>
<text class="s m" x="310" y="100">n³ − n² adds</text>
<text class="h" x="20" y="148">Tiling: reuse blocks from cache</text>
<rect class="bx" x="20" y="170" width="26" height="26"/><rect class="bx" x="46" y="170" width="26" height="26"/><rect class="bx" x="72" y="170" width="26" height="26"/><rect class="bx" x="98" y="170" width="26" height="26"/>
<rect class="bxa" x="20" y="196" width="26" height="26"/><rect class="bxa" x="46" y="196" width="26" height="26"/><rect class="bxa" x="72" y="196" width="26" height="26"/><rect class="bxa" x="98" y="196" width="26" height="26"/>
<rect class="bx" x="20" y="222" width="26" height="26"/><rect class="bx" x="46" y="222" width="26" height="26"/><rect class="bx" x="72" y="222" width="26" height="26"/><rect class="bx" x="98" y="222" width="26" height="26"/>
<rect class="bx" x="20" y="248" width="26" height="26"/><rect class="bx" x="46" y="248" width="26" height="26"/><rect class="bx" x="72" y="248" width="26" height="26"/><rect class="bx" x="98" y="248" width="26" height="26"/>
<rect class="bx" x="180" y="170" width="26" height="26"/><rect class="bxo" x="206" y="170" width="26" height="26"/><rect class="bx" x="232" y="170" width="26" height="26"/><rect class="bx" x="258" y="170" width="26" height="26"/>
<rect class="bx" x="180" y="196" width="26" height="26"/><rect class="bxo" x="206" y="196" width="26" height="26"/><rect class="bx" x="232" y="196" width="26" height="26"/><rect class="bx" x="258" y="196" width="26" height="26"/>
<rect class="bx" x="180" y="222" width="26" height="26"/><rect class="bxo" x="206" y="222" width="26" height="26"/><rect class="bx" x="232" y="222" width="26" height="26"/><rect class="bx" x="258" y="222" width="26" height="26"/>
<rect class="bx" x="180" y="248" width="26" height="26"/><rect class="bxo" x="206" y="248" width="26" height="26"/><rect class="bx" x="232" y="248" width="26" height="26"/><rect class="bx" x="258" y="248" width="26" height="26"/>
<rect class="bx" x="340" y="170" width="26" height="26"/><rect class="bx" x="366" y="170" width="26" height="26"/><rect class="bx" x="392" y="170" width="26" height="26"/><rect class="bx" x="418" y="170" width="26" height="26"/>
<rect class="bx" x="340" y="196" width="26" height="26"/><rect class="bxo" x="366" y="196" width="26" height="26"/><rect class="bx" x="392" y="196" width="26" height="26"/><rect class="bx" x="418" y="196" width="26" height="26"/>
<rect class="bx" x="340" y="222" width="26" height="26"/><rect class="bx" x="366" y="222" width="26" height="26"/><rect class="bx" x="392" y="222" width="26" height="26"/><rect class="bx" x="418" y="222" width="26" height="26"/>
<rect class="bx" x="340" y="248" width="26" height="26"/><rect class="bx" x="366" y="248" width="26" height="26"/><rect class="bx" x="392" y="248" width="26" height="26"/><rect class="bx" x="418" y="248" width="26" height="26"/>
<text class="s m" x="72" y="294" text-anchor="middle">A: row i</text>
<text class="s m" x="232" y="294" text-anchor="middle">B: column j</text>
<text class="s m" x="392" y="294" text-anchor="middle">C: tile (i, j)</text>
<text class="s m" x="20" y="318">one C tile sums over r: k tile products, blocks stay hot</text>
</svg>
<figcaption>Same m·n·k work; tiling changes how often memory is touched.</figcaption>
</figure>

## Faster algorithms

Strassen (1969): multiply two 2×2 blocks with 7 multiplications and 18 additions instead of the usual 8 multiplications and 4 additions. Recursing gives

T(n) = 7·T(n/2) + O(n²) = O(n^{log₂ 7}) ≈ O(n^{2.807}).

The crossover is large (MathWorld's operation count only wins for n > 654), and constant factors plus memory behavior decide practice. Production BLAS mostly ships tuned cubic kernels; Strassen is a special-case tool for very large matrices (MathWorld: https://mathworld.wolfram.com/StrassenFormulas.html; OneNoughtOne: https://www.onenoughtone.com/learn/matrix-multiplication-strassen/2).

The exponent ω is the infimum of exponents e for which n×n multiplication is possible in O(n^e) arithmetic. Naive gives ω ≤ 3, Strassen 2.807; the best published bounds are now below 2.372, and ω = 2 is conjectured but unproven (What and Why: https://whatandwhy.net/what/matrix-multiplication). The group-theoretic algorithms behind the best exponents have astronomical constants, so they are not practical.

## GEMM: where the FLOPs actually go

The kernel everyone optimizes is GEMM, general matrix-matrix multiplication:

C = αAB + βC.

It is exposed as `sgemm`/`dgemm` in BLAS on CPUs and `cublasSgemm`/`cublasDgemm` on GPUs, and vendors hand-tune the kernel per chip (LLVM developer meeting: https://llvm.org/devmtg/2023-05/slides/TechnicalTalks-May10/08-Varoumas-UsingMLIR-to-OptimizeBasicLinearAlgebraicSubprograms.pdf). Three reasons it gets all the attention:

- Arithmetic intensity: an n×n product does 2n³ FLOPs and touches about 3n² numbers, roughly 2n/3 FLOPs per number (n/6 per 4-byte float). Large n is compute-bound; small n (or batch 1) is memory-bound.
- I/O lower bound: with a fast memory of size M, the standard algorithm must move Ω(n³/√M) words between slow and fast memory, and blocked multiplication with √M × √M tiles attains it (Ballard et al.: https://arxiv.org/html/1308.0068v1; Dagstuhl: https://drops.dagstuhl.de/storage/00lipics/lipics-vol149-isaac2019/LIPIcs.ISAAC.2019.33/LIPIcs.ISAAC.2019.33.pdf). Tiling is asymptotically necessary, not a micro-optimization (IIT Delhi: https://www.cse.iitd.ac.in/~nagaraju/TA/2004-2005/SDS-04/project/loop_tiling.pdf).
- Hardware: tensor cores perform small MMA tiles (4×4×4 on Volta) at a large multiple of ordinary FP32 throughput, so modern GEMMs are written around them (Learn AI Visually: https://learnaivisually.com/tracks/gpu-cuda/tensor-cores?step=mixed-precision).

So "O(n³)" hides three stories: arithmetic (n³), memory (n³/√M), and parallelism (independent output tiles). Deep learning lives on all three: most training FLOPs are GEMM (Berkeley lecture: https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf). FlashAttention is the same tiling idea applied to attention: keep blocks of Q, K, V on chip, use an online softmax, and never write the T×T score matrix to HBM (NVIDIA: https://developer.nvidia.com/blog/tuning-flash-attention-for-peak-performance-in-nvidia-cuda-tile).

## In ML

- Attention: Q, K, V are T×d. QKᵀ is (T×d)(d×T) = T×T; softmax; then (T×T)(T×d) = T×d. Two large matmuls per head, about 4T²d FLOPs (ScaleDojo: https://scaledojo.dev/blogs/genai-transformer-attention-is-all-you-need-explained; Free Academy: https://freeacademy.ai/lessons/matrix-multiplication-in-transformers).
- FFN: (T×d)(d×d_ff) then (T×d_ff)(d_ff×d). At short context this is the bigger half of the block (mseyfi: https://mseyfi.github.io/llm-vlm/transformers/the-feed-forward-network-mlp-inside-each.html).
- Training compute: about 6ND FLOPs for N parameters and D tokens (2N forward + 4N backward per token), almost all of it GEMM.
- LoRA: ΔW = BA with B d×r and A r×k; it stores d·r + r·k parameters instead of d·k, and applying it costs r(d + k) per token instead of d·k.
- Convolutions: im2col turns them into GEMM. Embeddings: a lookup is a matmul with one-hot rows. Batched matmul: `bmm` over the batch axis.
- NumPy semantics: `A * B` is elementwise (Hadamard, with broadcasting); `A @ B` / `np.matmul` is the matrix product; `np.dot` differs for stacks; `np.einsum('ik,kj->ij', A, B)` is the product again (TheLinuxCode: https://thelinuxcode.com/numpy-dot-vs-how-elementwise-and-matrix-multiplication-actually-differ; QuiddityML: https://quiddityml.com/blog/einsum-explained). Do not confuse the product with the Hadamard product, which is the next topic.

## Sources

- Wikipedia, Matrix multiplication: https://en.wikipedia.org/wiki/Matrix_multiplication
- 3Blue1Brown, Matrix multiplication as composition: https://www.3blue1brown.com/lessons/matrix-multiplication
- Harvey Mudd, Math 40 lecture 6: https://www.math.hmc.edu/~dk/math40/math40-lect06.pdf
- Kevin Kircher, linear algebra notes: https://kevinjkircher.com/wp-content/uploads/2023/01/ma.pdf
- Nick Higham, Matrix rank relations: https://nhigham.com/2021/02/23/matrix-rank-relations/
- Statlect, Properties of block matrices: https://statlect.com/matrix-algebra/properties-of-block-matrices
- CMU 15-451, Strassen lecture: https://www.cs.cmu.edu/~15451-f20/LectureNotes/lec01-strassen.pdf
- MathWorld, Strassen formulas: https://mathworld.wolfram.com/StrassenFormulas.html
- What and Why, Matrix multiplication: https://whatandwhy.net/what/matrix-multiplication
- IIT Delhi, Loop tiling: https://www.cse.iitd.ac.in/~nagaraju/TA/2004-2005/SDS-04/project/loop_tiling.pdf
- Ballard et al., Communication lower bounds: https://arxiv.org/html/1308.0068v1
- LLVM developer meeting, MLIR GEMM: https://llvm.org/devmtg/2023-05/slides/TechnicalTalks-May10/08-Varoumas-UsingMLIR-to-OptimizeBasicLinearAlgebraicSubprograms.pdf
- NVIDIA, Tuning Flash Attention: https://developer.nvidia.com/blog/tuning-flash-attention-for-peak-performance-in-nvidia-cuda-tile
- LoRA paper: https://arxiv.org/html/2106.09685v2
- TheLinuxCode, NumPy dot vs `*`: https://thelinuxcode.com/numpy-dot-vs-how-elementwise-and-matrix-multiplication-actually-differ
- QuiddityML, einsum explained: https://quiddityml.com/blog/einsum-explained

# 109 — Broadcasting in practice: pairwise distances, batch norm

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The batch norm pattern: a mean of shape `(C,)` against an `(N, C, H, W)` tensor — NumPy aligns from the right, so the mean must be written as `(1, C, 1, 1)` explicitly, and the misalignment is the #1 normalization bug. Boolean thresholding `(data - mean) > 2*std` follows the same right-to-left rules. The pairwise distance pattern — `A[:, None, :] - B[None, :, :]` — is the outer operation: shape `(M,1,D) - (1,N,D)` becomes the `(M,N,D)` difference table, and reducing over the last axis gives the `(M,N)` distance matrix. It underlies KNN, attention scores, and "everything-vs-everything" formulas. The cost: NumPy materializes the `(M,N,D)` intermediate, so for large inputs the binomial matmul rewrite (`||A-B||² = ||A||² + ||B||² - 2A·B`) or `np.linalg.norm` with newaxis is the memory alternative. The take-home: always verify shapes with `.shape` before broadcasting, and use `np.newaxis` or `reshape` to control the alignment.

<figure class="dg">
<svg viewBox="0 0 420 264" role="img" aria-label="Top: x of shape (N, C, H, W) with a mean of shape (C,). Lined up from the right, C sits under W, the wrong axis; it errors, or silently gives wrong numbers if W equals C. Bottom: mean reshaped to (1, C, 1, 1) puts C under C."><title>Top: x of shape (N, C, H, W) with a mean of shape (C,). Lined up from the right, C sits under W, the wrong axis; it errors, or silently gives wrong numbers if W equals C. Bottom: mean reshaped to (1, C, 1, 1) puts C under C.</title><desc>A (C,) mean lines up with W, the last axis; reshaping it to (1, C, 1, 1) puts it under the channel axis.</desc>
<text class="h" x="20" y="22">Mean per channel on (N, C, H, W)</text>
<text class="s wa" x="150" y="50">mean shape (C,)</text>
<text class="s mono" x="20" y="75">x</text>
<rect class="bx" x="150" y="58" width="50" height="24"/>
<text class="s mono" x="175" y="74.32" text-anchor="middle">N</text>
<rect class="bx" x="210" y="58" width="50" height="24"/>
<text class="s mono" x="235" y="74.32" text-anchor="middle">C</text>
<rect class="bx" x="270" y="58" width="50" height="24"/>
<text class="s mono" x="295" y="74.32" text-anchor="middle">H</text>
<rect class="bxw" x="330" y="58" width="50" height="24"/>
<text class="s mono" x="355" y="74.32" text-anchor="middle">W</text>
<text class="s mono" x="20" y="105">mean</text>
<rect class="bx dash" x="150" y="88" width="50" height="24"/>
<text class="s mono m" x="175" y="104.32" text-anchor="middle">1</text>
<rect class="bx dash" x="210" y="88" width="50" height="24"/>
<text class="s mono m" x="235" y="104.32" text-anchor="middle">1</text>
<rect class="bx dash" x="270" y="88" width="50" height="24"/>
<text class="s mono m" x="295" y="104.32" text-anchor="middle">1</text>
<rect class="bxw" x="330" y="88" width="50" height="24"/>
<text class="s mono" x="355" y="104.32" text-anchor="middle">C</text>
<text class="s wa" x="150" y="134">C meets W: error, or silent if W = C</text>
<text class="s mono ok" x="150" y="168">mean.reshape(1, C, 1, 1)</text>
<text class="s mono" x="20" y="193">x</text>
<rect class="bx" x="150" y="176" width="50" height="24"/>
<text class="s mono" x="175" y="192.32" text-anchor="middle">N</text>
<rect class="bxo" x="210" y="176" width="50" height="24"/>
<text class="s mono" x="235" y="192.32" text-anchor="middle">C</text>
<rect class="bx" x="270" y="176" width="50" height="24"/>
<text class="s mono" x="295" y="192.32" text-anchor="middle">H</text>
<rect class="bx" x="330" y="176" width="50" height="24"/>
<text class="s mono" x="355" y="192.32" text-anchor="middle">W</text>
<text class="s mono" x="20" y="223">mean</text>
<rect class="bx" x="150" y="206" width="50" height="24"/>
<text class="s mono" x="175" y="222.32" text-anchor="middle">1</text>
<rect class="bxo" x="210" y="206" width="50" height="24"/>
<text class="s mono" x="235" y="222.32" text-anchor="middle">C</text>
<rect class="bx" x="270" y="206" width="50" height="24"/>
<text class="s mono" x="295" y="222.32" text-anchor="middle">1</text>
<rect class="bx" x="330" y="206" width="50" height="24"/>
<text class="s mono" x="355" y="222.32" text-anchor="middle">1</text>
<text class="s ok" x="150" y="252">C meets C: right axis</text>
</svg>
<figcaption>A (C,) mean lines up with W, the last axis; reshaping it to (1, C, 1, 1) puts it under the channel axis.</figcaption>
</figure>

## Deep reads

### Source 1: TheCodeForge — broadcast in practice: batch norm alignment
**URL:** https://thecodeforge.io/python/numpy-broadcasting/
**Author:** TheCodeForge

- "The key insight for batch norm: your mean array (C,) implicitly becomes (1, C, 1, 1) when operating on (N, C, H, W) — but only if you reshape it explicitly, because NumPy aligns shapes from the right. Forgetting this alignment is the #1 cause of broadcasting bugs in normalization pipelines."
- "When broadcasting breaks, it's almost always because of silent shape mismatches that produce wrong results instead of errors. A classic mistake: subtracting a (C,) mean from a (N, H, W, C) array broadcasts correctly, but subtracting it from (N, C, H, W) does not — it tries to align C with H and fails silently if H==C."
- "The practical takeaway: always verify shapes with `.shape` before broadcasting, and use `np.newaxis` or `reshape` to explicitly control dimension alignment."
- "Boolean operations follow the same rules, enabling vectorized thresholding like `(data - mean) > 2*std` across entire batches."
- "A batch normalization pipeline can normalize a (batch_size, features) matrix against a (features,) mean vector without a single Python loop."
- "Reshaping for Outer-Product Style Patterns — Broadcast a Row Against Every Column: ... Reshape one to (n, 1) and the other to (1, m). Broadcasting expands both to (n, m)."

### Source 2: Times of Cloud — the pairwise distance outer-op pattern
**URL:** https://timesofcloud.com/python/numpy/broadcasting-patterns/
**Author:** Times of Cloud

- "Pattern 5: Pairwise Distances (Outer Op). Two point sets `A` of shape `(M, D)` and `B` of shape `(N, D)`. You want an `(M, N)` matrix of pairwise distances. The broadcasting trick: add a fresh axis to one and another to the other so they line up."
- "```A[:, None, :]  has shape (3, 1, 2); B[None, :, :]  has shape (1, 2, 2); Subtract → (3, 2, 2) — pairwise differences```"
- "```diffs = A[:, None, :] - B[None, :, :]; dists = np.linalg.norm(diffs, axis=-1)  # reduce over the D axis. Output: (3, 2)```"

<figure class="dg">
<svg viewBox="0 0 420 268" role="img" aria-label="A has 3 points a0 a1 a2 and B has 2 points b0 b1, each with D 2. A[:, None] (3,1,2) minus B[None] (1,2,2) makes a 3 by 2 table of difference vectors, shape (3,2,2). The norm over the last axis turns each cell into one distance, shape (3,2)."><title>A has 3 points a0 a1 a2 and B has 2 points b0 b1, each with D 2. A[:, None] (3,1,2) minus B[None] (1,2,2) makes a 3 by 2 table of difference vectors, shape (3,2,2). The norm over the last axis turns each cell into one distance, shape (3,2).</title><desc>The outer op builds every a minus b pair as a table, then the norm over the last axis turns each pair into one distance.</desc>
<defs><marker id="d121ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="100" y="40" width="60" height="30"/>
<text class="s mono" x="130" y="59.32" text-anchor="middle">b0</text>
<rect class="bxa" x="160" y="40" width="60" height="30"/>
<text class="s mono" x="190" y="59.32" text-anchor="middle">b1</text>
<rect class="bxa" x="40" y="80" width="54" height="36"/>
<text class="s mono" x="67" y="102.32" text-anchor="middle">a0</text>
<rect class="bxw" x="100" y="80" width="60" height="36"/>
<text class="s mono" x="130" y="102.32" text-anchor="middle">a0−b0</text>
<rect class="bxw" x="160" y="80" width="60" height="36"/>
<text class="s mono" x="190" y="102.32" text-anchor="middle">a0−b1</text>
<rect class="bxa" x="40" y="116" width="54" height="36"/>
<text class="s mono" x="67" y="138.32" text-anchor="middle">a1</text>
<rect class="bxw" x="100" y="116" width="60" height="36"/>
<text class="s mono" x="130" y="138.32" text-anchor="middle">a1−b0</text>
<rect class="bxw" x="160" y="116" width="60" height="36"/>
<text class="s mono" x="190" y="138.32" text-anchor="middle">a1−b1</text>
<rect class="bxa" x="40" y="152" width="54" height="36"/>
<text class="s mono" x="67" y="174.32" text-anchor="middle">a2</text>
<rect class="bxw" x="100" y="152" width="60" height="36"/>
<text class="s mono" x="130" y="174.32" text-anchor="middle">a2−b0</text>
<rect class="bxw" x="160" y="152" width="60" height="36"/>
<text class="s mono" x="190" y="174.32" text-anchor="middle">a2−b1</text>
<path class="ln" d="M226,134 H284" marker-end="url(#d121ba)"/>
<text class="s" x="255" y="124" text-anchor="middle">norm</text>
<text class="s m" x="255" y="152" text-anchor="middle">axis −1</text>
<rect class="bxo" x="290" y="80" width="44" height="36"/>
<text class="s mono" x="312" y="102.32" text-anchor="middle">d00</text>
<rect class="bxo" x="334" y="80" width="44" height="36"/>
<text class="s mono" x="356" y="102.32" text-anchor="middle">d01</text>
<rect class="bxo" x="290" y="116" width="44" height="36"/>
<text class="s mono" x="312" y="138.32" text-anchor="middle">d10</text>
<rect class="bxo" x="334" y="116" width="44" height="36"/>
<text class="s mono" x="356" y="138.32" text-anchor="middle">d11</text>
<rect class="bxo" x="290" y="152" width="44" height="36"/>
<text class="s mono" x="312" y="174.32" text-anchor="middle">d20</text>
<rect class="bxo" x="334" y="152" width="44" height="36"/>
<text class="s mono" x="356" y="174.32" text-anchor="middle">d21</text>
<text class="s mono" x="160" y="206" text-anchor="middle">diff (3, 2, 2)</text>
<text class="s mono" x="334" y="206" text-anchor="middle">dists (3, 2)</text>
<text class="s mono m" x="20" y="236">A[:, None]  (3, 1, 2)</text>
<text class="s mono m" x="20" y="256">B[None]     (1, 2, 2)</text>
<text class="s m" x="20" y="24">each cell holds D = 2 numbers</text>
</svg>
<figcaption>The outer op builds every a minus b pair as a table, then the norm over the last axis turns each pair into one distance.</figcaption>
</figure>

- "This pattern (`A[:, None, ...] OP B[None, :, ...]`) is so common it deserves its own muscle memory."
- "Use case: K-nearest neighbors, attention scores in transformers, any 'everything-vs-everything' computation."

### Source 3: Stack Overflow — euclidean distance via broadcasting
**URL:** https://stackoverflow.com/questions/27948363/numpy-broadcast-to-perform-euclidean-distance-vectorized
**Author:** Stack Overflow (gg349, accepted; merv answer)

- "Simply use np.newaxis at the right place: `np.sqrt((np.square(a[:,np.newaxis]-b).sum(axis=2)))`."
- "Note that in the above example, numpy internally created a 2x3x4 array to perform the broadcasting. If we generalize A to have dimensions a x z and B to have dimensions b x z, then numpy will internally create an a x b x z array for broadcasting."
- "We can avoid creating this intermediate array by doing some mathematical manipulation. ... sum-of-squared-differences can be rewritten."
- "threeSums = np.sum(np.square(A)[:,np.newaxis,:], axis=2) - 2 * A.dot(B.T) + np.sum(np.square(B), axis=1)"

<figure class="dg">
<svg viewBox="0 0 440 326" role="img" aria-label="Top: broadcasting A[:, None] minus B[None] builds an M by N by D block before summing over D. Bottom: the rewrite adds a column of squared norms of A (M,1), a row of squared norms of B (1,N), and minus 2 A times B transposed (M,N), giving the (M,N) result without the M by N by D block."><title>Top: broadcasting A[:, None] minus B[None] builds an M by N by D block before summing over D. Bottom: the rewrite adds a column of squared norms of A (M,1), a row of squared norms of B (1,N), and minus 2 A times B transposed (M,N), giving the (M,N) result without the M by N by D block.</title><desc>The matmul rewrite never builds the (M, N, D) block; its biggest array is the (M, N) answer.</desc>
<text class="s mono wa" x="20" y="24">broadcast: A[:, None] − B[None]</text>
<path class="bxw" d="M40,58 L70,40 L170,40 L140,58 Z"/>
<path class="bxw" d="M140,58 L170,40 L170,120 L140,138 Z"/>
<rect class="bxw" x="40" y="58" width="100" height="80"/>
<text class="s mono" x="90" y="102.32" text-anchor="middle">(M, N, D)</text>
<text class="s wa" x="196" y="86">M·N·D values in memory</text>
<text class="s m" x="196" y="106">then sum over D</text>
<text class="s mono ok" x="20" y="176">rewrite: ‖A‖² + ‖B‖² − 2 A·Bᵀ</text>
<rect class="bxo" x="40" y="196" width="18" height="72"/>
<text class="l" x="76" y="238" text-anchor="middle">+</text>
<rect class="bxo" x="94" y="196" width="72" height="18"/>
<text class="s" x="190" y="238" text-anchor="middle">−2</text>
<rect class="bx" x="212" y="196" width="72" height="72"/>
<text class="s mono" x="248" y="236.32" text-anchor="middle">A·Bᵀ</text>
<text class="l" x="304" y="238" text-anchor="middle">=</text>
<rect class="bxo" x="324" y="196" width="72" height="72"/>
<text class="s mono" x="360" y="236.32" text-anchor="middle">(M, N)</text>
<text class="s mono" x="49" y="288" text-anchor="middle">(M,1)</text>
<text class="s mono" x="130" y="288" text-anchor="middle">(1,N)</text>
<text class="s mono" x="248" y="288" text-anchor="middle">(M,N)</text>
<text class="s ok" x="20" y="314">largest array is only (M, N)</text>
</svg>
<figcaption>The matmul rewrite never builds the (M, N, D) block; its biggest array is the (M, N) answer.</figcaption>
</figure>

- "## Answer by merv: `np.linalg.norm(a[:, np.newaxis] - b, axis = 2)`"

## The single fact

Broadcasting in practice: batch norm's `(C,)` mean needs the explicit `(1, C, 1, 1)` reshape for the right-to-left alignment, and the outer-op pattern `A[:, None, :] - B[None, :, :]` builds the pairwise table with a memory cost the matmul rewrite removes.

## Source list

1. `thecodeforge.md` — batch norm alignment, silent mismatch, shape verification
2. `timesofcloud-pairwise.md` — the pairwise distance outer-op pattern, attention/KNN
3. `so-euclidean.md` — broadcast euclidean distance, intermediate memory cost, binomial matmul
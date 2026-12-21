# SciPy

*Supporting Tool*

## Idea
SciPy is a Python wrapper around old, well-tested FORTRAN and C libraries (LAPACK, BLAS, ARPACK). It gives algorithms for sparse data, SVD, optimization, statistics and search, and it also has clear limits: CPU only, one process, data in RAM.

## Picture
```mermaid
flowchart TD
    accTitle: SciPy
    accDescr: Flowchart: Python call; SciPy translator; FORTRAN / C LAPACK, BLAS, ARPACK; scipy.sparse CSR, CSC, COO; Truncated SVD svds via ARPACK; scipy.optimize L-BFGS-B, curve_fit; ...
  A["Python call"] --> B["SciPy translator"]
  B --> C["FORTRAN / C<br/>LAPACK, BLAS, ARPACK"]
  B --> D["scipy.sparse<br/>CSR, CSC, COO"]
  D --> E["Truncated SVD<br/>svds via ARPACK"]
  B --> F["scipy.optimize<br/>L-BFGS-B, curve_fit"]
  B --> G["scipy.stats<br/>t-test, KS drift test"]
  B --> H["scipy.spatial<br/>KDTree"]
  B --> I["signal, interpolate, integrate"]
  B --> J["Limits: CPU, one process, RAM"]
```

SciPy wraps battle-tested numerical code — LAPACK, BLAS, ARPACK — behind Python API. Know what sits underneath. Black box becomes transparent tool. Dive here.

SciPy — short for Scientific Python — started in early 2000s for one problem: battle-tested numerical code lived in FORTRAN libraries like LAPACK (linear algebra), BLAS (basic matrix operations), and ARPACK (eigenvalue problems), but calling them from Python hurt. SciPy became translator — Python wrapper around these FORTRAN veterans, giving access to algorithms refined over whole careers through one `import`. NumPy gives arrays. SciPy gives algorithms that run on them.

## Standing on FORTRAN Shoulders

Big surprise from SciPy source: huge chunk is not Python. Call `scipy.linalg.svd`, request becomes LAPACK's `dgesdd` — FORTRAN subroutine optimized for decades by numerical analysts living in floating-point edge cases. Call `scipy.sparse.linalg.eigsh` on giant sparse matrix, SciPy calls ARPACK underneath, another FORTRAN library built for iterative eigenvalue problems on matrices too large for direct decomposition.

SciPy acts like translator between Python and grizzled FORTRAN engineers. You say goal in Python. Translator converts terms. Engineers do heavy lifting in compiled, optimized code. Translator returns clean NumPy array. Reason SciPy feels fast: you write Python, hot loops run in compiled FORTRAN or C.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="Two calls go down through layers: scipy.linalg.svd goes through the SciPy wrapper to LAPACK dgesdd, and sparse.linalg.eigsh goes through the wrapper to ARPACK. Both are compiled FORTRAN and return a NumPy array."><title>Two calls go down through layers: scipy.linalg.svd goes through the SciPy wrapper to LAPACK dgesdd, and sparse.linalg.eigsh goes through the wrapper to ARPACK. Both are compiled FORTRAN and return a NumPy array.</title><desc>You write one Python call; SciPy hands it to old, tuned FORTRAN code and gives back a NumPy array.</desc>
<defs><marker id="b0105aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0105ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="16" y="16">you write Python</text>
<rect class="bxa" x="16" y="24" width="200" height="32" rx="5"/>
<text class="s mono" x="116" y="44.2" text-anchor="middle">scipy.linalg.svd(A)</text>
<rect class="bxa" x="264" y="24" width="200" height="32" rx="5"/>
<text class="s mono" x="364" y="44.2" text-anchor="middle">sparse.linalg.eigsh(M)</text>
<path class="la" d="M116,56 V86" marker-end="url(#b0105aa)"/>
<path class="la" d="M364,56 V86" marker-end="url(#b0105aa)"/>
<rect class="bx" x="16" y="88" width="448" height="36" rx="5"/>
<text class="s" x="240" y="110.2" text-anchor="middle">SciPy wrapper: check args, convert arrays</text>
<path class="la" d="M116,124 V148" marker-end="url(#b0105aa)"/>
<path class="la" d="M364,124 V148" marker-end="url(#b0105aa)"/>
<rect class="bxa" x="16" y="150" width="200" height="36" rx="5"/>
<text class="s mono" x="116" y="172.2" text-anchor="middle">LAPACK dgesdd</text>
<rect class="bxa" x="264" y="150" width="200" height="36" rx="5"/>
<text class="s mono" x="364" y="172.2" text-anchor="middle">ARPACK</text>
<text class="s m" x="240" y="208" text-anchor="middle">compiled FORTRAN, decades old</text>
<path class="lo" d="M116,186 V220" marker-end="url(#b0105ab)"/>
<path class="lo" d="M364,186 V220" marker-end="url(#b0105ab)"/>
<rect class="bxo" x="16" y="222" width="448" height="32" rx="5"/>
<text class="s" x="240" y="242.2" text-anchor="middle">NumPy array back to you</text>
<text class="s wa" x="16" y="284">Limit: CPU only, one process, data in RAM.</text>
</svg>
<figcaption>You write one Python call; SciPy hands it to old, tuned FORTRAN code and gives back a NumPy array.</figcaption>
</figure>

`numpy.linalg` vs `scipy.linalg` trips people. Both wrap LAPACK. SciPy exposes more knobs — choose LAPACK driver, handle generalized eigenvalue problems, control matrix balancing. Routine work: NumPy fine. Numerically tricky problems or any sparse matrices: use SciPy. No `numpy.sparse`.

This translator architecture confused me first. Expected pure Python. Then design philosophy clicked: do not rewrite what already works. Wrap it. Reason SciPy functions can work *really* well: code underneath predates Python.

FORTRAN routines bring hard constraint. Data must fit in RAM on one CPU. Keep that in mind. Comes back later.

## Sparse Matrices — When Your Data is Mostly Nothing

Build tiny movie recommendation engine. Four users. Five movies. Each user rated only few films. Rating matrix below — dash means "no rating."

```python
import numpy as np

#              Movie0  Movie1  Movie2  Movie3  Movie4
ratings = [  [  5,      0,      0,      0,      4   ],   # User 0
             [  0,      0,      3,      0,      0   ],   # User 1
             [  0,      4,      0,      0,      0   ],   # User 2
             [  0,      0,      0,      2,      0   ] ]  # User 3
```

Tiny matrix has 20 cells. Only 5 hold ratings. That is 75% zeros. Scale to production recommender — Netflix has about 200 million users and tens of thousands of titles. Matrix grows to trillions of cells. More than 99% are zeros because no human watches everything. Dense NumPy storage would burn terabytes on mostly empty data.

**Sparse matrices** solve this. Store only non-zero cells. SciPy's `scipy.sparse` gives several formats. Format choice matters more than many people think.

## Inside CSR — How Three Arrays Replace a Giant Matrix

Most common sparse format in ML: **CSR**, Compressed Sparse Row. Name looks intimidating. Internals are not. CSR stores matrix in three arrays. See them once. Whole thing clicks.

```python
from scipy.sparse import csr_matrix

dense = np.array([
    [5, 0, 0, 0, 4],
    [0, 0, 3, 0, 0],
    [0, 4, 0, 0, 0],
    [0, 0, 0, 2, 0]
])

sparse = csr_matrix(dense)

print(sparse.data)     # [5, 4, 3, 4, 2]  — the non-zero values, row by row
print(sparse.indices)  # [0, 4, 2, 1, 3]  — which column each value sits in
print(sparse.indptr)   # [0, 2, 3, 4, 5]  — where each row starts in the data array
```

Walk through it. `data` holds each non-zero value, scanned left-to-right, top-to-bottom: 5, 4, 3, 4, 2. `indices` records column for each value: value 5 sits in column 0, value 4 sits in column 4, and so on. `indptr` (index pointer) tells where each row starts inside `data`. Row 0 starts at position 0 and ends before position 2, so row 0 non-zero values are `data[0:2]` = [5, 4]. Row 1 starts at position 2 and ends before position 3, so its only non-zero value is `data[2:3]` = [3].

Whole trick. Three arrays. No stored zeros.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The 4 by 5 ratings matrix has 5 non-zero values. CSR keeps data 5, 4, 3, 4, 2, indices 0, 4, 2, 1, 3 for their columns, and indptr 0, 2, 3, 4, 5 marking where each row starts in data. Row 0 is data from 0 to 2: 5 and 4."><title>The 4 by 5 ratings matrix has 5 non-zero values. CSR keeps data 5, 4, 3, 4, 2, indices 0, 4, 2, 1, 3 for their columns, and indptr 0, 2, 3, 4, 5 marking where each row starts in data. Row 0 is data from 0 to 2: 5 and 4.</title><desc>indptr marks where each row starts in data; indices gives each value its column. No zeros are stored.</desc>
<defs><marker id="b0105ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="16" y="20">dense 4×5: 20 cells, 5 non-zero</text>
<rect class="bxa" x="36" y="30" width="36" height="30"/>
<text class="s mono" x="54" y="49.2" text-anchor="middle">5</text>
<rect class="bx" x="72" y="30" width="36" height="30"/>
<text class="s m" x="90" y="49.2" text-anchor="middle">·</text>
<rect class="bx" x="108" y="30" width="36" height="30"/>
<text class="s m" x="126" y="49.2" text-anchor="middle">·</text>
<rect class="bx" x="144" y="30" width="36" height="30"/>
<text class="s m" x="162" y="49.2" text-anchor="middle">·</text>
<rect class="bxa" x="180" y="30" width="36" height="30"/>
<text class="s mono" x="198" y="49.2" text-anchor="middle">4</text>
<text class="s m" x="16" y="50">r0</text>
<rect class="bx" x="36" y="60" width="36" height="30"/>
<text class="s m" x="54" y="79.2" text-anchor="middle">·</text>
<rect class="bx" x="72" y="60" width="36" height="30"/>
<text class="s m" x="90" y="79.2" text-anchor="middle">·</text>
<rect class="bxo" x="108" y="60" width="36" height="30"/>
<text class="s mono" x="126" y="79.2" text-anchor="middle">3</text>
<rect class="bx" x="144" y="60" width="36" height="30"/>
<text class="s m" x="162" y="79.2" text-anchor="middle">·</text>
<rect class="bx" x="180" y="60" width="36" height="30"/>
<text class="s m" x="198" y="79.2" text-anchor="middle">·</text>
<text class="s m" x="16" y="80">r1</text>
<rect class="bx" x="36" y="90" width="36" height="30"/>
<text class="s m" x="54" y="109.2" text-anchor="middle">·</text>
<rect class="bxo" x="72" y="90" width="36" height="30"/>
<text class="s mono" x="90" y="109.2" text-anchor="middle">4</text>
<rect class="bx" x="108" y="90" width="36" height="30"/>
<text class="s m" x="126" y="109.2" text-anchor="middle">·</text>
<rect class="bx" x="144" y="90" width="36" height="30"/>
<text class="s m" x="162" y="109.2" text-anchor="middle">·</text>
<rect class="bx" x="180" y="90" width="36" height="30"/>
<text class="s m" x="198" y="109.2" text-anchor="middle">·</text>
<text class="s m" x="16" y="110">r2</text>
<rect class="bx" x="36" y="120" width="36" height="30"/>
<text class="s m" x="54" y="139.2" text-anchor="middle">·</text>
<rect class="bx" x="72" y="120" width="36" height="30"/>
<text class="s m" x="90" y="139.2" text-anchor="middle">·</text>
<rect class="bx" x="108" y="120" width="36" height="30"/>
<text class="s m" x="126" y="139.2" text-anchor="middle">·</text>
<rect class="bxo" x="144" y="120" width="36" height="30"/>
<text class="s mono" x="162" y="139.2" text-anchor="middle">2</text>
<rect class="bx" x="180" y="120" width="36" height="30"/>
<text class="s m" x="198" y="139.2" text-anchor="middle">·</text>
<text class="s m" x="16" y="140">r3</text>
<text class="s wa" x="240" y="70">15 of 20 are zero:</text>
<text class="s wa" x="240" y="88">75% empty</text>
<text class="s ok" x="240" y="116">CSR keeps 3 arrays</text>
<text class="s ok" x="240" y="134">and no zeros</text>
<text class="s mono" x="16" y="196">indptr</text>
<rect class="bxa" x="90" y="178" width="40" height="28"/>
<text class="s mono" x="110" y="196.2" text-anchor="middle">0</text>
<rect class="bxa" x="130" y="178" width="40" height="28"/>
<text class="s mono" x="150" y="196.2" text-anchor="middle">2</text>
<rect class="bxa" x="170" y="178" width="40" height="28"/>
<text class="s mono" x="190" y="196.2" text-anchor="middle">3</text>
<rect class="bxa" x="210" y="178" width="40" height="28"/>
<text class="s mono" x="230" y="196.2" text-anchor="middle">4</text>
<rect class="bxa" x="250" y="178" width="40" height="28"/>
<text class="s mono" x="270" y="196.2" text-anchor="middle">5</text>
<text class="s m" x="300" y="196">row starts in data</text>
<path class="la" d="M110,206 L90,236" marker-end="url(#b0105ba)"/>
<path class="la" d="M150,206 L170,236" marker-end="url(#b0105ba)"/>
<path class="la" d="M190,206 L210,236" marker-end="url(#b0105ba)"/>
<path class="la" d="M230,206 L250,236" marker-end="url(#b0105ba)"/>
<path class="la" d="M270,206 L290,236" marker-end="url(#b0105ba)"/>
<text class="s mono" x="16" y="256">data</text>
<rect class="bxa" x="90" y="238" width="40" height="28"/>
<text class="s mono" x="110" y="256.2" text-anchor="middle">5</text>
<rect class="bxa" x="130" y="238" width="40" height="28"/>
<text class="s mono" x="150" y="256.2" text-anchor="middle">4</text>
<rect class="bxo" x="170" y="238" width="40" height="28"/>
<text class="s mono" x="190" y="256.2" text-anchor="middle">3</text>
<rect class="bxo" x="210" y="238" width="40" height="28"/>
<text class="s mono" x="230" y="256.2" text-anchor="middle">4</text>
<rect class="bxo" x="250" y="238" width="40" height="28"/>
<text class="s mono" x="270" y="256.2" text-anchor="middle">2</text>
<text class="s m" x="300" y="256">non-zero values</text>
<text class="s mono" x="16" y="288">indices</text>
<rect class="bx" x="90" y="270" width="40" height="28"/>
<text class="s mono" x="110" y="288.2" text-anchor="middle">0</text>
<rect class="bx" x="130" y="270" width="40" height="28"/>
<text class="s mono" x="150" y="288.2" text-anchor="middle">4</text>
<rect class="bx" x="170" y="270" width="40" height="28"/>
<text class="s mono" x="190" y="288.2" text-anchor="middle">2</text>
<rect class="bx" x="210" y="270" width="40" height="28"/>
<text class="s mono" x="230" y="288.2" text-anchor="middle">1</text>
<rect class="bx" x="250" y="270" width="40" height="28"/>
<text class="s mono" x="270" y="288.2" text-anchor="middle">3</text>
<text class="s m" x="300" y="288">column of each value</text>
<text class="s ac" x="16" y="322">row 0 = data[0:2] = 5, 4 at columns 0, 4</text>
</svg>
<figcaption>indptr marks where each row starts in data; indices gives each value its column. No zeros are stored.</figcaption>
</figure>

For 4×5 example, savings stay modest — 5 values plus overhead versus 20 cells. Scale up. TF-IDF matrix for 100,000 documents with 50,000-word vocabulary has 5 billion cells. At 8 bytes each, dense array costs 40 GB. If average document uses 200 unique words, only 20 million cells are non-zero — about 160 MB in CSR. Reduction: 250×. Reason `scikit-learn`'s `TfidfVectorizer` returns CSR by default.

<figure class="dg">
<svg viewBox="0 0 480 196" role="img" aria-label="Bar chart: a dense TF-IDF matrix of 100,000 documents by 50,000 words needs 40 GB. CSR with 20 million non-zero values needs about 160 MB, 250 times less."><title>Bar chart: a dense TF-IDF matrix of 100,000 documents by 50,000 words needs 40 GB. CSR with 20 million non-zero values needs about 160 MB, 250 times less.</title><desc>Same TF-IDF matrix: the dense bar is 40 GB, the CSR bar is almost too thin to see.</desc>
<text class="h" x="16" y="22">TF-IDF: 100,000 docs × 50,000 words</text>
<text class="s m" x="16" y="46">5 billion cells; ~200 words/doc → 20M non-zero</text>
<text class="s" x="16" y="90">dense</text>
<rect class="bxw" x="80" y="72" width="360" height="26"/>
<text class="s wa" x="260" y="89.2" text-anchor="middle">40 GB</text>
<text class="s" x="16" y="130">CSR</text>
<rect class="bxo" x="80" y="112" width="2" height="26"/>
<text class="s ok" x="92" y="130">≈ 160 MB</text>
<text class="l ok" x="16" y="166">250× smaller</text>
<text class="s m" x="16" y="188">pays off above ~90% zeros</text>
</svg>
<figcaption>Same TF-IDF matrix: the dense bar is 40 GB, the CSR bar is almost too thin to see.</figcaption>
</figure>

Cousin format: **CSC** — Compressed Sparse Column. Same idea, organized by columns instead of rows. CSR is fast for row slicing (all ratings from user 0). CSC is fast for column slicing (everyone's rating for movie 3). In ML, samples are rows, so CSR is almost always right. Scikit-learn expects CSR and silently converts other formats.

Also **COO** (Coordinate format) — three flat arrays of equal length: row indices, column indices, values. Use COO for construction because appending new entries is easy. Do not use it for arithmetic. Production pattern: build in COO, convert to CSR, do math.

One correction: sparse matrices do not always save memory. If data is less than about 50% sparse, overhead from CSR's three arrays can cost more than dense array. Rule of thumb: sparse pays off above 90% sparsity and becomes essential above 99%. Most real ML data clears that bar — text, graphs, recommender matrices, one-hot encodings.

## Truncated SVD — Extracting Signal from Sparse Chaos

Back to recommendation engine. We have sparse user-movie matrix. Goal: predict which unrated movies each user may enjoy. Classic approach: decompose matrix into latent factors — hidden dimensions capturing patterns like "user prefers action movies" or "this movie is a slow-burn drama."

Tool here: **Singular Value Decomposition** — SVD. It breaks matrix into U, Σ, and Vᵀ. Full SVD on massive sparse matrix is too expensive. Key insight: we do not need all factors. Top 20 or 50 capture most signal. Rest is noise.

This is where `scipy.sparse.linalg.svds` helps. It computes **truncated SVD** — only top k singular values and matching vectors. Under hood it calls ARPACK, that FORTRAN eigenvalue library. ARPACK uses iterative method (implicitly restarted Arnoldi iteration, if you want interview flex) and never forms full decomposition. It works directly on sparse matrix, so it can handle millions of rows and columns as long as non-zero entries fit in memory.

```python
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
import numpy as np

# Our tiny recommendation matrix
ratings = csr_matrix(np.array([
    [5, 0, 0, 0, 4],
    [0, 0, 3, 0, 0],
    [0, 4, 0, 0, 0],
    [0, 0, 0, 2, 0]
], dtype=float))

# Extract top 2 latent factors
U, sigma, Vt = svds(ratings, k=2)

# Reconstruct approximate ratings (including predictions for unrated movies)
predicted = U @ np.diag(sigma) @ Vt
print(np.round(predicted, 1))
```

<figure class="dg">
<svg viewBox="0 0 480 196" role="img" aria-label="ratings 4 by 5 is approximated by U 4 by 2 times Sigma 2 by 2 times V transpose 2 by 5. The product is a full 4 by 5 matrix where the empty cells now have predicted values."><title>ratings 4 by 5 is approximated by U 4 by 2 times Sigma 2 by 2 times V transpose 2 by 5. The product is a full 4 by 5 matrix where the empty cells now have predicted values.</title><desc>With k = 2, three thin matrices multiply back to a full 4 × 5 grid, so empty cells get scores.</desc>
<rect class="bxa" x="16" y="40" width="18" height="18"/>
<text class="s mono" x="25" y="53.2" text-anchor="middle">5</text>
<rect class="bx" x="34" y="40" width="18" height="18"/>
<text class="s" x="43" y="53.2" text-anchor="middle"></text>
<rect class="bx" x="52" y="40" width="18" height="18"/>
<text class="s" x="61" y="53.2" text-anchor="middle"></text>
<rect class="bx" x="70" y="40" width="18" height="18"/>
<text class="s" x="79" y="53.2" text-anchor="middle"></text>
<rect class="bxa" x="88" y="40" width="18" height="18"/>
<text class="s mono" x="97" y="53.2" text-anchor="middle">4</text>
<rect class="bx" x="16" y="58" width="18" height="18"/>
<text class="s" x="25" y="71.2" text-anchor="middle"></text>
<rect class="bx" x="34" y="58" width="18" height="18"/>
<text class="s" x="43" y="71.2" text-anchor="middle"></text>
<rect class="bxa" x="52" y="58" width="18" height="18"/>
<text class="s mono" x="61" y="71.2" text-anchor="middle">3</text>
<rect class="bx" x="70" y="58" width="18" height="18"/>
<text class="s" x="79" y="71.2" text-anchor="middle"></text>
<rect class="bx" x="88" y="58" width="18" height="18"/>
<text class="s" x="97" y="71.2" text-anchor="middle"></text>
<rect class="bx" x="16" y="76" width="18" height="18"/>
<text class="s" x="25" y="89.2" text-anchor="middle"></text>
<rect class="bxa" x="34" y="76" width="18" height="18"/>
<text class="s mono" x="43" y="89.2" text-anchor="middle">4</text>
<rect class="bx" x="52" y="76" width="18" height="18"/>
<text class="s" x="61" y="89.2" text-anchor="middle"></text>
<rect class="bx" x="70" y="76" width="18" height="18"/>
<text class="s" x="79" y="89.2" text-anchor="middle"></text>
<rect class="bx" x="88" y="76" width="18" height="18"/>
<text class="s" x="97" y="89.2" text-anchor="middle"></text>
<rect class="bx" x="16" y="94" width="18" height="18"/>
<text class="s" x="25" y="107.2" text-anchor="middle"></text>
<rect class="bx" x="34" y="94" width="18" height="18"/>
<text class="s" x="43" y="107.2" text-anchor="middle"></text>
<rect class="bx" x="52" y="94" width="18" height="18"/>
<text class="s" x="61" y="107.2" text-anchor="middle"></text>
<rect class="bxa" x="70" y="94" width="18" height="18"/>
<text class="s mono" x="79" y="107.2" text-anchor="middle">2</text>
<rect class="bx" x="88" y="94" width="18" height="18"/>
<text class="s" x="97" y="107.2" text-anchor="middle"></text>
<text class="l" x="121" y="80" text-anchor="middle">≈</text>
<rect class="bx" x="136" y="40" width="18" height="18"/>
<text class="s" x="145" y="53.2" text-anchor="middle"></text>
<rect class="bx" x="154" y="40" width="18" height="18"/>
<text class="s" x="163" y="53.2" text-anchor="middle"></text>
<rect class="bx" x="136" y="58" width="18" height="18"/>
<text class="s" x="145" y="71.2" text-anchor="middle"></text>
<rect class="bx" x="154" y="58" width="18" height="18"/>
<text class="s" x="163" y="71.2" text-anchor="middle"></text>
<rect class="bx" x="136" y="76" width="18" height="18"/>
<text class="s" x="145" y="89.2" text-anchor="middle"></text>
<rect class="bx" x="154" y="76" width="18" height="18"/>
<text class="s" x="163" y="89.2" text-anchor="middle"></text>
<rect class="bx" x="136" y="94" width="18" height="18"/>
<text class="s" x="145" y="107.2" text-anchor="middle"></text>
<rect class="bx" x="154" y="94" width="18" height="18"/>
<text class="s" x="163" y="107.2" text-anchor="middle"></text>
<text class="l" x="184" y="66" text-anchor="middle">·</text>
<rect class="bxa" x="196" y="40" width="18" height="18"/>
<text class="s" x="205" y="53.2" text-anchor="middle"></text>
<rect class="bx" x="214" y="40" width="18" height="18"/>
<text class="s" x="223" y="53.2" text-anchor="middle"></text>
<rect class="bx" x="196" y="58" width="18" height="18"/>
<text class="s" x="205" y="71.2" text-anchor="middle"></text>
<rect class="bxa" x="214" y="58" width="18" height="18"/>
<text class="s" x="223" y="71.2" text-anchor="middle"></text>
<text class="l" x="244" y="66" text-anchor="middle">·</text>
<rect class="bx" x="256" y="40" width="18" height="18"/>
<text class="s" x="265" y="53.2" text-anchor="middle"></text>
<rect class="bx" x="274" y="40" width="18" height="18"/>
<text class="s" x="283" y="53.2" text-anchor="middle"></text>
<rect class="bx" x="292" y="40" width="18" height="18"/>
<text class="s" x="301" y="53.2" text-anchor="middle"></text>
<rect class="bx" x="310" y="40" width="18" height="18"/>
<text class="s" x="319" y="53.2" text-anchor="middle"></text>
<rect class="bx" x="328" y="40" width="18" height="18"/>
<text class="s" x="337" y="53.2" text-anchor="middle"></text>
<rect class="bx" x="256" y="58" width="18" height="18"/>
<text class="s" x="265" y="71.2" text-anchor="middle"></text>
<rect class="bx" x="274" y="58" width="18" height="18"/>
<text class="s" x="283" y="71.2" text-anchor="middle"></text>
<rect class="bx" x="292" y="58" width="18" height="18"/>
<text class="s" x="301" y="71.2" text-anchor="middle"></text>
<rect class="bx" x="310" y="58" width="18" height="18"/>
<text class="s" x="319" y="71.2" text-anchor="middle"></text>
<rect class="bx" x="328" y="58" width="18" height="18"/>
<text class="s" x="337" y="71.2" text-anchor="middle"></text>
<text class="l" x="361" y="80" text-anchor="middle">=</text>
<rect class="bxo" x="376" y="40" width="18" height="18"/>
<text class="s" x="385" y="53.2" text-anchor="middle"></text>
<rect class="bxo" x="394" y="40" width="18" height="18"/>
<text class="s" x="403" y="53.2" text-anchor="middle"></text>
<rect class="bxo" x="412" y="40" width="18" height="18"/>
<text class="s" x="421" y="53.2" text-anchor="middle"></text>
<rect class="bxo" x="430" y="40" width="18" height="18"/>
<text class="s" x="439" y="53.2" text-anchor="middle"></text>
<rect class="bxo" x="448" y="40" width="18" height="18"/>
<text class="s" x="457" y="53.2" text-anchor="middle"></text>
<rect class="bxo" x="376" y="58" width="18" height="18"/>
<text class="s" x="385" y="71.2" text-anchor="middle"></text>
<rect class="bxo" x="394" y="58" width="18" height="18"/>
<text class="s" x="403" y="71.2" text-anchor="middle"></text>
<rect class="bxo" x="412" y="58" width="18" height="18"/>
<text class="s" x="421" y="71.2" text-anchor="middle"></text>
<rect class="bxo" x="430" y="58" width="18" height="18"/>
<text class="s" x="439" y="71.2" text-anchor="middle"></text>
<rect class="bxo" x="448" y="58" width="18" height="18"/>
<text class="s" x="457" y="71.2" text-anchor="middle"></text>
<rect class="bxo" x="376" y="76" width="18" height="18"/>
<text class="s" x="385" y="89.2" text-anchor="middle"></text>
<rect class="bxo" x="394" y="76" width="18" height="18"/>
<text class="s" x="403" y="89.2" text-anchor="middle"></text>
<rect class="bxo" x="412" y="76" width="18" height="18"/>
<text class="s" x="421" y="89.2" text-anchor="middle"></text>
<rect class="bxo" x="430" y="76" width="18" height="18"/>
<text class="s" x="439" y="89.2" text-anchor="middle"></text>
<rect class="bxo" x="448" y="76" width="18" height="18"/>
<text class="s" x="457" y="89.2" text-anchor="middle"></text>
<rect class="bxo" x="376" y="94" width="18" height="18"/>
<text class="s" x="385" y="107.2" text-anchor="middle"></text>
<rect class="bxo" x="394" y="94" width="18" height="18"/>
<text class="s" x="403" y="107.2" text-anchor="middle"></text>
<rect class="bxo" x="412" y="94" width="18" height="18"/>
<text class="s" x="421" y="107.2" text-anchor="middle"></text>
<rect class="bxo" x="430" y="94" width="18" height="18"/>
<text class="s" x="439" y="107.2" text-anchor="middle"></text>
<rect class="bxo" x="448" y="94" width="18" height="18"/>
<text class="s" x="457" y="107.2" text-anchor="middle"></text>
<text class="s mono" x="61" y="132" text-anchor="middle">ratings 4×5</text>
<text class="s mono" x="154" y="132" text-anchor="middle">U 4×2</text>
<text class="s mono" x="214" y="132" text-anchor="middle">Σ 2×2</text>
<text class="s mono" x="301" y="132" text-anchor="middle">Vᵀ 2×5</text>
<text class="s mono" x="421" y="132" text-anchor="middle">predicted</text>
<text class="s ac" x="16" y="166">k = 2 factors: svds (ARPACK) finds only the top k</text>
<text class="s ok" x="16" y="186">empty cells in predicted now hold scores</text>
</svg>
<figcaption>With k = 2, three thin matrices multiply back to a full 4 × 5 grid, so empty cells get scores.</figcaption>
</figure>

Reconstructed matrix gets non-zero values where original had zeros — predictions. User 0 may get non-zero predicted score for Movie 1 even though they never rated it. Magnitude shows how strongly model expects they will like it.

Same technique powers **Latent Semantic Analysis** (LSA) in NLP — apply truncated SVD to term-document matrix and get lower-dimensional representation where semantically similar documents cluster together. Same math. Different domain. Scikit-learn's `TruncatedSVD` wraps this same SciPy machinery.

Key limitation: truncated SVD treats all zeros equally. In recommendation matrix, zero might mean "user hated it and quit" or "user never saw it." Not same thing. More advanced methods, like matrix factorization with regularization, handle that distinction. SciPy version builds intuition and works well as baseline.

## Optimization — Navigating a Landscape Blindfolded

Picture loss function as landscape — hills, valleys, ridges. Job: find lowest valley. Catch: blindfold on. You feel slope under feet (gradient) and how slope changes (curvature), but you cannot see full terrain. That is optimization.

`scipy.optimize.minimize` is SciPy's general-purpose tool for this. Give objective function, starting point, and method. It searches for minimum. Chosen method decides how search moves through landscape.

```python
from scipy.optimize import minimize
import numpy as np

# A simple 2D objective: the Rosenbrock function (a classic test)
def rosenbrock(x):
    return (1 - x[0])**2 + 100*(x[1] - x[0]**2)**2

result = minimize(rosenbrock, x0=[0, 0], method='L-BFGS-B')
print(result.x)       # close to [1.0, 1.0] — the known minimum
print(result.fun)     # close to 0.0
print(result.nit)     # number of iterations it took
```

**L-BFGS-B** means "Limited-memory Broyden-Fletcher-Goldfarb-Shanno with Bounds." It is quasi-Newton method, so it approximates Hessian (second-derivative matrix) without computing it explicitly. Full BFGS stores n×n matrix for n parameters, which gets expensive fast. L-BFGS-B keeps only last 3 to 20 gradient updates and reconstructs Hessian approximation on fly. "B" means it can enforce parameter bounds — useful when parameter must stay positive.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Left: full BFGS keeps an n by n matrix; for n equal to 10,000 that is 100 million numbers. Right: L-BFGS-B keeps only the last m pairs of length-n vectors; for m equal to 10 that is 200,000 numbers."><title>Left: full BFGS keeps an n by n matrix; for n equal to 10,000 that is 100 million numbers. Right: L-BFGS-B keeps only the last m pairs of length-n vectors; for m equal to 10 that is 200,000 numbers.</title><desc>Full BFGS stores an n × n matrix; L-BFGS-B stores only a few recent vector pairs.</desc>
<text class="h" x="16" y="22">BFGS: full n × n</text>
<rect class="bxw" x="30" y="36" width="150" height="150"/>
<text class="wa" x="105" y="116" text-anchor="middle">n × n</text>
<text class="s wa" x="16" y="212">n = 10,000 → 10⁸ numbers</text>
<text class="s wa" x="16" y="232">≈ 800 MB in float64</text>
<line class="gr" x1="240" y1="8" x2="240" y2="240"/>
<text class="h" x="256" y="22">L-BFGS-B: last m</text>
<text class="s mono" x="262" y="52">s₁</text>
<rect class="bxo" x="290" y="40" width="170" height="14"/>
<text class="s mono" x="262" y="70">y₁</text>
<rect class="bxo" x="290" y="58" width="170" height="14"/>
<text class="s mono" x="262" y="100">s₂</text>
<rect class="bxo" x="290" y="88" width="170" height="14"/>
<text class="s mono" x="262" y="118">y₂</text>
<rect class="bxo" x="290" y="106" width="170" height="14"/>
<text class="l" x="375" y="146" text-anchor="middle">⋮</text>
<text class="s m" x="262" y="182">m pairs, each length n</text>
<text class="s ok" x="256" y="212">m = 10 → 200,000 numbers</text>
<text class="s ok" x="256" y="232">≈ 1.6 MB in float64</text>
<text class="s m" x="16" y="262">m is 3 to 20 · B = bounds on parameters</text>
</svg>
<figcaption>Full BFGS stores an n × n matrix; L-BFGS-B stores only a few recent vector pairs.</figcaption>
</figure>

Same algorithm powers scikit-learn's `LogisticRegression` when `solver='lbfgs'`. Not coincidence. For smooth, medium-dimensional optimization problems — common in classical ML — L-BFGS-B is often best speed/reliability trade-off.

Another production pattern: **probability calibration**. Many classifiers (SVMs, random forests, even neural nets) output scores, not true probabilities. Platt scaling fixes this by fitting sigmoid curve that maps raw scores to calibrated probabilities. `scipy.optimize.curve_fit` can fit it.

```python
from scipy.optimize import curve_fit
import numpy as np

def sigmoid(x, a, b):
    return 1 / (1 + np.exp(a * x + b))

# raw_scores: model outputs, true_labels: 0 or 1
# curve_fit learns a and b to map scores → probabilities
raw_scores = np.array([0.2, 0.5, 0.8, 1.2, 1.8, 2.5])
true_labels = np.array([0, 0, 0, 1, 1, 1])

params, _ = curve_fit(sigmoid, raw_scores, true_labels)
calibrated = sigmoid(raw_scores, *params)
```

Practical optimizer rule: start with L-BFGS-B. If it fails to converge, inspect gradients. If function is not smooth, switch to Nelder-Mead (gradient-free). If you have equality and inequality constraints, use `trust-constr` or `SLSQP`.

Important limitation: everything in `scipy.optimize` runs on CPU, one core, data in memory. For neural networks with millions of parameters on GPU, wrong tool — use PyTorch and Adam. SciPy optimization fits modest parameter counts (thousands, not millions) and smooth objectives.

## Statistical Testing — Is Your Model Improvement Real?

You retrained model. Accuracy moved from 82% to 84%. Manager asks: real gain or noise? This is where `scipy.stats` stops being academic and becomes load-bearing.

Workhorse for comparing two number groups: **t-test**. It asks: given variation in measurements, is difference between means larger than random chance would explain?

```python
from scipy import stats
import numpy as np

# 5-fold cross-validation scores, old model vs new model
old = np.array([0.81, 0.83, 0.82, 0.80, 0.84])
new = np.array([0.85, 0.84, 0.86, 0.83, 0.87])

t_stat, p_value = stats.ttest_rel(old, new)  # paired t-test (same folds)
print(f"p = {p_value:.4f}")
```

Notice use of `ttest_rel` (paired), not `ttest_ind` (independent). Folds are same for both models, so measurements are paired. Wrong test is one of most common ML evaluation mistakes. Interviewers notice.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Slope chart of 5 cross-validation folds. Old scores 0.81, 0.83, 0.82, 0.80, 0.84 connect to new scores 0.85, 0.84, 0.86, 0.83, 0.87. Every fold goes up, by 0.04, 0.01, 0.04, 0.03 and 0.03."><title>Slope chart of 5 cross-validation folds. Old scores 0.81, 0.83, 0.82, 0.80, 0.84 connect to new scores 0.85, 0.84, 0.86, 0.83, 0.87. Every fold goes up, by 0.04, 0.01, 0.04, 0.03 and 0.03.</title><desc>Each line is one fold: same data, old score to new score, so the pairs are compared.</desc>
<line class="gr" x1="76" y1="210" x2="300" y2="210"/>
<text class="s m" x="70" y="214" text-anchor="end">0.80</text>
<line class="gr" x1="76" y1="170" x2="300" y2="170"/>
<text class="s m" x="70" y="174" text-anchor="end">0.82</text>
<line class="gr" x1="76" y1="130" x2="300" y2="130"/>
<text class="s m" x="70" y="134" text-anchor="end">0.84</text>
<line class="gr" x1="76" y1="90" x2="300" y2="90"/>
<text class="s m" x="70" y="94" text-anchor="end">0.86</text>
<line class="gr" x1="76" y1="50" x2="300" y2="50"/>
<text class="s m" x="70" y="54" text-anchor="end">0.88</text>
<text class="s" x="120" y="30" text-anchor="middle">old</text>
<text class="s" x="260" y="30" text-anchor="middle">new</text>
<path class="lo" d="M120,189.99999999999997 L260,110.00000000000013"/>
<circle class="fm" cx="120" cy="190" r="4"/>
<circle class="fo" cx="260" cy="110" r="4"/>
<path class="lo" d="M120,150.00000000000017 L260,130.00000000000017"/>
<circle class="fm" cx="120" cy="150" r="4"/>
<circle class="fo" cx="260" cy="130" r="4"/>
<path class="lo" d="M120,170.00000000000017 L260,90.00000000000011"/>
<circle class="fm" cx="120" cy="170" r="4"/>
<circle class="fo" cx="260" cy="90" r="4"/>
<path class="lo" d="M120,210.0 L260,150.00000000000017"/>
<circle class="fm" cx="120" cy="210" r="4"/>
<circle class="fo" cx="260" cy="150" r="4"/>
<path class="lo" d="M120,130.00000000000017 L260,70.00000000000009"/>
<circle class="fm" cx="120" cy="130" r="4"/>
<circle class="fo" cx="260" cy="70" r="4"/>
<text class="s" x="320" y="70">same 5 folds</text>
<text class="s mono ac" x="320" y="90">→ ttest_rel</text>
<text class="s m" x="320" y="130">new − old:</text>
<text class="s mono ok" x="320" y="150">+.04 +.01 +.04</text>
<text class="s mono ok" x="320" y="170">+.03 +.03</text>
<text class="s ok" x="320" y="196">all above 0</text>
<text class="s wa" x="16" y="250">ttest_ind would ignore the pairing</text>
</svg>
<figcaption>Each line is one fold: same data, old score to new score, so the pairs are compared.</figcaption>
</figure>

Subtle point: small p-value says difference is *real*, not *meaningful*. With enough folds or enough data, even 0.1% improvement becomes statistically significant. P-value answers "is this noise?" Real deployment question is "is this worth shipping?" Different questions. Mixing them launches bad model updates.

In production ML, `scipy.stats` also handles **data drift detection**. Model trained on January data. Now it is July. Did input distribution shift? **Kolmogorov-Smirnov test** checks whether two samples come from same distribution and makes no normality assumption.

```python
from scipy.stats import ks_2samp

# Feature values from training data vs recent production data
training_feature = np.random.normal(0, 1, 5000)
production_feature = np.random.normal(0.3, 1.2, 5000)  # drifted!

stat, p_value = ks_2samp(training_feature, production_feature)
if p_value < 0.01:
    print("Drift detected — retrain or investigate")
```

This exact pattern shows up in production monitoring pipelines doing daily drift checks through Airflow. SciPy call is one line. Real engineering work sits around it — thresholds, false alarms, retraining triggers.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Two S-shaped CDF curves: training feature, normal with mean 0 and sd 1, and production feature, normal with mean 0.3 and sd 1.2. The KS statistic is the biggest vertical gap between them, about 0.13 near x 0.7."><title>Two S-shaped CDF curves: training feature, normal with mean 0 and sd 1, and production feature, normal with mean 0.3 and sd 1.2. The KS statistic is the biggest vertical gap between them, about 0.13 near x 0.7.</title><desc>The KS test measures the biggest vertical gap between the two cumulative curves.</desc>
<line class="ln" x1="60" y1="220" x2="450" y2="220"/>
<line class="ln" x1="60" y1="220" x2="60" y2="40"/>
<text class="s m" x="60" y="238" text-anchor="middle">-4</text>
<text class="s m" x="157.5" y="238" text-anchor="middle">-2</text>
<text class="s m" x="255" y="238" text-anchor="middle">0</text>
<text class="s m" x="352.5" y="238" text-anchor="middle">2</text>
<text class="s m" x="450" y="238" text-anchor="middle">4</text>
<text class="s m" x="54" y="224" text-anchor="end">0</text>
<text class="s m" x="54" y="134" text-anchor="end">0.5</text>
<text class="s m" x="54" y="44" text-anchor="end">1</text>
<path class="ln" d="M60.0,220.0 L64.9,220.0 L69.8,220.0 L74.6,220.0 L79.5,220.0 L84.4,220.0 L89.2,219.9 L94.1,219.9 L99.0,219.9 L103.9,219.8 L108.8,219.8 L113.6,219.7 L118.5,219.5 L123.4,219.4 L128.2,219.2 L133.1,218.9 L138.0,218.5 L142.9,218.1 L147.8,217.5 L152.6,216.8 L157.5,215.9 L162.4,214.8 L167.2,213.5 L172.1,212.0 L177.0,210.1 L181.9,208.0 L186.8,205.5 L191.6,202.6 L196.5,199.3 L201.4,195.6 L206.2,191.4 L211.1,186.9 L216.0,181.9 L220.9,176.4 L225.8,170.6 L230.6,164.5 L235.5,158.0 L240.4,151.2 L245.2,144.3 L250.1,137.2 L255.0,130.0 L259.9,122.8 L264.8,115.7 L269.6,108.8 L274.5,102.0 L279.4,95.5 L284.2,89.4 L289.1,83.6 L294.0,78.1 L298.9,73.1 L303.8,68.6 L308.6,64.4 L313.5,60.7 L318.4,57.4 L323.2,54.5 L328.1,52.0 L333.0,49.9 L337.9,48.0 L342.8,46.5 L347.6,45.2 L352.5,44.1 L357.4,43.2 L362.2,42.5 L367.1,41.9 L372.0,41.5 L376.9,41.1 L381.8,40.8 L386.6,40.6 L391.5,40.5 L396.4,40.3 L401.2,40.2 L406.1,40.2 L411.0,40.1 L415.9,40.1 L420.8,40.1 L425.6,40.0 L430.5,40.0 L435.4,40.0 L440.2,40.0 L445.1,40.0 L450.0,40.0"/>
<path class="lw" d="M60.0,220.0 L64.9,220.0 L69.8,219.9 L74.6,219.9 L79.5,219.9 L84.4,219.9 L89.2,219.8 L94.1,219.8 L99.0,219.7 L103.9,219.6 L108.8,219.5 L113.6,219.3 L118.5,219.1 L123.4,218.9 L128.2,218.6 L133.1,218.2 L138.0,217.8 L142.9,217.3 L147.8,216.7 L152.6,215.9 L157.5,215.0 L162.4,214.0 L167.2,212.8 L172.1,211.4 L177.0,209.8 L181.9,208.0 L186.8,205.9 L191.6,203.6 L196.5,201.0 L201.4,198.1 L206.2,194.9 L211.1,191.4 L216.0,187.7 L220.9,183.6 L225.8,179.2 L230.6,174.6 L235.5,169.6 L240.4,164.5 L245.2,159.1 L250.1,153.5 L255.0,147.8 L259.9,141.9 L264.8,136.0 L269.6,130.0 L274.5,124.0 L279.4,118.1 L284.2,112.2 L289.1,106.5 L294.0,100.9 L298.9,95.5 L303.8,90.4 L308.6,85.4 L313.5,80.8 L318.4,76.4 L323.2,72.3 L328.1,68.6 L333.0,65.1 L337.9,61.9 L342.8,59.0 L347.6,56.4 L352.5,54.1 L357.4,52.0 L362.2,50.2 L367.1,48.6 L372.0,47.2 L376.9,46.0 L381.8,45.0 L386.6,44.1 L391.5,43.3 L396.4,42.7 L401.2,42.2 L406.1,41.8 L411.0,41.4 L415.9,41.1 L420.8,40.9 L425.6,40.7 L430.5,40.5 L435.4,40.4 L440.2,40.3 L445.1,40.2 L450.0,40.2"/>
<path class="ln" d="M288.3,84.5 V107.5"/>
<text class="s" x="280.3" y="76" text-anchor="end">max gap D ≈ 0.13</text>
<text class="s m" x="70" y="36">fraction ≤ x</text>
<text class="s m" x="255" y="256" text-anchor="middle">feature value x</text>
<text class="s m" x="330" y="172">train N(0, 1)</text>
<text class="s wa" x="330" y="190">prod N(0.3, 1.2)</text>
</svg>
<figcaption>The KS test measures the biggest vertical gap between the two cumulative curves.</figcaption>
</figure>

## Spatial Search — Finding Neighbors, and Knowing When to Stop

Back to recommendation engine. Truncated SVD gave each user short latent-factor vector. To find similar taste, measure distance between vectors. `scipy.spatial` gives tools.

```python
from scipy.spatial.distance import cosine, cdist

user_a = [0.8, 0.3, -0.1]  # latent factor representation
user_b = [0.7, 0.4, -0.2]

# Cosine distance (0 = identical direction, 1 = orthogonal)
dist = cosine(user_a, user_b)
similarity = 1 - dist
print(f"Similarity: {similarity:.4f}")
```

For nearest neighbors at scale, SciPy gives `KDTree`. It organizes points in tree structure, making search logarithmic instead of linear. Build tree once. Query many times.

```python
from scipy.spatial import KDTree

# 1000 users, each represented by 10 latent factors
user_vectors = np.random.randn(1000, 10)
tree = KDTree(user_vectors)

# Find 5 nearest neighbors for user 0
distances, indices = tree.query(user_vectors[0], k=5)
```

Works beautifully in low dimensions. Breakdown starts above about 20 dimensions — favorite interviewer probe. Reason: **curse of dimensionality**. In high-dimensional space, gap between nearest and farthest points shrinks, so tree cannot prune search effectively. It ends up checking nearly every point. No better than brute force.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Plot of nearest distance divided by farthest distance against dimension, for 1000 random points. It rises from about 0.02 at 2 dimensions to 0.40 at 20 and 0.87 at 768, so near and far points look alike and a KD tree cannot prune."><title>Plot of nearest distance divided by farthest distance against dimension, for 1000 random points. It rises from about 0.02 at 2 dimensions to 0.40 at 20 and 0.87 at 768, so near and far points look alike and a KD tree cannot prune.</title><desc>As dimensions grow, the nearest point is almost as far as the farthest, so the tree stops pruning.</desc>
<rect class="bxo" x="60" y="40" width="169.1" height="170"/>
<rect class="bxw" x="229.1" y="40" width="220.9" height="170"/>
<line class="ln" x1="60" y1="210" x2="450" y2="210"/>
<line class="ln" x1="60" y1="210" x2="60" y2="40"/>
<text class="s m" x="60" y="228" text-anchor="middle">1</text>
<text class="s m" x="190" y="228" text-anchor="middle">10</text>
<text class="s m" x="320" y="228" text-anchor="middle">100</text>
<text class="s m" x="450" y="228" text-anchor="middle">1000</text>
<text class="s m" x="54" y="214" text-anchor="end">0</text>
<text class="s m" x="54" y="129" text-anchor="end">0.5</text>
<text class="s m" x="54" y="44" text-anchor="end">1</text>
<path class="la" d="M99.1,207.4 L150.9,188.8 L190.0,169.0 L229.1,141.3 L268.3,118.4 L320.0,96.1 L382.0,74.8 L435.1,62.6"/>
<circle class="fa" cx="99.1" cy="207.4" r="3.5"/>
<circle class="fa" cx="150.9" cy="188.8" r="3.5"/>
<circle class="fa" cx="190" cy="169" r="3.5"/>
<circle class="fa" cx="229.1" cy="141.3" r="3.5"/>
<circle class="fa" cx="268.3" cy="118.4" r="3.5"/>
<circle class="fa" cx="320" cy="96.1" r="3.5"/>
<circle class="fa" cx="382" cy="74.8" r="3.5"/>
<circle class="fa" cx="435.1" cy="62.6" r="3.5"/>
<text class="s ok" x="68" y="60">KDTree OK</text>
<text class="s wa" x="237.1" y="200">near ≈ far: checks almost all</text>
<text class="s mono" x="429.1" y="104.6" text-anchor="end">768: 0.87</text>
<text class="s mono" x="235.1" y="161.3">20: 0.40</text>
<text class="s m" x="16" y="26">nearest / farthest distance</text>
<text class="s m" x="255" y="246" text-anchor="middle">dimensions (log scale)</text>
<text class="s m" x="16" y="264">1000 random normal points per test</text>
</svg>
<figcaption>As dimensions grow, the nearest point is almost as far as the farthest, so the tree stops pruning.</figcaption>
</figure>

For 10-dimensional latent factors from SVD, KDTree is fine. For 768-dimensional BERT embeddings, useless. Use FAISS (Facebook's approximate nearest neighbor library) or Annoy (Spotify's). They trade small accuracy loss for huge speed gains in high dimensions. Knowing this boundary — roughly 20 to 40 dimensions — marks practical experience.

## Signal Processing and the Rest of the Toolbox

SciPy has more modules than we covered. They deserve mention, but not all matter equally for ML.

`scipy.signal` matters most for audio ML and time-series work. Crown jewel: `fftconvolve`, which uses **convolution theorem**. Instead of sliding filter across signal in time domain (slow), it multiplies in frequency domain (fast). For signal length n and filter length m, naive convolution costs O(n·m). FFT convolution costs O(n·log n). On audio with millions of samples, difference is seconds versus hours.

```python
from scipy.signal import fftconvolve

# Apply a smoothing filter to a noisy signal
signal = np.random.randn(100000)  # noisy sensor data
kernel = np.ones(100) / 100       # moving average filter
smoothed = fftconvolve(signal, kernel, mode='same')
```

`scipy.interpolate` fills gaps in time series, useful when sensor data misses readings. Spline interpolation preserves smoothness, which matters when downstream model expects regularly spaced inputs. But large gaps are risky; method can hallucinate patterns. Small gaps in smooth signals: excellent. Large gaps: use ML-based imputation.

`scipy.integrate.quad` does numerical integration — computing area under curve. In ML, this appears when computing probabilities from custom density functions or manually computing AUC from probability density. Not daily tool. But when needed, writing your own numerical integrator is mistake because QUADPACK — another FORTRAN library underneath — already does it right.

## Where SciPy Stops

SciPy's FORTRAN heritage is biggest strength and clearest boundary. Everything runs on CPU, in one process, on data that fits in memory. Cases where you need something else:

**GPU computation:** Neural network training and large CUDA matrix operations need PyTorch, TensorFlow, or JAX. SciPy has no GPU support and never will. Design choice, not pending fix.

**High-dimensional nearest neighbors:** Above ~20 dimensions, `KDTree` collapses into brute force. Use FAISS, Annoy, or ScaNN.

**Distributed computation:** Matrices that do not fit on one machine need Dask, Spark, or Ray.

**Automatic differentiation:** SciPy optimizers need user-provided gradients or finite differences. For complex compute graphs with automatic gradients, use JAX or PyTorch.

Knowing these boundaries is not weakness. It is tool choice. Right tool drives screw.

## Recall
1. Which three arrays does CSR use, and what does each one hold?
2. When does a sparse matrix stop saving memory?
3. Why use `svds` (truncated SVD) and not a full SVD on a big sparse matrix?
4. What does L-BFGS-B keep in memory, and what does the "B" mean?
5. Why is `ttest_rel` the right test for comparing two models on the same CV folds?
6. Why does `KDTree` fail above about 20 dimensions?
7. Name the four cases where you need a tool other than SciPy.

<details><summary>Answers</summary>

1. `data` (the non-zero values, row by row), `indices` (the column of each value), `indptr` (where each row starts inside `data`).
2. If data is less than about 50% sparse, the overhead of the three arrays can cost more than a dense array. Sparse pays off above 90% sparsity and is essential above 99%.
3. Full SVD is too expensive. The top 20 or 50 factors capture most of the signal; `svds` computes only the top k with ARPACK and works directly on the sparse matrix.
4. Only the last 3 to 20 gradient updates, to rebuild a Hessian approximation on the fly. "B" means it can enforce parameter bounds.
5. The folds are the same for both models, so the measurements are paired. `ttest_ind` (independent) is the wrong test.
6. Curse of dimensionality: the gap between nearest and farthest points shrinks, so the tree cannot prune and checks nearly every point.
7. GPU computation, high-dimensional nearest neighbors, distributed computation, automatic differentiation.

</details>

## Related on BackpropBytes
- [SciPy](../learn/29-scipy.html)
- [060 — Sparse Matrices — When Your Data is Mostly Nothing](../topics/060-sparse-matrices-when-your-data-is-mostly-nothing.html)
- [137 — Inside CSR — How Three Arrays Replace a Giant Matrix](../topics/137-inside-csr-how-three-arrays-replace-a-giant-matrix.html)
- [138 — Truncated SVD — Extracting Signal from Sparse Chaos](../topics/138-truncated-svd-extracting-signal-from-sparse-chaos.html)
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [141 — Spatial Search — Finding Neighbors, and Knowing When to Stop](../topics/141-spatial-search-finding-neighbors-and-knowing-when-to-stop.html)

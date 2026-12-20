# 059 — Standing on FORTRAN Shoulders

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`A @ B`, `np.linalg.solve`, `scipy.optimize.minimize` and most of the numerical Python
stack eventually call BLAS and LAPACK: two libraries whose reference implementations
are written in Fortran, whose interfaces are Fortran calling conventions, and whose
data layout is Fortran's column-major order. This note follows that stack down from
the Python line to the CPU, and back up. Fortran is not a museum piece here; it is
the contract every fast numerical library still implements.

---

## Deep reads

### Source 1: Netlib BLAS
**URL:** https://netlib.org/blas/

- "The BLAS (Basic Linear Algebra Subprograms) are routines that provide standard building blocks for performing basic vector and matrix operations."
- "The Level 1 BLAS perform scalar, vector and vector-vector operations, the Level 2 BLAS perform matrix-vector operations, and the Level 3 BLAS perform matrix-matrix operations."
- "Because the BLAS are efficient, portable, and widely available, they are commonly used in the development of high quality linear algebra software, LAPACK for example."
- [checked]

### Source 2: Netlib LAPACK
**URL:** https://netlib.org/lapack/

- "LAPACK is written in Fortran 90 and provides routines for solving systems of simultaneous linear equations, least-squares solutions of linear systems of equations, eigenvalue problems, and singular value problems."
- It also provides LU, Cholesky, QR, SVD and Schur factorizations, condition estimation, and handles dense and banded matrices, but not general sparse matrices.
- The original goal was to make the EISPACK and LINPACK libraries run efficiently on shared-memory vector and parallel machines.
- [checked]

### Source 3: LAPACK Users' Guide — naming scheme
**URL:** https://netlib.org/lapack/lug/node24.html

- Every routine is `XYYZZZ`: `X` is the type (`S` real, `D` double, `C` complex, `Z` double complex), `YY` the matrix type (`GE` general, `TR` triangular, `PO` positive definite, `SY` symmetric), `ZZZ` the operation (`SV` solve, `MM` matrix multiply, `RF` factorization).
- `xGESV` is the generic name for `SGESV`, `DGESV`, `CGESV`, `ZGESV`.
- [checked]

### Source 4: LAPACK Users' Guide — array arguments and storage
**URL:** https://netlib.org/lapack/lug/node116.html
**URL:** https://netlib.org/lapack/lug/node121.html

- "Each two-dimensional array argument is immediately followed in the argument list by its leading dimension, whose name has the form LD<array-name>."
- For `A` of size `M` by `N`: `LDA >= max(1,M)`.
- Matrices are stored conventionally (`A(i,j)` in `A(i,j)`), plus packed, band and tridiagonal schemes. The schemes are compatible with LINPACK and the BLAS.
- [checked]

### Source 5: GNU Fortran naming and argument passing
**URL:** https://gcc.gnu.org/onlinedocs/gfortran/Naming-conventions.html
**URL:** https://gcc.gnu.org/onlinedocs/gfortran/Argument-passing-conventions.html

- "By default, the procedure name is the lowercased Fortran name with an appended underscore (`_`)."
- "Arguments are passed according to the platform ABI." Most arguments are passed by reference: a pointer to the data.
- A hidden result argument is used when a function result is an array or `CHARACTER`; `CHARACTER` arguments also carry hidden length arguments.
- [checked]

### Source 6: NumPy internals, build and linalg docs
**URL:** https://numpy.org/doc/stable/dev/internals.html
**URL:** https://numpy.org/doc/stable/building/blas_lapack.html
**URL:** https://numpy.org/doc/stable/reference/routines.linalg.html
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.dot.html

- An ndarray is a strided view: shape, strides, dtype and a data pointer. C and Fortran order are the same buffer read with different strides.
- NumPy is built against BLAS and LAPACK; wheels bundle `scipy-openblas`.
- The `linalg` routines rely on BLAS and LAPACK; `numpy.dot` "uses an optimized BLAS library when possible".
- [checked]

### Source 7: SciPy linalg, blas and lapack wrappers
**URL:** https://docs.scipy.org/doc/scipy/reference/linalg.html
**URL:** https://docs.scipy.org/doc/scipy/reference/linalg.blas.html
**URL:** https://docs.scipy.org/doc/scipy/reference/linalg.lapack.html

- `scipy.linalg` is a "broader set of linear algebra routines" on top of BLAS/LAPACK.
- `scipy.linalg.blas` and `scipy.linalg.lapack` are low-level wrappers, one function per routine (`dgemm`, `dgemv`, `daxpy`, `ddot`, `dgesv`, `dgetrf`, ...), generated from the Fortran sources.
- [checked]

### Source 8: f2py
**URL:** https://numpy.org/doc/stable/f2py/

- f2py is the Fortran to Python interface generator shipped with NumPy. It wraps Fortran (and C) code so Python can call it, handling argument types, array contiguity and return values.
- [checked]

### Source 9: Wikipedia — Fortran, BLAS, OpenBLAS
**URL:** https://en.wikipedia.org/wiki/Fortran
**URL:** https://en.wikipedia.org/wiki/Basic_Linear_Algebra_Subprograms
**URL:** https://en.wikipedia.org/wiki/OpenBLAS

- FORTRAN was proposed by John Backus in late 1953, documented in 1956, and its first compiler was delivered in April 1957 for the IBM 704.
- BLAS Level 1 was published in 1979; Levels 2 and 3 followed in the 1980s and 1990.
- GotoBLAS was written by Kazushige Goto at TACC; by 2003 it was used on seven of the world's ten fastest supercomputers. OpenBLAS is its fork, released in 2011.
- [checked]

---

## The stack in one picture

One line of Python sits on four layers, each written in a different language and
each keeping the same contract.

<figure class="dg">
<svg viewBox="0 0 480 336" role="img" aria-label="Five layers from top to bottom: Python matmul, NumPy or SciPy C code, the Fortran BLAS and LAPACK interface, an OpenBLAS kernel, and the CPU with SIMD units and caches. Each layer calls the one below.">
<defs><marker id="p59s1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Who runs A @ B</text>
<rect class="bxa" x="90" y="40" width="300" height="40" rx="6"/>
<text x="240" y="65" text-anchor="middle">Python:  C = A @ B</text>
<path class="ln" d="M240,80 V100" marker-end="url(#p59s1)"/>
<rect class="bx" x="90" y="104" width="300" height="44" rx="6"/>
<text class="s" x="240" y="122" text-anchor="middle">NumPy / SciPy C code</text>
<text class="s m" x="240" y="138" text-anchor="middle">shape, dtype, strides, copies</text>
<path class="ln" d="M240,148 V168" marker-end="url(#p59s1)"/>
<rect class="bxa" x="90" y="172" width="300" height="44" rx="6"/>
<text x="240" y="190" text-anchor="middle">BLAS / LAPACK</text>
<text class="s m" x="240" y="206" text-anchor="middle">Fortran interface: dgemm, dgesv</text>
<path class="ln" d="M240,216 V236" marker-end="url(#p59s1)"/>
<rect class="bx" x="90" y="240" width="300" height="44" rx="6"/>
<text class="s" x="240" y="258" text-anchor="middle">OpenBLAS kernel</text>
<text class="s m" x="240" y="274" text-anchor="middle">packing, blocking, micro-kernel</text>
<path class="ln" d="M240,284 V304" marker-end="url(#p59s1)"/>
<rect class="bxo" x="90" y="308" width="300" height="24" rx="6"/>
<text class="s" x="240" y="324" text-anchor="middle">CPU: SIMD FMA, L1/L2/L3 caches</text>
</svg>
<figcaption>Each layer is a different language, and each one calls the next through the same old Fortran-shaped door.</figcaption>
</figure>

## Fortran is the substrate

Fortran (Formula Translation) is the oldest high-level language still in wide use.
It was designed for arithmetic on arrays, and it kept that focus while general-purpose
languages moved on. That focus shows in three places that matter to us:

- **Arrays are first-class.** A function can take a whole array, slice it, and do
  whole-array arithmetic (`A = B + C`) without a loop.
- **Column-major layout.** The first index varies fastest in memory, which is exactly
  what the BLAS algorithms were written around.
- **A stable, simple ABI.** A Fortran subroutine is just a symbol with a trailing
  underscore and a list of pointers. Any language can call it, and most do.

The reference BLAS is still Fortran 77: fixed-form source, six-character names,
`DO 10 I = 1, N` loops. LAPACK started as Fortran 77 and is now Fortran 90.
Performance libraries rewrite the hot kernels in C and assembly, but they keep the
Fortran interface, because that is what everything else calls.

## Column-major: the first index moves fastest

In Fortran, `A(i,j)` is stored at position `i + (j-1)*LDA` (1-based): column `j` is a
contiguous run, and moving to the next column jumps `LDA` elements. A 2 by 3 matrix
is therefore laid out as `a00, a10, a01, a11, a02, a12`.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="A 2 by 3 matrix with entries a00 a01 a02 in row 0 and a10 a11 a12 in row 1. In C order the memory strip reads a00 a01 a02 a10 a11 a12 with strides 24 and 8. In Fortran order it reads a00 a10 a01 a11 a02 a12 with strides 8 and 16.">
<text class="h" x="20" y="24">Same matrix, two memories</text>
<text class="s m" x="20" y="48">logical A[i][j], 2 × 3, float64</text>
<rect class="bx" x="20" y="56" width="40" height="30"/>
<text class="s mono" x="40" y="75" text-anchor="middle">a00</text>
<rect class="bx" x="60" y="56" width="40" height="30"/>
<text class="s mono" x="80" y="75" text-anchor="middle">a01</text>
<rect class="bx" x="100" y="56" width="40" height="30"/>
<text class="s mono" x="120" y="75" text-anchor="middle">a02</text>
<rect class="bx" x="20" y="86" width="40" height="30"/>
<text class="s mono" x="40" y="105" text-anchor="middle">a10</text>
<rect class="bx" x="60" y="86" width="40" height="30"/>
<text class="s mono" x="80" y="105" text-anchor="middle">a11</text>
<rect class="bx" x="100" y="86" width="40" height="30"/>
<text class="s mono" x="120" y="105" text-anchor="middle">a12</text>
<text class="s m" x="20" y="146">C order (row-major):</text>
<rect class="bx" x="20" y="154" width="40" height="30"/>
<text class="s mono" x="40" y="173" text-anchor="middle">a00</text>
<rect class="bx" x="60" y="154" width="40" height="30"/>
<text class="s mono" x="80" y="173" text-anchor="middle">a01</text>
<rect class="bx" x="100" y="154" width="40" height="30"/>
<text class="s mono" x="120" y="173" text-anchor="middle">a02</text>
<rect class="bx" x="140" y="154" width="40" height="30"/>
<text class="s mono" x="160" y="173" text-anchor="middle">a10</text>
<rect class="bx" x="180" y="154" width="40" height="30"/>
<text class="s mono" x="200" y="173" text-anchor="middle">a11</text>
<rect class="bx" x="220" y="154" width="40" height="30"/>
<text class="s mono" x="240" y="173" text-anchor="middle">a12</text>
<text class="s mono m" x="278" y="173">strides (24, 8)</text>
<text class="s m" x="20" y="216">Fortran order (column-major):</text>
<rect class="bxa" x="20" y="224" width="40" height="30"/>
<text class="s mono" x="40" y="243" text-anchor="middle">a00</text>
<rect class="bxa" x="60" y="224" width="40" height="30"/>
<text class="s mono" x="80" y="243" text-anchor="middle">a10</text>
<rect class="bxa" x="100" y="224" width="40" height="30"/>
<text class="s mono" x="120" y="243" text-anchor="middle">a01</text>
<rect class="bxa" x="140" y="224" width="40" height="30"/>
<text class="s mono" x="160" y="243" text-anchor="middle">a11</text>
<rect class="bxa" x="180" y="224" width="40" height="30"/>
<text class="s mono" x="200" y="243" text-anchor="middle">a02</text>
<rect class="bxa" x="220" y="224" width="40" height="30"/>
<text class="s mono" x="240" y="243" text-anchor="middle">a12</text>
<text class="s mono m" x="278" y="243">strides (8, 16)</text>
<text class="s m" x="20" y="282">In Fortran the first index moves fastest; in C the last one does.</text>
</svg>
<figcaption>The bytes are the same six numbers. Only the order in the strip changes, and that order is all a stride is.</figcaption>
</figure>

NumPy exposes this directly through strides, in bytes:

```python
import numpy as np
A = np.arange(6.).reshape(2, 3)
A.strides                          # (24, 8): row step 24 B, column step 8 B
F = np.asfortranarray(A)
F.strides                          # (8, 16)
np.shares_memory(A, F)              # False: it copied
A.T.strides                        # (8, 24), shares memory with A
A.T.flags["F_CONTIGUOUS"]           # True: a transposed C array is Fortran order
```

A view can be Fortran-contiguous for free: `A.T` does not move a byte, it swaps the
shape and the strides. That is why the BLAS wrappers love transposed views
(`dgemm(..., trans_a=1)`), and why "is it contiguous?" is a question about strides,
not about who owns the memory.

## Three levels of BLAS

BLAS was split into levels by what the operation does to memory. The split is the
whole reason fast linear algebra works.

<figure class="dg">
<svg viewBox="0 0 480 258" role="img" aria-label="Three rows for BLAS levels. Level 1, y = alpha x + y, does 2n flops on 3n words, about 0.7 flop per word. Level 2, y = alpha A x + beta y, does 2n squared flops on n squared words, 2 per word. Level 3, C = alpha A B + beta C, does 2n cubed flops on 3n squared words, growing with n.">
<text class="h" x="20" y="24">Arithmetic intensity: flops per word moved</text>
<text class="l" x="20" y="70">Level 1</text>
<text class="s mono m" x="20" y="90">y = αx + y</text>
<text class="s m" x="150" y="58">2n flops, 3n words</text>
<rect class="bx" x="150" y="66" width="30" height="18"/>
<text class="s" x="190" y="80">≈ 0.7 per word</text>
<text class="l" x="20" y="140">Level 2</text>
<text class="s mono m" x="20" y="160">y = αAx + βy</text>
<text class="s m" x="150" y="128">2n² flops, n² words</text>
<rect class="bx" x="150" y="136" width="110" height="18"/>
<text class="s" x="270" y="150">2 per word</text>
<text class="l" x="20" y="210">Level 3</text>
<text class="s mono m" x="20" y="230">C = αAB + βC</text>
<text class="s m" x="150" y="198">2n³ flops, 3n² words</text>
<rect class="bxo" x="150" y="206" width="300" height="18"/>
<text class="s ok" x="150" y="248">≈ (2/3)n per word: grows with n</text>
</svg>
<figcaption>Level 3 does n times more arithmetic per word than Level 2, so a big matrix product can keep the CPU busy while memory barely moves.</figcaption>
</figure>

| Level | Example | Flops | Words moved | Flops per word |
|---|---|---|---|---|
| 1 | `y = αx + y` (`daxpy`) | `2n` | `≈ 3n` | `≈ 0.7` |
| 2 | `y = αAx + βy` (`dgemv`) | `2n²` | `≈ n²` | `2` |
| 3 | `C = αAB + βC` (`dgemm`) | `2n³` | `≈ 3n²` | `≈ (2/3)n` |

Level 1 is memory-bound: for every number you load you do one multiply and one add.
Level 2 is better but still streams a matrix for `n` operations per element.
Level 3 does `n` operations per element loaded, so for large `n` the arithmetic units,
not memory, are the limit. LAPACK is designed around Level 3 for exactly this reason:
factorizations are expressed as sequences of `gemm`-like updates on blocks.

## gemm: blocking keeps the CPU fed

A naive `C = A @ B` for `n = 1000` does `2n³ = 2·10⁹` flops but touches `3n² = 3·10⁶`
words. If the whole thing ran in one pass, every element of `A` and `B` would be read
once per output element. Blocking fixes that: cut `C` into tiles, and for each tile
stream a panel of `A` and a panel of `B` that fit in cache.

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="A is a tall panel on the left with a highlighted block, B is a wide panel on top with a highlighted block, and C is a square on the right with a small tile highlighted. Dashed arrows show the A block and B block feeding the C tile. Three loops surround the micro-kernel: kc, nc, mc.">
<defs><marker id="p59s4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Tile C, stream A and B</text>
<rect class="bx" x="120" y="44" width="200" height="36"/>
<rect class="bxa" x="180" y="44" width="36" height="36"/>
<text class="s m" x="128" y="68">B</text>
<text class="s m" x="330" y="60">B panel</text>
<text class="s m" x="330" y="74">kc × nc, lives in L3</text>
<rect class="bx" x="30" y="104" width="36" height="156"/>
<rect class="bxa" x="30" y="144" width="36" height="36"/>
<text class="s m" x="46" y="128" text-anchor="middle">A</text>
<text class="s m" x="76" y="158">A panel</text>
<text class="s m" x="76" y="172">mc × kc, lives in L2</text>
<rect class="bx" x="300" y="104" width="160" height="160"/>
<rect class="bxo" x="340" y="150" width="44" height="44"/>
<text class="s m" x="380" y="132">C tile</text>
<text class="s m" x="380" y="146">mc × nc, registers + L1</text>
<path class="la dash" d="M216,80 V92 H362 V148" marker-end="url(#p59s4)"/>
<path class="la dash" d="M48,260 V280 H362 V196" marker-end="url(#p59s4)"/>
<text class="s mono m" x="20" y="300">for kc: for nc: for mc: micro-kernel</text>
</svg>
<figcaption>The outer loops choose a panel of B, then a panel of A, then a tile of C. The micro-kernel does rank-1 updates on registers, so each loaded number is reused many times.</figcaption>
</figure>

OpenBLAS (a fork of GotoBLAS) is built around this shape: pack `A` and `B` into
contiguous panels so the kernel sees unit stride, keep the `B` panel in L3, the `A`
block in L2, and the `C` tile in registers and L1. The kernel is written in assembly
for each CPU generation; `DYNAMIC_ARCH` ships many kernels in one binary and picks
one at load time.

The layout of the input matters, because packing is extra memory traffic. Measured
on this machine with `scipy.linalg.blas.dgemm`, `n = 1000`:

| Inputs | Time | GFLOP/s |
|---|---|---|
| both C order | 28.0 ms | 71 |
| both Fortran order | 3.8 ms | 523 |
| A C, B Fortran | 6.8 ms | 294 |
| A Fortran, B C | 6.4 ms | 313 |

Same routine, same numbers, about 7× apart. The C-order call still gives the right
answer; it just pays to copy the operands into Fortran order first. (Absolute rates
vary by CPU and thread count; the ratio is the point.)

## LAPACK: names that tell you what the routine does

LAPACK is the layer that knows mathematics, not just loops: solve, factor, invert,
eigenvalues, SVD, least squares. Every name is a code:

| Letter | Meaning | Examples |
|---|---|---|
| `X` | precision and type | `s` real, `d` double, `c` complex, `z` double complex |
| `YY` | matrix type | `ge` general, `tr` triangular, `po` positive definite, `sy` symmetric |
| `ZZZ` | operation | `sv` solve, `mm` multiply, `rf` factorize, `trf` triangular factorize |

So `dgesv` = double precision, general matrix, solve. Internally it calls
`dgetrf` (LU with partial pivoting) and then `dgetrs` (triangular solves), which in
turn call `dgemm`, `dtrsm` and friends. The `info` return value is the Fortran-style
error report: `0` means success, `-i` means argument `i` was bad, `+i` means `U(i,i)`
was exactly zero (singular).

```python
import numpy as np
from scipy.linalg.blas import dgemm
from scipy.linalg.lapack import dgesv

rng = np.random.default_rng(0)
A, B = rng.random((4, 5)), rng.random((5, 3))
C = dgemm(1.0, A, B)                 # the BLAS gemm: C = 1.0 * A @ B + 0.0 * C
M, b = rng.random((5, 5)), rng.random(5)
lu, piv, x, info = dgesv(M, b)       # LAPACK: solve M x = b
print(np.allclose(C, A @ B), info, np.linalg.norm(M @ x - b))
# True 0 1.1102230246251565e-16
```

The `dgemm` wrapper also accepts views. `A` is `(6, 4)` and `B` is `(6, 5)` here, so
`A.T` is `(4, 6)` and the product is `(4, 5)`:

```python
A, B = rng.random((6, 4)), rng.random((6, 5))
C = dgemm(1.0, A.T, B)              # (4, 6) @ (6, 5)
C.shape, np.allclose(C, A.T @ B), C.flags["F_CONTIGUOUS"]
# ((4, 5), True, True)
```

Note the output flag: BLAS writes Fortran order, so the result comes back
F-contiguous even when the inputs were not.

## Crossing the border: f2py and the ABI

Python cannot call a Fortran symbol directly, so f2py generates a C wrapper. The
wrapper is where all the annoying details live.

<figure class="dg">
<svg viewBox="0 0 520 330" role="img" aria-label="A Python call dgemm of 1.0, A, B goes down to an f2py wrapper that checks dtype and shape, copies to Fortran order if needed and passes addresses. Below it the Fortran symbol scipy_dgemm_ is called with pointers to transa, transb, m, n, k, alpha, the arrays and their leading dimensions, beta, c and ldc. Finally the Fortran dgemm computes C = alpha A B + beta C.">
<defs><marker id="p59s5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Crossing into Fortran</text>
<rect class="bxa" x="20" y="40" width="480" height="36" rx="6"/>
<text class="mono" x="260" y="63" text-anchor="middle">dgemm(1.0, A, B)   # Python</text>
<path class="ln" d="M260,76 V92" marker-end="url(#p59s5)"/>
<rect class="bx" x="20" y="96" width="480" height="72" rx="6"/>
<text class="s" x="36" y="118">f2py wrapper (generated C):</text>
<text class="s m" x="36" y="136">check dtype and shape · copy to Fortran order if needed</text>
<text class="s m" x="36" y="154">pass addresses, never values</text>
<path class="ln" d="M260,168 V184" marker-end="url(#p59s5)"/>
<rect class="bxa" x="20" y="188" width="480" height="70" rx="6"/>
<text class="s mono" x="36" y="210">scipy_dgemm_(&amp;ta, &amp;tb, &amp;m, &amp;n, &amp;k,</text>
<text class="s mono" x="36" y="228">&amp;alpha, a, &amp;lda, b, &amp;ldb, &amp;beta, c, &amp;ldc)</text>
<text class="s m" x="36" y="248">every scalar is a pointer; CHARACTER args also get hidden lengths</text>
<path class="ln" d="M260,258 V274" marker-end="url(#p59s5)"/>
<rect class="bxo" x="20" y="278" width="480" height="36" rx="6"/>
<text class="s" x="260" y="301" text-anchor="middle">Fortran dgemm: C = αAB + βC</text>
</svg>
<figcaption>Values go down as pointers. The array address plus the leading dimension is enough for Fortran to index A(i,j) itself.</figcaption>
</figure>

The details that bite:

- **Everything is a pointer.** `m`, `n`, `k`, `alpha`, `lda` are all passed by address.
  A C prototype is `void dgemm_(char*, char*, int*, int*, int*, double*, double*, int*, ...)`.
- **The trailing underscore.** The Fortran symbol is `dgemm_`; the wrapper in SciPy is
  `scipy_dgemm_` because the bundled OpenBLAS is built with a `scipy_` prefix so it
  cannot clash with another BLAS in the same process. `nm -D` on `scipy.linalg._fblas`
  shows `scipy_dgemm_`, `scipy_sgemm_`, `scipy_cgemm_`, `scipy_zgemm_`, `scipy_dgesv_`,
  `scipy_dgetrf_`, `scipy_ddot_`, `scipy_daxpy_`. NumPy's own binary shows CBLAS names
  such as `scipy_cblas_dgemm64_`.
- **Leading dimensions.** `lda` is the declared row count of the array, not the
  mathematical row count. If `A` is a `100 × 100` submatrix of a `1000 × 1000`
  Fortran array, you pass `lda = 1000` and no copy is made. That is what `lda` is for.
- **Hidden lengths.** Fortran `CHARACTER` arguments carry their length as extra
  trailing arguments, which is why C prototypes for Fortran string functions look
  strange.
- **Shape checks happen in the wrapper.** Give `dgemm` an inner dimension that does
  not match and f2py stops you before Fortran runs:
  `_fblas.error: (trans_b?kb==k:ldb==k) failed for hidden n: dgemm:n=5`.

## What is fast, and what is not

BLAS only speaks four types: `s`, `d`, `c`, `z` (single, double, complex, double
complex). Anything else falls back to NumPy's own loops. Measured, `n = 1000`:

| dtype | Time | GFLOP/s |
|---|---|---|
| float64 | 5.6 ms | 360 |
| int64 | 426 ms | 4.7 |

About 77× slower for integers: the integer product never reaches the tuned kernel.
The same fallback explains why a Python loop loses so badly even at small sizes:

| n | `A @ B` | Python loop | Speed-up |
|---|---|---|---|
| 2 | 0.58 µs | 3.3 µs | 6× |
| 8 | 0.59 µs | 46 µs | 79× |
| 32 | 1.9 µs | 734 µs | 392× |
| 60 | 10 µs | 5.2 ms | 519× |

At `n = 2` the BLAS path is still 6× faster; the crossover where a loop wins is
below any size you would write by hand. The loop number is a Python-level loop over
rows and columns; a compiled Fortran loop would be much closer to BLAS, which is the
whole point.

Copies are also visible. `np.asfortranarray` on a `4000 × 4000` float64 matrix
(128 MB) takes about 29 ms: you are paying memory bandwidth to change the order.
`A.T` takes about 0.13 µs because it only swaps strides. Choose the copy only when
the BLAS call will amortize it.

## Pitfalls

- **Passing C-order arrays to a raw BLAS pointer.** The wrapper copies (slow but
  correct) or, if you call through `ctypes`, reads the wrong elements with the wrong
  `lda` (fast and wrong). Use the wrapper, or convert explicitly.
- **Assuming BLAS handles your dtype.** int, float16 and bool drop off the BLAS path.
  Cast to float64 or float32 first if speed matters.
- **Confusing `A.T` with `A.T.copy()`.** A transposed view is free and Fortran-order,
  but writing to it writes to `A` with reversed meaning.
- **Non-contiguous slices.** `A[::2, ::2]` has strides `(48, 16)` and is neither C nor
  Fortran contiguous; BLAS will copy it.
- **Overwriting inputs.** `dgesv` overwrites `M` with its LU factors, and `dgemm` can
  reuse `C` when told to. Read the `overwrite_*` flags before relying on your arrays
  afterwards.
- **Thread oversubscription.** Several BLAS threads inside several Python processes
  fight for the same cores. Set `OPENBLAS_NUM_THREADS` deliberately.
- **Mixing 32-bit and 64-bit integer builds.** OpenBLAS can be built with 64-bit
  integers (`USE64BITINT`, as in the wheel here); a library built the other way has a
  different ABI and can crash instead of complaining.
- **1-based error indices.** `info = -5` from LAPACK refers to the fifth Fortran
  argument, not the fifth Python argument of the wrapper.

## Why Fortran survives

<figure class="dg">
<svg viewBox="0 0 520 208" role="img" aria-label="A timeline from 1957 to 2011: Fortran compiler 1957, BLAS Level 1 1979, Level 2 1988, Level 3 with gemm 1990, LAPACK 1992, GotoBLAS in the 2000s, OpenBLAS 2011.">
<text class="h" x="20" y="24">One stack, seventy years</text>
<path class="gr" d="M20,112 H500"/>
<circle class="fa" cx="50" cy="112" r="4"/>
<circle class="fa" cx="122" cy="112" r="4"/>
<circle class="fa" cx="194" cy="112" r="4"/>
<circle class="fa" cx="266" cy="112" r="4"/>
<circle class="fa" cx="338" cy="112" r="4"/>
<circle class="fa" cx="410" cy="112" r="4"/>
<circle class="fa" cx="482" cy="112" r="4"/>
<text class="s mono" x="50" y="98" text-anchor="middle">1957</text>
<text class="s mono" x="122" y="98" text-anchor="middle">1979</text>
<text class="s mono" x="194" y="98" text-anchor="middle">1988</text>
<text class="s mono" x="266" y="98" text-anchor="middle">1990</text>
<text class="s mono" x="338" y="98" text-anchor="middle">1992</text>
<text class="s mono" x="410" y="98" text-anchor="middle">2000s</text>
<text class="s mono" x="482" y="98" text-anchor="middle">2011</text>
<text class="s" x="50" y="132" text-anchor="middle">Fortran</text>
<text class="s" x="50" y="146" text-anchor="middle">compiler</text>
<text class="s" x="122" y="132" text-anchor="middle">BLAS 1</text>
<text class="s" x="194" y="132" text-anchor="middle">BLAS 2</text>
<text class="s" x="266" y="132" text-anchor="middle">BLAS 3</text>
<text class="s" x="338" y="132" text-anchor="middle">LAPACK</text>
<text class="s" x="410" y="132" text-anchor="middle">GotoBLAS</text>
<text class="s" x="482" y="132" text-anchor="middle">OpenBLAS</text>
<text class="s m" x="20" y="182">The interface has not changed; the kernels under it have been rewritten for every CPU since.</text>
</svg>
<figcaption>Fortran's arrays and the BLAS contract outlived every machine they were written for.</figcaption>
</figure>

- **The language fits the problem.** Multidimensional arrays, whole-array operations,
  assumed-shape arguments and no pointer aliasing by default give the compiler room
  to vectorize. gfortran, ifx and nvfortran all generate good numeric code.
- **The ecosystem is the moat.** Every vendor ships a BLAS/LAPACK: OpenBLAS, Intel
  MKL, Apple Accelerate, AMD AOCL. They are drop-in because the interface is fixed.
- **The alternatives implement the same interface.** Eigen, BLIS and friends are
  excellent C/C++ libraries, but they still expose a Fortran-compatible layer so the
  rest of the world can call them.
- **Modern Fortran is not fixed-form Fortran.** Free-form source, modules,
  `do concurrent`, coarrays. You rarely write it by hand; you call it, and it is
  still the cheapest way to get a correct, fast inner loop.

## Recall

1. In a Fortran 2 × 3 array `A(1:2, 1:3)`, which element is next in memory after `A(1,1)`?
2. Why is Level 3 BLAS so much faster than Level 2 for large matrices?
3. What does the trailing underscore in `dgemm_` mean?
4. Why is an int64 matrix product about 77× slower than float64 here?
5. What does `lda` let a caller do without copying?

<details><summary>Answers</summary>

1. `A(2,1)`: the first index varies fastest, so the next element is the next row of the same column.
2. It does `n` times more arithmetic per loaded word (`2n³` flops on `3n²` words), so the CPU, not memory, is the limit and blocking pays off.
3. It is the gfortran/Unix naming convention for a Fortran symbol: lowercase name plus one underscore.
4. BLAS has only `s`, `d`, `c`, `z` kernels; int64 falls back to NumPy's generic loops.
5. Pass a submatrix of a larger Fortran array: the address of the first element plus `lda` equal to the parent's row count.

</details>

## Key facts

- Fortran is column-major: the first index moves fastest; NumPy's default is the opposite, and `order='F'` / `np.asfortranarray` switch it (a copy).
- BLAS Level 1 (1979) is vector-vector, Level 2 matrix-vector, Level 3 (1990) matrix-matrix; arithmetic intensity grows from `0.7` to `(2/3)n`, which is why LAPACK is built on Level 3.
- `dgemm` on Fortran-order inputs was 3.8 ms vs 28 ms on C-order inputs at `n = 1000` (about 7×), because packing dominates.
- BLAS only speaks `s`, `d`, `c`, `z`; int64 matmul was 77× slower than float64.
- Fortran symbols are lowercase with a trailing underscore (`dgemm_`); scalars are passed by address; `lda` is the parent array's row count.
- LAPACK names encode type, matrix type and operation (`dgesv` = double, general, solve), and `info` is its error report.
- The whole fast-numerics world sits on a Fortran interface from the 1970s, reimplemented for every CPU since.

## Next targets

- 060: Sparse Matrices — When Your Data is Mostly Nothing
- 061: Optimization — Navigating a Landscape Blindfolded
- 062: Statistical Testing — Is Your Model Improvement Real?
- 063: Spatial Search — Finding Neighbors
- 064: Signal Processing — the Toolbox, and Where SciPy Stops

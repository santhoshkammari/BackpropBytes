# 058 — Interview Gotchas

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The handful of NumPy and numerical-linear-algebra traps that show up in interviews again and again: the four different products, inverting instead of solving, squaring the condition number with normal equations, `(n,)` versus `(n, 1)` broadcasting, views versus copies, integer overflow, float accumulation, and library defaults that quietly mean something else.

Every snippet below was run on Python 3.11 with NumPy 2.3.5 and SciPy 1.17.1. The outputs are real, not reconstructed.

---

## 1. Four products, four answers

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
A * B   # element-wise
A @ B   # matrix product
```

```
A * B =
 [[ 5 12]
 [21 32]]
A @ B =
 [[19 22]
 [43 50]]
```

- `*` is `np.multiply`: element-wise, shapes must broadcast.
- `@` is `np.matmul`: the matrix product, row times column.
- `np.dot` is a third thing. For 2-D it agrees with `matmul`, but for stacks it does not contract the same axes:

```python
a = np.ones((9, 5, 7, 4))
c = np.ones((9, 5, 4, 3))
np.dot(a, c).shape     # (9, 5, 7, 9, 5, 3)
np.matmul(a, c).shape  # (9, 5, 7, 3)
```

`np.dot` contracts the last axis of `a` with the second-to-last of `c`; `matmul` treats the last two axes as matrices and broadcasts the rest of the shape. For a batch of matrices, `matmul` is almost always what you meant.

<figure class="dg">
<svg viewBox="0 0 380 232" role="img" aria-label="The same matrices A equals one, two, three, four and B equals five, six, seven, eight under two operators. A star B multiplies element-wise and gives five, twelve, twenty-one, thirty-two. A at B is the matrix product and gives nineteen, twenty-two, forty-three, fifty.">
<text class="h" x="20" y="22">Same A and B, two operators</text>
<text class="s mono" x="20" y="46">A * B</text><text class="s m" x="72" y="46">element-wise</text>
<rect class="bx" x="20" y="56" width="30" height="30"/><text class="s mono" x="35" y="76" text-anchor="middle">1</text>
<rect class="bx" x="50" y="56" width="30" height="30"/><text class="s mono" x="65" y="76" text-anchor="middle">2</text>
<rect class="bx" x="20" y="86" width="30" height="30"/><text class="s mono" x="35" y="106" text-anchor="middle">3</text>
<rect class="bx" x="50" y="86" width="30" height="30"/><text class="s mono" x="65" y="106" text-anchor="middle">4</text>
<text x="96" y="96" text-anchor="middle">*</text>
<rect class="bx" x="112" y="56" width="30" height="30"/><text class="s mono" x="127" y="76" text-anchor="middle">5</text>
<rect class="bx" x="142" y="56" width="30" height="30"/><text class="s mono" x="157" y="76" text-anchor="middle">6</text>
<rect class="bx" x="112" y="86" width="30" height="30"/><text class="s mono" x="127" y="106" text-anchor="middle">7</text>
<rect class="bx" x="142" y="86" width="30" height="30"/><text class="s mono" x="157" y="106" text-anchor="middle">8</text>
<text x="188" y="96" text-anchor="middle">=</text>
<rect class="bxo" x="204" y="56" width="30" height="30"/><text class="s mono" x="219" y="76" text-anchor="middle">5</text>
<rect class="bxo" x="234" y="56" width="30" height="30"/><text class="s mono" x="249" y="76" text-anchor="middle">12</text>
<rect class="bxo" x="204" y="86" width="30" height="30"/><text class="s mono" x="219" y="106" text-anchor="middle">21</text>
<rect class="bxo" x="234" y="86" width="30" height="30"/><text class="s mono" x="249" y="106" text-anchor="middle">32</text>
<text class="s mono" x="20" y="146">A @ B</text><text class="s m" x="80" y="146">matrix product</text>
<rect class="bx" x="20" y="156" width="30" height="30"/><text class="s mono" x="35" y="176" text-anchor="middle">1</text>
<rect class="bx" x="50" y="156" width="30" height="30"/><text class="s mono" x="65" y="176" text-anchor="middle">2</text>
<rect class="bx" x="20" y="186" width="30" height="30"/><text class="s mono" x="35" y="206" text-anchor="middle">3</text>
<rect class="bx" x="50" y="186" width="30" height="30"/><text class="s mono" x="65" y="206" text-anchor="middle">4</text>
<text x="96" y="196" text-anchor="middle">@</text>
<rect class="bx" x="112" y="156" width="30" height="30"/><text class="s mono" x="127" y="176" text-anchor="middle">5</text>
<rect class="bx" x="142" y="156" width="30" height="30"/><text class="s mono" x="157" y="176" text-anchor="middle">6</text>
<rect class="bx" x="112" y="186" width="30" height="30"/><text class="s mono" x="127" y="206" text-anchor="middle">7</text>
<rect class="bx" x="142" y="186" width="30" height="30"/><text class="s mono" x="157" y="206" text-anchor="middle">8</text>
<text x="188" y="196" text-anchor="middle">=</text>
<rect class="bxo" x="204" y="156" width="30" height="30"/><text class="s mono" x="219" y="176" text-anchor="middle">19</text>
<rect class="bxo" x="234" y="156" width="30" height="30"/><text class="s mono" x="249" y="176" text-anchor="middle">22</text>
<rect class="bxo" x="204" y="186" width="30" height="30"/><text class="s mono" x="219" y="206" text-anchor="middle">43</text>
<rect class="bxo" x="234" y="186" width="30" height="30"/><text class="s mono" x="249" y="206" text-anchor="middle">50</text>
</svg>
<figcaption>Element-wise multiply versus matrix product on the same pair of matrices.</figcaption>
</figure>

## 2. Never invert, and never square the condition number

`x = np.linalg.inv(A) @ b` costs more and is less accurate than `np.linalg.solve(A, b)`, which factors `A` once (LU with pivoting) and then does two triangular solves. Ipsen's *Numerical Matrix Analysis* puts it plainly: you would not compute 2/4 by forming 1/4 and multiplying by 2.

```python
H = 1.0 / (np.arange(1, 13)[:, None] + np.arange(12)[None, :])
xt = np.ones(12)
b = H @ xt
np.linalg.cond(H)                                # 1.7515952300879806e+16
np.max(np.abs(np.linalg.inv(H) @ b - xt))        # 21.0
np.max(np.abs(np.linalg.solve(H, b) - xt))       # 0.6961070342706484
```

Both answers are wrong in the last digits because κ is huge, but the inverse path is about 30 times worse.

Least squares: never form the normal equations `AᵀA x = Aᵀb`.

```python
rng = np.random.default_rng(1)
A = rng.normal(size=(200, 5))
A[:, 0] *= 1e8
xt = rng.normal(size=5)
b = A @ xt
np.linalg.cond(A)                                       # 119386692.11196716
np.linalg.cond(A.T @ A)                                 # 1.4253182253437638e+16
np.max(np.abs(np.linalg.solve(A.T @ A, A.T @ b) - xt))  # 2.6871633806990758e-09
np.max(np.abs(np.linalg.lstsq(A, b, rcond=None)[0] - xt))  # 9.784895116382586e-11
```

The reason is exact: κ(AᵀA) = κ(A)². One column scaled by 1e8 already costs half the 16 digits of float64.

Singular or rank-deficient systems:

```python
S = np.array([[1., 2.], [2., 4.]])
np.linalg.solve(S, np.array([1., 2.]))                  # LinAlgError: Singular matrix
np.linalg.lstsq(S, np.array([1., 2.]), rcond=None)[0]   # [0.2 0.4]
np.linalg.pinv(S) @ np.array([1., 2.])                  # [0.2 0.4]
```

`solve` refuses to guess. `lstsq` (SVD plus a cutoff) and `pinv` return the minimum-norm solution instead.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Conditioning losses. A matrix with condition number 1.2e8 becomes A transpose A with condition number 1.4e16, its square. Least squares through the normal equations has error 2.7e-9 against 9.8e-11 from lstsq. On a 12 by 12 Hilbert matrix with condition 1.8e16, inverting gives error 21 against 0.7 from solve.">
<defs><marker id="p58b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Conditioning: the digits you lose</text>
<rect class="bx" x="20" y="40" width="130" height="44" rx="5"/><text class="s mono" x="85" y="58" text-anchor="middle">A</text><text class="s m" x="85" y="74" text-anchor="middle">κ ≈ 1.2e8</text>
<path class="ln" d="M150,62 H196" marker-end="url(#p58b)"/>
<text class="s m" x="173" y="56" text-anchor="middle">AᵀA</text>
<rect class="bxw" x="200" y="40" width="150" height="44" rx="5"/><text class="s mono" x="275" y="58" text-anchor="middle">AᵀA</text><text class="s m" x="275" y="74" text-anchor="middle">κ ≈ 1.4e16 = κ²</text>
<text class="s m" x="362" y="66">square it</text>
<text class="s m" x="20" y="112">least squares, error in x</text>
<rect class="bxo" x="20" y="122" width="170" height="36" rx="5"/><text class="s mono" x="105" y="145" text-anchor="middle">lstsq: 9.8e-11</text>
<rect class="bxw" x="210" y="122" width="200" height="36" rx="5"/><text class="s mono" x="310" y="145" text-anchor="middle">normal eq: 2.7e-9</text>
<text class="s m" x="20" y="190">Hilbert 12×12, κ ≈ 1.8e16</text>
<rect class="bxo" x="20" y="200" width="170" height="36" rx="5"/><text class="s mono" x="105" y="223" text-anchor="middle">solve: 0.70</text>
<rect class="bxw" x="210" y="200" width="200" height="36" rx="5"/><text class="s mono" x="310" y="223" text-anchor="middle">inv(A) @ b: 21</text>
</svg>
<figcaption>The condition number is squared by the normal equations, and the inverse path loses digits that the solve keeps.</figcaption>
</figure>

## 3. `(n,)` is not `(n, 1)`

```python
x = np.array([1., 2., 3.])
(x - x).shape           # (3,)   -- nothing to see
(x - x[:, None]).shape  # (3, 3) -- outer difference, every pair
# [[ 0.  1.  2.]
#  [-1.  0.  1.]
#  [-2. -1.  0.]]
```

Broadcasting aligns shapes from the right: `(3,)` behaves like `(1, 3)` against `(3, 1)`, giving `(3, 3)`. Subtracting a per-column mean, `X - X.mean(axis=0)` with `X` of shape `(m, n)`, works because the mean has shape `(n,)`. Reshape that mean to `(n, 1)` and you subtract per row instead. No error either way, just a different answer.

The 1-D transpose is a no-op:

```python
v = np.array([1, 2, 3])
v.T.shape           # (3,)
v[:, None].T.shape  # (1, 3)
```

Axis semantics: axis 0 is rows, axis 1 is columns, and a reduction removes the axis it reduces.

```python
X = np.arange(12).reshape(3, 4)
X.sum(axis=0)  # [12 15 18 21]  per column
X.sum(axis=1)  # [ 6 22 38]     per row
```

<figure class="dg">
<svg viewBox="0 0 400 220" role="img" aria-label="Broadcasting. The vector x of shape three minus itself stays shape three and is all zeros. The column x[:, None] of shape three by one minus the row x of shape three broadcasts to a three by three grid: zero, minus one, minus two; one, zero, minus one; two, one, zero.">
<text class="h" x="20" y="20">Three numbers, two shapes</text>
<rect class="bx" x="30" y="40" width="30" height="30"/><text class="s mono" x="45" y="60" text-anchor="middle">1</text>
<rect class="bx" x="60" y="40" width="30" height="30"/><text class="s mono" x="75" y="60" text-anchor="middle">2</text>
<rect class="bx" x="90" y="40" width="30" height="30"/><text class="s mono" x="105" y="60" text-anchor="middle">3</text>
<text class="s m" x="132" y="60">(3,)</text>
<rect class="bx" x="30" y="70" width="30" height="30"/><text class="s mono" x="45" y="90" text-anchor="middle">1</text>
<rect class="bx" x="60" y="70" width="30" height="30"/><text class="s mono" x="75" y="90" text-anchor="middle">2</text>
<rect class="bx" x="90" y="70" width="30" height="30"/><text class="s mono" x="105" y="90" text-anchor="middle">3</text>
<text class="s m" x="132" y="90">(3,)</text>
<path class="ln" d="M30,106 H120"/>
<rect class="bxo" x="30" y="112" width="30" height="30"/><text class="s mono" x="45" y="132" text-anchor="middle">0</text>
<rect class="bxo" x="60" y="112" width="30" height="30"/><text class="s mono" x="75" y="132" text-anchor="middle">0</text>
<rect class="bxo" x="90" y="112" width="30" height="30"/><text class="s mono" x="105" y="132" text-anchor="middle">0</text>
<text class="s m" x="132" y="132">(3,)</text>
<rect class="bx" x="200" y="40" width="30" height="30"/><text class="s mono" x="215" y="60" text-anchor="middle">1</text>
<rect class="bx" x="200" y="70" width="30" height="30"/><text class="s mono" x="215" y="90" text-anchor="middle">2</text>
<rect class="bx" x="200" y="100" width="30" height="30"/><text class="s mono" x="215" y="120" text-anchor="middle">3</text>
<text class="s m" x="200" y="150">(3,1)</text>
<rect class="bx" x="240" y="40" width="30" height="30"/><text class="s mono" x="255" y="60" text-anchor="middle">1</text>
<rect class="bx" x="270" y="40" width="30" height="30"/><text class="s mono" x="285" y="60" text-anchor="middle">2</text>
<rect class="bx" x="300" y="40" width="30" height="30"/><text class="s mono" x="315" y="60" text-anchor="middle">3</text>
<text class="s m" x="340" y="60">(3,)</text>
<rect class="bxo" x="240" y="100" width="30" height="30"/><text class="s mono" x="255" y="120" text-anchor="middle">0</text>
<rect class="bxo" x="270" y="100" width="30" height="30"/><text class="s mono" x="285" y="120" text-anchor="middle">-1</text>
<rect class="bxo" x="300" y="100" width="30" height="30"/><text class="s mono" x="315" y="120" text-anchor="middle">-2</text>
<rect class="bxo" x="240" y="130" width="30" height="30"/><text class="s mono" x="255" y="150" text-anchor="middle">1</text>
<rect class="bxo" x="270" y="130" width="30" height="30"/><text class="s mono" x="285" y="150" text-anchor="middle">0</text>
<rect class="bxo" x="300" y="130" width="30" height="30"/><text class="s mono" x="315" y="150" text-anchor="middle">-1</text>
<rect class="bxo" x="240" y="160" width="30" height="30"/><text class="s mono" x="255" y="180" text-anchor="middle">2</text>
<rect class="bxo" x="270" y="160" width="30" height="30"/><text class="s mono" x="285" y="180" text-anchor="middle">1</text>
<rect class="bxo" x="300" y="160" width="30" height="30"/><text class="s mono" x="315" y="180" text-anchor="middle">0</text>
<text class="s m" x="240" y="208">(3,3)</text>
</svg>
<figcaption>Left: same shape, element-wise. Right: a column against a row broadcasts to a full grid.</figcaption>
</figure>

## 4. A slice is a window, not a copy

```python
a = np.arange(10)
v = a[2:5]
v[0] = 99       # writes into a
c = a[[2, 3]]
c[0] = -1       # does not
a                                    # [ 0  1 99  3  4  5  6  7  8  9]
np.shares_memory(a, v), np.shares_memory(a, c)  # (True, False)
```

Basic slicing returns views; fancy indexing (integer arrays, boolean masks) returns copies. Two consequences:

- To mutate a slice, mutate it: `a[2:5] += 1` changes `a`.
- To keep a small piece of a huge array, call `.copy()`. Otherwise the view keeps the whole original buffer alive (NumPy indexing docs).

In-place aliasing used to be a real trap: `A += A.T` read values after they had already been written (numpy#5241). Modern NumPy buffers the right-hand side correctly:

```python
A2 = np.arange(4).reshape(2, 2)
A2 += A2.T
# [[0 3]
#  [3 6]]
```

Still, when the arrays may overlap, writing `A = A + A.T` makes the intent explicit and cannot depend on the version.

<figure class="dg">
<svg viewBox="0 0 400 180" role="img" aria-label="One array of eight cells indexed zero to seven. A basic slice of cells two, three and four points at the same memory. Fancy indexing with the list two, three, four produces a new three-cell array in new memory.">
<text class="h" x="20" y="20">One array, two kinds of indexing</text>
<text class="s mono" x="20" y="50">a</text>
<rect class="bx" x="44" y="34" width="36" height="36"/><text class="s mono" x="62" y="57" text-anchor="middle">0</text>
<rect class="bx" x="80" y="34" width="36" height="36"/><text class="s mono" x="98" y="57" text-anchor="middle">1</text>
<rect class="bx" x="116" y="34" width="36" height="36"/><text class="s mono" x="134" y="57" text-anchor="middle">2</text>
<rect class="bx" x="152" y="34" width="36" height="36"/><text class="s mono" x="170" y="57" text-anchor="middle">3</text>
<rect class="bx" x="188" y="34" width="36" height="36"/><text class="s mono" x="206" y="57" text-anchor="middle">4</text>
<rect class="bx" x="224" y="34" width="36" height="36"/><text class="s mono" x="242" y="57" text-anchor="middle">5</text>
<rect class="bx" x="260" y="34" width="36" height="36"/><text class="s mono" x="278" y="57" text-anchor="middle">6</text>
<rect class="bx" x="296" y="34" width="36" height="36"/><text class="s mono" x="314" y="57" text-anchor="middle">7</text>
<path class="ln" d="M116,72 V80 H224 V72"/>
<text class="s m" x="170" y="96" text-anchor="middle">a[2:5]</text>
<text class="s ok" x="170" y="112" text-anchor="middle">view: shares memory</text>
<text class="s mono" x="20" y="146">a[[2,3,4]]</text>
<rect class="bxo" x="116" y="130" width="36" height="36"/><text class="s mono" x="134" y="153" text-anchor="middle">2</text>
<rect class="bxo" x="152" y="130" width="36" height="36"/><text class="s mono" x="170" y="153" text-anchor="middle">3</text>
<rect class="bxo" x="188" y="130" width="36" height="36"/><text class="s mono" x="206" y="153" text-anchor="middle">4</text>
<text class="s wa" x="240" y="153">copy: new memory</text>
</svg>
<figcaption>Basic slicing points into the original buffer; fancy indexing allocates a new one.</figcaption>
</figure>

## 5. dtype decides the answer

Integer overflow wraps silently:

```python
img = np.array([200, 240], dtype=np.uint8)
img + 60                                                  # [ 4 44]
img.astype(np.int16) + 60                                  # [260 300]
np.clip(img.astype(np.int16) + 60, 0, 255).astype(np.uint8) # [255 255]
np.array([127], dtype=np.int8) + 1                         # [-128]
```

Fix: cast up before arithmetic, clip before casting back. NumPy does not raise.

Float accumulation keeps the input precision:

```python
big = np.full(10_000_000, 0.1, dtype=np.float32)
big.sum()                 # 1.0000001e+06
big.sum(dtype=np.float64)  # 1000000.0149011612
```

The `np.mean` docs say it directly: for floating-point input the mean is computed in the input precision, which can be inaccurate for float32, and a higher-precision accumulator via `dtype` fixes it.

## 6. Floats never compare equal

```python
0.1 + 0.2                    # 0.30000000000000004
0.1 + 0.2 == 0.3             # False
np.isclose(0.1 + 0.2, 0.3)   # True
np.nan == np.nan            # False
np.isclose(np.nan, np.nan, equal_nan=True)  # True
```

Array equality returns an array, and using it as a condition raises:

```python
if np.array([1, 2]) == np.array([1, 2]):
    ...
# ValueError: The truth value of an array with more than one element is ambiguous.
# Use a.any() or a.all()
```

Use `np.allclose` / `np.array_equal` in code and `np.testing.assert_allclose` in tests. `assert_array_equal` is exact equality, but it does treat NaNs in the same positions as equal.

## 7. Defaults that lie

`norm`:

```python
M = np.array([[1., 2.], [3., 4.]])
np.linalg.norm(M)        # 5.477225575051661  Frobenius, the 2-D default
np.linalg.norm(M, 2)     # 5.464985704219043  largest singular value
np.linalg.norm(M, 'fro') # 5.477225575051661
```

For a 1-D vector the default is the 2-norm. Pass `ord` when it matters.

`eig` versus `eigh`:

```python
D = np.diag([2., -1., 3.])
np.linalg.eig(D)[0]   # [ 2. -1.  3.]  unordered
np.linalg.eigh(D)[0]  # [-1.  2.  3.]  ascending; symmetric input only
```

`eig` gives no ordering guarantee and can return complex values. If the matrix is symmetric, `eigh` is faster, real and sorted. The same distinction shows up in PCA: the covariance-eigendecomposition solver "effectively doubles the condition number" compared with the SVD solver (scikit-learn PCA docs).

`det` as a singularity test:

```python
magic = np.array([[16, 2, 3, 13], [5, 11, 10, 8], [9, 7, 6, 12], [4, 14, 15, 1]])
np.linalg.det(magic)        # -1.449507180950607e-12  looks singular
np.linalg.matrix_rank(magic)  # 3                    is singular
np.linalg.cond(magic)       # 8.147992566622624e+16

np.linalg.det(1e-5 * np.eye(100))   # 0.0  underflow
np.linalg.cond(1e-5 * np.eye(100))  # 1.0  perfectly conditioned
```

`det` is the product of the eigenvalues: it underflows for big matrices and shrinks with uniform scaling, so it says nothing scale-free. `cond` and `matrix_rank` do. If you need a determinant, `np.linalg.slogdet` returns the sign and `log|det|` without overflow.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Two matrices that fool the determinant. One is 1e-5 times the 100 by 100 identity: its determinant underflows to zero while its condition number is 1. The other is a 4 by 4 magic square: determinant minus 1.4e-12, rank 3, condition 8e16. The determinant is not a singularity test.">
<text class="h" x="20" y="22">det is not a singularity test</text>
<rect class="bxw" x="20" y="40" width="200" height="120" rx="5"/>
<text class="s mono" x="34" y="64">1e-5 * I(100)</text>
<text class="s wa" x="34" y="90">det = 0.0</text>
<text class="s ok" x="34" y="112">cond = 1.0</text>
<text class="s m" x="34" y="136">det says singular;</text>
<text class="s m" x="34" y="150">cond says fine.</text>
<rect class="bxw" x="250" y="40" width="210" height="120" rx="5"/>
<text class="s mono" x="264" y="64">magic(4)</text>
<text class="s wa" x="264" y="90">det ≈ -1.4e-12</text>
<text class="s wa" x="264" y="112">rank = 3</text>
<text class="s wa" x="264" y="134">cond ≈ 8e16</text>
<text class="s m" x="264" y="152">actually singular</text>
<text class="s m" x="20" y="186">Use cond, matrix_rank or slogdet; never det &gt; eps.</text>
</svg>
<figcaption>The determinant underflows or scales away the information that the condition number keeps.</figcaption>
</figure>

## The checklist

| You see | What bit you | Write instead |
|---|---|---|
| A scalar-looking result with shape `(3,3)` | `(n,)` vs `(n,1)` broadcasting | `x[:, None]`, assert `.shape` |
| `[4 44]` from `[200 240] + 60` | uint8 wraps at 256 | cast to int16, then clip |
| A sum off in the 7th digit | float32 accumulation | `dtype=np.float64` |
| `inv(A) @ b` differs from `solve(A, b)` | the inverse loses accuracy | `solve`, `lstsq` |
| `if arr == expected:` raises | array truth is ambiguous | `np.allclose`, `assert_allclose` |
| Editing `b` changed `a` | a slice is a view | `.copy()` |
| Eigenvalues in random order | `eig` does not sort | `eigh` or `np.sort` |
| `det` says singular, but the matrix is not | det underflows and is not scale-free | `cond`, `matrix_rank`, `slogdet` |
| `.T` did nothing | 1-D has no second axis | `a[:, None]` |
| `norm` disagrees with your hand calculation | 2-D default is Frobenius | pass `ord` |

## The single fact

Every silent wrong answer in NumPy comes from a shape, a dtype or a view you did not check. Print `.shape` and `.dtype` at each step, and never compare floats with `==`.

## Sources

- NumPy docs: `numpy.matmul`, `numpy.dot`, `Indexing on ndarrays`, `numpy.linalg.norm`, `numpy.linalg.eigvalsh`, `numpy.linalg.slogdet`, `numpy.transpose`, `numpy.isclose`, `numpy.mean`, `numpy.testing.assert_array_equal`, `Standard array subclasses` (the `matrix` class warning).
- Cleve Moler / MathWorks, *Least Squares*: κ(XᵀX) = κ(X)².
- Ipsen, *Numerical Matrix Analysis*: never form A⁻¹ to solve Ax = b.
- scikit-learn PCA docs: the `covariance_eigh` solver doubles the condition number versus SVD.
- numpy issue #5241: in-place `arr += arr.T` aliasing.
- NumPy scalar types and the uint8 wraparound guides.

<!-- Continue appending research findings as we go -->

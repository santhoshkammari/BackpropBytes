# 43 — np.where and np.select

**Part:** Python & Scientific Computing
**Status:** done
**Method:** official docs → NumPy source → run every claim on NumPy 2.2.6

## What we are looking at

`np.where` is NumPy's elementwise if. One name covers two different functions: with a single
argument it returns the *indices* where a condition is true (it is `nonzero` in disguise); with
three it *picks values* from two arrays. `np.select` generalizes the three-argument form to any
number of conditions. Together they replace most `if/elif/else` loops over arrays.

## Sources read

| # | Source | Key claim |
|---|--------|-----------|
| 1 | [numpy.where docs](https://numpy.org/doc/stable/reference/generated/numpy.where.html) | one-arg form is `np.asarray(condition).nonzero()`; three-arg form broadcasts condition, x and y |
| 2 | [numpy.select docs](https://numpy.org/doc/stable/reference/generated/numpy.select.html) | first matching condition wins; `default=0`; condlist must be bool ndarrays, same length as choicelist |
| 3 | [numpy.nonzero docs](https://numpy.org/doc/stable/reference/generated/numpy.nonzero.html) | tuple of index arrays, one per dimension, in C order; `a[nonzero(a)]` works but `a[a != 0]` is preferred |
| 4 | [numpy.choose docs](https://numpy.org/doc/stable/reference/generated/numpy.choose.html) | integer-index cousin: index array + choice arrays, `mode='raise'/'wrap'/'clip'` |
| 5 | [numpy.piecewise docs](https://numpy.org/doc/stable/reference/generated/numpy.piecewise.html) | function cousin: each function is evaluated only on `x[condition]`, not everywhere |
| 6 | [numpy.copyto docs](https://numpy.org/doc/stable/reference/generated/numpy.copyto.html) | `copyto(dst, src, where=bool)` is the primitive `np.select` is built from |
| 7 | [NEP 50 — promotion rules](https://numpy.org/neps/nep-0050-scalar-promotion.html) | Python scalars are "weak": their value never changes the result dtype, so they can wrap silently |
| 8 | [pandas DataFrame.where docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.where.html) | `df1.where(m, df2)` ≈ `np.where(m, df1, df2)`; `mask()` is the inverse; argument order differs |
| 9 | [numpy issue #16374](https://github.com/numpy/numpy/issues/16374) | the one-argument return is a tuple; maintainers say "never use `where(arr)`, always use `nonzero(arr)`" |
| 10 | NumPy source, `numpy/lib/_function_base_impl.py` lines 787–891 | the actual `select` implementation: full + reverse `copyto` |
| 11 | [AskPython: np.where in Python](https://www.askpython.com/python-modules/numpy/python-numpy-where) | worked examples of tuple output, eager branches, `np.divide(where=)` fix, `select` for labels |
| 12 | Local experiments, NumPy 2.2.6, pandas 2.2.3 | every output and timing below was run before it was written |

## Three jobs, one family

| call | returns | shape | typical use |
|------|---------|-------|-------------|
| `np.where(cond)` | tuple of index arrays | one array per dimension | find positions, feed an index |
| `np.where(cond, x, y)` | values from `x` or `y` | `broadcast(cond, x, y)` | two-way if/else on values |
| `np.select(conds, choices, default)` | values from `choices` | `broadcast(conds, choices, default)` | three or more labels |

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="a is the 2 by 3 array 0,5,0;3,0,7. The condition a > 2 is False,True,False;True,False,True. np.where returns rows (0,1,1) and cols (1,0,2), and a[rows, cols] gathers 5,3,7.">
<defs><marker id="d043a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">np.where(cond) is nonzero() in disguise</text>
<text class="mono s m" x="20" y="58">a</text>
<rect class="bx" x="40" y="44" width="40" height="34"/><text class="mono s" x="60" y="67" text-anchor="middle">0</text>
<rect class="bx" x="80" y="44" width="40" height="34"/><text class="mono s" x="100" y="67" text-anchor="middle">5</text>
<rect class="bx" x="120" y="44" width="40" height="34"/><text class="mono s" x="140" y="67" text-anchor="middle">0</text>
<rect class="bx" x="40" y="78" width="40" height="34"/><text class="mono s" x="60" y="101" text-anchor="middle">3</text>
<rect class="bx" x="80" y="78" width="40" height="34"/><text class="mono s" x="100" y="101" text-anchor="middle">0</text>
<rect class="bx" x="120" y="78" width="40" height="34"/><text class="mono s" x="140" y="101" text-anchor="middle">7</text>
<path class="la" d="M166,78 H224" marker-end="url(#d043a)"/>
<text class="s m" x="195" y="70" text-anchor="middle">a &gt; 2</text>
<text class="mono s m" x="366" y="80">cond</text>
<rect class="bx" x="236" y="44" width="40" height="34"/><text class="s m" x="256" y="67" text-anchor="middle">F</text>
<rect class="bxa" x="276" y="44" width="40" height="34"/><text class="s" x="296" y="67" text-anchor="middle">T</text>
<rect class="bx" x="316" y="44" width="40" height="34"/><text class="s m" x="336" y="67" text-anchor="middle">F</text>
<rect class="bxa" x="236" y="78" width="40" height="34"/><text class="s" x="256" y="101" text-anchor="middle">T</text>
<rect class="bx" x="276" y="78" width="40" height="34"/><text class="s m" x="296" y="101" text-anchor="middle">F</text>
<rect class="bxa" x="316" y="78" width="40" height="34"/><text class="s" x="336" y="101" text-anchor="middle">T</text>
<text class="mono s" x="20" y="146">np.where(cond)</text>
<text class="s m" x="90" y="166">rows</text>
<rect class="bxo" x="140" y="150" width="40" height="30"/><text class="mono s" x="160" y="170" text-anchor="middle">0</text>
<rect class="bxo" x="180" y="150" width="40" height="30"/><text class="mono s" x="200" y="170" text-anchor="middle">1</text>
<rect class="bxo" x="220" y="150" width="40" height="30"/><text class="mono s" x="240" y="170" text-anchor="middle">1</text>
<text class="s m" x="90" y="200">cols</text>
<rect class="bxo" x="140" y="184" width="40" height="30"/><text class="mono s" x="160" y="204" text-anchor="middle">1</text>
<rect class="bxo" x="180" y="184" width="40" height="30"/><text class="mono s" x="200" y="204" text-anchor="middle">0</text>
<rect class="bxo" x="220" y="184" width="40" height="30"/><text class="mono s" x="240" y="204" text-anchor="middle">2</text>
<text class="s m" x="290" y="170">pairs (0,1) (1,0) (1,2)</text>
<text class="s m" x="290" y="204">one (row, col) per True</text>
<path class="gr dash" d="M20,226 H460"/>
<text class="mono s" x="20" y="258">a[rows, cols]</text>
<rect class="bxa" x="150" y="240" width="40" height="30"/><text class="mono s" x="170" y="260" text-anchor="middle">5</text>
<rect class="bxa" x="190" y="240" width="40" height="30"/><text class="mono s" x="210" y="260" text-anchor="middle">3</text>
<rect class="bxa" x="230" y="240" width="40" height="30"/><text class="mono s" x="250" y="260" text-anchor="middle">7</text>
<text class="s ok" x="300" y="260">same values as a[a &gt; 2]</text>
</svg>
<figcaption>With one argument, where does not pick values: it returns the row and column index arrays of the True cells, which pair up position by position.</figcaption>
</figure>

## How np.where works inside

- **It is compiled C, not a Python loop.** `np.where is np._core.multiarray.where`, a built-in
  function of the multiarray module. There is no `out=` parameter; the output is always new.
- **One argument** is exactly `np.asarray(condition).nonzero()` per the docstring. `nonzero`
  scans the array in C (row-major) order and returns one `intp` array per dimension. The arrays
  pair by position: `(rows[i], cols[i])` is the i-th True cell.
- **Three arguments** broadcast `condition`, `x` and `y` to one common shape, pick the result
  dtype with `np.result_type(x, y)` (NEP 50), allocate the output, then write the chosen element
  into each position. It is a fresh buffer, never a view: `np.shares_memory(result, a)` is False.
- **Zero-dimensional inputs** give a 0-d ndarray back, not a Python scalar.

<figure class="dg">
<svg viewBox="0 0 480 336" role="img" aria-label="condition has shape (3,) True,False,True. x has shape (2,3) 0 to 5. y is the scalar -1 with shape (). All three broadcast to (2,3), and the output is 0,-1,2;3,-1,5.">
<defs><marker id="d043b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Three-argument where: three shapes in, one out</text>
<text class="mono s m" x="20" y="56">condition (3,)</text>
<rect class="bxa" x="130" y="42" width="40" height="30"/><text class="s" x="150" y="63" text-anchor="middle">T</text>
<rect class="bx" x="170" y="42" width="40" height="30"/><text class="s m" x="190" y="63" text-anchor="middle">F</text>
<rect class="bxa" x="210" y="42" width="40" height="30"/><text class="s" x="230" y="63" text-anchor="middle">T</text>
<text class="mono s m" x="20" y="112">x (2,3)</text>
<rect class="bx" x="130" y="90" width="40" height="30"/><text class="mono s" x="150" y="110" text-anchor="middle">0</text>
<rect class="bx" x="170" y="90" width="40" height="30"/><text class="mono s" x="190" y="110" text-anchor="middle">1</text>
<rect class="bx" x="210" y="90" width="40" height="30"/><text class="mono s" x="230" y="110" text-anchor="middle">2</text>
<rect class="bx" x="130" y="120" width="40" height="30"/><text class="mono s" x="150" y="140" text-anchor="middle">3</text>
<rect class="bx" x="170" y="120" width="40" height="30"/><text class="mono s" x="190" y="140" text-anchor="middle">4</text>
<rect class="bx" x="210" y="120" width="40" height="30"/><text class="mono s" x="230" y="140" text-anchor="middle">5</text>
<text class="mono s m" x="20" y="186">y ()</text>
<rect class="bx" x="130" y="170" width="40" height="30"/><text class="mono s" x="150" y="190" text-anchor="middle">-1</text>
<path class="la" d="M270,112 H310" marker-end="url(#d043b)"/>
<text class="s m" x="290" y="104" text-anchor="middle">broadcast</text>
<text class="mono s m" x="320" y="82">out</text>
<text class="s m" x="400" y="82">(2,3)</text>
<rect class="bxo" x="320" y="90" width="40" height="30"/><text class="mono s" x="340" y="110" text-anchor="middle">0</text>
<rect class="bxo" x="360" y="90" width="40" height="30"/><text class="mono s" x="380" y="110" text-anchor="middle">-1</text>
<rect class="bxo" x="400" y="90" width="40" height="30"/><text class="mono s" x="420" y="110" text-anchor="middle">2</text>
<rect class="bxo" x="320" y="120" width="40" height="30"/><text class="mono s" x="340" y="140" text-anchor="middle">3</text>
<rect class="bxo" x="360" y="120" width="40" height="30"/><text class="mono s" x="380" y="140" text-anchor="middle">-1</text>
<rect class="bxo" x="400" y="120" width="40" height="30"/><text class="mono s" x="420" y="140" text-anchor="middle">5</text>
<text class="s m" x="320" y="170">where True take x,</text>
<text class="s m" x="320" y="188">else take y</text>
<path class="gr dash" d="M20,210 H460"/>
<text class="mono s" x="20" y="240">cond = np.array([True, False, True])</text>
<text class="mono s" x="20" y="262">np.where(cond, x, -1)</text>
<text class="mono s ok" x="20" y="284"># [[ 0, -1,  2], [ 3, -1,  5]]</text>
<text class="s m" x="20" y="308">The (3,) condition lines up with the last axis and repeats over rows;</text>
<text class="s m" x="20" y="326">the scalar repeats everywhere.</text>
</svg>
<figcaption>All three inputs are stretched to the largest shape first, so the condition decides per column while the scalar stands in for every element of y.</figcaption>
</figure>

## How np.select works inside

`np.select` is a Python function (`numpy/lib/_function_base_impl.py`), not a C builtin. Reading the
installed source, it does six things:

1. `len(condlist) == len(choicelist)` or `ValueError`; an empty condlist is also a `ValueError`.
2. Converts choices and default to arrays and computes one dtype with `np.result_type` (so a
   Python scalar default is weak, see the overflow pitfall).
3. `condlist = np.broadcast_arrays(*condlist)` and the same for the choices.
4. Rejects any condition whose dtype is not exactly `np.bool`
   (`TypeError: invalid entry 0 in condlist: should be boolean ndarray`).
5. `result = np.full(shape, default, dtype)`.
6. Reverses both lists and calls `np.copyto(result, choice, where=cond)` for each pair.

Because the copies run in reverse, the *first* condition is applied last and overwrites the
others: first match wins. The cost is one full-array `copyto` pass per condition, plus one
boolean mask per condition held in memory.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="x is 0,1,3. c1 = x > 2 is False,False,True. c2 = x > 0 is False,True,True. The result starts as the default 0,0,0, then 50 is copied where c2 gives 0,50,50, then 100 is copied where c1 gives 0,50,100.">
<text class="h" x="20" y="22">np.select: first match wins</text>
<text class="mono s m" x="20" y="52">x</text>
<rect class="bx" x="120" y="38" width="48" height="28"/><text class="mono s" x="144" y="57" text-anchor="middle">0</text>
<rect class="bx" x="168" y="38" width="48" height="28"/><text class="mono s" x="192" y="57" text-anchor="middle">1</text>
<rect class="bx" x="216" y="38" width="48" height="28"/><text class="mono s" x="240" y="57" text-anchor="middle">3</text>
<text class="mono s m" x="20" y="92">c1 = x &gt; 2</text>
<rect class="bx" x="120" y="78" width="48" height="28"/><text class="s m" x="144" y="97" text-anchor="middle">F</text>
<rect class="bx" x="168" y="78" width="48" height="28"/><text class="s m" x="192" y="97" text-anchor="middle">F</text>
<rect class="bxa" x="216" y="78" width="48" height="28"/><text class="s" x="240" y="97" text-anchor="middle">T</text>
<text class="mono s m" x="20" y="132">c2 = x &gt; 0</text>
<rect class="bx" x="120" y="118" width="48" height="28"/><text class="s m" x="144" y="137" text-anchor="middle">F</text>
<rect class="bxa" x="168" y="118" width="48" height="28"/><text class="s" x="192" y="137" text-anchor="middle">T</text>
<rect class="bxa" x="216" y="118" width="48" height="28"/><text class="s" x="240" y="137" text-anchor="middle">T</text>
<text class="s m" x="300" y="92">choice 100</text>
<text class="s m" x="300" y="132">choice 50</text>
<text class="s m" x="300" y="52">default 0</text>
<path class="gr dash" d="M20,156 H460"/>
<text class="mono s" x="20" y="184">full(0)</text>
<rect class="bx" x="150" y="170" width="48" height="28"/><text class="mono s" x="174" y="189" text-anchor="middle">0</text>
<rect class="bx" x="198" y="170" width="48" height="28"/><text class="mono s" x="222" y="189" text-anchor="middle">0</text>
<rect class="bx" x="246" y="170" width="48" height="28"/><text class="mono s" x="270" y="189" text-anchor="middle">0</text>
<text class="mono s" x="20" y="228">copy 50, where c2</text>
<rect class="bx" x="150" y="214" width="48" height="28"/><text class="mono s" x="174" y="233" text-anchor="middle">0</text>
<rect class="bxa" x="198" y="214" width="48" height="28"/><text class="mono s" x="222" y="233" text-anchor="middle">50</text>
<rect class="bxa" x="246" y="214" width="48" height="28"/><text class="mono s" x="270" y="233" text-anchor="middle">50</text>
<text class="mono s" x="20" y="272">copy 100, where c1</text>
<rect class="bx" x="150" y="258" width="48" height="28"/><text class="mono s" x="174" y="277" text-anchor="middle">0</text>
<rect class="bx" x="198" y="258" width="48" height="28"/><text class="mono s" x="222" y="277" text-anchor="middle">50</text>
<rect class="bxo" x="246" y="258" width="48" height="28"/><text class="mono s" x="270" y="277" text-anchor="middle">100</text>
<text class="s ok" x="310" y="277">c1 wins at x = 3</text>
</svg>
<figcaption>select fills the answer with the default, then copies each choice in reverse condition order, so an earlier condition can overwrite a later one.</figcaption>
</figure>

## Code that runs

Verified on NumPy 2.2.6:

```python
import numpy as np
x = np.arange(6)

np.where(x > 3)                  # (array([4, 5]),)
np.where(x > 3)[0]               # array([4, 5])
np.where(x > 3, x, -x)           # array([ 0, -1, -2, -3,  4,  5])
np.where(x > 3, x, 0)            # array([0, 0, 0, 0, 4, 5])

np.select([x < 2, x < 4], ["small", "mid"], "big")
# array(['small', 'small', 'mid', 'mid', 'big', 'big'], dtype='<U5')
np.select([x >= 3, x >= 1], [100, 200], 0)
# array([  0, 200, 200, 100, 100, 100])
```

Two dimensions, where the condition broadcasts against the data:

```python
a = np.arange(6).reshape(2, 3)   # [[0, 1, 2], [3, 4, 5]]

np.where(a > 2, a, -1)
# array([[-1, -1, -1],
#        [ 3,  4,  5]])

np.where(a > 2, a, np.array([100, 200, 300]))
# array([[100, 200, 300],
#        [  3,   4,   5]])

np.where(a > 2)                 # (array([1, 1, 1]), array([0, 1, 2]))
```

## Pitfalls

### 1. Both branches are evaluated

Arguments are computed before `where` is called; the condition only selects afterwards.

```python
d = np.array([2.0, 0.0, 4.0])
np.where(d != 0, 1 / d, 0)       # RuntimeWarning: divide by zero encountered in divide
# array([0.5 , 0.  , 0.25])
np.divide(1, d, out=np.zeros_like(d), where=d != 0)   # no warning
# array([0.5 , 0.  , 0.25])
```

Nested `where` calls have the same problem, only worse. `np.piecewise` is the one in this family
that calls functions on the selected subset only.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="d is 2,0,4. Both branches are computed first: 1/d is 0.5, inf, 0.25 with a divide warning, and 0 is 0,0,0. The condition d != 0 is True,False,True and picks 0.5, 0, 0.25.">
<defs><marker id="d043c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">where picks after both branches are computed</text>
<text class="mono s m" x="20" y="55">d</text>
<rect class="bx" x="150" y="40" width="48" height="30"/><text class="mono s" x="174" y="60" text-anchor="middle">2</text>
<rect class="bx" x="198" y="40" width="48" height="30"/><text class="mono s" x="222" y="60" text-anchor="middle">0</text>
<rect class="bx" x="246" y="40" width="48" height="30"/><text class="mono s" x="270" y="60" text-anchor="middle">4</text>
<text class="mono s m" x="20" y="106">1 / d</text>
<rect class="bxa" x="150" y="90" width="48" height="30"/><text class="mono s" x="174" y="110" text-anchor="middle">0.5</text>
<rect class="bxw" x="198" y="90" width="48" height="30"/><text class="mono s" x="222" y="110" text-anchor="middle">inf</text>
<rect class="bxa" x="246" y="90" width="48" height="30"/><text class="mono s" x="270" y="110" text-anchor="middle">0.25</text>
<text class="s wa" x="310" y="110">divide warning</text>
<text class="mono s m" x="20" y="156">0</text>
<rect class="bx" x="150" y="140" width="48" height="30"/><text class="mono s" x="174" y="160" text-anchor="middle">0</text>
<rect class="bx" x="198" y="140" width="48" height="30"/><text class="mono s" x="222" y="160" text-anchor="middle">0</text>
<rect class="bx" x="246" y="140" width="48" height="30"/><text class="mono s" x="270" y="160" text-anchor="middle">0</text>
<text class="mono s m" x="20" y="206">d != 0</text>
<rect class="bxa" x="150" y="190" width="48" height="30"/><text class="s" x="174" y="210" text-anchor="middle">T</text>
<rect class="bx" x="198" y="190" width="48" height="30"/><text class="s m" x="222" y="210" text-anchor="middle">F</text>
<rect class="bxa" x="246" y="190" width="48" height="30"/><text class="s" x="270" y="210" text-anchor="middle">T</text>
<path class="la" d="M270,222 V238" marker-end="url(#d043c)"/>
<text class="mono s m" x="20" y="258">np.where(...)</text>
<rect class="bxo" x="150" y="242" width="48" height="30"/><text class="mono s" x="174" y="262" text-anchor="middle">0.5</text>
<rect class="bxo" x="198" y="242" width="48" height="30"/><text class="mono s" x="222" y="262" text-anchor="middle">0</text>
<rect class="bxo" x="246" y="242" width="48" height="30"/><text class="mono s" x="270" y="262" text-anchor="middle">0.25</text>
<text class="s m" x="310" y="262">the inf is discarded</text>
<text class="s m" x="310" y="280">but it was still computed</text>
</svg>
<figcaption>The division runs over every element, including the zero, so the warning and the inf happen before the condition ever gets a say.</figcaption>
</figure>

### 2. One argument returns a tuple, not an array

`np.where(cond)` is `np.asarray(cond).nonzero()`. For 1-D input that is a one-element tuple,
`(array([...]),)`. Use `[0]` if you need the array, `np.flatnonzero(cond)` for a flat result, or
`a[cond]` when you want the values. For 2-D, unpack it: `rows, cols = np.where(grid > 0)`.

### 3. dtype comes from the alternatives, and weak scalars can wrap

Under NEP 50 a Python scalar is "weak": it takes the dtype of the array instead of widening it.

```python
np.where([True, False], np.array([1, 2], dtype=np.int8), 300)
# array([ 1, 44], dtype=int8)     <- 300 mod 256, no error

np.select([x >= 3], [x.astype(np.int8)], 300)
# array([44, 44, 44,  3,  4,  5], dtype=int8)
```

Cast on purpose (`np.int16(300)`, `np.float32(300)`) or keep the alternatives in a wide dtype.

### 4. np.select's default is 0, not "leave it alone"

```python
np.select([x < 3], [x])          # array([0, 1, 2, 0, 0, 0])
np.select([x < 3], [x], -1)      # array([ 0,  1,  2, -1, -1, -1])
```

If the choices are strings, the numeric default makes `result_type` fail with a `TypeError`;
pass `default=""` (or `"none"`) explicitly.

### 5. First match wins, so order conditions from specific to general

```python
np.select([x >= 3, x >= 1], [100, 200], 0)
# array([  0, 200, 200, 100, 100, 100])   <- x >= 3 rows got 100
np.select([x >= 1, x >= 3], [200, 100], 0)
# array([  0, 200, 200, 200, 200, 200])   <- the general rule swallowed the specific one
```

### 6. pandas `.where` is a different function

`Series.where(cond, other)` *keeps* values where cond is True and replaces where it is False:
roughly `np.where(cond, s, other)`. `s.mask(cond, other)` is the inverse. With no `other`,
pandas fills with NaN; it does not filter rows (that is `s[cond]`). The docs call this out
explicitly because the argument order differs from NumPy's.

```python
s = pd.Series([1, 2, 3, 4])
s.where(s > 2)                   # [NaN, NaN, 3.0, 4.0]
s.mask(s > 2)                    # [1.0, 2.0, NaN, NaN]
np.where(s > 2, s, -1)            # array([-1, -1,  3,  4])
```

### 7. np.where never mutates its inputs

It returns a new array. To write back, use boolean assignment or `putmask`:

```python
a = np.arange(5)
np.where(a > 2, 0, a)            # a is unchanged
a[a > 2] = 0                    # in place
np.putmask(a, a > 2, 0)          # same thing, in place
```

### 8. `a[mask]` shortens, `np.where(mask, a, b)` keeps the shape

Boolean indexing returns only the True elements (length = count of True). `where` returns one
value per input position. Choose by the shape you need downstream, not by habit.

### 9. Everything must broadcast together

The error names all three shapes, in order condition, x, y:

```python
np.where(np.ones((2, 3), bool), np.arange(4), 0)
# ValueError: operands could not be broadcast together with shapes (2,3) (4,) ()
```

### 10. where accepts truthiness, select demands real booleans

```python
np.where([0, 1, 2])              # (array([1, 2]),)
np.select([[1, 0, 1]], [x], 0)    # TypeError: invalid entry 0 in condlist: should be boolean ndarray
```

pandas nullable booleans (`dtype="boolean"`) fail in both, because of the missing `NA`:

```python
s = pd.Series([True, pd.NA, False, True], dtype="boolean")
np.where(s, a, 0)               # TypeError: boolean value of NA is ambiguous
np.select([s], [a], 0)          # TypeError: invalid entry 0 in condlist ...
s.to_numpy(dtype=bool, na_value=False)   # [True, False, False, True]  <- convert first
```

### 11. np.select holds every mask in memory

All conditions are built by the caller and broadcast inside `select`, so memory grows with
`len(condlist) * n` boolean bytes plus the result. For huge arrays and many branches, chunk the
input or use indexing by category codes.

### 12. Small ones

- `np.where(True, 1, 2)` is a 0-d *array*, not the int `1`.
- Two arguments are an error: `np.where(c, x)` raises
  `ValueError: either both or neither of x and y should be given`.
- The condition is checked for truthiness, so `np.where(None, ...)` is not meaningful; build a
  real bool mask.
- `np.choose(idx, choices)` is the integer-index cousin (modes `raise`, `wrap`, `clip`);
  `np.piecewise` is the function cousin. Both are clearer than a long chain when they fit.

## Performance measured here

1,000,000 float64 values, best of 5 runs on this box (NumPy 2.2.6, CPU):

| idiom | µs | note |
|-------|----|------|
| `np.where(a > 0, a, 0)` | 2719 | allocates the mask and the output |
| `np.maximum(a, 0)` | 244 | ~11x faster, same result |
| `np.where(mask, a, -a)` | 4306 | two-way |
| `np.select([mask], [a], -a)` | 5422 | one extra full-array pass |
| `np.select` 3-way | 7736 | |
| nested `where` 3-way | 6233 | not slower here |
| `np.select` 5-way | 9198 | |
| nested `where` 5-way | 8485 | readability usually decides |

Absolute numbers are machine-specific; the ordering is the lesson. `np.select` costs one
`copyto` pass per condition, so it scales with the number of branches. For pure math with two
outcomes, a ufunc (`maximum`, `clip`, `divide(where=)`) beats both.

## When to use which

- Need positions → `np.where(cond)` / `np.nonzero`, or `np.flatnonzero` for flat.
- Two outcomes, values → `np.where(cond, x, y)`.
- Three or more labels → `np.select`.
- One branch per function, applied only on its subset → `np.piecewise`.
- Only the True elements → `a[cond]`.
- Write back into an existing array → `a[cond] = value` / `np.putmask`.
- pandas → `s.where` / `s.mask`, remembering the direction.
- Clipping or simple arithmetic → the ufunc, not `where`.

## What to verify next

- Read the C `where` in `numpy/_core` to see exactly how the broadcast iterator is used.
- Re-run the timings for int32 and for 1e8 elements; check if the `select`/nested-`where` order
  flips with branch count.
- Test `np.select` with datetime and object choices, where `result_type` is less obvious.

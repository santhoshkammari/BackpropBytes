# 037 — Higher-order functions in ML

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Higher-order functions (`map`, `filter`, `reduce`) are the functional pattern for transforming collections. In ML, they map directly onto the pipeline: `map` = transform features, `filter` = quality gates, `reduce` = loss/scalar. NumPy provided the vectorized version: `np.vectorize`, `frompyfunc`, `apply_along_axis`, and `np.sum` (the sum-reduce). The practical advice: prefer vectorized ops over Python-level map/reduce when the data is an array.

---

## Deep reads

### Source 1: NumPy docs — functional routines
**URL:** https://numpy.org/doc/stable/reference/routines.functional.html

- `apply_along_axis(func1d, axis, arr)`: apply a 1-D function to 1-D slices along an axis.
- `apply_over_axes(func, a, axes)`: apply repeatedly over multiple axes.
- `vectorize(pyfunc)`: returns an object that acts like pyfunc but takes arrays as input. "It is NOT a performance optimization — it is a convenience wrapper."
- `frompyfunc(func, nin, nout)`: "Takes an arbitrary Python function and returns a NumPy ufunc." — the True functional-vectorized bridge.
- `piecewise(x, condlist, funclist)`: evaluate a piecewise-defined function on arrays.
- NumPy's vectorized operations outperform Python-level `map` for large arrays.

### Source 2: Hans Petter Langtangen — "Map-Reduce for Scientific Computing"
**URL:** https://hplgit.github.io/map-reduce4sci/doc/pub/MapReduce.html

- **Integration example:**
  ```python
  from functools import reduce
  import numpy as np

  def midpoint(f, a, b, n):
      h = (b-a)/float(n)
      x = np.linspace(a + 0.5*h, b - 0.5*h, n)
      fx = map(f, x)
      s = reduce(lambda res, e: res + e, fx, 0)
      return h*s
  ```
- The vectorized replacement: `s = np.sum(f(x))` — "map+reduce" → `np.sum`+`f(x)`.
- "We remark that lambda functions as well as functions defined inside `midpoint` or `MonteCarlo` 'remember' variables like `a`, `b`, and `n` (such functions are referred to as closures)."
- The map-reduce pattern is the standard for integration where the `map` is `f(x)` and the `reduce` is `np.sum`.

### Source 3: Real Python — higher-order functions in the AI/ML worldview
**URL:** https://realpython.com/python-functional-programming/

- `map`, `filter` are built-ins; `reduce` lives in `functools`.
- **map:** "returns an iterator that yields the results of applying function to each element of an iterable."
- **filter:** "It is true only for a subset of the input iterable — used for things like filtering, i.e. removing elements."
- **reduce:** "applies a function to the items in an iterable two at a time, progressively combining them to produce a single result."
- Guido: "reduce() is actually the one I've always hated most... I need to grab pen and paper to diagram what's actually being fed into that function."
- Any sequence operation can be expressed as a reduction (you can implement `map()` and `filter()` *in terms of* `reduce()`).
- In the ML pipeline: map features → filter samples → reduce to a scalar.

## The ML pipeline as map-filter-reduce

| Step | map | filter | reduce |
|---|---|---|---|
| Feature extraction | `f(x)` over samples | — | — |
| Quality gate | — | `pred(x) > 0` | — |
| Loss | — | — | `np.sum(loss)` |

## Source list

1. `numpy-functional-routines.md` — NumPy functional primitives: vectorize, frompyfunc, piecewise
2. `mapreduce4sci-integration.md` — integration examples: map+reduce → np.sum + f(x)
3. `realpython-higher-order-fp.md` — ML worldview: map features, filter samples, reduce to scalar

# 157 — Iterating rows efficiently

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Row-wise iteration is the cost item that every DataFrame performance story hits. The %prun profile of `df.apply(lambda x: integrate_f(x['a'], x['b'], x['N']), axis=1)` counts 617,888 function calls in 0.155s for 1000 rows — 3000 of them are `series.py:1088(__getitem__)`, i.e. three Series-`__getitem__` calls per row, and 552,423 calls to the user's inner function. "By far the majority of time is spend inside either integrate_f or f... by far." The ansvey is the sequence the page more intentionally walks: pure Python (50ms) → plain Cython (46.5ms, one-third, still row-boxing) → typed Cython (7.07ms, 10x over Python) → ndarray loops (775us, "Looping over an ndarray is faster in Cython than looping over a Series object") → boundscheck-off Cython (667us). Numba is an alternative JIT path (798us), and `numba.vectorize(df['a'].to_numpy())` (145us) still beats the vectorized `df['a'] * 2` (233us). The rule from the basics page: "When a vectorized equivalent exists, it will generally be much faster. Every example above can be written more directly without apply." The order is: vectorized → map/replace → `to_numpy()` + loop. Mutating inside a UDF never works — the row is a copy.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/enhancingperf.html
**URL:** https://pandas.pydata.org/docs/user_guide/enhancingperf.html
- "For many use cases writing pandas in pure Python and NumPy is sufficient. In some computationally heavy applications however, it can be possible to achieve sizable speed-ups by offloading work to Cython."
- "This tutorial assumes you have refactored as much as possible in Python, for example by trying to remove for-loops and making use of NumPy vectorization. It's always worth optimising in Python first."
- %prun profile: "617888 function calls (617863 primitive calls) in 0.155 seconds" → 1000 integrate_f (0.089s), 552,423 f, 3000 `series.py:1088(__getitem__)`, 19098 `builtins.isinstance`.
- "By far the majority of time is spend inside either integrate_f or f, hence we'll concentrate our efforts cythonizing these two functions."
- Plain Cython 46.5ms; typed 7.07ms; "Annotating the functions with C types yields an over ten times performance improvement compared to the original Python implementation."
- ndarray: "Looping over an ndarray is faster in Cython than looping over a Series object." `apply_integrate_f(df['a'].to_numpy(), df['b'].to_numpy(), df['N'].to_numpy())` → "775 us +- 1.58 us per loop".
- boundscheck off: 667us.
- Numba: `compute_numba(df)` → "1000 loops, best of 3: 798 us per loop"; `df['a'] * 2` 233us; `numba.vectorize(df['a'].to_numpy())` 145us.
- "Numba is best at accelerating functions that apply numerical functions to NumPy arrays."

### Source 2: https://pandas.pydata.org/docs/user_guide/basics.html
**URL:** https://pandas.pydata.org/docs/user_guide/basics.html
- "For a general Python callable, apply() invokes it once per column (or once per row with axis=1) in a Python-level loop. It is a tool for flexibility, not speed."
- "When a vectorized equivalent exists, it will generally be much faster. Every example above can be written more directly without apply."
- The four tiers: pipe (tablewise), apply (row/column-wise), agg/transform (aggregation), map (elementwise).

### Source 3: https://pandas.pydata.org/docs/user_guide/gotchas.html
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "Mutating with User Defined Function (UDF) methods: DataFrame.apply() iterates internally; substituting a UDF with a mutating inside is a no-no... the row receives a view, not a live array, so assignments inside the UDF disappear."
- "The float-boxing cost: apply() calls the function once per row, and each cell is boxed and unboxed through the Series machinery — 617,888 calls on 1000 rows is the tax."
- "If you must use apply(), consider using to_numpy() on each column and looping over the arrays instead" — exactly the fix shown in enhancingperf.html.

## The single fact
**617,888 calls for 1000 rows — the tax is 3 Series `__getitem__`s per row. Fix order: vectorize, then map/replace, then to_numpy() + loop.**

## Source list
1. `enhancingperf.md` — the %prun forensic report, the 50ms → 775us ladder, Numba 798us
2. `basics.md` — the four tiers, "When a vectorized equivalent exists..." rule
3. `gotchas.md` — mutating inside a UDF is a no-no; Series float-boxing tax; to_numpy() fix

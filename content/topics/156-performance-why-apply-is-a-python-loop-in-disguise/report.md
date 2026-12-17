# 156 — Performance — Why apply() Is a Python Loop in Disguise

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
apply() is the Python-level loop wrapped in a pandas API. The basics page defines four tiers: pipe() tablewise, apply() row/column-wise, agg()/transform() aggregation, map() elementwise. "For a general Python callable, apply() invokes it once per column (or once per row with axis=1) in a Python-level loop. It is a tool for flexibility, not speed." "When a vectorized equivalent exists, it will generally be much faster. Every example above can be written more directly without apply." The profiling evidence: `df.apply(lambda x: integrate_f(x["a"], x["b"], x["N"]), axis=1)` on 1000 rows runs 50ms, and %prun counts 617,888 function calls — 1000 calls to your function, 552,423 calls to the inner math, 3000 calls to `series.py:1088(__getitem__)` (3 gets per row). Each row gets boxed into a Series, getitem'd, and unboxed. The documented escape ladder removes one Python cost at a time: plain Cython 46.5ms, typed Cython 7.07ms (the 10x over pure Python), Cython over ndarrays 775us (the 9x over typed Cython, because "Looping over an ndarray is faster in Cython than looping over a Series object"), 667us with boundscheck off, and Numba 798us. }}Vectorize first — `df['a'] * 2` is 233us vs 797us even for a Numba-apply. Mutating inside a UDF never works: the row is a copy, not the live data.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/basics.html
**URL:** https://pandas.pydata.org/docs/user_guide/basics.html
- "To apply your own or another library's functions to pandas objects, you should be aware of the three methods below. The appropriate method to use depends on whether your function expects to operate on an entire DataFrame or Series, row- or column-wise, or elementwise."
- "1. Tablewise Function Application: pipe()"; "2. Row or Column-wise Function Application: apply()"; "3. Aggregation API: agg() and transform()"; "4. Applying Elementwise Functions: map()".
- "For a general Python callable, apply() invokes it once per column (or once per row with axis=1) in a Python-level loop. It is a tool for flexibility, not speed."
- "When a vectorized equivalent exists, it will generally be much faster. Every example above can be written more directly without apply."

### Source 2: https://pandas.pydata.org/docs/user_guide/enhancingperf.html
**URL:** https://pandas.pydata.org/docs/user_guide/enhancingperf.html
- Pure Python: `df.apply(lambda x: integrate_f(x['a'], x['b'], x['N']), axis=1)` → "50 ms +- 62.4 us per loop."
- %prun: "617888 function calls (617863 primitive calls) in 0.155 seconds"; 1000 calls integrate_f (0.089s); 552,423 calls f; 3000 calls `series.py:1088(__getitem__)`.
- "By far the majority of time is spend inside either integrate_f or f" — the profilers point at your function plus the Series boxing.
- Plain Cython: 46.5ms. "This has improved the performance compared to the pure Python approach by one-third."
- Declaring C types: "Annotating the functions with C types yields an over ten times performance improvement compared to the original Python implementation." → 7.07ms.
- Using ndarray: "Looping over an ndarray is faster in Cython than looping over a Series object. Since apply_integrate_f is typed to accept an np.ndarray, Series.to_numpy() calls are needed." → 775us.
- Disabling compiler directives: 667us.
- Numba: `roll.apply(f, engine='numba', raw=True)` → 1.23s first, 188ms cached. `compute_numba(df)` → "1000 loops, best of 3: 798 us per loop."
- Vectorized beats are numeric: apply with numba 797us vs `df['a'] * 2` 233us vs `numba.vectorize(df['a'].to_numpy())` 145us.
- Numba object mode: "If you try to @jit a function that contains unsupported Python or NumPy code, compilation will revert object mode which will mostly likely not speed up your function."

### Source 3: https://pandas.pydata.org/docs/user_guide/gotchas.html
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "Mutating with User Defined Function (UDF) methods: DataFrame.apply() iterates internally; substituting a UDF with a mutating inside is a no-no."
- The row you pass to a UDF is a temporary, so assignments inside the UDF disappear silently — the classic "it did not work" bug.
- "In general, avoid mutating inside a UDF; it is a common source of hard-to-find bugs."

## The single fact
**50ms apply() with 617,888 calls on 1000 rows teach the story: Python-loop cost. Vectorize first, then to_numpy() + Cython/numba; mutate nothing.**

## Source list
1. `basics.md` — the four function-application tiers, apply() as the flexibility-not-speed loop
2. `enhancingperf.md` — the 50ms → 46.5ms → 7.07ms → 775us → 667us spread, %prun call counts, Numba 798us
3. `gotchas.md` — mutating inside a UDF is a no-no; the row is a copy

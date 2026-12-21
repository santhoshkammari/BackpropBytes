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

<figure class="dg">
<svg viewBox="0 0 460 304" role="img" aria-label="For each of 1000 rows, apply builds a new Series, does three getitem lookups for a, b and N, then calls integrate_f, which calls the inner function f. The profile counts 3000 getitem calls, 1000 integrate_f calls and 552,423 f calls: 617,888 calls, 50 ms."><title>For each of 1000 rows, apply builds a new Series, does three getitem lookups for a, b and N, then calls integrate_f, which calls the inner function f. The profile counts 3000 getitem calls, 1000 integrate_f calls and 552,423 f calls: 617,888 calls, 50 ms.</title><desc>apply(axis=1) runs this whole Python chain once per row, so the call counts grow with the rows.</desc>
<defs><marker id="d155a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">df.apply(..., axis=1) on 1000 rows</text>
<rect class="bxw" x="40" y="40" width="260" height="36" rx="4"/>
<text x="170" y="63" text-anchor="middle">row i → new Series x</text>
<text class="s m" x="316" y="63">1000 rows</text>
<path class="ln" d="M170,76 V94" marker-end="url(#d155a)"/>
<rect class="bxw" x="40" y="96" width="260" height="36" rx="4"/>
<text class="mono" x="170" y="119" text-anchor="middle">x[&#x27;a&#x27;] x[&#x27;b&#x27;] x[&#x27;N&#x27;]</text>
<text class="s m" x="316" y="119">3000 __getitem__</text>
<path class="ln" d="M170,132 V150" marker-end="url(#d155a)"/>
<rect class="bxa" x="40" y="152" width="260" height="36" rx="4"/>
<text class="mono" x="170" y="175" text-anchor="middle">integrate_f(a, b, N)</text>
<text class="s m" x="316" y="175">1000 calls</text>
<path class="ln" d="M170,188 V206" marker-end="url(#d155a)"/>
<rect class="bxa" x="40" y="208" width="260" height="36" rx="4"/>
<text x="170" y="231" text-anchor="middle">f(x): inner math</text>
<text class="s m" x="316" y="231">552,423 calls</text>
<path class="ln dash" d="M40,170 H24 V58 H38" marker-end="url(#d155a)"/>
<text class="s wa" x="40" y="272">617,888 calls in all · 50 ms</text>
<text class="s m" x="40" y="292">dashed: back for the next row</text>
</svg>
<figcaption>apply(axis=1) runs this whole Python chain once per row, so the call counts grow with the rows.</figcaption>
</figure>

- "By far the majority of time is spend inside either integrate_f or f" — the profilers point at your function plus the Series boxing.
- Plain Cython: 46.5ms. "This has improved the performance compared to the pure Python approach by one-third."
- Declaring C types: "Annotating the functions with C types yields an over ten times performance improvement compared to the original Python implementation." → 7.07ms.
- Using ndarray: "Looping over an ndarray is faster in Cython than looping over a Series object. Since apply_integrate_f is typed to accept an np.ndarray, Series.to_numpy() calls are needed." → 775us.
- Disabling compiler directives: 667us.
- Numba: `roll.apply(f, engine='numba', raw=True)` → 1.23s first, 188ms cached. `compute_numba(df)` → "1000 loops, best of 3: 798 us per loop."
- Vectorized beats are numeric: apply with numba 797us vs `df['a'] * 2` 233us vs `numba.vectorize(df['a'].to_numpy())` 145us.

<figure class="dg">
<svg viewBox="0 0 470 354" role="img" aria-label="Log-scale bars. For integrate_f on 1000 rows: Python apply 50 ms, plain Cython 46.5 ms, typed Cython 7.07 ms, Cython over ndarrays 775 microseconds, boundscheck off 667, Numba 798. For doubling a column: apply with numba 797 microseconds, df a times 2 233, numba.vectorize 145."><title>Log-scale bars. For integrate_f on 1000 rows: Python apply 50 ms, plain Cython 46.5 ms, typed Cython 7.07 ms, Cython over ndarrays 775 microseconds, boundscheck off 667, Numba 798. For doubling a column: apply with numba 797 microseconds, df a times 2 233, numba.vectorize 145.</title><desc>Each step of the ladder removes one Python cost; the biggest drops come from C types and from looping over ndarrays instead of a Series.</desc>
<text class="h" x="20" y="22">Time per run, log scale</text>
<text class="s m" x="20" y="42">integrate_f on 1000 rows</text>
<text class="s m" x="20" y="216">doubling column a (another job)</text>
<line class="gr" x1="150" y1="46" x2="150" y2="198"/>
<line class="gr" x1="150" y1="222" x2="150" y2="300"/>
<text class="s m" x="150" y="318" text-anchor="middle">0.1 ms</text>
<line class="gr" x1="240" y1="46" x2="240" y2="198"/>
<line class="gr" x1="240" y1="222" x2="240" y2="300"/>
<text class="s m" x="240" y="318" text-anchor="middle">1 ms</text>
<line class="gr" x1="330" y1="46" x2="330" y2="198"/>
<line class="gr" x1="330" y1="222" x2="330" y2="300"/>
<text class="s m" x="330" y="318" text-anchor="middle">10 ms</text>
<line class="gr" x1="420" y1="46" x2="420" y2="198"/>
<line class="gr" x1="420" y1="222" x2="420" y2="300"/>
<text class="s m" x="420" y="318" text-anchor="middle">100 ms</text>
<text class="s" x="20" y="63">Python apply</text>
<rect class="bxw" x="150" y="52" width="242.907" height="14" rx="2"/>
<text class="s" x="398.907" y="63">50 ms</text>
<text class="s" x="20" y="87">plain Cython</text>
<rect class="bxw" x="150" y="76" width="240.071" height="14" rx="2"/>
<text class="s" x="396.071" y="87">46.5 ms</text>
<text class="s" x="20" y="111">typed Cython</text>
<rect class="bx" x="150" y="100" width="166.448" height="14" rx="2"/>
<text class="s" x="322.448" y="111">7.07 ms</text>
<text class="s" x="20" y="135">Cython ndarray</text>
<rect class="bxa" x="150" y="124" width="80.0372" height="14" rx="2"/>
<text class="s" x="236.037" y="135">775 µs</text>
<text class="s" x="20" y="159">no boundscheck</text>
<rect class="bxo" x="150" y="148" width="74.1713" height="14" rx="2"/>
<text class="s" x="230.171" y="159">667 µs</text>
<text class="s" x="20" y="183">Numba</text>
<rect class="bxa" x="150" y="172" width="81.1803" height="14" rx="2"/>
<text class="s" x="237.18" y="183">798 µs</text>
<text class="s" x="20" y="237">apply + numba</text>
<rect class="bxa" x="150" y="226" width="81.1312" height="14" rx="2"/>
<text class="s" x="237.131" y="237">797 µs</text>
<text class="s mono" x="20" y="261">df[&#x27;a&#x27;] * 2</text>
<rect class="bxo" x="150" y="250" width="33.062" height="14" rx="2"/>
<text class="s" x="189.062" y="261">233 µs</text>
<text class="s mono" x="20" y="285">numba.vectorize</text>
<rect class="bxo" x="150" y="274" width="14.5231" height="14" rx="2"/>
<text class="s" x="170.523" y="285">145 µs</text>
<text class="s m" x="20" y="342">each grid step is 10× more time</text>
</svg>
<figcaption>Each step of the ladder removes one Python cost; the biggest drops come from C types and from looping over ndarrays instead of a Series.</figcaption>
</figure>

- Numba object mode: "If you try to @jit a function that contains unsupported Python or NumPy code, compilation will revert object mode which will mostly likely not speed up your function."

### Source 3: https://pandas.pydata.org/docs/user_guide/gotchas.html
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "Mutating with User Defined Function (UDF) methods: DataFrame.apply() iterates internally; substituting a UDF with a mutating inside is a no-no."
- The row you pass to a UDF is a temporary, so assignments inside the UDF disappear silently — the classic "it did not work" bug.
- "In general, avoid mutating inside a UDF; it is a common source of hard-to-find bugs."

<figure class="dg">
<svg viewBox="0 0 460 264" role="img" aria-label="A DataFrame with int column a holding 1, 2, 3 and float column b. Inside apply, f sets row a to 0 (the mixed row holds floats), but the row is a copy, so df after apply still holds 1, 2, 3. With one dtype, pandas 3 makes the row read-only and raises ValueError."><title>A DataFrame with int column a holding 1, 2, 3 and float column b. Inside apply, f sets row a to 0 (the mixed row holds floats), but the row is a copy, so df after apply still holds 1, 2, 3. With one dtype, pandas 3 makes the row read-only and raises ValueError.</title><desc>The row given to your function is not the frame itself, so writing to it never changes df.</desc>
<defs><marker id="d155c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Mutating the row inside apply()</text>
<text class="s mono" x="20" y="44">def f(row): row[&#x27;a&#x27;] = 0</text>
<text class="s m" x="20" y="68">df before</text>
<text class="s m" x="222" y="68">row 0 inside f</text>
<text class="s m" x="360" y="68">df after</text>
<text class="s m" x="45" y="88" text-anchor="middle">a</text>
<text class="s m" x="100" y="88" text-anchor="middle">b</text>
<text class="s m" x="380" y="88" text-anchor="middle">a</text>
<text class="s m" x="425" y="88" text-anchor="middle">b</text>
<rect class="bx" x="20" y="94" width="50" height="28" rx="0"/>
<text class="mono" x="45" y="113" text-anchor="middle">1</text>
<rect class="bx" x="70" y="94" width="60" height="28" rx="0"/>
<text class="mono" x="100" y="113" text-anchor="middle">4.0</text>
<rect class="bxo" x="360" y="94" width="40" height="28" rx="0"/>
<text class="mono" x="380" y="113" text-anchor="middle">1</text>
<rect class="bx" x="400" y="94" width="50" height="28" rx="0"/>
<text class="mono" x="425" y="113" text-anchor="middle">4.0</text>
<rect class="bx" x="20" y="122" width="50" height="28" rx="0"/>
<text class="mono" x="45" y="141" text-anchor="middle">2</text>
<rect class="bx" x="70" y="122" width="60" height="28" rx="0"/>
<text class="mono" x="100" y="141" text-anchor="middle">5.0</text>
<rect class="bxo" x="360" y="122" width="40" height="28" rx="0"/>
<text class="mono" x="380" y="141" text-anchor="middle">2</text>
<rect class="bx" x="400" y="122" width="50" height="28" rx="0"/>
<text class="mono" x="425" y="141" text-anchor="middle">5.0</text>
<rect class="bx" x="20" y="150" width="50" height="28" rx="0"/>
<text class="mono" x="45" y="169" text-anchor="middle">3</text>
<rect class="bx" x="70" y="150" width="60" height="28" rx="0"/>
<text class="mono" x="100" y="169" text-anchor="middle">6.0</text>
<rect class="bxo" x="360" y="150" width="40" height="28" rx="0"/>
<text class="mono" x="380" y="169" text-anchor="middle">3</text>
<rect class="bx" x="400" y="150" width="50" height="28" rx="0"/>
<text class="mono" x="425" y="169" text-anchor="middle">6.0</text>
<path class="ln" d="M130,108 H218" marker-end="url(#d155c)"/>
<text class="s m" x="174" y="102" text-anchor="middle">copy</text>
<rect class="bxw" x="222" y="94" width="100" height="28" rx="0"/>
<text class="mono" x="272" y="113" text-anchor="middle">a: 0.0</text>
<rect class="bx" x="222" y="122" width="100" height="28" rx="0"/>
<text class="mono" x="272" y="141" text-anchor="middle">b: 4.0</text>
<text class="s wa" x="222" y="172">changed, then</text>
<text class="s wa" x="222" y="188">thrown away</text>
<text class="s ok" x="360" y="196">a unchanged</text>
<text class="s wa" x="20" y="230">int + float df: the change is lost, no error</text>
<text class="s m" x="20" y="252">one-dtype df: row is read-only → ValueError</text>
</svg>
<figcaption>The row given to your function is not the frame itself, so writing to it never changes df.</figcaption>
</figure>


## The single fact
**50ms apply() with 617,888 calls on 1000 rows teach the story: Python-loop cost. Vectorize first, then to_numpy() + Cython/numba; mutate nothing.**

## Source list
1. `basics.md` — the four function-application tiers, apply() as the flexibility-not-speed loop
2. `enhancingperf.md` — the 50ms → 46.5ms → 7.07ms → 775us → 667us spread, %prun call counts, Numba 798us
3. `gotchas.md` — mutating inside a UDF is a no-no; the row is a copy

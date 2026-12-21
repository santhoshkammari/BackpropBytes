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

<figure class="dg">
<svg viewBox="0 0 500 238" role="img" aria-label="Call counts from the profile of apply on 1000 rows: f 552,423 calls, about 552 per row; other calls 42,367; isinstance 19,098; Series getitem 3000, which is 3 per row; integrate_f 1000, one per row."><title>Call counts from the profile of apply on 1000 rows: f 552,423 calls, about 552 per row; other calls 42,367; isinstance 19,098; Series getitem 3000, which is 3 per row; integrate_f 1000, one per row.</title><desc>Most calls are your inner math, but each row also pays 3 Series lookups and about 19 type checks.</desc>
<text class="h" x="20" y="22">%prun: 617,888 calls for 1000 rows</text>
<text class="s m" x="20" y="44">function</text>
<text class="s m" x="160" y="44">calls</text>
<text class="s m" x="490" y="44" text-anchor="end">per row</text>
<text class="s mono" x="20" y="65">f</text>
<rect class="bxa" x="160" y="54" width="220" height="14" rx="2"/>
<text class="s" x="386" y="65">552,423</text>
<text class="s" x="490" y="65" text-anchor="end">552</text>
<text class="s mono" x="20" y="91">other</text>
<rect class="bx" x="160" y="80" width="16.8725" height="14" rx="2"/>
<text class="s" x="182.872" y="91">42,367</text>
<text class="s" x="490" y="91" text-anchor="end">42</text>
<text class="s mono" x="20" y="117">isinstance</text>
<rect class="bx" x="160" y="106" width="7.60569" height="14" rx="2"/>
<text class="s" x="173.606" y="117">19,098</text>
<text class="s" x="490" y="117" text-anchor="end">19</text>
<text class="s mono" x="20" y="143">__getitem__</text>
<rect class="bxw" x="160" y="132" width="2" height="14" rx="2"/>
<text class="s wa" x="168" y="143">3,000</text>
<text class="s wa" x="490" y="143" text-anchor="end">3</text>
<text class="s mono" x="20" y="169">integrate_f</text>
<rect class="bxa" x="160" y="158" width="2" height="14" rx="2"/>
<text class="s" x="168" y="169">1,000</text>
<text class="s" x="490" y="169" text-anchor="end">1</text>
<text class="s m" x="20" y="206">other = every remaining call</text>
<text class="s wa" x="20" y="226">3 per row: x[&#x27;a&#x27;], x[&#x27;b&#x27;], x[&#x27;N&#x27;]</text>
</svg>
<figcaption>Most calls are your inner math, but each row also pays 3 Series lookups and about 19 type checks.</figcaption>
</figure>

- "By far the majority of time is spend inside either integrate_f or f, hence we'll concentrate our efforts cythonizing these two functions."
- Plain Cython 46.5ms; typed 7.07ms; "Annotating the functions with C types yields an over ten times performance improvement compared to the original Python implementation."
- ndarray: "Looping over an ndarray is faster in Cython than looping over a Series object." `apply_integrate_f(df['a'].to_numpy(), df['b'].to_numpy(), df['N'].to_numpy())` → "775 us +- 1.58 us per loop".

<figure class="dg">
<svg viewBox="0 0 460 314" role="img" aria-label="Top: apply builds a Series for each row and looks up a, b and N one by one, three lookups of boxed values per row, 50 ms. Bottom: to_numpy gives three raw arrays a, b and N, and a typed Cython loop reads a[i], b[i] and N[i] directly, 775 microseconds."><title>Top: apply builds a Series for each row and looks up a, b and N one by one, three lookups of boxed values per row, 50 ms. Bottom: to_numpy gives three raw arrays a, b and N, and a typed Cython loop reads a[i], b[i] and N[i] directly, 775 microseconds.</title><desc>The fix is to stop making a Series per row: pass whole columns as arrays and let compiled code walk index i.</desc>
<defs><marker id="d156b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Row as Series vs columns as arrays</text>
<text class="s m" x="20" y="46">apply(axis=1): one Series per row</text>
<rect class="bxw" x="20" y="56" width="40" height="24" rx="0"/>
<text class="s mono" x="40" y="73" text-anchor="middle">a</text>
<rect class="bxw" x="60" y="56" width="80" height="24" rx="0"/>
<text class="s mono" x="100" y="73" text-anchor="middle">a[i]</text>
<rect class="bxw" x="20" y="80" width="40" height="24" rx="0"/>
<text class="s mono" x="40" y="97" text-anchor="middle">b</text>
<rect class="bxw" x="60" y="80" width="80" height="24" rx="0"/>
<text class="s mono" x="100" y="97" text-anchor="middle">b[i]</text>
<rect class="bxw" x="20" y="104" width="40" height="24" rx="0"/>
<text class="s mono" x="40" y="121" text-anchor="middle">N</text>
<rect class="bxw" x="60" y="104" width="80" height="24" rx="0"/>
<text class="s mono" x="100" y="121" text-anchor="middle">N[i]</text>
<path class="ln" d="M140,92 H246" marker-end="url(#d156b)"/>
<text class="s mono" x="150" y="84">x[&#x27;a&#x27;] …</text>
<rect class="bxw" x="250" y="62" width="190" height="60" rx="4"/>
<text class="s" x="345" y="86" text-anchor="middle">lookup + boxed value</text>
<text class="s m" x="345" y="106" text-anchor="middle">× 3 per row × 1000</text>
<text class="s wa" x="20" y="152">50 ms</text>
<line class="gr" x1="20" y1="166" x2="440" y2="166"/>
<text class="s m" x="20" y="190">to_numpy(): three raw arrays</text>
<text class="s mono" x="30" y="217" text-anchor="middle">a</text>
<rect class="bx" x="46" y="200" width="34" height="26" rx="0"/>
<rect class="bx" x="80" y="200" width="34" height="26" rx="0"/>
<rect class="bxa" x="114" y="200" width="34" height="26" rx="0"/>
<rect class="bx" x="148" y="200" width="34" height="26" rx="0"/>
<rect class="bx" x="182" y="200" width="34" height="26" rx="0"/>
<rect class="bx" x="216" y="200" width="34" height="26" rx="0"/>
<rect class="bx" x="250" y="200" width="34" height="26" rx="0"/>
<text class="s m" x="300" y="217">… 999</text>
<text class="s mono" x="30" y="243" text-anchor="middle">b</text>
<rect class="bx" x="46" y="226" width="34" height="26" rx="0"/>
<rect class="bx" x="80" y="226" width="34" height="26" rx="0"/>
<rect class="bxa" x="114" y="226" width="34" height="26" rx="0"/>
<rect class="bx" x="148" y="226" width="34" height="26" rx="0"/>
<rect class="bx" x="182" y="226" width="34" height="26" rx="0"/>
<rect class="bx" x="216" y="226" width="34" height="26" rx="0"/>
<rect class="bx" x="250" y="226" width="34" height="26" rx="0"/>
<text class="s m" x="300" y="243">… 999</text>
<text class="s mono" x="30" y="269" text-anchor="middle">N</text>
<rect class="bx" x="46" y="252" width="34" height="26" rx="0"/>
<rect class="bx" x="80" y="252" width="34" height="26" rx="0"/>
<rect class="bxa" x="114" y="252" width="34" height="26" rx="0"/>
<rect class="bx" x="148" y="252" width="34" height="26" rx="0"/>
<rect class="bx" x="182" y="252" width="34" height="26" rx="0"/>
<rect class="bx" x="216" y="252" width="34" height="26" rx="0"/>
<rect class="bx" x="250" y="252" width="34" height="26" rx="0"/>
<text class="s m" x="300" y="269">… 999</text>
<rect class="bxo dash" x="112" y="194" width="38" height="90" rx="2"/>
<text class="mono ok" x="131" y="302" text-anchor="middle">i</text>
<text class="s ok" x="350" y="222">C loop reads</text>
<text class="s ok" x="350" y="240">raw values</text>
<text class="s ok" x="350" y="262">775 µs</text>
</svg>
<figcaption>The fix is to stop making a Series per row: pass whole columns as arrays and let compiled code walk index i.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 460 312" role="img" aria-label="Decision order: if a vectorized op exists, use it, like df a times 2 at 233 microseconds. Else if it is a lookup or swap, use map or replace. Else if you need a custom loop, use to_numpy plus Cython or Numba, under 1 ms. Only then fall back to apply with axis 1 at 50 ms."><title>Decision order: if a vectorized op exists, use it, like df a times 2 at 233 microseconds. Else if it is a lookup or swap, use map or replace. Else if you need a custom loop, use to_numpy plus Cython or Numba, under 1 ms. Only then fall back to apply with axis 1 at 50 ms.</title><desc>Ask the questions top to bottom and stop at the first yes; apply(axis=1) is what is left at the end.</desc>
<defs><marker id="d156c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d156c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Pick the fix, in this order</text>
<rect class="bx" x="20" y="40" width="220" height="44" rx="4"/>
<text x="130" y="67" text-anchor="middle">vectorized op exists?</text>
<path class="la" d="M240,62 H276" marker-end="url(#d156c2)"/>
<text class="s ac" x="258" y="53" text-anchor="middle">yes</text>
<rect class="bxo" x="280" y="40" width="160" height="44" rx="4"/>
<text x="360" y="59" text-anchor="middle">use it</text>
<text class="s m" x="360" y="76" text-anchor="middle">df[&#x27;a&#x27;] * 2: 233 µs</text>
<path class="ln" d="M130,84 V110" marker-end="url(#d156c1)"/>
<text class="s m" x="138" y="101">no</text>
<rect class="bx" x="20" y="112" width="220" height="44" rx="4"/>
<text x="130" y="139" text-anchor="middle">lookup or swap values?</text>
<path class="la" d="M240,134 H276" marker-end="url(#d156c2)"/>
<text class="s ac" x="258" y="125" text-anchor="middle">yes</text>
<rect class="bxo" x="280" y="112" width="160" height="44" rx="4"/>
<text x="360" y="131" text-anchor="middle">map / replace</text>
<text class="s m" x="360" y="148" text-anchor="middle">with a dict</text>
<path class="ln" d="M130,156 V182" marker-end="url(#d156c1)"/>
<text class="s m" x="138" y="173">no</text>
<rect class="bx" x="20" y="184" width="220" height="44" rx="4"/>
<text x="130" y="211" text-anchor="middle">need a custom loop?</text>
<path class="la" d="M240,206 H276" marker-end="url(#d156c2)"/>
<text class="s ac" x="258" y="197" text-anchor="middle">yes</text>
<rect class="bxo" x="280" y="184" width="160" height="44" rx="4"/>
<text x="360" y="203" text-anchor="middle">to_numpy() + loop</text>
<text class="s m" x="360" y="220" text-anchor="middle">Cython/Numba: &lt;1 ms</text>
<path class="ln" d="M130,228 V254" marker-end="url(#d156c1)"/>
<text class="s m" x="138" y="245">no</text>
<rect class="bxw" x="20" y="256" width="220" height="44" rx="4"/>
<text class="mono" x="130" y="275" text-anchor="middle">apply(axis=1)</text>
<text class="s wa" x="130" y="292" text-anchor="middle">last resort: 50 ms</text>
</svg>
<figcaption>Ask the questions top to bottom and stop at the first yes; apply(axis=1) is what is left at the end.</figcaption>
</figure>


## The single fact
**617,888 calls for 1000 rows — the tax is 3 Series `__getitem__`s per row. Fix order: vectorize, then map/replace, then to_numpy() + loop.**

## Source list
1. `enhancingperf.md` — the %prun forensic report, the 50ms → 775us ladder, Numba 798us
2. `basics.md` — the four tiers, "When a vectorized equivalent exists..." rule
3. `gotchas.md` — mutating inside a UDF is a no-no; Series float-boxing tax; to_numpy() fix

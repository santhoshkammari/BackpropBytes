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

<figure class="dg">
<svg viewBox="0 0 480 392" role="img" aria-label="Worked run of midpoint with f(x) = x squared, a=0, b=1, n=4: map yields 0.015625, 0.140625, 0.390625, 0.765625 one at a time; reduce adds them into res: 0, 0.015625, 0.15625, 0.546875, 1.3125; h times s gives 0.328125. np.sum(f(x)) gives the same 1.3125 in one call."><title>Worked run of midpoint with f(x) = x squared, a=0, b=1, n=4: map yields 0.015625, 0.140625, 0.390625, 0.765625 one at a time; reduce adds them into res: 0, 0.015625, 0.15625, 0.546875, 1.3125; h times s gives 0.328125. np.sum(f(x)) gives the same 1.3125 in one call.</title><desc>reduce keeps one running value, res, and adds each mapped value in turn; np.sum(f(x)) gets the same sum in one vectorized call.</desc>
<defs><marker id="d048am0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d048am1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">midpoint(f, 0, 1, 4), f(x) = x²</text>
<text class="s m" x="20" y="42">h = 0.25, x = 0.125 0.375 0.625 0.875</text>
<text class="s" x="148" y="70" text-anchor="middle">map yields e</text>
<text class="s" x="335" y="70" text-anchor="middle">reduce: res</text>
<rect class="bx" x="290" y="78" width="90" height="28" rx="5"/>
<text class="s mono" x="335" y="96.2" text-anchor="middle">0</text>
<text class="s m" x="386" y="97">start</text>
<text class="s m mono" x="20" y="145">f(0.125)</text>
<rect class="bxa" x="100" y="126" width="96" height="28" rx="5"/>
<text class="s mono" x="148" y="144.2" text-anchor="middle">0.015625</text>
<path class="la" d="M196,140 H288" marker-end="url(#d048am1)"/>
<text class="s ac" x="242" y="135" text-anchor="middle">+</text>
<rect class="bx" x="290" y="126" width="90" height="28" rx="5"/>
<text class="s mono" x="335" y="144.2" text-anchor="middle">0.015625</text>
<path class="ln" d="M335,106 V124" marker-end="url(#d048am0)"/>
<text class="s m mono" x="20" y="193">f(0.375)</text>
<rect class="bxa" x="100" y="174" width="96" height="28" rx="5"/>
<text class="s mono" x="148" y="192.2" text-anchor="middle">0.140625</text>
<path class="la" d="M196,188 H288" marker-end="url(#d048am1)"/>
<text class="s ac" x="242" y="183" text-anchor="middle">+</text>
<rect class="bx" x="290" y="174" width="90" height="28" rx="5"/>
<text class="s mono" x="335" y="192.2" text-anchor="middle">0.15625</text>
<path class="ln" d="M335,154 V172" marker-end="url(#d048am0)"/>
<text class="s m mono" x="20" y="241">f(0.625)</text>
<rect class="bxa" x="100" y="222" width="96" height="28" rx="5"/>
<text class="s mono" x="148" y="240.2" text-anchor="middle">0.390625</text>
<path class="la" d="M196,236 H288" marker-end="url(#d048am1)"/>
<text class="s ac" x="242" y="231" text-anchor="middle">+</text>
<rect class="bx" x="290" y="222" width="90" height="28" rx="5"/>
<text class="s mono" x="335" y="240.2" text-anchor="middle">0.546875</text>
<path class="ln" d="M335,202 V220" marker-end="url(#d048am0)"/>
<text class="s m mono" x="20" y="289">f(0.875)</text>
<rect class="bxa" x="100" y="270" width="96" height="28" rx="5"/>
<text class="s mono" x="148" y="288.2" text-anchor="middle">0.765625</text>
<path class="la" d="M196,284 H288" marker-end="url(#d048am1)"/>
<text class="s ac" x="242" y="279" text-anchor="middle">+</text>
<rect class="bxo" x="290" y="270" width="90" height="28" rx="5"/>
<text class="s mono" x="335" y="288.2" text-anchor="middle">1.3125</text>
<path class="ln" d="M335,250 V268" marker-end="url(#d048am0)"/>
<path class="ln" d="M335,302 V324" marker-end="url(#d048am0)"/>
<text class="s m" x="345" y="318">× h</text>
<rect class="bxo" x="255" y="326" width="160" height="28" rx="5"/>
<text class="s mono" x="335" y="344.2" text-anchor="middle">0.328125 ≈ 1/3</text>
<text class="s" x="20" y="382">np.sum(f(x)): one C call, same 1.3125</text>
</svg>
<figcaption>reduce keeps one running value, res, and adds each mapped value in turn; np.sum(f(x)) gets the same sum in one vectorized call.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 308" role="img" aria-label="Pipeline on four samples 3, -1, 2, -4: map f(x) = 2x gives 6, -2, 4, -8; filter keeps values above 0, so 6 and 4 stay; reduce sums them to 10."><title>Pipeline on four samples 3, -1, 2, -4: map f(x) = 2x gives 6, -2, 4, -8; filter keeps values above 0, so 6 and 4 stay; reduce sums them to 10.</title><desc>map keeps the count, filter drops the items that fail the gate, and reduce folds what is left into one number.</desc>
<defs><marker id="d048bm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d048bm1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">map → filter → reduce on 4 samples</text>
<text class="s m" x="20" y="60">samples</text>
<text class="s m" x="20" y="130">features</text>
<text class="s m" x="20" y="200">kept</text>
<text class="s m" x="20" y="270">loss</text>
<rect class="bx" x="146" y="40" width="44" height="30" rx="3"/>
<text class="mono" x="168" y="59.9" text-anchor="middle">3</text>
<rect class="bx" x="196" y="40" width="44" height="30" rx="3"/>
<text class="mono" x="218" y="59.9" text-anchor="middle">-1</text>
<rect class="bx" x="246" y="40" width="44" height="30" rx="3"/>
<text class="mono" x="268" y="59.9" text-anchor="middle">2</text>
<rect class="bx" x="296" y="40" width="44" height="30" rx="3"/>
<text class="mono" x="318" y="59.9" text-anchor="middle">-4</text>
<rect class="bxa" x="146" y="110" width="44" height="30" rx="3"/>
<text class="mono" x="168" y="129.9" text-anchor="middle">6</text>
<rect class="bxw" x="196" y="110" width="44" height="30" rx="3"/>
<text class="mono" x="218" y="129.9" text-anchor="middle">-2</text>
<rect class="bxa" x="246" y="110" width="44" height="30" rx="3"/>
<text class="mono" x="268" y="129.9" text-anchor="middle">4</text>
<rect class="bxw" x="296" y="110" width="44" height="30" rx="3"/>
<text class="mono" x="318" y="129.9" text-anchor="middle">-8</text>
<rect class="bxo" x="146" y="180" width="44" height="30" rx="3"/>
<text class="mono" x="168" y="199.9" text-anchor="middle">6</text>
<rect class="bx dash" x="196" y="180" width="44" height="30" rx="3"/>
<rect class="bxo" x="246" y="180" width="44" height="30" rx="3"/>
<text class="mono" x="268" y="199.9" text-anchor="middle">4</text>
<rect class="bx dash" x="296" y="180" width="44" height="30" rx="3"/>
<rect class="bxo" x="146" y="250" width="194" height="30" rx="3"/>
<text class="mono" x="243" y="269.9" text-anchor="middle">10</text>
<path class="la" d="M243,72 V108" marker-end="url(#d048bm1)"/>
<text class="s" x="354" y="87">map: f(x) = 2x</text>
<text class="s m" x="354" y="103">4 in, 4 out</text>
<path class="la" d="M243,142 V178" marker-end="url(#d048bm1)"/>
<text class="s" x="354" y="157">filter: x &gt; 0</text>
<text class="s m" x="354" y="173">4 in, 2 out</text>
<path class="la" d="M243,212 V248" marker-end="url(#d048bm1)"/>
<text class="s" x="354" y="227">reduce: sum</text>
<text class="s m" x="354" y="243">2 in, 1 out</text>
<text class="s m" x="20" y="300">f and the gate are example choices</text>
</svg>
<figcaption>map keeps the count, filter drops the items that fail the gate, and reduce folds what is left into one number.</figcaption>
</figure>

## Source list

1. `numpy-functional-routines.md` — NumPy functional primitives: vectorize, frompyfunc, piecewise
2. `mapreduce4sci-integration.md` — integration examples: map+reduce → np.sum + f(x)
3. `realpython-higher-order-fp.md` — ML worldview: map features, filter samples, reduce to scalar

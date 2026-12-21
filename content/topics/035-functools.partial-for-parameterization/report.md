# 035 — functools.partial for parameterization

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`functools.partial(f, *args, **keywords)` returns an object that, when called, behaves like `f(*args, *new_args, **new_kw)` — the memoized arguments are prepended, the new ones appended, the keywords merged (new overrides memoized it is). Parameterize a function without writing a closure.

<figure class="dg">
<svg viewBox="0 0 500 228" role="img" aria-label="partial merge table. Stored args (1, 2) plus call args (5,) give (1, 2, 5). Stored keywords c=3, d=4 updated with call keyword d=9 give c=3, d=9."><title>partial merge table. Stored args (1, 2) plus call args (5,) give (1, 2, 5). Stored keywords c=3, d=4 updated with call keyword d=9 give c=3, d=9.</title><desc>Stored positional args go first and call args are added after; call keywords update the stored ones, so d=9 wins.</desc>
<text class="s mono" x="20" y="24">p = partial(f, 1, 2, c=3, d=4)</text>
<text class="s mono" x="20" y="44">p(5, d=9)  →  f(1, 2, 5, c=3, d=9)</text>
<text class="s m" x="175" y="78" text-anchor="middle">stored in p</text>
<text class="s m" x="310" y="78" text-anchor="middle">at call</text>
<text class="s m" x="435" y="78" text-anchor="middle">sent to f</text>
<text x="20" y="111">args</text>
<rect class="bxa" x="110" y="88" width="130" height="36" rx="5"/>
<text class="mono" x="175" y="111" text-anchor="middle">(1, 2)</text>
<text class="l" x="250" y="112" text-anchor="middle">+</text>
<rect class="bx" x="260" y="88" width="100" height="36" rx="5"/>
<text class="mono" x="310" y="111" text-anchor="middle">(5,)</text>
<text class="l" x="370" y="112" text-anchor="middle">=</text>
<rect class="bxo" x="380" y="88" width="110" height="36" rx="5"/>
<text class="mono" x="435" y="111" text-anchor="middle">(1, 2, 5)</text>
<text x="20" y="169">keywords</text>
<rect class="bxa" x="110" y="146" width="130" height="36" rx="5"/>
<text class="mono" x="175" y="169" text-anchor="middle">{c:3, d:4}</text>
<text class="l" x="250" y="170" text-anchor="middle">+</text>
<rect class="bx" x="260" y="146" width="100" height="36" rx="5"/>
<text class="mono" x="310" y="169" text-anchor="middle">{d:9}</text>
<text class="l" x="370" y="170" text-anchor="middle">=</text>
<rect class="bxo" x="380" y="146" width="110" height="36" rx="5"/>
<text class="mono" x="435" y="169" text-anchor="middle">{c:3, d:9}</text>
<text class="s wa" x="20" y="214">same key: the call wins, d=4 becomes d=9</text>
</svg>
<figcaption>Stored positional args go first and call args are added after; call keywords update the stored ones, so d=9 wins.</figcaption>
</figure>

---

## Deep reads

### Source 1: CPython `Modules/_functools.c` — `partialobject` implementation
**URL:** https://github.com/python/cpython/blob/v3.10.7/Modules/_functools.c

- `partialobject` struct: `PyObject_HEAD` + `fn` (function), `args` (tuple), `kw` (dict), `dict`, `weakreflist`, `vectorcall`.
- `partial_new`: if the wrapped function is itself a partial, the args and keywords are merged into the new object (flattening).
- `partial_call`: merges kwargs via copy and positional args via `PySequence_Concat`, then calls `pto->fn`.
- `partial_setvectorcall`: if the wrapped function supports vectorcall, use the much faster `partial_vectorcall` fast path — this avoids the `PySequence_Concat` copy.
- The note that nested partials merge: `partial(partial(f, 1), 2)` → `_partial_new` flattens `tot_args = (1, 2)`.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="A partial wrapping another partial: the outer one has args (2,) and the inner one has func f and args (1,). CPython flattens them into one partial with func f and args (1, 2)."><title>A partial wrapping another partial: the outer one has args (2,) and the inner one has func f and args (1,). CPython flattens them into one partial with func f and args (1, 2).</title><desc>Wrapping a partial in a partial does not stack layers: the args merge into one object that calls f directly.</desc>
<defs><marker id="d044a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="24">q = partial(partial(f, 1), 2)</text>
<rect class="bx" x="20" y="44" width="210" height="140" rx="6"/>
<text class="s" x="32" y="64">outer partial</text>
<text class="s mono" x="32" y="84">args = (2,)</text>
<text class="s mono" x="32" y="104">func =</text>
<rect class="bx" x="40" y="114" width="170" height="56" rx="5"/>
<text class="s" x="125" y="136" text-anchor="middle">inner partial</text>
<text class="s mono" x="125" y="157" text-anchor="middle">func=f, args=(1,)</text>
<path class="la" d="M230,114 H286" marker-end="url(#d044a)"/>
<text class="s ac" x="258" y="106" text-anchor="middle">flatten</text>
<rect class="bxo" x="290" y="74" width="170" height="80" rx="6"/>
<text class="s" x="375" y="96" text-anchor="middle">one partial</text>
<text class="s mono" x="375" y="118" text-anchor="middle">func = f</text>
<text class="s mono" x="375" y="138" text-anchor="middle">args = (1, 2)</text>
<text class="s m" x="375" y="184" text-anchor="middle">q(3) calls f(1, 2, 3) once</text>
</svg>
<figcaption>Wrapping a partial in a partial does not stack layers: the args merge into one object that calls f directly.</figcaption>
</figure>

### Source 2: CPython `Lib/functools.py` — pure-Python reference
**URL:** https://github.com/python/cpython/blob/main/Lib/functools.py

- `partial.__call__(*args, **kw)` → `self.func(*self.args, *args, **newkeywords)` where `newkeywords = self.keywords.copy())); newkeywords.update(kw)`. The memoized keywords update with the new ones (new keywords win).
- **3.14 `Placeholder` protocol:** `_partial_prepare_merger(args)` builds an `itemgetter` from the positions of `Placeholder` markers; `_merger` applies the positions to reconstruct a full argument list.
- **Pickling:** `partial.__reduce__` returns `(type(self), (self.func,), (self.func, self.args, self.keywords, self.__dict__))` — so partial objects are picklable with their state.
- **Method support:** `partial.__get__` returns `MethodType(self, obj)` — partial objects work in classes.

<figure class="dg">
<svg viewBox="0 0 480 212" role="img" aria-label="partial(pow, Placeholder, 2) stores a hole and the value 2. Calling p(5) puts 5 into the hole, so it runs pow(5, 2), which is 25."><title>partial(pow, Placeholder, 2) stores a hole and the value 2. Calling p(5) puts 5 into the hole, so it runs pow(5, 2), which is 25.</title><desc>Placeholder leaves a hole in the stored args; the first call argument fills it, so p(5) becomes pow(5, 2).</desc>
<defs><marker id="d044b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d044c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="24">p = partial(pow, Placeholder, 2)   # 3.14+</text>
<text class="s m" x="20" y="69">call</text>
<rect class="bx" x="140" y="48" width="110" height="32" rx="5"/>
<text class="mono" x="195" y="69" text-anchor="middle">p(5)</text>
<path class="la" d="M195,80 V104" marker-end="url(#d044b)"/>
<text class="s ac" x="205" y="96">5 fills the hole</text>
<text class="s m" x="20" y="127">stored</text>
<rect class="bx dash" x="140" y="106" width="110" height="32" rx="5"/>
<text class="s m" x="195" y="127" text-anchor="middle">Placeholder</text>
<rect class="bxa" x="250" y="106" width="60" height="32" rx="5"/>
<text class="mono" x="280" y="127" text-anchor="middle">2</text>
<path class="ln" d="M225,138 V164" marker-end="url(#d044c)"/>
<text class="s m" x="20" y="187">result</text>
<rect class="bxo" x="140" y="166" width="170" height="34" rx="5"/>
<text class="mono" x="225" y="188" text-anchor="middle">pow(5, 2)</text>
<text class="ok" x="322" y="188">= 25</text>
</svg>
<figcaption>Placeholder leaves a hole in the stored args; the first call argument fills it, so p(5) becomes pow(5, 2).</figcaption>
</figure>

### Source 3: Python docs — `partial` semantics and idioms
**URL:** https://docs.python.org/3/library/functools.html

- "Return a new partial object which when called will behave like func called with the positional arguments args and keyword arguments keywords. If more arguments are supplied to the call, they are appended to args. If additional keyword arguments are supplied, they extend and override keywords."
- "The `partial()` is used for partial function application which 'freezes' some portion of a function's arguments and/or keywords resulting in a new object with a simplified signature."
- Example: `basetwo = partial(int, base=2); basetwo('10010')` → 18.
- **scipy curve_fit:** `curve_fit(partial(func, c=10), xdata, ydata)` — the standard answer to "I have a function with fixed parameters".
- **scikit-learn:** `partial(fbeta_score, beta=0.6)` — bind non-varying parameters to a metric function.

## The pattern

`partial` is the "pre-bound function" primitive. You use it when:
- A library needs a callable with a simplified signature (e.g. `score_func` takes `y_true, y_pred`, and you need `beta=0.6`).
- You want `self.args` memoized + new args.
- You need a method (bind `self` implicitly).

`lambda` vs `partial`: `partial` preserves `func`/`args`/`keywords`, pickling, and `__get__` method semantics.

## Source list

1. `cpython-functools-partial.md` — C `_functools` `partialobject`: fn, args, kw, vectorcall fast path
2. `functools-partial-stdlib.md` — Pure-Python `partial.__call__` semantics, `Placeholder`, pickling
3. `functools-partial-idiom.md` — docs: `basetwo = partial(int, base=2)`, scipy, sklearn

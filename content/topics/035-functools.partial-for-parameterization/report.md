# 035 — functools.partial for parameterization

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`functools.partial(f, *args, **keywords)` returns an object that, when called, behaves like `f(*args, *new_args, **new_kw)` — the memoized arguments are prepended, the new ones appended, the keywords merged (new overrides memoized it is). Parameterize a function without writing a closure.

---

## Deep reads

### Source 1: CPython `Modules/_functools.c` — `partialobject` implementation
**URL:** https://github.com/python/cpython/blob/v3.10.7/Modules/_functools.c

- `partialobject` struct: `PyObject_HEAD` + `fn` (function), `args` (tuple), `kw` (dict), `dict`, `weakreflist`, `vectorcall`.
- `partial_new`: if the wrapped function is itself a partial, the args and keywords are merged into the new object (flattening).
- `partial_call`: merges kwargs via copy and positional args via `PySequence_Concat`, then calls `pto->fn`.
- `partial_setvectorcall`: if the wrapped function supports vectorcall, use the much faster `partial_vectorcall` fast path — this avoids the `PySequence_Concat` copy.
- The note that nested partials merge: `partial(partial(f, 1), 2)` → `_partial_new` flattens `tot_args = (1, 2)`.

### Source 2: CPython `Lib/functools.py` — pure-Python reference
**URL:** https://github.com/python/cpython/blob/main/Lib/functools.py

- `partial.__call__(*args, **kw)` → `self.func(*self.args, *args, **newkeywords)` where `newkeywords = self.keywords.copy())); newkeywords.update(kw)`. The memoized keywords update with the new ones (new keywords win).
- **3.14 `Placeholder` protocol:** `_partial_prepare_merger(args)` builds an `itemgetter` from the positions of `Placeholder` markers; `_merger` applies the positions to reconstruct a full argument list.
- **Pickling:** `partial.__reduce__` returns `(type(self), (self.func,), (self.func, self.args, self.keywords, self.__dict__))` — so partial objects are picklable with their state.
- **Method support:** `partial.__get__` returns `MethodType(self, obj)` — partial objects work in classes.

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

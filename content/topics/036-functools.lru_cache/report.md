# 036 — functools.lru_cache

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`functools.lru_cache` is a memoization decorator: it wraps a function with a cache of the most recent `maxsize` calls. Its internals are a dict + a circular doubly-linked list + an RLock. The documented contract is threadsafe metadata, `cache_info()` statistics, and the unwritten rule: cache same-argument results; never cache side-effecting functions.

---

## Deep reads

### Source 1: CPython `functools.py` — `_lru_cache_wrapper` (pure-Python)
**URL:** https://github.com/python/cpython/blob/main/Lib/functools.py

- `lru_cache(maxsize=128, typed=False)` → `_lru_cache_wrapper(user_function, maxsize, typed, _CacheInfo)`.
- Three wrapper cases: `maxsize == 0` (no caching, just `misses += 1`), `maxsize is None` (unbounded), and `maxsize > 0` (bounded LRU).
- **Key construction:** `_make_key(args, kwds, typed)` flattens the key: `key = args; kwds → kwd_mark + items; typed → add types; if len(key)==1 and fasttypes → return key[0]`. `_HashedSeq` guarantees `hash()` is called once per element.
- **Hits:** `link = cache.get(key)` → moved to the FRONT of the circular list, `hits += 1`, return `result`.
- **Misses:** `misses += 1`, call the function, then with lock: if the key is already in the cache (another thread completed during the call) → skip; elif `full` → use the old root (the OLDEST link) and replace its KEY/RESULT with the new ones, unlinking the old key from the dict; else → new link at the front.
- `full = (cache_len() >= maxsize)`.

### Source 2: Python docs — `lru_cache` semantics
**URL:** https://docs.python.org/3/library/functools.html

- "Decorator to wrap a function with a memoizing callable that saves up to the maxsize most recent calls. It can save time when an expensive or I/O bound function is periodically called with the same arguments."
- **Thread safety:** "The cache is threadsafe so that the wrapped function can be used in multiple threads. ... It is possible for the wrapped function to be called more than once if another thread makes an additional call before the initial call has been completed and cached."
- **`typed`:** "If *typed* is set to true, function arguments of different types will be cached separately."
- **`cache_info()`** → `CacheInfo(hits, misses, maxsize, currsize)`. **`cache_clear()`** → clears cache + statistics.
- **Guideline:** "It doesn't make sense to cache functions with side-effects, functions that need to create distinct mutable objects on each call (such as generators and async functions), or impure functions such as time() or random()."
- **Methods:** "If a method is cached, the `self` instance argument is included in the cache."

### Source 3: CPython `_functools.c` — C implementation + 2025 threading refactor
**URL:** https://github.com/python/cpython/blob/main/Modules/_functools.c

- The C version: `from _functools import _lru_cache_wrapper` — the runtime preferred version.
- A 2025 refactor (gh-131757) made bounded LRU caches release the critical section during the wrappee call: 16 threads executing long-CPU-bound work went from 31s to 2.4s.
- The `maxsize=0` case is a passthrough with `misses += 1`.

## The event chain

1. Decorator wraps function.
2. Call → make key → dict lookup.
3. Hit → move link to front, `hits += 1`.
4. Miss → call the function, `misses += 1`, then insert at front; if `full`, evict the oldest (the root) and `del cache[oldkey]`.
5. `cache_info()` reports hits/misses/maxsize/currsize. `cache_clear()` resets everything.

## Source list

1. `functools-lru-cache-stdlib.md` — `_lru_cache_wrapper`: cache, root, dict, RLock, three maxsize cases
2. `functools-lru-cache-docs.md` — docs: threadsafe, cache_info, cache_clear, typed, `__wrapped__`
3. `cpython-functools-lru-c.md` — C `_functools` implementation, 2025 thread-safety refactor

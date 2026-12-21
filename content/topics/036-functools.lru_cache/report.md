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

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="Three calls and the cache keys that make_key builds: f(3) gives the int 3, f(3, b=4) gives a tuple with a mark, and f(3) with typed=True adds the type int."><title>Three calls and the cache keys that make_key builds: f(3) gives the int 3, f(3, b=4) gives a tuple with a mark, and f(3) with typed=True adds the type int.</title><desc>One plain int or str argument becomes the key itself; other calls become a flat tuple, wrapped so its hash is computed once.</desc>
<defs><marker id="d046am0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Building the cache key</text>
<rect class="bx" x="20" y="42" width="150" height="34" rx="5"/>
<text class="mono" x="95" y="63.9" text-anchor="middle">f(3)</text>
<path class="ln" d="M170,59 H216" marker-end="url(#d046am0)"/>
<rect class="bxo" x="220" y="42" width="240" height="34" rx="5"/>
<text class="mono" x="340" y="63.9" text-anchor="middle">3</text>
<text class="s m" x="340" y="94" text-anchor="middle">one int or str: key is the arg</text>
<rect class="bx" x="20" y="114" width="150" height="34" rx="5"/>
<text class="mono" x="95" y="135.9" text-anchor="middle">f(3, b=4)</text>
<path class="ln" d="M170,131 H216" marker-end="url(#d046am0)"/>
<rect class="bxa" x="220" y="114" width="240" height="34" rx="5"/>
<text class="mono" x="340" y="135.9" text-anchor="middle">(3, MARK, 'b', 4)</text>
<text class="s m" x="340" y="166" text-anchor="middle">kwds: a mark, then name, value</text>
<rect class="bx" x="20" y="186" width="150" height="34" rx="5"/>
<text class="mono s" x="95" y="207.2" text-anchor="middle">f(3), typed=True</text>
<path class="ln" d="M170,203 H216" marker-end="url(#d046am0)"/>
<rect class="bxa" x="220" y="186" width="240" height="34" rx="5"/>
<text class="mono" x="340" y="207.9" text-anchor="middle">(3, int)</text>
<text class="s m" x="340" y="238" text-anchor="middle">typed: the types are added</text>
<text class="s" x="240" y="268" text-anchor="middle">tuple keys go in _HashedSeq: hash() runs once</text>
</svg>
<figcaption>One plain int or str argument becomes the key itself; other calls become a flat tuple, wrapped so its hash is computed once.</figcaption>
</figure>

- **Hits:** `link = cache.get(key)` → moved to the FRONT of the circular list, `hits += 1`, return `result`.
- **Misses:** `misses += 1`, call the function, then with lock: if the key is already in the cache (another thread completed during the call) → skip; elif `full` → use the old root (the OLDEST link) and replace its KEY/RESULT with the new ones, unlinking the old key from the dict; else → new link at the front.
- `full = (cache_len() >= maxsize)`.

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="Trace of lru_cache with maxsize 3: after calls 1, 2, 3 the list is root, 1, 2, 3. A hit on 1 moves it to the newest end. A miss on 4 when full stores 4 in the old root, and link 2, the oldest, becomes the new empty root and is deleted from the dict."><title>Trace of lru_cache with maxsize 3: after calls 1, 2, 3 the list is root, 1, 2, 3. A hit on 1 moves it to the newest end. A miss on 4 when full stores 4 in the old root, and link 2, the oldest, becomes the new empty root and is deleted from the dict.</title><desc>The list runs from the oldest link (right after root) to the newest (right before root); a hit moves a link to the newest end, and a full miss reuses the old root and turns the oldest link into the new root.</desc>
<defs><marker id="d046bm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">maxsize=3: oldest → newest</text>
<text class="s" x="20" y="50">after f(1), f(2), f(3): now full</text>
<rect class="bx" x="20" y="60" width="56" height="34" rx="5"/>
<text class="s" x="48" y="81.2" text-anchor="middle">root</text>
<rect class="bx" x="104" y="60" width="44" height="34" rx="5"/>
<text class="mono" x="126" y="81.9" text-anchor="middle">1</text>
<path class="ln" d="M78,77 H102" marker-end="url(#d046bm0)" marker-start="url(#d046bm0)"/>
<rect class="bx" x="176" y="60" width="44" height="34" rx="5"/>
<text class="mono" x="198" y="81.9" text-anchor="middle">2</text>
<path class="ln" d="M150,77 H174" marker-end="url(#d046bm0)" marker-start="url(#d046bm0)"/>
<rect class="bx" x="248" y="60" width="44" height="34" rx="5"/>
<text class="mono" x="270" y="81.9" text-anchor="middle">3</text>
<path class="ln" d="M222,77 H246" marker-end="url(#d046bm0)" marker-start="url(#d046bm0)"/>
<path class="ln dash" d="M270,94 V106 H48 V96" marker-end="url(#d046bm0)"/>
<text class="mono" x="316" y="74">dict: 1 2 3</text>
<text class="s m" x="316" y="92">hits 0  misses 3</text>
<text class="s" x="20" y="135">f(1): hit, link 1 moves to the end</text>
<rect class="bx" x="20" y="145" width="56" height="34" rx="5"/>
<text class="s" x="48" y="166.2" text-anchor="middle">root</text>
<rect class="bx" x="104" y="145" width="44" height="34" rx="5"/>
<text class="mono" x="126" y="166.9" text-anchor="middle">2</text>
<path class="ln" d="M78,162 H102" marker-end="url(#d046bm0)" marker-start="url(#d046bm0)"/>
<rect class="bx" x="176" y="145" width="44" height="34" rx="5"/>
<text class="mono" x="198" y="166.9" text-anchor="middle">3</text>
<path class="ln" d="M150,162 H174" marker-end="url(#d046bm0)" marker-start="url(#d046bm0)"/>
<rect class="bxo" x="248" y="145" width="44" height="34" rx="5"/>
<text class="mono" x="270" y="166.9" text-anchor="middle">1</text>
<path class="ln" d="M222,162 H246" marker-end="url(#d046bm0)" marker-start="url(#d046bm0)"/>
<path class="ln dash" d="M270,179 V191 H48 V181" marker-end="url(#d046bm0)"/>
<text class="mono" x="316" y="159">dict: 1 2 3</text>
<text class="s m" x="316" y="177">hits 1  misses 3</text>
<text class="s" x="20" y="220">f(4): miss, and the cache is full</text>
<rect class="bxw" x="20" y="230" width="56" height="34" rx="5"/>
<text class="s" x="48" y="251.2" text-anchor="middle">root</text>
<rect class="bx" x="104" y="230" width="44" height="34" rx="5"/>
<text class="mono" x="126" y="251.9" text-anchor="middle">3</text>
<path class="ln" d="M78,247 H102" marker-end="url(#d046bm0)" marker-start="url(#d046bm0)"/>
<rect class="bx" x="176" y="230" width="44" height="34" rx="5"/>
<text class="mono" x="198" y="251.9" text-anchor="middle">1</text>
<path class="ln" d="M150,247 H174" marker-end="url(#d046bm0)" marker-start="url(#d046bm0)"/>
<rect class="bxa" x="248" y="230" width="44" height="34" rx="5"/>
<text class="mono" x="270" y="251.9" text-anchor="middle">4</text>
<path class="ln" d="M222,247 H246" marker-end="url(#d046bm0)" marker-start="url(#d046bm0)"/>
<path class="ln dash" d="M270,264 V276 H48 V266" marker-end="url(#d046bm0)"/>
<text class="mono" x="316" y="244">dict: 1 3 4</text>
<text class="s m" x="316" y="262">hits 1  misses 4</text>
<text class="s wa" x="316" y="280">del cache[2]</text>
<text class="s wa" x="48" y="296" text-anchor="middle">was link 2</text>
<text class="s ac" x="270" y="296" text-anchor="middle">was root</text>
</svg>
<figcaption>The list runs from the oldest link (right after root) to the newest (right before root); a hit moves a link to the newest end, and a full miss reuses the old root and turns the oldest link into the new root.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 490" role="img" aria-label="Flow of one call to the bounded wrapper: make the key, take the lock and look up the dict. On a hit, move the link and return. On a miss, count it, release the lock, call the function with no lock held, take the lock again, then skip, evict the oldest, or add a new link, and return the result."><title>Flow of one call to the bounded wrapper: make the key, take the lock and look up the dict. On a hit, move the link and return. On a miss, count it, release the lock, call the function with no lock held, take the lock again, then skip, evict the oldest, or add a new link, and return the result.</title><desc>The user function runs with no lock held, so another thread can compute the same key at the same time; the second lock step checks for that.</desc>
<defs><marker id="d046cm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d046cm1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d046cm2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="140" y="30" width="200" height="32" rx="5"/>
<text class="mono" x="240" y="50.9" text-anchor="middle">make_key(args, kwds)</text>
<path class="ln" d="M240,62 V84" marker-end="url(#d046cm0)"/>
<rect class="bxa" x="110" y="86" width="260" height="32" rx="5"/>
<text class="mono" x="240" y="106.9" text-anchor="middle">lock; cache.get(key)</text>
<path class="lo" d="M190,118 L128,154" marker-end="url(#d046cm1)"/>
<text class="s ok" x="150" y="140" text-anchor="end">hit</text>
<path class="ln" d="M290,118 L352,154" marker-end="url(#d046cm0)"/>
<text class="s" x="330" y="140">miss</text>
<rect class="bxo" x="20" y="158" width="210" height="64" rx="5"/>
<text class="s" x="125" y="178.2" text-anchor="middle">hit: move the link to</text>
<text class="s" x="125" y="194.2" text-anchor="middle">the newest end,</text>
<text class="s" x="125" y="210.2" text-anchor="middle">hits += 1; return</text>
<rect class="bx" x="260" y="158" width="200" height="44" rx="5"/>
<text class="s" x="360" y="176.2" text-anchor="middle">miss: misses += 1</text>
<text class="s" x="360" y="192.2" text-anchor="middle">release the lock</text>
<path class="ln" d="M360,202 V226" marker-end="url(#d046cm0)"/>
<rect class="bxw" x="260" y="228" width="200" height="44" rx="5"/>
<text class="s" x="360" y="246.2" text-anchor="middle">call the function</text>
<text class="s" x="360" y="262.2" text-anchor="middle">no lock is held</text>
<text class="s wa" x="125" y="246" text-anchor="middle">other threads can run</text>
<text class="s wa" x="125" y="262" text-anchor="middle">the same key now</text>
<path class="ln" d="M360,272 V296" marker-end="url(#d046cm0)"/>
<rect class="bx" x="260" y="298" width="200" height="32" rx="5"/>
<text class="s" x="360" y="318.2" text-anchor="middle">take the lock again</text>
<path class="ln" d="M360,330 V346 H90 V366" marker-end="url(#d046cm0)"/>
<path class="ln" d="M240,346 V366" marker-end="url(#d046cm0)"/>
<path class="ln" d="M360,346 H390 V366" marker-end="url(#d046cm0)"/>
<rect class="bx" x="20" y="368" width="140" height="44" rx="5"/>
<text class="s" x="90" y="386.2" text-anchor="middle">key is in cache:</text>
<text class="s" x="90" y="402.2" text-anchor="middle">skip</text>
<rect class="bxw" x="170" y="368" width="140" height="44" rx="5"/>
<text class="s" x="240" y="386.2" text-anchor="middle">full: evict</text>
<text class="s" x="240" y="402.2" text-anchor="middle">the oldest link</text>
<rect class="bxa" x="320" y="368" width="140" height="44" rx="5"/>
<text class="s" x="390" y="386.2" text-anchor="middle">not full: add</text>
<text class="s" x="390" y="402.2" text-anchor="middle">a new link</text>
<path class="ln" d="M90,412 V426 H200 V440" marker-end="url(#d046cm0)"/>
<path class="ln" d="M240,412 V440" marker-end="url(#d046cm0)"/>
<path class="ln" d="M390,412 V426 H280 V440" marker-end="url(#d046cm0)"/>
<rect class="bxo" x="150" y="442" width="180" height="32" rx="5"/>
<text x="240" y="462.9" text-anchor="middle">return result</text>
</svg>
<figcaption>The user function runs with no lock held, so another thread can compute the same key at the same time; the second lock step checks for that.</figcaption>
</figure>

## Source list

1. `functools-lru-cache-stdlib.md` — `_lru_cache_wrapper`: cache, root, dict, RLock, three maxsize cases
2. `functools-lru-cache-docs.md` — docs: threadsafe, cache_info, cache_clear, typed, `__wrapped__`
3. `cpython-functools-lru-c.md` — C `_functools` implementation, 2025 thread-safety refactor

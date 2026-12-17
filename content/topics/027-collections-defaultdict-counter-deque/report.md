# 027 — collections: defaultdict, Counter, deque

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`collections` is a thin Python wrapper around the C module `_collections`, plus pure-Python `OrderedDict` and `Counter` (both dict subclasses). The real story: `deque` is a doubly-linked list of 64-pointer blocks (O(1) at both ends), `defaultdict` is a dict subclass with a `default_factory` and a `__missing__` that inserts, and `Counter` is a dict subclass with counts that return 0 for missing keys *without* inserting them.

---

## Deep reads

### Source 1: CPython `Modules/_collectionsmodule.c` (C source)
**URL:** https://github.com/python/cpython/blob/main/Modules/_collectionsmodule.c

- **deque:** `block *b` — a doubly-linked array node holding 64 object pointers (BLOCKLEN). `dequeobject` has leftblock, rightblock, leftindex, rightindex, len, maxlen, state.
- `deque_append`: "Add item to the right side of the deque. O(1) amortized." `deque_appendleft`: "O(1) amortized." `deque_popleft` and `deque_pop` are both O(1) at their respective ends.
- `deque_rotate`: "Rotate n steps, block-pointer fast path for large n."
- **defaultdict:** a thin C subclass of dict. It adds `default_factory`. `defdict_missing` calls the factory, inserts the value, and returns it. If `default_factory` is None → KeyError. `get()` does NOT use the factory.
- **Counter:** `_count_elements(mapping, iterable)` — `mapping[elem] = mapping_get(elem, 0) + 1`.
- The docs say queuing is "thread-safe, memory efficient appends and pops from either side... with approximately the same O(1) performance in either direction."

### Source 2: `Lib/collections/__init__.py` (pure Python surface)
**URL:** https://github.com/python/cpython/blob/main/Lib/collections/__init__.py

- The `collections` module exposes ChainMap, Counter, OrderedDict, UserDict, UserList, UserString, defaultdict, deque, namedtuple.
- `deque = _collections.deque` — C implementation. `Counter` and `OrderedDict` are defined in pure Python and are subclasses of `dict`.
- `deque` implements `MutableSequence` via `collections.abc.MutableSequence.register(deque)`.
- `defaultdict` is a C subclass exposed directly (`from _collections import defaultdict`).
- `namedtuple` creates a new tuple subclass with named fields via the `collections.namedtuple` machinery.

### Source 3: Python docs — `collections` (official)
**URL:** https://docs.python.org/3/library/collections.html

- The documented behavioral contract: `defaultdict` adds `default_factory` ("calls the factory and inserts the value on missing key"); `Counter` counts hashable items; `deque` supports appending/popping from both ends.
- `Counter.most_common(n)` uses sorted/`_nlargest`. Missing keys of Counter return 0 without inserting.
- `defaultdict.get("missing")` returns None (does not call the factory). `defaultdict["missing"]` inserts.

### Source 4: functools + typing `namedtuple` vs `namedtuple`
**URL:** https://www.dontusethiscode.com/blog/2025-02-26_collections.html

- `Counter` is a dict subclass where Counter('hello') counts letters. `defaultdict` with `defaultdict(int)` auto-creates missing keys. `deque` supports maxlen (circular buffer).
- Counter arithmetic: `c1 + c2`, `c1 & c2` (intersection). Missing keys of Counter are 0 without insertion.

### Source 5: DataFlair — collections module overview
**URL:** https://data-flair.training/blogs/python-collections-module

- `Counter`, `defaultdict`, `OrderedDict` are all subclasses of `dict`.
- `deque` offers O(1) append/pop compared to a list's O(n) for the same operation.
- `namedtuple` creates a tuple subclass with named fields.

## The distinguishing facts

| | Counter | defaultdict | deque |
|---|---|---|---|
| Is it a dict/subclass? | `Counter(dict)` | `defaultdict(dict)` | No — doubly-linked blocks |
| Missing key behavior | Returns 0, does not insert | Inserts factory value | N/A |
| Key order | Dict insertion order | Dict insertion order | Insertion order |
| Best for | Counting | Auto-create keys | O(1) both ends |

## Source list

1. `collections-module-c.md` — CPython `_collectionsmodule.c`: deque block structure, defaultdict __missing__, Counter
2. `cpython-collections-init-source.md` — `Lib/collections/__init__.py`: Counter/OrderedDict are pure-Python dict subclasses
3. `python-docs-collections.md` — Official docs: Counter missing key = 0, not inserted
4. `dutc-collections-fancy.md` — Counter arithmetic, deque maxlen, defaultdict(int)
5. `dataflair-collections-module.md` — Counter/defaultdict/OrderedDict are dict subclasses

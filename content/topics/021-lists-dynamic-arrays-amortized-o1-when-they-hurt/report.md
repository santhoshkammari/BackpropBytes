# 021 — Lists: dynamic arrays, amortized O(1), when they hurt

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A `list` in Python is a C array of `PyObject*` pointers with a head-reserved but shrink-capable over-allocation strategy. The famous claim is "append is O(1) amortized" — the truth is a growth pattern (0, 4, 8, 16, 24, 32, 40, 52, 64, 76, ...) approaching 1.125×, and the costs only appear where the array has to move or shift elements.

---

## Deep reads

### Source 1: CPython `listobject.c` — the resize formula (core source)
**URL:** https://github.com/python/cpython/blob/main/Objects/listobject.c

- A list is literally a C array of `PyObject*` pointers. `list_resize`/`py_list_resize` allocate `new_allocated` slots and `memcpy` the items when the list grows. `PyList_New(size)` allocates via `PyMem_Calloc`.
- **The growth formula:** `new_allocated = ((size_t)newsize + (newsize >> 3) + 6) & ~(size_t)3;` — overallocate `newsize/8 + 6`, rounded to a multiple of 4. The growth pattern is **0, 4, 8, 16, 24, 32, 40, 52, 64, 76, ...**. Note the growth is not a fixed multiplier: it is 1.0→4.0→2.0→1.5→1.33×… asymptotically approaching 1.125×, i.e. the multiplier on an *already-partially-filled* list.
- `list_append_impl` → `_PyList_AppendTakeRef` → `list_resize` when full. If a previous over-allocation absorbs the new element, the fast path (`Py_SET_SIZE`) returns in constant time. The growth pattern gives linear-time amortized behavior over a long sequence of appends.
- Shrinking is guarded. `list_resize` shrinks only if `newsize < allocated/2`. `pop`/`del` only trigger a realloc when more than half the array is free.
- **The C structure:** `PyListObject { PyObject_HEAD; Py_ssize_t ob_size; PyObject **ob_item; Py_ssize_t allocated; }`. `allocated >= size`. `len(list) == ob_size`.

### Source 2: Tim Peters' list growth discussion (core-dev)
**URL:** https://discuss.python.org/t/consider-increase-the-growth-factor-of-list-objects/106622

- Tim Peters' history: the growth factor started by doubling, then 1.5, then was reduced to 1.125 because "too many large lists in real life prematurely ran out of RAM."
- Why 1.125 and not 1.129: "Because .125 is 1/8, and getting an eighth of an int is just a right shift by 3 bits. That's a 'go fast' compromise."
- **Any growth factor over 1.0 gives O(1) amortized.** "2.0 or 1.125 have the same O() behavior, although the hidden constant factor gets larger the smaller the growth factor."
- Exact figures (1M elements, 64-bit): at 1.125, overhead averages 6.25% and **86 resizes**. At 1.25: 12.26% and 49 resizes. At 1.5: 25% and 29. At 2.0: 36.41% and 17.
- mimalloc size classes: the list growth is "perfect for obmalloc" — lists overallocate to a multiple of 4 elements, a multiple of 32 bytes on 64-bit boxes, exactly filling one of obmalloc's 32 pool sizes.

### Source 3: Python Big-O project — list complexity reference
**URL:** https://pythoncomplexity.com/builtins/list/

- `len(l)` is O(1) because the length is stored in the list.
- Insert at index k: O(n-k) amortized. `insert(0, x)` and `pop(0)` are O(n) — the recommended alternative is `collections.deque`.
- `l = l + [x]` in a loop is O(n²) because each step copies everything built so far. `l += t` and `l.extend(t)` add O(len(t)) amortized to the existing object.
- Slice assignment: same length overwrites in place (O(j-i)); different lengths shift everything after.
- Performance best practices: add at the end; build in reverse then reverse once; don't insert(0) or pop(0) in a loop; don't use `x in l` inside another loop.

## When lists hurt

| Case | Cost | Fix |
|---|---|---|
| Append at end | O(1) amortized | Every day |
| Insert/pop at start | O(n) | `collections.deque` |
| `l = l + [x]` in a loop | O(n²) copy per step | `+=` / `extend` |
| `list.insert(k, x)` mid-list | O(n) shift | Use deque for the middle |

The hidden cost is memory: 1.125× amortized over-allocation means ~6.25% average overhead, growing to ~11% worst case. For 100k-element lists that is ~500 bytes/element wasted — the trade that pays for O(1) appends.

## Source list

1. `cpython-listobject-c.md` — CPython listobject.c: growth formula, patterns, shrink guard
2. `listobject-resize.md` — `new_allocated = ((size_t)newsize + (newsize >> 3) + 6) & ~(size_t)3;`
3. `discuss-python-list-scaling.md` — Tim Peters' growth factor history, 86 resizes at 1.125× (1M elements)
4. `cpython-CPython-Internals-list.md` — list internals overview (C array of pointers)
5. `python-big-o-list.md` — Python Big-O: append O(1) amortized, insert O(n), `+=` vs `+`

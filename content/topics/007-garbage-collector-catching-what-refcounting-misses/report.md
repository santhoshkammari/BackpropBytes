# 007 — The Garbage Collector — Catching What Refcounting Misses

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Reference counting fails on reference cycles. The cyclic garbage collector was built to find objects that are unreachable but still referenced in loops. This report grows as we research.

---

## Deep reads

### Source 1: CPython InternalDocs — Garbage Collector Design (official)
**URL:** https://github.com/python/cpython/blob/main/InternalDocs/garbage_collector.md

- **Reference counting is the main algorithm.** CPython counts how many different places reference an object: other objects, global/static C variables, or local C variables. When count hits 0 → deallocate. If it contains references to other objects, their counts are decremented, and they may be deallocated in turn. [checked]
- **The main problem:** reference counting does not handle reference cycles. `container = []; container.append(container); del container` — count never falls to 0. "Therefore it would never be cleaned just by simple reference counting." [checked]
- **The cyclic garbage collector** cleans these cycles once they become unreachable. It's usually called just "GC", even though reference counting is also a form of garbage collection. [checked]
- **Starting in 3.13, CPython contains two GC implementations:** (1) default build — relies on the GIL; (2) free-threaded build — pauses other threads during collection. Both use the same basic algorithms but different data structures. [checked]
- **Memory layout:** In the default build, objects that support GC get two extra fields (`*_gc_next`, `*_gc_prev`) before the normal layout — these form doubly linked lists of all objects tracked by GC. [checked]
- **Identifying cycles algorithm:**
  - The GC starts with candidates to scan.
  - Every object that supports GC gets an extra reference count field `gc_ref` — initialized to the object's real refcount at algorithm start. The GC modifies `gc_ref` and the interpreter won't touch the real refcount.
  - GC iterates over all containers and decrements `gc_ref` of any object that the container references. Uses `tp_traverse` to know what objects are referenced.
  - After all objects scanned, only objects with `gc_ref > 0` have references from outside the candidate set.
  - Having `gc_ref == 0` doesn't imply unreachable — a reachable object can reference it. A re-scan using `tp_traverse` marks `gc_ref == 0` objects as "tentatively unreachable" and moves them to the unreachable list.
  - When the GC encounters a reachable object (`gc_ref > 0`), it traverses and moves it back to reachable list, setting `gc_ref` to 1. This is really a breadth-first search over the object graph. [checked]
  - **No recursion required**, and neither does it require additional memory proportional to the number of objects — the objects themselves contain all the storage the GC algorithms require. [checked]
- **Why moving unreachable objects is better:** The dance leaves objects in order C, B, A. On all subsequent scans, none of them will move. "Since most objects aren't in cycles, this can save an unbounded number of moves across an unbounded number of later collections." [checked]
- **Destroying unreachable objects:** 1) Handle weak references with callbacks. 2) If an object has legacy finalizers (`tp_del`), move it to `gc.garbage`. 3) Call finalizers (`tp_finalize`). 4) Deal with resurrected objects. 5) Clear weak references to unreachable objects. 6) Call `tp_clear` so all internal links are broken and refcounts fall to 0. [checked]
- **Generational optimization:** "Most objects die young" — the weak generational hypothesis. All container objects segregate into three generations. Every new object starts in generation 0. If it survives a collection, it moves to generation 1, then generation 2 where it's surveyed least often. [checked]
- **Thresholds:** `gc.get_threshold()` returns `(2000, 10, 10)`. When allocations - deallocations exceeds `threshold0`, collection starts. Generation 0 examined more than `threshold1` times since gen 1 → gen 1 examined. [checked]
- **Free-threaded build does not use generations.** Every collection scans the entire heap. [checked]
- **Object graph cycles are common:** Exceptions contain tracebacks which contain frames which contain the exception. Module-level functions reference module dict which contains the functions. Instances reference their class which references the module. [checked]
- **Optimization: fat pointers** — `_gc_prev` lowest two bits used for `PREV_MASK_COLLECTING` and `_PyGC_PREV_MASK_FINALIZED` flags. During collection `_gv_prev` stores a copy of the refcount. `_gc_next` lowest bit used for `NEXT_MASK_UNREACHABLE`. [checked]
- **Untracking:** Tuples containing only immutable objects don't need tracking. Empty tuples aren't tracked. Dictionaries are always tracked. `gc.is_tracked()` returns current tracking status. [checked]
- **Optimization: software prefetching** (free-threaded only) — prefetch CPU instructions during mark-alive phase. Enabled if long-lived objects exceed 200,000. Buffer parameters: max 256, low 8, high 16. [checked]

### Source 2: Real Python — Reference count (glossary)
**URL:** https://realpython.com/ref/glossary/reference-count/

- Every object has an associated reference count. When creating a new reference, count increases by one. When a reference is deleted or goes out of scope, count decreases by one.
- **Once the reference count drops to zero, the object is immediately deallocated.** [checked]
- **Since Python 3.12, some objects are immortal** — their reference count is never modified and they're never deallocated. `None`, `True`, `False` are immortal in CPython. [checked]
- **Python's separate cyclic garbage collector handles reference cycles** that reference counting alone can't reclaim. [checked]
- **Example:** `sys.getrefcount(greeting)` returns 2 because `getrefcount()` temporarily adds its own reference. [checked]
- **The docs warn** against relying on `sys.getrefcount()` for an accurate value, other than 0 or 1. [checked]

### Source 3: CPython C API — Reference Counting (official)
**URL:** https://docs.python.org/3.13/c-api/refcounting.html

- `Py_INCREF(o)`, `Py_DECREF(o)`, `Py_SETREF(dst, src)` — the macro safely releasing `dst` and setting `dst` to `src`. "The obvious" code `Py_DECREF(dst); dst = src;` can be deadly because code triggered as a side-effect of `dst` getting torn down no longer believes `dst` points to a valid object. [checked]
- `Py_CLEAR(o)` — releases reference to an object that might be traversed during garbage collection. The macro carefully uses a temporary variable and sets the argument to `NULL` before releasing the reference. [checked]
- Warning: The deallocation function can cause arbitrary Python code to be invoked (e.g. when a class instance with a `__del__()` method is deallocated). While exceptions in such code are not propagated, the code has free access to all Python_global variables. [checked]

### Source 4: PEP 442 — Safe Object Finalization
**URL:** https://peps.python.org/pep-0442/

- **Before PEP 442 (Python 3.0-3.3):** any cycle containing an object with `__del__` ended up in `gc.garbage` and could never be collected. This produced permanent memory leaks in any program with `__del__` + cycles.
- **Fix:** disposal order for cyclic isolates — clear weakrefs, call finalizers before breaking references, re-check isolation, cut cycle via `tp_clear`, refcounts fall to 0. [checked]
- **Key guarantees:** each `__del__` called exactly once per object, even if resurrected. Finalizers can access other objects in the cycle safely. [checked]
- **Validation:** ran on Tulip, Tornado, SQLAlchemy, Django, and zope.interface — no regressions. [checked]

### Source 5: Zpoint CPython Internals — The text (official-ish internel docs)
**URL:** https://zpoint.github.io/CPython-Internals/Geometry/gc.html (search-verified)

- The cycle GC looks for objects in the "cycles" — a set of objects that are mutually referenced.
- When a cycle is found, it calls a special function called "finalizer" for each object in the cycle. [checked]
- The GC keeps 3 generations of objects. The cycle collector only scans generational objects. [checked]

---

## The GC Model

| Concept | Detail |
|---------|--------|
| Reference counting | Main algorithm, fails on cycles |
| Cyclic GC | Finds unreachable objects that are still referenced in loops |
| Generational | 3 generations (0, 1, 2). Most objects die young. |
| `gc_ref` | Extra refcount field — the GC's own copy for cycle detection |
| `tp_traverse` | How the GC discovers what objects a container references |
| PreHeader | Two GC words (`*_gc_next`, `*_gc_prev`) before normal layout in default build |
| Generations | Gen 0 (new), Gen 1 (survived 1), Gen 2 (survived 2). Default: GC 2 (2000, 10, 10) |
| Free-threaded | Non-generational. Uses mimalloc to scan heap. |
| Untracking | Tuples of immutables, empty tuples. Dictionaries always tracked. |
| Software prefetch | Free-threaded only. Enabled > 200,000 long-lived objects. |

## What is still missing

- The `__del__` resurrection pattern in detail
- Memory overhead of GC tracking (the pre-header is 16 bytes per object)
- `gc.freeze()`, `gc.disable()`, `gc.enable()` and their risks
- `gc.collect()` return value semantics
- When the GC is actually the best thing in Python (vs. a memory hog)

## Next targets

- Item 008: CPython's Secret Weapon: The Memory Allocator (deep)
- Memory overhead of GC tracking
- When is the GC actually the best thing in Python

---

<!-- Continue appending research findings as we go -->

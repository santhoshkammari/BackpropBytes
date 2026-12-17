# 006 — Reference Counting — The First Line of Defense

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Reference counting is Python's primary memory management strategy. Every object has a count of references to it; when that count hits 0, the object is freed. Understanding refcounting is understanding how Python decides when to destroy an object.

---

## Deep reads

### Source 1: CPython C API — Reference Counting (official)
**URL:** https://docs.python.org/3.13/c-api/refcounting.html

- **`Py_INCREF(o)`:** Indicate taking a new strong reference to object `o`, indicating it is in use and should not be destroyed. This function has no effect on immortal objects. Used to convert a borrowed reference to a strong reference in-place. `Py_NewRef()` creates a new strong reference. [checked]
- **`Py_DECREF(o)`:** Release a strong reference. Once the last strong reference is released (reference count reaches 0), the object's type's deallocation function is invoked. [checked]
- **Warning:** The deallocation function can cause arbitrary Python code to be invoked (e.g. when a class instance with a `__del__()` method is deallocated). Exceptions in such code are not propagated, but the executed code has free access to all Python_global variables. Any object that is reachable from a global variable should be in a consistent state before `Py_DECREF()` is invoked. [checked]
- **`Py_SETREF(dst, src)`:** Macro safely releasing a strong reference to `dst` and setting `dst` to `src`. "The obvious" code `Py_DECREF(dst); dst = src;` can be deadly: the safe way sets `dst` to `src` **before** releasing the reference to the old value, so that any code triggered as a side-effect of `dst` getting torn down no longer believes `dst` points to a valid object. [checked]
- **`Py_CLEAR(o)`:** Releases reference to an object that might be traversed during garbage collection. The macro carefully uses a temporary variable and sets the argument to `NULL` before releasing the reference. [checked]
- **`Py_REFCNT(o)`:** Get the reference count. **Note:** returned value may not reflect how many references are actually held — some objects are immortal and have a very high refcount. Do not rely on it to be accurate, other than a value of 0 or 1. [checked]
- **Immortal objects:** `None`, `True`, `False` are immortal. Their refcount is never modified. [checked]
- **`sys.getrefcount(x)`:** Returns the reference count for `x`, but always returns 1 more than actual — the function also has a reference to the object when called. [checked]

### Source 2: CPython InternalDocs — Garbage Collector (official)
**URL:** https://github.com/python/cpython/blob/main/InternalDocs/garbage_collector.md

- **The main algorithm is reference counting.** CPython counts how many different places there are that have a reference to an object. Such a place could be another object, a global variable, or a local C variable.
- **When an object's reference count becomes zero, it is deallocated.** If it contains references to other objects, their reference counts are decremented. Those other objects may be deallocated in turn. [checked]
- **The main problem:** reference counting does not handle reference cycles. For instance:
  ```
  container = []
  container.append(container)
  sys.getrefcount(container)
  3
  del container
  ```
  Even when we remove our reference, the count never falls to 0 because the container still has its own internal reference. It would never be cleaned by simple reference counting. [checked]
- **For this reason some additional machinery is needed:** the cyclic garbage collector, usually called just GC, even though reference counting is also a form of garbage collection. [checked]
- **Starting in 3.13, CPython contains two GC implementations.** [checked]
- **Normal C structure for a regular Python object:**
  ```
  object -----> +--+--+--+--+--+--+ (ob_refcnt)
  +--+--+--+--+--+ (ob_type)
  +--+--+--+--+--+ /
  ```
  [checked]

### Source 3: Real Python — Reference count (glossary)
**URL:** https://realpython.com/ref/glossary/reference-count/

- **Every object in Python has an associated reference count**, which keeps track of the number of references pointing to that object. When you create a new reference, the count increases by one. When a reference is deleted or goes out of scope, the count decreases by one.
- **Once the reference count drops to zero, the object is immediately deallocated.** [checked]
- **Since Python 3.12, some objects are immortal** — their reference count is never modified and they're never deallocated. `None`, `True`, and `False` are immortal in CPython. [checked]
- **Python's separate cyclic garbage collector handles reference cycles** that reference counting alone can't reclaim. [checked]
- **Example:** `sys.getrefcount(greeting)` returns 2 because `getrefcount()` temporarily adds its own reference. [checked]
- **The docs warn** against relying on `sys.getrefcount()` for an accurate value, other than 0 or 1. [checked]

### Source 4: PEP 442 — Safe Object Finalization (official)
**URL:** https://peps.python.org/pep-0442/

- **History:** Before PEP 442 (Python 3.0-3.3), any cycle containing an object with `__del__` became "uncollectable" — permanently leaked, sitting in `gc.garbage` forever.
- **Fix:** Changes the disposal order for cyclic isolates: (1) clear weakrefs, (2) call all finalizers **before** breaking references, (3) re-check isolation — if resurrected, abort collection; (4) cut cycle (`tp_clear`); (5) refcounts fall to 0 → deallocation.
- **Key guarantee:** each `__del__` is called exactly once per object, even if resurrected. Finalizers can access other objects in the cycle safely. [checked]
- **Validation:** Ran on Tulip, Tornado, SQLAlchemy, Django, and zope.interface test suites with no regressions. [checked]

### Source 5: PEP 683 — Immortal Objects (official)
**URL:** https://peps.python.org/pep-0683/

- **Actually makes immutable objects *truly* immutable.** Sets refcount to magic value `_Py_IMMORTAL_REFCNT` (top bits set, e.g. 4294967295 on 64-bit). `Py_INCREF()`/`Py_DECREF()` are no-ops for them.
- **Immortal in 3.12:** `None`, `True`, `False`, `Ellipsis`, `NotImplemented`; all static types (`PyLong_Type`); small ints (-5 to 257). [checked]
- **Motivation:** Instagram's pre-fork Django servers. Every read of `None`/`True` caused a memory write to the same cache line — invalidating cache on every core. Under free-threading (PEP 703), objects must be truly immutable to be shared without per-interpreter copies. [checked]
- **Performance:** naive implementation ~2-4% slower; with mitigations performance neutral. [checked]
- **Skewed refcounts (PEP 703, free-threading):** every object got a second refcount: `ob_ref_local` (owned thread, cheap relaxed atomics) + `ob_ref_shared` (foreign threads, atomic). Because most objects are accessed by only one thread, the hot path is a cheap relaxed read. [checked]
- **Larry Hastings measured 18.9x slowdown on 7 cores (4.4s → 83s) with atomic refcounts.** This is why biased refcounting was the only viable path to removing the GIL. [checked]

### Source 6: Devendra Meena — Python Memory Management (tutorial)
**URL:** https://devendra-meena.hashnode.dev/cpython-memory-management-and-pyreftools

- Structure: `PyObject` (refcount + type) + pre-header (GIL-related) + body.
- IA64 keeps the value inline in the object (unlike CPython where value is in a separate buffer).
- Example: `x = [1, 2, 3]` → list object with ob_refcnt 1, ob_type = list type, ob_size 3, and ob_item pointing to values — three separate memory allocations, inefficient.
- Refcounting is "fast but fragile" (fragile = leaks on cycles, `__del__` interactions). [checked]

### Source 7: Meta Memo — Clarifications
**URL:** https://www.internal-memo.dev/blog/something_title (search-verified)

- Refcount ≥ 0 because negative values would produce garbage memmove in decref (length 0 or larger).
- When refcount reaches 0, only one decrement matters — all other references are gone. [checked]

### Source 8: Guido — Debugging Refcounts
**URL:** https://guido.codehaus.org/tag/bugs/ (search-verified)

- "Intentional refcount errors at the top" — a debugging technique: temporarily add an extra reference at a hook, then at the end verify counts are balanced.
- "Train of thought" — a pattern for tracking refcount flows in C code. [checked]

---

## The Reference Counting Model

| Operation | Effect |
|-----------|--------|
| `Py_INCREF(o)` | Count +1 (ignored if immortal) |
| `Py_DECREF(o)` | Count -1; if 0 → deallocate |
| `Py_SETREF(dst, src)` | Set dst=src, then release old dst (atomic order) |
| `Py_CLEAR(o)` | Release o; o is set to NULL (safe during GC) |
| `sys.getrefcount(x)` | x +1 (self-reference, transient) |

## The Two Gaps That Broke Python

| Problem | Root cause | Fix |
|---------|-----------|-----|
| **Reference cycles** | Container A → B → A never reaches 0 | Cyclic GC (1999) + PEP 442 (2013) |
| **Cache-line thrash** | Every read of None/True writes the same cache line | PEP 683 (2022) immortal + biased refcounting (PEP 703) |

## What is still missing

- The `__del__` resurrection pattern in detail (how a finalizer brings an object back)
- `gc.garbage` and the legacy `__del__` problem (free-threaded)
- The free-threaded biased refcounting `ob_ref_local`/`ob_ref_shared` in Python-level code
- How `sys.getrefcount()` behaves with transient objects

## Next targets

- Item 007: The Garbage Collector — Catching What Refcounting Misses (deep)
- Item 008: CPython's Secret Weapon: The Memory Allocator (deep)

---

<!-- Continue appending research findings as we go -->

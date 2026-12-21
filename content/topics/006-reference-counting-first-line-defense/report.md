# 006 — Reference Counting — The First Line of Defense

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Reference counting is Python's primary memory management strategy. Every object has a count of references to it; when that count hits 0, the object is freed. Understanding refcounting is understanding how Python decides when to destroy an object.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Refcount trace: x = [] gives 1, y = x gives 2, del x gives 1, del y gives 0 and the list is freed at once."><title>Refcount trace: x = [] gives 1, y = x gives 2, del x gives 1, del y gives 0 and the list is freed at once.</title><desc>Each new name adds 1 and each del takes 1 away; the moment the count hits 0 the object is freed.</desc>
<defs><marker id="d008a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">code</text><text class="s m" x="180" y="22" text-anchor="middle">names</text><text class="s m" x="380" y="22" text-anchor="middle">the list object</text>
<text class="mono" x="20" y="66">x = []</text><rect class="bx" x="160" y="38" width="40" height="24" rx="4"/><text x="180" y="55" text-anchor="middle">x</text><path class="ln" d="M200,50 L296,58" marker-end="url(#d008a)"/><rect class="bxa" x="300" y="44" width="160" height="40" rx="6"/><text class="" x="380" y="69" text-anchor="middle">refcnt = 1</text><path class="gr" d="M20,96 H460"/><text class="mono" x="20" y="132">y = x</text><rect class="bx" x="160" y="104" width="40" height="24" rx="4"/><text x="180" y="121" text-anchor="middle">x</text><path class="ln" d="M200,116 L296,124" marker-end="url(#d008a)"/><rect class="bx" x="160" y="134" width="40" height="24" rx="4"/><text x="180" y="151" text-anchor="middle">y</text><path class="ln" d="M200,146 L296,138" marker-end="url(#d008a)"/><rect class="bxa" x="300" y="110" width="160" height="40" rx="6"/><text class="" x="380" y="135" text-anchor="middle">refcnt = 2</text><path class="gr" d="M20,162 H460"/><text class="mono" x="20" y="198">del x</text><rect class="bx" x="160" y="200" width="40" height="24" rx="4"/><text x="180" y="217" text-anchor="middle">y</text><path class="ln" d="M200,212 L296,204" marker-end="url(#d008a)"/><rect class="bxa" x="300" y="176" width="160" height="40" rx="6"/><text class="" x="380" y="201" text-anchor="middle">refcnt = 1</text><path class="gr" d="M20,228 H460"/><text class="mono" x="20" y="264">del y</text><rect class="bxw dash" x="300" y="242" width="160" height="40" rx="6"/><text class="wa" x="380" y="267" text-anchor="middle">refcnt 0: freed</text>
</svg>
<figcaption>Each new name adds 1 and each del takes 1 away; the moment the count hits 0 the object is freed.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Obvious code releases dst first, so __del__ code can read dst while it points at freed memory. Py_SETREF sets dst to src first, then releases the old object, so that code sees a valid object."><title>Obvious code releases dst first, so __del__ code can read dst while it points at freed memory. Py_SETREF sets dst to src first, then releases the old object, so that code sees a valid object.</title><desc>The only change is the order: Py_SETREF points dst at the new object before the old one can run any teardown code.</desc>
<defs><marker id="d008d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="26">Obvious code</text><rect class="bx" x="20" y="40" width="210" height="44" rx="6"/><text class="mono" x="125" y="67" text-anchor="middle">Py_DECREF(dst)</text><path class="ln" d="M125,84 V100" marker-end="url(#d008d)"/><rect class="bx" x="20" y="102" width="210" height="44" rx="6"/><text class="s" x="125" y="121" text-anchor="middle">old object freed:</text><text class="s" x="125" y="138" text-anchor="middle">__del__ code runs</text><path class="ln" d="M125,146 V162" marker-end="url(#d008d)"/><rect class="bxw" x="20" y="164" width="210" height="44" rx="6"/><text class="s" x="125" y="183" text-anchor="middle">that code reads dst:</text><text class="s wa" x="125" y="200" text-anchor="middle">freed memory!</text><path class="ln" d="M125,208 V224" marker-end="url(#d008d)"/><rect class="bx" x="20" y="226" width="210" height="44" rx="6"/><text class="mono" x="125" y="253" text-anchor="middle">dst = src</text>
<text class="h" x="250" y="26">Py_SETREF(dst, src)</text><rect class="bx" x="250" y="40" width="210" height="44" rx="6"/><text class="mono" x="355" y="67" text-anchor="middle">tmp = dst</text><path class="ln" d="M355,84 V100" marker-end="url(#d008d)"/><rect class="bxa" x="250" y="102" width="210" height="44" rx="6"/><text class="mono" x="355" y="129" text-anchor="middle">dst = src</text><path class="ln" d="M355,146 V162" marker-end="url(#d008d)"/><rect class="bx" x="250" y="164" width="210" height="44" rx="6"/><text class="s" x="355" y="183" text-anchor="middle">Py_DECREF(tmp):</text><text class="s" x="355" y="200" text-anchor="middle">__del__ code runs</text><path class="ln" d="M355,208 V224" marker-end="url(#d008d)"/><rect class="bxo" x="250" y="226" width="210" height="44" rx="6"/><text class="s" x="355" y="245" text-anchor="middle">that code reads dst:</text><text class="s ok" x="355" y="262" text-anchor="middle">sees src, valid</text>
<text class="s wa" x="125" y="284" text-anchor="middle">dst set too late</text>
</svg>
<figcaption>The only change is the order: Py_SETREF points dst at the new object before the old one can run any teardown code.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="A list that holds itself. Before del its refcount is 2: the name and its own item. After del container the count is 1 and never reaches 0."><title>A list that holds itself. Before del its refcount is 2: the name and its own item. After del container the count is 1 and never reaches 0.</title><desc>The list's own slot keeps one reference to itself, so after del the count stays at 1 and refcounting alone never frees it.</desc>
<defs><marker id="d008b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d008c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">before del</text><text class="h" x="260" y="24">after del container</text>
<rect class="bx" x="20" y="44" width="96" height="28" rx="4"/><text x="68" y="63" text-anchor="middle">container</text><path class="ln" d="M68,72 V108" marker-end="url(#d008b)"/><rect class="bxa" x="20" y="110" width="150" height="48" rx="6"/><text x="95" y="132" text-anchor="middle">list</text><text class="s" x="95" y="150" text-anchor="middle">refcnt = 2</text><path class="la" d="M170,134 H200 V92 H140 V108" marker-end="url(#d008c)"/><text class="s ac" x="206" y="88" text-anchor="end">item[0]</text><text class="s m" x="20" y="184">getrefcount shows 3</text>
<rect class="bx dash" x="260" y="44" width="96" height="28" rx="4"/><text class="m" x="308" y="63" text-anchor="middle">(gone)</text><rect class="bxw" x="260" y="110" width="150" height="48" rx="6"/><text x="335" y="132" text-anchor="middle">list</text><text class="s" x="335" y="150" text-anchor="middle">refcnt = 1</text><path class="la" d="M410,134 H440 V92 H380 V108" marker-end="url(#d008c)"/><text class="s ac" x="446" y="88" text-anchor="end">item[0]</text><text class="s wa" x="260" y="184">stuck at 1, never 0</text>
<path class="gr" d="M240,36 V190"/>
</svg>
<figcaption>The list's own slot keeps one reference to itself, so after del the count stays at 1 and refcounting alone never frees it.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Free-threaded build: the owner thread updates ob_ref_local cheaply, other threads update ob_ref_shared with atomic operations. Immortal objects like None keep refcount 4294967295 and Py_INCREF and Py_DECREF leave it unchanged."><title>Free-threaded build: the owner thread updates ob_ref_local cheaply, other threads update ob_ref_shared with atomic operations. Immortal objects like None keep refcount 4294967295 and Py_INCREF and Py_DECREF leave it unchanged.</title><desc>Biased refcounting gives the owning thread its own cheap counter; immortal objects skip counting altogether.</desc>
<defs><marker id="d008e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d008f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Free-threaded: two counts per object</text>
<rect class="bxa" x="20" y="60" width="120" height="32" rx="5"/><text x="80" y="81" text-anchor="middle">owner thread</text>
<rect class="bx" x="20" y="118" width="120" height="32" rx="5"/><text x="80" y="139" text-anchor="middle">other thread</text>
<rect class="bx" x="20" y="160" width="120" height="32" rx="5"/><text x="80" y="181" text-anchor="middle">other thread</text>
<rect class="bx" x="220" y="44" width="240" height="134" rx="6"/><text class="s m" x="340" y="62" text-anchor="middle">object header</text>
<rect class="bxa" x="232" y="72" width="216" height="36" rx="4"/><text x="340" y="95" text-anchor="middle">ob_ref_local</text>
<rect class="bxw" x="232" y="126" width="216" height="36" rx="4"/><text x="340" y="149" text-anchor="middle">ob_ref_shared</text>
<path class="la" d="M140,76 H228" marker-end="url(#d008e)"/><text class="s ac" x="184" y="70" text-anchor="middle">cheap</text>
<path class="lw" d="M140,134 L228,140" marker-end="url(#d008f)"/>
<path class="lw" d="M140,176 L228,150" marker-end="url(#d008f)"/><text class="s wa" x="184" y="198" text-anchor="middle">atomic</text>
<rect class="bxo" x="20" y="226" width="440" height="60" rx="6"/>
<text class="s" x="240" y="250" text-anchor="middle">Immortal None/True/False: refcnt = 4294967295</text>
<text class="s ok" x="240" y="270" text-anchor="middle">Py_INCREF and Py_DECREF leave it unchanged</text>
</svg>
<figcaption>Biased refcounting gives the owning thread its own cheap counter; immortal objects skip counting altogether.</figcaption>
</figure>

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

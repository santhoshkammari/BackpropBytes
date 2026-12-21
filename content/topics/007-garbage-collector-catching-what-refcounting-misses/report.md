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

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="In the default build a GC-tracked object has two extra words, _gc_next and _gc_prev, before ob_refcnt and ob_type. The object pointer points at ob_refcnt. The two words link all tracked objects into a doubly linked list."><title>In the default build a GC-tracked object has two extra words, _gc_next and _gc_prev, before ob_refcnt and ob_type. The object pointer points at ob_refcnt. The two words link all tracked objects into a doubly linked list.</title><desc>The GC hides two link words in front of each tracked object, so all tracked objects sit in a doubly linked list.</desc>
<defs><marker id="d010a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d010b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One GC-tracked object</text>
<rect class="bxa" x="30" y="40" width="150" height="32"/><text class="mono" x="105" y="61" text-anchor="middle">_gc_next</text><rect class="bxa" x="30" y="72" width="150" height="32"/><text class="mono" x="105" y="93" text-anchor="middle">_gc_prev</text><rect class="bx" x="30" y="104" width="150" height="32"/><text class="mono" x="105" y="125" text-anchor="middle">ob_refcnt</text><rect class="bx" x="30" y="136" width="150" height="32"/><text class="mono" x="105" y="157" text-anchor="middle">ob_type</text><rect class="bx" x="30" y="168" width="150" height="32"/><text class="mono" x="105" y="189" text-anchor="middle">… fields</text><rect class="bx" x="20" y="236" width="110" height="36" rx="5"/><text x="75.0" y="259" text-anchor="middle">list head</text><rect class="bx" x="170" y="236" width="70" height="36" rx="5"/><text x="205.0" y="259" text-anchor="middle">A</text><rect class="bx" x="280" y="236" width="70" height="36" rx="5"/><text x="315.0" y="259" text-anchor="middle">B</text><rect class="bx" x="390" y="236" width="70" height="36" rx="5"/><text x="425.0" y="259" text-anchor="middle">C</text><path class="la" d="M130,246 H168" marker-end="url(#d010b)"/><path class="ln dash" d="M170,262 H132" marker-end="url(#d010a)"/><path class="la" d="M240,246 H278" marker-end="url(#d010b)"/><path class="ln dash" d="M280,262 H242" marker-end="url(#d010a)"/><path class="la" d="M350,246 H388" marker-end="url(#d010b)"/><path class="ln dash" d="M390,262 H352" marker-end="url(#d010a)"/>
<path class="ln" d="M190,42 H196 V102 H190"/>
<text class="s ac" x="204" y="68">pre-header</text><text class="s m" x="204" y="86">16 bytes (64-bit)</text>
<path class="la" d="M300,110 H186" marker-end="url(#d010b)"/><text class="s ac" x="306" y="114">PyObject* here</text>
<text class="h" x="20" y="222">Linked through the pre-header</text>
<text class="s ac" x="20" y="292">next →</text><text class="s m" x="460" y="292" text-anchor="end">← prev (dashed)</text>
</svg>
<figcaption>The GC hides two link words in front of each tracked object, so all tracked objects sit in a doubly linked list.</figcaption>
</figure>

- **Identifying cycles algorithm:**
  - The GC starts with candidates to scan.
  - Every object that supports GC gets an extra reference count field `gc_ref` — initialized to the object's real refcount at algorithm start. The GC modifies `gc_ref` and the interpreter won't touch the real refcount.
  - GC iterates over all containers and decrements `gc_ref` of any object that the container references. Uses `tp_traverse` to know what objects are referenced.
  - After all objects scanned, only objects with `gc_ref > 0` have references from outside the candidate set.
  - Having `gc_ref == 0` doesn't imply unreachable — a reachable object can reference it. A re-scan using `tp_traverse` marks `gc_ref == 0` objects as "tentatively unreachable" and moves them to the unreachable list.
  - When the GC encounters a reachable object (`gc_ref > 0`), it traverses and moves it back to reachable list, setting `gc_ref` to 1. This is really a breadth-first search over the object graph. [checked]
  - **No recursion required**, and neither does it require additional memory proportional to the number of objects — the objects themselves contain all the storage the GC algorithms require. [checked]

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Example: variable A points to link1; link1, link2, link3 form a cycle; link4 points to itself. gc_ref starts at refcounts 2,1,1,1. After subtracting references from inside the set: 1,0,0,0. Traversing from link1 sets link2 and link3 back to 1. link4 stays 0 and is unreachable."><title>Example: variable A points to link1; link1, link2, link3 form a cycle; link4 points to itself. gc_ref starts at refcounts 2,1,1,1. After subtracting references from inside the set: 1,0,0,0. Traversing from link1 sets link2 and link3 back to 1. link4 stays 0 and is unreachable.</title><desc>Only references from outside the set (here the name A) survive the subtraction; everything that can be reached from them is kept.</desc>
<defs><marker id="d010c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d010d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="ln dash" x="86" y="34" width="374" height="106" rx="8"/>
<text class="s m" x="452" y="132" text-anchor="end">candidates</text>
<rect class="bxo" x="20" y="48" width="44" height="28" rx="4"/><text x="42" y="67" text-anchor="middle">A</text>
<rect class="bx" x="100" y="48" width="70" height="28" rx="4"/><text x="135" y="67" text-anchor="middle">link1</text>
<rect class="bx" x="240" y="48" width="70" height="28" rx="4"/><text x="275" y="67" text-anchor="middle">link2</text>
<rect class="bx" x="170" y="100" width="70" height="28" rx="4"/><text x="205" y="119" text-anchor="middle">link3</text>
<rect class="bxw" x="350" y="72" width="70" height="28" rx="4"/><text x="385" y="91" text-anchor="middle">link4</text>
<path class="ln" d="M64,62 H98" marker-end="url(#d010c)"/>
<path class="ln" d="M170,62 H238" marker-end="url(#d010c)"/>
<path class="ln" d="M268,76 L226,98" marker-end="url(#d010c)"/>
<path class="ln" d="M184,100 L148,78" marker-end="url(#d010c)"/>
<path class="lw" d="M420,86 H442 V56 H385 V70" marker-end="url(#d010d)"/>
<text class="s m" x="250" y="170" text-anchor="middle">link1</text><text class="s m" x="310" y="170" text-anchor="middle">link2</text><text class="s m" x="370" y="170" text-anchor="middle">link3</text><text class="s m" x="430" y="170" text-anchor="middle">link4</text>
<path class="gr" d="M20,178 H460"/>
<text class="s" x="20" y="200">1. gc_ref = refcount</text>
<text x="250" y="200" text-anchor="middle">2</text><text x="310" y="200" text-anchor="middle">1</text><text x="370" y="200" text-anchor="middle">1</text><text x="430" y="200" text-anchor="middle">1</text>
<text class="s" x="20" y="230">2. minus inside refs</text>
<text class="ac" x="250" y="230" text-anchor="middle">1</text><text x="310" y="230" text-anchor="middle">0</text><text x="370" y="230" text-anchor="middle">0</text><text x="430" y="230" text-anchor="middle">0</text>
<text class="s" x="20" y="260">3. walk from gc_ref&gt;0</text>
<text x="250" y="260" text-anchor="middle">1</text><text class="ok" x="310" y="260" text-anchor="middle">1</text><text class="ok" x="370" y="260" text-anchor="middle">1</text><text class="wa" x="430" y="260" text-anchor="middle">0</text>
<path class="gr" d="M20,272 H460"/>
<text class="s ok" x="20" y="296">link1–3: reachable, kept</text>
<text class="s wa" x="20" y="318">link4: unreachable, sent to be freed</text>
</svg>
<figcaption>Only references from outside the set (here the name A) survive the subtraction; everything that can be reached from them is kept.</figcaption>
</figure>

- **Why moving unreachable objects is better:** The dance leaves objects in order C, B, A. On all subsequent scans, none of them will move. "Since most objects aren't in cycles, this can save an unbounded number of moves across an unbounded number of later collections." [checked]
- **Destroying unreachable objects:** 1) Handle weak references with callbacks. 2) If an object has legacy finalizers (`tp_del`), move it to `gc.garbage`. 3) Call finalizers (`tp_finalize`). 4) Deal with resurrected objects. 5) Clear weak references to unreachable objects. 6) Call `tp_clear` so all internal links are broken and refcounts fall to 0. [checked]

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Steps to destroy unreachable objects: weakref callbacks; objects with legacy tp_del go to gc.garbage; call tp_finalize; resurrected objects stay alive; clear weakrefs; tp_clear breaks links; refcounts hit 0 and objects are freed."><title>Steps to destroy unreachable objects: weakref callbacks; objects with legacy tp_del go to gc.garbage; call tp_finalize; resurrected objects stay alive; clear weakrefs; tp_clear breaks links; refcounts hit 0 and objects are freed.</title><desc>Finalizers run while the cycle is still whole; only after the resurrection check does tp_clear cut the links so refcounting frees the objects.</desc>
<defs><marker id="d010f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d010g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d010h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Destroying unreachable objects</text>
<rect class="bx" x="20" y="36" width="250" height="34" rx="6"/><text class="" x="145" y="58" text-anchor="middle">1. weakref callbacks</text><path class="ln" d="M145,70 V82" marker-end="url(#d010f)"/><rect class="bx" x="20" y="84" width="250" height="34" rx="6"/><text class="" x="145" y="106" text-anchor="middle">2. has legacy tp_del?</text><path class="ln" d="M145,118 V130" marker-end="url(#d010f)"/><rect class="bxa" x="20" y="132" width="250" height="34" rx="6"/><text class="" x="145" y="154" text-anchor="middle">3. call tp_finalize</text><path class="ln" d="M145,166 V178" marker-end="url(#d010f)"/><rect class="bx" x="20" y="180" width="250" height="34" rx="6"/><text class="" x="145" y="202" text-anchor="middle">4. any resurrected?</text><path class="ln" d="M145,214 V226" marker-end="url(#d010f)"/><rect class="bx" x="20" y="228" width="250" height="34" rx="6"/><text class="" x="145" y="250" text-anchor="middle">5. clear weakrefs</text><path class="ln" d="M145,262 V274" marker-end="url(#d010f)"/><rect class="bxa" x="20" y="276" width="250" height="34" rx="6"/><text class="" x="145" y="298" text-anchor="middle">6. tp_clear: break links</text><path class="ln" d="M145,310 V322" marker-end="url(#d010f)"/><rect class="bxo" x="20" y="324" width="250" height="34" rx="6"/><text class="ok" x="145" y="346" text-anchor="middle">refcounts hit 0: freed</text>
<path class="lw" d="M270,101 H328" marker-end="url(#d010g)"/><text class="s wa" x="298" y="95" text-anchor="middle">yes</text>
<rect class="bxw" x="330" y="84" width="130" height="34" rx="6"/><text x="395" y="106" text-anchor="middle">gc.garbage</text>
<path class="lo" d="M270,197 H328" marker-end="url(#d010h)"/><text class="s ok" x="298" y="191" text-anchor="middle">yes</text>
<rect class="bxo" x="330" y="180" width="130" height="34" rx="6"/><text x="395" y="202" text-anchor="middle">stay alive</text>
</svg>
<figcaption>Finalizers run while the cycle is still whole; only after the resurrection check does tp_clear cut the links so refcounting frees the objects.</figcaption>
</figure>

- **Generational optimization:** "Most objects die young" — the weak generational hypothesis. All container objects segregate into three generations. Every new object starts in generation 0. If it survives a collection, it moves to generation 1, then generation 2 where it's surveyed least often. [checked]
- **Thresholds:** `gc.get_threshold()` returns `(2000, 10, 10)`. When allocations - deallocations exceeds `threshold0`, collection starts. Generation 0 examined more than `threshold1` times since gen 1 → gen 1 examined. [checked]

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Three generations. New objects start in gen 0, collected when allocations minus deallocations pass 2000. Gen 1 is collected after gen 0 ran more than 10 times. Survivors move right to gen 2, which is scanned least often."><title>Three generations. New objects start in gen 0, collected when allocations minus deallocations pass 2000. Gen 1 is collected after gen 0 ran more than 10 times. Survivors move right to gen 2, which is scanned least often.</title><desc>Young objects are checked often and cheaply; an object that keeps surviving moves to an older, rarely scanned generation.</desc>
<defs><marker id="d010e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">gc.get_threshold() = (2000, 10, 10)</text>
<rect class="bxa" x="20" y="40" width="120" height="54" rx="6"/><text class="h" x="80" y="62" text-anchor="middle">gen 0</text><text class="s m" x="80" y="82" text-anchor="middle">new objects</text><text class="s" x="80" y="116" text-anchor="middle">allocs−deallocs</text><text class="s ac" x="80" y="132" text-anchor="middle">&gt; 2000</text><rect class="bxa" x="60" y="170" width="40" height="80"/><path class="la" d="M140,67 H178" marker-end="url(#d010e)"/><rect class="bx" x="180" y="40" width="120" height="54" rx="6"/><text class="h" x="240" y="62" text-anchor="middle">gen 1</text><text class="s m" x="240" y="82" text-anchor="middle">survived 1</text><text class="s" x="240" y="116" text-anchor="middle">gen 0 ran</text><text class="s ac" x="240" y="132" text-anchor="middle">&gt; 10 times</text><rect class="bx" x="220" y="210" width="40" height="40"/><path class="la" d="M300,67 H338" marker-end="url(#d010e)"/><rect class="bx" x="340" y="40" width="120" height="54" rx="6"/><text class="h" x="400" y="62" text-anchor="middle">gen 2</text><text class="s m" x="400" y="82" text-anchor="middle">survived 2</text><text class="s" x="400" y="116" text-anchor="middle">scanned</text><text class="s ac" x="400" y="132" text-anchor="middle">least often</text><rect class="bx" x="380" y="236" width="40" height="14"/>
<text class="s m" x="20" y="160">how often scanned (sketch)</text>
<path class="ln" d="M20,250 H460"/>
<text class="s" x="20" y="276">survivors move right; most objects die young</text>
</svg>
<figcaption>Young objects are checked often and cheaply; an object that keeps surviving moves to an older, rarely scanned generation.</figcaption>
</figure>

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

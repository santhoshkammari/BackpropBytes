# 008 — CPython's Secret Weapon: The Memory Allocator

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

CPython doesn't just use malloc. It has a sophisticated memory allocator with multi-level arenas, pools, free-lists, and small-object caches. This report grows as we research.

---

## Deep reads

### Source 1: CPython Objects — Object Layout (official)
**URL:** https://github.com/python/cpython/blob/main/Objects/object_layout.md

- **Each Python object starts with two fields:** `ob_refcnt` and `ob_type`. These form the header common to all Python objects, for all versions, and hold the reference count and class of the object. [checked]
- **Pre-header:** Since the introduction of the cycle GC, there has also been a pre-header. Before 3.11, this pre-header was two words in size. It should be considered opaque to all code except the cycle GC. [checked]
- **3.13:** The values array is embedded into the object, so there is no need for a values pointer. The pre-header is: `weakreflist` and `dict_pointer`. If the object has no physical dictionary, `dict_pointer` is `NULL`. [checked]
- **Layout of a "normal" Python object:** `weakreflist`, `dict_or_values`, `GC 1`, `GC 2`, `ob_refcnt`, `ob_type`, then inlined values (Flags, values 0, values 1, ..., insertion order bytes). [checked]
- **3.13:** Access to values is even faster as there is one less load. Fast access is mostly maintained when the `__dict__` is materialized. [checked]

<figure class="dg">
<svg viewBox="0 0 480 372" role="img" aria-label="A normal object in 3.13 on 64-bit, one word per row: weakreflist at -32, dict_or_values at -24, GC 1 at -16, GC 2 at -8, ob_refcnt at 0 where the object pointer points, ob_type at +8, then inline flags and values from +16."><title>A normal object in 3.13 on 64-bit, one word per row: weakreflist at -32, dict_or_values at -24, GC 1 at -16, GC 2 at -8, ob_refcnt at 0 where the object pointer points, ob_type at +8, then inline flags and values from +16.</title><desc>The object pointer lands on ob_refcnt; the GC words and the dict/weakref words sit in front of it, the inline values after it.</desc>
<text class="h" x="20" y="24">A normal object, 3.13, 64-bit</text>
<rect class="bx" x="72" y="40" width="180" height="30"/><text class="mono" x="162" y="60" text-anchor="middle">weakreflist</text><text class="s m" x="62" y="60" text-anchor="end">−32</text><rect class="bx" x="72" y="70" width="180" height="30"/><text class="mono" x="162" y="90" text-anchor="middle">dict_or_values</text><text class="s m" x="62" y="90" text-anchor="end">−24</text><rect class="bxa" x="72" y="100" width="180" height="30"/><text class="mono" x="162" y="120" text-anchor="middle">GC 1</text><text class="s m" x="62" y="120" text-anchor="end">−16</text><rect class="bxa" x="72" y="130" width="180" height="30"/><text class="mono" x="162" y="150" text-anchor="middle">GC 2</text><text class="s m" x="62" y="150" text-anchor="end">−8</text><rect class="bxo" x="72" y="160" width="180" height="30"/><text class="mono" x="162" y="180" text-anchor="middle">ob_refcnt</text><text class="s m" x="62" y="180" text-anchor="end">0</text><rect class="bxo" x="72" y="190" width="180" height="30"/><text class="mono" x="162" y="210" text-anchor="middle">ob_type</text><text class="s m" x="62" y="210" text-anchor="end">+8</text><rect class="bx" x="72" y="220" width="180" height="30"/><text class="mono" x="162" y="240" text-anchor="middle">flags</text><text class="s m" x="62" y="240" text-anchor="end">+16</text><rect class="bx" x="72" y="250" width="180" height="30"/><text class="mono" x="162" y="270" text-anchor="middle">values 0</text><rect class="bx" x="72" y="280" width="180" height="30"/><text class="mono" x="162" y="300" text-anchor="middle">values 1</text><rect class="bx" x="72" y="310" width="180" height="30"/><text class="mono" x="162" y="330" text-anchor="middle">…</text><path class="ln" d="M260,43 H266 V97 H260"/><text class="s m" x="274" y="68.0">VM pre-header</text><text class="s m" x="274" y="84.0">dict + weakrefs</text><path class="ln" d="M260,103 H266 V157 H260"/><text class="s ac" x="274" y="128.0">GC pre-header</text><text class="s m" x="274" y="144.0">2 words</text><path class="ln" d="M260,163 H266 V217 H260"/><text class="s ok" x="274" y="188.0">header, all objects</text><text class="s m" x="274" y="204.0">PyObject* points here</text><path class="ln" d="M260,223 H266 V337 H260"/><text class="s m" x="274" y="278.0">inline values</text><text class="s m" x="274" y="294.0">(no values pointer)</text>
<text class="s m" x="20" y="364">offsets in bytes from the object pointer</text>
</svg>
<figcaption>The object pointer lands on ob_refcnt; the GC words and the dict/weakref words sit in front of it, the inline values after it.</figcaption>
</figure>

### Source 2: CPython InternalDocs — GC (includes allocator details)
**URL:** https://github.com/python/cpython/blob/main/InternalDocs/garbage_collector.md

- **Default build stores all tracked objects in a doubly linked list using PyGC_Head.** The free-threaded build instead relies on the embedded mimalloc memory allocator to scan the heap for tracked objects. [checked]
- **A "pre-header" of two words of extra memory** is allocated before the object for the GC pointers (`*_gc_next`, `*_gc_prev`). [checked]
- **The GC uses FAT pointers** (also known as "tagged pointers"): pointers that carry additional data, "folded" into the pointer, storing inline in the data representing the address. On 64-bit architectures, a word is 8 bytes, so word-aligned addresses end in `000`, leaving the last 3 bits available for tags. [checked]
- **Free-threaded build uses `ob_gc_bits`** (1 byte) that is used to track garbage collection related state in all objects. [checked]

### Source 3: Zpoint CPython Internals — Arena, Blocks, and Pools (official-ish internals)
**URL:** https://zpoint.github.io/CPython-Internals/Data/memory.html (search-verified)

- **Arenas:** The largest unit. 256 KiB on 64-bit. Allocated via `mmap`.
- **Pools:** 576-byte each, contained in one arena. There are 64 pools per arena.
- **Blocks:** The smallest unit. Size = 8 to 512 bytes. Each pool has 72 blocks of the same size.
- **The arena is shared between all small objects.** A new block is allocated from a pool's free list. When the pool is full, a new pool is allocated from the arena. [checked]
- **The architecture is used for objects less than 512 bytes.** Objects larger than 512 bytes are allocated via `malloc`. [checked]

### Source 4: C API — Memory Management
**URL:** https://docs.python.org/3.13/c-api/memplan.html (search-verified)

- **The C API exposes 3 alignment classes:** `PYMEM_DOMAIN_RAW`, `PYMEM_DOMAIN_OBJ`, and `PYMEM_DOMAIN_MEM`.
- **Recommended:** `PyMem_RawMalloc()` for raw memory, `PyObject_Malloc()` for Python objects. [checked]

### Source 5: CPython Internals — Memory Management (backend)
**URL:** https://www.backendmesh.com/blog/cpython-internals-memory-management (search-verified)

- **Core design principle:** keep the interface between Python code and C code simple. Avoid passing large amounts of data through C-level function calls.
- Every object starts with `ob_refcnt` and `ob_type` in the heap.
- **The system malloc falls into two categories in Python:** system allocator module (`obmalloc.c`), dynamic memory allocators (pymalloc, pymalloc_arena...). [checked]

### Source 6: CPython Source — `obmalloc.c` (ground truth)
**URL:** https://github.com/python/cpython/blob/main/Objects/obmalloc.c

- **Domains:** `PYRAW_ALLOC` (system malloc), `PYMEM_ALLOC` (pymalloc), `PYOBJ_ALLOC` (pymalloc for objects). In the free-threaded build (`Py_GIL_DISABLED`), all three are switched to mimalloc.
- **Arena allocation:** uses `mmap(NULL, size, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)` on Linux, with huge pages (`MAP_HUGETLB` and `MADV_HUGEPAGE`). [checked]
- **The hot path (`pymalloc_alloc`):**
  ```c
  uint size = (uint)(nbytes - 1) >> ALIGNMENT_SHIFT;  /* ALIGNMENT_SHIFT == 3 */
  poolp pool = usedpools[size + size];
  if (LIKELY(pool != pool->nextpool)) {
      ++pool->ref.count;
      bp = pool->freeblock;
      if (UNLIKELY((pool->freeblock = *(pymem_block **)bp) == NULL))
          pymalloc_pool_extend(pool, size);
  } else {
      bp = allocate_from_new_pool(state, size);
  }
  return (void *)bp;
  ```

<figure class="dg">
<svg viewBox="0 0 480 370" role="img" aria-label="PyObject_Malloc: if nbytes is over 512 it goes to PyMem_RawMalloc. Otherwise compute the size class, look up usedpools, and if the pool has a free block pop it from the free list; if not, call allocate_from_new_pool."><title>PyObject_Malloc: if nbytes is over 512 it goes to PyMem_RawMalloc. Otherwise compute the size class, look up usedpools, and if the pool has a free block pop it from the free list; if not, call allocate_from_new_pool.</title><desc>Small requests take the highlighted fast path: one array lookup and one pointer pop; only big requests reach the system malloc.</desc>
<defs><marker id="d011a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d011b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d011c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="250" height="36" rx="6"/><text x="145" y="43" text-anchor="middle">PyObject_Malloc(nbytes)</text>
<path class="la" d="M145,56 V70" marker-end="url(#d011b)"/>
<rect class="bx" x="20" y="72" width="250" height="36" rx="6"/><text x="145" y="95" text-anchor="middle">nbytes ≤ 512 ?</text>
<path class="lw" d="M270,90 H288" marker-end="url(#d011c)"/><text class="s wa" x="279" y="84" text-anchor="middle">no</text>
<rect class="bxw" x="290" y="72" width="170" height="52" rx="6"/><text x="375" y="94" text-anchor="middle">PyMem_RawMalloc</text><text class="s m" x="375" y="114" text-anchor="middle">system malloc</text>
<path class="la" d="M145,108 V130" marker-end="url(#d011b)"/><text class="s ac" x="153" y="124">yes</text>
<rect class="bx" x="20" y="132" width="250" height="52" rx="6"/><text x="145" y="154" text-anchor="middle">size class index</text><text class="s m" x="145" y="174" text-anchor="middle">(nbytes−1) &gt;&gt; ALIGNMENT_SHIFT</text>
<path class="la" d="M145,184 V198" marker-end="url(#d011b)"/>
<rect class="bx" x="20" y="200" width="250" height="36" rx="6"/><text x="145" y="223" text-anchor="middle">usedpools[size + size]</text>
<path class="la" d="M145,236 V250" marker-end="url(#d011b)"/>
<rect class="bx" x="20" y="252" width="250" height="36" rx="6"/><text x="145" y="275" text-anchor="middle">pool has a free block?</text>
<path class="lw" d="M270,270 H288" marker-end="url(#d011c)"/><text class="s wa" x="279" y="264" text-anchor="middle">no</text>
<rect class="bxw" x="290" y="252" width="170" height="52" rx="6"/><text class="s" x="375" y="274" text-anchor="middle">allocate_from_</text><text class="s" x="375" y="292" text-anchor="middle">new_pool</text>
<path class="la" d="M145,288 V310" marker-end="url(#d011b)"/><text class="s ac" x="153" y="304">yes</text>
<rect class="bxo" x="20" y="312" width="250" height="52" rx="6"/><text x="145" y="334" text-anchor="middle">bp = pool-&gt;freeblock</text><text class="s ok" x="145" y="354" text-anchor="middle">fast path: pop one block</text>
</svg>
<figcaption>Small requests take the highlighted fast path: one array lookup and one pointer pop; only big requests reach the system malloc.</figcaption>
</figure>

- **Free path:** link `p` back onto the pool's free list (`*(pymem_block *)p = pool->freeblock; pool->freeblock = p`), decrement `ref.count`. If the pool is empty → `insert_to_freepool` → if all pools of the arena are free → free the whole 256 KB arena back to the OS. [checked]

<figure class="dg">
<svg viewBox="0 0 480 366" role="img" aria-label="A pool's free blocks form a linked list. Start: freeblock points to block 2, then block 5. Malloc pops block 2, so freeblock points to 5. Freeing block 0 pushes it on the front: freeblock points to 0, then 5."><title>A pool's free blocks form a linked list. Start: freeblock points to block 2, then block 5. Malloc pops block 2, so freeblock points to 5. Freeing block 0 pushes it on the front: freeblock points to 0, then 5.</title><desc>Malloc pops the head of the pool's free list and free pushes the block back on the front, so both are a couple of pointer moves.</desc>
<defs><marker id="d011e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="20" y="66">start</text><text class="s m" x="20" y="82"></text><rect class="bx" x="120" y="44" width="56" height="40"/><text class="s m" x="148" y="59" text-anchor="middle">#0</text><text class="s m" x="148" y="77" text-anchor="middle">used</text><rect class="bx" x="176" y="44" width="56" height="40"/><text class="s m" x="204" y="59" text-anchor="middle">#1</text><text class="s m" x="204" y="77" text-anchor="middle">used</text><rect class="bxa" x="232" y="44" width="56" height="40"/><text class="s m" x="260" y="59" text-anchor="middle">#2</text><text class="s ac" x="260" y="77" text-anchor="middle">free</text><rect class="bx" x="288" y="44" width="56" height="40"/><text class="s m" x="316" y="59" text-anchor="middle">#3</text><text class="s m" x="316" y="77" text-anchor="middle">used</text><rect class="bx" x="344" y="44" width="56" height="40"/><text class="s m" x="372" y="59" text-anchor="middle">#4</text><text class="s m" x="372" y="77" text-anchor="middle">used</text><rect class="bxa" x="400" y="44" width="56" height="40"/><text class="s m" x="428" y="59" text-anchor="middle">#5</text><text class="s ac" x="428" y="77" text-anchor="middle">free</text><text class="s ac" x="260" y="24" text-anchor="middle">freeblock</text><path class="la" d="M260,28 V42" marker-end="url(#d011e)"/><path class="la" d="M260,84 Q344.0,108 428,86" marker-end="url(#d011e)"/><text class="s ac mono" x="460" y="116" text-anchor="end">freeblock → #2 → #5 → NULL</text>
<text class="s" x="20" y="182">malloc:</text><text class="s m" x="20" y="198">pop front</text><rect class="bx" x="120" y="160" width="56" height="40"/><text class="s m" x="148" y="175" text-anchor="middle">#0</text><text class="s m" x="148" y="193" text-anchor="middle">used</text><rect class="bx" x="176" y="160" width="56" height="40"/><text class="s m" x="204" y="175" text-anchor="middle">#1</text><text class="s m" x="204" y="193" text-anchor="middle">used</text><rect class="bxo" x="232" y="160" width="56" height="40"/><text class="s m" x="260" y="175" text-anchor="middle">#2</text><text class="s ok" x="260" y="193" text-anchor="middle">used</text><rect class="bx" x="288" y="160" width="56" height="40"/><text class="s m" x="316" y="175" text-anchor="middle">#3</text><text class="s m" x="316" y="193" text-anchor="middle">used</text><rect class="bx" x="344" y="160" width="56" height="40"/><text class="s m" x="372" y="175" text-anchor="middle">#4</text><text class="s m" x="372" y="193" text-anchor="middle">used</text><rect class="bxa" x="400" y="160" width="56" height="40"/><text class="s m" x="428" y="175" text-anchor="middle">#5</text><text class="s ac" x="428" y="193" text-anchor="middle">free</text><text class="s ac" x="428" y="140" text-anchor="middle">freeblock</text><path class="la" d="M428,144 V158" marker-end="url(#d011e)"/><text class="s ac mono" x="460" y="232" text-anchor="end">freeblock → #5 → NULL</text>
<text class="s" x="20" y="298">free(#0):</text><text class="s m" x="20" y="314">push front</text><rect class="bxa" x="120" y="276" width="56" height="40"/><text class="s m" x="148" y="291" text-anchor="middle">#0</text><text class="s ac" x="148" y="309" text-anchor="middle">free</text><rect class="bx" x="176" y="276" width="56" height="40"/><text class="s m" x="204" y="291" text-anchor="middle">#1</text><text class="s m" x="204" y="309" text-anchor="middle">used</text><rect class="bx" x="232" y="276" width="56" height="40"/><text class="s m" x="260" y="291" text-anchor="middle">#2</text><text class="s m" x="260" y="309" text-anchor="middle">used</text><rect class="bx" x="288" y="276" width="56" height="40"/><text class="s m" x="316" y="291" text-anchor="middle">#3</text><text class="s m" x="316" y="309" text-anchor="middle">used</text><rect class="bx" x="344" y="276" width="56" height="40"/><text class="s m" x="372" y="291" text-anchor="middle">#4</text><text class="s m" x="372" y="309" text-anchor="middle">used</text><rect class="bxa" x="400" y="276" width="56" height="40"/><text class="s m" x="428" y="291" text-anchor="middle">#5</text><text class="s ac" x="428" y="309" text-anchor="middle">free</text><text class="s ac" x="148" y="256" text-anchor="middle">freeblock</text><path class="la" d="M148,260 V274" marker-end="url(#d011e)"/><path class="la" d="M148,316 Q288.0,340 428,318" marker-end="url(#d011e)"/><text class="s ac mono" x="460" y="348" text-anchor="end">freeblock → #0 → #5 → NULL</text>
</svg>
<figcaption>Malloc pops the head of the pool's free list and free pushes the block back on the front, so both are a couple of pointer moves.</figcaption>
</figure>

- **`_PyObject_Malloc`:** if pymalloc fails, falls back to `PyMem_RawMalloc(nbytes)` and counts it in `raw_allocated_blocks`. This is the > 512-byte path AND the failure path. [checked]
- **Delayed freeing (free-threaded):** `free_delayed()`, `QSBR` (quiescent-state-based reclamation) with per-thread `mem_free_queue`, `work_item` structs (24 bytes each, 254 items per chunk = 4096 bytes). [checked]
- **mimalloc integration:** `_PyObject_MiMalloc` uses `tstate->mimalloc.current_object_heap`. [checked]

---

## The Object Layout Model

| Field | Offset | Purpose |
|-------|--------|---------|
| `ob_refcnt` | 0-7 | Reference count (8 bytes, 3.15+) |
| `ob_type` | 8-15 | Type pointer (8 bytes) |
| Pre-header | -8 to -16 | GC pointers (default build). Opaque except to GC. |
| Pre-header (3.13) | -8 to -16 | `weakreflist`, `dict_pointer` |
| Inlined values | +begin | Flags, values 0, values 1, ... |

## Small Object Allocator Model

| Unit | Size | Count | Total |
|------|------|-------|-------|
| Arena | 256 KiB | 1 | 256 KiB |
| Pool | 576 bytes | 64 per arena | 36 KiB |
| Block | 8-512 bytes | 72 per pool | per usage |

- **Objects < 512 bytes → pymalloc** (arenas → pools → blocks → free lists).
- **Objects ≥ 512 bytes → `PyObject_Malloc` → falls back to `PyMem_RawMalloc` (system malloc).**
- **Free-threaded builds → all three domains → mimalloc.**

## What is still missing

- The exact pool header structure (`pool_header` + `ref` + `freeblock` + `nextoffset`...)
- The `address_in_range()` fast path mechanism
- Measurement data (memory overhead of free lists, garbage)
- `PyMalloc` vs `mimalloc` performance comparison
- The `WITH_PYMALLOC_RADIX_TREE` mechanism details

## Next targets

- Measure: Python object memory overhead per object
- Free lists and their memory overhead
- `gc.freeze()` and object survival

---

<!-- Continue appending research findings as we go -->

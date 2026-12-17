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
- **Free path:** link `p` back onto the pool's free list (`*(pymem_block *)p = pool->freeblock; pool->freeblock = p`), decrement `ref.count`. If the pool is empty → `insert_to_freepool` → if all pools of the arena are free → free the whole 256 KB arena back to the OS. [checked]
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

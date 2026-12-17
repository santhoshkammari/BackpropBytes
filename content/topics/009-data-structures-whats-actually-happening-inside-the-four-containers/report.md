# 009 — Data Structures — What's Actually Happening Inside the Four Containers

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report
**Notes dir:** topics/009-data-structures-whats-actually-happening-inside-the-four-containers/notes/

## What we are looking at

The four containers — list, dict, set, tuple — are the workhorses of every Python program. What's actually in the C structs? How do lookups work? How do they resize?

## Deep reads (notes written)

Each note is at `notes/<source-name>.md`.

### CPython sources (primary)
- `listobject-c-resize.md` — **listobject.c** 2026 build. `list_resize` fast path + 12.5%-growth formula. [√ read]
- `dictobject-c-lookups.md` — **dictobject.c** 2026 build. 8-slot start, 2/3 load factor, split/combined tables, version_tag. [√ read]
- `setobject-c-probing.md` — **setobject.c** 2026 build. LINEAR_PROBES=9, perturb, `set_table_resize`, `finger` in pop. [√ read]
- `tupleobject-c-inners.md` — **tupleobject.c** 2026 build. Free list 20 groups/2000, empty tuple singleton, xxHash tuple hash. [√ read]

### Blog deep-dives
- `laurate-dict-implementation.md` — Laurent Luce 2011 (old dict layout, probing, dummy slots).
- `laurate-list-implementation.md` — Laurent Luce 2011 (growth pattern 0,4,8,16,25,35,46,58,72,88...).
- `zpoint-dict-compact.md` — zpoint, CPython-Internals. Compact two-array dict, split tables (PEP 412), memory layout.
- `kbwen-cpython-dict-layout.md` — KbWen 2026-10-20. Compact dict, insertion order, deletion holes, 20-25% smaller.
- `fluentpython-sets-and-dicts.md` — FluentPython (Luciano Ramalho). Set probing, dict compact, key sharing.
- `codingconfessions-set-implementation.md` — CodingConfessions 2024. Set fields, pop finger, thread safety.
- `rushter-lists-and-tuples.md` — Rushter. Empty tuple singleton, tuple free list, list free list.
- `rcoh-list-internals.md` — Russell Cohen 2017. Growth ~12%, `new_allocated = new_size + new_size/8 + (n<9?3:6)`.
- `harpaz-list-internals.md` — Harpaz 2020. Read CPython 3.8 source; list_resize, max list size.
- `lernerpython-dict-memory-usage.md` — LernerPython. Measured `sys.getsizeof` growth (240 → 368 → 648 → 1184).
- `zpoint-tuple.md` — zpoint. PyTupleObject layout, tuple free list.

### Summary
- `summary-the-four-containers.md` — cross-container comparison, memory table, reading order.

## The Model (now verified against sources)

| Container | Struct | Lookup | Resize rule | Growth |
|---|---|---|---|---|
| list | ob_size + ob_item + allocated | O(1) index | over-alloc if realloc needed | `newsize + newsize>>3 + (n<9?3:6)` rounded to 4-byte multiple (~12.5%, pattern 0,4,8,16,24,32,40,52,64,76,88,112...) |
| dict | ma_keys(dk_indices+dk_entries) + ma_values | O(1) hash lookup | resize when >2/3 of dk_size occupied (USABLE_FRACTION(n) = 2n/3) | next power of 2 ≥ 3×used (doubles when no deletions; in GitHub history: used*4 to 3.2, used*2 in 3.3.0, used*2 + cap/2 in 3.4–3.6, used*3 from 3.13) |
| set | PySetObject(fill, used, mask, table, smalltable, finger) | O(1) hash lookup | resize when fill > 2/3 of mask | next power of 2 ≥ used×4 (2× if used>50000) |
| tuple | ob_size + ob_item (immutable) | O(1) index | never (fixed) | n/a |

Key shared facts (all four):
- All hold **pointers** to PyObject objects — not values. `len()` is a field read of `ob_size` (O(1)).
- All tables are **power of 2**, `mask = size - 1`, `hash & mask` avoids `%` division.
- All have **freelists**: list (empty objects), tuple (20 groups, 1-20 items, 2000 each), dict (80 dict objects), set (set objects).
- Collision resolution in both dict and set: Knuth **Algorithm D** — `j = (5*j) + 1 + perturb`, `perturb >>= 5`, with 9 consecutive linear probes then a jump.

## Verified corrections of the report's older model

- **list growth** is ~12.5% (1.125x + small), NOT 1.5x or 4x. A list of 1000ish elements grows 4, 8, 16, 24, 32, 40, 52, 64, 76, 88...
- **dict growth** is "next power of 2 ≥ 3×used" (GROWTH_RATE = ma_used*3 in modern CPython), which roughly doubles when no deletions; the dict stays under 2/3 load. Historical: used*4 up to 3.2, used*2 in 3.3.0, used*2 + capacity/2 in 3.4.0–3.6.0. My notes on Laurent Luce quote the 4× rule (3.2-era).
- **dict entry layout (3.6+)** is two arrays: `indices` (1 byte per slot, up to int64) + `entries` (dense, insertion order). Old single 24-byte-array layout was 3.5 and earlier.
- **empty dict** at 240 bytes starts with 8 slots (PyDict_MINSIZE=8).
- **empty tuple** is a static singleton (`tuple_empty`), not tracked by GC.
- **empty list** is NOT a singleton (mutable) — lists reuse a freelist only for empty objects.
- **list shrink** stops early in modern CPython: "do not shrink a small list" (gh-158592), `allocated <= LIST_SMALL_ALLOCATED(32)` bypasses realloc.
- **set pop** uses the `finger` field — deterministic scan from finger to first used entry, not random.
- **tuples hash** is cached in `ob_hash` (xxHash-based) — computed once per tuple.
- **dict `version_tag`** increments on mutation; used to detect "dict changed size during iteration".
- **Python strings** use SipHash with per-process salt (PEP 456), so hash of `str` is random per run.

## What changed in Python versions (from the notes)

- **3.6**: compact dict (two arrays, insertion order), PyPy first.
- **3.7**: dict order guarantee made official language feature.
- **3.8**: growth formula used by Laurent Luce; `dict.clear()` still holds memory (72 bytes after clear).
- **3.13**: free-threaded builds — sets lock the object, lists/tuples use `FT_ATOMIC_STORE_*`, `tuple` no longer GC-tracked if contents are non-tracked.
- **2026 (main)**: `listobject.c` rounded growth to multiples of 4; `list_resize` fast-path checks `allocated <= LIST_SMALL_ALLOCATED`.

## What to double check next (the gaps)

1. **CPython InternalDocs** (the report's source 3/4/5 files — `dict_object.md`, `set_object.md`, `list_object.md` in `InternalDocs/`). I did NOT read these; they are official docs and likely cover `PyDict` more authoritatively. Fetch `raw.githubusercontent.com/python/cpython/main/InternalDocs/dict_object.md` and `set_object.md` and `list_object.md` and write notes from them.
2. **`PyDict_NewPresize`** — dict literal initializer path used by `{}` and `dict(**kwargs)`.
3. **`PyListObject.ob_item == NULL` for empty lists** — modern source says `op->ob_item = NULL` when size <= 0; the "empty list = no malloc" is confirmed by `listobject-c-resize.md`.
4. **frozen set hash** — xor of shuffled hashes (verified in setobject.c notes, worth reading the section once more).
5. **CPython docs on `PyGamma`/`_PyDict_Merge`** for `dict` update internals.

## Source quality judgment

Most valuable to least (output-side):
1. CPython source (`listobject.c`, `dictobject.c`, `setobject.c`, `tupleobject.c`) — primary, always verified.
2. FluentPython (book-quality, maps C code to behavior).
3. zpoint CPython-Internals — detailed memory layouts with real addresses from python runs.
4. Laurent Luce / Russell Cohen — foundational, but 2011-2017 CPython; formulas still match.
5. LernerPython — pure numbers, very readable.
6. KbWen — good summary but AI-assisted; verify claims against source.
7. Knowledge you have of CPython semantics ([memory] — not checked in this run).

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

<figure class="dg">
<svg viewBox="0 0 480 332" role="img" aria-label="A list after 5 appends: ob_size is 5, allocated is 8. ob_item points to an array of 8 pointer slots; 5 point to int objects 0 to 4 and 3 are spare."><title>A list after 5 appends: ob_size is 5, allocated is 8. ob_item points to an array of 8 pointer slots; 5 point to int objects 0 to 4 and 3 are spare.</title><desc>The list header holds the length and a pointer to a separate array of object pointers that has spare room for the next appends.</desc>
<defs><marker id="d014a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d014b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">l = []; append 0..4</text>
<rect class="bx" x="20" y="40" width="180" height="28"/><text class="mono" x="110" y="59" text-anchor="middle">ob_refcnt</text><rect class="bx" x="20" y="68" width="180" height="28"/><text class="mono" x="110" y="87" text-anchor="middle">ob_type</text><rect class="bxa" x="20" y="96" width="180" height="28"/><text class="mono" x="110" y="115" text-anchor="middle">ob_size = 5</text><rect class="bxa" x="20" y="124" width="180" height="28"/><text class="mono" x="110" y="143" text-anchor="middle">ob_item</text><rect class="bx" x="20" y="152" width="180" height="28"/><text class="mono" x="110" y="171" text-anchor="middle">allocated = 8</text><text class="s ac" x="240" y="113">len() reads this: 5</text><text class="s m" x="240" y="169">slots reserved: 8</text><path class="la" d="M200,138 H226 V190 H64 V206" marker-end="url(#d014b)"/><rect class="bxa" x="40" y="208" width="48" height="32"/><text class="mono s" x="64" y="229" text-anchor="middle">p0</text><path class="ln" d="M64,240 V270" marker-end="url(#d014a)"/><rect class="bx" x="46" y="272" width="36" height="28" rx="14"/><text x="64" y="291" text-anchor="middle">0</text><rect class="bxa" x="88" y="208" width="48" height="32"/><text class="mono s" x="112" y="229" text-anchor="middle">p1</text><path class="ln" d="M112,240 V270" marker-end="url(#d014a)"/><rect class="bx" x="94" y="272" width="36" height="28" rx="14"/><text x="112" y="291" text-anchor="middle">1</text><rect class="bxa" x="136" y="208" width="48" height="32"/><text class="mono s" x="160" y="229" text-anchor="middle">p2</text><path class="ln" d="M160,240 V270" marker-end="url(#d014a)"/><rect class="bx" x="142" y="272" width="36" height="28" rx="14"/><text x="160" y="291" text-anchor="middle">2</text><rect class="bxa" x="184" y="208" width="48" height="32"/><text class="mono s" x="208" y="229" text-anchor="middle">p3</text><path class="ln" d="M208,240 V270" marker-end="url(#d014a)"/><rect class="bx" x="190" y="272" width="36" height="28" rx="14"/><text x="208" y="291" text-anchor="middle">3</text><rect class="bxa" x="232" y="208" width="48" height="32"/><text class="mono s" x="256" y="229" text-anchor="middle">p4</text><path class="ln" d="M256,240 V270" marker-end="url(#d014a)"/><rect class="bx" x="238" y="272" width="36" height="28" rx="14"/><text x="256" y="291" text-anchor="middle">4</text><rect class="bx dash" x="280" y="208" width="48" height="32"/><text class="s m" x="304" y="229" text-anchor="middle">–</text><rect class="bx dash" x="328" y="208" width="48" height="32"/><text class="s m" x="352" y="229" text-anchor="middle">–</text><rect class="bx dash" x="376" y="208" width="48" height="32"/><text class="s m" x="400" y="229" text-anchor="middle">–</text><text class="s m" x="352" y="262" text-anchor="middle">3 spare</text><text class="s m" x="424" y="202" text-anchor="end">ob_item array</text><text class="s m" x="250" y="320">int objects elsewhere</text>
</svg>
<figcaption>The list header holds the length and a pointer to a separate array of object pointers that has spare room for the next appends.</figcaption>
</figure>

Key shared facts (all four):
- All hold **pointers** to PyObject objects — not values. `len()` is a field read of `ob_size` (O(1)).
- All tables are **power of 2**, `mask = size - 1`, `hash & mask` avoids `%` division.
- All have **freelists**: list (empty objects), tuple (20 groups, 1-20 items, 2000 each), dict (80 dict objects), set (set objects).
- Collision resolution in both dict and set: Knuth **Algorithm D** — `j = (5*j) + 1 + perturb`, `perturb >>= 5`, with 9 consecutive linear probes then a jump.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="d = 9:a, 3:b, 17:c with 8 slots. Slot = hash and 7. 9 goes to slot 1, 3 to slot 3, 17 also maps to slot 1, which is taken, so the probe moves it to slot 6. Index slots hold entry numbers 0, 1, 2; the entries array is dense in insertion order."><title>d = 9:a, 3:b, 17:c with 8 slots. Slot = hash and 7. 9 goes to slot 1, 3 to slot 3, 17 also maps to slot 1, which is taken, so the probe moves it to slot 6. Index slots hold entry numbers 0, 1, 2; the entries array is dense in insertion order.</title><desc>The small index array maps slots to entry numbers; the entries stay packed in insertion order, which is why dicts keep order.</desc>
<defs><marker id="d014c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="20" y="20">d = {9: 'a', 3: 'b', 17: 'c'}</text>
<text class="s m" x="20" y="40">dk_indices, 8 slots: slot = hash &amp; 7</text>
<rect class="bx" x="60" y="48" width="48" height="44"/><text class="s m" x="84" y="62" text-anchor="middle">0</text><text class="mono" x="84" y="84" text-anchor="middle">–</text><rect class="bxa" x="108" y="48" width="48" height="44"/><text class="s m" x="132" y="62" text-anchor="middle">1</text><text class="mono" x="132" y="84" text-anchor="middle">0</text><rect class="bx" x="156" y="48" width="48" height="44"/><text class="s m" x="180" y="62" text-anchor="middle">2</text><text class="mono" x="180" y="84" text-anchor="middle">–</text><rect class="bxa" x="204" y="48" width="48" height="44"/><text class="s m" x="228" y="62" text-anchor="middle">3</text><text class="mono" x="228" y="84" text-anchor="middle">1</text><rect class="bx" x="252" y="48" width="48" height="44"/><text class="s m" x="276" y="62" text-anchor="middle">4</text><text class="mono" x="276" y="84" text-anchor="middle">–</text><rect class="bx" x="300" y="48" width="48" height="44"/><text class="s m" x="324" y="62" text-anchor="middle">5</text><text class="mono" x="324" y="84" text-anchor="middle">–</text><rect class="bxa" x="348" y="48" width="48" height="44"/><text class="s m" x="372" y="62" text-anchor="middle">6</text><text class="mono" x="372" y="84" text-anchor="middle">2</text><rect class="bx" x="396" y="48" width="48" height="44"/><text class="s m" x="420" y="62" text-anchor="middle">7</text><text class="mono" x="420" y="84" text-anchor="middle">–</text><text class="s m" x="120.0" y="186" text-anchor="middle">#</text><text class="s m" x="180.0" y="186" text-anchor="middle">hash</text><text class="s m" x="260.0" y="186" text-anchor="middle">key</text><text class="s m" x="350.0" y="186" text-anchor="middle">value</text><rect class="bxa" x="100" y="194" width="40" height="28"/><text class="mono" x="120.0" y="213" text-anchor="middle">0</text><rect class="bx" x="140" y="194" width="80" height="28"/><text class="mono" x="180.0" y="213" text-anchor="middle">9</text><rect class="bx" x="220" y="194" width="80" height="28"/><text class="mono" x="260.0" y="213" text-anchor="middle">9</text><rect class="bx" x="300" y="194" width="100" height="28"/><text class="mono" x="350.0" y="213" text-anchor="middle">'a'</text><rect class="bxa" x="100" y="222" width="40" height="28"/><text class="mono" x="120.0" y="241" text-anchor="middle">1</text><rect class="bx" x="140" y="222" width="80" height="28"/><text class="mono" x="180.0" y="241" text-anchor="middle">3</text><rect class="bx" x="220" y="222" width="80" height="28"/><text class="mono" x="260.0" y="241" text-anchor="middle">3</text><rect class="bx" x="300" y="222" width="100" height="28"/><text class="mono" x="350.0" y="241" text-anchor="middle">'b'</text><rect class="bxa" x="100" y="250" width="40" height="28"/><text class="mono" x="120.0" y="269" text-anchor="middle">2</text><rect class="bx" x="140" y="250" width="80" height="28"/><text class="mono" x="180.0" y="269" text-anchor="middle">17</text><rect class="bx" x="220" y="250" width="80" height="28"/><text class="mono" x="260.0" y="269" text-anchor="middle">17</text><rect class="bx" x="300" y="250" width="100" height="28"/><text class="mono" x="350.0" y="269" text-anchor="middle">'c'</text>
<path class="lw" d="M132,94 Q252,136 370,96" marker-end="url(#d014c)"/>
<text class="s wa" x="252" y="140" text-anchor="middle">17 &amp; 7 = 1 is taken: probe → slot 6</text>
<text class="s m" x="20" y="166">dk_entries: dense, insertion order</text>
</svg>
<figcaption>The small index array maps slots to entry numbers; the entries stay packed in insertion order, which is why dicts keep order.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Allocated slots versus list length while appending: steps at 4, 8, 16, 24, 32, 40, 52, 64, 76. The dashed line is an exact fit; the step line stays just above it."><title>Allocated slots versus list length while appending: steps at 4, 8, 16, 24, 32, 40, 52, 64, 76. The dashed line is an exact fit; the step line stays just above it.</title><desc>Each resize adds about 1/8 plus a little, rounded to 4, so the spare room grows slowly: 0, 4, 8, 16, 24, 32, 40, 52, 64, 76.</desc>
<path class="ln" d="M56,250 H444.0"/><path class="ln" d="M60,254 V50"/>
<path class="la" d="M60.0,250.0 V240.0 H79.0 V230.0 H98.0 V210.0 H136.0 V190.0 H174.0 V170.0 H212.0 V150.0 H250.0 V120.0 H307.0 V90.0 H364.0 V60.0 H421.0"/><path class="ln dash" d="M60.0,250.0 L440.0,50.0"/><path class="gr" d="M60.0,250 V254"/><text class="s m" x="60.0" y="268" text-anchor="middle">0</text><path class="gr" d="M155.0,250 V254"/><text class="s m" x="155.0" y="268" text-anchor="middle">20</text><path class="gr" d="M56,200.0 H440.0"/><text class="s m" x="50" y="204.0" text-anchor="end">20</text><path class="gr" d="M250.0,250 V254"/><text class="s m" x="250.0" y="268" text-anchor="middle">40</text><path class="gr" d="M56,150.0 H440.0"/><text class="s m" x="50" y="154.0" text-anchor="end">40</text><path class="gr" d="M345.0,250 V254"/><text class="s m" x="345.0" y="268" text-anchor="middle">60</text><path class="gr" d="M56,100.0 H440.0"/><text class="s m" x="50" y="104.0" text-anchor="end">60</text><path class="gr" d="M440.0,250 V254"/><text class="s m" x="440.0" y="268" text-anchor="middle">80</text><path class="gr" d="M56,50.0 H440.0"/><text class="s m" x="50" y="54.0" text-anchor="end">80</text><text class="s ac" x="56.0" y="235.0" text-anchor="end">4</text><text class="s ac" x="94.0" y="205.0" text-anchor="end">16</text><text class="s ac" x="208.0" y="145.0" text-anchor="end">40</text><text class="s ac" x="246.0" y="115.0" text-anchor="end">52</text><text class="s ac" x="303.0" y="85.0" text-anchor="end">64</text><text class="s ac" x="360.0" y="55.0" text-anchor="end">76</text>
<text class="s m" x="20" y="36">allocated slots</text>
<text class="s m" x="440.0" y="290" text-anchor="end">items in the list</text>
<text class="s m" x="440.0" y="44.0" text-anchor="end">exact fit</text>
</svg>
<figcaption>Each resize adds about 1/8 plus a little, rounded to 4, so the spare room grows slowly: 0, 4, 8, 16, 24, 32, 40, 52, 64, 76.</figcaption>
</figure>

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

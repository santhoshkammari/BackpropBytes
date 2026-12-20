# 028 — Memory trade-offs and performance

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every Python container is a bet on three things at once: bytes per element, speed per operation, and what it lets you do. A `list` is an 8-byte pointer array with spare capacity: index access is O(1), but every element is a separate heap object. A `dict`/`set` is a sparse hash table: ~24/16 bytes per entry plus an index array buys O(1) lookup. A tuple is the fixed-size list. `array` and numpy drop the boxed objects and store raw 1/2/4/8-byte values: less memory and better cache locality, but no arbitrary Python objects. `__slots__` makes the same trade for instances. The theme: the container decides what you pay per element, and `sys.getsizeof` only shows part of the bill.

All numbers below were measured on CPython 3.10, 64-bit Linux (GPU3), December 2026, unless marked as an independent measurement. Sizes are exact for this build and shift a few percent across versions; timings are approximate.

---

## Deep reads

### Source 1: CPython `Objects/dictobject.c` + `Include/internal/pycore_dict.h` (the compact dict)
**URL:** https://github.com/python/cpython/blob/main/Objects/dictobject.c

- Since 3.6 the dict is compact and ordered: `dk_indices` is the hash table and `dk_entries` is an append-only array of used entries. An index slot holds an index into entries, or `DKIX_EMPTY` / `DKIX_DUMMY`.
- The index width scales with the table: int8 up to 128 slots, int16 up to 2**15, int32 up to 2**31, int64 above (source comment).
- `PyDict_MINSIZE` is 8, which holds 5 entries, and the table is kept under 2/3 full: `USABLE_FRACTION(n) = 2n/3`.
- `PyDictKeyEntry` is `{hash, key, value}` = 24 B on 64-bit; `PyDictUnicodeEntry` is `{key, value}` = 16 B for tables that only hold strings.
- Insertion order costs nothing: new entries are appended, while the index table jumps wherever the hash points.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A dict with 8 index slots, each holding an index into a separate entries array of 5 entries maximum. Inserted keys a, b and c live in entries 0, 1 and 2 in insertion order, while the index slots 1, 3 and 6 point at them by hash position.">
<defs><marker id="d118c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">a dict: sparse index table + dense entries</text>
<text class="s m" x="16" y="48">dk_indices: 8 slots × 1 B here</text>
<rect class="bx" x="16" y="56" width="40" height="30"/><text class="s m" x="36" y="76" text-anchor="middle">–</text>
<rect class="bxa" x="56" y="56" width="40" height="30"/><text class="s mono" x="76" y="76" text-anchor="middle">0</text>
<rect class="bx" x="96" y="56" width="40" height="30"/><text class="s m" x="116" y="76" text-anchor="middle">–</text>
<rect class="bxa" x="136" y="56" width="40" height="30"/><text class="s mono" x="156" y="76" text-anchor="middle">1</text>
<rect class="bx" x="176" y="56" width="40" height="30"/><text class="s m" x="196" y="76" text-anchor="middle">–</text>
<rect class="bx" x="216" y="56" width="40" height="30"/><text class="s m" x="236" y="76" text-anchor="middle">–</text>
<rect class="bxa" x="256" y="56" width="40" height="30"/><text class="s mono" x="276" y="76" text-anchor="middle">2</text>
<rect class="bx" x="296" y="56" width="40" height="30"/><text class="s m" x="316" y="76" text-anchor="middle">–</text>
<text class="s m" x="200" y="142">dk_entries: 5 max (2/3 × 8)</text>
<rect class="bxa" x="16" y="150" width="60" height="40"/><text class="s mono" x="46" y="175" text-anchor="middle">'a': 1</text>
<rect class="bxa" x="76" y="150" width="60" height="40"/><text class="s mono" x="106" y="175" text-anchor="middle">'b': 2</text>
<rect class="bxa" x="136" y="150" width="60" height="40"/><text class="s mono" x="166" y="175" text-anchor="middle">'c': 3</text>
<rect class="bx dash" x="196" y="150" width="60" height="40"/>
<rect class="bx dash" x="256" y="150" width="60" height="40"/>
<path class="la" d="M76,86 V98 H46 V148" marker-end="url(#d118c)"/>
<path class="la" d="M156,86 V110 H106 V148" marker-end="url(#d118c)"/>
<path class="la" d="M276,86 V122 H166 V148" marker-end="url(#d118c)"/>
<text class="s mono" x="16" y="216">entry: hash + key + value = 24 B</text>
<text class="s mono" x="16" y="236">index: 1 B/slot ≤ 128, then 2, 4, 8 B</text>
<text class="s mono" x="16" y="256">lookup: hash → index → entry → key ==</text>
<text class="s mono" x="16" y="276">insert appends an entry: order is free</text>
<text class="s ok" x="16" y="296">5 keys: 104 B header + 8 B index + 120 B entries = 232 B</text>
</svg>
<figcaption>The index table is the hash table; entries hold the real key and value in insertion order, which is why a dict stays ordered for free.</figcaption>
</figure>

### Source 2: CPython `Objects/setobject.c` + `Include/cpython/setobject.h` (the set table)
**URL:** https://github.com/python/cpython/blob/main/Objects/setobject.c

- `setentry` is `{key, hash}` = 16 B on 64-bit; `PySet_MINSIZE` is 8, and that 8-slot `smalltable` is embedded in every set object (128 B of the 216 B empty set).
- Resize rule, after an insert: `if (fill*5 < mask*3) return;` else `set_table_resize(used > 50000 ? used*2 : used*4)`. So the load factor is 3/5 = 60%; after a resize the table holds at least 4× the used count, rounded up to a power of two, so it is typically 15-25% full, not 60%.
- Probing is hybrid: 9 linear probes for cache locality, then perturb-based probes that mix in the higher hash bits (same idea as dict).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A set table of 8 slots with 4 used slots. Inserting a 5th element makes fill times 5 reach mask times 3, so the table resizes to 32 slots of 16 bytes each: the 5-element set costs 728 bytes instead of 216.">
<defs><marker id="d118d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">a set resizes at 60% full, to 4× the used slots</text>
<text class="s m" x="16" y="46">8 slots × 16 B = 128 B (embedded small table)</text>
<rect class="bxa" x="16" y="54" width="40" height="34"/><text class="s mono" x="36" y="76" text-anchor="middle">k0</text>
<rect class="bxa" x="56" y="54" width="40" height="34"/><text class="s mono" x="76" y="76" text-anchor="middle">k1</text>
<rect class="bxa" x="96" y="54" width="40" height="34"/><text class="s mono" x="116" y="76" text-anchor="middle">k2</text>
<rect class="bxa" x="136" y="54" width="40" height="34"/><text class="s mono" x="156" y="76" text-anchor="middle">k3</text>
<rect class="bx dash" x="176" y="54" width="40" height="34"/>
<rect class="bx dash" x="216" y="54" width="40" height="34"/>
<rect class="bx dash" x="256" y="54" width="40" height="34"/>
<rect class="bx dash" x="296" y="54" width="40" height="34"/>
<text class="s m" x="350" y="75">used 4</text>
<path class="la" d="M176,92 V120" marker-end="url(#d118d)"/>
<text class="s ac" x="186" y="110">insert 5th</text>
<text class="s m" x="16" y="142">32 slots × 16 B = 512 B (16 of 32 drawn)</text>
<rect class="bxa" x="16" y="150" width="20" height="34"/><rect class="bxa" x="36" y="150" width="20" height="34"/><rect class="bxa" x="56" y="150" width="20" height="34"/><rect class="bxa" x="76" y="150" width="20" height="34"/><rect class="bxa" x="96" y="150" width="20" height="34"/>
<rect class="bx" x="116" y="150" width="20" height="34"/><rect class="bx" x="136" y="150" width="20" height="34"/><rect class="bx" x="156" y="150" width="20" height="34"/><rect class="bx" x="176" y="150" width="20" height="34"/><rect class="bx" x="196" y="150" width="20" height="34"/><rect class="bx" x="216" y="150" width="20" height="34"/><rect class="bx" x="236" y="150" width="20" height="34"/><rect class="bx" x="256" y="150" width="20" height="34"/><rect class="bx" x="276" y="150" width="20" height="34"/><rect class="bx" x="296" y="150" width="20" height="34"/><rect class="bx" x="316" y="150" width="20" height="34"/>
<text class="s m" x="350" y="171">used 5</text>
<text class="s mono" x="16" y="206">fill × 5 ≥ mask × 3  →  resize</text>
<text class="s mono" x="16" y="226">new size = 4 × used (2 × above 50k)</text>
<text class="s mono" x="16" y="246">5 elements: 216 + 512 = 728 B</text>
<text class="s mono" x="16" y="266">setentry = key + hash = 16 B</text>
<text class="s m" x="16" y="286">empty set starts at 216 B; empty dict at 64 B</text>
</svg>
<figcaption>Hashing buys speed with slack: four elements fit in the embedded table, the fifth already forces a 512-byte table.</figcaption>
</figure>

### Source 3: CPython `Objects/listobject.c`, `tupleobject.c`, `object.h` (the boxed sequence)
**URL:** https://github.com/python/cpython/blob/main/Objects/listobject.c

- `new_allocated = (newsize + (newsize >> 3) + 6) & ~3`: 1.125× plus 6, rounded to a multiple of 4 pointers. Any factor above 1 gives amortized O(1); the smaller the factor, the less memory wasted and the more copies.
- A list is `PyObject_HEAD` (16 B) + `ob_size` + `ob_item` + `allocated` = 40 B, plus 16 B of GC header = 56 B empty. `ob_item` is a separate array of `PyObject *`, 8 B per slot.
- A tuple is the same pointer array stored inline, with no `allocated` field and no spare capacity; short-lived small tuples are recycled from a free list instead of being freed.
- Every boxed value starts with a 16-byte `PyObject` header (refcount + type pointer), so a small int is 28 B and a two-digit int 32 B.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A list object of 56 bytes holds a size of 3 and 4 allocated pointer slots. The 4 slots cost 32 bytes and point to three separate int objects of 28 bytes each. getsizeof reports 88 bytes while the real total is 172 bytes.">
<defs><marker id="d118a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d118b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">getsizeof counts the box, not its contents</text>
<rect class="bxa" x="16" y="38" width="210" height="56" rx="5"/>
<text class="s" x="121" y="60" text-anchor="middle">PyListObject + GC header</text>
<text class="s mono" x="121" y="80" text-anchor="middle">ob_size=3  allocated=4</text>
<path class="la" d="M121,94 V116" marker-end="url(#d118a)"/>
<rect class="bxa" x="16" y="118" width="40" height="30"/><text class="s mono" x="36" y="138" text-anchor="middle">p0</text>
<rect class="bxa" x="56" y="118" width="40" height="30"/><text class="s mono" x="76" y="138" text-anchor="middle">p1</text>
<rect class="bxa" x="96" y="118" width="40" height="30"/><text class="s mono" x="116" y="138" text-anchor="middle">p2</text>
<rect class="bx dash" x="136" y="118" width="40" height="30"/><text class="s m" x="156" y="138" text-anchor="middle">–</text>
<text class="s m" x="16" y="246">4 slots × 8 B = 32 B</text>
<path class="ln" d="M36,148 V190" marker-end="url(#d118b)"/>
<path class="ln" d="M76,148 V190" marker-end="url(#d118b)"/>
<path class="ln" d="M116,148 V190" marker-end="url(#d118b)"/>
<rect class="bx" x="16" y="192" width="40" height="30"/><text class="s" x="36" y="212" text-anchor="middle">int</text>
<rect class="bx" x="56" y="192" width="40" height="30"/><text class="s" x="76" y="212" text-anchor="middle">int</text>
<rect class="bx" x="96" y="192" width="40" height="30"/><text class="s" x="116" y="212" text-anchor="middle">int</text>
<text class="s m" x="16" y="266">each int 28 B (small ints shared)</text>
<line class="gr" x1="250" y1="38" x2="250" y2="280"/>
<text class="s m" x="266" y="58">shallow:</text>
<text class="s mono" x="266" y="80">56 + 32 = 88 B</text>
<text class="s m" x="266" y="110">deep:</text>
<text class="s mono" x="266" y="132">88 + 3×28 = 172 B</text>
<text class="s m" x="266" y="168">list of 100 lists:</text>
<text class="s mono" x="266" y="190">getsizeof 920 B</text>
<text class="s mono wa" x="266" y="212">real 86,520 B</text>
<text class="s m" x="266" y="246">use tracemalloc or</text>
<text class="s m" x="266" y="266">pympler.asizeof for the graph</text>
</svg>
<figcaption>A list holds pointers: its own size says nothing about the int objects on the other end, which is why getsizeof is only the first layer of the bill.</figcaption>
</figure>

### Source 4: Python docs: `sys.getsizeof`, `__slots__`, `tracemalloc`, PEP 412
**URL:** https://docs.python.org/3/library/sys.html#sys.getsizeof

- `getsizeof`: "Only the memory consumption directly attributed to the object is accounted for, not the memory consumption of objects it refers to." It calls `__sizeof__` and adds GC overhead for tracked objects.
- `__slots__`: "allow us to explicitly declare data members ... and deny the creation of `__dict__` and `__weakref__`"; "The space saved over using `__dict__` can be significant."
- `tracemalloc` traces blocks allocated by Python, with per-line statistics and snapshot diffs to find leaks; it does not see memory allocated outside Python (C libraries, mmap).
- PEP 412: instance `__dict__`s share keys between instances of the same class; only the values array is per-instance. That is why a 2-attribute dict is 104 B, not a full 8-slot table.

<figure class="dg">
<svg viewBox="0 0 480 285" role="img" aria-label="Left: an instance of 48 bytes points to a separate 104-byte __dict__. Right: an instance with the same 48-byte header stores its two attributes x and y inline as slots, so no dictionary is allocated. For 100,000 instances tracemalloc shows 18.8 MB versus 8.4 MB.">
<defs><marker id="d118e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">__dict__ per instance vs slots inline</text>
<text class="s m" x="16" y="48">with __dict__</text>
<rect class="bxa" x="16" y="58" width="150" height="44" rx="5"/><text class="s" x="91" y="84" text-anchor="middle">instance 48 B</text>
<path class="la" d="M91,102 V124" marker-end="url(#d118e)"/>
<rect class="bx" x="16" y="126" width="170" height="64" rx="5"/>
<text class="s" x="101" y="150" text-anchor="middle">__dict__ 104 B</text>
<text class="s m" x="101" y="172" text-anchor="middle">keys shared, values own</text>
<text class="s m" x="16" y="216">104 B per instance</text>
<text class="s m" x="270" y="48">with __slots__</text>
<rect class="bxa" x="270" y="58" width="150" height="44" rx="5"/><text class="s" x="345" y="84" text-anchor="middle">instance 48 B</text>
<path class="la" d="M345,102 V124" marker-end="url(#d118e)"/>
<rect class="bxo" x="270" y="126" width="75" height="44"/><text class="mono" x="307" y="153" text-anchor="middle">x</text>
<rect class="bxo" x="345" y="126" width="75" height="44"/><text class="mono" x="382" y="153" text-anchor="middle">y</text>
<text class="s m" x="270" y="216">0 B extra: 2 slots inline</text>
<line class="gr" x1="16" y1="232" x2="464" y2="232"/>
<text class="s mono" x="16" y="254">100k instances: 18.8 MB → 8.4 MB</text>
<text class="s m" x="16" y="272">tracemalloc, CPython 3.10</text>
</svg>
<figcaption>A normal instance owns a dictionary; a slotted instance stores the same attributes in the object itself, saving the whole dict per instance.</figcaption>
</figure>

### Source 5: `array` docs + numpy `ndarray.nbytes`
**URL:** https://docs.python.org/3/library/array.html

- `array` "defines an object type which can compactly represent an array of basic values"; a type code sets the C type and minimum bytes: `'b'`/`'B'` 1, `'h'`/`'H'` 2, `'i'`/`'I'` 2, `'l'`/`'L'` 4, `'q'`/`'Q'` 8, `'f'` 4, `'d'` 8.
- numpy `nbytes`: "Total bytes consumed by the elements of the array" = `itemsize × size`; it does not include non-element attributes of the array object.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Horizontal bars for the memory needed to hold 1,000 numbers: a list of ints 36,052 bytes, a tuple of ints 36,036 bytes, an array of 64-bit ints 8,320 bytes, and a numpy int64 array 8,000 bytes.">
<text class="h" x="16" y="22">1,000 numbers: boxed vs raw</text>
<text class="s" x="16" y="61">list[int]</text>
<rect class="bxa" x="130" y="44" width="320" height="24"/>
<text class="s mono" x="450" y="40" text-anchor="end">36,052 B</text>
<text class="s" x="16" y="101">tuple[int]</text>
<rect class="bxa" x="130" y="84" width="320" height="24"/>
<text class="s mono" x="450" y="80" text-anchor="end">36,036 B</text>
<text class="s" x="16" y="141">array('q')</text>
<rect class="bxo" x="130" y="124" width="74" height="24"/>
<text class="s mono" x="208" y="141">8,320 B</text>
<text class="s" x="16" y="181">np.int64</text>
<rect class="bxo" x="130" y="164" width="71" height="24"/>
<text class="s mono" x="205" y="181">8,000 B</text>
<line class="ln" x1="130" y1="198" x2="450" y2="198"/>
<line class="ln" x1="130" y1="198" x2="130" y2="204"/><line class="ln" x1="219" y1="198" x2="219" y2="204"/><line class="ln" x1="308" y1="198" x2="308" y2="204"/><line class="ln" x1="397" y1="198" x2="397" y2="204"/>
<text class="s m" x="130" y="220" text-anchor="middle">0</text><text class="s m" x="219" y="220" text-anchor="middle">10k</text><text class="s m" x="308" y="220" text-anchor="middle">20k</text><text class="s m" x="397" y="220" text-anchor="middle">30k</text>
<text class="s m" x="16" y="242">list total includes 28 B per int; np bar is nbytes (+112 B object)</text>
</svg>
<figcaption>Same 1,000 numbers: boxed ints cost about 36 KB, raw 8-byte values cost 8 KB, a 4.5× difference before any speed argument.</figcaption>
</figure>

## Code that runs

```python
import sys, array
g = sys.getsizeof

print(g([]), g(()), g({}), g(set()))          # 56 40 64 216
print(g([0] * 1000))                          # 8056: 8 B per pointer slot
print(g(array.array('q', range(1000))))       # 8320: raw 8 B numbers

ints = list(range(1000))
print(g(ints) + sum(map(g, ints)))            # 36052: list + its int objects

class A:                                     # a dict per instance
    def __init__(self): self.x = self.y = 1
class B:
    __slots__ = ('x', 'y')
    def __init__(self): self.x = self.y = 1
print(g(A().__dict__), g(B()))                # 104 48
```

Output on CPython 3.10, 64-bit:

```text
56 40 64 216
8056
8320
36052
104 48
```

```python
import timeit
setup = "n=100000; l=list(range(n)); s=set(l); x=n-1"
print(timeit.timeit("x in l", setup=setup, number=1000))   # 0.202 s
print(timeit.timeit("x in s", setup=setup, number=1000))   # 0.00001 s
```

The same lookup is ~20,000× cheaper in a set. That is what the extra ~45 bytes per element buys.

## Pitfalls

- **`getsizeof` is shallow.** A list of 100 lists reports 920 B; the real total is 86,520 B. Use `tracemalloc` or `pympler.asizeof` when the contents matter.
- **`[x] * n` copies pointers, not objects.** `[[]] * 3` is three names for one list; `[[] for _ in range(3)]` is three lists.
- **Dicts and sets do not shrink on delete.** A 10,000-key dict measures 295,000 B before and after deleting 9,999 keys; `clear()` returns it to 64 B. Rebuild instead of deleting most of a huge table.
- **`x in list` inside a loop is O(n²).** At 100k elements one check costs 202 µs versus 0.01 µs in a set. Convert once, before the loop.
- **`insert(0)` and `pop(0)` move the array.** 100k inserts at the front take 0.78 s versus 0.0017 s of appends. Use `collections.deque` for both ends.
- **numpy only wins when the loop runs in C.** Summing 10M int64: 3.2 ms with `ndarray.sum()` versus 25.9 ms with Python's `sum(list)`. A Python `for` over an ndarray still boxes every element, so it gains little.
- **Small objects are shared.** Ints −5..256 and many interned strings are singletons; `257 is 257` can be True by constant folding in one code object, but `257 is int("257")` is False. Compare with `==`.
- **`__slots__` is all-or-nothing up the MRO.** A subclass of a non-slotted base still gets `__dict__` and `__weakref__`.

## The trade-off table

| Container | 1,000 items | 10,000 items | Per element (10k) | What it buys |
|---|---|---|---|---|
| tuple | 8,040 B | 80,040 B | 8 B | fixed shape, hashable, no slack |
| list | 8,056 B | 80,056 B | 8 B + spare | append, index, insert |
| array('q') | 8,320 B | 80,760 B | ~8 B | raw C ints, no boxes |
| numpy int64 | 8,112 B | 80,112 B | 8 B data | vectorized C loops |
| dict | 36,960 B | 295,000 B | ~29.5 B | O(1) key lookup |
| set | 32,984 B | 524,504 B | ~52 B | O(1) membership |

Sizes are the containers alone; the element objects are extra for list and tuple. Per-element cost is not constant: a set of 5 already costs 728 B (145 B/element) because of the 4× resize, while a set of 10,000 costs ~52 B/element. A dict at 1M entries costs ~52 B/entry, a set ~42 B/element (independent measurement).

## Source list

1. `cpython-dictobject-c.md` — CPython `dictobject.c` + `pycore_dict.h`: compact table, 2/3 load, index widths, entry sizes
2. `cpython-setobject-c.md` — `setobject.c` + `setobject.h`: 16-byte setentry, 8-slot small table, 60% load, 4× resize
3. `cpython-listobject-c.md` — `listobject.c` + `tupleobject.c` + `object.h`: 1.125× growth, pointer array, tuple free list, 16-byte header
4. `python-docs-getsizeof.md` — `sys.getsizeof` is shallow and adds GC overhead
5. `python-docs-slots.md` — `__slots__` removes `__dict__` and `__weakref__`
6. `pep-412.md` — instance dicts share keys across instances
7. `python-docs-tracemalloc.md` — traces Python blocks, snapshots, leak diffs
8. `python-docs-array-numpy.md` — array type codes and sizes; numpy `nbytes` excludes non-element attributes
9. `devto-container-sizes.md` — cross-check: 1,000-item list 8,056, tuple 8,040, set 32,984, dict 36,952
10. `pynative-data-structure-memory.md` — cross-check: 10,000-item list 80,056, set 524,504, dict 294,992, array('i') 40,420

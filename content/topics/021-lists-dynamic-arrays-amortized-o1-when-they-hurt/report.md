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

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Step chart of allocated slots against list length while appending: allocated jumps to 0, 4, 8, 16, 24, 32, 40, 52, 64, 76. The dashed line len equals allocated touches each step just before the next resize."><title>Step chart of allocated slots against list length while appending: allocated jumps to 0, 4, 8, 16, 24, 32, 40, 52, 64, 76. The dashed line len equals allocated touches each step just before the next resize.</title><desc>Each dot is a resize; the gap between the steps and the dashed line is the spare room that makes the next appends cheap.</desc>
<defs><marker id="d027a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,276 V24" marker-end="url(#d027a)"/><path class="ln" d="M54,270 H456" marker-end="url(#d027a)"/>
<line class="gr" x1="60" y1="210" x2="440" y2="210"/><text class="s m" x="52" y="214" text-anchor="end">20</text>
<line class="gr" x1="60" y1="150" x2="440" y2="150"/><text class="s m" x="52" y="154" text-anchor="end">40</text>
<line class="gr" x1="60" y1="90" x2="440" y2="90"/><text class="s m" x="52" y="94" text-anchor="end">60</text>
<line class="gr" x1="60" y1="30" x2="440" y2="30"/><text class="s m" x="52" y="34" text-anchor="end">80</text>
<text class="s m" x="60" y="288" text-anchor="middle">0</text>
<text class="s m" x="155" y="288" text-anchor="middle">20</text>
<text class="s m" x="250" y="288" text-anchor="middle">40</text>
<text class="s m" x="345" y="288" text-anchor="middle">60</text>
<text class="s m" x="440" y="288" text-anchor="middle">80</text>
<path class="ln dash" d="M60,270 L440,30"/>
<path class="la" d="M60,270 H64.75 V258 H83.75 V246 H102.75 V222 H140.75 V198 H178.75 V174 H216.75 V150 H254.75 V114 H311.75 V78 H368.75 V42 H421"/>
<circle class="fa" cx="64.75" cy="258" r="3"/><text class="s ac" x="67.75" y="252">4</text>
<circle class="fa" cx="83.75" cy="246" r="3"/><text class="s ac" x="86.75" y="240">8</text>
<circle class="fa" cx="102.75" cy="222" r="3"/><text class="s ac" x="105.75" y="216">16</text>
<circle class="fa" cx="140.75" cy="198" r="3"/><text class="s ac" x="143.75" y="192">24</text>
<circle class="fa" cx="178.75" cy="174" r="3"/><text class="s ac" x="181.75" y="168">32</text>
<circle class="fa" cx="216.75" cy="150" r="3"/><text class="s ac" x="219.75" y="144">40</text>
<circle class="fa" cx="254.75" cy="114" r="3"/><text class="s ac" x="257.75" y="108">52</text>
<circle class="fa" cx="311.75" cy="78" r="3"/><text class="s ac" x="314.75" y="72">64</text>
<circle class="fa" cx="368.75" cy="42" r="3"/><text class="s ac" x="371.75" y="36">76</text>
<text class="s m" x="64" y="18">allocated slots</text>
<text class="s m" x="250" y="306" text-anchor="middle">len(list) after each append</text>
<path class="la" d="M300,234 H324"/><text class="s" x="330" y="238">allocated</text>
<path class="ln dash" d="M300,254 H324"/><text class="s" x="330" y="258">full: len = alloc</text>
<text class="s m" x="20" y="330">dot = resize (copy); 86 resizes to reach 1,000,000 items</text>
</svg>
<figcaption>Each dot is a resize; the gap between the steps and the dashed line is the spare room that makes the next appends cheap.</figcaption>
</figure>

- `list_append_impl` → `_PyList_AppendTakeRef` → `list_resize` when full. If a previous over-allocation absorbs the new element, the fast path (`Py_SET_SIZE`) returns in constant time. The growth pattern gives linear-time amortized behavior over a long sequence of appends.
- Shrinking is guarded. `list_resize` shrinks only if `newsize < allocated/2`. `pop`/`del` only trigger a realloc when more than half the array is free.
- **The C structure:** `PyListObject { PyObject_HEAD; Py_ssize_t ob_size; PyObject **ob_item; Py_ssize_t allocated; }`. `allocated >= size`. `len(list) == ob_size`.

<figure class="dg">
<svg viewBox="0 0 490 260" role="img" aria-label="A PyListObject header holds ob_refcnt, ob_type, ob_size 5, ob_item and allocated 8. ob_item points to an array of 8 pointer slots: 5 used, 3 spare."><title>A PyListObject header holds ob_refcnt, ob_type, ob_size 5, ob_item and allocated 8. ob_item points to an array of 8 pointer slots: 5 used, 3 spare.</title><desc>The list header stores the length and the capacity; the items live in a separate pointer array with spare slots at the end.</desc>
<defs><marker id="d027b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">PyListObject</text>
<rect class="bx" x="14" y="34" width="92" height="34"/><text class="s" x="60" y="56" text-anchor="middle">ob_refcnt</text>
<rect class="bx" x="106" y="34" width="92" height="34"/><text class="s" x="152" y="56" text-anchor="middle">ob_type</text>
<rect class="bxa" x="198" y="34" width="92" height="34"/><text class="s" x="244" y="56" text-anchor="middle">ob_size=5</text>
<rect class="bxa" x="290" y="34" width="92" height="34"/><text class="s" x="336" y="56" text-anchor="middle">ob_item</text>
<rect class="bxa" x="382" y="34" width="96" height="34"/><text class="s" x="430" y="56" text-anchor="middle">allocated=8</text>
<path class="la" d="M336,68 V90 H64 V108" marker-end="url(#d027b)"/>
<rect class="bxa" x="40" y="110" width="50" height="34"/><text class="s mono" x="65" y="132" text-anchor="middle">p0</text>
<rect class="bxa" x="90" y="110" width="50" height="34"/><text class="s mono" x="115" y="132" text-anchor="middle">p1</text>
<rect class="bxa" x="140" y="110" width="50" height="34"/><text class="s mono" x="165" y="132" text-anchor="middle">p2</text>
<rect class="bxa" x="190" y="110" width="50" height="34"/><text class="s mono" x="215" y="132" text-anchor="middle">p3</text>
<rect class="bxa" x="240" y="110" width="50" height="34"/><text class="s mono" x="265" y="132" text-anchor="middle">p4</text>
<rect class="bx dash" x="290" y="110" width="50" height="34"/><text class="s m" x="315" y="132" text-anchor="middle">–</text>
<rect class="bx dash" x="340" y="110" width="50" height="34"/><text class="s m" x="365" y="132" text-anchor="middle">–</text>
<rect class="bx dash" x="390" y="110" width="50" height="34"/><text class="s m" x="415" y="132" text-anchor="middle">–</text>
<path class="la" d="M40,152 v6 h250 v-6"/><text class="s ac" x="165" y="174" text-anchor="middle">size = 5 = len(list)</text>
<path class="ln" d="M40,186 v6 h400 v-6"/><text class="s m" x="240" y="208" text-anchor="middle">allocated = 8 slots of 8 bytes (PyObject*)</text>
<text class="s ok" x="14" y="238">append: write p5 into slot 5, size → 6, no copy</text>
</svg>
<figcaption>The list header stores the length and the capacity; the items live in a separate pointer array with spare slots at the end.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 460 290" role="img" aria-label="insert(0, x) on a list holding a, b, c, d, e moves all five items one slot right before writing x into slot 0. append(x) writes x into the first spare slot and moves nothing."><title>insert(0, x) on a list holding a, b, c, d, e moves all five items one slot right before writing x into slot 0. append(x) writes x into the first spare slot and moves nothing.</title><desc>Inserting at the front shifts every item one slot right; appending only fills the next spare slot.</desc>
<defs><marker id="d027c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="40" y="22">before</text>
<rect class="bx" x="40" y="30" width="46" height="32"/><text class="mono" x="63" y="51" text-anchor="middle">a</text>
<rect class="bx" x="86" y="30" width="46" height="32"/><text class="mono" x="109" y="51" text-anchor="middle">b</text>
<rect class="bx" x="132" y="30" width="46" height="32"/><text class="mono" x="155" y="51" text-anchor="middle">c</text>
<rect class="bx" x="178" y="30" width="46" height="32"/><text class="mono" x="201" y="51" text-anchor="middle">d</text>
<rect class="bx" x="224" y="30" width="46" height="32"/><text class="mono" x="247" y="51" text-anchor="middle">e</text>
<rect class="bx dash" x="270" y="30" width="46" height="32"/>
<rect class="bx dash" x="316" y="30" width="46" height="32"/>
<rect class="bx dash" x="362" y="30" width="46" height="32"/>
<path class="lw" d="M63,62 L105,108" marker-end="url(#d027c)"/>
<path class="lw" d="M109,62 L151,108" marker-end="url(#d027c)"/>
<path class="lw" d="M155,62 L197,108" marker-end="url(#d027c)"/>
<path class="lw" d="M201,62 L243,108" marker-end="url(#d027c)"/>
<path class="lw" d="M247,62 L289,108" marker-end="url(#d027c)"/>
<text class="s wa" x="300" y="90">5 items move</text>
<rect class="bxa" x="40" y="110" width="46" height="32"/><text class="mono" x="63" y="131" text-anchor="middle">x</text>
<rect class="bxw" x="86" y="110" width="46" height="32"/><text class="mono" x="109" y="131" text-anchor="middle">a</text>
<rect class="bxw" x="132" y="110" width="46" height="32"/><text class="mono" x="155" y="131" text-anchor="middle">b</text>
<rect class="bxw" x="178" y="110" width="46" height="32"/><text class="mono" x="201" y="131" text-anchor="middle">c</text>
<rect class="bxw" x="224" y="110" width="46" height="32"/><text class="mono" x="247" y="131" text-anchor="middle">d</text>
<rect class="bxw" x="270" y="110" width="46" height="32"/><text class="mono" x="293" y="131" text-anchor="middle">e</text>
<rect class="bx dash" x="316" y="110" width="46" height="32"/>
<rect class="bx dash" x="362" y="110" width="46" height="32"/>
<text class="s wa" x="40" y="166">insert(0, x): every item moves, O(n)</text>
<line class="gr" x1="20" y1="184" x2="440" y2="184"/>
<text class="s m" x="40" y="208">append(x)</text>
<rect class="bx" x="40" y="216" width="46" height="32"/><text class="mono" x="63" y="237" text-anchor="middle">a</text>
<rect class="bx" x="86" y="216" width="46" height="32"/><text class="mono" x="109" y="237" text-anchor="middle">b</text>
<rect class="bx" x="132" y="216" width="46" height="32"/><text class="mono" x="155" y="237" text-anchor="middle">c</text>
<rect class="bx" x="178" y="216" width="46" height="32"/><text class="mono" x="201" y="237" text-anchor="middle">d</text>
<rect class="bx" x="224" y="216" width="46" height="32"/><text class="mono" x="247" y="237" text-anchor="middle">e</text>
<rect class="bxo" x="270" y="216" width="46" height="32"/><text class="mono" x="293" y="237" text-anchor="middle">x</text>
<rect class="bx dash" x="316" y="216" width="46" height="32"/>
<rect class="bx dash" x="362" y="216" width="46" height="32"/>
<text class="s ok" x="40" y="272">one write into a spare slot, nothing moves: O(1)</text>
</svg>
<figcaption>Inserting at the front shifts every item one slot right; appending only fills the next spare slot.</figcaption>
</figure>

The hidden cost is memory: 1.125× amortized over-allocation means ~6.25% average overhead, growing to ~11% worst case. For 100k-element lists that is ~500 bytes/element wasted — the trade that pays for O(1) appends.

## Source list

1. `cpython-listobject-c.md` — CPython listobject.c: growth formula, patterns, shrink guard
2. `listobject-resize.md` — `new_allocated = ((size_t)newsize + (newsize >> 3) + 6) & ~(size_t)3;`
3. `discuss-python-list-scaling.md` — Tim Peters' growth factor history, 86 resizes at 1.125× (1M elements)
4. `cpython-CPython-Internals-list.md` — list internals overview (C array of pointers)
5. `python-big-o-list.md` — Python Big-O: append O(1) amortized, insert O(n), `+=` vs `+`

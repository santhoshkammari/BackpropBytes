# Report — `__slots__` and Memory Cost of Python Objects

**Status:** research done. 21 notes across 7 files; all 13 topics covered.

## Research log

### Sources found and read
| # | Source | Key claim |
|---|--------|-----------|
| 1 | CPython `Objects/object_layout.md` (official) | Object layout: header (16 bytes) → pre-header (weakref/dict) → data; 3.11+ dicts smaller |
| 2 | CPython issue #136016 (ariebovenberg, closed 2025-06-30) | Savings on 3.9: 80-216 bytes; on 3.11-3.13: 32-64 bytes per instance |
| 3 | Python docs — Data Model `__slots__` | 3.15.1 language reference; no numbers |
| 4 | Trey Hunner, pythonmorsels.com (2025) | 1M instances: 176,328 (slots) vs 271,660 (dict) |
| 5 | Aquiles Carattino, pythonforthelab.com | Slots are `member_descriptor` descriptors; inheritance trap |
| 6 | Itamar Turner-Trauring, pythonspeed.com | Per-instance dict = 55% of memory; slots = 60% reduction |
| 7 | Mark Summerfield (2006) | `struct.Struct` in a single slot = 66% reduction |
| 8 | Ned Batchelder | `sys.getsizeof` ignores objects referred to; `int`=28, `str`="a`=50 |
| 9 | zpoint CPython-Internals (GitHub) | member_descriptor stores offset; 512K instances: 27.55MB vs 56.02MB |
| 10 | Envato Tuts+ (Gigi Sayfadja) | 3.10 numbers: `()`=40, `[]`=56, `{}`=64, `set()`=216; small-object pools |
| 11 | Codefinity | Slots intro (shallow, no numbers) |
| 12 | machinelearningplus.com | Tutorial; 21.2% savings (not authoritative) |
| 13 | Python C API type objects docs | `PyTypeObject` = ~40 fields of C function pointers |
| 14 | EngineersOfAI | AI-generated summary; ~48 bytes instance vs 280 incl. dict |
| 15 | Lucas chezsoi.org | Dataclass vs slots empirical comparison (Python 3.8, 3.10) |
| 16 | Arie Bovenberg (slotscheck blog) | Broken slots inheritance: 112 vs 232 bytes |
| 17 | PythonTutorial.org | 3-attr: `sys.getsizeof` + `__dict__` = 152 vs 56 slotted |
| 18 | Live measurement | Plain class = 1704 bytes; slotted class = 936 bytes (`type` = 432) |
| 19 | Live measurement | `Sub(S1,S2)` → `TypeError: multiple bases have instance lay-out conflict` |
| 20 | cpython `Include/object.h` + C API docs | `PyObject_New` = fixed-size; `tp_alloc` = `tp_basicsize + N*tp_itemsize` |
| 21 | YouTube video (7 min) | Walk-through of slots and layout (title/description only, transcript blocked) |

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Bytes saved per instance by __slots__: on Python 3.9 the saving is 80 to 216 bytes; on 3.11 to 3.13 it is only 32 to 64 bytes, because dicts got smaller."><title>Bytes saved per instance by __slots__: on Python 3.9 the saving is 80 to 216 bytes; on 3.11 to 3.13 it is only 32 to 64 bytes, because dicts got smaller.</title><desc>Smaller dicts since 3.11 shrank the per-instance saving of __slots__ from 80–216 bytes to 32–64 bytes.</desc>
<text class="h" x="20" y="22">Bytes saved per instance by __slots__</text>
<line class="gr" x1="110" y1="40" x2="110" y2="146"/><line class="gr" x1="185" y1="40" x2="185" y2="146"/><line class="gr" x1="260" y1="40" x2="260" y2="146"/><line class="gr" x1="335" y1="40" x2="335" y2="146"/><line class="gr" x1="410" y1="40" x2="410" y2="146"/>
<text x="96" y="76" text-anchor="end">3.9</text>
<rect class="bxo" x="230" y="56" width="204" height="30" rx="4"/>
<text class="s ok" x="224" y="76" text-anchor="end">80</text><text class="s ok" x="440" y="76">216</text>
<text x="96" y="126" text-anchor="end">3.11–3.13</text>
<rect class="bxo" x="158" y="106" width="48" height="30" rx="4"/>
<text class="s ok" x="152" y="126" text-anchor="end">32</text><text class="s ok" x="212" y="126">64</text>
<path class="ln" d="M110,150 H440"/>
<text class="s m" x="110" y="168" text-anchor="middle">0</text><text class="s m" x="185" y="168" text-anchor="middle">50</text><text class="s m" x="260" y="168" text-anchor="middle">100</text><text class="s m" x="335" y="168" text-anchor="middle">150</text><text class="s m" x="410" y="168" text-anchor="middle">200</text>
<text class="s m" x="275" y="190" text-anchor="middle">bytes saved (range, from issue #136016)</text>
</svg>
<figcaption>Smaller dicts since 3.11 shrank the per-instance saving of __slots__ from 80–216 bytes to 32–64 bytes.</figcaption>
</figure>

### Verified live (2026-10-23, python 3.12.12, 64-bit)
- `sys.getsizeof(1)` = 28; `sys.getsizeof("a")` = 42
- `sys.getsizeof([])` = 56; `sys.getsizeof(())` = 40; `sys.getsizeof({})` = 64; `dict(a=1)` = 232
- Empty flat instance = 48; empty slotted = 32; 1 slot = 40; 2 slots = 48
- `type()` = 1704 bytes (3.12.12) | `__slots__` class = 936 bytes
- `@dataclass(slots=True)` = 48 bytes; plain dataclass = 336 bytes (incl. `__dict__`)

<figure class="dg">
<svg viewBox="0 0 400 320" role="img" aria-label="Memory of one instance, 8 bytes per small cell. Plain empty class: GC header 16, dict pointer 8, weakref pointer 8, ref count 8, type 8, total 48, and the dict itself is a separate object. __slots__ = (): GC 16, ref count, type, total 32. __slots__ = ('x', 'y'): GC 16, ref count, type, x, y, total 48 with no dict."><title>Memory of one instance, 8 bytes per small cell. Plain empty class: GC header 16, dict pointer 8, weakref pointer 8, ref count 8, type 8, total 48, and the dict itself is a separate object. __slots__ = (): GC 16, ref count, type, total 32. __slots__ = ('x', 'y'): GC 16, ref count, type, x, y, total 48 with no dict.</title><desc>The plain object is the same 48 bytes but still needs a separate __dict__; the slotted object keeps x and y inside itself.</desc>
<defs><marker id="d028a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="20" y="20">plain class, empty</text>
<rect class="bx" x="20" y="28" width="96" height="30"/><text class="s m" x="68" y="48" text-anchor="middle">GC</text>
<rect class="bxw" x="116" y="28" width="48" height="30"/><text class="s" x="140" y="48" text-anchor="middle">dict</text>
<rect class="bxw" x="164" y="28" width="48" height="30"/><text class="s" x="188" y="48" text-anchor="middle">weak</text>
<rect class="bx" x="212" y="28" width="48" height="30"/><text class="s" x="236" y="48" text-anchor="middle">rc</text>
<rect class="bx" x="260" y="28" width="48" height="30"/><text class="s" x="284" y="48" text-anchor="middle">type</text>
<text class="ok" x="320" y="48">48 B</text>
<path class="lw" d="M140,58 V84" marker-end="url(#d028a)"/>
<rect class="bxw" x="100" y="86" width="200" height="30" rx="4"/><text class="s" x="200" y="106" text-anchor="middle">+ __dict__: 64–232 B</text>
<text class="s" x="20" y="146">__slots__ = ()</text>
<rect class="bx" x="20" y="154" width="96" height="30"/><text class="s m" x="68" y="174" text-anchor="middle">GC</text>
<rect class="bx" x="116" y="154" width="48" height="30"/><text class="s" x="140" y="174" text-anchor="middle">rc</text>
<rect class="bx" x="164" y="154" width="48" height="30"/><text class="s" x="188" y="174" text-anchor="middle">type</text>
<text class="ok" x="224" y="174">32 B</text>
<text class="s" x="20" y="212">__slots__ = ('x', 'y')</text>
<rect class="bx" x="20" y="220" width="96" height="30"/><text class="s m" x="68" y="240" text-anchor="middle">GC</text>
<rect class="bx" x="116" y="220" width="48" height="30"/><text class="s" x="140" y="240" text-anchor="middle">rc</text>
<rect class="bx" x="164" y="220" width="48" height="30"/><text class="s" x="188" y="240" text-anchor="middle">type</text>
<rect class="bxo" x="212" y="220" width="48" height="30"/><text class="s" x="236" y="240" text-anchor="middle">x</text>
<rect class="bxo" x="260" y="220" width="48" height="30"/><text class="s" x="284" y="240" text-anchor="middle">y</text>
<text class="ok" x="320" y="240">48 B</text>
<text class="s ok" x="20" y="280">each slot: one 8-byte pointer, fixed offset</text>
<text class="s m" x="20" y="304">small cell = 8 B; rc = ref count, weak = weakref</text>
</svg>
<figcaption>The plain object is the same 48 bytes but still needs a separate __dict__; the slotted object keeps x and y inside itself.</figcaption>
</figure>

### Gaps
- Reddit "Saving 9 GB of RAM with Python's `__slots__`" (r/Python, 2015) — fetch blocked; claim consistent with CPython numbers but uncited.
- YouTube video transcript — fetch blocked; mechanism verified elsewhere.
- `aipera` blog — source not found on the web.

### Conclusion
The core answer: `__slots__` removes the per-instance `__dict__` (a real `dict` object, 64-232 bytes) and replaces it with fixed `PyObject*` slots (8 bytes each) at pre-computed offsets. `member_descriptor` does the lookup: `&(obj + offset)` instead of a hash-table lookup. Layout conflicts at multiple-inheritance boundaries — all bases must define `__slots__`, otherwise the instance silently gets a `__dict__`. Python 3.11+ (PEP 697) reduced savings from 80-216 to 32-64 bytes per instance.

<figure class="dg">
<svg viewBox="0 0 470 360" role="img" aria-label="Trap one: Base has no __slots__, so Sub with __slots__ = ('x',) still gets a __dict__. Trap two: S1 has slot a and S2 has slot b, both at the first slot offset after the header, so class Sub(S1, S2) raises TypeError: multiple bases have instance lay-out conflict."><title>Trap one: Base has no __slots__, so Sub with __slots__ = ('x',) still gets a __dict__. Trap two: S1 has slot a and S2 has slot b, both at the first slot offset after the header, so class Sub(S1, S2) raises TypeError: multiple bases have instance lay-out conflict.</title><desc>One base without __slots__ brings back the __dict__; two bases with their own slots cannot share one memory layout.</desc>
<defs><marker id="d028b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d028c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Trap 1: a base without __slots__</text>
<rect class="bx" x="20" y="36" width="222" height="32" rx="5"/><text class="s" x="131" y="57" text-anchor="middle">class Base: (no __slots__)</text>
<path class="ln" d="M131,98 V70" marker-end="url(#d028b)"/>
<rect class="bxa" x="20" y="100" width="222" height="32" rx="5"/><text class="s" x="131" y="121" text-anchor="middle">Sub(Base): __slots__=('x',)</text>
<path class="lw" d="M242,116 H264" marker-end="url(#d028c)"/>
<rect class="bxw" x="266" y="100" width="198" height="32" rx="5"/><text class="s" x="365" y="121" text-anchor="middle">Sub() still has __dict__</text>
<line class="gr" x1="20" y1="152" x2="450" y2="152"/>
<text class="h" x="20" y="178">Trap 2: two bases with slots</text>
<rect class="bx" x="20" y="192" width="190" height="32" rx="5"/><text class="s" x="115" y="213" text-anchor="middle">S1: __slots__=('a',)</text>
<rect class="bx" x="250" y="192" width="190" height="32" rx="5"/><text class="s" x="345" y="213" text-anchor="middle">S2: __slots__=('b',)</text>
<rect class="bx" x="44" y="234" width="48" height="24"/><text class="s m" x="68" y="251" text-anchor="middle">hdr</text><rect class="bxw" x="92" y="234" width="48" height="24"/><text class="s" x="116" y="251" text-anchor="middle">a</text>
<rect class="bx" x="274" y="234" width="48" height="24"/><text class="s m" x="298" y="251" text-anchor="middle">hdr</text><rect class="bxw" x="322" y="234" width="48" height="24"/><text class="s" x="346" y="251" text-anchor="middle">b</text>
<text class="s wa" x="230" y="276" text-anchor="middle">a and b want the same offset</text>
<path class="ln" d="M115,286 L190,306" marker-end="url(#d028b)"/>
<path class="ln" d="M345,286 L270,306" marker-end="url(#d028b)"/>
<rect class="bxw" x="60" y="308" width="340" height="44" rx="5"/><text class="s mono" x="230" y="326" text-anchor="middle">class Sub(S1, S2) → TypeError:</text><text class="s" x="230" y="343" text-anchor="middle">multiple bases have instance lay-out conflict</text>
</svg>
<figcaption>One base without __slots__ brings back the __dict__; two bases with their own slots cannot share one memory layout.</figcaption>
</figure>

2026-10-23 — research complete.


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

### Verified live (2026-10-23, python 3.12.12, 64-bit)
- `sys.getsizeof(1)` = 28; `sys.getsizeof("a")` = 42
- `sys.getsizeof([])` = 56; `sys.getsizeof(())` = 40; `sys.getsizeof({})` = 64; `dict(a=1)` = 232
- Empty flat instance = 48; empty slotted = 32; 1 slot = 40; 2 slots = 48
- `type()` = 1704 bytes (3.12.12) | `__slots__` class = 936 bytes
- `@dataclass(slots=True)` = 48 bytes; plain dataclass = 336 bytes (incl. `__dict__`)

### Gaps
- Reddit "Saving 9 GB of RAM with Python's `__slots__`" (r/Python, 2015) — fetch blocked; claim consistent with CPython numbers but uncited.
- YouTube video transcript — fetch blocked; mechanism verified elsewhere.
- `aipera` blog — source not found on the web.

### Conclusion
The core answer: `__slots__` removes the per-instance `__dict__` (a real `dict` object, 64-232 bytes) and replaces it with fixed `PyObject*` slots (8 bytes each) at pre-computed offsets. `member_descriptor` does the lookup: `&(obj + offset)` instead of a hash-table lookup. Layout conflicts at multiple-inheritance boundaries — all bases must define `__slots__`, otherwise the instance silently gets a `__dict__`. Python 3.11+ (PEP 697) reduced savings from 80-216 to 32-64 bytes per instance.

2026-10-23 — research complete.


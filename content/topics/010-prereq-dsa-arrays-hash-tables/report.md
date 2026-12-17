# Report — 010 Prereq DSA: Arrays & Hash Tables

**Status:** research complete, notes written
**Written:** October 23, 2026

## What was researched
CPython's three fundamental containers — `list` (dynamic array), `dict` (compact hash table), `set` (hash table of entries) — plus the fundamentals: amortized analysis, hashing, collisions, probing, C memory layout, memcpy, and the CPython allocator.

## Sources deep-read (one note per source, target dir)

### CPython sources (primary)
| Note | Source | Focus |
|---|---|---|
| `CPython-listobject.md` | `raw.githubusercontent.com/python/cpython/main/Objects/listobject.c` | `PyObject_VAR_HEAD`, `ob_item`, `allocated`, resize formula `((n + n>>3 + 6) & ~3)`, growth 0/4/8/16/24/32…, free lists, insert shift |
| `CPython-dictobject.md` | `raw.githubusercontent.com/python/cpython/main/Objects/dictobject.c` | `PyDictKeysObject` layout, 8-bit→16-bit→32-bit indices, `USABLE_FRACTION(n)=(n<<1)/3` = 2/3 load, split/combined tables, perturb probing (`5*j+1`, `perturb >>= 5`) |
| `CPython-setobject.md` | `raw.githubusercontent.com/python/cpython/main/Objects/setobject.c` | `setentry` = key+hash, linear-probes-9-then-perturb, 60% fill cap, 2x/4x growth, `smalltable` 8-entry inline, `finger` pop |
| `pee-412-key-sharing-dict.md` | peps.python.org/pep-0412 | Split-table key sharing (Mark Shannon), `__dict__` semantics |

### Standards references
| Note | Source | Focus |
|---|---|---|
| `wiki-dynamic-array.md` | en.wikipedia.org/wiki/Dynamic_array | Geometric expansion, geometric-vs-slow growth, CPython's 1.125 factor, amortized cost, table |
| `wiki-hash-table.md` | en.wikipedia.org/wiki/Hash_table | Open addressing vs separate chaining, linear probing, load factor, runs, Cuckoo/Hopscotch/Robin Hood |
| `array-vs-hash-tables.md` | YouAcademy, StackExchange, dbader | When to use an array vs a dict; index-by-position vs index-by-hash |
| `c-memory-layout-arrays.md` | Dive Into Systems, shivi.io, obregon.substack | C contiguous arrays, `arr[i] == *(arr+i)`, pointer arithmetic, cache locality |
| `copy-arrays-memcpy.md` | cppreference, GeeksforGeeks, Microsoft | `memcpy` semantics, COW at pointer level, `memmove` for overlap |
| `CPython-object-allocator.md` | docs.python.org + memray + blogs | pymalloc (≤512 B: arenas/pools/size classes), malloc (>512 B) |

### Secondary expert blogs
| Note | Source | Focus |
|---|---|---|
| `rcoh-list-internals.md` | rcoh.me (2017) | Growth ~12% vs Java 50% / Ruby 100%, insert(0) O(n), timsort binary sort |
| `laurate-list-implementation.md` | laurantluce.com (2011) | Memory diagrams: `l.append(1)`, `l.insert(1,5)` with real code, 27 reallocs per 1000 appends |
| `codingconfessions-set-implementation.md` | blog.codingconfessions.com (2024) | Set hash table: `smalltable` inline, tombstones (`dummy`), burden, load factors, pop |
| `fluentpython-sets-and-dicts.md` | fluentpython.com (2022) | 10M-item experiment (0.5µs/needle), set buckets 8B, indices-entries split, PEP 412, shared keys |

## What we now know (verified claims)
- A CPython `list` = dynamic array: `PyObject **ob_item` + `allocated`, grow `n + n/8 + 6` rounded to 4, O(1) amortized appends, O(n) insert/delete by shift.
- A CPython `dict` = open-addressed hash table: split indices array (8-bit→16-bit widening) + dense `entries` array; queries are `hash & mask` then probe `5*j+1 + perturb` (Tim Peters, `PERTURB_SHIFT=5`); dicts resize at 2/3 load.
- A CPython `set` = same shape with entries `(key, hash)` only; load capped at 60%; probes 9 + perturb; uses a `smalltable` of 8 entries inline.
- In both, `del` posts a **tombstone** (dict: `DKIX_DUMMY`; set: `dummy` with hash -1) so probe sequences stay valid.
- Hashes are cached inside entries (`me_hash`); str/bytes hashes are SipHash + random salt (PEP 456, security).
- Python's `pymalloc` handles ≤ 512 B objects via arenas; allocations > 512 B go straight to system `malloc`.
- Python's cache friendliness comes from contiguous pointer arrays; duplicated objects are not contiguous.
- Growth factors across languages: CPython 1.125, Java 1.5, Go 1.25–2, Rust 2, CDeque-style 2.

## Questions I still have (open)
- CPython 3.13+ where `py_list_resize`'s modern version handles the `+3` tight overallocation: is there a newer Wikipedia blob still correct?
- The "100µs/1000 needles" performance numbers in the replication of the FluentPython experiment (current hardware differs; numbers are hardware-dependent, shown as 512µs in the 2022 environment).
- Whether modern CPython's `_Py_memory_repeat()` is worth detailing in the slice note — it appears in listobject.c's `list_repeat` imp.

## Readings left off the list (high value, not read here)
- Ten Thousand Meters' "How Python dictionaries work" (timed out at 60s on webfetch). Worth retrying: it benchmarks dict memory growth.
- `CPython Objects/dictnotes.txt` — Tim Peters' treatise on dict design; write at some point.
- A visit to `lib/test/test_dict.py` for pathological-hash tests (e.g. the known 200k-lookup disaster) — good for the CVE/DoS tax angle.

## Direction for next session
- `011 functions are objects` — first, or continue `010` report run-through?
- Tag the open questions (C++ first-time dict, `test_dict.py` DoS) for a light pass.

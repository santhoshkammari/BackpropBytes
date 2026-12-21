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

<figure class="dg">
<svg viewBox="0 0 480 390" role="img" aria-label="A list struct holds ob_size 5 and allocated 8 and points to an array of 8 pointer slots, 5 used and 3 spare. A step chart shows allocated jumping to 4, 8, 16, 24 and 32 while len grows one by one."><title>A list struct holds ob_size 5 and allocated 8 and points to an array of 8 pointer slots, 5 used and 3 spare. A step chart shows allocated jumping to 4, 8, 16, 24 and 32 while len grows one by one.</title><desc>Spare slots make append cheap: allocated jumps to 4, 8, 16, 24, 32 while len grows by one, so most appends need no resize.</desc>
<defs><marker id="d015a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">list = struct + pointer array</text>
<rect class="bx" x="20" y="40" width="150" height="92" rx="6"/>
<text class="s m" x="30" y="58">PyListObject</text>
<text class="s mono" x="30" y="80">ob_size   = 5</text>
<text class="s mono" x="30" y="100">allocated = 8</text>
<text class="s mono" x="30" y="120">ob_item</text>
<circle class="fa" cx="150" cy="116" r="4"/>
<path class="ln" d="M156,116 C178,116 176,77 197,77" marker-end="url(#d015a)"/>
<text class="s m" x="200" y="52">ob_item: 8 slots</text>
<rect class="bxa" x="200" y="60" width="32" height="34"/><text class="s mono" x="216" y="82" text-anchor="middle">p0</text>
<rect class="bxa" x="232" y="60" width="32" height="34"/><text class="s mono" x="248" y="82" text-anchor="middle">p1</text>
<rect class="bxa" x="264" y="60" width="32" height="34"/><text class="s mono" x="280" y="82" text-anchor="middle">p2</text>
<rect class="bxa" x="296" y="60" width="32" height="34"/><text class="s mono" x="312" y="82" text-anchor="middle">p3</text>
<rect class="bxa" x="328" y="60" width="32" height="34"/><text class="s mono" x="344" y="82" text-anchor="middle">p4</text>
<rect class="bx dash" x="360" y="60" width="32" height="34"/>
<rect class="bx dash" x="392" y="60" width="32" height="34"/>
<rect class="bx dash" x="424" y="60" width="32" height="34"/>
<path class="la" d="M202,104 H358"/><text class="s ac" x="280" y="120" text-anchor="middle">used: ob_size = 5</text>
<path class="ln" d="M362,104 H454"/><text class="s m" x="408" y="120" text-anchor="middle">spare: 3</text>
<text class="h" x="20" y="166">allocated vs len while appending</text>
<path class="ln" d="M60,316 H452"/>
<path class="ln" d="M60,316 V180"/>
<text class="s m" x="20" y="186">slots</text>
<text class="s m" x="80" y="204">solid: allocated</text>
<text class="s m" x="80" y="222">dashed: len</text>
<path class="ln dash" d="M60,316 L444,188"/>
<path class="la" d="M60,316 H72 V300 H120 V284 H168 V252 H264 V220 H360 V188 H444"/>
<text class="s ac" x="96" y="294" text-anchor="middle">4</text>
<text class="s ac" x="144" y="278" text-anchor="middle">8</text>
<text class="s ac" x="216" y="246" text-anchor="middle">16</text>
<text class="s ac" x="312" y="214" text-anchor="middle">24</text>
<text class="s ac" x="402" y="182" text-anchor="middle">32</text>
<text class="s m" x="60" y="332" text-anchor="middle">0</text>
<text class="s m" x="156" y="332" text-anchor="middle">8</text>
<text class="s m" x="252" y="332" text-anchor="middle">16</text>
<text class="s m" x="348" y="332" text-anchor="middle">24</text>
<text class="s m" x="444" y="332" text-anchor="middle">32</text>
<text class="s m" x="252" y="350" text-anchor="middle">len (items appended)</text>
<text class="s mono" x="20" y="378">grow: (n + (n&gt;&gt;3) + 6) &amp; ~3   e.g. n=9 → 16</text>
</svg>
<figcaption>Spare slots make append cheap: allocated jumps to 4, 8, 16, 24, 32 while len grows by one, so most appends need no resize.</figcaption>
</figure>

- A CPython `dict` = open-addressed hash table: split indices array (8-bit→16-bit widening) + dense `entries` array; queries are `hash & mask` then probe `5*j+1 + perturb` (Tim Peters, `PERTURB_SHIFT=5`); dicts resize at 2/3 load.

<figure class="dg">
<svg viewBox="0 0 480 376" role="img" aria-label="Dict with keys 3 and 11 and 8 index slots. Key 3 hashes to slot 3 and is entry 0. Key 11 also lands on slot 3, so the probe moves to slot 0, which points to entry 1."><title>Dict with keys 3 and 11 and 8 index slots. Key 3 hashes to slot 3 and is entry 0. Key 11 also lands on slot 3, so the probe moves to slot 0, which points to entry 1.</title><desc>The dict keeps a small index array and a dense entries array; key 11 collides with key 3 at slot 3, and the probe sends it to slot 0.</desc>
<defs><marker id="d015b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d015c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">d = {3: 'a', 11: 'b'}</text>
<text class="s m" x="20" y="42">8 index slots (mask 7), room for 5 entries</text>
<text class="s ac" x="168" y="66" text-anchor="middle">probe for key 11</text>
<path class="la" d="M230,94 Q168,56 108,92" marker-end="url(#d015c)"/>
<text class="s m" x="20" y="134">indices</text>
<text class="s m" x="102" y="106" text-anchor="middle">0</text>
<text class="s m" x="146" y="106" text-anchor="middle">1</text>
<text class="s m" x="190" y="106" text-anchor="middle">2</text>
<text class="s m" x="234" y="106" text-anchor="middle">3</text>
<text class="s m" x="278" y="106" text-anchor="middle">4</text>
<text class="s m" x="322" y="106" text-anchor="middle">5</text>
<text class="s m" x="366" y="106" text-anchor="middle">6</text>
<text class="s m" x="410" y="106" text-anchor="middle">7</text>
<rect class="bxa" x="80" y="112" width="44" height="34"/><text class="mono" x="102" y="134" text-anchor="middle">1</text>
<rect class="bx" x="124" y="112" width="44" height="34"/><text class="m mono" x="146" y="134" text-anchor="middle">–</text>
<rect class="bx" x="168" y="112" width="44" height="34"/><text class="m mono" x="190" y="134" text-anchor="middle">–</text>
<rect class="bxa" x="212" y="112" width="44" height="34"/><text class="mono" x="234" y="134" text-anchor="middle">0</text>
<rect class="bx" x="256" y="112" width="44" height="34"/><text class="m mono" x="278" y="134" text-anchor="middle">–</text>
<rect class="bx" x="300" y="112" width="44" height="34"/><text class="m mono" x="322" y="134" text-anchor="middle">–</text>
<rect class="bx" x="344" y="112" width="44" height="34"/><text class="m mono" x="366" y="134" text-anchor="middle">–</text>
<rect class="bx" x="388" y="112" width="44" height="34"/><text class="m mono" x="410" y="134" text-anchor="middle">–</text>
<path class="ln" d="M234,146 V166 H404 V214 H384" marker-end="url(#d015b)"/>
<path class="ln" d="M102,146 V166 H60 V242 H76" marker-end="url(#d015b)"/>
<text class="s m" x="100" y="192" text-anchor="middle">#</text>
<text class="s m" x="160" y="192" text-anchor="middle">hash</text>
<text class="s m" x="240" y="192" text-anchor="middle">key</text>
<text class="s m" x="330" y="192" text-anchor="middle">value</text>
<rect class="bx" x="80" y="200" width="300" height="56"/>
<path class="gr" d="M80,228 H380 M120,200 V256 M200,200 V256 M280,200 V256"/>
<text class="mono" x="100" y="219" text-anchor="middle">0</text><text class="mono" x="160" y="219" text-anchor="middle">3</text><text class="mono" x="240" y="219" text-anchor="middle">3</text><text class="mono" x="330" y="219" text-anchor="middle">'a'</text>
<text class="mono" x="100" y="247" text-anchor="middle">1</text><text class="mono" x="160" y="247" text-anchor="middle">11</text><text class="mono" x="240" y="247" text-anchor="middle">11</text><text class="mono" x="330" y="247" text-anchor="middle">'b'</text>
<text class="s m" x="80" y="274">entries: dense, in insert order</text>
<text class="s mono" x="20" y="302">put 3:  3 &amp; 7 = 3, slot 3 empty: store 0</text>
<text class="s mono" x="20" y="322">put 11: 11 &amp; 7 = 3, slot 3 taken (hash 3 ≠ 11)</text>
<text class="s mono ac" x="20" y="342">   next i = (5·3 + perturb + 1) &amp; 7 = 0</text>
<text class="s mono ac" x="20" y="362">   (perturb = 11 &gt;&gt; 5 = 0), slot 0 empty: store 1</text>
</svg>
<figcaption>The dict keeps a small index array and a dense entries array; key 11 collides with key 3 at slot 3, and the probe sends it to slot 0.</figcaption>
</figure>

- A CPython `set` = same shape with entries `(key, hash)` only; load capped at 60%; probes 9 + perturb; uses a `smalltable` of 8 entries inline.
- In both, `del` posts a **tombstone** (dict: `DKIX_DUMMY`; set: `dummy` with hash -1) so probe sequences stay valid.

<figure class="dg">
<svg viewBox="0 0 480 256" role="img" aria-label="After del d[3], a lookup of 11 starts at slot 3. If slot 3 were EMPTY the search would stop with KeyError. Because slot 3 holds DUMMY, the search goes on to slot 0 and finds 'b'."><title>After del d[3], a lookup of 11 starts at slot 3. If slot 3 were EMPTY the search would stop with KeyError. Because slot 3 holds DUMMY, the search goes on to slot 0 and finds 'b'.</title><desc>Delete must leave a DUMMY marker: an EMPTY slot would end the search early and hide key 11.</desc>
<defs><marker id="d015d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d015e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">del d[3], then look up d[11]</text>
<text class="s m" x="20" y="44">start slot: 11 &amp; 7 = 3 (it held key 3)</text>
<text class="s wa" x="20" y="74">a) if del wrote EMPTY (-1) into slot 3</text>
<rect class="bx" x="20" y="84" width="140" height="36" rx="5"/><text x="90" y="107" text-anchor="middle">slot 3: EMPTY</text>
<path class="lw" d="M160,102 H186" marker-end="url(#d015d)"/>
<rect class="bxw" x="190" y="84" width="120" height="36" rx="5"/><text class="wa" x="250" y="107" text-anchor="middle">KeyError</text>
<text class="s wa" x="322" y="107">but 11 is in slot 0</text>
<text class="s ac" x="20" y="152">b) CPython writes DUMMY (-2) into slot 3</text>
<rect class="bxa" x="20" y="162" width="140" height="36" rx="5"/><text x="90" y="185" text-anchor="middle">slot 3: DUMMY</text>
<path class="la" d="M160,180 H186" marker-end="url(#d015e)"/>
<rect class="bxa" x="190" y="162" width="150" height="36" rx="5"/><text x="265" y="185" text-anchor="middle">slot 0: entry 1</text>
<path class="la" d="M340,180 H366" marker-end="url(#d015e)"/>
<rect class="bxo" x="370" y="162" width="96" height="36" rx="5"/><text class="ok" x="418" y="185" text-anchor="middle">found 'b'</text>
<text class="s m" x="20" y="224">entry 1 has hash 11 and key 11: a hit</text>
<text class="s m" x="20" y="244">the dummy keeps the probe chain unbroken</text>
</svg>
<figcaption>Delete must leave a DUMMY marker: an EMPTY slot would end the search early and hide key 11.</figcaption>
</figure>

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

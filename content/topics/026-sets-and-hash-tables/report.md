# 026 — Sets and hash tables

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Read the CPython source → verify every number in a live interpreter → draw it → write

## What we are looking at

A `set` is a dictionary that forgot its values: an open-addressed hash table that stores only keys, with 16 bytes per slot instead of 24. Membership, insert and delete are O(1) on average because the slot is computed from the hash; the price is that iteration order is the table's memory order, not insertion order, and it can change between runs for strings. `frozenset` is the immutable, hashable twin, and its hash is an order-independent XOR of its elements' hashes.

---

## Deep reads

### Source 1: CPython `Include/cpython/setobject.h` — the struct
**URL:** https://github.com/python/cpython/blob/main/Include/cpython/setobject.h

- **One struct for both types.** `PySetObject` backs `set` and `frozenset`. Invariant for sets: `hash == -1`. For frozensets: `hash` is the cached hash, or `-1` before it is computed.
- **Three kinds of entry**, documented at the top of the header:
  - *Unused*: `key == NULL` and `hash == 0`.
  - *Dummy*: `key` is a sentinel and `hash == -1` (left behind by a deletion).
  - *Active*: a real key with its cached hash.
- **The fields that explain everything else:**
  - `fill` — active + dummy entries.
  - `used` — active entries only (`len(set)`).
  - `mask` — `size - 1`; the table size is a power of two, so `hash & mask` is `hash % size`.
  - `table` — pointer to `smalltable` for small sets, or to malloc'ed memory; never NULL.
  - `finger` — where `pop()` resumes its scan.
  - `smalltable[8]` — the inline table, so a small set is one allocation.
- `PySet_MINSIZE` is 8, and `setentry` is `{PyObject *key; Py_hash_t hash;}`, 16 bytes on a 64-bit build.

<figure class="dg">
<svg viewBox="0 0 520 340" role="img" aria-label="The PySetObject struct has fields fill 5, used 4, mask 7, table, hash and smalltable 8. Its table has 8 slots: four active keys, one dummy, three unused. Each entry is a key pointer plus a cached hash, 16 bytes.">
<defs><marker id="d026a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">PySetObject: shared by set and frozenset</text>
<rect class="bx" x="20" y="30" width="220" height="24" rx="4"/><text class="mono" x="30" y="47">fill = 5</text><text class="s m" x="132" y="47">active + dummy</text>
<rect class="bx" x="20" y="58" width="220" height="24" rx="4"/><text class="mono" x="30" y="75">used = 4</text><text class="s m" x="132" y="75">active only</text>
<rect class="bx" x="20" y="86" width="220" height="24" rx="4"/><text class="mono" x="30" y="103">mask = 7</text><text class="s m" x="132" y="103">size - 1 = 7</text>
<rect class="bxa" x="20" y="114" width="220" height="24" rx="4"/><text class="mono" x="30" y="131">table</text><text class="s m" x="132" y="131">never NULL</text>
<path class="la" d="M240,126 H266" marker-end="url(#d026a)"/>
<rect class="bx" x="20" y="142" width="220" height="24" rx="4"/><text class="mono" x="30" y="159">hash = -1</text><text class="s m" x="132" y="159">frozenset: cached</text>
<rect class="bx" x="20" y="170" width="220" height="24" rx="4"/><text class="mono" x="30" y="187">smalltable[8]</text><text class="s m" x="150" y="187">inline</text>
<rect class="bxa" x="272" y="40" width="52" height="44" rx="5"/><text class="s m" x="276" y="55">0</text><text class="mono" x="298" y="74" text-anchor="middle">3</text>
<rect class="bxw" x="332" y="40" width="52" height="44" rx="5"/><text class="s m" x="336" y="55">1</text><text class="s" x="358" y="68" text-anchor="middle">dummy</text>
<rect class="bxa" x="392" y="40" width="52" height="44" rx="5"/><text class="s m" x="396" y="55">2</text><text class="mono" x="418" y="74" text-anchor="middle">1</text>
<rect class="bx" x="452" y="40" width="52" height="44" rx="5"/><text class="s m" x="456" y="55">3</text><text class="s m" x="478" y="68" text-anchor="middle">unused</text>
<rect class="bxa" x="272" y="96" width="52" height="44" rx="5"/><text class="s m" x="276" y="111">4</text><text class="mono" x="298" y="130" text-anchor="middle">2</text>
<rect class="bx" x="332" y="96" width="52" height="44" rx="5"/><text class="s m" x="336" y="111">5</text><text class="s m" x="358" y="124" text-anchor="middle">unused</text>
<rect class="bx" x="392" y="96" width="52" height="44" rx="5"/><text class="s m" x="396" y="111">6</text><text class="s m" x="418" y="124" text-anchor="middle">unused</text>
<rect class="bxa" x="452" y="96" width="52" height="44" rx="5"/><text class="s m" x="456" y="111">7</text><text class="mono" x="478" y="130" text-anchor="middle">4</text>
<rect class="bxa" x="20" y="214" width="20" height="20" rx="3"/><text class="s" x="50" y="229">active: key not NULL, hash = h(key)</text>
<rect class="bxw" x="20" y="242" width="20" height="20" rx="3"/><text class="s" x="50" y="257">dummy: sentinel key, hash = -1 (after delete)</text>
<rect class="bx" x="20" y="270" width="20" height="20" rx="3"/><text class="s" x="50" y="285">unused: key NULL, hash 0 (a probe stops here)</text>
<text class="s mono" x="20" y="316">setentry = key pointer (8 B) + cached hash (8 B) = 16 B</text>
<text class="s m" x="20" y="334">load factor = fill / (mask + 1) · iteration walks slots in index order</text>
</svg>
<figcaption>One struct holds both types: a power-of-two table of key+hash entries, with <code>fill</code> counting dummies and <code>used</code> counting real elements.</figcaption>
</figure>

### Source 2: CPython `Objects/setobject.c` — probing, insert, delete, resize
**URL:** https://github.com/python/cpython/blob/main/Objects/setobject.c

- **Heritage.** The file says it was "Derived from Objects/dictobject.c", and the lookup is "based on Algorithm D from Knuth Vol. 3, Sec. 6.4."
- **Hybrid probing.** The initial index is `i = (size_t)hash & mask`. It then checks a run of consecutive entries (`LINEAR_PROBES = 9`, so up to 10 entries) because nearby memory is cheap. Only after that run does it jump: `perturb >>= PERTURB_SHIFT` (5) and `i = (i*5 + 1 + perturb) & mask`. Linear probing for locality, a pseudo-random jump to break clusters.
- **Insert** reuses the first dummy it saw, so a delete-then-insert does not grow `fill`. If it lands in a truly unused slot, `fill++` and `used++`, then:

  ```c
  if ((size_t)so->fill*5 < mask*3)
      return 0;
  return set_table_resize(so, so->used>50000 ? so->used*2 : so->used*4);
  ```

  So a set grows when `fill * 5 >= mask * 3`: about 60% full, counting dummies. (The familiar 2/3 figure is the dict's `USABLE_FRACTION`; the set is stricter. See topic 024.)
- **Delete** finds the active entry, stores `hash = -1` and `key = dummy`, and decrements `used`; `fill` stays. Dummies are reused later but slow lookups until a resize purges them.
- **Resize** picks the smallest power of two greater than `minused` (minimum 8), reinserts only active entries with a no-comparison path, and sets `fill = used`. Quadrupling keeps the load low after a resize, so inserts are amortized O(1).
- **Update** (`s |= t`, `s.update(t)`) pre-resizes once when `(fill + len(t)) * 5 >= mask * 3`, instead of resizing on every insert.
- **Iteration** walks table slots from index 0 up, skipping unused and dummy slots. The iterator remembers `used` at creation; if it changes, `next()` raises `RuntimeError: Set changed size during iteration`.
- **`pop()`** starts at `finger`, returns the first active slot, and is therefore arbitrary, not smallest or first inserted.

<figure class="dg">
<svg viewBox="0 0 520 240" role="img" aria-label="With hash 37 and mask 31 the first slot is 5. The next 10 entries 5 through 14 are checked linearly. Then perturb becomes 1 and the index jumps to 27. With perturb now 0 the sequence continues 27, 8, 9.">
<defs><marker id="d026b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="20" y="20">hash = 37, mask = 31 (32 slots)</text>
<rect class="bxa" x="20" y="34" width="120" height="30" rx="5"/><text class="s mono" x="80" y="54" text-anchor="middle">i = 37 &amp; 31 = 5</text>
<path class="la" d="M140,49 H156" marker-end="url(#d026b)"/>
<rect class="bxa" x="160" y="34" width="30" height="30" rx="4"/><text class="mono" x="175" y="54" text-anchor="middle">5</text>
<rect class="bxa" x="193" y="34" width="30" height="30" rx="4"/><text class="mono" x="208" y="54" text-anchor="middle">6</text>
<rect class="bxa" x="226" y="34" width="30" height="30" rx="4"/><text class="mono" x="241" y="54" text-anchor="middle">7</text>
<rect class="bxa" x="259" y="34" width="30" height="30" rx="4"/><text class="mono" x="274" y="54" text-anchor="middle">8</text>
<rect class="bxa" x="292" y="34" width="30" height="30" rx="4"/><text class="mono" x="307" y="54" text-anchor="middle">9</text>
<rect class="bxa" x="325" y="34" width="30" height="30" rx="4"/><text class="mono" x="340" y="54" text-anchor="middle">10</text>
<rect class="bxa" x="358" y="34" width="30" height="30" rx="4"/><text class="mono" x="373" y="54" text-anchor="middle">11</text>
<rect class="bxa" x="391" y="34" width="30" height="30" rx="4"/><text class="mono" x="406" y="54" text-anchor="middle">12</text>
<rect class="bxa" x="424" y="34" width="30" height="30" rx="4"/><text class="mono" x="439" y="54" text-anchor="middle">13</text>
<rect class="bxa" x="457" y="34" width="30" height="30" rx="4"/><text class="mono" x="472" y="54" text-anchor="middle">14</text>
<text class="s m" x="160" y="82">10 consecutive entries in memory (LINEAR_PROBES = 9)</text>
<rect class="bxo" x="20" y="100" width="190" height="30" rx="5"/><text class="mono" x="115" y="120" text-anchor="middle">perturb = 37 &gt;&gt; 5 = 1</text>
<text class="mono" x="225" y="120">i = (5·5 + 1 + 1) &amp; 31 = 27</text>
<text class="s m" x="20" y="158">perturb = 0 now, so the jump becomes i = (5·i + 1) &amp; 31:</text>
<rect class="bx" x="20" y="170" width="50" height="30" rx="4"/><text class="mono" x="45" y="190" text-anchor="middle">27</text>
<path class="ln" d="M70,185 H86" marker-end="url(#d026b)"/>
<rect class="bx" x="88" y="170" width="50" height="30" rx="4"/><text class="mono" x="113" y="190" text-anchor="middle">8</text>
<path class="ln" d="M138,185 H154" marker-end="url(#d026b)"/>
<rect class="bx" x="156" y="170" width="50" height="30" rx="4"/><text class="mono" x="181" y="190" text-anchor="middle">9</text>
<text class="mono" x="220" y="190">…</text>
<text class="s m" x="20" y="226">the first cluster is cheap sequential memory; perturb spreads the rest</text>
</svg>
<figcaption>Probing checks ten neighbouring entries first, then jumps using the higher bits of the hash, so colliding keys do not all follow one path.</figcaption>
</figure>

### Source 3: CPython `setobject.c` — how `frozenset` hashes
- `frozenset_hash_impl` XORs `_shuffle_bits(entry->hash)` over every slot (including unused and dummy), removes the unused/dummy contribution by parity, then mixes in `(size + 1) * 1927868237` and a final avalanche. `-1` is remapped because it is the error code.
- XOR is commutative, so the hash depends on the elements, not their order in the table. Two equal frozensets built in different orders get the same hash.
- The result is cached in `so->hash`, so hashing a frozenset is O(1) after the first call.

<figure class="dg">
<svg viewBox="0 0 520 220" role="img" aria-label="Two frozensets with the same three elements in different table orders both XOR the shuffled hashes of their entries to the same value H, because XOR ignores order.">
<defs><marker id="d026c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">frozenset hash: XOR makes order irrelevant</text>
<text class="mono" x="20" y="56">{a, b, c}</text>
<rect class="bx" x="110" y="38" width="40" height="30" rx="4"/><text class="mono" x="130" y="58" text-anchor="middle">a</text>
<rect class="bx" x="155" y="38" width="40" height="30" rx="4"/><text class="mono" x="175" y="58" text-anchor="middle">b</text>
<rect class="bx" x="200" y="38" width="40" height="30" rx="4"/><text class="mono" x="220" y="58" text-anchor="middle">c</text>
<path class="ln" d="M240,53 H266" marker-end="url(#d026c)"/>
<rect class="bxa" x="270" y="38" width="70" height="30" rx="5"/><text class="mono" x="305" y="58" text-anchor="middle">XOR</text>
<path class="ln" d="M340,53 H366" marker-end="url(#d026c)"/>
<rect class="bxo" x="370" y="38" width="50" height="30" rx="5"/><text class="mono" x="395" y="58" text-anchor="middle">H</text>
<text class="mono" x="20" y="126">{c, a, b}</text>
<rect class="bx" x="110" y="108" width="40" height="30" rx="4"/><text class="mono" x="130" y="128" text-anchor="middle">c</text>
<rect class="bx" x="155" y="108" width="40" height="30" rx="4"/><text class="mono" x="175" y="128" text-anchor="middle">a</text>
<rect class="bx" x="200" y="108" width="40" height="30" rx="4"/><text class="mono" x="220" y="128" text-anchor="middle">b</text>
<path class="ln" d="M240,123 H266" marker-end="url(#d026c)"/>
<rect class="bxa" x="270" y="108" width="70" height="30" rx="5"/><text class="mono" x="305" y="128" text-anchor="middle">XOR</text>
<path class="ln" d="M340,123 H366" marker-end="url(#d026c)"/>
<rect class="bxo" x="370" y="108" width="50" height="30" rx="5"/><text class="mono" x="395" y="128" text-anchor="middle">H</text>
<text class="s mono" x="20" y="166">H = XOR _shuffle_bits(entry hash) ^ (n + 1)·1927868237</text>
<text class="s m" x="20" y="186">then a final mix; the result is cached in so-&gt;hash</text>
<text class="s ok" x="20" y="208">same elements → same H, whatever the table order</text>
</svg>
<figcaption>Because XOR is commutative, a frozenset hashes to the same value no matter which slot each element sits in.</figcaption>
</figure>

### Source 4: Python docs — set types, the data model, the tutorial
**URLs:** https://docs.python.org/3/library/stdtypes.html#set-types-set-frozenset · https://docs.python.org/3/reference/datamodel.html#object.__hash__ · https://docs.python.org/3/tutorial/datastructures.html#sets

- `set` is mutable and **unhashable**; `frozenset` is immutable and hashable, so it can be a dict key or a set element.
- `{}` is an empty **dict**; the empty set is `set()`.
- Elements must be hashable. Equal objects collapse: `{1, 1.0, True}` has one element, and the object kept is the first inserted.
- **Operator vs method:** `& | - ^` require sets on both sides; `intersection`, `union`, `difference`, `symmetric_difference` accept any iterable.
- **Comparisons are subset relations, not ordering:** `<` is proper subset, `<=` subset, `>` proper superset, `==` same elements. `{1} < {2}` is False, and sorting sets is meaningless.
- Methods: `add`, `remove` (raises `KeyError`), `discard` (silent), `pop` (arbitrary, raises `KeyError` when empty), `clear`, `update`, `intersection_update`, `difference_update`, `symmetric_difference_update`, `isdisjoint`, `issubset`, `issuperset`.
- Set comprehensions and literals: `{x for x in ...}`, `{1, 2}`.

### Source 5: `TimeComplexity` and PEP 456 / `sys.hash_info` — the costs
**URLs:** https://wiki.python.org/moin/TimeComplexity · https://peps.python.org/pep-0456/ · https://docs.python.org/3/library/sys.html#sys.hash_info

- Average case: `in`, `add`, `discard` are O(1); worst case O(n). Union O(len(a)+len(b)); intersection O(min(len(a), len(b))); difference O(len(a)); symmetric difference O(len(a)+len(b)).
- `int` hashes by value: `hash(n) = n mod (2**61 - 1)` on 64-bit, and `hash(-1) == -2` because -1 is reserved. So `hash(2**61 - 1) == 0`.
- `str`/`bytes` use salted SipHash24 with a per-process secret (PEP 456). This is why a set of strings iterates differently in each run unless `PYTHONHASHSEED` is fixed.
- `hash(1) == hash(1.0) == hash(True)`: equal values must share a hash.

### Source 6: Fluent Python and Wikipedia — the general hash table
**URLs:** https://en.wikipedia.org/wiki/Hash_table · https://en.wikipedia.org/wiki/MinHash

- Luciano Ramalho's *Fluent Python* chapter "Dictionaries and Sets" frames a set as a dict with only keys, and stresses that iteration order is a side effect of hashing and insertion history.
- General hash table vocabulary: bucket/slot, load factor, open addressing vs chaining, clustering. Average O(1), worst O(n) when every key collides.
- Sets are also the data structure behind Jaccard similarity and MinHash: `J(A,B) = |A ∩ B| / |A ∪ B|`, estimated by hashing elements and taking the minimum hash per set, used for near-duplicate detection and clustering.

## Inside the table

A membership test is a short loop:

1. Compute `h = hash(key)` (cached on many objects after the first call).
2. Start at `i = h & mask`.
3. At each entry: if unused, stop (not found); if the cached hash matches, check identity and then `==`; if dummy, remember it and keep going.
4. Check up to ten consecutive entries, then jump with `perturb`.
5. The table always keeps at least one unused slot, so the search always terminates.

Insertion is the same walk with three endings: an equal active key means *do nothing* (the existing object stays), a dummy means *remember this hole*, and an unused slot means *place here*. Deletion never frees a slot, it marks it dummy, because a later probe must not stop early at the hole.

The resize rule explains the memory numbers. A set grows when `fill * 5 >= mask * 3` (≈60% counting dummies) and quadruples `used`, so after a resize the load is around 25%. `sys.getsizeof(set(range(100)))` is 8408 bytes: 216 for the object plus 512 slots × 16 bytes, even though 100 elements only need ~167 slots at 60% load.

<figure class="dg">
<svg viewBox="0 0 520 336" role="img" aria-label="Before: an 8-slot set with 4 active, 2 dummy and 2 unused entries, so fill is 6 and used is 4. Inserting a fifth key makes fill 7 and used 5, and 7 times 5 is at least 7 times 3, so it resizes to 32 slots. After: 5 active entries, no dummies, fill equals used.">
<defs><marker id="d026d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">before: 8 slots, fill = 6, used = 4</text>
<rect class="bxa" x="20" y="32" width="52" height="38" rx="5"/><text class="mono" x="46" y="56" text-anchor="middle">k1</text>
<rect class="bxw" x="78" y="32" width="52" height="38" rx="5"/><text class="s" x="104" y="56" text-anchor="middle">dummy</text>
<rect class="bxa" x="136" y="32" width="52" height="38" rx="5"/><text class="mono" x="162" y="56" text-anchor="middle">k2</text>
<rect class="bx" x="194" y="32" width="52" height="38" rx="5"/><text class="s m" x="220" y="56" text-anchor="middle">unused</text>
<rect class="bxa" x="252" y="32" width="52" height="38" rx="5"/><text class="mono" x="278" y="56" text-anchor="middle">k3</text>
<rect class="bxw" x="310" y="32" width="52" height="38" rx="5"/><text class="s" x="336" y="56" text-anchor="middle">dummy</text>
<rect class="bx" x="368" y="32" width="52" height="38" rx="5"/><text class="s m" x="394" y="56" text-anchor="middle">unused</text>
<rect class="bxa" x="426" y="32" width="52" height="38" rx="5"/><text class="mono" x="452" y="56" text-anchor="middle">k4</text>
<text class="s mono" x="20" y="92">insert k5 into an unused slot: fill 6 → 7, used 4 → 5</text>
<text class="s wa" x="20" y="112">fill·5 = 35 ≥ mask·3 = 21 → resize(used·4 = 20)</text>
<text class="s m" x="20" y="130">smallest power of two &gt; 20 is 32</text>
<path class="la" d="M260,138 V156" marker-end="url(#d026d)"/>
<text class="h" x="20" y="176">after: 32 slots, fill = used = 5 (dummies gone)</text>
<rect class="bx" x="20" y="188" width="52" height="22" rx="4"/><rect class="bxa" x="78" y="188" width="52" height="22" rx="4"/><rect class="bx" x="136" y="188" width="52" height="22" rx="4"/><rect class="bx" x="194" y="188" width="52" height="22" rx="4"/><rect class="bx" x="252" y="188" width="52" height="22" rx="4"/><rect class="bx" x="310" y="188" width="52" height="22" rx="4"/><rect class="bxa" x="368" y="188" width="52" height="22" rx="4"/><rect class="bx" x="426" y="188" width="52" height="22" rx="4"/>
<rect class="bx" x="20" y="216" width="52" height="22" rx="4"/><rect class="bx" x="78" y="216" width="52" height="22" rx="4"/><rect class="bx" x="136" y="216" width="52" height="22" rx="4"/><rect class="bxa" x="194" y="216" width="52" height="22" rx="4"/><rect class="bx" x="252" y="216" width="52" height="22" rx="4"/><rect class="bx" x="310" y="216" width="52" height="22" rx="4"/><rect class="bx" x="368" y="216" width="52" height="22" rx="4"/><rect class="bx" x="426" y="216" width="52" height="22" rx="4"/>
<rect class="bx" x="20" y="244" width="52" height="22" rx="4"/><rect class="bx" x="78" y="244" width="52" height="22" rx="4"/><rect class="bxa" x="136" y="244" width="52" height="22" rx="4"/><rect class="bx" x="194" y="244" width="52" height="22" rx="4"/><rect class="bx" x="252" y="244" width="52" height="22" rx="4"/><rect class="bxa" x="310" y="244" width="52" height="22" rx="4"/><rect class="bx" x="368" y="244" width="52" height="22" rx="4"/><rect class="bx" x="426" y="244" width="52" height="22" rx="4"/>
<rect class="bx" x="20" y="272" width="52" height="22" rx="4"/><rect class="bx" x="78" y="272" width="52" height="22" rx="4"/><rect class="bx" x="136" y="272" width="52" height="22" rx="4"/><rect class="bx" x="194" y="272" width="52" height="22" rx="4"/><rect class="bxa" x="252" y="272" width="52" height="22" rx="4"/><rect class="bx" x="310" y="272" width="52" height="22" rx="4"/><rect class="bx" x="368" y="272" width="52" height="22" rx="4"/><rect class="bx" x="426" y="272" width="52" height="22" rx="4"/>
<text class="s m" x="20" y="312">only active entries are reinserted; the new table is a power of two, min 8</text>
<text class="s m" x="20" y="328">quadrupling keeps the load near 25% after a resize, so inserts stay amortized O(1)</text>
</svg>
<figcaption>Dummies count toward <code>fill</code>, so a table with many deletions resizes early; the rebuild drops them and restores a low load factor.</figcaption>
</figure>

## Set vs dict

Both use the same probing family, and `setobject.c` was derived from `dictobject.c`, but they diverge in two important ways:

- **Entry size.** A set slot is `hash + key` (16 B); a dict entry is `hash + key + value` (24 B, or 16 B in the str-key fast path of recent versions).
- **Order.** Since 3.7 a dict preserves insertion order: its entries array is dense in insertion order and a separate index array maps `hash & mask` to an entry. A set has no such array, so iteration is table order. `{'b': 2, 'a': 1}` iterates b then a; `{'b', 'a'}` may do either.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="A set slot holds a hash and a key, 16 bytes, and iterates in table order. A dict entry holds a hash, key and value, 24 bytes, with an index array pointing into dense entries kept in insertion order.">
<text class="h" x="20" y="20">set: 16 B per slot</text>
<rect class="bx" x="20" y="34" width="200" height="34" rx="5"/><line class="gr" x1="120" y1="34" x2="120" y2="68"/><text class="mono" x="70" y="56" text-anchor="middle">hash</text><text class="mono" x="170" y="56" text-anchor="middle">key</text>
<text class="s m" x="20" y="90">no values to store</text>
<text class="s m" x="20" y="108">iteration = table order</text>
<text class="s m" x="20" y="126">order can change per run</text>
<line class="gr" x1="260" y1="10" x2="260" y2="220"/>
<text class="h" x="280" y="20">dict: 24 B per entry + index</text>
<rect class="bx" x="280" y="34" width="220" height="34" rx="5"/><line class="gr" x1="353" y1="34" x2="353" y2="68"/><line class="gr" x1="426" y1="34" x2="426" y2="68"/><text class="mono" x="316" y="56" text-anchor="middle">hash</text><text class="mono" x="389" y="56" text-anchor="middle">key</text><text class="mono" x="463" y="56" text-anchor="middle">value</text>
<text class="s m" x="280" y="90">index array maps hash to an entry:</text>
<rect class="bx" x="280" y="98" width="30" height="24" rx="3"/><text class="mono" x="295" y="115" text-anchor="middle">2</text>
<rect class="bx" x="314" y="98" width="30" height="24" rx="3"/><text class="mono" x="329" y="115" text-anchor="middle">0</text>
<rect class="bx" x="348" y="98" width="30" height="24" rx="3"/><text class="mono" x="363" y="115" text-anchor="middle">1</text>
<text class="s m" x="392" y="115">…</text>
<text class="s m" x="280" y="146">entries stay dense, in insertion order:</text>
<rect class="bxa" x="280" y="154" width="66" height="28" rx="4"/><text class="s mono" x="313" y="172" text-anchor="middle">k1:v1</text>
<rect class="bxa" x="352" y="154" width="66" height="28" rx="4"/><text class="s mono" x="385" y="172" text-anchor="middle">k2:v2</text>
<rect class="bxa" x="424" y="154" width="66" height="28" rx="4"/><text class="s mono" x="457" y="172" text-anchor="middle">k3:v3</text>
<text class="s m" x="280" y="204">iteration = insertion order (3.7+)</text>
<text class="s mono" x="20" y="238">setobject.c is derived from dictobject.c: same probe, different payload</text>
</svg>
<figcaption>A set is the dict table with the values column removed, and with the dense insertion-order array gone too.</figcaption>
</figure>

## Combining sets

- `a & b` (intersection) creates an empty result, then **iterates the smaller set** and probes it into the larger one (the C code swaps the operands if needed). Cost is O(min(|a|, |b|)) probes on average, not |a|·|b|.
- `a | b` copies `a` and updates with `b`: O(|a| + |b|).
- `a - b` iterates `a` and discards what is in `b`: O(|a|).
- `a ^ b` is `(a - b) | (b - a)`: O(|a| + |b|).
- `a <= b` checks `len(a) > len(b)` first and returns False at once, then probes each element of `a` in `b`.
- In-place forms mutate and return the same object: `a |= b` keeps `id(a)`. The rebinding form `a = a | b` builds a new set.
- Operator results keep the left operand's type: `{1} | frozenset({2})` is a `set`, `frozenset({1}) | {2}` is a `frozenset`.

<figure class="dg">
<svg viewBox="0 0 520 240" role="img" aria-label="Set a has six elements and set b has two. Intersection iterates the two elements of b and probes each one in a, producing a result with one element: two probes, not twelve.">
<defs><marker id="d026e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">a &amp; b: iterate the smaller set, probe the larger</text>
<rect class="bx" x="20" y="36" width="200" height="120" rx="6"/>
<text class="s m" x="32" y="56">a: 6 elements</text>
<rect class="bx" x="32" y="66" width="50" height="24" rx="3"/><text class="s mono" x="57" y="83" text-anchor="middle">a1</text>
<rect class="bx" x="90" y="66" width="50" height="24" rx="3"/><text class="s mono" x="115" y="83" text-anchor="middle">a2</text>
<rect class="bx" x="148" y="66" width="50" height="24" rx="3"/><text class="s mono" x="173" y="83" text-anchor="middle">a3</text>
<rect class="bx" x="32" y="98" width="50" height="24" rx="3"/><text class="s mono" x="57" y="115" text-anchor="middle">a4</text>
<rect class="bx" x="90" y="98" width="50" height="24" rx="3"/><text class="s mono" x="115" y="115" text-anchor="middle">a5</text>
<rect class="bx" x="148" y="98" width="50" height="24" rx="3"/><text class="s mono" x="173" y="115" text-anchor="middle">a6</text>
<text class="s m" x="32" y="146">hash → slot → compare</text>
<rect class="bxa" x="300" y="36" width="200" height="120" rx="6"/>
<text class="s m" x="312" y="56">b: 2 elements</text>
<rect class="bxa" x="312" y="66" width="50" height="24" rx="3"/><text class="s mono" x="337" y="83" text-anchor="middle">b1</text>
<rect class="bxa" x="370" y="66" width="50" height="24" rx="3"/><text class="s mono" x="395" y="83" text-anchor="middle">b2</text>
<path class="la" d="M300,78 H224" marker-end="url(#d026e)"/>
<text class="s ac" x="262" y="70" text-anchor="middle">probe</text>
<rect class="bxo" x="20" y="180" width="120" height="32" rx="5"/><text class="s mono" x="80" y="200" text-anchor="middle">result {b1}</text>
<text class="s" x="160" y="200">cost: 2 probes, not 6 × 2 = 12</text>
<text class="s m" x="20" y="230">the C code swaps the operands so the smaller set is always the one iterated</text>
</svg>
<figcaption>Intersection walks the smaller operand once and does a hash lookup per element, so the cost follows the smaller set.</figcaption>
</figure>

## Code that runs

Verified on Python 3.10.12:

```python
s = {3, 1, 2}
print(s)                    # {1, 2, 3}
print(1 in s, 4 in s)        # True False

s.add(2)                    # already there: no change
s.discard(99)               # silent
try:
    s.remove(99)
except KeyError as e:
    print("remove:", e)     # remove: 99

print({1, 1.0, True})        # {1}: equal elements collapse
print(len({1, 1.0, True}))   # 1

print(set("abc").intersection("cbs"))   # {'b', 'c'}
try:
    set("abc") & "cbs"
except TypeError as e:
    print("&:", e)

fs = frozenset({1, 2})
print(frozenset(fs) is fs)   # True
print({fs: "a key"}[fs])     # a key

a, b = {1, 2}, {2, 3}
aid = id(a)
a |= b
print(a, id(a) == aid)       # {1, 2, 3} True

import sys
print(sys.getsizeof(set()), sys.getsizeof(set(range(100))))  # 216 8408
```

Output:

```text
{1, 2, 3}
True False
remove: 99
{1}
1
{'b', 'c'}
&: unsupported operand type(s) for &: 'set' and 'str'
True
a key
{1, 2, 3} True
216 8408
```

And the order trap, which needs a fresh process to see:

```python
words = ['alpha', 'bravo', 'charlie', 'delta', 'echo', 'foxtrot']
print(list(set(words)))    # differs between runs: str hashes are salted
print(sorted(set(words)))  # stable: sorted order
```

With `PYTHONHASHSEED=0`, `1` and `2` the same six words came out in three different orders; `sorted` was identical every time.

## Pitfalls

- **`{}` is a dict, not a set.** Use `set()` for the empty set.
- **Never rely on iteration order.** For small ints `{3, 1, 2}` happens to print `{1, 2, 3}` because `hash(i) == i`; for strings the order changes per process. Sort when order matters.
- **Elements must be hashable.** A list, dict or set cannot be an element; a tuple or frozenset can.
- **Do not mutate an object's hash or equality after inserting it.** The set stores the hash it saw at insert time, so the object becomes unfindable and a duplicate can slip in.
- **NaN does not deduplicate.** `nan != nan`, so two NaN objects coexist even though `nan in {nan}` is True for the very same object (identity is checked before equality).
- **`remove` raises, `discard` does not.** `pop()` is arbitrary and raises `KeyError` when empty.
- **Do not mutate a set while iterating it.** If the size changes you get `RuntimeError: Set changed size during iteration`; if it stays the same (remove one, add one) the iterator is not stopped and can silently skip elements or yield ones added mid-iteration. Iterate over `list(s)` or a copy.
- **Comparisons are not ordering.** `<` means proper subset. Sorting sets is undefined.
- **Operators need sets; methods take iterables.** `set("abc") & "cbs"` raises `TypeError`; `set("abc").intersection("cbs")` works.
- **Worst case is O(n) per operation.** A custom `__hash__` that returns a constant turns building a set of n objects into O(n²) equality checks: n = 10, 100, 1000 gave 45, 6761 and 613645 `__eq__` calls on 3.10. Keep hashes spread.
- **Memory is not tight.** Empty set: 216 B; 100 ints: 8408 B (512 slots). If memory matters, consider `frozenset` for sharing or a different structure for huge collections.

## Where sets show up in data work

- **Deduplication:** `set(ids)` or `list(dict.fromkeys(xs))` when order must be kept.
- **Overlap and difference:** `set(a) & set(b)` for common ids, `set(a) - set(b)` for new or missing ones.
- **Fast membership:** build a set of ids once, then filter a big list in O(1) per row.
- **Vocabularies and label sets:** token types, classes, feature presence.
- **Graph traversal:** `frontier = {start}`, `next = neighbours - visited`.
- **Near-duplicate detection:** MinHash/LSH estimates Jaccard similarity `|A ∩ B| / |A ∪ B|` from set hashes.

## Source list

1. CPython `Objects/setobject.c` — probing, insert/delete/resize, frozenset hash, intersection, subset checks
2. CPython `Include/cpython/setobject.h` — `PySetObject`, `setentry`, entry states, `PySet_MINSIZE`
3. Python docs: set types, data model (`__hash__`), tutorial sets
4. `TimeComplexity` wiki, PEP 456, `sys.hash_info`
5. Fluent Python (Ramalho), "Dictionaries and Sets"
6. Wikipedia: Hash table, MinHash
7. Topic 024 in this repo — hashing, collisions and resizing (the dict side of the same machinery)

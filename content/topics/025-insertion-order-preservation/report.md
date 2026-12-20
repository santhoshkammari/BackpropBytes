# 025 — Insertion order preservation

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A `dict` remembers the order its keys were first inserted and gives them back in that order when you iterate, reverse, print or serialize it. Since Python 3.7 that is a language guarantee (CPython 3.6 had it as an implementation detail). In CPython the order falls out of the compact layout: a sparse index table holds hash slots that point into a dense, append-only entries array, so iteration just walks the entries array. Updating a key keeps its position; deleting and re-adding moves it to the end. A `set` uses the same hash table without the dense array and has no order at all. `OrderedDict` survives for order-sensitive equality and O(1) `move_to_end`.

---

## Deep reads

### Source 1: CPython `Objects/dictobject.c` — the table that keeps order
**URL:** https://github.com/python/cpython/blob/main/Objects/dictobject.c

- **Two arrays, two jobs.** The layout comment describes `dk_indices` as "the actual hashtable": each slot holds an index into `dk_entries`, or `DKIX_EMPTY (-1)` / `DKIX_DUMMY (-2)`. `dk_entries` is an array of `PyDictKeyEntry` (hash, key pointer, value pointer), `USABLE_FRACTION(dk_size)` long.
- **The index width follows the table size:** int8 for `dk_size <= 128`, int16 for 256 to 2^15, int32 to 2^31, int64 above. Small dicts pay one byte per hash slot.
- **The order rule is in a comment:** "Preserving insertion order: It's simple for combined table. Since dk_entries is mostly append only, we can get insertion order by just iterating dk_entries." The one exception is `popitem()`.
- **Insert appends.** On a miss, `insertdict` writes at `DK_ENTRIES(mp->ma_keys)[mp->ma_keys->dk_nentries]`, stores that entry number in the hash slot (`dictkeys_set_index`), then does `dk_usable--; dk_nentries++`. An entry's position *is* its insertion sequence number.
- **Delete leaves a hole.** `delitem_common` sets the hash slot to `DKIX_DUMMY`, sets `ep->me_key = NULL; ep->me_value = NULL`, and decrements `ma_used`. `dk_nentries` does not move, so the dead entry still occupies a slot in the array.
- **Resize packs the holes.** `dictresize` copies live entries only: `while (ep->me_value == NULL) ep++; newentries[i] = *ep++;`. Relative order is kept; only `dk_indices` is rehashed.
- **Iteration walks entries, not slots.** The iterator starts at `di_pos` and skips entries with `me_value == NULL`. It raises `RuntimeError: dictionary changed size during iteration` when `di_used != d->ma_used`, and `RuntimeError: dictionary keys changed during iteration` when it finds an element it did not expect.
- **`popitem` pops the tail.** It walks back from `dk_nentries - 1` over holes, removes the last live entry and sets `dk_nentries = i`; hence LIFO and amortized O(1).
- **Load and growth:** the table is at most 2/3 full (`USABLE_FRACTION(n) = 2n/3`) and grows at `GROWTH_RATE(d) = ma_used * 3`.
- **Key-sharing tables care about order too:** "All dicts sharing same key must have same insertion order." An instance that inserts keys in a different order than the shared keys array converts to a combined table.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A dict for a, b and c. The sparse index table has eight slots; slot 1 points to entry 0, slot 5 to entry 1 and slot 6 to entry 2. The dense entries array holds a, b, c in insertion order.">
<defs><marker id="p25a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="20" y="20">d = {'a': 1, 'b': 2, 'c': 3}</text>
<text class="s m" x="20" y="44">dk_indices: sparse hash table (8 slots, 1 byte each)</text>
<rect class="bx" x="24" y="52" width="46" height="34"/><text class="s m" x="47" y="74" text-anchor="middle">–</text>
<rect class="bxa" x="78" y="52" width="46" height="34"/><text class="mono" x="101" y="74" text-anchor="middle">0</text>
<rect class="bx" x="132" y="52" width="46" height="34"/><text class="s m" x="155" y="74" text-anchor="middle">–</text>
<rect class="bx" x="186" y="52" width="46" height="34"/><text class="s m" x="209" y="74" text-anchor="middle">–</text>
<rect class="bx" x="240" y="52" width="46" height="34"/><text class="s m" x="263" y="74" text-anchor="middle">–</text>
<rect class="bxa" x="294" y="52" width="46" height="34"/><text class="mono" x="317" y="74" text-anchor="middle">1</text>
<rect class="bxa" x="348" y="52" width="46" height="34"/><text class="mono" x="371" y="74" text-anchor="middle">2</text>
<rect class="bx" x="402" y="52" width="46" height="34"/><text class="s m" x="425" y="74" text-anchor="middle">–</text>
<path class="la" d="M101,86 V108 H88 V138" marker-end="url(#p25a)"/>
<path class="la" d="M317,86 V122 H240 V138" marker-end="url(#p25a)"/>
<path class="la" d="M371,86 V108 H392 V138" marker-end="url(#p25a)"/>
<rect class="bxo" x="24" y="142" width="128" height="40" rx="5"/><text class="mono" x="88" y="167" text-anchor="middle">0: a → 1</text>
<rect class="bxo" x="176" y="142" width="128" height="40" rx="5"/><text class="mono" x="240" y="167" text-anchor="middle">1: b → 2</text>
<rect class="bxo" x="328" y="142" width="128" height="40" rx="5"/><text class="mono" x="392" y="167" text-anchor="middle">2: c → 3</text>
<text class="s m" x="20" y="202">dk_entries: dense, append-only, insertion order</text>
<text class="s" x="20" y="224">lookup(k): slot = hash(k) &amp; 7, then entries[index]</text>
<text class="s" x="20" y="243">iteration: entries[0], entries[1], … = insertion order</text>
<text class="s m" x="20" y="262">the hash table is scrambled; the entries array is the order</text>
</svg>
<figcaption>Hashes choose slots in the sparse index table, but every slot just points into the dense entries array, which is where iteration reads the keys in insertion order.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Entries array over five steps. Start a b c. Updating b keeps its slot. Deleting b leaves a hole. Re-adding b appends it after c, so iteration is a c b. A resize packs the hole and keeps a c b.">
<text class="s" x="20" y="37">start</text>
<rect class="bxo" x="150" y="22" width="58" height="30"/><text class="mono" x="179" y="42" text-anchor="middle">a</text>
<rect class="bxo" x="210" y="22" width="58" height="30"/><text class="mono" x="239" y="42" text-anchor="middle">b</text>
<rect class="bxo" x="270" y="22" width="58" height="30"/><text class="mono" x="299" y="42" text-anchor="middle">c</text>
<text class="s" x="20" y="91">d['b'] = 20</text>
<rect class="bxo" x="150" y="76" width="58" height="30"/><text class="mono" x="179" y="96" text-anchor="middle">a</text>
<rect class="bxa" x="210" y="76" width="58" height="30"/><text class="mono" x="239" y="96" text-anchor="middle">b</text>
<rect class="bxo" x="270" y="76" width="58" height="30"/><text class="mono" x="299" y="96" text-anchor="middle">c</text>
<text class="s m" x="400" y="96">no move</text>
<text class="s" x="20" y="145">del d['b']</text>
<rect class="bxo" x="150" y="130" width="58" height="30"/><text class="mono" x="179" y="150" text-anchor="middle">a</text>
<rect class="bx dash" x="210" y="130" width="58" height="30"/><text class="s m" x="239" y="150" text-anchor="middle">–</text>
<rect class="bxo" x="270" y="130" width="58" height="30"/><text class="mono" x="299" y="150" text-anchor="middle">c</text>
<text class="s m" x="400" y="150">hole</text>
<text class="s" x="20" y="199">d['b'] = 2</text>
<rect class="bxo" x="150" y="184" width="58" height="30"/><text class="mono" x="179" y="204" text-anchor="middle">a</text>
<rect class="bx dash" x="210" y="184" width="58" height="30"/><text class="s m" x="239" y="204" text-anchor="middle">–</text>
<rect class="bxo" x="270" y="184" width="58" height="30"/><text class="mono" x="299" y="204" text-anchor="middle">c</text>
<rect class="bxa" x="330" y="184" width="58" height="30"/><text class="mono" x="359" y="204" text-anchor="middle">b</text>
<text class="s m" x="400" y="204">at end</text>
<text class="s" x="20" y="253">resize</text>
<rect class="bxo" x="150" y="238" width="58" height="30"/><text class="mono" x="179" y="258" text-anchor="middle">a</text>
<rect class="bxo" x="210" y="238" width="58" height="30"/><text class="mono" x="239" y="258" text-anchor="middle">c</text>
<rect class="bxa" x="270" y="238" width="58" height="30"/><text class="mono" x="299" y="258" text-anchor="middle">b</text>
<text class="s m" x="400" y="258">packed</text>
<text class="s ok" x="20" y="290">iteration after the re-add: a → c → b, unchanged by the resize</text>
</svg>
<figcaption>A dict never reorders a key in place: an update keeps the slot, a delete leaves a hole, a re-add appends, and a resize only packs the holes away.</figcaption>
</figure>

### Source 2: Raymond Hettinger's compact-dict proposal (python-dev, 2012)
**URL:** https://mail.python.org/pipermail/python-dev/2012-December/123028.html

- **The old layout:** "a sparse table of 24-byte entries containing the hash value, key pointer, and value pointer."
- **The proposal:** "the 24-byte entries should be stored in a dense table referenced by a sparse table of indices."
- **Exact sizes:** `curr_size = 24 * t` and `new_size = 24 * n + sizeof(index) * t` for a table of `t` slots with `n` entries.
- **The worked example:** `{'timmy': 'red', 'barry': 'green', 'guido': 'blue'}` goes from 192 bytes (8 × 24) to 80 bytes (3 × 24 + 8 × 1): 58% compression. The savings range "from 30% to 95% compression depending on how full the table is"; small dicts gain most.
- **Faster iteration and resize:** views loop the dense table instead of skipping empty hash slots, and a resize updates only the index table. "There is no change to the hash functions, the table search order, or collision statistics."
- **Order was a side effect, not the goal.** The proposal is about memory and speed; the order-preserving property came along with the dense array.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Top: the old layout is one sparse table of eight 24-byte slots, 192 bytes. Bottom: the new layout is eight 1-byte indices (8 bytes) plus three dense 24-byte entries (72 bytes), 80 bytes in total.">
<text class="s" x="20" y="20">before 3.6: one sparse array of 24-byte entries</text>
<rect class="bx" x="20" y="30" width="50" height="36"/><text class="s m" x="45" y="52" text-anchor="middle">–</text>
<rect class="bx" x="76" y="30" width="50" height="36"/><text class="s mono" x="101" y="52" text-anchor="middle">h k v</text>
<rect class="bx" x="132" y="30" width="50" height="36"/><text class="s m" x="157" y="52" text-anchor="middle">–</text>
<rect class="bx" x="188" y="30" width="50" height="36"/><text class="s m" x="213" y="52" text-anchor="middle">–</text>
<rect class="bx" x="244" y="30" width="50" height="36"/><text class="s m" x="269" y="52" text-anchor="middle">–</text>
<rect class="bx" x="300" y="30" width="50" height="36"/><text class="s mono" x="325" y="52" text-anchor="middle">h k v</text>
<rect class="bx" x="356" y="30" width="50" height="36"/><text class="s mono" x="381" y="52" text-anchor="middle">h k v</text>
<rect class="bx" x="412" y="30" width="50" height="36"/><text class="s m" x="437" y="52" text-anchor="middle">–</text>
<text class="s m" x="20" y="84">8 slots × 24 B = 192 B</text>
<line class="gr" x1="20" y1="98" x2="460" y2="98"/>
<text class="s" x="20" y="120">3.6+: sparse indices + dense entries</text>
<rect class="bx" x="20" y="130" width="50" height="22"/><text class="s m" x="45" y="146" text-anchor="middle">–</text>
<rect class="bx" x="76" y="130" width="50" height="22"/><text class="mono" x="101" y="146" text-anchor="middle">1</text>
<rect class="bx" x="132" y="130" width="50" height="22"/><text class="s m" x="157" y="146" text-anchor="middle">–</text>
<rect class="bx" x="188" y="130" width="50" height="22"/><text class="s m" x="213" y="146" text-anchor="middle">–</text>
<rect class="bx" x="244" y="130" width="50" height="22"/><text class="s m" x="269" y="146" text-anchor="middle">–</text>
<rect class="bx" x="300" y="130" width="50" height="22"/><text class="mono" x="325" y="146" text-anchor="middle">0</text>
<rect class="bx" x="356" y="130" width="50" height="22"/><text class="s m" x="381" y="146" text-anchor="middle">–</text>
<rect class="bx" x="412" y="130" width="50" height="22"/><text class="mono" x="437" y="146" text-anchor="middle">2</text>
<text class="s m" x="20" y="170">8 × 1 B = 8 B</text>
<rect class="bxo" x="20" y="182" width="140" height="32" rx="4"/><text class="s mono" x="90" y="202" text-anchor="middle">timmy → red</text>
<rect class="bxo" x="175" y="182" width="140" height="32" rx="4"/><text class="s mono" x="245" y="202" text-anchor="middle">barry → green</text>
<rect class="bxo" x="330" y="182" width="140" height="32" rx="4"/><text class="s mono" x="400" y="202" text-anchor="middle">guido → blue</text>
<text class="s m" x="20" y="232">3 × 24 B = 72 B</text>
<text class="s ok" x="20" y="254">total 80 B: 58% less than 192 B</text>
</svg>
<figcaption>The old table stores three empty slots and three full 24-byte entries; the new one stores eight 1-byte indices and only the three entries that exist.</figcaption>
</figure>

### Source 3: The docs and What's New — from detail to guarantee
**URL:** https://docs.python.org/3/library/stdtypes.html#mapping-types-dict · https://docs.python.org/3/whatsnew/3.7.html

- **The rule in one sentence:** "Dictionaries preserve insertion order. Note that updating a key does not affect the order. Keys added after deletion are inserted at the end."
- **The 3.7 note:** "Dictionary order is guaranteed to be insertion order. This behavior was an implementation detail of CPython from 3.6."
- **Why 3.7:** What's New says "the insertion-order preservation nature of dict objects has been declared to be an official part of the Python language spec."
- **What's New 3.6:** the compact dict uses 20% to 25% less memory than 3.5, and "the order-preserving aspect of this new implementation is considered an implementation detail and should not be relied upon" yet.
- **More of the same contract:** `popitem()` returns pairs in LIFO order (guaranteed in 3.7, arbitrary before); `reversed(d)` and `reversed(dictview)` were added in 3.8; views iterate in insertion order and stay live.
- **Contrast with sets:** the docs call a set "an unordered collection of distinct hashable objects" and say "sets do not record element position or order of insertion."

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Three processes with different hash seeds. The set of the eight letters comes out in a different order in each process, while dict.fromkeys always gives a to h in order.">
<text class="s" x="20" y="20">same 8 letters, three processes</text>
<text class="s m" x="20" y="38">PYTHONHASHSEED fixes the salted string hash</text>
<text class="s m" x="88" y="78">set</text>
<text class="s m" x="88" y="108">dict</text>
<text class="h" x="20" y="78">seed 0</text>
<text class="h" x="20" y="156">seed 1</text>
<text class="h" x="20" y="234">seed 2</text>
<rect class="bx" x="120" y="60" width="32" height="24"/><text class="s" x="136" y="77" text-anchor="middle">b</text>
<rect class="bx" x="156" y="60" width="32" height="24"/><text class="s" x="172" y="77" text-anchor="middle">h</text>
<rect class="bx" x="192" y="60" width="32" height="24"/><text class="s" x="208" y="77" text-anchor="middle">a</text>
<rect class="bx" x="228" y="60" width="32" height="24"/><text class="s" x="244" y="77" text-anchor="middle">d</text>
<rect class="bx" x="264" y="60" width="32" height="24"/><text class="s" x="280" y="77" text-anchor="middle">g</text>
<rect class="bx" x="300" y="60" width="32" height="24"/><text class="s" x="316" y="77" text-anchor="middle">c</text>
<rect class="bx" x="336" y="60" width="32" height="24"/><text class="s" x="352" y="77" text-anchor="middle">f</text>
<rect class="bx" x="372" y="60" width="32" height="24"/><text class="s" x="388" y="77" text-anchor="middle">e</text>
<rect class="bxo" x="120" y="90" width="32" height="24"/><text class="s" x="136" y="107" text-anchor="middle">a</text>
<rect class="bxo" x="156" y="90" width="32" height="24"/><text class="s" x="172" y="107" text-anchor="middle">b</text>
<rect class="bxo" x="192" y="90" width="32" height="24"/><text class="s" x="208" y="107" text-anchor="middle">c</text>
<rect class="bxo" x="228" y="90" width="32" height="24"/><text class="s" x="244" y="107" text-anchor="middle">d</text>
<rect class="bxo" x="264" y="90" width="32" height="24"/><text class="s" x="280" y="107" text-anchor="middle">e</text>
<rect class="bxo" x="300" y="90" width="32" height="24"/><text class="s" x="316" y="107" text-anchor="middle">f</text>
<rect class="bxo" x="336" y="90" width="32" height="24"/><text class="s" x="352" y="107" text-anchor="middle">g</text>
<rect class="bxo" x="372" y="90" width="32" height="24"/><text class="s" x="388" y="107" text-anchor="middle">h</text>
<rect class="bx" x="120" y="138" width="32" height="24"/><text class="s" x="136" y="155" text-anchor="middle">a</text>
<rect class="bx" x="156" y="138" width="32" height="24"/><text class="s" x="172" y="155" text-anchor="middle">f</text>
<rect class="bx" x="192" y="138" width="32" height="24"/><text class="s" x="208" y="155" text-anchor="middle">h</text>
<rect class="bx" x="228" y="138" width="32" height="24"/><text class="s" x="244" y="155" text-anchor="middle">e</text>
<rect class="bx" x="264" y="138" width="32" height="24"/><text class="s" x="280" y="155" text-anchor="middle">g</text>
<rect class="bx" x="300" y="138" width="32" height="24"/><text class="s" x="316" y="155" text-anchor="middle">b</text>
<rect class="bx" x="336" y="138" width="32" height="24"/><text class="s" x="352" y="155" text-anchor="middle">d</text>
<rect class="bx" x="372" y="138" width="32" height="24"/><text class="s" x="388" y="155" text-anchor="middle">c</text>
<rect class="bxo" x="120" y="168" width="32" height="24"/><text class="s" x="136" y="185" text-anchor="middle">a</text>
<rect class="bxo" x="156" y="168" width="32" height="24"/><text class="s" x="172" y="185" text-anchor="middle">b</text>
<rect class="bxo" x="192" y="168" width="32" height="24"/><text class="s" x="208" y="185" text-anchor="middle">c</text>
<rect class="bxo" x="228" y="168" width="32" height="24"/><text class="s" x="244" y="185" text-anchor="middle">d</text>
<rect class="bxo" x="264" y="168" width="32" height="24"/><text class="s" x="280" y="185" text-anchor="middle">e</text>
<rect class="bxo" x="300" y="168" width="32" height="24"/><text class="s" x="316" y="185" text-anchor="middle">f</text>
<rect class="bxo" x="336" y="168" width="32" height="24"/><text class="s" x="352" y="185" text-anchor="middle">g</text>
<rect class="bxo" x="372" y="168" width="32" height="24"/><text class="s" x="388" y="185" text-anchor="middle">h</text>
<rect class="bx" x="120" y="216" width="32" height="24"/><text class="s" x="136" y="233" text-anchor="middle">d</text>
<rect class="bx" x="156" y="216" width="32" height="24"/><text class="s" x="172" y="233" text-anchor="middle">e</text>
<rect class="bx" x="192" y="216" width="32" height="24"/><text class="s" x="208" y="233" text-anchor="middle">h</text>
<rect class="bx" x="228" y="216" width="32" height="24"/><text class="s" x="244" y="233" text-anchor="middle">g</text>
<rect class="bx" x="264" y="216" width="32" height="24"/><text class="s" x="280" y="233" text-anchor="middle">a</text>
<rect class="bx" x="300" y="216" width="32" height="24"/><text class="s" x="316" y="233" text-anchor="middle">c</text>
<rect class="bx" x="336" y="216" width="32" height="24"/><text class="s" x="352" y="233" text-anchor="middle">b</text>
<rect class="bx" x="372" y="216" width="32" height="24"/><text class="s" x="388" y="233" text-anchor="middle">f</text>
<rect class="bxo" x="120" y="246" width="32" height="24"/><text class="s" x="136" y="263" text-anchor="middle">a</text>
<rect class="bxo" x="156" y="246" width="32" height="24"/><text class="s" x="172" y="263" text-anchor="middle">b</text>
<rect class="bxo" x="192" y="246" width="32" height="24"/><text class="s" x="208" y="263" text-anchor="middle">c</text>
<rect class="bxo" x="228" y="246" width="32" height="24"/><text class="s" x="244" y="263" text-anchor="middle">d</text>
<rect class="bxo" x="264" y="246" width="32" height="24"/><text class="s" x="280" y="263" text-anchor="middle">e</text>
<rect class="bxo" x="300" y="246" width="32" height="24"/><text class="s" x="316" y="263" text-anchor="middle">f</text>
<rect class="bxo" x="336" y="246" width="32" height="24"/><text class="s" x="352" y="263" text-anchor="middle">g</text>
<rect class="bxo" x="372" y="246" width="32" height="24"/><text class="s" x="388" y="263" text-anchor="middle">h</text>
</svg>
<figcaption>The set's order is whatever its hash slots happen to be, so it changes with the per-process hash seed; the dict's order is the order the letters were fed in, every run.</figcaption>
</figure>

### Source 4: `collections.OrderedDict` docs and `odictobject.c`
**URL:** https://docs.python.org/3/library/collections.html#collections.OrderedDict · https://github.com/python/cpython/blob/main/Objects/odictobject.c

- **Why it still exists:** "As of Python 3.7, regular dicts are guaranteed to be ordered." OrderedDict is kept for the extra features: `move_to_end`, `popitem(last=False)`, and order-sensitive equality.
- **Different design goals:** dict "was designed to be very good at mapping operations. Tracking insertion order was secondary." OrderedDict "was designed to be good at reordering operations."
- **Equality differs:** "The equality operation for OrderedDict checks for matching order." Between an OrderedDict and a regular dict, equality is order-insensitive: `OrderedDict([('a',1),('b',2)]) == {'b':2,'a':1}` is True.
- **Emulating it with dict:** `move_to_end(k, last=True)` is `d[k] = d.pop(k)`. There is no efficient dict equivalent for `move_to_end(k, last=False)`.
- **Inside:** in CPython, `PyODictObject` embeds a `PyDictObject od_dict` (the mapping), plus `od_first`/`od_last` and a doubly linked list of `_ODictNode {key, hash, next, prev}`, with an `od_fast_nodes` mirror of the table. `move_to_end` is a link/unlink, not a table rebuild.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="An OrderedDict is a dict holding a to 1, b to 2, c to 3, plus a doubly linked list a-b-c. After move_to_end of a, the list is b-c-a while the dict is unchanged.">
<defs><marker id="p25b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="20">od_dict: the underlying dict (mapping only)</text>
<rect class="bx" x="110" y="28" width="100" height="28"/><text class="s mono" x="160" y="47" text-anchor="middle">a → 1</text>
<rect class="bx" x="230" y="28" width="100" height="28"/><text class="s mono" x="280" y="47" text-anchor="middle">b → 2</text>
<rect class="bx" x="350" y="28" width="100" height="28"/><text class="s mono" x="400" y="47" text-anchor="middle">c → 3</text>
<text class="s m" x="20" y="82">order: doubly linked list of nodes</text>
<text class="s" x="20" y="115">before</text>
<rect class="bxa" x="130" y="96" width="60" height="28" rx="4"/><text class="mono" x="160" y="115" text-anchor="middle">a</text>
<rect class="bxa" x="230" y="96" width="60" height="28" rx="4"/><text class="mono" x="260" y="115" text-anchor="middle">b</text>
<rect class="bxa" x="330" y="96" width="60" height="28" rx="4"/><text class="mono" x="360" y="115" text-anchor="middle">c</text>
<path class="ln" d="M190,110 H228" marker-end="url(#p25b)" marker-start="url(#p25b)"/>
<path class="ln" d="M290,110 H328" marker-end="url(#p25b)" marker-start="url(#p25b)"/>
<text class="s" x="20" y="152">after move_to_end('a')</text>
<rect class="bxa" x="130" y="162" width="60" height="28" rx="4"/><text class="mono" x="160" y="181" text-anchor="middle">b</text>
<rect class="bxa" x="230" y="162" width="60" height="28" rx="4"/><text class="mono" x="260" y="181" text-anchor="middle">c</text>
<rect class="bxa" x="330" y="162" width="60" height="28" rx="4"/><text class="mono" x="360" y="181" text-anchor="middle">a</text>
<path class="ln" d="M190,176 H228" marker-end="url(#p25b)" marker-start="url(#p25b)"/>
<path class="ln" d="M290,176 H328" marker-end="url(#p25b)" marker-start="url(#p25b)"/>
<text class="s" x="20" y="218">a is unlinked and relinked at the tail: O(1)</text>
<text class="s ok" x="20" y="238">the dict itself is not touched</text>
</svg>
<figcaption>OrderedDict keeps the mapping in a dict and the order in a separate linked list, so moving a key is pointer surgery, not a delete and re-insert.</figcaption>
</figure>

### Source 5: PEP 468 and the PyPy blog
**URL:** https://peps.python.org/pep-0468/ · https://morepypy.blogspot.com/2015/01/faster-more-memory-efficient-and-more.html

- **PEP 468 (3.6):** `**kwargs` in a function signature is an "insertion-order-preserving mapping". The motivation is exactly the use cases where order carries meaning: serializing to JSON/YAML under source control, mapping semantic names to CSV columns, CLI output, debugging (arguments show in the order they were written), and factories.
- **Why it was cheap in 3.6:** "Note: in Python 3.6 dict is order-preserving. This virtually eliminates performance concerns."
- **PyPy implemented the compact design first** (2015): `compact_array` "stores all the items in order of insertion", while `sparse_array` is a 1/2 to 2/3 full array of the smallest integer type that can index it. The 3.6 What's New credits the idea to Hettinger and the first implementation to PyPy.
- **Deletion in the PyPy design:** entries are marked removed, and a "packing" operation moves live entries to the front when holes accumulate. The same trade as CPython's `dictresize`.
- **Rough memory numbers from the post:** a 100-element dict on 64-bit goes from ~4,100 bytes (old sparse design) to ~2,600 bytes (compact design).

## Code that runs

```python
d = {"a": 1, "b": 2, "c": 3}
d["b"] = 20              # update: order stays a, b, c
del d["b"]; d["b"] = 2   # delete + re-add: order is a, c, b
d.setdefault("a", 0)     # existing key: no move
d.setdefault("d", 4)     # missing key: appended
print(list(d))          # ['a', 'c', 'b', 'd']
print(d.popitem())      # ('d', 4): LIFO
print(list(reversed(d)))  # ['b', 'c', 'a']
```

```python
words = ["pear", "apple", "pear", "fig"]
print(list(dict.fromkeys(words)))        # ['pear', 'apple', 'fig']
print(list(set(words)))                 # hash order, changes per run
print({**{"a": 1}, **{"a": 2, "b": 3}})  # {'a': 2, 'b': 3}: a stays first
from collections import Counter
print(Counter("abcabc").most_common())   # ties keep first-seen order
```

The core in C, with the details that matter for order:

```c
/* insert: append the entry, point an index slot at it */
ep = &DK_ENTRIES(keys)[keys->dk_nentries];
ep->me_key = key; ep->me_hash = hash; ep->me_value = value;
dictkeys_set_index(keys, hashpos, keys->dk_nentries++);
/* delete: leave a hole in entries, mark the index slot */
dictkeys_set_index(keys, hashpos, DKIX_DUMMY);
ep->me_key = NULL; ep->me_value = NULL;
/* resize: pack live entries, keeping their relative order */
while (ep->me_value == NULL) ep++;
newentries[i] = *ep++;
```

## Where the order breaks

- **`set` is not an ordered set.** It is the same open-addressing table without a dense entries array: `setentry` is just `{key, hash}` (see `Include/setobject.h`). Iteration follows hash slots, so string sets change order between runs. Dedupe with `dict.fromkeys` when order matters.
- **Mutating while iterating.** Adding or removing keys raises `RuntimeError`. Changing a value is allowed. A delete followed by a re-add raises `dictionary keys changed during iteration`.
- **`popitem()` is LIFO, not FIFO.** For FIFO use `next(iter(d))` then `del d[k]`, or `OrderedDict.popitem(last=False)`.
- **`dict` equality ignores order,** so a test comparing two dicts will not notice a changed order. Compare `list(d.items())` if the order is part of the contract.
- **`pprint` sorts keys by default** (`sort_dicts=True` since 3.8). Pass `sort_dicts=False` to see insertion order.
- **`json.dumps(..., sort_keys=True)` throws the order away on purpose.** Plain `json.dumps` keeps it; so does pickling.
- **Deleting does not shrink a dict.** Holes stay in the entries array until a resize. Measured on 64-bit CPython 3.10: a 1,000-key dict is 36,960 bytes; after `del` of 900 keys it is still 36,960 bytes; `dict(d)` rebuilds it to 4,696 bytes. `clear()` goes back to the 64-byte empty dict.
- **The size ladder is chunky** (64-bit CPython 3.10, `sys.getsizeof`): the empty dict is 64 B and a dict with 1 to 5 entries is already 232 B.

| live entries | hash slots | sizeof(dict) |
|---|---|---|
| 1-5 | 8 | 232 B |
| 6-10 | 16 | 360 B |
| 11-21 | 32 | 640 B |
| 22-42 | 64 | 1,176 B |
| 43-85 | 128 | 2,272 B |
| 86-170 | 256 | 4,696 B |
| 171-341 | 512 | 9,312 B |

## The two implied facts

1. **Order is a property of the entries array, not of the hash table.** The index table is scrambled by hashes and rebuilt on every resize; the entries array is only appended to and packed. That is why a resize never reorders a dict, and why a set (no entries array) has no order to preserve.
2. **"Ordered" means insertion order, not sorted order and not order-sensitive equality.** `dict` order follows first insertion and re-insertion: updates keep a place, delete + re-add moves to the end, `popitem` is LIFO. When the order is part of the meaning (equality, moving keys), use `OrderedDict`; when you only need duplicates removed in order, `dict.fromkeys`.

## Source list

1. `cpython-dictobject-c.md` — compact layout, append-only entries, delete holes, resize packing, iterators, popitem, split tables
2. `hettinger-compact-dict-2012.md` — dense entries + sparse indices, 192 B → 80 B, 30-95% compression
3. `python-docs-dict.md`, `whatsnew-3.7.md`, `whatsnew-3.6.md`, `whatsnew-3.8.md` — the guarantee, LIFO popitem, reversed, 20-25% memory
4. `collections-ordereddict.md`, `cpython-odictobject-c.md` — differences from dict, linked list, `move_to_end`
5. `pep-468.md`, `pypy-compact-dict-2015.md` — kwargs order, PyPy's earlier implementation, packing on resize
6. `local-measurements.md` — `sys.getsizeof` and order experiments on 64-bit CPython 3.10.12

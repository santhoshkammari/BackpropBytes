# 023 — Dict from first principles

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Read the CPython source and its design notes → rebuild the table in Python → test it against the real dict
**Machine:** every output below is from 64-bit CPython 3.10.12 on Linux; the CPython source quoted is 3.12

## What we are looking at

A `dict` is a hash table: a key is turned into a number, the number picks a slot, and the slot tells you where the value lives. Everything else follows from two contracts (`a == b` implies `hash(a) == hash(b)`, and a key's hash must not change while it is in the table) and from one layout decision CPython made in 3.6: keep the hash table sparse but keep the entries dense, in insertion order. That single split is why `d` is both O(1) on average *and* ordered for free, and it is why `list(d)` is cheap while `d[k]` still has to probe.

---

## The idea: from a list of pairs to a table

The naive mapping is a list of `(key, value)` pairs. Lookup is a scan: O(n) comparisons, and the compare calls `__eq__`, which can be arbitrary Python code. Measured on this machine (CPython 3.10, 200,000-element container, 500 membership tests):

| Container | Time for 500 membership tests |
|---|---|
| `list` of 200k items | 0.5 ms |
| `dict` of 200k items | 0.01 ms |

A sorted list buys O(log n) with binary search, but insertion is O(n) and every key must be orderable. A hash table wins by computing an integer from the key once, then using that integer as an array index: O(1) average for lookup, insert and delete, no ordering requirement.

Two facts force the rest of the design:

1. **Hashes collide.** There are more possible keys than slots, so two different keys can land on the same index. The table must probe (try another slot) and then fall back to `==` to tell "same key" from "same slot".
2. **A hash must be stable.** If a key's hash changes while it sits in the table, the entry becomes unreachable: the table sends lookups to the old slot, and the key now hashes somewhere else.

```python
>>> hash(1), hash(1.0), hash(True)
(1, 1, 1)
>>> {1: 'int', 1.0: 'float', True: 'bool'}
{1: 'bool'}
```

Three "different" keys, one entry: equal objects must hash equal, so the dict treats them as the same key. The first key object is kept, the last value wins.

## How it works inside CPython

### Two arrays, not one

Since 3.6 (the "compact dict", proposed by Raymond Hettinger in 2012 and first implemented by PyPy), a dict's table is split in two:

- `dk_indices` — the hash table proper. One slot per table position, holding either an entry number, `DKIX_EMPTY` (-1, never used) or `DKIX_DUMMY` (-2, a tombstone).
- `dk_entries` — a dense array of `(hash, key, value)` in insertion order.

The indices are 1 byte each for tables up to 128 slots, 2 bytes up to 2¹⁵, and so on, because the entries they point at are at most 2/3 of the table size. The entries array is exactly `USABLE_FRACTION(size) = size * 2 // 3` long.

<figure class="dg">
<svg viewBox="0 0 500 320" role="img" aria-label="A dict with three entries. The sparse index table has eight slots holding entry numbers 1, 0 and 2 at slots 1, 5 and 7; the dense entries array holds timmy, barry and guido in insertion order.">
<text class="h" x="20" y="20">d = {'timmy': 'red', 'barry': 'green', 'guido': 'blue'}</text>
<rect class="bxa" x="20" y="34" width="130" height="34" rx="5"/><text class="s" x="85" y="56" text-anchor="middle">ma_used = 3</text>
<rect class="bxa" x="160" y="34" width="130" height="34" rx="5"/><text class="s" x="225" y="56" text-anchor="middle">ma_keys →</text>
<rect class="bx" x="20" y="84" width="460" height="34" rx="5"/><text class="s" x="250" y="106" text-anchor="middle">keys object: dk_size = 8 · dk_nentries = 3 · dk_usable = 2</text>
<text class="s m" x="20" y="140">indices (the hash table, 8 slots of 1 byte)</text>
<rect class="bx" x="20" y="148" width="52" height="32"/><text class="s m" x="46" y="169" text-anchor="middle">–</text>
<rect class="bxa" x="72" y="148" width="52" height="32"/><text class="mono" x="98" y="169" text-anchor="middle">1</text>
<rect class="bx" x="124" y="148" width="52" height="32"/><text class="s m" x="150" y="169" text-anchor="middle">–</text>
<rect class="bx" x="176" y="148" width="52" height="32"/><text class="s m" x="202" y="169" text-anchor="middle">–</text>
<rect class="bx" x="228" y="148" width="52" height="32"/><text class="s m" x="254" y="169" text-anchor="middle">–</text>
<rect class="bxa" x="280" y="148" width="52" height="32"/><text class="mono" x="306" y="169" text-anchor="middle">0</text>
<rect class="bx" x="332" y="148" width="52" height="32"/><text class="s m" x="358" y="169" text-anchor="middle">–</text>
<rect class="bxa" x="384" y="148" width="52" height="32"/><text class="mono" x="410" y="169" text-anchor="middle">2</text>
<text class="s m" x="20" y="206">entries (dense, insertion order)</text>
<rect class="bxo" x="20" y="214" width="140" height="32"/><text class="s" x="90" y="235" text-anchor="middle">0  timmy : red</text>
<rect class="bxo" x="170" y="214" width="140" height="32"/><text class="s" x="240" y="235" text-anchor="middle">1  barry : green</text>
<rect class="bxo" x="320" y="214" width="140" height="32"/><text class="s" x="390" y="235" text-anchor="middle">2  guido : blue</text>
<path class="ln" d="M98,180 V212" marker-end="url(#p23a)"/>
<path class="ln" d="M306,180 V212" marker-end="url(#p23a)"/>
<path class="ln" d="M410,180 V212" marker-end="url(#p23a)"/>
<defs><marker id="p23a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="278">iterate = walk entries left to right</text>
<text class="s m" x="20" y="298">lookup = hash → slot in indices → entry number</text>
</svg>
<figcaption>The index table is sparse and holds entry numbers; the entries are dense and hold the insertion order.</figcaption>
</figure>

### The lookup

`i = hash & mask` gives the first slot (the mask is `size - 1`, so the low bits of the hash pick the slot). Then the probe loop:

```c
i = (size_t)hash & mask;
for (;;) {
    ix = dictkeys_get_index(dk, i);      /* entry number, EMPTY or DUMMY */
    if (ix >= 0) {
        ep = &entries[ix];
        if (ep->me_key == key) return ep->me_value;          /* identity fast path */
        if (ep->me_hash == hash && eq(ep->me_key, key))
            return ep->me_value;                             /* real comparison */
    }
    else if (ix == DKIX_EMPTY) return NULL;                  /* never used: stop */
    perturb >>= PERTURB_SHIFT;                                /* 5 */
    i = mask & (i*5 + perturb + 1);                           /* next slot */
}
```

Three details carry the weight:

- **Hash first, equality second.** Comparing two keys can run arbitrary Python, so the stored hash is checked first; `==` only runs when the hashes match. That is why a class with a terrible hash is slow but still correct.
- **Identity before equality.** `ep->me_key == key` catches the common case (the same string object) without calling `__eq__`.
- **Stop at EMPTY, not at DUMMY.** A tombstone means "an entry was here, keep probing"; an empty slot means "this key was never here, stop". This is the invariant that makes deletion safe.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="Lookup flow: hash the key, mask it to a slot, read the index. An empty slot means KeyError. Otherwise compare the entry's hash and key; on a match return the value, on a miss compute the next probe slot and loop.">
<defs><marker id="p23b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p23c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="130" y="14" width="160" height="32" rx="5"/><text class="s" x="210" y="35" text-anchor="middle">key</text>
<rect class="bxa" x="130" y="66" width="160" height="32" rx="5"/><text class="s mono" x="210" y="87" text-anchor="middle">h = hash(key)</text>
<rect class="bxa" x="130" y="118" width="160" height="32" rx="5"/><text class="s mono" x="210" y="139" text-anchor="middle">i = h &amp; mask</text>
<rect class="bxa" x="130" y="170" width="160" height="32" rx="5"/><text class="s mono" x="210" y="191" text-anchor="middle">ix = indices[i]</text>
<rect class="bx" x="130" y="222" width="160" height="32" rx="5"/><text class="s" x="210" y="243" text-anchor="middle">entry = entries[ix]</text>
<rect class="bxa" x="130" y="274" width="160" height="44" rx="5"/><text class="s" x="210" y="292" text-anchor="middle">hash equal and</text><text class="s" x="210" y="308" text-anchor="middle">key equal?</text>
<rect class="bxo" x="130" y="348" width="160" height="32" rx="5"/><text class="s" x="210" y="369" text-anchor="middle">return value</text>
<path class="ln" d="M210,46 V64" marker-end="url(#p23b)"/>
<path class="ln" d="M210,98 V116" marker-end="url(#p23b)"/>
<path class="ln" d="M210,150 V168" marker-end="url(#p23b)"/>
<path class="ln" d="M210,202 V220" marker-end="url(#p23b)"/>
<path class="ln" d="M210,254 V272" marker-end="url(#p23b)"/>
<path class="lo" d="M210,318 V346" marker-end="url(#p23b)"/><text class="s ok" x="218" y="336">yes</text>
<path class="ln" d="M130,191 H70" marker-end="url(#p23b)"/>
<rect class="bxw" x="20" y="176" width="50" height="30" rx="5"/><text class="s" x="45" y="196" text-anchor="middle">empty</text>
<path class="lw" d="M130,240 H70" marker-end="url(#p23b)"/>
<rect class="bxw" x="10" y="224" width="60" height="30" rx="5"/><text class="s" x="40" y="244" text-anchor="middle">KeyError</text>
<text class="s m" x="45" y="170" text-anchor="middle">yes</text>
<path class="la" d="M290,296 H405 V134 H292" marker-end="url(#p23c)"/>
<text class="s ac" x="300" y="288">no</text>
<text class="s ac" x="300" y="322">perturb &gt;&gt;= 5;</text>
<text class="s ac" x="300" y="338">i = 5·i + perturb + 1</text>
</svg>
<figcaption>One pass of the probe loop: a hit returns, an empty slot stops, a miss moves to the next slot in the probe sequence.</figcaption>
</figure>

### Growing: the 2/3 rule

The table is resized when it becomes two-thirds full. For the minimum table of 8 slots that is 5 usable entries, which is why `sys.getsizeof` does not change between 1 and 5 keys but jumps at 6:

```python
>>> import sys
>>> [sys.getsizeof({str(i): i for i in range(n)}) for n in (0, 1, 5, 6, 10, 11, 100)]
[64, 232, 232, 360, 360, 640, 4696]
```

A resize allocates a table twice as big, walks the live entries in order, and rehashes each one into the new index table. Because the entries are copied in order and the holes are skipped, a resize also *compacts* the dict and drops every tombstone. Since 3.4 the growth factor is `used * 3` rounded up to a power of two, so a dict with a lot of deletions has more headroom than a dict that only inserts.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Before: an 8-slot index table with 5 live slots and 1 tombstone, 6 of 8 occupied, above the 2/3 limit. After inserting one more key it is a 16-slot table holding the 5 live entries rehashed with no tombstone.">
<defs><marker id="p23d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">before: 8 slots, 5 live + 1 tombstone</text>
<rect class="bxa" x="20" y="32" width="42" height="30"/><rect class="bx" x="62" y="32" width="42" height="30"/><rect class="bxa" x="104" y="32" width="42" height="30"/><rect class="bxw" x="146" y="32" width="42" height="30"/><rect class="bxa" x="188" y="32" width="42" height="30"/><rect class="bx" x="230" y="32" width="42" height="30"/><rect class="bxa" x="272" y="32" width="42" height="30"/><rect class="bxa" x="314" y="32" width="42" height="30"/>
<text class="s m" x="20" y="80">6 of 8 occupied &gt; 2/3 (5.33): the next insert resizes</text>
<text class="s wa" x="20" y="100">warn = tombstone: occupied, but no value</text>
<path class="la" d="M240,120 V150" marker-end="url(#p23d)"/><text class="s ac" x="250" y="140">insert one more key</text>
<text class="h" x="20" y="176">after: 16 slots, 6 live entries, no tombstone</text>
<rect class="bx" x="20" y="188" width="26" height="26"/><rect class="bxa" x="46" y="188" width="26" height="26"/><rect class="bx" x="72" y="188" width="26" height="26"/><rect class="bx" x="98" y="188" width="26" height="26"/><rect class="bxa" x="124" y="188" width="26" height="26"/><rect class="bx" x="150" y="188" width="26" height="26"/><rect class="bx" x="176" y="188" width="26" height="26"/><rect class="bxa" x="202" y="188" width="26" height="26"/><rect class="bx" x="228" y="188" width="26" height="26"/><rect class="bx" x="254" y="188" width="26" height="26"/><rect class="bxa" x="280" y="188" width="26" height="26"/><rect class="bx" x="306" y="188" width="26" height="26"/><rect class="bxa" x="332" y="188" width="26" height="26"/><rect class="bx" x="358" y="188" width="26" height="26"/><rect class="bx" x="384" y="188" width="26" height="26"/><rect class="bxa" x="410" y="188" width="26" height="26"/>
<text class="s m" x="20" y="240">every live entry is re-probed into the new table; the tombstone is gone</text>
</svg>
<figcaption>Resizing doubles the table and rebuilds it from the live entries, which is also the moment tombstones are reclaimed.</figcaption>
</figure>

### Deleting: tombstones and holes

Deleting a key sets its index slot to `DKIX_DUMMY` and clears the entry's key and value, leaving a hole in the dense array. The hole is not filled immediately (that would cost O(n) per delete); iteration skips it, and the next resize packs the live entries together. `popitem()` is the exception: it removes the last entry and lowers `dk_nentries`, so it is O(1).

### More layers you will meet in the source

- **Split tables (PEP 412).** Instance `__dict__`s of one class share a single keys object; each instance only allocates the values array. That is how a class with 10 attributes stores 10 keys once instead of once per object.
- **Unicode entries.** When all keys are `str`, CPython 3.12 stores entries as `(key, value)` only: the hash is already cached inside the string object, so the entry shrinks from 24 to 16 bytes per item.
- **The version tag (PEP 509).** Every mutation bumps a 64-bit version in the dict; optimizers such as inline caches use it as a cheap guard ("did this namespace change?") without scanning keys.

## Why iteration is in insertion order

The entries array is append-only in normal use, so walking it front to back *is* insertion order. Every operation keeps that promise:

| Operation | Effect on entries |
|---|---|
| `d[k] = v` for a new key | append at the end |
| `d[k] = v` for an existing key | overwrite in place, position stays |
| `del d[k]` | leave a hole, order of the rest unchanged |
| `d[k] = v` after deleting `k` | append, so it moves to the end |
| `popitem()` | remove the last entry |
| resize | copy the live entries in order |

```python
d = {'a': 'A', 'b': 'B', 'c': 'C'}
d['b'] = 'B!'                     # replace
del d['b']; d['b'] = 'B2'          # delete, then reinsert
d.popitem()
```

```
after replace b: [('a', 'A'), ('b', 'B!'), ('c', 'C')]
after del + reinsert b: [('a', 'A'), ('c', 'C'), ('b', 'B2')]
popitem: ('b', 'B2') -> [('a', 'A'), ('c', 'C')]
```

This was an implementation detail in 3.6 and became a language guarantee in 3.7. Note that `set` does not get it: sets use the same index table but have no entries array to iterate in order.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: replacing b keeps the entries a, b, c in place. Bottom: deleting b leaves a hole and reinserting b appends it after c, giving a, c, b.">
<defs><marker id="p23e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="20">replace b</text>
<rect class="bx" x="20" y="30" width="80" height="32"/><text class="mono" x="60" y="51" text-anchor="middle">a</text>
<rect class="bxa" x="110" y="30" width="80" height="32"/><text class="mono" x="150" y="51" text-anchor="middle">b</text>
<rect class="bx" x="200" y="30" width="80" height="32"/><text class="mono" x="240" y="51" text-anchor="middle">c</text>
<path class="la" d="M290,46 H320" marker-end="url(#p23e)"/>
<rect class="bx" x="330" y="30" width="80" height="32"/><text class="mono" x="370" y="51" text-anchor="middle">a</text>
<rect class="bxa" x="330" y="70" width="80" height="32"/><text class="mono" x="370" y="91" text-anchor="middle">b′</text>
<rect class="bx" x="330" y="110" width="80" height="32"/><text class="mono" x="370" y="131" text-anchor="middle">c</text>
<text class="s m" x="20" y="88">b keeps its slot, only the value changes</text>
<line class="gr" x1="20" y1="158" x2="460" y2="158"/>
<text class="s m" x="20" y="182">delete b, reinsert b</text>
<rect class="bx" x="20" y="192" width="80" height="32"/><text class="mono" x="60" y="213" text-anchor="middle">a</text>
<rect class="bx dash" x="110" y="192" width="80" height="32"/><text class="s m" x="150" y="213" text-anchor="middle">hole</text>
<rect class="bx" x="200" y="192" width="80" height="32"/><text class="mono" x="240" y="213" text-anchor="middle">c</text>
<path class="la" d="M290,208 H320" marker-end="url(#p23e)"/>
<rect class="bx" x="330" y="192" width="80" height="32"/><text class="mono" x="370" y="213" text-anchor="middle">a</text>
<rect class="bx" x="330" y="232" width="80" height="32"/><text class="mono" x="370" y="253" text-anchor="middle">c</text>
<rect class="bxa" x="330" y="272" width="80" height="32"/><text class="mono" x="370" y="293" text-anchor="middle">b″</text>
<text class="s ac" x="20" y="252">b is appended at the end</text>
</svg>
<figcaption>Replacing keeps the slot; deleting and reinserting appends, so the key moves to the end.</figcaption>
</figure>

## Code that runs

### A dict from first principles

The whole design in ~60 lines: a dense `entries` list plus a sparse `indices` list, the CPython probe recurrence, tombstones, and a resize at 2/3 load.

```python
class MiniDict:
    EMPTY, DUMMY = -1, -2

    def __init__(self, capacity=8):
        self.size = 0                           # live entries = len()
        self.fill = 0                           # slots used by entries or tombstones
        self.entries = []                       # dense: [hash, key, value]
        self.indices = [self.EMPTY] * capacity   # sparse: slot -> entry number

    def _probe(self, h):
        mask, i, perturb = len(self.indices) - 1, h & (len(self.indices) - 1), h
        while True:
            yield i
            perturb >>= 5                       # PERTURB_SHIFT
            i = (i * 5 + perturb + 1) & mask     # the CPython recurrence

    def _find(self, key):
        h, dummy = hash(key), None
        for i in self._probe(h):
            ix = self.indices[i]
            if ix == self.EMPTY:
                return h, i, None, dummy
            if ix == self.DUMMY:
                dummy = dummy if dummy is not None else i
            elif self.entries[ix][0] == h and self.entries[ix][1] == key:
                return h, i, ix, dummy

    def __setitem__(self, key, value):
        h, slot, ix, dummy = self._find(key)
        if ix is not None:
            self.entries[ix][2] = value
            return
        if self.fill + 1 > len(self.indices) * 2 // 3:
            self._resize()
            h, slot, ix, dummy = self._find(key)
        if dummy is not None:
            slot = dummy
        else:
            self.fill += 1
        self.indices[slot] = len(self.entries)
        self.entries.append([h, key, value])
        self.size += 1

    def __getitem__(self, key):
        ix = self._find(key)[2]
        if ix is None:
            raise KeyError(key)
        return self.entries[ix][2]

    def __delitem__(self, key):
        _, slot, ix, _ = self._find(key)
        if ix is None:
            raise KeyError(key)
        self.indices[slot] = self.DUMMY
        self.entries[ix] = None
        self.size -= 1

    def __iter__(self):
        return (e[1] for e in self.entries if e is not None)

    def __len__(self):
        return self.size

    def _resize(self):
        old = [e for e in self.entries if e is not None]
        self.indices, self.entries, self.fill = [self.EMPTY] * (len(self.indices) * 2), [], 0
        for h, k, v in old:
            slot = next(i for i in self._probe(h) if self.indices[i] == self.EMPTY)
            self.indices[slot] = len(self.entries)
            self.entries.append([h, k, v])
            self.fill += 1
```

Tested against the real thing with 20,000 random insert/delete/contains operations on 200 possible keys:

```
property test passed: 20,000 random ops
order from both: [7, 68, 164, 107, 144, 128, 19, 36, 183, 76]
create 1000 empty dicts: MiniDict 0.16 ms, dict 0.021 ms
insert 100k ints: MiniDict 136 ms, dict 7.7 ms
```

Same asymptotics, about 18× slower on inserts (timings move a few percent between runs): the built-in is C, the loop above is Python bytecode. That constant is the whole reason `dict` is a builtin and not a class in `collections`.

### Experiments on the real dict

```python
# a mutable key: the hash changes after insertion
class MutableKey:
    def __init__(self, n): self.n = n
    def __hash__(self): return hash(self.n)
    def __eq__(self, other): return isinstance(other, MutableKey) and self.n == other.n
    def __repr__(self): return f"K({self.n})"

k = MutableKey(1); d = {k: "value"}; k.n = 2
print("after mutating the key:", d, " lookup K(1):", d.get(MutableKey(1)), " K(2):", d.get(MutableKey(2)))
```

```
after mutating the key: {K(2): 'value'}  lookup K(1): None  K(2): None
```

```python
# mutation during iteration
d = {"a": 1, "b": 2}
try:
    for key in d:
        d[key + "!"] = 0
except RuntimeError as e:
    print("size change during iteration:", e)
d = {"a": 1, "b": 2}              # fresh dict
for key in d:
    d[key] = d[key] * 10          # changing only values is fine
print("value change during iteration:", d)
```

```
size change during iteration: dictionary changed size during iteration
value change during iteration: {'a': 10, 'b': 20}
```

```python
# collision cost: a class whose hash is always 7
import timeit

class BadHash:
    def __init__(self, n): self.n = n
    def __hash__(self): return 7
    def __eq__(self, other): return isinstance(other, BadHash) and self.n == other.n

for n in (1000, 2000, 4000):
    keys = [BadHash(i) for i in range(n)]
    t = timeit.timeit(lambda: {k: i for i, k in enumerate(keys)}, number=1)
    print(f"bad-hash insert n={n}: {t*1000:.1f} ms")
```

```
bad-hash insert n=1000: 23.7 ms
bad-hash insert n=2000: 87.6 ms
bad-hash insert n=4000: 348.0 ms
```

Each doubling of `n` quadruples the time: every insert probes past all the previous keys and calls `__eq__` on each, so building the dict is O(n²). A normal hash makes each insert O(1) and the whole build O(n).

```python
# memory: the table grows in steps, deletion alone never shrinks it
import sys
d = {i: i for i in range(1000)}
big = sys.getsizeof(d)
for i in range(999): del d[i]
print("1000 entries:", big, "after deleting down to 1:", sys.getsizeof(d), "len:", len(d))
```

```
1000 entries: 36960 after deleting down to 1: 36960 len: 1
```

## Pitfalls

1. **A key whose hash changes is lost.** Use only immutable keys (`int`, `str`, `bytes`, `tuple` of those, frozen dataclasses). The entry is not removed by mutating the key; it becomes unreachable and keeps its value alive until the dict dies.
2. **`__eq__` without `__hash__` makes instances unhashable.** Python sets `__hash__` to `None` when a class defines `__eq__`. Restore it (`__hash__ = object.__hash__` if identity is the right notion, or hash the same fields `__eq__` compares), or use `@dataclass(frozen=True)`.
3. **Different types can be the same key.** `1`, `1.0`, `True` and `Fraction(1)` all compare and hash equal. `{1: 'a', True: 'b'}` has one entry.
4. **`hash(-1)` is `-2`.** `-1` is reserved as the C error return of `hash()`, so the int hash maps it to `-2`. Only matters if you assume `hash(x) == x` for ints.
5. **Mutating a dict while iterating raises.** Iterate over `list(d)`, `list(d.items())`, or a copy; changing only values is allowed, adding or removing keys is not. Views are live, so `items = d.items(); del d[k]` changes `items` too.
6. **`dict.fromkeys(keys, [])` shares one mutable value.** Use `{k: [] for k in keys}`.
7. **`get` does not insert; `setdefault` does.** `d.get(k, [])` throws the default away; `d.setdefault(k, [])` stores it. `defaultdict(list)` only calls the factory on `d[k]`, not on `d.get(k)`.
8. **Deletion does not return memory.** A long-lived dict that churns keys keeps its peak table until a later resize or until you rebuild it (`d = dict(d)` after pruning).
9. **Collisions are correctness-neutral but performance-relevant.** A pathological `__hash__` (constant, or `hash(x) == 0` for many keys) turns every operation into O(n). Str/bytes hashes are salted per process (SipHash) exactly to stop an attacker from choosing colliding keys; ints are not salted.
10. **Only keys need to be hashable.** Values can be anything, including lists and other dicts. Conversely, `list`, `dict` and `set` cannot be keys; use a tuple or `frozenset` instead.
11. **`{}` is an empty dict, not an empty set.** `set()` is the empty set.
12. **Copying is shallow.** `d2 = d` aliases; `dict(d)` copies one level; nested mutables are shared until `copy.deepcopy`.

## The one-sentence version

A dict is a sparse array of entry numbers plus a dense array of entries; the hash picks the slot, equality confirms the key, 2/3 load keeps probes short, and insertion order comes for free from the dense array.

## Source list

1. CPython `Objects/dictobject.c` (3.12): layout comment, `USABLE_FRACTION`, `PERTURB_SHIFT`, probe recurrence, `delitem_common`, `dict_popitem_impl`, `dictresize`.
2. CPython `Objects/dictnotes.txt`: use cases, data layout (dict object + keys object + values array), tuning trade-offs.
3. Raymond Hettinger, "More compact dictionaries with faster iteration", python-dev, 10 Dec 2012: the 192 → 80 byte example.
4. PyPy blog, "Faster, more memory efficient and more ordered dictionaries on PyPy", 22 Jan 2015.
5. What's New in Python 3.6, "New dict implementation": compact representation, 20–25% less memory, order as an implementation detail.
6. What's New in Python 3.7 and the Data Model docs: insertion order becomes a language guarantee; dicts are mappings.
7. PEP 412 — Key-Sharing Dictionary.
8. PEP 468 — Preserving the order of `**kwargs`.
9. PEP 509 — Add a private version to dict.
10. Python docs, Built-in Types (mapping methods) and Tutorial 5.5 (Dictionaries).

# 027 — collections: defaultdict, Counter, deque

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`collections` is a thin Python wrapper around the C module `_collections`, plus pure-Python `OrderedDict` and `Counter` (both dict subclasses). The real story: `deque` is a doubly-linked list of 64-pointer blocks (O(1) at both ends), `defaultdict` is a dict subclass with a `default_factory` and a `__missing__` that inserts, and `Counter` is a dict subclass with counts that return 0 for missing keys *without* inserting them.

---

## Deep reads

### Source 1: CPython `Modules/_collectionsmodule.c` (C source)
**URL:** https://github.com/python/cpython/blob/main/Modules/_collectionsmodule.c

- **deque:** `block *b` — a doubly-linked array node holding 64 object pointers (BLOCKLEN). `dequeobject` has leftblock, rightblock, leftindex, rightindex, len, maxlen, state.
- `deque_append`: "Add item to the right side of the deque. O(1) amortized." `deque_appendleft`: "O(1) amortized." `deque_popleft` and `deque_pop` are both O(1) at their respective ends.
- `deque_rotate`: "Rotate n steps, block-pointer fast path for large n."
- **defaultdict:** a thin C subclass of dict. It adds `default_factory`. `defdict_missing` calls the factory, inserts the value, and returns it. If `default_factory` is None → KeyError. `get()` does NOT use the factory.
- **Counter:** `_count_elements(mapping, iterable)` — `mapping[elem] = mapping_get(elem, 0) + 1`.
- The docs say queuing is "thread-safe, memory efficient appends and pops from either side... with approximately the same O(1) performance in either direction."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A deque object holds leftblock, leftindex, rightblock and rightindex. Its items live in a chain of blocks of 64 pointer slots, linked both ways. leftindex marks the first used slot in the left block, rightindex the last used slot in the right block."><title>A deque object holds leftblock, leftindex, rightblock and rightindex. Its items live in a chain of blocks of 64 pointer slots, linked both ways. leftindex marks the first used slot in the left block, rightindex the last used slot in the right block.</title><desc>A deque is a chain of fixed-size blocks; adding at either end only moves an index or links one new block.</desc>
<defs><marker id="d034a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d034b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="18" y="24">dequeobject</text>
<rect class="bx" x="18" y="36" width="444" height="40" rx="5"/>
<text class="s mono" x="30" y="61">leftblock</text><text class="s mono" x="120" y="61">leftindex</text><text class="s mono" x="250" y="61">rightblock</text><text class="s mono" x="350" y="61">rightindex</text>
<path class="ln" d="M62,76 V118" marker-end="url(#d034a)"/>
<path class="ln" d="M290,76 L382,118" marker-end="url(#d034a)"/>
<rect class="bx" x="18" y="120" width="16" height="28"/>
<rect class="bx" x="34" y="120" width="16" height="28"/>
<rect class="bx" x="50" y="120" width="16" height="28"/>
<rect class="bx" x="66" y="120" width="16" height="28"/>
<rect class="bx" x="82" y="120" width="16" height="28"/>
<rect class="bxa" x="98" y="120" width="16" height="28"/>
<rect class="bxa" x="114" y="120" width="16" height="28"/>
<rect class="bxa" x="130" y="120" width="16" height="28"/>
<rect class="bxa" x="170" y="120" width="16" height="28"/>
<rect class="bxa" x="186" y="120" width="16" height="28"/>
<rect class="bxa" x="202" y="120" width="16" height="28"/>
<rect class="bxa" x="218" y="120" width="16" height="28"/>
<rect class="bxa" x="234" y="120" width="16" height="28"/>
<rect class="bxa" x="250" y="120" width="16" height="28"/>
<rect class="bxa" x="266" y="120" width="16" height="28"/>
<rect class="bxa" x="282" y="120" width="16" height="28"/>
<rect class="bxa" x="322" y="120" width="16" height="28"/>
<rect class="bxa" x="338" y="120" width="16" height="28"/>
<rect class="bxa" x="354" y="120" width="16" height="28"/>
<rect class="bx" x="370" y="120" width="16" height="28"/>
<rect class="bx" x="386" y="120" width="16" height="28"/>
<rect class="bx" x="402" y="120" width="16" height="28"/>
<rect class="bx" x="418" y="120" width="16" height="28"/>
<rect class="bx" x="434" y="120" width="16" height="28"/>
<path class="ln" d="M146,128 H168" marker-end="url(#d034a)"/><path class="ln" d="M170,140 H148" marker-end="url(#d034a)"/>
<path class="ln" d="M298,128 H320" marker-end="url(#d034a)"/><path class="ln" d="M322,140 H300" marker-end="url(#d034a)"/>
<path class="la" d="M106,174 V150" marker-end="url(#d034b)"/><text class="s mono ac" x="106" y="190" text-anchor="middle">leftindex</text>
<path class="la" d="M362,174 V150" marker-end="url(#d034b)"/><text class="s mono ac" x="362" y="190" text-anchor="middle">rightindex</text>
<text class="s m" x="18" y="222">each block: 64 slots (8 drawn); links both ways</text>
<text class="s" x="18" y="246">appendleft: store at leftindex − 1</text>
<text class="s" x="18" y="266">append: store at rightindex + 1</text>
<text class="s ok" x="18" y="290">block full → link a new block: O(1)</text>
</svg>
<figcaption>A deque is a chain of fixed-size blocks; adding at either end only moves an index or links one new block.</figcaption>
</figure>

### Source 2: `Lib/collections/__init__.py` (pure Python surface)
**URL:** https://github.com/python/cpython/blob/main/Lib/collections/__init__.py

- The `collections` module exposes ChainMap, Counter, OrderedDict, UserDict, UserList, UserString, defaultdict, deque, namedtuple.
- `deque = _collections.deque` — C implementation. `Counter` and `OrderedDict` are defined in pure Python and are subclasses of `dict`.
- `deque` implements `MutableSequence` via `collections.abc.MutableSequence.register(deque)`.
- `defaultdict` is a C subclass exposed directly (`from _collections import defaultdict`).
- `namedtuple` creates a new tuple subclass with named fields via the `collections.namedtuple` machinery.

### Source 3: Python docs — `collections` (official)
**URL:** https://docs.python.org/3/library/collections.html

- The documented behavioral contract: `defaultdict` adds `default_factory` ("calls the factory and inserts the value on missing key"); `Counter` counts hashable items; `deque` supports appending/popping from both ends.
- `Counter.most_common(n)` uses sorted/`_nlargest`. Missing keys of Counter return 0 without inserting.
- `defaultdict.get("missing")` returns None (does not call the factory). `defaultdict["missing"]` inserts.

<figure class="dg">
<svg viewBox="0 0 480 334" role="img" aria-label="Looking up a key: if the key is present, the value is returned. If it is missing, a plain dict raises KeyError, a defaultdict calls its factory and inserts the result, and a Counter returns 0 without inserting. After the lookup, the defaultdict holds x: 0 and the Counter is still empty."><title>Looking up a key: if the key is present, the value is returned. If it is missing, a plain dict raises KeyError, a defaultdict calls its factory and inserts the result, and a Counter returns 0 without inserting. After the lookup, the defaultdict holds x: 0 and the Counter is still empty.</title><desc>Only defaultdict changes the dict on a missing key; Counter answers 0 and leaves it alone.</desc>
<defs><marker id="d034c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d034d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="16" width="140" height="34" rx="5"/><text class="mono" x="240" y="38" text-anchor="middle">m['x']</text>
<path class="la" d="M240,50 V72" marker-end="url(#d034d)"/>
<rect class="bx" x="160" y="74" width="160" height="34" rx="5"/><text class="s" x="240" y="96" text-anchor="middle">key in m?</text>
<path class="ln" d="M320,91 H348" marker-end="url(#d034c)"/><text class="s m" x="334" y="84" text-anchor="middle">yes</text>
<rect class="bxo" x="350" y="74" width="112" height="34" rx="5"/><text class="s" x="406" y="96" text-anchor="middle">return value</text>
<path class="ln" d="M240,108 V146 M84,146 H396 M84,146 V176 M240,146 V176 M396,146 V176"/>
<path class="ln" d="M84,170 V178" marker-end="url(#d034c)"/><path class="ln" d="M240,170 V178" marker-end="url(#d034c)"/><path class="ln" d="M396,170 V178" marker-end="url(#d034c)"/>
<text class="s m" x="250" y="132">no</text>
<rect class="bxw" x="12" y="180" width="144" height="52" rx="5"/><text x="84" y="201" text-anchor="middle">dict</text><text class="s" x="84" y="222" text-anchor="middle">raise KeyError</text>
<rect class="bxa" x="168" y="180" width="144" height="52" rx="5"/><text x="240" y="201" text-anchor="middle">defaultdict</text><text class="s" x="240" y="222" text-anchor="middle">insert factory()</text>
<rect class="bxo" x="324" y="180" width="144" height="52" rx="5"/><text x="396" y="201" text-anchor="middle">Counter</text><text class="s" x="396" y="222" text-anchor="middle">return 0 only</text>
<text class="s m" x="84" y="258" text-anchor="middle">m stays {}</text>
<text class="s mono" x="240" y="258" text-anchor="middle">d = {'x': 0}</text>
<text class="s mono" x="396" y="258" text-anchor="middle">c = {}</text>
<line class="gr" x1="12" y1="276" x2="468" y2="276"/>
<text class="s mono" x="18" y="300">d.get('y') → None</text><text class="s m" x="200" y="300">get() never calls the factory</text>
<text class="s mono" x="18" y="322">c['y'] → 0</text><text class="s m" x="200" y="322">and c is still empty</text>
</svg>
<figcaption>Only defaultdict changes the dict on a missing key; Counter answers 0 and leaves it alone.</figcaption>
</figure>

### Source 4: functools + typing `namedtuple` vs `namedtuple`
**URL:** https://www.dontusethiscode.com/blog/2025-02-26_collections.html

- `Counter` is a dict subclass where Counter('hello') counts letters. `defaultdict` with `defaultdict(int)` auto-creates missing keys. `deque` supports maxlen (circular buffer).
- Counter arithmetic: `c1 + c2`, `c1 & c2` (intersection). Missing keys of Counter are 0 without insertion.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A deque with maxlen 3: after append 1, 2 and 3 it is full; append 4 pushes 1 out of the left end, leaving 2, 3, 4."><title>A deque with maxlen 3: after append 1, 2 and 3 it is full; append 4 pushes 1 out of the left end, leaving 2, 3, 4.</title><desc>Once a maxlen deque is full, each append on the right drops the oldest item on the left.</desc>
<text class="h" x="18" y="24">deque(maxlen=3)</text>
<text class="s mono" x="18" y="64">append(1)</text>
<rect class="bxa" x="200" y="44" width="40" height="30"/>
<text class="mono" x="220" y="64" text-anchor="middle">1</text>
<rect class="bx" x="240" y="44" width="40" height="30"/>
<rect class="bx" x="280" y="44" width="40" height="30"/>
<text class="s m" x="340" y="64">len 1</text>
<text class="s mono" x="18" y="110">append(2)</text>
<rect class="bxa" x="200" y="90" width="40" height="30"/>
<text class="mono" x="220" y="110" text-anchor="middle">1</text>
<rect class="bxa" x="240" y="90" width="40" height="30"/>
<text class="mono" x="260" y="110" text-anchor="middle">2</text>
<rect class="bx" x="280" y="90" width="40" height="30"/>
<text class="s m" x="340" y="110">len 2</text>
<text class="s mono" x="18" y="156">append(3)</text>
<rect class="bxa" x="200" y="136" width="40" height="30"/>
<text class="mono" x="220" y="156" text-anchor="middle">1</text>
<rect class="bxa" x="240" y="136" width="40" height="30"/>
<text class="mono" x="260" y="156" text-anchor="middle">2</text>
<rect class="bxa" x="280" y="136" width="40" height="30"/>
<text class="mono" x="300" y="156" text-anchor="middle">3</text>
<text class="s m" x="340" y="156">full</text>
<text class="s mono" x="18" y="202">append(4)</text>
<rect class="bxa" x="200" y="182" width="40" height="30"/>
<text class="mono" x="220" y="202" text-anchor="middle">2</text>
<rect class="bxa" x="240" y="182" width="40" height="30"/>
<text class="mono" x="260" y="202" text-anchor="middle">3</text>
<rect class="bxa" x="280" y="182" width="40" height="30"/>
<text class="mono" x="300" y="202" text-anchor="middle">4</text>
<rect class="bxw" x="146" y="182" width="40" height="30"/><text class="mono" x="166" y="202" text-anchor="middle">1</text>
<text class="s wa" x="340" y="202">1 dropped</text>
<text class="s ok" x="18" y="238">keeps only the last 3 items: a sliding window</text>
</svg>
<figcaption>Once a maxlen deque is full, each append on the right drops the oldest item on the left.</figcaption>
</figure>

### Source 5: DataFlair — collections module overview
**URL:** https://data-flair.training/blogs/python-collections-module

- `Counter`, `defaultdict`, `OrderedDict` are all subclasses of `dict`.
- `deque` offers O(1) append/pop compared to a list's O(n) for the same operation.
- `namedtuple` creates a tuple subclass with named fields.

## The distinguishing facts

| | Counter | defaultdict | deque |
|---|---|---|---|
| Is it a dict/subclass? | `Counter(dict)` | `defaultdict(dict)` | No — doubly-linked blocks |
| Missing key behavior | Returns 0, does not insert | Inserts factory value | N/A |
| Key order | Dict insertion order | Dict insertion order | Insertion order |
| Best for | Counting | Auto-create keys | O(1) both ends |

## Source list

1. `collections-module-c.md` — CPython `_collectionsmodule.c`: deque block structure, defaultdict __missing__, Counter
2. `cpython-collections-init-source.md` — `Lib/collections/__init__.py`: Counter/OrderedDict are pure-Python dict subclasses
3. `python-docs-collections.md` — Official docs: Counter missing key = 0, not inserted
4. `dutc-collections-fancy.md` — Counter arithmetic, deque maxlen, defaultdict(int)
5. `dataflair-collections-module.md` — Counter/defaultdict/OrderedDict are dict subclasses

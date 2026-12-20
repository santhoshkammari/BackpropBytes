# 022 — Tuples and named records

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A tuple is Python's record type: a fixed-length, immutable run of object pointers, with the header and the items in one allocation. `namedtuple` builds a tuple subclass that adds field names on top; `typing.NamedTuple` adds type hints; a frozen dataclass is the non-tuple alternative. The choice is not cosmetic: a namedtuple *is* a tuple (it unpacks, indexes, compares and hashes like one), while a dataclass is not.

---

## Deep reads

### Source 1: CPython `Objects/tupleobject.c` and `Include/cpython/tupleobject.h`
**URL:** https://github.com/python/cpython/blob/main/Objects/tupleobject.c

- The struct is a header plus a trailing array: `PyObject_VAR_HEAD` (`ob_refcnt`, `ob_type`, `ob_size`), then `ob_hash` (cached hash, Python 3.14+), then `ob_item[1]`, the C "struct hack". The real object is allocated with `ob_size` item slots, so `len()` is a field read and `t[i]` is one pointer dereference through `PyTuple_GET_ITEM`.
- `tp_basicsize = sizeof(PyTupleObject) - sizeof(PyObject *)` and `tp_itemsize = sizeof(PyObject *)`: the allocation is exactly header + n pointers. There is no `allocated` field and no over-allocation; a tuple never grows in place.
- The empty tuple is a static singleton (`_Py_SINGLETON(tuple_empty)`), not tracked by the GC. `()`, `tuple()` and `PyTuple_New(0)` all return it. Its hash is precomputed (`_PyTuple_HASH_EMPTY` in `pycore_tuple.h`, set in `pycore_runtime_init.h`). Tuple *subclasses* get their own empty instances.
- A tuple is GC-tracked only when at least one item may be tracked; `_PyTuple_MaybeUntrack` removes it from the collector otherwise.
- Small tuples are recycled: exact tuples of length 1..20 sit on per-length free lists, up to 2000 each (`PyTuple_MAXSAVESIZE 20`, `Py_tuple_MAXFREELIST 2000` in `pycore_freelist_state.h`). Deallocation pushes, allocation pops and resets the cached hash. Subclasses are never recycled.
- `tuple(t)` returns `t` itself when `t` is an exact tuple; any other iterable is copied into a new plain tuple. The same sharing shows up in `t[:]`, `t + ()` and `t * 1`, which all return `t`, while `t * 0` returns `()`.
- Hash: an xxHash-style mix of the element hashes, with the length folded in at the end. In 3.14+ the result is cached in `ob_hash`; in 3.13 and earlier it is recomputed on every call. So a large tuple used as a dict key pays O(n) per lookup before 3.14, once after.
- Comparison is lexicographic: items are compared with `==` until one differs, then that pair is compared with the requested operator; equal prefixes fall back to length. Hence `(1, 2) < (1, 3) < (1, 3, 0)`.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A tuple is one allocation: header cells for refcount, type, size and cached hash, then its item pointers inline. A list is two allocations: a header with an item pointer and an allocated count, pointing to a separate array of pointers with spare slots.">
<defs><marker id="d022a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">tuple: one allocation, exact size</text>
<rect class="bx" x="16" y="34" width="56" height="30"/><text class="s" x="44" y="53" text-anchor="middle">refcnt</text>
<rect class="bx" x="72" y="34" width="56" height="30"/><text class="s" x="100" y="53" text-anchor="middle">type</text>
<rect class="bx" x="128" y="34" width="56" height="30"/><text class="s" x="156" y="53" text-anchor="middle">size=3</text>
<rect class="bx" x="184" y="34" width="56" height="30"/><text class="s" x="212" y="53" text-anchor="middle">hash</text>
<rect class="bxa" x="240" y="34" width="56" height="30"/><text class="s mono" x="268" y="53" text-anchor="middle">p0</text>
<rect class="bxa" x="296" y="34" width="56" height="30"/><text class="s mono" x="324" y="53" text-anchor="middle">p1</text>
<rect class="bxa" x="352" y="34" width="56" height="30"/><text class="s mono" x="380" y="53" text-anchor="middle">p2</text>
<path class="gr" d="M16,70 v8 H408 v-8"/>
<text class="s m" x="212" y="94" text-anchor="middle">header and items in the same block, no spare slots</text>
<text class="h" x="16" y="136">list: two allocations</text>
<rect class="bx" x="16" y="148" width="56" height="30"/><text class="s" x="44" y="167" text-anchor="middle">refcnt</text>
<rect class="bx" x="72" y="148" width="56" height="30"/><text class="s" x="100" y="167" text-anchor="middle">type</text>
<rect class="bx" x="128" y="148" width="56" height="30"/><text class="s" x="156" y="167" text-anchor="middle">size=3</text>
<rect class="bxa" x="184" y="148" width="56" height="30"/><text class="s" x="212" y="167" text-anchor="middle">item</text>
<rect class="bxa" x="240" y="148" width="56" height="30"/><text class="s" x="268" y="167" text-anchor="middle">alloc=5</text>
<path class="la" d="M212,178 V196 H44 V210" marker-end="url(#d022a)"/>
<rect class="bxa" x="16" y="212" width="56" height="30"/><text class="s mono" x="44" y="231" text-anchor="middle">p0</text>
<rect class="bxa" x="72" y="212" width="56" height="30"/><text class="s mono" x="100" y="231" text-anchor="middle">p1</text>
<rect class="bxa" x="128" y="212" width="56" height="30"/><text class="s mono" x="156" y="231" text-anchor="middle">p2</text>
<rect class="bx dash" x="184" y="212" width="56" height="30"/><text class="s m" x="212" y="231" text-anchor="middle">–</text>
<rect class="bx dash" x="240" y="212" width="56" height="30"/><text class="s m" x="268" y="231" text-anchor="middle">–</text>
<text class="s m" x="16" y="270">the separate pointer array is what makes O(1) append possible</text>
</svg>
<figcaption>A tuple carries its items inside the object; a list points to a second array that can have spare room.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four free-list buckets for tuple lengths 1 to 4, each a chain of recycled tuple objects. Deallocation pushes onto the bucket for that length; allocation pops the head. The empty tuple is a separate static singleton.">
<defs><marker id="d022b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">free lists: one bucket per length</text>
<text class="s m" x="16" y="52">len 1</text>
<rect class="bx" x="76" y="34" width="88" height="28"/><text class="s mono" x="120" y="53" text-anchor="middle">head</text>
<path class="ln" d="M164,48 H186" marker-end="url(#d022b)"/>
<rect class="bx" x="188" y="34" width="88" height="28"/><text class="s mono" x="232" y="53" text-anchor="middle">tuple</text>
<path class="ln" d="M276,48 H298" marker-end="url(#d022b)"/>
<rect class="bx" x="300" y="34" width="88" height="28"/><text class="s mono" x="344" y="53" text-anchor="middle">tuple</text>
<text class="s m" x="398" y="52">…</text>
<text class="s m" x="16" y="98">len 2</text>
<rect class="bx" x="76" y="80" width="88" height="28"/><text class="s mono" x="120" y="99" text-anchor="middle">head</text>
<path class="ln" d="M164,94 H186" marker-end="url(#d022b)"/>
<rect class="bx" x="188" y="80" width="88" height="28"/><text class="s mono" x="232" y="99" text-anchor="middle">tuple</text>
<path class="ln" d="M276,94 H298" marker-end="url(#d022b)"/>
<rect class="bx" x="300" y="80" width="88" height="28"/><text class="s mono" x="344" y="99" text-anchor="middle">tuple</text>
<text class="s m" x="398" y="98">…</text>
<text class="s m" x="16" y="144">len 3</text>
<rect class="bx" x="76" y="126" width="88" height="28"/><text class="s mono" x="120" y="145" text-anchor="middle">head</text>
<path class="ln" d="M164,140 H186" marker-end="url(#d022b)"/>
<rect class="bx" x="188" y="126" width="88" height="28"/><text class="s mono" x="232" y="145" text-anchor="middle">tuple</text>
<path class="ln" d="M276,140 H298" marker-end="url(#d022b)"/>
<rect class="bx" x="300" y="126" width="88" height="28"/><text class="s mono" x="344" y="145" text-anchor="middle">tuple</text>
<text class="s m" x="398" y="144">…</text>
<text class="s m" x="16" y="190">len 4</text>
<rect class="bx" x="76" y="172" width="88" height="28"/><text class="s mono" x="120" y="191" text-anchor="middle">head</text>
<path class="ln" d="M164,186 H186" marker-end="url(#d022b)"/>
<rect class="bx" x="188" y="172" width="88" height="28"/><text class="s mono" x="232" y="191" text-anchor="middle">tuple</text>
<path class="ln" d="M276,186 H298" marker-end="url(#d022b)"/>
<rect class="bx" x="300" y="172" width="88" height="28"/><text class="s mono" x="344" y="191" text-anchor="middle">tuple</text>
<text class="s m" x="398" y="190">…</text>
<path class="lw" d="M16,236 H58" marker-end="url(#d022b)"/>
<text class="s" x="66" y="240">dealloc: push head</text>
<path class="lo" d="M216,236 H258" marker-end="url(#d022b)"/>
<text class="s" x="266" y="240">alloc: pop head</text>
<rect class="bxa" x="16" y="258" width="34" height="26"/><text class="s mono" x="33" y="276" text-anchor="middle">()</text>
<text class="s" x="60" y="276">size 0 is the static singleton, never in a free list</text>
</svg>
<figcaption>Lengths 1 to 20 each keep up to 2000 dead tuples for reuse; the empty tuple is handled separately.</figcaption>
</figure>

### Source 2: CPython `Lib/collections/__init__.py` and `Modules/_collectionsmodule.c` (`namedtuple`)
**URL:** https://github.com/python/cpython/blob/main/Lib/collections/__init__.py

- `namedtuple(typename, field_names, *, rename=False, defaults=None, module=None)` validates every field name: it must be an identifier, not a keyword, not start with `_`, and not repeat. With `rename=True`, a bad name is replaced by `_<index>`.
- `defaults` are applied to the rightmost fields; `_field_defaults` is the resulting `{name: value}` dict. Defaults are stored on the generated `__new__` (`__defaults__`) and are shared by every instance, so a mutable default is shared too.
- The class is assembled as a namespace and built with `type(typename, (tuple,), namespace)`. The namespace has `__slots__ = ()`, `_fields`, `_field_defaults`, `__match_args__`, `_make`, `_replace`, `_asdict`, `__repr__` and `__getnewargs__`.
- `__new__` is an eval'd lambda: `lambda _cls, x, y: _tuple_new(_cls, (x, y))`, so construction is a tuple allocation plus the argument parsing.
- Each field is a `_tuplegetter` descriptor from `_collections`: a C object holding an index and a docstring, whose `__get__` returns `PyTuple_GET_ITEM(obj, index)` and whose `__set__`/`__delete__` raise `AttributeError`. Attribute access is an index, not a dict lookup.
- `_make(iterable)` = `tuple.__new__(cls, iterable)` plus a length check; `_replace(**kwds)` = `_make(map(kwds.pop, fields, self))` and raises on unknown fields; `_asdict()` = `dict(zip(fields, self))`; `__getnewargs__` returns a plain tuple for copy and pickle.
- Because the base is `tuple`, `issubclass(P, tuple)` is true, `P.__mro__` is `(P, tuple, object)`, and `P(1, 2) == (1, 2)` with the same hash.
- Pickling needs the class to be reachable under a name matching `typename` in its module; `module=` controls the recorded module.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="The namedtuple class P subclasses tuple. Its namespace holds an empty slots tuple, field descriptors x and y that read index 0 and 1, and helper methods. An instance uses the same memory as a two-item tuple, and the x descriptor reads slot 0.">
<defs><marker id="d022c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">P = namedtuple('P', 'x y')</text>
<rect class="bxa" x="16" y="34" width="150" height="32" rx="4"/><text class="s mono" x="91" y="55" text-anchor="middle">class P(tuple)</text>
<path class="la" d="M91,66 V88" marker-end="url(#d022c)"/>
<rect class="bx" x="16" y="90" width="448" height="100" rx="4"/>
<text class="s m" x="28" y="110">class namespace</text>
<text class="s mono" x="28" y="132">__slots__ = ()</text>
<text class="s mono" x="28" y="154">x = _tuplegetter(0)   y = _tuplegetter(1)</text>
<text class="s mono" x="28" y="176">_fields = ('x', 'y')  _make  _replace  _asdict</text>
<text class="h" x="16" y="218">instance: same bytes as (10, 20)</text>
<text class="s ac" x="51" y="236" text-anchor="middle">p.x</text>
<text class="s ac" x="121" y="236" text-anchor="middle">p.y</text>
<path class="la" d="M51,240 V252" marker-end="url(#d022c)"/>
<path class="la" d="M121,240 V252" marker-end="url(#d022c)"/>
<rect class="bxa" x="16" y="254" width="70" height="32"/><text class="mono" x="51" y="275" text-anchor="middle">10</text>
<rect class="bxa" x="86" y="254" width="70" height="32"/><text class="mono" x="121" y="275" text-anchor="middle">20</text>
<rect class="bx dash" x="156" y="254" width="92" height="32"/><text class="s m" x="202" y="275" text-anchor="middle">no __dict__</text>
<text class="s m" x="260" y="275">attribute access = ob_item[index]</text>
</svg>
<figcaption>A namedtuple class is just a tuple subclass whose field names are index descriptors; instances add nothing to the tuple layout.</figcaption>
</figure>

### Source 3: Python docs — Tuples and Sequences (tutorial)
**URL:** https://docs.python.org/3/tutorial/datastructures.html#tuples-and-sequences

- A tuple is a number of values separated by commas; parentheses are optional on input and always shown on output. They nest, index and slice like other sequences.
- Tuples are immutable (`t[0] = x` raises `TypeError`), but they can contain mutable objects: `v = ([1, 2, 3], [3, 2, 1])` is legal and the lists inside can change.
- Zero and one item have syntax quirks: `()` is empty, and `(x,)` (trailing comma) is a one-item tuple. `(x)` is just `x`.
- `t = 1, 2, 3` is tuple packing; `x, y, z = t` is sequence unpacking, and multiple assignment is packing plus unpacking.
- Idiomatic split: tuples are heterogeneous records read by unpacking or index (or attribute, for namedtuples); lists are homogeneous and read by iteration.
- Tuples are usable as dict keys when every element is hashable (strings, numbers, tuples); a tuple containing a list is not hashable.

### Source 4: Python docs — `collections.namedtuple`
**URL:** https://docs.python.org/3/library/collections.html#collections.namedtuple

- Documented surface: `_make`, `_asdict`, `_replace`, `_fields`, `_field_defaults`. `_asdict` returns a regular `dict` since 3.8 (it was `OrderedDict` from 3.1 to 3.7).
- `defaults` and `_field_defaults` were added in 3.7; `module` in 3.6; `rename` in 3.1.
- "Named tuple instances do not have per-instance dictionaries, so they are lightweight and require no more memory than regular tuples."
- `_replace` raises `TypeError` for invalid keyword arguments since 3.13 (`ValueError` before). `copy.replace()` supports namedtuples since 3.13.
- Subclassing is supported for adding methods and properties: `class Point(namedtuple('Point', 'x y')): __slots__ = ()`. Subclassing is *not* the way to add stored fields; make a new type from `_fields + ('z',)`.

### Source 5: Python docs — `typing.NamedTuple`
**URL:** https://docs.python.org/3/library/typing.html#typing.NamedTuple

- `NamedTuple` is the typed version: class syntax with annotations, defaults in the class body, methods and docstrings allowed, generic since 3.11. At runtime it is equivalent to `collections.namedtuple('Employee', ['name', 'id'])`.
- Field names are in `_fields`, defaults in `_field_defaults`; type annotations are read with `annotationlib.get_annotations()`.
- Since 3.9 `NamedTuple` is a function, not a class, but it still works as a base class.
- Since 3.14, using `super()` (or the `__class__` closure) in methods of a `NamedTuple` subclass raises `TypeError`.

### Source 6: Python docs — `dataclasses` and PEP 557
**URL:** https://docs.python.org/3/library/dataclasses.html

- PEP 557 lists exactly why it is not just a namedtuple: namedtuples compare equal to plain tuples and to *other* namedtuple classes with the same values; they are always iterable, so adding a field breaks unpacking callers; there is no mutable version and no inheritance of fields.
- `@dataclass(eq=True)` compares fields in order, and both instances must be of the identical type. The generated `__eq__` compares field by field since 3.13 (it built tuples of fields before, which changes `nan` identity cases).
- `frozen=True` makes assignment raise `FrozenInstanceError` (an `AttributeError` subclass). `slots=True` (3.10+) generates `__slots__`, so instances lose their `__dict__`.
- Hash rules: `eq=True, frozen=True` → `__hash__` generated; `eq=True, frozen=False` → `__hash__ = None` (unhashable); `unsafe_hash=True` forces one.
- A dataclass is not a tuple: no indexing, no unpacking.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Two panels compare record types. A namedtuple equals a plain tuple and a differently named namedtuple with the same values, and shares their hash. A frozen dataclass equals only the same dataclass type, never a tuple. Because namedtuple keys collide with plain tuples, one dictionary slot is overwritten.">
<text class="h" x="16" y="22">namedtuple = tuple</text>
<text class="h" x="252" y="22">frozen dataclass ≠ tuple</text>
<rect class="bx" x="16" y="34" width="220" height="168" rx="4"/>
<rect class="bx" x="252" y="34" width="212" height="168" rx="4"/>
<text class="s mono" x="28" y="62">P(1,2) == (1,2)</text><text class="s ok" x="196" y="62" text-anchor="end">True</text>
<text class="s mono" x="28" y="102">P(1,2) == Q(1,2)</text><text class="s ok" x="196" y="102" text-anchor="end">True</text>
<text class="s mono" x="28" y="142">P(1,2) in {(1,2)}</text><text class="s ok" x="196" y="142" text-anchor="end">True</text>
<text class="s m" x="28" y="180">names are attributes; equality is positional</text>
<text class="s mono" x="264" y="62">D(1,2) == (1,2)</text><text class="s wa" x="452" y="62" text-anchor="end">False</text>
<text class="s mono" x="264" y="102">D(1,2) == E(1,2)</text><text class="s wa" x="452" y="102" text-anchor="end">False</text>
<text class="s mono" x="264" y="142">D(1,2) in {(1,2)}</text><text class="s wa" x="452" y="142" text-anchor="end">False</text>
<text class="s m" x="264" y="180">equality also checks the class</text>
<rect class="bxw" x="16" y="230" width="448" height="64" rx="4"/>
<text class="s mono" x="28" y="254">{(1, 2): 'a', P(1, 2): 'b'}</text>
<text class="s mono" x="28" y="276">→  {(1, 2): 'b'}</text>
<text class="s m" x="230" y="276">equal keys and equal hashes: the second write wins</text>
</svg>
<figcaption>Names do not make a namedtuple a different type: it is the same key as the plain tuple, with the same hash. A dataclass keeps its own identity.</figcaption>
</figure>

### Source 7: tuple internals write-ups
**URLs:** https://articles.9j.nz/posts/how-cpython-tuple-is-implemented/ · https://death.andgravity.com/namedtuples

- The 2026 write-up walks the 3.15 source: header-plus-inline-items layout, empty-tuple singleton with a precomputed hash, and 20 × 2000 free lists.
- death and gravity's "namedtuple in a post-dataclasses world" measures namedtuple at 56 bytes vs 152 for a dataclass including its `__dict__` (3.8, 64-bit) and keeps the cases where a namedtuple wins: data that is naturally a tuple (DB rows, binary parsing, repeated headers), retrofitting names onto existing tuple code, wanting unpacking consumers to fail loudly when a field is added, and memory/speed at millions of instances.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Hashing a tuple: each element hash becomes a lane, mixed with xxHash-style multiply and rotate steps, then the length is folded in. The result is stored in ob_hash on Python 3.14 and later, and recomputed on every call before that. A dict uses the hash and a mask to pick a slot.">
<defs><marker id="d022e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">hash((1, 2))</text>
<rect class="bx" x="16" y="34" width="100" height="30"/><text class="s mono" x="66" y="53" text-anchor="middle">hash(1)</text>
<rect class="bx" x="126" y="34" width="100" height="30"/><text class="s mono" x="176" y="53" text-anchor="middle">hash(2)</text>
<path class="ln" d="M66,64 V94" marker-end="url(#d022e)"/>
<path class="ln" d="M176,64 V94" marker-end="url(#d022e)"/>
<rect class="bx" x="16" y="96" width="210" height="32"/><text class="s" x="121" y="117" text-anchor="middle">lane × prime2; rotate left; × prime1</text>
<path class="ln" d="M121,128 V158" marker-end="url(#d022e)"/>
<rect class="bx" x="16" y="160" width="210" height="32"/><text class="s" x="121" y="181" text-anchor="middle">+ (len ^ (prime5 ^ 3527539))</text>
<path class="ln" d="M121,192 V222" marker-end="url(#d022e)"/>
<rect class="bxa" x="16" y="224" width="210" height="32"/><text class="s mono" x="121" y="245" text-anchor="middle">64-bit hash</text>
<path class="ln" d="M226,240 H248" marker-end="url(#d022e)"/>
<rect class="bxo" x="250" y="224" width="96" height="32"/><text class="s" x="298" y="245" text-anchor="middle">dict slot</text>
<text class="s m" x="252" y="276">slot = hash &amp; mask</text>
<rect class="bxw" x="250" y="90" width="214" height="72"/>
<text class="s" x="260" y="112">3.14+: stored in ob_hash</text>
<text class="s" x="260" y="134">3.13−: recomputed per call</text>
<text class="s m" x="260" y="154">so O(n) per lookup before 3.14</text>
</svg>
<figcaption>The hash is a fold of the element hashes plus the length; only 3.14 and later remember the result on the tuple itself.</figcaption>
</figure>

## Code that runs

```python
from collections import namedtuple
from dataclasses import dataclass

Shape = namedtuple("Shape", "batch seq hidden", defaults=[1])
s = Shape(32, 128)
print(s)                     # Shape(batch=32, seq=128, hidden=1)
print(s.seq, s[1])           # 128 128
b, t, h = s                  # it unpacks like a tuple

step = s._replace(seq=64)     # new object, original untouched
print(step, s.seq)           # Shape(batch=32, seq=64, hidden=1) 128
print(step._asdict())         # {'batch': 32, 'seq': 64, 'hidden': 1}

@dataclass(frozen=True, slots=True)
class ShapeDC:
    batch: int
    seq: int
    hidden: int = 1

print(ShapeDC(32, 128) == (32, 128, 1))   # False: not a tuple
print(Shape(32, 128) == (32, 128, 1))     # True:  namedtuple is a tuple
print({(32, 128, 1): "plain"}[Shape(32, 128)])  # 'plain': same key
```

Output (verified on CPython 3.10):

```
Shape(batch=32, seq=128, hidden=1)
128 128
Shape(batch=32, seq=64, hidden=1) 128
{'batch': 32, 'seq': 64, 'hidden': 1}
False
True
plain
```

The last line is the whole lesson: `Shape(32, 128)` and `(32, 128, 1)` are interchangeable as dict keys, whether you intended that or not.

## Choosing a record

| | plain tuple | namedtuple | typing.NamedTuple | frozen dataclass |
|---|---|---|---|---|
| Is a tuple / unpacks | yes | yes | yes | no |
| Named fields | no | yes | yes | yes |
| Per-instance `__dict__` | no | no | no | only with `slots=True` |
| Equal to a plain tuple | yes | yes | yes | no |
| Hashable | if items are | if items are | if items are | yes when frozen, else `__hash__ = None` |
| Defaults | n/a | `defaults=` | class body | class body / `default_factory` |
| Typed | `tuple[int, str]` | no | yes | yes |
| Mutable | no | no | no | no (frozen) |

Rule of thumb: use a namedtuple when the value *is* a tuple (a shape, a row, a function returning several values) and a dataclass when it is an object that happens to hold data (identity matters, it should not unpack).

## Pitfalls

1. **A namedtuple equals a plain tuple, and a namedtuple of another class too.** `P(1, 2) == (1, 2)` and `P(1, 2) == Q(1, 2)` are both `True`, with the same hash. Mixing them as dict keys silently merges entries. PEP 557 lists this first among its reasons to use a dataclass instead.
2. **Tuple immutability is shallow.** `t = ([], 0); t[0].append(1)` works. A tuple is hashable only if every item is.
3. **The one-item comma.** `(1)` is `int`, `(1,)` is a tuple. `return x,` returns a tuple; `return x` does not.
4. **`tuple(t)` is not a copy for an exact tuple** (same object), but it *is* a copy for a namedtuple: `tuple(P(1, 2))` is a plain `(1, 2)` and loses the names.
5. **Hashing a big tuple is O(n) per call before 3.14.** On 3.13 and older every dict lookup re-hashes every element; 3.14 caches it in `ob_hash`.
6. **namedtuple defaults are shared.** `Q = namedtuple('Q', 'a b', defaults=[[], 0]); Q().a.append(1)` changes `Q().a` too.
7. **Field names are restricted.** No leading underscore, no keyword, no duplicates; `rename=True` fixes them to `_0`, `_1`, ...
8. **`_asdict()` changed type.** `OrderedDict` before 3.8, plain `dict` after.
9. **Dataclass equality is type-strict, and mutable dataclasses are unhashable.** `@dataclass` sets `__hash__ = None` when `eq=True` and `frozen=False`.
10. **Unpacking pins the arity.** Adding a field to a namedtuple breaks every `a, b = rec` caller; that is a feature when you want the break, a bug when you do not.

## Source list

1. `cpython-tupleobject-c.md` — CPython `Objects/tupleobject.c`: struct hack, empty singleton, free lists, hash, comparison, identity shortcuts
2. `cpython-tupleobject-h.md` — `Include/cpython/tupleobject.h`, `pycore_tuple.h`, `pycore_freelist_state.h`: `ob_hash`, xxHash constants, 20 × 2000 free lists
3. `cpython-collections-namedtuple.md` — `Lib/collections/__init__.py` + `_collectionsmodule.c`: field validation, generated `__new__`, `_tuplegetter`, `_make`/`_replace`/`_asdict`
4. `python-docs-tuples.md` — tutorial: immutability, nesting, one-item comma, packing/unpacking, tuple keys
5. `python-docs-namedtuple.md` — `collections.namedtuple`: `_fields`, `_make`, `_asdict`, `_replace`, `_field_defaults`, no per-instance dict
6. `python-docs-typing-namedtuple.md` — `typing.NamedTuple`: annotations, defaults, methods, generics
7. `python-docs-dataclasses.md` + `pep-557.md` — dataclass equality, frozen, slots, hash rules, why not namedtuple
8. `tuple-internals-9j.md` — 3.15 tuple layout and hash cache write-up
9. `death-and-gravity-namedtuples.md` — when namedtuples still win; memory numbers
10. `real-python-data-classes.md` / `earthly-dataclasses-vs-namedtuples.md` — namedtuple vs dataclass comparison examples

# 061 — __slots__ and memory cost

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every Python instance stores its attributes in a dynamic `__dict__`. `__slots__` replaces that dictionary with a fixed-size array of slots, one per declared attribute. The result is less memory per instance, faster attribute access, and the side effect of preventing accidental attribute addition. The cost is real: a two-attribute `Point` occupies 112 bytes with `__slots__` versus 504 without, and a slotted dataclass takes 248 bytes versus 440. The decision rule: reach for `__slots__` when you create thousands of instances and memory matters — for typical application classes, the complexity is usually not worth it.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Without __slots__, a Point object holds a pointer to a separate dict with keys x and y, 504 bytes in total. With __slots__, x and y sit inside the object itself, 112 bytes, and adding p.z raises AttributeError."><title>Without __slots__, a Point object holds a pointer to a separate dict with keys x and y, 504 bytes in total. With __slots__, x and y sit inside the object itself, 112 bytes, and adding p.z raises AttributeError.</title><desc>Without slots each object drags its own dict along; with slots the values sit at fixed spots inside the object, so there is no room for a new attribute.</desc>
<defs><marker id="d089aam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">no __slots__</text>
<text class="h" x="360" y="22" text-anchor="middle">with __slots__</text>
<text class="s wa" x="120" y="40" text-anchor="middle">Point(4, 8): 504 B</text>
<text class="s ok" x="360" y="40" text-anchor="middle">Point(4, 8): 112 B</text>
<rect class="bx" x="20" y="52" width="200" height="84" rx="5"/>
<text class="s m" x="30" y="68">Point object</text>
<rect class="bx" x="30" y="76" width="180" height="24" rx="3"/>
<text class="s" x="120" y="91.6" text-anchor="middle">header</text>
<rect class="bxa" x="30" y="104" width="180" height="24" rx="3"/>
<text class="s mono" x="120" y="119.6" text-anchor="middle">__dict__ pointer</text>
<path class="la" d="M120,128 V156" marker-end="url(#d089aam)"/>
<rect class="bxw" x="20" y="158" width="200" height="96" rx="5"/>
<text class="s wa" x="30" y="176">dict (hash table)</text>
<rect class="bx" x="30" y="184" width="180" height="24" rx="3"/>
<text class="s mono" x="120" y="199.6" text-anchor="middle">'x' → 4</text>
<rect class="bx" x="30" y="212" width="180" height="24" rx="3"/>
<text class="s mono" x="120" y="227.6" text-anchor="middle">'y' → 8</text>
<text class="s m" x="120" y="278" text-anchor="middle">p.z = 1 works</text>
<rect class="bxo" x="260" y="52" width="200" height="112" rx="5"/>
<text class="s m" x="270" y="68">Point object</text>
<rect class="bx" x="270" y="76" width="180" height="24" rx="3"/>
<text class="s" x="360" y="91.6" text-anchor="middle">header</text>
<rect class="bxo" x="270" y="104" width="180" height="24" rx="3"/>
<text class="s mono" x="360" y="119.6" text-anchor="middle">x: 4</text>
<rect class="bxo" x="270" y="132" width="180" height="24" rx="3"/>
<text class="s mono" x="360" y="147.6" text-anchor="middle">y: 8</text>
<text class="s ok" x="360" y="190" text-anchor="middle">no dict at all</text>
<text class="s wa" x="360" y="278" text-anchor="middle">p.z = 1 → AttributeError</text>
</svg>
<figcaption>Without slots each object drags its own dict along; with slots the values sit at fixed spots inside the object, so there is no room for a new attribute.</figcaption>
</figure>

---

## Deep reads

### Source 1: OpenPython — the full story of __slots__
**URL:** https://openpython.org/articles/python-slots-memory-optimization
**Author:** OpenPython

- "By default, every Python instance stores its attributes in a dictionary called `__dict__`. That dictionary gives you flexibility — you can add attributes dynamically at any time — but it also carries overhead."
- "`__slots__` lets you declare exactly which attributes a class will have. Python replaces the per-instance `__dict__` with a fixed-size array of slots — one per declared attribute. The result is significantly less memory per instance, faster attribute access, and the side effect of preventing accidental attribute addition."
- Pympler: `p_dict = PointDict(1.0, 2.0)` → ~48 bytes object + ~232 bytes `__dict__`; `p_slots = PointSlots(1.0, 2.0)` → ~56 bytes — no `__dict__`. And `p_slots.z = 3.0` → `AttributeError: 'PointSlots' object has no attribute 'z'`.
- "Eliminates the per-instance `__dict__`, reducing memory by 30–50% for classes with few attributes — the saving grows with the number of instances."
- **Inheritance rule:** "Slots only eliminate `__dict__` if every class in the inheritance chain declares `__slots__`. If any ancestor does not, the `__dict__` is re-introduced."
- `weakref` support is lost unless `"__weakref__"` is added to `__slots__`.
- **The pickle interaction:** slotted objects "require extra handling for pickling (you need `__getstate__` and `__setstate__`)."
- **When NOT to use slots:** few instances; pickling without `__getstate__`/`__setstate__`; subclasses need to add attributes; multiple inheritance; `dataclasses`/`attrs`/`Pydantic` (3.10+ `dataclasses(slots=True)` handles it).

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Left: Base has no __slots__, Child declares __slots__ = ('x',), and a Child instance still has a __dict__. Right: Base declares __slots__ = () and Child declares __slots__ = ('x',), so a Child instance has no __dict__."><title>Left: Base has no __slots__, Child declares __slots__ = ('x',), and a Child instance still has a __dict__. Right: Base declares __slots__ = () and Child declares __slots__ = ('x',), so a Child instance has no __dict__.</title><desc>One class in the chain without __slots__ is enough to bring the per-instance dict back.</desc>
<defs><marker id="d089bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d089bam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="20" y="24" width="200" height="50" rx="5"/>
<text class="mono s" x="120" y="44.6" text-anchor="middle">class Base</text>
<text class="s mono wa" x="120" y="60.6" text-anchor="middle">(no __slots__)</text>
<rect class="bxo" x="20" y="108" width="200" height="50" rx="5"/>
<text class="mono s" x="120" y="128.6" text-anchor="middle">class Child(Base)</text>
<text class="s mono ok" x="120" y="144.6" text-anchor="middle">__slots__ = ('x',)</text>
<path class="ln" d="M120,108 V76" marker-end="url(#d089bm)"/>
<text class="s m" x="128" y="96">inherits</text>
<path class="la" d="M120,158 V190" marker-end="url(#d089bam)"/>
<rect class="bxw" x="20" y="192" width="200" height="40" rx="5"/>
<text class=" mono s" x="120" y="207.6" text-anchor="middle">Child()</text>
<text class="s wa" x="120" y="223.6" text-anchor="middle">has __dict__</text>
<rect class="bxo" x="260" y="24" width="200" height="50" rx="5"/>
<text class="mono s" x="360" y="44.6" text-anchor="middle">class Base</text>
<text class="s mono ok" x="360" y="60.6" text-anchor="middle">__slots__ = ()</text>
<rect class="bxo" x="260" y="108" width="200" height="50" rx="5"/>
<text class="mono s" x="360" y="128.6" text-anchor="middle">class Child(Base)</text>
<text class="s mono ok" x="360" y="144.6" text-anchor="middle">__slots__ = ('x',)</text>
<path class="ln" d="M360,108 V76" marker-end="url(#d089bm)"/>
<text class="s m" x="368" y="96">inherits</text>
<path class="la" d="M360,158 V190" marker-end="url(#d089bam)"/>
<rect class="bxo" x="260" y="192" width="200" height="40" rx="5"/>
<text class=" mono s" x="360" y="207.6" text-anchor="middle">Child()</text>
<text class="s ok" x="360" y="223.6" text-anchor="middle">no __dict__</text>
<text class="s m" x="240" y="254" text-anchor="middle">every class in the chain must declare it</text>
</svg>
<figcaption>One class in the chain without __slots__ is enough to bring the per-instance dict back.</figcaption>
</figure>

### Source 2: Real Python — the 112 vs 504 measurement
**URL:** https://realpython.com/python-classes/
**Author:** Real Python

- "Using the `__slots__` attribute can help you reduce the memory footprint of the corresponding instances. This attribute prevents the automatic creation of an instance `__dict__`. Using `__slots__` is particularly handy when you have a class with a fixed set of attributes, and you'll use that class to create a large number of objects."
- Pympler: `asizeof.asizeof(Point(4, 8))` → 112 with `__slots__`, 504 without — "This number is over four times greater... Imagine how much memory `__slots__` would save if you had to create a million points in your code."
- The restriction: `point.z = 16` → `AttributeError: 'Point' object has no attribute 'z'`.
- "Adding a `__slots__` to your classes allows you to provide a series of allowed attributes."

### Source 3: Real Python — slots with dataclasses
**URL:** https://realpython.com/python-data-classes/
**Author:** Real Python

- "Slots can be used to make classes faster and use less memory." Dataclasses are regular classes, so `__slots__` works on them.
- `@dataclass class SlotPosition: __slots__ = ['name', 'lon', 'lat']`.
- Pympler: `asizeof.asizesof(simple, slot)` → (440, 248) — the slotted instance is less than half the size.
- timeit: `slot.name` → 0.0588 s, `simple.name` → 0.0921 s. "In this particular example, the slot class is about 35% faster."
- The 3.10+ shortcut: `@dataclass(frozen=True, slots=True)`.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Bars: Point 504 bytes without slots, 112 with. Dataclass 440 bytes without slots, 248 with. Reading .name takes 0.0921 seconds without slots and 0.0588 seconds with slots."><title>Bars: Point 504 bytes without slots, 112 with. Dataclass 440 bytes without slots, 248 with. Reading .name takes 0.0921 seconds without slots and 0.0588 seconds with slots.</title><desc>Slots cut memory a lot for a tiny two-field Point (4.5×) and less for the dataclass (248 is 56% of 440); attribute reads also get faster.</desc>
<rect class="bxw" x="20" y="14" width="14" height="12"/>
<text class="s" x="40" y="25">no slots</text>
<rect class="bxo" x="140" y="14" width="14" height="12"/>
<text class="s" x="160" y="25">__slots__</text>
<text class="s m" x="20" y="50">Point (bytes)</text>
<text class="s ok" x="460" y="50" text-anchor="end">4.5× smaller</text>
<rect class="bxw" x="120" y="58" width="300" height="18"/>
<text class="s" x="426" y="72">504 B</text>
<rect class="bxo" x="120" y="80" width="66.6667" height="18"/>
<text class="s" x="192.667" y="94">112 B</text>
<text class="s m" x="20" y="128">dataclass (bytes)</text>
<text class="s ok" x="460" y="128" text-anchor="end">56% of 440</text>
<rect class="bxw" x="120" y="136" width="261.905" height="18"/>
<text class="s" x="387.905" y="150">440 B</text>
<rect class="bxo" x="120" y="158" width="147.619" height="18"/>
<text class="s" x="273.619" y="172">248 B</text>
<text class="s m" x="20" y="206">read .name (seconds)</text>
<rect class="bxw" x="120" y="214" width="300" height="18"/>
<text class="s" x="426" y="228">0.0921</text>
<rect class="bxo" x="120" y="236" width="191.531" height="18"/>
<text class="s" x="317.531" y="250">0.0588</text>
<text class="s m" x="20" y="292">bytes share one scale; time has its own</text>
</svg>
<figcaption>Slots cut memory a lot for a tiny two-field Point (4.5×) and less for the dataclass (248 is 56% of 440); attribute reads also get faster.</figcaption>
</figure>

## The single fact

`__slots__` trades flexibility for memory: the per-instance `__dict__` (112→504 bytes in a two-attribute example, 248→440 in a dataclass) is replaced by a fixed slots array, so the class can hold thousands of instances in a reasonable footprint, at the cost of requiring `__slots__` on every class in an inheritance chain and `__getstate__`/`__setstate__` for pickling.

## Source list

1. `openpython-slots.md` — the full story: memory (30–50%), inheritance rule, pickle, when not to use
2. `realpython-classes-slots.md` — the 112 vs 504 Pympler measurement, the `AttributeError` side effect
3. `realpython-dataclass-slots.md` — slots with dataclasses, 440 vs 248, 35% faster access
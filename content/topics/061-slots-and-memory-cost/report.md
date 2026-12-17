# 061 — __slots__ and memory cost

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every Python instance stores its attributes in a dynamic `__dict__`. `__slots__` replaces that dictionary with a fixed-size array of slots, one per declared attribute. The result is less memory per instance, faster attribute access, and the side effect of preventing accidental attribute addition. The cost is real: a two-attribute `Point` occupies 112 bytes with `__slots__` versus 504 without, and a slotted dataclass takes 248 bytes versus 440. The decision rule: reach for `__slots__` when you create thousands of instances and memory matters — for typical application classes, the complexity is usually not worth it.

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

## The single fact

`__slots__` trades flexibility for memory: the per-instance `__dict__` (112→504 bytes in a two-attribute example, 248→440 in a dataclass) is replaced by a fixed slots array, so the class can hold thousands of instances in a reasonable footprint, at the cost of requiring `__slots__` on every class in an inheritance chain and `__getstate__`/`__setstate__` for pickling.

## Source list

1. `openpython-slots.md` — the full story: memory (30–50%), inheritance rule, pickle, when not to use
2. `realpython-classes-slots.md` — the 112 vs 504 Pympler measurement, the `AttributeError` side effect
3. `realpython-dataclass-slots.md` — slots with dataclasses, 440 vs 248, 35% faster access
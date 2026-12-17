# 056 — The Dunder Methods That Earn Their Keep

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Python syntax is method calls in disguise: `len(x)` calls `x.__len__()`, `x[k]` calls `x.__getitem__(k)`, `x + y` calls `x.__add__(y)`. The dunder method list is long, but only a few earn their keep: implement `__repr__` always (tracebacks, logs, debugger), then add the hook for each syntax your object should support. The earning test is reader expectation: if `store + other` makes a teammate pause and ask "what does that even do here?", the dunder is costing clarity, not buying it.

---

## Deep reads

### Source 1: learn.kevalabs — dunder methods as the hooks of syntax
**URL:** https://learn.kevalabs.com/python/fundamentals/object-oriented-python/

- "The 'magic' syntax is a thin disguise: `len(x)` literally calls `x.__len__()`, and `o.total()` literally calls `Order.total(o)`."
- Without dunders, `Order` is a second-class citizen: `print(o)` shows `<__main__.Order object at 0x104f83b90>`, `len(o)` is a `TypeError`, `==` compares memory addresses.
- The dunders to earn right away:
  ```python
  def __repr__(self):
      return f"Order({self.customer!r}, {len(self.items)} items)"
  def __len__(self):
      return len(self.items)
  def __eq__(self, other):
      return (isinstance(other, Order) and self.customer == other.customer and self.items == other.items)
  ```
- "The one to always implement is `__repr__`: it's what appears in tracebacks, logs, and the debugger, so ten minutes writing it repays itself on the first bad day."
- "The pattern generalizes: `o[k]` calls `__getitem__`, `for x in o` calls `__iter__`, `with o:` calls `__enter__`/`__exit__`, `a + b` calls `__add__`. You don't memorize the list — you look up the hook for the syntax you want your object to support."
- **When not to write a class:** "Behavior with no state → module functions. State with no behavior → `@dataclass`."
- Takeaway: "Operators and built-ins are dunder calls in disguise — implement `__repr__` always, then add the hook (`__len__`, `__eq__`, `__iter__`, …) for whatever syntax your object should support."

### Source 2: Python Like You Mean It — the special-methods catalog
**URL:** https://www.pythonlikeyoumeanit.com/Module4_OOP/Special_Methods.html

- "Special methods are instance methods reserved by Python, which affect an object's high level behavior and its interactions with operators." Names are `__<name>__`.
- **String representations:** `__repr__(self)` → `repr(x)` and the REPL display; `__str__(self)` → `str(x)`. A well-implemented `__repr__` "can greatly improve the convenience of working with a class."
- **Operators:** `x + y` → `x.__add__(y)`; `x - y` → `x.__sub__(y)`; `x * y` → `x.__mul__(y)`; `x ** y` → `x.__pow__(y)`; `x / y` → `x.__truediv__(y)`.
- **Containers:** `__len__` → `len(x)`; `__getitem__` → `x[key]`; `__setitem__` → `x[key] = item`; `__contains__` → `item in x`; `__iter__` → `iter(x)`; `__next__` → `next(x)`.
- `food + office_supplies + clothes` is equivalent to `(food.__add__(office_supplies)).__add__(clothes)` — "the former expression is far superior."

### Source 3: Rudrite Explainers — the reader-expectation test
**URL:** https://explainers.rudrite.com/python-api-design-under-pressure

- "A clean API is legible before it is run: the class name, the method names, the signatures, and the invariants tell a reader exactly what the object promises."
- "When should a class implement dunder methods like `__getitem__` or `__len__`? When the object genuinely behaves like the thing the syntax is for. A key-value store is a mapping, so `store[key]`, `key in store`, and `len(store)` all read naturally — implementing `__getitem__`, `__contains__`, and `__len__` makes the object work with the syntax and built-ins every Python reader already reaches for, which is real ergonomics."
- "The failure mode is showing off: adding `__add__`, `__call__`, or `__iter__` that returns something surprising just to look clever."
- "The test is a reader's expectation — if `store + other` or `len(store)` would make a teammate pause and ask 'what does that even do here?', the dunder is costing clarity, not buying it."
- FIG 04: the three dunders that make the store behave like the mapping it is — `__contains__`, `__len__`, `__getitem__`. "Each of these earns its place because the object genuinely is the thing the syntax is for."

## The single fact

The dunder list is long; the earning principle is short. Implement `__repr__` on every class — it appears in tracebacks, logs, and debuggers. Then add the hook only for the syntax your object must support, tested by reader expectation: if the syntax's ordinary meaning is what your object does, the dunder earns its keep; otherwise the named method `store.merge(other)` is clearer than a surprising operator.

## Source list

1. `kevalabs-dunders.md` — dunder methods as the hooks of syntax, `__repr__` always, when not to write a class
2. `plwym-special-methods.md` — the catalog: string reprs, operators, containers
3. `rudrite-dunders.md` — the reader-expectation test, the showing-off failure mode, the three mapping dunders

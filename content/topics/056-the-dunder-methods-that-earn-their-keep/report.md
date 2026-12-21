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

<figure class="dg">
<svg viewBox="0 0 500 226" role="img" aria-label="For an order with customer ana and 2 items: without dunders print shows an object address, len raises TypeError, and == with an equal copy is False because it checks identity. With __repr__, __len__ and __eq__, print shows Order('ana', 2 items), len gives 2, and == with a copy is True."><title>For an order with customer ana and 2 items: without dunders print shows an object address, len raises TypeError, and == with an equal copy is False because it checks identity. With __repr__, __len__ and __eq__, print shows Order('ana', 2 items), len gives 2, and == with a copy is True.</title><desc>The same three calls on an Order before and after adding __repr__, __len__ and __eq__ (example: customer 'ana', 2 items).</desc>
<text class="h" x="20" y="24">call</text>
<text class="h" x="200" y="24" text-anchor="middle">no dunders</text>
<text class="h" x="390" y="24" text-anchor="middle">with dunders</text>
<text class="mono" x="20" y="63">print(o)</text>
<rect class="bxw" x="110" y="40" width="180" height="36" rx="5"/><text class="s mono wa" x="200" y="63" text-anchor="middle">&lt;Order object at 0x…&gt;</text>
<rect class="bxo" x="300" y="40" width="180" height="36" rx="5"/><text class="s mono" x="390" y="63" text-anchor="middle">Order('ana', 2 items)</text>
<text class="mono" x="20" y="113">len(o)</text>
<rect class="bxw" x="110" y="90" width="180" height="36" rx="5"/><text class="s mono wa" x="200" y="113" text-anchor="middle">TypeError</text>
<rect class="bxo" x="300" y="90" width="180" height="36" rx="5"/><text class="s mono" x="390" y="113" text-anchor="middle">2</text>
<text class="mono" x="20" y="163">o == copy</text>
<rect class="bxw" x="110" y="140" width="180" height="36" rx="5"/><text class="s wa" x="200" y="163" text-anchor="middle">False: same object?</text>
<rect class="bxo" x="300" y="140" width="180" height="36" rx="5"/><text class="s" x="390" y="163" text-anchor="middle">True: same fields</text>
<text class="s m" x="20" y="208">__repr__ is what tracebacks, logs and the debugger show</text>
</svg>
<figcaption>The same three calls on an Order before and after adding __repr__, __len__ and __eq__ (example: customer 'ana', 2 items).</figcaption>
</figure>

### Source 2: Python Like You Mean It — the special-methods catalog
**URL:** https://www.pythonlikeyoumeanit.com/Module4_OOP/Special_Methods.html

- "Special methods are instance methods reserved by Python, which affect an object's high level behavior and its interactions with operators." Names are `__<name>__`.
- **String representations:** `__repr__(self)` → `repr(x)` and the REPL display; `__str__(self)` → `str(x)`. A well-implemented `__repr__` "can greatly improve the convenience of working with a class."
- **Operators:** `x + y` → `x.__add__(y)`; `x - y` → `x.__sub__(y)`; `x * y` → `x.__mul__(y)`; `x ** y` → `x.__pow__(y)`; `x / y` → `x.__truediv__(y)`.
- **Containers:** `__len__` → `len(x)`; `__getitem__` → `x[key]`; `__setitem__` → `x[key] = item`; `__contains__` → `item in x`; `__iter__` → `iter(x)`; `__next__` → `next(x)`.
- `food + office_supplies + clothes` is equivalent to `(food.__add__(office_supplies)).__add__(clothes)` — "the former expression is far superior."

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="food + office_supplies + clothes runs left to right: first food.__add__(office_supplies) makes a new object, then that object's __add__(clothes) makes the result."><title>food + office_supplies + clothes runs left to right: first food.__add__(office_supplies) makes a new object, then that object's __add__(clothes) makes the result.</title><desc>A chain of + is two __add__ calls in a row: the first call's result is the object the second call runs on.</desc>
<defs><marker id="d083a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="240" y="26" text-anchor="middle">food + office_supplies + clothes</text>
<text class="s m" x="240" y="46" text-anchor="middle">left to right</text>
<text class="s m" x="30" y="85" text-anchor="middle">1.</text>
<rect class="bxa" x="50" y="60" width="380" height="40" rx="5"/><text class="mono" x="240" y="85" text-anchor="middle">food.__add__(office_supplies)</text>
<path class="la" d="M240,100 V122" marker-end="url(#d083a)"/>
<rect class="bx" x="170" y="124" width="140" height="34" rx="5"/><text x="240" y="146" text-anchor="middle">new object</text>
<path class="la" d="M240,158 V180" marker-end="url(#d083a)"/>
<text class="s m" x="30" y="207" text-anchor="middle">2.</text>
<rect class="bxa" x="50" y="182" width="380" height="40" rx="5"/><text class="mono" x="240" y="207" text-anchor="middle">(new object).__add__(clothes)</text>
<path class="la" d="M240,222 V244" marker-end="url(#d083a)"/>
<rect class="bxo" x="170" y="246" width="140" height="34" rx="5"/><text x="240" y="268" text-anchor="middle">result</text>
</svg>
<figcaption>A chain of + is two __add__ calls in a row: the first call's result is the object the second call runs on.</figcaption>
</figure>

### Source 3: Rudrite Explainers — the reader-expectation test
**URL:** https://explainers.rudrite.com/python-api-design-under-pressure

- "A clean API is legible before it is run: the class name, the method names, the signatures, and the invariants tell a reader exactly what the object promises."
- "When should a class implement dunder methods like `__getitem__` or `__len__`? When the object genuinely behaves like the thing the syntax is for. A key-value store is a mapping, so `store[key]`, `key in store`, and `len(store)` all read naturally — implementing `__getitem__`, `__contains__`, and `__len__` makes the object work with the syntax and built-ins every Python reader already reaches for, which is real ergonomics."
- "The failure mode is showing off: adding `__add__`, `__call__`, or `__iter__` that returns something surprising just to look clever."
- "The test is a reader's expectation — if `store + other` or `len(store)` would make a teammate pause and ask 'what does that even do here?', the dunder is costing clarity, not buying it."
- FIG 04: the three dunders that make the store behave like the mapping it is — `__contains__`, `__len__`, `__getitem__`. "Each of these earns its place because the object genuinely is the thing the syntax is for."

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="For a key-value store, store[key], key in store and len(store) map to __getitem__, __contains__ and __len__ and read naturally. store + other mapped to __add__ is surprising, so a named method store.merge(other) is clearer. The test: would a teammate pause and ask what that even does here."><title>For a key-value store, store[key], key in store and len(store) map to __getitem__, __contains__ and __len__ and read naturally. store + other mapped to __add__ is surprising, so a named method store.merge(other) is clearer. The test: would a teammate pause and ask what that even does here.</title><desc>The three mapping dunders earn their keep because a store is a mapping; an operator with no obvious meaning should become a named method.</desc>
<defs><marker id="d083b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h ok" x="20" y="24">reads like a mapping</text>
<text class="h wa" x="250" y="24">surprising</text>
<rect class="bxo" x="20" y="40" width="210" height="34" rx="5"/><text class="s mono" x="30" y="62">store[key]   → __getitem__</text>
<rect class="bxo" x="20" y="84" width="210" height="34" rx="5"/><text class="s mono" x="30" y="106">key in store → __contains__</text>
<rect class="bxo" x="20" y="128" width="210" height="34" rx="5"/><text class="s mono" x="30" y="150">len(store)   → __len__</text>
<rect class="bxw" x="250" y="40" width="210" height="34" rx="5"/><text class="s mono" x="260" y="62">store + other → __add__</text>
<path class="lo" d="M355,74 V110" marker-end="url(#d083b)"/>
<rect class="bxo" x="250" y="112" width="210" height="50" rx="5"/><text class="s mono" x="355" y="133" text-anchor="middle">store.merge(other)</text><text class="s m" x="355" y="151" text-anchor="middle">named, no surprise</text>
<rect class="bx" x="20" y="190" width="440" height="60" rx="5"/>
<text class="s" x="240" y="214" text-anchor="middle">Test: would a teammate pause and ask</text>
<text class="s" x="240" y="234" text-anchor="middle">"what does that even do here?"</text>
</svg>
<figcaption>The three mapping dunders earn their keep because a store is a mapping; an operator with no obvious meaning should become a named method.</figcaption>
</figure>

## The single fact

The dunder list is long; the earning principle is short. Implement `__repr__` on every class — it appears in tracebacks, logs, and debuggers. Then add the hook only for the syntax your object must support, tested by reader expectation: if the syntax's ordinary meaning is what your object does, the dunder earns its keep; otherwise the named method `store.merge(other)` is clearer than a surprising operator.

## Source list

1. `kevalabs-dunders.md` — dunder methods as the hooks of syntax, `__repr__` always, when not to write a class
2. `plwym-special-methods.md` — the catalog: string reprs, operators, containers
3. `rudrite-dunders.md` — the reader-expectation test, the showing-off failure mode, the three mapping dunders

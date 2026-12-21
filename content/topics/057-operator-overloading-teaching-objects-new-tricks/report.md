# 057 — Operator Overloading — Teaching Objects New Tricks

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Operator overloading teaches objects new tricks: `a + b` triggers `a.__add__(b)`, `a == b` triggers `a.__eq__(b)`, `a in b` triggers `a.__contains__(b)`. Every operator has two dunders — a left-hand and a right-hand one (e.g. `__add__` and `__radd__`) — and `NotImplemented` is the signal that delegates to the reflected method. The rule for teaching: return `NotImplemented` when the operand type isn't supported (never raise `TypeError` — that short-circuits the protocol).

---

## Deep reads

### Source 1: Python Morsels — the two-dunder protocol and `NotImplemented`
**URL:** https://www.pythonmorsels.com/arithmetic-dunder-methods/
**Author:** Python Morsels

- "These arithmetic operators don't just have one dunder method that's called. Each of these operators actually relies on two separate dunder methods to work."
- Reference: `x * n` works via `x.__mul__(n)`; `n * x` works via `x.__rmul__(n)` (because `int.__mul__(5, "Hi")` returns `NotImplemented`).
- The table for all 16 operators:
  | Operation | Left-Hand Method | Right-Hand Method |
  |---|---|---|
  | `x + y` | `__add__` | `__radd__` |
  | `x - y` | `__sub__` | `__rsub__` |
  | `x * y` | `__mul__` | `__rmul__` |
  | `x ** y` | `__pow__` | `__rpow__` |
  (all operators including bitwise `__and__/__rand__`, `__or__/__ror__`, etc.)
- **When right-hand methods are necessary:** "if your operation is meant to work with a different type of object than the one you're implementing, you probably need to implement a dunder method for the right-hand operation as well."
- The `Money` example: `__add__` returns `NotImplemented` instead of raising `TypeError`. `>>> a + 10` → `TypeError: unsupported operand type(s) for +: 'Money' and 'int'`.
- "That tells Python to go check the other object before deciding whether the operation is unsupported. If the other object doesn't seem to support the operation either, then a `TypeError` is raised."

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="For 5 * &quot;Hi&quot;, Python first calls int.__mul__(5, &quot;Hi&quot;), which returns NotImplemented, then calls str.__rmul__(&quot;Hi&quot;, 5), which returns HiHiHiHiHi. If the right side also returned NotImplemented, Python would raise TypeError."><title>For 5 * "Hi", Python first calls int.__mul__(5, "Hi"), which returns NotImplemented, then calls str.__rmul__("Hi", 5), which returns HiHiHiHiHi. If the right side also returned NotImplemented, Python would raise TypeError.</title><desc>NotImplemented is not an error: it tells Python to try the right-hand dunder; only when both sides give up does TypeError appear.</desc>
<defs><marker id="d085aam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d085awm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d085aom" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">How Python runs 5 * "Hi"</text>
<rect class="bxa" x="60" y="36" width="180" height="34" rx="5"/>
<text class="mono" x="150" y="57.2" text-anchor="middle">5 * "Hi"</text>
<path class="la" d="M150,70 V96" marker-end="url(#d085aam)"/>
<rect class="bx" x="20" y="98" width="260" height="34" rx="5"/>
<text class="mono" x="150" y="119.2" text-anchor="middle">int.__mul__(5, "Hi")</text>
<path class="ln" d="M150,132 V166" marker-end="url(#d085awm)"/>
<text class="s wa" x="160" y="154">NotImplemented</text>
<rect class="bx" x="20" y="168" width="260" height="34" rx="5"/>
<text class="mono" x="150" y="189.2" text-anchor="middle">str.__rmul__("Hi", 5)</text>
<path class="lo" d="M150,202 V236" marker-end="url(#d085aom)"/>
<text class="s ok" x="160" y="224">result</text>
<rect class="bxo" x="60" y="238" width="180" height="34" rx="5"/>
<text class="mono" x="150" y="259.2" text-anchor="middle">'HiHiHiHiHi'</text>
<path class="lw dash" d="M280,185 H390 V236" marker-end="url(#d085awm)"/>
<text class="s wa" x="294" y="178">if also NotImplemented</text>
<rect class="bxw" x="320" y="238" width="140" height="34" rx="5"/>
<text class="mono" x="390" y="259.2" text-anchor="middle">TypeError</text>
</svg>
<figcaption>NotImplemented is not an error: it tells Python to try the right-hand dunder; only when both sides give up does TypeError appear.</figcaption>
</figure>

### Source 2: Real Python — the full operator-to-dunder map
**URL:** https://realpython.com/lessons/supporting-operator-overloading-in-custom-classes/
**Author:** Leodanis Pozo Ramos, Real Python

- "Operator overloading means providing additional functionality to the operators."
- **Arithmetic:** `+` → `__add__`, `-` → `__sub__`, `*` → `__mul__`, `/` → `__truediv__`, `//` → `__floordiv__`, `%` → `__mod__`, `**` → `__pow__`.
- **Membership:** `in` → `__contains__`.
- **Bitwise:** `&` → `__and__`, `|` → `__or__`, `^` → `__xor__`, `<<` → `__lshift__`, `>>` → `__rshift__`.
- **Augmented:** `+=` → `__iadd__`, `-=` → `__isub__`, etc.
- The `Storage` example: `__add__` checks unit compatibility, raises `TypeError` for "unsupported operand" and "incompatible units".
- `__pow__(self, other[, modulo])` takes an optional third argument (the `pow(x, y, z)` form).
- "These arithmetic operators... should return a new instance of the class as well." The `Order + 'orange'` example: the original instance is not modified.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="b = a + 'orange' leaves a unchanged and binds b to a new Order. a += 'orange' with __iadd__ changes the same object a points to."><title>b = a + 'orange' leaves a unchanged and binds b to a new Order. a += 'orange' with __iadd__ changes the same object a points to.</title><desc>+ should build a new object and leave the old one alone; += with __iadd__ may change the object in place.</desc>
<defs><marker id="d085bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d085bam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">b = a + 'orange'</text>
<rect class="bx" x="20" y="38" width="40" height="30" rx="5"/>
<text class="mono" x="40" y="57.2" text-anchor="middle">a</text>
<path class="ln" d="M60,53 H108" marker-end="url(#d085bm)"/>
<rect class="bx" x="110" y="38" width="200" height="30" rx="5"/>
<text class="s mono" x="210" y="56.6" text-anchor="middle">Order([...])</text>
<text class="s m" x="322" y="58">unchanged</text>
<rect class="bx" x="20" y="80" width="40" height="30" rx="5"/>
<text class="mono" x="40" y="99.2" text-anchor="middle">b</text>
<path class="la" d="M60,95 H108" marker-end="url(#d085bam)"/>
<rect class="bxo" x="110" y="80" width="200" height="30" rx="5"/>
<text class="s mono" x="210" y="98.6" text-anchor="middle">Order([..., 'orange'])</text>
<text class="s ok" x="322" y="100">new object</text>
<path class="gr" d="M20,132 H460"/>
<text class="h" x="20" y="160">a += 'orange' (with __iadd__)</text>
<rect class="bx" x="20" y="176" width="40" height="30" rx="5"/>
<text class="mono" x="40" y="195.2" text-anchor="middle">a</text>
<path class="la" d="M60,191 H108" marker-end="url(#d085bam)"/>
<rect class="bxa" x="110" y="176" width="200" height="30" rx="5"/>
<text class="s mono" x="210" y="194.6" text-anchor="middle">Order([..., 'orange'])</text>
<text class="s ac" x="322" y="196">same object,</text>
<text class="s ac" x="322" y="212">changed</text>
<text class="s m" x="20" y="246">no __iadd__? Python runs __add__, then rebinds a</text>
</svg>
<figcaption>+ should build a new object and leave the old one alone; += with __iadd__ may change the object in place.</figcaption>
</figure>

### Source 3: Mostly Python — comparison operators and `@total_ordering`
**URL:** https://www.mostlypython.com/oop-in-python-part-8-comparing-objects/
**Author:** Eric Matthes

- "Almost every operation you can carry out with a symbol in Python has a corresponding method that can be overridden."
- **Comparison dunders:** `<` → `__lt__`, `>` → `__gt__`, `<=` → `__le__`, `>=` → `__ge__`, `==` → `__eq__`, `!=` → `__ne__`.
- "Writing all six comparison methods is tedious. Import `total_ordering` from `functools` and use it as a class decorator. You only need to define `__eq__` and one of `__lt__`, `__le__`, `__gt__`, or `__ge__`. The decorator generates the rest automatically."
- `@total_ordering` generates missing comparisons.
- `__eq__` pairs with `__hash__`: setting `__eq__` without `__hash__` makes the class unhashable (`__hash__ = None`).

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="You define __eq__ and __lt__; @total_ordering derives __le__ as a&lt;b or a==b, __gt__ as not a&lt;b and a!=b, and __ge__ as not a&lt;b. A class with __eq__ but no __hash__ gets __hash__ = None."><title>You define __eq__ and __lt__; @total_ordering derives __le__ as a&lt;b or a==b, __gt__ as not a&lt;b and a!=b, and __ge__ as not a&lt;b. A class with __eq__ but no __hash__ gets __hash__ = None.</title><desc>Write __eq__ plus one ordering method and the decorator fills in the other three from them; defining __eq__ alone also switches hashing off.</desc>
<defs><marker id="d085cam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d085cm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">You write two, the decorator adds three</text>
<rect class="bxa" x="100" y="38" width="120" height="34" rx="5"/>
<text class="mono" x="160" y="59.2" text-anchor="middle">__eq__</text>
<rect class="bxa" x="260" y="38" width="120" height="34" rx="5"/>
<text class="mono" x="320" y="59.2" text-anchor="middle">__lt__</text>
<path class="la" d="M160,72 V106" marker-end="url(#d085cam)"/>
<path class="la" d="M320,72 V106" marker-end="url(#d085cam)"/>
<rect class="bx" x="100" y="108" width="280" height="34" rx="5"/>
<text class="mono" x="240" y="129.2" text-anchor="middle">@total_ordering</text>
<path class="ln" d="M240,142 L90,176" marker-end="url(#d085cm)"/>
<path class="ln" d="M240,142 L240,176" marker-end="url(#d085cm)"/>
<path class="ln" d="M240,142 L390,176" marker-end="url(#d085cm)"/>
<rect class="bxo" x="20" y="178" width="140" height="52" rx="5"/>
<text class="mono" x="90" y="200.2" text-anchor="middle">__le__</text>
<text class="s ok" x="90" y="216.6" text-anchor="middle">a&lt;b or a==b</text>
<rect class="bxo" x="170" y="178" width="140" height="52" rx="5"/>
<text class="mono" x="240" y="200.2" text-anchor="middle">__gt__</text>
<text class="s ok" x="240" y="216.6" text-anchor="middle">not a&lt;b and a!=b</text>
<rect class="bxo" x="320" y="178" width="140" height="52" rx="5"/>
<text class="mono" x="390" y="200.2" text-anchor="middle">__ge__</text>
<text class="s ok" x="390" y="216.6" text-anchor="middle">not a&lt;b</text>
<rect class="bxw" x="20" y="254" width="440" height="48" rx="5"/>
<text class="s" x="240" y="273.6" text-anchor="middle">class with __eq__ but no __hash__:</text>
<text class="s wa" x="240" y="289.6" text-anchor="middle">__hash__ = None → not usable as dict key or in a set</text>
</svg>
<figcaption>Write __eq__ plus one ordering method and the decorator fills in the other three from them; defining __eq__ alone also switches hashing off.</figcaption>
</figure>

## The single fact

Operator overloading is the dunder behind the symbol: `a + b` is `a.__add__(b)`, `a == b` is `a.__eq__(b)`. Every operator has two dunders — left and reflected — and the `NotImplemented` return valeur delegates to the reflected method. When teaching objects new tricks, return `NotImplemented` rather than raising `TypeError`, and use operators on types where they already carry meaning (numeric, container) — otherwise `store.merge(other)` is clearer.

## Source list

1. `pythonmorsels-dunders.md` — the two-dunder-per-operator protocol, `NotImplemented` as the delegate signal
2. `realpython-operators.md` — the full operator-to-dunder map: arithmetic, comparison, membership, bitwise, augmented
3. `mostlypython-comparison.md` — comparison operators and `@total_ordering`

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

### Source 3: Mostly Python — comparison operators and `@total_ordering`
**URL:** https://www.mostlypython.com/oop-in-python-part-8-comparing-objects/
**Author:** Eric Matthes

- "Almost every operation you can carry out with a symbol in Python has a corresponding method that can be overridden."
- **Comparison dunders:** `<` → `__lt__`, `>` → `__gt__`, `<=` → `__le__`, `>=` → `__ge__`, `==` → `__eq__`, `!=` → `__ne__`.
- "Writing all six comparison methods is tedious. Import `total_ordering` from `functools` and use it as a class decorator. You only need to define `__eq__` and one of `__lt__`, `__le__`, `__gt__`, or `__ge__`. The decorator generates the rest automatically."
- `@total_ordering` generates missing comparisons.
- `__eq__` pairs with `__hash__`: setting `__eq__` without `__hash__` makes the class unhashable (`__hash__ = None`).

## The single fact

Operator overloading is the dunder behind the symbol: `a + b` is `a.__add__(b)`, `a == b` is `a.__eq__(b)`. Every operator has two dunders — left and reflected — and the `NotImplemented` return valeur delegates to the reflected method. When teaching objects new tricks, return `NotImplemented` rather than raising `TypeError`, and use operators on types where they already carry meaning (numeric, container) — otherwise `store.merge(other)` is clearer.

## Source list

1. `pythonmorsels-dunders.md` — the two-dunder-per-operator protocol, `NotImplemented` as the delegate signal
2. `realpython-operators.md` — the full operator-to-dunder map: arithmetic, comparison, membership, bitwise, augmented
3. `mostlypython-comparison.md` — comparison operators and `@total_ordering`

# 059 — Properties for computed fields

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A computed field is a value derived from other attributes — `area = width * height` — that must never be stored separately, because it would get out of sync when the inputs change. `@property` turns such a method into an attribute: `r.area` reads `width * height` every time, always fresh, and read-only (assignment raises `AttributeError: can't set attribute`). The descriptor under the hood implements `__get__`, `__set__`, and `__delete__`. The workflow: start with plain public attributes, convert to a property when you need a rule — the public API never changes.

---

## Deep reads

### Source 1: Real Python — computed attributes, validation, the upgrade workflow
**URL:** https://realpython.com/python-property/

- "A property in Python is a tool for creating managed attributes in classes. The `@property` decorator allows you to define getter, setter, and deleter methods for attributes."
- "You use properties when you need controlled access or want to encapsulate logic without changing the API."
- **Validation:** "Validating input is one of the most common use cases of `property()` and managed attributes." The `Point` example: the setter validates `float(value)` and raises `ValueError` with a specific message.
- "It's important to note that assigning the `.x` and `.y` properties directly in `.__init__()` ensures that the validation also occurs during object initialization."
- **Computed attributes:** "If you need an attribute that builds its value dynamically whenever you access it, then using a property can be a great choice."
- The `Rectangle.area` example reads like an attribute — no parentheses.
- The `Point` polar coordinates example: `distance` and `angle` computed from `x`/`y` — `point.distance` → `13.0`, `point.angle` → `22.62`.
- "You should avoid `@property` when direct access is sufficient or performance is critical."

### Source 2: Python by Example — read-only computed property and setter validation
**URL:** https://www.pythonbyexample.dev/examples/properties

- "A read-only property exposes computed data through attribute access. `area` stays current because it is calculated from `width` and `height` each time it is read."
- The `Rectangle` with validated `width` setter and computed `area`:
  ```python
  @property
  def width(self): return self._width

  @width.setter
  def width(self, value):
      if value <= 0: raise ValueError("width must be positive")
      self._width = value
  ```
- "When x is a property, attribute access routes through fget/fset instead of touching `__dict__`."
- "A setter lets assignment keep normal attribute syntax while the class validates or normalizes the value."
- "Validation belongs inside the class when every caller should obey the same rule. Invalid assignment raises an exception at the boundary."
- "Properties let APIs start simple and grow validation or computation later."

### Source 3: OpenPython — the descriptor under the hood, Java-style vs Pythonic
**URL:** https://openpython.org/articles/python-getter-setter

- "Python's idiomatic way to implement getters and setters is the `@property` decorator, not explicit `get_x()` / `set_x()` methods like you'd write in Java."
- "The attribute access syntax (`t.celsius = 100.0`) looks like a plain attribute but runs your validation code. This is the key advantage over Java-style getters/setters: callers don't need to change their code if you later add validation to a previously plain attribute."
- **Computed properties:** "Properties don't have to store anything — they can compute values on the fly." The `Rectangle.area` / `perimeter` example: `r.area` → `20.0`, then `r.width = 6.0` → `30.0` — "recomputed automatically."
- "There's no reason to store them separately — they'd just get out of sync when `width` or `height` changes. Computed properties keep the data consistent automatically."
- **Under the hood:** "The `@property` decorator creates a descriptor object — an object that implements `__get__`, `__set__`, and `__delete__` methods." `value = property(_get_value)` is equivalent.
- **The Pythonic workflow:** 1. Start with plain public attributes. 2. If you later need validation, computed behaviour, or want to prevent assignment, convert to a property. 3. The public API stays the same. "Python's version: 'use plain attributes until you have a reason not to.' The reason might be validation, a computed value, a read-only attribute, or logging access."

## The single fact

A computed field is never stored: a read-only `@property` recalculates on every access, so it is always fresh and cannot drift out of sync. `@property` works by wrapping the method in a descriptor that implements `__get__`/`__set__`/`__delete__`, and the upgrade path is plain attribute first → property when a rule is needed — the API never changes.

## Source list

1. `realpython-property-fields.md` — computed attributes (Rectangle.area, Point distance/angle), setter validation, the upgrade workflow
2. `pythonbyexample-properties.md` — read-only computed property, setter validation, attribute access routes through fget/fset
3. `openpython-property.md` — the descriptor under the hood, Java-style vs Pythonic, plain attributes first

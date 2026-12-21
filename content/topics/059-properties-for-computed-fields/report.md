# 059 — Properties for computed fields

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A computed field is a value derived from other attributes — `area = width * height` — that must never be stored separately, because it would get out of sync when the inputs change. `@property` turns such a method into an attribute: `r.area` reads `width * height` every time, always fresh, and read-only (assignment raises `AttributeError: can't set attribute`). The descriptor under the hood implements `__get__`, `__set__`, and `__delete__`. The workflow: start with plain public attributes, convert to a property when you need a rule — the public API never changes.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Width 4, height 5, area 20. After setting width to 6, a stored area still says 20, while a property area computes 6 times 5 equals 30."><title>Width 4, height 5, area 20. After setting width to 6, a stored area still says 20, while a property area computes 6 times 5 equals 30.</title><desc>A stored area goes stale the moment width changes; a property recomputes it on every read.</desc>
<defs><marker id="d087am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">area stored</text>
<text class="h" x="360" y="22" text-anchor="middle">area as @property</text>
<text class="s m" x="240" y="48" text-anchor="middle">width 4, height 5</text>
<rect class="bx" x="20" y="56" width="200" height="66" rx="5"/>
<text class="s mono" x="34" y="75">width  = 4</text>
<text class="s mono" x="34" y="93">height = 5</text>
<text class="s mono " x="34" y="111">area   = 20</text>
<rect class="bxa" x="260" y="56" width="200" height="66" rx="5"/>
<text class="s mono" x="274" y="75">width  = 4</text>
<text class="s mono" x="274" y="93">height = 5</text>
<text class="s mono ac" x="274" y="111">area → 4 × 5 = 20</text>
<path class="ln" d="M120,122 V150" marker-end="url(#d087am)"/>
<path class="ln" d="M360,122 V150" marker-end="url(#d087am)"/>
<text class="s mono" x="240" y="140" text-anchor="middle">r.width = 6</text>
<rect class="bxw" x="20" y="152" width="200" height="66" rx="5"/>
<text class="s mono" x="34" y="171">width  = 6</text>
<text class="s mono" x="34" y="189">height = 5</text>
<text class="s mono wa" x="34" y="207">area   = 20</text>
<rect class="bxo" x="260" y="152" width="200" height="66" rx="5"/>
<text class="s mono" x="274" y="171">width  = 6</text>
<text class="s mono" x="274" y="189">height = 5</text>
<text class="s mono ok" x="274" y="207">area → 6 × 5 = 30</text>
<text class="s wa" x="120" y="240" text-anchor="middle">stale: out of sync</text>
<text class="s ok" x="360" y="240" text-anchor="middle">always fresh</text>
</svg>
<figcaption>A stored area goes stale the moment width changes; a property recomputes it on every read.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Point x = 12, y = 5 drawn on axes. The line from the origin has length 13.0 and makes an angle of 22.62 degrees with the x axis."><title>Point x = 12, y = 5 drawn on axes. The line from the origin has length 13.0 and makes an angle of 22.62 degrees with the x axis.</title><desc>distance and angle are never stored: each read recomputes them from x and y.</desc>
<defs><marker id="d087cm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono ac" x="20" y="24">point.distance → 13.0</text>
<text class="s mono ac" x="20" y="42">point.angle    → 22.62</text>
<path class="ln" d="M60,230 V60" marker-end="url(#d087cm)"/>
<path class="ln" d="M50,220 H440" marker-end="url(#d087cm)"/>
<path class="la" d="M60,220 L300,120"/>
<path class="ln dash" d="M300,220 V120"/>
<circle class="fa" cx="300" cy="120" r="5"/>
<text class="s mono" x="310" y="114">(12, 5)</text>
<text class="s" x="180" y="238" text-anchor="middle">x = 12</text>
<text class="s" x="308" y="174">y = 5</text>
<path class="lo" d="M110,220 A50,50 0 0 0 106.2,200.8"/>
<text class="s ok" x="116" y="214">22.62°</text>
<text class="s ac" x="60" y="128">distance = √(12² + 5²) = 13.0</text>
</svg>
<figcaption>distance and angle are never stored: each read recomputes them from x and y.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="r.width = 3 goes to the property's fset, which checks value &gt; 0 and stores 3 in r.__dict__ as _width. r.width = -1 goes to fset, which raises ValueError. Reading r.width goes to fget, which reads _width."><title>r.width = 3 goes to the property's fset, which checks value &gt; 0 and stores 3 in r.__dict__ as _width. r.width = -1 goes to fset, which raises ValueError. Reading r.width goes to fget, which reads _width.</title><desc>The class holds the property; every read and write of r.width is routed through fget or fset, and the real value lives in r.__dict__ under _width.</desc>
<defs><marker id="d087bam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d087bwm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d087bom" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Where r.width really goes</text>
<rect class="bx" x="20" y="52" width="130" height="32" rx="5"/>
<text class="s mono" x="85" y="71.6" text-anchor="middle">r.width = 3</text>
<rect class="bx" x="20" y="108" width="130" height="32" rx="5"/>
<text class="s mono" x="85" y="127.6" text-anchor="middle">r.width = -1</text>
<rect class="bx" x="20" y="170" width="130" height="32" rx="5"/>
<text class="s mono" x="85" y="189.6" text-anchor="middle">r.width</text>
<rect class="bxa" x="186" y="40" width="124" height="172" rx="5"/>
<text class="s ac" x="248" y="58" text-anchor="middle">property width</text>
<rect class="bx" x="198" y="72" width="100" height="48" rx="5"/>
<text class="mono" x="248" y="92.2" text-anchor="middle">fset</text>
<text class="s" x="248" y="108.6" text-anchor="middle">value &gt; 0?</text>
<rect class="bx" x="198" y="150" width="100" height="48" rx="5"/>
<text class="mono" x="248" y="170.2" text-anchor="middle">fget</text>
<text class="s" x="248" y="186.6" text-anchor="middle">read _width</text>
<path class="la" d="M150,68 L196,88" marker-end="url(#d087bam)"/>
<path class="lw" d="M150,124 L196,108" marker-end="url(#d087bwm)"/>
<path class="la" d="M150,186 L196,178" marker-end="url(#d087bam)"/>
<rect class="bxw" x="350" y="40" width="110" height="32" rx="5"/>
<text class="s mono" x="405" y="59.6" text-anchor="middle">ValueError</text>
<path class="lw" d="M298,84 L348,62" marker-end="url(#d087bwm)"/>
<text class="s wa" x="320" y="58">no</text>
<rect class="bxo" x="350" y="104" width="110" height="48" rx="5"/>
<text class="s mono" x="405" y="123.6" text-anchor="middle">r.__dict__</text>
<text class="s mono" x="405" y="139.6" text-anchor="middle">_width: 3</text>
<path class="lo" d="M298,108 L348,122" marker-end="url(#d087bom)"/>
<text class="s ok" x="314" y="134">yes</text>
<path class="lo dash" d="M405,152 V174 H300" marker-end="url(#d087bom)"/>
<text class="s m" x="240" y="236" text-anchor="middle">class holds the property; the value lives</text>
<text class="s m" x="240" y="252" text-anchor="middle">in the instance dict as _width</text>
</svg>
<figcaption>The class holds the property; every read and write of r.width is routed through fget or fset, and the real value lives in r.__dict__ under _width.</figcaption>
</figure>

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

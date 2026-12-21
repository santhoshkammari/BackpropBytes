# 051 — Instance and class attributes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Two kinds of attributes in one class: instance attributes belong to each instance (set via `self` in `__init__`), class attributes belong to the class (defined in the class body) and are shared by all instances. The mutable class-variable bug — a shared list mutates through every instance — and the shadowing rule — assigning `instance.attr` creates a new instance attribute, masking the class attribute.

---

## Deep reads

### Source 1: Python official tutorial — instance vs class variables
**URL:** https://docs.python.org/3/tutorial/classes.html

- "Generally speaking, instance variables are for data unique to each instance and class variables are for attributes and methods shared by all instances of the class."
- `Dog` example: `kind = 'canine'` (class variable) vs `self.name` (instance variable). `d.kind` → 'canine' for all; `d.name` → 'Fido'; `e.name` → 'Buddy'.
- **The mutable class-variable bug:** "shared data can have possibly surprising effects involving mutable objects such as lists and dictionaries." If `tricks = []` is a class variable, after `d.add_trick('roll over')` and `e.add_trick('play dead')`, `d.tricks` → `['roll over', 'play dead']` — shared by all dogs.
- The fix: `self.tricks = []` in `__init__` creates a new list per dog.

<figure class="dg">
<svg viewBox="0 0 480 322" role="img" aria-label="Top, the bug: tricks = [] sits on class Dog, so d and e both fall back to the class and reach one list, ['roll over', 'play dead']. Bottom, the fix: self.tricks = [] in __init__ gives d its own list ['roll over'] and e its own list ['play dead']."><title>Top, the bug: tricks = [] sits on class Dog, so d and e both fall back to the class and reach one list, ['roll over', 'play dead']. Bottom, the fix: self.tricks = [] in __init__ gives d its own list ['roll over'] and e its own list ['play dead'].</title><desc>A list on the class is one shared object; making the list in __init__ gives each dog its own.</desc>
<defs><marker id="d075a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d075b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d075c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Bug: one list on the class</text>
<rect class="bx" x="20" y="36" width="170" height="52" rx="6"/>
<text class="mono" x="32" y="56">class Dog</text>
<text class="s mono" x="32" y="78">tricks</text><circle class="fw" cx="176" cy="74" r="4"/>
<path class="lw" d="M180,74 H258" marker-end="url(#d075a)"/>
<rect class="bxw" x="260" y="36" width="200" height="52" rx="6"/>
<text class="s mono" x="272" y="56">['roll over',</text>
<text class="s mono" x="272" y="78"> 'play dead']</text>
<rect class="bx" x="20" y="120" width="70" height="34" rx="5"/><text class="mono" x="55" y="142" text-anchor="middle">d</text>
<rect class="bx" x="120" y="120" width="70" height="34" rx="5"/><text class="mono" x="155" y="142" text-anchor="middle">e</text>
<path class="ln dash" d="M55,120 V90" marker-end="url(#d075b)"/>
<path class="ln dash" d="M155,120 V90" marker-end="url(#d075b)"/>
<text class="s wa" x="220" y="132">d.tricks and e.tricks</text>
<text class="s wa" x="220" y="150">are the same list</text>
<line class="gr" x1="20" y1="176" x2="460" y2="176"/>
<text class="h" x="20" y="204">Fix: self.tricks = [] per dog</text>
<rect class="bxo" x="20" y="222" width="70" height="34" rx="5"/><text class="mono" x="55" y="244" text-anchor="middle">d</text>
<rect class="bxo" x="20" y="272" width="70" height="34" rx="5"/><text class="mono" x="55" y="294" text-anchor="middle">e</text>
<path class="lo" d="M90,239 H258" marker-end="url(#d075c)"/>
<path class="lo" d="M90,289 H258" marker-end="url(#d075c)"/>
<text class="s mono m" x="130" y="233">tricks</text>
<text class="s mono m" x="130" y="283">tricks</text>
<rect class="bx" x="260" y="222" width="200" height="34" rx="5"/><text class="s mono" x="272" y="244">['roll over']</text>
<rect class="bx" x="260" y="272" width="200" height="34" rx="5"/><text class="s mono" x="272" y="294">['play dead']</text>
</svg>
<figcaption>A list on the class is one shared object; making the list in __init__ gives each dog its own.</figcaption>
</figure>

- **Instance lookup wins:** "If the same attribute name occurs in both an instance and in a class, then attribute lookup prioritizes the instance." `w2.region = 'east'` → `w2.region` = 'east', `w1.region` = 'west'.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Class Warehouse has region = 'west'. Instance w1 is empty, so w1.region falls back to the class and gives 'west'. Instance w2 got w2.region = 'east', a new instance attribute that shadows the class one, so w2.region gives 'east'. The class still says 'west'."><title>Class Warehouse has region = 'west'. Instance w1 is empty, so w1.region falls back to the class and gives 'west'. Instance w2 got w2.region = 'east', a new instance attribute that shadows the class one, so w2.region gives 'east'. The class still says 'west'.</title><desc>Assigning w2.region adds a new attribute to w2 only; it hides the class value for w2 and leaves the class alone.</desc>
<defs><marker id="d075d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="140" y="20" width="200" height="56" rx="6"/>
<text class="mono ac" x="240" y="42" text-anchor="middle">class Warehouse</text>
<text class="s mono" x="240" y="64" text-anchor="middle">region = 'west'</text>
<rect class="bx" x="20" y="130" width="180" height="56" rx="6"/>
<text class="mono" x="110" y="152" text-anchor="middle">w1</text>
<text class="s m" x="110" y="174" text-anchor="middle">(no region)</text>
<rect class="bxo" x="280" y="130" width="180" height="56" rx="6"/>
<text class="mono" x="370" y="152" text-anchor="middle">w2</text>
<text class="s mono ok" x="370" y="174" text-anchor="middle">region = 'east'</text>
<path class="ln dash" d="M110,130 L190,78" marker-end="url(#d075d)"/>
<text class="s m" x="40" y="104">falls back</text>
<text class="s ok" x="350" y="104">found first:</text>
<text class="s ok" x="350" y="120">stops here</text>
<line class="gr" x1="20" y1="206" x2="460" y2="206"/>
<text class="s mono" x="20" y="228">w1.region → 'west'  (class)</text>
<text class="s mono" x="20" y="250">w2.region → 'east'  (instance)</text>
</svg>
<figcaption>Assigning w2.region adds a new attribute to w2 only; it hides the class value for w2 and leaves the class alone.</figcaption>
</figure>

### Source 2: Textbook of Python — location rule and the shadowing bug
**URL:** https://www.textbookofpython.com/chapter/classes-and-objects.html

- "Attributes set via `self` in `__init__` belong to the instance. Each object gets its own copy. Class attributes, defined directly in the class body, are shared by all instances."
- "When you access an attribute, Python looks at the instance first, then the class. If the instance does not have an attribute of that name, Python falls back to the class attribute."
- Class attributes are useful for constants: `Dog.species = 'Canine'`.
- **The shadowing bug:** `Dog.count = 0` (class attr) with `self.count += 1` in `__init__`. "Using `self.count += 1` would create an instance attribute that shadows the class attribute on that particular instance — a subtle bug that catches many beginners." Use `Dog.count` directly.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="self.count += 1 first reads count, finds 0 on the class, then writes 1 as a new attribute on the instance. After creating two dogs d and e with this code, Dog.count is 0, d.count is 1 and e.count is 1. With Dog.count += 1 instead, Dog.count is 2 and both d.count and e.count read 2 from the class."><title>self.count += 1 first reads count, finds 0 on the class, then writes 1 as a new attribute on the instance. After creating two dogs d and e with this code, Dog.count is 0, d.count is 1 and e.count is 1. With Dog.count += 1 instead, Dog.count is 2 and both d.count and e.count read 2 from the class.</title><desc>The += reads the class value but writes to the instance, so the class counter never moves; writing to Dog.count fixes it.</desc>
<defs><marker id="d075e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d075f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h mono" x="20" y="22">self.count += 1</text>
<rect class="bx" x="20" y="40" width="150" height="44" rx="6"/>
<text class="s mono" x="95" y="67" text-anchor="middle">Dog.count = 0</text>
<rect class="bx" x="205" y="44" width="70" height="36" rx="18"/>
<text class="s mono" x="240" y="67" text-anchor="middle">0 + 1</text>
<rect class="bxw" x="310" y="40" width="150" height="44" rx="6"/>
<text class="s mono" x="385" y="67" text-anchor="middle">d.count = 1</text>
<path class="ln" d="M170,62 H203" marker-end="url(#d075e)"/>
<path class="lw" d="M275,62 H308" marker-end="url(#d075f)"/>
<text class="s m" x="160" y="104">1 read (class)</text>
<text class="s wa" x="300" y="104">2 write (new on d)</text>
<line class="gr" x1="20" y1="124" x2="460" y2="124"/>
<text class="s m" x="20" y="148">after d = Dog(); e = Dog()</text>
<text class="s mono" x="245" y="176" text-anchor="middle">Dog.count</text>
<text class="s mono" x="335" y="176" text-anchor="middle">d.count</text>
<text class="s mono" x="420" y="176" text-anchor="middle">e.count</text>
<line class="gr" x1="20" y1="186" x2="460" y2="186"/>
<rect class="bxw" x="20" y="194" width="440" height="36" rx="4"/>
<text class="s mono" x="30" y="217">self.count += 1</text>
<text class="mono wa" x="245" y="218" text-anchor="middle">0</text><text class="mono" x="335" y="218" text-anchor="middle">1</text><text class="mono" x="420" y="218" text-anchor="middle">1</text>
<rect class="bxo" x="20" y="240" width="440" height="36" rx="4"/>
<text class="s mono" x="30" y="263">Dog.count += 1</text>
<text class="mono ok" x="245" y="264" text-anchor="middle">2</text><text class="mono" x="335" y="264" text-anchor="middle">2</text><text class="mono" x="420" y="264" text-anchor="middle">2</text>
</svg>
<figcaption>The += reads the class value but writes to the instance, so the class counter never moves; writing to Dog.count fixes it.</figcaption>
</figure>

### Source 3: python-course.eu — ownership model and lookup order
**URL:** https://python-course.eu/oop/class-instance-attributes.php

- "Class attributes are attributes which are owned by the class itself. They will be shared by all the instances of the class. Therefore they have the same value for every instance."
- Class attributes are defined outside all methods, usually below the class header. They can be accessed via an instance or via the class name.
- "Instance attributes take precedence over class attributes when accessed through an instance. If an instance attribute has the same name as a class attribute, the instance attribute will be used."

## The single fact

Ownership decides everything: instance attributes are per-object (`self.attr` in `__init__`), class attributes are per-class (in the class body) and shared. The visible value at `instance.attr` comes from the instance first, the class second — so an assignment on the instance shadows, it does not mutate the class. And a mutable class attribute (e.g. a list) is shared state that mutates across instances.

## Source list

1. `python-tutorial-attributes.md` — instance vs class variables, the `tricks` mutable bug, instance lookup wins
2. `textbookofpython-attributes.md` — the location rule, shadowing bug with `Dog.count`
3. `python-course-attributes.md` — ownership model, instance → class lookup order

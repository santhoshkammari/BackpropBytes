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
- **Instance lookup wins:** "If the same attribute name occurs in both an instance and in a class, then attribute lookup prioritizes the instance." `w2.region = 'east'` → `w2.region` = 'east', `w1.region` = 'west'.

### Source 2: Textbook of Python — location rule and the shadowing bug
**URL:** https://www.textbookofpython.com/chapter/classes-and-objects.html

- "Attributes set via `self` in `__init__` belong to the instance. Each object gets its own copy. Class attributes, defined directly in the class body, are shared by all instances."
- "When you access an attribute, Python looks at the instance first, then the class. If the instance does not have an attribute of that name, Python falls back to the class attribute."
- Class attributes are useful for constants: `Dog.species = 'Canine'`.
- **The shadowing bug:** `Dog.count = 0` (class attr) with `self.count += 1` in `__init__`. "Using `self.count += 1` would create an instance attribute that shadows the class attribute on that particular instance — a subtle bug that catches many beginners." Use `Dog.count` directly.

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

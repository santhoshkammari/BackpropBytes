# 062 — Metaclasses — The Nuclear Option

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A metaclass is a class that creates classes, per exactly the same logic that a class creates instances: `type` is the metaclass of every class (`type(Foo)` → `class 'type'`). Because `type` is itself an instance of itself (`type(type)` → `class 'type'`), a metaclass is defined by subclassing `type`, and it modifies class creation through the hooks `__prepare__` (build the namespace), `__new__` (create the class object), `__init__` (initialize it), and `__call__` (control instance creation). The justification is Django's `ModelBase` — a factory that manufactures model classes with fields, `_meta`, and managers — and the warning is that creation-time hooks propagate to subclasses, so a metaclass can do what a class decorator cannot.

---

## Deep reads

### Source 1: Real Python — `type` is the metaclass, custom `Meta` overrides `__new__`
**URL:** https://realpython.com/python-metaclasses/
**Author:** Real Python

- "Everything is an object. Classes are objects as well. As a result, a class must have a type." `type(Foo)` → `<class 'type'>`. "In general, the type of any new-style class is `type`."
- `Foo()` triggers `Foo.__call__()` — `type.__call__()` invokes `__new__()` and `__init__()`.
- Custom metaclass:
  ```python
  class Meta(type):
      def __new__(cls, name, bases, dct):
          x = super().__new__(cls, name, bases, dct)
          x.attr = 100
          return x
  ```
  "Since `type` is a metaclass, that makes `Meta` a metaclass as well."
- `class Foo(metaclass=Meta): pass` → `Foo.attr` → `100`. Any other class with `metaclass=Meta` inherits the behavior.

### Source 2: IBM Developer — the four metaclass hooks, camelCase→snake_case
**URL:** https://developer.ibm.com/tutorials/ba-metaprogramming-python/
**Author:** IBM Developer

- "`type` is itself a class, and it is its own type. It's a metaclass. A metaclass instantiates and defines behavior for a class just like a class instantiates and defines behavior for an instance."
- Custom metaclass: subclass `type`, then modify `__init__`, `__new__`, `__prepare__`, `__call__`: "These methods have information like base class, name of the class, attributes, and their values."
- The camelCase→snake_case example: `SnakeCaseMetaclass.__new__` converts attribute names in the class namespace and calls `type(...)` to create the class: `class SomeClass(metaclass=SnakeCaseMetaclass): camelCaseVar = 5` → `SomeClass.camel_case_var` → `5`.
- "You won't often see `__init__` being implemented in a metaclass because it's not that powerful — The class is already constructed before `__init__` is actually called."
- Using metaclasses: "domain restriction of values, implicit conversion of values to custom classes, enforcing different naming conventions and style guidelines, adding new attributes to a class. The main reason ... is to avoid the code repetition throughout the codebase."

### Source 3: Steelkiwi — step-by-step class creation, metaclass vs decorator
**URL:** https://steelkiwi.com/blog/how-does-types-of-metaclasses-workpython-world/
**Author:** Steelkiwi

- "A metaclass is a class that creates classes."
- The class creation pipeline: `__prepare__` builds the namespace, `__new__` creates the class object from the namespace, `__init__` initializes the class. The class body `exec`s into the namespace *before* the class is passed to a decorator.
- "A class can't be given a metaclass directly, that's why metaclasses are inherited from base classes." Classes created by metaclass A have metaclass A.
- Metaclass vs decorator: "a decorator runs on an already-created class, so it does not run when the class is subclassed. A metaclass's hooks run during creation, so every class created by that metaclass gets the modification."
- "The main use case for metaclasses is to modify a class at creation time... not at instance creation time." Wrapper: "Don't use metaclasses for something a class decorator can do."

## The single fact

A metaclass is `type`'s own tool for subclasses: `type` is the metaclass of every class, and subclassing it gives `__prepare__`, `__new__`, `__init__`, and `__call__` hooks that run *before* a class decorator fires and *for* every subclass, which is why Django's `ModelBase` builds model classes and why metaclasses earn the "nuclear option" label.

## Source list

1. `realpython-metaclasses.md` — `type` is the metaclass, custom `Meta(type)` with `__new__`
2. `ibm-metaprogramming.md` — the four metaclass hooks, the camelCase→snake_case example
3. `steelkiwi-metaclasses.md` — step-by-step class creation, metaclass vs decorator, subclass propagation
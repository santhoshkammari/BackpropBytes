# 058 — @property, @classmethod, @staticmethod

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Beyond the plain instance method (self, one object), Python has three decorators that shape class methods: `@classmethod` receives the class (`cls`) and is used for alternative constructors and class-level state; `@staticmethod` receives neither `self` nor `cls` and is a namespaced utility; `@property` turns a method into an attribute — a computed value that is always up to date, or a validated read-only / read-write attribute.

---

## Deep reads

### Source 1: Real Python — instance, class, and static methods demystified
**URL:** https://realpython.com/instance-class-and-static-methods-demystified/

- "Instance methods use a `self` parameter pointing to an instance of the class. They can access and modify instance state."
- "Class methods use a `cls` parameter pointing to the class itself. They can modify class-level state through `cls`, but they can't modify individual instance state."
- "Static methods don't take `self` or `cls` parameters. They can't modify instance or class state directly."
- Comparison table:
  | Type | Decorator | Parameter | Instance Access | Class Access | Use Case |
  |---|---|---|---|---|---|
  | Instance | None | `self` | ✅ | ✅ | Operations on individual instances. |
  | Class | `@classmethod` | `cls` | ❌ | ✅ | Factory methods, alternative constructors, or any method that deals with class-level data. |
  | Static | `@staticmethod` | None | ❌ | ❌ | Utility methods that don't need instance or class data. |
- Class methods as alternative constructors: "Python only allows one `__init__()` method per class, but it's possible to add as many alternative constructors as necessary by using class methods."
- "Flagging a method as a static method is a hint that a method won't modify class or instance state. This restriction is also enforced by the Python runtime."
- Testing benefit: static methods "can help prevent accidental modifications... You don't have to worry about setting up a complete class instance before you can test the static method."

### Source 2: Real Python — `@property`: managed attributes
**URL:** https://realpython.com/python-property/

- "A property in Python is a tool for creating managed attributes in classes. The `@property` decorator allows you to define getter, setter, and deleter methods for attributes."
- "You use properties when you need controlled access or want to encapsulate logic without changing the API."
- "The `@property` decorator must decorate the getter method. The docstring must go in the getter method. The setter and deleter methods must be decorated with the name of the getter method plus `.setter` and `.deleter`, respectively."
- **Computed attributes:** "If you need an attribute that builds its value dynamically whenever you access it, then using a property can be a great choice."
- "You don't need to use a pair of parentheses for calling `.radius()` as a method. Instead, you can access `.radius` as you would access a regular attribute."
- Read-only: assigning to `area` fails: `AttributeError: property 'area' of 'Rectangle' object has no setter`.
- "You should avoid `@property` when direct access is sufficient or performance is critical."

### Source 3: Elephantoo — the four-kind decision table
**URL:** https://elephantoo.com/courses/python/properties

- "A regular method receives the instance (`self`)." Use for anything that reads or changes one object.
- **`@property`: computed attributes.** "The `@property` decorator turns a method into a read-only attribute that is computed each time it's accessed." `r.area, r.is_square` — no parentheses; always up to date. Assigning to it fails with `AttributeError: property 'area' of 'Rectangle' object has no setter`.
- **Class methods: alternative constructors.** "Their most common job is providing alternative constructors — other ways to create an object." The `Person.from_string` example: "Using `cls(...)` instead of the hard-coded class name means subclasses get instances of the right type." `dict.fromkeys()`, `datetime.fromisoformat()`, `int.from_bytes()` are built-in examples. "Class methods can also manage class-level state, such as a registry or counter."
- **Static methods.** "It's a plain function that lives inside the class because it belongs there logically." The `Password.is_strong()` example. "If a static method doesn't really belong to the class, a module-level function is just as good — Python doesn't force everything into classes."
- **Decision table:**
  | Kind | First argument | Use it for |
  |---|---|---|
  | instance method | `self` (the object) | anything that reads or changes one object |
  | `@classmethod` | `cls` (the class) | alternative constructors, class-wide state |
  | `@staticmethod` | none | helpers related to the class |
  | `@property` | `self` | computed values and validated attributes |

## The single fact

The decorator decides the first argument and therefore the job: `@classmethod` gives `cls` (class-level data, alternative constructors), `@staticmethod` gives neither (namespaced utility), `@property` gives `self` but disguises the method as an attribute (computed value, validation). The rule of thumb remains: `@property` is the Cleanest path only when the value must be derived and kept in sync — otherwise a plain instance attribute.

## Source list

1. `realpython-methods.md` — class methods (alternative constructors, class-level state) and static methods (namespaced utilities)
2. `realpython-property.md` — `@property`: managed attributes, computed values, validation
3. `elephantoo-methods.md` — the four-kind decision table with concrete examples

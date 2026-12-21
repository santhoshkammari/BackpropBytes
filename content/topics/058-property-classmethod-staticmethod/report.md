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

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="For the call obj.m(1): a plain method runs m(obj, 1), a classmethod runs m(type(obj), 1), a staticmethod runs m(1)."><title>For the call obj.m(1): a plain method runs m(obj, 1), a classmethod runs m(type(obj), 1), a staticmethod runs m(1).</title><desc>The decorator decides what Python slips in as the first argument: the object, the class, or nothing.</desc>
<defs><marker id="d086aam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d086am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What m gets when you call obj.m(1)</text>
<text class="s m" x="20" y="48">decorator</text>
<text class="s m" x="250" y="48">Python calls</text>
<rect class="bx" x="20" y="58" width="180" height="46" rx="5"/>
<text class="mono" x="110" y="85.2" text-anchor="middle">plain method</text>
<path class="la" d="M200,81 H248" marker-end="url(#d086aam)"/>
<rect class="bxa" x="250" y="58" width="210" height="46" rx="5"/>
<text class="mono" x="355" y="77.2" text-anchor="middle">m(obj, 1)</text>
<text class="s m" x="355" y="93.6" text-anchor="middle">self = the object</text>
<rect class="bx" x="20" y="116" width="180" height="46" rx="5"/>
<text class="mono" x="110" y="143.2" text-anchor="middle">@classmethod</text>
<path class="la" d="M200,139 H248" marker-end="url(#d086aam)"/>
<rect class="bxa" x="250" y="116" width="210" height="46" rx="5"/>
<text class="mono" x="355" y="135.2" text-anchor="middle">m(type(obj), 1)</text>
<text class="s m" x="355" y="151.6" text-anchor="middle">cls = the class</text>
<rect class="bx" x="20" y="174" width="180" height="46" rx="5"/>
<text class="mono" x="110" y="201.2" text-anchor="middle">@staticmethod</text>
<path class="ln" d="M200,197 H248" marker-end="url(#d086am)"/>
<rect class="bx" x="250" y="174" width="210" height="46" rx="5"/>
<text class="mono" x="355" y="193.2" text-anchor="middle">m(1)</text>
<text class="s m" x="355" y="209.6" text-anchor="middle">nothing added</text>
</svg>
<figcaption>The decorator decides what Python slips in as the first argument: the object, the class, or nothing.</figcaption>
</figure>

### Source 2: Real Python — `@property`: managed attributes
**URL:** https://realpython.com/python-property/

- "A property in Python is a tool for creating managed attributes in classes. The `@property` decorator allows you to define getter, setter, and deleter methods for attributes."
- "You use properties when you need controlled access or want to encapsulate logic without changing the API."
- "The `@property` decorator must decorate the getter method. The docstring must go in the getter method. The setter and deleter methods must be decorated with the name of the getter method plus `.setter` and `.deleter`, respectively."
- **Computed attributes:** "If you need an attribute that builds its value dynamically whenever you access it, then using a property can be a great choice."
- "You don't need to use a pair of parentheses for calling `.radius()` as a method. Instead, you can access `.radius` as you would access a regular attribute."
- Read-only: assigning to `area` fails: `AttributeError: property 'area' of 'Rectangle' object has no setter`.
- "You should avoid `@property` when direct access is sufficient or performance is critical."

<figure class="dg">
<svg viewBox="0 0 480 206" role="img" aria-label="Reading r.area runs the getter, which computes width times height and returns a fresh value. Assigning r.area = 9 finds no setter and raises AttributeError."><title>Reading r.area runs the getter, which computes width times height and returns a fresh value. Assigning r.area = 9 finds no setter and raises AttributeError.</title><desc>A read of r.area quietly runs a method; a write fails because only a getter was defined.</desc>
<defs><marker id="d086bam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d086bwm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">@property: a read runs code</text>
<rect class="bx" x="20" y="44" width="110" height="40" rx="5"/>
<text class="mono s" x="75" y="67.6" text-anchor="middle">r.area</text>
<path class="la" d="M130,64 H148" marker-end="url(#d086bam)"/>
<rect class="bxa" x="150" y="44" width="176" height="40" rx="5"/>
<text class="s" x="238" y="67.6" text-anchor="middle">getter: width × height</text>
<path class="la" d="M326,64 H350" marker-end="url(#d086bam)"/>
<rect class="bxo" x="352" y="44" width="118" height="40" rx="5"/>
<text class="s" x="411" y="67.6" text-anchor="middle">fresh value</text>
<rect class="bx" x="20" y="114" width="110" height="40" rx="5"/>
<text class="mono s" x="75" y="137.6" text-anchor="middle">r.area = 9</text>
<path class="lw" d="M130,134 H148" marker-end="url(#d086bwm)"/>
<rect class="bxw" x="150" y="114" width="176" height="40" rx="5"/>
<text class="s" x="238" y="137.6" text-anchor="middle">no setter defined</text>
<path class="lw" d="M326,134 H350" marker-end="url(#d086bwm)"/>
<rect class="bxw" x="352" y="114" width="118" height="40" rx="5"/>
<text class="s" x="411" y="137.6" text-anchor="middle">AttributeError</text>
<text class="s m" x="20" y="186">no parentheses: r.area, not r.area()</text>
</svg>
<figcaption>A read of r.area quietly runs a method; a write fails because only a getter was defined.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Person.from_string returns a Person because cls is Person. Student.from_string returns a Student because cls is Student. If the method body hard-codes Person(...), Student.from_string wrongly returns a Person."><title>Person.from_string returns a Person because cls is Person. Student.from_string returns a Student because cls is Student. If the method body hard-codes Person(...), Student.from_string wrongly returns a Person.</title><desc>Because the body calls cls(...), a subclass that calls the same alternative constructor gets an object of its own type.</desc>
<defs><marker id="d086cam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d086cwm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">cls(...) follows the class you call on</text>
<text class="s mono m" x="20" y="44">class Student(Person): ...</text>
<rect class="bx" x="20" y="56" width="200" height="46" rx="5"/>
<text class="mono s" x="120" y="82.6" text-anchor="middle">Person.from_string(s)</text>
<path class="la" d="M220,79 H258" marker-end="url(#d086cam)"/>
<rect class="bxo" x="260" y="56" width="200" height="46" rx="5"/>
<text class="mono s" x="360" y="74.6" text-anchor="middle">cls = Person</text>
<text class="s ok" x="360" y="90.6" text-anchor="middle">returns a Person</text>
<rect class="bx" x="20" y="116" width="200" height="46" rx="5"/>
<text class="mono s" x="120" y="142.6" text-anchor="middle">Student.from_string(s)</text>
<path class="la" d="M220,139 H258" marker-end="url(#d086cam)"/>
<rect class="bxo" x="260" y="116" width="200" height="46" rx="5"/>
<text class="mono s" x="360" y="134.6" text-anchor="middle">cls = Student</text>
<text class="s ok" x="360" y="150.6" text-anchor="middle">returns a Student</text>
<text class="s wa" x="20" y="194">if the body says Person(...), not cls(...):</text>
<rect class="bx" x="20" y="202" width="200" height="46" rx="5"/>
<text class="mono s" x="120" y="228.6" text-anchor="middle">Student.from_string(s)</text>
<path class="lw" d="M220,225 H258" marker-end="url(#d086cwm)"/>
<rect class="bxw" x="260" y="202" width="200" height="46" rx="5"/>
<text class="s wa" x="360" y="220.6" text-anchor="middle">returns a Person</text>
<text class="s m" x="360" y="236.6" text-anchor="middle">wrong type</text>
</svg>
<figcaption>Because the body calls cls(...), a subclass that calls the same alternative constructor gets an object of its own type.</figcaption>
</figure>

## The single fact

The decorator decides the first argument and therefore the job: `@classmethod` gives `cls` (class-level data, alternative constructors), `@staticmethod` gives neither (namespaced utility), `@property` gives `self` but disguises the method as an attribute (computed value, validation). The rule of thumb remains: `@property` is the Cleanest path only when the value must be derived and kept in sync — otherwise a plain instance attribute.

## Source list

1. `realpython-methods.md` — class methods (alternative constructors, class-level state) and static methods (namespaced utilities)
2. `realpython-property.md` — `@property`: managed attributes, computed values, validation
3. `elephantoo-methods.md` — the four-kind decision table with concrete examples

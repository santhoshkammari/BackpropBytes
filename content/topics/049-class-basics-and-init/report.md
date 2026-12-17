# 049 — Class basics and __init__

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A class's basics: `__init__` is the constructor's initializer, run automatically on instantiation. The instantiation process has two steps: `__new__` creates the empty object, and `__init__` initializes it. `self` holds the new instance. Instance attributes belong to the instance; class attributes are shared by all instances.

---

## Deep reads

### Source 1: Python official tutorial — `__init__`, instance vs class attributes
**URL:** https://docs.python.org/3/tutorial/classes.html

- "Classes provide a means of bundling data and functionality together. Creating a new class creates a new type of object."
- Class instantiation uses function notation: `x = MyClass()` — "Just pretend that the class object is a parameterless function that returns a new instance of the class."
- "Many classes like to create objects with instances customized to a specific initial state. Therefore a class may define a special method named `__init__()`. When a class defines an `__init__()` method, class instantiation automatically invokes `__init__()` for the newly created class instance."
- "Arguments given to the class instantiation operator are passed on to `__init__()`." The `Complex` example: `x = Complex(3.0, -4.5)` → `x.r, x.i = (3.0, -4.5)`.
- **Instance attributes:** "Data attributes correspond to 'instance variables'... Data attributes need not be declared; like local variables, they spring into existence when they are first assigned to."
- **Method objects:** "A method is a function that 'belongs to' an object. `x.f` is a method object, not a function object."
- **Instance vs class:** "instance variables are for data unique to each instance and class variables are for attributes and methods shared by all instances." `Dog.kind = 'canine'` (class) vs `Dog(name)` → `self.name` (instance).

### Source 2: Real Python — the two-step instantiation process
**URL:** https://realpython.com/python-class-constructor/

- Python's instantiation process "runs through two separate steps":
  1. Create a new instance of the target class (via `.__new__()`).
  2. Initialize the new instance with an appropriate initial state (via `.__init__()`).
- `.__new__()` creates and returns a new empty object. Then `.__init__()` takes the resulting object along with the class constructor's arguments.
- "`__init__()` takes the new object as its first argument, `self`. Then it sets any required instance attribute to a valid state using the arguments that the class constructor passed to it."
- "Without counting `self`, the arguments to `.__init__()` are the same ones that you passed in the call to the class constructor. So, in a way, the `.__init__()` signature defines the signature of the class constructor."
- Example: `Rectangle(21, 42)` → `rectangle.width` = 21, `rectangle.height` = 42.

### Source 3: Princeton introCS — the four steps of object creation
**URL:** https://introcs.cs.princeton.edu/python/32class/

- "A data type is a set of values and a set of operations defined on those values. In Python, instance variables implement the values."
- "`__init__()` is a special method that defines and initializes the instance variables." The default construction process "creates a new object of the specified type, calls the `__init__()` method to define and initialize the instance variables, and returns a reference to the new object."
- **The four steps of object creation** (memory diagram):
  1. Python creates the object and calls `__init__()`, with `self` referencing the new object and the other parameters set to their values.
  2. The constructor defines and initializes the instance variables within the object.
  3. After the constructor finishes, Python automatically returns the `self` reference to the client.
  4. The client assigns that reference to the variable.
- "The parameter variables `x0`, `y0`, and `q0` go out of scope when `__init__()` is finished, but the objects they reference are still accessible via the new object's instance variables."

## The single fact

The class constructor is two calls working together: `__new__` creates the empty instance, `__init__` initializes it. `self` is the new instance. The `__init__` signature is the constructor signature. Instance attributes live on the instance; class attributes are shared by all instances — instance lookup wins over class lookup.

## Source list

1. `python-tutorial-init.md` — `__init__` for initial state, instance vs class attributes, method objects
2. `realpython-init.md` — the two-step `__new__`/`__init__` instantiation process
3. `princeton-objects.md` — the four steps of object creation (memory diagram)

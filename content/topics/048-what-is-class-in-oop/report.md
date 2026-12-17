# 048 — What is Class in OOP

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A class is a **blueprint** (form template), a **factory** for creating objects, and a **type**. In Python, the three words — class, type, and data type — mean the same thing. Instantiation creates an instance from the class in three steps: the class object creates the instance, `__init__` runs with `self`, and the name binds to the new object.

---

## Deep reads

### Source 1: Invent with Python — blueprint, type == class == data type
**URL:** https://inventwithpython.com/beyond/chapter15.html

- "OOP is a programming language feature that allows you to group variables and functions together into new data types, called classes, from which you can create objects."
- "In Python, class, type, and data type have the same meaning. Like a paper or electronic form, a class is a blueprint for Python objects (also called instances)." The class = blank form, instance = filled-out form.
- Spreadsheet analogy: column headers = class, individual rows = instances.
- "What goes into the class depends on what the program needs to do." The `Car` example: a car-dealership class needs `milesPerGallon`, a video game needs `explodeWithLargeFireball`.
- "Creating a class creates a new type of object. Using a `class` statement to define a class is similar to `def` statements that define new functions."
- `type()` on an object returns the class object (also called a "type object").

### Source 2: Think Python — class object as factory, instantiation
**URL:** https://greenteapress.com/thinkpython2/html/thinkpython2016.html

- "A programmer-defined type is also called a class."
- "Defining a class named Point creates a class object. The class object is like a factory for creating objects."
- "To create a Point, you call Point as if it were a function. Creating a new object is called instantiation, and the object is an instance of the class."
- "Every object is an instance of some class, so 'object' and 'instance' are interchangeable. But in this chapter I use 'instance' to indicate that I am talking about a programmer-defined type."
- Glossary: `class`: a programmer-defined type; `class object`: an object that contains information about a programmer-defined type; `instance`: an object that belongs to a class; `instantiate`: to create a new object; `attribute`: one of the named values associated with an object.

### Source 3: Object-Oriented Python textbook — class == type, three instantiation steps
**URL:** https://object-oriented-python.github.io/3_objects.html

- "A type or class is an abstraction defined by a set of possible values, and a set of operators valid for objects of that type." Every object in Python has a type.
- "'class' is essentially synonymous with 'type', so 'what is the class of `foo`' is the same as saying 'what is the type of `foo`'." In code, `type` determines the type of an object, while `class` defines new types.
- **The three steps of instantiation:**
  1. Python creates an object of type `Polynomial`.
  2. The `__init__()` special method is called, the new `Polynomial` object passed as `self`, the arguments passed as the rest of the parameters.
  3. The name in the surrounding scope is associated with the `Polynomial`.
- Glossary: `instance: an object of a particular class`, `instantiate: to create an instance of a class by calling its constructor`, `method: a function defined within a class`, `encapsulation: the bundling up of attributes and methods into an object which can be dealt with as a single unit`.

## The single fact

A class in Python is a **type** — the three words are synonyms. It is simultaneously a blueprint (the form template), a factory (the class object that creates instances), and an abstraction (possible values + operators). Instantiation is the three-step call: create object → constructor with `self` → bind to a name.

## Source list

1. `inventwithpython-blueprint.md` — the blueprint/form analogy, type == class == data type
2. `thinkpython-class-object.md` — the class object as factory, instantiation, glossary
3. `oop-textbook-classes.md` — class == type, three instantiation steps, glossary

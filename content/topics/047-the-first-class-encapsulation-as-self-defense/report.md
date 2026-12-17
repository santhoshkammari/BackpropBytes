# 047 — The First Class — Encapsulation as Self-Defense

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Encapsulation is the class's self-defense: bundle data and functionality, hide the internal representation, protect invariants through conventions (`_`), name mangling (`__`), and properties. In Python, data hiding is **convention, not enforcement** — "consenting adults" — so the class must actively defend itself.

---

## Deep reads

### Source 1: Python Tutorial — private attributes, name mangling, properties
**URL:** https://www.pythontutorial.net/python-oop/python-private-attributes/

- "Encapsulation is one of the four fundamental concepts in OOP. It describes the idea of restricting access to methods and attributes in a class."
- The `Counter` example: without privacy, `counter.current = -999` breaks the invariant. `counter.value()` returns -999.
- "Python doesn't have a concept of private attributes. All attributes are accessible from the outside of a class."
- **Convention:** `self._current = 0` — "this means that the _attribute should not be manipulated and may have a breaking change."
- **Name mangling:** Python changes `__attribute` to `_ClassName__attribute` automatically. "You cannot access the `__attribute` directly from the outside of a class." `instance._class__attribute` still works (impolite).
- A property with only a getter makes a read-only attribute (`AttributeError: can't set attribute`).

### Source 2: Python official tutorial — bundling, consenting adults, data hiding
**URL:** https://docs.python.org/3/tutorial/classes.html

- "Classes provide a means of bundling data and functionality together. Creating a new class creates a new type of object, allowing new instances of that type to be made."
- "Data attributes may be referenced by methods as well as by ordinary users ('clients') of an object. In other words, classes are not usable to implement pure abstract data types. In fact, nothing in Python makes it possible to enforce data hiding — it is all based upon convention."
- "Clients should use data attributes with care — clients may mess up invariants maintained by the methods by stamping on their data attributes."
- "There is no shorthand for referencing data attributes (or other methods!) from within methods."
- `self`: "is nothing more than a convention: the name `self` has absolutely no special meaning to Python."
- Instance attribute lookup wins over class attribute lookup for the same name.

### Source 3: MIT 6.100L — objects as data abstraction
**URL:** https://ocw.mit.edu/courses/6-100l-introduction-to-cs-and-programming-using-python-fall-2022/mit6_100l_f22_lec17.pdf

- "Objects are a data abstraction that captures (1) an internal representation through data attributes, and (2) an interface for interacting with the object through methods. Defines behaviors but hides implementation."
- **Internal representation:** "How are lists represented internally? Does not matter for so much for us as users (private representation)."
- **Interface:** `L[i], L[i:j], +, len(), min(), max(), del(L[i]), L.append(), L.extend(), L.count(), L.index(), L.insert(), L.pop(), L.remove(), L.reverse(), L.sort()` — this is the contract.
- "Internal representation should be private. Correct behavior may be compromised if you manipulate internal representation directly."
- Methods: "a function that works only with this class. Python always passes the object as the first argument. Convention is to use self."

## The single fact

The first class is a contract: the class provides the interface, and protects the internal representation, because correct behavior depends on it. Python's default is openness ("consenting adults"), so self-defense is the active tool set: `_` for convention, `__` for name mangling, property for controlled access.

## Source list

1. `pythontutorial-encapsulation.md` — private attributes, name mangling, properties
2. `python-tutorial-classes.md` — bundling data and functionality, the consenting adults policy
3. `mit-lecture-objects.md` — internal representation private, interface as contract

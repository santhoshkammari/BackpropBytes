# 052 — Name mangling and privacy

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Name mangling is not privacy — it is mechanism. `__foo` in class `C` is textually replaced by `_C__foo` at compile time. The purpose: subclass dispatch. When a subclass overrides a method with the same `__` name, the names don't collide. Real access control does not exist in Python: `C._C__foo` is still reachable.

---

## Deep reads

### Source 1: Python official tutorial — mangling rule, the subclass example
**URL:** https://docs.python.org/3/tutorial/classes.html

- "Private instance variables that cannot be accessed except from inside an object don't exist in Python."
- **Convention:** "a name prefixed with an underscore (e.g. `_spam`) should be treated as a non-public part of the API."
- **Mangling rule:** "Any identifier of the form `__spam` (at least two leading underscores, at most one trailing underscore) is textually replaced with `_classname__spam`, where `classname` is the current class name with leading underscore(s) stripped."
- "This mangling is done without regard to the syntactic position of the identifier, as long as it occurs within the definition of a class."
- **Purpose — the subclass example:** `Mapping.__update` is replaced with `_Mapping__update` inside `Mapping`; `MappingSubclass.__update` becomes `_MappingSubclass__update`. The two never collide. "The above example would work even if `MappingSubclass` were to introduce a `__update` identifier."
- **Limits:** "Note that the mangling rules are designed mostly to avoid accidents; it still is possible to access or modify a variable that is considered private. This can even be useful in special circumstances, such as in the debugger."
- `exec()`/`eval` and `get/attr`/`delattr` do not consider the classname.

### Source 2: Python official reference — the formal transformation rule
**URL:** https://docs.python.org/3/reference/expressions.html

- "When an identifier that textually occurs in a class definition begins with two or more underscore characters and does not end in two or more underscores, it is considered a private name of that class."
- "Private names are transformed to a longer form before code is generated for them." Truncation may happen for names > 255 characters.
- "The class name, with leading underscores removed and a single leading underscore inserted, is inserted in front of the identifier." E.g. `__spam` in class `Foo` → `_Foo__spam`.
- Only variable/attribute names are mangled. Nested function/class `__name__` attributes, `import __spam`, and `from spam import __f` are NOT mangled.

### Source 3: Stack Overflow — the practical philosophy
**URL:** https://stackoverflow.com/questions/1301346/what-is-the-meaning-of-single-and-double-underscore-before-an-object-name

- **Single underscore:** "weak 'internal use' indicator. E.g. from M import * does not import objects whose name starts with an underscore. Privacy is not enforced in any way."
- **Double underscore (name mangling):** "without having to worry about instance variables defined by derived classes."
- "There is no access control in Python. You can access all attributes of a class, and that includes mangled names (as `_class__variable`)."
- David Goodger: "But try to avoid the `__private` form. I never use it. Trust me. If you use it, you WILL regret it later." Python: "we're all consenting adults here."
- Example: `mc.__superprivate` → AttributeError; `mc._MyClass__superprivate` → 'Hello'.

## The single fact

Name mangling is textual and compile-time: `__foo` → `_C__foo` inside a class definition. Its purpose is avoiding name clashes between a class and its subclasses, and Python has no real access control — `C._C__foo` is always reachable. `_` is the convention; `__` is the mechanism.

## Source list

1. `python-tutorial-mangling.md` — mangling rule, the `Mapping`/`MappingSubclass` example, debugger caveat
2. `python-reference-mangling.md` — the formal transformation rule, which identifiers are mangled
3. `stackoverflow-double-underscore.md` — `__` is not access control, "consenting adults", `_` is the convention

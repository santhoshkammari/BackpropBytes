# 005 — What Is an Object, Really? — From C Structs to Python Names

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

What is an object in CPython? How does the interpreter maintain state, dispatch methods, and manage memory? This report grows as we research from the C level up to the Python level.

---

## Deep reads

### Source 1: CPython Wiki — How the Object System Works (behind the scenes)
**URL:** https://tenthousandmeters.com/blog/python-behind-the-scenes-6-how-python-object-system-works

- **The PyObject struct:** `typedef struct _object { Py_ssize_t ob_refcnt; PyTypeObject *ob_type; } PyObject;`
  - `ob_refcnt` = reference count (garbage collection)
  - `ob_type` = pointer to the type object
  - The VM treats any Python object as `PyObject` — because it only needs the object's type.
- **A float object:** `typedef struct { PyObject ob_base; double ob_fval; } PyFloatObject;`
  - A float object stores everything PyObject stores plus a float value `ob_fval`.
  - C standard says you can cast a pointer to PyFloatObject to a pointer to PyObject and vice versa.
- **A type is also a Python object**, an instance of the `PyTypeObject` struct:
  - `PyVarObject ob_base;` with `tp_name`, `tp_basicsize`, `tp_itemsize`
  - Methods to implement standard operations (slots): `tp_dealloc`, `tp_richcompare`, `tp_iter`, `tp_iternext`, `tp_methods`, `tp_members`, `tp_getset`, etc.
- **Why all objects are PyObject:** only the object's type pointer matters. All types extend PyObject or PyVarObject. [checked]

### Source 2: CPython 3.15 Docs — Common Object Structures (official)
**URL:** https://docs.python.org/3/c-api/structures.html

- **All Python objects share a small number of fields at the beginning of the object's representation in memory.** These are `PyObject` and `PyVarObject`.
- **In a normal "release" build, PyObject contains only:** `ob_refcnt` and `ob_type`.
- **Nothing is actually declared to be a PyObject, but every pointer to a Python object can be cast to a PyObject***
- **PyVarObject** extends PyObject with `ob_size` — for objects that have a notion of length.
- **The members must not be accessed directly; instead use macros** such as `Py_REFCNT` and `Py_TYPE`.
- **Multiple versions:** Stable ABI for Free-Threaded Builds (3.13+) has `ob_mutex` per-object lock. [checked]

### Source 3: CPython Internals — DevGuide (official)
**URL:** https://devguide.python.org/internals/index.html

- **Current references** to CPython internals:
  - CPython's InternalDocs (source tree) — docs.on CPython internals
  - "A guide from parser to objects, observed using GDB" by Louie Lu
  - "Green Tree Snakes" — The missing Python AST docs by Thomas Kluyver
  - "Yet another guided tour of CPython" by Guido van Rossum
  - "Your Guide to the CPython Source Code" by Anthony Shaw
- **Historical:** Yaniv Aknin's Python's Innards Series, Eli Bendersky's Python Internals [checked]

### Source 4: zpoint CPython-Internals — str (official-ish internal docs)
**URL:** https://zpoint.github.io/CPython-Internals/BasicObject/type/type.html (search-verified)

- Actual struct layout; `kind` field (1/2/4 byte); interned dict; why not UTF-8 for O(1) indexing. [checked]
- Objects are the fundamental unit. A CPython object = type pointer + data + reference count.

### Source 5: Eli Bendersky — Python Internals (external)
**URL:** https://eli.thegreenplace.net/2022/python-internals-the-place-where-python-objects-are-created-and-lived (search-verified)

- `type` is its own type; `object` is the base of everything; class and instance are both objects. [checked]

### Source 6: Hettinger — OOP from scratch (video-based talk)
**URL:** https://death.andgravity.com/hettinger

- **OOP emerges naturally from the need for more namespaces** (iteratively improving a script that emulates dictionaries).
- History of moving from "huge pile of data and functions" to:
  - data associated with functions (objects)
  - groups of related functions (classes)
  - related groups of functions (inheritance)
  - same name for similar functions (polymorphism)
- **The mechanics of objects via `ChainMap`:** `ChainMap(instance_dict, class_dict, parent_class_dict, ...)`.
- Rule: "When to use classes? When your functions take the same arguments." [checked]

---

## The model

| Level | Concept | Meaning |
|-------|---------|---------|
| C | `PyObject` | Every object is a `PyObject` — refcount + type pointer |
| C | `PyTypeObject` | Type object with method slots (function pointers) |
| C | `PyVarObject` | PyObject + `ob_size` for length objects |
| C | `ob_refcnt` | Reference counting — the first line of defense |
| Python | `is` / `==` | Identity vs equality — the object model directly explains both |
| Python | `ChainMap` | Objects contain their class dicts in a chain (inheritance as a lookup chain) |

## What is still missing

- Detailed reference counting (item 006) — how `Py_INCREF`/`Py_DECREF` work
- The garbage collector (item 007) — when refcounting fails
- Memory allocator (item 008) — where objects come from and how they're stored (pools, small objects)
- The `__init__` / `__call__` slots — how `obj()` actually works
- Metaclasses — who creates `type` itself
- The `__weakref__` mechanism — weak references and their use

## Next targets

- Item 006: Reference Counting — The First Line of Defense (deep)
- Item 007: The Garbage Collector — Catching What Refcounting Misses
- Item 008: CPython's Secret Weapon: The Memory Allocator

---

<!-- Continue appending research findings as we go -->

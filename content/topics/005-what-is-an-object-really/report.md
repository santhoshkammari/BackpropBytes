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

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="A float object in memory: ob_refcnt, ob_type and ob_fval 3.14 side by side. The first two fields are the PyObject header; all three are the PyFloatObject. ob_type points to the float type object, which holds tp_name, tp_basicsize and slot functions like tp_dealloc and tp_richcompare."><title>A float object in memory: ob_refcnt, ob_type and ob_fval 3.14 side by side. The first two fields are the PyObject header; all three are the PyFloatObject. ob_type points to the float type object, which holds tp_name, tp_basicsize and slot functions like tp_dealloc and tp_richcompare.</title><desc>Every object starts with the same two-field header; the type pointer leads to a type object full of function slots.</desc>
<defs><marker id="d006a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">x = 3.14 in memory</text>
<rect class="bxa" x="60" y="54" width="170" height="34"/><text class="s mono" x="70" y="76">ob_refcnt</text>
<rect class="bxa" x="60" y="88" width="170" height="34"/><text class="s mono" x="70" y="110">ob_type</text><circle class="fa" cx="206" cy="105" r="4"/>
<rect class="bxo" x="60" y="122" width="170" height="34"/><text class="s mono" x="70" y="144">ob_fval = 3.14</text>
<path class="la" d="M54,56 h-6 V120 h6"/>
<text class="s ac" x="40" y="88" text-anchor="middle" transform="rotate(-90 40 88)">PyObject</text>
<path class="ln" d="M30,56 h-6 V154 h6"/>
<text class="s m" x="16" y="105" text-anchor="middle" transform="rotate(-90 16 105)">PyFloatObject</text>
<text class="s m" x="60" y="180">64-bit: 3 × 8 = 24 bytes</text>
<path class="la" d="M210,105 H288" marker-end="url(#d006a)"/>
<rect class="bx" x="290" y="40" width="170" height="184" rx="5"/>
<text class="h" x="375" y="62" text-anchor="middle">type: float</text>
<line class="gr" x1="290" y1="72" x2="460" y2="72"/>
<text class="s mono" x="302" y="92">ob_base</text>
<text class="s mono" x="302" y="112">tp_name 'float'</text>
<text class="s mono" x="302" y="132">tp_basicsize</text>
<text class="s mono" x="302" y="152">tp_dealloc</text>
<text class="s mono" x="302" y="172">tp_richcompare</text>
<text class="s mono" x="302" y="192">tp_methods</text>
<text class="s m" x="302" y="212">… more slots</text>
<line class="gr" x1="20" y1="240" x2="460" y2="240"/>
<text class="s m" x="20" y="262">The VM holds every object as PyObject* and</text>
<text class="s m" x="20" y="282">reads ob_type to learn what it can do.</text>
</svg>
<figcaption>Every object starts with the same two-field header; the type pointer leads to a type object full of function slots.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 288" role="img" aria-label="The object 3.14 has type float. float has type type. type has type type, itself. Both float and type have object as their base class. Classes and instances are all objects."><title>The object 3.14 has type float. float has type type. type has type type, itself. Both float and type have object as their base class. Classes and instances are all objects.</title><desc>Instances point to their class, classes point to type, type points to itself, and every class inherits from object.</desc>
<defs><marker id="d006b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d006c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="30" y="190" width="100" height="36" rx="5"/><text class="mono" x="80" y="213" text-anchor="middle">3.14</text>
<rect class="bxa" x="190" y="190" width="100" height="36" rx="5"/><text class="mono" x="240" y="213" text-anchor="middle">float</text>
<rect class="bxa" x="350" y="190" width="100" height="36" rx="5"/><text class="mono" x="400" y="213" text-anchor="middle">type</text>
<rect class="bxo" x="270" y="40" width="100" height="36" rx="5"/><text class="mono" x="320" y="63" text-anchor="middle">object</text>
<path class="la" d="M130,208 H188" marker-end="url(#d006b)"/>
<path class="la" d="M290,208 H348" marker-end="url(#d006b)"/>
<path class="la" d="M425,226 C425,260 375,260 375,229" marker-end="url(#d006b)"/>
<path class="ln dash" d="M240,190 L300,78" marker-end="url(#d006c)"/>
<path class="ln dash" d="M400,190 L340,78" marker-end="url(#d006c)"/>
<text class="s ac" x="159" y="200" text-anchor="middle">type</text>
<text class="s ac" x="319" y="200" text-anchor="middle">type</text>
<text class="s ac" x="400" y="280" text-anchor="middle">type</text>
<text class="s m" x="230" y="134" text-anchor="end">base</text>
<text class="s m" x="384" y="134">base</text>
<path class="la" d="M20,25 H40"/><text class="s" x="48" y="30">type(x): the ob_type pointer</text>
<path class="ln dash" d="M20,48 H40"/><text class="s" x="48" y="54">base class</text>
<text class="s m" x="20" y="258">type(type) is type</text>
<text class="s m" x="20" y="278">every class: base object</text>
</svg>
<figcaption>Instances point to their class, classes point to type, type points to itself, and every class inherits from object.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Attribute lookup as a ChainMap. b.hello looks in the instance dict of b, which has name; not found. Then in the class dict of B, which has greet; not found. Then in the class dict of A, which has hello; found, first hit wins."><title>Attribute lookup as a ChainMap. b.hello looks in the instance dict of b, which has name; not found. Then in the class dict of B, which has greet; not found. Then in the class dict of A, which has hello; found, first hit wins.</title><desc>Read an attribute by searching the instance dict, then the class, then its parents; the first dict that has the name wins.</desc>
<defs><marker id="d006d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d006e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="20">class A: def hello  |  class B(A): def greet</text>
<text class="s mono" x="20" y="40">b = B(); b.name = 'bob'; b.hello</text>
<rect class="bx" x="20" y="64" width="130" height="70" rx="5"/><text class="s m" x="85" y="84" text-anchor="middle">b.__dict__</text><text class="s mono" x="85" y="110" text-anchor="middle">name</text>
<rect class="bx" x="175" y="64" width="130" height="70" rx="5"/><text class="s m" x="240" y="84" text-anchor="middle">B.__dict__</text><text class="s mono" x="240" y="110" text-anchor="middle">greet</text>
<rect class="bxo" x="330" y="64" width="130" height="70" rx="5"/><text class="s m" x="395" y="84" text-anchor="middle">A.__dict__</text><text class="s mono ok" x="395" y="110" text-anchor="middle">hello</text>
<path class="lw" d="M150,99 H173" marker-end="url(#d006d)"/>
<path class="lw" d="M305,99 H328" marker-end="url(#d006d)"/>
<text class="s wa" x="85" y="156" text-anchor="middle">miss</text>
<text class="s wa" x="240" y="156" text-anchor="middle">miss</text>
<text class="s ok" x="395" y="156" text-anchor="middle">hit: stop</text>
<path class="lo" d="M395,166 V186" marker-end="url(#d006e)"/>
<text class="s mono ok" x="395" y="206" text-anchor="middle">A.hello</text>
<text class="s mono" x="20" y="236">ChainMap(vars(b), B.__dict__, A.__dict__)</text>
</svg>
<figcaption>Read an attribute by searching the instance dict, then the class, then its parents; the first dict that has the name wins.</figcaption>
</figure>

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

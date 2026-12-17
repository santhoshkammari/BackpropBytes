# 016 — Everything Is a PyObject

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

"Everything is an object" is not a Python slogan — it is a C-level design decision. Every Python value you can touch is a pointer to a struct on the heap, with a refcount and a type pointer as its header. There are no primitives. This report proves the claim at the C level — from `object.h`, through allocation and deallocation, to the documented object model.

---

## Deep reads

### Source 1: C `object.h` — the universal object header
**URL:** https://github.com/python/cpython/blob/main/Include/object.h

- The header's first comment block: *"Objects are structures allocated on the heap. Special rules apply to the use of objects to ensure they are properly garbage-collected."* Objects are never allocated statically or on the stack.
- `PyObject` (or `PyObject_HEAD`) contains exactly two fields: `ob_refcnt` (reference count) and `ob_type` (pointer to the type object).
- **"Nothing is actually declared to be a PyObject, but every pointer to a Python object can be cast to a PyObject*."** — this is "inheritance built by hand."
- Types are objects too: an object has a pointer to its type object, and the type itself is an object whose type pointer points to the metatype (i.e. `type` points to itself).
- **Refcount semantics:** objects have a reference count increased or decreased when a pointer is copied or deleted. When the count reaches zero, the object is removed from the heap.
- **Memory is stable once allocated:** "once allocated an object keeps the same size and address." Variable-size data goes in pointers to variable-size parts.
- **Layout rule:** a longer type in memory *must start with the reference count and type fields*.
- The raw C struct (3.15 non-GIL build) has `ob_refcnt` and `ob_type` at the start, with a padded `ob_flags`/`ob_overflow` union for 64-bit builds.

### Source 2: CPython `Objects/object.c` — allocation, refcount, deallocation
**URL:** https://github.com/python/cpython/blob/main/Objects/object.c

- `_PyObject_New(tp)` allocates `_PyObject_SIZE(tp)` bytes and calls `_PyObject_Init(op, tp)`, which sets the refcount and type. `_PyObject_NewVar(tp, nitems)` allocates a variable-size object with `ob_size` set.
- Both ground the statement "objects are allocated on the heap": memory comes from `PyObject_Malloc` (CPython's small-object allocator), never `malloc` directly.
- **`PyObject_Init` / `PyObject_InitVar`:** public wrappers that check for NULL and return the pointer. These are the bases for every `PyObject_*_New` (e.g. `PyList_New`, `PyUnicode_FromString`) to create a reference-counted object with exactly one reference.
- **Free lists.** CPython keeps per-interpreter free lists for common types (floats, ints, tuples, lists, dicts, etc.) so repeatedly deallocating many instances does not require a heap round trip.
- **Refcount to zero = deallocation.** When the refcount reaches zero, `_Py_Dealloc(op)` is called. The object's `tp_dealloc` slot actually frees its memory.
- **`PyTypeObject`.** A type object carries `tp_name`, `tp_basicsize`, `tp_itemsize`, `tp_flags`, and method function pointers (`tp_dealloc`, `tp_init`, `tp_new`, `tp_repr`, `tp_hash`, `tp_richcompare`, `tp_iter`, `tp_getattro`, `tp_setattro`, ...).
- `PyObject_Repr` returns `<%s object at %p>` when `tp_repr` is NULL — every user class shows the same PyObject footprint.

### Source 3: CPython `Objects/object_layout.md` — layout evolution
**URL:** https://github.com/python/cpython/blob/main/Objects/object_layout.md

- Every Python object starts with two fields: `ob_refcnt` + `ob_type`.
- The pre-header holds the value list/array; in 3.13, values are inlined so there is no values pointer.
- A normal (non-GC, non-slots) Python object: `weakreflist`, `dict_or_values`, `GC 1`, `GC 2`, `ob_refcnt`, `ob_type`.
- PEP 3123: `PyObject_HEAD` conforms to standard C — a struct starts with `PyObject ob_base` (which contains `ob_refcnt` + `ob_type`), so a `PyObject*` cast is valid.

### Source 4: PEP 3123 — `PyObject_HEAD` conformance
**URL:** https://www.python.org/dev/peps/pep-03123/

- Python relies on undefined C behavior with its usage of `PyObject_HEAD` before PEP 3123. Types are now fixed-size structures where `PyObject` is the first field.
- Macros: `Py_TYPE(o)` casts to PyObject and reads `ob_type`; `Py_REFCNT(o)` reads `ob_refcnt`. All accesses to `ob_refcnt` and `ob_type` MUST cast the object pointer to PyObject*.

### Source 5: Python 2.3 docs — the canonical object model
**URL:** https://docs.python.org/2.3/api/objects.html

- *"Most Python/C API functions have one or more arguments as well as a return value of type PyObject*. This type is a pointer to an opaque data type representing an arbitrary Python object."*
- *"Almost all Python objects live on the heap: you never declare an automatic or static variable of type PyObject, only pointer variables of type PyObject* can be declared."*
- **"All Python objects (even Python integers) have a type and a reference count."** — the direct, citable statement for the topic headline.

### Source 6: Python 3 C API `structures.html`
**URL:** https://docs.python.org/3/c-api/structures.html

- `PyObject`: "All object types are extensions of this type. This is a type which contains the information Python needs to treat a pointer to an object as an object." It contains only the object's reference count and a pointer to the corresponding type object.
- `PyVarObject` extends PyObject with `ob_size` (the number of items).
- `Py_TYPE()` returns the borrowed reference. `Py_REFCNT()` returns the reference count.
- "An object has a 'reference count' that is increased or decreased when a pointer to the object is copied or deleted."

## The single fact

There is no primitive type in Python. `5` is a `PyObject*` on the heap with `refcnt` and `type=PyLong_Type`. `lambda x: x` is a `PyObject*` with `type=PyFunction_Type`. Every pointer to every Python object can be cast to `PyObject*` — and every Python value is only ever accessible as a pointer.

## Source list

1. `cpython-object-h.md` — `Include/object.h`: two universal fields, heap rule, "everything is castable to PyObject*"
2. `cpython-object-c.md` — `Objects/object.c`: allocation `PyObject_New`, free lists, refcount→dealloc, PyTypeObject
3. `cpython-object-layout.md` — `Objects/object_layout.md`: layout evolution, pre-header, PEP 3123 conformance
4. `pep-3123-object-head.md` — PEP 3123: PyObject_HEAD makes every struct start with the common header
5. `python-c-api-object-model.md` — Python 2.3 docs: "All Python objects (even integers) have a type and a reference count"
6. `python-capi-structures.md` — C API structures: PyObject and PyVarObject, Py_TYPE/Py_REFCNT macros

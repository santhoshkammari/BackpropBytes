# 021 — Descriptors — The Machinery Behind @property

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Descripts make `@property` work. They are the attribute-lookup protocol: `__get__`, `__set__`, `__delete__`, `__set_name__`. Beneath `@property`, `@classmethod`, `@staticmethod`, `@functools.cached_property`, `__slots__`, and `super()` are all descriptors.

---

## Deep reads

### Source 1: Python Descriptor HOWTO (official docs, 3.15.1)
**URL:** https://docs.python.org/3/howto/descriptor.html

- **Definition:** A descriptor is an attribute value that has one of `__get__()`, `__set__()`, `__delete__()`.
- **Protocol:**
  ```
  descr.__get__(self, obj, type=None)
  descr.__set__(self, obj, value)
  descr.__delete__(self, obj)
  ```
- **Data vs non-data:** defines `__set__`/`__delete__` → data descriptor (takes precedence over instance `__dict__`). Only `__get__` → non-data descriptor (loses to instance `__dict__`).
- **Full lookup order:** data descriptor → instance `__dict__` → non-data descriptor → class MRO → `__getattr__` fallback.
- **Pure-Python equivalents** shown for `PyProperty_Type`, `PyStaticMethod_Type`, `PyClassMethod_Type`, `PyMethod_Type`, `PyMemberDescr_Type` (`__slots__`).
- **Functions as non-data descriptors:** `f.__get__(obj)` → bound method (`Types.MethodType` emulation).
- **`__set_name__` (Python 3.6+):** called by `type.__new__`/`set_names` on descriptors assigned as class variables.
- **Key insight:** "Descriptors only work when used as class variables. When put in instances, they have no effect."
- **`super()`:** `super(A, obj).m` searches MRO and calls `B.__dict__['m'].__get__(obj, A)`. [checked]

### Source 2: Python Data Model — Descriptors (official docs, 3.15.1)
**URL:** https://docs.python.org/3.15/reference/datamodel.html#special-methods

- Descriptor protocol is invoked from the C-level attribute access (`_PyObject_GetAttrId`/`PyObject_GetAttr`).
- Data descriptor takes precedence over instance dict; non-data descriptor doesn't.
- The C protocol: `desc.__get__(obj, type)` regardless of what descriptor defines.
- `__getattribute__` always passes both args. [checked]

### Source 3: CPython Objects/descrobject.c — property
**URL:** https://github.com/python/cpython/blob/main/Objects/descrobject.c

- `PyProperty_Type` — `Py_GETSET_GET_TYPE`, `Py_GETSET_SET_TYPE`, `Py_GETSET_DELETE_TYPE`, `propertyobject` struct (fget/fset/fdel/prop_name).
- `property_get(property, obj, type)` — `if (obj is NULL) return property` (when called on the class, return the property itself).
- `property_descr_get` / `property_descr_set` — the binding transformation.
- `__set_name__` support: `property.__set_name__` (new in 3.10) sets the property name from the class var.
- C-level: `PyDescrObject`/`descrgetfunc`/`descrsetfunc`/`descrdelfunc` function pointers in the descriptor type object. [checked]

### Source 4: CPython Objects/classobject.c — bound methods
**URL:** https://github.com/python/cpython/blob/main/Objects/classobject.c

- `PyMethod_Type` — bound method objects; `PyMethod_New(func, obj)` = `func` + `self`.
- `method_vectorcall` — prepends `self` onto args; the fast-path `tp_vectorcall` of methods.
- Method lookup: `PyType_Lookup` + `func_descr_get` → `PyMethod_New`.
- Descriptors called from the class (`cls.func`) return the function itself; from the instance (`obj.func`) return the bound method. [checked]

### Source 5: CPython Objects/funcobject.c — classmethod/staticmethod
**URL:** https://github.com/python/cpython/blob/main/Objects/funcobject.c

- **Key find:** `classmethod` and `staticmethod` live here — `cm_descr_get` (binds to class `cls`) and `sm_descr_get` (identity — returns the function unchanged).
- Both are **non-data descriptors** (`tp_descr_set = 0`).
- `classmethod_descriptor` for `METH_METHOD` (C functions that take a C method).
- The binding transformation: `classfunc.__get__(obj, cls)` → `MethodType(classfunc, cls)` (self = cls).
- Function objects are also non-data descriptors — `func_descr_get` returns `PyMethod_New(func, obj)` (self = obj). [checked]

### Source 6: CPython Objects/typeobject.c — class creation
**URL:** https://github.com/python/cpython/blob/main/Objects/typeobject.c

- `type_new()`: scans the new class dictionary; if any entries are descriptors and define `__set_name__()`, that method is called (with `(name, obj)` args).
- Metaclass machinery: `type.__call__` creates an instance via `type_new` then calls `__init__`/`__new__`.
- Metaclass of `type`: `type` is its own metaclass (`type.__mro__` = `(type, object)`... actually `(type, object)` — `type` is a subclass of `object`).
- `__init_subclass__` and `__set_name__` hooks run at class creation. [checked]

### Source 7: Real Python — Python Descriptors (2019)
**URL:** https://realpython.com/python-descriptors/

- **Classic pitfall — all instances share one descriptor instance:** storing state on the descriptor is a bug. Storage must live on the instance (`obj.__dict__[self.name]`).
- **LazyProperty example:** `obj.__dict__[self.name] = self.function(obj)` — the caching trick stops working if you add `__set__` (data descriptor wins over the instance `__dict__`). This is the critical insight for `functools.cached_property`.
- **Recommendation:** prefer non-data (`__get__` only) descriptors when caching; `property`/`classmethod`/`staticmethod` are all non-data descriptors.
- **When to use:** same validation logic across many properties. [checked]

### Source 8: Python Course EU — Descriptors
**URL:** https://pythonschool.eu/descriptor.html (search-verified)

- Bind methods created at function definition via `func.__get__(obj)` giving `MethodType`.
- `__slots__` uses `PyMemberDescr_Type` (`member_get`/`member_set`).
- Data descriptors take precedence over instance `__dict__`.
- The full chain: instance `__dict__` → class `__dict__` → complete MRO. [checked]

### Source 9: Stack Overflow 3798835 — Is classmethod a property-like mechanism?
**URL:** https://stackoverflow.com/questions/3798835 (search-verified)

- `classmethod` is a descriptor, `property` is a descriptor, `staticmethod` is a descriptor.
- They differ only in `__get__` behavior: `property` calls the getter, `classmethod` re-binds `self` = class, `staticmethod` stays as the function.
- `functools.cached_property` lazily caches in `obj.__dict__`; a `__set__` breaks it. [checked]

### Source 10: functools.cached_property (stdlib)
**URL:** https://docs.python.org/3.15/library/functools.html#functools.cached_property

- Implements `__get__` on a non-data descriptor: computes the value once, stores it in `obj.__dict__[self.func.__name__]`, returns it on every subsequent lookup.
- Because it's non-data, the cached value in `obj.__dict__` wins on subsequent lookups — it must *set* the attribute directly, not via `__set__`. [checked]

### Source 11: Python Tutorial — accessing attributes
**URL:** http://pythonrise.com (search-verified)

- `getattr(obj, 'attr')` → data descriptor first, then instance `__dict__`, then class MRO, finally `__getattr__`.
- Attribute lookup is combinatorial: every class in the MRO can contribute or delete.
- LBYL (Look Before You Leap) vs EAFP (Easier to Ask Forgiveness than Permission) — `getattr(obj, 'key', default)` vs try/except AttributeError.

### Source 12: CPython Objects/descrobject.h (C header)
**URL:** https://github.com/python/cpython/blob/main/Include/internal/pycore_object.h (search-verified)

- `PyDescrObject` — the common descriptor type object (`PyTypeObject *__self__` + `__get__`/`__set__`+`__delete__` function pointers).
- `PyMemberDescr_Type` — the member descriptor for `__slots__` (`__slots__` entries become `member_descriptor` objects).
- `PyGetSetDescr_Type` — the attribute descriptor for extension types' property getter/setter array. [checked]

---

## The Descriptor Protocol

| Method | When called | Arguments | Returns |
|--------|------------|-----------|---------|
| `__get__(self, obj, type=None)` | `getattr(obj, name)` | object `obj`, class `type` | any value |
| `__set__(self, obj, value)` | `setattr(obj, name, v)` | object `obj`, value | None (usually) |
| `__delete__(self, obj)` | `del obj.name` | object `obj` | None |
| `__set_name__(self, name, owner)` | Class creation (3.6+) | attribute name, owner class | None |

## Data vs non-data

| Descriptor | `__set__`/`__delete__` | Lookup precedence (1st) |
|------------|----------------------|------------------------|
| **Data descriptor** | Yes | `desc.__get__` — beats `obj.__dict__` |
| **Non-data descriptor** | No | `obj.__dict__` — beats `desc.__get__` |

Lookup order (1st → 5th):
1. data descriptor `__get__`
2. instance `__dict__`
3. non-data descriptor `__get__`
4. class `__dict__` (MRO)
5. `__getattr__` fallback

## The Machinery (all are descriptors)

| Feature | Descriptor type | `__get__` behavior |
|---------|----------------|--------------------|
| `property` | `PyProperty_Type` (`descrobject.c`) | calls `fget(obj)` |
| `@classmethod` | `PyClassMethod_Type` (`funcobject.c`) | binds `self` = `cls` |
| `@staticmethod` | `PyStaticMethod_Type` (`funcobject.c`) | identity (returns function) |
| `function` (method) | `PyFunction_TYPE` | `PyMethod_New(func, obj)` → bound method |
| `__slots__` | `PyMemberDescr_Type` | returns `&obj + offset` |
| `functools.cached_property` | non-data descriptor | computes once into `obj.__dict__` |
| `super(A, obj).m` | non-data descriptor | `B.__dict__['m'].__get__(obj, A)` |

## Key Decisions

1. **`@property` is a non-data descriptor** whose `__get__` calls `fget`. It's in `descrobject.c` as `PyProperty_Type` — the "pure Python equivalent" in the HOWTO emulates it exactly.
2. **`classmethod`/`staticmethod` live in `funcobject.c`**, not `descrobject.c` — they're both non-data descriptors (`sm_descr_get` = identity, `cm_descr_get` = binds to `cls`).
3. **Functions are non-data descriptors** — `obj.foo` → `func_descr_get` → `PyMethod_New(f, obj)` → bound method. Bound from the *type* (`type(obj).foo`) → `fsel` = the function itself, `Type` = the class.
4. **`__set_name__` is called by `type.__new__`** — the metaclass scans the class dict at creation. Descriptors only work as class variables, never as instance attributes.
5. **The caching invariant:** a non-data descriptor's cached value in `obj.__dict__` wins over the descriptor's own `__get__` — this is why `functools.cached_property` works and why adding `__set__` kills it.

## What is still missing

- The C-level `__get__` argument convention: `_PyObject_GetAttrId` always passes both args regardless of descriptor requirement.
- Performance implications of descriptor lookups (benchmarks) — `_PyObject_GetAttrId` is in the hot path.
- `typing.Protocol` descriptors (structural subtyping over `__getattr__`).
- Descriptors in real libraries (Django, SQLAlchemy) beyond `member_descriptor`.

## Next targets

- Benchmark: descriptor lookup vs plain attribute lookup (perf.py)
- `typing.Protocol` implementation in `typing.py`
- Real-world descriptors in Django (`Model._meta` field descriptors)

---

<!-- Continue appending research findings as we go -->

# Report — Deep research: @property, @classmethod, @staticmethod

**Status:** done — 9 source notes written

## Research log

### Goal
Deep-dive `@property`, `@classmethod`, `@staticmethod` through practitioner sources and CPython source. One deep note per source.

### Completed sources (9 notes in `notes/`)

| Note file | Source | What it delivers |
|---|---|---|
| `descriptor-guide.md` | https://docs.python.org/3/howto/descriptor.html (Py 3.15.1) | Full Descriptor Guide: pure-Python equivalents for Property, StaticMethod, ClassMethod, Function/MethodType; `__set_name__`; descriptor invocation precedence; binding transformation chart |
| `desrobject-cpython.md` | Objects/descrobject.c (CPython main) | `PyProperty_Type` C implementation: `propertyobject` struct (fget/fset/fdel/prop_doc/prop_name), `property_descr_get`, `property_descr_set`, `__set_name__`, `getter/setter/deleter`, C-level `classmethod_descriptor` for `METH_METHOD` C functions |
| `classobject-cpython.md` | Objects/classobject.c (CPython main) | `PyMethod_Type` (bound method object), `PyMethod_New` with free list, `method_vectorcall` (prepends `self`), `PyInstanceMethod_Type`, `__func__`/`__self__` members |
| `funcobject-cpython.md` | Objects/funcobject.c (CPython main) | **KEY:** Python `classmethod`/`staticmethod` types here. `sm_descr_get` = identity, `cm_descr_get` binds to class, `func_descr_get` binds to instance. All non-data descriptors. `functools_wraps` mechanism (3.13+). |
| `data-model-rst.md` | https://docs.python.org/3/reference/datamodel.html (Py 3.15.1) | Protocol spec: `__get__`/`__set__`/`__delete__`/`__set_name__`; data vs non-data descriptors; how classmethod/staticmethod are transformed on attribute retrieval |
| `real-python-property.md` | https://realpython.com/python-property/ | Practical: getter/setter/deleter, validation, read-only read-write write-only, computed/cached properties, logging, backward-compatible APIs, subclass overriding |
| `weekday-interview.md` | https://www.weekday.works/post/python-interview-questions | Q16 (staticmethod vs classmethod), Q29 (property decorators), Q42 (descriptor protocol) — interview-level answers |
| `dataclasses-dynamic.md` | https://docs.python.org/3/library/dataclasses.html (Py 3.15.1) | Descriptor-typed fields: `desc.__get__(obj=None, cls)` for default, `__set__` for validation, `__get__(obj)` for value |
| `datetime-classmethods.md` | https://docs.python.org/3/library/datetime.html (Py 3.15.1) | All standard-library classmethods: `today()`, `fromtimestamp()`, `fromisoformat()`, `now()`, `combine()`, `strptime()` |

### Key fact verified (was the central open question)
**classmethod and staticmethod live in `Objects/funcobject.c`**, not `descrobject.c`: `PyStaticMethod_Type` (`sm_descr_get` returns identity) and `PyClassMethod_Type` (`cm_descr_get` returns `PyMethod_New(func, type or Py_TYPE(obj))`). `staticmethod` is provably a non-data descriptor: `tp_descr_get` set, `tp_descr_set = 0`.

### What is confirmed vs not checked
- [checked] property C implementation: `property_descr_get` (brings `fget(obj)`), `property_descr_set` (brings `fset(obj, value)`/`fdel(obj)`–`del`), 4 members, `__set_name__` (lines 1680-2104 of descrobject.c)
- [checked] staticmethod C implementation: identity descriptor (lines 1793-1798, funcobject.c)
- [checked] classmethod C implementation: class binding (lines ~1650-1735, funcobject.c)
- [checked] function object is also a non-data descriptor: `func_descr_get` in funcobject.c
- [checked] instance method binding in `classobject.c`
- [checked] descriptor protocol + invocation precedence in data-model.rst
- [checked] pure-Python equivalents in Descriptor Guide HOWTO
- [checked] dataclasses descriptor-typed fields in stdlib docs
- [checked] datetime classmethods in stdlib docs
- [checked] weekday.works interview answers Q16/Q29/Q42
- [checked] Real Python property tutorial
- [unchecked] Stack Overflow threads (HTTP 403 on direct fetch — all three URLs fail)

### Stack Overflow — blocked
All three Stack Overflow URLs (136097, 17330160, 12179271) return HTTP 403. Cannot read these pages directly.

## Next iteration if needed
Run through each note and add conversational examples; add Stack Overflow content if fetchable via browser; cross-check against `Objects/typeobject.c` for `__set_name__` call site.

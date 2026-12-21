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

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="Flow for reading obj.x: look up x in type(obj).__mro__; if it is a data descriptor call its __get__; else if x is in obj.__dict__ return it; else if it was found in the class, call __get__ for a non-data descriptor or return the plain value; else call __getattr__ if defined, otherwise raise AttributeError."><title>Flow for reading obj.x: look up x in type(obj).__mro__; if it is a data descriptor call its __get__; else if x is in obj.__dict__ return it; else if it was found in the class, call __get__ for a non-data descriptor or return the plain value; else call __getattr__ if defined, otherwise raise AttributeError.</title><desc>Data descriptors are checked before the instance __dict__; everything else found on the class comes after it.</desc>
<defs><marker id="d026a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d026b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Reading obj.x</text>
<rect class="bx" x="20" y="34" width="240" height="36" rx="5"/><text class="s" x="140" y="57" text-anchor="middle">look up x in type(obj).__mro__</text>
<path class="ln" d="M140,70 V92" marker-end="url(#d026a)"/>
<rect class="bxa" x="20" y="94" width="240" height="36" rx="5"/><text class="s" x="140" y="117" text-anchor="middle">1. data descriptor found?</text>
<path class="lo" d="M260,112 H296" marker-end="url(#d026b)"/><text class="s ok" x="266" y="105">yes</text>
<rect class="bxa" x="298" y="94" width="170" height="36" rx="5"/><text class="s" x="383" y="117" text-anchor="middle">call its __get__</text>
<path class="ln" d="M140,130 V152" marker-end="url(#d026a)"/><text class="s m" x="148" y="146">no</text>
<rect class="bx" x="20" y="154" width="240" height="36" rx="5"/><text class="s" x="140" y="177" text-anchor="middle">2. x in obj.__dict__?</text>
<path class="lo" d="M260,172 H296" marker-end="url(#d026b)"/><text class="s ok" x="266" y="165">yes</text>
<rect class="bxo" x="298" y="154" width="170" height="36" rx="5"/><text class="s" x="383" y="177" text-anchor="middle">return dict value</text>
<path class="ln" d="M140,190 V212" marker-end="url(#d026a)"/><text class="s m" x="148" y="206">no</text>
<rect class="bx" x="20" y="214" width="240" height="36" rx="5"/><text class="s" x="140" y="237" text-anchor="middle">3. found in the class?</text>
<path class="lo" d="M260,232 H296" marker-end="url(#d026b)"/><text class="s ok" x="266" y="225">yes</text>
<rect class="bxo" x="298" y="210" width="170" height="44" rx="5"/><text class="s" x="383" y="228" text-anchor="middle">non-data: __get__</text><text class="s" x="383" y="246" text-anchor="middle">else: plain value</text>
<path class="ln" d="M140,250 V272" marker-end="url(#d026a)"/><text class="s m" x="148" y="266">no</text>
<rect class="bx" x="20" y="274" width="240" height="36" rx="5"/><text class="s" x="140" y="297" text-anchor="middle">4. __getattr__ defined?</text>
<path class="lo" d="M260,292 H296" marker-end="url(#d026b)"/><text class="s ok" x="266" y="285">yes</text>
<rect class="bx" x="298" y="274" width="170" height="36" rx="5"/><text class="s" x="383" y="297" text-anchor="middle">call __getattr__</text>
<path class="ln" d="M140,310 V332" marker-end="url(#d026a)"/><text class="s m" x="148" y="326">no</text>
<rect class="bxw" x="20" y="334" width="240" height="36" rx="5"/><text class="s" x="140" y="357" text-anchor="middle">raise AttributeError</text>
<text class="s m" x="20" y="392">non-data descriptors and plain class values: same step</text>
</svg>
<figcaption>Data descriptors are checked before the instance __dict__; everything else found on the class comes after it.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 460 350" role="img" aria-label="Class creation order: the class body runs and fills a namespace dict; type.__new__ makes the class; then for each value with __set_name__ it calls Positive.__set_name__(Product, 'price'); then the parent's __init_subclass__ runs; then the class is ready."><title>Class creation order: the class body runs and fills a namespace dict; type.__new__ makes the class; then for each value with __set_name__ it calls Positive.__set_name__(Product, 'price'); then the parent's __init_subclass__ runs; then the class is ready.</title><desc>__set_name__ runs once per descriptor, at class creation, before __init_subclass__; it gets the owner class and the attribute name.</desc>
<defs><marker id="d026e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="20">class Product(Base):</text>
<text class="s mono" x="56" y="38">price = Positive()</text>
<rect class="bx" x="20" y="52" width="290" height="40" rx="5"/><text class="s" x="165" y="69" text-anchor="middle">1. class body runs</text><text class="s m" x="165" y="85" text-anchor="middle">ns = {'price': Positive()}</text>
<path class="la" d="M165,92 V114" marker-end="url(#d026e)"/>
<rect class="bx" x="20" y="116" width="290" height="40" rx="5"/><text class="s" x="165" y="133" text-anchor="middle">2. type.__new__ makes</text><text class="s" x="165" y="149" text-anchor="middle">the class object</text>
<path class="la" d="M165,156 V178" marker-end="url(#d026e)"/>
<rect class="bxa" x="20" y="180" width="290" height="40" rx="5"/><text class="s" x="165" y="197" text-anchor="middle">3. for each value with __set_name__:</text><text class="s mono" x="165" y="213" text-anchor="middle">__set_name__(Product, 'price')</text>
<path class="la" d="M165,220 V242" marker-end="url(#d026e)"/>
<rect class="bx" x="20" y="244" width="290" height="40" rx="5"/><text class="s" x="165" y="261" text-anchor="middle">4. Base.__init_subclass__</text><text class="s m" x="165" y="277" text-anchor="middle">runs for Product</text>
<path class="la" d="M165,284 V306" marker-end="url(#d026e)"/>
<rect class="bxo" x="20" y="308" width="290" height="32" rx="5"/><text class="s" x="165" y="329" text-anchor="middle">Product is ready</text>
<path class="ln" d="M318,118 H326 V282 H318"/><text class="s m" x="334" y="186">steps 2 to 4</text><text class="s m" x="334" y="202">run inside</text><text class="s m" x="334" y="218">type.__new__</text>
</svg>
<figcaption>__set_name__ runs once per descriptor, at class creation, before __init_subclass__; it gets the owner class and the attribute name.</figcaption>
</figure>

### Source 7: Real Python — Python Descriptors (2019)
**URL:** https://realpython.com/python-descriptors/

- **Classic pitfall — all instances share one descriptor instance:** storing state on the descriptor is a bug. Storage must live on the instance (`obj.__dict__[self.name]`).
- **LazyProperty example:** `obj.__dict__[self.name] = self.function(obj)` — the caching trick stops working if you add `__set__` (data descriptor wins over the instance `__dict__`). This is the critical insight for `functools.cached_property`.
- **Recommendation:** prefer non-data (`__get__` only) descriptors when caching; `property`/`classmethod`/`staticmethod` are all non-data descriptors.
- **When to use:** same validation logic across many properties. [checked]

<figure class="dg">
<svg viewBox="0 0 500 330" role="img" aria-label="One Positive descriptor object sits on class Account and is shared by instances a and b. Left: storing the value on the descriptor means a and b share it, so a.balance shows 50. Right: storing it in each obj.__dict__ under self.name keeps a at 10 and b at 50."><title>One Positive descriptor object sits on class Account and is shared by instances a and b. Left: storing the value on the descriptor means a and b share it, so a.balance shows 50. Right: storing it in each obj.__dict__ under self.name keeps a at 10 and b at 50.</title><desc>All instances share the one descriptor object, so per-instance data must live in each obj.__dict__, not on the descriptor.</desc>
<defs><marker id="d026c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="10" y="20">class Account: balance = Positive()</text>
<text class="s mono" x="10" y="38">a.balance = 10;  b.balance = 50</text>
<text class="h wa" x="20" y="70">bug: store on self</text>
<rect class="bx" x="20" y="84" width="80" height="34" rx="5"/><text x="60" y="106" text-anchor="middle">a</text>
<rect class="bx" x="140" y="84" width="80" height="34" rx="5"/><text x="180" y="106" text-anchor="middle">b</text>
<path class="ln" d="M60,118 L104,156" marker-end="url(#d026c)"/>
<path class="ln" d="M180,118 L136,156" marker-end="url(#d026c)"/>
<rect class="bxw" x="30" y="158" width="180" height="50" rx="5"/><text class="s" x="120" y="178" text-anchor="middle">Positive() (one)</text><text class="s mono" x="120" y="198" text-anchor="middle">self.value = 50</text>
<text class="s" x="20" y="236">a.balance → 50</text><text class="s wa" x="20" y="256">a sees b's value</text>
<line class="gr" x1="250" y1="56" x2="250" y2="320"/>
<text class="h ok" x="270" y="70">fix: store on obj</text>
<rect class="bxo" x="266" y="84" width="104" height="50" rx="5"/><text x="318" y="104" text-anchor="middle">a</text><text class="s mono" x="318" y="124" text-anchor="middle">balance: 10</text>
<rect class="bxo" x="384" y="84" width="104" height="50" rx="5"/><text x="436" y="104" text-anchor="middle">b</text><text class="s mono" x="436" y="124" text-anchor="middle">balance: 50</text>
<rect class="bx" x="290" y="190" width="180" height="50" rx="5"/><text class="s" x="380" y="210" text-anchor="middle">Positive() (one)</text><text class="s mono" x="380" y="230" text-anchor="middle">name = 'balance'</text>
<path class="ln" d="M350,188 L326,137" marker-end="url(#d026c)"/>
<path class="ln" d="M410,188 L432,137" marker-end="url(#d026c)"/>
<text class="s m" x="380" y="260" text-anchor="middle">writes obj.__dict__[name]</text>
<text class="s" x="270" y="288">a.balance → 10</text><text class="s ok" x="270" y="308">each obj keeps its own</text>
</svg>
<figcaption>All instances share the one descriptor object, so per-instance data must live in each obj.__dict__, not on the descriptor.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="cached_property on first access: area is not in obj.__dict__, so the non-data __get__ runs, computes, and writes the result into obj.__dict__. On second access obj.__dict__ wins and __get__ is not called. If you add __set__, the descriptor becomes a data descriptor that beats obj.__dict__, so __get__ runs every time."><title>cached_property on first access: area is not in obj.__dict__, so the non-data __get__ runs, computes, and writes the result into obj.__dict__. On second access obj.__dict__ wins and __get__ is not called. If you add __set__, the descriptor becomes a data descriptor that beats obj.__dict__, so __get__ runs every time.</title><desc>A cache works only for a non-data descriptor: after the first call, the value in obj.__dict__ wins.</desc>
<defs><marker id="d026d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">1st obj.area</text>
<rect class="bx" x="20" y="32" width="130" height="44" rx="5"/><text class="s" x="85" y="50" text-anchor="middle">no 'area' in</text><text class="s" x="85" y="68" text-anchor="middle">obj.__dict__</text>
<path class="ln" d="M150,54 H168" marker-end="url(#d026d)"/>
<rect class="bxa" x="170" y="32" width="130" height="44" rx="5"/><text class="s" x="235" y="50" text-anchor="middle">__get__ runs,</text><text class="s" x="235" y="68" text-anchor="middle">computes area</text>
<path class="ln" d="M300,54 H318" marker-end="url(#d026d)"/>
<rect class="bxa" x="320" y="32" width="140" height="44" rx="5"/><text class="s" x="390" y="50" text-anchor="middle">writes it into</text><text class="s" x="390" y="68" text-anchor="middle">obj.__dict__</text>
<text class="h" x="20" y="112">2nd obj.area</text>
<rect class="bx" x="20" y="122" width="130" height="44" rx="5"/><text class="s" x="85" y="140" text-anchor="middle">'area' is in</text><text class="s" x="85" y="158" text-anchor="middle">obj.__dict__</text>
<path class="ln" d="M150,144 H168" marker-end="url(#d026d)"/>
<rect class="bxo" x="170" y="122" width="290" height="44" rx="5"/><text class="s" x="315" y="140" text-anchor="middle">return it: dict beats a</text><text class="s" x="315" y="158" text-anchor="middle">non-data descriptor, no __get__</text>
<text class="h wa" x="20" y="202">if you add __set__</text>
<rect class="bxw" x="20" y="212" width="130" height="44" rx="5"/><text class="s" x="85" y="230" text-anchor="middle">now a data</text><text class="s" x="85" y="248" text-anchor="middle">descriptor</text>
<path class="ln" d="M150,234 H168" marker-end="url(#d026d)"/>
<rect class="bxw" x="170" y="212" width="290" height="44" rx="5"/><text class="s" x="315" y="230" text-anchor="middle">beats obj.__dict__: __get__</text><text class="s" x="315" y="248" text-anchor="middle">runs on every access</text>
<text class="s wa" x="20" y="284">the cached value is never read: caching is broken</text>
</svg>
<figcaption>A cache works only for a non-data descriptor: after the first call, the value in obj.__dict__ wins.</figcaption>
</figure>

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

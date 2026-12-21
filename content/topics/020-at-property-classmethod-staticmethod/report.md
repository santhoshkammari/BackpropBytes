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

<figure class="dg">
<svg viewBox="0 0 510 290" role="img" aria-label="What each kind of attribute returns when read from an instance or from the class: a function gives a method bound to obj or the plain function; a classmethod is bound to the class both ways; a staticmethod gives the plain function both ways; a property calls fget(obj) from an instance and gives the property itself from the class."><title>What each kind of attribute returns when read from an instance or from the class: a function gives a method bound to obj or the plain function; a classmethod is bound to the class both ways; a staticmethod gives the plain function both ways; a property calls fget(obj) from an instance and gives the property itself from the class.</title><desc>Each decorator is a descriptor type; its __get__ decides what obj.f and C.f return.</desc>
<text class="s m" x="250" y="26" text-anchor="middle">via instance: obj.f</text>
<text class="s m" x="420" y="26" text-anchor="middle">via class: C.f</text>
<rect class="bx" x="10" y="40" width="150" height="44" rx="5"/><text x="85" y="58" text-anchor="middle">function</text><text class="s m" x="85" y="76" text-anchor="middle">func_descr_get</text>
<rect class="bxa" x="170" y="40" width="160" height="44" rx="5"/><text class="s" x="250" y="66" text-anchor="middle">bound to obj</text>
<rect class="bx" x="340" y="40" width="160" height="44" rx="5"/><text class="s" x="420" y="66" text-anchor="middle">plain function</text>
<rect class="bx" x="10" y="92" width="150" height="44" rx="5"/><text x="85" y="110" text-anchor="middle">classmethod</text><text class="s m" x="85" y="128" text-anchor="middle">cm_descr_get</text>
<rect class="bxa" x="170" y="92" width="160" height="44" rx="5"/><text class="s" x="250" y="118" text-anchor="middle">bound to type(obj)</text>
<rect class="bxa" x="340" y="92" width="160" height="44" rx="5"/><text class="s" x="420" y="118" text-anchor="middle">bound to C</text>
<rect class="bx" x="10" y="144" width="150" height="44" rx="5"/><text x="85" y="162" text-anchor="middle">staticmethod</text><text class="s m" x="85" y="180" text-anchor="middle">sm_descr_get</text>
<rect class="bx" x="170" y="144" width="160" height="44" rx="5"/><text class="s" x="250" y="170" text-anchor="middle">plain function</text>
<rect class="bx" x="340" y="144" width="160" height="44" rx="5"/><text class="s" x="420" y="170" text-anchor="middle">plain function</text>
<rect class="bx" x="10" y="196" width="150" height="44" rx="5"/><text x="85" y="214" text-anchor="middle">property</text><text class="s m" x="85" y="232" text-anchor="middle">property_descr_get</text>
<rect class="bxo" x="170" y="196" width="160" height="44" rx="5"/><text class="s" x="250" y="222" text-anchor="middle">value of fget(obj)</text>
<rect class="bx" x="340" y="196" width="160" height="44" rx="5"/><text class="s" x="420" y="222" text-anchor="middle">the property itself</text>
<text class="s m" x="10" y="268">same attribute, two ways to read it: the __get__</text>
<text class="s m" x="10" y="284">of each type decides what you get back</text>
</svg>
<figcaption>Each decorator is a descriptor type; its __get__ decides what obj.f and C.f return.</figcaption>
</figure>

### Key fact verified (was the central open question)
**classmethod and staticmethod live in `Objects/funcobject.c`**, not `descrobject.c`: `PyStaticMethod_Type` (`sm_descr_get` returns identity) and `PyClassMethod_Type` (`cm_descr_get` returns `PyMethod_New(func, type or Py_TYPE(obj))`). `staticmethod` is provably a non-data descriptor: `tp_descr_get` set, `tp_descr_set = 0`.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="property has both tp_descr_get and tp_descr_set, so it is a data descriptor and beats the instance __dict__. function, classmethod and staticmethod have only tp_descr_get, so they are non-data descriptors and a value in the instance __dict__ beats them."><title>property has both tp_descr_get and tp_descr_set, so it is a data descriptor and beats the instance __dict__. function, classmethod and staticmethod have only tp_descr_get, so they are non-data descriptors and a value in the instance __dict__ beats them.</title><desc>Only a type with a set slot is a data descriptor; that one slot decides who wins against the instance __dict__.</desc>
<text class="s m" x="80" y="22" text-anchor="middle">type</text>
<text class="s m" x="200" y="22" text-anchor="middle">descr_get</text>
<text class="s m" x="290" y="22" text-anchor="middle">descr_set</text>
<text class="s m" x="400" y="22" text-anchor="middle">kind</text>
<rect class="bx" x="10" y="32" width="140" height="32" rx="5"/><text x="80" y="53" text-anchor="middle">property</text>
<rect class="bxo" x="160" y="32" width="80" height="32" rx="5"/><text class="ok" x="200" y="53" text-anchor="middle">yes</text>
<rect class="bxo" x="250" y="32" width="80" height="32" rx="5"/><text class="ok" x="290" y="53" text-anchor="middle">yes</text>
<rect class="bxa" x="340" y="32" width="130" height="32" rx="5"/><text class="ac" x="405" y="53" text-anchor="middle">data</text>
<rect class="bx" x="10" y="72" width="140" height="32" rx="5"/><text x="80" y="93" text-anchor="middle">function</text>
<rect class="bxo" x="160" y="72" width="80" height="32" rx="5"/><text class="ok" x="200" y="93" text-anchor="middle">yes</text>
<rect class="bx" x="250" y="72" width="80" height="32" rx="5"/><text class="m" x="290" y="93" text-anchor="middle">0</text>
<rect class="bx" x="340" y="72" width="130" height="32" rx="5"/><text x="405" y="93" text-anchor="middle">non-data</text>
<rect class="bx" x="10" y="112" width="140" height="32" rx="5"/><text x="80" y="133" text-anchor="middle">classmethod</text>
<rect class="bxo" x="160" y="112" width="80" height="32" rx="5"/><text class="ok" x="200" y="133" text-anchor="middle">yes</text>
<rect class="bx" x="250" y="112" width="80" height="32" rx="5"/><text class="m" x="290" y="133" text-anchor="middle">0</text>
<rect class="bx" x="340" y="112" width="130" height="32" rx="5"/><text x="405" y="133" text-anchor="middle">non-data</text>
<rect class="bx" x="10" y="152" width="140" height="32" rx="5"/><text x="80" y="173" text-anchor="middle">staticmethod</text>
<rect class="bxo" x="160" y="152" width="80" height="32" rx="5"/><text class="ok" x="200" y="173" text-anchor="middle">yes</text>
<rect class="bx" x="250" y="152" width="80" height="32" rx="5"/><text class="m" x="290" y="173" text-anchor="middle">0</text>
<rect class="bx" x="340" y="152" width="130" height="32" rx="5"/><text x="405" y="173" text-anchor="middle">non-data</text>
<line class="gr" x1="10" y1="202" x2="470" y2="202"/>
<text class="s" x="10" y="226">If obj.__dict__ also has the same name:</text>
<text class="s ac" x="10" y="252">property: its __get__ still runs (data wins)</text>
<text class="s" x="10" y="278">function, classmethod, staticmethod:</text>
<text class="s ok" x="10" y="294">the value in obj.__dict__ is used</text>
</svg>
<figcaption>Only a type with a set slot is a data descriptor; that one slot decides who wins against the instance __dict__.</figcaption>
</figure>

### What is confirmed vs not checked
- [checked] property C implementation: `property_descr_get` (brings `fget(obj)`), `property_descr_set` (brings `fset(obj, value)`/`fdel(obj)`–`del`), 4 members, `__set_name__` (lines 1680-2104 of descrobject.c)
- [checked] staticmethod C implementation: identity descriptor (lines 1793-1798, funcobject.c)
- [checked] classmethod C implementation: class binding (lines ~1650-1735, funcobject.c)
- [checked] function object is also a non-data descriptor: `func_descr_get` in funcobject.c
- [checked] instance method binding in `classobject.c`

<figure class="dg">
<svg viewBox="0 0 420 390" role="img" aria-label="obj.greet calls func_descr_get, which makes a bound method holding __func__ (the function greet) and __self__ (obj). Calling m('hi') goes through method_vectorcall, which puts self in front: greet(obj, 'hi')."><title>obj.greet calls func_descr_get, which makes a bound method holding __func__ (the function greet) and __self__ (obj). Calling m('hi') goes through method_vectorcall, which puts self in front: greet(obj, 'hi').</title><desc>A bound method is a small object with two pointers; calling it adds the saved self as the first argument.</desc>
<defs><marker id="d025a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d025b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">1. m = obj.greet</text>
<rect class="bx" x="20" y="36" width="110" height="32" rx="5"/><text class="mono s" x="75" y="57" text-anchor="middle">obj.greet</text>
<path class="la" d="M130,52 H168" marker-end="url(#d025b)"/>
<rect class="bxa" x="170" y="36" width="210" height="32" rx="5"/><text class="mono s" x="275" y="57" text-anchor="middle">func_descr_get(greet, obj)</text>
<path class="la" d="M275,68 V90" marker-end="url(#d025b)"/>
<rect class="bxa" x="80" y="92" width="300" height="80" rx="6"/>
<text class="s" x="230" y="112" text-anchor="middle">bound method: PyMethod_New(func, obj)</text>
<rect class="bx" x="100" y="126" width="110" height="32" rx="4"/><text class="mono s" x="155" y="147" text-anchor="middle">__func__</text>
<rect class="bx" x="250" y="126" width="110" height="32" rx="4"/><text class="mono s" x="305" y="147" text-anchor="middle">__self__</text>
<path class="ln" d="M155,158 V198" marker-end="url(#d025a)"/>
<path class="ln" d="M305,158 V198" marker-end="url(#d025a)"/>
<rect class="bx" x="66" y="200" width="178" height="32" rx="5"/><text class="mono s" x="155" y="221" text-anchor="middle">def greet(self, msg)</text>
<rect class="bx" x="250" y="200" width="110" height="32" rx="5"/><text class="mono s" x="305" y="221" text-anchor="middle">obj</text>
<line class="gr" x1="20" y1="252" x2="400" y2="252"/>
<text class="h" x="20" y="278">2. m('hi')</text>
<rect class="bx" x="20" y="292" width="90" height="32" rx="5"/><text class="mono s" x="65" y="313" text-anchor="middle">m('hi')</text>
<path class="la" d="M110,308 H128" marker-end="url(#d025b)"/>
<rect class="bxa" x="130" y="292" width="135" height="32" rx="5"/><text class="mono s" x="197" y="313" text-anchor="middle">method_vectorcall</text>
<path class="la" d="M265,308 H283" marker-end="url(#d025b)"/>
<rect class="bxo" x="285" y="292" width="125" height="32" rx="5"/><text class="mono s" x="347" y="313" text-anchor="middle">greet(obj,'hi')</text>
<text class="s ac" x="20" y="352">__self__ is put in front of the args</text>
<text class="s m" x="20" y="372">args in: ('hi',)   args out: (obj, 'hi')</text>
</svg>
<figcaption>A bound method is a small object with two pointers; calling it adds the saved self as the first argument.</figcaption>
</figure>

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

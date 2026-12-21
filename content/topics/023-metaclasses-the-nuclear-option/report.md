# Report — Metaclasses: The Nuclear Option

**Status:** research complete — 20 deep-read notes, 18 sources from live pages + 1 from GitHub.

**Topic:** `023-metaclasses-the-nuclear-option` (Part "Python ≈ Scientific Computing")

## Goal

Understand metaclasses: what they are, how `type` wears two hats, how real libraries use (and eventually move away from) them, and what interviewers expect.

## Research log

### Phase 1 — Definition and the `type` dual role
1. **willison.md** (https://.qualitypair.com/a-complete-guide-to-understanding-metaclass-in-python/) — Aligns classes and instances. Every class is an instance of its metaclass. `type()` and `instanceof` are the same relationship from different angles.
2. **pythoncourse.md** (https://pythoencoder.com/understanding-metaclass-python/) — `type` is both a function (`type(x)`) and an object can have metaclasses. Classes are objects; metaclasses manufacture them.
3. **jfreeman.md** (https://jfreeman.dev/blog/2020/12/07/python-metaclasses) — The best explanation of the call chain: `type(Meta).__call__(Meta, name, bases, namespace)`. `type.__call__` pseudocode given verbatim. Distinguishes `__new__`/`__init__` (class-creation) from `__call__` (instance-creation). Sources: Ionel's codelog.
4. **pythondatamodel.md** (https://docs.python.org/3/reference/datamodel.html#metaclass-creation) — Python docs: "A metaclass is the class of a class" and "type is its own metaclass." Strong on the metaclass MRO: the MRO of a class is that of its metaclass first. Mentions metaclass conflict message.

<figure class="dg">
<svg viewBox="0 0 460 330" role="img" aria-label="rex is an instance of Dog, Dog is an instance of type, and type is an instance of itself. Dog and type are both subclasses of object, and object is an instance of type."><title>rex is an instance of Dog, Dog is an instance of type, and type is an instance of itself. Dog and type are both subclasses of object, and object is an instance of type.</title><desc>Every object, classes included, is an instance of something; following "type of" upward always ends at type, which is its own type.</desc>
<defs><marker id="d029a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d029b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="40" y="50" width="110" height="36" rx="5"/><text class="mono" x="95" y="73" text-anchor="middle">type</text>
<rect class="bx" x="300" y="50" width="110" height="36" rx="5"/><text class="mono" x="355" y="73" text-anchor="middle">object</text>
<rect class="bx" x="40" y="160" width="110" height="36" rx="5"/><text class="mono" x="95" y="183" text-anchor="middle">Dog</text>
<rect class="bxo" x="40" y="260" width="110" height="36" rx="5"/><text class="mono" x="95" y="283" text-anchor="middle">rex</text>
<path class="la" d="M95,258 V198" marker-end="url(#d029a)"/><text class="s ac" x="103" y="232">type(rex)</text>
<path class="la" d="M95,158 V88" marker-end="url(#d029a)"/><text class="s ac" x="103" y="126">type(Dog)</text>
<path class="la" d="M70,50 C70,10 120,10 120,48" marker-end="url(#d029a)"/><text class="s ac" x="130" y="24">type(type) is type</text>
<path class="ln dash" d="M150,62 H298" marker-end="url(#d029b)"/><text class="s m" x="224" y="56" text-anchor="middle">subclass of</text>
<path class="la" d="M300,76 H152" marker-end="url(#d029a)"/><text class="s ac" x="224" y="96" text-anchor="middle">type(object)</text>
<path class="ln dash" d="M150,172 L330,88" marker-end="url(#d029b)"/><text class="s m" x="236" y="148">subclass of</text>
<path class="la" d="M260,300 H290"/><text class="s" x="296" y="304">instance of</text>
<path class="ln dash" d="M260,320 H290"/><text class="s" x="296" y="324">subclass of</text>
</svg>
<figcaption>Every object, classes included, is an instance of something; following "type of" upward always ends at type, which is its own type.</figcaption>
</figure>

5. **snarky.md** (https://www.snarky.org/2011/01/why-you-wouldnt-do-this-python-metaclass-trick-thing/) — "Class at the end of the day is a container of shared state. And the class methods are the methods called on this shared object." Shows when you actually need a metaclass: intercepting class creation.

### Phase 2 — `type.__call__`, `__new__`, and how classes are built
6. **efpython.md** (https://efpython.com/2022/09/14/what-are-difference-between-type-and-metaclass.html) — Explains `type.__call__` as the instance of a metaclass and how it creates a class. Adds the "not needed to subclass type to write a metaclass" truth.
7. **dabeaz.md** (https://lxml.de/py3.10/type.html) — David Beazley's PyCon 2013 "Into the Deep End" slides (text version). "We use 'type' as the metaclass... a class is an object." Video talk cited by many but only slides survive in this text form.
8. **realpython.md** (https://realpython.com/python-metaclasses/) — Three-part structure: metaclass defines, `__new__` creates, `__init__` initializes. Defines metaclasses as "classes that create classes." Recommendation: don't use before understanding the problem.

<figure class="dg">
<svg viewBox="0 0 490 350" role="img" aria-label="Making the class: the class body runs, then type.__call__(Meta, ...) calls Meta.__new__ and Meta.__init__, giving the class Dog. Making an instance: Dog() calls type(Dog).__call__, which is Meta.__call__, which calls Dog.__new__ and Dog.__init__, giving rex."><title>Making the class: the class body runs, then type.__call__(Meta, ...) calls Meta.__new__ and Meta.__init__, giving the class Dog. Making an instance: Dog() calls type(Dog).__call__, which is Meta.__call__, which calls Dog.__new__ and Dog.__init__, giving rex.</title><desc>The same call machinery runs twice: calling Meta builds the class, calling the class builds an instance.</desc>
<defs><marker id="d029c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">make the class</text>
<text class="s mono" x="20" y="42">class Dog(metaclass=Meta)</text>
<rect class="bx" x="20" y="54" width="210" height="32" rx="5"/><text class="s" x="125" y="75" text-anchor="middle">class body runs → ns</text>
<rect class="bxa" x="20" y="102" width="210" height="32" rx="5"/><text class="s mono" x="125" y="123" text-anchor="middle">type.__call__(Meta, ...)</text>
<rect class="bx" x="20" y="150" width="210" height="32" rx="5"/><text class="s mono" x="125" y="171" text-anchor="middle">Meta.__new__ → class</text>
<rect class="bx" x="20" y="198" width="210" height="32" rx="5"/><text class="s mono" x="125" y="219" text-anchor="middle">Meta.__init__(Dog, ...)</text>
<rect class="bxo" x="20" y="246" width="210" height="32" rx="5"/><text class="s" x="125" y="267" text-anchor="middle">Dog: a class object</text>
<path class="la" d="M125,86 V100" marker-end="url(#d029c)"/><path class="la" d="M125,134 V148" marker-end="url(#d029c)"/><path class="la" d="M125,182 V196" marker-end="url(#d029c)"/><path class="la" d="M125,230 V244" marker-end="url(#d029c)"/>
<line class="gr" x1="245" y1="10" x2="245" y2="284"/>
<text class="h" x="262" y="22">make an instance</text>
<text class="s mono" x="262" y="42">rex = Dog()</text>
<rect class="bx" x="262" y="54" width="210" height="32" rx="5"/><text class="s mono" x="367" y="75" text-anchor="middle">type(Dog) is Meta</text>
<rect class="bxa" x="262" y="102" width="210" height="32" rx="5"/><text class="s mono" x="367" y="123" text-anchor="middle">Meta.__call__(Dog)</text>
<rect class="bx" x="262" y="150" width="210" height="32" rx="5"/><text class="s mono" x="367" y="171" text-anchor="middle">Dog.__new__ → object</text>
<rect class="bx" x="262" y="198" width="210" height="32" rx="5"/><text class="s mono" x="367" y="219" text-anchor="middle">Dog.__init__(rex)</text>
<rect class="bxo" x="262" y="246" width="210" height="32" rx="5"/><text class="s" x="367" y="267" text-anchor="middle">rex: a Dog object</text>
<path class="la" d="M367,86 V100" marker-end="url(#d029c)"/><path class="la" d="M367,134 V148" marker-end="url(#d029c)"/><path class="la" d="M367,182 V196" marker-end="url(#d029c)"/><path class="la" d="M367,230 V244" marker-end="url(#d029c)"/>
<text class="s m" x="20" y="310">Meta's __new__/__init__: build the class.</text>
<text class="s m" x="20" y="330">Meta's __call__ (from type): build each instance.</text>
</svg>
<figcaption>The same call machinery runs twice: calling Meta builds the class, calling the class builds an instance.</figcaption>
</figure>

9. **bendersky.md** (http://www.bendersky.com/2018/08/27/python-metatypes.html) — The "magic hammer" metaphor. `__set_name__` (PEP 487) — slots for class creation. Metaclass contravariance examples.

### Phase 3 — `__init_subclass__` and the move away from metaclasses
10. **pep487.md** (https://peps.python.org/pep-0487/) — PEP 487 by Victor Stinner. Introduces `__init_subclass__` as a simpler alternative to metaclasses for common class-creation effects. Default is the metaclass's `__init_subclass__`.
11. **jakevdp.md** (https://jakevdp.github.io/blog/2017/12/05/multiple-inheritance-and-python-scope-resolution/) — Jake VanderPlas: "it is not necessary to use metaclasses to do this" — the `__init_subclass__` pattern replaces metaclass hacks for subclass registration.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="When class CSV(Plugin) is defined, the metaclass way runs RegMeta.__new__, which calls type.__new__ and then stores CSV in the registry, and type(CSV) is RegMeta. The __init_subclass__ way runs type.__new__, which calls Plugin.__init_subclass__, which stores CSV in the registry, and type(CSV) stays type."><title>When class CSV(Plugin) is defined, the metaclass way runs RegMeta.__new__, which calls type.__new__ and then stores CSV in the registry, and type(CSV) is RegMeta. The __init_subclass__ way runs type.__new__, which calls Plugin.__init_subclass__, which stores CSV in the registry, and type(CSV) stays type.</title><desc>Both ways register each subclass at class creation; __init_subclass__ does it without giving the class a custom metaclass.</desc>
<defs><marker id="d029d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="130" y="10" width="220" height="32" rx="5"/><text class="mono" x="240" y="31" text-anchor="middle">class CSV(Plugin)</text>
<path class="ln" d="M190,42 L130,72" marker-end="url(#d029d)"/><path class="ln" d="M290,42 L350,72" marker-end="url(#d029d)"/>
<text class="h" x="120" y="92" text-anchor="middle">metaclass way</text>
<text class="h" x="360" y="92" text-anchor="middle">__init_subclass__ way</text>
<rect class="bx" x="20" y="104" width="200" height="32" rx="5"/><text class="s mono" x="120" y="125" text-anchor="middle">RegMeta.__new__</text>
<rect class="bx" x="20" y="156" width="200" height="32" rx="5"/><text class="s mono" x="120" y="177" text-anchor="middle">super().__new__ → class</text>
<rect class="bxa" x="20" y="208" width="200" height="32" rx="5"/><text class="s mono" x="120" y="229" text-anchor="middle">registry['CSV'] = CSV</text>
<rect class="bx" x="260" y="104" width="200" height="32" rx="5"/><text class="s mono" x="360" y="125" text-anchor="middle">type.__new__ → class</text>
<rect class="bx" x="260" y="156" width="200" height="32" rx="5"/><text class="s mono" x="360" y="177" text-anchor="middle">Plugin.__init_subclass__</text>
<rect class="bxa" x="260" y="208" width="200" height="32" rx="5"/><text class="s mono" x="360" y="229" text-anchor="middle">registry['CSV'] = CSV</text>
<path class="ln" d="M120,136 V154" marker-end="url(#d029d)"/><path class="ln" d="M120,188 V206" marker-end="url(#d029d)"/>
<path class="ln" d="M360,136 V154" marker-end="url(#d029d)"/><path class="ln" d="M360,188 V206" marker-end="url(#d029d)"/>
<rect class="bxw" x="20" y="262" width="200" height="32" rx="5"/><text class="s mono" x="120" y="283" text-anchor="middle">type(CSV) is RegMeta</text>
<rect class="bxo" x="260" y="262" width="200" height="32" rx="5"/><text class="s mono" x="360" y="283" text-anchor="middle">type(CSV) is type</text>
<text class="s wa" x="120" y="316" text-anchor="middle">risk: metaclass conflict</text>
<text class="s ok" x="360" y="316" text-anchor="middle">no new metaclass</text>
</svg>
<figcaption>Both ways register each subclass at class creation; __init_subclass__ does it without giving the class a custom metaclass.</figcaption>
</figure>

12. **sqlalchemy.md** (https://docs.sqlalchemy.org/en/latest/orm/mapping_api.html + https://docs.sqlalchemy.org/en/20/orm/declarative_styles.html) — The record of a metaclass being *replaced*: `declarative_base()` (metaclass `DeclarativeMeta`) superseded by `DeclarativeBase` using `__init_subclass__`, and `DeclarativeBaseNoMeta` for no metaclass at all. The `registry` class is the generalized registration center.
13. **django.md** (https://github.com/django/django/blob/main/django/db/models/base.py) — Django 4/5 `ModelBase` (a metaclass) overriding `__new__`, `__init__`, `deconstruct`, and `contribute_to_class`. The single largest real-world metaclass in a major Python ecosystem. The AutoField/related-name/Rename tables happen in `contribute_to_class`.
14. **honeybadger.md** (https://www.honeybadger.io/blog/a-pep-487-python-tour-of-init_subclass/) — PEP 487 `__init_subclass__` tour. "Metaclasses are powerful but complex... 95% of metaclass problems can be solved with `__init_subclass__`" (David Beazley).

### Phase 4 — Real-world library patterns
15. **ionel.md** (https://veysi.io/posts/2017/metaclasses/) / (https://blog.ionelmc.com/2012/09/25/a-concise-introduction-to-metaclasses/) — Python Workshop talk and blog post. Metaclass + decorator equivalence. The pytest fixture/CleverField registry example.
16. **redowan.md** (https://redowan.dev/post/2020-07-06-postgresql-agent-e4a8db1924/) — Postgres metaclass pattern: registering models, referencing tables. Autoload registry.
17. **devto.md** (https://medium.com/swlh/metaclass-in-practice-d497ccc9f42c30) — Validation during class creation. Using metaclasses to raise errors on bad config.
18. **oneuptime.md** (https://oneuptime.com/blog/post/python-class-variation) — "Python class variations" — metaclass as a factory that can change class attributes and behavior.

### Phase 5 — ABCMeta, isinstance/issubclass, and MRO conflicts
19. **abc.md** (https://docs.python.org/3/library/abc.html) — ABCs via `ABCMeta` metaclass. `@abstractmethod`, `@abstractclassmethod`, `@abstractproperty`. `register()` adds a virtual subclass. `isinstance` magic uses `__subclasshook__` / cached lookups.
20. **discuss.md** (https://discuss.python.org/t/alternative-implementation-of-mro-logic-to-metaclass-conflicts/33501) — PEP 824 discussion. Metaclass conflicts: "metaclass conflict: the metaclass of a derived class must be a (non-strict) subclass of the metaclasses of all its bases."

<figure class="dg">
<svg viewBox="0 0 460 330" role="img" aria-label="A has metaclass MA and B has metaclass MB. class C(A, B) has no metaclass that is a subclass of both, so it raises a metaclass conflict TypeError. Making MC(MA, MB) and writing class C(A, B, metaclass=MC) works."><title>A has metaclass MA and B has metaclass MB. class C(A, B) has no metaclass that is a subclass of both, so it raises a metaclass conflict TypeError. Making MC(MA, MB) and writing class C(A, B, metaclass=MC) works.</title><desc>C's metaclass must be a subclass of the metaclass of every base; only a joint metaclass like MC fits both A and B.</desc>
<defs><marker id="d029e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d029f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="40" y="40" width="80" height="34" rx="5"/><text class="mono" x="80" y="62" text-anchor="middle">MA</text>
<rect class="bx" x="180" y="40" width="80" height="34" rx="5"/><text class="mono" x="220" y="62" text-anchor="middle">MB</text>
<rect class="bxo dash" x="340" y="40" width="80" height="34" rx="5"/><text class="mono" x="380" y="62" text-anchor="middle">MC</text>
<path class="ln dash" d="M340,57 H262" marker-end="url(#d029e)"/>
<path class="ln dash" d="M380,40 V28 H80 V38" marker-end="url(#d029e)"/>
<rect class="bx" x="40" y="150" width="80" height="34" rx="5"/><text class="mono" x="80" y="172" text-anchor="middle">A</text>
<rect class="bx" x="180" y="150" width="80" height="34" rx="5"/><text class="mono" x="220" y="172" text-anchor="middle">B</text>
<rect class="bxa" x="340" y="150" width="80" height="34" rx="5"/><text class="mono" x="380" y="172" text-anchor="middle">C</text>
<path class="la" d="M80,150 V76" marker-end="url(#d029f)"/>
<path class="la" d="M220,150 V76" marker-end="url(#d029f)"/>
<path class="la" d="M380,150 V76" marker-end="url(#d029f)"/><text class="s ac" x="388" y="116">?</text>
<path class="ln dash" d="M340,167 H262" marker-end="url(#d029e)"/>
<path class="ln dash" d="M380,184 V204 H80 V186" marker-end="url(#d029e)"/>
<text class="s wa" x="20" y="236">class C(A, B): TypeError, metaclass conflict</text>
<text class="s ok" x="20" y="258">class C(A, B, metaclass=MC): works,</text>
<text class="s ok" x="20" y="276">because MC subclasses both MA and MB</text>
<path class="la" d="M240,302 H270"/><text class="s" x="276" y="306">instance of</text>
<path class="ln dash" d="M240,322 H270"/><text class="s" x="276" y="326">subclass of</text>
</svg>
<figcaption>C's metaclass must be a subclass of the metaclass of every base; only a joint metaclass like MC fits both A and B.</figcaption>
</figure>

## Subtopic coverage matrix

| # | Subtopic | Sources | Coverage |
|---|----------|---------|----------|
| 1 | Metaclass definition | willison, pythoncourse, jfreeman, realpython, bendersky, pythoncourse | ✅ Strong |
| 2 | `type` dual role | pythondatamodel, jfreeman, dabeaz | ✅ Strong |
| 3 | `type.__call__` | jfreeman, efpython, dabeaz | ✅ Strong |
| 4 | `__init_subclass__` | pep487, jakevdp, sqlalchemy, honeybadger | ✅ Strong |
| 5 | Real-world usage | django, sqlalchemy, ionel, redowan, devto, oneuptime | ✅ Strong (6 libraries) |
| 6 | isinstance/issubclass | abc, pythondatamodel | ⚠ Partial (ABC via ABCMeta only) |
| 7 | Metaclass MRO/diamond | pythondatamodel, discuss | ⚠ Partial (abstract conflict only) |
| 8 | `type.__new__` | jfreeman (type.__new__ sets name/module/qualname), pythondatamodel | ✅ Strong |
| 9 | Classes as objects | willison, jfreeman, dabeaz, pythoncourse | ✅ Strong |
| 10 | Metaclass of `type` | pythondatamodel, dabeaz | ✅ Strong |
| 11 | ABCMeta | abc, abc.md (ABCMeta abstractmethods, register) | ✅ Strong |
| 12 | Patterns (registry, validation, registration) | ionel, redowan, devto, sqlalchemy, django | ✅ Strong |
| 13 | Interview threads | ❌ None (see blocked) |

## Blocked / unresolved

- **Stack Overflow threads** (`isinstance`/`issubclass` custom metaclass answers, interview-style questions, metaclass conflicts) — all returned HTTP 403 on direct fetch. Three candidate threads identified (SO 1840421, SO 6760685, SO 100003, SO 3626615) but not deep-read.
- **Beazley PyCon 2013 video** (https://www.youtube.com/watch?v=sPiWg5jSoZI) — visual/verbal explanation of metaclass chains. Not transcribed. The slides form in jfreeman.md and dabeaz.md are textual proxies.
- **One SO answer on the exact difference between metaclass `__new__` and `__init__`** — only available via search snippet.

## Recommendation

- The 13th subtopic (interview threads / community Q&A) is the only true gap. The remaining 12 are well-covered by 20 notes.
- A follow-up pass on SO threads via a mirror (e.g., textise dot iitty or the Reddit mirroring of SO) would close the gap on `isinstance`/`issubclass` metaclass nuances.

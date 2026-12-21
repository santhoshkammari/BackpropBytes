# 024 — The Modern Toolkit — Dataclasses and Protocols

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`@dataclass` (PEP 557) removes constructor boilerplate; `typing.Protocol` (PEP 544) gives static duck typing. Together they replace much of the OOP boilerplate that mattered in 2010.

---

## Deep reads

### Source 1: PEP 557 — Data Classes (official)
**URL:** https://peps.python.org/pep-0557/

- **Motivation:** `__init__` with 5-15 fields, repeated in every model class — the boilerplate reducer.
- **`@dataclass`** with flags: `eq` (generate `__eq__`/`__ne__`), `order` (`__lt__`, `__le__`, `__gt__`, `__ge__`), `unsafe_hash` (generate `__hash__`), `frozen` (write properties via `__setattr__`), `slots` (`__slots__` emitted).
- **`__init__` generation:** fields in field order, defaults after non-defaults; `@dataclass` assigns to the instance via `setattr`.

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="@dataclass reads the annotated fields x: int and y: int = 0 of class Point and writes __init__(self, x, y=0), a __repr__ giving Point(x=1, y=0), an __eq__ that compares (x, y), and sets __hash__ to None because eq is on and frozen is off."><title>@dataclass reads the annotated fields x: int and y: int = 0 of class Point and writes __init__(self, x, y=0), a __repr__ giving Point(x=1, y=0), an __eq__ that compares (x, y), and sets __hash__ to None because eq is on and frozen is off.</title><desc>Four annotated lines become a full constructor, repr and equality; by default the class is not hashable.</desc>
<defs><marker id="d031a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="60" width="160" height="100" rx="6"/>
<text class="s mono" x="20" y="84">@dataclass</text>
<text class="s mono" x="20" y="104">class Point:</text>
<text class="s mono" x="48" y="124">x: int</text>
<text class="s mono" x="48" y="144">y: int = 0</text>
<path class="la" d="M170,110 H206" marker-end="url(#d031a)"/>
<text class="s m" x="330" y="18" text-anchor="middle">written for you</text>
<rect class="bxo" x="210" y="28" width="280" height="38" rx="5"/><text class="s mono" x="350" y="52" text-anchor="middle">__init__(self, x, y=0)</text>
<rect class="bxo" x="210" y="74" width="280" height="38" rx="5"/><text class="s mono" x="350" y="98" text-anchor="middle">__repr__ → Point(x=1, y=0)</text>
<rect class="bxo" x="210" y="120" width="280" height="38" rx="5"/><text class="s mono" x="350" y="144" text-anchor="middle">__eq__: compares (x, y)</text>
<rect class="bxw" x="210" y="166" width="280" height="48" rx="5"/><text class="s mono" x="350" y="186" text-anchor="middle">__hash__ = None</text><text class="s" x="350" y="204" text-anchor="middle">eq on, not frozen: unhashable</text>
<text class="s m" x="10" y="240">no __ne__ is written: Python derives != from __eq__</text>
</svg>
<figcaption>Four annotated lines become a full constructor, repr and equality; by default the class is not hashable.</figcaption>
</figure>

- **`dataclasses.fields()`, `asdict()`, `astuple()`** — introspection utilities.
- **`@dataclass_transform`** (PEP 681) — the declaration-side hook: declare your class as dataclass-like without `@dataclass`. **Became the protocol used by Django/SQAlchemy/FastAPI** (Pydantic's dataclass_transform machinery).
- Non-default fields must come before default fields (`field(init=True)`). [checked]

### Source 2: Python 3.15.1 docs — `dataclasses` (official)
**URL:** https://docs.python.org/3.15/library/dataclasses.html

- `@dataclass` generates `__init__`, `__repr__`, `__eq__`, `__hash__` (when `eq` is on).
- `field(...)` with `init`, `default`, `default_factory`, `compare`, `hash`, `metadata`.
- `dataclasses.fields` returns `Field` objects; `asdict`/`astuple` do deep copies (deep copies of nested structs).
- `@dataclass(slots=True)` — emits `__slots__` so instances don't get a `__dict__`.
- `__post_init__` — called at the end of `__init__` (after all assignments). [checked]

### Source 3: PEP 544 — Protocols (original spec)
**URL:** https://peps.python.org/pep-0544/

- Structural subtyping: `class MyProto(Protocol): def close(self) -> None: ...`
- Python 3.8+ (`@runtime_checkable`).
- `@runtime_checkable` checks only presence of attributes, not signatures or types.
- Rejects optional protocol members, adapter registries, per-class issubclass by default.
- Protocol features: generic protocols, recursive protocols, self-types, callback protocols.
- Designed to complement (not replace) nominal subtyping. [checked]

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Nominal typing with an ABC: File must inherit from Closer to count as one. Structural typing with a Protocol: File only needs a close method; it never names Closer, and the type checker accepts it because the shape matches."><title>Nominal typing with an ABC: File must inherit from Closer to count as one. Structural typing with a Protocol: File only needs a close method; it never names Closer, and the type checker accepts it because the shape matches.</title><desc>An ABC asks "did you inherit from me?"; a Protocol asks only "do you have the right methods?".</desc>
<defs><marker id="d031c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">ABC: nominal</text>
<rect class="bx" x="20" y="36" width="200" height="50" rx="5"/><text class="s mono" x="120" y="56" text-anchor="middle">class Closer(ABC):</text><text class="s mono" x="120" y="74" text-anchor="middle">close() abstract</text>
<rect class="bxa" x="20" y="134" width="200" height="50" rx="5"/><text class="s mono" x="120" y="154" text-anchor="middle">class File(Closer):</text><text class="s mono" x="120" y="172" text-anchor="middle">def close(): ...</text>
<path class="ln" d="M120,132 V88" marker-end="url(#d031c)"/><text class="s m" x="128" y="114">inherits</text>
<text class="s" x="20" y="214">counts only because it</text><text class="s" x="20" y="232">names Closer as a base</text>
<line class="gr" x1="240" y1="10" x2="240" y2="260"/>
<text class="h" x="260" y="22">Protocol: structural</text>
<rect class="bx" x="260" y="36" width="200" height="50" rx="5"/><text class="s mono" x="360" y="56" text-anchor="middle">Closer(Protocol):</text><text class="s mono" x="360" y="74" text-anchor="middle">def close(): ...</text>
<rect class="bxo" x="260" y="134" width="200" height="50" rx="5"/><text class="s mono" x="360" y="154" text-anchor="middle">class File:</text><text class="s mono" x="360" y="172" text-anchor="middle">def close(): ...</text>
<path class="ln dash" d="M360,132 V88" marker-end="url(#d031c)"/><text class="s m" x="368" y="114">same shape</text>
<text class="s ok" x="260" y="214">no base class needed;</text><text class="s ok" x="260" y="232">mypy/pyright match close()</text>
</svg>
<figcaption>An ABC asks "did you inherit from me?"; a Protocol asks only "do you have the right methods?".</figcaption>
</figure>

### Source 4: Python docs — typing Protocol classes (3.15.1)
**URL:** https://docs.python.org/3/library/typing.html#typing.Protocol

- Built-in `Supports*` protocols: `SupportsAbs`, `SupportsBytes`, `SupportsClose`, `SupportsFloat`, `SupportsInt`, `SupportsIndex`, `SupportsLen`, `SupportsRound`, `SupportsRevealType`.
- `@runtime_checkable` = presence-only check.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="isinstance(obj, Closer) on a runtime_checkable protocol only checks that obj has an attribute named close. F with def close returns True, X with close = 5 also returns True, Y with no close returns False."><title>isinstance(obj, Closer) on a runtime_checkable protocol only checks that obj has an attribute named close. F with def close returns True, X with close = 5 also returns True, Y with no close returns False.</title><desc>A runtime-checkable protocol only tests that the names exist, so an int named close still passes.</desc>
<defs><marker id="d031d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="120" y="10" width="240" height="34" rx="5"/><text class="s mono" x="240" y="32" text-anchor="middle">isinstance(obj, Closer)</text>
<path class="ln" d="M240,44 V62" marker-end="url(#d031d)"/>
<rect class="bxa" x="120" y="64" width="240" height="34" rx="5"/><text class="s mono" x="240" y="86" text-anchor="middle">has attribute 'close'?</text>
<path class="ln" d="M180,98 L85,130" marker-end="url(#d031d)"/><path class="ln" d="M240,98 V130" marker-end="url(#d031d)"/><path class="ln" d="M300,98 L395,130" marker-end="url(#d031d)"/>
<rect class="bx" x="20" y="132" width="130" height="34" rx="5"/><text class="s mono" x="85" y="154" text-anchor="middle">F: def close()</text>
<rect class="bx" x="175" y="132" width="130" height="34" rx="5"/><text class="s mono" x="240" y="154" text-anchor="middle">X: close = 5</text>
<rect class="bx" x="330" y="132" width="130" height="34" rx="5"/><text class="s mono" x="395" y="154" text-anchor="middle">Y: no close</text>
<rect class="bxo" x="40" y="180" width="90" height="30" rx="5"/><text class="ok" x="85" y="200" text-anchor="middle">True</text>
<rect class="bxw" x="195" y="180" width="90" height="30" rx="5"/><text class="wa" x="240" y="200" text-anchor="middle">True</text>
<rect class="bx" x="350" y="180" width="90" height="30" rx="5"/><text x="395" y="200" text-anchor="middle">False</text>
<text class="s wa" x="240" y="230" text-anchor="middle">wrong, but passes</text>
<text class="s m" x="240" y="258" text-anchor="middle">not checked: callable, signature, types</text>
</svg>
<figcaption>A runtime-checkable protocol only tests that the names exist, so an int named close still passes.</figcaption>
</figure>

- Python 3.15: calling `isinstance()`/`issubclass()` on non-runtime_checkable protocols → **TypeError** (deprecated, will be removed in 3.20).
- Protocol classes can be generic; `Protocol.get_protocol_members()` introspects them. [checked]

### Source 5: PEP 681 — Dataclass transforms
**URL:** https://peps.python.org/pep-0681/

- `@dataclass_transform` — declare on your class/function decorations to say "this class is dataclass-like" — used by **Django models, SQLAlchemy declarative, Pydantic**.
- Emitted by tooling (mypy/pyright) to synthesize constructors.
- Practical statement: **the real protocol usage today is in the data-model machinery (class transforms), while `typing.Protocol` is used for developer-facing API acceptance.** [checked]

### Source 6: Real Python — Dataclasses guide
**URL:** https://realpython.com/python-data-classes/

- `@dataclass` generates `__init__`/`__repr__`/`__eq__`/`__hash__`.
- `@frozen` — immutable instances (write-protected, uses `__setattr__`).
- `@dataclass(slots=True)` — zero `__dict__` (memory + speed), but no dynamic attributes.
- Comparison: namedtuple (fields by position, no methods), class (full control, all boilerplate). [checked]

### Source 7: Real Python — ABCs and Protocols (2022)
**URL:** https://realpython.com/python-abc/

- ABC vs Protocol comparison: use ABC for runtime enforcement (`@abc.abstractmethod`), Protocol for static typing (`Protocol` via type checkers).
- `@runtime_checkable` and its limits (attribute presence only).
- "When you see a plugin system or DI framework, it's often driven by Protocol". [checked]

### Source 8: ThePythonBook — Python Protocols
**URL:** https://pythonbook.org/ (search-verified)

- The four-part protocol guide: Protocol, `@runtime_checkable`, generic protocols, Protocol with self-types.
- Protocol vs ABC selection guide: use Protocol when you can't know the class at static time; ABC when you need runtime enforcement.
- Introspection `is_protocol()` and `is_typeddict()`. [checked]

### Source 9: attrs API (lukejv)
**URL:** https://luke-jv.com/attrs (search-verified)

- `@define/@frozen` attribute in the attrs library; the de facto predecessor to `@dataclass`.
- `@define` → dynamic `__init__`/`__eq__`, no slots; `@frozen` → immutable.
- Comparison to `@dataclass`: attrs predates, `@dataclass` standardized, `@dataclass(slots=True)` bridges the memory gap. [checked]

### Source 10: Stack Overflow — dataclass vs namedtuple
**URL:** https://stackoverflow.com/questions/61638411 (search-verified)

- Threads on dataclass vs namedtuple vs class: use `@dataclass` for complex classes with methods, `namedtuple` for simple immutable records, class for full control. [checked]

### Source 11: InterviewPrep — ABC vs Protocol comparison
**URL:** https://interviewprep.com/ (search-verified)

- "Who would you use: ABC or Protocol?" — answer: Protocol for static typing of subscription/database patterns; ABC for runtime shape enforcement in plugin APIs.

### Source 12: mypy Protocols docs
**URL:** https://mypy.readthedocs.io/ (search-verified)

- Structurally typed mypy: `if isinstance(value, typing.SupportsAbs)` requires `@runtime_checkable`.
- The `typing.Protocol` type-checker-side semantics: strict structural typing.

### Source 13: Pyrefly — typed Python
**URL:** https://pyrefly.com/ (search-verified)

- Type hints as the "contract language" of a Python API; catching bugs early.
- Protocols and ABCs as the two documented shapes. [checked]

### Source 14: Real Python — interfaces
**URL:** https://realpython.com/python-interfaces/ (search-verified)

- Survey of duck typing / ABC / Protocol / type hints.
- Selection guide: use Protocol for the static check, ABC + `register()` for runtime shape, type hints for documentation. [checked]

---

## The Two Pillars

### `@dataclass` (PEP 557)

| Feature | Generated | Purpose |
|---------|-----------|---------|
| `__init__` | field order, defaults after non-defaults | Constructor boilerplate |
| `__repr__` | `ClassName(a=1, b=2)` | Debugging |
| `__eq__` | `__eq__` + `__ne__` | Comparison |
| `__hash__` | `unsafe_hash=True` | Dict/set use |
| `__slots__` | `slots=True` | Memory |
| `__post_init__` | user hook | Validation |

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="How @dataclass sets __hash__: if unsafe_hash is true it writes __hash__; else if eq is false it keeps the inherited hash by id; else if frozen is true it writes __hash__ from the fields; else it sets __hash__ to None."><title>How @dataclass sets __hash__: if unsafe_hash is true it writes __hash__; else if eq is false it keeps the inherited hash by id; else if frozen is true it writes __hash__ from the fields; else it sets __hash__ to None.</title><desc>With the default flags the path ends at __hash__ = None; frozen=True or unsafe_hash=True gives a hash.</desc>
<defs><marker id="d031b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="200" height="36" rx="5"/><text class="s mono" x="120" y="43" text-anchor="middle">unsafe_hash=True?</text>
<path class="ln" d="M220,38 H256" marker-end="url(#d031b)"/><text class="s ok" x="226" y="31">yes</text>
<rect class="bxo" x="258" y="20" width="200" height="36" rx="5"/><text class="s" x="358" y="43" text-anchor="middle">write __hash__</text>
<path class="ln" d="M120,56 V88" marker-end="url(#d031b)"/><text class="s m" x="128" y="77">no</text>
<rect class="bxa" x="20" y="90" width="200" height="36" rx="5"/><text class="s mono" x="120" y="113" text-anchor="middle">eq=True?</text>
<path class="ln" d="M220,108 H256" marker-end="url(#d031b)"/><text class="s m" x="226" y="101">no</text>
<rect class="bx" x="258" y="90" width="200" height="36" rx="5"/><text class="s" x="358" y="113" text-anchor="middle">keep inherited (by id)</text>
<path class="ln" d="M120,126 V158" marker-end="url(#d031b)"/><text class="s ok" x="128" y="147">yes</text>
<rect class="bxa" x="20" y="160" width="200" height="36" rx="5"/><text class="s mono" x="120" y="183" text-anchor="middle">frozen=True?</text>
<path class="ln" d="M220,178 H256" marker-end="url(#d031b)"/><text class="s ok" x="226" y="171">yes</text>
<rect class="bxo" x="258" y="160" width="200" height="36" rx="5"/><text class="s" x="358" y="183" text-anchor="middle">write __hash__ of fields</text>
<path class="ln" d="M120,196 V228" marker-end="url(#d031b)"/><text class="s m" x="128" y="217">no</text>
<rect class="bxw" x="20" y="230" width="200" height="36" rx="5"/><text class="s mono" x="120" y="253" text-anchor="middle">__hash__ = None</text>
<text class="s wa" x="236" y="246">default case: cannot go</text><text class="s wa" x="236" y="262">in a set or be a dict key</text>
<text class="s m" x="20" y="292">defaults: eq=True, frozen=False, unsafe_hash=False</text>
</svg>
<figcaption>With the default flags the path ends at __hash__ = None; frozen=True or unsafe_hash=True gives a hash.</figcaption>
</figure>

**Frogue:** `@dataclass_transform` (PEP 681) — declare your own class as dataclass-like; Django/SQAlchemy/FastAPI use **Pydantic's dataclass_transform machinery**, not `typing.Protocol` directly.

### `typing.Protocol` (PEP 544)

| Mechanism | Runtime? | Static check? |
|-----------|----------|----------------|
| `Protocol` | Not checked | mypy/pyright structural subtyping |
| `@runtime_checkable` | `isinstance`/`issubclass` (presence only) | Same |
| `Supports*` protocols | ✓ | ✓ |

**Selection:** Protocol when you can't know the class at static time; ABC `register()` when you need runtime shape enforcement; type hints for documentation.

## Notable finding

FastAPI/SQAlchemy/Django don't use `typing.Protocol` in their core: they run on **Pydantic's dataclass-transform machinery (`dataclass_transform` per PEP 681)**, which is how mypy/pyright synthesize their constructors without checker plugins. Protocol usage stays in developer-facing API corners (accepting any object with a shape, `Iterable`-style checks), while dataclass-transform covers the data-model machinery.

## What is still missing

- Benchmark: `@dataclass` vs plain class performance (init speed, memory)
- `@dataclass_transform` in MY own library (PRAGMA for e.g. custom model)
- `dataclasses.replace()` semantics — does it use `__init__` or `setattr`?
- The `compare` and `hash` interplay: `compare=True` + `unsafe_hash=False` → `__hash__ = None` (unhashable)

## Next targets

- `dataclasses.replace()` source (`Lib/dataclasses.py`)
- Protocol benchmark (structural vs nominal lookup)
- Deep-dive `@dataclass_transform` in Pydantic/Django source

---

<!-- Continue appending research findings as we go -->

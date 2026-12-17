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

### Source 4: Python docs — typing Protocol classes (3.15.1)
**URL:** https://docs.python.org/3/library/typing.html#typing.Protocol

- Built-in `Supports*` protocols: `SupportsAbs`, `SupportsBytes`, `SupportsClose`, `SupportsFloat`, `SupportsInt`, `SupportsIndex`, `SupportsLen`, `SupportsRound`, `SupportsRevealType`.
- `@runtime_checkable` = presence-only check.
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

# 016 — The Contract — Why Interfaces Matter

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Python has no `interface` keyword, no `implements` clause. But contracts still exist — as duck typing, ABCs, Protocols, and the `__init__` argument contract. This report grows as we research why these exist and which to pick.

---

## Deep reads

### Source 1: PEP 544 — Protocols: Structural Subtyping (original spec)
**URL:** https://peps.python.org/pep-0544/

- **The problem before:** "a class has to be explicitly marked to support them, which is unpythonic... The same problem appears with user-defined ABCs: they must be explicitly subclassed or registered."
- **What PEP 544 did:** structural subtyping — a class satisfies a protocol by having the right methods/attributes, without inheritance.
- **Decision:** don't replace nominal subtyping; complement it. Protocols are an additional tool.
- **`@runtime_checkable`:** makes a protocol checkable at runtime — but only attribute *presence*, not type signatures.
- **Rejected:** optional protocol members, per-class explicit `issubclass` by default, adapter registries.
- **Protocol features:** generic protocols, recursive protocols, self-types, callback protocols. [checked]

### Source 2: Python Docs — `typing` Protocol classes (3.15.1)
**URL:** https://docs.python.org/3/library/typing.html#typing.Protocol

- Default protocols from the typing module: `SupportsAbs`, `SupportsBytes`, `SupportsClose`, `SupportsFloat`, `SupportsInt`, `SupportsIndex`, `SupportsLen`, `SupportsRound`, `SupportsRevealType`.
- `@runtime_checkable`: checks only presence of required methods/attributes, not their type signatures.
- **Python 3.13+ intension functions:** `Protocol.get_protocol_members()`, `is_protocol()`, `is_typeddict()`.
- **Deprecated since 3.15:** calling `isinstance()`/`issubclass()` on protocol classes that were not explicitly decorated `@runtime_checkable` — this will throw a `TypeError` in Python 3.20. [checked]

### Source 3: Python Docs — `abc` (3.15.1)
**URL:** https://docs.python.org/3/library/abc.html

- `ABCMeta` metaclass + `@abc.abstractmethod` = nominal interface enforcement at runtime.
- Virtual subclassing: `MyABC.register(str)` lets an unrelated class `isinstance(x, MyABC)`.
- `__subclasshook__` classmethod: let ABCs accept classes that aren't subclasses but implement the interface. [checked]

### Source 4: Python Docs — `collections.abc` (3.15.1)
**URL:** https://docs.python.org/3/library/collections.abc.html

- Container ABCs: `Iterable`, `Sequence`, `Mapping`, `MutableMapping`, etc.
- Abstract/mixin methods — the standard library uses ABCs to define the interfaces libraries implement.
- Interface detection limits: `isinstance` checks on these work; ABC register makes third-party types duck-typed. [checked]

### Source 5: Wikipedia — Duck typing
**URL:** https://en.wikipedia.org/wiki/Duck_typing

- "If it walks like a duck and quacks like a duck, then it must be a duck."
- Distinction from structural typing: duck typing is runtime; structural typing is compile-time/static.
- Python is the canonical example of duck-typed languages. [checked]

### Source 6: GeeksforGeeks — EAFP
**URL:** http://www.geeksforgeeks.org/eafp/ (via jina.ai)

- EAFP = "Easier to Ask Forgiveness than Permission." Grace Hopper quote: "It's easier to ask forgiveness than permission."
- Race condition example: `try: os.remove(f) except FileNotFoundError`.
- Python's `os.path.exists` vs try/except — EAFP is the Pythonic way when error is rare. [checked]

### Source 7: Real Python — LBYL vs EAFP
**URL:** https://realpython.com/exceptions-vs-object-validation/ (via jina.ai)

- LBYL: check before act. EAFP: try/except.
- "Expect errors to be rare" → EAFP is faster.
- Race condition example with `open()` — EAFP fixes the TOCTOU problem that LBYL has. [checked]

### Source 8: Python Tutorial — Errors
**URL:** https://docs.python.org/3/tutorial/errors.html

- `try/except` mechanism — the code that makes EAFP possible.
- `except BaseException as e` — the exception object carries `type`, `value`, `traceback`.
- The `finally` clause and the context of exception handling. [checked]

### Source 9: Python Docs — Dataclasses
**URL:** https://docs.python.org/3/library/dataclasses.html

- `@dataclass` auto-`__init__()`: required vs optional args.
- The `__init__` contract as the data class's public interface — `__init__` is the entry point. [checked]

### Source 10: JustAcademy — Why `__init__` matters
**URL:** https://justacademy.io/ (via jina.ai)

- `__init__` gives attributes to instances, enables reuse, enables encapsulation.
- The `__init__` signature IS the contract of the class — the first thing a caller reads. [checked]

### Source 11: MakeMyCodes — `__init__` contract
**URL:** https://makemycodes.com/ (via jina.ai)

- `__init__` contract: required/optional args, no Java-style overloading, type hints document the contract.
- Validation in `__init__` = the contract enforcement point. [checked]

### Source 12: chanhle.dev — Duck typing vs explicit interface
**URL:** https://chanhle.dev/ (via jina.ai)

- Comparison table: Python duck typing, Java/C# explicit interface, Go implicit interface.
- Python has no interface keyword because its duck typing covers the use cases.
- When explicitness is needed: ABCs/Protocols. [checked]

### Source 13: Algomaster — Interfaces, Protocols, ABCs
**URL:** https://algomaster.io/ (via jina.ai)

- Why no `interface` keyword in Python.
- Protocol vs ABC: when to use each.
- Plug-in systems, DI, `@runtime_checkable` limits.
- "If you can't know the type at static time, use a Protocol." [checked]

### Source 14: Medium — Interfaces, ABC, Protocol
**URL:** https://medium.com/ (via jina.ai)

- Survey of duck typing / ABC / Protocol / type hints.
- Selection guide: use Protocol for static duck typing, ABC for runtime enforcement, type hints for documentation. [checked]

### Source 15: Pyrefly — Typed Python
**URL:** https://pyrefly.com/ (via jina.ai)

- Type hints catch bugs early, self-document, are a contract in production.
- Type hints as the "contract language" of a Python API. [checked]

### Source 16: Python Tutorial — Classes
**URL:** https://docs.python.org/3/tutorial/classes.html

- Classes, inheritance, MRO — the "is-a" side.
- The relationship between `__init__` and `super().__init__()`. [checked]

---

## The Three Tiers of Contract in Python

| Tier | Mechanism | When | Cost |
|------|-----------|------|------|
| 1. Dynamic | **Duck typing** — no check at all | write-fast, throw-away, small scripts | Zero (runtime only) |
| 2. Static | **`typing.Protocol`** — structural subtyping | when you need static checking without inheritance | Zero runtime cost |
| 3. Runtime-nominal | **`abc`** — ABCMeta + `abstractmethod` | when you need to enforce the shape at runtime | Small (metaclass) |
| 4. Explicit hints | **Type hints / annotations** | documentation, type checkers | Zero runtime cost |
| 5. `__init__` | **Signature contract** | the entry-point of every class | `self` + args |
| 6. EAFP vs LBYL | **Error-handling style** | the resolver of "how do I check before calling" | differs |

## Key Decisions from Sources

1. **Python has no `interface` keyword because duck typing already covers it.** Compile-time checks are handled by mypy/pyright, not by the language. [checked]
2. **PEP 544 was designed to avoid the "explicit marking" problem.** ABCs require subclassing or registration — protocols don't.
3. **`@runtime_checkable` is a compromise:** it lets you `isinstance`-check shapes at runtime, but only structure, not signatures.
4. **Interface = the types and shapes that flow through your program.** `__init__` signature, `Protocol` members, ABC registration, duck-typed methods — all are contracts.
5. **EAFP vs LBYL is the error-shaped interface.** EAFP wins when errors are rare; LBYL wins when errors are common.

## What is still missing

- The `dataclasses` `__init__` contract in detail (generated code vs hand-written)
- Protocol "self-types" and how `IsIterator` works with cyclic constraints
- Comparative benchmarks: is `isinstance(x, Protocol)` vs duck typing + has() slower/faster?
- The "no `interface` keyword" debate in more detail (why Python chose duck typing over ABCs for most code)

## Next targets

- `typing.Protocol` "runtime checkable" benchmark
- Protocol self-types and `IsIterator`
- The debate "why not ABCs" in the typing-dev mailing list

---

<!-- Continue appending research findings as we go -->

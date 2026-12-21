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

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Left: with an ABC, class File must subclass Closer or be registered, and isinstance then returns True. Right: with a Protocol, class File only needs a close method; it never names Closer and a type checker accepts it by shape."><title>Left: with an ABC, class File must subclass Closer or be registered, and isinstance then returns True. Right: with a Protocol, class File only needs a close method; it never names Closer and a type checker accepts it by shape.</title><desc>An ABC needs File to declare the link; a Protocol only checks that File has the same methods, so no import or base class is needed.</desc>
<defs><marker id="d023a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two ways File can count as a Closer</text>
<text class="s ac" x="20" y="48">ABC: nominal</text>
<text class="s ok" x="250" y="48">Protocol: structural</text>
<rect class="bxa" x="20" y="56" width="210" height="66" rx="6"/>
<text class="s mono" x="30" y="76">class Closer(ABC):</text>
<text class="s mono" x="42" y="94">@abstractmethod</text>
<text class="s mono" x="42" y="112">def close(self)</text>
<rect class="bx" x="20" y="176" width="210" height="48" rx="6"/>
<text class="s mono" x="30" y="196">class File(Closer):</text>
<text class="s mono" x="42" y="214">def close(self)</text>
<path class="la" d="M125,174 V126" marker-end="url(#d023a)"/>
<text class="s ac" x="133" y="146">subclass or</text>
<text class="s ac" x="133" y="162">.register()</text>
<rect class="bxo" x="250" y="56" width="210" height="48" rx="6"/>
<text class="s mono" x="260" y="76">class Closer(Protocol):</text>
<text class="s mono" x="272" y="94">def close(self)</text>
<rect class="bx" x="250" y="176" width="210" height="48" rx="6"/>
<text class="s mono" x="260" y="196">class File:</text>
<text class="s mono" x="272" y="214">def close(self)</text>
<path class="lo dash" d="M355,106 V174"/>
<text class="s ok" x="363" y="146">same shape,</text>
<text class="s ok" x="363" y="162">no link</text>
<text class="s m" x="20" y="252">File must name Closer</text>
<text class="s m" x="250" y="252">File never names Closer</text>
<text class="s mono" x="20" y="282">isinstance(f, Closer)</text>
<text class="s m" x="20" y="300">True, at runtime</text>
<text class="s mono" x="250" y="282">def use(c: Closer)</text>
<text class="s m" x="250" y="300">mypy/pyright accept File</text>
</svg>
<figcaption>An ABC needs File to declare the link; a Protocol only checks that File has the same methods, so no import or base class is needed.</figcaption>
</figure>

### Source 2: Python Docs — `typing` Protocol classes (3.15.1)
**URL:** https://docs.python.org/3/library/typing.html#typing.Protocol

- Default protocols from the typing module: `SupportsAbs`, `SupportsBytes`, `SupportsClose`, `SupportsFloat`, `SupportsInt`, `SupportsIndex`, `SupportsLen`, `SupportsRound`, `SupportsRevealType`.
- `@runtime_checkable`: checks only presence of required methods/attributes, not their type signatures.
- **Python 3.13+ intension functions:** `Protocol.get_protocol_members()`, `is_protocol()`, `is_typeddict()`.
- **Deprecated since 3.15:** calling `isinstance()`/`issubclass()` on protocol classes that were not explicitly decorated `@runtime_checkable` — this will throw a `TypeError` in Python 3.20. [checked]

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="isinstance against a runtime_checkable Closer protocol: a class with close() gives True, a class with close(self, a, b, c) also gives True, a class with close = 5 also gives True, and a class with no close gives False. Without the decorator, isinstance raises TypeError."><title>isinstance against a runtime_checkable Closer protocol: a class with close() gives True, a class with close(self, a, b, c) also gives True, a class with close = 5 also gives True, and a class with no close gives False. Without the decorator, isinstance raises TypeError.</title><desc>A runtime-checkable protocol only asks whether the attribute exists, so wrong signatures and even non-methods still pass.</desc>
<text class="h" x="20" y="22">isinstance(obj, Closer) checks names only</text>
<text class="s m" x="20" y="44">Closer is @runtime_checkable, needs close()</text>
<text class="s m" x="20" y="70">class body</text><text class="s m" x="332" y="70" text-anchor="middle">result</text>
<text class="s mono" x="20" y="96">def close(self)</text><rect class="bxo" x="300" y="79" width="64" height="24" rx="12"/><text class="s ok" x="332" y="96" text-anchor="middle">True</text><text class="s m" x="374" y="96">right</text>
<text class="s mono" x="20" y="128">def close(self, a, b, c)</text><rect class="bxw" x="300" y="111" width="64" height="24" rx="12"/><text class="s wa" x="332" y="128" text-anchor="middle">True</text><text class="s m" x="374" y="128">wrong args</text>
<text class="s mono" x="20" y="160">close = 5</text><rect class="bxw" x="300" y="143" width="64" height="24" rx="12"/><text class="s wa" x="332" y="160" text-anchor="middle">True</text><text class="s m" x="374" y="160">not callable</text>
<text class="s mono" x="20" y="192">(no close)</text><rect class="bx" x="300" y="175" width="64" height="24" rx="12"/><text class="s " x="332" y="192" text-anchor="middle">False</text><text class="s m" x="374" y="192">missing</text>
<path class="gr" d="M20,208 H460"/>
<text class="s wa" x="20" y="234">no decorator: isinstance raises TypeError</text>
</svg>
<figcaption>A runtime-checkable protocol only asks whether the attribute exists, so wrong signatures and even non-methods still pass.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="LBYL: the code checks that f exists, another process deletes f, then open(f) raises FileNotFoundError. EAFP: try open(f) and catch FileNotFoundError in one step, so there is no gap to race."><title>LBYL: the code checks that f exists, another process deletes f, then open(f) raises FileNotFoundError. EAFP: try open(f) and catch FileNotFoundError in one step, so there is no gap to race.</title><desc>Between the LBYL check and the act, the world can change; EAFP just tries and handles the failure, so there is no window.</desc>
<defs><marker id="d023b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d023c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Check-then-act leaves a gap</text>
<text class="s wa" x="20" y="48">LBYL (time ↓)</text>
<text class="s ok" x="260" y="48">EAFP</text>
<rect class="bx" x="20" y="56" width="210" height="32" rx="5"/><text class="s mono" x="125" y="77" text-anchor="middle">os.path.exists(f)</text>
<path class="ln" d="M125,88 V104" marker-end="url(#d023b)"/>
<rect class="bxw dash" x="20" y="108" width="210" height="32" rx="5"/><text class="s wa" x="125" y="129" text-anchor="middle">other process deletes f</text>
<path class="ln" d="M125,140 V156" marker-end="url(#d023b)"/>
<rect class="bx" x="20" y="160" width="210" height="32" rx="5"/><text class="s mono" x="125" y="181" text-anchor="middle">open(f)</text>
<path class="lw" d="M125,192 V208" marker-end="url(#d023c)"/>
<rect class="bxw" x="20" y="212" width="210" height="32" rx="5"/><text class="s wa" x="125" y="233" text-anchor="middle">FileNotFoundError</text>
<text class="s m" x="20" y="270">the check was true, then false</text>
<rect class="bxa" x="260" y="56" width="200" height="72" rx="6"/>
<text class="s mono" x="270" y="78">try: open(f)</text>
<text class="s mono" x="270" y="98">except FileNotFound…:</text>
<text class="s mono" x="282" y="118">handle it</text>
<path class="ln" d="M360,128 V156" marker-end="url(#d023b)"/>
<rect class="bxo" x="260" y="160" width="200" height="32" rx="5"/><text class="s ok" x="360" y="181" text-anchor="middle">one step, no gap</text>
<text class="s m" x="260" y="216">fast when errors are rare</text>
</svg>
<figcaption>Between the LBYL check and the act, the world can change; EAFP just tries and handles the failure, so there is no window.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 304" role="img" aria-label="Decision tree: if the shape must be enforced at runtime, use an ABC with abstractmethod. Else, if you want static checks without inheritance, use typing.Protocol. Else use duck typing with type hints as documentation."><title>Decision tree: if the shape must be enforced at runtime, use an ABC with abstractmethod. Else, if you want static checks without inheritance, use typing.Protocol. Else use duck typing with type hints as documentation.</title><desc>Two questions pick the tool: runtime enforcement means an ABC; static checks without inheritance mean a Protocol; otherwise plain duck typing.</desc>
<defs><marker id="d023d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d023e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Which contract to pick</text>
<rect class="bx" x="60" y="38" width="360" height="36" rx="18"/><text x="240" y="61" text-anchor="middle">enforce the shape at runtime?</text>
<path class="la" d="M90,74 V196" marker-end="url(#d023e)"/><text class="s ac" x="96" y="96">yes</text>
<path class="ln" d="M330,74 V106" marker-end="url(#d023d)"/><text class="s m" x="336" y="94">no</text>
<rect class="bx" x="170" y="110" width="290" height="36" rx="18"/><text class="s" x="315" y="132" text-anchor="middle">static check, no inheritance?</text>
<path class="la" d="M240,146 V196" marker-end="url(#d023e)"/><text class="s ac" x="246" y="172">yes</text>
<path class="ln" d="M390,146 V196" marker-end="url(#d023d)"/><text class="s m" x="396" y="172">no</text>
<rect class="bxa" x="20" y="200" width="140" height="46" rx="6"/><text class="s mono" x="90" y="219" text-anchor="middle">abc.ABC</text><text class="s" x="90" y="237" text-anchor="middle">abstractmethod</text>
<rect class="bxa" x="170" y="200" width="140" height="46" rx="6"/><text class="s mono" x="240" y="219" text-anchor="middle">typing.Protocol</text><text class="s" x="240" y="237" text-anchor="middle">structural</text>
<rect class="bx" x="320" y="200" width="140" height="46" rx="6"/><text class="s" x="390" y="219" text-anchor="middle">duck typing</text><text class="s" x="390" y="237" text-anchor="middle">+ hints as docs</text>
<text class="s wa" x="90" y="264" text-anchor="middle">small cost</text>
<text class="s ok" x="240" y="264" text-anchor="middle">0 runtime cost</text>
<text class="s ok" x="390" y="264" text-anchor="middle">0 cost</text>
<text class="s m" x="20" y="294">Protocol + @runtime_checkable: isinstance on names only</text>
</svg>
<figcaption>Two questions pick the tool: runtime enforcement means an ABC; static checks without inheritance mean a Protocol; otherwise plain duck typing.</figcaption>
</figure>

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

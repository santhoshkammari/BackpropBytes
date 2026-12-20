# 018 — Composition: When You're Building Your Own Thing

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Composition means an object holds other objects and gets its work done by sending them messages. When the code is yours, you own both sides of every seam: the caller that wires the parts and the small objects that each do one job. The alternative default, inheriting from a base you wrote, puts every subclass in one shared namespace and one MRO. This note is about what composition is inside Python (references, attribute lookup, protocols, lifetime) and the rules that follow from it.

---

## Deep reads

### Source 1: PEP 544 — Protocols: Structural subtyping
**URL:** https://peps.python.org/pep-0544/

- The problem: an ABC "has to be explicitly marked" by subclassing or registering; structural subtyping removes that requirement.
- A protocol is a shape: `X` is a subtype of protocol `P` if and only if `X` implements all protocol members of `P` with compatible types.
- Protocols are **static**: "At runtime, protocol classes will be simple ABCs." No runtime semantics are imposed on annotations.
- `@runtime_checkable` opts into `isinstance` checks, but they only test that member names exist, not their signatures. The PEP itself shows a `common_method_name` with the wrong signature passing the check and then raising `TypeError`.
- Explicit subclassing of a protocol is allowed but "not necessary": a class, or even a module, can satisfy one without importing it.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A Loader protocol requires one method, load. CsvLoader, FakeLoader and Caching each define load, so a type checker accepts all three as Loader even though none of them imports or inherits it. At runtime nothing is checked: calling part.load is a plain attribute lookup.">
<defs><marker id="d018a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="20" text-anchor="middle">A Protocol is a shape, not a base class</text>
<rect class="bxa" x="140" y="36" width="200" height="56" rx="6"/>
<text x="240" y="58" text-anchor="middle">Loader (Protocol)</text>
<text class="s mono" x="240" y="78" text-anchor="middle">def load() -> list[str]</text>
<path class="lo dash" d="M85,196 L200,94" marker-end="url(#d018a)"/>
<path class="lo dash" d="M240,196 V94" marker-end="url(#d018a)"/>
<path class="lo dash" d="M395,196 L280,94" marker-end="url(#d018a)"/>
<text class="s m" x="240" y="176" text-anchor="middle">matches the shape: no import, no subclass</text>
<rect class="bx" x="20" y="198" width="130" height="46" rx="5"/>
<text x="85" y="218" text-anchor="middle">CsvLoader</text>
<text class="s mono m" x="85" y="236" text-anchor="middle">load()</text>
<rect class="bx" x="175" y="198" width="130" height="46" rx="5"/>
<text x="240" y="218" text-anchor="middle">FakeLoader</text>
<text class="s mono m" x="240" y="236" text-anchor="middle">load()</text>
<rect class="bx" x="330" y="198" width="130" height="46" rx="5"/>
<text x="395" y="218" text-anchor="middle">Caching</text>
<text class="s mono m" x="395" y="236" text-anchor="middle">load()</text>
<text class="s wa" x="240" y="268" text-anchor="middle">runtime: nothing is checked; part.load() is all that happens</text>
</svg>
<figcaption>All three classes satisfy Loader by having load, and none of them inherits it; at runtime the only thing that happens is the call part.load().</figcaption>
</figure>

### Source 2: Python docs — Descriptor guide (what `self.loader.load()` really does)
**URL:** https://docs.python.org/3/howto/descriptor.html

- Instance lookup order: "data descriptors ... followed by instance variables, then non-data descriptors, then class variables, and lastly `__getattr__()`".
- Functions are non-data descriptors: `part.load` finds the function in `CsvLoader.__dict__` and binds it into a method. That binding is where `self` comes from.
- Composition adds no new lookup rule. `self.loader` is a plain instance-variable lookup, and `loader.load` is a second ordinary lookup on a different object.
- `__getattr__` runs only when `__getattribute__` raises `AttributeError`, so a forwarding `__getattr__` also hides typos.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Left: inheritance chains SalaryEmployee, Employee and object in one MRO, so one self is shared along the chain. Right: a Report instance's __dict__ holds three references to separate parts, CsvLoader, Markdown and Console, each with its own type and attributes; Report's own MRO is only Report and object.">
<defs><marker id="d018b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d018c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="20" text-anchor="middle">Inheritance</text>
<text class="h" x="360" y="20" text-anchor="middle">Composition</text>
<rect class="bx" x="40" y="36" width="160" height="32" rx="5"/><text x="120" y="57" text-anchor="middle">SalaryEmployee</text>
<path class="la" d="M120,68 V88" marker-end="url(#d018b)"/>
<text class="s ac" x="128" y="82">is a</text>
<rect class="bx" x="40" y="92" width="160" height="32" rx="5"/><text x="120" y="113" text-anchor="middle">Employee</text>
<path class="la" d="M120,124 V144" marker-end="url(#d018b)"/>
<text class="s ac" x="128" y="138">is a</text>
<rect class="bx" x="40" y="148" width="160" height="32" rx="5"/><text x="120" y="169" text-anchor="middle">object</text>
<text class="s m" x="120" y="204" text-anchor="middle">one self shared by the chain</text>
<text class="s m" x="120" y="222" text-anchor="middle">e.name walks the MRO</text>
<line class="gr" x1="240" y1="8" x2="240" y2="296"/>
<rect class="bxa" x="258" y="36" width="204" height="92" rx="6"/>
<text x="360" y="56" text-anchor="middle">Report instance</text>
<text class="s mono" x="270" y="78">loader      -> 0x1</text>
<text class="s mono" x="270" y="96">formatter   -> 0x2</text>
<text class="s mono" x="270" y="114">destination -> 0x3</text>
<path class="ln" d="M360,128 V146" marker-end="url(#d018c)"/>
<path class="gr" d="M292,148 H438"/>
<path class="ln" d="M292,148 V168" marker-end="url(#d018c)"/>
<path class="ln" d="M365,148 V168" marker-end="url(#d018c)"/>
<path class="ln" d="M438,148 V168" marker-end="url(#d018c)"/>
<rect class="bx" x="258" y="170" width="68" height="42" rx="5"/><text class="s" x="292" y="188" text-anchor="middle">CsvLoader</text><text class="s mono m" x="292" y="204" text-anchor="middle">path</text>
<rect class="bx" x="331" y="170" width="68" height="42" rx="5"/><text class="s" x="365" y="188" text-anchor="middle">Markdown</text><text class="s mono m" x="365" y="204" text-anchor="middle">format</text>
<rect class="bx" x="404" y="170" width="68" height="42" rx="5"/><text class="s" x="438" y="188" text-anchor="middle">Console</text><text class="s mono m" x="438" y="204" text-anchor="middle">send</text>
<text class="s m" x="360" y="240" text-anchor="middle">each part has its own type</text>
<text class="s m" x="360" y="258" text-anchor="middle">and its own attributes</text>
<text class="s mono m" x="360" y="282" text-anchor="middle">vars(r): 3 entries</text>
<text class="s mono m" x="360" y="298" text-anchor="middle">mro: (Report, object)</text>
</svg>
<figcaption>Inheritance shares one self across a chain of classes; composition keeps the parts as separate objects referenced from the instance dictionary, outside Report's MRO.</figcaption>
</figure>

### Source 3: Python docs — dataclasses
**URL:** https://docs.python.org/3/library/dataclasses.html

- The generated `__init__` just assigns each field: `self.name = name`. A part passed in is stored as a reference, never copied.
- `default_factory` is called per instance. A mutable default is rejected with `ValueError` (3.11+: anything unhashable).
- `eq=True` and `repr=True` include every field by default, so parts leak into `==` and into log lines. `field(compare=False, repr=False)` excludes one.
- `frozen=True` blocks rebinding fields but is shallow: a list inside a frozen dataclass can still change.

### Source 4: Hynek Schlawack — Subclassing in Python Redux
**URL:** https://hynek.me/articles/python-subclassing-redux/

- Three kinds of subclassing that should never mix: code sharing (bad), interfaces or ADTs (optional), specialization (good).
- Interfaces do not need inheritance: with `typing.Protocol`, `FooReader` "doesn't know that the `Reader` protocol exists at all".
- Two ways out of a template method: "Wrap the class" (store it in an attribute and delegate) or "Parametrize behavior".
- The `TrackingRepository` case: wrapping a `Repository` in another `Repository` gives a clear flow, at the cost of `self._repo.add_product()` instead of `self._add_product()`.
- Composition "mechanically forces discipline on you" even when it is clunkier; reading clarity favours it.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Nested wrappers: Caching contains Retrying, which contains CsvLoader, which holds a path. The load call goes inward from the outside and the rows come back outward, and every layer satisfies the Loader protocol, so Report cannot tell how deep the stack is.">
<defs><marker id="d018d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d018e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="20" text-anchor="middle">Wrappers stack, and every layer is a Loader</text>
<rect class="bxa" x="70" y="40" width="350" height="240" rx="8"/>
<text x="82" y="62">Caching</text>
<text class="s m" x="408" y="62" text-anchor="end">load()</text>
<rect class="bx" x="105" y="80" width="280" height="160" rx="8"/>
<text x="117" y="102">Retrying</text>
<text class="s m" x="373" y="102" text-anchor="end">load()</text>
<rect class="bxo" x="140" y="120" width="210" height="80" rx="8"/>
<text x="152" y="142">CsvLoader</text>
<text class="s m" x="338" y="142" text-anchor="end">load()</text>
<text class="s mono" x="245" y="172" text-anchor="middle">path = sales.csv</text>
<path class="la" d="M35,60 V260" marker-end="url(#d018d)"/>
<path class="lo" d="M445,260 V60" marker-end="url(#d018e)"/>
<text class="s ac" x="35" y="296" text-anchor="middle">load() in</text>
<text class="s ok" x="445" y="296" text-anchor="middle">rows out</text>
<text class="s mono m" x="240" y="326" text-anchor="middle">Report(Caching(Retrying(CsvLoader(path))), ...)</text>
</svg>
<figcaption>Each wrapper holds the next one and exposes the same load method, so the caller sees one Loader while the call travels down and the rows travel back up.</figcaption>
</figure>

### Source 5: Real Python — Inheritance and Composition
**URL:** https://realpython.com/inheritance-composition-python/

- Inheritance models is-a; composition models has-a: "a class `Composite` can contain an object of another class `Component`".
- Duck typing: `PayrollSystem` works with `DisgruntledEmployee` because it only needs `.id`, `.name`, `.calculate_payroll()`.
- The class explosion problem: one more axis of behaviour multiplies the number of subclasses.
- The rule of thumb: inherit to reuse an implementation and model is-a; implement an interface to be reused.

### Source 6: Redowan Delowar — Escaping the template pattern hellscape
**URL:** https://rednafi.com/python/escape-template-pattern/

- The template pattern is infectious: an ABC with abstract methods, concrete methods that call them, and users who must subclass to get the concrete methods.
- Three costs: elusive public API, namespace pollution, and "goose chase program flow" (base calls subclass, subclass calls base).
- The fix: split responsibilities, define `Protocol` shapes, inject them into a final dataclass: `Webhook(message, retriever, dispatcher)`.
- Trade-off: wiring is more verbose, and `self.retriever.get_url()` is two attribute accesses instead of one.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: in the template pattern, Base.send calls self.get_url, which resolves to the subclass Webhook.get_url, and the result goes back into the base. Right: in composition, Report.run calls loader.load, then formatter.format, then destination.send, each call naming its receiver in a straight line.">
<defs><marker id="d018f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d018g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d018h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="20" text-anchor="middle">Template pattern</text>
<text class="h" x="360" y="20" text-anchor="middle">Composition</text>
<rect class="bxa" x="20" y="36" width="200" height="34" rx="5"/><text class="mono" x="120" y="58" text-anchor="middle">Base.send()</text>
<path class="la" d="M120,70 V94" marker-end="url(#d018g)"/>
<rect class="bx" x="20" y="96" width="200" height="34" rx="5"/><text class="mono" x="120" y="118" text-anchor="middle">self.get_url()</text>
<path class="la" d="M120,130 V154" marker-end="url(#d018g)"/>
<rect class="bxo" x="20" y="156" width="200" height="34" rx="5"/><text class="mono" x="120" y="178" text-anchor="middle">Webhook.get_url()</text>
<path class="lw" d="M220,173 H232 V53 H222" marker-end="url(#d018h)"/>
<text class="s m" x="120" y="214" text-anchor="middle">caller to base to subclass</text>
<text class="s m" x="120" y="232" text-anchor="middle">and back into the base</text>
<line class="gr" x1="240" y1="8" x2="240" y2="270"/>
<rect class="bxa" x="260" y="36" width="140" height="32" rx="5"/><text class="mono" x="330" y="57" text-anchor="middle">Report.run()</text>
<path class="la" d="M330,68 V84" marker-end="url(#d018g)"/>
<rect class="bx" x="260" y="86" width="140" height="32" rx="5"/><text class="mono" x="330" y="107" text-anchor="middle">loader.load()</text>
<text class="s mono m" x="408" y="107">list[str]</text>
<path class="la" d="M330,118 V134" marker-end="url(#d018g)"/>
<rect class="bx" x="260" y="136" width="140" height="32" rx="5"/><text class="mono" x="330" y="157" text-anchor="middle">formatter.format()</text>
<text class="s mono m" x="408" y="157">str</text>
<path class="la" d="M330,168 V184" marker-end="url(#d018g)"/>
<rect class="bx" x="260" y="186" width="140" height="32" rx="5"/><text class="mono" x="330" y="207" text-anchor="middle">destination.send()</text>
<text class="s mono m" x="408" y="207">None</text>
<text class="s m" x="330" y="240" text-anchor="middle">each call names its receiver</text>
<text class="s m" x="330" y="258" text-anchor="middle">self.loader.load() is explicit</text>
</svg>
<figcaption>The template pattern sends control back and forth between base and subclass; composition is a straight chain where every call says which part it is talking to.</figcaption>
</figure>

### Source 7: Refactoring Guru — Strategy
**URL:** https://refactoring.guru/design-patterns/strategy

- The context "maintains a reference to one of the concrete strategies" and talks to it only through the strategy interface.
- Composition changes behaviour at the object level, at runtime; Template Method changes it at the class level.
- Pros: swap at runtime, isolate implementation details, "replace inheritance with composition". Cons: overkill when there are only a couple of algorithms that rarely change.

---

## Code that runs

A report pipeline is the canonical case: read rows, format them, send them. Each job is a small class with one method, and `Report` only knows the three shapes.

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

class Loader(Protocol):
    def load(self) -> list[str]: ...

class Formatter(Protocol):
    def format(self, rows: list[str]) -> str: ...

class Destination(Protocol):
    def send(self, text: str) -> None: ...

@dataclass(frozen=True)
class CsvLoader:
    path: Path
    def load(self) -> list[str]:
        return [r for r in self.path.read_text().splitlines() if r]

@dataclass(frozen=True)
class Markdown:
    def format(self, rows: list[str]) -> str:
        return "\n".join(f"- {r}" for r in rows)

@dataclass(frozen=True)
class Console:
    def send(self, text: str) -> None:
        print(text)

@dataclass(frozen=True)
class Report:
    loader: Loader
    formatter: Formatter
    destination: Destination
    def run(self) -> None:
        self.destination.send(self.formatter.format(self.loader.load()))

Report(CsvLoader(Path("sales.csv")), Markdown(), Console()).run()
```

With `sales.csv` holding `north 10` and `south 7`:

```text
- north 10
- south 7
```

The test swaps exactly one part and touches nothing else:

```python
class FakeLoader:
    def load(self) -> list[str]:
        return ["north 10", "south 7"]

Report(FakeLoader(), Markdown(), Console()).run()
```

A wrapper is a `Loader` too, so it composes with itself:

```python
class Caching:
    def __init__(self, inner: Loader) -> None:
        self.inner = inner
        self._rows: list[str] | None = None
    def load(self) -> list[str]:
        if self._rows is None:
            self._rows = self.inner.load()
        return self._rows

Report(Caching(CsvLoader(Path("sales.csv"))), Markdown(), Console()).run()
```

What the objects look like from the inside:

```python
r = Report(FakeLoader(), Markdown(), Console())
vars(r)          # {'loader': ..., 'formatter': ..., 'destination': ...}
type(r).__mro__  # (Report, object): the parts are not ancestors
```

`vars(r)` shows the three references in the instance dictionary, and the MRO shows that no part is in `Report`'s class hierarchy. `r.loader.load()` is two ordinary lookups and a call: `r.loader` from the instance dict, then `load` on `FakeLoader`'s class dict, bound to `r.loader`.

## Pitfalls

1. **Ceremony.** A `Protocol` and a class per method, all for one implementation, is more code to read for no seam. Compose only where something actually varies (a real second implementation, a test fake, a resource you must swap). Refactoring Guru's own caveat: if the algorithms rarely change, the pattern is overkill.
2. **Leaking the part.** `Report.conn` or a property that returns the inner object re-couples every caller to the part, and the interface you built disappears. Expose behaviour (`send`, `load`), not the object.
3. **A Protocol is not a runtime contract.** The type checker is gone at runtime:

   ```python
   @runtime_checkable
   class Closeable(Protocol):
       def close(self) -> None: ...

   class WrongSignature:
       def close(self, times: int) -> None: ...

   isinstance(WrongSignature(), Closeable)  # True: only the name is checked
   ```

   Validate at the boundary (`__post_init__`) if you need a real guarantee, or accept duck typing and let the first call fail loudly.
4. **Shared state and dataclass equality.** Parts are references, so two composites can share one mutable part by accident. And a dataclass compares every field: `Job("x", object()) == Job("x", object())` is `False` because the parts are distinct. Use `field(default_factory=...)` for mutable defaults, and `field(compare=False, repr=False)` for parts that are not part of the value.
5. **Ownership.** Composition creates object graphs, and graphs need a rule for who closes a file, socket or lock. The object that opens a resource closes it; components borrow. Two owners means a double close at best and corruption at worst.
6. **Forwarding `__getattr__`.** A wrapper that proxies everything looks convenient until a typo escapes:

   ```python
   class Forwarder:
       def __init__(self, inner: object) -> None:
           self.inner = inner
       def __getattr__(self, name: str) -> object:
           return getattr(self.inner, name)

   Forwarder(CsvLoader(Path("sales.csv"))).lod()
   # AttributeError: 'CsvLoader' object has no attribute 'lod'
   ```

   The error names the inner class, not the wrapper you called, and if `inner` is not set yet the same code recurses forever. Forward an explicit list of names, or don't forward at all.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: Report and Client both hold the same Connection, so both may close it and the second close fails. Right: Report owns the Connection and closes it once, while Client only calls Report.send.">
<defs><marker id="d018i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d018j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="20" text-anchor="middle">Two owners</text>
<text class="h" x="360" y="20" text-anchor="middle">One owner</text>
<rect class="bx" x="20" y="40" width="90" height="34" rx="5"/><text x="65" y="62" text-anchor="middle">Report</text>
<rect class="bx" x="130" y="40" width="90" height="34" rx="5"/><text x="175" y="62" text-anchor="middle">Client</text>
<path class="ln" d="M65,74 L100,148" marker-end="url(#d018i)"/>
<path class="ln" d="M175,74 L140,148" marker-end="url(#d018i)"/>
<text class="s m" x="120" y="112" text-anchor="middle">both hold a reference</text>
<rect class="bxw" x="60" y="150" width="120" height="40" rx="5"/><text x="120" y="175" text-anchor="middle">Connection</text>
<text class="s mono m" x="20" y="216">Report.close()</text>
<text class="s mono m" x="20" y="234">Client.close()</text>
<text class="s wa" x="120" y="262" text-anchor="middle">the second close fails</text>
<line class="gr" x1="240" y1="8" x2="240" y2="290"/>
<rect class="bxa" x="280" y="40" width="160" height="34" rx="5"/><text x="360" y="62" text-anchor="middle">Report</text>
<rect class="bxo" x="300" y="150" width="120" height="40" rx="5"/><text x="360" y="175" text-anchor="middle">Connection</text>
<path class="lo" d="M360,74 V146" marker-end="url(#d018j)"/>
<text class="s ok" x="368" y="112">opens and closes</text>
<rect class="bx" x="280" y="228" width="160" height="34" rx="5"/><text x="360" y="250" text-anchor="middle">Client</text>
<path class="ln dash" d="M280,245 H260 V57 H278" marker-end="url(#d018i)"/>
<text class="s m" x="360" y="284" text-anchor="middle">the owner closes once</text>
</svg>
<figcaption>When two objects hold the same resource, both can close it; when one owns it, the other only asks the owner to use it.</figcaption>
</figure>

## The single fact

Composition is a reference plus a call, nothing more: the composite's instance dictionary holds pointers to parts, and a method call is two normal attribute lookups. Everything good and bad follows from that. Seams are explicit, replaceable and testable, but each seam is also a place to wire, leak or double-close. When you build your own thing, choose the seams that vary, keep each part's namespace its own, and give every resource exactly one owner.

## Source list

1. `pep-544.md` — Protocols: structural subtyping, static-only semantics, runtime_checkable limits
2. `descriptor-guide.md` — attribute lookup order, functions as non-data descriptors, `__getattr__`
3. `dataclasses.md` — field assignment, default_factory, equality/repr, frozen is shallow
4. `hynek-subclassing-redux.md` — three kinds of subclassing, wrap or parametrize, TrackingRepository
5. `realpython-composition.md` — is-a vs has-a, duck typing, class explosion
6. `redowan-template-pattern.md` — template pattern costs, Protocol + dataclass + DI, trade-offs
7. `refactoring-guru-strategy.md` — context holds a strategy, delegates through the interface, pros and cons

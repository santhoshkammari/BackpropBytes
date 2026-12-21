# 047 — The First Class — Encapsulation as Self-Defense

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Encapsulation is the class's self-defense: bundle data and functionality, hide the internal representation, protect invariants through conventions (`_`), name mangling (`__`), and properties. In Python, data hiding is **convention, not enforcement** — "consenting adults" — so the class must actively defend itself.

---

## Deep reads

### Source 1: Python Tutorial — private attributes, name mangling, properties
**URL:** https://www.pythontutorial.net/python-oop/python-private-attributes/

- "Encapsulation is one of the four fundamental concepts in OOP. It describes the idea of restricting access to methods and attributes in a class."
- The `Counter` example: without privacy, `counter.current = -999` breaks the invariant. `counter.value()` returns -999.
- "Python doesn't have a concept of private attributes. All attributes are accessible from the outside of a class."
- **Convention:** `self._current = 0` — "this means that the _attribute should not be manipulated and may have a breaking change."
- **Name mangling:** Python changes `__attribute` to `_ClassName__attribute` automatically. "You cannot access the `__attribute` directly from the outside of a class." `instance._class__attribute` still works (impolite).
- A property with only a getter makes a read-only attribute (`AttributeError: can't set attribute`).

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Inside class Counter, self.__current is stored as _Counter__current. From outside, c.value() returns 0, c.__current raises AttributeError, and c._Counter__current = -999 still works but is impolite."><title>Inside class Counter, self.__current is stored as _Counter__current. From outside, c.value() returns 0, c.__current raises AttributeError, and c._Counter__current = -999 still works but is impolite.</title><desc>Name mangling renames __current inside the class, so the plain name fails from outside, but the mangled name still reaches the data.</desc>
<defs><marker id="d067a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d067b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d067c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono s m" x="20" y="22">inside the class: self.__current = 0</text>
<rect class="bxa" x="20" y="40" width="170" height="130" rx="6"/><text class="h" x="105" y="64" text-anchor="middle">c: Counter</text>
<text class="s m" x="105" y="96" text-anchor="middle">stored as</text><text class="mono s" x="105" y="118" text-anchor="middle">_Counter__current</text><text class="mono s" x="105" y="140" text-anchor="middle">= 0</text>
<path class="lo" d="M226,64 H194" marker-end="url(#d067a)"/><text class="mono s ok" x="230" y="68">c.value() → 0</text>
<path class="lw dash" d="M226,104 H194" marker-end="url(#d067b)"/><text class="mono s" x="230" y="108">c.__current</text><text class="mono s wa" x="230" y="126">→ AttributeError</text>
<path class="ln" d="M226,156 H194" marker-end="url(#d067c)"/><text class="mono s" x="230" y="160">c._Counter__current = -999</text><text class="s m" x="230" y="178">works, but impolite</text>
<text class="mono s ac" x="20" y="216">name mangling: __current → _Counter__current</text>
</svg>
<figcaption>Name mangling renames __current inside the class, so the plain name fails from outside, but the mangled name still reaches the data.</figcaption>
</figure>

### Source 2: Python official tutorial — bundling, consenting adults, data hiding
**URL:** https://docs.python.org/3/tutorial/classes.html

- "Classes provide a means of bundling data and functionality together. Creating a new class creates a new type of object, allowing new instances of that type to be made."
- "Data attributes may be referenced by methods as well as by ordinary users ('clients') of an object. In other words, classes are not usable to implement pure abstract data types. In fact, nothing in Python makes it possible to enforce data hiding — it is all based upon convention."
- "Clients should use data attributes with care — clients may mess up invariants maintained by the methods by stamping on their data attributes."
- "There is no shorthand for referencing data attributes (or other methods!) from within methods."
- `self`: "is nothing more than a convention: the name `self` has absolutely no special meaning to Python."
- Instance attribute lookup wins over class attribute lookup for the same name.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Lookup of c.x finds x: 5 in the instance dict first, so the class value x: 1 is hidden. Lookup of c.y finds nothing in the instance dict and goes on to the class dict, which has y: 2."><title>Lookup of c.x finds x: 5 in the instance dict first, so the class value x: 1 is hidden. Lookup of c.y finds nothing in the instance dict and goes on to the class dict, which has y: 2.</title><desc>Python looks in the instance first and the class second, so an instance attribute hides a class attribute with the same name.</desc>
<defs><marker id="d067d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d067e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="20" y="79">c.x</text><path class="la" d="M56,75 H146" marker-end="url(#d067d)"/>
<text class="mono" x="20" y="169">c.y</text><path class="ln" d="M56,165 H100 V97 H146" marker-end="url(#d067e)"/>
<rect class="bxa" x="150" y="40" width="150" height="72" rx="6"/><text class="mono s" x="225" y="62" text-anchor="middle">c.__dict__</text><text class="mono" x="225" y="92" text-anchor="middle">x: 5</text>
<path class="ln dash" d="M225,112 V136" marker-end="url(#d067e)"/><text class="s m" x="232" y="130">not found: try class</text>
<rect class="bx" x="150" y="140" width="150" height="72" rx="6"/><text class="mono s" x="225" y="162" text-anchor="middle">Counter.__dict__</text><text class="mono m" x="225" y="186" text-anchor="middle">x: 1</text><text class="mono" x="225" y="206" text-anchor="middle">y: 2</text>
<text class="mono ok" x="316" y="72">c.x → 5</text><text class="s m" x="316" y="94">(class x: 1 hidden)</text>
<text class="mono ok" x="316" y="210">c.y → 2</text>
</svg>
<figcaption>Python looks in the instance first and the class second, so an instance attribute hides a class attribute with the same name.</figcaption>
</figure>

### Source 3: MIT 6.100L — objects as data abstraction
**URL:** https://ocw.mit.edu/courses/6-100l-introduction-to-cs-and-programming-using-python-fall-2022/mit6_100l_f22_lec17.pdf

- "Objects are a data abstraction that captures (1) an internal representation through data attributes, and (2) an interface for interacting with the object through methods. Defines behaviors but hides implementation."
- **Internal representation:** "How are lists represented internally? Does not matter for so much for us as users (private representation)."
- **Interface:** `L[i], L[i:j], +, len(), min(), max(), del(L[i]), L.append(), L.extend(), L.count(), L.index(), L.insert(), L.pop(), L.remove(), L.reverse(), L.sort()` — this is the contract.
- "Internal representation should be private. Correct behavior may be compromised if you manipulate internal representation directly."
- Methods: "a function that works only with this class. Python always passes the object as the first argument. Convention is to use self."

<figure class="dg">
<svg viewBox="0 0 480 258" role="img" aria-label="A list object drawn as an outer ring of interface methods such as L[i], len(L), L.pop(), L.append() and L.sort() around a private internal representation. A client uses the interface; reaching straight into the representation may break correct behavior."><title>A list object drawn as an outer ring of interface methods such as L[i], len(L), L.pop(), L.append() and L.sort() around a private internal representation. A client uses the interface; reaching straight into the representation may break correct behavior.</title><desc>Clients go through the methods; touching the hidden representation directly can break the object.</desc>
<defs><marker id="d067f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d067g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="150" y="30" width="310" height="196" rx="8"/>
<rect class="bx dash" x="230" y="90" width="150" height="80" rx="6"/><text class="s" x="305" y="116" text-anchor="middle">internal</text><text class="s" x="305" y="134" text-anchor="middle">representation</text><text class="s m" x="305" y="156" text-anchor="middle">(private)</text>
<rect class="bxo" x="170" y="44" width="60" height="26" rx="4"/><text class="mono s" x="200.0" y="62" text-anchor="middle">L[i]</text><rect class="bxo" x="244" y="44" width="70" height="26" rx="4"/><text class="mono s" x="279.0" y="62" text-anchor="middle">len(L)</text><rect class="bxo" x="328" y="44" width="80" height="26" rx="4"/><text class="mono s" x="368.0" y="62" text-anchor="middle">L.pop()</text><rect class="bxo" x="170" y="188" width="100" height="26" rx="4"/><text class="mono s" x="220.0" y="206" text-anchor="middle">L.append()</text><rect class="bxo" x="290" y="188" width="90" height="26" rx="4"/><text class="mono s" x="335.0" y="206" text-anchor="middle">L.sort()</text>
<rect class="bx" x="20" y="110" width="100" height="40" rx="5"/><text x="70" y="135" text-anchor="middle">client</text>
<path class="lo" d="M120,116 L166,64" marker-end="url(#d067f)"/>
<path class="lw dash" d="M120,140 H226" marker-end="url(#d067g)"/><text class="s wa" x="174" y="160" text-anchor="middle">may break</text>
<text class="s ok" x="305" y="246" text-anchor="middle">interface = the contract</text>
</svg>
<figcaption>Clients go through the methods; touching the hidden representation directly can break the object.</figcaption>
</figure>

## The single fact

The first class is a contract: the class provides the interface, and protects the internal representation, because correct behavior depends on it. Python's default is openness ("consenting adults"), so self-defense is the active tool set: `_` for convention, `__` for name mangling, property for controlled access.

## Source list

1. `pythontutorial-encapsulation.md` — private attributes, name mangling, properties
2. `python-tutorial-classes.md` — bundling data and functionality, the consenting adults policy
3. `mit-lecture-objects.md` — internal representation private, interface as contract

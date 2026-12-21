# 054 — Inheritance: When the Framework Says So

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Inheritance is the is-a relationship: real subtyping where callers can substitute subclasses for the base type. Composition is the has-a/uses-a relationship: delegating to smaller components. Composition over inheritance is the default; inheritance is appropriate when there is a true subtype, a stable abstraction, or — the framework case — when a framework expects subclassing.

---

## Deep reads

### Source 1: Textbook of Python — the is-a test, composition over inheritance
**URL:** https://www.textbookofpython.com/chapter/inheritance.html

- "Inheritance models 'is-a' relationships. But not every relationship is 'is-a.' A car has an engine — it is not a kind of engine. A hospital has patients — it is not a kind of patient."
- Composition: "giving an object an attribute that is itself another object." The `Car`/`Engine` example: swapping an electric motor "needs no inheritance hierarchy restructuring."
- **A practical rule of thumb:** "use inheritance when the child genuinely is a specialised version of the parent and will be used wherever the parent is expected. Use composition for everything else. Most of the time, composition is the right choice."
- **The is-a test:** "can you say 'X is a Y' and have it make sense? A `SavingsAccount` is a `BankAccount` — that works. A `Hospital` is a `Patient` — that is nonsensical."
- Mixins: "a small class designed to be inherited alongside other classes, adding a specific piece of functionality without being a standalone base class."

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="Left: SavingsAccount is a BankAccount, an inheritance arrow up to the base. Right: Car has an engine attribute pointing to an Engine object, which can be swapped for petrol or electric. Below: the is-a test passes for SavingsAccount and fails for Hospital and Patient."><title>Left: SavingsAccount is a BankAccount, an inheritance arrow up to the base. Right: Car has an engine attribute pointing to an Engine object, which can be swapped for petrol or electric. Below: the is-a test passes for SavingsAccount and fails for Hospital and Patient.</title><desc>Inheritance passes the is-a sentence test; composition holds a part as an attribute, so the part can be swapped.</desc>
<defs><marker id="d079a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d079b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">is-a: inherit</text>
<rect class="bxa" x="40" y="40" width="160" height="36" rx="5"/><text x="120" y="63" text-anchor="middle">BankAccount</text>
<rect class="bxa" x="40" y="120" width="160" height="36" rx="5"/><text x="120" y="143" text-anchor="middle">SavingsAccount</text>
<path class="la" d="M120,120 V78" marker-end="url(#d079a)"/>
<text class="s ac" x="128" y="103">is a</text>
<text class="s m" x="120" y="182" text-anchor="middle">used wherever a</text>
<text class="s m" x="120" y="198" text-anchor="middle">BankAccount is expected</text>
<path class="gr" d="M240,10 V220"/>
<text class="h" x="360" y="22" text-anchor="middle">has-a: compose</text>
<rect class="bxo" x="280" y="40" width="160" height="50" rx="5"/><text x="360" y="60" text-anchor="middle">Car</text>
<text class="s mono" x="360" y="80" text-anchor="middle">self.engine</text>
<path class="lo" d="M360,90 V118" marker-end="url(#d079b)"/>
<text class="s ok" x="368" y="109">has a</text>
<rect class="bx" x="280" y="120" width="160" height="36" rx="5"/><text x="360" y="143" text-anchor="middle">Engine</text>
<path class="ln dash" d="M340,156 L317,176 M380,156 L403,176"/>
<rect class="bx" x="280" y="178" width="74" height="26" rx="4"/><text class="s" x="317" y="196" text-anchor="middle">petrol</text>
<rect class="bx" x="366" y="178" width="74" height="26" rx="4"/><text class="s" x="403" y="196" text-anchor="middle">electric</text>
<text class="s m" x="360" y="222" text-anchor="middle">swap part, no rework</text>
<text class="s ok" x="20" y="250">✓ "SavingsAccount is a BankAccount"</text>
<text class="s wa" x="20" y="270">✗ "Hospital is a Patient": it HAS patients</text>
</svg>
<figcaption>Inheritance passes the is-a sentence test; composition holds a part as an attribute, so the part can be swapped.</figcaption>
</figure>

### Source 2: Mostly Python — mixing inheritance and composition
**URL:** https://www.mostlypython.com/oop-in-python-part-18-composition/

- "In real-world situations you often need to use a mix of inheritance and composition."
- The library example: books and magazines share cataloging/loaning behavior — "leads us towards inheritance." `Resource` is the shared abstraction; `Book`, `Magazine` are subclasses.
- The blank test for is-a: "A book is a _____" → `Resource`.
- "In most real-world projects, a practical implementation won't involve purely inheritance or purely composition. Many times you'll need to mix the two approaches."
- `Resource` as an abstract base class; `patron.borrow(resource)` as a one-line wrapper around `resource.lend()`.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Book and Magazine inherit from the abstract base Resource, which has lend. Patron is a separate class whose borrow method uses a resource by calling its lend method."><title>Book and Magazine inherit from the abstract base Resource, which has lend. Patron is a separate class whose borrow method uses a resource by calling its lend method.</title><desc>The library model mixes both: Book and Magazine are Resources, while Patron only uses a resource through its lend() method.</desc>
<defs><marker id="d079c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d079d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="40" y="30" width="180" height="54" rx="5"/><text x="130" y="52" text-anchor="middle">Resource (ABC)</text>
<text class="s mono" x="130" y="72" text-anchor="middle">lend()</text>
<rect class="bx" x="20" y="150" width="110" height="36" rx="5"/><text x="75" y="173" text-anchor="middle">Book</text>
<rect class="bx" x="150" y="150" width="110" height="36" rx="5"/><text x="205" y="173" text-anchor="middle">Magazine</text>
<path class="la" d="M75,150 L102,87" marker-end="url(#d079c)"/>
<path class="la" d="M205,150 L163,87" marker-end="url(#d079c)"/>
<text class="s ac" x="140" y="128" text-anchor="middle">is a</text>
<rect class="bxo" x="320" y="30" width="140" height="54" rx="5"/><text x="390" y="52" text-anchor="middle">Patron</text>
<text class="s mono" x="390" y="72" text-anchor="middle">borrow(r)</text>
<path class="ln dash" d="M320,57 H223" marker-end="url(#d079d)"/>
<text class="s" x="271" y="49" text-anchor="middle">uses</text>
<text class="s mono" x="271" y="75" text-anchor="middle">r.lend()</text>
<text class="s" x="20" y="218">solid: is a (inheritance)</text>
<text class="s m" x="20" y="238">dashed: uses (composition)</text>
</svg>
<figcaption>The library model mixes both: Book and Magazine are Resources, while Patron only uses a resource through its lend() method.</figcaption>
</figure>

### Source 3: Software Patterns Lexicon — the framework condition
**URL:** https://softwarepatternslexicon.com/python/principles-of-object-oriented-design/composition-over-inheritance/

- **When inheritance is still appropriate** (5 conditions): (1) real subtype; (2) callers can substitute subclasses for the base type (Liskov); (3) stable abstraction (`class Repository(ABC)`); (4) "A framework expects subclassing. Many libraries use base classes for handlers, models, test cases, or plugin hooks." (5) share a small, stable algorithm skeleton (Template Method).
- The decision checklist: "Is this truly an is-a relationship?", "Can every subclass safely be used anywhere the base class is expected?", "Is the base class stable?", "Are subclasses changing only one dimension of behavior?", "Will callers benefit from polymorphism over this base type?"
- **Warning signs:** `CachedRetryingJsonApiClient` (multiple concerns in one subclass), boolean flags controlling subclass behavior, a hierarchy that mirrors configuration choices.
- Inheritance asks "What kind of thing is this?"; composition asks "What capabilities does this object need?"

<figure class="dg">
<svg viewBox="0 0 480 364" role="img" aria-label="Decision flow. If a framework expects a subclass, subclass its base. Otherwise, ask: is it truly is-a, can every subclass be used where the base is expected, is the base stable. Any no leads to composition; three yes answers lead to inheritance."><title>Decision flow. If a framework expects a subclass, subclass its base. Otherwise, ask: is it truly is-a, can every subclass be used where the base is expected, is the base stable. Any no leads to composition; three yes answers lead to inheritance.</title><desc>The framework case goes straight to a subclass; otherwise one "no" to the three checks sends you to composition.</desc>
<defs><marker id="d079e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="270" height="40" rx="5"/><text x="155" y="55" text-anchor="middle">Framework expects subclass?</text>
<rect class="bxo" x="320" y="20" width="150" height="60" rx="5"/><text class="s" x="395" y="40" text-anchor="middle">subclass its base</text>
<text class="s m" x="395" y="56" text-anchor="middle">handlers, models,</text>
<text class="s m" x="395" y="72" text-anchor="middle">tests, plugins</text>
<path class="ln" d="M290,50 H318" marker-end="url(#d079e)"/><text class="s" x="304" y="44" text-anchor="middle">yes</text>
<rect class="bx" x="20" y="100" width="270" height="40" rx="5"/><text x="155" y="125" text-anchor="middle">Truly is-a?</text>
<rect class="bx" x="20" y="170" width="270" height="40" rx="5"/><text x="155" y="195" text-anchor="middle">Safe to substitute?</text>
<rect class="bx" x="20" y="240" width="270" height="40" rx="5"/><text x="155" y="265" text-anchor="middle">Base class stable?</text>
<rect class="bxo" x="20" y="310" width="270" height="40" rx="5"/><text x="155" y="335" text-anchor="middle">inheritance</text>
<path class="ln" d="M155,70 V98" marker-end="url(#d079e)"/><text class="s" x="163" y="89">no</text>
<path class="ln" d="M155,140 V168" marker-end="url(#d079e)"/><text class="s" x="163" y="159">yes</text>
<path class="ln" d="M155,210 V238" marker-end="url(#d079e)"/><text class="s" x="163" y="229">yes</text>
<path class="ln" d="M155,280 V308" marker-end="url(#d079e)"/><text class="s" x="163" y="299">yes</text>
<rect class="bxa" x="320" y="100" width="150" height="180" rx="5"/>
<text class="h" x="395" y="180" text-anchor="middle">composition</text>
<text class="s m" x="395" y="200" text-anchor="middle">has-a, uses-a,</text>
<text class="s m" x="395" y="216" text-anchor="middle">delegation</text>
<path class="ln" d="M290,120 H318" marker-end="url(#d079e)"/><text class="s" x="304" y="114" text-anchor="middle">no</text>
<path class="ln" d="M290,190 H318" marker-end="url(#d079e)"/><text class="s" x="304" y="184" text-anchor="middle">no</text>
<path class="ln" d="M290,260 H318" marker-end="url(#d079e)"/><text class="s" x="304" y="254" text-anchor="middle">no</text>
</svg>
<figcaption>The framework case goes straight to a subclass; otherwise one "no" to the three checks sends you to composition.</figcaption>
</figure>

## The single fact

Inheritance is for real subtypes: is-a relationships where substitution works and the base is stable. Composition is for everything else (has-a, uses-a, delegation). The framework is the declared exception: "A framework expects subclassing. Many libraries use base classes for handlers, models, test cases, or plugin hooks."

## Source list

1. `textbookofpython-inheritance.md` — the is-a test, composition over inheritance, mixins
2. `mostly-python-composition.md` — mixing inheritance and composition in the library model
3. `softwarepatterns-inheritance.md` — the 4-5 inheritance conditions, the framework exception, warning signs

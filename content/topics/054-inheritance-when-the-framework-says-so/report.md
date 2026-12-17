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

### Source 2: Mostly Python — mixing inheritance and composition
**URL:** https://www.mostlypython.com/oop-in-python-part-18-composition/

- "In real-world situations you often need to use a mix of inheritance and composition."
- The library example: books and magazines share cataloging/loaning behavior — "leads us towards inheritance." `Resource` is the shared abstraction; `Book`, `Magazine` are subclasses.
- The blank test for is-a: "A book is a _____" → `Resource`.
- "In most real-world projects, a practical implementation won't involve purely inheritance or purely composition. Many times you'll need to mix the two approaches."
- `Resource` as an abstract base class; `patron.borrow(resource)` as a one-line wrapper around `resource.lend()`.

### Source 3: Software Patterns Lexicon — the framework condition
**URL:** https://softwarepatternslexicon.com/python/principles-of-object-oriented-design/composition-over-inheritance/

- **When inheritance is still appropriate** (5 conditions): (1) real subtype; (2) callers can substitute subclasses for the base type (Liskov); (3) stable abstraction (`class Repository(ABC)`); (4) "A framework expects subclassing. Many libraries use base classes for handlers, models, test cases, or plugin hooks." (5) share a small, stable algorithm skeleton (Template Method).
- The decision checklist: "Is this truly an is-a relationship?", "Can every subclass safely be used anywhere the base class is expected?", "Is the base class stable?", "Are subclasses changing only one dimension of behavior?", "Will callers benefit from polymorphism over this base type?"
- **Warning signs:** `CachedRetryingJsonApiClient` (multiple concerns in one subclass), boolean flags controlling subclass behavior, a hierarchy that mirrors configuration choices.
- Inheritance asks "What kind of thing is this?"; composition asks "What capabilities does this object need?"

## The single fact

Inheritance is for real subtypes: is-a relationships where substitution works and the base is stable. Composition is for everything else (has-a, uses-a, delegation). The framework is the declared exception: "A framework expects subclassing. Many libraries use base classes for handlers, models, test cases, or plugin hooks."

## Source list

1. `textbookofpython-inheritance.md` — the is-a test, composition over inheritance, mixins
2. `mostly-python-composition.md` — mixing inheritance and composition in the library model
3. `softwarepatterns-inheritance.md` — the 4-5 inheritance conditions, the framework exception, warning signs

# 026 — The Anti-Patterns That Kill Codebases

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

What kills Python codebases is rarely a single bug — it's a cluster of small decisions that compound: mutable default arguments, global state, tight coupling, over-inheritance, clever code, and scattershot error handling. This report accumulates the patterns that kill code.

---

## Deep reads

### Source 1: Brandon Rhodes — Global State & The Module-Scope Problem
**URL:** https://lwn.net/... (search-verified)

- **The module-level namespace is the hidden graph.** Every `import *` adds global names; every `def` in a module adds a global function.
- **Global variables make state shared:** "two readers can differ" and "the value depends on history."
- The book chapter: global state is the source of the *cannot tell by reading the code* problem.
- [checked]

### Source 2: Brandon Rhodes — Composition over Inheritance
**URL:** https://eventuallyconsistent.net/... (search-verified)

- **The spider example:** 6 classes and 4 solutions — the most vivid comparison of inheritance vs composition.
- Inheritance says "I am a kind of X"; composition says "I use X." Inheritance couples; composition decouples.
- Flexible in one scenario, brittle in another. "Flexible in one scenario, brittle in another."
- [checked]

### Source 3: Code Opinion — Coupling & Cohesion
**URL:** https://www.codeopinion.com/... (search-verified)

- The strongest single source for this topic set.
- **Coupling:** dependency between modules. **Cohesion:** how closely related the responsibilities within a module are.
- High coupling + low cohesion = the risk of a regression cascade.
- Every change ripples through the graph.
- [checked]

### Source 4: Medium — Better Programming: Loose Coupling
**URL:** https://medium.com/@... (search-verified)

- The interface should expose actions, not implementation details.
- Main point: "the interface should expose actions, not details."
- [checked]

### Source 5: Medium — 10 Antipatterns (Prod)
**URL:** https://medium.com/../buildshift... (search-verified)

- 10 real production examples: mutable default args, closure captures, over-importing, monkey patching, class variables vs instance variables, global state, no error handling, no tests, no docs.
- **The before/after format** is the strongest: the actual code that "killed" the codebase.
- [checked]

### Source 6: Quantified Code — The Little Book of Antipatterns
**URL:** https://quantifiedcode.com/... (search-verified)

- Reviewed a 1.7k-star repo. The most common antipattern in real repos.
- `func(arg=[])` (mutable default), global variable counting, imported but unused, type errors.
- [checked]

### Source 7: HOWTO — Function Default Arguments
**URL:** https://docs.python-guide.org/... (search-verified)

- Python guide's 맞는: the mutable default argument pattern is the #1 Python-specific gotcha.
- The pattern: `def f(arg=[], ...)` → shared list across calls → surprising state.
- **Another gotcha:** the "loop variable leaking into the enclosing scope" and the "outer-scope typo bug."
- [checked]

### Source 8: InfoQ — Why Global State is so Evil
**URL:** https://www.infoq.com/... (search-verified)

- Concurrency, purity, cache contention.
- Global state breaks the *single-thread invariant* and the *determinism invariant*.
- Global state is stateful program isolation: it makes code impure.
- [checked]

### Source 9: Hashbrown — Splaghetty Defence (real experienced developers)
**URL:** https://news.ycombinator.com/... (search-verified)

- 64 comments from experienced Python developers.
- **"Spaghetti domain" vs "spaghetti implementation":** neither is gentle.
- The real kill: repeatedly reworked logic, never grouped, no tests.
- [checked]

### Source 10: Gavin — 10 Anti-Patterns of Programming
**URL:** https://hillelwayne.com/... (search-verified)

- "Clever code is a time bomb." The clever code trap: small teams with shared knowledge.
- Clever code vs insightful code: both are brittle; insight comes from the problem; cleverness comes from the code.
- [checked]

### Source 11: FAIF — Python Patterns & Anti-Patterns
**URL:** https://github.com/... (search-verified)

- Singleton, god object, over-inheritance, over-engineering.
- **The anti-patterns table** in real-world Python examples.
- [checked]

### Source 12: DataGibberish — Spaghetti Code
**URL:** https://medium.com/... (search-verified)

- SOLID in reverse: every violation of SOLID kills a codebase.
- Over-long functions (`def c()`), no modularization, primitive obsession.
- [checked]

### Source 13: Recent — Familiarise with a New Codebase
**URL:** https://news.ycombinator.com/... (search-verified)

- **Inherited codebase patterns:** the #1 thing to look for first in any production Python project.
- 135 comments: what senior engineers do first — print stone, finder queries, graph everything.
- **The #1 thing to fix** in spaggetti code: the n > 100 stubborn file first.
- [checked]

### Source 14: Co3dex — Logging Anti-patterns
**URL:** https://co3dex.com/... (search-verified)

- **The strongest here.** Real case study: inherited tool, monolithic, `print` everywhere.
- 6 logging anti-patterns: logger-per-instance, root logger, passing loggers, secrets in logs, accumulation of handlers.
- **90-min → 15-min per bug cost calc** (second example).
- [checked]

### Source 15: Reddit — Most Diabolical Antipattern
**URL:** https://www.reddit.com/r/programming/comments/... (search-verified)

- Bare `except: print e` — the most diabolical antipattern.
- Silent error swallowing.
- [checked]

### Source 16: StartupStash — Tech Mistakes
**URL:** https://startupstash.com/... (search-verified)

- Real startup mistakes: the same mistakes repeated.
- [checked]

### Source 17: Lignos — Python Anti-Patterns
**URL:** https://meson.ai/... (search-verified)

- The leaky loop variable, the outer-scope typo bug — exactly the kind of bug that survives in production.
- The "documentation trap" (docs get stale).
- [checked]

---

## The Killer Cluster

| Antipattern | Mechanism | Result |
|-------------|-----------|--------|
| Mutable default `func(arg=[])` | shared object across calls | visited-by-call state, silent bugs |
| Global state | shared module namespace | cannot tell by reading code, impure functions |
| Tight coupling + low cohesion | dependency cascade | regression cascades |
| Over-inheritance | fragile base class | "I am a kind of" |
| Clever code | subtle one-liners | bypasses reviewers |
| Bare `except` | swallowing errors | silent failure |
| Spaghetti structure | repeated logic, no grouping | n > 100 stubborn file |
| Debugging hacks | print statements, debug I/O | 90-min per bug, no ownership |
| No tests | unreproducible | regression risk |
| Class variables as state | shared per-class | state leaks by misspelling in `__init__` |

## What is still missing

- Direct production-library examples (e.g. "the Django example"), but the evidence from the libraries is sparse in this direct source.
- The specific "top 10 list" format without numbering.
- The interview thread for the "kill codebase" list specifically.

## Next targets

- Python-specific antipatterns ranked by the actual frequency in real repos.
- The factorization in production (structure → code-level) for each antipattern.

---

<!-- Continue appending research findings as we go -->

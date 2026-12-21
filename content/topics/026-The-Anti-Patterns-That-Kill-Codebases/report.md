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

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="High coupling: five modules all linked to each other, so a change in A can break B, C, D and E. Low coupling: modules talk only through one interface, so a change in A stays in A."><title>High coupling: five modules all linked to each other, so a change in A can break B, C, D and E. Low coupling: modules talk only through one interface, so a change in A stays in A.</title><desc>With many links a change ripples to every module; behind one interface it stays put.</desc>
<text class="h" x="20" y="24">High coupling</text>
<path class="ln" d="M125,65 L50,135 M125,65 L200,135 M125,65 L70,205 M125,65 L180,205 M50,135 L200,135 M50,135 L70,205 M50,135 L180,205 M200,135 L70,205 M200,135 L180,205 M70,205 L180,205"/>
<rect class="fb" x="95" y="50" width="60" height="30" rx="4"/><rect class="bxw" x="95" y="50" width="60" height="30" rx="4"/><text x="125" y="70" text-anchor="middle">A</text>
<rect class="fb" x="20" y="120" width="60" height="30" rx="4"/><rect class="bxw" x="20" y="120" width="60" height="30" rx="4"/><text x="50" y="140" text-anchor="middle">B</text>
<rect class="fb" x="170" y="120" width="60" height="30" rx="4"/><rect class="bxw" x="170" y="120" width="60" height="30" rx="4"/><text x="200" y="140" text-anchor="middle">C</text>
<rect class="fb" x="40" y="190" width="60" height="30" rx="4"/><rect class="bxw" x="40" y="190" width="60" height="30" rx="4"/><text x="70" y="210" text-anchor="middle">D</text>
<rect class="fb" x="150" y="190" width="60" height="30" rx="4"/><rect class="bxw" x="150" y="190" width="60" height="30" rx="4"/><text x="180" y="210" text-anchor="middle">E</text>
<text class="s wa" x="125" y="250" text-anchor="middle">change A: all may break</text>
<line class="gr" x1="240" y1="10" x2="240" y2="256"/>
<text class="h" x="262" y="24">Low coupling</text>
<path class="ln" d="M375,80 V115 M375,145 L292,190 M375,145 V190 M375,145 L440,190"/>
<rect class="bxw" x="345" y="50" width="60" height="30" rx="4"/><text x="375" y="70" text-anchor="middle">A</text>
<rect class="bxa" x="320" y="115" width="110" height="30" rx="4"/><text class="s" x="375" y="134" text-anchor="middle">interface</text>
<rect class="bxo" x="262" y="190" width="60" height="30" rx="4"/><text x="292" y="210" text-anchor="middle">B</text>
<rect class="bxo" x="345" y="190" width="60" height="30" rx="4"/><text x="375" y="210" text-anchor="middle">C</text>
<rect class="bxo" x="410" y="190" width="60" height="30" rx="4"/><text x="440" y="210" text-anchor="middle">D</text>
<text class="s ok" x="366" y="250" text-anchor="middle">change A: only A moves</text>
</svg>
<figcaption>With many links a change ripples to every module; behind one interface it stays put.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Class variable: a1 and a2 both find items on class A, so they share one list and a1.items.append('x') shows up in a2.items. Instance variable set in __init__: a1 and a2 each have their own list."><title>Class variable: a1 and a2 both find items on class A, so they share one list and a1.items.append('x') shows up in a2.items. Instance variable set in __init__: a1 and a2 each have their own list.</title><desc>A list set on the class is one object every instance reaches; a list set in __init__ is one per instance.</desc>
<defs><marker id="d033a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="18" y="24">Class variable</text>
<text class="s mono m" x="18" y="44">class A: items = []</text>
<rect class="bx" x="18" y="70" width="70" height="30" rx="4"/><text class="mono" x="53" y="90" text-anchor="middle">a1</text>
<rect class="bx" x="18" y="130" width="70" height="30" rx="4"/><text class="mono" x="53" y="150" text-anchor="middle">a2</text>
<rect class="bxa" x="120" y="60" width="100" height="60" rx="4"/><text x="170" y="84" text-anchor="middle">class A</text><text class="s mono" x="170" y="106" text-anchor="middle">items</text>
<path class="ln" d="M88,85 H118" marker-end="url(#d033a)"/>
<path class="ln" d="M88,145 L118,118" marker-end="url(#d033a)"/>
<path class="ln" d="M170,120 V166" marker-end="url(#d033a)"/>
<rect class="bxw" x="120" y="168" width="100" height="32" rx="4"/><text class="mono" x="170" y="189" text-anchor="middle">['x']</text>
<text class="s mono" x="18" y="236">a1.items.append('x')</text>
<text class="s mono wa" x="18" y="256">a2.items → ['x']</text>
<line class="gr" x1="240" y1="10" x2="240" y2="262"/>
<text class="h" x="256" y="24">Instance variable</text>
<text class="s mono m" x="256" y="44">self.items = []</text>
<rect class="bx" x="256" y="70" width="70" height="30" rx="4"/><text class="mono" x="291" y="90" text-anchor="middle">a1</text>
<rect class="bx" x="256" y="130" width="70" height="30" rx="4"/><text class="mono" x="291" y="150" text-anchor="middle">a2</text>
<path class="ln" d="M326,85 H366" marker-end="url(#d033a)"/>
<path class="ln" d="M326,145 H366" marker-end="url(#d033a)"/>
<rect class="bxo" x="368" y="70" width="94" height="30" rx="4"/><text class="mono" x="415" y="90" text-anchor="middle">['x']</text>
<rect class="bxo" x="368" y="130" width="94" height="30" rx="4"/><text class="mono" x="415" y="150" text-anchor="middle">[]</text>
<text class="s mono" x="256" y="236">a1.items.append('x')</text>
<text class="s mono ok" x="256" y="256">a2.items → []</text>
</svg>
<figcaption>A list set on the class is one object every instance reaches; a list set in __init__ is one per instance.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="def f(arg=[]) makes one list when def runs and stores it in f.__defaults__. Each call appends to that same list: call 1 returns [1], call 2 returns [1, 1], call 3 returns [1, 1, 1]. With arg=None and a new list inside, every call returns [1]."><title>def f(arg=[]) makes one list when def runs and stores it in f.__defaults__. Each call appends to that same list: call 1 returns [1], call 2 returns [1, 1], call 3 returns [1, 1, 1]. With arg=None and a new list inside, every call returns [1].</title><desc>The default list is built once, at def time, so every call keeps adding to the same list.</desc>
<defs><marker id="d033b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="18" y="22">def f(arg=[]): arg.append(1); return arg</text>
<rect class="bx" x="18" y="36" width="170" height="50" rx="5"/><text x="103" y="56" text-anchor="middle">function f</text><text class="s mono" x="103" y="76" text-anchor="middle">__defaults__</text>
<path class="lw" d="M188,61 H258" marker-end="url(#d033b)"/>
<rect class="bxw" x="260" y="44" width="202" height="34" rx="5"/><text class="s" x="361" y="66" text-anchor="middle">one list, made at def</text>
<text class="s m" x="18" y="108">every call without arg gets this same list</text>
<line class="gr" x1="18" y1="120" x2="462" y2="120"/>
<text class="s m" x="18" y="142">call</text>
<text class="s wa" x="130" y="142">arg=[] returns</text>
<text class="s ok" x="320" y="142">arg=None fix</text>
<line class="gr" x1="18" y1="152" x2="462" y2="152"/>
<text class="mono" x="18" y="180">f() #1</text><text class="mono" x="130" y="180">[1]</text><text class="mono" x="320" y="180">[1]</text>
<text class="mono" x="18" y="212">f() #2</text><text class="mono wa" x="130" y="212">[1, 1]</text><text class="mono" x="320" y="212">[1]</text>
<text class="mono" x="18" y="244">f() #3</text><text class="mono wa" x="130" y="244">[1, 1, 1]</text><text class="mono" x="320" y="244">[1]</text>
<text class="s m" x="18" y="278">fix: if arg is None: arg = []  (new list per call)</text>
</svg>
<figcaption>The default list is built once, at def time, so every call keeps adding to the same list.</figcaption>
</figure>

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

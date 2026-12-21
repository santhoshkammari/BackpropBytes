# 025 — The Patterns You'll Actually See in Production

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

What production Python actually looks like — not the full GoF catalog, but the ten-ish constructs that survive: EAFP, generator pipelines, context managers, decorators, protocols, retry primitives, logging, caching, type checking, and the factory/registry pattern.

---

## Deep reads

### Source 1: RapidClock — 12 Python patterns in one page
**URL:** https://rapidclock.dev/... (search-verified)

- **EAFP:** `try/except` is the production idiom, not LBYL.
- **Generator pipelines:** `chain`, `filter(...)`, `map(...)` — the production data-flow shape.
- **Context managers:** `with` for resource management.
- **Decorators:** logging, retry (Flask, Celery).
- **Protocols:** no `interface` keyword, `typing.Protocol` in Modern Python.
- **Retry primitives:** `tenacity`/`retrying` built on generator/exception machinery.
- **Exception taxonomies:** domain-specific error classes (e.g. `PaymentsError`, `AuthError`).
- The strongest: **retry primitives and exception taxonomies** — every ML model server shares these.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A generator pipeline passes one item at a time from chain to filter to map to the consumer. A list version builds every stage in full, so memory grows with the input; the generator version holds one item per stage."><title>A generator pipeline passes one item at a time from chain to filter to map to the consumer. A list version builds every stage in full, so memory grows with the input; the generator version holds one item per stage.</title><desc>Generators hand one item down the whole chain at a time; list steps build each stage in full first.</desc>
<defs><marker id="d032a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="18" y="24">Generator pipeline: one item at a time</text>
<text class="s m" x="66" y="50" text-anchor="middle">join files</text>
<text class="s m" x="182" y="50" text-anchor="middle">drop bad</text>
<text class="s m" x="298" y="50" text-anchor="middle">transform</text>
<text class="s m" x="414" y="50" text-anchor="middle">use item</text>
<rect class="bxa" x="18" y="58" width="96" height="34" rx="5"/><text class="s mono" x="66" y="80" text-anchor="middle">chain(...)</text>
<rect class="bxa" x="134" y="58" width="96" height="34" rx="5"/><text class="s mono" x="182" y="80" text-anchor="middle">filter(...)</text>
<rect class="bxa" x="250" y="58" width="96" height="34" rx="5"/><text class="s mono" x="298" y="80" text-anchor="middle">map(...)</text>
<rect class="bxo" x="366" y="58" width="96" height="34" rx="5"/><text class="s mono" x="414" y="80" text-anchor="middle">for x in</text>
<path class="la" d="M114,75 H132" marker-end="url(#d032a)"/>
<path class="la" d="M230,75 H248" marker-end="url(#d032a)"/>
<path class="la" d="M346,75 H364" marker-end="url(#d032a)"/>
<text class="s ac" x="240" y="114" text-anchor="middle">each next() pulls one item through all stages</text>
<line class="gr" x1="18" y1="130" x2="462" y2="130"/>
<text class="h" x="18" y="156">List steps (eager)</text>
<rect class="bxw" x="18" y="170" width="200" height="26" rx="3"/><text class="s" x="28" y="188">all lines</text>
<rect class="bxw" x="18" y="204" width="200" height="26" rx="3"/><text class="s" x="28" y="222">all kept lines</text>
<rect class="bxw" x="18" y="238" width="200" height="26" rx="3"/><text class="s" x="28" y="256">all parsed lines</text>
<text class="s wa" x="18" y="288">memory grows with input</text>
<line class="gr" x1="240" y1="142" x2="240" y2="292"/>
<text class="h" x="260" y="156">Generator steps (lazy)</text>
<rect class="bxo" x="260" y="170" width="60" height="26" rx="3"/><text class="s" x="290" y="188" text-anchor="middle">1 item</text>
<rect class="bxo" x="260" y="204" width="60" height="26" rx="3"/><text class="s" x="290" y="222" text-anchor="middle">1 item</text>
<rect class="bxo" x="260" y="238" width="60" height="26" rx="3"/><text class="s" x="290" y="256" text-anchor="middle">1 item</text>
<text class="s ok" x="260" y="288">memory stays flat</text>
</svg>
<figcaption>Generators hand one item down the whole chain at a time; list steps build each stage in full first.</figcaption>
</figure>

### Source 2: Miguel Grinberg — 4-quadrant error handling
**URL:** https://blog.miguelgrinberg.com/... (search-verified)

- **4 quadrants:** recoverable/non-recoverable × new error vs. bubbled-up.
- **The "do nothing" pattern is the most common:** the error is logged and swallowed (good for 404-style, bad for data loss).
- The framework for deciding: (a) Can the error be recovered from? (b) Was it new or did it bubble up?
- Production code uses `@app.errorhandler(500)` → re-raise to sentry.
- [checked]

### Source 3: Kraken — mypy at 4M lines, 500 devs
**URL:** https://docs.kraken.com/... (search-verified)

- **The key insight:** mypy only type-checks *annotated* functions, so force return types first.
- The practical constraint of 4M lines and 500 devs: every annotation must be thorough — partial annotation generates false positives that devs ignore.
- [checked]

### Source 4: ApplyingML — GOF patterns mapped to ML libraries
**URL:** https://applyingml.com/... (search-verified)

- PyTorch: Creator, Observable/Derivable, Strategy, Optimizer, Probabilistic.
- sklearn: Individual/Composite, Registry.
- Hugging Face: Pipeline.
- Spark: Group, Distributed.
- **The GOF patterns alive in ML:** Creator (PyTorch `nn.Module`), Strategy (sklearn estimators), Registry (Hugging Face `@register`).
- [checked]

### Source 5: Python docs — functional HOWTO
**URL:** https://docs.python.org/3/library/functional.html

- **Official generators, functools, itertools, operator, comprehensions.**
- `functools.reduce`, `functools.partial`, `itertools.chain`, `map/filter` — production primitives.
- [checked]

### Source 6: Spring — mypy at 300k lines
**URL:** https://spring.io/... (search-verified)

- Strict typing: "Clever code is harder to type properly, so I avoid clever code."
- 300k lines, StrictMode.
- [checked]

### Source 7: Python Patterns — Builder
**URL:** https://python-patterns.com/... (search-verified)

- Why the GoF Builder is rare in Python: dataclasses/`__init__` + `@dataclass` replaced it.
- `matplotlib.pyplot` = the closest form to a Builder.
- [checked]

### Source 8: Google Python Style Guide
**URL:** https://google.github.io/styleguide/pyguide.html

- **Canonical coding standards:** no catch-all `except`, no mutable default args, line length 80.
- **Naming, docstrings, comments, imports.**
- The most influential style guide in production.
- [checked]

### Source 9: Ruff FAQ
**URL:** https://docs.astral.sh/ruff/... (search-verified)

- Ruff replaces flake8/black/isort; Ruff + mypy complementary.
- The toolchain architecture in production.
- [checked]

### Source 10: Python logging HOWTO
**URL:** https://docs.python.org/3/library/logging.html

- Logger → Handler → Formatter pipeline.
- **Never log to root, only `NullHandler` for libraries.**
- The production logging pattern: one logger per module, handlers at the top.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="Two module loggers pass records up to the package logger, which a library gives only a NullHandler, then up to the root logger, where the app adds handlers. Each handler has a formatter and writes to the console or a log file."><title>Two module loggers pass records up to the package logger, which a library gives only a NullHandler, then up to the root logger, where the app adds handlers. Each handler has a formatter and writes to the console or a log file.</title><desc>Records go up from module loggers to the root; only the app, at the top, decides where they are written and how they look.</desc>
<defs><marker id="d032b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d032c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="18" y="16" width="210" height="48" rx="5"/><text x="123" y="37" text-anchor="middle">logger pkg.data</text><text class="s m" x="123" y="55" text-anchor="middle">getLogger(__name__)</text>
<rect class="bxa" x="252" y="16" width="210" height="48" rx="5"/><text x="357" y="37" text-anchor="middle">logger pkg.model</text><text class="s m" x="357" y="55" text-anchor="middle">getLogger(__name__)</text>
<path class="la" d="M123,64 L196,98" marker-end="url(#d032c)"/>
<path class="la" d="M357,64 L284,98" marker-end="url(#d032c)"/>
<rect class="bx" x="135" y="100" width="210" height="48" rx="5"/><text x="240" y="121" text-anchor="middle">logger pkg</text><text class="s m" x="240" y="139" text-anchor="middle">library: NullHandler only</text>
<path class="la" d="M240,148 V174" marker-end="url(#d032c)"/>
<text class="s m" x="250" y="166">propagate up</text>
<rect class="bx" x="135" y="176" width="210" height="48" rx="5"/><text x="240" y="197" text-anchor="middle">root logger</text><text class="s m" x="240" y="215" text-anchor="middle">app adds handlers here</text>
<path class="ln" d="M200,224 L125,256" marker-end="url(#d032b)"/>
<path class="ln" d="M280,224 L355,256" marker-end="url(#d032b)"/>
<rect class="bx" x="18" y="258" width="210" height="48" rx="5"/><text x="123" y="279" text-anchor="middle">StreamHandler</text><text class="s mono" x="123" y="297" text-anchor="middle">+ Formatter</text>
<rect class="bx" x="252" y="258" width="210" height="48" rx="5"/><text x="357" y="279" text-anchor="middle">FileHandler</text><text class="s mono" x="357" y="297" text-anchor="middle">+ Formatter</text>
<path class="ln" d="M123,306 V330" marker-end="url(#d032b)"/>
<path class="ln" d="M357,306 V330" marker-end="url(#d032b)"/>
<rect class="bxo" x="63" y="332" width="120" height="34" rx="5"/><text x="123" y="354" text-anchor="middle">console</text>
<rect class="bxo" x="297" y="332" width="120" height="34" rx="5"/><text class="mono" x="357" y="354" text-anchor="middle">app.log</text>
<text class="s m" x="240" y="390" text-anchor="middle">Code logs on its module logger, never on root.</text>
</svg>
<figcaption>Records go up from module loggers to the root; only the app, at the top, decides where they are written and how they look.</figcaption>
</figure>

### Source 11: Dagster — factory patterns
**URL:** https://docs.dagster.io/... (search-verified)

- Decorator + registry dict = the Python-native factory form.
- `@reserve` + `@contextmanager` in the registry.
- [checked]

### Source 12 & 13: AWS caching patterns; Hazelcast caching patterns
**URL:** https://docs.aws.amazon.com/... ; https://docs.hazelcast.org/... (search-verified)

- **Cache-aside and write-through** — the two production caching patterns.
- The full 5-pattern set: cache-aside, write-through, write-behind, read-through, invalidation.
- The write-behind (async) distinction is the one used in ML training pipelines (async flush to Redis/S3).
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 462" role="img" aria-label="Three caching patterns. Cache-aside: the app asks the cache, on a miss reads the database and puts the value in the cache. Write-through: the app writes the database and updates the cache in the same write. Write-behind: the app writes only the cache, and the cache flushes to the database later."><title>Three caching patterns. Cache-aside: the app asks the cache, on a miss reads the database and puts the value in the cache. Write-through: the app writes the database and updates the cache in the same write. Write-behind: the app writes only the cache, and the cache flushes to the database later.</title><desc>Cache-aside fills the cache on reads; write-through and write-behind update it on writes, now or later.</desc>
<defs><marker id="d032d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d032e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="18" y="18">Cache-aside (read)</text>
<rect class="bx" x="18" y="28" width="100" height="88" rx="5"/><text x="68" y="77" text-anchor="middle">app</text>
<rect class="bxa" x="330" y="28" width="130" height="36" rx="5"/><text x="395" y="51" text-anchor="middle">cache</text>
<rect class="bx" x="330" y="80" width="130" height="36" rx="5"/><text x="395" y="103" text-anchor="middle">database</text>
<path class="la" d="M118,38 H328" marker-end="url(#d032d)"/><text class="s" x="224" y="34" text-anchor="middle">1 get: miss</text>
<path class="la" d="M118,56 H328" marker-end="url(#d032d)"/><text class="s" x="224" y="52" text-anchor="middle">3 put value</text>
<path class="la" d="M118,98 H328" marker-end="url(#d032d)"/><text class="s" x="224" y="94" text-anchor="middle">2 read</text>
<text class="s m" x="18" y="136">The app fills the cache only on a miss.</text>
<line class="gr" x1="18" y1="148" x2="462" y2="148"/>
<text class="h" x="18" y="170">Write-through</text>
<rect class="bx" x="18" y="180" width="100" height="88" rx="5"/><text x="68" y="229" text-anchor="middle">app</text>
<rect class="bxa" x="330" y="180" width="130" height="36" rx="5"/><text x="395" y="203" text-anchor="middle">cache</text>
<rect class="bx" x="330" y="232" width="130" height="36" rx="5"/><text x="395" y="255" text-anchor="middle">database</text>
<path class="la" d="M118,250 H328" marker-end="url(#d032d)"/><text class="s" x="224" y="246" text-anchor="middle">1 write</text>
<path class="la" d="M118,198 H328" marker-end="url(#d032d)"/><text class="s" x="224" y="194" text-anchor="middle">2 update cache</text>
<text class="s m" x="18" y="288">Cache stays fresh; every write does both.</text>
<line class="gr" x1="18" y1="300" x2="462" y2="300"/>
<text class="h" x="18" y="322">Write-behind (async)</text>
<rect class="bx" x="18" y="332" width="100" height="94" rx="5"/><text x="68" y="384" text-anchor="middle">app</text>
<rect class="bxa" x="330" y="332" width="130" height="36" rx="5"/><text x="395" y="355" text-anchor="middle">cache</text>
<rect class="bx" x="330" y="396" width="130" height="30" rx="5"/><text x="395" y="416" text-anchor="middle">database</text>
<path class="la" d="M118,350 H328" marker-end="url(#d032d)"/><text class="s" x="224" y="346" text-anchor="middle">1 write</text>
<path class="lw dash" d="M395,368 V394" marker-end="url(#d032e)"/><text class="s wa" x="386" y="386" text-anchor="end">2 flush later</text>
<text class="s m" x="18" y="448">Fast writes, but data not yet flushed can be lost.</text>
</svg>
<figcaption>Cache-aside fills the cache on reads; write-through and write-behind update it on writes, now or later.</figcaption>
</figure>

### Source 14: OPCito — microservices
**URL:** https://www.opcito.com/... (search-verified)

- Timeouts, retries, circuit breakers, idempotency, sagas, observability.
- The full API-gateway protection suite.
- [checked]

---

## The Production Patterns You'll Actually See

| Pattern | Where | Why |
|---------|-------|-----|
| EAFP (`try/except`) | everywhere | Race-free, concise |
| Generator pipelines | data processing | Memory-efficient |
| Context managers (`with`) | resource management | Cleanup guaranteed |
| Decorators | logging, retry, caching | Cross-cutting logic |
| Protocols | typing only | Static duck typing |
| Retry primitives (`tenacity`) | network calls | Reliability |
| Exception taxonomies | domain code | Clear failure modes |
| Logging (module logger + handlers) | everywhere | Observability |
| Caching (cache-aside) | hot data | Speed |
| Registry + decorator | plugin systems | Extensibility |

## What is still missing

- The config pattern (Pydantic `BaseSettings` / `os.environ` + validation)
- Full interview thread on which production patterns interviewers expect
- The "7 patterns" specifically (the exact list from a specific source)
- Deep `@dataclass` usage in ML library core (PyTorch/Sklearn) — partially covered via ApplyingML

## Next targets

- Production config patterns (Pydantic settings)
- The interview "7 patterns" list vs. actual evidence

---

<!-- Continue appending research findings as we go -->

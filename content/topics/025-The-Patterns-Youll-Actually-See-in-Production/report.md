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

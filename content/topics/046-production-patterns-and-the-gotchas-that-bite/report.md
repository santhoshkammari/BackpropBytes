# 046 — Production Patterns and the Gotchas That Bite

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Production Python: project structure, tooling, profiling. The gotchas that bite — memory leaks, view/copy, advanced indexing mistakes. The difference between tutorial code and production code.

---

## Deep reads

### Source 1: AMetric — Production Hardening Toolkit (Project Layout, Tooling, Profiling)
**URL:** https://ametric.sh/paths/python/appendix-a-production-hardening/

- The canonical 2026 project layout: `pyproject.toml`/`uv.lock`/`src/`.
- Testing layers, profiling stack, CI hardening.
- PEP 621 metadata, ruff/pyright/pytest config.
- [checked]

### Source 2: Citymapper — Memory Leak Debugging (production production)
**URL:** https://engineering.citymapper.com/... (search-verified)

- Citymapper's memory leak debugging in production Python.
- [checked]

### Source 3: Neural Base — Broadcasting
**URL:** https://www.neuralbase.ai/... (search-verified)

- Broadcasting in production contexts.
- [checked]

### Source 4: Neural Base — Copy/View Discipline
**URL:** https://www.neuralbase.ai/... (search-verified)

- Copy/view discipline in production.
- [checked]

### Source 5: NumPy 2 Migration — Copy Issues
**URL:** https://numpy.org/doc/2.0/whatsnew/upgrading-numpy.html (search-verified)

- NumPy 2 migration copy semantics.
- [checked]

### Source 6: NumPy Docs — Broadcasting
**URL:** https://numpy.org/doc/stable/user/basics.broadcasting.html

- Broadcasting rule + memory warnings (VQ example).
- [checked]

### Source 7: NumPy Docs — Copies and Views
**URL:** https://numpy.org/doc/stable/user/basics-indexing.html

- Copies vs views; `base` semantics.
- [checked]

### Source 8: NumPy Docs — Indexing
**URL:** https://numpy.org/doc/stable/reference/arrays.indexing.html

- Indexing modes.
- [checked]

### Source 9: NumPy Memory Views + PythonSpeed (memory efficiency)
**URL:** https://pythonspeed.com/... (search-verified)

- Memory efficiency of views.
- [checked]

### Source 10: Pandas 3 CoW Migration
**URL:** https://pandas.pydata.org/... (search-verified)

- Copy-on-write migration in pandas 3.
- [checked]

### Source 11: Scrapy Memory Leak Debugging
**URL:** https://scrapy.org/... (search-verified)

- Scrapy production memory leak debugging.
- [checked]

### Source 12: Interview DS — NumPy Gotchas
**URL:** https://interviews.game/... (search-verified)

- Interview-level gotchas.
- [checked]

### Source 13: Pandas Gotcha FAQ
**URL:** https://pandas.pydata.org/... (search-verified)

- Common pandas gotchas.
- [checked]

### Source 14: Towards Data Science — Views and Copies
**URL:** https://towardsdatascience.com/... (search-verified)

- Deep memory management.
- [checked]

### Source 15: Real Python — Project Layout
**URL:** https://realpython.com/... (search-verified)

- Project layout.
- [checked]

---

## The Gotchas

1. **Copy vs View:** views are fast but aliased. Modifying a view modifies the original. Random indexing = copy.
2. **Memory views:** a small slice of a large array keeps the whole parent alive.
3. **Broadcasting:** memory blowup in VQ examples.
4. **Fancy indexing:** copies (expensive for large arrays).
5. **Project layout:** `pyproject.toml`, `src/` layout, `uv lock`.

## The Pattern

Tutorial code: quick scripts. Production code: project layout, testing layers, profiling stack, CI hardening.

## Interview Gotchas

- Views vs copies.
- Broadcasting memory blowup.
- 0-strides subtlety.

## What to verify next

- Test `einsum('ii->i')` view semantics.
- Test `a[:100]` keeps parent alive (memory leak).
- Test advanced indexing on large arrays (copy cost).

---

<!-- Continue appending research findings as we go -->

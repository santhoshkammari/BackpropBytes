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

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="a holds 0 to 5. v = a[1:4] is a view over the same three cells of a. c = a[[1,2,3]] copies them into new memory. Writing v[0] changes a[1]; writing c[0] leaves a alone."><title>a holds 0 to 5. v = a[1:4] is a view over the same three cells of a. c = a[[1,2,3]] copies them into new memory. Writing v[0] changes a[1]; writing c[0] leaves a alone.</title><desc>A slice is a view that shares memory with the original; fancy indexing makes a separate copy.</desc>
<defs><marker id="d064a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="104" y="50" text-anchor="end">a</text>
<rect class="bx" x="120" y="30" width="50" height="30" rx="0"/><text class="mono" x="145" y="50" text-anchor="middle">0</text><rect class="bx" x="170" y="30" width="50" height="30" rx="0"/><text class="mono" x="195" y="50" text-anchor="middle">1</text><rect class="bx" x="220" y="30" width="50" height="30" rx="0"/><text class="mono" x="245" y="50" text-anchor="middle">2</text><rect class="bx" x="270" y="30" width="50" height="30" rx="0"/><text class="mono" x="295" y="50" text-anchor="middle">3</text><rect class="bx" x="320" y="30" width="50" height="30" rx="0"/><text class="mono" x="345" y="50" text-anchor="middle">4</text><rect class="bx" x="370" y="30" width="50" height="30" rx="0"/><text class="mono" x="395" y="50" text-anchor="middle">5</text>
<rect class="la dash" x="166" y="25" width="158" height="40" rx="4"/>
<text class="s ac" x="245" y="84" text-anchor="middle">v = a[1:4]: view, same memory</text>
<path class="ln" d="M245,92 V126" marker-end="url(#d064a)"/><text class="s" x="255" y="114">a[[1,2,3]] copies</text>
<rect class="bxo" x="170" y="130" width="50" height="30" rx="0"/><text class="mono" x="195" y="150" text-anchor="middle">1</text><rect class="bxo" x="220" y="130" width="50" height="30" rx="0"/><text class="mono" x="245" y="150" text-anchor="middle">2</text><rect class="bxo" x="270" y="130" width="50" height="30" rx="0"/><text class="mono" x="295" y="150" text-anchor="middle">3</text>
<text class="s ok" x="245" y="180" text-anchor="middle">c: new memory</text>
<text class="mono s wa" x="245" y="216" text-anchor="middle">v[0] = 99 changes a[1]</text>
<text class="mono s ok" x="245" y="240" text-anchor="middle">c[0] = 99 leaves a alone</text>
</svg>
<figcaption>A slice is a view that shares memory with the original; fancy indexing makes a separate copy.</figcaption>
</figure>

## The Pattern

Tutorial code: quick scripts. Production code: project layout, testing layers, profiling stack, CI hardening.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Tutorial code is one script.py file. Production code is a project folder with pyproject.toml, uv.lock, a src folder with the package, and a tests folder."><title>Tutorial code is one script.py file. Production code is a project folder with pyproject.toml, uv.lock, a src folder with the package, and a tests folder.</title><desc>A quick script keeps everything in one file; a production project splits metadata, locked versions, code and tests.</desc>
<text class="h" x="20" y="24">Tutorial</text>
<rect class="bxw" x="20" y="40" width="160" height="170" rx="6"/><text class="mono" x="100" y="70" text-anchor="middle">script.py</text>
<text class="s" x="100" y="104" text-anchor="middle">load + logic</text><text class="s" x="100" y="124" text-anchor="middle">+ output</text><text class="s" x="100" y="144" text-anchor="middle">in one file</text>
<text class="s wa" x="100" y="184" text-anchor="middle">no tests</text>
<text class="h" x="200" y="24">Production</text>
<rect class="bxo" x="200" y="40" width="270" height="170" rx="6"/>
<text class="mono s" x="214" y="70">project/</text><text class="mono s" x="214" y="94">├─ pyproject.toml</text><text class="s m" x="350" y="94">metadata</text><text class="mono s" x="214" y="118">├─ uv.lock</text><text class="s m" x="350" y="118">pinned versions</text><text class="mono s" x="214" y="142">├─ src/</text><text class="mono s" x="214" y="166">│  └─ mypkg/</text><text class="s m" x="350" y="166">your code</text><text class="mono s" x="214" y="190">└─ tests/</text><text class="s m" x="350" y="190">testing layers</text>
</svg>
<figcaption>A quick script keeps everything in one file; a production project splits metadata, locked versions, code and tests.</figcaption>
</figure>

## Interview Gotchas

- Views vs copies.
- Broadcasting memory blowup.
- 0-strides subtlety.

## What to verify next

- Test `einsum('ii->i')` view semantics.
- Test `a[:100]` keeps parent alive (memory leak).
- Test advanced indexing on large arrays (copy cost).

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Top: small = a[:100] then del a; the small view keeps the whole parent buffer alive. Bottom: small = a[:100].copy() then del a; the parent buffer is freed and small owns only its 100 items."><title>Top: small = a[:100] then del a; the small view keeps the whole parent buffer alive. Bottom: small = a[:100].copy() then del a; the parent buffer is freed and small owns only its 100 items.</title><desc>A tiny slice keeps the whole parent array in memory; copying the slice lets the parent be freed.</desc>
<text class="mono s" x="20" y="24">small = a[:100]; del a</text>
<rect class="bxw" x="20" y="36" width="440" height="28" rx="2"/><rect class="bxa" x="20" y="36" width="24" height="28" rx="0"/>
<text class="s wa" x="250" y="55" text-anchor="middle">parent buffer still held</text>
<text class="s" x="20" y="84">small.base → whole buffer: nothing is freed</text>
<text class="mono s" x="20" y="124">small = a[:100].copy(); del a</text>
<rect class="ln dash" x="20" y="136" width="440" height="28" rx="2"/><rect class="bxo" x="20" y="136" width="24" height="28" rx="0"/>
<text class="s m" x="250" y="155" text-anchor="middle">parent freed</text>
<text class="s ok" x="20" y="184">small owns its own 100 items</text>
</svg>
<figcaption>A tiny slice keeps the whole parent array in memory; copying the slice lets the parent be freed.</figcaption>
</figure>

---

<!-- Continue appending research findings as we go -->

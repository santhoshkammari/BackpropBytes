# 085 — Free-threaded build officially supported, Python 3.14 (2025) — PEP 779 Phase II, still opt-in

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

PEP 779 sets the criteria for CPython to make its free-threaded build (the `--disable-gil` build from PEP 703) officially supported: acceptable performance (~10% slower than the with-GIL build, with a 15% hard target for Phase II), acceptable memory (~20% higher, geometric mean on pyperformance), proven stable APIs (no breaking changes since 3.13, with more convenience APIs planned), and better internal documentation. The three-phase plan (PEP 703) is: Phase I — experimental (Python 3.13), Phase II — officially supported but still optional (Python 3.14, this PEP), Phase III — the default flip (decided later). A social change, the status shift means stopping the free-threading transition would now require a PEP; `cibuildwheel` includes 3.14t by default, and libraries such as cffi 2.0 now support 3.14t. In 3.14, the free-threaded build also got the specializing adaptive interpreter (PEP 659) enabled, which brings the single-threaded penalty down to roughly 5-10%. The default remains the GIL build; the free-threaded build is installed as `3.14t` and can be re-GIL-ed at runtime with `-X gil` or `PYTHON_GIL`.

## Deep reads

### Source 1: PEP 779 — Criteria for supported status for free-threaded Python
**URL:** https://peps.python.org/pep-0779/
**Author:** Thomas Wouters, Matt Page, Sam Gross

- "The acceptance of PEP 703 (Making the Global Interpreter Lock Optional in CPython) as announced by the Steering Council, describes three phases of development for the work to remove the Global Interpreter Lock. Phase I started early in the development of Python 3.13, and includes making the free-threaded (GIL-less) Python build available but explicitly experimental. Phase II would make the free-threaded build officially supported but still optional, and phase III would make the free-threaded build the default."
- "This PEP establishes clear expectations and requirements for moving to Phase II, making the free-threaded Python build officially supported."
- "Whether to move forward with PEP 703 (as well as ultimately making it the default) is a question of whether the costs outweigh the benefits. Making free-threaded Python an officially supported build is important to signal that we're now at a stage where the design is finalised, the APIs are usable and stable, and we're satisfied the performance and complexity cost is not prohibitive."
- "We currently have enough packages and tools supporting PEP 703 that it's clear we're on the right path, but not enough to make the final decision."
- Performance: "the performance penalty on linear performance, comparing a free-threaded build against a with-GIL build, as measured by the pyperformance benchmarks... is currently around 10% (except on macOS, where it's more like 3%)."
- Criteria: "Acceptable performance. The Steering Council mentioned they expected free-threaded Python to be around 10-15% slower... For phase II... we propose 15% as a hard performance target." Memory: "We propose a target of 20% (geometric mean, as measured by pyperformance) for phase II." APIs: "We have not needed breaking changes in new APIs... we believe we have proven the viability and stability of the APIs."
- "Note that these are requirements for entering phase II only. The decision to make free-threaded Python the default (phase III) is very different... That's left for a future PEP."

### Source 2: PEP 703 — Making the Global Interpreter Lock Optional in CPython
**URL:** https://peps.python.org/pep-0703/
**Author:** Sam Gross

- "CPython's global interpreter lock ("GIL") prevents multiple threads from executing Python code at the same time. The GIL is an obstacle to using multi-core CPUs from Python efficiently. This PEP proposes adding a build configuration (`--disable-gil`) to CPython to let it run Python code without the global interpreter lock."
- "The global interpreter lock will remain the default for CPython builds and python.org downloads."
- The three phases: "Phase I: Experimental phase... in which the free-threaded build is enabled through a build-time option... At this stage we should make it clear the build is experimental, not supported for 'production use'... Phase II: Supported-but-not-default phase... Phase III: Default phase, at which point the free-threaded build becomes the default (but can initially still be disabled)."
- "When built with `--disable-gil`, CPython will define the `Py_GIL_DISABLED` macro in Python/patchlevel.h. The ABI tag will include the letter 't'. The `--disable-gil` builds of CPython will still support optionally running with the GIL enabled at runtime."
- The Steering Council: "the rollout be gradual and break as little as possible, and that we can roll back any changes that turn out to be too disruptive."
- This PEP is a historical document; the canonical documentation is at the free threading howto.

### Source 3: Henry Schreiner (ISciNumPy.dev) — Python 3.14, free-threading is no longer experimental
**URL:** https://iscinumpy.dev/post/python-314/
**Author:** Henry Schreiner

- "Python π (3.14) is out! The big feature this time around is template strings. Free-threading is no longer experimental. There's also lots more color... Subinterpreters are now accessible without the C-API (finally!), and free-threaded Python is no longer experimental."
- "This is really a social change, but free-threading is no longer experimental. This means that stopping the free-threading transition would now require a PEP."
- "Lots of libraries that didn't support 3.13t are working to add 3.14t support, and `cibuildwheel` includes 3.14t by default. `cffi 2.0` supports 3.14t+, for example."
- "If you want to try out free-threaded Python, that's either '3.14t' or enable the free-threaded option."

## The single fact

PEP 779 defines Phase II: officially supported but still optional (the default remains the GIL build), with 15%-slower performance, 20%-higher memory, no API breakage, and documentation as acceptance criteria — a social change, not an automatic default.

## Source list

1. `pep-779.md` — the Phase-II criteria: performance, memory, APIs, documentation
2. `pep-703.md` — the three-phase rollout: experimental (3.13) → supported (3.14) → default (later), `--disable-gil`
3. `iscinumpy-314.md` — the social change: no longer experimental, cibuildwheel ships 3.14t, libraries moving

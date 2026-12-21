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

<figure class="dg">
<svg viewBox="0 0 480 184" role="img" aria-label="PEP 703's three phases: Phase I, 3.13, experimental build option. Phase II, 3.14, supported but still opt-in, with the bar set by PEP 779. Phase III, later, the default, left for a future PEP."><title>PEP 703's three phases: Phase I, 3.13, experimental build option. Phase II, 3.14, supported but still opt-in, with the bar set by PEP 779. Phase III, later, the default, left for a future PEP.</title><desc>3.14 moves free-threading from experimental to supported; making it the default is a separate, later step.</desc>
<defs><marker id="d107a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="18">PEP 703: three phases</text>
<rect class="bx" x="20" y="30" width="130" height="96" rx="6"/><text class="h" x="85" y="52" text-anchor="middle">Phase I</text><text x="85" y="74" text-anchor="middle">3.13</text><text class="s m" x="85" y="94" text-anchor="middle">experimental</text><text class="s m" x="85" y="112" text-anchor="middle">build option</text>
<path class="ln" d="M150,78 H173" marker-end="url(#d107a)"/>
<rect class="bxa" x="175" y="30" width="130" height="96" rx="6"/><text class="h" x="240" y="52" text-anchor="middle">Phase II</text><text x="240" y="74" text-anchor="middle">3.14</text><text class="s" x="240" y="94" text-anchor="middle">supported</text><text class="s" x="240" y="112" text-anchor="middle">still opt-in</text>
<path class="ln" d="M305,78 H328" marker-end="url(#d107a)"/>
<rect class="bx dash" x="330" y="30" width="130" height="96" rx="6"/><text class="h" x="395" y="52" text-anchor="middle">Phase III</text><text x="395" y="74" text-anchor="middle">later</text><text class="s m" x="395" y="94" text-anchor="middle">the default</text><text class="s m" x="395" y="112" text-anchor="middle">future PEP</text>
<text class="s ac" x="240" y="146" text-anchor="middle">PEP 779 sets the bar</text>
<text class="s m" x="20" y="174">Default stays the GIL build until Phase III.</text>
</svg>
<figcaption>3.14 moves free-threading from experimental to supported; making it the default is a separate, later step.</figcaption>
</figure>

- "This PEP establishes clear expectations and requirements for moving to Phase II, making the free-threaded Python build officially supported."
- "Whether to move forward with PEP 703 (as well as ultimately making it the default) is a question of whether the costs outweigh the benefits. Making free-threaded Python an officially supported build is important to signal that we're now at a stage where the design is finalised, the APIs are usable and stable, and we're satisfied the performance and complexity cost is not prohibitive."
- "We currently have enough packages and tools supporting PEP 703 that it's clear we're on the right path, but not enough to make the final decision."
- Performance: "the performance penalty on linear performance, comparing a free-threaded build against a with-GIL build, as measured by the pyperformance benchmarks... is currently around 10% (except on macOS, where it's more like 3%)."
- Criteria: "Acceptable performance. The Steering Council mentioned they expected free-threaded Python to be around 10-15% slower... For phase II... we propose 15% as a hard performance target." Memory: "We propose a target of 20% (geometric mean, as measured by pyperformance) for phase II." APIs: "We have not needed breaking changes in new APIs... we believe we have proven the viability and stability of the APIs."

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="Single-thread slowdown versus the GIL build: about 10 percent typically and about 3 percent on macOS when PEP 779 was written, roughly 5 to 10 percent in the 3.14 release, all under the 15 percent Phase II limit. Memory may be up to 20 percent higher."><title>Single-thread slowdown versus the GIL build: about 10 percent typically and about 3 percent on macOS when PEP 779 was written, roughly 5 to 10 percent in the 3.14 release, all under the 15 percent Phase II limit. Memory may be up to 20 percent higher.</title><desc>The measured single-thread cost sits under the 15% bar that Phase II requires.</desc>
<path class="lw dash" d="M330,38 V148"/><text class="s wa" x="330" y="30" text-anchor="middle">speed limit 15%</text>
<text class="s" x="16" y="59">PEP 779: typical</text><rect class="bxa" x="150" y="44" width="120" height="22"/><text class="s" x="276" y="59">~10%</text>
<text class="s" x="16" y="95">PEP 779: macOS</text><rect class="bxa" x="150" y="80" width="36" height="22"/><text class="s" x="192" y="95">~3%</text>
<text class="s" x="16" y="131">3.14 release</text><rect class="bxo" x="150" y="116" width="60" height="22"/><rect class="bxo dash" x="210" y="116" width="60" height="22"/><text class="s" x="276" y="131">5–10%</text>
<text class="s" x="16" y="175">memory limit</text><rect class="bx dash" x="150" y="160" width="240" height="22"/><text class="s m" x="270" y="175" text-anchor="middle">allowed up to 20%</text>
<path class="ln" d="M150,200 H450"/>
<text class="s m" x="150" y="216" text-anchor="middle">0%</text><text class="s m" x="210" y="216" text-anchor="middle">5%</text><text class="s m" x="270" y="216" text-anchor="middle">10%</text><text class="s m" x="330" y="216" text-anchor="middle">15%</text><text class="s m" x="390" y="216" text-anchor="middle">20%</text><text class="s m" x="450" y="216" text-anchor="middle">25%</text>
<text class="s m" x="300" y="236" text-anchor="middle">extra cost vs the GIL build</text>
</svg>
<figcaption>The measured single-thread cost sits under the 15% bar that Phase II requires.</figcaption>
</figure>

- "Note that these are requirements for entering phase II only. The decision to make free-threaded Python the default (phase III) is very different... That's left for a future PEP."

### Source 2: PEP 703 — Making the Global Interpreter Lock Optional in CPython
**URL:** https://peps.python.org/pep-0703/
**Author:** Sam Gross

- "CPython's global interpreter lock ("GIL") prevents multiple threads from executing Python code at the same time. The GIL is an obstacle to using multi-core CPUs from Python efficiently. This PEP proposes adding a build configuration (`--disable-gil`) to CPython to let it run Python code without the global interpreter lock."
- "The global interpreter lock will remain the default for CPython builds and python.org downloads."
- The three phases: "Phase I: Experimental phase... in which the free-threaded build is enabled through a build-time option... At this stage we should make it clear the build is experimental, not supported for 'production use'... Phase II: Supported-but-not-default phase... Phase III: Default phase, at which point the free-threaded build becomes the default (but can initially still be disabled)."
- "When built with `--disable-gil`, CPython will define the `Py_GIL_DISABLED` macro in Python/patchlevel.h. The ABI tag will include the letter 't'. The `--disable-gil` builds of CPython will still support optionally running with the GIL enabled at runtime."

<figure class="dg">
<svg viewBox="0 0 480 234" role="img" aria-label="Two builds side by side. python3.14: GIL on, ABI tag cp314, the default download. python3.14t: GIL off but can be turned on with -X gil, ABI tag cp314t, an opt-in install. The t build is made with --disable-gil and defines Py_GIL_DISABLED."><title>Two builds side by side. python3.14: GIL on, ABI tag cp314, the default download. python3.14t: GIL off but can be turned on with -X gil, ABI tag cp314t, an opt-in install. The t build is made with --disable-gil and defines Py_GIL_DISABLED.</title><desc>The two builds live side by side; the t in the ABI tag keeps their C extension wheels apart.</desc>
<rect class="bx" x="20" y="14" width="210" height="34" rx="5"/><text class="mono" x="125" y="36" text-anchor="middle">python3.14</text>
<rect class="bxa" x="250" y="14" width="210" height="34" rx="5"/><text class="mono" x="355" y="36" text-anchor="middle">python3.14t</text>
<rect class="bx" x="20" y="60" width="210" height="40" rx="4"/><text class="s" x="125" y="84" text-anchor="middle">GIL on</text>
<rect class="bxa" x="250" y="60" width="210" height="40" rx="4"/><text class="s" x="355" y="76" text-anchor="middle">GIL off</text><text class="s m" x="355" y="92" text-anchor="middle">on with -X gil</text>
<rect class="bx" x="20" y="108" width="210" height="40" rx="4"/><text class="s mono" x="125" y="132" text-anchor="middle">ABI tag: cp314</text>
<rect class="bxa" x="250" y="108" width="210" height="40" rx="4"/><text class="s mono" x="355" y="132" text-anchor="middle">ABI tag: cp314t</text>
<rect class="bx" x="20" y="156" width="210" height="40" rx="4"/><text class="s" x="125" y="180" text-anchor="middle">default download</text>
<rect class="bxa" x="250" y="156" width="210" height="40" rx="4"/><text class="s" x="355" y="180" text-anchor="middle">opt-in install</text>
<text class="s m" x="20" y="222">t build: --disable-gil, defines Py_GIL_DISABLED.</text>
</svg>
<figcaption>The two builds live side by side; the t in the ABI tag keeps their C extension wheels apart.</figcaption>
</figure>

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

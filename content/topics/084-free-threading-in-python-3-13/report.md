# 084 — Free-threading in Python 3.13

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Starting with the 3.13 release, CPython supports a build of Python called free threading where the global interpreter lock (GIL) is disabled (`--disable-gil` in the build configuration). Free-threaded execution allows for full utilization of the available processing power by running threads in parallel on multi-core hardware — the one feature threading has never had on CPython. The measured impact is straightforward on an 8-core/16-thread workstation: pure-Python hashing with ThreadPoolExecutor took 12.5s at 4, 8, and 16 workers on 3.13 (GIL) — zero speedup, exactly as expected, because under the GIL CPU-bound pure-Python serializes onto one core — versus 3.7s, 2.1s, and 2.0s on 3.13t (no-GIL), a near-linear 4x speedup that saturates at the 8 physical cores. The tradeoff is real: single-threaded 6% slower (12.8s vs 13.6s, the 5-10% regression documented in PEP 703), and a threaded benchmark on macOS went from 17.14s with the GIL to 8.19s without it (corrected later to 4.01s vs 1.38s). Free-threaded builds also re-enable the GIL at runtime when an extension module is not marked free-thread safe.

---

## Deep reads

### Source 1: Python docs — support for free threading
**URL:** https://docs.python.org/3/howto/free-threading-python.html
**Author:** Python Documentation

- "Starting with the 3.13 release, CPython has support for a build of Python called free threading where the global interpreter lock (GIL) is disabled."
- "Free-threaded execution allows for full utilization of the available processing power by running threads in parallel on available CPU cores. While not all software will benefit from this automatically, programs designed with threading in mind will run faster on multi-core hardware."
- "Some third-party packages, in particular ones with an extension module, may not be ready for use in a free-threaded build, and will re-enable the GIL."
- "When building CPython from source, the `--disable-gil` configure option should be used to build a free-threaded Python interpreter."
- "The official macOS and Windows installers optionally support installing free-threaded Python binaries."
- "Free-threaded builds of CPython support optionally running with the GIL enabled at runtime using the environment variable `PYTHON_GIL` or the command-line option `-X gil`."
- "The GIL may also automatically be enabled when importing a C-API extension module that is not explicitly marked as supporting free threading. A warning will be printed in this case."

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="The free-threaded build starts with the GIL off. On import of a C extension: if it is marked free-thread safe the GIL stays off; if not, the GIL is turned on and a warning is printed. -X gil or PYTHON_GIL can also force it on."><title>The free-threaded build starts with the GIL off. On import of a C extension: if it is marked free-thread safe the GIL stays off; if not, the GIL is turned on and a warning is printed. -X gil or PYTHON_GIL can also force it on.</title><desc>One old extension is enough to bring the GIL back for the whole process.</desc>
<defs><marker id="d106a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="14" width="440" height="34" rx="6"/><text x="240" y="36" text-anchor="middle">free-threaded build: GIL off</text>
<path class="ln" d="M240,48 V78" marker-end="url(#d106a)"/>
<rect class="bx" x="90" y="80" width="300" height="44" rx="5"/><text x="240" y="99" text-anchor="middle">import a C extension</text><text class="s m" x="240" y="116" text-anchor="middle">marked free-thread safe?</text>
<path class="ln" d="M180,124 V140 H120 V158" marker-end="url(#d106a)"/>
<path class="ln" d="M300,124 V140 H360 V158" marker-end="url(#d106a)"/>
<rect class="bxo" x="20" y="160" width="200" height="44" rx="5"/><text x="120" y="187" text-anchor="middle">yes: GIL stays off</text>
<rect class="bxw" x="260" y="160" width="200" height="44" rx="5"/><text x="360" y="179" text-anchor="middle">no: GIL turned on</text><text class="s m" x="360" y="196" text-anchor="middle">a warning is printed</text>
<text class="s m" x="20" y="232">Can also force it on: -X gil or PYTHON_GIL.</text>
</svg>
<figcaption>One old extension is enough to bring the GIL back for the whole process.</figcaption>
</figure>

- "The free-threaded build has additional overhead when executing Python code compared to the default GIL-enabled build. On the pyperformance benchmark suite, the average overhead ranges from about 1% on macOS aarch64 to 8% on x86-64 Linux systems."

### Source 2: Linpolly — Python 3.13 No-GIL in practice
**URL:** https://blog.linpolly.com/blog/python-3-13-no-gil-real-world-performance-benchmark
**Author:** Linpolly

- Workstation: 8 core / 16 thread (Ryzen 7700X). Pure-Python perceptual hash of 200 image files with ThreadPoolExecutor.
- Benchmark table:
  | workers | 3.13 (GIL) | 3.13t (no-GIL) |
  |---|---|---|
  | 1 | 12.8s | 13.6s |
  | 4 | 12.5s | 3.7s |
  | 8 | 12.6s | 2.1s |
  | 16 | 12.7s | 2.0s |
- "First, adding threads on the GIL build does nothing, exactly as expected: CPU-bound pure-Python under the GIL serializes onto one core; extra threads just add context-switch overhead."
- "Second, no-GIL hits near-linear 4x speedup at 4 threads. Saturates at 8 because that's the physical core count."
- "Third, single-threaded is 6% slower (12.8s vs 13.6s), aligned with the 5-10% regression PEP 703 documents. If your production code is mostly single-threaded batch work, switching makes you slower."

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Bar chart of the Linpolly benchmark. GIL build: 12.8, 12.5, 12.6, 12.7 seconds at 1, 4, 8, 16 workers. No-GIL build: 13.6, 3.7, 2.1, 2.0 seconds."><title>Bar chart of the Linpolly benchmark. GIL build: 12.8, 12.5, 12.6, 12.7 seconds at 1, 4, 8, 16 workers. No-GIL build: 13.6, 3.7, 2.1, 2.0 seconds.</title><desc>Lower is faster: extra threads do nothing with the GIL, and help up to the core count without it.</desc>
<rect class="bx" x="60" y="10" width="14" height="12"/><text class="s" x="80" y="20">3.13 (GIL)</text>
<rect class="bxo" x="200" y="10" width="14" height="12"/><text class="s" x="220" y="20">3.13t (no GIL)</text>
<line class="gr" x1="60" y1="168.6" x2="460" y2="168.6"/><line class="gr" x1="60" y1="97.1" x2="460" y2="97.1"/>
<path class="ln" d="M60,30 V240 H460"/>
<text class="s m" x="54" y="244" text-anchor="end">0 s</text><text class="s m" x="54" y="173" text-anchor="end">5 s</text><text class="s m" x="54" y="101" text-anchor="end">10 s</text>
<rect class="bx" x="76" y="57.1" width="32" height="182.9"/><rect class="bxo" x="112" y="45.7" width="32" height="194.3"/>
<text class="s" x="92" y="52" text-anchor="middle">12.8</text><text class="s" x="128" y="41" text-anchor="middle">13.6</text>
<rect class="bx" x="176" y="61.4" width="32" height="178.6"/><rect class="bxo" x="212" y="187.1" width="32" height="52.9"/>
<text class="s" x="192" y="56" text-anchor="middle">12.5</text><text class="s" x="228" y="182" text-anchor="middle">3.7</text>
<rect class="bx" x="276" y="60" width="32" height="180"/><rect class="bxo" x="312" y="210" width="32" height="30"/>
<text class="s" x="292" y="55" text-anchor="middle">12.6</text><text class="s" x="328" y="205" text-anchor="middle">2.1</text>
<rect class="bx" x="376" y="58.6" width="32" height="181.4"/><rect class="bxo" x="412" y="211.4" width="32" height="28.6"/>
<text class="s" x="392" y="54" text-anchor="middle">12.7</text><text class="s" x="428" y="206" text-anchor="middle">2.0</text>
<text class="s" x="110" y="258" text-anchor="middle">1</text><text class="s" x="210" y="258" text-anchor="middle">4</text><text class="s" x="310" y="258" text-anchor="middle">8</text><text class="s" x="410" y="258" text-anchor="middle">16</text>
<text class="s m" x="260" y="276" text-anchor="middle">workers (8 cores, 16 threads)</text>
<text class="s" x="20" y="302">GIL build: flat at every worker count.</text>
<text class="s ok" x="20" y="320">No GIL: drops until 8 workers = 8 cores.</text>
</svg>
<figcaption>Lower is faster: extra threads do nothing with the GIL, and help up to the core count without it.</figcaption>
</figure>

### Source 3: Simon Willison — trying free-threaded Python on macOS
**URL:** https://til.simonwillison.net/python/trying-free-threaded-python
**Author:** Simon Willison

- "No free-threading (with the GIL) - reported 99% CPU usage: Free-threading (no GIL) - reported 258.8% CPU usage."

<figure class="dg">
<svg viewBox="0 0 480 160" role="img" aria-label="CPU use in Simon Willison's test: 99 percent with the GIL, 258.8 percent without it, where 100 percent is one core busy."><title>CPU use in Simon Willison's test: 99 percent with the GIL, 258.8 percent without it, where 100 percent is one core busy.</title><desc>With the GIL the threads share about one core; without it they spread over more than two.</desc>
<text class="h" x="16" y="20">CPU use (100% = one core busy)</text>
<line class="gr" x1="220" y1="32" x2="220" y2="130"/><line class="gr" x1="340" y1="32" x2="340" y2="130"/><line class="gr" x1="460" y1="32" x2="460" y2="130"/>
<text x="16" y="58">with GIL</text><rect class="bxw" x="100" y="40" width="118.8" height="26"/><text class="s" x="225" y="58">99%</text>
<text x="16" y="108">no GIL</text><rect class="bxo" x="100" y="90" width="310.6" height="26"/><text class="s" x="417" y="108">258.8%</text>
<path class="ln" d="M100,130 H460"/>
<text class="s m" x="100" y="146" text-anchor="middle">0%</text><text class="s m" x="220" y="146" text-anchor="middle">100%</text><text class="s m" x="340" y="146" text-anchor="middle">200%</text><text class="s m" x="456" y="146" text-anchor="middle">300%</text>
</svg>
<figcaption>With the GIL the threads share about one core; without it they spread over more than two.</figcaption>
</figure>

- "First with the GIL in place: 10 tasks of size 1000000 with 4 threads, Time with threads: 17.14 seconds."
- "And then without the GIL: 10 tasks of size 1000000 with 4 threads, Time with threads: 8.19 seconds."
- Corrected benchmark (10 tasks of size 10,000,000): Free-threading (no GIL): 4 threads: 1.38s, 8 threads: 1.10s, 12 threads: 1.00s. With the GIL: 4 threads: 4.01s, 8 threads: 4.03s, 12 threads: 3.92s — showing the GIL bottleneck: scaling from 4 to 12 threads adds nothing.

## The single fact

Free threading (Python 3.13, `--disable-gil`) lets multithreaded CPU-bound work run on all cores: 12.5s → 3.7s at 4 threads on an 8-core machine, saturating at 8; the cost is a 5-10% single-threaded regression, and the GIL returns automatically for extensions not built free-thread safe.

## Source list

1. `python-docs-free-threading.md` — the official howto: the build, `--disable-gil`, `--enable-gil`, single-threaded overhead 1-8%
2. `linpolly-benchmark.md` — the real-world measurement: ThreadPoolExecutor 1/4/8/16 workers, 6% single-threaded regression
3. `simon-tils.md` — the macOS trial: 17.14s vs 8.19s, corrected 4.01s vs 1.38-1.00s, 99% vs 258.8% CPU

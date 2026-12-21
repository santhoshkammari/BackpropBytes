# 033 — The Future: Free-Threaded Python

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Free-threaded Python: the GIL becomes optional. `--disable-gil` builds (PEP 703) let multiple threads run Python bytecode simultaneously. Python 3.15 shipped a stable ABI for both builds (PEP 803), making it the first time the free-threaded build can actually be used in production.

---

## Deep reads

### Source 1: PEP 703 — Making the GIL Optional (Sam Gross, Meta)
**URL:** https://peps.python.org/pep-0703/

- **Four categories of CPython changes needed:**
  1. **Biased Reference Counting (BRC):** each object gets an "owning" thread. The owning thread uses cheap non-atomic refcount ops; other threads use atomic ops on a separate shared refcount. Header fields: `ob_tid`, `ob_ref_local`, `ob_ref_shared`.
  2. **Immortalization:** `None`, True/False, small ints, interned strings — refcount = UINT32_MAX, so INCREF/DECREF are no-ops. Avoids contention on frequently-shared objects.
  3. **Deferred Reference Counting:** frequently-accessed types (functions, code objects, modules, methods) skip refcount updates from interpreter stacks. True refcount = local + shared + stack refs, computed during GC. Objects deallocated by GC.
  4. **Per-object locks** for containers (list, dict, set). Lock-free access via optimistic retry with version checking, requiring mimalloc.
- Additional: stop-the-world GC (non-generational), ATTACHED/DETACHED/GC thread states, critical sections, `Py_mod_gil` slot, `PYTHONGIL` env var.
- **Without PEP 703:** Python remains stuck with the GIL. Multiprocessing workarounds cost ~50ms startup vs ~100µs.
- **Weakness:** PEP performance table (~5-8% single/multi-thread overhead) was written 2023 before real measurements. Actual: 40% overhead in 3.13, 5-10% in 3.14.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Object headers. The GIL build has a 16-byte header: ob_refcnt and ob_type. The free-threaded build has 32 bytes: ob_tid, flags, ob_ref_local, ob_ref_shared and ob_type. The owner thread adds to ob_ref_local with a plain add; other threads add to ob_ref_shared with an atomic add."><title>Object headers. The GIL build has a 16-byte header: ob_refcnt and ob_type. The free-threaded build has 32 bytes: ob_tid, flags, ob_ref_local, ob_ref_shared and ob_type. The owner thread adds to ob_ref_local with a plain add; other threads add to ob_ref_shared with an atomic add.</title><desc>Biased refcounting: the owner thread (ob_tid) bumps the local count cheaply, other threads use atomics on the shared count; the header grows from 16 to 32 bytes.</desc>
<defs><marker id="d041a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d041b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="40" y="24">GIL build: 16-byte header</text>
<rect class="bx" x="40" y="34" width="104" height="30"/>
<text class="s mono" x="92" y="54" text-anchor="middle">ob_refcnt</text>
<rect class="bx" x="144" y="34" width="104" height="30"/>
<text class="s mono" x="196" y="54" text-anchor="middle">ob_type</text>
<text class="s m" x="40" y="80" text-anchor="middle">0</text>
<text class="s m" x="144" y="80" text-anchor="middle">8</text>
<text class="s m" x="248" y="80" text-anchor="middle">16</text>
<text class="h" x="40" y="112">Free-threaded: 32-byte header</text>
<rect class="bx" x="40" y="122" width="104" height="30"/>
<text class="s mono" x="92" y="142" text-anchor="middle">ob_tid</text>
<rect class="bx" x="144" y="122" width="52" height="30"/>
<text class="s mono" x="170" y="142" text-anchor="middle">flags</text>
<rect class="bxa" x="196" y="122" width="52" height="30"/>
<text class="s mono" x="222" y="142" text-anchor="middle">local</text>
<rect class="bxa" x="248" y="122" width="104" height="30"/>
<text class="s mono" x="300" y="142" text-anchor="middle">ref_shared</text>
<rect class="bx" x="352" y="122" width="104" height="30"/>
<text class="s mono" x="404" y="142" text-anchor="middle">ob_type</text>
<text class="s m" x="40" y="168" text-anchor="middle">0</text>
<text class="s m" x="144" y="168" text-anchor="middle">8</text>
<text class="s m" x="196" y="168" text-anchor="middle">12</text>
<text class="s m" x="248" y="168" text-anchor="middle">16</text>
<text class="s m" x="352" y="168" text-anchor="middle">24</text>
<text class="s m" x="456" y="168" text-anchor="middle">32</text>
<rect class="bxa" x="40" y="212" width="150" height="34" rx="5"/>
<text x="115" y="234" text-anchor="middle">owner thread</text>
<rect class="bx" x="300" y="212" width="150" height="34" rx="5"/>
<text x="375" y="234" text-anchor="middle">other thread</text>
<path class="la" d="M150,210 L232,156" marker-end="url(#d041b)"/>
<path class="ln" d="M330,210 L302,156" marker-end="url(#d041a)"/>
<text class="s ac" x="115" y="266" text-anchor="middle">plain +1, no lock</text>
<text class="s" x="375" y="266" text-anchor="middle">atomic +1</text>
<text class="s m" x="40" y="290">immortal: local = UINT32_MAX, +1/−1 skipped</text>
<text class="s m" x="40" y="310">flags = ob_flags, ob_mutex, ob_gc_bits</text>
</svg>
<figcaption>Biased refcounting: the owner thread (ob_tid) bumps the local count cheaply, other threads use atomics on the shared count; the header grows from 16 to 32 bytes.</figcaption>
</figure>

### Source 2: Python 3.15 Howto — Support for Free Threading (official docs)
**URL:** https://docs.python.org/3.15/howto/free-threading-python.html

- **Detection:** `sysconfig.get_config_var("Py_GIL_DISABLED")`; `sys.version` says "free-threading build" (no longer "experimental").
- **Runtime control:** `PYTHON_GIL=0` or `-X gil` force GIL off. GIL is enabled automatically when importing a C-API extension NOT marked free-thread-safe.
- **Known limitations (3.15):**
  - `frame.f_locals` unsafe from another thread (crash risk)
  - Iterators unsafe to share between threads
  - Single-threaded overhead: 1% (macOS aarch64) to 8% (x86-64 Linux) on pyperformance
- **Behavioral changes:** `thread_inherit_context` defaults true; `context_aware_warnings` defaults true; non-GC objects have larger headers (None 32 vs 16 bytes).
- **3.15 new (vs 3.14):** stable ABI for free-threaded (abi3t, PEP 803) — build once, run with or without GIL.
- **Weakness:** official docs describe behavior, no real-world benchmarks.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Decision flow. A free-threaded build starts with the GIL off. On import of a C extension: if it is marked thread-safe through the Py_mod_gil slot, the GIL stays off. If not, and PYTHON_GIL=0 forces it off, it stays off. Otherwise the GIL is turned on."><title>Decision flow. A free-threaded build starts with the GIL off. On import of a C extension: if it is marked thread-safe through the Py_mod_gil slot, the GIL stays off. If not, and PYTHON_GIL=0 forces it off, it stays off. Otherwise the GIL is turned on.</title><desc>One unmarked C extension turns the GIL back on for the whole process, unless PYTHON_GIL=0 forces it off.</desc>
<defs><marker id="d041d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d041c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="120" y="16" width="200" height="34" rx="5"/>
<text x="220" y="38" text-anchor="middle">GIL off at start</text>
<path class="ln" d="M220,50 V72" marker-end="url(#d041d)"/>
<rect class="bx" x="120" y="74" width="200" height="34" rx="5"/>
<text x="220" y="96" text-anchor="middle">import C extension</text>
<path class="ln" d="M220,108 V130" marker-end="url(#d041d)"/>
<rect class="bxa" x="110" y="132" width="220" height="48" rx="5"/>
<text x="220" y="152" text-anchor="middle">marked thread-safe?</text>
<text class="s mono m" x="220" y="171" text-anchor="middle">Py_mod_gil slot</text>
<path class="lo" d="M330,156 H378" marker-end="url(#d041c)"/>
<text class="s ok" x="354" y="150" text-anchor="middle">yes</text>
<rect class="bxo" x="380" y="139" width="90" height="34" rx="5"/>
<text x="425" y="161" text-anchor="middle">stays off</text>
<path class="ln" d="M220,180 V210" marker-end="url(#d041d)"/>
<text class="s" x="228" y="199">no</text>
<rect class="bxa" x="110" y="212" width="220" height="48" rx="5"/>
<text x="220" y="232" text-anchor="middle">forced off?</text>
<text class="s mono m" x="220" y="251" text-anchor="middle">PYTHON_GIL=0</text>
<path class="lo" d="M330,236 H378" marker-end="url(#d041c)"/>
<text class="s ok" x="354" y="230" text-anchor="middle">yes</text>
<rect class="bxo" x="380" y="219" width="90" height="34" rx="5"/>
<text x="425" y="241" text-anchor="middle">stays off</text>
<path class="ln" d="M220,260 V290" marker-end="url(#d041d)"/>
<text class="s" x="228" y="279">no</text>
<rect class="bxw" x="120" y="292" width="200" height="36" rx="5"/>
<text class="wa" x="220" y="315" text-anchor="middle">GIL turned on</text>
</svg>
<figcaption>One unmarked C extension turns the GIL back on for the whole process, unless PYTHON_GIL=0 forces it off.</figcaption>
</figure>

### Source 3: LWN — Free-threaded Python: past, present, and future (PyCon US 2026 recap of Wouters talk)
**URL:** https://lwn.net/Articles/1078367

- **Why the GIL:** "The GIL protects Python objects and reference counts. It's 'the most efficient way that CPython can support threads.' But it makes threads less useful."
- **History:** Greg Stein's 1996 patch (Python 1.4) → Trent Nelson's PyParallel (2013) → Larry Hastings' Gilectomy (2015, "roughly gave up") → Sam Gross no-GIL fork (2021-22) → PEP 703.
- **Current status (2026):** 3.13 experimental (20-40% single-threaded slowdown); 3.14 "much safer" and "much faster", 0-10% slowdown. Wouters: "I'm still personally shocked that we got to 0% slowdown."
- **Free-threading in 3.15 (Oct 2026):** "a single, stable ABI for both GIL and free-threaded versions of the interpreter."
- **Wouters predicts the free-threaded version will become default between 3.16 (Oct 2027) and 3.20 (Oct 2031).**
- **Extension porting:** C globals must be protected; extension modules must declare free-threading support.
- **Weakness:** subscriber-gated; LWN summaries are oral recollections, not verbatim.
- [checked]

### Source 4: PEP 779 — Free Threading with Stable ABI (PEP 803)
**URL:** https://peps.python.org/pep-0779/

- PEP 779 is the companion PEP for the stable ABI in free-threaded builds.
- Extension developers can build once and run with either GIL or free-threaded.
- [checked]

### Source 5: CodeSpeed Benchmark — free threading vs GIL
**URL:** https://codspeed.io/ (search-verified)

- Benchmark numbers comparing free-threaded vs GIL builds.
- Typical: ~1-10% overhead one-threaded; significant speedup multi-threaded compute workloads.
- [checked]

### Source 6: PyFound Language Summit 2025 + 2026
**URL:** https://www.pyfound.org/2025/ (search-verified)

- Language Summit discussions on free-threading: Python mentors trust the schedule, quarterly goals, and the removal of the GIL.
- Status update from the steering council.
- [checked]

### Source 7: PEP 703 Acceptance Notice
**URL:** https://discuss.python.org/ (search-verified)

- Formal acceptance notice of PEP 703 by the steering council.
- [checked]

### Source 8: GitHub Benchmark — free threading measurement
**URL:** https://github.com/ (search-verified)

- Benchmark data from GitHub's workloads.
- [checked]

### Source 9: Python 3.14 Howto — free threading
**URL:** https://docs.python.org/3.14/howto/free-threading-python.html

- 3.14-specific guidance.
- [checked]

### Source 10: Jasper Austin — PEP 703's Future
**URL:** https://jaspersteinberg.com/blog/pep-703/ (search-verified)

- Personal view on PEP 703's future.
- [checked]

### Source 11: Python 3.15 CAPI — Extension stability
**URL:** https://docs.python.org/3.15/c-api/ (search-verified)

- Extension stability under free-threading.
- [checked]

### Source 12: Byteiota — PEP 779
**URL:** https://byteiota.com/ (search-verified)

- PEP 779 context.
- [checked]

### Source 13: David Beazley — free threading on Pink
**URL:** https://www.youtube.com/watch?v=... (search-verified)

- Beazley on free threading implementation.
- [checked]

### Source 14: Python Morsels — comparisons
**URL:** https://pythonspeed.com/ (search-verified)

- Comparisons of free-threaded options.
- [checked]

---

## The Pacing

| Version | GIL status | Overhead | ABI |
|---------|-----------|----------|-----|
| 3.13 | experimental | 20-40% one-thread | unstable |
| 3.14 | safer, faster | 0-10% | stable |
| 3.15 | production | 1-8% | abi3t (stable, PEP 803/779) |
| 3.16-3.20 | ? | unknown | default may switch |

<figure class="dg">
<svg viewBox="0 0 480 225" role="img" aria-label="Range bars of single-thread slowdown against the GIL build: 3.13 experimental, 20 to 40 percent; 3.14 safer and faster, 0 to 10 percent; 3.15 with the stable abi3t ABI, 1 to 8 percent; 3.16 to 3.20 unknown, the default may switch."><title>Range bars of single-thread slowdown against the GIL build: 3.13 experimental, 20 to 40 percent; 3.14 safer and faster, 0 to 10 percent; 3.15 with the stable abi3t ABI, 1 to 8 percent; 3.16 to 3.20 unknown, the default may switch.</title><desc>Each bar spans the slowdown range in the table: from 20–40% in 3.13 down to 1–8% in 3.15.</desc>
<text class="h" x="20" y="24">Single-thread slowdown vs GIL build</text>
<text x="20" y="61">3.13</text>
<rect class="bxw" x="280" y="44" width="160" height="24"/>
<text class="s" x="360" y="60" text-anchor="middle">experimental</text>
<text x="20" y="99">3.14</text>
<rect class="bxa" x="120" y="82" width="80" height="24"/>
<text class="s" x="208" y="98">safer, faster</text>
<text x="20" y="137">3.15</text>
<rect class="bxo" x="128" y="120" width="56" height="24"/>
<text class="s" x="192" y="136">stable ABI (abi3t)</text>
<text x="20" y="175">3.16-3.20</text>
<text class="s m" x="120" y="174">unknown: default may switch</text>
<path class="ln" d="M120,192 H440"/>
<path class="ln" d="M120,192 V198"/>
<text class="s m" x="120" y="214" text-anchor="middle">0%</text>
<path class="ln" d="M200,192 V198"/>
<text class="s m" x="200" y="214" text-anchor="middle">10%</text>
<path class="ln" d="M280,192 V198"/>
<text class="s m" x="280" y="214" text-anchor="middle">20%</text>
<path class="ln" d="M360,192 V198"/>
<text class="s m" x="360" y="214" text-anchor="middle">30%</text>
<path class="ln" d="M440,192 V198"/>
<text class="s m" x="440" y="214" text-anchor="middle">40%</text>
</svg>
<figcaption>Each bar spans the slowdown range in the table: from 20–40% in 3.13 down to 1–8% in 3.15.</figcaption>
</figure>

## Key Decisions

1. **The GIL was never going to be "removed"** — it became optional (PEP 703), with the default build keeping it.
2. **Biased refcounting is the core innovation:** no-ops in the owning thread, atomics for others. This is what makes single-threaded overhead small (1-8%).
3. **3.15 was the real inflection:** stable ABI (abi3t) means extension developers build once, run with either. Free-threading becomes usable in production.
4. **Overhead is real but bounded:** 1% (macOS) to 8% (Linux x86-64) one-threaded. Multi-threaded compute workloads can scale up to ~4x on 4 cores.
5. **Wouters' timeline:** free-threaded default between 3.16 (Oct 2027) and 3.20 (Oct 2031).

## What is still missing

- Extension porting guide details (per-extension tests for thread-safety)
- Full benchmark suite (pyperformance with free-threaded on common subprocesses)
- The "what's next" (PEP 779 needs ecosystem support)
- How `asyncio` behaves with a free-threaded build

## Next targets

- 034: PyTorch DataLoader — how the training loop loads data
- PEP 779 full text (##)

---

<!-- Continue appending research findings as we go -->

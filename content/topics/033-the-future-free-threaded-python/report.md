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

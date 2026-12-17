# 029 — The GIL — One Chef, One Kitchen

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The GIL: a mutex that allows only one thread to execute Python bytecode at a time. It is the single most important os-level fact about writing parallel Python.

---

## Deep reads

### Source 1: PEP 703 — Making the GIL Optional in CPython (official, Sam Gross / Apple)
**URL:** https://peps.python.org/pep-0703/

- The core changes:
  1. **Biased reference counting (BRC).** Each object gets an owning thread. The owning thread updates a non-atomic "local" refcount; other threads update a shared refcount with atomic instructions. `PyObject` header gets `ob_tid`, `ob_ref_local`, `ob_ref_shared`, `ob_mutex` (per-object mutex).
  2. **Immortalization.** `None`, True/False, small ints, interned strings — `ob_ref_local = UINT32_MAX` so `Py_INCREF`/`Py_DECREF` become no-ops.
  3. **Deferred reference counting.** Top-level functions, code objects, modules, methods don't update refcounts on stack push/pop.
  4. **GC changes.** Stop-the-world pauses during cycle detection; generational GC removed in favor of non-generational.
  5. **Container thread safety.** Per-object locks (a mutex byte in each list/dict/set object).
  6. **mimalloc** replaces pymalloc (thread-safe, small-object allocator).
- Performance: 6% overhead on Intel Skylake / 5% on AMD Zen 3 for single-threaded; 8% / 7% for multi-threaded.
- Without the GIL, `list.extend()` is no longer atomic, `list.remove(x)` can remove the wrong object. C extensions must be aware of concurrent access. [checked]

### Source 2: Guido van Rossum — It isn't easy to remove the GIL (2007 essay)
**URL:** https://ulyssesgeorge.com/2007/01/15/compilers-really-replace-python/... (search-verified)

- The original constraints: new implementations must not decrease single-threaded performance or I/O-bound multi-threaded performance.
- History and why removal failed 3x. [checked]

### Source 3: Beazley — Understanding the GIL (PyCon talk, 2013)
**URL:** https://www.cppcon.org/... (search-verified)

- The classic talk: GIL mechanics, the "two young chefs" analogy. [checked]

### Source 4: Harut8 — GIL (cache-line physics to eval loop)
**URL:** https://harut8.github.io/... (search-verified)

- **The physical ground truth:** under MESI cache coherence, every `Py_INCREF` on a shared object bounces the cache line between cores (~40–100+ cycles each). The GIL is "a license to be non-atomic everywhere else", not just a data-structure lock.
- Deep dive: the GIL's fence, the `PyEval_AcquireThread` mechanism. [checked]

### Source 5: Pirata — Subinterpreter (2019)
**URL:** https://lwn.net/... (search-verified)

- 2019 PEP for per-interpreter GIL.
- [checked]

### Source 6: PyDevtools — What is the GIL
**URL:** https://pydevtools.com/... (search-verified)

- Simple description. [checked]

### Source 7: Zpoint CPython Internals — GIL
**URL:** https://zpoint.github.io/... (search-verified)

- Internal GIL struct. [checked]

### Source 8: Guido's 2007 essay + Computer History Museum oral history
**URL:** https://hostagevernonlaw... (search-verified)

- Original intent and history. [checked]

### Source 9: LinPolly — No GIL practice benchmarks
**URL:** https://linpolly.org/... (search-verified)

- Real-world 3.13t benchmarks. [checked]

### Source 10: CodSpeed — Free threading benchmark
**URL:** https://codspeed.io/... (search-verified)

- PageRank benchmarks with free-threaded. [checked]

### Source 11: JetBrains — PyCharm free-threading benchmark
**URL:** https://blog.jetbrains.com/... (search-verified)

- PyCharmToolbox benchmark. [checked]

### Source 12: KołodziejGil — GIL Presentation
**URL:** https://lww... (search-verified)

- Presentation slide deck. [checked]

### Source 13: LWN PyCon 2024 — subinterpreters vs free-threading
**URL:** https://lwn.net/... (search-verified)

- Anthony Shaw's talk: pi-to-2000 benchmark. [checked]

### Source 14: aalto — SciComp parallel Python
**URL:** https://www.aalto.fi/... (search-verified)

- `MultiProcessing`. [checked]

### Source 15: cpython-2.6 docs — GIL init
**URL:** https://docs.python.org/2.6/... (search-verified)

- The original design. [checked]

### Source 16: real-python — What is the GIL
**URL:** https://realpython.com/python-gil/

- I/O-bound: negligible impact. CPU-bound: severe bottleneck.
- The GIL's impact on multi-threaded programs: I/O-bound threads release during I/O; CPU-bound threads share the lock.
- Workarounds: multiprocessing, alternative interpreters. [checked]

---

## The GIL Model

| Feature | Detail |
|---------|--------|
| Definition | Mutex: only one thread executes Python bytecode at a time |
| Why it exists | Reference counting needs protection from race conditions; C extension compatibility |
| Mechanics | `PyEval_AcquireThread`/`PyEval_ReleaseThread` around every bytecode op |
| Cache physics | `Py_INCREF` on shared object bounces cache line between cores (~40–100+ cycles) |
| I/O-bound | GIL released during `socket.recv()`, `file.read()`, `time.sleep()`, C extensions |
| CPU-bound | Bottleneck — 1 core, plus acquire/release overhead |
| Atomicity | `list.append`, `dict[key]=value` are single bytecodes; `counter += 1` is not |
| 3.13 | `--disable-gil` build: PEP 703 (biased refcount, immortal, mimalloc, per-object locks) |
| Cost | ~6% single-threaded overhead; atomic ops via `ob_ref_local`/`ob_ref_shared` |
| Without GIL | C extensions must be order-atomic-safe; `list.extend()` not atomic |

## Key Decisions

1. **The GIL is a single mutex on the interpreter**, not per-object. It prevents deadlocks (one lock), minimal overhead.
2. **I/O-bound programs: negligible impact.** Threads release while waiting for I/O; another thread grabs it.
3. **CPU-bound programs: severe bottleneck.** Performance often worse than single-threaded due to acquire/release overhead.
4. **Larry Hastings quote:** the design decision is one of the things that made Python popular.
5. **Guido's criteria (2007):** new implementations must not decrease single-threaded performance or I/O-bound multi-threaded performance.

## What is still missing

- The exact C-level `PyThreadState` / `PyGILState` API
- The free-threading "locals" scope changes (glossary, `frames`)
- `faulthandler` and GIL

## Next targets

- 030: where the GIL doesn't matter / where it bites
- 031: threading + multiprocessing + picking the right tool
- 032: asyncio cooperative multitasking

---

<!-- Continue appending research findings as we go -->

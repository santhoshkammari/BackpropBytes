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

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Free-threaded object header with ob_tid, ob_mutex, ob_ref_local, ob_ref_shared and ob_type. The owning thread T1 adds to ob_ref_local with a plain add; another thread T2 adds to ob_ref_shared with an atomic add. Immortal objects set ob_ref_local to UINT32_MAX so refcount changes are skipped."><title>Free-threaded object header with ob_tid, ob_mutex, ob_ref_local, ob_ref_shared and ob_type. The owning thread T1 adds to ob_ref_local with a plain add; another thread T2 adds to ob_ref_shared with an atomic add. Immortal objects set ob_ref_local to UINT32_MAX so refcount changes are skipped.</title><desc>Biased refcounting: the owner thread bumps its own counter cheaply, and only other threads pay for atomic updates.</desc>
<defs><marker id="d036a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d036b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="18" y="24">Key header fields, free-threaded build</text>
<rect class="bx" x="150" y="44" width="180" height="30"/><text class="s mono" x="240" y="64" text-anchor="middle">ob_tid = T1</text>
<rect class="bx" x="150" y="74" width="180" height="30"/><text class="s mono" x="240" y="94" text-anchor="middle">ob_mutex</text>
<rect class="bxo" x="150" y="104" width="180" height="30"/><text class="s mono" x="240" y="124" text-anchor="middle">ob_ref_local</text>
<rect class="bxw" x="150" y="134" width="180" height="30"/><text class="s mono" x="240" y="154" text-anchor="middle">ob_ref_shared</text>
<rect class="bx" x="150" y="164" width="180" height="30"/><text class="s mono" x="240" y="184" text-anchor="middle">ob_type</text>
<rect class="bxo" x="10" y="94" width="110" height="50" rx="5"/><text x="65" y="115" text-anchor="middle">thread T1</text><text class="s m" x="65" y="134" text-anchor="middle">owner</text>
<path class="lo" d="M120,119 H148" marker-end="url(#d036a)"/>
<text class="s ok" x="65" y="162" text-anchor="middle">plain +1, fast</text>
<rect class="bxw" x="360" y="124" width="110" height="50" rx="5"/><text x="415" y="145" text-anchor="middle">thread T2</text><text class="s m" x="415" y="164" text-anchor="middle">not owner</text>
<path class="lw" d="M360,149 H332" marker-end="url(#d036b)"/>
<text class="s wa" x="415" y="192" text-anchor="middle">atomic +1</text>
<rect class="bx" x="10" y="212" width="460" height="72" rx="5"/>
<text class="s" x="20" y="236">Immortal (None, True, small ints):</text>
<text class="s mono" x="20" y="256">ob_ref_local = UINT32_MAX</text>
<text class="s m" x="20" y="276">→ Py_INCREF / Py_DECREF do nothing</text>
</svg>
<figcaption>Biased refcounting: the owner thread bumps its own counter cheaply, and only other threads pay for atomic updates.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 254" role="img" aria-label="Two cores each run Py_INCREF on the same shared object. The cache line that holds its refcount must move from one core's cache to the other's on every write, which costs about 40 to 100 or more cycles each time."><title>Two cores each run Py_INCREF on the same shared object. The cache line that holds its refcount must move from one core's cache to the other's on every write, which costs about 40 to 100 or more cycles each time.</title><desc>Every refcount write from another core drags the whole cache line across; the GIL avoids paying for safe shared counters.</desc>
<defs><marker id="d036c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="18" y="16" width="160" height="50" rx="5"/><text x="98" y="37" text-anchor="middle">core 1</text><text class="s mono" x="98" y="56" text-anchor="middle">Py_INCREF(obj)</text>
<rect class="bxa" x="302" y="16" width="160" height="50" rx="5"/><text x="382" y="37" text-anchor="middle">core 2</text><text class="s mono" x="382" y="56" text-anchor="middle">Py_INCREF(obj)</text>
<path class="ln" d="M98,66 V90 M382,66 V90"/>
<rect class="bx" x="18" y="92" width="160" height="56" rx="5"/><text class="s" x="98" y="112" text-anchor="middle">L1 cache</text>
<rect class="bxw" x="38" y="120" width="120" height="22"/><text class="s mono" x="98" y="136" text-anchor="middle">refcount</text>
<rect class="bx" x="302" y="92" width="160" height="56" rx="5"/><text class="s" x="382" y="112" text-anchor="middle">L1 cache</text>
<rect class="bxw" x="322" y="120" width="120" height="22"/><text class="s mono" x="382" y="136" text-anchor="middle">refcount</text>
<path class="lw" d="M158,124 H320" marker-end="url(#d036c)"/>
<path class="lw" d="M322,138 H160" marker-end="url(#d036c)"/>
<text class="s wa" x="240" y="168" text-anchor="middle">same cache line bounces</text>
<text class="s wa" x="240" y="186" text-anchor="middle">~40–100+ cycles per move</text>
<line class="gr" x1="18" y1="202" x2="462" y2="202"/>
<text class="s ac" x="240" y="226" text-anchor="middle">With the GIL, only one thread runs Python,</text>
<text class="s ac" x="240" y="244" text-anchor="middle">so refcounts can use plain, non-atomic adds.</text>
</svg>
<figcaption>Every refcount write from another core drags the whole cache line across; the GIL avoids paying for safe shared counters.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="counter += 1 is three steps: LOAD, ADD, STORE. Thread 1 loads 0, then the GIL switches to thread 2, which loads 0, adds 1 and stores 1. Thread 1 resumes, adds 1 to its old 0 and stores 1. Two increments ran but counter is 1, not 2."><title>counter += 1 is three steps: LOAD, ADD, STORE. Thread 1 loads 0, then the GIL switches to thread 2, which loads 0, adds 1 and stores 1. Thread 1 resumes, adds 1 to its old 0 and stores 1. Two increments ran but counter is 1, not 2.</title><desc>A thread switch between LOAD and STORE makes one update overwrite the other: a lost update even with the GIL.</desc>
<text class="h" x="18" y="24">counter += 1 is 3 steps: LOAD, ADD, STORE</text>
<text class="s m" x="155" y="52" text-anchor="middle">thread 1</text><text class="s m" x="295" y="52" text-anchor="middle">thread 2</text><text class="s m" x="415" y="52" text-anchor="middle">counter</text>
<rect class="bxa" x="90" y="63" width="130" height="26" rx="3"/><text class="s mono" x="155" y="81" text-anchor="middle">LOAD → 0</text>
<rect class="bx" x="370" y="63" width="90" height="26" rx="3"/><text class="mono" x="415" y="81" text-anchor="middle">0</text>
<rect class="bxa" x="230" y="95" width="130" height="26" rx="3"/><text class="s mono" x="295" y="113" text-anchor="middle">LOAD → 0</text>
<rect class="bx" x="370" y="95" width="90" height="26" rx="3"/><text class="mono" x="415" y="113" text-anchor="middle">0</text>
<rect class="bxa" x="230" y="127" width="130" height="26" rx="3"/><text class="s mono" x="295" y="145" text-anchor="middle">ADD → 1</text>
<rect class="bx" x="370" y="127" width="90" height="26" rx="3"/><text class="mono" x="415" y="145" text-anchor="middle">0</text>
<rect class="bxa" x="230" y="159" width="130" height="26" rx="3"/><text class="s mono" x="295" y="177" text-anchor="middle">STORE 1</text>
<rect class="bx" x="370" y="159" width="90" height="26" rx="3"/><text class="mono" x="415" y="177" text-anchor="middle">1</text>
<rect class="bxa" x="90" y="191" width="130" height="26" rx="3"/><text class="s mono" x="155" y="209" text-anchor="middle">ADD → 1</text>
<rect class="bx" x="370" y="191" width="90" height="26" rx="3"/><text class="mono" x="415" y="209" text-anchor="middle">1</text>
<rect class="bxa" x="90" y="223" width="130" height="26" rx="3"/><text class="s mono" x="155" y="241" text-anchor="middle">STORE 1</text>
<rect class="bxw" x="370" y="223" width="90" height="26" rx="3"/><text class="mono" x="415" y="241" text-anchor="middle">1</text>
<path class="ln dash" d="M86,92 H364 M86,188 H364"/>
<text class="s m" x="12" y="96">switch</text><text class="s m" x="12" y="192">switch</text>
<text class="s wa" x="18" y="278">two += 1 ran, but counter is 1, not 2</text>
</svg>
<figcaption>A thread switch between LOAD and STORE makes one update overwrite the other: a lost update even with the GIL.</figcaption>
</figure>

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

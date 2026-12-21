# Research Report — Threading, Multiprocessing, and Picking the Right Tool

**Status:** done
**Date:** 2026-10-23
**Sources read deeply (12):** see `notes/` directory

## Summary

This topic is a corner stone for Python concurrency. The key insight that holds across every source: **threading = concurrency (I/O overlap), multiprocessing = parallelism (CPU).** The GIL dictates the division; free-threading (PEP 703) is changing it slowly.

## Coverage Matrix

| # | Search requirement | Source(s) found and read | Where in notes/ |
|---|---|---|---|
| 1 | Python threading — how threads work, `threading` module | SuperFastPython, CPython docs `threading` | `superfastpython-threading-vs-multiprocessing.md`, `cpython-docs-threading.md` |
| 2 | Python multiprocessing — `multiprocessing` module, processes | CPython docs `multiprocessing` | `cpython-docs-multiprocessing.md` |
| 3 | Threading vs multiprocessing — when to pick which | SuperFastPython, RealPython, InfoWorld | `superfastpython-threading-vs-multiprocessing.md`, `realpython-bypassing-the-gil-for-parallel-processing.md` |
| 4 | Multiprocessing with shared memory, Queue, Manager | CPython docs `multiprocessing`, `multiprocessing.shared_memory` | `cpython-docs-multiprocessing.md`, `cpython-docs-shared-memory.md` |
| 5 | Thread pools (`ThreadPoolExecutor`) | CPython docs `concurrent.futures` | `cpython-docs-concurrent-futures.md` |
| 6 | Process pools (`ProcessPoolExecutor`) | CPython docs `concurrent.futures`, RealPython | `cpython-docs-concurrent-futures.md`, `realpython-bypassing-the-gil-for-parallel-processing.md` |
| 7 | The GIL's effect on threading | RealPython, PEP 703, CPython `threading` docs | `realpython-bypassing-the-gil-for-parallel-processing.md`, `pep-703-free-threading.md`, `cpython-docs-threading.md` |
| 8 | Multiprocessing alternatives (joblib, dask, etc.) | Joblib docs, InfoWorld | `joblib-parallel-config-backend-selection.md`, `infoworld-best-python-libraries-for-parallel-processing.md` |
| 9 | How to pick the right tool | SuperFastPython, RealPython decision tables | all sources |
| 10 | Interview threads on "efficient concurrency patterns" | AlgoMonster LLD, Wellesley CS304, SuperFastPython threadpool | `algomonster-producer-consumer-pattern.md`, `wellesley-cs304-producer-consumer.md`, `superfastpython-threadpool-producer-consumer.md` |

## The Decision Framework (what all sources converge on)

```
Is the task I/O bound (wait on disk/network/DB)?
├── YES → threading (ThreadPoolExecutor, queue.Queue)
│         - CPython recommends: "threading is still an appropriate model
│           if you want to run multiple I/O-bound tasks simultaneously" (docs)
│         - RealPython: "Threads are still appropriate for running I/O-bound
│           tasks concurrently or for performing various kinds of simulations"
└── NO → is it CPU bound?
    ├── YES → multiprocessing (ProcessPoolExecutor)
    │         - 4x speedup on 4 cores (RealPython benchmark)
    │         - "each process has its own GIL" (RealPython)
    └── Maybe use joblib/loky for scikit-learn-style pipelines
            (joblib.parallel_config with n_jobs, memmapping)
```

<figure class="dg">
<svg viewBox="0 0 480 425" role="img" aria-label="Three timelines. I/O-bound threads run briefly, then wait, and their waits overlap. CPU-bound threads under one GIL take turns, so only one runs at a time. Three processes each have their own GIL and all run at once."><title>Three timelines. I/O-bound threads run briefly, then wait, and their waits overlap. CPU-bound threads under one GIL take turns, so only one runs at a time. Three processes each have their own GIL and all run at once.</title><desc>Threads help when time is spent waiting (the waits overlap); for CPU work only processes run at the same time.</desc>
<text class="h" x="20" y="24">I/O-bound: 3 threads</text>
<text class="s m" x="460" y="24" text-anchor="end">time →</text>
<text class="s" x="20" y="53">T1</text>
<rect class="bxa" x="60" y="40" width="24" height="18"/>
<rect class="bx" x="84" y="40" width="220" height="18"/>
<text class="s m" x="194" y="53" text-anchor="middle">wait</text>
<text class="s" x="20" y="77">T2</text>
<rect class="bxa" x="84" y="64" width="24" height="18"/>
<rect class="bx" x="108" y="64" width="220" height="18"/>
<text class="s m" x="218" y="77" text-anchor="middle">wait</text>
<text class="s" x="20" y="101">T3</text>
<rect class="bxa" x="108" y="88" width="24" height="18"/>
<rect class="bx" x="132" y="88" width="220" height="18"/>
<text class="s m" x="242" y="101" text-anchor="middle">wait</text>
<rect class="bxa" x="60" y="118" width="14" height="12"/>
<text class="s" x="80" y="129">runs Python, holds GIL</text>
<rect class="bx" x="250" y="118" width="14" height="12"/>
<text class="s" x="270" y="129">waits on I/O, GIL free</text>
<text class="s ok" x="60" y="152">3 waits overlap: done in about 1 wait</text>
<text class="h" x="20" y="186">CPU-bound: 3 threads, 1 GIL</text>
<text class="s" x="20" y="211">T1</text>
<path class="ln dash" d="M60,207 H300"/>
<rect class="bxa" x="60" y="198" width="40" height="18"/>
<rect class="bxa" x="180" y="198" width="40" height="18"/>
<text class="s" x="20" y="235">T2</text>
<path class="ln dash" d="M60,231 H300"/>
<rect class="bxa" x="100" y="222" width="40" height="18"/>
<rect class="bxa" x="220" y="222" width="40" height="18"/>
<text class="s" x="20" y="259">T3</text>
<path class="ln dash" d="M60,255 H300"/>
<rect class="bxa" x="140" y="246" width="40" height="18"/>
<rect class="bxa" x="260" y="246" width="40" height="18"/>
<text class="s wa" x="60" y="284">one runs at a time: total = sum of all work</text>
<text class="h" x="20" y="318">CPU-bound: 3 processes, 3 GILs</text>
<text class="s" x="20" y="343">P1</text>
<rect class="bxa" x="60" y="330" width="80" height="18"/>
<text class="s" x="20" y="367">P2</text>
<rect class="bxa" x="60" y="354" width="80" height="18"/>
<text class="s" x="20" y="391">P3</text>
<rect class="bxa" x="60" y="378" width="80" height="18"/>
<text class="s ok" x="60" y="414">all run at once, each on its own core</text>
</svg>
<figcaption>Threads help when time is spent waiting (the waits overlap); for CPU work only processes run at the same time.</figcaption>
</figure>

**Free-threading caveat (3.13+):** PEP 703 adds `--disable-gil` builds. Free-threaded builds have ~1-8% single-threaded overhead (CPython docs). As of 3.13/3.14/3.15, still experimental; the default remains GIL-enabled.

## Benchmark Numbers Worth Recording

| Task | Threads | Processes | Source |
|---|---|---|---|
| Java fib(45), 4 cores | user 38.5s / real 9.8s (4x) | — | RealPython |
| Same, CPython threads | user 8.8s / real 8.8s (1x) | — | RealPython |
| Same, CPython processes | user 7.3s / real 2.2s (4x) | — | RealPython |
| Echo 500MB via executors | ThreadPool 0.00s | ProcessPool 45.03s | RealPython |
| CPU-bound, 4 threads vs 4 procs (SO test) | 10.19s / 9.58s (worse than serial) | 2.59s | SO 39159438 |

<figure class="dg">
<svg viewBox="0 0 520 265" role="img" aria-label="Bar chart of fib(45) on 4 cores. Java threads: user 38.5 s, real 9.8 s. CPython threads: user 8.8 s, real 8.8 s. CPython processes: user 7.3 s, real 2.2 s."><title>Bar chart of fib(45) on 4 cores. Java threads: user 38.5 s, real 9.8 s. CPython threads: user 8.8 s, real 8.8 s. CPython processes: user 7.3 s, real 2.2 s.</title><desc>CPython threads finish no sooner than their CPU time (one core works); processes cut wall time from 8.8 s to 2.2 s.</desc>
<text class="h" x="20" y="24">fib(45) on 4 cores: seconds</text>
<rect class="bx" x="20" y="36" width="14" height="12"/>
<text class="s" x="40" y="47">user: CPU time, all cores</text>
<rect class="bxa" x="250" y="36" width="14" height="12"/>
<text class="s" x="270" y="47">real: wall clock</text>
<text x="160" y="87" text-anchor="end">Java threads</text>
<rect class="bx" x="170" y="66" width="288.75" height="14"/>
<text class="s m" x="464.8" y="77">38.5s</text>
<rect class="bxa" x="170" y="82" width="73.5" height="14"/>
<text class="s ac" x="249.5" y="93">9.8s</text>
<text x="160" y="137" text-anchor="end">CPython threads</text>
<rect class="bx" x="170" y="116" width="66.0" height="14"/>
<text class="s m" x="242.0" y="127">8.8s</text>
<rect class="bxa" x="170" y="132" width="66.0" height="14"/>
<text class="s ac" x="242.0" y="143">8.8s</text>
<text x="160" y="187" text-anchor="end">CPython procs</text>
<rect class="bx" x="170" y="166" width="54.75" height="14"/>
<text class="s m" x="230.8" y="177">7.3s</text>
<rect class="bxa" x="170" y="182" width="16.5" height="14"/>
<text class="s ok" x="192.5" y="193">2.2s</text>
<text class="s" x="20" y="228">threads: real = user, one core busy at a time</text>
<text class="s ok" x="20" y="250">processes: 2.2s vs 8.8s for threads = 4x faster</text>
</svg>
<figcaption>CPython threads finish no sooner than their CPU time (one core works); processes cut wall time from 8.8 s to 2.2 s.</figcaption>
</figure>

**Note:** the 45-second echo benchmark is the single best-number for showing that **processes are not the answer when data moves** — not when computation does.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="Echoing 500 MB. A thread pool shares one memory, so main and worker use the same object and nothing is copied: 0.00 s. A process pool pickles the data, sends it through a pipe, unpickles a copy, and sends the result back the same way: 45.03 s. Shared memory lets both processes see one block."><title>Echoing 500 MB. A thread pool shares one memory, so main and worker use the same object and nothing is copied: 0.00 s. A process pool pickles the data, sends it through a pipe, unpickles a copy, and sends the result back the same way: 45.03 s. Shared memory lets both processes see one block.</title><desc>A process pool must copy the 500 MB through a pipe both ways; threads and shared memory pass only a reference or a name.</desc>
<defs><marker id="d039a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d039c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="26">ThreadPool: one memory</text>
<text class="ok" x="460" y="26" text-anchor="end">0.00s</text>
<rect class="bx" x="20" y="38" width="440" height="98" rx="6"/>
<text class="s m" x="30" y="54">one process</text>
<rect class="bxa" x="40" y="66" width="100" height="40" rx="5"/>
<text x="90" y="91" text-anchor="middle">main</text>
<rect class="bxo" x="190" y="62" width="100" height="48" rx="5"/>
<text x="240" y="91" text-anchor="middle">500MB</text>
<rect class="bxa" x="340" y="66" width="100" height="40" rx="5"/>
<text x="390" y="91" text-anchor="middle">worker</text>
<path class="ln" d="M140,86 H188" marker-end="url(#d039a)"/>
<path class="ln" d="M340,86 H292" marker-end="url(#d039a)"/>
<text class="s m" x="240" y="128" text-anchor="middle">both use one object: no copy</text>
<text class="h" x="20" y="170">ProcessPool: two memories</text>
<text class="wa" x="460" y="170" text-anchor="end">45.03s</text>
<rect class="bx" x="20" y="182" width="140" height="112" rx="6"/>
<text class="s m" x="30" y="198">parent</text>
<rect class="bx" x="320" y="182" width="140" height="112" rx="6"/>
<text class="s m" x="330" y="198">child</text>
<rect class="bxo" x="34" y="206" width="112" height="32" rx="4"/>
<text x="90" y="227" text-anchor="middle">500MB</text>
<rect class="bxw" x="334" y="206" width="112" height="32" rx="4"/>
<text x="390" y="227" text-anchor="middle">500MB copy</text>
<path class="lw" d="M146,222 H332" marker-end="url(#d039c)"/>
<text class="s wa" x="240" y="214" text-anchor="middle">pickle→pipe→unpickle</text>
<rect class="bxw" x="34" y="250" width="112" height="32" rx="4"/>
<text x="90" y="271" text-anchor="middle">500MB back</text>
<rect class="bx" x="334" y="250" width="112" height="32" rx="4"/>
<text x="390" y="271" text-anchor="middle">result</text>
<path class="lw" d="M334,266 H148" marker-end="url(#d039c)"/>
<text class="s wa" x="240" y="258" text-anchor="middle">same trip back</text>
<text class="h" x="20" y="330">SharedMemory: one block</text>
<text class="ok" x="460" y="330" text-anchor="end">no pickle</text>
<rect class="bx" x="20" y="346" width="110" height="40" rx="5"/>
<text x="75" y="371" text-anchor="middle">parent</text>
<rect class="bxo" x="170" y="342" width="140" height="48" rx="5"/>
<text x="240" y="371" text-anchor="middle">shared 500MB</text>
<rect class="bx" x="350" y="346" width="110" height="40" rx="5"/>
<text x="405" y="371" text-anchor="middle">child</text>
<path class="ln" d="M130,366 H168" marker-end="url(#d039a)"/>
<path class="ln" d="M350,366 H312" marker-end="url(#d039a)"/>
<text class="s m" x="240" y="410" text-anchor="middle">only the block name is sent</text>
</svg>
<figcaption>A process pool must copy the 500 MB through a pipe both ways; threads and shared memory pass only a reference or a name.</figcaption>
</figure>

## What's Out of Scope (gaps)

- **asyncio** is a third model (I/O concurrency, single-threaded event loop) — not this topic's focus. Mentioned in `cpython-docs-threading.md` and `cpython-docs-concurrent-futures.md` for linkage only.
- **GIL-releasing C extensions** (numpy, OpenBLAS): allow threads to run in parallel for CPU-bound portions. Confirmed in SuperFastPython ("certain performance-oriented libraries might overcome this limitation").
- **free-threaded Python** performance numbers for AI: Free-threaded 3.13 has 40% single-thread overhead (latest dev docs say 1-8%). Not usable as default yet.

## Final Recommendation Chain (for the learner)

1. **Learn `threading` + `queue.Queue`** → for I/O-bound work. The canonical pattern: `ThreadPoolExecutor` or `queue.Queue` + worker threads.
2. **Learn `multiprocessing` + `Pool.map()`** → for CPU-bound work. `if __name__ == '__main__'` guard needed. Pools avoid restart cost.
3. **Learn `concurrent.futures`** → executors are the modern, portable API. A 1-line swap: `ThreadPoolExecutor` → `ProcessPoolExecutor`.
4. **Use `shared_memory` / `SharedMemory`** (3.8+) when sharing data between processes — avoids the 45-second pickle penalty.
5. **Use joblib** when working with scikit-learn-style pipelines (`n_jobs`, memmapping, caching).
6. **Consider third-party** (Ray, Dask, Dispy, Parsl) when scaling across machines.

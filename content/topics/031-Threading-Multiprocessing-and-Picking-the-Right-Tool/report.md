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

**Free-threading caveat (3.13+):** PEP 703 adds `--disable-gil` builds. Free-threaded builds have ~1-8% single-threaded overhead (CPython docs). As of 3.13/3.14/3.15, still experimental; the default remains GIL-enabled.

## Benchmark Numbers Worth Recording

| Task | Threads | Processes | Source |
|---|---|---|---|
| Java fib(45), 4 cores | user 38.5s / real 9.8s (4x) | — | RealPython |
| Same, CPython threads | user 8.8s / real 8.8s (1x) | — | RealPython |
| Same, CPython processes | user 7.3s / real 2.2s (4x) | — | RealPython |
| Echo 500MB via executors | ThreadPool 0.00s | ProcessPool 45.03s | RealPython |
| CPU-bound, 4 threads vs 4 procs (SO test) | 10.19s / 9.58s (worse than serial) | 2.59s | SO 39159438 |

**Note:** the 45-second echo benchmark is the single best-number for showing that **processes are not the answer when data moves** — not when computation does.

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

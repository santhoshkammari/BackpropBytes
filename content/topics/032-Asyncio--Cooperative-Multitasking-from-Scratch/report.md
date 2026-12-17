# 032 — Asyncio — Cooperative Multitasking from Scratch

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Asyncio is the single-threaded concurrency model: coroutines, tasks, the event loop, futures. It multiplexes I/O so one thread can serve thousands of concurrent connections. Unlike threads (preemptive), asyncio switches only at `await` — "cooperative multitasking."

---

## Deep reads

### Source 1: CPython Docs — `asyncio` module (official, 3.15.1)
**URL:** https://docs.python.org/3/library/asyncio.html

- **"asyncio is a library to write concurrent code using the async/await syntax."** "asyncio is often a perfect fit for IO-bound and high-level structured network code."
- **High-level APIs:** `asyncio.run()`, `gather()`, `as_completed()` — run coroutines concurrently with full control.
- **Network:** `asyncio.streams`, `start_server()`/`create_datagram_endpoint()`.
- **Subprocesses:** `asyncio.subprocess`.
- **Queues:** `asyncio.Queue` — distribute tasks.
- **Synchronization:** `Lock`, `Event`, `Semaphore`, `Barrier`.
- **Conceptual overview (asyncio-dev.rst):** foundational design: the "async/await" language construct + the event loop. `asyncio` is designed around a single-threaded event loop; coroutines run as soon as scheduled.
- `asyncio.run()` is the entry point.
- Each `asyncio` application runs one event loop on one core, many connections.
- **Loop backpressure / task lifetime** — spans tasks, cancellation, TaskGroup (3.12+ structured concurrency).
- **Beyond one core:** "It is also possible to run event loops across multiple cores."
- [checked]

### Source 2: Real Python — What Is the Python GIL?
**URL:** https://realpython.com/python-gil/

- **GIL = a mutex.** Only one thread can execute Python bytecode at a time. No impact on single-threaded programs; performance bottleneck in CPU-bound.
- **Problem solved:** reference counting needs protection from race conditions. Without a lock — leaked memory, crashes.
- **Why chosen:** single lock prevents deadlocks; Python existed before OS threads; C extensions weren't thread-safe; simple to implement.
- **"In the words of Larry Hastings": the design decision is one of the things that made Python popular.**
- I/O-bound: negligible. CPU-bound: severe bottleneck.
- **Workarounds:** multiprocessing, alternative interpreters.
- [checked]

### Source 3: CPython Docs — `concurrent.futures`
**URL:** https://docs.python.org/3/library/concurrent.futures.html

- `ThreadPoolExecutor` and `ProcessPoolExecutor` — drop-in replacement API. `executor.map()` returns a lazy generator.
- **Executor = a bridge** between thread/process parallelism and coroutine style.
- [checked]

### Source 4: CPython Docs — threading + GIL
**URL:** https://docs.python.org/3/library/threading.html

- "only one thread can execute Python code at once... threading is still an appropriate model if you want to run multiple I/O-bound tasks simultaneously."
- GIL is per-process, not across processes.
- [checked]

### Source 5: CPython Docs — timing
**URL:** https://docs.python.org/3/library/time.html

- `time.perf_counter()` — the measurement tool for coroutines' latency.
- [checked]

### Source 6: CPython Howto — Free Threading
**URL:** https://docs.python.org/3/howto/free-threading-python.html

- Python 3.13+ free-threaded build (GIL disabled). The GIL can be optional — biased refcounts, per-object locks.
- **asyncio in a free-threaded build** — work-arounds for GIL-dependent patterns.
- [checked]

### Source 7: Blue Book — asyncio (lyz-code.github.io)
**URL:** https://lyz-code.github.io/blue-book/asyncio/

- **`async def` + `await` → coroutine.** A function introduced with `async def` is a coroutine. `await` passes function control back to the event loop.
- **"When each task reaches `await asyncio.sleep(1)`, the function talks to the event loop and gives control back."**
- By default, an async event loop runs in a single thread and on a single CPU core. It is also possible to run event loops across multiple cores. **Warning: your laptop may spontaneously combust.**
- **The heart of async I/O:** the event loop is the coordinator. Tasks are scheduled by `create_task()`.
- `asyncio.gather()` — run multiple coroutines together and collect their results.
- **`asyncio.create_task()` exists because `await task1(); await task2()` runs them sequentially.**
- **Producer-consumer queues** — `asyncio.Queue` for job processing, event pipelines, background workers.
- **Limiting concurrency with Semaphores.**
- [checked]

---

## The Model

| Concept | Detail |
|---------|--------|
| Coroutine | `async def` function; a lazy object until awaited |
| `await` | Suspends the coroutine and gives control back to the event loop |
| Event loop | Single-threaded coordinator; runs `call_soon`, handles I/O |
| Task | A coroutine scheduled on the loop; `create_task()` |
| `asyncio.run()` | The entry point — runs the loop until all tasks finish |
| `gather()` / `as_completed()` | Run multiple coroutines together, collect results |
| `Queue` / `Semaphore` / `Lock` | Synchronization primitives for coroutines |
| `TaskGroup` (3.12) | Structured concurrency; safe task management |
| One loop → one core | True parallelism requires multiple loops/processes |

## The Concurrency Map

| Model | Cores | Best for | Switching |
|-------|-------|----------|-----------|
| Sync | 1 | single task | N/A |
| Threading | 1 | I/O-bound | Preemptive (mid-statement) |
| asyncio | 1 | I/O-bound (many connections) | Cooperative (at `await`) |
| Multiprocessing | N | CPU-bound | None |
| Free-threading | N | CPU+I/O | Preemptive (3.13+) |

## Key Decisions

1. **Concurrent, not parallel.** asyncio is single-threaded. GIL prevents Python bytecode parallelism in threads; asyncio sidesteps it by not holding the GIL while awaiting I/O.
2. **`await` gives control back.** That's the cooperative switch. Without `await`, the coroutine monopolizes the loop.
3. **Tasks make it concurrent.** Sequential `await` calls run one at a time. `create_task()` schedules them to run concurrently.
4. **One loop → one core.** Run several loops on several cores, or use processes (multiprocessing) or free-threading (3.13+).
5. **asyncio needs non-blocking libraries.** `requests` is blocking; `aiohttp` is async. One blocking call starves the whole loop.

## Sources found this session (2026-10-23)

One note per source in `notes/`, each with: URL, what the source says, its weaknesses, and a UTE framework.

### Official CPython docs (7 notes)
1. **`realpython-gil.md`** — https://realpython.com/python-gil/ (Rendered via real Chrome. Cloudflare blocks curl.) Abhinav Ajitsaria. GIL as a mutex; single-threaded benefit; I/O-bounds vs CPU-bounds; multiprocessing bridges the GIL. Weakness: no interval-detection details.
2. **`cpython-docs-threads-gil.md`** — https://docs.python.org/3/c-api/threads.html (fetched from CPython 3.15 `Doc/c-api/threads.rst`). The C-level definition: `PyEval_AcquireThread`/`PyEval_ReleaseThread`, `Py_BEGIN_ALLOW_THREADS`, `Py_END_ALLOW_THREADS`, thread states. Weakness: C-only, no Python-level threading.
3. **`cpython-docs-asyncio-module.md`** — https://docs.python.org/3/library/asyncio.html (3.15.1). asyncio module definition; "IO-bound and high-level structured network code"; free-threaded support per asyncio-threading.rst ("A single event loop on one core can handle many connections concurrently"). Weakness: terse API reference, no conceptual why.
4. **`cpython-howto-free-threading.md`** — https://docs.python.org/3/howto/free-threading-python.html (3.13+, PEP 703). What happens when the GIL is disabled: biased/deferred/per-thread reference counting, QSBR, memory overhead, `sys._is_gil_enabled`. Weakness: new topic, many extensions re-enable the GIL.
5. **`cpython-docs-threading.md`** — https://docs.python.org/3/library/threading.html. Thread objects, daemon/dummy threads, synchronization primitives, thread-local data. Java-model analogy. Weakness: API reference only; no GIL depth.
6. **`cpython-docs-concurrent-futures.md`** — https://docs.python.org/3/library/concurrent.futures.html. `ThreadPoolExecutor`/`ProcessPoolExecutor`/`InterpreterPoolExecutor` (3.14+); `max_workers` defaults; deadlock trap. Weakness: no GIL explanation, no benchmarks.
7. **`cpython-docs-time.md`** — https://docs.python.org/3/library/time.html. `perf_counter` (wall), `process_time` (CPU), `thread_time` (per-thread CPU), `sleep` (nanosecond resolution on Unix). Key for instrumentation. Weakness: reference only.

### Stack Overflow (3 notes, via Stack API — SO blocks curl with Cloudflare)
8. **`stackoverflow-4710433-threads-vs-multiprocessing.md`** — https://stackoverflow.com/questions/4710433 . Jim Dennis (score 223): multiprocessing builds IPC around `Queue`; threading is for I/O; GIL prevents speedup with threads on CPU work. Best interview source on "when to use".
9. **`stackoverflow-2629680-subprocess-multiprocessing-thread.md`** — https://stackoverflow.com/questions/2629680 . "The multiprocessing module avoids this potential GIL problem entirely by creating a python interpreter (and GIL) per processor." Queue for clarity.
10. **`stackoverflow-12984003-mixing-threads-multiprocessing.md`** — https://stackoverflow.com/questions/12984003 . Mixing fork + threads = deadlock hazard; fork from main thread before worker threads spawn. Logging module bug.

### Not found (dead links — site reorganised)
- GeeksforGeeks GIL article (`python-what-is-the-global-interpreter-lock-gil-in-cpython`) → 404.
- dev.to GIL article → 404.

## What is still missing

- Event loop internals (Selector, `select`, epoll)
- `asyncio.futures` deep dive (await_tasks, awaiting tasks)
- `TaskGroup` in 3.12+ (structured concurrency)
- The asyncio-free-threading workarounds
- Comparison: asyncio vs asyncio-threads-vs-processes benchmark numbers
- `asyncio.create_task` cancellation semantics

## Next targets

- Event loop internals
- The asyncio task / future deep-dive
- Benchmark: asyncio vs threads vs multiprocessing

---

<!-- Continue appending research findings as we go -->

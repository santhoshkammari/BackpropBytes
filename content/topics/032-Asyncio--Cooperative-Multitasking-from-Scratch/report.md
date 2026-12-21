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

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two timelines. Awaiting task1 then task2 runs two one-second sleeps one after the other, about 2 seconds. Creating both tasks first lets the sleeps overlap, about 1 second."><title>Two timelines. Awaiting task1 then task2 runs two one-second sleeps one after the other, about 2 seconds. Creating both tasks first lets the sleeps overlap, about 1 second.</title><desc>Two plain awaits run back to back; create_task() starts both, so the two 1 s sleeps overlap.</desc>
<path class="gr dash" d="M280,34 V214"/>
<path class="gr dash" d="M440,34 V214"/>
<text class="h" x="20" y="24">await task1(); await task2()</text>
<text class="s" x="20" y="53">task1</text>
<rect class="bx" x="120" y="40" width="160" height="18"/>
<text class="s m" x="200" y="53" text-anchor="middle">sleep(1)</text>
<text class="s" x="20" y="77">task2</text>
<rect class="bx" x="280" y="64" width="160" height="18"/>
<text class="s m" x="360" y="77" text-anchor="middle">sleep(1)</text>
<text class="s wa" x="436" y="102" text-anchor="end">total ≈ 2s</text>
<text class="h" x="20" y="136">create_task() both, then await</text>
<text class="s" x="20" y="161">task1</text>
<rect class="bxa" x="120" y="148" width="160" height="18"/>
<text class="s m" x="200" y="161" text-anchor="middle">sleep(1)</text>
<text class="s" x="20" y="185">task2</text>
<rect class="bxa" x="120" y="172" width="160" height="18"/>
<text class="s m" x="200" y="185" text-anchor="middle">sleep(1)</text>
<text class="s ok" x="276" y="210" text-anchor="end">total ≈ 1s</text>
<path class="ln" d="M120,222 H440"/>
<path class="ln" d="M120,218 V226"/>
<path class="ln" d="M280,218 V226"/>
<path class="ln" d="M440,218 V226"/>
<text class="s m" x="120" y="240" text-anchor="middle">0s</text>
<text class="s m" x="280" y="240" text-anchor="middle">1s</text>
<text class="s m" x="440" y="240" text-anchor="middle">2s</text>
</svg>
<figcaption>Two plain awaits run back to back; create_task() starts both, so the two 1 s sleeps overlap.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 305" role="img" aria-label="The event loop cycle: pick the next task from the ready queue, run it until it hits await, the task then waits on I/O, the OS reports the I/O is ready, and the task goes back into the ready queue. One thread does all of it."><title>The event loop cycle: pick the next task from the ready queue, run it until it hits await, the task then waits on I/O, the OS reports the I/O is ready, and the task goes back into the ready queue. One thread does all of it.</title><desc>The loop runs one ready task until its await, parks it on I/O, and puts it back in the queue when the OS says the I/O is ready.</desc>
<defs><marker id="d040a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d040b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="40" width="180" height="74" rx="6"/>
<text class="s" x="110" y="58" text-anchor="middle">ready queue</text>
<rect class="bxa" x="35" y="70" width="40" height="30" rx="4"/>
<text x="55" y="90" text-anchor="middle">A</text>
<rect class="bxa" x="85" y="70" width="40" height="30" rx="4"/>
<text x="105" y="90" text-anchor="middle">B</text>
<rect class="bxa" x="135" y="70" width="40" height="30" rx="4"/>
<text x="155" y="90" text-anchor="middle">C</text>
<rect class="bxa" x="280" y="40" width="180" height="74" rx="6"/>
<text x="370" y="70" text-anchor="middle">run one task</text>
<text class="s" x="370" y="94" text-anchor="middle">until it hits await</text>
<rect class="bxw" x="280" y="196" width="180" height="74" rx="6"/>
<text x="370" y="226" text-anchor="middle">waiting on I/O</text>
<text class="s m" x="370" y="250" text-anchor="middle">socket or timer</text>
<rect class="bx" x="20" y="196" width="180" height="74" rx="6"/>
<text x="110" y="226" text-anchor="middle">I/O is ready</text>
<text class="s m" x="110" y="250" text-anchor="middle">loop asks the OS</text>
<path class="la" d="M200,77 H278" marker-end="url(#d040b)"/>
<text class="s ac" x="240" y="68" text-anchor="middle">pick next</text>
<path class="la" d="M370,114 V194" marker-end="url(#d040b)"/>
<text class="s mono ac" x="378" y="158">await</text>
<path class="ln" d="M280,233 H202" marker-end="url(#d040a)"/>
<text class="s" x="240" y="225" text-anchor="middle">OS event</text>
<path class="ln" d="M110,196 V116" marker-end="url(#d040a)"/>
<text class="s" x="118" y="160">back in queue</text>
<text class="m" x="240" y="296" text-anchor="middle">one thread runs all of this</text>
</svg>
<figcaption>The loop runs one ready task until its await, parks it on I/O, and puts it back in the queue when the OS says the I/O is ready.</figcaption>
</figure>

## The Concurrency Map

| Model | Cores | Best for | Switching |
|-------|-------|----------|-----------|
| Sync | 1 | single task | N/A |
| Threading | 1 | I/O-bound | Preemptive (mid-statement) |
| asyncio | 1 | I/O-bound (many connections) | Cooperative (at `await`) |
| Multiprocessing | N | CPU-bound | None |
| Free-threading | N | CPU+I/O | Preemptive (3.13+) |

<figure class="dg">
<svg viewBox="0 0 480 255" role="img" aria-label="Two tasks A and B share one core. With threads the switch points fall anywhere, even inside x += 1. With asyncio the switch happens only at each await."><title>Two tasks A and B share one core. With threads the switch points fall anywhere, even inside x += 1. With asyncio the switch happens only at each await.</title><desc>Threads are switched for them at any point; coroutines hand over only where the code says await.</desc>
<text class="h" x="20" y="24">Threads: switch at any moment</text>
<text x="40" y="53" text-anchor="end">A</text>
<text x="40" y="77" text-anchor="end">B</text>
<rect class="bxa" x="60" y="40" width="110" height="18"/>
<rect class="bxa" x="230" y="40" width="100" height="18"/>
<rect class="bxa" x="170" y="64" width="60" height="18"/>
<rect class="bxa" x="330" y="64" width="110" height="18"/>
<path class="lw dash" d="M170,34 V88"/>
<path class="lw dash" d="M230,34 V88"/>
<path class="lw dash" d="M330,34 V88"/>
<text class="s wa" x="60" y="108">a switch can land inside x += 1</text>
<text class="h" x="20" y="146">asyncio: switch only at await</text>
<text x="40" y="187" text-anchor="end">A</text>
<text x="40" y="211" text-anchor="end">B</text>
<rect class="bxa" x="60" y="174" width="130" height="18"/>
<rect class="bxa" x="280" y="174" width="100" height="18"/>
<rect class="bxa" x="190" y="198" width="90" height="18"/>
<rect class="bxa" x="380" y="198" width="60" height="18"/>
<path class="la dash" d="M190,170 V220"/>
<path class="la dash" d="M280,170 V220"/>
<path class="la dash" d="M380,170 V220"/>
<text class="s mono ac" x="190" y="166" text-anchor="middle">await</text>
<text class="s mono ac" x="280" y="166" text-anchor="middle">await</text>
<text class="s mono ac" x="380" y="166" text-anchor="middle">await</text>
<text class="s ok" x="60" y="242">code between awaits runs without a break</text>
</svg>
<figcaption>Threads are switched for them at any point; coroutines hand over only where the code says await.</figcaption>
</figure>

## Key Decisions

1. **Concurrent, not parallel.** asyncio is single-threaded. GIL prevents Python bytecode parallelism in threads; asyncio sidesteps it by not holding the GIL while awaiting I/O.
2. **`await` gives control back.** That's the cooperative switch. Without `await`, the coroutine monopolizes the loop.
3. **Tasks make it concurrent.** Sequential `await` calls run one at a time. `create_task()` schedules them to run concurrently.
4. **One loop → one core.** Run several loops on several cores, or use processes (multiprocessing) or free-threading (3.13+).
5. **asyncio needs non-blocking libraries.** `requests` is blocking; `aiohttp` is async. One blocking call starves the whole loop.

<figure class="dg">
<svg viewBox="0 0 480 278" role="img" aria-label="Two timelines of tasks A, B and C. With an awaited aiohttp request, B and C run while A waits. With blocking requests.get, A holds the loop for the whole wait and B and C sit idle until A is done."><title>Two timelines of tasks A, B and C. With an awaited aiohttp request, B and C run while A waits. With blocking requests.get, A holds the loop for the whole wait and B and C sit idle until A is done.</title><desc>An awaited request frees the loop for other tasks; a blocking call holds the one thread, so every other task waits.</desc>
<text class="h" x="20" y="24">await aiohttp request</text>
<text class="s" x="20" y="50">A</text>
<text class="s" x="20" y="72">B</text>
<text class="s" x="20" y="94">C</text>
<rect class="bxa" x="60" y="38" width="30" height="16"/>
<rect class="bx" x="90" y="38" width="210" height="16"/>
<text class="s m" x="195" y="50" text-anchor="middle">waiting</text>
<rect class="bxa" x="300" y="38" width="30" height="16"/>
<rect class="bxa" x="90" y="60" width="60" height="16"/>
<rect class="bxa" x="150" y="82" width="60" height="16"/>
<text class="s ok" x="60" y="124">B and C run while A waits</text>
<text class="h" x="20" y="164">blocking requests.get()</text>
<text class="s" x="20" y="190">A</text>
<text class="s" x="20" y="212">B</text>
<text class="s" x="20" y="234">C</text>
<rect class="bxa" x="60" y="178" width="30" height="16"/>
<rect class="bxw" x="90" y="178" width="210" height="16"/>
<text class="s wa" x="195" y="190" text-anchor="middle">blocks the whole loop</text>
<rect class="bxa" x="300" y="178" width="30" height="16"/>
<path class="ln dash" d="M90,208 H330"/>
<rect class="bxa" x="330" y="200" width="60" height="16"/>
<path class="ln dash" d="M90,230 H390"/>
<rect class="bxa" x="390" y="222" width="60" height="16"/>
<text class="s wa" x="60" y="264">B and C sit idle until A is done</text>
</svg>
<figcaption>An awaited request frees the loop for other tasks; a blocking call holds the one thread, so every other task waits.</figcaption>
</figure>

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

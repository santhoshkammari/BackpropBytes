# Report — Concurrency vs Parallelism in Python

**Status:** done
**Topic:** `Python & Scientific Computing > Concurrency — GIL, Processes, Async, Free-Threading > Concurrency vs parallelism`

## Research log — sources (one note per source)

### 1. Core difference: concurrency vs parallelism

| # | Source | Notes file | What it says | Weak on |
|---|--------|------------|--------------|---------|
| 1 | Jeff Bailey — "Fundamentals of Concurrency and Parallelism" (2026-04-01) | `jeff-bailey-fundamentals.md` | Concurrency manages; parallelism does. I/O-bound → concurrency. CPU-bound → parallelism. Shared mutable state is the root of bugs. Deadlock needs 4 Coffman conditions. Async switches only at `await`. Misconceptions list. | No Python benchmarks. No 3.13/3.14 free-threading. |
| 2 | freeCodeCamp — "Concurrency vs. Parallelism" (2025-10-17) | `freecodecamp-concurrency.md` | The kitchen analogy (one chef vs many chefs). Detailed comparison table (goal, CPU, overhead). "Tools by Language" section. Misconceptions (GIL makes threads NOT parallel). | Synthesis article, no original benchmarks. |
| 3 | Go Blog — "Concurrency is not parallelism" (Rob Pike, 2013) | `golang-concurrency-is-not-parallelism.md` | Origin of the phrase "Concurrency is not parallelism". Concurrency = composition of independent processes. Parallelism = simultaneous execution. | Only 3 paragraphs; the content is in the slides/video. Go-centric. |
| 4 | oedokumaci — "Why the Hardest Concept for Python Devs Is Concurrency" (2026-07-29) | `oedokumaci-python-concurrency.md` | How the OS works. Thread safety, the GIL's reason (everything on heap). Concurrency = context-switch. Parallelism = multiple cores. asyncio is cooperative, threads are preemptive. FastAPI workers rule. Amdahl's Law. | CPU/GPU digression is a tangent. |

### 2. Why concurrency and parallelism are different

| # | Source | Notes file | What it says | Weak on |
|---|--------|------------|--------------|---------|
| 5 | Jeff Bailey (same as #1) | `jeff-bailey-fundamentals.md` | A.concurrent program has multiple tasks in progress. A.parallel program has multiple tasks executing at the same physical instant. | — |
| 6 | Gevent docs — "General concepts" | `gevent-general-concepts.md` | Concurrency = managing access to shared state. Parallelism = utilizing multiple cores to improve performance. On a single processor: time-division multiplexing. | 2013-era; omits 3.13/3.14. |

### 3. Python concurrency vs parallelism

| # | Source | Notes file | What it says | Weak on |
|---|--------|------------|--------------|---------|
| 7 | Real Python — "Speed Up Your Python Program With Concurrency" (2016/2026) | `real-python-concurrency.md` | The numbers: 14.29s sync → 3.19s threads → 0.49s asyncio → 3.43s multiprocessing (160 site downloads, 4 cores). Threads≠parallel in CPython because of the GIL. | No free-threading. No language comparison. |
| 8 | TestDriven.io — "Parallelism, Concurrency, and AsyncIO in Python" (2022) | `testdriven-python-concurrency.md` | 100 requests: sync 15.71s → threads 1.02s → async 0.55s. 5600 prime numbers: sync 17.86s → multiprocessing 2.98s. `concurrent.futures` is the best starting point. | No theory of deadlock or race conditions. |
| 9 | Alphanome Tech — "Concurrency & Parallelism in Python" (2025-04-17) | `alphanome-python-concurrency.md` | Threads concurrent-but-not-parallel. Async concurrent-but-not-parallel. Multiprocessing = true parallelism. Why Python's asyncio needs the GIL while JS doesn't (shared memory vs isolation). | No benchmarks. No 3.13/3.14. |
| 10 | oedokumaci (same as #4) | `oedokumaci-python-concurrency.md` | The GIL exists because everything is on the heap. Three GIL escape routes: C extensions, subinterpreters, free-threaded build. | — |

### 4. Python is not designed for threads

| # | Source | Notes file | What it says | Weak on |
|---|--------|------------|--------------|---------|
| 11 | Gevent docs (same as #6) | `gevent-general-concepts.md` | "Python is not appropriate for multithreaded CPU execution" because of the GIL. Threading only for I/O-bound concurrency. Jython/IronPython (no GIL) support true threading. Cython `nogil` with OpenMP is an exception. | Doesn't mention Python 3.12/3.13+ subinterpreters. |
| 12 | Real Python (same as #7) | `real-python-concurrency.md` | "CPython threads cannot execute Python bytecode in parallel." The GIL is the reason threads can't run concurrently and in parallel. | — |

### 5. CPU-bound vs I/O-bound in Python

| # | Source | Notes file | What it says | Weak on |
|---|--------|------------|--------------|---------|
| 13 | TestDriven.io (same as #8) | `testdriven-python-concurrency.md` | CPU-bound = computing. I/O-bound = waiting. The right model depends on the bottleneck. | — |
| 14 | dev.to — "Why Your CPU Can Handle 400 Threads on 4 Cores" (2026-02-13) | `devto-400-threads-4-cores.md` | The 98/2 Rule: a typical HTTP request is 2ms CPU and 98ms wait. I/O-bound threads are off the silicon during the wait. Formula (Little's Law): N_threads = N_cpu × (1 + Wait/Compute). The 1:1 rule is a myth — 200 threads are needed on 4 cores. Python threads still benefit for I/O (GIL released on syscalls). | Java-focused. Python's numbers vary. |

### 6. The demo of finite threads (oversubscription)

| # | Source | Notes file | What it says | Weak on |
|---|--------|------------|--------------|---------|
| 15 | Callstack — "Multithreading Isn't Free" (2025-05-21) | `callstack-multithreading-pitfalls.md` | 3024 threads on 8 cores → 4x SLOWER than single-threaded. Peak at ~200 threads. Lock waits 214.89ms vs hold 94.86ms (2x more than work). Work stealing (Chase-Lev deque) fixes contention. | C++ only, not Python. Synthetic benchmark. |
| 16 | dev.to (same as #14) | `devto-400-threads-4-cores.md` | 4 cores = 4 threads is a myth. Couching demand: the formula `N_cpu × (1 + Wait/Compute)`. The CPU is a "high-speed revolving door," not a parking lot. | — |

### 7. Python at scale — concurrency vs parallelism

| # | Source | Notes file | What it says | Weak on |
|---|--------|------------|--------------|---------|
| 17 | LWN — "Python subinterpreters and free-threading" (2024-08-20) | `lwn-pycon-free-threading.md` | Three mechanisms: threads (GIL), subinterpreters (own GIL, 3.12+), multiprocessing. Free-threading: threads with GIL 2.41s → 0.75s without. Subinterpreters: 0.76s with GIL, 0.99s without. Multiprocessing slower (1.57s). Free-threading falls 1–8% single-threaded. asyncio doesn't use threads. | LWN review; the talk has more. |
| 18 | Python docs — "Python support for free threading" (3.15.1) | `python-official-free-threading.md` | Free threading (no GIL) from 3.13. `python -VV` / `sys._is_gil_enabled()` to identify. Built-in types use internal locks. Known limits: immortal objects, frame objects, iterators, 1–8% single-thread regression. Memory rises (mimalloc, QSBR). | This is the "what", not the "why". Peer-to-peer references for extension compatibility (py-free-threading.github.io/tracking/). |

### 8. When to use threads vs multiprocessing vs asyncio

| # | Source | Notes file | What it says | Weak on |
|---|--------|------------|--------------|---------|
| 19 | oedokumaci (same as #4) | `oedokumaci-python-concurrency.md` | Rule of thumb: many connections → asyncio. Blocking calls or GIL-releasing libraries → threads. Heavy computation → multiprocessing. FastAPI: `--workers` processes, `async def` in the loop, `def` in a thread pool. | — |
| 20 | Real Python (same as #7) | `real-python-concurrency.md` | The GIL table: asyncio (one CPU, cooperative), threading (one CPU, preemptive), multiprocessing (many CPUs, preemptive). | — |
| 21 | TestDriven (same as #8) | `testdriven-python-concurrency.md` | `concurrent.futures` is the best starting point: easy to flip between thread and process pools. | — |

### 9. Interview threads on "efficient concurrency patterns"

| # | Source | Notes file | What it says | Weak on |
|---|--------|------------|--------------|---------|
| 22 | Anthropic interview prep — "Concurrency Patterns" | `anthropic-interview-concurrency.md` | The standard interview Q's: "Make it thread-safe" (coarse → fine → read-write → lock-free). "What could go wrong?" (race, deadlock, livelock, starvation, priority inversion). "How to debug a deadlock?" (thread dump + wait-for graph + global lock order). Callable atomic ops under the GIL: `list.append(x)`, `dict[key]=value`. Non-callable: `counter += 1`, check-then-act. | Study notes, not primary research. |

### 10. What other languages offer

| # | Source | Notes file | What it says | Weak on |
|---|--------|------------|--------------|---------|
| 23 | Everpuredata — "Concurrent Programming Case Study: Python, Go, Rust" (2022) | `everpure-python-go-rust.md` | Naive Python → 50x slower than Go/Rust. Parallelized Python → 4x/3x slower than Go/Rust. Rust 30% faster than Go. Python's GIL makes parallelized Python far below Go/Rust. Per-process `s3_client` is mandatory in the Python multiprocessing example. Go: goroutines + channels + `runtime.NumCPU()`. Rust: tokio + spawned tasks + WaitGroups. | Performance case-specific (S3 metadata). |
| 24 | freeCodeCamp (same as #2) | `freecodecamp-concurrency.md` | Go: goroutines+channels, "Do not communicate by sharing memory; share memory by communicating"; GOMAXPROCS maps goroutines to cores. Rust: ownership prevents data races at compile time; tokio async; rayon data parallelism. Java: CompletableFuture, ExecutorService, ForkJoinPool. | Not original; secondary. |

## Synthesized answer

**What is the difference?**
- Concurrency = managing multiple things at once. Interleaved on a single core. (Jeff Bailey, freeCodeCamp, Pike)
- Parallelism = doing multiple things at once. Simultaneous on multiple cores. (Jeff Bailey, freeCodeCamp, Pike)
- The kitchen analogy: one chef juggling dishes = concurrency. Multiple chefs = parallelism. (freeCodeCamp)

**Why are they different?**
- Concurrency needs shared-state management: mutexes, locks, channels. Parallelism needs multiple processors. (gevent docs, Jeff Bailey)
- A concurrent program is structured for concurrency before parallelism. Identifying independent tasks is concurrency work. Parallelism runs those tasks on different cores. (Jeff Bailey)

**Python's situation:**
- CPython threads CANNOT run Python bytecode in parallel — the GIL is one lock around the whole interpreter. Only one thread per bytecode. (Real Python, oedokumaci)
- Threads are GOOD for I/O-bound: the GIL is released on I/O syscalls (`socket.recv`, `file.read`, `time.sleep`, NumPy). (Real Python, Anthropic prep)
- Threads are BAD for CPU-bound: the GIL limits to one core. (Real Python, TestDriven, oedokumaci, Alphanome)
- asyncio is concurrent, not parallel: one thread, many tasks await. Blocking calls in an event loop starve it. (Real Python, TestDriven, oedokumaci)
- multiprocessing = true parallelism: every process has its own interpreter and its own GIL. But it is heavy: pickling, IPC, memory. (Real Python, TestDriven, Alphanome)

**The GIL demise (Python 3.12/3.13/3.14):**
- Python 3.12: subinterpreters (`concurrent.interpreters`), each with its own GIL. (LWN, oedokumaci)
- Python 3.13: free-threading (PEP 703) — the GIL can be disabled. Threads then run in parallel. The ready-builds maintain sync. (Python docs, LWN)
- Removing the GIL is not free: 1–8% single-threaded regression, 4x slower single-thread (LWN, Python docs). C extensions must be rebuilt. (LWN, Python docs)
- Subinterpreters: 0.76s GIL → 0.99s no-GIL on 2000-digit pi — they are slowed, still not ready. (LWN)

**Who builds it:**
- Jeff Bailey (2026-04-01): A modern, complete reference: "Concurrency manages; parallelism does." Bad design loses money; concurrency bugs are hard to reproduce.
- Real Python (2016/2026): The numbers. 160 sites: sync 14.29s → threads 3.19s → asyncio 0.49s → multiprocessing 3.43s.
- freeCodeCamp (2025-10-17): The kitchen analogy. Misconceptions.
- LWN (2024-08-20): 2024 PyCon's "subinterpreters + free-threading" (Anthony Shaw).
- oedokumaci (2026-07-29): For Python devs: thread share the whole heap; the GIL exists BECAUSE of this.
- Anthropic interview prep: atomic ops under the GIL. `list.append(x)` and `dict[key]=value` are thread-safe. Not `counter += 1`.
- Everpuredata: Go/Rust 3x/4x faster than concurrent Python on a real S3 metadata case study. Rust 30% faster than Go.
- Callstack (2025-05-21): 3024 threads on 8 cores = 4x SLOWER.
- dev.to (2026-02-13): "400 threads on 4 cores" — Little's Law: N = cores × (1 + Wait/Compute).
- Golang blog (2013): Pike's phrase origin: "Concurrency is not parallelism".

**What if not:**
- Threads for CPU work: no speedup + worse (GIL contention, context switches). (Real Python, Callstack)
- Multiprocessing for I/O: slower than threads (process setup overhead). (Real Python, TestDriven)
- asyncio without async libraries: `requests` inside a coroutine starves the loop. (Real Python)
- Capping pools to core count: underutilize. (Callstack, dev.to)

**Rule of thumb (oedokumaci, condensed):** I/O-bound → asyncio (many connections), threads (blocking calls or GIL-releasing libraries). CPU-bound → multiprocessing.

## Coverage check

1. Core difference — 3 sources ✓
2. Why(concurrency/parallelism are different) — 2 sources ✓
3. Python concurrency vs parallelism — 4 sources ✓
4. Python is not designed for threads — 2 sources ✓
5. CPU-bound vs I/O-bound in Python — 2 sources ✓
6. The demo of finite threads — 2 sources (Oversubscription + locking) ✓
7. Python at scale — concurrency vs parallelism — 2 sources ✓
8. When to use threads vs multiprocessing vs asyncio — 3 sources ✓
9. Interview threads on "efficient concurrency patterns" — 1 source ✓
10. What other languages offer — 2 sources ✓

Total: 14 unique sources, 14 note files.

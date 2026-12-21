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

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="One request spends 2 ms on the CPU and 98 ms waiting. While it waits, the core can run other threads, so one core fits 50 such threads. With 4 cores: N = 4 × (1 + 98 / 2) = 200 threads."><title>One request spends 2 ms on the CPU and 98 ms waiting. While it waits, the core can run other threads, so one core fits 50 such threads. With 4 cores: N = 4 × (1 + 98 / 2) = 200 threads.</title><desc>A thread that mostly waits uses a core only briefly, so one core can serve many such threads.</desc>
<text class="h" x="18" y="22">One request: 2 ms CPU, 98 ms wait</text>
<rect class="bxa" x="18" y="40" width="9" height="30"/>
<rect class="bx" x="27" y="40" width="431" height="30"/><text class="s m" x="242" y="60" text-anchor="middle">98 ms wait (I/O, off the CPU)</text>
<text class="s ac" x="18" y="88">2 ms CPU</text><text class="s m" x="458" y="88" text-anchor="end">100 ms</text>
<text class="s" x="18" y="110">One core, slices from many threads:</text>
<rect class="fa" x="18.0" y="118" width="8.8" height="24"/>
<rect class="fm" x="26.8" y="118" width="8.8" height="24"/>
<rect class="fa" x="35.6" y="118" width="8.8" height="24"/>
<rect class="fm" x="44.4" y="118" width="8.8" height="24"/>
<rect class="fa" x="53.2" y="118" width="8.8" height="24"/>
<rect class="fm" x="62.0" y="118" width="8.8" height="24"/>
<rect class="fa" x="70.8" y="118" width="8.8" height="24"/>
<rect class="fm" x="79.6" y="118" width="8.8" height="24"/>
<rect class="fa" x="88.4" y="118" width="8.8" height="24"/>
<rect class="fm" x="97.2" y="118" width="8.8" height="24"/>
<rect class="fa" x="106.0" y="118" width="8.8" height="24"/>
<rect class="fm" x="114.8" y="118" width="8.8" height="24"/>
<rect class="fa" x="123.6" y="118" width="8.8" height="24"/>
<rect class="fm" x="132.4" y="118" width="8.8" height="24"/>
<rect class="fa" x="141.2" y="118" width="8.8" height="24"/>
<rect class="fm" x="150.0" y="118" width="8.8" height="24"/>
<rect class="fa" x="158.8" y="118" width="8.8" height="24"/>
<rect class="fm" x="167.6" y="118" width="8.8" height="24"/>
<rect class="fa" x="176.4" y="118" width="8.8" height="24"/>
<rect class="fm" x="185.2" y="118" width="8.8" height="24"/>
<rect class="fa" x="194.0" y="118" width="8.8" height="24"/>
<rect class="fm" x="202.8" y="118" width="8.8" height="24"/>
<rect class="fa" x="211.6" y="118" width="8.8" height="24"/>
<rect class="fm" x="220.4" y="118" width="8.8" height="24"/>
<rect class="fa" x="229.2" y="118" width="8.8" height="24"/>
<rect class="fm" x="238.0" y="118" width="8.8" height="24"/>
<rect class="fa" x="246.8" y="118" width="8.8" height="24"/>
<rect class="fm" x="255.6" y="118" width="8.8" height="24"/>
<rect class="fa" x="264.4" y="118" width="8.8" height="24"/>
<rect class="fm" x="273.2" y="118" width="8.8" height="24"/>
<rect class="fa" x="282.0" y="118" width="8.8" height="24"/>
<rect class="fm" x="290.8" y="118" width="8.8" height="24"/>
<rect class="fa" x="299.6" y="118" width="8.8" height="24"/>
<rect class="fm" x="308.4" y="118" width="8.8" height="24"/>
<rect class="fa" x="317.2" y="118" width="8.8" height="24"/>
<rect class="fm" x="326.0" y="118" width="8.8" height="24"/>
<rect class="fa" x="334.8" y="118" width="8.8" height="24"/>
<rect class="fm" x="343.6" y="118" width="8.8" height="24"/>
<rect class="fa" x="352.4" y="118" width="8.8" height="24"/>
<rect class="fm" x="361.2" y="118" width="8.8" height="24"/>
<rect class="fa" x="370.0" y="118" width="8.8" height="24"/>
<rect class="fm" x="378.8" y="118" width="8.8" height="24"/>
<rect class="fa" x="387.6" y="118" width="8.8" height="24"/>
<rect class="fm" x="396.4" y="118" width="8.8" height="24"/>
<rect class="fa" x="405.2" y="118" width="8.8" height="24"/>
<rect class="fm" x="414.0" y="118" width="8.8" height="24"/>
<rect class="fa" x="422.8" y="118" width="8.8" height="24"/>
<rect class="fm" x="431.6" y="118" width="8.8" height="24"/>
<rect class="fa" x="440.4" y="118" width="8.8" height="24"/>
<rect class="fm" x="449.2" y="118" width="8.8" height="24"/>
<text class="s m" x="18" y="160">100 ms / 2 ms = 50 threads keep 1 core busy</text>
<line class="gr" x1="18" y1="172" x2="462" y2="172"/>
<text class="mono s" x="18" y="196">N = cores × (1 + wait / compute)</text>
<text class="mono s ok" x="18" y="222">N = 4 × (1 + 98 / 2) = 200</text>
</svg>
<figcaption>A thread that mostly waits uses a core only briefly, so one core can serve many such threads.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Concurrency: one core switches between task A and task B, so both are in progress but only one runs at any instant. Parallelism: two cores run A and B at the same instant and both finish sooner."><title>Concurrency: one core switches between task A and task B, so both are in progress but only one runs at any instant. Parallelism: two cores run A and B at the same instant and both finish sooner.</title><desc>Concurrency interleaves tasks on one core; parallelism runs them at the same instant on several cores.</desc>
<defs><marker id="d035a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="18" y="24">Concurrency: one core, take turns</text>
<text class="s m" x="18" y="64">core 1</text>
<rect class="bxa" x="100" y="44" width="45" height="30"/><text x="122.5" y="64" text-anchor="middle">A</text>
<rect class="bx" x="145" y="44" width="45" height="30"/><text x="167.5" y="64" text-anchor="middle">B</text>
<rect class="bxa" x="190" y="44" width="45" height="30"/><text x="212.5" y="64" text-anchor="middle">A</text>
<rect class="bx" x="235" y="44" width="45" height="30"/><text x="257.5" y="64" text-anchor="middle">B</text>
<rect class="bxa" x="280" y="44" width="45" height="30"/><text x="302.5" y="64" text-anchor="middle">A</text>
<rect class="bx" x="325" y="44" width="45" height="30"/><text x="347.5" y="64" text-anchor="middle">B</text>
<rect class="bxa" x="370" y="44" width="45" height="30"/><text x="392.5" y="64" text-anchor="middle">A</text>
<rect class="bx" x="415" y="44" width="45" height="30"/><text x="437.5" y="64" text-anchor="middle">B</text>
<text class="s m" x="100" y="96">one chef juggling two dishes</text>
<line class="gr" x1="18" y1="110" x2="462" y2="110"/>
<text class="h" x="18" y="136">Parallelism: two cores, same time</text>
<text class="s m" x="18" y="168">core 1</text>
<rect class="bxa" x="100" y="148" width="180" height="30"/><text x="190" y="168" text-anchor="middle">A</text>
<text class="s m" x="18" y="208">core 2</text>
<rect class="bx" x="100" y="188" width="180" height="30"/><text x="190" y="208" text-anchor="middle">B</text>
<path class="lo dash" d="M280,144 V222"/>
<text class="s ok" x="290" y="188">both done sooner</text>
<path class="ln" d="M100,240 H458" marker-end="url(#d035a)"/><text class="s m" x="100" y="256">time</text>
</svg>
<figcaption>Concurrency interleaves tasks on one core; parallelism runs them at the same instant on several cores.</figcaption>
</figure>

**Why are they different?**
- Concurrency needs shared-state management: mutexes, locks, channels. Parallelism needs multiple processors. (gevent docs, Jeff Bailey)
- A concurrent program is structured for concurrency before parallelism. Identifying independent tasks is concurrency work. Parallelism runs those tasks on different cores. (Jeff Bailey)

**Python's situation:**
- CPython threads CANNOT run Python bytecode in parallel — the GIL is one lock around the whole interpreter. Only one thread per bytecode. (Real Python, oedokumaci)
- Threads are GOOD for I/O-bound: the GIL is released on I/O syscalls (`socket.recv`, `file.read`, `time.sleep`, NumPy). (Real Python, Anthropic prep)
- Threads are BAD for CPU-bound: the GIL limits to one core. (Real Python, TestDriven, oedokumaci, Alphanome)
- asyncio is concurrent, not parallel: one thread, many tasks await. Blocking calls in an event loop starve it. (Real Python, TestDriven, oedokumaci)
- multiprocessing = true parallelism: every process has its own interpreter and its own GIL. But it is heavy: pickling, IPC, memory. (Real Python, TestDriven, Alphanome)

<figure class="dg">
<svg viewBox="0 0 480 348" role="img" aria-label="Three timelines. Threads doing CPU work take turns holding the GIL, so only one runs at a time. Threads doing I/O release the GIL while they wait, so their waits overlap. Processes each have their own GIL and run at the same time."><title>Three timelines. Threads doing CPU work take turns holding the GIL, so only one runs at a time. Threads doing I/O release the GIL while they wait, so their waits overlap. Processes each have their own GIL and run at the same time.</title><desc>In CPython threads help only when they wait; for CPU work you need separate processes, each with its own GIL.</desc>
<text class="h" x="18" y="22">Threads, CPU work</text>
<text class="s m" x="18" y="50">thread 1</text>
<rect class="bxa" x="110" y="34" width="42" height="22"/><text class="s" x="131.0" y="50" text-anchor="middle">run</text>
<path class="ln dash" d="M155,45 H191"/>
<rect class="bxa" x="194" y="34" width="42" height="22"/><text class="s" x="215.0" y="50" text-anchor="middle">run</text>
<path class="ln dash" d="M239,45 H275"/>
<rect class="bxa" x="278" y="34" width="42" height="22"/><text class="s" x="299.0" y="50" text-anchor="middle">run</text>
<path class="ln dash" d="M323,45 H359"/>
<rect class="bxa" x="362" y="34" width="42" height="22"/><text class="s" x="383.0" y="50" text-anchor="middle">run</text>
<path class="ln dash" d="M407,45 H443"/>
<text class="s m" x="18" y="78">thread 2</text>
<path class="ln dash" d="M113,73 H149"/>
<rect class="bxa" x="152" y="62" width="42" height="22"/><text class="s" x="173.0" y="78" text-anchor="middle">run</text>
<path class="ln dash" d="M197,73 H233"/>
<rect class="bxa" x="236" y="62" width="42" height="22"/><text class="s" x="257.0" y="78" text-anchor="middle">run</text>
<path class="ln dash" d="M281,73 H317"/>
<rect class="bxa" x="320" y="62" width="42" height="22"/><text class="s" x="341.0" y="78" text-anchor="middle">run</text>
<path class="ln dash" d="M365,73 H401"/>
<rect class="bxa" x="404" y="62" width="42" height="22"/><text class="s" x="425.0" y="78" text-anchor="middle">run</text>
<text class="s wa" x="110" y="104">one GIL: only one runs, no speed-up</text>
<line class="gr" x1="18" y1="116" x2="462" y2="116"/>
<text class="h" x="18" y="138">Threads, I/O work</text>
<text class="s m" x="18" y="166">thread 1</text>
<rect class="bxa" x="110" y="150" width="42" height="22"/><text class="s" x="131.0" y="166" text-anchor="middle">run</text>
<rect class="bx" x="152" y="150" width="126" height="22"/><text class="s m" x="215.0" y="166" text-anchor="middle">wait I/O</text>
<rect class="bxa" x="278" y="150" width="42" height="22"/><text class="s" x="299.0" y="166" text-anchor="middle">run</text>
<text class="s m" x="18" y="194">thread 2</text>
<path class="ln dash" d="M113,189 H149"/>
<rect class="bxa" x="152" y="178" width="42" height="22"/><text class="s" x="173.0" y="194" text-anchor="middle">run</text>
<rect class="bx" x="194" y="178" width="126" height="22"/><text class="s m" x="257.0" y="194" text-anchor="middle">wait I/O</text>
<rect class="bxa" x="320" y="178" width="42" height="22"/><text class="s" x="341.0" y="194" text-anchor="middle">run</text>
<text class="s ok" x="110" y="220">GIL released while waiting: waits overlap</text>
<line class="gr" x1="18" y1="232" x2="462" y2="232"/>
<text class="h" x="18" y="254">Processes, CPU work</text>
<text class="s m" x="18" y="282">process 1</text>
<rect class="bxo" x="110" y="266" width="168" height="22"/><text class="s" x="194.0" y="282" text-anchor="middle">run</text>
<text class="s m" x="18" y="310">process 2</text>
<rect class="bxo" x="110" y="294" width="168" height="22"/><text class="s" x="194.0" y="310" text-anchor="middle">run</text>
<text class="s ok" x="110" y="336">one GIL each: truly parallel</text>
</svg>
<figcaption>In CPython threads help only when they wait; for CPU work you need separate processes, each with its own GIL.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Decision tree: if the time is spent waiting on I/O, use asyncio for many connections or threads for blocking calls. If the time is spent computing, use multiprocessing."><title>Decision tree: if the time is spent waiting on I/O, use asyncio for many connections or threads for blocking calls. If the time is spent computing, use multiprocessing.</title><desc>First ask whether the work waits or computes; the answer picks asyncio, threads or processes.</desc>
<defs><marker id="d035b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d035c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="140" y="14" width="200" height="36" rx="5"/><text class="s" x="240" y="37" text-anchor="middle">where is the time spent?</text>
<path class="ln" d="M190,50 L125,84" marker-end="url(#d035b)"/>
<path class="ln" d="M290,50 L355,84" marker-end="url(#d035b)"/>
<rect class="bx" x="18" y="86" width="210" height="36" rx="5"/><text class="s" x="123" y="109" text-anchor="middle">waiting (I/O-bound)</text>
<rect class="bx" x="262" y="86" width="200" height="36" rx="5"/><text class="s" x="362" y="109" text-anchor="middle">computing (CPU-bound)</text>
<path class="la" d="M90,122 L72,166" marker-end="url(#d035c)"/>
<path class="la" d="M160,122 L194,166" marker-end="url(#d035c)"/>
<path class="la" d="M362,122 V166" marker-end="url(#d035c)"/>
<rect class="bxo" x="4" y="168" width="132" height="50" rx="5"/><text x="70" y="189" text-anchor="middle">asyncio</text><text class="s m" x="70" y="208" text-anchor="middle">many connections</text>
<rect class="bxo" x="142" y="168" width="114" height="50" rx="5"/><text x="199" y="189" text-anchor="middle">threads</text><text class="s m" x="199" y="208" text-anchor="middle">blocking calls</text>
<rect class="bxo" x="277" y="168" width="170" height="50" rx="5"/><text x="362" y="189" text-anchor="middle">multiprocessing</text><text class="s m" x="362" y="208" text-anchor="middle">one GIL per process</text>
<text class="s m" x="240" y="248" text-anchor="middle">concurrent.futures: swap thread ↔ process pool</text>
</svg>
<figcaption>First ask whether the work waits or computes; the answer picks asyncio, threads or processes.</figcaption>
</figure>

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

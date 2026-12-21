# 078 — concurrent.futures and choosing a model

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`concurrent.futures` unifies the choice as a one-line change between two executors: `ThreadPoolExecutor` for I/O-bound work and `ProcessPoolExecutor` for CPU-bound work — both with the same `submit`/`map` API. The decision is governed by the GIL: `if your threaded code is not faster than single-threaded, check whether the work is CPU-bound; if it is, you are experiencing GIL contention, not parallelism`. The GIL is released during I/O and by native extensions (NumPy, Cython), so I/O-bound work lets threads overlap, and CPU-bound pure Python work needs a separate interpreter. The selection framework: I/O-bound (network, DB, file) → asyncio or threading; CPU-bound pure Python → multiprocessing; CPU-bound with a GIL-releasing library → threads; mixed I/O and CPU → asyncio orchestration with `run_in_executor(ProcessPoolExecutor)` so both run concurrently. The hidden costs differ by model — process memory ~50–100MB per worker, pickling per task, and start-up 50–500ms on spawn (~1ms on fork). Choice is made by profiling first: "if the hot path is CPU-bound, I reach for processes; if I need both, I split the pipeline and use each where it fits."

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Decision tree. Profile first. Waits on I/O: threads or asyncio. CPU-bound pure Python: processes. CPU work in NumPy or Cython that releases the GIL: threads. Mixed: asyncio with the CPU part in a process pool through run_in_executor."><title>Decision tree. Profile first. Waits on I/O: threads or asyncio. CPU-bound pure Python: processes. CPU work in NumPy or Cython that releases the GIL: threads. Mixed: asyncio with the CPU part in a process pool through run_in_executor.</title><desc>Find what the hot path does first; that one fact picks the executor.</desc>
<defs><marker id="d102a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="14" width="440" height="36" rx="6"/><text x="240" y="37" text-anchor="middle">Profile first: what is the hot path?</text>
<path class="ln" d="M40,50 V272"/>
<path class="ln" d="M40,92 H58" marker-end="url(#d102a)"/>
<rect class="bx" x="60" y="70" width="200" height="44" rx="5"/><text x="72" y="89">Waits on I/O</text><text class="s m" x="72" y="106">network, DB, file</text>
<path class="ln" d="M260,92 H298" marker-end="url(#d102a)"/>
<rect class="bxo" x="300" y="70" width="170" height="44" rx="5"/><text class="s" x="312" y="89">threads or asyncio</text><text class="s m" x="312" y="106">ThreadPoolExecutor</text>
<path class="ln" d="M40,152 H58" marker-end="url(#d102a)"/>
<rect class="bx" x="60" y="130" width="200" height="44" rx="5"/><text x="72" y="149">CPU, pure Python</text><text class="s m" x="72" y="166">loops, parsing</text>
<path class="ln" d="M260,152 H298" marker-end="url(#d102a)"/>
<rect class="bxo" x="300" y="130" width="170" height="44" rx="5"/><text class="s" x="312" y="149">processes</text><text class="s m" x="312" y="166">ProcessPoolExecutor</text>
<path class="ln" d="M40,212 H58" marker-end="url(#d102a)"/>
<rect class="bx" x="60" y="190" width="200" height="44" rx="5"/><text x="72" y="209">CPU in NumPy/Cython</text><text class="s m" x="72" y="226">GIL released in C</text>
<path class="ln" d="M260,212 H298" marker-end="url(#d102a)"/>
<rect class="bxo" x="300" y="190" width="170" height="44" rx="5"/><text class="s" x="312" y="209">threads</text><text class="s m" x="312" y="226">ThreadPoolExecutor</text>
<path class="ln" d="M40,272 H58" marker-end="url(#d102a)"/>
<rect class="bx" x="60" y="250" width="200" height="44" rx="5"/><text x="72" y="269">Mixed I/O + CPU</text><text class="s m" x="72" y="286">fetch, then parse</text>
<path class="ln" d="M260,272 H298" marker-end="url(#d102a)"/>
<rect class="bxo" x="300" y="250" width="170" height="44" rx="5"/><text class="s" x="312" y="269">asyncio orchestrates</text><text class="s m" x="312" y="286">CPU: run_in_executor</text>
<text class="s m" x="20" y="318">Same submit/map API: switching is one line.</text>
</svg>
<figcaption>Find what the hot path does first; that one fact picks the executor.</figcaption>
</figure>

---

## Deep reads

### Source 1: TheLinuxCode — the decision matrix, four patterns, hidden costs
**URL:** https://thelinuxcode.com/difference-between-multithreading-vs-multiprocessing-in-python-practical-2026-edition/
**Author:** TheLinuxCode

- "Threads share memory, so coordination is fast but fragile. Processes isolate memory, so coordination is slower but safer. Threads work best for IO waits; processes work best for CPU-heavy loops."
- Decision matrix: I/O-bound → threads (bound concurrency) or async; CPU-bound → processes; both → split the pipeline, use each where it fits.
- "A small table helps clarify how 'traditional' approaches compare to the 'modern' patterns": IO-bound parallelism: thread per task, unbounded → thread pool with bounded size + retries. CPU-bound parallelism: threads with shared state → process pool + immutable inputs. Data sharing: shared global variables → explicit message passing or shared memory objects.
- Pattern 1: "fetch data from APIs, write it to disk, then perform CPU-heavy parsing or machine learning. I use threads for the fetch stage, then a process pool for the compute stage."
- Pattern 3: "When I need to call a blocking SDK inside an async application, I offload those calls to a small thread pool so the event loop stays responsive." `loop.run_in_executor(pool, blocking_call, i)`.
- Hidden costs: "Processes duplicate memory... Serialization costs are real... Startup is non-trivial... For short tasks, this dominates runtime." Rule: "if a CPU-bound task runs for less than a few hundred milliseconds, I evaluate whether a thread or batch processing might be a better fit."
- Worker counts: "Thread pools: 4–32 threads for IO-bound tasks... Process pools: roughly equal to the number of physical cores (not hyperthreads)."
- Checklist: 1) Is the hot path IO-bound or CPU-bound? 2) How big is the data, and how expensive is serialization? 3) Can I make the inputs immutable? 4) How much shared state will be required? 5) What will fail in production, and how will I see it?
- "If it isn't, a quick benchmark will make it clear."
- Final: "Threads are best when your code waits on external resources and you want to keep a single process responsive. Processes are best when your code burns CPU and you need real parallelism across cores... threads fill idle time, processes multiply CPU."

### Source 2: TheCodeForge — the GIL mental model, production decision framework
**URL:** https://thecodeforge.io/python/python-performance-optimisation/
**Author:** Naren (TheCodeForge)

- "CPython's Global Interpreter Lock is a mutex on the Python interpreter itself. Only one thread holds the GIL at any instant, which means only one thread executes Python bytecode at any instant."
- "The GIL is not held continuously. It is released during I/O operations — network calls, file reads, database queries, socket operations. Any time Python code does `os.read()` or `socket.recv()`, the GIL is released while the OS handles the I/O."
- "The GIL is also released by native extensions that explicitly drop it during computation. NumPy releases the GIL during most array operations."
- "The practical decision framework is straightforward. I/O-bound work — API calls, database queries, file reads — gets asyncio or threading. CPU-bound work that is pure Python gets multiprocessing. CPU-bound work that is NumPy or Cython can use threading with the GIL released. Mixed workloads use asyncio for orchestration with run_in_executor(ProcessPoolExecutor) for the CPU-heavy segments."
- "The most expensive mistake I see is threading for CPU-bound pure Python work. Adding threads to a CPU-bound Python workload adds GIL contention overhead without any parallelism benefit. Two threads competing for the GIL on CPU-bound work run slower than one thread with no contention. This is not a subtle degradation — it is measurable and sometimes dramatic."

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="Timelines. Two CPU-bound threads take turns holding the GIL, so the work takes as long as one thread doing it all. Two I/O-bound threads overlap their waits because the GIL is free during I/O. Two processes run their CPU work at the same time and finish in half the time."><title>Timelines. Two CPU-bound threads take turns holding the GIL, so the work takes as long as one thread doing it all. Two I/O-bound threads overlap their waits because the GIL is free during I/O. Two processes run their CPU work at the same time and finish in half the time.</title><desc>Solid bars run Python, dashed lines wait for the GIL, dashed boxes wait on I/O; each CPU row does the same work.</desc>
<defs><marker id="d102b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">2 threads, CPU work</text>
<text class="s" x="40" y="45" text-anchor="middle">T1</text><text class="s" x="40" y="71" text-anchor="middle">T2</text>
<rect class="bxa" x="70" y="30" width="90" height="20"/><path class="ln dash" d="M160,40 H250"/><rect class="bxa" x="250" y="30" width="90" height="20"/>
<path class="ln dash" d="M70,66 H160"/><rect class="bxa" x="160" y="56" width="90" height="20"/><path class="ln dash" d="M250,66 H340"/><rect class="bxa" x="340" y="56" width="90" height="20"/>
<text class="s wa" x="70" y="96">one GIL: only one thread runs at a time</text>
<text class="h" x="20" y="120">2 threads, I/O work</text>
<text class="s" x="40" y="145" text-anchor="middle">T1</text><text class="s" x="40" y="171" text-anchor="middle">T2</text>
<rect class="bxa" x="70" y="130" width="45" height="20"/><rect class="bx dash" x="115" y="130" width="180" height="20"/><text class="s m" x="205" y="145" text-anchor="middle">I/O wait</text><rect class="bxa" x="295" y="130" width="45" height="20"/>
<path class="ln dash" d="M70,166 H115"/><rect class="bxa" x="115" y="156" width="45" height="20"/><rect class="bx dash" x="160" y="156" width="180" height="20"/><text class="s m" x="250" y="171" text-anchor="middle">I/O wait</text><rect class="bxa" x="340" y="156" width="45" height="20"/>
<text class="s ok" x="70" y="196">GIL is free during I/O: waits overlap</text>
<text class="h" x="20" y="220">2 processes, CPU work</text>
<text class="s" x="40" y="245" text-anchor="middle">P1</text><text class="s" x="40" y="271" text-anchor="middle">P2</text>
<rect class="bxo" x="70" y="230" width="180" height="20"/>
<rect class="bxo" x="70" y="256" width="180" height="20"/>
<text class="s ok" x="70" y="294">own interpreter each: true parallel</text>
<path class="ln" d="M70,306 H440" marker-end="url(#d102b)"/><text class="s m" x="446" y="310">time</text>
</svg>
<figcaption>Solid bars run Python, dashed lines wait for the GIL, dashed boxes wait on I/O; each CPU row does the same work.</figcaption>
</figure>

- "Rule: if your threaded code is not faster than single-threaded, check whether the work is CPU-bound; if it is, you are experiencing GIL contention, not parallelism."
- "Rule: benchmark with one worker first, then scale; more workers without measurement is wasted infrastructure spend."
- "Rule: match the concurrency model to the workload type — profile to confirm which type you have before choosing a model."

### Source 3: EngineersOfAI — ProcessPoolExecutor, fork vs spawn, the main guard
**URL:** https://engineersofai.com/docs/python/python-intermediate/concurrency/multiprocessing
**Author:** EngineersOfAI

- "Processes sidestep the GIL entirely. Each of the 4 processes runs its own CPython interpreter on its own CPU core with zero contention. On a 4-core machine you get near-linear speedup: 4 tasks in roughly the time of 1."
- Decision table (memory shared vs isolated; startup cost ~0.1ms thread vs 50–500ms spawn / ~1ms fork; CPU-bound Python: no speedup vs near-linear speedup).

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Start-up cost on a log scale: a thread about 0.1 ms, a forked process about 1 ms, a spawned process 50 to 500 ms."><title>Start-up cost on a log scale: a thread about 0.1 ms, a forked process about 1 ms, a spawned process 50 to 500 ms.</title><desc>Each step right is 10 times slower; a spawned process costs hundreds to thousands of thread starts.</desc>
<text class="h" x="20" y="20">Start-up cost (log scale)</text>
<line class="gr" x1="120" y1="30" x2="120" y2="156"/><line class="gr" x1="188" y1="30" x2="188" y2="156"/><line class="gr" x1="256" y1="30" x2="256" y2="156"/><line class="gr" x1="324" y1="30" x2="324" y2="156"/><line class="gr" x1="392" y1="30" x2="392" y2="156"/><line class="gr" x1="460" y1="30" x2="460" y2="156"/>
<text x="20" y="53">thread</text><rect class="bxo" x="120" y="36" width="68" height="24"/><text class="s" x="194" y="53">~0.1 ms</text>
<text x="20" y="93">fork</text><rect class="bx" x="120" y="76" width="136" height="24"/><text class="s" x="262" y="93">~1 ms</text>
<text x="20" y="133">spawn</text><rect class="bxw" x="120" y="116" width="251.5" height="24"/><rect class="bxw dash" x="371.5" y="116" width="68" height="24"/><text class="s" x="130" y="133">50–500 ms</text>
<path class="ln" d="M120,156 H460"/>
<text class="s m" x="120" y="172" text-anchor="middle">0.01</text><text class="s m" x="188" y="172" text-anchor="middle">0.1</text><text class="s m" x="256" y="172" text-anchor="middle">1</text><text class="s m" x="324" y="172" text-anchor="middle">10</text><text class="s m" x="392" y="172" text-anchor="middle">100</text><text class="s m" x="460" y="172" text-anchor="middle">1000</text>
<text class="s m" x="290" y="190" text-anchor="middle">milliseconds, log scale</text>
<text class="s wa" x="20" y="218">A task of a few ms: start-up dominates.</text>
</svg>
<figcaption>Each step right is 10 times slower; a spawned process costs hundreds to thousands of thread starts.</figcaption>
</figure>

- "Rule of thumb: If your bottleneck is waiting (network, disk, database) - use threads or asyncio. If your bottleneck is computing (Python loops, data transformation, parsing) - use processes."
- "concurrent.futures.ProcessPoolExecutor is the recommended API for new code. It provides a cleaner interface, better exception propagation, and integrates with asyncio."
- "Process Startup Cost is significant (50–500ms on spawn, ~1ms on fork) - don't use multiprocessing for tasks that complete in milliseconds; the overhead dominates."
- "Everything sent between processes must be picklable - lambdas, local functions, file handles, locks, and sockets are not picklable. Use functools.partial or module-level functions to work around pickle constraints."
- "`if __name__ == "__main__"` is mandatory on Windows and macOS (spawn start method) - without it, worker imports trigger infinite process creation."

## The single fact

`concurrent.futures` gives a single `submit`/`map` API over both sides of the GIL: `ThreadPoolExecutor` for I/O, `ProcessPoolExecutor` for CPU. The model is chosen by the workload: thread for waits, processes for burns, split and use each where it fits, and profile before you switch.

## Source list

1. `thelinuxcode-matrix.md` — the decision matrix, four patterns, hidden costs, worker counts, checklist
2. `thecodeforge-models.md` — the GIL mental model, four-model framework, mixed workload, profile first
3. `engineersofai-multiprocessing.md` — ProcessPoolExecutor for new code, fork vs spawn, the main guard, pickling constraints

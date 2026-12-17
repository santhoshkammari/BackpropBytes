# 078 — concurrent.futures and choosing a model

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`concurrent.futures` unifies the choice as a one-line change between two executors: `ThreadPoolExecutor` for I/O-bound work and `ProcessPoolExecutor` for CPU-bound work — both with the same `submit`/`map` API. The decision is governed by the GIL: `if your threaded code is not faster than single-threaded, check whether the work is CPU-bound; if it is, you are experiencing GIL contention, not parallelism`. The GIL is released during I/O and by native extensions (NumPy, Cython), so I/O-bound work lets threads overlap, and CPU-bound pure Python work needs a separate interpreter. The selection framework: I/O-bound (network, DB, file) → asyncio or threading; CPU-bound pure Python → multiprocessing; CPU-bound with a GIL-releasing library → threads; mixed I/O and CPU → asyncio orchestration with `run_in_executor(ProcessPoolExecutor)` so both run concurrently. The hidden costs differ by model — process memory ~50–100MB per worker, pickling per task, and start-up 50–500ms on spawn (~1ms on fork). Choice is made by profiling first: "if the hot path is CPU-bound, I reach for processes; if I need both, I split the pipeline and use each where it fits."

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
- "Rule: if your threaded code is not faster than single-threaded, check whether the work is CPU-bound; if it is, you are experiencing GIL contention, not parallelism."
- "Rule: benchmark with one worker first, then scale; more workers without measurement is wasted infrastructure spend."
- "Rule: match the concurrency model to the workload type — profile to confirm which type you have before choosing a model."

### Source 3: EngineersOfAI — ProcessPoolExecutor, fork vs spawn, the main guard
**URL:** https://engineersofai.com/docs/python/python-intermediate/concurrency/multiprocessing
**Author:** EngineersOfAI

- "Processes sidestep the GIL entirely. Each of the 4 processes runs its own CPython interpreter on its own CPU core with zero contention. On a 4-core machine you get near-linear speedup: 4 tasks in roughly the time of 1."
- Decision table (memory shared vs isolated; startup cost ~0.1ms thread vs 50–500ms spawn / ~1ms fork; CPU-bound Python: no speedup vs near-linear speedup).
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

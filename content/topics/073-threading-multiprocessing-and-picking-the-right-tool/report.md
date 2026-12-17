# 073 — Threading, Multiprocessing, and Picking the Right Tool

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every Python concurrency mechanism trades off along one axis — how much memory is shared between concurrent units of work, and what enforces safety over that shared memory. Threads are coworkers in one office, able to reach the same filing cabinet instantly but only one at a time by house rule (the GIL); processes are separate offices in separate buildings, working simultaneously but needing a courier (serialization) to exchange paperwork. The decision criteria: I/O-bound work with many concurrent calls → asyncio; I/O-bound work with a legible blocking library → threading; CPU-bound work → multiprocessing, each process having its own GIL; and the hybrid pattern, async for I/O and `ProcessPoolExecutor` for CPU. The under-the-hood facts that justify the choice: thread context switches are cheaper than process context switches, coroutine switches are simplest of all, and fork copies lazily while spawn is CUDA-safe. The rule that covers 90% of cases: multiprocessing for CPU-bound work, asyncio for high-concurrency I/O, threading for simple low-concurrency I/O.

---

## Deep reads

### Source 1: Python SME Cookbook — shared state and isolation boundaries
**URL:** https://python.codeguides.io/concurrency/shared-state-and-isolation-boundaries/
**Author:** Python SME Cookbook

- "Every Python concurrency mechanism trades off along one axis - how much memory is shared between concurrent units of work, and what enforces safety over that shared memory."
- "Picking the wrong point on that spectrum either leaves real parallelism on the table (using threads for CPU-bound work) or pays unnecessary isolation cost (using processes for I/O-bound work that threads handle fine)."
- "Threads are coworkers in one shared office, able to reach the same filing cabinet instantly but only one at a time by house rule; processes are separate offices in separate buildings, each with its own filing cabinet, able to work simultaneously but needing a courier (serialization) to exchange any paperwork at all."
- "The practical upshot is that 'which concurrency tool should I use' is really 'how much isolation does this workload need, and how much can I afford to pay for it'."
- Decision table:
  | Model | Memory | Safety mechanism | Best Fit |
  |---|---|---|---|
  | Threads (default GIL) | Fully shared | One GIL serializes bytecode execution | I/O-bound work; sharing objects cheaply matters more than CPU parallelism |
  | Processes (`multiprocessing`) | Isolated per worker | OS-level process boundary; no shared state by default | CPU-bound work needing real parallel execution across cores |
  | Subinterpreters | Isolated per interpreter, one process | Per-interpreter GIL | Isolating untrusted or plugin-style code without full process overhead |
  | Free-threaded build | Fully shared | Per-object locking instead of one global lock | CPU-bound threaded workloads once the dependency tree is verified thread-safe |

### Source 2: datadriven.io — choosing a concurrency model, the interview answer
**URL:** https://datadriven.io/learn/py_pattern_async_advanced
**Author:** datadriven.io

- "This is the most common staff-level async interview question. The interviewer describes a workload and asks which concurrency model you'd choose... A strong-hire answer gives the criteria behind the choice as well as the tool name."
- Comparison table:
  | Approach | Best For | Why | Limitation |
  |---|---|---|---|
  | asyncio | Many concurrent I/O ops (API calls, DB queries) | Single thread, zero OS overhead, thousands of concurrent connections | Blocking calls kill everything; CPU-bound work doesn't benefit; GIL still applies |
  | threading | Can't refactor to async; concurrent.futures interop; legacy sync libs | GIL released during I/O; preemptive; simpler migration from sync code | GIL limits CPU parallelism; race conditions with shared state; higher overhead than async |
  | multiprocessing | CPU-bound work (Pandas transforms, compression, ML inference) | Each process has own GIL bypass; true parallelism; isolated memory | High overhead per process; IPC serialization cost; not for I/O-bound work |
- "For I/O-bound work... asyncio is my first choice... For CPU-bound transforms like Pandas processing, asyncio doesn't help because the GIL is held; I use ProcessPoolExecutor. For legacy sync libraries in an async pipeline, asyncio.to_thread() is the bridge."
- Hybrid pattern: "async for I/O, ProcessPoolExecutor for CPU" — async fetch with `httpx.AsyncClient`, then `loop.run_in_executor(pool, transform_batch, batch)` for CPU-bound transforms.

### Source 3: EngineersOfAI — processes, threads, coroutines, the decision tree
**URL:** https://engineersofai.com/docs/foundational-cs/operating-systems-for-ml/processes-threads-and-coroutines
**Author:** EngineersOfAI

- Context switch cost: "The cost of a context switch between processes is typically 1-10 microseconds... Thread context switches within the same process are cheaper (2-5 microseconds)... Coroutine switches are pure userspace function calls... roughly 100-500 nanoseconds."
- "Two threads: 9.41s (SLOWER - GIL contention overhead added!)... Two processes: 2.51s (genuinely faster)." — the single-threaded CPU-bound demonstration.
- "Fork (default on Linux): The child process is an exact copy of the parent at the moment of the fork call. All memory is copied (lazily, via copy-on-write)... Problem with fork: CUDA is not fork-safe."
- "spawn (default on macOS and Windows, recommended for PyTorch): A fresh Python interpreter is started... No state is inherited. Safe for CUDA, OpenSSL, and any library that uses background threads."
- "The rule that covers 90% of cases: multiprocessing for CPU-bound work, asyncio for high-concurrency I/O, threading for simple low-concurrency I/O."
- Quick reference: LLM API endpoints → asyncio + aiohttp + Semaphore; image preprocessing → multiprocessing.Pool with spawn; simple parallel file download → ThreadPoolExecutor.

## The single fact

The right tool is determined by the workload's shape: I/O-bound → asyncio (high concurrency) or threading (legacy/low concurrency); CPU-bound → multiprocessing (real parallelism, own GIL); hybrid → async for I/O plus ProcessPoolExecutor for CPU. The rule that covers 90% of cases: multiprocessing for CPU-bound work, asyncio for high-concurrency I/O, threading for simple low-concurrency I/O.

## Source list

1. `smecookbook-shared.md` — shared state vs isolation boundaries, the model decision table, the practical upshot
2. `datadriven-choose.md` — criteria + tool + limitation, hybrid async/ProcessPool, the interview answer
3. `engineersofai-decision.md` — context-switch cost, fork vs spawn, profiling decision tree, 90% rule

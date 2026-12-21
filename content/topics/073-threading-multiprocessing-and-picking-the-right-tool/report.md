# 073 — Threading, Multiprocessing, and Picking the Right Tool

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every Python concurrency mechanism trades off along one axis — how much memory is shared between concurrent units of work, and what enforces safety over that shared memory. Threads are coworkers in one office, able to reach the same filing cabinet instantly but only one at a time by house rule (the GIL); processes are separate offices in separate buildings, working simultaneously but needing a courier (serialization) to exchange paperwork. The decision criteria: I/O-bound work with many concurrent calls → asyncio; I/O-bound work with a legible blocking library → threading; CPU-bound work → multiprocessing, each process having its own GIL; and the hybrid pattern, async for I/O and `ProcessPoolExecutor` for CPU. The under-the-hood facts that justify the choice: thread context switches are cheaper than process context switches, coroutine switches are simplest of all, and fork copies lazily while spawn is CUDA-safe. The rule that covers 90% of cases: multiprocessing for CPU-bound work, asyncio for high-concurrency I/O, threading for simple low-concurrency I/O.

<figure class="dg">
<svg viewBox="0 0 500 264" role="img" aria-label="Decision tree: CPU-bound work goes to multiprocessing, each process with its own GIL; I/O-bound work goes to asyncio for many calls at once or threading for a blocking library; mixed work uses async for I/O plus ProcessPoolExecutor for CPU."><title>Decision tree: CPU-bound work goes to multiprocessing, each process with its own GIL; I/O-bound work goes to asyncio for many calls at once or threading for a blocking library; mixed work uses async for I/O plus ProcessPoolExecutor for CPU.</title><desc>Pick by the shape of the work: processes for CPU, asyncio or threads for I/O, and both together for mixed jobs.</desc>
<defs><marker id="d097a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="112" width="110" height="40" rx="5"/><text x="65" y="137" text-anchor="middle">What work?</text>
<path class="ln" d="M120,126 L148,49" marker-end="url(#d097a)"/><path class="ln" d="M120,132 H148" marker-end="url(#d097a)"/><path class="ln" d="M120,138 L148,227" marker-end="url(#d097a)"/>
<rect class="bx" x="150" y="30" width="110" height="34" rx="5"/><text x="205" y="52" text-anchor="middle">CPU-bound</text>
<rect class="bx" x="150" y="115" width="110" height="34" rx="5"/><text x="205" y="137" text-anchor="middle">I/O-bound</text>
<rect class="bx" x="150" y="210" width="110" height="34" rx="5"/><text x="205" y="232" text-anchor="middle">both</text>
<path class="ln" d="M260,47 H298" marker-end="url(#d097a)"/>
<path class="ln" d="M260,128 L298,107" marker-end="url(#d097a)"/><path class="ln" d="M260,136 L298,161" marker-end="url(#d097a)"/>
<path class="ln" d="M260,227 H298" marker-end="url(#d097a)"/>
<rect class="bxo" x="300" y="25" width="190" height="44" rx="5"/><text x="395" y="44" text-anchor="middle">multiprocessing</text><text class="s m" x="395" y="61" text-anchor="middle">each has own GIL</text>
<rect class="bxo" x="300" y="85" width="190" height="44" rx="5"/><text x="395" y="104" text-anchor="middle">asyncio</text><text class="s m" x="395" y="121" text-anchor="middle">many calls at once</text>
<rect class="bxo" x="300" y="141" width="190" height="44" rx="5"/><text x="395" y="160" text-anchor="middle">threading</text><text class="s m" x="395" y="177" text-anchor="middle">blocking library</text>
<rect class="bxa" x="300" y="205" width="190" height="44" rx="5"/><text class="s" x="395" y="223" text-anchor="middle">async for I/O +</text><text class="s" x="395" y="240" text-anchor="middle">ProcessPoolExecutor</text>
</svg>
<figcaption>Pick by the shape of the work: processes for CPU, asyncio or threads for I/O, and both together for mixed jobs.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Context switch cost: process 1 to 10 microseconds, thread 2 to 5 microseconds, coroutine 0.1 to 0.5 microseconds. A CPU-bound job took 9.41 seconds with two threads and 2.51 seconds with two processes."><title>Context switch cost: process 1 to 10 microseconds, thread 2 to 5 microseconds, coroutine 0.1 to 0.5 microseconds. A CPU-bound job took 9.41 seconds with two threads and 2.51 seconds with two processes.</title><desc>Process switches cost the most and coroutine switches the least; for CPU work two processes beat two threads.</desc>
<text class="h" x="20" y="22">Cost of one switch</text>
<text class="s" x="20" y="56">process</text><rect class="bxw" x="164" y="40" width="306" height="22"/><text class="s" x="317" y="56" text-anchor="middle">1–10 µs</text>
<text class="s" x="20" y="88">thread</text><rect class="bxa" x="198" y="72" width="102" height="22"/><text class="s" x="249" y="88" text-anchor="middle">2–5 µs</text>
<text class="s" x="20" y="120">coroutine</text><rect class="bxo" x="133" y="104" width="14" height="22"/><text class="s" x="154" y="120">0.1–0.5 µs</text>
<path class="gr" d="M130,134 H470 M130,130 V138 M300,130 V138 M470,130 V138"/>
<text class="s m" x="130" y="152" text-anchor="middle">0</text><text class="s m" x="300" y="152" text-anchor="middle">5</text><text class="s m" x="470" y="152" text-anchor="end">10 µs</text>
<text class="h" x="20" y="188">CPU-bound job, 2 workers</text>
<text class="s" x="20" y="218">2 threads</text><rect class="bxw" x="130" y="202" width="320" height="22"/><text class="s" x="290" y="218" text-anchor="middle">9.41 s (GIL contention)</text>
<text class="s" x="20" y="250">2 processes</text><rect class="bxo" x="130" y="234" width="85" height="22"/><text class="s" x="222" y="250">2.51 s</text>
</svg>
<figcaption>Process switches cost the most and coroutine switches the least; for CPU work two processes beat two threads.</figcaption>
</figure>

- "Fork (default on Linux): The child process is an exact copy of the parent at the moment of the fork call. All memory is copied (lazily, via copy-on-write)... Problem with fork: CUDA is not fork-safe."
- "spawn (default on macOS and Windows, recommended for PyTorch): A fresh Python interpreter is started... No state is inherited. Safe for CUDA, OpenSSL, and any library that uses background threads."
- "The rule that covers 90% of cases: multiprocessing for CPU-bound work, asyncio for high-concurrency I/O, threading for simple low-concurrency I/O."
- Quick reference: LLM API endpoints → asyncio + aiohttp + Semaphore; image preprocessing → multiprocessing.Pool with spawn; simple parallel file download → ThreadPoolExecutor.

<figure class="dg">
<svg viewBox="0 0 480 204" role="img" aria-label="Fork: the child starts with the parent's memory pages, copied only when written, and CUDA is not fork-safe. Spawn: the child is a fresh interpreter that inherits nothing, safe for CUDA and OpenSSL."><title>Fork: the child starts with the parent's memory pages, copied only when written, and CUDA is not fork-safe. Spawn: the child is a fresh interpreter that inherits nothing, safe for CUDA and OpenSSL.</title><desc>Fork hands the child the parent's memory, copied lazily; spawn starts a clean interpreter that is safe with CUDA.</desc>
<defs><marker id="d097b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">fork</text>
<rect class="bx" x="20" y="38" width="200" height="40" rx="5"/><text class="s" x="120" y="62" text-anchor="middle">parent: code + data</text>
<path class="ln" d="M120,78 V106" marker-end="url(#d097b)"/><text class="s m" x="128" y="98">fork()</text>
<rect class="bxw" x="20" y="108" width="200" height="50" rx="5"/><text class="s" x="120" y="128" text-anchor="middle">child: same pages,</text><text class="s" x="120" y="146" text-anchor="middle">copied only on write</text>
<text class="s wa" x="120" y="184" text-anchor="middle">CUDA: not fork-safe</text>
<text class="h" x="260" y="24">spawn</text>
<rect class="bx" x="260" y="38" width="200" height="40" rx="5"/><text class="s" x="360" y="62" text-anchor="middle">parent: code + data</text>
<path class="ln" d="M360,78 V106" marker-end="url(#d097b)"/><text class="s m" x="368" y="98">spawn</text>
<rect class="bxo" x="260" y="108" width="200" height="50" rx="5"/><text class="s" x="360" y="128" text-anchor="middle">child: fresh interpreter</text><text class="s" x="360" y="146" text-anchor="middle">nothing inherited</text>
<text class="s ok" x="360" y="184" text-anchor="middle">safe: CUDA, OpenSSL</text>
</svg>
<figcaption>Fork hands the child the parent's memory, copied lazily; spawn starts a clean interpreter that is safe with CUDA.</figcaption>
</figure>

## The single fact

The right tool is determined by the workload's shape: I/O-bound → asyncio (high concurrency) or threading (legacy/low concurrency); CPU-bound → multiprocessing (real parallelism, own GIL); hybrid → async for I/O plus ProcessPoolExecutor for CPU. The rule that covers 90% of cases: multiprocessing for CPU-bound work, asyncio for high-concurrency I/O, threading for simple low-concurrency I/O.

## Source list

1. `smecookbook-shared.md` — shared state vs isolation boundaries, the model decision table, the practical upshot
2. `datadriven-choose.md` — criteria + tool + limitation, hybrid async/ProcessPool, the interview answer
3. `engineersofai-decision.md` — context-switch cost, fork vs spawn, profiling decision tree, 90% rule

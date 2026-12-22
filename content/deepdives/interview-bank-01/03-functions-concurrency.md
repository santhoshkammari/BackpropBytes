# Band B — Functions, concurrency and training data

Q23–Q30. What runs at once, what only waits at once, and how the training loop stays fed.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A decision tree: first find the bottleneck. Waiting on I/O leads to threads or asyncio. Pure Python CPU work leads to processes. C code such as NumPy leads to threads, which may already parallelize inside the C call.">
<defs><marker id="ibBa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="20" text-anchor="middle">Pick the tool from the bottleneck</text>
<rect class="bxa" x="140" y="30" width="200" height="36" rx="6"/>
<text x="240" y="54" text-anchor="middle">What is the bottleneck?</text>
<path class="ln" d="M240,66 V86" marker-end="url(#ibBa)"/>
<path class="ln" d="M85,86 H395"/>
<path class="ln" d="M85,86 V106" marker-end="url(#ibBa)"/>
<path class="ln" d="M240,86 V106" marker-end="url(#ibBa)"/>
<path class="ln" d="M395,86 V106" marker-end="url(#ibBa)"/>
<rect class="bx" x="10" y="108" width="150" height="86" rx="6"/>
<text class="h" x="85" y="130" text-anchor="middle">Waiting on I/O</text>
<text class="s" x="85" y="152" text-anchor="middle">network, disk, DB</text>
<text class="s ok" x="85" y="174" text-anchor="middle">threads or asyncio</text>
<rect class="bx" x="165" y="108" width="150" height="86" rx="6"/>
<text class="h" x="240" y="130" text-anchor="middle">Python CPU</text>
<text class="s" x="240" y="152" text-anchor="middle">parsing, loops</text>
<text class="s ok" x="240" y="174" text-anchor="middle">processes</text>
<rect class="bx" x="320" y="108" width="150" height="86" rx="6"/>
<text class="h" x="395" y="130" text-anchor="middle">C code</text>
<text class="s" x="395" y="152" text-anchor="middle">NumPy, BLAS</text>
<text class="s ok" x="395" y="174" text-anchor="middle">threads may help</text>
<text class="s m" x="240" y="222" text-anchor="middle">A free-threaded build changes the middle box,</text>
<text class="s m" x="240" y="240" text-anchor="middle">but you still have to measure and lock.</text>
</svg>
<figcaption>Ask what is being waited on before choosing threads, processes or asyncio.</figcaption>
</figure>

### 23. Concurrency vs parallelism: what is the difference? (concept)

Concurrency is structuring a program to handle several tasks at once, interleaving them; parallelism is actually executing them at the same instant on multiple cores. A single-core machine can be concurrent but not parallel. I/O-bound work benefits from concurrency (overlap the waiting); CPU-bound work needs parallelism (more cores). In Python, asyncio and threads give concurrency, multiprocessing gives parallelism. "Concurrent" does not mean "faster": it means progress on more than one thing.

**Learn:** [Concurrency vs parallelism](../learn/15-concurrency-vs-parallelism.html)

### 24. What is the GIL, what does it protect, and when is it released? (concept)

The Global Interpreter Lock is a mutex in CPython that lets only one thread execute Python bytecode at a time. It makes reference counting and other interpreter state thread-safe, which keeps the single-threaded implementation simple and fast. It is released when a thread blocks on I/O, at the switch interval (5 ms by default), and by C extensions that explicitly release it, such as NumPy around large operations and compression libraries. So threads help I/O-bound work but cannot parallelize pure-Python CPU work. It is a CPython implementation detail, not a Python language rule.

**Learn:** [The GIL](../learn/16-the-gil.html)

### 25. Threads, processes or asyncio for: 1,000 HTTP calls, image resizing, a NumPy matmul? (concept)

1,000 HTTP calls: asyncio with an async client, or threads if the library is blocking; both are I/O-bound and cheap per task. Image resizing in Python: processes, because it is CPU-bound Python (Pillow may release the GIL, so measure threads too). A large NumPy matmul: threads can be fine because BLAS releases the GIL and is already multithreaded, but oversubscribing threads can hurt. For a mixed pipeline, use async for the I/O stage and a process pool for the CPU stage. Weigh pickling cost, memory per process, and how hard it is to debug. When unsure, benchmark both.

**Learn:** [The three classic tools](../learn/17-the-three-classic-tools.html)

### 26. Is the GIL gone in Python 3.13 or 3.14? (concept)

No. 3.13 shipped an experimental free-threaded build (`python3.13t`, PEP 703). 3.14 made that build officially supported but still opt-in (PEP 779 Phase II): the default download still has the GIL, and the free-threaded build is a separate `t` install. Single-thread overhead on the free-threaded build is around 5–10%. 3.14 also added subinterpreters to the standard library (PEP 734), each with its own GIL (PEP 684). Making free-threading the default is Phase III, a future decision. Code that relied on the GIL for atomicity needs real locks on the free-threaded build.

**Learn:** [Lineage: escaping the GIL](../learn/18-lineage-escaping-the-gil.html)

### 27. Why is `counter += 1` from several threads not safe, even with the GIL? (concept)

`counter += 1` is three bytecodes: load, add, store. The GIL guarantees one bytecode at a time, not that the three run as a unit, so a switch between load and store loses an update. Four threads doing 200,000 increments each lost updates in a measured run. Fix it with a `threading.Lock` around the read-modify-write, with per-thread partial results summed at the end, or with a queue. Some single operations (`list.append`, `dict.setdefault`) are atomic under the GIL, but do not build correctness on that. A free-threaded build removes even that comfort.

**Learn:** [The three classic tools](../learn/17-the-three-classic-tools.html)

### 28. Sketch a producer–consumer pipeline with `queue.Queue`. (coding)

```python
import queue, threading
q = queue.Queue(maxsize=100)      # bounded: backpressure

def producer(items):
    for item in items:
        q.put(item)              # blocks when full
    q.put(None)                  # sentinel: one per consumer

def consumer():
    while (item := q.get()) is not None:
        try:
            process(item)
        finally:
            q.task_done()
    q.task_done()                # the sentinel was a task too

threads = [threading.Thread(target=consumer) for _ in range(4)]
...
q.join()                          # waits for task_done on every item
```

`Queue` is thread-safe; `maxsize` stops the producer from outrunning memory; `task_done`/`join` let you wait for completion (remember the sentinel, or `join` hangs). Use `multiprocessing.Queue` across processes, remembering that it pickles.

**Learn:** [The three classic tools](../learn/17-the-three-classic-tools.html)

### 29. Why does one blocking call freeze an asyncio program? (concept)

The event loop runs every coroutine on one thread and switches only at `await` points. `time.sleep(5)`, `requests.get(...)` or a heavy computation never yields, so every other task waits too. Use `await asyncio.sleep`, an async client, or offload: `await asyncio.to_thread(blocking_fn)` for blocking I/O, `loop.run_in_executor(pool, cpu_fn)` for CPU work. `asyncio.gather` gives concurrency (overlapping waits), not parallelism. A coroutine that forgets to `await` returns a coroutine object and does nothing, which is a common silent bug.

**Learn:** [The three classic tools](../learn/17-the-three-classic-tools.html)

### 30. What do `num_workers`, `pin_memory` and prefetching do in a PyTorch DataLoader? (system design)

`num_workers > 0` starts worker processes that load and augment the next batches while the GPU trains; 0 means everything runs in the main process and the GPU waits. `pin_memory=True` puts batches in page-locked host memory so the H2D copy can be async (`.to(device, non_blocking=True)`). `prefetch_factor` keeps workers ahead of the consumer, and `persistent_workers=True` avoids respawning them each epoch. Each worker holds its own copy of the dataset, so watch RAM. If GPU utilization is low, compare time per batch with step time before adding workers: too many workers can fight the main process for CPU.

**Learn:** [Applied: feeding the training loop](../learn/19-applied-feeding-the-training-loop.html)

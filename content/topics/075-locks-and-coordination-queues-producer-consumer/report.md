# 075 — Locks and coordination, queues, producer-consumer

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Threading coordination splits into control and data. Control primitives decide when threads can proceed: `threading.Lock` protects a read-modify-write against data races (without it, `counter += 1` with five threads yields a result between 100,000 and 500,000 — unpredictable), "hold it short" so concurrency is not defeated, and acquire multiple locks in the same order to avoid deadlock; `threading.RLock` lets the same thread re-acquire; `threading.Semaphore` guards resources with limited capacity; `threading.Condition` publishes state changes and is the canonical template for producer-consumer loops (`cv.acquire(); while not an_item_is_available(): cv.wait(); ... cv.notify(); cv.release()`); `threading.Event` is a simple bool flag — one thread `.set()`, others `.wait()` — the standard way to stop a thread, "because Python has no way to kill one." Data communication is the `queue.Queue` (thread-safe FIFO): `put`/`get` need no lock, `task_done` + `join` wait until all items have been processed, and `maxsize` blocks producers when full — backpressure that stops an unbounded queue from exhausting memory.

---

## Deep reads

### Source 1: Python docs — the threading primitives
**URL:** https://docs.python.org/3/library/threading.html
**Author:** CPython Documentation

- Lock: "Once a thread has acquired it, subsequent attempts to acquire it block, until it is released; any thread may release it." `RLock` is reentrant: "The same thread may acquire it again without blocking; the thread must release it once for each time it has acquired it."
- `Semaphore`: "manages a counter... used to guard resources with limited capacity. If the semaphore is released too many times it's a sign of a bug."
- Condition: "A condition variable is always associated with some kind of lock... The wait() method releases the lock, and then blocks until it is awakened by a notify() or notify_all() call for the same condition variable in another thread." The tip: "the typical programming style using condition variables uses the lock to synchronize access to some shared state; threads that are interested in a particular change of state call wait() repeatedly until they see the desired state, while threads that modify the state call notify() or notify_all()..." The generic producer-consumer template with unlimited buffer capacity.
- Event: "This is one of the simplest mechanisms for communication between threads: one thread signals an event and other threads wait for it. The internal flag is initially false... `wait()` blocks until the flag is true."
- `join()`: "Wait until the thread terminates... join() raises a RuntimeError if an attempt is made to join the current thread as that would cause a deadlock."

### Source 2: Python SME Cookbook — queues and producer/consumer
**URL:** https://python.codeguides.io/concurrency/queues-and-producer-consumer/
**Author:** Python SME Cookbook

- "Producer/consumer pipelines decouple stages with bounded `queue.Queue` (threads) or `multiprocessing.Queue` (processes). Producers enqueue work; consumers process at their own rate — smoothing bursts and simplifying backpressure."
- "Bounded queue blocks producers when full, smoothing bursts and backpressure."
- "Forgotten task_done hangs join forever; wrap dequeue in try/finally."
- "One STOP sentinel per consumer; multiple sentinels silently leave workers running."
- "Unbounded queues cause memory exhaustion when producers outrun consumers."
- Recipe: `Queue(maxsize=10)`, daemon consumer thread, `q.join()` after producer.
- "When to reach for this: Download → parse → store pipelines; thread pools fed by a single producer; backpressure via `maxsize` blocking `put`; graceful shutdown with sentinels or `join`; logging/metrics workers off hot path."

### Source 3: W3docs — data races, Lock, Event, thread-safe queue
**URL:** https://www.w3docs.com/learn-python/python-threading
**Author:** W3docs

- "Threads share the process's memory. When two threads read and write the same variable simultaneously, the result is a data race — non-deterministic behavior that is difficult to reproduce or debug." The `counter += 1` demo: "read-modify-write: not atomic!" — "somewhere between 100000 and 500000 — unpredictable."
- "A `threading.Lock` ensures that only one thread executes the protected section at a time. Use it as a context manager with `with` so the lock is always released, even if an exception is raised." With the lock, "always 500000".
- "`threading.Event` is a simple signal. One thread calls `.set()` to signal; other threads call `.wait()` to block until the signal arrives." The example: worker waits for `ready.set()`. "Use an `Event` to coordinate startup order — for example, to delay worker threads until a database connection is established."
- "`queue.Queue` ... is a thread-safe FIFO. Threads can `put` and `get` items without a lock — all synchronization is handled internally. The classic pattern is producer-consumer."
- Warnings: "Holding a lock too long. Locking a large block of code defeats the purpose of concurrency. Keep locked sections as short as possible." "Deadlock... Prevent it by always acquiring multiple locks in the same order across all threads."

## The single fact

Control primitives (Lock / Event / Condition) coordinate *when* threads proceed; `queue.Queue` coordinates *what* they pass to each other. Together they turn a data race into a deterministic producer-consumer pipeline, with backpressure (`maxsize`), sentinel shutdown, and a lock shared in the same order to avoid deadlock.

## Source list

1. `python-docs-threading.md` — the primitives: Lock, RLock, Semaphore, Condition, Event, join
2. `smecookbook-queues.md` — bounded queue and backpressure, producer/consumer recipe, the gotchas
3. `w3docs-locking.md` — data race demo with Lock, Event signaling, thread-safe queue, the two warnings

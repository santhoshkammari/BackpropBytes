# 075 — Locks and coordination, queues, producer-consumer

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Threading coordination splits into control and data. Control primitives decide when threads can proceed: `threading.Lock` protects a read-modify-write against data races (without it, `counter += 1` with five threads yields a result between 100,000 and 500,000 — unpredictable), "hold it short" so concurrency is not defeated, and acquire multiple locks in the same order to avoid deadlock; `threading.RLock` lets the same thread re-acquire; `threading.Semaphore` guards resources with limited capacity; `threading.Condition` publishes state changes and is the canonical template for producer-consumer loops (`cv.acquire(); while not an_item_is_available(): cv.wait(); ... cv.notify(); cv.release()`); `threading.Event` is a simple bool flag — one thread `.set()`, others `.wait()` — the standard way to stop a thread, "because Python has no way to kill one." Data communication is the `queue.Queue` (thread-safe FIFO): `put`/`get` need no lock, `task_done` + `join` wait until all items have been processed, and `maxsize` blocks producers when full — backpressure that stops an unbounded queue from exhausting memory.

<figure class="dg">
<svg viewBox="0 0 480 366" role="img" aria-label="No lock: counter is 5, both threads read 5 and both write 6, so one add is lost. With a Lock: thread 1 locks, reads 5, writes 6 and unlocks while thread 2 waits; then thread 2 reads 6 and writes 7."><title>No lock: counter is 5, both threads read 5 and both write 6, so one add is lost. With a Lock: thread 1 locks, reads 5, writes 6 and unlocks while thread 2 waits; then thread 2 reads 6 and writes 7.</title><desc>Without a lock both threads read 5 and one add is lost; with a Lock the second thread waits and the count is right.</desc>
<text class="h" x="20" y="22">No lock: counter += 1 in two threads</text>
<text class="s m" x="130" y="46" text-anchor="middle">T1</text><text class="s m" x="280" y="46" text-anchor="middle">T2</text><text class="s m" x="420" y="46" text-anchor="middle">counter</text>
<path class="gr" d="M20,52 H460 M20,78 H460 M20,104 H460 M20,130 H460 M20,156 H460"/>
<text x="130" y="70" text-anchor="middle">read 5</text><text x="420" y="70" text-anchor="middle">5</text>
<text x="280" y="96" text-anchor="middle">read 5</text><text x="420" y="96" text-anchor="middle">5</text>
<text x="130" y="122" text-anchor="middle">write 6</text><text x="420" y="122" text-anchor="middle">6</text>
<text x="280" y="148" text-anchor="middle">write 6</text><rect class="bxw" x="400" y="132" width="40" height="22" rx="3"/><text x="420" y="148" text-anchor="middle">6</text>
<text class="s wa" x="20" y="176">two adds, only +1: one update lost</text>
<text class="h" x="20" y="208">With Lock: one at a time</text>
<text class="s m" x="130" y="232" text-anchor="middle">T1</text><text class="s m" x="280" y="232" text-anchor="middle">T2</text><text class="s m" x="420" y="232" text-anchor="middle">counter</text>
<path class="gr" d="M20,238 H460 M20,264 H460 M20,290 H460 M20,316 H460 M20,342 H460"/>
<text class="ac" x="130" y="256" text-anchor="middle">lock, read 5</text><text class="wa" x="280" y="256" text-anchor="middle">waits</text><text x="420" y="256" text-anchor="middle">5</text>
<text class="ac" x="130" y="282" text-anchor="middle">write 6, unlock</text><text class="wa" x="280" y="282" text-anchor="middle">waits</text><text x="420" y="282" text-anchor="middle">6</text>
<text class="ac" x="280" y="308" text-anchor="middle">lock, read 6</text><text x="420" y="308" text-anchor="middle">6</text>
<text class="ac" x="280" y="334" text-anchor="middle">write 7, unlock</text><rect class="bxo" x="400" y="318" width="40" height="22" rx="3"/><text x="420" y="334" text-anchor="middle">7</text>
<text class="s ok" x="20" y="360">correct: 5 + 2 = 7</text>
</svg>
<figcaption>Without a lock both threads read 5 and one add is lost; with a Lock the second thread waits and the count is right.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A producer puts items into a Queue with maxsize 10; when all 10 slots are full, put blocks. Two consumers get items from the head and call task_done for each; q.join waits until every item is done. The last two items are STOP sentinels, one per consumer."><title>A producer puts items into a Queue with maxsize 10; when all 10 slots are full, put blocks. Two consumers get items from the head and call task_done for each; q.join waits until every item is done. The last two items are STOP sentinels, one per consumer.</title><desc>A bounded queue blocks the producer when full; consumers call task_done so join can return, and each gets one STOP.</desc>
<defs><marker id="d099a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d099b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h mono" x="20" y="22">Queue(maxsize=10)</text>
<rect class="bxa" x="20" y="70" width="96" height="40" rx="5"/><text x="68" y="95" text-anchor="middle">producer</text>
<path class="lw" d="M116,90 H136" marker-end="url(#d099b)"/>
<text class="s wa" x="68" y="134" text-anchor="middle">put() blocks</text><text class="s wa" x="68" y="150" text-anchor="middle">when full</text>
<rect class="bxw" x="140" y="74" width="20" height="32"/><text class="s" x="150" y="95" text-anchor="middle">S</text>
<rect class="bxw" x="160" y="74" width="20" height="32"/><text class="s" x="170" y="95" text-anchor="middle">S</text>
<rect class="bxa" x="180" y="74" width="20" height="32"/><rect class="bxa" x="200" y="74" width="20" height="32"/><rect class="bxa" x="220" y="74" width="20" height="32"/><rect class="bxa" x="240" y="74" width="20" height="32"/>
<rect class="bxa" x="260" y="74" width="20" height="32"/><rect class="bxa" x="280" y="74" width="20" height="32"/><rect class="bxa" x="300" y="74" width="20" height="32"/><rect class="bxa" x="320" y="74" width="20" height="32"/>
<text class="s m" x="240" y="66" text-anchor="middle">10 slots, full</text>
<text class="s m" x="150" y="124">tail</text><text class="s m" x="340" y="124" text-anchor="end">head</text>
<text class="s wa" x="140" y="144">S = STOP, one per consumer</text>
<path class="ln" d="M340,84 L378,58" marker-end="url(#d099a)"/><path class="ln" d="M340,96 L378,126" marker-end="url(#d099a)"/>
<text class="s m" x="352" y="96">get()</text>
<rect class="bxo" x="380" y="36" width="90" height="36" rx="5"/><text class="s" x="425" y="58" text-anchor="middle">consumer 1</text>
<rect class="bxo" x="380" y="112" width="90" height="36" rx="5"/><text class="s" x="425" y="134" text-anchor="middle">consumer 2</text>
<path class="ln dash" d="M425,148 V205 H302" marker-end="url(#d099a)"/>
<text class="s m" x="474" y="228" text-anchor="end">task_done() per item</text>
<rect class="bx" x="120" y="188" width="180" height="34" rx="5"/><text class="s mono" x="210" y="210" text-anchor="middle">q.join() waits</text>
</svg>
<figcaption>A bounded queue blocks the producer when full; consumers call task_done so join can return, and each gets one STOP.</figcaption>
</figure>

### Source 3: W3docs — data races, Lock, Event, thread-safe queue
**URL:** https://www.w3docs.com/learn-python/python-threading
**Author:** W3docs

- "Threads share the process's memory. When two threads read and write the same variable simultaneously, the result is a data race — non-deterministic behavior that is difficult to reproduce or debug." The `counter += 1` demo: "read-modify-write: not atomic!" — "somewhere between 100000 and 500000 — unpredictable."
- "A `threading.Lock` ensures that only one thread executes the protected section at a time. Use it as a context manager with `with` so the lock is always released, even if an exception is raised." With the lock, "always 500000".
- "`threading.Event` is a simple signal. One thread calls `.set()` to signal; other threads call `.wait()` to block until the signal arrives." The example: worker waits for `ready.set()`. "Use an `Event` to coordinate startup order — for example, to delay worker threads until a database connection is established."
- "`queue.Queue` ... is a thread-safe FIFO. Threads can `put` and `get` items without a lock — all synchronization is handled internally. The classic pattern is producer-consumer."
- Warnings: "Holding a lock too long. Locking a large block of code defeats the purpose of concurrency. Keep locked sections as short as possible." "Deadlock... Prevent it by always acquiring multiple locks in the same order across all threads."

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Left: T1 holds lock A and wants B, T2 holds lock B and wants A, so both wait forever. Right: both take A first then B; T1 holds A and B, T2 only waits for A, so there is no cycle."><title>Left: T1 holds lock A and wants B, T2 holds lock B and wants A, so both wait forever. Right: both take A first then B; T1 holds A and B, T2 only waits for A, so there is no cycle.</title><desc>Two threads taking two locks in opposite order wait for each other forever; the same order removes the cycle.</desc>
<defs><marker id="d099c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Different order</text>
<rect class="bx" x="20" y="44" width="70" height="32" rx="5"/><text x="55" y="65" text-anchor="middle">T1</text>
<rect class="bx" x="150" y="44" width="70" height="32" rx="5"/><text x="185" y="65" text-anchor="middle">T2</text>
<rect class="bxa" x="20" y="150" width="70" height="32" rx="5"/><text x="55" y="171" text-anchor="middle">lock A</text>
<rect class="bxa" x="150" y="150" width="70" height="32" rx="5"/><text x="185" y="171" text-anchor="middle">lock B</text>
<path class="la" d="M55,76 V150 M185,76 V150"/>
<text class="s ac" x="50" y="118" text-anchor="end">holds</text><text class="s ac" x="190" y="118">holds</text>
<path class="lw dash" d="M90,76 L148,148" marker-end="url(#d099c)"/><path class="lw dash" d="M150,76 L92,148" marker-end="url(#d099c)"/>
<text class="s wa" x="120" y="64" text-anchor="middle">wants</text>
<text class="s wa" x="120" y="212" text-anchor="middle">both wait forever</text>
<text class="h" x="260" y="24">Same order: A then B</text>
<rect class="bx" x="260" y="44" width="70" height="32" rx="5"/><text x="295" y="65" text-anchor="middle">T1</text>
<rect class="bx" x="390" y="44" width="70" height="32" rx="5"/><text x="425" y="65" text-anchor="middle">T2</text>
<rect class="bxa" x="260" y="150" width="70" height="32" rx="5"/><text x="295" y="171" text-anchor="middle">lock A</text>
<rect class="bxa" x="390" y="150" width="70" height="32" rx="5"/><text x="425" y="171" text-anchor="middle">lock B</text>
<path class="la" d="M295,76 V150 M320,76 L410,150"/>
<text class="s ac" x="290" y="118" text-anchor="end">holds</text>
<path class="lw dash" d="M425,76 V112 H340 L312,148" marker-end="url(#d099c)"/>
<text class="s wa" x="430" y="100">wants A</text>
<text class="s ok" x="360" y="212" text-anchor="middle">T2 waits, then runs</text>
</svg>
<figcaption>Two threads taking two locks in opposite order wait for each other forever; the same order removes the cycle.</figcaption>
</figure>

## The single fact

Control primitives (Lock / Event / Condition) coordinate *when* threads proceed; `queue.Queue` coordinates *what* they pass to each other. Together they turn a data race into a deterministic producer-consumer pipeline, with backpressure (`maxsize`), sentinel shutdown, and a lock shared in the same order to avoid deadlock.

## Source list

1. `python-docs-threading.md` — the primitives: Lock, RLock, Semaphore, Condition, Event, join
2. `smecookbook-queues.md` — bounded queue and backpressure, producer/consumer recipe, the gotchas
3. `w3docs-locking.md` — data race demo with Lock, Event signaling, thread-safe queue, the two warnings

# 074 — Threading for I/O-bound work

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

I/O-bound work spends most of its time waiting on external resources — a network response, a disk read, a database query — and the GIL is released while waiting, so threads can overlap while waiting. A thread pool reuses a small fixed number of workers instead of creating and tearing down one thread per task, which matters because creating a thread costs time. The programming model is `submit` → `Future` → `as_completed` or `wait`, or the simpler `map`. The standard library's ThreadPoolExecutor reflects the I/O bias in its default: `max_workers = min(32, os.cpu_count() + 4)`, "preserving at least 5 workers for I/O bound tasks." The caveat is real: on short I/O work a synchronous loop can beat a thread pool — a directory-listing benchmark measured synchronous 47.3 ms, thread pool 92.7 ms, naive multithreaded 160.7 ms — because the start-up overhead dominates the wait time.

<figure class="dg">
<svg viewBox="0 0 480 254" role="img" aria-label="One thread does three downloads one after another, waiting three times in a row. Three threads send their requests, then all wait at the same time and finish much sooner."><title>One thread does three downloads one after another, waiting three times in a row. Three threads send their requests, then all wait at the same time and finish much sooner.</title><desc>One thread waits three times in a row; three threads wait at the same time and finish much sooner.</desc>
<text class="h" x="20" y="22">3 downloads, one thread</text>
<text class="s" x="20" y="51">main</text>
<rect class="bxa" x="60" y="34" width="14" height="26"/><rect class="bx dash" x="74" y="34" width="92" height="26"/><text class="s m" x="120" y="51" text-anchor="middle">wait</text><rect class="bxa" x="166" y="34" width="14" height="26"/>
<rect class="bxa" x="180" y="34" width="14" height="26"/><rect class="bx dash" x="194" y="34" width="92" height="26"/><text class="s m" x="240" y="51" text-anchor="middle">wait</text><rect class="bxa" x="286" y="34" width="14" height="26"/>
<rect class="bxa" x="300" y="34" width="14" height="26"/><rect class="bx dash" x="314" y="34" width="92" height="26"/><text class="s m" x="360" y="51" text-anchor="middle">wait</text><rect class="bxa" x="406" y="34" width="14" height="26"/>
<text class="s wa" x="420" y="80" text-anchor="end">3 waits in a row</text>
<text class="h" x="20" y="112">3 threads: waits overlap</text>
<text class="s" x="20" y="141">T1</text>
<rect class="bxa" x="60" y="124" width="14" height="26"/><rect class="bx dash" x="74" y="124" width="92" height="26"/><text class="s m" x="120" y="141" text-anchor="middle">wait</text><rect class="bxa" x="166" y="124" width="14" height="26"/>
<text class="s" x="20" y="173">T2</text>
<rect class="bxa" x="74" y="156" width="14" height="26"/><rect class="bx dash" x="88" y="156" width="92" height="26"/><text class="s m" x="134" y="173" text-anchor="middle">wait</text><rect class="bxa" x="180" y="156" width="14" height="26"/>
<text class="s" x="20" y="205">T3</text>
<rect class="bxa" x="88" y="188" width="14" height="26"/><rect class="bx dash" x="102" y="188" width="92" height="26"/><text class="s m" x="148" y="205" text-anchor="middle">wait</text><rect class="bxa" x="194" y="188" width="14" height="26"/>
<path class="lo dash" d="M208,118 V218"/><text class="s ok" x="216" y="205">all done</text>
<text class="s m" x="20" y="244">small box: CPU work; dashed: waiting (GIL free)</text>
</svg>
<figcaption>One thread waits three times in a row; three threads wait at the same time and finish much sooner.</figcaption>
</figure>

---

## Deep reads

### Source 1: Python docs — concurrent.futures ThreadPoolExecutor
**URL:** https://docs.python.org/3/library/concurrent.futures.html
**Author:** CPython Documentation

- "ThreadPoolExecutor is an Executor subclass that uses a pool of threads to execute calls asynchronously."
- "This default value [min(32, os.cpu_count() + 4)] preserves at least 5 workers for I/O bound tasks. It utilizes at most 32 CPU cores for CPU bound tasks which release the GIL."
- "ThreadPoolExecutor now reuses idle worker threads before starting max_workers worker threads too."
- Deadlock warnings: "Deadlocks can occur when the callable associated with a Future waits on the results of another Future." A task calling `future.result()` when the only worker is executing that task also deadlocks.
- `wait(fs, timeout=None, return_when=ALL_COMPLETED)` returns (done, not_done).
- The demo: download 5 URLs with `ThreadPoolExecutor(5)`, catching exceptions per Future.

### Source 2: SuperFastPython — six ThreadPoolExecutor usage patterns
**URL:** https://superfastpython.com/threadpoolexecutor-usage-patterns/
**Author:** SuperFastPython

- Pattern 2 (**Submit and Use as Completed**): `as_completed(futures)` yields futures as they finish; "The results are retrieved and printed in the order that the tasks completed, not the order that the tasks were submitted."
- Pattern 3 (**Submit and Wait for All**): `wait(futures, return_when=ALL_COMPLETED)`; useful when tasks store results in a resource directly, like a file.
- Pattern 4 (**Submit and Wait for First**): `wait(futures, return_when=FIRST_COMPLETED)`; "a result from any task that happens to be the first to complete" — `shutdown(wait=False, cancel_futures=True)` stops waiting early.
- "Because the worker threads are reused, establishing a pool of threads once and reusing them avoids redundant starting, stopping, and teardown of threads."
- "All threads enqueued to ThreadPoolExecutor will be joined before the interpreter can exit."

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Four tasks run on four workers and finish at times 1, 3, 4 and 5 for t3, t1, t4 and t2. as_completed yields t3, t1, t4, t2 in finish order; map yields t1, t2, t3, t4 in submit order. wait FIRST_COMPLETED returns at time 1, ALL_COMPLETED at time 5."><title>Four tasks run on four workers and finish at times 1, 3, 4 and 5 for t3, t1, t4 and t2. as_completed yields t3, t1, t4, t2 in finish order; map yields t1, t2, t3, t4 in submit order. wait FIRST_COMPLETED returns at time 1, ALL_COMPLETED at time 5.</title><desc>as_completed hands back futures as they finish, map keeps submit order, and wait can stop at the first or the last.</desc>
<text class="s mono ac" x="130" y="22" text-anchor="middle">FIRST_COMPLETED</text><text class="s mono ac" x="370" y="22" text-anchor="middle">ALL_COMPLETED</text>
<path class="la dash" d="M130,28 V164 M370,28 V164"/>
<text class="s" x="40" y="51">t1</text><rect class="bx" x="70" y="36" width="180" height="22"/>
<text class="s" x="40" y="83">t2</text><rect class="bx" x="70" y="68" width="300" height="22"/>
<text class="s" x="40" y="115">t3</text><rect class="bxo" x="70" y="100" width="60" height="22"/>
<text class="s" x="40" y="147">t4</text><rect class="bx" x="70" y="132" width="240" height="22"/>
<text class="s m" x="400" y="100">4 workers</text>
<path class="gr" d="M70,168 H370"/>
<text class="s m" x="70" y="184" text-anchor="middle">0</text><text class="s m" x="130" y="184" text-anchor="middle">1</text><text class="s m" x="190" y="184" text-anchor="middle">2</text><text class="s m" x="250" y="184" text-anchor="middle">3</text><text class="s m" x="310" y="184" text-anchor="middle">4</text><text class="s m" x="370" y="184" text-anchor="middle">5</text><text class="s m" x="400" y="184">time</text>
<text class="s mono" x="20" y="215">as_completed</text>
<rect class="bxo" x="130" y="198" width="40" height="24"/><text class="s" x="150" y="215" text-anchor="middle">t3</text>
<rect class="bxo" x="176" y="198" width="40" height="24"/><text class="s" x="196" y="215" text-anchor="middle">t1</text>
<rect class="bxo" x="222" y="198" width="40" height="24"/><text class="s" x="242" y="215" text-anchor="middle">t4</text>
<rect class="bxo" x="268" y="198" width="40" height="24"/><text class="s" x="288" y="215" text-anchor="middle">t2</text>
<text class="s m" x="322" y="215">finish order</text>
<text class="s mono" x="20" y="249">map</text>
<rect class="bx" x="130" y="232" width="40" height="24"/><text class="s" x="150" y="249" text-anchor="middle">t1</text>
<rect class="bx" x="176" y="232" width="40" height="24"/><text class="s" x="196" y="249" text-anchor="middle">t2</text>
<rect class="bx" x="222" y="232" width="40" height="24"/><text class="s" x="242" y="249" text-anchor="middle">t3</text>
<rect class="bx" x="268" y="232" width="40" height="24"/><text class="s" x="288" y="249" text-anchor="middle">t4</text>
<text class="s m" x="322" y="249">submit order</text>
</svg>
<figcaption>as_completed hands back futures as they finish, map keeps submit order, and wait can stop at the first or the last.</figcaption>
</figure>

### Source 3: CS644 benchmark — the threading overhead, 47ms vs 93ms vs 161ms
**URL:** https://github.com/iafisher/cs644/blob/master/week7/thread_experiments.py
**Author:** Ian Fisher, University of Michigan

- Task: list directory contents, one thread per file, compare to synchronous and thread-pool versions.
- "Mean running time over 3 runs on the class server: synchronous: 47.3ms, multithreaded: 160.7ms, thread pool: 92.7ms (with 4 workers)."
- "Surprisingly, the synchronous version is faster than either of the multithreaded versions."
- "Creating a thread incurs some overhead, so spawning a thread per file, for a directory with more than 800 files, is slower than the synchronous version despite greater concurrency."
- "The thread pool version amortizes the per-thread start-up cost over a small fixed number of threads, improving the running time compared to the naive multithreaded but still lagging behind the synchronous version."
- "This benchmark only takes 50ms in the synchronous version; for a benchmark with a longer running time, I would expect the thread pool to eventually outperform the synchronous implementation."

<figure class="dg">
<svg viewBox="0 0 480 222" role="img" aria-label="Mean time to list a directory of over 800 files: synchronous 47.3 ms, thread pool with 4 workers 92.7 ms, one thread per file 160.7 ms."><title>Mean time to list a directory of over 800 files: synchronous 47.3 ms, thread pool with 4 workers 92.7 ms, one thread per file 160.7 ms.</title><desc>On this short job the plain loop wins, and a pool of 4 reused threads beats one new thread per file.</desc>
<text class="h" x="20" y="24">List a dir of 800+ files (mean)</text>
<text class="s" x="20" y="62">synchronous</text><rect class="bxo" x="140" y="44" width="88" height="26"/><text class="s" x="234" y="62">47.3 ms</text>
<text class="s" x="20" y="102">pool, 4 workers</text><rect class="bxa" x="140" y="84" width="173" height="26"/><text class="s" x="319" y="102">92.7 ms</text>
<text class="s" x="20" y="142">thread per file</text><rect class="bxw" x="140" y="124" width="300" height="26"/><text class="s" x="434" y="142" text-anchor="end">160.7 ms</text>
<path class="gr" d="M140,164 H440 M140,160 V168 M233,160 V168 M327,160 V168 M420,160 V168"/>
<text class="s m" x="140" y="182" text-anchor="middle">0</text><text class="s m" x="233" y="182" text-anchor="middle">50</text><text class="s m" x="327" y="182" text-anchor="middle">100</text><text class="s m" x="420" y="182" text-anchor="middle">150</text>
<text class="s wa" x="20" y="210">thread start-up cost outweighs the short waits</text>
</svg>
<figcaption>On this short job the plain loop wins, and a pool of 4 reused threads beats one new thread per file.</figcaption>
</figure>

## The single fact

Threading helps when the wait dominates the work: the GIL is released on I/O, so threads overlap waits while the thread pool reuses workers; the cost of creating threads means short I/O tasks stay synchronous, while long waits let the pool win.

## Source list

1. `python-docs-futures.md` — the standard library model: ThreadPoolExecutor, futures, as_completed, I/O max_workers heuristic, deadlock warnings
2. `superfastpython-patterns.md` — six usage patterns: submit-and-use-as-completed, wait-for-all, wait-for-first, reuse discipline
3. `cs644-timing.md` — the overhead counterweight: 47.3ms vs 92.7ms vs 160.7ms, why the pool beats the naive approach

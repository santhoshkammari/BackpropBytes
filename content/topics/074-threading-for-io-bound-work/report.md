# 074 — Threading for I/O-bound work

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

I/O-bound work spends most of its time waiting on external resources — a network response, a disk read, a database query — and the GIL is released while waiting, so threads can overlap while waiting. A thread pool reuses a small fixed number of workers instead of creating and tearing down one thread per task, which matters because creating a thread costs time. The programming model is `submit` → `Future` → `as_completed` or `wait`, or the simpler `map`. The standard library's ThreadPoolExecutor reflects the I/O bias in its default: `max_workers = min(32, os.cpu_count() + 4)`, "preserving at least 5 workers for I/O bound tasks." The caveat is real: on short I/O work a synchronous loop can beat a thread pool — a directory-listing benchmark measured synchronous 47.3 ms, thread pool 92.7 ms, naive multithreaded 160.7 ms — because the start-up overhead dominates the wait time.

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

### Source 3: CS644 benchmark — the threading overhead, 47ms vs 93ms vs 161ms
**URL:** https://github.com/iafisher/cs644/blob/master/week7/thread_experiments.py
**Author:** Ian Fisher, University of Michigan

- Task: list directory contents, one thread per file, compare to synchronous and thread-pool versions.
- "Mean running time over 3 runs on the class server: synchronous: 47.3ms, multithreaded: 160.7ms, thread pool: 92.7ms (with 4 workers)."
- "Surprisingly, the synchronous version is faster than either of the multithreaded versions."
- "Creating a thread incurs some overhead, so spawning a thread per file, for a directory with more than 800 files, is slower than the synchronous version despite greater concurrency."
- "The thread pool version amortizes the per-thread start-up cost over a small fixed number of threads, improving the running time compared to the naive multithreaded but still lagging behind the synchronous version."
- "This benchmark only takes 50ms in the synchronous version; for a benchmark with a longer running time, I would expect the thread pool to eventually outperform the synchronous implementation."

## The single fact

Threading helps when the wait dominates the work: the GIL is released on I/O, so threads overlap waits while the thread pool reuses workers; the cost of creating threads means short I/O tasks stay synchronous, while long waits let the pool win.

## Source list

1. `python-docs-futures.md` — the standard library model: ThreadPoolExecutor, futures, as_completed, I/O max_workers heuristic, deadlock warnings
2. `superfastpython-patterns.md` — six usage patterns: submit-and-use-as-completed, wait-for-all, wait-for-first, reuse discipline
3. `cs644-timing.md` — the overhead counterweight: 47.3ms vs 92.7ms vs 160.7ms, why the pool beats the naive approach

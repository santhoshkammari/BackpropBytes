# 076 — Multiprocessing and separate GILs

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Multiprocessing is the only way to achieve true parallelism for pure-Python CPU-bound work, because each process is a new Python virtual machine with its own interpreter, its own GIL, and its own memory space. Two processes can execute Python bytecode genuinely simultaneously on separate cores — "the isolation that makes serialization necessary is the exact same isolation that makes true parallel execution possible." To get there, `multiprocessing` (or `concurrent.futures.ProcessPoolExecutor`) starts workers by `fork`/`clone` on Linux, which copies the parent's address space lazily via copy-on-write, avoiding `execve()` overhead. The cost is real: process start-up (50–500 ms on spawn, ~1 ms on fork), arguments and return values are pickled across the boundary, and there is no shared memory by default. The practical upgrade path is the one-line switch: change `ThreadPoolExecutor` to `ProcessPoolExecutor` — same API, real cores. The guard rails: `if __name__ == '__main__':` on spawn systems, and `functools.partial` / module-level functions for picklable worker objects.

---

## Deep reads

### Source 1: Python SME Cookbook — shared state and isolation boundaries
**URL:** https://python.codeguides.io/concurrency/shared-state-and-isolation-boundaries/
**Author:** Python SME Cookbook

- "At the other extreme sits no sharing at all: a process (via `multiprocessing`) has its own private memory space, its own interpreter, and its own GIL, so two processes can run Python bytecode genuinely simultaneously on separate cores — the price is that they don't automatically see each other's objects, and anything passed between them has to be serialized (pickled) across the boundary."
- "threads are coworkers in one shared office... processes are separate offices in separate buildings, each with its own filing cabinet, able to work simultaneously but needing a courier (serialization) to exchange any paperwork at all."
- "`multiprocessing` sidesteps the GIL entirely by giving each worker its own interpreter and its own GIL, which is why it's the default answer for CPU-bound parallelism in ordinary CPython — the isolation that makes serialization necessary is the exact same isolation that makes true parallel execution possible."
- "Why does multiprocessing require serializing (pickling) data between processes? Because each process has its own separate memory space and its own interpreter — there's no shared memory a child process could read directly from the parent."
- "`concurrent.futures` doesn't introduce a new point on this spectrum; it's a uniform `Executor` interface (`submit`, `map`) over two existing ones — `ThreadPoolExecutor` for the shared-memory side, `ProcessPoolExecutor` for the isolated side.) — so switching between them is a one-line change."
- "Why can't I just always use multiprocessing? Processes are heavier to start and require serializing data across the boundary, which adds real overhead — for I/O-bound work, where the GIL isn't the bottleneck in the first place, that overhead buys nothing and threads (or async) are the cheaper fit."

### Source 2: PythonTutorial.org — the GIL explained, getting real parallelism
**URL:** https://pythontutorial.org/concurrency/gil-explained/
**Author:** PythonTutorial.org

- "The part that changes everything: the GIL is released whenever a thread isn't executing Python bytecode."
- "So the practical rule: threads give you parallel waiting, not parallel computing."
- Table: "CPU-heavy pure Python → `multiprocessing` / `ProcessPoolExecutor` — Each process has its own GIL."
- "The one-line upgrade when compute is the bottleneck — same API, real cores: `from concurrent.futures import ProcessPoolExecutor  # was ThreadPoolExecutor`"
- "Caveats: processes don't share memory, arguments are pickled across the boundary, and the entry point needs an `if __name__ == '__main__':` guard."

### Source 3: Stack Overflow — each process has its own GIL, fork/clone copy-on-write
**URL:** https://stackoverflow.com/questions/60236745/is-it-true-that-in-multiprocessing-each-process-gets-its-own-gil-in-cpython-h/60238359
**Author:** Stack Overflow

- "Yes, it is true that in multiprocessing module, each process has a separate GIL and there are no caveats to it."
- "When we create a new process, an entire new python virtual machine is launched (which we call the python process) with the stack and the heap memory."
- "GIL is just a piece of code within the python virtual machine which lets the CPython interpreter execute only one line of CPython bytecode (or one instruction) at a time."
- "On Linux, it should be cheaper to spawn new processes through multiprocessing rather than starting a new Python interpreter (from scratch): you fork() the parent process (side note: clone() is actually used these days), the child already has your code and starts with a copy of parents address space... no need to execve() (and all the overhead associated with that). When we say copy of the address space, it actually does not get all copied, but would rather use copy-on-write; so unless you modified it, you do not need to copy it at all."

## The single fact

Multiprocessing gives each worker a new Python VM with its own GIL and memory, which makes true parallelism on multiple cores possible — the same isolation that forces pickling, so the one-line `ThreadPoolExecutor` → `ProcessPoolExecutor` upgrade is a real tradeoff between compute work and serialization cost.

## Source list

1. `smecookbook-gils.md` — the isolation boundary: own interpreter + GIL, why pickling, the one-line switch
2. `pythontutorial-gil.md` — the GIL explained, parallelism table, the one-line upgrade, caveats
3. `stackoverflow-gil-multiprocessing.md` — each process is a new Python VM, fork/clone copy-on-write mechanics

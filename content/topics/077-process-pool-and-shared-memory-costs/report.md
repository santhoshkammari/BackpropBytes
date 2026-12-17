# 077 — Process, Pool and shared-memory costs

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The cost structure of `multiprocessing` is three numbers: starting a process costs 10–100 ms (fork/clone on Linux, spawn on Windows/macOS), passing data requires pickling and that cost scales with the data's size, and results get pickled back to the parent. A process pool pays only when each task is at least milliseconds of CPU work with data small relative to the work — or when the data is loaded inside the worker — and it does not pay for a hundred tiny tasks, for tasks that ship large arguments, or for I/O-bound work. The shared-memory primitives exist on the other end of the spectrum: `multiprocessing.Value` (a single typed value), `multiprocessing.Array` (a typed array for large data), and `multiprocessing.Manager` (a server process holding proxies for a dict or list — slower but general). The state-avoidance design wins long-term: each worker computes from its inputs and returns a result, and the parent aggregates.

---

## Deep reads

### Source 1: Josh Christmann — the multiprocessing cost model
**URL:** https://codekairo.com/study-plans/python/multiprocessing
**Author:** Josh Christmann

- "Starting a process costs 10–100 ms; pickling costs time proportional to the data's size; a result must be pickled back. A pool pays when each task is at least milliseconds of CPU work and its data is small relative to the work, or when the data is loaded inside the worker."
- "It does not pay for a hundred tiny tasks, for tasks that ship large arguments, or for I/O-bound work (threads or asyncio are cheaper)."
- "On the judge two cores exist, so a pool of two can genuinely halve a CPU-bound computation — and every result must still be collected and ordered before printing."
- "Values: `Value(\"i\", 0)` and `Array(\"d\", 10)` allocate typed memory shared between processes, with a `.get_lock()` for compound updates; `Manager()` starts a server process holding proxies for a dict or list that several processes may modify (slow, but general). Both are last resorts: the design that scales is no shared state — each worker computes from its inputs and returns a result, and the parent aggregates."
- "start one process cost 16.7ms" (measured on author machine).

### Source 2: NumPy docs — reducing process creation and communication overhead
**URL:** https://numpy.org/doc/stable/user/basics.performant_code.html
**Author:** NumPy

- "Process creation has a higher overhead compared to thread creation due to the need to initialize a new Python interpreter and memory space. To mitigate this overhead: Use process pools to reuse existing processes instead of creating new ones for each task. `concurrent.futures.ProcessPoolExecutor` provides this feature."
- "Select appropriate startup methods. Avoid explicitly selecting `fork` unless you know that it is safe in your application. Forking a multithreaded process is problematic and can lead to deadlocks or crashes. Python 3.14 changed the default start method on POSIX platforms from `fork` to `forkserver` to avoid common multithreaded process incompatibilities."
- "Inter-process communication (IPC) can introduce significant overhead due to data serialization and transfer between processes... only picklable objects are allowed to be passed between processes. Due to this limitation, multiprocessing is not suitable for programs which need to serialize data between processes frequently."
- "To reduce communication overhead: Minimize the amount of data transferred between processes. Use shared memory constructs such as `multiprocessing.shared_memory`, `multiprocessing.Array` or `multiprocessing.Value` for large data that needs to be accessed by multiple processes."

### Source 3: PyGuides — the shared-memory primitives
**URL:** https://pyguides.dev/reference/modules/multiprocessing-module/
**Author:** PyGuides

- "`Value` ... A shared memory primitive for passing a single value between processes. Changes are visible across all processes that hold a reference." Example: 4 processes each incrementing `Value('i', 0)` by 1000 = 4000 with `counter.get_lock()` and a `with` context manager. "The typecode uses ctypes notation: `'i'` (int), `'d'` (double), `'b'` (byte)... Always use get_lock() and the context manager for atomic increments."
- "`Array` ... A shared memory array for efficiently sharing numerical data between processes without serialization overhead. Access elements with slice notation `arr[:]` or index `arr[0]`. The array is process and thread safe."
- "`Manager` ... Creates a server process that holds Python objects and exposes them to other processes via proxies. More flexible than shared memory but slower." Supports `dict()`, `list()`, `set()`, `Value()`, `Array()`, and synchronization primitives.

## The single fact

Multiprocessing's cost structure — start-up, pickling, and no shared memory — means a pool only wins for CPU-bound work measured in milliseconds with small data; when shared state is needed, `Value`/`Array`/`Manager` are Last Resort shared-memory primitives; the design that scales best is computation from inputs and return of results.

## Source list

1. `codekairo-cost-model.md` — the cost model: process start 10–100 ms, pickling proportional to data, when a pool pays
2. `numpy-overhead.md` — reduce process creation overhead (pools to reuse, forkserver 3.14), reduce communication overhead (shared memory constructs)
3. `pyguides-shared.md` — the shared-memory primitives: `Value`, `Array`, `Manager`, get_lock() on compound updates

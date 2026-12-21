# 077 — Process, Pool and shared-memory costs

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The cost structure of `multiprocessing` is three numbers: starting a process costs 10–100 ms (fork/clone on Linux, spawn on Windows/macOS), passing data requires pickling and that cost scales with the data's size, and results get pickled back to the parent. A process pool pays only when each task is at least milliseconds of CPU work with data small relative to the work — or when the data is loaded inside the worker — and it does not pay for a hundred tiny tasks, for tasks that ship large arguments, or for I/O-bound work. The shared-memory primitives exist on the other end of the spectrum: `multiprocessing.Value` (a single typed value), `multiprocessing.Array` (a typed array for large data), and `multiprocessing.Manager` (a server process holding proxies for a dict or list — slower but general). The state-avoidance design wins long-term: each worker computes from its inputs and returns a result, and the parent aggregates.

<figure class="dg">
<svg viewBox="0 0 480 366" role="img" aria-label="One pool task: the parent pickles the arguments, the worker unpickles them, computes, pickles the result, and the parent unpickles and collects it. Starting the worker costs 10 to 100 ms once."><title>One pool task: the parent pickles the arguments, the worker unpickles them, computes, pickles the result, and the parent unpickles and collects it. Starting the worker costs 10 to 100 ms once.</title><desc>Only the compute step is useful work; every other step is overhead that the task must outweigh.</desc>
<defs><marker id="d101a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="110" y="24" text-anchor="middle">Parent</text>
<text class="h" x="370" y="24" text-anchor="middle">Worker process</text>
<line class="gr" x1="240" y1="36" x2="240" y2="312"/>
<rect class="bxw" x="280" y="38" width="180" height="40" rx="5"/><text class="s" x="370" y="54" text-anchor="middle">start: 10–100 ms</text><text class="s m" x="370" y="70" text-anchor="middle">once per pool worker</text>
<path class="ln dash" d="M370,78 V98" marker-end="url(#d101a)"/>
<rect class="bxw" x="20" y="100" width="180" height="34" rx="5"/><text x="110" y="122" text-anchor="middle">pickle args</text>
<rect class="bxw" x="280" y="100" width="180" height="34" rx="5"/><text x="370" y="122" text-anchor="middle">unpickle args</text>
<path class="ln" d="M200,117 H278" marker-end="url(#d101a)"/><text class="s m" x="240" y="110" text-anchor="middle">bytes</text>
<path class="ln" d="M370,134 V154" marker-end="url(#d101a)"/>
<rect class="bxo" x="280" y="156" width="180" height="40" rx="5"/><text x="370" y="181" text-anchor="middle">compute</text>
<path class="ln" d="M370,196 V216" marker-end="url(#d101a)"/>
<rect class="bxw" x="280" y="218" width="180" height="34" rx="5"/><text x="370" y="240" text-anchor="middle">pickle result</text>
<path class="ln" d="M280,235 H202" marker-end="url(#d101a)"/><text class="s m" x="240" y="228" text-anchor="middle">bytes</text>
<rect class="bxw" x="20" y="218" width="180" height="34" rx="5"/><text x="110" y="240" text-anchor="middle">unpickle result</text>
<path class="ln" d="M110,252 V272" marker-end="url(#d101a)"/>
<rect class="bxo" x="20" y="274" width="180" height="34" rx="5"/><text x="110" y="296" text-anchor="middle">collect, order</text>
<text class="s" x="20" y="336">Pays only if compute ≫ start-up + pickling.</text>
<text class="s m" x="20" y="354">Loses for tiny tasks, big arguments, I/O work.</text>
</svg>
<figcaption>Only the compute step is useful work; every other step is overhead that the task must outweigh.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two processes add 1 to a shared counter at 5. Without a lock both read 5 and both write 6, so one add is lost. With get_lock the second process waits, reads 6 and writes 7."><title>Two processes add 1 to a shared counter at 5. Without a lock both read 5 and both write 6, so one add is lost. With get_lock the second process waits, reads 6 and writes 7.</title><desc>Time runs down. An add is a read then a write; without the lock two processes can read the same old value.</desc>
<text class="h" x="14" y="22">No lock</text>
<text class="h" x="254" y="22">With get_lock()</text>
<line class="gr" x1="240" y1="8" x2="240" y2="222"/>
<text class="s m" x="46" y="44" text-anchor="middle">P1</text><text class="s m" x="120" y="44" text-anchor="middle">P2</text><text class="s m" x="194" y="44" text-anchor="middle">value</text>
<text class="s m" x="286" y="44" text-anchor="middle">P1</text><text class="s m" x="360" y="44" text-anchor="middle">P2</text><text class="s m" x="434" y="44" text-anchor="middle">value</text>
<rect class="bx" x="14" y="54" width="64" height="28" rx="4"/><text class="s" x="46" y="73" text-anchor="middle">read 5</text>
<rect class="bx" x="162" y="54" width="64" height="28" rx="4"/><text class="s mono" x="194" y="73" text-anchor="middle">5</text>
<rect class="bx" x="88" y="88" width="64" height="28" rx="4"/><text class="s" x="120" y="107" text-anchor="middle">read 5</text>
<rect class="bx" x="162" y="88" width="64" height="28" rx="4"/><text class="s mono" x="194" y="107" text-anchor="middle">5</text>
<rect class="bx" x="14" y="122" width="64" height="28" rx="4"/><text class="s" x="46" y="141" text-anchor="middle">write 6</text>
<rect class="bx" x="162" y="122" width="64" height="28" rx="4"/><text class="s mono" x="194" y="141" text-anchor="middle">6</text>
<rect class="bxw" x="88" y="156" width="64" height="28" rx="4"/><text class="s" x="120" y="175" text-anchor="middle">write 6</text>
<rect class="bxw" x="162" y="156" width="64" height="28" rx="4"/><text class="s mono" x="194" y="175" text-anchor="middle">6</text>
<text class="s wa" x="14" y="210">2 adds → 6: one lost</text>
<rect class="bxa" x="254" y="54" width="64" height="28" rx="4"/><text class="s" x="286" y="73" text-anchor="middle">read 5</text>
<rect class="bx dash" x="328" y="54" width="64" height="62" rx="4"/><text class="s m" x="360" y="90" text-anchor="middle">wait</text>
<rect class="bx" x="402" y="54" width="64" height="28" rx="4"/><text class="s mono" x="434" y="73" text-anchor="middle">5</text>
<rect class="bxa" x="254" y="88" width="64" height="28" rx="4"/><text class="s" x="286" y="107" text-anchor="middle">write 6</text>
<rect class="bx" x="402" y="88" width="64" height="28" rx="4"/><text class="s mono" x="434" y="107" text-anchor="middle">6</text>
<rect class="bxa" x="328" y="122" width="64" height="28" rx="4"/><text class="s" x="360" y="141" text-anchor="middle">read 6</text>
<rect class="bx" x="402" y="122" width="64" height="28" rx="4"/><text class="s mono" x="434" y="141" text-anchor="middle">6</text>
<rect class="bxa" x="328" y="156" width="64" height="28" rx="4"/><text class="s" x="360" y="175" text-anchor="middle">write 7</text>
<rect class="bxo" x="402" y="156" width="64" height="28" rx="4"/><text class="s mono" x="434" y="175" text-anchor="middle">7</text>
<text class="s ok" x="254" y="210">2 adds → 7: correct</text>
<text class="s" x="14" y="248">4 processes × 1000 adds = 4000 only with the lock</text>
</svg>
<figcaption>Time runs down. An add is a read then a write; without the lock two processes can read the same old value.</figcaption>
</figure>

- "`Array` ... A shared memory array for efficiently sharing numerical data between processes without serialization overhead. Access elements with slice notation `arr[:]` or index `arr[0]`. The array is process and thread safe."
- "`Manager` ... Creates a server process that holds Python objects and exposes them to other processes via proxies. More flexible than shared memory but slower." Supports `dict()`, `list()`, `set()`, `Value()`, `Array()`, and synchronization primitives.

<figure class="dg">
<svg viewBox="0 0 480 256" role="img" aria-label="Value and Array: both processes map one shared memory block and read it directly, fast but typed values only. Manager: processes hold proxies and send pickled messages to a server process that holds the real dict or list, general but slow."><title>Value and Array: both processes map one shared memory block and read it directly, fast but typed values only. Manager: processes hold proxies and send pickled messages to a server process that holds the real dict or list, general but slow.</title><desc>Value and Array share raw memory; a Manager keeps the object in a separate process and talks to it by messages.</desc>
<defs><marker id="d101b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Value / Array</text>
<text class="h" x="260" y="24">Manager</text>
<line class="gr" x1="240" y1="10" x2="240" y2="246"/>
<rect class="bx" x="20" y="40" width="92" height="44" rx="5"/><text class="s" x="66" y="58" text-anchor="middle">Process A</text><text class="s m" x="66" y="74" text-anchor="middle">maps block</text>
<rect class="bx" x="128" y="40" width="92" height="44" rx="5"/><text class="s" x="174" y="58" text-anchor="middle">Process B</text><text class="s m" x="174" y="74" text-anchor="middle">maps block</text>
<path class="ln" d="M66,86 V118" marker-start="url(#d101b)" marker-end="url(#d101b)"/>
<path class="ln" d="M174,86 V118" marker-start="url(#d101b)" marker-end="url(#d101b)"/>
<rect class="bxo" x="20" y="120" width="200" height="80" rx="5"/><text class="s" x="120" y="138" text-anchor="middle">shared memory</text>
<rect class="bx" x="32" y="146" width="44" height="22"/><text class="s mono" x="54" y="162" text-anchor="middle">0</text>
<rect class="bx" x="92" y="146" width="26" height="22"/><rect class="bx" x="118" y="146" width="26" height="22"/><rect class="bx" x="144" y="146" width="26" height="22"/><rect class="bx" x="170" y="146" width="26" height="22"/>
<text class="s m" x="54" y="188" text-anchor="middle">Value</text><text class="s m" x="144" y="188" text-anchor="middle">Array('d')</text>
<text class="s ok" x="20" y="224">direct access: fast</text>
<text class="s m" x="20" y="242">typed C values only</text>
<rect class="bx" x="260" y="40" width="92" height="44" rx="5"/><text class="s" x="306" y="58" text-anchor="middle">Process A</text><text class="s m" x="306" y="74" text-anchor="middle">holds proxy</text>
<rect class="bx" x="368" y="40" width="92" height="44" rx="5"/><text class="s" x="414" y="58" text-anchor="middle">Process B</text><text class="s m" x="414" y="74" text-anchor="middle">holds proxy</text>
<path class="ln" d="M306,86 V118" marker-start="url(#d101b)" marker-end="url(#d101b)"/>
<path class="ln" d="M414,86 V118" marker-start="url(#d101b)" marker-end="url(#d101b)"/>
<text class="s m" x="360" y="106" text-anchor="middle">pickled</text>
<rect class="bxa" x="260" y="120" width="200" height="80" rx="5"/><text class="s" x="360" y="142" text-anchor="middle">server process</text><text class="s m" x="360" y="162" text-anchor="middle">holds the real</text><text class="s m" x="360" y="180" text-anchor="middle">dict or list</text>
<text class="s ok" x="260" y="224">any Python object</text>
<text class="s wa" x="260" y="242">each access = message: slow</text>
</svg>
<figcaption>Value and Array share raw memory; a Manager keeps the object in a separate process and talks to it by messages.</figcaption>
</figure>

## The single fact

Multiprocessing's cost structure — start-up, pickling, and no shared memory — means a pool only wins for CPU-bound work measured in milliseconds with small data; when shared state is needed, `Value`/`Array`/`Manager` are Last Resort shared-memory primitives; the design that scales best is computation from inputs and return of results.

## Source list

1. `codekairo-cost-model.md` — the cost model: process start 10–100 ms, pickling proportional to data, when a pool pays
2. `numpy-overhead.md` — reduce process creation overhead (pools to reuse, forkserver 3.14), reduce communication overhead (shared memory constructs)
3. `pyguides-shared.md` — the shared-memory primitives: `Value`, `Array`, `Manager`, get_lock() on compound updates

# 076 — Multiprocessing and separate GILs

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Multiprocessing is the only way to achieve true parallelism for pure-Python CPU-bound work, because each process is a new Python virtual machine with its own interpreter, its own GIL, and its own memory space. Two processes can execute Python bytecode genuinely simultaneously on separate cores — "the isolation that makes serialization necessary is the exact same isolation that makes true parallel execution possible." To get there, `multiprocessing` (or `concurrent.futures.ProcessPoolExecutor`) starts workers by `fork`/`clone` on Linux, which copies the parent's address space lazily via copy-on-write, avoiding `execve()` overhead. The cost is real: process start-up (50–500 ms on spawn, ~1 ms on fork), arguments and return values are pickled across the boundary, and there is no shared memory by default. The practical upgrade path is the one-line switch: change `ThreadPoolExecutor` to `ProcessPoolExecutor` — same API, real cores. The guard rails: `if __name__ == '__main__':` on spawn systems, and `functools.partial` / module-level functions for picklable worker objects.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Threads: one process with shared memory and one GIL; T1 runs while T2 waits, so one core is busy. Processes: two processes, each with its own memory and its own GIL, both run at once on two cores and pass pickled data between them."><title>Threads: one process with shared memory and one GIL; T1 runs while T2 waits, so one core is busy. Processes: two processes, each with its own memory and its own GIL, both run at once on two cores and pass pickled data between them.</title><desc>Threads share one memory and one GIL; each process has its own, so both run at once but must pickle data to talk.</desc>
<defs><marker id="d100a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Threads</text>
<rect class="bx" x="20" y="36" width="200" height="150" rx="6"/><text class="s m" x="30" y="54">one process</text>
<rect class="bxa" x="34" y="64" width="172" height="30" rx="4"/><text class="s" x="120" y="84" text-anchor="middle">shared memory</text>
<rect class="bxw" x="34" y="104" width="172" height="26" rx="4"/><text class="s" x="120" y="122" text-anchor="middle">one GIL</text>
<rect class="bxa" x="34" y="142" width="78" height="30" rx="4"/><text class="s" x="73" y="162" text-anchor="middle">T1 runs</text>
<rect class="bx dash" x="128" y="142" width="78" height="30" rx="4"/><text class="s" x="167" y="162" text-anchor="middle">T2 waits</text>
<text class="s wa" x="120" y="208" text-anchor="middle">one core busy at a time</text>
<text class="h" x="260" y="24">Processes</text>
<rect class="bx" x="260" y="36" width="90" height="150" rx="6"/><text class="s m" x="305" y="54" text-anchor="middle">process 1</text>
<rect class="bxa" x="266" y="64" width="78" height="30" rx="4"/><text class="s" x="305" y="84" text-anchor="middle">memory</text>
<rect class="bxo" x="266" y="104" width="78" height="26" rx="4"/><text class="s" x="305" y="122" text-anchor="middle">own GIL</text>
<rect class="bxa" x="266" y="142" width="78" height="30" rx="4"/><text class="s" x="305" y="162" text-anchor="middle">runs</text>
<rect class="bx" x="370" y="36" width="90" height="150" rx="6"/><text class="s m" x="415" y="54" text-anchor="middle">process 2</text>
<rect class="bxa" x="376" y="64" width="78" height="30" rx="4"/><text class="s" x="415" y="84" text-anchor="middle">memory</text>
<rect class="bxo" x="376" y="104" width="78" height="26" rx="4"/><text class="s" x="415" y="122" text-anchor="middle">own GIL</text>
<rect class="bxa" x="376" y="142" width="78" height="30" rx="4"/><text class="s" x="415" y="162" text-anchor="middle">runs</text>
<path class="la" d="M305,190 V204 H415 V190" marker-start="url(#d100a)" marker-end="url(#d100a)"/>
<text class="s ac" x="360" y="222" text-anchor="middle">pickled data</text>
<text class="s ok" x="360" y="248" text-anchor="middle">two cores busy at once</text>
</svg>
<figcaption>Threads share one memory and one GIL; each process has its own, so both run at once but must pickle data to talk.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="The main process calls pool.submit(f, x); f and x are pickled and sent to a worker process, which unpickles them, runs f(x) on its own core, pickles the result and sends the bytes back to future.result() in the main process."><title>The main process calls pool.submit(f, x); f and x are pickled and sent to a worker process, which unpickles them, runs f(x) on its own core, pickles the result and sends the bytes back to future.result() in the main process.</title><desc>Every task and its result cross the process border as pickled bytes; that is the price of real parallel work.</desc>
<defs><marker id="d100b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d100c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="120" y="24" text-anchor="middle">main process</text><text class="s m" x="365" y="24" text-anchor="middle">worker process</text>
<path class="gr dash" d="M244,14 V262"/>
<rect class="bxa" x="20" y="40" width="200" height="32" rx="5"/><text class="s mono" x="120" y="60" text-anchor="middle">pool.submit(f, x)</text>
<path class="la" d="M220,56 H256 V102 H268" marker-end="url(#d100c)"/><text class="s ac" x="262" y="76">pickle f, x</text>
<text class="s m" x="20" y="104">spawn needs the guard:</text>
<text class="s mono" x="20" y="124">if __name__ == '__main__':</text>
<text class="s m" x="20" y="156">f: module-level,</text><text class="s m" x="20" y="172">so it can pickle</text>
<rect class="bx" x="270" y="86" width="190" height="32" rx="5"/><text class="s" x="365" y="106" text-anchor="middle">unpickle f, x</text>
<path class="ln" d="M365,118 V134" marker-end="url(#d100b)"/>
<rect class="bxo" x="270" y="136" width="190" height="32" rx="5"/><text class="s" x="365" y="156" text-anchor="middle">run f(x) on own core</text>
<path class="ln" d="M365,168 V184" marker-end="url(#d100b)"/>
<rect class="bx" x="270" y="186" width="190" height="32" rx="5"/><text class="s" x="365" y="206" text-anchor="middle">pickle result</text>
<path class="la" d="M270,202 H232 V242 H222" marker-end="url(#d100c)"/><text class="s ac" x="250" y="236">bytes</text>
<rect class="bxo" x="20" y="226" width="200" height="32" rx="5"/><text class="s mono" x="120" y="246" text-anchor="middle">future.result()</text>
</svg>
<figcaption>Every task and its result cross the process border as pickled bytes; that is the price of real parallel work.</figcaption>
</figure>

### Source 3: Stack Overflow — each process has its own GIL, fork/clone copy-on-write
**URL:** https://stackoverflow.com/questions/60236745/is-it-true-that-in-multiprocessing-each-process-gets-its-own-gil-in-cpython-h/60238359
**Author:** Stack Overflow

- "Yes, it is true that in multiprocessing module, each process has a separate GIL and there are no caveats to it."
- "When we create a new process, an entire new python virtual machine is launched (which we call the python process) with the stack and the heap memory."
- "GIL is just a piece of code within the python virtual machine which lets the CPython interpreter execute only one line of CPython bytecode (or one instruction) at a time."
- "On Linux, it should be cheaper to spawn new processes through multiprocessing rather than starting a new Python interpreter (from scratch): you fork() the parent process (side note: clone() is actually used these days), the child already has your code and starts with a copy of parents address space... no need to execve() (and all the overhead associated with that). When we say copy of the address space, it actually does not get all copied, but would rather use copy-on-write; so unless you modified it, you do not need to copy it at all."

<figure class="dg">
<svg viewBox="0 0 480 436" role="img" aria-label="After fork the parent and child point at the same four memory pages and nothing is copied. When the child writes page p3, only p3 is copied into a new page p3 prime for the child; p1, p2 and p4 stay shared."><title>After fork the parent and child point at the same four memory pages and nothing is copied. When the child writes page p3, only p3 is copied into a new page p3 prime for the child; p1, p2 and p4 stay shared.</title><desc>Fork lets parent and child share every page until one is written; only that page is then copied.</desc>
<text class="h" x="20" y="22">After fork: pages shared</text>
<rect class="bxa" x="234" y="36" width="120" height="28" rx="4"/><text x="294" y="55" text-anchor="middle">parent</text>
<rect class="bxa" x="234" y="150" width="120" height="28" rx="4"/><text x="294" y="169" text-anchor="middle">child</text>
<path class="ln" d="M294,64 L204,90 M294,64 L264,90 M294,64 L324,90 M294,64 L384,90"/>
<path class="ln dash" d="M294,150 L204,124 M294,150 L264,124 M294,150 L324,124 M294,150 L384,124"/>
<rect class="bx" x="180" y="92" width="48" height="30"/><text x="204" y="112" text-anchor="middle">p1</text>
<rect class="bx" x="240" y="92" width="48" height="30"/><text x="264" y="112" text-anchor="middle">p2</text>
<rect class="bx" x="300" y="92" width="48" height="30"/><text x="324" y="112" text-anchor="middle">p3</text>
<rect class="bx" x="360" y="92" width="48" height="30"/><text x="384" y="112" text-anchor="middle">p4</text>
<text class="s ok" x="20" y="204">4 pages shared, 0 copied, no execve()</text>
<text class="h" x="20" y="242">Child writes p3</text>
<rect class="bxa" x="234" y="256" width="120" height="28" rx="4"/><text x="294" y="275" text-anchor="middle">parent</text>
<rect class="bxa" x="234" y="370" width="120" height="28" rx="4"/><text x="294" y="389" text-anchor="middle">child</text>
<path class="ln" d="M294,284 L204,310 M294,284 L264,310 M294,284 L324,310 M294,284 L384,310"/>
<path class="ln dash" d="M294,370 L204,344 M294,370 L264,344 M294,370 L384,344"/>
<rect class="bx" x="180" y="312" width="48" height="30"/><text x="204" y="332" text-anchor="middle">p1</text>
<rect class="bx" x="240" y="312" width="48" height="30"/><text x="264" y="332" text-anchor="middle">p2</text>
<rect class="bx" x="300" y="312" width="48" height="30"/><text x="324" y="332" text-anchor="middle">p3</text>
<rect class="bx" x="360" y="312" width="48" height="30"/><text x="384" y="332" text-anchor="middle">p4</text>
<path class="lw dash" d="M354,384 H408"/>
<rect class="bxw" x="410" y="369" width="48" height="30"/><text x="434" y="389" text-anchor="middle">p3′</text>
<text class="s wa" x="20" y="424">only p3 is copied, on the write</text>
</svg>
<figcaption>Fork lets parent and child share every page until one is written; only that page is then copied.</figcaption>
</figure>

## The single fact

Multiprocessing gives each worker a new Python VM with its own GIL and memory, which makes true parallelism on multiple cores possible — the same isolation that forces pickling, so the one-line `ThreadPoolExecutor` → `ProcessPoolExecutor` upgrade is a real tradeoff between compute work and serialization cost.

## Source list

1. `smecookbook-gils.md` — the isolation boundary: own interpreter + GIL, why pickling, the one-line switch
2. `pythontutorial-gil.md` — the GIL explained, parallelism table, the one-line upgrade, caveats
3. `stackoverflow-gil-multiprocessing.md` — each process is a new Python VM, fork/clone copy-on-write mechanics

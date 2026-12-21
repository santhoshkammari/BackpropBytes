# 068 — Concurrency vs parallelism

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Concurrency is structuring a program as multiple tasks that can make progress independently; they take turns, so at any instant only one may be running. Parallelism is actually doing more than one thing at the same instant, on more than one CPU core. You can have concurrency without parallelism — one core, tasks taking turns — and parallelism is just one way to implement concurrency. In Python, `threading` and `asyncio` give concurrency on a single processor, while `multiprocessing` gives true parallelism across multiple cores, because each process has its own interpreter. The GIL — a mutex that lets only one thread execute Python bytecode at a time — explains why threads are concurrent but not parallel for CPU-bound work: the GIL is released during I/O, which is why threads are excellent for I/O-bound work and useless for CPU-bound work.

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="Top: one core runs tasks A, B and C in turns, one at a time. Bottom: three cores each run one task at the same instant."><title>Top: one core runs tasks A, B and C in turns, one at a time. Bottom: three cores each run one task at the same instant.</title><desc>With one core the tasks take turns; with three cores they run at the same instant.</desc>
<defs><marker id="d094a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Concurrency: 1 core, tasks take turns</text>
<text class="s" x="20" y="60">core 1</text>
<rect class="bxa" x="80" y="40" width="42" height="30"/><text x="101" y="60" text-anchor="middle">A</text>
<rect class="bxo" x="122" y="40" width="42" height="30"/><text x="143" y="60" text-anchor="middle">B</text>
<rect class="bx" x="164" y="40" width="42" height="30"/><text x="185" y="60" text-anchor="middle">C</text>
<rect class="bxa" x="206" y="40" width="42" height="30"/><text x="227" y="60" text-anchor="middle">A</text>
<rect class="bxo" x="248" y="40" width="42" height="30"/><text x="269" y="60" text-anchor="middle">B</text>
<rect class="bx" x="290" y="40" width="42" height="30"/><text x="311" y="60" text-anchor="middle">C</text>
<rect class="bxa" x="332" y="40" width="42" height="30"/><text x="353" y="60" text-anchor="middle">A</text>
<rect class="bxo" x="374" y="40" width="42" height="30"/><text x="395" y="60" text-anchor="middle">B</text>
<rect class="bx" x="416" y="40" width="42" height="30"/><text x="437" y="60" text-anchor="middle">C</text>
<path class="ln" d="M80,84 H456" marker-end="url(#d094a)"/><text class="s m" x="458" y="102" text-anchor="end">time</text>
<text class="h" x="20" y="134">Parallelism: 3 cores, same instant</text>
<text class="s" x="20" y="164">core 1</text><rect class="bxa" x="80" y="146" width="378" height="26"/><text x="269" y="164" text-anchor="middle">A</text>
<text class="s" x="20" y="198">core 2</text><rect class="bxo" x="80" y="180" width="378" height="26"/><text x="269" y="198" text-anchor="middle">B</text>
<text class="s" x="20" y="232">core 3</text><rect class="bx" x="80" y="214" width="378" height="26"/><text x="269" y="232" text-anchor="middle">C</text>
<path class="ln" d="M80,254 H456" marker-end="url(#d094a)"/><text class="s m" x="458" y="272" text-anchor="end">time</text>
</svg>
<figcaption>With one core the tasks take turns; with three cores they run at the same instant.</figcaption>
</figure>

---

## Deep reads

### Source 1: Real Python — concurrency vs parallelism, the GIL, the module table
**URL:** https://realpython.com/python-concurrency/
**Author:** Real Python

- "Concurrency refers to the ability of a program to manage multiple tasks at once, improving performance and responsiveness. It encompasses different models like threading, asynchronous tasks, and multiprocessing."
- "In Python, threads and asynchronous tasks facilitate concurrency on a single processor, while multiprocessing allows for true parallelism by utilizing multiple CPU cores."
- "A process can be thought of as almost a completely different program... Each process runs in its own Python interpreter. Running on a different core means that they can actually run at the same time."
- Comparison table:
  | Python Module | CPU | Multitasking | Switching Decision |
  |---|---|---|---|
  | `asyncio` | One | Cooperative | The tasks decide when to give up control. |
  | `threading` | One | Preemptive | The operating system decides when to switch tasks. |
  | `multiprocessing` | Many | Preemptive | (Run on multiple cores) |

### Source 2: Agilearn — concurrency is not parallelism, the cooking analogy, the three tools
**URL:** https://agilearn.co.uk/guides/concurrency/learn/01-concurrency-models/
**Author:** Agilearn

- "Concurrency is structuring a program as multiple tasks that can make progress independently. They take turns. At any single instant only one might be running — but because they hand off whenever one is stuck waiting, the whole set finishes sooner. One cook juggling four pans."
- "Parallelism is actually doing more than one thing at the same instant, on more than one CPU core. Four cooks, four pans, four hobs."
- "You can have concurrency without parallelism (one core, tasks taking turns) and parallelism is just one way to implement concurrency."
- "The distinction that drives everything: I/O-bound vs CPU-bound... I/O-bound work spends most of its time waiting... CPU-bound work spends its time computing."
- "CPython has a Global Interpreter Lock (the GIL): a mutex that lets only one thread execute Python bytecode at a time. So Python threads do not run Python code in parallel — even on a 16-core machine, two threads doing pure computation take turns on one core."
- "A thread releases the GIL while it waits on I/O (and inside many C extensions)... that single fact is why threads are excellent for I/O-bound work and useless for CPU-bound work."
- Comparison: threads (concurrency, shared memory, held GIL, I/O-bound), processes (true parallelism, isolated memory, sidestepped GIL, CPU-bound), `async`/`await` (concurrency, one thread, cooperative, held GIL, high-volume I/O).

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="I/O-bound: while thread 1 waits on a socket, thread 2 runs, so the waits overlap. CPU-bound: two threads take turns holding the GIL and their runs never overlap."><title>I/O-bound: while thread 1 waits on a socket, thread 2 runs, so the waits overlap. CPU-bound: two threads take turns holding the GIL and their runs never overlap.</title><desc>Threads drop the GIL while they wait on I/O, so waits overlap; pure computation only takes turns.</desc>
<text class="h" x="20" y="22">I/O-bound: threads overlap waits</text>
<text class="s" x="20" y="52">T1</text>
<rect class="bxa" x="60" y="34" width="60" height="26"/><text class="s" x="90" y="52" text-anchor="middle">run</text>
<rect class="bx dash" x="120" y="34" width="170" height="26"/><text class="s m" x="205" y="52" text-anchor="middle">wait: socket</text>
<rect class="bxa" x="290" y="34" width="50" height="26"/><text class="s" x="315" y="52" text-anchor="middle">run</text>
<text class="s" x="20" y="88">T2</text>
<rect class="bxa" x="120" y="70" width="60" height="26"/><text class="s" x="150" y="88" text-anchor="middle">run</text>
<rect class="bx dash" x="180" y="70" width="170" height="26"/><text class="s m" x="265" y="88" text-anchor="middle">wait: I/O</text>
<rect class="bxa" x="350" y="70" width="50" height="26"/><text class="s" x="375" y="88" text-anchor="middle">run</text>
<text class="s ok" x="20" y="122">GIL free while waiting: one runs, the other waits</text>
<text class="h" x="20" y="156">CPU-bound: threads take turns</text>
<text class="s" x="20" y="186">T1</text>
<rect class="bxa" x="60" y="168" width="70" height="26"/><text class="s" x="95" y="186" text-anchor="middle">run</text>
<rect class="bxw" x="130" y="168" width="70" height="26"/><text class="s" x="165" y="186" text-anchor="middle">wait GIL</text>
<rect class="bxa" x="200" y="168" width="70" height="26"/><text class="s" x="235" y="186" text-anchor="middle">run</text>
<rect class="bxw" x="270" y="168" width="70" height="26"/><text class="s" x="305" y="186" text-anchor="middle">wait GIL</text>
<rect class="bxa" x="340" y="168" width="70" height="26"/><text class="s" x="375" y="186" text-anchor="middle">run</text>
<text class="s" x="20" y="222">T2</text>
<rect class="bxw" x="60" y="204" width="70" height="26"/><text class="s" x="95" y="222" text-anchor="middle">wait GIL</text>
<rect class="bxa" x="130" y="204" width="70" height="26"/><text class="s" x="165" y="222" text-anchor="middle">run</text>
<rect class="bxw" x="200" y="204" width="70" height="26"/><text class="s" x="235" y="222" text-anchor="middle">wait GIL</text>
<rect class="bxa" x="270" y="204" width="70" height="26"/><text class="s" x="305" y="222" text-anchor="middle">run</text>
<rect class="bxw" x="340" y="204" width="70" height="26"/><text class="s" x="375" y="222" text-anchor="middle">wait GIL</text>
<text class="s wa" x="20" y="252">runs never overlap: no speedup</text>
</svg>
<figcaption>Threads drop the GIL while they wait on I/O, so waits overlap; pure computation only takes turns.</figcaption>
</figure>

### Source 3: TestDriven — threading is concurrent but not parallel, the rule of thumb
**URL:** https://testdriven.io/blog/concurrency-parallelism-asyncio/
**Author:** TestDriven.io

- "Python's standard implementation of threading limits threads to only being able to execute one at a time due to something called the Global Interpreter Lock (GIL).... threading in Python is concurrent, but not parallel."
- "Python has a separate `multiprocessing` module not limited by the GIL that spins up separate processes, enabling parallel execution of your code."
- **The rule of thumb:**
  1. "Use multiprocessing when you need to do many heavy calculations and you can split them up."
  2. "Use asyncio or threading when you're performing I/O operations."
  3. "Multiprocessing and asyncio can be used together, but a good rule of thumb is to fork a process before you thread/use asyncio instead of the other way around."

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="The main process forks two worker processes, each on its own core with its own GIL; inside each process asyncio or threads run the I/O tasks."><title>The main process forks two worker processes, each on its own core with its own GIL; inside each process asyncio or threads run the I/O tasks.</title><desc>Fork the processes first, then run asyncio or threads inside each one, not the other way round.</desc>
<defs><marker id="d094b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="170" y="20" width="140" height="32" rx="5"/><text x="240" y="41" text-anchor="middle">main process</text>
<path class="ln" d="M210,52 L142,104" marker-end="url(#d094b)"/><path class="ln" d="M270,52 L338,104" marker-end="url(#d094b)"/>
<text class="s m" x="240" y="86" text-anchor="middle">1. fork</text>
<rect class="bxa" x="30" y="106" width="200" height="124" rx="6"/>
<text class="s" x="130" y="124" text-anchor="middle">process 1</text><text class="s m" x="130" y="140" text-anchor="middle">own core, own GIL</text>
<rect class="bx" x="50" y="150" width="160" height="28" rx="4"/><text class="s" x="130" y="168" text-anchor="middle">asyncio or threads</text>
<rect class="bxo" x="50" y="190" width="48" height="26"/><text class="s" x="74" y="207" text-anchor="middle">I/O</text>
<rect class="bxo" x="106" y="190" width="48" height="26"/><text class="s" x="130" y="207" text-anchor="middle">I/O</text>
<rect class="bxo" x="162" y="190" width="48" height="26"/><text class="s" x="186" y="207" text-anchor="middle">I/O</text>
<rect class="bxa" x="250" y="106" width="200" height="124" rx="6"/>
<text class="s" x="350" y="124" text-anchor="middle">process 2</text><text class="s m" x="350" y="140" text-anchor="middle">own core, own GIL</text>
<rect class="bx" x="270" y="150" width="160" height="28" rx="4"/><text class="s" x="350" y="168" text-anchor="middle">asyncio or threads</text>
<rect class="bxo" x="270" y="190" width="48" height="26"/><text class="s" x="294" y="207" text-anchor="middle">I/O</text>
<rect class="bxo" x="326" y="190" width="48" height="26"/><text class="s" x="350" y="207" text-anchor="middle">I/O</text>
<rect class="bxo" x="382" y="190" width="48" height="26"/><text class="s" x="406" y="207" text-anchor="middle">I/O</text>
<text class="s m" x="240" y="254" text-anchor="middle">2. inside each process: threads or asyncio</text>
</svg>
<figcaption>Fork the processes first, then run asyncio or threads inside each one, not the other way round.</figcaption>
</figure>

## The single fact

Concurrency is the structure (tasks that take turns); parallelism is the simultaneous execution on multiple cores, which only processes provide in Python. The GIL forces threads to take turns on one core, releasing it for I/O — so threads excel at I/O-bound work and multiprocessing is the answer to CPU-bound work.

## Source list

1. `realpython-concurrency.md` — concurrency vs parallelism, the GIL, the module table
2. `agilearn-concurrency.md` — "Concurrency is not parallelism", the cooking analogy, I/O-bound vs CPU-bound, the three tools
3. `testdriven-concurrency.md` — threading is concurrent but not parallel, the rule of thumb
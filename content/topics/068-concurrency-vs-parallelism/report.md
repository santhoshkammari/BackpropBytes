# 068 — Concurrency vs parallelism

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Concurrency is structuring a program as multiple tasks that can make progress independently; they take turns, so at any instant only one may be running. Parallelism is actually doing more than one thing at the same instant, on more than one CPU core. You can have concurrency without parallelism — one core, tasks taking turns — and parallelism is just one way to implement concurrency. In Python, `threading` and `asyncio` give concurrency on a single processor, while `multiprocessing` gives true parallelism across multiple cores, because each process has its own interpreter. The GIL — a mutex that lets only one thread execute Python bytecode at a time — explains why threads are concurrent but not parallel for CPU-bound work: the GIL is released during I/O, which is why threads are excellent for I/O-bound work and useless for CPU-bound work.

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

### Source 3: TestDriven — threading is concurrent but not parallel, the rule of thumb
**URL:** https://testdriven.io/blog/concurrency-parallelism-asyncio/
**Author:** TestDriven.io

- "Python's standard implementation of threading limits threads to only being able to execute one at a time due to something called the Global Interpreter Lock (GIL).... threading in Python is concurrent, but not parallel."
- "Python has a separate `multiprocessing` module not limited by the GIL that spins up separate processes, enabling parallel execution of your code."
- **The rule of thumb:**
  1. "Use multiprocessing when you need to do many heavy calculations and you can split them up."
  2. "Use asyncio or threading when you're performing I/O operations."
  3. "Multiprocessing and asyncio can be used together, but a good rule of thumb is to fork a process before you thread/use asyncio instead of the other way around."

## The single fact

Concurrency is the structure (tasks that take turns); parallelism is the simultaneous execution on multiple cores, which only processes provide in Python. The GIL forces threads to take turns on one core, releasing it for I/O — so threads excel at I/O-bound work and multiprocessing is the answer to CPU-bound work.

## Source list

1. `realpython-concurrency.md` — concurrency vs parallelism, the GIL, the module table
2. `agilearn-concurrency.md` — "Concurrency is not parallelism", the cooking analogy, I/O-bound vs CPU-bound, the three tools
3. `testdriven-concurrency.md` — threading is concurrent but not parallel, the rule of thumb
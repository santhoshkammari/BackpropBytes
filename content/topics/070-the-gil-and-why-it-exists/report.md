# 070 — The GIL and why it exists

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The Global Interpreter Lock is a mutex inside the CPython interpreter that allows only one thread to execute Python bytecode at a time. It exists because CPython's memory management is reference counting: every Python object has a reference count, and two threads incrementing or decrementing the same count at the same time corrupt it, leading to double-free errors or memory leaks. The alternative to the GIL was locking every object operation, so CPython designers chose one global lock instead of many tiny blocks — simplifying memory management, garbage collection, C-extension APIs, and interpreter correctness. Removing the GIL means building a complete new interpreter. The lock can be escaped in three ways: threads release it while waiting on I/O, well-written C extensions release it during computation, and multiprocessing gives each process its own GIL.

---

## Deep reads

### Source 1: TechTrail — the GIL, why it was required
**URL:** https://techtrail.tuhindutta.com/concurrency-in-python
**Author:** TechTrail (Tuhin Dutta)

- "The Global Interpreter Lock (GIL) is a mechanism in CPython that allows only one thread to execute Python bytecode at a time, which limits true parallelism in multithreaded, CPU-bound programs."
- "The GIL ensures: only one thread executes Python bytecode at a time; threads switch at well-defined points; memory state stays consistent."
- "Why GIL is required? 1. Without a GIL, every single object operation would need locks. 2. CPython designers chose one global lock instead of many tiny blocks. 3. This dramatically simplifies: memory management, garbage collection, C-extension APIs, interpreter correctness."
- "Removing the GIL means building a complete new Python interpreter: rewriting memory management, redesigning object model, breaking C extensions, slowing down single-thread code, introducing subtle race bugs."

### Source 2: Idlir's notes — the mutex, reference counting, the early 1990s
**URL:** https://idlirshkurti.github.io/tutorials/concurrency_vs_parallelism.html
**Author:** Idlir Shkurti

- "The GIL is a mutex (a mutual exclusion lock) that protects access to Python objects, preventing multiple threads from executing Python bytecode simultaneously."
- "It was introduced in CPython (the reference Python implementation) in the early 1990s as a pragmatic solution to a hard problem: making memory management thread-safe without the complexity of fine-grained locking on every individual object."
- "For I/O-bound tasks, this was largely fine: threads spent most of their time waiting, not executing bytecode."
- "For CPU-bound tasks, this was a serious limitation: multiple threads on a multi-core machine would not run in parallel."
- "Starting with Python 3.13 (released October 2024), CPython ships an experimental free-threaded build (also called 'no-GIL' mode), enabled via a compile flag. Python 3.14 continues this work, making the free-threaded build more stable and performant."

### Source 3: Agilearn — the GIL in one paragraph, the escape routes
**URL:** https://agilearn.co.uk/guides/concurrency/learn/01-concurrency-models/
**Author:** Agilearn

- "CPython has a Global Interpreter Lock (the GIL): a mutex that lets only one thread execute Python bytecode at a time. So Python threads do not run Python code in parallel — even on a 16-core machine, two threads doing pure computation take turns on one core."
- "A thread releases the GIL while it waits on I/O (and inside many C extensions). So while one thread is blocked on a socket, another thread runs. That single fact is why threads are excellent for I/O-bound work and useless for CPU-bound work."

## The single fact

The GIL is CPython's answer to the hard problem of reference counting: preventing multiple threads from corrupting reference counts simultaneously. It costs parallelism on a single core but simplifies the interpreter, and the escape path is I/O waits, C extensions, and multiprocessing.

## Source list

1. `techtrail-gil.md` — the GIL definition, why required (no per-object locks, global vs many small locks, removal cost)
2. `idlir-gil.md` — the mutex, reference counting, the early 1990s origin, free-threaded build
3. `agilearn-gil.md` — the one-paragraph GIL explanation, I/O and C-extension release
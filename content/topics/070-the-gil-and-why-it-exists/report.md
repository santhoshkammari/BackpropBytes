# 070 — The GIL and why it exists

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The Global Interpreter Lock is a mutex inside the CPython interpreter that allows only one thread to execute Python bytecode at a time. It exists because CPython's memory management is reference counting: every Python object has a reference count, and two threads incrementing or decrementing the same count at the same time corrupt it, leading to double-free errors or memory leaks. The alternative to the GIL was locking every object operation, so CPython designers chose one global lock instead of many tiny blocks — simplifying memory management, garbage collection, C-extension APIs, and interpreter correctness. Removing the GIL means building a complete new interpreter. The lock can be escaped in three ways: threads release it while waiting on I/O, well-written C extensions release it during computation, and multiprocessing gives each process its own GIL.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Reference count starts at 1. Thread A reads 1, thread B reads 1, A writes 2, B writes 2. The count should be 3 but is 2. A lost add makes the count too low and the object is freed early; a lost subtract makes it too high and it leaks."><title>Reference count starts at 1. Thread A reads 1, thread B reads 1, A writes 2, B writes 2. The count should be 3 but is 2. A lost add makes the count too low and the object is freed early; a lost subtract makes it too high and it leaks.</title><desc>Each thread reads the old count before the other writes, so one change is lost; the GIL stops this race.</desc>
<text class="h" x="20" y="24">Two threads add a reference at once</text>
<text class="s m" x="40" y="52" text-anchor="middle">step</text><text class="s m" x="150" y="52" text-anchor="middle">thread A</text><text class="s m" x="290" y="52" text-anchor="middle">thread B</text><text class="s m" x="410" y="52" text-anchor="middle">count</text>
<path class="gr" d="M20,60 H460 M20,88 H460 M20,116 H460 M20,144 H460 M20,172 H460"/>
<text x="40" y="80" text-anchor="middle">1</text><text class="ac" x="150" y="80" text-anchor="middle">read 1</text><text x="410" y="80" text-anchor="middle">1</text>
<text x="40" y="108" text-anchor="middle">2</text><text class="ac" x="290" y="108" text-anchor="middle">read 1</text><text x="410" y="108" text-anchor="middle">1</text>
<text x="40" y="136" text-anchor="middle">3</text><text class="ac" x="150" y="136" text-anchor="middle">write 2</text><text x="410" y="136" text-anchor="middle">2</text>
<text x="40" y="164" text-anchor="middle">4</text><text class="ac" x="290" y="164" text-anchor="middle">write 2</text>
<rect class="bxw" x="390" y="147" width="40" height="23" rx="3"/><text x="410" y="164" text-anchor="middle">2</text>
<text class="wa" x="20" y="196">should be 3, memory says 2</text>
<rect class="bxw" x="20" y="212" width="210" height="58" rx="5"/>
<text x="125" y="234" text-anchor="middle">lost +1 → too low</text><text class="s" x="125" y="256" text-anchor="middle">freed early: double free</text>
<rect class="bxw" x="250" y="212" width="210" height="58" rx="5"/>
<text x="355" y="234" text-anchor="middle">lost −1 → too high</text><text class="s" x="355" y="256" text-anchor="middle">never freed: memory leak</text>
</svg>
<figcaption>Each thread reads the old count before the other writes, so one change is lost; the GIL stops this race.</figcaption>
</figure>

---

## Deep reads

### Source 1: TechTrail — the GIL, why it was required
**URL:** https://techtrail.tuhindutta.com/concurrency-in-python
**Author:** TechTrail (Tuhin Dutta)

- "The Global Interpreter Lock (GIL) is a mechanism in CPython that allows only one thread to execute Python bytecode at a time, which limits true parallelism in multithreaded, CPU-bound programs."
- "The GIL ensures: only one thread executes Python bytecode at a time; threads switch at well-defined points; memory state stays consistent."
- "Why GIL is required? 1. Without a GIL, every single object operation would need locks. 2. CPython designers chose one global lock instead of many tiny blocks. 3. This dramatically simplifies: memory management, garbage collection, C-extension APIs, interpreter correctness."
- "Removing the GIL means building a complete new Python interpreter: rewriting memory management, redesigning object model, breaking C extensions, slowing down single-thread code, introducing subtle race bugs."

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: without a GIL every object carries its own lock, taken on every operation. Right: CPython puts one global lock on the whole interpreter; thread 1 holds it and thread 2 waits."><title>Left: without a GIL every object carries its own lock, taken on every operation. Right: CPython puts one global lock on the whole interpreter; thread 1 holds it and thread 2 waits.</title><desc>Without the GIL every object would need its own lock; CPython guards the whole interpreter with one lock instead.</desc>
<defs><marker id="d095a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d095b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Lock per object</text>
<rect class="bx" x="20" y="44" width="92" height="46" rx="4"/><text class="s" x="66" y="63" text-anchor="middle">obj</text><text class="s wa" x="66" y="81" text-anchor="middle">+ lock</text>
<rect class="bx" x="130" y="44" width="92" height="46" rx="4"/><text class="s" x="176" y="63" text-anchor="middle">obj</text><text class="s wa" x="176" y="81" text-anchor="middle">+ lock</text>
<rect class="bx" x="20" y="104" width="92" height="46" rx="4"/><text class="s" x="66" y="123" text-anchor="middle">obj</text><text class="s wa" x="66" y="141" text-anchor="middle">+ lock</text>
<rect class="bx" x="130" y="104" width="92" height="46" rx="4"/><text class="s" x="176" y="123" text-anchor="middle">obj</text><text class="s wa" x="176" y="141" text-anchor="middle">+ lock</text>
<text class="s wa" x="20" y="176">lock + unlock on every op</text>
<text class="s wa" x="20" y="194">many locks: complex</text>
<text class="h" x="260" y="24">One global lock</text>
<rect class="bxa" x="260" y="40" width="200" height="130" rx="6"/><text class="s" x="360" y="58" text-anchor="middle">interpreter</text>
<rect class="bx" x="272" y="68" width="84" height="30" rx="4"/><text class="s" x="314" y="88" text-anchor="middle">obj</text>
<rect class="bx" x="364" y="68" width="84" height="30" rx="4"/><text class="s" x="406" y="88" text-anchor="middle">obj</text>
<rect class="bx" x="272" y="106" width="84" height="30" rx="4"/><text class="s" x="314" y="126" text-anchor="middle">obj</text>
<rect class="bx" x="364" y="106" width="84" height="30" rx="4"/><text class="s" x="406" y="126" text-anchor="middle">obj</text>
<rect class="bxo" x="330" y="158" width="60" height="24" rx="4"/><text class="s" x="360" y="175" text-anchor="middle">GIL</text>
<rect class="bxo" x="262" y="206" width="88" height="30" rx="4"/><text class="s" x="306" y="226" text-anchor="middle">T1 holds</text>
<rect class="bx dash" x="372" y="206" width="88" height="30" rx="4"/><text class="s" x="416" y="226" text-anchor="middle">T2 waits</text>
<path class="lo" d="M306,206 L340,186" marker-end="url(#d095a)"/>
<path class="lw dash" d="M416,206 L382,186" marker-end="url(#d095b)"/>
</svg>
<figcaption>Without the GIL every object would need its own lock; CPython guards the whole interpreter with one lock instead.</figcaption>
</figure>

### Source 2: Idlir's notes — the mutex, reference counting, the early 1990s
**URL:** https://idlirshkurti.github.io/tutorials/concurrency_vs_parallelism.html
**Author:** Idlir Shkurti

- "The GIL is a mutex (a mutual exclusion lock) that protects access to Python objects, preventing multiple threads from executing Python bytecode simultaneously."
- "It was introduced in CPython (the reference Python implementation) in the early 1990s as a pragmatic solution to a hard problem: making memory management thread-safe without the complexity of fine-grained locking on every individual object."
- "For I/O-bound tasks, this was largely fine: threads spent most of their time waiting, not executing bytecode."
- "For CPU-bound tasks, this was a serious limitation: multiple threads on a multi-core machine would not run in parallel."
- "Starting with Python 3.13 (released October 2024), CPython ships an experimental free-threaded build (also called 'no-GIL' mode), enabled via a compile flag. Python 3.14 continues this work, making the free-threaded build more stable and performant."

<figure class="dg">
<svg viewBox="0 0 520 150" role="img" aria-label="Timeline: the GIL was added to CPython in the early 1990s; Python 3.13, released October 2024, ships an experimental free-threaded build behind a compile flag; Python 3.14 makes that build more stable and faster."><title>Timeline: the GIL was added to CPython in the early 1990s; Python 3.13, released October 2024, ships an experimental free-threaded build behind a compile flag; Python 3.14 makes that build more stable and faster.</title><desc>The GIL dates from the early 1990s; Python 3.13 and 3.14 add an optional build without it.</desc>
<defs><marker id="d095c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M30,64 H498" marker-end="url(#d095c)"/>
<circle class="fa" cx="95" cy="64" r="7"/><circle class="fo" cx="260" cy="64" r="7"/><circle class="fo" cx="420" cy="64" r="7"/>
<text class="ac" x="95" y="46" text-anchor="middle">early 1990s</text>
<text class="ok" x="260" y="46" text-anchor="middle">3.13 (Oct 2024)</text>
<text class="ok" x="420" y="46" text-anchor="middle">3.14</text>
<text class="s" x="95" y="92" text-anchor="middle">GIL added</text><text class="s" x="95" y="110" text-anchor="middle">to CPython</text>
<text class="s" x="260" y="92" text-anchor="middle">free-threaded build</text><text class="s m" x="260" y="110" text-anchor="middle">experimental,</text><text class="s m" x="260" y="128" text-anchor="middle">compile flag</text>
<text class="s" x="420" y="92" text-anchor="middle">free-threaded</text><text class="s m" x="420" y="110" text-anchor="middle">more stable,</text><text class="s m" x="420" y="128" text-anchor="middle">faster</text>
</svg>
<figcaption>The GIL dates from the early 1990s; Python 3.13 and 3.14 add an optional build without it.</figcaption>
</figure>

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
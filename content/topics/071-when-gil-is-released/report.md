# 071 — When GIL is released

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The GIL is released in three ways: around blocking I/O (file reads, network sockets), explicitly in C extensions via `Py_BEGIN_ALLOW_THREADS` / `Py_END_ALLOW_THREADS` for long-running native code, and in numpy for most array operations via `NPY_BEGIN_THREADS`. The practical consequence is that the GIL is often not the bottleneck: I/O, hashing, compressing, and numpy vectorized ops all run in parallel, so the GIL only matters for pure-Python CPU-bound work like computing Fibonacci numbers on multiple threads.

---

## Deep reads

### Source 1: Python C API docs — thread states and the GIL
**URL:** https://docs.python.org/3/c-api/threads.html
**Author:** Python Documentation (CPython C API)

- "Unless on a free-threaded build of CPython, the Python interpreter is generally not thread-safe. In order to support multi-threaded Python programs, there's a global lock, called the global interpreter lock or GIL, that must be held by a thread before accessing Python objects."
- "Additionally, the global interpreter lock is released around blocking I/O operations, such as reading or writing to a file."
- "Most extension code manipulating the thread state has the following simple structure: Save the thread state in a local variable. Do some blocking I/O operation. Restore the thread state from the local variable."
- "This is so common that a pair of macros exists to simplify it: `Py_BEGIN_ALLOW_THREADS` ... `Py_END_ALLOW_THREADS`."
- "By detaching the thread state, the GIL is released, which allows other threads to attach to the interpreter and execute while the current thread performs blocking I/O."
- "Performing blocking I/O is the most common use case for detaching the thread state, but it is also useful to call it over long-running native code that doesn't need access to Python objects or Python's C API. For example, the standard `zlib` and `hashlib` modules detach the thread state when compressing or hashing data."

<figure class="dg">
<svg viewBox="0 0 500 236" role="img" aria-label="Thread 1 runs Python holding the GIL, then Py_BEGIN_ALLOW_THREADS releases it while thread 1 does blocking I/O or zlib compression; thread 2 takes the GIL and runs Python; at Py_END_ALLOW_THREADS thread 1 takes the GIL back."><title>Thread 1 runs Python holding the GIL, then Py_BEGIN_ALLOW_THREADS releases it while thread 1 does blocking I/O or zlib compression; thread 2 takes the GIL and runs Python; at Py_END_ALLOW_THREADS thread 1 takes the GIL back.</title><desc>Between the two macros thread 1 does I/O or compression without the GIL, so thread 2 can run Python.</desc>
<text class="s mono ac" x="180" y="22" text-anchor="middle">Py_BEGIN_ALLOW_THREADS</text>
<text class="s mono ac" x="380" y="42" text-anchor="middle">Py_END_ALLOW_THREADS</text>
<path class="la dash" d="M180,28 V188 M380,48 V188"/>
<text class="s" x="20" y="74">thread 1</text>
<rect class="bxa" x="100" y="56" width="80" height="28"/><text class="s" x="140" y="74" text-anchor="middle">Python</text>
<rect class="bx dash" x="180" y="56" width="200" height="28"/><text class="s m" x="280" y="74" text-anchor="middle">I/O or zlib, no GIL</text>
<rect class="bxa" x="380" y="56" width="100" height="28"/><text class="s" x="430" y="74" text-anchor="middle">Python</text>
<text class="s" x="20" y="116">thread 2</text>
<rect class="bxw" x="100" y="98" width="80" height="28"/><text class="s" x="140" y="116" text-anchor="middle">wait</text>
<rect class="bxa" x="180" y="98" width="200" height="28"/><text class="s" x="280" y="116" text-anchor="middle">runs Python</text>
<rect class="bxw" x="380" y="98" width="100" height="28"/><text class="s" x="430" y="116" text-anchor="middle">wait</text>
<text class="s" x="20" y="158">GIL held</text>
<rect class="bxo" x="100" y="140" width="80" height="28"/><text class="s" x="140" y="158" text-anchor="middle">T1</text>
<rect class="bxo" x="180" y="140" width="200" height="28"/><text class="s" x="280" y="158" text-anchor="middle">T2</text>
<rect class="bxo" x="380" y="140" width="100" height="28"/><text class="s" x="430" y="158" text-anchor="middle">T1</text>
<text class="s m" x="180" y="206" text-anchor="middle">save state,</text><text class="s m" x="180" y="222" text-anchor="middle">release GIL</text>
<text class="s m" x="380" y="206" text-anchor="middle">restore state,</text><text class="s m" x="380" y="222" text-anchor="middle">take GIL back</text>
</svg>
<figcaption>Between the two macros thread 1 does I/O or compression without the GIL, so thread 2 can run Python.</figcaption>
</figure>

### Source 2: SuperFastPython — NumPy vs the GIL
**URL:** https://superfastpython.com/numpy-vs-gil/
**Author:** SuperFastPython

- "You can parallelize numpy tasks with threads in Python because most numpy functions release the global interpreter lock or GIL."
- "Numpy will release the GIL when performing most operations on arrays... including: methods on the ndarray objects, like sum(); operators such as +, -, *, / and more; math functions such as power(), sqrt() and more."
- "The API documentation suggests that generally, all operations on arrays will release the GIL, except those that are operating upon arrays of Python objects."
- "If NPY_ALLOW_THREADS is defined during compilation, then as long as no object arrays are involved, the Python Global Interpreter Lock (GIL) is released prior to calling the loops."
- Warning: "the performance benefit is heavily dependent on how long the GIL is released - if your code is constantly dropping in/out of Python you won't see much of an improvement." Repeated ACQUIRE/RELEASE (e.g. `b = a + c; result = numpy.sqrt(b)`) costs round trips.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="For b = a + c then numpy.sqrt(b), the GIL is released and taken back around each of the two short C loops, four switches in all. One long C loop needs only one release and one take."><title>For b = a + c then numpy.sqrt(b), the GIL is released and taken back around each of the two short C loops, four switches in all. One long C loop needs only one release and one take.</title><desc>Each numpy call releases and retakes the GIL; threads gain most when the C loop runs long.</desc>
<text class="h mono" x="20" y="22">b = a + c; numpy.sqrt(b)</text>
<rect class="bxa" x="20" y="36" width="60" height="32"/><text class="s" x="50" y="56" text-anchor="middle">Py</text>
<rect class="bxw" x="80" y="36" width="6" height="32"/>
<rect class="bxo" x="86" y="36" width="114" height="32"/><text class="s" x="143" y="56" text-anchor="middle">a + c loop</text>
<rect class="bxw" x="200" y="36" width="6" height="32"/>
<rect class="bxa" x="206" y="36" width="50" height="32"/><text class="s" x="231" y="56" text-anchor="middle">Py</text>
<rect class="bxw" x="256" y="36" width="6" height="32"/>
<rect class="bxo" x="262" y="36" width="114" height="32"/><text class="s" x="319" y="56" text-anchor="middle">sqrt loop</text>
<rect class="bxw" x="376" y="36" width="6" height="32"/>
<rect class="bxa" x="382" y="36" width="58" height="32"/><text class="s" x="411" y="56" text-anchor="middle">Py</text>
<text class="s wa" x="83" y="86" text-anchor="middle">rel</text><text class="s wa" x="203" y="86" text-anchor="middle">take</text><text class="s wa" x="259" y="86" text-anchor="middle">rel</text><text class="s wa" x="379" y="86" text-anchor="middle">take</text>
<text class="s wa" x="20" y="108">4 switches for 2 short loops</text>
<text class="h" x="20" y="146">Longer release, fewer switches</text>
<rect class="bxa" x="20" y="160" width="60" height="32"/><text class="s" x="50" y="180" text-anchor="middle">Py</text>
<rect class="bxw" x="80" y="160" width="6" height="32"/>
<rect class="bxo" x="86" y="160" width="290" height="32"/><text class="s" x="231" y="180" text-anchor="middle">one long C loop, no GIL</text>
<rect class="bxw" x="376" y="160" width="6" height="32"/>
<rect class="bxa" x="382" y="160" width="58" height="32"/><text class="s" x="411" y="180" text-anchor="middle">Py</text>
<text class="s wa" x="83" y="210" text-anchor="middle">rel</text><text class="s wa" x="379" y="210" text-anchor="middle">take</text>
<text class="s m" x="20" y="236">Py = Python, holds GIL; loop = C, no GIL</text>
</svg>
<figcaption>Each numpy call releases and retakes the GIL; threads gain most when the C loop runs long.</figcaption>
</figure>

### Source 3: Stack Overflow — the GIL's practical reach
**URL:** https://stackoverflow.com/questions/52507601/whats-the-point-of-multithreading-in-python-if-the-gil-exists
**Author:** Stack Overflow

- "The GIL is only taken when running pure Python code, and in many cases is completely released and not even checked."
- "The GIL does not prevent these operations from running in parallel: IO operations, such as sending & receiving network data or reading/writing to a file. Heavy builtin CPU bound operations, such as hashing or compressing. Some C extension operations, such as numpy calculations."
- "Basically, the GIL won't affect the vast majority of the program runtime."
- "The GIL can be a problem and make threading useless in programs that are CPU intensive while running pure Python code, such as a simple program that calculates Fibonacci sequences on different threads."

<figure class="dg">
<svg viewBox="0 0 500 236" role="img" aria-label="What is the thread running? Pure Python holds the GIL and threads take turns, as in Fibonacci. Blocking I/O, zlib or hashlib, and numpy array ops release the GIL and run in parallel, except numpy object arrays, which keep it."><title>What is the thread running? Pure Python holds the GIL and threads take turns, as in Fibonacci. Blocking I/O, zlib or hashlib, and numpy array ops release the GIL and run in parallel, except numpy object arrays, which keep it.</title><desc>Only pure Python code (and numpy object arrays) holds the GIL; I/O, hashing, compressing and numpy array ops let it go.</desc>
<defs><marker id="d096a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="150" y="14" width="200" height="34" rx="5"/><text x="250" y="36" text-anchor="middle">What runs now?</text>
<path class="ln" d="M250,48 L76,84" marker-end="url(#d096a)"/><path class="ln" d="M250,48 L195,84" marker-end="url(#d096a)"/><path class="ln" d="M250,48 L305,84" marker-end="url(#d096a)"/><path class="ln" d="M250,48 L424,84" marker-end="url(#d096a)"/>
<rect class="bx" x="20" y="86" width="108" height="32" rx="4"/><text class="s" x="74" y="106" text-anchor="middle">pure Python</text>
<rect class="bx" x="140" y="86" width="108" height="32" rx="4"/><text class="s" x="194" y="106" text-anchor="middle">blocking I/O</text>
<rect class="bx" x="260" y="86" width="108" height="32" rx="4"/><text class="s" x="314" y="106" text-anchor="middle">zlib, hashlib</text>
<rect class="bx" x="380" y="86" width="108" height="32" rx="4"/><text class="s" x="434" y="106" text-anchor="middle">numpy op</text>
<path class="ln" d="M74,118 V138 M194,118 V138 M314,118 V138 M434,118 V138"/>
<rect class="bxw" x="20" y="140" width="108" height="30" rx="4"/><text class="s" x="74" y="159" text-anchor="middle">holds GIL</text>
<rect class="bxo" x="140" y="140" width="108" height="30" rx="4"/><text class="s" x="194" y="159" text-anchor="middle">GIL free</text>
<rect class="bxo" x="260" y="140" width="108" height="30" rx="4"/><text class="s" x="314" y="159" text-anchor="middle">GIL free</text>
<rect class="bxo" x="380" y="140" width="108" height="30" rx="4"/><text class="s" x="434" y="159" text-anchor="middle">GIL free</text>
<text class="s wa" x="74" y="192" text-anchor="middle">threads take</text><text class="s wa" x="74" y="208" text-anchor="middle">turns, e.g.</text><text class="s wa" x="74" y="224" text-anchor="middle">Fibonacci</text>
<text class="s ok" x="254" y="192" text-anchor="middle">these run in parallel</text>
<text class="s wa" x="434" y="192" text-anchor="middle">object arrays</text><text class="s wa" x="434" y="208" text-anchor="middle">keep the GIL</text>
</svg>
<figcaption>Only pure Python code (and numpy object arrays) holds the GIL; I/O, hashing, compressing and numpy array ops let it go.</figcaption>
</figure>

## The single fact

The GIL is released around blocking I/O, in long-running C extensions (`Py_BEGIN_ALLOW_THREADS`), and in numpy's array operations — so the GIL only matters for pure-Python CPU-bound work and rarely limits real programs.

## Source list

1. `python-docs-threads.md` — the authoritative C API: released around I/O, `Py_BEGIN_ALLOW_THREADS`/`Py_END_ALLOW_THREADS`, `zlib`/`hashlib`
2. `superfastpython-numpy-gil.md` — numpy releases GIL during most array ops, `NPY_ALLOW_THREADS`, object-array exceptions
3. `stackoverflow-gil-release.md` — the practical catalog: I/O, hashing/compressing, numpy, pure-Python cost
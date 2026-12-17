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

### Source 2: SuperFastPython — NumPy vs the GIL
**URL:** https://superfastpython.com/numpy-vs-gil/
**Author:** SuperFastPython

- "You can parallelize numpy tasks with threads in Python because most numpy functions release the global interpreter lock or GIL."
- "Numpy will release the GIL when performing most operations on arrays... including: methods on the ndarray objects, like sum(); operators such as +, -, *, / and more; math functions such as power(), sqrt() and more."
- "The API documentation suggests that generally, all operations on arrays will release the GIL, except those that are operating upon arrays of Python objects."
- "If NPY_ALLOW_THREADS is defined during compilation, then as long as no object arrays are involved, the Python Global Interpreter Lock (GIL) is released prior to calling the loops."
- Warning: "the performance benefit is heavily dependent on how long the GIL is released - if your code is constantly dropping in/out of Python you won't see much of an improvement." Repeated ACQUIRE/RELEASE (e.g. `b = a + c; result = numpy.sqrt(b)`) costs round trips.

### Source 3: Stack Overflow — the GIL's practical reach
**URL:** https://stackoverflow.com/questions/52507601/whats-the-point-of-multithreading-in-python-if-the-gil-exists
**Author:** Stack Overflow

- "The GIL is only taken when running pure Python code, and in many cases is completely released and not even checked."
- "The GIL does not prevent these operations from running in parallel: IO operations, such as sending & receiving network data or reading/writing to a file. Heavy builtin CPU bound operations, such as hashing or compressing. Some C extension operations, such as numpy calculations."
- "Basically, the GIL won't affect the vast majority of the program runtime."
- "The GIL can be a problem and make threading useless in programs that are CPU intensive while running pure Python code, such as a simple program that calculates Fibonacci sequences on different threads."

## The single fact

The GIL is released around blocking I/O, in long-running C extensions (`Py_BEGIN_ALLOW_THREADS`), and in numpy's array operations — so the GIL only matters for pure-Python CPU-bound work and rarely limits real programs.

## Source list

1. `python-docs-threads.md` — the authoritative C API: released around I/O, `Py_BEGIN_ALLOW_THREADS`/`Py_END_ALLOW_THREADS`, `zlib`/`hashlib`
2. `superfastpython-numpy-gil.md` — numpy releases GIL during most array ops, `NPY_ALLOW_THREADS`, object-array exceptions
3. `stackoverflow-gil-release.md` — the practical catalog: I/O, hashing/compressing, numpy, pure-Python cost
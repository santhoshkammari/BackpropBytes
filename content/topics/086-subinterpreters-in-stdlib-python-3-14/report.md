# 086 — Subinterpreters in stdlib, Python 3.14 (2025) — concurrent.interpreters + InterpreterPoolExecutor, one GIL per interpreter

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

CPython has had multiple interpreters inside one process for over 20 years — but only through the C API. Python 3.14 changed that with PEP 734: the new `concurrent.interpreters` module and `concurrent.futures.InterpreterPoolExecutor` bring subinterpreters to Python code. The crucial property is the per-interpreter GIL (PEP 684): each interpreter has its own GIL, so code in one interpreter runs on one CPU core while code in another interpreter runs unblocked on a different core — true multi-core parallelism, which `threading` could never give under the GIL. Each worker's interpreter is fully isolated from every other one: separate runtime state, separate imports, separate objects — if you import a module in one interpreter it is not automatically imported in another. Data movement therefore happens by pickling (the executor serializes callables, arguments, and return values via `pickle`, and `concurrent.interpreters` queues only move underlying data), or by explicit sharing (e.g. memoryview) — with opt-in, not shared-by-default. The interpreter pool is like `ProcessPoolExecutor` but inside the process, using fewer system resources and operating more efficiently. Limitations remain: starting each interpreter is not optimized, each interpreter uses more memory than necessary, there are a few sharing options, and many extension modules on PyPI are not yet compatible.

## Deep reads

### Source 1: PEP 734 — Multiple Interpreters in the Stdlib
**URL:** https://peps.python.org/pep-0734/
**Author:** Eric Snow

- "The CPython runtime supports running multiple copies of Python in the same process simultaneously and has done so for over 20 years... This is particularly relevant now that CPython has a per-interpreter GIL (PEP 684) and people are more interested in using multiple interpreters."
- "The goal is to make the existing multiple-interpreters feature of CPython more easily accessible to Python code. Without a stdlib module, users are limited to the C API."
- "The module will include a basic mechanism for communicating between interpreters. Without one, multiple interpreters are a much less useful feature."
- "This PEP proposes to add a new module, `interpreters`, to support inspecting, creating, and running code in multiple interpreters in the current process."
- InterpreterPoolExecutor: "It will be a derivative of `ThreadPoolExecutor`, where each worker executes in its own thread, but each with its own subinterpreter." The callables and arguments "will typically be serialized when sent to a worker's interpreter, e.g. with pickle, like how the `ProcessPoolExecutor` works."
- "Any object that can be pickled may be sent through an `interpreters.Queue`. Note that the actual objects aren't sent, but rather their underlying data is sent."
- The Steering Council requires the name change to `concurrent.interpreters`.

### Source 2: What's new in Python 3.14
**URL:** https://docs.python.org/3/whatsnew/3.14.html
**Author:** Python Documentation

- "The CPython runtime supports running multiple copies of Python in the same process simultaneously and has done so for over 20 years. Each of these separate copies is called an 'interpreter'. However, the feature had been available only through the C-API. That limitation is removed in Python 3.14, with the new `concurrent.interpreters` module."
- "There are at least two notable reasons why using multiple interpreters has significant benefits: they support a new (to Python), human-friendly concurrency model; true multi-core parallelism."
- "Regarding multi-core parallelism: as of Python 3.12, interpreters are now sufficiently isolated from one another to be used in parallel (see PEP 684)."
- "Using multiple interpreters is similar in many ways to `multiprocessing`, in that they both provide isolated logical 'processes' that can run in parallel, with no sharing by default. However, when using multiple interpreters, an application will use fewer system resources and will operate more efficiently (since it stays within the same process)."
- Limitations: starting each interpreter, more memory per interpreter, not many sharing options, PyPI extension modules not yet compatible, unfamiliar approach.
- "Also added in 3.14: concurrent.futures.InterpreterPoolExecutor."

### Source 3: conda docs — concurrent.futures.InterpreterPoolExecutor
**URL:** https://docs.conda.io/projects/conda/en/latest/reference/multithreading.html
**Author:** conda documentation

- "The `InterpreterPoolExecutor` class uses a pool of interpreters to execute calls asynchronously. It is a `ThreadPoolExecutor` subclass, which means each worker is running in its own thread. The difference here is that each worker has its own interpreter, and runs each task using that interpreter."
- "The biggest benefit to using interpreters instead of only threads is true multi-core parallelism. Each interpreter has its own Global Interpreter Lock, so code running in one interpreter can run on one CPU core, while code in another interpreter runs unblocked on a different core."
- "The tradeoff is that writing concurrent code for use with multiple interpreters can take extra effort. However, this is because it forces you to be deliberate about how and when interpreters interact, and to be explicit about what data is shared between interpreters."
- "Each worker's interpreter is isolated from all the other interpreters. 'Isolated' means each interpreter has its own runtime state and operates completely independently... If you import a module in one interpreter, it is not automatically imported in any other."
- "The executor serializes the initializer and initargs using `pickle` when sending them to the worker's interpreter."

## The single fact

Subinterpreters (Python 3.14, PEP 734) bring multiple isolated copies of Python, each with its own GIL, into one process — one GIL per interpreter, true multi-core parallelism, full isolation and pickled data movement.

## Source list

1. `pep-734.md` — the PEP: per-interpreter GIL, `interpreters` module, `InterpreterPoolExecutor`, pickle serialization
2. `whatsnew-314.md` — what's new in 3.14: the why and limitations of subinterpreters
3. `conda-docs.md` — the isolation tradeoff, one GIL per interpreter, true multi-core parallelism, pickled calls

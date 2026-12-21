# 086 — Subinterpreters in stdlib, Python 3.14 (2025) — concurrent.interpreters + InterpreterPoolExecutor, one GIL per interpreter

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

CPython has had multiple interpreters inside one process for over 20 years — but only through the C API. Python 3.14 changed that with PEP 734: the new `concurrent.interpreters` module and `concurrent.futures.InterpreterPoolExecutor` bring subinterpreters to Python code. The crucial property is the per-interpreter GIL (PEP 684): each interpreter has its own GIL, so code in one interpreter runs on one CPU core while code in another interpreter runs unblocked on a different core — true multi-core parallelism, which `threading` could never give under the GIL. Each worker's interpreter is fully isolated from every other one: separate runtime state, separate imports, separate objects — if you import a module in one interpreter it is not automatically imported in another. Data movement therefore happens by pickling (the executor serializes callables, arguments, and return values via `pickle`, and `concurrent.interpreters` queues only move underlying data), or by explicit sharing (e.g. memoryview) — with opt-in, not shared-by-default. The interpreter pool is like `ProcessPoolExecutor` but inside the process, using fewer system resources and operating more efficiently. Limitations remain: starting each interpreter is not optimized, each interpreter uses more memory than necessary, there are a few sharing options, and many extension modules on PyPI are not yet compatible.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="With threading, two threads share one GIL and take turns, so only one runs Python at a time. With subinterpreters, each interpreter has its own GIL, so both run at the same time on two cores."><title>With threading, two threads share one GIL and take turns, so only one runs Python at a time. With subinterpreters, each interpreter has its own GIL, so both run at the same time on two cores.</title><desc>Threads take turns on one GIL; each subinterpreter has its own GIL, so two of them use two cores at once.</desc>
<defs><marker id="d108a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">threading: one GIL for all</text>
<text x="20" y="57">thread 1</text>
<rect class="bxa" x="110" y="38" width="70" height="28"/><text class="s" x="145" y="57" text-anchor="middle">runs</text>
<rect class="bx dash" x="180" y="38" width="70" height="28"/><text class="s m" x="215" y="57" text-anchor="middle">waits</text>
<rect class="bxa" x="250" y="38" width="70" height="28"/><text class="s" x="285" y="57" text-anchor="middle">runs</text>
<rect class="bx dash" x="320" y="38" width="70" height="28"/><text class="s m" x="355" y="57" text-anchor="middle">waits</text>
<rect class="bxa" x="390" y="38" width="70" height="28"/><text class="s" x="425" y="57" text-anchor="middle">runs</text>
<text x="20" y="93">thread 2</text>
<rect class="bx dash" x="110" y="74" width="70" height="28"/><text class="s m" x="145" y="93" text-anchor="middle">waits</text>
<rect class="bxa" x="180" y="74" width="70" height="28"/><text class="s" x="215" y="93" text-anchor="middle">runs</text>
<rect class="bx dash" x="250" y="74" width="70" height="28"/><text class="s m" x="285" y="93" text-anchor="middle">waits</text>
<rect class="bxa" x="320" y="74" width="70" height="28"/><text class="s" x="355" y="93" text-anchor="middle">runs</text>
<rect class="bx dash" x="390" y="74" width="70" height="28"/><text class="s m" x="425" y="93" text-anchor="middle">waits</text>
<text class="s wa" x="20" y="126">only one thread runs Python at a time</text>
<text class="h" x="20" y="162">subinterpreters: one GIL each</text>
<text x="20" y="195">interp 1</text>
<rect class="bxo" x="110" y="176" width="350" height="28"/><text class="s" x="285" y="195" text-anchor="middle">own GIL 1, runs on core 1</text>
<text x="20" y="231">interp 2</text>
<rect class="bxo" x="110" y="212" width="350" height="28"/><text class="s" x="285" y="231" text-anchor="middle">own GIL 2, runs on core 2</text>
<text class="s ok" x="20" y="262">both run at the same time</text>
<path class="ln" d="M110,282 H458" marker-end="url(#d108a)"/>
<text class="s m" x="100" y="286" text-anchor="end">time</text>
</svg>
<figcaption>Threads take turns on one GIL; each subinterpreter has its own GIL, so two of them use two cores at once.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="One OS process holds two isolated interpreters. Each has its own GIL, runtime state, objects and imported modules. Data goes from one to the other by pickling into a queue that holds only bytes, then unpickling into a new object."><title>One OS process holds two isolated interpreters. Each has its own GIL, runtime state, objects and imported modules. Data goes from one to the other by pickling into a queue that holds only bytes, then unpickling into a new object.</title><desc>Interpreters share nothing by default: a value crosses only as pickled bytes and becomes a new object on the other side.</desc>
<defs><marker id="d108b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="ln dash" x="10" y="10" width="460" height="310" rx="8"/>
<text class="h" x="24" y="34">one OS process</text>
<rect class="bxa" x="30" y="50" width="195" height="130" rx="6"/>
<text class="h" x="42" y="74">interpreter 1</text>
<text class="s" x="42" y="100">own GIL</text>
<text class="s" x="42" y="120">own runtime state</text>
<text class="s" x="42" y="140">own objects</text>
<text class="s ok" x="42" y="160">imported: json</text>
<rect class="bxa" x="255" y="50" width="195" height="130" rx="6"/>
<text class="h" x="267" y="74">interpreter 2</text>
<text class="s" x="267" y="100">own GIL</text>
<text class="s" x="267" y="120">own runtime state</text>
<text class="s" x="267" y="140">own objects</text>
<text class="s wa" x="267" y="160">json: not imported</text>
<rect class="bx" x="150" y="240" width="180" height="44" rx="6"/>
<text x="240" y="258" text-anchor="middle">Queue</text>
<text class="s m" x="240" y="276" text-anchor="middle">holds bytes only</text>
<path class="la" d="M100,180 V262 H148" marker-end="url(#d108b)"/>
<text class="s ac" x="106" y="220">pickle</text>
<path class="la" d="M330,262 H380 V182" marker-end="url(#d108b)"/>
<text class="s ac" x="386" y="220">unpickle</text>
<text class="s m" x="240" y="306" text-anchor="middle">the object is not sent; its data is copied</text>
</svg>
<figcaption>Interpreters share nothing by default: a value crosses only as pickled bytes and becomes a new object on the other side.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 336" role="img" aria-label="InterpreterPoolExecutor: the main interpreter calls submit, the function and arguments are pickled and sent to a worker that has its own thread and its own interpreter, and the result is pickled back to the future."><title>InterpreterPoolExecutor: the main interpreter calls submit, the function and arguments are pickled and sent to a worker that has its own thread and its own interpreter, and the result is pickled back to the future.</title><desc>Each pool worker is a thread with its own interpreter; the call goes in pickled and the result comes back pickled.</desc>
<defs><marker id="d108c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d108d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">InterpreterPoolExecutor</text>
<rect class="bxa" x="20" y="50" width="150" height="70" rx="6"/>
<text x="95" y="74" text-anchor="middle">main interp</text>
<text class="s mono" x="95" y="98" text-anchor="middle">ex.submit(fn, x)</text>
<path class="ln dash" d="M95,120 V236"/>
<text class="s m" x="101" y="182">waits</text>
<rect class="bxo" x="20" y="240" width="150" height="50" rx="6"/>
<text class="mono" x="95" y="262" text-anchor="middle">fut.result()</text>
<text class="s m" x="95" y="280" text-anchor="middle">gets the value</text>
<rect class="ln dash" x="250" y="40" width="210" height="264" rx="8"/>
<text class="s m" x="262" y="58">pool of workers</text>
<rect class="bxa" x="265" y="68" width="180" height="60" rx="6"/>
<text x="277" y="90">worker 1</text>
<text class="s" x="277" y="112">own thread + interp</text>
<rect class="bx" x="265" y="148" width="180" height="60" rx="6"/>
<text x="277" y="170">worker 2</text>
<text class="s" x="277" y="192">own thread + interp</text>
<rect class="bx" x="265" y="228" width="180" height="60" rx="6"/>
<text x="277" y="250">worker 3</text>
<text class="s" x="277" y="272">own thread + interp</text>
<path class="la" d="M170,82 H263" marker-end="url(#d108c)"/>
<text class="s ac" x="216" y="76" text-anchor="middle">pickle</text>
<text class="s ac" x="216" y="98" text-anchor="middle">fn, x</text>
<path class="lo" d="M265,116 H216 V265 H172" marker-end="url(#d108d)"/>
<text class="s ok" x="210" y="180" text-anchor="end">pickle</text>
<text class="s ok" x="210" y="196" text-anchor="end">result</text>
<text class="s m" x="20" y="326">a ThreadPoolExecutor subclass: one interpreter per worker</text>
</svg>
<figcaption>Each pool worker is a thread with its own interpreter; the call goes in pickled and the result comes back pickled.</figcaption>
</figure>

## The single fact

Subinterpreters (Python 3.14, PEP 734) bring multiple isolated copies of Python, each with its own GIL, into one process — one GIL per interpreter, true multi-core parallelism, full isolation and pickled data movement.

## Source list

1. `pep-734.md` — the PEP: per-interpreter GIL, `interpreters` module, `InterpreterPoolExecutor`, pickle serialization
2. `whatsnew-314.md` — what's new in 3.14: the why and limitations of subinterpreters
3. `conda-docs.md` — the isolation tradeoff, one GIL per interpreter, true multi-core parallelism, pickled calls

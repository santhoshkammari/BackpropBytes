# 039 — Closures — Captured State

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A closure is a function object that carries the environment in which it was created. "Captured state" is the precise story: the inner function captures **the outer function's local variables** into heap-allocated *cell objects* that survive after the outer frame has gone, and reads them via `LOAD_DEREF`. Used for stateful functions, delayed graders, and function factories.

---

## Deep reads

### Source 1: Real Python — conditions for a closure
**URL:** https://realpython.com/python-closure/

- A closure is an inner function returned from the outer function, retaining access to its lexical scope. **Three conditions:** (1) an enclosing function containing an inner function, (2) local variables in the enclosing function, (3) the inner function returned from the enclosing function. If any is missing, it is a nested function, not a closure.
- **Captured variables:** `outer_func(outer_arg)` — `outer_arg`, `local_var`, `another_local_var` "are all attached to the closure when you call `outer_func()`, even if its containing scope is no longer available." The closure is a function with an extended scope.
- To **update** a captured immutable value, Python needs `nonlocal`: `make_counter()` uses `count += 1` and `nonlocal count`.
- **Building stateful functions:** `cumulative_average()` holds `data = []`, so the closure retains state between calls. A closure = the stateful function.

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="During make_counter, the local count lives in a cell on the heap, and the inner counter function&#x27;s __closure__ points at the same cell. After make_counter returns, its frame is gone but the cell survives; two calls to c() change the cell to 2."><title>During make_counter, the local count lives in a cell on the heap, and the inner counter function's __closure__ points at the same cell. After make_counter returns, its frame is gone but the cell survives; two calls to c() change the cell to 2.</title><desc>The captured variable lives in a heap cell, not in the frame, so it outlives make_counter and keeps its value between calls.</desc>
<defs><marker id="d053am0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d053am1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d053am2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="105" y="24" text-anchor="middle">stack</text>
<text class="s m" x="375" y="24" text-anchor="middle">heap</text>
<text class="h" x="20" y="48">1. inside make_counter()</text>
<rect class="bx" x="20" y="60" width="170" height="104" rx="6"/>
<text class="s m" x="105" y="80" text-anchor="middle">make_counter frame</text>
<rect class="bx" x="32" y="90" width="146" height="28" rx="3"/>
<text class="s mono" x="105" y="108.2" text-anchor="middle">count</text>
<rect class="bx" x="32" y="126" width="146" height="28" rx="3"/>
<text class="s mono" x="105" y="144.2" text-anchor="middle">counter</text>
<rect class="bxo" x="300" y="60" width="150" height="40" rx="5"/>
<text class="mono" x="375" y="84.9" text-anchor="middle">cell: 0</text>
<rect class="bxa" x="300" y="124" width="150" height="40" rx="5"/>
<text class="s mono" x="375" y="140.2" text-anchor="middle">counter()</text>
<text class="s mono" x="375" y="156.2" text-anchor="middle">__closure__</text>
<path class="la" d="M178,104 H240 V80 H296" marker-end="url(#d053am1)"/>
<path class="ln" d="M178,140 H296" marker-end="url(#d053am0)"/>
<path class="lo" d="M375,124 V104" marker-end="url(#d053am2)"/>
<text class="h" x="20" y="208">2. after return, then c(); c()</text>
<rect class="bx dash" x="20" y="222" width="170" height="44" rx="6"/>
<text class="s m" x="105" y="248.2" text-anchor="middle">frame is gone</text>
<rect class="bx" x="20" y="284" width="170" height="34" rx="3"/>
<text class="mono" x="105" y="305.9" text-anchor="middle">c</text>
<path class="ln" d="M190,301 H296" marker-end="url(#d053am0)"/>
<rect class="bxa" x="300" y="282" width="150" height="40" rx="5"/>
<text class="s mono" x="375" y="298.2" text-anchor="middle">counter()</text>
<text class="s mono" x="375" y="314.2" text-anchor="middle">__closure__</text>
<rect class="bxo" x="300" y="222" width="150" height="40" rx="5"/>
<text class="mono" x="375" y="246.9" text-anchor="middle">cell: 2</text>
<path class="lo" d="M375,282 V266" marker-end="url(#d053am2)"/>
<text class="s m" x="20" y="342">nonlocal count: count += 1 writes the cell</text>
</svg>
<figcaption>The captured variable lives in a heap cell, not in the frame, so it outlives make_counter and keeps its value between calls.</figcaption>
</figure>

### Source 2: UT Austin CS 373 — parameters, `__closure__`, late binding
**URL:** https://www.cs.utexas.edu/~fares/cs373summer26/tutorials/closures.pdf

- `outer_func(msg)` with `message = msg` as the **closure variable**; `inner_func` still reads it after `outer_func()` returns. `hi_fun = outer_func('Hi')`, `hello_fun = outer_func('Hello')` — separate closures, each remembering its own message.
- CPython wires up a **closure cell** for every free variable. `python` closures capture **variable references, not values at creation time** — the late-binding pitfall. `add_ers` in a loop all reference the same `i`; the fix is the extra-argument default value `(lambda x, b=i)` — early binding.
- Use cases: caches, unit conversion, **delayed gradients**, and stateful business functions.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Three lambdas made in a loop over i in range(3) all point at one shared cell, which holds 2 after the loop, so each returns 10 + 2 = 12. With a default b=i, each lambda stores its own value 0, 1, 2 at creation, so they return 10, 11, 12."><title>Three lambdas made in a loop over i in range(3) all point at one shared cell, which holds 2 after the loop, so each returns 10 + 2 = 12. With a default b=i, each lambda stores its own value 0, 1, 2 at creation, so they return 10, 11, 12.</title><desc>Late binding: the lambdas share one cell and read it at call time; a default argument copies the value at creation time.</desc>
<defs><marker id="d053bm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d053bm1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d053bm2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">lambda x: x + i   (late binding)</text>
<rect class="bxw" x="20" y="40" width="140" height="34" rx="5"/>
<text class="s mono" x="90" y="61.2" text-anchor="middle">adders[0]</text>
<path class="lw" d="M90,74 L220,116" marker-end="url(#d053bm1)"/>
<rect class="bxw" x="170" y="40" width="140" height="34" rx="5"/>
<text class="s mono" x="240" y="61.2" text-anchor="middle">adders[1]</text>
<path class="lw" d="M240,74 L232,116" marker-end="url(#d053bm1)"/>
<rect class="bxw" x="320" y="40" width="140" height="34" rx="5"/>
<text class="s mono" x="390" y="61.2" text-anchor="middle">adders[2]</text>
<path class="lw" d="M390,74 L244,116" marker-end="url(#d053bm1)"/>
<rect class="bxw" x="170" y="118" width="140" height="34" rx="5"/>
<text class="mono" x="240" y="139.9" text-anchor="middle">cell: i = 2</text>
<text class="s wa" x="240" y="176" text-anchor="middle">each adders[k](10) → 12</text>
<text class="h" x="20" y="210">lambda x, b=i: x + b   (early binding)</text>
<rect class="bxo" x="20" y="226" width="140" height="48" rx="5"/>
<text class="s mono" x="90" y="246.2" text-anchor="middle">adders[0]</text>
<text class="s mono" x="90" y="262.2" text-anchor="middle">default b = 0</text>
<text class="s ok mono" x="90" y="296" text-anchor="middle">(10) → 10</text>
<rect class="bxo" x="170" y="226" width="140" height="48" rx="5"/>
<text class="s mono" x="240" y="246.2" text-anchor="middle">adders[1]</text>
<text class="s mono" x="240" y="262.2" text-anchor="middle">default b = 1</text>
<text class="s ok mono" x="240" y="296" text-anchor="middle">(10) → 11</text>
<rect class="bxo" x="320" y="226" width="140" height="48" rx="5"/>
<text class="s mono" x="390" y="246.2" text-anchor="middle">adders[2]</text>
<text class="s mono" x="390" y="262.2" text-anchor="middle">default b = 2</text>
<text class="s ok mono" x="390" y="296" text-anchor="middle">(10) → 12</text>
<text class="s m" x="20" y="322">for i in range(3) inside make_adders()</text>
</svg>
<figcaption>Late binding: the lambdas share one cell and read it at call time; a default argument copies the value at creation time.</figcaption>
</figure>

### Source 3: EngineersOfAI — CPython cell objects and bytecode
**URL:** https://engineersofai.com/docs/python/python-intermediate/functional-programming/closures-deep-dive

- CPython implements closures with **cell objects** — thin wrappers on the heap that hold a single reference. The outer function and the inner function share the same cell object.
- Bytecode evidence: `LOAD_CLOSURE`, `BUILD_TUPLE`, `MAKE_CLOSURE` build the closure; reading a free variable uses `LOAD_DEREF` (load from closure cell) vs `LOAD_FAST` (local frame) vs `LOAD_GLOBAL`.
- `__closure__` is a tuple of cell objects, one per free variable, in the same order as `__code__.co_freevars`. No free variables → `__closure__` = `None`.
- `inspect.getclosurevars(func)` returns `(nonlocals, globals, builtins, unbound)` mapping referenced names to their current values.
- Compile-time classification: an assignment in a function marks the name as local for the entire function — the `UnboundLocalError` trap.
- **Memory: "a closure holds a reference to its cell objects. As long as the closure object is reachable, the cells (and the values inside them) remain alive — even if the outer function's frame is long gone."** This is a possible source of memory leaks in long-running servers.

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="hi_fun and hello_fun share one code object whose co_freevars is (&#x27;message&#x27;,). Each function has its own __closure__ tuple; slot 0 holds a cell: &#x27;Hi&#x27; for hi_fun and &#x27;Hello&#x27; for hello_fun. LOAD_DEREF 0 reads that cell at call time."><title>hi_fun and hello_fun share one code object whose co_freevars is ('message',). Each function has its own __closure__ tuple; slot 0 holds a cell: 'Hi' for hi_fun and 'Hello' for hello_fun. LOAD_DEREF 0 reads that cell at call time.</title><desc>The code object holds the free variable names; each closure holds its own cells in the same order, read by LOAD_DEREF at call time.</desc>
<defs><marker id="d053cm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d053cm1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="120" y="20" width="240" height="58" rx="5"/>
<text class="s mono" x="240" y="45.2" text-anchor="middle">inner_func code</text>
<text class="s mono" x="240" y="61.2" text-anchor="middle">co_freevars ('message',)</text>
<rect class="bxa" x="20" y="120" width="200" height="58" rx="5"/>
<text class="s mono" x="120" y="145.2" text-anchor="middle">hi_fun</text>
<text class="s mono" x="120" y="161.2" text-anchor="middle">__closure__ = (cell,)</text>
<path class="ln" d="M120,118 L170,82" marker-end="url(#d053cm0)"/>
<text class="s m" x="132" y="98" text-anchor="end">__code__</text>
<path class="la" d="M120,178 V214" marker-end="url(#d053cm1)"/>
<rect class="bxo" x="50" y="216" width="140" height="40" rx="5"/>
<text class="mono" x="120" y="240.9" text-anchor="middle">cell: 'Hi'</text>
<rect class="bxa" x="260" y="120" width="200" height="58" rx="5"/>
<text class="s mono" x="360" y="145.2" text-anchor="middle">hello_fun</text>
<text class="s mono" x="360" y="161.2" text-anchor="middle">__closure__ = (cell,)</text>
<path class="ln" d="M360,118 L310,82" marker-end="url(#d053cm0)"/>
<text class="s m" x="348" y="98">__code__</text>
<path class="la" d="M360,178 V214" marker-end="url(#d053cm1)"/>
<rect class="bxo" x="290" y="216" width="140" height="40" rx="5"/>
<text class="mono" x="360" y="240.9" text-anchor="middle">cell: 'Hello'</text>
<text class="s ac" x="240" y="278" text-anchor="middle">LOAD_DEREF 0 reads __closure__[0]</text>
<text class="s" x="240" y="296" text-anchor="middle">one code object, two separate cells</text>
</svg>
<figcaption>The code object holds the free variable names; each closure holds its own cells in the same order, read by LOAD_DEREF at call time.</figcaption>
</figure>

## The single fact

Captured state is literally a cell object: `inner.__closure__[0].cell_contents` gives the value, `__code__.co_freevars` gives the names, and `LOAD_DEREF` fetches the value at call time. The outer frame's locals are promoted to cells on the heap so they survive beyond the outer function's return.

## Source list

1. `realpython-closure.md` — the three conditions for a closure, captured variables, `nonlocal`, stateful functions
2. `late-binding-and-stateful-closures.md` — parameters as closure variables, `__closure__`, late-binding pitfall and fix, use cases
3. `cpython-cells-load-deref.md` — cell objects, `LOAD_DEREF`, `co_freevars`, `inspect.getclosurevars`, compile-time classification, memory implications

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

### Source 2: UT Austin CS 373 — parameters, `__closure__`, late binding
**URL:** https://www.cs.utexas.edu/~fares/cs373summer26/tutorials/closures.pdf

- `outer_func(msg)` with `message = msg` as the **closure variable**; `inner_func` still reads it after `outer_func()` returns. `hi_fun = outer_func('Hi')`, `hello_fun = outer_func('Hello')` — separate closures, each remembering its own message.
- CPython wires up a **closure cell** for every free variable. `python` closures capture **variable references, not values at creation time** — the late-binding pitfall. `add_ers` in a loop all reference the same `i`; the fix is the extra-argument default value `(lambda x, b=i)` — early binding.
- Use cases: caches, unit conversion, **delayed gradients**, and stateful business functions.

### Source 3: EngineersOfAI — CPython cell objects and bytecode
**URL:** https://engineersofai.com/docs/python/python-intermediate/functional-programming/closures-deep-dive

- CPython implements closures with **cell objects** — thin wrappers on the heap that hold a single reference. The outer function and the inner function share the same cell object.
- Bytecode evidence: `LOAD_CLOSURE`, `BUILD_TUPLE`, `MAKE_CLOSURE` build the closure; reading a free variable uses `LOAD_DEREF` (load from closure cell) vs `LOAD_FAST` (local frame) vs `LOAD_GLOBAL`.
- `__closure__` is a tuple of cell objects, one per free variable, in the same order as `__code__.co_freevars`. No free variables → `__closure__` = `None`.
- `inspect.getclosurevars(func)` returns `(nonlocals, globals, builtins, unbound)` mapping referenced names to their current values.
- Compile-time classification: an assignment in a function marks the name as local for the entire function — the `UnboundLocalError` trap.
- **Memory: "a closure holds a reference to its cell objects. As long as the closure object is reachable, the cells (and the values inside them) remain alive — even if the outer function's frame is long gone."** This is a possible source of memory leaks in long-running servers.

## The single fact

Captured state is literally a cell object: `inner.__closure__[0].cell_contents` gives the value, `__code__.co_freevars` gives the names, and `LOAD_DEREF` fetches the value at call time. The outer frame's locals are promoted to cells on the heap so they survive beyond the outer function's return.

## Source list

1. `realpython-closure.md` — the three conditions for a closure, captured variables, `nonlocal`, stateful functions
2. `late-binding-and-stateful-closures.md` — parameters as closure variables, `__closure__`, late-binding pitfall and fix, use cases
3. `cpython-cells-load-deref.md` — cell objects, `LOAD_DEREF`, `co_freevars`, `inspect.getclosurevars`, compile-time classification, memory implications

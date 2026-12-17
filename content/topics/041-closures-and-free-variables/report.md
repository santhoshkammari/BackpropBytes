# 041 — Closures and free variables

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A **free variable** is a name used in a function but defined in an enclosing scope. A **closure** is a function plus the cells it captures: the compiler allocates a *cell* for every name referenced in the inner function, and the closure holds a reference to the cell, **not a value at creation time**.

---

## Deep reads

### Source 1: Deep Engineering — closures capture a cell, not a value
**URL:** https://impldev.com/en/interview/python/closures-and-scope

- A closure captures a **cell**, not a value. Both sides reach the variable through the cell.
- The compiler decides this; the decision shows up in two fields of the code object: `outer.__code__.co_cellvars` = ('x',) (the cell is created here), `outer().__code__.co_freevars` = ('x',) (read here).
- `co_freevars` holds exactly the free variables referenced. A function with no such names has no closure at all, and `__closure__` is **`None`** — not an empty tuple.
- The value lives inside the cell and is taken from there: `inner = outer()`; `inner.__closure__[0].cell_contents` → 1.
- The important boundary: a closure holds only the names in `co_freevars`. A local the nested function never mentions dies with the call.
- Free variable resolution at runtime, not at compile time: `i = 10; def f(): print(i); i = 42; f()` → 42.
- `inspect.getclosurevars(func)` buckets: `nonlocals`, `globals`, `builtins`, `unbound`. `getclosurevars(partial)` → `TypeError: functools.partial(...) is not a Python function`. `__defaults__` and `.args` are the other snapshot mechanisms.

### Source 2: CPython inspect docs — `ClosureVars` buckets
**URL:** https://docs.python.org/3/library/inspect.html

- `inspect.getclosurevars(func)` returns `ClosureVars(nonlocals, globals, builtins, unbound)` — mapping of external name references in a Python function or method `func` to their current values.
- `nonlocals` maps referenced names to lexical closure variables.
- `globals` to the function's module globals. `builtins` to the builtins visible from the function body. `unbound` is the set of names referenced in the function that could not be resolved at all given the current module globals and builtins.
- `TypeError` is raised if `func` is not a Python function or method.

### Source 3: Python Tutorial — the double-hop through a cell
**URL:** https://www.pythontutorial.net/advanced-python/python-closures/

- A closure is a function plus an extended scope containing free variables.
- Python creates an intermediary object called a `cell` to share the variable between two scopes. `fn.__closure__` returns a tuple of cells.
- The value is accessed via `cell.cell_contents` — the "double-hop": `cell → value` in the closure.
- `fn.__code__.co_freevars` returns the free variable name tuple, e.g. `('greeting',)`.

## The single fact

The closure contract is: **the inner function captures a cell**. The compiler emits `co_cellvars` for the outer function (where the cell is created) and `co_freevars` for the inner function (where it is read). The value is reached via `__closure__[i].cell_contents`, and the modern tool is `inspect.getclosurevars` with its four buckets.

## Source list

1. `impldev-closure-cell-vs-value.md` — the cell-vs-value contract, `co_cellvars`/`co_freevars`, `getclosurevars` boundaries
2. `inspect-getclosurevars.md` — `ClosureVars` buckets: nonlocals, globals, builtins, unbound
3. `pythontutorial-cells.md` — the double-hop through a cell, `co_freevars`, `__closure__` tuple of cells

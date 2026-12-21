# 041 — Closures and free variables

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A **free variable** is a name used in a function but defined in an enclosing scope. A **closure** is a function plus the cells it captures: the compiler allocates a *cell* for every name referenced in the inner function, and the closure holds a reference to the cell, **not a value at creation time**.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="The outer frame's name x and the inner function's __closure__[0] both point to one cell object, whose cell_contents is 1. outer's code lists x in co_cellvars, inner's code lists x in co_freevars."><title>The outer frame's name x and the inner function's __closure__[0] both point to one cell object, whose cell_contents is 1. outer's code lists x in co_cellvars, inner's code lists x in co_freevars.</title><desc>The closure does not copy the value 1; both sides hold a pointer to the same cell, and the value lives inside it.</desc>
<defs><marker id="d056a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Both functions reach x through one cell</text>
<rect class="bx" x="20" y="40" width="190" height="86" rx="5"/>
<text class="s m" x="30" y="60">outer() frame</text>
<rect class="bx" x="36" y="74" width="60" height="36"/><text class="mono" x="66" y="97" text-anchor="middle">x</text>
<rect class="bx" x="270" y="40" width="190" height="86" rx="5"/>
<text class="s m" x="280" y="60">inner function</text>
<rect class="bx" x="286" y="74" width="150" height="36"/><text class="mono s" x="361" y="97" text-anchor="middle">__closure__[0]</text>
<rect class="bxa" x="160" y="166" width="160" height="56" rx="6"/>
<text class="h" x="240" y="188" text-anchor="middle">cell</text>
<text class="mono s" x="240" y="208" text-anchor="middle">cell_contents: 1</text>
<path class="la" d="M66,110 L176,164" marker-end="url(#d056a)"/>
<path class="la" d="M361,110 L304,164" marker-end="url(#d056a)"/>
<text class="mono s" x="20" y="254">outer.__code__.co_cellvars = ('x',)</text>
<text class="s m" x="284" y="254">cell made here</text>
<text class="mono s" x="20" y="276">inner.__code__.co_freevars = ('x',)</text>
<text class="s m" x="284" y="276">cell read here</text>
</svg>
<figcaption>The closure does not copy the value 1; both sides hold a pointer to the same cell, and the value lives inside it.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="outer sets x to 1, defines inner, sets x to 2, and returns inner. While outer runs, its frame holds x as a cell and y as 99. After it returns, the frame and y are gone, but the cell with 2 lives on, so inner() returns 2."><title>outer sets x to 1, defines inner, sets x to 2, and returns inner. While outer runs, its frame holds x as a cell and y as 99. After it returns, the frame and y are gone, but the cell with 2 lives on, so inner() returns 2.</title><desc>inner holds the cell, so it sees x = 2 set after it was made; y, which inner never names, dies with the call.</desc>
<defs><marker id="d056b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The closure keeps the cell, not the frame</text>
<rect class="bx" x="20" y="34" width="230" height="120" rx="5"/>
<text class="mono s" x="30" y="54">def outer():</text>
<text class="mono s" x="58.8" y="72">x = 1</text>
<text class="mono s" x="58.8" y="90">y = 99</text>
<text class="mono s" x="58.8" y="108">def inner(): return x</text>
<text class="mono s" x="58.8" y="126">x = 2</text>
<text class="mono s" x="58.8" y="144">return inner</text>
<text class="mono s" x="280" y="72">inner = outer()</text>
<text class="mono s" x="280" y="100">inner()</text>
<text class="ok" x="280" y="126">→ 2, not 1</text>
<text class="s m" x="20" y="180">while outer runs</text>
<rect class="bx" x="30" y="190" width="110" height="66" rx="5"/>
<text class="mono s" x="44" y="216">x</text>
<text class="mono s" x="44" y="242">y = 99</text>
<path class="la" d="M58,212 H156" marker-end="url(#d056b)"/>
<rect class="bxa" x="160" y="194" width="60" height="36" rx="4"/><text class="mono s" x="190" y="217" text-anchor="middle">1 → 2</text>
<rect class="bx" x="30" y="270" width="110" height="36" rx="5"/><text class="mono s" x="85" y="293" text-anchor="middle">inner</text>
<path class="la" d="M140,288 H190 V232" marker-end="url(#d056b)"/>
<path class="gr" d="M240,170 V310"/>
<text class="s m" x="260" y="180">after outer returns</text>
<rect class="bxw dash" x="260" y="190" width="110" height="66" rx="5"/>
<text class="s wa" x="315" y="216" text-anchor="middle">frame freed</text>
<text class="s wa" x="315" y="242" text-anchor="middle">y = 99 gone</text>
<rect class="bxa" x="392" y="194" width="60" height="36" rx="4"/><text class="mono s" x="422" y="217" text-anchor="middle">2</text>
<rect class="bx" x="260" y="270" width="110" height="36" rx="5"/><text class="mono s" x="315" y="293" text-anchor="middle">inner</text>
<path class="la" d="M370,288 H422 V232" marker-end="url(#d056b)"/>
</svg>
<figcaption>inner holds the cell, so it sees x = 2 set after it was made; y, which inner never names, dies with the call.</figcaption>
</figure>

### Source 2: CPython inspect docs — `ClosureVars` buckets
**URL:** https://docs.python.org/3/library/inspect.html

- `inspect.getclosurevars(func)` returns `ClosureVars(nonlocals, globals, builtins, unbound)` — mapping of external name references in a Python function or method `func` to their current values.
- `nonlocals` maps referenced names to lexical closure variables.
- `globals` to the function's module globals. `builtins` to the builtins visible from the function body. `unbound` is the set of names referenced in the function that could not be resolved at all given the current module globals and builtins.
- `TypeError` is raised if `func` is not a Python function or method.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="inspect.getclosurevars sorts each outside name used in f into a bucket: n goes to nonlocals with value 1, z to globals with value 5, len to builtins, and missing to unbound."><title>inspect.getclosurevars sorts each outside name used in f into a bucket: n goes to nonlocals with value 1, z to globals with value 5, len to builtins, and missing to unbound.</title><desc>Each outside name used in f lands in one of the four ClosureVars buckets; a name found nowhere goes to unbound.</desc>
<defs><marker id="d056c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono s" x="20" y="22">inspect.getclosurevars(mk()) sorts names</text>
<rect class="bx" x="20" y="34" width="440" height="96" rx="5"/>
<text class="mono s" x="30" y="54">z = 5</text>
<text class="mono s" x="30" y="72">def mk():</text>
<text class="mono s" x="58.8" y="88">n = 1</text>
<text class="mono s" x="58.8" y="104">def f():</text>
<text class="mono s" x="87.6" y="120">return n + z + len('a') + missing</text>
<path class="ln" d="M142,128 L74,176" marker-end="url(#d056c)"/>
<path class="ln" d="M171,128 L184,176" marker-end="url(#d056c)"/>
<path class="ln" d="M207,128 L294,176" marker-end="url(#d056c)"/>
<path class="ln" d="M300,128 L404,176" marker-end="url(#d056c)"/>
<rect class="bxa" x="20" y="180" width="104" height="52" rx="5"/><text class="s" x="72" y="200" text-anchor="middle">nonlocals</text><text class="mono s" x="72" y="220" text-anchor="middle">{'n': 1}</text>
<rect class="bx" x="132" y="180" width="104" height="52" rx="5"/><text class="s" x="184" y="200" text-anchor="middle">globals</text><text class="mono s" x="184" y="220" text-anchor="middle">{'z': 5}</text>
<rect class="bx" x="244" y="180" width="104" height="52" rx="5"/><text class="s" x="296" y="200" text-anchor="middle">builtins</text><text class="mono s" x="296" y="220" text-anchor="middle">{'len': …}</text>
<rect class="bxw" x="356" y="180" width="104" height="52" rx="5"/><text class="s" x="408" y="200" text-anchor="middle">unbound</text><text class="mono s" x="408" y="220" text-anchor="middle">{'missing'}</text>
</svg>
<figcaption>Each outside name used in f lands in one of the four ClosureVars buckets; a name found nowhere goes to unbound.</figcaption>
</figure>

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

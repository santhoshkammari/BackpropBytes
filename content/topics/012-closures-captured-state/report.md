# 012 — Closures: Captured State

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A closure is a function object with a backpack: a tuple of **cell objects** holding the state of an enclosing function, often long after it has returned. The state is not copied into the function and it is not an attribute of it. The compiler turns an outer local into a *cell*, the inner function's `__closure__` points at that cell, and every read or write goes through it with `LOAD_DEREF` / `STORE_DEREF`. The frame dies at return; the cells live as long as some closure holds them.

That single design explains the good and the bad: stateful functions without a class, shared state between sibling closures, late-binding surprises in loops, and callbacks that quietly keep a dataset alive.

## How it works inside

### 1. The compiler splits one name into two roles

The symbol-table pass decides, once per code object, where each name lives. A name that is assigned in an outer function and used in a nested one becomes a **cell variable** of the outer code (`co_cellvars`) and a **free variable** of the inner code (`co_freevars`). The inner function does not get a copy; it gets an index into its closure tuple. The closure tuple is built in exactly `co_freevars` order, so `__closure__[i]` always matches `co_freevars[i]` (PEP 227; Python reference, "Naming and binding").

Class bodies are skipped when resolving free variables: a method nested in a class inside a function sees the function's scope, never the class attributes as bare names. `nonlocal` is the explicit declaration that a name is free and writable.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="The compiler reads make_counter, where count is assigned and used by the nested step. It records count in make_counter's co_cellvars and in step's co_freevars, so one variable becomes two indexes into one shared cell.">
<defs><marker id="p012a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One name, two code-object roles</text>
<rect class="bx" x="20" y="44" width="190" height="132" rx="6"/>
<text class="mono s" x="30" y="66">def make_counter():</text>
<text class="mono s" x="30" y="84">    count = 0</text>
<text class="mono s" x="30" y="102">    def step():</text>
<text class="mono s" x="30" y="120">        nonlocal count</text>
<text class="mono s" x="30" y="138">        count += 1</text>
<text class="mono s" x="30" y="156">    return step</text>
<rect class="bxa" x="240" y="60" width="200" height="48" rx="6"/>
<text x="340" y="80" text-anchor="middle">compiler</text>
<text class="s m" x="340" y="96" text-anchor="middle">symbol table pass</text>
<path class="ln" d="M210,100 H238" marker-end="url(#p012a)"/>
<path class="ln" d="M340,108 V148" marker-end="url(#p012a)"/>
<path class="ln" d="M240,84 H215 V268 H238" marker-end="url(#p012a)"/>
<rect class="bxo" x="240" y="150" width="220" height="56" rx="6"/>
<text class="s mono" x="250" y="172">make_counter.__code__</text>
<text class="mono" x="250" y="192">co_cellvars = ('count',)</text>
<rect class="bxo" x="240" y="240" width="220" height="56" rx="6"/>
<text class="s mono" x="250" y="262">step.__code__</text>
<text class="mono" x="250" y="282">co_freevars = ('count',)</text>
<text class="s m" x="20" y="258">assigned outside,</text>
<text class="s m" x="20" y="276">read inside:</text>
<text class="s ac" x="20" y="294">one cell, two indexes</text>
</svg>
<figcaption>The outer code owns the cell, the inner code owns an index into its closure; the compiler records both lists on the code objects.</figcaption>
</figure>

### 2. Cells are created per call, and closures from one call share them

At call time the interpreter sets up the frame's slots. In 3.11+ a `MAKE_CELL` instruction creates a cell for every cell variable (older versions create the cell implicitly during the call); `STORE_DEREF` writes through it, `LOAD_DEREF` reads it. When a nested `def` executes, `LOAD_CLOSURE` pushes each cell, `BUILD_TUPLE` packs them, and `MAKE_FUNCTION` with the closure flag attaches the tuple to the new function object.

The important consequence: **cells belong to the call, not to the function**. Two closures returned by the same call share one cell, so a write through one is visible through the other. A second call creates fresh cells: separate state. Default arguments are the opposite: evaluated once, at `def` time, and stored on the function.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Two calls to make_counter each own one cell. In the first call, step and peek both point to the cell holding 10. In the second call, s2 and p2 point to a different cell holding 0. Closures from one call share state; a new call gets a new cell.">
<defs><marker id="p012b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One call, one cell, shared by its closures</text>
<rect class="bx" x="20" y="36" width="440" height="120" rx="8"/>
<text class="s m" x="32" y="56">make_counter(10)  →  call 1</text>
<rect class="bxa" x="40" y="72" width="130" height="52" rx="5"/>
<text class="mono" x="105" y="94" text-anchor="middle">cell</text>
<text class="s mono" x="105" y="112" text-anchor="middle">count = 10</text>
<rect class="bx" x="250" y="70" width="100" height="32" rx="5"/><text class="s mono" x="300" y="91" text-anchor="middle">step</text>
<rect class="bx" x="250" y="116" width="100" height="32" rx="5"/><text class="s mono" x="300" y="137" text-anchor="middle">peek</text>
<path class="la" d="M250,86 H172" marker-end="url(#p012b)"/>
<path class="la" d="M250,132 H210 V100 H172" marker-end="url(#p012b)"/>
<text class="s m" x="400" y="96" text-anchor="middle">both hold</text>
<text class="s m" x="400" y="114" text-anchor="middle">the same cell</text>
<rect class="bx" x="20" y="180" width="440" height="120" rx="8"/>
<text class="s m" x="32" y="200">make_counter()  →  call 2</text>
<rect class="bxo" x="40" y="216" width="130" height="52" rx="5"/>
<text class="mono" x="105" y="238" text-anchor="middle">cell</text>
<text class="s mono" x="105" y="256" text-anchor="middle">count = 0</text>
<rect class="bx" x="250" y="214" width="100" height="32" rx="5"/><text class="s mono" x="300" y="235" text-anchor="middle">s2</text>
<rect class="bx" x="250" y="260" width="100" height="32" rx="5"/><text class="s mono" x="300" y="281" text-anchor="middle">p2</text>
<path class="la" d="M250,230 H172" marker-end="url(#p012b)"/>
<path class="la" d="M250,276 H210 V244 H172" marker-end="url(#p012b)"/>
<text class="wa s" x="240" y="320" text-anchor="middle">a new call makes fresh cells: new box, new state</text>
</svg>
<figcaption>Sibling closures share the cell of their call; a second call creates a second cell, so the two counters never see each other.</figcaption>
</figure>

### 3. The function holds cells, never the frame

A function object is a small struct: `__code__`, `__globals__`, `__defaults__`, and `__closure__` (a tuple of cells, or `None` when `co_freevars` is empty; the C field is `func_closure`). `__closure__` and `__globals__` are read-only; `__code__` is writable only if the free-variable count matches. CPython enforces the invariant `len(closure) == len(co_freevars)` and requires every element to be a cell, which is why the wrong code object raises `ValueError`.

The frame is a separate object. While the outer function runs, its slot for a cell variable points at the same cell; a local the inner function never mentions lives only in the frame and dies at return. In 3.11+ the inner function's frame gets the cells copied into its own free-variable array by `COPY_FREE_VARS` at call time. Nothing points from the closure back to the old frame.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The step function's __closure__ tuple holds one cell, and the cell holds the current value 16. The code object lists count in co_freevars and LOAD_DEREF reads it. The frame of make_counter is gone, drawn dashed.">
<defs><marker id="p012c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p012d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">What the function object owns</text>
<rect class="bxa" x="20" y="40" width="200" height="70" rx="6"/>
<text class="mono" x="32" y="64">step</text>
<text class="s mono" x="32" y="84">__closure__</text>
<text class="s mono" x="32" y="100">__code__</text>
<rect class="bx" x="260" y="40" width="200" height="70" rx="6"/>
<text class="mono" x="272" y="64">step.__code__</text>
<text class="s mono" x="272" y="84">co_freevars ('count',)</text>
<text class="s mono" x="272" y="100">LOAD_DEREF 0</text>
<path class="ln" d="M220,75 H258" marker-end="url(#p012c)"/>
<rect class="bxo" x="180" y="140" width="120" height="40" rx="5"/>
<text class="mono" x="240" y="165" text-anchor="middle">(cell,)</text>
<path class="la" d="M120,110 V158 H178" marker-end="url(#p012d)"/>
<text class="s m" x="130" y="132">closure tuple</text>
<rect class="bxa" x="180" y="210" width="120" height="40" rx="5"/>
<text class="mono" x="240" y="235" text-anchor="middle">cell</text>
<path class="ln" d="M240,180 V208" marker-end="url(#p012c)"/>
<rect class="bxo" x="340" y="210" width="120" height="40" rx="5"/>
<text class="mono" x="400" y="235" text-anchor="middle">16</text>
<path class="ln" d="M300,230 H338" marker-end="url(#p012c)"/>
<text class="s m" x="319" y="202" text-anchor="middle">cell_contents</text>
<rect class="bx dash" x="20" y="270" width="200" height="24" rx="4"/>
<text class="s m" x="120" y="286" text-anchor="middle">make_counter frame: gone</text>
</svg>
<figcaption>The closure owns a tuple of cells; the cell owns the value. The frame that made them is gone and nothing in the closure points back to it.</figcaption>
</figure>

### 4. Reading, writing and rebinding

Inside the inner function, `count` is either a local or a free name, and the bytecode shows which:

- **free, read or write:** `LOAD_DEREF 0` / `STORE_DEREF 0` (the `nonlocal` case).
- **local:** `LOAD_FAST 0` / `STORE_FAST 0`.
- **module-level:** `LOAD_GLOBAL`.

`nonlocal` does not create a new binding: it tells the compiler to keep the name free, so `count += 1` compiles to load the cell, add, store back into the same cell. Without it, the assignment makes `count` local to the whole function body, the first read finds an empty slot, and Python raises `UnboundLocalError`. Mutating a captured object (`items.append(x)`, `cache[k] = v`) is not a rebinding, so it needs no `nonlocal`; `items += [x]` is a rebinding and does.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="With nonlocal, count += 1 compiles to LOAD_DEREF, LOAD_CONST, INPLACE_ADD and STORE_DEREF, reading and writing the shared cell. Without nonlocal, the assignment makes count local, so the same line compiles to LOAD_FAST on an empty slot and raises UnboundLocalError.">
<defs><marker id="p012e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p012f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Same source line, two compilations</text>
<rect class="bx" x="20" y="36" width="440" height="128" rx="6"/>
<text class="h" x="32" y="58">with nonlocal count</text>
<rect class="bxa" x="32" y="72" width="92" height="30" rx="4"/><text class="s mono" x="78" y="92" text-anchor="middle">LOAD_DEREF</text>
<rect class="bx" x="136" y="72" width="92" height="30" rx="4"/><text class="s mono" x="182" y="92" text-anchor="middle">LOAD_CONST 1</text>
<rect class="bx" x="240" y="72" width="92" height="30" rx="4"/><text class="s mono" x="286" y="92" text-anchor="middle">INPLACE_ADD</text>
<rect class="bxa" x="344" y="72" width="100" height="30" rx="4"/><text class="s mono" x="394" y="92" text-anchor="middle">STORE_DEREF</text>
<rect class="bxo" x="160" y="120" width="160" height="32" rx="4"/><text class="mono" x="240" y="141" text-anchor="middle">cell: count</text>
<path class="la" d="M78,102 V134 H158" marker-end="url(#p012e)"/>
<path class="la" d="M394,102 V134 H322" marker-end="url(#p012e)"/>
<text class="s m" x="88" y="116">read</text>
<text class="s m" x="372" y="116" text-anchor="end">write</text>
<rect class="bxw" x="20" y="180" width="440" height="110" rx="6"/>
<text class="h" x="32" y="202">without nonlocal: count is local to step</text>
<rect class="bx" x="32" y="216" width="92" height="30" rx="4"/><text class="s mono" x="78" y="236" text-anchor="middle">LOAD_FAST</text>
<rect class="bx" x="136" y="216" width="92" height="30" rx="4"/><text class="s mono" x="182" y="236" text-anchor="middle">LOAD_CONST 1</text>
<rect class="bx" x="240" y="216" width="92" height="30" rx="4"/><text class="s mono" x="286" y="236" text-anchor="middle">INPLACE_ADD</text>
<rect class="bx" x="344" y="216" width="100" height="30" rx="4"/><text class="s mono" x="394" y="236" text-anchor="middle">STORE_FAST</text>
<path class="lw" d="M78,246 V258 H200" marker-end="url(#p012f)"/>
<text class="s wa" x="210" y="260">slot 0 is empty</text>
<text class="s wa" x="210" y="278">→ UnboundLocalError</text>
<text class="s m" x="20" y="312">The compiler decides per name, per code object, before any call happens.</text>
</svg>
<figcaption>`nonlocal` keeps the name free so the bytecode reads and writes the cell; without it, the assignment makes the name local everywhere in the body.</figcaption>
</figure>

## Code that runs

Verified on CPython 3.10 and 3.12:

```python
import inspect

def make_counter(start=0):
    count = start
    def step(by=1):
        nonlocal count
        count += by
        return count
    def peek():
        return count
    return step, peek

step, peek = make_counter(10)
print(step(), step(5), peek())                        # 11 16 16
print(step.__code__.co_freevars)                      # ('count',)
print([c.cell_contents for c in step.__closure__])    # [16]
print(inspect.getclosurevars(step).nonlocals)         # {'count': 16}

s2, p2 = make_counter()
print(p2(), s2(100), peek())                          # 0 100 16

fns = [lambda: i for i in range(3)]
print([f() for f in fns])                             # [2, 2, 2]
fns = [lambda i=i: i for i in range(3)]
print([f() for f in fns])                             # [0, 1, 2]
```

The two late-binding prints are the whole story: the list comprehension's `i` is one cell shared by all three lambdas, so they all read its final value. `lambda i=i: i` evaluates `i` at creation and stores it as a default, giving each function its own snapshot.

## Pitfalls

1. **Late binding in loops.** Every closure made in one scope shares the same cell, so callbacks, hooks or lambdas appended in a loop all see the last value. Fix with a default (`lambda i=i: ...`) or a factory that calls once per item.
2. **Missing `nonlocal` when rebinding.** `count += 1` raises `UnboundLocalError`; so does `items += [x]` on a captured list. Mutating the object (`items.append(x)`) works without it.
3. **Shared state is shared, not copied.** Two closures from one call see each other's writes. If you want independent state, call the factory twice; if you want a snapshot, use a default argument.
4. **State outlives its owner.** A closure keeps every cell alive, and a cell keeps whatever it holds: a 10 MB array, a model, `self`. Registering the closure on a long-lived object (callback list, cache, hook) keeps that memory alive even after you `del` your variable. Unregister in time, or let the registry hold a weak reference (functions support `weakref.ref`).
5. **Cycles need the garbage collector.** A closure that references itself sits in a cycle; cells are GC-tracked (`tp_traverse` / `tp_clear`), so `gc.collect()` reclaims it, but reference counting alone will not. On the other hand, a plain closure over a big object is freed immediately when the last closure dies.
6. **Closures do not pickle.** A lambda or nested function is a local object, so `pickle` fails; that breaks `multiprocessing` (spawn), `DataLoader(num_workers>0)` with a lambda collate function, and any job store. Use a top-level function with `functools.partial`, or a callable class.
7. **`__closure__` is not privacy.** `f.__closure__[0].cell_contents` reads the state, the attribute is writable, and `del cell.cell_contents` empties the cell. Encapsulation by closure stops casual access, not determined access.
8. **`__code__` is shared, `__closure__` is not.** Two closures made by the same nested `def` share one code object, but each call has its own closure tuple and its own cells. Assigning `__code__` requires the same number of free variables (`ValueError` otherwise).

## The single fact

Captured state is a tuple of cells: `f.__closure__[i]` is the same box the outer frame used, `f.__code__.co_freevars[i]` is its name, and `cell.cell_contents` is the current object. Lifetime is ordinary reference counting from that tuple, with the cycle collector as backup, which is exactly why a closure can both remember a counter and silently pin a training set in memory.

## Source list

1. `python-execution-model.md` — free variables, nearest-enclosing resolution, `nonlocal`, `UnboundLocalError`, runtime resolution of free names
2. `pep-227-flat-closures.md` — cell variables vs free variables, flat closures, closure creation at each `def`/`lambda`, class scope skipped
3. `pep-3104-nonlocal.md` — why rebinding outer names needed a declaration, the mutable-container workaround, `nonlocal` semantics
4. `realpython-closures.md` — closure as function plus extended scope, `nonlocal` for immutable state vs in-place mutation for mutable state
5. `cpython-cellobject-funcobject.md` — `PyCellObject` holds a reference-counted `ob_ref`, GC-tracked with `tp_traverse`/`tp_clear`, writable `cell_contents`; `func_closure` is a read-only tuple whose length must match `co_freevars`
6. `dis-bytecode.md` — `LOAD_DEREF`, `STORE_DEREF`, `LOAD_CLOSURE`, `MAKE_FUNCTION` closure flag; `MAKE_CELL` and `COPY_FREE_VARS` in 3.11+

# 032 — Passing functions into functions

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

In Python a function is an object like any other value. You can store it in a variable, put it in a list, return it, and pass it as an argument. Passing a function into a function does not run it: it hands over a reference to the function object, and the receiving function decides **whether** to call it, **how many times**, and **with which arguments**. A function that takes or returns another function is a **higher-order function**.

This is the whole extension point of the standard library and of most frameworks: `sorted(key=...)`, `map`, `filter`, `functools.reduce`, `defaultdict(factory)`, `bisect(key=...)`, asyncio callbacks, and PyTorch's `DataLoader(collate_fn=...)` all work because behavior is passed in as a value. Understanding the mechanics (reference passing, late binding, bound methods, one call path) explains most of the surprising bugs around callbacks.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Top: f(x) calls f right away and gives a result. Bottom: g(f) only hands g a reference to the function object, and g later decides whether to call it and how often.">
<defs><marker id="p032a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p032b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">call it now</text>
<rect class="bx" x="20" y="34" width="96" height="34" rx="5"/>
<text class="mono" x="68" y="56" text-anchor="middle">f(x)</text>
<path class="ln" d="M116,51 H158" marker-end="url(#p032a)"/>
<rect class="bxo" x="160" y="34" width="110" height="34" rx="5"/>
<text x="215" y="56" text-anchor="middle">result</text>
<text class="s m" x="20" y="108">pass a reference</text>
<rect class="bxa" x="20" y="120" width="96" height="46" rx="5"/>
<text class="mono" x="68" y="142" text-anchor="middle">f</text>
<text class="s m" x="68" y="158" text-anchor="middle">function</text>
<path class="la" d="M116,143 H158" marker-end="url(#p032b)"/>
<rect class="bxa" x="160" y="120" width="110" height="46" rx="5"/>
<text class="mono" x="215" y="142" text-anchor="middle">g(f)</text>
<text class="s m" x="215" y="158" text-anchor="middle">holds f</text>
<path class="la" d="M270,143 H306" marker-end="url(#p032b)"/>
<rect class="bx" x="308" y="120" width="96" height="46" rx="5"/>
<text class="mono" x="356" y="142" text-anchor="middle">f(...)</text>
<text class="s m" x="356" y="158" text-anchor="middle">g picks args</text>
<text class="s m" x="20" y="200">g chooses: never, once, or once per row</text>
</svg>
<figcaption>Calling runs the body now; passing only hands over the function object, and g decides if and when to call it.</figcaption>
</figure>

---

## Deep reads

### Source 1: Python docs — the data model (functions and methods are objects)
**URL:** https://docs.python.org/3/reference/datamodel.html

- "Callable types" is a category of objects: a function is callable because its type implements `tp_call`, not because of anything in the value itself. Classes, methods, and instances with `__call__` are callable too.
- A function object carries attributes that describe it: `__doc__`, `__name__`, `__module__`, `__annotations__`, `__defaults__`, `__closure__`, `__globals__`, `__dict__`.
- Accessing a function through an instance gives a **bound method**: "method objects are created by attribute access on an instance". It stores `__func__` (the function) and `__self__` (the instance), and calls `__func__(__self__, ...)`.
- Bound methods are created fresh on each access, so `c.m is c.m` is `False`, but `c.m == c.m` is `True` because method equality compares `__func__` and `__self__`.
- A bound method holds a strong reference to its instance: the instance stays alive as long as the method object does.

<figure class="dg">
<svg viewBox="0 0 500 232" role="img" aria-label="The name f and the argument g both point at one function object. The object holds the code, globals, defaults, closure and attribute dict. Passing g(f) adds a second arrow, it does not copy the object.">
<defs><marker id="p032c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="22">def f(x, k=2): return k * x</text>
<rect class="bx" x="20" y="40" width="64" height="30" rx="4"/>
<text class="mono" x="52" y="60" text-anchor="middle">f</text>
<rect class="bx" x="20" y="120" width="64" height="30" rx="4"/>
<text class="mono" x="52" y="140" text-anchor="middle">g</text>
<path class="ln" d="M84,55 H168" marker-end="url(#p032c)"/>
<path class="ln" d="M84,135 H168" marker-end="url(#p032c)"/>
<text class="s m" x="126" y="105" text-anchor="middle">same object</text>
<rect class="bxa" x="170" y="30" width="310" height="152" rx="6"/>
<text class="h" x="184" y="52">function object</text>
<text class="s mono" x="184" y="78">__code__</text>
<text class="s m" x="300" y="78">bytecode, constants</text>
<text class="s mono" x="184" y="100">__globals__</text>
<text class="s m" x="300" y="100">module dict</text>
<text class="s mono" x="184" y="122">__defaults__</text>
<text class="s m" x="300" y="122">(2,)</text>
<text class="s mono" x="184" y="144">__closure__</text>
<text class="s m" x="300" y="144">free variables, or None</text>
<text class="s mono" x="184" y="166">__dict__</text>
<text class="s m" x="300" y="166">attributes you attach</text>
<text class="s m" x="20" y="210">g(f) adds a second name for the same object: no copy</text>
</svg>
<figcaption>f and g are two names pointing at one function object; passing it copies the reference, not the function.</figcaption>
</figure>

### Source 2: Python docs — expressions, calls
**URL:** https://docs.python.org/3/reference/expressions.html#calls

- Syntax: `call ::= primary "(" [argument_list] ")"`. The primary must evaluate to a callable object.
- The argument list supports positional arguments, keyword arguments, `*iterable` and `**mapping`; all argument expressions are evaluated before the call.
- Argument expressions are evaluated left to right, including the iterable of a `*` and the mapping of a `**`.
- If the callable's signature cannot bind the given arguments, the call raises `TypeError` (too many positional, unexpected keyword, missing required).
- So `f` in `g(f)` is just an expression evaluated like any other: `g` receives whatever object the name `f` currently points to.

### Source 3: CPython `Objects/funcobject.c` and `Objects/call.c`
**URL:** https://github.com/python/cpython/blob/main/Objects/funcobject.c

- `PyFunctionObject` holds `func_code`, `func_globals`, `func_defaults`, `func_kwdefaults`, `func_closure`, `func_doc`, `func_name`, `func_dict`, `func_module`, `func_annotations`, `vectorcall`, and `func_version`.
- `func_version` is a counter bumped when the function changes (defaults, closure, code): it lets the interpreter invalidate specialized call sites.
- The function type sets `tp_call = PyVectorcall_Call` and `tp_vectorcall = func_vectorcall` (`_PyFunction_Vectorcall`), and has `Py_TPFLAGS_HAVE_VECTORCALL`.
- `func_descr_get` returns `PyMethod_New(func, obj)` when accessed on an instance, and the plain function when accessed on the class. `PyMethod_New` also returns the function unchanged if the instance is `NULL`.
- `_PyFunction_Vectorcall` copies the arguments into the new frame and calls `_PyEval_Vector`, which creates the frame and runs the bytecode.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A call f(3) goes through the CALL bytecode, then the function's vectorcall slot _PyFunction_Vectorcall, then _PyEval_Vector, which builds a frame with x=3 and k=2 and runs the body.">
<defs><marker id="p032d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="230" height="36" rx="5"/>
<text class="mono" x="135" y="43" text-anchor="middle">f(3)</text>
<text class="s m" x="262" y="43">the call site</text>
<path class="ln" d="M135,56 V72" marker-end="url(#p032d)"/>
<rect class="bxa" x="20" y="76" width="230" height="36" rx="5"/>
<text class="mono" x="135" y="99" text-anchor="middle">CALL</text>
<text class="s m" x="262" y="99">bytecode</text>
<path class="ln" d="M135,112 V128" marker-end="url(#p032d)"/>
<rect class="bxa" x="20" y="132" width="230" height="36" rx="5"/>
<text class="mono" x="135" y="155" text-anchor="middle">_PyFunction_Vectorcall</text>
<text class="s m" x="262" y="155">vectorcall slot</text>
<path class="ln" d="M135,168 V184" marker-end="url(#p032d)"/>
<rect class="bxa" x="20" y="188" width="230" height="36" rx="5"/>
<text class="mono" x="135" y="211" text-anchor="middle">_PyEval_Vector</text>
<text class="s m" x="262" y="211">builds the frame</text>
<path class="ln" d="M135,224 V240" marker-end="url(#p032d)"/>
<rect class="bxo" x="20" y="244" width="230" height="36" rx="5"/>
<text class="mono" x="135" y="267" text-anchor="middle">frame: x=3, k=2</text>
<text class="s m" x="262" y="267">runs the body</text>
<text class="s m" x="20" y="308">PyVectorcall_Call is the generic tp_call wrapper;</text>
<text class="s m" x="20" y="324">CALL uses the faster vectorcall slot directly.</text>
</svg>
<figcaption>Every call, callback or not, goes down the same road: CALL, the function's vectorcall slot, a new frame, the body.</figcaption>
</figure>

### Source 4: Python docs — sorting HOWTO and `functools`
**URL:** https://docs.python.org/3/howto/sorting.html

- `key` is "a function of one argument that is used to extract a comparison key from each element". The key function is called exactly once per input record, and the sort then compares only the stored keys.
- Sorts are stable: equal keys keep their original order.
- `functools.cmp_to_key` turns an old-style two-argument comparison function into a key function. The wrapper object implements the rich comparisons by calling the comparison function, so it runs on **every comparison**, not once per row.
- `operator.itemgetter`, `attrgetter`, `methodcaller` are ready-made key functions for dicts, attributes and methods.
- The same key-function pattern is used by `min`, `max`, `heapq.nlargest`, `itertools.groupby`, and `bisect`/`insort` (key added in 3.10; in `bisect` the key is not applied to the searched value `x`).
- `functools.partial` freezes arguments into a new callable; `functools.reduce` folds an iterable with a two-argument function.
- asyncio's `loop.call_soon(callback, *args)` only forwards positional arguments, so the docs recommend `functools.partial(callback, kw=value)` over a lambda for keyword arguments.

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="Left: sorted with a key calls the key 4 times for 4 rows, then sorts the 4 keys. Right: cmp_to_key wraps 4 rows in 4 objects and the sort calls the comparison 6 times for these 4 rows.">
<defs><marker id="p032e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="20">key function</text>
<text class="s m" x="270" y="20">comparison function</text>
<rect class="bx" x="20" y="32" width="100" height="30" rx="4"/>
<text class="mono" x="70" y="52" text-anchor="middle">4 rows</text>
<path class="ln" d="M70,62 V86" marker-end="url(#p032e)"/>
<text class="s ac" x="78" y="80">4 calls</text>
<rect class="bxa" x="20" y="88" width="100" height="30" rx="4"/>
<text class="mono" x="70" y="108" text-anchor="middle">4 keys</text>
<path class="ln" d="M70,118 V142" marker-end="url(#p032e)"/>
<text class="s ok" x="78" y="136">sort keys</text>
<rect class="bxo" x="20" y="144" width="100" height="30" rx="4"/>
<text class="mono" x="70" y="164" text-anchor="middle">sorted</text>
<rect class="bx" x="270" y="32" width="120" height="30" rx="4"/>
<text class="mono" x="330" y="52" text-anchor="middle">4 rows</text>
<path class="ln" d="M330,62 V86" marker-end="url(#p032e)"/>
<text class="s ac" x="338" y="80">4 wraps</text>
<rect class="bxa" x="270" y="88" width="120" height="30" rx="4"/>
<text class="mono" x="330" y="108" text-anchor="middle">4 K objects</text>
<path class="ln" d="M330,118 V142" marker-end="url(#p032e)"/>
<text class="s wa" x="338" y="136">6 cmp calls</text>
<rect class="bxo" x="270" y="144" width="120" height="30" rx="4"/>
<text class="mono" x="330" y="164" text-anchor="middle">sorted</text>
<text class="s m" x="20" y="206">n rows: n calls</text>
<text class="s m" x="270" y="206">n rows: about n log n</text>
<text class="s m" x="20" y="230">4 rows here: 4 calls</text>
<text class="s m" x="270" y="230">4 rows here: 6 calls</text>
</svg>
<figcaption>A key function runs once per row; a comparison function wrapped by cmp_to_key runs once per comparison, so 6 times for 4 rows.</figcaption>
</figure>

### Source 5: PyTorch docs — `DataLoader` takes callables
**URL:** https://pytorch.org/docs/stable/data.html

- `DataLoader(collate_fn=...)`: the collate function "merges a list of samples to form a mini-batch". The default stacks tensors; you pass your own for variable-length text, dicts, or custom padding.
- `worker_init_fn`: "called on each worker subprocess with the worker id", used to seed NumPy/Python RNG per worker so workers do not return identical random augmentations.
- `sampler` and `batch_sampler` are callables that yield indices; `dataset` itself is any object with `__getitem__`.
- The pattern is the same as `sorted(key=)`: the library owns the loop, your function owns one decision inside it.

## How it works inside

**Passing is binding a name, not copying.** When you write `g(f)`, the callee's parameter is bound to the same object the caller's `f` points to. Rebinding the caller's name afterwards does not affect the callee:

```python
def shout(): return "hi"
def call_it(fn): return fn()
g = shout
shout = lambda: "replaced"
call_it(g)   # 'hi': g still points at the old function
shout()      # 'replaced'
```

**The receiver owns the call schedule.** `sorted(key=...)` calls the key exactly once per row. `cmp_to_key` calls the comparison once per comparison. `map` calls its function once per item, lazily. `defaultdict(factory)` calls the factory with no arguments on each missing key. A callback you pass may be called zero times, once, or a million times.

**Late binding.** A closure captures the *variable*, not the value it had when the function was created. The classic trap:

```python
funcs = [lambda: i for i in range(3)]
[f() for f in funcs]              # [2, 2, 2]
funcs = [lambda i=i: i for i in range(3)]
[f() for f in funcs]              # [0, 1, 2]
```

The default argument `i=i` is evaluated at definition time, so it snapshots the value.

**Bound methods.** `obj.method` builds a new method object on every access, pairing the function with the instance. That is why `c.m is c.m` is `False` but `c.m == c.m` is `True`, and why passing `obj.method` somewhere keeps `obj` alive.

**One call path.** Whether the callable is a function, a bound method, a `partial`, a lambda or an instance with `__call__`, the interpreter looks up `tp_call`/`tp_vectorcall` on its type and ends up with a frame (for Python code) or C code. Passing a function never changes that; it only changes who holds the reference and when the call happens.

**Generator functions are lazy too.** Passing a generator function is passing a function. Calling it returns a generator without running the body; the body runs on the first `next()`.

## Code that runs

Pass a function and let the receiver call it:

```python
def apply_twice(f, x):
    return f(f(x))

def square(n):
    return n * n

apply_twice(square, 3)   # 81
```

Build a pipeline out of plain callables:

```python
def pipeline(value, steps):
    for step in steps:
        value = step(value)
    return value

pipeline(" 42 ", [str.strip, int, lambda n: n * 2])   # 84
```

`str.strip` is an unbound method: it takes the string as its argument, so it fits the one-argument step shape.

Sort with a key instead of a comparison function:

```python
rows = [("a", 3), ("b", 1), ("c", 2)]
sorted(rows, key=lambda r: r[1])   # [('b', 1), ('c', 2), ('a', 3)]
```

Count the calls to see the difference:

```python
calls = {"key": 0, "cmp": 0}
def key(s):
    calls["key"] += 1
    return len(s)
def cmp(a, b):
    calls["cmp"] += 1
    return (len(a) > len(b)) - (len(a) < len(b))

rows = ["ccc", "a", "bb", "dddd"]
sorted(rows, key=key)                 # calls['key'] == 4
sorted(rows, key=cmp_to_key(cmp))     # calls['cmp'] == 6
```

Freeze an argument instead of writing a lambda:

```python
from functools import partial
basetwo = partial(int, base=2)
basetwo("10010")   # 18
```

## Pitfalls

- **Calling instead of passing.** `sorted(words, key=len())` raises `TypeError: len() takes exactly one argument (0 given)`; `key=len` is right. The same mistake with a factory (`key=factory()`) silently builds one object and compares it to itself.
- **Late binding in a loop.** `[lambda: i for i in range(3)]` gives three functions that all return `2`. Bind with `lambda i=i: i` or `partial`.
- **Mutable default arguments.** `def add(x, acc=[]): ...` creates `acc` once, at `def` time, and shares it across calls: `add(1)` gives `[1]`, then `add(2)` gives `[1, 2]`. Use `acc=None` and create the list inside.
- **Single-use iterators.** `map` and `filter` return iterators: after one full pass they are empty. `list(m)` twice gives `[...]` then `[]`.
- **Callbacks with side effects.** Exceptions propagate out of the callback and stop the caller; earlier side effects stay. Do not rely on the order or the number of comparisons in a sort.
- **Bound methods keep instances alive.** A stored `obj.method` prevents `obj` from being garbage collected.
- **Rebinding the caller's name is not seen by the callee.** An already-passed reference keeps pointing at the old object.
- **Keyword-only callbacks.** APIs such as `call_soon` forward only positional arguments; use `partial(cb, kw=value)` instead of a lambda when keyword arguments are needed.

## Source list

1. `docs-datamodel.md` — callable types, function attributes, bound method creation and equality
2. `docs-expressions-calls.md` — call syntax, argument evaluation order, `TypeError` on bad binding
3. `cpython-funcobject.md` / `cpython-call.md` — `PyFunctionObject` fields, `func_version`, `func_descr_get`, vectorcall path
4. `docs-sorting-howto.md` / `docs-functools.md` — key called once per record, stable sort, `cmp_to_key`, `partial`, `reduce`
5. `pytorch-dataloader.md` — `collate_fn`, `worker_init_fn`, sampler callables

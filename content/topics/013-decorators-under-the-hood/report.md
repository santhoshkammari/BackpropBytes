# 013 — Decorators Under the Hood

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A decorator is a **callable applied to a definition at the moment the definition runs**. `@deco` is not a macro and it does not modify the function's body: the compiler emits an ordinary call and an ordinary rebind, `f = deco(f)`. Whatever the decorator returns becomes the new value of the name — usually a wrapper function, but it can be the original function, a class, an instance, or anything else callable.

That one sentence explains all the behaviour: because the call happens at definition time, a decorator can register a function, replace it, or wrap it; because the result is rebound, recursive calls and later lookups go through the wrapper too.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Top lane: at definition time the function object is made, the decorator is called, and the name is rebound to the result. Bottom lane: at call time the wrapper runs and then the original function runs.">
<defs><marker id="d013a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="20">import time: once per definition</text>
<rect class="bx" x="10" y="32" width="95" height="40" rx="5"/><text class="mono s" x="57" y="57" text-anchor="middle">def add</text>
<path class="ln" d="M105,52 H121" marker-end="url(#d013a)"/>
<rect class="bxa" x="125" y="32" width="110" height="40" rx="5"/><text class="mono s" x="180" y="57" text-anchor="middle">MAKE_FUNCTION</text>
<path class="ln" d="M235,52 H251" marker-end="url(#d013a)"/>
<rect class="bxa" x="255" y="32" width="85" height="40" rx="5"/><text class="mono s" x="297" y="57" text-anchor="middle">deco(fn)</text>
<path class="ln" d="M340,52 H356" marker-end="url(#d013a)"/>
<rect class="bxo" x="360" y="32" width="110" height="40" rx="5"/><text class="mono s" x="415" y="57" text-anchor="middle">add = wrapper</text>
<text class="s m" x="10" y="96">the name add is not bound while deco runs</text>
<text class="h" x="10" y="140">call time: every call</text>
<rect class="bx" x="10" y="152" width="95" height="40" rx="5"/><text class="mono s" x="57" y="177" text-anchor="middle">add(1, 2)</text>
<path class="ln" d="M105,172 H121" marker-end="url(#d013a)"/>
<rect class="bxa" x="125" y="152" width="110" height="40" rx="5"/><text class="mono s" x="180" y="177" text-anchor="middle">wrapper(1, 2)</text>
<path class="ln" d="M235,172 H251" marker-end="url(#d013a)"/>
<rect class="bxa" x="255" y="152" width="85" height="40" rx="5"/><text class="mono s" x="297" y="177" text-anchor="middle">fn(1, 2)</text>
<path class="ln" d="M340,172 H356" marker-end="url(#d013a)"/>
<rect class="bxo" x="360" y="152" width="110" height="40" rx="5"/><text class="mono s" x="415" y="177" text-anchor="middle">return 3</text>
<text class="s m" x="10" y="220">the wrapper is the function now; fn is only reachable through its closure</text>
</svg>
<figcaption>The decorator runs once when the def executes; the wrapper it returns runs on every call and then calls the original.</figcaption>
</figure>

## How it works inside

The language reference is exact about the semantics: decorator expressions are evaluated **when the function is defined**, in the scope containing the definition; the result must be callable and is invoked with the function object as its only argument; the returned value is bound to the function name. Multiple decorators nest, so

```python
@f1(arg)
@f2
def func(): ...
```

is roughly `func = f1(arg)(f2(func))` — "roughly" because the original function is never temporarily bound to the name `func`. PEP 318 chose bottom-to-top application because it matches ordinary function composition: `@g @f def foo()` means `foo = g(f(foo))`.

The AST keeps the decorators in source order in `FunctionDef.decorator_list`, and the compiler emits them in that order before creating the function. On Python 3.10, `@a @b @c def f()` disassembles to `LOAD_NAME a; LOAD_NAME b; LOAD_NAME c; MAKE_FUNCTION; CALL; CALL; CALL; STORE_NAME f` — the three calls pop the stack in reverse, so `c` is applied first and `a` last. Opcode names shift between releases (`CALL_FUNCTION` in 3.10, `CALL` in 3.12+), but the shape is stable: **load decorator expressions, make function, call, store**.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Bytecode for @deco(arg): load deco and arg, call to get the factory, make the function, call the factory with it, then store the result under the function name.">
<defs><marker id="d013b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="250" height="40" rx="5"/><text class="mono s" x="145" y="45" text-anchor="middle">LOAD deco; LOAD arg</text>
<path class="ln" d="M145,60 V76" marker-end="url(#d013b)"/>
<rect class="bxa" x="20" y="80" width="250" height="40" rx="5"/><text class="mono s" x="145" y="105" text-anchor="middle">CALL → factory</text>
<path class="ln" d="M145,120 V136" marker-end="url(#d013b)"/>
<rect class="bx" x="20" y="140" width="250" height="40" rx="5"/><text class="mono s" x="145" y="165" text-anchor="middle">MAKE_FUNCTION → fn</text>
<path class="ln" d="M145,180 V196" marker-end="url(#d013b)"/>
<rect class="bxa" x="20" y="200" width="250" height="40" rx="5"/><text class="mono s" x="145" y="225" text-anchor="middle">CALL factory(fn) → wrapper</text>
<path class="ln" d="M145,240 V256" marker-end="url(#d013b)"/>
<rect class="bxo" x="20" y="260" width="250" height="40" rx="5"/><text class="mono s" x="145" y="285" text-anchor="middle">STORE_NAME fn = wrapper</text>
<text class="s m" x="292" y="45">decorator expression</text>
<text class="s m" x="292" y="65">evaluated first</text>
<text class="s m" x="292" y="105">one call</text>
<text class="s m" x="292" y="165">function object</text>
<text class="s m" x="292" y="225">second call, now</text>
<text class="s m" x="292" y="245">with the function</text>
<text class="s m" x="292" y="285">the name is rebound</text>
</svg>
<figcaption>With arguments the decorator expression runs before the function is built, and the result is called with the function.</figcaption>
</figure>

## The shapes a decorator can take

| Written | What runs at definition time | Name becomes |
|---|---|---|
| `@deco` | `deco(fn)` | whatever it returns |
| `@deco(arg)` | `deco(arg)` then `factory(fn)` | whatever the second call returns |
| `@deco` on a class | `deco(SomeClass)` | class, instance, function — anything (PEP 3129) |
| `@deco` on a method | `deco(fn)` | an object stored in the class dict, subject to the descriptor protocol |

The two-call form is why `@deco` and `@deco()` are not interchangeable: `@deco()` calls `deco` with no arguments and expects a decorator back. A common pattern accepts both: `def deco(fn=None, *, option=0): ...; return deco(fn) if fn else inner`.

Class decorators follow the same rule (PEP 3129): `@foo @bar class A` is `A = foo(bar(A))`. `@dataclass` returns the class; `@singleton` may return an instance; `@total_ordering` returns the class with methods added. Since Python 3.9 the grammar allows any assignment expression after `@` (PEP 614), e.g. `@buttons[0].clicked.connect`.

## Code that runs

The canonical wrapper: take a function, return a new one that adds behaviour around a call.

```python
import functools

def count_calls(f):
    n = 0
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        nonlocal n
        n += 1
        return f(*args, **kwargs)
    wrapper.calls = lambda: n
    return wrapper

@count_calls
def add(a, b=1):
    return a + b
```

Three objects exist after the definition: the original `add`, the wrapper, and the cell holding `n`. `add` names the wrapper; the original is reachable only through `wrapper.__closure__` (and `wrapper.__wrapped__`, thanks to `wraps`). Each decorated function gets its own cells: decorating `p` and `q` with `count_calls` creates two independent counters.

State can live in a closure cell (`nonlocal n`) or on a class instance when the decorator is a class with `__call__`. The class version makes the state explicit and readable; the closure version is less code. `functools.wraps` copies the identity metadata and sets `__wrapped__` so `inspect.signature` can follow the chain back to the real function (deep dive 043 covers that machinery).

## Methods are the hard case: descriptors

A function stored in a class dict is a **non-data descriptor**: `c.m` calls `m.__get__(c, C)` and returns a bound method with `c` prepended; `C.m` returns the plain function. `@classmethod`, `@staticmethod` and `@property` are themselves descriptor objects stored in the class dict, which is why they work at all.

A decorator on a method is applied before the class exists, so it must return something that behaves correctly in the class namespace. A plain wrapper function does, because functions are descriptors. A class-based decorator does **not** by default: its instance has no `__get__`, so `c.m` returns the instance unchanged and `self` is never inserted.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Top: a function in the class dictionary is a descriptor, so c.m returns a bound method with c prepended. Bottom: a decorator instance without __get__ is returned unchanged and the call misses self; adding __get__ returns a partial with c and the call works.">
<defs><marker id="d013c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d013d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">plain function in the class dict</text>
<rect class="bx" x="20" y="32" width="140" height="36" rx="5"/><text class="mono s" x="90" y="55" text-anchor="middle">function m</text>
<path class="ln" d="M160,50 H186" marker-end="url(#d013c)"/>
<rect class="bxa" x="190" y="32" width="140" height="36" rx="5"/><text class="mono s" x="260" y="55" text-anchor="middle">__get__(c, C)</text>
<path class="ln" d="M330,50 H356" marker-end="url(#d013c)"/>
<rect class="bxo" x="360" y="32" width="100" height="36" rx="5"/><text class="mono s" x="410" y="55" text-anchor="middle">bound method</text>
<text class="s m" x="20" y="90">c.m(1) → m(c, 1) ✓</text>
<text class="h" x="20" y="130">decorator instance in the class dict</text>
<rect class="bx" x="20" y="142" width="140" height="36" rx="5"/><text class="mono s" x="90" y="165" text-anchor="middle">CountCalls(f)</text>
<path class="ln" d="M160,160 H186" marker-end="url(#d013c)"/>
<rect class="bxw" x="190" y="142" width="140" height="36" rx="5"/><text class="mono s" x="260" y="165" text-anchor="middle">no __get__</text>
<path class="ln" d="M330,160 H356" marker-end="url(#d013c)"/>
<rect class="bxw" x="360" y="142" width="100" height="36" rx="5"/><text class="mono s" x="410" y="165" text-anchor="middle">instance</text>
<text class="s wa" x="20" y="200">c.m(1) → __call__(1) → f(1) ✗ missing self</text>
<path class="la dash" d="M90,210 V232 H250" marker-end="url(#d013d)"/>
<rect class="bxo" x="190" y="236" width="140" height="36" rx="5"/><text class="mono s" x="260" y="259" text-anchor="middle">add __get__</text>
<path class="ln" d="M330,254 H356" marker-end="url(#d013c)"/>
<rect class="bxo" x="360" y="236" width="100" height="36" rx="5"/><text class="mono s" x="410" y="259" text-anchor="middle">partial</text>
<text class="s ok" x="20" y="300">c.m(1) → __get__(c) → __call__(c, 1) ✓</text>
</svg>
<figcaption>A function binds itself to the instance; a decorator instance only does if it implements __get__.</figcaption>
</figure>

This descriptor detail also explains decorator-order bugs on methods. `@property` on top of `@lru_cache` works because `property` receives the cached function as `fget`; `@lru_cache` on top of `@property` fails at class-creation time because a `property` object is not callable.

## Pitfalls

- **Forgetting the return value.** A wrapper that calls `f()` but does not `return` it turns every result into `None`.
- **Forgetting to forward arguments.** The wrapper must accept and pass `*args, **kwargs`, or the decorated function's signature stops working.
- **Losing metadata.** Without `functools.wraps`, `__name__`, `__doc__`, annotations and `inspect.signature` describe the wrapper, not the function.
- **Late binding in a loop.** A wrapper defined in a loop closes over the loop variable's single cell; three wrappers made in `for i in range(3)` all see `i == 2`. Fix with a default argument (`def g(i=i)`) or a factory call per iteration.
- **Recursion goes through the wrapper.** Once the name is rebound, `fact` inside `fact` resolves to the wrapper, so a call counter on `fact(5)` sees 5 calls, not 1. That is usually what you want, but it changes cost and tracebacks.
- **Async and generators.** A synchronous wrapper around an `async def` returns a coroutine but is not a coroutine function: `inspect.iscoroutinefunction` is `False`, which breaks frameworks that check it. Generator wrappers similarly lose `isgeneratorfunction`.
- **`@deco` vs `@deco()`.** The first passes the function; the second calls the decorator with no arguments and uses its result as the decorator. Decide which form each decorator supports, or support both explicitly.
- **Order matters when stacking.** The top decorator is applied last and sees the result of all the ones below it. `@app.route` above `@login_required` is a different program from the reverse.
- **Caches on methods keep `self` alive.** `@lru_cache` keys on every argument, including `self`, and holds the arguments until evicted, so cached methods pin their instances. The docs state this; a module-level cached function or `@cached_property` avoids it.
- **Decorator side effects happen at import time.** Registration, route wiring and validation in a decorator body run when the module is imported, once, even if the function is never called.
- **Class decorators may not return a class.** `@singleton` can replace `A` with an instance; code that later does `A()` or `isinstance(x, A)` breaks. A class decorator is a rebind like any other.

## The single fact

`@deco` is a call and a rebind executed at definition time: `f = deco(f)` for the plain form, `f = deco(arg)(f)` for the factory form, and the same thing for classes. Everything else follows from what that callable returns — a wrapper (with closure or instance state), a descriptor-aware object for methods, or the original object for registration-style decorators.

## Source list

1. [PEP 318 — Decorators for Functions and Methods](https://peps.python.org/pep-0318/) — the `@` syntax, equivalence to `dec2(dec1(func))`, factory form, bottom-up order.
2. [Python Language Reference, 8.7 Function definitions](https://docs.python.org/3/reference/compound_stmts.html#function-definitions) — decorator expressions evaluated at definition, callable invoked with the function, returned value bound, no temporary binding.
3. [Python Glossary](https://docs.python.org/3/glossary.html) — decorator as syntactic sugar; descriptor definition.
4. [Descriptor HowTo Guide](https://docs.python.org/3/howto/descriptor.html) — functions as non-data descriptors returning bound methods; `classmethod`/`staticmethod`/`property` as descriptor objects; data vs non-data precedence.
5. [`functools` documentation](https://docs.python.org/3/library/functools.html) — `wraps`/`update_wrapper`, `__wrapped__`, `lru_cache` caching `self` and holding references.
6. [Real Python — Primer on Python Decorators](https://realpython.com/primer-on-python-decorators/) — canonical wrapper, stacking, class decorators, `wraps`, state in decorators.
7. [PEP 3129 — Class Decorators](https://peps.python.org/pep-3129/) and [PEP 614 — Relaxing Grammar Restrictions On Decorators](https://peps.python.org/pep-0614/) — class semantics and arbitrary decorator expressions.
8. [`contextlib` documentation](https://docs.python.org/3/library/contextlib.html) — `@contextmanager` / `ContextDecorator` as a decorator built from a generator.
9. Local CPython 3.10 probes (`dis.dis`, `ast.dump`, stacking order, late binding, descriptor binding, `lru_cache` on methods, async wrapper) used to confirm the mechanism on the running interpreter.

# 031 — Functions as values

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A function in Python is a value. `def f(): ...` creates a function object and binds it to the name `f`, exactly the way `x = 3` binds an int. The object lives on the heap, has a type (`function`), an identity, a `repr`, a `__dict__`, and it can be stored in a list, passed to another function, returned from one, put in a dict, compared and hashed.

The classical name for this is **first-class functions**. Christopher Strachey introduced first- and second-class objects in the 1960s, contrasting ALGOL procedures (which could only appear in a call) with real numbers (which could be assigned, passed and returned). Robin Popplestone's practical test lists four rights: an item can be an actual parameter, a returned result, the subject of an assignment, and tested for equality. Python functions have all four. That is the whole reason `sorted(xs, key=len)`, `map(f, xs)`, callbacks, decorators and dispatch tables need no special language support: they are ordinary uses of an ordinary value.

Two terms follow from it:

- **Higher-order function** (HOF): a function that takes a function as an argument, or returns one. `map`, `filter`, `sorted(..., key=...)` and any decorator qualify.
- **Callable**: any object that accepts `(...)`. A function, a method, a class, or an instance whose class defines `__call__`.

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="Three names on the left: square, alias and other. square and alias both point to the same function object, while other points to a different lambda object. So square is alias, but square is not other.">
<defs><marker id="d031a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A name is a reference, not the function</text>
<rect class="bx" x="20" y="48" width="110" height="34" rx="5"/>
<text class="mono" x="75" y="69.9" text-anchor="middle">square</text>
<rect class="bx" x="20" y="104" width="110" height="34" rx="5"/>
<text class="mono" x="75" y="125.9" text-anchor="middle">alias</text>
<rect class="bx" x="20" y="176" width="110" height="34" rx="5"/>
<text class="mono" x="75" y="197.9" text-anchor="middle">other</text>
<rect class="bxa" x="250" y="52" width="190" height="44" rx="6"/>
<text class="mono s" x="345" y="79.2" text-anchor="middle">&lt;function square&gt;</text>
<rect class="bxa" x="250" y="180" width="190" height="44" rx="6"/>
<text class="mono s" x="345" y="207.2" text-anchor="middle">&lt;function &lt;lambda&gt;&gt;</text>
<path class="ln" d="M130,65 H248" marker-end="url(#d031a)"/>
<path class="ln" d="M130,121 H200 V80 H248" marker-end="url(#d031a)"/>
<path class="ln" d="M130,193 H248" marker-end="url(#d031a)"/>
<text class="s ok" x="345" y="112" text-anchor="middle">square is alias → True</text>
<text class="s wa" x="345" y="240" text-anchor="middle">square is other → False</text>
</svg>
<figcaption>Two names can point at one function object: rebinding one name does not move the other.</figcaption>
</figure>

## How it works inside

### `def` is an assignment

The compiler turns the body into a **code object** (a constant), and the `def` statement into three steps: load that code object, build a function object from it, store it under the name. `dis` shows it on Python 3.10:

```text
  1           0 LOAD_CONST               0 (<code object f at ...>)
              2 LOAD_CONST               1 ('f')
              4 MAKE_FUNCTION            0
              6 STORE_NAME               0 (f)
```

A call is then just a name lookup plus a call:

```text
  1           0 LOAD_NAME                0 (f)
              2 LOAD_CONST               0 (3)
              4 CALL_FUNCTION            1
```

CPython's own header states the consequence: "Function objects are created by the execution of the 'def' statement... There is one code object per source code 'fragment', but each code object can be referenced by zero or many function objects depending only on how many times the 'def' statement in the source was executed so far." A factory such as `make_adder` therefore shares one code object across every function it returns, while each returned function owns its own closure cells (`a5.__code__ is a7.__code__` is `True`; `a5.__closure__[0] is a7.__closure__[0]` is `False`).

### What is inside a function object

A Python function is a `PyFunctionObject`. Its C fields are exposed as readable attributes:

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A function object on the left with seven fields: code, globals, defaults, keyword defaults, closure, dict and name. Each points to what it holds: a code object, the live module globals, the tuple (2,), the dict c equals 3, closure cells or None, an attribute dict, and just the name string.">
<defs><marker id="d031b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What a function object holds</text>
<rect class="bx" x="30" y="46" width="130" height="28" rx="4"/>
<text class="mono s" x="95" y="64.2" text-anchor="middle">__code__</text>
<rect class="bx" x="30" y="84" width="130" height="28" rx="4"/>
<text class="mono s" x="95" y="102.2" text-anchor="middle">__globals__</text>
<rect class="bx" x="30" y="122" width="130" height="28" rx="4"/>
<text class="mono s" x="95" y="140.2" text-anchor="middle">__defaults__</text>
<rect class="bx" x="30" y="160" width="130" height="28" rx="4"/>
<text class="mono s" x="95" y="178.2" text-anchor="middle">__kwdefaults__</text>
<rect class="bx" x="30" y="198" width="130" height="28" rx="4"/>
<text class="mono s" x="95" y="216.2" text-anchor="middle">__closure__</text>
<rect class="bx" x="30" y="236" width="130" height="28" rx="4"/>
<text class="mono s" x="95" y="254.2" text-anchor="middle">__dict__</text>
<rect class="bx" x="30" y="274" width="130" height="28" rx="4"/>
<text class="mono s" x="95" y="292.2" text-anchor="middle">__name__</text>
<rect class="bxa" x="250" y="46" width="210" height="28" rx="4"/>
<text class="mono s" x="355" y="64.2" text-anchor="middle">&lt;code object f&gt;</text>
<rect class="bxa" x="250" y="84" width="210" height="28" rx="4"/>
<text class="s" x="355" y="102.2" text-anchor="middle">module globals (live dict)</text>
<rect class="bxa" x="250" y="122" width="210" height="28" rx="4"/>
<text class="mono s" x="355" y="140.2" text-anchor="middle">(2,)</text>
<rect class="bxa" x="250" y="160" width="210" height="28" rx="4"/>
<text class="mono s" x="355" y="178.2" text-anchor="middle">{'c': 3}</text>
<rect class="bxa" x="250" y="198" width="210" height="28" rx="4"/>
<text class="s" x="355" y="216.2" text-anchor="middle">cells, or None</text>
<rect class="bxa" x="250" y="236" width="210" height="28" rx="4"/>
<text class="mono s" x="355" y="254.2" text-anchor="middle">{'tag': 'a'}</text>
<rect class="bxa" x="250" y="274" width="210" height="28" rx="4"/>
<text class="s" x="355" y="292.2" text-anchor="middle">'f' (metadata only)</text>
<path class="ln" d="M160,60 H248" marker-end="url(#d031b)"/>
<path class="ln" d="M160,98 H248" marker-end="url(#d031b)"/>
<path class="ln" d="M160,136 H248" marker-end="url(#d031b)"/>
<path class="ln" d="M160,174 H248" marker-end="url(#d031b)"/>
<path class="ln" d="M160,212 H248" marker-end="url(#d031b)"/>
<path class="ln" d="M160,250 H248" marker-end="url(#d031b)"/>
<path class="ln" d="M160,288 H248" marker-end="url(#d031b)"/>
<text class="s m" x="20" y="322">def fills them once; every call reads them</text>
</svg>
<figcaption>The code object is shared by every function built from the same def; globals is a pointer to the module dict, not a copy; defaults and closure cells belong to this function object.</figcaption>
</figure>

Most fields are writable, which is why introspection and monkey-patching work: `f.__defaults__ = (10,)` changes later calls, and `g.__code__ = h.__code__` changes what `g` executes. `__globals__` is read-only (`AttributeError: readonly attribute`). Because it points at the live module dict, a function always sees the current global bindings:

```python
G = 1
def reads_g(): return G

G = 2                        # reads_g() -> 2
reads_g.__globals__["G"] = 3  # reads_g() -> 3
```

### Names are references

`alias = square` does not copy the function; it adds a second name for the same object. Rebinding `square = other` only moves the name `square`; `alias` still calls the original. `del square` removes the name, not the object: as long as another reference exists, the function stays alive. Lifetime is reference counting, like every other Python object.

### The call protocol

`x(...)` does not care what `x` is. It asks the type for a call slot:

| object | what happens on `x(...)` |
|---|---|
| function or lambda | `function.__call__` runs the code object in its globals |
| class | `type.__call__` runs `__new__`, then `__init__` |
| instance | `__call__` defined on its class |
| bound method | `method.__call__` passes `__self__` first |
| `functools.partial` | prepends the frozen args and keywords |
| builtin like `len` | a C function pointer |

`callable(x)` is just a check for that slot. A bound method is a temporary object: `c.m is c.m` is `False` because each attribute access builds a new `method`, but `c.m == c.m` is `True` because both wrap the same function and instance (and their hashes match, so `{c.m, c.m}` has one element).

## Code that runs

A dispatch table, a pipeline and a closure, all made of plain values:

```python
import operator

ops = {"add": operator.add, "mul": operator.mul, "max": max}

def apply(kind, *args):
    return ops[kind](*args)

print(apply("add", 2, 3))      # 5
print(apply("mul", 2, 3))      # 6
print(apply("max", 4, 9, 1))   # 9

def pipeline(value, steps):
    for step in steps:
        value = step(value)
    return value

clean = [str.strip, str.lower, lambda s: s.replace(" ", "-")]
print(pipeline("  Hello World  ", clean))   # hello-world

def make_adder(n):
    return lambda x: x + n

add5 = make_adder(5)
print(add5(10))                            # 15
print(add5(1), make_adder(100)(1))          # 6 101
```

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="A key string mul on the left goes into a table of functions with rows add, mul and max. The mul row points to operator.mul, which is called with 2 and 3 and returns 6.">
<defs><marker id="d031c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A dict of functions is a dispatch table</text>
<rect class="bx" x="20" y="104" width="80" height="32" rx="4"/>
<text class="mono" x="60" y="125.9" text-anchor="middle">"mul"</text>
<rect class="bx" x="120" y="50" width="150" height="150" rx="6"/>
<text class="s m" x="195" y="44" text-anchor="middle">ops</text>
<rect class="bx" x="130" y="62" width="130" height="30"/>
<text class="mono s" x="195" y="82.2" text-anchor="middle">add</text>
<rect class="bx" x="130" y="102" width="130" height="30"/>
<text class="mono s" x="195" y="122.2" text-anchor="middle">mul</text>
<rect class="bx" x="130" y="142" width="130" height="30"/>
<text class="mono s" x="195" y="162.2" text-anchor="middle">max</text>
<path class="ln" d="M100,120 H118" marker-end="url(#d031c)"/>
<rect class="bxa" x="310" y="102" width="130" height="34" rx="4"/>
<text class="mono s" x="375" y="124" text-anchor="middle">operator.mul</text>
<path class="ln" d="M270,120 H308" marker-end="url(#d031c)"/>
<text class="s m" x="289" y="112" text-anchor="middle">lookup</text>
<rect class="bxo" x="310" y="170" width="130" height="34" rx="4"/>
<text class="l" x="375" y="193" text-anchor="middle">6</text>
<path class="ln" d="M375,136 V168" marker-end="url(#d031c)"/>
<text class="s m" x="385" y="156">call(2, 3)</text>
<text class="s m" x="20" y="230">the key picks the function; no if/elif chain</text>
</svg>
<figcaption>The dict holds function objects as values; a string key selects one and the parentheses call it.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 460 330" role="img" aria-label="A string with spaces goes through str.strip, then str.lower, then a replace of spaces by dashes. The value after each step is shown on the right: Hello World, hello world, and finally hello-world in a highlighted result box.">
<defs><marker id="d031d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A list of functions is a pipeline</text>
<rect class="bxa" x="30" y="38" width="160" height="34" rx="4"/>
<text class="mono s" x="110" y="60" text-anchor="middle">"  Hello World  "</text>
<rect class="bx" x="30" y="92" width="160" height="30" rx="4"/>
<text class="mono s" x="110" y="112" text-anchor="middle">str.strip</text>
<path class="ln" d="M110,72 V90" marker-end="url(#d031d)"/>
<text class="s ok" x="210" y="112">→ "Hello World"</text>
<rect class="bx" x="30" y="142" width="160" height="30" rx="4"/>
<text class="mono s" x="110" y="162" text-anchor="middle">str.lower</text>
<path class="ln" d="M110,122 V140" marker-end="url(#d031d)"/>
<text class="s ok" x="210" y="162">→ "hello world"</text>
<rect class="bx" x="30" y="192" width="160" height="30" rx="4"/>
<text class="mono s" x="110" y="212" text-anchor="middle">s.replace(" ", "-")</text>
<path class="ln" d="M110,172 V190" marker-end="url(#d031d)"/>
<text class="s ok" x="210" y="212">→ "hello-world"</text>
<path class="ln" d="M110,222 V240" marker-end="url(#d031d)"/>
<rect class="bxo" x="30" y="242" width="160" height="34" rx="4"/>
<text class="mono s" x="110" y="264" text-anchor="middle">"hello-world"</text>
<text class="s m" x="210" y="264">the return value</text>
<text class="s m" x="20" y="310">each step is just a value in a list</text>
</svg>
<figcaption>The same value flows through the list; each element is a callable, and the loop does not know or care which one.</figcaption>
</figure>

## Patterns that fall out of it

- **Dispatch table** instead of an `if/elif` chain: `handler = table.get(kind, default)`, then `handler(x)`.
- **Callback / strategy**: behaviour passed as an argument: `sorted(rows, key=lambda r: r["score"])`, `button.on_click(save)`, `model.register_forward_hook(hook)`.
- **Decorator**: `@log def f()` is exactly `f = log(f)`; the name is rebound to the wrapper, and `functools.wraps` copies `__name__`, `__doc__`, `__dict__` and sets `__wrapped__`.
- **Closure / factory**: return a function that remembers `n` in a cell.
- **Partial application**: `functools.partial(int, base=2)` is a callable object with `.func`, `.args`, `.keywords`; `int2("101")` is `5`.
- **Registry**: `REGISTRY[name] = fn` inside a decorator, then `REGISTRY[name](...)` later.

## Pitfalls

**1. Late binding in a loop.** All the lambdas read the same variable, so they all see its final value:

```python
fs = [lambda: i for i in range(3)]
print([f() for f in fs])        # [2, 2, 2]
fs = [lambda i=i: i for i in range(3)]
print([f() for f in fs])        # [0, 1, 2]
```

The default argument `i=i` is evaluated when each lambda is defined, so each one gets its own local `i`. `functools.partial(lambda i: i, i)` fixes it the same way. Inside a function the shared variable is one closure cell; at module level it is one global name. Either way, the lambda captures the *variable*, not the value.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="Top: three lambdas created in a loop all point to one shared binding i equal to 2, so calling them gives 2, 2, 2. Bottom: with the default argument i=i each lambda gets its own binding, i equal to 0, 1 and 2, so calling them gives 0, 1, 2.">
<defs><marker id="d031e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One loop variable, one shared binding</text>
<text class="mono s" x="20" y="46">fs = [lambda: i for i in range(3)]</text>
<rect class="bx" x="20" y="60" width="80" height="32" rx="4"/>
<text class="s mono" x="60" y="80.2" text-anchor="middle">lambda 1</text>
<rect class="bx" x="120" y="60" width="80" height="32" rx="4"/>
<text class="s mono" x="160" y="80.2" text-anchor="middle">lambda 2</text>
<rect class="bx" x="220" y="60" width="80" height="32" rx="4"/>
<text class="s mono" x="260" y="80.2" text-anchor="middle">lambda 3</text>
<rect class="bxw" x="140" y="150" width="140" height="34" rx="4"/>
<text class="mono" x="210" y="171.9" text-anchor="middle">i = 2</text>
<rect class="bxa" x="320" y="150" width="140" height="34" rx="4"/>
<text class="mono" x="390" y="171.9" text-anchor="middle">[2, 2, 2]</text>
<path class="ln" d="M60,92 V130 H180 V148" marker-end="url(#d031e)"/>
<path class="ln" d="M160,92 V148" marker-end="url(#d031e)"/>
<path class="ln" d="M260,92 V130 H200 V148" marker-end="url(#d031e)"/>
<path class="ln" d="M280,167 H318" marker-end="url(#d031e)"/>
<text class="s m" x="210" y="205" text-anchor="middle">all three read the same name</text>
<path class="gr dash" d="M20,230 H460"/>
<text class="h" x="20" y="258">Default argument: one binding per lambda</text>
<text class="mono s" x="20" y="282">fs = [lambda i=i: i for i in range(3)]</text>
<rect class="bx" x="20" y="296" width="80" height="32" rx="4"/>
<text class="s mono" x="60" y="316.2" text-anchor="middle">lambda 1</text>
<rect class="bx" x="120" y="296" width="80" height="32" rx="4"/>
<text class="s mono" x="160" y="316.2" text-anchor="middle">lambda 2</text>
<rect class="bx" x="220" y="296" width="80" height="32" rx="4"/>
<text class="s mono" x="260" y="316.2" text-anchor="middle">lambda 3</text>
<rect class="bxo" x="20" y="356" width="80" height="30" rx="4"/>
<text class="mono s" x="60" y="375.2" text-anchor="middle">i = 0</text>
<rect class="bxo" x="120" y="356" width="80" height="30" rx="4"/>
<text class="mono s" x="160" y="375.2" text-anchor="middle">i = 1</text>
<rect class="bxo" x="220" y="356" width="80" height="30" rx="4"/>
<text class="mono s" x="260" y="375.2" text-anchor="middle">i = 2</text>
<rect class="bxa" x="320" y="356" width="140" height="30" rx="4"/>
<text class="mono s" x="390" y="375.2" text-anchor="middle">[0, 1, 2]</text>
<path class="ln" d="M60,328 V354" marker-end="url(#d031e)"/>
<path class="ln" d="M160,328 V354" marker-end="url(#d031e)"/>
<path class="ln" d="M260,328 V354" marker-end="url(#d031e)"/>
</svg>
<figcaption>The loop makes one binding, so every lambda reads the final value; a default argument turns the value into a new local binding per lambda.</figcaption>
</figure>

**2. Default arguments are evaluated once**, when the `def` runs:

```python
def append_to(x, acc=[]):
    acc.append(x)
    return acc

append_to(1), append_to(2)   # ([1, 2], [1, 2]) -- the same list
```

Use `acc=None`, then `acc = [] if acc is None else acc`.

**3. Recursion goes through the global name.** `fact` calls the name `fact`, not itself:

```python
keep, fact = fact, None
keep(5)   # TypeError: 'NoneType' object is not callable
```

Aliasing does not save a recursive function from its own name being rebound.

**4. `==` on functions is identity.** Two lambdas with the same body are never equal, and `{f, g, alias_of_f}` has two elements, not three. Use `is` when you mean the same object.

**5. Attributes live on the object, not the name.** `f.tag = "a"` is visible through every alias. Builtins do not accept attributes at all: `len.calls = 0` raises `AttributeError: 'builtin_function_or_method' object has no attribute 'calls'`.

**6. Rebinding is not mutating.** A decorator's `f = wrapper(f)` leaves the original alive if something else still references it. `f.__name__ = "x"` changes metadata only; the name `f` still binds the same object.

**7. A lambda has no name.** `__name__` is `<lambda>`, which is what tracebacks and logs show; assigning it to a variable does not change that. Use `def` when the function will be read in an error message.

**8. Bound methods are recreated on every access.** `c.m is c.m` is `False`. Cache `c.m` once, or cache `C.m` plus the instance, not the method object.

## The single fact

**A Python function is an ordinary heap object created and bound by `def`; the language gives it no special status beyond being callable, so storing, passing, returning, hashing and comparing it are normal object operations. Everything functional in Python follows from that one fact.**

## Source list

1. `docs.python.org/3/reference/datamodel.html` — function object attributes (`__code__`, `__globals__`, `__closure__`, `__defaults__`, `__kwdefaults__`, `__dict__`), instance methods, callable types
2. `docs.python.org/3/faq/programming.html` — late binding in loops, shared default values, the dispatch-dict idiom, how to make a higher-order function
3. `peps.python.org/pep-0232` — function attributes: `__dict__`, the bound-method caveat
4. `github.com/python/cpython` `Include/cpython/funcobject.h` — the field layout, `def` creates function objects, one code object shared by many functions
5. `docs.python.org/3/library/functools.html` — `partial` and its `.func`/`.args`/`.keywords`, `wraps`, higher-order helpers
6. `docs.python.org/3/library/types.html` — `types.FunctionType` / `LambdaType`
7. `en.wikipedia.org/wiki/First-class_citizen` — Strachey's first vs second class, Popplestone's four rights
8. `en.wikipedia.org/wiki/Higher-order_function` — HOF definition: takes or returns a function
9. `realpython.com/python-functional-programming` — functions as first-class citizens in Python

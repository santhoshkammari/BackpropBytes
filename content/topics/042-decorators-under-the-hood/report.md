# 042 — Decorators Under the Hood

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A decorator is a **callable object** that takes a function or class and returns a wrapper. The magic is syntactic sugar: `@decorator` is exactly `say_whee = decorator(say_whee)`. With arguments, it becomes a factory: `@decorator(arg)` is `say_whee = decorator(arg)(say_whee)` — the compiler calls the decorator *first* with the arguments, then calls the result *with the decorated object*. There are two modes, and two implementations of each.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Before decoration the name say_whee points to the original function. After say_whee = decorator(say_whee) the name points to wrapper, which keeps the original function in its closure."><title>Before decoration the name say_whee points to the original function. After say_whee = decorator(say_whee) the name points to wrapper, which keeps the original function in its closure.</title><desc>After decoration the name points to the wrapper, and the wrapper keeps the original function in its closure.</desc>
<defs><marker id="d059a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d059b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Before</text>
<rect class="bx" x="20" y="38" width="110" height="34" rx="5"/><text class="mono" x="75" y="60" text-anchor="middle">say_whee</text>
<path class="ln" d="M130,55 H196" marker-end="url(#d059a)"/>
<rect class="bxo" x="200" y="38" width="200" height="34" rx="5"/><text x="300" y="60" text-anchor="middle">original function</text>
<text class="mono s" x="240" y="104" text-anchor="middle">say_whee = decorator(say_whee)</text>
<path class="la" d="M240,112 V130" marker-end="url(#d059b)"/>
<text class="h" x="20" y="150">After</text>
<rect class="bx" x="20" y="166" width="110" height="34" rx="5"/><text class="mono" x="75" y="188" text-anchor="middle">say_whee</text>
<path class="la" d="M130,183 H196" marker-end="url(#d059b)"/>
<rect class="bxa" x="200" y="160" width="200" height="68" rx="5"/><text class="mono" x="300" y="181" text-anchor="middle">wrapper()</text>
<rect class="bx" x="214" y="192" width="172" height="26" rx="4"/><text class="s" x="300" y="210" text-anchor="middle">closure: func</text>
<path class="ln" d="M300,218 V250" marker-end="url(#d059a)"/>
<rect class="bxo" x="200" y="252" width="200" height="34" rx="5"/><text x="300" y="274" text-anchor="middle">original function</text>
</svg>
<figcaption>After decoration the name points to the wrapper, and the wrapper keeps the original function in its closure.</figcaption>
</figure>

---

## Deep reads

### Source 1: Real Python Primer — the canonical wrapper
**URL:** https://realpython.com/primer-on-python-decorators/

- The canonical implementation: `def decorator(func): def wrapper(): ...; return wrapper`. The decoration line is `say_whee = decorator(say_whee)` — `say_whee` points to `wrapper()`, which holds the original `func` in its closure.
- `@decorator` is syntactic sugar for that assignment.
- **Multiple decorators stack on one function**: the topmost decorator wraps the next one, so order matters. `@a @b @c def f()` applies `c` first, then `b`, then `a`.
- **Class decorators**: `@dataclass` on a class is the same shape — `PlayingCard = dataclass(PlayingCard)`. A class decorator receives the class and returns a new object. `@timer` on a class only times `__init__` (the call to `TimeWaster(1000)`), **not** the methods.
- Built-ins: `@classmethod`, `@staticmethod`, `@property` are decorators. Class decorators are "a simpler alternative to some use cases of metaclasses."

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three nested boxes: the wrapper from a holds the wrapper from b, which holds the wrapper from c, which holds the original f. They are built inside out, c first, and a call goes in from a to f."><title>Three nested boxes: the wrapper from a holds the wrapper from b, which holds the wrapper from c, which holds the original f. They are built inside out, c first, and a call goes in from a to f.</title><desc>c wraps f first and a wraps last, so a call to f enters the wrapper from a first and reaches the original f last.</desc>
<text class="h mono" x="20" y="24">@a @b @c def f()</text>
<rect class="bx" x="20" y="38" width="272" height="200" rx="6"/><text class="s" x="30" y="56">wrapper from a, made 3rd</text>
<rect class="bx" x="36" y="66" width="240" height="162" rx="6"/><text class="s" x="46" y="84">wrapper from b, made 2nd</text>
<rect class="bxa" x="52" y="94" width="208" height="124" rx="6"/><text class="s" x="62" y="112">wrapper from c, made 1st</text>
<rect class="bxo" x="70" y="126" width="172" height="76" rx="6"/><text x="156" y="160" text-anchor="middle">f (original)</text><text class="s m" x="156" y="182" text-anchor="middle">innermost</text>
<text class="h" x="312" y="56">Built inside out:</text>
<text class="mono" x="312" y="82">1. f = c(f)</text>
<text class="mono" x="312" y="106">2. f = b(f)</text>
<text class="mono" x="312" y="130">3. f = a(f)</text>
<text class="h" x="312" y="170">Call goes in:</text>
<text class="mono ac" x="312" y="196">a → b → c → f</text>
</svg>
<figcaption>c wraps f first and a wraps last, so a call to f enters the wrapper from a first and reaches the original f last.</figcaption>
</figure>

### Source 2: Decorator modes 1 and 2 — the mechanism
**URL:** https://noclevercode.svbtle.com/python-decorators-and-diversions

- **The mechanism:** "The compiler takes the completed definition and passes it as an argument to the decorator, and the decorator returns a function or class, which the original token points to."
- **Mode 1** (`@decorator`, no arguments): the mechanism calls the decorator function or creates a decorator-class instance, passing the object-to-be-decorated as the sole argument. Result: a callable wrapper.
- **Mode 2** (`@decorator()`): the mechanism calls the decorator with the arguments, gets a callable object, calls it immediately with the object-to-be-decorated, and the result of the *second* call is the callable wrapper.
- **Function implementation, Mode 1:** `decorator(a_function)` → `wrapper`. **Mode 2:** `decorator(param)` → `outer_wrapper` → `inner_wrapper` (a 3-level chain: factory → decorator → wrapper).
- **Class implementation, Mode 1:** `__init__(self, a_function)` stores the function, `__call__` is the wrapper. **Mode 2:** `__init__(param)` stores the param, `__call__(a_function)` returns `wrapper`.
- Decorating a class wraps the class; a class wrapper must create new instances when the user calls `ClassName()`. A robust "super decorator" must detect the mode *and* the target type (function vs class).

<figure class="dg">
<svg viewBox="0 0 490 245" role="img" aria-label="Mode 1: decorator(func) gives the wrapper in one call. Mode 2: decorator(arg) gives a factory, then factory(func) gives the wrapper, two calls."><title>Mode 1: decorator(func) gives the wrapper in one call. Mode 2: decorator(arg) gives a factory, then factory(func) gives the wrapper, two calls.</title><desc>Without arguments the decorator is called once; with arguments the first call returns a factory and the second call returns the wrapper.</desc>
<defs><marker id="d059c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d059d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Mode 1: @decorator, one call</text>
<text class="s m" x="20" y="60">call 1</text>
<rect class="bx" x="80" y="38" width="64" height="34" rx="5"/><text class="mono" x="112" y="60" text-anchor="middle">func</text>
<path class="ln" d="M144,55 H176" marker-end="url(#d059c)"/>
<rect class="bxa" x="180" y="38" width="150" height="34" rx="5"/><text class="mono" x="255" y="60" text-anchor="middle">decorator(func)</text>
<path class="ln" d="M330,55 H366" marker-end="url(#d059c)"/>
<rect class="bxo" x="370" y="38" width="100" height="34" rx="5"/><text class="mono" x="420" y="60" text-anchor="middle">wrapper</text>
<text class="h" x="20" y="112">Mode 2: @decorator(arg), two calls</text>
<text class="s m" x="20" y="148">call 1</text>
<rect class="bx" x="80" y="126" width="64" height="34" rx="5"/><text class="mono" x="112" y="148" text-anchor="middle">arg</text>
<path class="ln" d="M144,143 H176" marker-end="url(#d059c)"/>
<rect class="bxa" x="180" y="126" width="150" height="34" rx="5"/><text class="mono" x="255" y="148" text-anchor="middle">decorator(arg)</text>
<path class="ln" d="M330,143 H366" marker-end="url(#d059c)"/>
<rect class="bx" x="370" y="126" width="100" height="34" rx="5"/><text class="mono" x="420" y="148" text-anchor="middle">factory</text>
<path class="la" d="M420,160 V176 H255 V190" marker-end="url(#d059d)"/>
<text class="s m" x="20" y="214">call 2</text>
<rect class="bx" x="80" y="192" width="64" height="34" rx="5"/><text class="mono" x="112" y="214" text-anchor="middle">func</text>
<path class="ln" d="M144,209 H176" marker-end="url(#d059c)"/>
<rect class="bxa" x="180" y="192" width="150" height="34" rx="5"/><text class="mono" x="255" y="214" text-anchor="middle">factory(func)</text>
<path class="ln" d="M330,209 H366" marker-end="url(#d059c)"/>
<rect class="bxo" x="370" y="192" width="100" height="34" rx="5"/><text class="mono" x="420" y="214" text-anchor="middle">wrapper</text>
</svg>
<figcaption>Without arguments the decorator is called once; with arguments the first call returns a factory and the second call returns the wrapper.</figcaption>
</figure>

### Source 3: Class vs function decorators — the callable-object view
**URL:** https://stackoverflow.com/questions/10294014/python-decorator-best-practice-using-a-class-vs-a-function

- "A decorator is simply a callable object that takes a function as its input parameter." Python lets you build callables beyond functions.
- `my_decorator(foo)` calls `__init__`, which stores `foo` in the instance (`self.view_func`). If the class implements `__call__`, instances are callable.
- **How state is held:** with functions, state lives in the enclosing function's variables and is accessed as `nonlocal` by the wrapper. With classes, state is kept as **instance variables** — explicit and more readable.
- The hybrid: a factory function returns a class instance (`MyDecorator(func, param1, param2)`), with `__call__` as the wrapper.

## The single fact

The decorator contract: **one call** (no arguments: `decorator(func)` → wrapper) or **two calls** (arguments: `decorator(arg)` → `decorator_factory`, then `decorator_factory(func)` → wrapper). Class decorators keep state in `self`; function decorators keep it in the enclosing scope via `nonlocal`. Stacking order applies the topmost decorator last.

## Source list

1. `realpython-primer.md` — the canonical wrapper, stacking order, class decorators and built-ins
2. `decorator-modes.md` — Mode 1 (one call) and Mode 2 (two calls), class and function implementations for each
3. `stack-overflow-class-vs-function.md` — the callable-object view: `nonlocal` closure state vs instance variables

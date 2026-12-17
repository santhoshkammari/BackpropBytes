# 042 — Decorators Under the Hood

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A decorator is a **callable object** that takes a function or class and returns a wrapper. The magic is syntactic sugar: `@decorator` is exactly `say_whee = decorator(say_whee)`. With arguments, it becomes a factory: `@decorator(arg)` is `say_whee = decorator(arg)(say_whee)` — the compiler calls the decorator *first* with the arguments, then calls the result *with the decorated object*. There are two modes, and two implementations of each.

---

## Deep reads

### Source 1: Real Python Primer — the canonical wrapper
**URL:** https://realpython.com/primer-on-python-decorators/

- The canonical implementation: `def decorator(func): def wrapper(): ...; return wrapper`. The decoration line is `say_whee = decorator(say_whee)` — `say_whee` points to `wrapper()`, which holds the original `func` in its closure.
- `@decorator` is syntactic sugar for that assignment.
- **Multiple decorators stack on one function**: the topmost decorator wraps the next one, so order matters. `@a @b @c def f()` applies `c` first, then `b`, then `a`.
- **Class decorators**: `@dataclass` on a class is the same shape — `PlayingCard = dataclass(PlayingCard)`. A class decorator receives the class and returns a new object. `@timer` on a class only times `__init__` (the call to `TimeWaster(1000)`), **not** the methods.
- Built-ins: `@classmethod`, `@staticmethod`, `@property` are decorators. Class decorators are "a simpler alternative to some use cases of metaclasses."

### Source 2: Decorator modes 1 and 2 — the mechanism
**URL:** https://noclevercode.svbtle.com/python-decorators-and-diversions

- **The mechanism:** "The compiler takes the completed definition and passes it as an argument to the decorator, and the decorator returns a function or class, which the original token points to."
- **Mode 1** (`@decorator`, no arguments): the mechanism calls the decorator function or creates a decorator-class instance, passing the object-to-be-decorated as the sole argument. Result: a callable wrapper.
- **Mode 2** (`@decorator()`): the mechanism calls the decorator with the arguments, gets a callable object, calls it immediately with the object-to-be-decorated, and the result of the *second* call is the callable wrapper.
- **Function implementation, Mode 1:** `decorator(a_function)` → `wrapper`. **Mode 2:** `decorator(param)` → `outer_wrapper` → `inner_wrapper` (a 3-level chain: factory → decorator → wrapper).
- **Class implementation, Mode 1:** `__init__(self, a_function)` stores the function, `__call__` is the wrapper. **Mode 2:** `__init__(param)` stores the param, `__call__(a_function)` returns `wrapper`.
- Decorating a class wraps the class; a class wrapper must create new instances when the user calls `ClassName()`. A robust "super decorator" must detect the mode *and* the target type (function vs class).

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

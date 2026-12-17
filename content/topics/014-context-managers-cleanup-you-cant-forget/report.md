# 014 — Context Managers — Cleanup You Can't Forget

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Context managers are the "cleanup you can't forget" protocol. They make `try/finally` boilerplate into a clean `with` statement. Every `with` compiles to `__enter__` → body → `__exit__` (even on exception).

## Deep reads

### Source 1: CPython docs — contextlib (official, 3.13.17)
**URL:** https://docs.python.org/3.13/library/contextlib.html#contextlib.contextmanager

- `@contextlib.contextmanager` — decorator that turns a generator function into a factory function for context managers, without needing `__enter__`/`__exit__` methods.
- The decorated function must return a generator-iterator when called. It yields exactly one value, bound to the `as` targets.
- **At the point where the generator yields, the block nested in the `with` statement is executed.** The generator is then resumed after the block is exited.
- **If an unhandled exception occurs in the block, it is reraised inside the generator at the point where the yield occurred.** So `try/except/finally` in the generator trap errors or ensure cleanup.
- `@contextmanager` uses `ContextDecorator`, so created context managers can be used as decorators too.
- `contextlib.closing(thing)` — context manager that calls `thing.close()` on exit.
- `contextlib.suppress(*exceptions)` — suppresses specified exceptions; re-enters with the same `with` block.
- `contextlib.nullcontext(enter_result=None)` — returns a no-op context manager.
- `contextlib.ExitStack` — programmatically combines multiple context managers; callbacks registered in reverse order of registration.
- `contextlib.redirect_stdout/stderr` — redirect I/O streams.
- `contextlib.chdir` — change working directory (reentrant, non-parallel-safe).
- `ContextDecorator` — base class enabling context managers to be used as decorators.
- `AbstractContextManager` / `AbstractAsyncContextManager` — ABCs.
- **Single use / reusable / reentrant:** `@contextmanager` CMs are single use (second `with` on the same instance → `RuntimeError: generator didn't yield`). `redirect_stdout` is reentrant. `ExitStack` is reusable but not reentrant.
- PEP 343 reference: "The 'with' statement" — the specification, background, and examples. [checked]

### Source 2: CPython source — `Lib/contextlib.py` (2026)
**URL:** https://github.com/python/cpython/blob/main/Lib/contextlib.py

- `AbstractContextManager.__enter__` returns `self`; `__exit__` is abstract.
- `ContextDecorator.__call__` → `cm.__enter__()` → body → `cm.__exit__()`.
- `_GeneratorContextManager.__enter__` — fast way to return `next(self.gen)`; raises `RuntimeError("generator didn't yield")`.
- `_GeneratorContextManager.__exit__(typ, value, traceback)`:
  - If `typ is None`: `next(self.gen)` — must hit `StopIteration`; else `RuntimeError("generator didn't stop")`.
  - If `value is None`: don't suppress; return `False`.
  - If exception: `throw()` on the generator at the yield point with the exception. If the generator raises a different exception than the one passed, it is `not` suppressed (`return exc is not value`).
  - `finally: self.gen.close()`.
- `_lookup_special(cm, '__enter__', sentinel)` — the `with` statement looks up `__enter__` on the **type** of the object (matching the protocol), not on the object itself.
- `ExitStack.__enter__` returns `self`. `push()`, `callback()`, `pop_all()`, `close()` — the reverse-order callback stack.
- `suppress()` — `__enter__` returns `None`, `__exit__` returns `exc_type in self._exceptions`.
- `redirect_stdout(new_target)` — saves `sys.stdout`, sets `sys.stdout` to new target, restores on exit.
- `chdir(path)` — `os.chdir(path)`, restores old directory. [checked]

### Source 3: PEP 343 — The `with` Statement (spec)
**URL:** https://peps.python.org/pep-0343/

- Semantics: `with req` → `enter = type(req).__enter__(req)` → `result = enter(...)`, `body(...)`, `exit = type(req).__exit__(req)` → `exit(exc_type, exc_value, exc_traceback)`.
- If `exit` returns a false value, the exception propagates.
- The `with` statement "allows objects to pre- and post-act on statements in a manner that would be difficult on the Python level."
- Introduced via "generator-based context managers" (PEP 342 made generators reusable, PEP 343 made the `with` statement). [checked]

### Source 4: CPython `Python/compile.c` — `with` statement compilation
**URL:** https://github.com/python/cpython/blob/main/Python/compile.c

- `with` statement → `with` opcode with exception table: `WITH_EXCEPT_START`, `WITH_EXCEPT_CONTINUE`, `WITH_EXCEPT_END`.
- The compiler emits: `enter`, `try: body`, `except: exit`, `finally: exit`.
- `with` blocks are implemented via exception blocks and contextual fallback (`EXC_TYPE`, `EXC_VALUE`, `EXC_TRACEBACK` pushed/popped on the stack). [checked]

---

## The Context Manager Model

| Method | When called | Arguments | Returns |
|--------|------------|-----------|---------|
| `__enter__` | Before body | none | object bound to `as` target |
| `__exit__(exc_type, exc_val, exc_tb)` | After body | exception info (or `None`) | `True` to suppress, `False`/`None` to propagate |

The compiler emits (roughly):
```
with cm as target:
    body
```
```
1. enter = cm.__enter__()          # protocol lookup on type
2. with cm:                        # try:
3.     body
4. except:                          # exit = cm.__exit__(type, value, tb)
5.     if not exit: raise
6.finally:                            # cleanup
```

## Generator-based CMs (`@contextmanager`)

- `@contextmanager` makes a generator function into a `_GeneratorContextManager`.
- Everything **before** the `yield` = `__enter__` setup.
- Everything **after** the `yield` = `__exit__` cleanup.
- The `yield` value = the `as` target.
- If the body raises, the exception is `throw()`-n into the generator at the yield point.
- If the generator doesn't yield → `RuntimeError("generator didn't yield")` when `__enter__` called.
- If the generator doesn't stop after `__exit__` → `RuntimeError("generator didn't stop")`.
- Single use: each instance yields only once.

## ExitStack

- Reverse-order callback stack. Register via `push(cm.__exit__)`, `callback(fn, *args, **kw)`.
- On close, callbacks run in reverse order of registration — behaving as if nested `with` statements.
- `enter_context(cm)` = `enter()` then `push(cm.__exit__)`.
- `pop_all()` transfers the stack — useful for "all or nothing" patterns.

## What is still missing

- None of the source gaps from "Next targets" remain — all are covered by the 18 source notes.
- Full `Python/generated_cases.c.h` optimizer output (only the planning layer of `compile.c` was read).

## Final state

- 18 source notes written, one note per source (`notes/*.md`): PEP 343, CPython `contextlib.py`, `contextlib` docs, `Python/compile.c` + translation tour, language reference `with` statement, data model context managers, Real Python, Duncan Leung, Dev.to beginner guide, Nuung Medium, Python Morsels, `dis` docs, Python exceptions `__context__`, `atexit`, `textio.c` C file objects, generator `send/throw/close`, EnterExit class pattern, `ExitStack`.
- Each note carries: URL, what it says, what it's weak on, PURPOSE / what happens / what if not / who wrote this / source.
- Removed 4 duplicate source notes (compiler-with.md, contextlib-docs.md, contextlib-source.md, pep-343-with.md) which were shorter versions of sources already covered, so one note per source.

---

<!-- Continue appending research findings as we go -->

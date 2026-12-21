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

<figure class="dg">
<svg viewBox="0 0 480 370" role="img" aria-label="with cm as target: __enter__ runs and its value binds to target, then the body runs. On a normal end __exit__ gets None, None, None and code goes on. On an exception __exit__ gets type, value, traceback; if it returns true the exception is swallowed, else it propagates."><title>with cm as target: __enter__ runs and its value binds to target, then the body runs. On a normal end __exit__ gets None, None, None and code goes on. On an exception __exit__ gets type, value, traceback; if it returns true the exception is swallowed, else it propagates.</title><desc>__exit__ runs on both paths; only on the exception path does its return value matter, deciding swallow or propagate.</desc>
<defs><marker id="d020a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d020b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d020c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d020d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">with cm as target: body</text>
<rect class="bx" x="110" y="36" width="260" height="46" rx="6"/>
<text class="s mono" x="240" y="55" text-anchor="middle">target = cm.__enter__()</text>
<text class="s m" x="240" y="73" text-anchor="middle">looked up on type(cm)</text>
<path class="ln" d="M240,82 V104" marker-end="url(#d020a)"/>
<rect class="bxa" x="170" y="108" width="140" height="34" rx="6"/><text x="240" y="130" text-anchor="middle">body</text>
<path class="lo" d="M240,142 V156 H130 V176" marker-end="url(#d020c)"/>
<path class="lw" d="M240,156 H360 V176" marker-end="url(#d020d)"/>
<text class="s ok" x="120" y="172" text-anchor="end">normal end</text>
<text class="s wa" x="370" y="172">exception</text>
<rect class="bx" x="20" y="180" width="220" height="34" rx="6"/><text class="s mono" x="130" y="202" text-anchor="middle">__exit__(None, None, None)</text>
<rect class="bxw" x="250" y="180" width="220" height="34" rx="6"/><text class="s mono" x="360" y="202" text-anchor="middle">__exit__(type, value, tb)</text>
<path class="lo" d="M130,214 V276" marker-end="url(#d020c)"/>
<path class="ln" d="M360,214 V232" marker-end="url(#d020a)"/>
<rect class="bx" x="280" y="236" width="160" height="34" rx="17"/><text class="s" x="360" y="258" text-anchor="middle">returned true?</text>
<path class="lo" d="M320,270 V297 H244" marker-end="url(#d020c)"/>
<text class="s ok" x="312" y="288" text-anchor="end">yes</text>
<path class="lw" d="M400,270 V318" marker-end="url(#d020d)"/>
<text class="s wa" x="406" y="296">no</text>
<rect class="bxo" x="20" y="280" width="220" height="34" rx="6"/><text class="s ok" x="130" y="302" text-anchor="middle">go on after the with</text>
<rect class="bxw" x="290" y="322" width="180" height="34" rx="6"/><text class="s wa" x="380" y="344" text-anchor="middle">exception propagates</text>
</svg>
<figcaption>__exit__ runs on both paths; only on the exception path does its return value matter, deciding swallow or propagate.</figcaption>
</figure>

## Generator-based CMs (`@contextmanager`)

- `@contextmanager` makes a generator function into a `_GeneratorContextManager`.
- Everything **before** the `yield` = `__enter__` setup.
- Everything **after** the `yield` = `__exit__` cleanup.
- The `yield` value = the `as` target.
- If the body raises, the exception is `throw()`-n into the generator at the yield point.
- If the generator doesn't yield → `RuntimeError("generator didn't yield")` when `__enter__` called.
- If the generator doesn't stop after `__exit__` → `RuntimeError("generator didn't stop")`.
- Single use: each instance yields only once.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Timeline of a generator-based context manager. __enter__ calls next on the generator, which runs the setup and yields f. The yielded value binds to the as target. The body runs while the generator is paused at yield. __exit__ resumes the generator, which runs the cleanup."><title>Timeline of a generator-based context manager. __enter__ calls next on the generator, which runs the setup and yields f. The yielded value binds to the as target. The body runs while the generator is paused at yield. __exit__ resumes the generator, which runs the cleanup.</title><desc>Code before yield is the enter half, code after yield is the exit half, and the with body runs while the generator waits at yield.</desc>
<defs><marker id="d020e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d020f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">@contextmanager: one generator, two halves</text>
<text class="s m" x="20" y="48">with statement (time ↓)</text>
<text class="s m" x="230" y="48">generator code</text>
<rect class="bx" x="230" y="58" width="240" height="50" rx="4"/>
<text class="s mono" x="240" y="78">f = open(path)</text>
<text class="s mono" x="240" y="98">try:</text>
<rect class="bxa" x="230" y="116" width="240" height="30" rx="4"/>
<text class="s mono ac" x="264" y="136">yield f</text>
<text class="s m" x="240" y="178">paused at yield</text>
<rect class="bx" x="230" y="210" width="240" height="50" rx="4"/>
<text class="s mono" x="240" y="230">finally:</text>
<text class="s mono" x="264" y="250">f.close()</text>
<rect class="bx" x="20" y="66" width="180" height="34" rx="6"/><text class="s mono" x="110" y="88" text-anchor="middle">__enter__: next(gen)</text>
<path class="ln" d="M200,83 H226" marker-end="url(#d020e)"/>
<rect class="bx" x="20" y="114" width="180" height="34" rx="6"/><text class="s mono" x="110" y="136" text-anchor="middle">as f = yielded f</text>
<path class="la" d="M230,131 H204" marker-end="url(#d020f)"/>
<rect class="bxa" x="20" y="160" width="180" height="34" rx="6"/><text x="110" y="182" text-anchor="middle">body runs</text>
<rect class="bx" x="20" y="218" width="180" height="34" rx="6"/><text class="s mono" x="110" y="240" text-anchor="middle">__exit__: next(gen)</text>
<path class="ln" d="M200,235 H226" marker-end="url(#d020e)"/>
<text class="s wa" x="20" y="286">if body raised: __exit__ calls gen.throw(exc) at yield</text>
<text class="s m" x="20" y="308">gen must stop after cleanup, else RuntimeError</text>
</svg>
<figcaption>Code before yield is the enter half, code after yield is the exit half, and the with body runs while the generator waits at yield.</figcaption>
</figure>

## ExitStack

- Reverse-order callback stack. Register via `push(cm.__exit__)`, `callback(fn, *args, **kw)`.
- On close, callbacks run in reverse order of registration — behaving as if nested `with` statements.
- `enter_context(cm)` = `enter()` then `push(cm.__exit__)`.
- `pop_all()` transfers the stack — useful for "all or nothing" patterns.

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="An ExitStack gets a.__exit__ first, then b.__exit__, then a print callback. On close it runs them in reverse: the callback first, then b, then a."><title>An ExitStack gets a.__exit__ first, then b.__exit__, then a print callback. On close it runs them in reverse: the callback first, then b, then a.</title><desc>Callbacks run in reverse order of registration, so the last thing opened is the first thing cleaned up.</desc>
<defs><marker id="d020g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">ExitStack: last in, first out</text>
<text class="s mono" x="20" y="48">stack.enter_context(open('a'))</text>
<text class="s mono" x="20" y="66">stack.enter_context(open('b'))</text>
<text class="s mono" x="20" y="84">stack.callback(print, 'done')</text>
<rect class="bxa" x="170" y="104" width="150" height="34"/><text class="mono" x="245" y="126" text-anchor="middle">print('done')</text>
<rect class="bxa" x="170" y="138" width="150" height="34"/><text class="mono" x="245" y="160" text-anchor="middle">b.__exit__</text>
<rect class="bxa" x="170" y="172" width="150" height="34"/><text class="mono" x="245" y="194" text-anchor="middle">a.__exit__</text>
<path class="ln" d="M160,208 H330"/>
<text class="s m" x="160" y="126" text-anchor="end">pushed 3rd</text>
<text class="s m" x="160" y="160" text-anchor="end">pushed 2nd</text>
<text class="s m" x="160" y="194" text-anchor="end">pushed 1st</text>
<text class="s ok" x="332" y="126">runs 1st</text>
<text class="s ok" x="332" y="160">runs 2nd</text>
<text class="s ok" x="332" y="194">runs 3rd</text>
<path class="lo" d="M424,110 V198" marker-end="url(#d020g)"/>
<text class="s ok" x="430" y="158">close</text>
<text class="s m" x="20" y="240">same order as nested with blocks</text>
<text class="s m" x="20" y="262">pop_all() moves every callback to a new stack</text>
</svg>
<figcaption>Callbacks run in reverse order of registration, so the last thing opened is the first thing cleaned up.</figcaption>
</figure>

## What is still missing

- None of the source gaps from "Next targets" remain — all are covered by the 18 source notes.
- Full `Python/generated_cases.c.h` optimizer output (only the planning layer of `compile.c` was read).

## Final state

- 18 source notes written, one note per source (`notes/*.md`): PEP 343, CPython `contextlib.py`, `contextlib` docs, `Python/compile.c` + translation tour, language reference `with` statement, data model context managers, Real Python, Duncan Leung, Dev.to beginner guide, Nuung Medium, Python Morsels, `dis` docs, Python exceptions `__context__`, `atexit`, `textio.c` C file objects, generator `send/throw/close`, EnterExit class pattern, `ExitStack`.
- Each note carries: URL, what it says, what it's weak on, PURPOSE / what happens / what if not / who wrote this / source.
- Removed 4 duplicate source notes (compiler-with.md, contextlib-docs.md, contextlib-source.md, pep-343-with.md) which were shorter versions of sources already covered, so one note per source.

---

<!-- Continue appending research findings as we go -->

# 043 — functools.wraps and metadata

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`functools.wraps` is a decorator factory that sits inside a decorator: `@wraps(f)` on the `wrapper` function. It is equivalent to `partial(update_wrapper, wrapped=f)`. Its job: "Update a wrapper function to look like the wrapped function" — copy the wrapped function's **identity properties** (`__module__`, `__name__`, `__qualname__`, `__doc__`, `__annotations__`, `__type_params__`) onto the wrapper, update the wrapper's `__dict__`, and stash the original function in `__wrapped__` so `inspect.signature` can follow the wrapper chain.

---

## Deep reads

### Source 1: CPython functools source — the implementation
**URL:** https://github.com/python/cpython/blob/main/Lib/functools.py

- `WRAPPER_ASSIGNMENTS = ('__module__', '__name__', '__qualname__', '__doc__', '__annotate__', '__type_params__')` — attributes copied from wrapped → wrapper. History: `__annotations__` added in 3.2; `__type_params__` added in 3.12.
- `WRAPPER_UPDATES = ('__dict__',)` — the wrapper's own `__dict__` is updated with the wrapped function's `__dict__` (so `f.attr = 'This is also a test'` survives decoration).
- `update_wrapper`:
  ```python
  for attr in assigned:
      try: value = getattr(wrapped, attr)
      except AttributeError: pass
      else: setattr(wrapper, attr, value)
  for attr in updated:
      getattr(wrapper, attr).update(getattr(wrapped, attr, {}))
  # Issue #17482: set __wrapped__ last so we don't inadvertently copy it
  # from the wrapped function when updating __dict__
  wrapper.__wrapped__ = wrapped
  return wrapper
  ```
- `wraps` returns `partial(update_wrapper, wrapped=wrapped, assigned=assigned, updated=updated)`.
- **History:** 3.2 added `__wrapped__` automatically and `__annotations__`; 3.4 fixed bpo-17482 (`__wrapped__` always refers to the wrapped function, even if it already had one); 3.12 added `__type_params__`.
- "The main intended use for this function is in decorator functions which wrap the decorated function and return the wrapper. If the wrapper function is not updated, the metadata of the returned function will reflect the wrapper definition rather than the original function definition, which is typically less than helpful."
- Works with callables other than functions — missing attributes are ignored (`AttributeError` only if the *wrapper* is missing an attribute from `updated`).

### Source 2: Hynek Schlawack — the mangled-signature problem
**URL:** https://hynek.me/articles/decorators/

- `inspect.getfullargspec(mult_decorated)` returns `FullArgSpec(args=[], varargs='args', varkw='kwds', ...)` — the wrapper signature leaks. This is the **mangled signature** problem.
- functools.wraps only preserves **the name and the docstring** of the decorated function.
- Since Python 3.5, `inspect.signature()` follows `__wrapped__` and returns the "real" signature (`<Signature (a, b, c=1)>`) — but "inspect.signature is just smart enough to lie to you": the interpreter still executes the wrapper `*args, **kwargs` pass-through.
- **Downsides:** doesn't fix class methods; doesn't fix the interpreter's argument processing; `inspect.signature()` is Python 3 only.
- The recommended workaround: `def wrapper(*args, **kwargs)` pass-through, so `inspect.signature()` reports the correct signature.

### Source 3: Redowan's Reflections — the metadata boundary
**URL:** https://rednafi.com/python/internals-of-functools-wraps/

- Without functools.wraps, a decorated function's identity properties (name, docstring, annotations) are **replaced by those of the wrapper**. Example: `add` prints `wrapper` and `Internal wrapper.`
- functools.wraps copies the identity properties from the wrapped function over to the wrapper function. `wraps` "just binds the input arguments with the `update_wrapper` function using the `partial` function."
- You can also call `update_wrapper(func, wrapper)` directly as the last line of the decorator.
- The `wrapper` function "obfuscates" the identity properties of the wrapped function until `wraps` is used.

## The single fact

`functools.wraps` is `partial(update_wrapper, wrapped=f)`: it copies **name/qualname/module/docstring/annotations/type_params** onto the wrapper, updates the wrapper's `__dict__`, and sets `__wrapped__ = f` so `inspect.signature` follows the chain to the real signature. What it does **not** do: change how the interpreter executes the wrapper (`*args, **kwargs` is still what runs). The name and docstring are real; the signature is a cosmetic lie that `inspect.signature` uncovers by following `__wrapped__`.

## Source list

1. `functools-source.md` — the CPython implementation, WRAPPER_ASSIGNMENTS/UPDATES, `__wrapped__` history
2. `hynek-signature.md` — the mangled-signature problem and the boundary of what wraps preserves
3. `redowan-internals.md` — the metadata boundary: identity properties obfuscated without wraps

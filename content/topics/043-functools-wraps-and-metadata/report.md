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

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="update_wrapper in three steps: copy the identity attributes from the wrapped function to the wrapper, update the wrapper's __dict__ from the wrapped one, then set wrapper.__wrapped__ to point at the wrapped function, last."><title>update_wrapper in three steps: copy the identity attributes from the wrapped function to the wrapper, update the wrapper's __dict__ from the wrapped one, then set wrapper.__wrapped__ to point at the wrapped function, last.</title><desc>update_wrapper copies the identity attributes, merges __dict__, and sets __wrapped__ last so it points to the real function.</desc>
<defs><marker id="d060a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d060b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="20" y="34" width="160" height="176" rx="6"/><text class="h" x="100" y="56" text-anchor="middle">wrapped (f)</text>
<text class="mono s" x="34" y="80">__module__</text><text class="mono s" x="34" y="100">__name__</text><text class="mono s" x="34" y="120">__qualname__</text><text class="mono s" x="34" y="140">__doc__</text><text class="mono s" x="34" y="160">...</text><text class="mono s" x="34" y="192">__dict__</text>
<rect class="bx" x="300" y="34" width="160" height="210" rx="6"/><text class="h" x="380" y="56" text-anchor="middle">wrapper</text>
<text class="mono s" x="314" y="80">__module__</text><text class="mono s" x="314" y="100">__name__</text><text class="mono s" x="314" y="120">__qualname__</text><text class="mono s" x="314" y="140">__doc__</text><text class="mono s" x="314" y="160">...</text><text class="mono s" x="314" y="192">__dict__</text>
<rect class="bxa" x="306" y="210" width="148" height="26" rx="4"/><text class="mono s" x="314" y="228">__wrapped__</text>
<path class="la" d="M180,120 H296" marker-end="url(#d060b)"/><text class="s ac" x="240" y="112" text-anchor="middle">1 copy</text>
<path class="ln" d="M180,188 H296" marker-end="url(#d060a)"/><text class="s" x="240" y="180" text-anchor="middle">2 update</text>
<path class="la" d="M306,224 H100 V214" marker-end="url(#d060b)"/><text class="s ac" x="200" y="254" text-anchor="middle">3 set last: points to f</text>
</svg>
<figcaption>update_wrapper copies the identity attributes, merges __dict__, and sets __wrapped__ last so it points to the real function.</figcaption>
</figure>

### Source 2: Hynek Schlawack — the mangled-signature problem
**URL:** https://hynek.me/articles/decorators/

- `inspect.getfullargspec(mult_decorated)` returns `FullArgSpec(args=[], varargs='args', varkw='kwds', ...)` — the wrapper signature leaks. This is the **mangled signature** problem.
- functools.wraps only preserves **the name and the docstring** of the decorated function.
- Since Python 3.5, `inspect.signature()` follows `__wrapped__` and returns the "real" signature (`<Signature (a, b, c=1)>`) — but "inspect.signature is just smart enough to lie to you": the interpreter still executes the wrapper `*args, **kwargs` pass-through.
- **Downsides:** doesn't fix class methods; doesn't fix the interpreter's argument processing; `inspect.signature()` is Python 3 only.
- The recommended workaround: `def wrapper(*args, **kwargs)` pass-through, so `inspect.signature()` reports the correct signature.

<figure class="dg">
<svg viewBox="0 0 480 222" role="img" aria-label="Two columns. inspect.signature(f) follows __wrapped__ and reports (a, b, c=1). A call f(1, 2) runs wrapper(*args, **kwargs), which then runs the original f body."><title>Two columns. inspect.signature(f) follows __wrapped__ and reports (a, b, c=1). A call f(1, 2) runs wrapper(*args, **kwargs), which then runs the original f body.</title><desc>inspect.signature follows __wrapped__ and shows the real signature, but a call still goes through wrapper(*args, **kwargs).</desc>
<defs><marker id="d060c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d060d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">What inspect says</text>
<rect class="bx" x="20" y="40" width="210" height="36" rx="5"/><text class="mono" x="125" y="63" text-anchor="middle">inspect.signature(f)</text>
<path class="ln" d="M125,76 V100" marker-end="url(#d060c)"/>
<rect class="bx" x="20" y="102" width="210" height="36" rx="5"/><text x="125" y="125" text-anchor="middle">follows __wrapped__</text>
<path class="ln" d="M125,138 V164" marker-end="url(#d060c)"/>
<rect class="bxo" x="20" y="166" width="210" height="36" rx="5"/><text class="mono" x="125" y="189" text-anchor="middle">(a, b, c=1)</text>
<text class="h" x="250" y="24">What really runs</text>
<rect class="bx" x="250" y="40" width="210" height="36" rx="5"/><text class="mono" x="355" y="63" text-anchor="middle">f(1, 2)</text>
<path class="lw" d="M355,76 V100" marker-end="url(#d060d)"/>
<rect class="bxw" x="250" y="102" width="210" height="36" rx="5"/><text class="mono s" x="355" y="125" text-anchor="middle">wrapper(*args, **kwargs)</text>
<path class="lw" d="M355,138 V164" marker-end="url(#d060d)"/>
<rect class="bxo" x="250" y="166" width="210" height="36" rx="5"/><text x="355" y="189" text-anchor="middle">original f body</text>
</svg>
<figcaption>inspect.signature follows __wrapped__ and shows the real signature, but a call still goes through wrapper(*args, **kwargs).</figcaption>
</figure>

### Source 3: Redowan's Reflections — the metadata boundary
**URL:** https://rednafi.com/python/internals-of-functools-wraps/

- Without functools.wraps, a decorated function's identity properties (name, docstring, annotations) are **replaced by those of the wrapper**. Example: `add` prints `wrapper` and `Internal wrapper.`
- functools.wraps copies the identity properties from the wrapped function over to the wrapper function. `wraps` "just binds the input arguments with the `update_wrapper` function using the `partial` function."
- You can also call `update_wrapper(func, wrapper)` directly as the last line of the decorator.
- The `wrapper` function "obfuscates" the identity properties of the wrapped function until `wraps` is used.

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="Without wraps, add.__name__ is 'wrapper' and add.__doc__ is 'Internal wrapper.'. With @wraps(func), __name__ is 'add', __doc__ is add's own docstring, and __wrapped__ points to add."><title>Without wraps, add.__name__ is 'wrapper' and add.__doc__ is 'Internal wrapper.'. With @wraps(func), __name__ is 'add', __doc__ is add's own docstring, and __wrapped__ points to add.</title><desc>Without wraps the decorated add reports the wrapper's name and docstring; with wraps it reports its own and keeps a link to the original.</desc>
<rect class="bxw" x="20" y="20" width="210" height="156" rx="6"/><text class="h" x="32" y="44">Without wraps</text>
<text class="mono s" x="32" y="74">__name__ → 'wrapper'</text>
<text class="mono s" x="32" y="100">__doc__ →</text>
<text class="mono s" x="44" y="120">'Internal wrapper.'</text>
<text class="s m" x="32" y="152">no __wrapped__</text>
<rect class="bxo" x="250" y="20" width="210" height="156" rx="6"/><text class="h" x="262" y="44">With @wraps(func)</text>
<text class="mono s" x="262" y="74">__name__ → 'add'</text>
<text class="mono s" x="262" y="100">__doc__ →</text>
<text class="s" x="274" y="120">add's own docstring</text>
<text class="mono s" x="262" y="152">__wrapped__ → add</text>
</svg>
<figcaption>Without wraps the decorated add reports the wrapper's name and docstring; with wraps it reports its own and keeps a link to the original.</figcaption>
</figure>

## The single fact

`functools.wraps` is `partial(update_wrapper, wrapped=f)`: it copies **name/qualname/module/docstring/annotations/type_params** onto the wrapper, updates the wrapper's `__dict__`, and sets `__wrapped__ = f` so `inspect.signature` follows the chain to the real signature. What it does **not** do: change how the interpreter executes the wrapper (`*args, **kwargs` is still what runs). The name and docstring are real; the signature is a cosmetic lie that `inspect.signature` uncovers by following `__wrapped__`.

## Source list

1. `functools-source.md` — the CPython implementation, WRAPPER_ASSIGNMENTS/UPDATES, `__wrapped__` history
2. `hynek-signature.md` — the mangled-signature problem and the boundary of what wraps preserves
3. `redowan-internals.md` — the metadata boundary: identity properties obfuscated without wraps

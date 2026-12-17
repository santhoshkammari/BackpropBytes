# 040 — LEGB name resolution

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The LEGB rule: `Local → Enclosing → Global → Built-in`. Python searches these four scope levels in order for every name. Crucially, **scope is resolved once at compile time**, then variables live in a fast local array, a closure-cell array, or a global dictionary — the runtime lookup is O(1), not a search.

---

## Deep reads

### Source 1: Real Python LEGB — the four scope levels
**URL:** https://realpython.com/python-scope-legb-rule/

- Python has four scope levels: **Local, Enclosing, Global, Built-in**, searched in that order. The first scope that binds the name wins; otherwise a `NameError` exception.
- **Local scope** is the body of any function or `lambda`. Created for every function call, destroyed on return.
- **Enclosing scope** arises only for nested functions — added in Python 2.2. Names in it are "nonlocal names". If `number` is modified in the inner function without `nonlocal`, a new local is created.
- **Global scope** is the topmost level (the module's namespace); **Built-in scope** is the `builtins` module loaded with every script.
- The enclosing scope refers to the namespace of the enclosing function. It is modified in the outer function — if modified in `outer`, the inner sees the new value.
- "My philosophy" — local variables are more efficient than global lookups on CPython.

### Source 2: CPython 3.14 reference — binding, resolution, `UnboundLocalError`
**URL:** https://docs.python.org/3/reference/executionmodel.html

- Every assignment or import statement binds a name. If bound in a block, it is a **local** variable, unless `global`/`nonlocal`. If bound at module level, it is a **global** variable. If used but not defined there, it is a **free variable**.
- **Resolution:** "When a name is used in a code block, it is resolved using the nearest enclosing scope. The set of all such scopes visible to a code block is called the block's environment."
- **`UnboundLocalError`** (subclass of `NameError`): raised when the current scope is a function scope and the name refers to a local variable not yet bound.
- **Subtle rule:** "If a name binding operation occurs anywhere within a code block, all uses of the name within the block are treated as references to the current block."
- The `global` statement: names resolved in the top-level namespace, globals searched first, then builtins. The `nonlocal` statement refers to previously bound variables in the nearest enclosing function scope.
- **Free variables are resolved at runtime, not at compile time:** `i = 10; def f(): print(i); i = 42; f()` prints 42 — the value looked up dynamically.

### Source 3: Guido van Rossum — scope is a compile-time concept
**URL:** https://gvanrossum.github.io/formal/scopesblog.html

- **Difference between scopes and namespaces:** a scope is a compile-time concept, referring to a region of the source code; a namespace is a runtime concept (a dictionary mapping names).
- CPython's "LGB search at runtime was abandoned (or better, moved to the compiler)": the namespace for function locals became a simple **array** — each local variable gets a unique index via a pass over the function body. Under the new rule, for any variable found to be local, only the "slot" in the local namespace is checked at runtime.
- **Static scoping:** "scope resolved once at compile time... variables are read either from a fast array of locals, an indirecting array of closure cells, or a slow global dictionary."
- `UnboundLocalError`: a name may be scoped locally but not yet assigned locally.
- PEP 227 / PEP 3104 codify static scoping + `nonlocal` (writable outer scopes).

## The single fact

Every name lookup is resolved **once at compile time**: the compiler classifies each name as local (fast array), free (closure cell → `LOAD_DEREF`), or global (dictionary). The "LEGB search" is the old interpreter behaviour; the modern CPython implementation is O(1) lookup after one-time classification.

## Source list

1. `realpython-legb-rule.md` — the four scope levels and the L→E→G→B search order
2. `python-execution-model.md` — name binding, nearest-enclosing resolution, `global`/`nonlocal`, `UnboundLocalError`
3. `guido-scopes-compile-runtime.md` — scope as a compile-time concept, CPython local-array optimisation

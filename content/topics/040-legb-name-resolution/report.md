# 040 — LEGB name resolution

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The LEGB rule: `Local → Enclosing → Global → Built-in`. Python searches these four scope levels in order for every name. Crucially, **scope is resolved once at compile time**, then variables live in a fast local array, a closure-cell array, or a global dictionary — the runtime lookup is O(1), not a search.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Four nested scopes: built-in holds len and print, the module holds x, outer holds y, inner holds z. A name used in inner is looked up in Local, then Enclosing, then Global, then Built-in; if none binds it, NameError."><title>Four nested scopes: built-in holds len and print, the module holds x, outer holds y, inner holds z. A name used in inner is looked up in Local, then Enclosing, then Global, then Built-in; if none binds it, NameError.</title><desc>Each scope sits inside the next; a name is searched from the inner box outward, Local to Enclosing to Global to Built-in.</desc>
<defs><marker id="d055a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d055b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Where Python looks for a name</text>
<rect class="bx" x="20" y="40" width="320" height="272" rx="6"/><text x="32" y="62">B  builtins: len, print</text>
<rect class="bx" x="36" y="80" width="288" height="216" rx="6"/><text x="48" y="102">G  module: x</text>
<rect class="bx" x="52" y="120" width="256" height="160" rx="6"/><text x="64" y="142">E  outer(): y</text>
<rect class="bxa" x="68" y="160" width="224" height="104" rx="6"/><text x="80" y="182">L  inner(): z</text>
<text class="mono s" x="80" y="216">print(z, y, x, len)</text>
<text class="s m" x="80" y="240">names used here</text>
<rect class="bxa" x="356" y="166" width="108" height="24" rx="4"/><text class="s" x="410" y="182" text-anchor="middle">1 Local</text>
<rect class="bxa" x="356" y="126" width="108" height="24" rx="4"/><text class="s" x="410" y="142" text-anchor="middle">2 Enclosing</text>
<rect class="bxa" x="356" y="86" width="108" height="24" rx="4"/><text class="s" x="410" y="102" text-anchor="middle">3 Global</text>
<rect class="bxa" x="356" y="46" width="108" height="24" rx="4"/><text class="s" x="410" y="62" text-anchor="middle">4 Built-in</text>
<path class="la" d="M410,166 V152" marker-end="url(#d055a)"/>
<path class="la" d="M410,126 V112" marker-end="url(#d055a)"/>
<path class="la" d="M410,86 V72" marker-end="url(#d055a)"/>
<path class="lw" d="M464,58 H472 V20 H446" marker-end="url(#d055b)"/>
<text class="s wa" x="440" y="24" text-anchor="end">none: NameError</text>
<text class="s m" x="410" y="214" text-anchor="middle">first scope</text>
<text class="s m" x="410" y="232" text-anchor="middle">that binds</text>
<text class="s m" x="410" y="250" text-anchor="middle">the name wins</text>
</svg>
<figcaption>Each scope sits inside the next; a name is searched from the inner box outward, Local to Enclosing to Global to Built-in.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two functions read global x equal to 1. h only reads x, so the compiler marks x global and h prints 1. g also assigns x later, so the compiler marks x local for the whole body, and print(x) raises UnboundLocalError."><title>Two functions read global x equal to 1. h only reads x, so the compiler marks x global and h prints 1. g also assigns x later, so the compiler marks x local for the whole body, and print(x) raises UnboundLocalError.</title><desc>The compiler sees x = 2 in g, so every x in g is local; print(x) runs before the local is bound and fails, while h reads the global.</desc>
<defs><marker id="d055c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One assignment changes the whole body</text>
<text class="s m" x="20" y="46">no assignment to x in the body</text>
<rect class="bx" x="20" y="54" width="140" height="78" rx="5"/>
<text class="mono s" x="30" y="74">x = 1</text>
<text class="mono s" x="30" y="92">def h():</text>
<text class="mono s" x="58.8" y="110">print(x)</text>
<text class="mono s" x="30" y="126">h()</text>
<rect class="bx" x="186" y="72" width="128" height="42" rx="5"/><text class="s" x="250" y="90" text-anchor="middle">compiler:</text><text class="s" x="250" y="106" text-anchor="middle">x is global</text>
<rect class="bxo" x="334" y="72" width="136" height="42" rx="5"/><text class="ok" x="402" y="98" text-anchor="middle">prints 1</text>
<path class="ln" d="M160,93 H184" marker-end="url(#d055c)"/>
<path class="ln" d="M314,93 H332" marker-end="url(#d055c)"/>
<text class="s m" x="20" y="164">x assigned later in the body</text>
<rect class="bx" x="20" y="172" width="140" height="94" rx="5"/>
<text class="mono s" x="30" y="192">x = 1</text>
<text class="mono s" x="30" y="210">def g():</text>
<text class="mono s" x="58.8" y="228">print(x)</text>
<text class="mono s wa" x="58.8" y="244">x = 2</text>
<text class="mono s" x="30" y="260">g()</text>
<rect class="bx" x="186" y="190" width="128" height="58" rx="5"/><text class="s" x="250" y="208" text-anchor="middle">compiler:</text><text class="s" x="250" y="224" text-anchor="middle">x is local</text><text class="s" x="250" y="240" text-anchor="middle">in all of g</text>
<rect class="bxw" x="334" y="190" width="136" height="58" rx="5"/><text class="s wa" x="402" y="212" text-anchor="middle">UnboundLocalError</text><text class="s m" x="402" y="232" text-anchor="middle">slot still empty</text>
<path class="ln" d="M160,219 H184" marker-end="url(#d055c)"/>
<path class="ln" d="M314,219 H332" marker-end="url(#d055c)"/>
</svg>
<figcaption>The compiler sees x = 2 in g, so every x in g is local; print(x) runs before the local is bound and fails, while h reads the global.</figcaption>
</figure>

### Source 3: Guido van Rossum — scope is a compile-time concept
**URL:** https://gvanrossum.github.io/formal/scopesblog.html

- **Difference between scopes and namespaces:** a scope is a compile-time concept, referring to a region of the source code; a namespace is a runtime concept (a dictionary mapping names).
- CPython's "LGB search at runtime was abandoned (or better, moved to the compiler)": the namespace for function locals became a simple **array** — each local variable gets a unique index via a pass over the function body. Under the new rule, for any variable found to be local, only the "slot" in the local namespace is checked at runtime.
- **Static scoping:** "scope resolved once at compile time... variables are read either from a fast array of locals, an indirecting array of closure cells, or a slow global dictionary."
- `UnboundLocalError`: a name may be scoped locally but not yet assigned locally.
- PEP 227 / PEP 3104 codify static scoping + `nonlocal` (writable outer scopes).

## The single fact

Every name lookup is resolved **once at compile time**: the compiler classifies each name as local (fast array), free (closure cell → `LOAD_DEREF`), or global (dictionary). The "LEGB search" is the old interpreter behaviour; the modern CPython implementation is O(1) lookup after one-time classification.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="At compile time the compiler sorts each name in f once: a is local and uses LOAD_FAST on a fast array slot, n is free and uses LOAD_DEREF through a cell, z is global and uses LOAD_GLOBAL on the globals dict, then builtins."><title>At compile time the compiler sorts each name in f once: a is local and uses LOAD_FAST on a fast array slot, n is free and uses LOAD_DEREF through a cell, z is global and uses LOAD_GLOBAL on the globals dict, then builtins.</title><desc>The compiler decides once where each name lives; at run time each read goes straight to an array slot, through a cell, or into the globals dict.</desc>
<defs><marker id="d055d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d055e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Compile once, then direct access</text>
<rect class="bx" x="20" y="34" width="220" height="78" rx="5"/>
<text class="mono s" x="30" y="54">def mk():</text>
<text class="mono s" x="58.8" y="70">n = 1</text>
<text class="mono s" x="58.8" y="86">def f(a):</text>
<text class="mono s" x="87.6" y="102">return a + n + z</text>
<rect class="bxa" x="290" y="50" width="170" height="46" rx="5"/><text class="s" x="375" y="70" text-anchor="middle">compiler sorts</text><text class="s" x="375" y="86" text-anchor="middle">names in f once</text>
<path class="ln" d="M240,73 H288" marker-end="url(#d055e)"/>
<path class="gr dash" d="M20,132 H460"/>
<text class="s m" x="20" y="126">compile time</text>
<text class="s m" x="20" y="148">run time</text>
<path class="la" d="M375,98 L94,160" marker-end="url(#d055d)"/>
<path class="la" d="M375,98 L244,160" marker-end="url(#d055d)"/>
<path class="la" d="M375,98 L394,160" marker-end="url(#d055d)"/>
<text class="s m" x="90" y="176" text-anchor="middle">a: local</text>
<text class="mono s" x="90" y="194" text-anchor="middle">LOAD_FAST</text>
<text class="s m" x="240" y="176" text-anchor="middle">n: free</text>
<text class="mono s" x="240" y="194" text-anchor="middle">LOAD_DEREF</text>
<text class="s m" x="395" y="176" text-anchor="middle">z: global</text>
<text class="mono s" x="395" y="194" text-anchor="middle">LOAD_GLOBAL</text>
<rect class="bxa" x="40" y="206" width="100" height="32"/><text class="mono s" x="90" y="227" text-anchor="middle">slot 0: a</text>
<text class="s m" x="90" y="258" text-anchor="middle">index → value</text>
<text class="ok" x="90" y="284" text-anchor="middle">fast</text>
<rect class="bxa" x="180" y="206" width="56" height="32"/><text class="mono s" x="208" y="227" text-anchor="middle">cell</text>
<path class="ln" d="M236,222 H258" marker-end="url(#d055e)"/>
<rect class="bx" x="262" y="206" width="36" height="32"/><text class="mono s" x="280" y="227" text-anchor="middle">1</text>
<text class="s m" x="240" y="258" text-anchor="middle">cell → value</text>
<text class="s" x="240" y="284" text-anchor="middle">one extra hop</text>
<rect class="bxw" x="330" y="200" width="130" height="44" rx="4"/><text class="s" x="395" y="218" text-anchor="middle">globals dict</text><text class="mono s" x="395" y="236" text-anchor="middle">key 'z'</text>
<text class="s m" x="395" y="258" text-anchor="middle">miss → builtins</text>
<text class="s wa" x="395" y="284" text-anchor="middle">slow: dict lookup</text>
</svg>
<figcaption>The compiler decides once where each name lives; at run time each read goes straight to an array slot, through a cell, or into the globals dict.</figcaption>
</figure>

## Source list

1. `realpython-legb-rule.md` — the four scope levels and the L→E→G→B search order
2. `python-execution-model.md` — name binding, nearest-enclosing resolution, `global`/`nonlocal`, `UnboundLocalError`
3. `guido-scopes-compile-runtime.md` — scope as a compile-time concept, CPython local-array optimisation

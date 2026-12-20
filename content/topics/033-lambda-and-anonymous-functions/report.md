# 033 — Lambda and anonymous functions

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A lambda expression, `lambda params: expr`, builds a function object without a `def` statement. It is not a different kind of function: `type(f)` is `function`, it takes arguments, returns a value, closes over outer variables, and can be passed around exactly like one made by `def`. The difference is syntax. The body is a single expression, so there are no statements and no annotations, and the function's name is the generic `<lambda>`. The name comes from Church's lambda calculus, where functions are anonymous; Python keeps the idea but every function object still carries a name.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="lambda x, y=2: x + y is made of the lambda keyword, a parameter list and one body expression. Evaluating it creates an ordinary function object whose name is &lt;lambda&gt; and whose defaults hold 2.">
<defs><marker id="d033a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="24">lambda x, y=2: x + y</text>
<rect class="bxa" x="20" y="40" width="80" height="34" rx="5"/>
<text class="s mono" x="60" y="62" text-anchor="middle">lambda</text>
<rect class="bx" x="110" y="40" width="100" height="34" rx="5"/>
<text class="s mono" x="160" y="62" text-anchor="middle">x, y=2</text>
<rect class="bx" x="220" y="40" width="30" height="34" rx="5"/>
<text class="s mono" x="235" y="62" text-anchor="middle">:</text>
<rect class="bxa" x="260" y="40" width="90" height="34" rx="5"/>
<text class="s mono" x="305" y="62" text-anchor="middle">x + y</text>
<text class="s m" x="60" y="92" text-anchor="middle">keyword</text>
<text class="s m" x="160" y="92" text-anchor="middle">parameters</text>
<text class="s m" x="305" y="92" text-anchor="middle">one expression</text>
<path class="la" d="M240,104 V132" marker-end="url(#d033a)"/>
<rect class="bxo" x="90" y="134" width="300" height="70" rx="6"/>
<text x="240" y="156" text-anchor="middle">function object</text>
<text class="s mono" x="240" y="176" text-anchor="middle">__name__ = '&lt;lambda&gt;'</text>
<text class="s mono" x="240" y="194" text-anchor="middle">__defaults__ = (2,)</text>
</svg>
<figcaption>A lambda has three parts; evaluating it produces a normal function object, named <code>&lt;lambda&gt;</code>, with the parameter defaults attached.</figcaption>
</figure>

---

## Deep reads

### Source 1: Language reference §6.14 "Lambdas"
**URL:** https://docs.python.org/3/reference/expressions.html#lambdas

- Grammar: `lambda_expr: "lambda" [parameter_list] ":" expression`.
- "Lambda expressions (sometimes called lambda forms) are used to create anonymous functions."
- "The expression `lambda parameters: expression` yields a function object. The unnamed object behaves like a function object defined with `def <lambda>(parameters): return expression`."
- The parameter list follows the same rules as `def` (defaults, `*args`, keyword-only, `**kwargs`, positional-only), but functions created with lambda expressions "cannot contain statements or annotations".
- The semantic content is one expression. `lambda x: x if x > 0 else 0` works because the conditional is an expression; `lambda x: try: ...` does not parse.

### Source 2: Tutorial §4.8.6 and the Functional Programming HOWTO
**URLs:** https://docs.python.org/3/tutorial/controlflow.html#lambda-expressions · https://docs.python.org/3/howto/functional.html

- Tutorial: "Semantically, they are just syntactic sugar for a normal function definition." Small anonymous functions can be used wherever function objects are required.
- Lambdas close over the containing scope, like nested `def`s: `def make_incrementor(n): return lambda x: x + n` then `f = make_incrementor(42); f(0)` gives `42`.
- The canonical use is a small function passed as an argument: `pairs.sort(key=lambda pair: pair[1])`.
- HOWTO: "my usual course is to avoid using `lambda`". The body must be a single expression, so no `if... elif... else` statements and no `try... except`.
- The HOWTO's `reduce(lambda a, b: (0, a[1] + b[1]), items)[1]` example takes time to disentangle; a short `def`, a `for` loop, or a generator with `sum()` is clearer.

### Source 3: Design FAQ — "Why can't lambda expressions contain statements?"
**URL:** https://docs.python.org/3/faq/design.html#why-can-t-lambda-expressions-contain-statements

- "Python lambda expressions cannot contain statements because Python's syntactic framework can't handle statements nested inside expressions."
- "Unlike lambda forms in other languages ... Python lambdas are only a shorthand notation if you're too lazy to define a function."
- Functions are already first-class and can be declared in a local scope, so the only advantage is not inventing a name.
- The lambda yields "exactly the same type of object" as a `def` function.

### Source 4: CPython compiler — `codegen_lambda` in `Python/codegen.c`
**URL:** https://github.com/python/cpython/blob/main/Python/codegen.c

- `codegen_lambda` enters a lambda scope (`COMPILE_SCOPE_LAMBDA`), visits the body expression, appends `RETURN_VALUE` unless the body is a generator, and assembles a code object.
- `codegen_make_closure` then emits `LOAD_CONST <code>`, `MAKE_FUNCTION`, and `SET_FUNCTION_ATTRIBUTE` for defaults, keyword defaults, and closure cells. The `def` path uses the same helper.
- Disassembled, `g = lambda x: x + 1` is `LOAD_CONST <code object <lambda>>`, `LOAD_CONST '<lambda>'`, `MAKE_FUNCTION 0`, `STORE_NAME g`. `def f(x): return x + 1` is the same with `co_name` `f`.
- The two body code objects compile to the same instructions: `LOAD_FAST x`, `LOAD_CONST 1`, `BINARY_ADD`, `RETURN_VALUE`. `f.__code__.co_code == g.__code__.co_code` is `True`.
- `MAKE_FUNCTION` pushes a new function object built from the code object; `PyFunction_NewWithQualName` copies `co_name` into `func_name` (see `Objects/funcobject.c`).

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="Both def f and g = lambda compile to a code object and then a function object. The def code object is named f and the lambda code object is named &lt;lambda&gt;. Their bodies compile to the same four bytecode instructions.">
<defs><marker id="d033b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">def and lambda take the same path</text>
<rect class="bx" x="20" y="40" width="175" height="48" rx="5"/>
<text class="s mono" x="32" y="60">def f(x):</text>
<text class="s mono" x="32" y="78">    return x + 1</text>
<path class="ln" d="M195,64 H213" marker-end="url(#d033b)"/>
<rect class="bxa" x="215" y="40" width="130" height="48" rx="5"/>
<text class="s" x="280" y="60" text-anchor="middle">code object</text>
<text class="s mono" x="280" y="78" text-anchor="middle">co_name='f'</text>
<path class="ln" d="M345,64 H363" marker-end="url(#d033b)"/>
<rect class="bxo" x="365" y="40" width="115" height="48" rx="5"/>
<text class="s" x="422" y="60" text-anchor="middle">function</text>
<text class="s mono" x="422" y="78" text-anchor="middle">name='f'</text>
<rect class="bx" x="20" y="120" width="175" height="48" rx="5"/>
<text class="s mono" x="32" y="149">g = lambda x: x + 1</text>
<path class="ln" d="M195,144 H213" marker-end="url(#d033b)"/>
<rect class="bxa" x="215" y="120" width="130" height="48" rx="5"/>
<text class="s" x="280" y="140" text-anchor="middle">code object</text>
<text class="s mono" x="280" y="158" text-anchor="middle">co_name='&lt;lambda&gt;'</text>
<path class="ln" d="M345,144 H363" marker-end="url(#d033b)"/>
<rect class="bxo" x="365" y="120" width="115" height="48" rx="5"/>
<text class="s" x="422" y="140" text-anchor="middle">function</text>
<text class="s mono" x="422" y="158" text-anchor="middle">name='&lt;lambda&gt;'</text>
<line class="gr" x1="20" y1="196" x2="480" y2="196"/>
<text class="s m" x="20" y="220">the body of both compiles to the same instructions:</text>
<rect class="bx" x="20" y="232" width="460" height="42" rx="5"/>
<text class="s mono" x="250" y="258" text-anchor="middle">LOAD_FAST x · LOAD_CONST 1 · BINARY_ADD · RETURN_VALUE</text>
</svg>
<figcaption>A lambda is compiled as a function whose code object is named <code>&lt;lambda&gt;</code>; the body bytecode is identical to the equivalent <code>def</code>.</figcaption>
</figure>

### Source 5: Programming FAQ — "Why do lambdas defined in a loop with different values all return the same result?"
**URL:** https://docs.python.org/3/faq/programming.html#why-do-lambdas-defined-in-a-loop-with-different-values-all-return-the-same-result

- `squares = []; for x in range(5): squares.append(lambda: x**2)` gives five lambdas that all return `16` when called.
- "This happens because `x` is not local to the lambdas, but is defined in the outer scope, and it is accessed when the lambda is called — not when it is defined." At the end of the loop `x` is `4`.
- Setting `x = 8` afterwards makes every lambda return `64`, which proves the lookup is live.
- Fix: bind the value as a default, `lambda n=x: n**2`, because defaults are evaluated when the lambda is created.
- "Note that this behaviour is not peculiar to lambdas, but applies to regular functions too."

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Three lambdas created in a loop all point to one shared cell i, which ends at 2, so all return 2. With lambda i=i: i each lambda stores its own default 0, 1 or 2, so they return 0, 1 and 2.">
<defs><marker id="d033c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">fs = [lambda: i for i in range(3)]</text>
<text class="s m" x="20" y="40">every lambda closes over the same variable</text>
<rect class="bx" x="20" y="52" width="130" height="34" rx="5"/>
<text class="s mono" x="85" y="74" text-anchor="middle">lambda #0</text>
<rect class="bx" x="20" y="96" width="130" height="34" rx="5"/>
<text class="s mono" x="85" y="118" text-anchor="middle">lambda #1</text>
<rect class="bx" x="20" y="140" width="130" height="34" rx="5"/>
<text class="s mono" x="85" y="162" text-anchor="middle">lambda #2</text>
<rect class="bxw" x="300" y="84" width="150" height="60" rx="6"/>
<text class="s m" x="375" y="106" text-anchor="middle">shared cell i</text>
<text class="l" x="375" y="130" text-anchor="middle">2</text>
<path class="ln" d="M150,69 H225 V104 H298" marker-end="url(#d033c)"/>
<path class="ln" d="M150,113 H298" marker-end="url(#d033c)"/>
<path class="ln" d="M150,157 H225 V124 H298" marker-end="url(#d033c)"/>
<text class="s wa" x="20" y="196">after the loop i is 2</text>
<text class="s" x="20" y="214">[f() for f in fs] → [2, 2, 2]</text>
<line class="gr" x1="20" y1="232" x2="460" y2="232"/>
<text class="h" x="20" y="256">lambda i=i: i snapshots each value</text>
<rect class="bxo" x="20" y="268" width="130" height="52" rx="5"/>
<text class="s mono" x="85" y="288" text-anchor="middle">lambda #0</text>
<text class="s m" x="85" y="306" text-anchor="middle">default i=0</text>
<rect class="bxo" x="170" y="268" width="130" height="52" rx="5"/>
<text class="s mono" x="235" y="288" text-anchor="middle">lambda #1</text>
<text class="s m" x="235" y="306" text-anchor="middle">default i=1</text>
<rect class="bxo" x="320" y="268" width="130" height="52" rx="5"/>
<text class="s mono" x="385" y="288" text-anchor="middle">lambda #2</text>
<text class="s m" x="385" y="306" text-anchor="middle">default i=2</text>
<text class="s ok" x="20" y="340">[f() for f in fs] → [0, 1, 2]</text>
</svg>
<figcaption>Closures capture variables, not values: all three lambdas read the one cell <code>i</code>. A default argument is evaluated at creation, so <code>lambda i=i: i</code> gives each function its own copy.</figcaption>
</figure>

### Source 6: PEP 8 — Programming Recommendations
**URL:** https://peps.python.org/pep-0008/#programming-recommendations

- "Always use a `def` statement instead of an assignment statement that binds a lambda expression directly to an identifier."
- Yes: `def f(x): return 2*x`. No: `f = lambda x: 2*x`.
- Reason: `def` gives the function object the name `f` instead of the generic `<lambda>`, which is more useful in tracebacks and string representations.
- Assigning the lambda "eliminates the sole benefit a lambda expression can offer over an explicit `def` statement (i.e. that it can be embedded inside a larger expression)".
- Tooling enforces this as E731 (pycodestyle, Ruff).

### Source 7: Sorting HOWTO
**URL:** https://docs.python.org/3/howto/sorting.html

- `list.sort()` and `sorted()` take a `key` function. "This technique is fast because the key function is called exactly once for each input record."
- The standard example: `sorted(student_tuples, key=lambda student: student[2])` sorts by age.
- `operator.itemgetter(2)` and `operator.attrgetter('age')` express the same keys "simpler and faster".
- `functools.partial(normalize, 'NFD')` reduces a multi-argument function to a one-argument key function, which a lambda could also do but without the introspection of `partial`.

### Source 8: pandas `apply` and the Keras `Lambda` layer
**URLs:** https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.apply.html · https://keras.io/api/layers/core_layers/lambda/

- `DataFrame.apply(func, axis=0)`: by default the function receives each column as a Series; `axis=1` passes each row. With `raw=True` it receives ndarrays, which "will achieve much better performance" for NumPy reductions.
- The docs' examples are lambdas: `df.apply(lambda x: [1, 2], axis=1)` returns a Series of lists; `result_type='expand'` turns them into columns.
- Vectorized pandas/NumPy operations are still preferred; `apply` is the escape hatch when no vectorized form exists.
- Keras `Lambda(function, output_shape=None, ...)` "wraps arbitrary expressions as a `Layer` object" so a lambda can sit inside a Sequential or Functional model, e.g. `model.add(Lambda(lambda x: x ** 2))`.
- Keras warns that Lambda layers have serious (de)serialization limits: the model is saved by serializing Python bytecode, "fundamentally non-portable and potentially unsafe", and should only be loaded in the same environment. For real work, subclass `Layer` and implement `get_config()`.

### Source 9: `functools.partial`, `operator`, and `defaultdict`
**URLs:** https://docs.python.org/3/library/functools.html#functools.partial · https://docs.python.org/3/library/operator.html · https://docs.python.org/3/library/collections.html#defaultdict-objects

- `partial(func, *args, **keywords)` freezes arguments; extra call arguments are appended and extra keywords override stored ones. The docs show a roughly equivalent nested function and note the `func`, `args`, `keywords` attributes.
- `partial` objects are callable, weak-referenceable, and can have attributes; `__name__` and `__doc__` are not created automatically.
- `operator.itemgetter`, `attrgetter`, `methodcaller` build fast accessor callables for `map`, `sorted`, `groupby` and friends. For simple access they replace a lambda and say more.
- `defaultdict(default_factory)` calls the factory with no arguments for a missing key. `defaultdict(lambda: [])` is the inline way to get a fresh list per key; the docs' `constant_factory(value)` returns `lambda: value`. A recursive factory, `tree = lambda: defaultdict(tree)`, builds an arbitrarily deep tree.

## How it works inside

A lambda and a `def` produce the same object type, `types.FunctionType`, through the same runtime path. The compiler only changes three things:

| property | `def f(x): return x + 1` | `g = lambda x: x + 1` |
|---|---|---|
| `__name__` | `'f'` | `'<lambda>'` |
| `__qualname__` | `'f'`, or `'outer.<locals>.f'` | `'<lambda>'`, or `'outer.<locals>.<lambda>'` |
| `__code__.co_name` | `'f'` | `'<lambda>'` |
| `__doc__` | docstring or `None` | always `None` |
| `__annotations__` | allowed | always `{}` |
| body bytecode | identical for an identical body | identical for an identical body |

The function object holds a code object, globals, defaults, keyword defaults, and a closure tuple of cells. A lambda that mentions an outer variable gets the same cell-based closure as a nested `def`: `make()` below returns a function reading the current value of `n`, so changing `n` after creation changes the result.

```python
def make():
    n = 1
    f = lambda: n
    n = 2
    return f

make()()   # 2: the cell now holds 2
```

Default arguments are the opposite: they are evaluated once, when the function object is created, and stored in `__defaults__`. That is why `lambda i=i: i` works as a snapshot and why `lambda x=[]: x.append(1)` keeps appending to one list.

Lambdas are also full descriptors. A lambda stored on a class becomes a method and receives `self`:

```python
class C:
    f = lambda self: self
C().f()    # the instance
```

But a lambda in a class body does not see the class namespace as a closure. Name lookup inside it goes to the enclosing function (or globals), not to class attributes.

## Code that runs

```python
f = lambda x, y=2, *a, k=3, **kw: (x, y, a, k, kw)
f(1, 4, 5, 6, k=7, z=8)
# (1, 4, (5, 6), 7, {'z': 8})

pairs = [('b', 2), ('a', 1)]
sorted(pairs, key=lambda p: p[1])
# [('a', 1), ('b', 2)]

fs = [lambda: i for i in range(3)]
[x() for x in fs]          # [2, 2, 2]
fs = [lambda i=i: i for i in range(3)]
[x() for x in fs]          # [0, 1, 2]
```

## Where lambdas earn their place

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A choice map: for an inline one-expression callable use lambda; for a named, reused function with statements or annotations use def; to freeze arguments or get pickling and introspection use partial or operator.">
<defs><marker id="d033d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="150" y="16" width="180" height="38" rx="6"/>
<text x="240" y="40" text-anchor="middle">need a callable here?</text>
<path class="ln" d="M240,54 V78 H90 V104" marker-end="url(#d033d)"/>
<path class="ln" d="M240,54 V104" marker-end="url(#d033d)"/>
<path class="ln" d="M240,54 V78 H390 V104" marker-end="url(#d033d)"/>
<rect class="bxa" x="20" y="106" width="140" height="72" rx="6"/>
<text class="h" x="90" y="128" text-anchor="middle">lambda</text>
<text class="s" x="90" y="148" text-anchor="middle">inline</text>
<text class="s m" x="90" y="166" text-anchor="middle">one expression</text>
<rect class="bx" x="170" y="106" width="140" height="72" rx="6"/>
<text class="h" x="240" y="128" text-anchor="middle">def</text>
<text class="s" x="240" y="148" text-anchor="middle">named</text>
<text class="s m" x="240" y="166" text-anchor="middle">statements + types</text>
<rect class="bx" x="320" y="106" width="140" height="72" rx="6"/>
<text class="h" x="390" y="128" text-anchor="middle">partial / operator</text>
<text class="s" x="390" y="148" text-anchor="middle">frozen args</text>
<text class="s m" x="390" y="166" text-anchor="middle">picklable</text>
<text class="s m" x="20" y="204">typical: key= and callbacks → lambda · reuse or tracebacks → def</text>
<text class="s m" x="20" y="222">argument binding or pickling → partial · item/attr access → itemgetter</text>
</svg>
<figcaption>The useful question is not "lambda or def" but "does this callable need a name, statements, or pickling?" If none of those, a lambda keeps the function where it is used.</figcaption>
</figure>

- **Key functions** in `sorted`, `min`, `max`, `groupby`: a one-line projection is exactly the case lambda was made for.
- **Callbacks** in small scripts and GUI code: a button command that ignores its arguments, e.g. `lambda: run(job)`. Bind loop values with defaults if the callback runs later.
- **Factories**: `defaultdict(lambda: [])`, `constant_factory(value)`, `tree = lambda: defaultdict(tree)`.
- **Elementwise escape hatches**: pandas `apply`, `map` over a small sequence, Keras `Lambda` for quick experimentation.
- **Not for naming.** If it gets a name, use `def`. If it just freezes arguments or accesses an item, `partial` / `itemgetter` is clearer, faster, and picklable.

## Pitfalls

- **Late binding in loops.** All lambdas share the loop variable's cell; bind with a default or use `partial`. Same in list comprehensions: `[lambda: i for i in range(3)]` gives `[2, 2, 2]`.
- **Class scope is skipped.** A lambda in a class body resolves free names in the enclosing function or globals, never in the class namespace.
- **Mutable defaults.** `lambda x=[]: x.append(1)` reuses one list across calls, exactly like a `def`.
- **Assigned lambdas lose their name.** Tracebacks show `<lambda>` and `pickle` fails: `Can't pickle <function <lambda> at ...>: attribute lookup <lambda> on __main__ failed`. A module-level `def` or a `partial` pickles fine.
- **No statements or annotations.** `raise`, `assert`, `try`, `with`, and annotated parameters are syntax errors. The conditional expression is the only branching available.
- **Walrus needs parentheses.** `lambda: x := 1` is a SyntaxError ("cannot use assignment expressions with lambda"); `lambda: (x := 1)` parses and binds `x` inside the lambda.
- **No `await`.** Even inside an `async def`, `lambda: await h()` is a SyntaxError: lambdas cannot be async functions.
- **Readability cliff.** A lambda that needs a tuple trick to carry state (`(calls.append(v), v)[1]`) should be a `def`.

## Source list

1. `docs-lambda-reference.md` — language reference: grammar, same parameter list, no statements or annotations
2. `docs-lambda-tutorial-functional.md` — tutorial and HOWTO: syntactic sugar, closures, sort key, limits
3. `docs-design-faq-lambda.md` — why statements are impossible: expressions cannot nest statements
4. `cpython-codegen-lambda.md` — `codegen_lambda`, `codegen_make_closure`, `MAKE_FUNCTION`, identical body bytecode
5. `docs-programming-faq-late-binding.md` — loop lambdas share the outer variable; default arg fixes it
6. `pep8-lambda.md` — never bind a lambda to an identifier; `<lambda>` hurts tracebacks
7. `docs-sorting-howto.md` — key is called once per record; `itemgetter`/`partial` alternatives
8. `pandas-apply.md`, `keras-lambda-layer.md` — `apply` gets a Series or ndarray; Keras Lambda is a serialization-limited escape hatch
9. `docs-functools-partial.md`, `docs-operator.md`, `docs-collections-defaultdict.md` — frozen args and introspection; accessor functions; factory callables

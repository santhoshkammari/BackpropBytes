# 011 — Functions Are Objects

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Read the docs and CPython source, then prove every claim in the interpreter (CPython 3.10.12, 64-bit Linux)

## What we are looking at

A `def` statement does not create a subroutine. It creates an **object** of type `function`, then binds a name to it. That object holds the compiled body (a code object), the globals it will read, its default arguments, its closure cells, a docstring, and a dictionary for anything else you want to attach.

This one design choice explains a lot of Python that otherwise looks like separate features: functions can be stored in lists and dicts, passed to `map`, returned from factories, decorated, given attributes by frameworks, bound into methods, and inspected by `inspect.signature`. `self` is not magic either: a function stored on a class is a *descriptor*, and reading it through an instance returns a *method object* that remembers the instance.

The rest of this note is the object model behind that sentence.

## Idea: `def` is an assignment

Names in Python are bindings, not boxes. `x = 1` binds the name `x` to an int object; `def f(): ...` binds `f` to a function object. Both are executed statements, and both can be repeated, rebound, aliased, or put in a data structure.

```python
def f(x):
    return x + 1

type(f)              # <class 'function'>
isinstance(f, object)  # True
type(f).__mro__      # (<class 'function'>, <class 'object'>)
g = f                # two names, one object
f is g               # True
f = 10               # rebinding the name does not destroy the function
g(1)                 # 2: g still points at the function object
```

The `function` type is a class like any other, so functions are instances. It is a *sealed* class, though: the interpreter refuses to let you subclass it.

```python
import types

class Sub(types.FunctionType):
    pass
# TypeError: type 'function' is not an acceptable base type
```

The docs say it plainly: "Even code is represented by objects." A function is one of those objects, and its type decides what it can do: be called, be read as an attribute, be weakly referenced, hold a `__dict__`.

## How it works inside

### 1. `def` builds a function from a code object

The compiler turns the body into a **code object**: bytecode plus the constants, local names and free-variable names it needs. At runtime the `def` statement emits a `MAKE_FUNCTION` instruction, which builds a function object around that code object and attaches the pieces known at that moment (defaults, keyword-only defaults, closure cells, annotations).

The CPython header says exactly this:

> Function objects are created by the execution of the 'def' statement. They reference a code object in their `__code__` attribute, which is a purely syntactic object, i.e. nothing more than a compiled version of some source code lines. There is one code object per source code "fragment", but each code object can be referenced by zero or many function objects depending only on how many times the 'def' statement in the source was executed so far.
>
> — `Include/cpython/funcobject.h`

That last sentence matters: the *code* is shared, the *function objects* are not.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The def statement compiles once to a code object. Running MAKE_FUNCTION twice from it creates two function objects, inner with k equal to 2 and inner with k equal to 3, each with its own closure cell.">
<defs><marker id="p11a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">def is executed, not declared</text>
<rect class="bx" x="140" y="38" width="200" height="52" rx="6"/>
<text x="240" y="60" text-anchor="middle">code object</text>
<text class="s m mono" x="240" y="78" text-anchor="middle">bytecode and constants</text>
<text class="s m" x="352" y="52">one code object,</text>
<text class="s m" x="352" y="68">shared by every</text>
<text class="s m" x="352" y="84">call that runs it</text>
<path class="ln" d="M240,90 V112 H120 V140"/>
<path class="ln" d="M240,112 H360 V140"/>
<path class="ln" d="M120,140 V142" marker-end="url(#p11a)"/>
<path class="ln" d="M360,140 V142" marker-end="url(#p11a)"/>
<text class="s ac" x="240" y="130" text-anchor="middle">MAKE_FUNCTION</text>
<rect class="bxa" x="20" y="144" width="200" height="44" rx="6"/>
<text x="120" y="164" text-anchor="middle">function inner</text>
<text class="s mono" x="120" y="180" text-anchor="middle">k=2</text>
<rect class="bxa" x="260" y="144" width="200" height="44" rx="6"/>
<text x="360" y="164" text-anchor="middle">function inner</text>
<text class="s mono" x="360" y="180" text-anchor="middle">k=3</text>
<path class="ln" d="M120,188 V206" marker-end="url(#p11a)"/>
<path class="ln" d="M360,188 V206" marker-end="url(#p11a)"/>
<rect class="bxo" x="20" y="208" width="200" height="34" rx="6"/>
<text class="s" x="120" y="229" text-anchor="middle">cell: 2</text>
<rect class="bxo" x="260" y="208" width="200" height="34" rx="6"/>
<text class="s" x="360" y="229" text-anchor="middle">cell: 3</text>
<text class="s m" x="240" y="274" text-anchor="middle">two calls to make(): one code object, two functions, two cells</text>
</svg>
<figcaption>Each run of the def statement builds a new function object; only the code object is reused.</figcaption>
</figure>

```python
def make(k):
    def inner(x):
        return x * k
    return inner

a, b = make(2), make(3)
a.__code__ is b.__code__        # True: one code object
a.__closure__[0].cell_contents  # 2
b.__closure__[0].cell_contents  # 3
a(5), b(5)                     # (10, 15)
```

### 2. What the object holds

A CPython function is a single heap struct, `PyFunctionObject`. Its fields map one-to-one onto the attributes the docs list:

| Field group | Attributes | What it is |
| --- | --- | --- |
| behavior | `__code__`, `__globals__`, `__builtins__` | the bytecode to run and the namespaces it runs against |
| arguments | `__defaults__`, `__kwdefaults__`, `__closure__` | values filled in when arguments are missing |
| identity | `__name__`, `__qualname__`, `__module__`, `__doc__` | what introspection and pickling read |
| extras | `__dict__`, `__annotations__`, `__type_params__` | metadata anyone can attach |

The type itself carries the interesting slots: `tp_call` (so `f()` works), `tp_descr_get` (so `a.m` binds), `tp_dictoffset` (so every function has its own `__dict__`), `tp_weaklistoffset` (so weak references work), and the GC flag (functions can take part in reference cycles).

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="One function object on the left with its fields grouped into behavior, arguments, identity and extras. Arrows point from it to the objects it references: a code object, the module globals dict, a defaults tuple and a closure tuple of cells.">
<defs><marker id="p11b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="40" width="190" height="210" rx="8"/>
<text class="h" x="115" y="64" text-anchor="middle">function object</text>
<text class="s mono" x="34" y="92">__code__</text>
<text class="s mono" x="34" y="112">__globals__</text>
<text class="s mono" x="34" y="132">__defaults__</text>
<text class="s mono" x="34" y="152">__closure__</text>
<text class="s mono" x="34" y="172">__dict__</text>
<text class="s mono" x="34" y="192">__name__</text>
<text class="s m" x="34" y="220">also: name, module,</text>
<text class="s m" x="34" y="236">doc, annotations</text>
<path class="ln" d="M210,86 H262" marker-end="url(#p11b)"/>
<path class="ln" d="M210,106 H262" marker-end="url(#p11b)"/>
<path class="ln" d="M210,126 H262" marker-end="url(#p11b)"/>
<path class="ln" d="M210,146 H262" marker-end="url(#p11b)"/>
<rect class="bx" x="264" y="64" width="216" height="40" rx="6"/>
<text class="s" x="372" y="89" text-anchor="middle">code object (bytecode)</text>
<rect class="bx" x="264" y="118" width="216" height="40" rx="6"/>
<text class="s" x="372" y="143" text-anchor="middle">globals dict (the module)</text>
<rect class="bx" x="264" y="172" width="216" height="40" rx="6"/>
<text class="s" x="372" y="197" text-anchor="middle">defaults tuple</text>
<rect class="bxo" x="264" y="226" width="216" height="40" rx="6"/>
<text class="s" x="372" y="251" text-anchor="middle">closure: tuple of cells</text>
</svg>
<figcaption>A function object is a record of references: code, globals, defaults, closure, and a dict of extra attributes.</figcaption>
</figure>

```python
def sq(x):
    "square"
    return x * x

type(sq)                    # <class 'function'>
sq.__name__, sq.__qualname__  # ('sq', 'sq')
sq.__doc__                  # 'square'
sq.__code__.co_varnames     # ('x',)
sq.__globals__ is globals()  # True: the module namespace
sq.__defaults__             # None
sq.__closure__              # None
sq.tag = "seen"             # arbitrary attribute
sq.__dict__                 # {'tag': 'seen'}
```

Two details are easy to miss. First, `__dict__` is not allocated at creation: in C it starts as `NULL` and is made the first time something is stored or read through it. Second, arbitrary attributes are a CPython feature of *user-defined* functions only; the docs note that built-in functions do not support them (yet).

### 3. Calling uses the type, not the object's dict

`f(2)` compiles to a call instruction. At runtime the interpreter looks up `tp_call` on `type(f)` — it does **not** look for a `__call__` attribute in `f.__dict__`. For functions that slot is `PyVectorcall_Call`, which forwards to `_PyFunction_Vectorcall`: it binds arguments (positional, keyword, defaults), creates a frame holding the locals and the value stack, and starts executing the code object's bytecode. The return value travels back as the frame's result.

This is the general rule for all special methods: they are looked up on the type, which is why this does not do what it looks like it should.

```python
def f(): return 1
f.__call__ = lambda: 99
f()            # 1: the type's tp_call wins
f.__call__()   # 99: ordinary attribute lookup finds the instance entry
```

Frames are heap objects too, and the recursion limit counts them: on this interpreter `sys.getrecursionlimit()` is `1000`, and a function that calls itself 900 times still fits.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Calling f of 2 goes through the CALL instruction to the type's tp_call slot, then PyVectorcall_Call, then _PyFunction_Vectorcall, which creates a frame with locals and a value stack. Running the code object's bytecode produces the return value, which goes back to the caller.">
<defs><marker id="p11c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p11d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">f(2) from the inside</text>
<rect class="bx" x="20" y="38" width="220" height="34" rx="5"/>
<text class="s mono" x="130" y="60" text-anchor="middle">CALL  (bytecode)</text>
<path class="ln" d="M130,72 V94" marker-end="url(#p11c)"/>
<rect class="bxa" x="20" y="96" width="220" height="34" rx="5"/>
<text class="s mono" x="130" y="118" text-anchor="middle">type(f).tp_call</text>
<path class="ln" d="M130,130 V152" marker-end="url(#p11c)"/>
<rect class="bxa" x="20" y="154" width="220" height="34" rx="5"/>
<text class="s mono" x="130" y="176" text-anchor="middle">PyVectorcall_Call</text>
<path class="ln" d="M130,188 V210" marker-end="url(#p11c)"/>
<rect class="bxa" x="20" y="212" width="220" height="34" rx="5"/>
<text class="s mono" x="130" y="234" text-anchor="middle">_PyFunction_Vectorcall</text>
<path class="ln" d="M130,246 V268" marker-end="url(#p11c)"/>
<rect class="bx" x="20" y="270" width="220" height="46" rx="5"/>
<text class="s" x="130" y="289" text-anchor="middle">frame: locals + value stack</text>
<text class="s m" x="130" y="306" text-anchor="middle">runs __code__</text>
<path class="la" d="M240,293 H400 V58 H242" marker-end="url(#p11d)"/>
<text class="s ac" x="410" y="180" text-anchor="middle" transform="rotate(90 410 180)">return value</text>
<text class="s wa" x="240" y="34">f.__dict__ is never consulted</text>
</svg>
<figcaption>The call goes through the function type's slot into a new frame; the object's own dictionary plays no part.</figcaption>
</figure>

### 4. Functions are descriptors: this is where `self` comes from

A descriptor is any object whose type defines `__get__`, `__set__` or `__delete__`. Functions define only `__get__`, so they are **non-data descriptors**. Their `tp_descr_get` is `func_descr_get` in `Objects/funcobject.c`, and it is three lines of logic:

```c
if (obj == Py_None || obj == NULL) {
    return Py_NewRef(func);
}
return PyMethod_New(func, obj);
```

So `A.m` returns the function unchanged, while `a.m` returns a new **method object** holding two references: `__func__` (the function) and `__self__` (the instance). Calling the method calls the function with `__self__` inserted before the arguments. That is the entire origin of `self`; the docs' pure-Python equivalent is:

```python
class Function:
    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return MethodType(self, obj)
```

Because functions are non-data descriptors, an entry in the instance dictionary beats them: `a.m = 5` shadows the method. And because binding only happens for attributes found on the *class*, a function stored on an instance stays an ordinary function.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="Looking up a dot m on an instance finds the function in the class dictionary. The function's get method receives the instance and returns a method object that stores the function in func and the instance in self. Calling it turns a dot m of 3 into A dot m of a and 3.">
<defs><marker id="p11e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p11f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">a.m is a lookup, not a stored value</text>
<rect class="bx" x="20" y="46" width="170" height="40" rx="5"/>
<text class="s mono" x="105" y="71" text-anchor="middle">A.__dict__['m']</text>
<text class="s m" x="105" y="102" text-anchor="middle">function</text>
<rect class="bxa" x="20" y="116" width="170" height="40" rx="5"/>
<text class="s mono" x="105" y="141" text-anchor="middle">a</text>
<text class="s m" x="105" y="172" text-anchor="middle">instance of A</text>
<path class="ln" d="M190,66 H220 V94" marker-end="url(#p11e)"/>
<path class="ln" d="M190,136 H220 V114" marker-end="url(#p11e)"/>
<rect class="bxa" x="222" y="76" width="180" height="50" rx="5"/>
<text class="s mono" x="312" y="98" text-anchor="middle">function.__get__</text>
<text class="s mono" x="312" y="116" text-anchor="middle">(a, A)</text>
<path class="la" d="M312,126 V154" marker-end="url(#p11f)"/>
<rect class="bxo" x="222" y="156" width="180" height="56" rx="5"/>
<text x="312" y="178" text-anchor="middle">method</text>
<text class="s mono" x="312" y="198" text-anchor="middle">__func__  __self__</text>
<text class="s m" x="414" y="78">non-data</text>
<text class="s m" x="414" y="94">descriptor:</text>
<text class="s m" x="414" y="110">dict wins</text>
<text class="s m" x="414" y="182">self is</text>
<text class="s m" x="414" y="198">the second</text>
<text class="s m" x="414" y="214">reference</text>
<text class="s mono" x="312" y="252" text-anchor="middle">a.m(3)  ==  A.m(a, 3)</text>
<text class="s m" x="312" y="278" text-anchor="middle">a fresh method object every time you write a.m</text>
</svg>
<figcaption>Attribute lookup finds the function on the class, calls its get, and wraps the function together with the instance.</figcaption>
</figure>

```python
class A:
    def m(self, x):
        return x

A.m                  # <function A.m at 0x...>
A().m                # <bound method A.m of <__main__.A object at 0x...>>
A.m is A.__dict__["m"]  # True
a = A()
a.m.__func__ is A.m   # True
a.m.__self__ is a    # True
a.m(3) == A.m(a, 3)   # True
a.m is a.m           # False: a new method object each access
a.m = 5
a.m                  # 5: the instance dict shadows a non-data descriptor
```

### 5. State lives on the object: defaults, closures, attributes

Because the function is an object, everything about it is mutable state that can be inspected and changed:

- **Defaults** are evaluated once, when the `def` runs, and stored in `__defaults__`. A mutable default is therefore one shared list for every call.
- **Closure cells** are stored in `__closure__`, one cell per free variable. Cells are shared by every function that closed over the same variable, which is why lambdas made in a loop all see the final value.
- **Attributes** go in the function's `__dict__`, which is per object, not per name. Aliases see each other's writes. Decorators use this bag to attach metadata; `functools.singledispatch` keeps its whole dispatch registry on the function it decorates.

```python
def add(x, acc=[]):
    acc.append(x)
    return acc

add(1)            # [1]
add(2)            # [1, 2]: the same list again
add.__defaults__  # ([1, 2],)
```

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="Two panels. On the left, calls to make with 2 and 3 give two functions that share one code object but have their own cells, so results are 10 and 15. On the right, three lambdas made in a loop share one cell holding i equal to 2, so every call gives 2.">
<defs><marker id="p11g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="gr" x1="250" y1="16" x2="250" y2="262"/>
<text class="h" x="20" y="22">each call has its own cell</text>
<text class="h" x="270" y="22">a loop shares one cell</text>
<rect class="bx" x="20" y="38" width="210" height="34" rx="5"/>
<text class="s mono" x="125" y="60" text-anchor="middle">code object</text>
<rect class="bxw" x="270" y="38" width="210" height="34" rx="5"/>
<text class="s mono" x="375" y="60" text-anchor="middle">code object</text>
<path class="ln" d="M70,72 V104" marker-end="url(#p11g)"/>
<path class="ln" d="M180,72 V104" marker-end="url(#p11g)"/>
<path class="ln" d="M315,72 V104" marker-end="url(#p11g)"/>
<path class="ln" d="M375,72 V104" marker-end="url(#p11g)"/>
<path class="ln" d="M435,72 V104" marker-end="url(#p11g)"/>
<rect class="bx" x="20" y="106" width="90" height="34" rx="5"/>
<text class="s mono" x="65" y="128" text-anchor="middle">inner k=2</text>
<rect class="bx" x="130" y="106" width="90" height="34" rx="5"/>
<text class="s mono" x="175" y="128" text-anchor="middle">inner k=3</text>
<rect class="bxw" x="270" y="106" width="60" height="34" rx="5"/>
<text class="s mono" x="300" y="128" text-anchor="middle">lambda</text>
<rect class="bxw" x="345" y="106" width="60" height="34" rx="5"/>
<text class="s mono" x="375" y="128" text-anchor="middle">lambda</text>
<rect class="bxw" x="420" y="106" width="60" height="34" rx="5"/>
<text class="s mono" x="450" y="128" text-anchor="middle">lambda</text>
<path class="ln" d="M65,140 V172" marker-end="url(#p11g)"/>
<path class="ln" d="M175,140 V172" marker-end="url(#p11g)"/>
<path class="lw" d="M300,140 V180 H360 V190" marker-end="url(#p11g)"/>
<path class="lw" d="M375,140 V190" marker-end="url(#p11g)"/>
<path class="lw" d="M450,140 V180 H390 V190" marker-end="url(#p11g)"/>
<rect class="bxo" x="20" y="174" width="90" height="32" rx="5"/>
<text class="s mono" x="65" y="195" text-anchor="middle">cell 2</text>
<rect class="bxo" x="130" y="174" width="90" height="32" rx="5"/>
<text class="s mono" x="175" y="195" text-anchor="middle">cell 3</text>
<rect class="bxw" x="330" y="192" width="90" height="32" rx="5"/>
<text class="s mono" x="375" y="213" text-anchor="middle">cell i=2</text>
<text class="s ok" x="125" y="238" text-anchor="middle">a(5)=10  b(5)=15</text>
<text class="s wa" x="375" y="252" text-anchor="middle">all three give 2</text>
</svg>
<figcaption>Separate calls get separate cells; lambdas made inside one loop close over the same cell, so they all see its final value.</figcaption>
</figure>

```python
fs = [lambda: i for i in range(3)]
[f() for f in fs]          # [2, 2, 2]: one shared cell
fs = [lambda i=i: i for i in range(3)]
[f() for f in fs]          # [0, 1, 2]: i captured as a default
```

### 6. Many things are callable; only some are functions

`callable(x)` asks whether `type(x)` has a call slot, so the family is wider than `function`:

| Value | Type | Callable? | Binds on instance lookup? |
| --- | --- | --- | --- |
| `def` function | `function` | yes | yes: returns a method |
| `a.m` | `method` | yes | already bound: `__get__` returns itself |
| `functools.partial` | `functools.partial` | yes | no: no `__get__` |
| class `A` | `type` | yes (calls `__new__`/`__init__`) | no |
| `A()` with `__call__` | `A` | yes | only if `A` defines `__get__` |
| `len` | `builtin_function_or_method` | yes | no |

A class is itself an object, and `type` is an instance of itself. This is the same story one level up: types are objects whose type is `type`.

The `partial` row has a practical consequence: a partial stored in a class body stays a partial when read through an instance.

```python
import functools

class D:
    def m(self, x):
        return x
    pm = functools.partial(m, x=1)

D().pm()  # TypeError: D.m() missing 1 required positional argument: 'self'
D.m(D(), x=1)  # 1
```

## Pitfalls

1. **The mutable default.** `def f(x, acc=[])` keeps one list for the lifetime of the function object. Use `None` and create inside.
2. **Late binding in loops.** Every lambda closes over the *same cell*, so all see the last value. Capture with a default (`i=i`) or a factory call.
3. **Identity, not equality.** Functions compare equal only to themselves and hash by identity. Two identical lambdas are two dict keys. A lambda also cannot be pickled: `PicklingError: Can't pickle <function <lambda> ...>: attribute lookup <lambda> on __main__ failed`. A named top-level function pickles by module and qualified name, and unpickling imports it fresh.
4. **`__code__` is shared behavior, not a copy.** Assigning `f.__code__ = g.__code__` changes every name that points at `f`. It also fails if the free-variable counts differ: `ValueError: f1() requires a code object with 0 free vars, not 1`.
5. **A partial is not a method.** It has no `__get__`, so it does not receive `self` when read from an instance.
6. **Method attributes are read-only.** `a.m.__dict__` belongs to the underlying function; setting on the method raises `AttributeError: 'method' object has no attribute ...`.
7. **Recursion looks up the name at call time.** If a function calls itself by its global name, rebinding that name changes the recursion target. `g = fact; fact = lambda n: 0; g(5)` returns `0`.
8. **`__defaults__` is live.** `f.__defaults__ = (0,)` changes every future call, including calls made through other names. Decorators and test frameworks can do this behind your back.

## Recall

1. What does `def` actually execute, and which object holds the bytecode?
2. Why is `A.m` a function but `A().m` a method?
3. Where does `self` come from when you call `a.m()`?
4. What do two closures from the same factory share, and what do they not share?
5. Why does setting `f.__call__` not change what `f()` does?
6. Why is a mutable default argument dangerous?

<details><summary>Answers</summary>

1. `MAKE_FUNCTION` runs: it builds a `function` object around a code object and attaches defaults, closure and annotations, then binds a name. The code object (held in `__code__`) holds the bytecode.
2. A function stored on a class is a non-data descriptor: reading it through the class calls `__get__(None, A)` which returns the function, while reading it through an instance calls `__get__(a, A)` which returns a method object.
3. The method object stores `__self__` (the instance) and `__func__` (the function); calling it prepends `__self__` to the arguments.
4. They share the code object, the globals, and any cell that both closed over. Each has its own function object, its own `__dict__`, and its own closure tuple of cells when created by separate calls.
5. Special methods are looked up on the type, not on the instance dictionary. `f()` uses `type(f).tp_call`; `f.__call__` is only an ordinary attribute.
6. Defaults are evaluated once, when the `def` runs, and stored in `__defaults__`. A mutable default is one object reused by every call, so changes leak between calls.

</details>

## Key facts

- `type(f)` is `function` (`types.FunctionType`), a class whose only base is `object`; functions are GC-tracked, weak-referenceable, and not subclassable.
- A function object references a code object, a globals dict, defaults, kwdefaults and closure cells. The code object is shared between closures; the function objects are not.
- Functions are non-data descriptors (`tp_descr_get` set, `tp_descr_set` empty). That single fact is the mechanism behind methods; the same protocol implements `classmethod`, `staticmethod` and `property`.
- Calling goes through the *type's* `tp_call`/vectorcall into a new frame; `f.__dict__` is never consulted.
- `f.__dict__` holds arbitrary attributes, is created on demand, and is shared by every alias of that object. Bound methods expose it read-only.
- Defaults and cells are mutable per-object state: the two classic bug factories are the mutable default and the loop closure.

## Sources

- Python docs, *The Python Language Reference* §3.1 Objects, values and types, and §3.2.8 Callable types (user-defined functions, instance methods, classes): https://docs.python.org/3/reference/datamodel.html
- Python docs, *Descriptor HowTo Guide* ("Functions and methods", "Kinds of methods"): https://docs.python.org/3/howto/descriptor.html
- Python docs, `functools` (`partial`, `wraps`, `singledispatch`): https://docs.python.org/3/library/functools.html
- PEP 232, *Function Attributes*: https://peps.python.org/pep-0232/
- CPython source, `Include/cpython/funcobject.h` and `Objects/funcobject.c` (the `PyFunctionObject` fields and the `PyFunction_Type` slots): https://github.com/python/cpython/blob/main/Objects/funcobject.c
- Verified claims were run in CPython 3.10.12; version-tagged details (`__builtins__` 3.10, `__type_params__` 3.12, `__annotate__` 3.14) come from the current docs.

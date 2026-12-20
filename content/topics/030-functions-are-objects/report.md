# 030 — Functions Are Objects

**Part:** Python & Scientific Computing · **Status:** done · **Started:** 2026-12-20<br>
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`def` looks like a declaration, but it is a statement that runs. Each time it runs it builds a
function object on the heap and binds a name to it. That object has a type (`function`), a
refcount, a dictionary, and fields pointing at the code it runs, the globals it reads, the
defaults it applies and the closure cells it captured. Calling it is not special to the name:
`sq(3)` calls whatever object `sq` points at, and any object whose type has a call slot can take
its place. This note follows a function from `def` to the call, then through the consequences:
methods are functions bound on attribute access, classes and instances are callable too, and
attributes on functions are how decorators, hooks and test frameworks attach metadata.

---

## Deep reads

### Source 1: CPython `Include/cpython/funcobject.h` — the object is a struct
**URL:** https://github.com/python/cpython/blob/main/Include/cpython/funcobject.h

- `PyFunctionObject` starts with `PyObject_HEAD`: reference count and type pointer, exactly like
  every other Python object.
- Then come the common fields: `func_globals`, `func_builtins`, `func_name`, `func_qualname`,
  `func_code`, `func_defaults` (NULL or tuple), `func_kwdefaults` (NULL or dict),
  `func_closure` (NULL or tuple of cells).
- Then `func_doc`, `func_dict` ("The __dict__ attribute, a dict or NULL"), `func_weakreflist`,
  `func_module`, `func_annotations`, `func_annotate`, `func_typeparams`, a `vectorcall` pointer
  and a 32-bit `func_version`.
- The header comment: "Function objects are created by the execution of the 'def' statement.
  They reference a code object in their __code__ attribute... There is one code object per
  source code 'fragment', but each code object can be referenced by zero or many function
  objects depending only on how many times the 'def' statement in the source was executed so
  far."
- Invariant in the struct: `PyTuple_Size(func_closure) == PyCode_GetNumFree(func_code)`.

<figure class="dg">
<svg viewBox="0 0 480 345" role="img" aria-label="Fields of a function object: the standard header, globals, code, defaults, keyword defaults, closure, name, attribute dictionary and vectorcall pointer, each pointing at the object it stores.">
<defs><marker id="d030a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">f = function object on the heap</text>
<rect class="bxa" x="10" y="40" width="190" height="270" rx="6"/>
<rect class="bx" x="268" y="50" width="200" height="26" rx="4"/>
<text class="s mono" x="22" y="68">ob_refcnt | ob_type</text>
<text class="s" x="278" y="68">type: function</text>
<rect class="bx" x="268" y="78" width="200" height="26" rx="4"/>
<text class="s mono" x="22" y="96">func_globals</text>
<text class="s" x="278" y="96">module __dict__</text>
<rect class="bx" x="268" y="106" width="200" height="26" rx="4"/>
<text class="s mono" x="22" y="124">func_code</text>
<text class="s" x="278" y="124">code object</text>
<rect class="bx" x="268" y="134" width="200" height="26" rx="4"/>
<text class="s mono" x="22" y="152">func_defaults</text>
<text class="s" x="278" y="152">tuple or NULL</text>
<rect class="bx" x="268" y="162" width="200" height="26" rx="4"/>
<text class="s mono" x="22" y="180">func_kwdefaults</text>
<text class="s" x="278" y="180">dict or NULL</text>
<rect class="bx" x="268" y="190" width="200" height="26" rx="4"/>
<text class="s mono" x="22" y="208">func_closure</text>
<text class="s" x="278" y="208">cells or NULL</text>
<rect class="bx" x="268" y="218" width="200" height="26" rx="4"/>
<text class="s mono" x="22" y="236">func_name</text>
<text class="s" x="278" y="236">'sq'</text>
<rect class="bx" x="268" y="246" width="200" height="26" rx="4"/>
<text class="s mono" x="22" y="264">func_dict</text>
<text class="s" x="278" y="264">dict or NULL (lazy)</text>
<rect class="bx" x="268" y="274" width="200" height="26" rx="4"/>
<text class="s mono" x="22" y="292">vectorcall</text>
<text class="s mono" x="278" y="292">_PyFunction_Vectorcall</text>
<path class="ln" d="M200,63 H266" marker-end="url(#d030a)"/>
<path class="ln" d="M200,91 H266" marker-end="url(#d030a)"/>
<path class="ln" d="M200,119 H266" marker-end="url(#d030a)"/>
<path class="ln" d="M200,147 H266" marker-end="url(#d030a)"/>
<path class="ln" d="M200,175 H266" marker-end="url(#d030a)"/>
<path class="ln" d="M200,203 H266" marker-end="url(#d030a)"/>
<path class="ln" d="M200,231 H266" marker-end="url(#d030a)"/>
<path class="ln" d="M200,259 H266" marker-end="url(#d030a)"/>
<path class="ln" d="M200,287 H266" marker-end="url(#d030a)"/>
<text class="s m" x="20" y="330">func_version guards specialized calls</text>
</svg>
<figcaption>Every field is a normal object pointer: the function owns its code, globals, defaults, cells and attribute dict, and its type supplies the call slot.</figcaption>
</figure>

### Source 2: The reference — function definitions
**URL:** https://docs.python.org/3/reference/compound_stmts.html#function-definitions

- "A function definition is an executable statement. Its execution binds the function name in
  the current local namespace to a function object (a wrapper around the executable code for
  the function)."
- "The function definition does not execute the function body; this gets executed only when the
  function is called."
- "This function object contains a reference to the current global namespace as the global
  namespace to be used when the function is called."
- Defaults: "evaluated from left to right when the function definition is executed... evaluated
  once, when the function is defined, and... the same 'pre-computed' value is used for each
  call." The docs warn about mutable defaults and recommend `None` plus an explicit test.
- Decorators: "Decorator expressions are evaluated when the function is defined... The result
  must be a callable, which is invoked with the function object as the only argument. The
  returned value is bound to the function name instead of the function object."
- "Programmer's note: Functions are first-class objects. A 'def' statement executed inside a
  function definition defines a local function that can be returned or passed around."

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Executing a def: LOAD_CONST pushes the code object, MAKE_FUNCTION builds a function object, STORE_NAME binds the name. Running the def twice creates two function objects that share one code object but have separate dictionaries and closures.">
<defs><marker id="d030b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">def is executable: code in, function out</text>
<rect class="bx" x="20" y="40" width="140" height="52" rx="5"/>
<text class="s mono" x="90" y="58" text-anchor="middle">LOAD_CONST</text>
<text class="s m" x="90" y="72" text-anchor="middle">code object</text>
<text class="s m" x="90" y="86" text-anchor="middle">stack: [code]</text>
<rect class="bxa" x="170" y="40" width="140" height="52" rx="5"/>
<text class="s mono" x="240" y="58" text-anchor="middle">MAKE_FUNCTION</text>
<text class="s m" x="240" y="72" text-anchor="middle">build the object</text>
<text class="s m" x="240" y="86" text-anchor="middle">stack: [function]</text>
<rect class="bx" x="320" y="40" width="140" height="52" rx="5"/>
<text class="s mono" x="390" y="58" text-anchor="middle">STORE_NAME</text>
<text class="s m" x="390" y="72" text-anchor="middle">bind the name</text>
<text class="s m" x="390" y="86" text-anchor="middle">stack: []</text>
<path class="ln" d="M160,66 H168" marker-end="url(#d030b)"/>
<path class="ln" d="M310,66 H318" marker-end="url(#d030b)"/>
<line class="gr" x1="20" y1="120" x2="460" y2="120"/>
<text class="h" x="20" y="146">the def runs twice</text>
<rect class="bxa" x="160" y="166" width="160" height="44" rx="5"/>
<text class="s mono" x="240" y="184" text-anchor="middle">code object</text>
<text class="s m" x="240" y="200" text-anchor="middle">one per source fragment</text>
<rect class="bxo" x="30" y="246" width="130" height="44" rx="5"/>
<text class="s mono" x="95" y="264" text-anchor="middle">function #1</text>
<text class="s m" x="95" y="280" text-anchor="middle">own dict, cells</text>
<rect class="bxo" x="320" y="246" width="130" height="44" rx="5"/>
<text class="s mono" x="385" y="264" text-anchor="middle">function #2</text>
<text class="s m" x="385" y="280" text-anchor="middle">own dict, cells</text>
<path class="ln" d="M95,246 C95,220 120,212 158,205" marker-end="url(#d030b)"/>
<path class="ln" d="M385,246 C385,220 360,212 322,205" marker-end="url(#d030b)"/>
<text class="s m" x="20" y="326">same bytecode; each object has its own state</text>
</svg>
<figcaption>MAKE_FUNCTION turns the code constant into an object, STORE_NAME binds it, and a second run of the same def makes a second object sharing the code.</figcaption>
</figure>

### Source 3: The reference — calls and the data model
**URLs:** https://docs.python.org/3/reference/expressions.html#calls ·
https://docs.python.org/3/reference/datamodel.html#the-standard-type-hierarchy

- "The primary must evaluate to a callable object (user-defined functions, built-in functions,
  methods of built-in objects, class objects, methods of class instances, and all objects having
  a `__call__()` method are callable). All argument expressions are evaluated before the call is
  attempted."
- For a user-defined function: "The code block for the function is executed, passing it the
  argument list. The first thing the code block will do is bind the formal parameters to the
  arguments... When the code block executes a return statement, this specifies the return value
  of the function call." Falling off the end returns `None`.
- "Classes are callable. These objects normally act as factories for new instances."
- "Instances of arbitrary classes can be made callable by defining a `__call__()` method in their
  class." And: `x(arg1, arg2, ...)` roughly translates to `type(x).__call__(x, arg1, ...)`.
- `function.__dict__` is "The namespace supporting arbitrary function attributes... Function
  objects also support getting and setting arbitrary attributes".
- A method object has `__self__` and `__func__`; "When an instance method object is called, the
  underlying function (__func__) is called, inserting the class instance (__self__) in front of
  the argument list."

### Source 4: descriptor howto — a function is a non-data descriptor
**URL:** https://docs.python.org/3/howto/descriptor.html#functions-and-methods

- "Functions stored in class dictionaries get turned into methods when invoked."
- "Functions include the `__get__()` method for binding methods during attribute access. This
  means that functions are non-data descriptors that return bound methods during dotted lookup
  from an instance."
- The howto's pure-Python sketch mirrors `func_descr_get`: return `self` if `obj is None`, else
  `MethodType(self, obj)`.
- Access through the class returns the plain function; access through an instance returns a
  bound method storing `__func__` and `__self__`: "If you have ever wondered where self comes
  from in regular methods or where cls comes from in class methods, this is it!"
- The data model adds the boundary: "user-defined functions which are attributes of a class
  instance are not converted to bound methods; this only happens when the function is an
  attribute of the class."

<figure class="dg">
<svg viewBox="0 0 480 335" role="img" aria-label="Top: c.m is found on the class, so function.__get__ makes a method holding the function and c. Bottom: c.fn = m stored on the instance stays a plain function, so calling it does not insert self.">
<defs><marker id="d030d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">c.m binds; c.fn does not</text>
<rect class="bx" x="20" y="38" width="120" height="54" rx="5"/>
<text class="s mono" x="80" y="60" text-anchor="middle">class C</text>
<text class="s" x="80" y="80" text-anchor="middle">m: function</text>
<rect class="bx" x="20" y="120" width="120" height="36" rx="5"/>
<text class="mono" x="80" y="143" text-anchor="middle">c</text>
<rect class="bxa" x="180" y="88" width="130" height="50" rx="5"/>
<text class="s mono" x="245" y="108" text-anchor="middle">function.__get__</text>
<text class="s m" x="245" y="124" text-anchor="middle">(c, C)</text>
<rect class="bxo" x="350" y="78" width="110" height="66" rx="5"/>
<text class="s mono" x="405" y="98" text-anchor="middle">method</text>
<text class="s m" x="405" y="116" text-anchor="middle">__func__ → m</text>
<text class="s m" x="405" y="132" text-anchor="middle">__self__ → c</text>
<path class="ln dash" d="M140,65 C158,65 160,96 178,100" marker-end="url(#d030d)"/>
<text class="s m" x="158" y="58" text-anchor="middle">lookup</text>
<path class="la" d="M140,138 C158,138 160,126 178,122" marker-end="url(#d030d)"/>
<text class="s ac" x="158" y="152" text-anchor="middle">c.m</text>
<path class="la" d="M310,113 H348" marker-end="url(#d030d)"/>
<text class="s m" x="20" y="180">c.m(1) ≡ C.m(c, 1)</text>
<line class="gr" x1="20" y1="196" x2="460" y2="196"/>
<text class="h" x="20" y="222">c.fn = m: stored on the instance</text>
<rect class="bx" x="20" y="236" width="120" height="36" rx="5"/>
<text class="mono" x="80" y="259" text-anchor="middle">c</text>
<rect class="bx" x="180" y="236" width="130" height="36" rx="5"/>
<text class="s mono" x="245" y="259" text-anchor="middle">c.fn = m</text>
<rect class="bxw" x="350" y="236" width="110" height="36" rx="5"/>
<text class="s mono" x="405" y="259" text-anchor="middle">function</text>
<path class="ln" d="M140,254 H178" marker-end="url(#d030d)"/>
<path class="ln" d="M310,254 H348" marker-end="url(#d030d)"/>
<text class="s wa" x="20" y="300">no __get__ on instance values: self is not inserted</text>
<text class="s m" x="20" y="322">binding happens only for class attributes</text>
</svg>
<figcaption>Attribute access on an instance finds the class's function, calls its descriptor hook and gets a method; an instance dictionary value is returned as-is.</figcaption>
</figure>

### Source 5: CPython `funcobject.c`, `classobject.c`, `call.c`, `ceval.c` — the machinery
**URLs:** https://github.com/python/cpython/blob/main/Objects/funcobject.c ·
https://github.com/python/cpython/blob/main/Objects/classobject.c ·
https://github.com/python/cpython/blob/main/Objects/call.c ·
https://github.com/python/cpython/blob/main/Python/ceval.c

- `PyFunction_NewWithQualName` allocates with `PyObject_GC_New(PyFunctionObject, &PyFunction_Type)`,
  fills code, globals, builtins, name, qualname, doc and module, sets `func_defaults = NULL`,
  `func_dict = NULL`, `vectorcall = _PyFunction_Vectorcall`, `func_version` unset, then tracks it
  for the GC.
- `func_descr_get` is a few lines: if `obj` is NULL or `None`, return the function; otherwise
  `PyMethod_New(func, obj)`.
- `PyMethod_New` allocates a method object (from a freelist when possible) and stores
  `im_func = func`, `im_self = self`, plus `method_vectorcall`. That vectorcall calls
  `_PyObject_VectorcallPrepend(tstate, func, self, args, ...)`, which is where `self` becomes the
  first argument.
- `PyFunction_Type` has `tp_call = PyVectorcall_Call`, a `tp_vectorcall_offset`, 
  `tp_descr_get = func_descr_get`, `tp_dictoffset` at `func_dict`, and the flags
  `Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_METHOD_DESCRIPTOR`.
- `_PyFunction_Vectorcall` calls `_PyEval_Vector`, which calls `_PyEvalFramePushAndInit` (a frame
  from the function's code, globals, locals and the arguments) and then `_PyEval_EvalFrame`.
- `func_version` is the specialization guard: the `CALL` specializer embeds it, and it is reset
  when `__code__`, defaults, keyword defaults, annotations or the vectorcall pointer change, so
  old specialized calls stop matching.

### Source 6: PEP 232, PEP 3155, PEP 590 — the features that assume objects
**URLs:** https://peps.python.org/pep-0232/ · https://peps.python.org/pep-3155/ ·
https://peps.python.org/pep-0590/

- PEP 232 added `func_dict` (today `__dict__`) to function objects: "This proposal adds a new
  dictionary to function objects, called func_dict (a.k.a. __dict__). This dictionary can be set
  and get using ordinary attribute set and get syntax." It was motivated by projects overloading
  docstrings with parser rules and publishing metadata.
- PEP 232 on methods: they read attributes through the underlying function, and setting
  attributes on bound or unbound methods is disallowed. "If no function attributes have ever
  been set, the function's __dict__ will be empty."
- PEP 3155 added `__qualname__`: the dotted path (`C.f`, `outer.<locals>.inner`) that `repr()` uses.
  For top-level functions it equals `__name__`; it has no module prefix.
- PEP 590 defined the vectorcall protocol: `tp_vectorcall_offset` plus a `vectorcallfunc`
  `(callable, args, nargs, kwnames)` pointer. Function, builtin_function_or_method, method,
  method_descriptor, wrapper_descriptor and method-wrapper use it; `type` can use it too,
  making class calls fast.

### Source 7: `functools`, `pickle`, PyTorch — the same idea in libraries
**URLs:** https://docs.python.org/3/library/functools.html#partial-objects ·
https://docs.python.org/3/library/pickle.html#what-can-be-pickled-and-unpickled ·
https://docs.pytorch.org/docs/2.16/generated/torch.nn.Module.html

- `functools.partial` objects "are like function objects in that they are callable, weak
  referenceable, and can have attributes", but `__name__` and `__doc__` are not created
  automatically. They store `func`, `args` and `keywords`.
- `pickle` handles functions by reference: "functions (built-in and user-defined) accessible from
  the top level of a module (using def, not lambda)" can be pickled, because they "are pickled by
  fully qualified name, not by value... Neither the function's code, nor any of its function
  attributes are pickled." Footnote: "This is why lambda functions cannot be pickled: all lambda
  functions share the same name: <lambda>."
- PyTorch's `nn.Module` is called as a function: "one should call the Module instance afterwards
  instead of [forward] since the former takes care of running the registered hooks while the
  latter silently ignores them." Hooks are plain callables: `register_forward_hook(hook)` fires
  `hook(module, args, output)` after `forward`, and the docs type the argument as `Callable`.

## How a call works, end to end

A call site compiles to a `CALL` instruction with the callable, a `self` slot (or `NULL`) and the
arguments on the stack. The interpreter asks the callable's type for its call slot. For a function
that slot is the vectorcall pointer stored *in the object* (`func_vectorcall` →
`_PyFunction_Vectorcall`), which pushes a frame for `func_code` with `func_globals`, binds the
arguments using the code object's parameter layout, and enters the eval loop. The same shape
covers every callable: a class goes through `type`'s call slot to `__new__` and `__init__`, an
instance goes through its class's `__call__`, a bound method prepends `__self__` and calls the
underlying function.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="A call sq(3): the CALL instruction takes the callable and arguments, function's vectorcall pointer enters _PyFunction_Vectorcall, which pushes a frame for the code object and runs the eval loop, returning 3 to the caller.">
<defs><marker id="d030c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d030e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">what sq(3) does</text>
<rect class="bxa" x="170" y="40" width="140" height="32" rx="5"/>
<text class="s mono" x="240" y="61" text-anchor="middle">sq(3)</text>
<path class="ln" d="M240,72 V94" marker-end="url(#d030c)"/>
<rect class="bx" x="170" y="96" width="140" height="32" rx="5"/>
<text class="s mono" x="240" y="117" text-anchor="middle">CALL 1</text>
<text class="s m" x="20" y="106">stack:</text>
<text class="s m" x="20" y="122">sq, NULL, 3</text>
<path class="ln" d="M240,128 V150" marker-end="url(#d030c)"/>
<rect class="bxa" x="60" y="152" width="360" height="44" rx="5"/>
<text class="s mono" x="240" y="172" text-anchor="middle">_PyFunction_Vectorcall</text>
<text class="s m" x="240" y="190" text-anchor="middle">func, args, kwnames</text>
<path class="ln" d="M240,196 V220" marker-end="url(#d030c)"/>
<rect class="bx" x="60" y="222" width="360" height="44" rx="5"/>
<text class="s mono" x="240" y="242" text-anchor="middle">new frame</text>
<text class="s m" x="240" y="260" text-anchor="middle">code | globals | locals | closure</text>
<path class="ln" d="M240,266 V290" marker-end="url(#d030c)"/>
<rect class="bx" x="60" y="292" width="360" height="44" rx="5"/>
<text class="s mono" x="240" y="312" text-anchor="middle">eval loop</text>
<text class="s m" x="240" y="330" text-anchor="middle">LOAD_FAST x ... RETURN_VALUE</text>
<path class="la" d="M420,314 H456 V56 H312" marker-end="url(#d030e)"/>
<text class="s ac" x="400" y="36" text-anchor="end">return 3</text>
</svg>
<figcaption>The name leads to an object; the object's type leads to a call slot; the call slot builds a frame for the code object and runs it.</figcaption>
</figure>

## Code that runs

A function is a value with attributes, not a special form. Everything here was run in the
interpreter.

```python
def sq(x):
    return x * x

sq.tag = "used by the trainer"
type(sq)                    # <class 'function'>
sq.__dict__                 # {'tag': 'used by the trainer'}
sq.__code__.co_name         # 'sq'
sq.__globals__ is globals() # True
sq(4)                       # 16
```

Running the same `def` twice builds two objects that share bytecode but not state:

```python
def make(offset):
    def add(x):
        return x + offset
    return add

a, b = make(1), make(2)
a.__code__ is b.__code__        # True: one code object
a.__closure__[0].cell_contents  # 1
b.__closure__[0].cell_contents  # 2
a(10), b(10)                   # (11, 12)
a.__dict__ is b.__dict__        # False
```

Storing a function on a class makes it a method; storing it on an instance does not:

```python
class Counter:
    def bump(self):
        return "bump"

c = Counter()
c.bump.__self__ is c             # True
c.bump.__func__ is Counter.bump  # True
c.bump is c.bump                # False: a new method object each access
c.fn = Counter.bump
c.fn()  # TypeError: Counter.bump() missing 1 required positional argument: 'self'
```

Callability lives on the type, and callables come in many shapes:

```python
class Multiplier:
    def __init__(self, k): self.k = k
    def __call__(self, x): return self.k * x

double = Multiplier(2)
double(21)          # 42
double.__call__ = None
double(3)           # 6: the type's slot is used, not the instance dict

class Plain: pass
p = Plain()
p.__call__ = lambda: 1
callable(p)         # False: __call__ must be on the class

from functools import partial
partial(int, base=2)("1010")   # 10
callable(int), callable(len)  # (True, True): classes and C functions too
```

<figure class="dg">
<svg viewBox="0 0 480 355" role="img" aria-label="Six kinds of callable objects: a function, a bound method, a builtin function, a class, an instance whose class defines __call__, and a functools.partial. Each is an object whose type provides the call slot.">
<defs><marker id="d030f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">the same call slot in many shapes</text>
<rect class="bxa" x="150" y="34" width="180" height="34" rx="6"/>
<text class="s mono" x="240" y="56" text-anchor="middle">x is callable?</text>
<path class="ln" d="M240,68 V98" marker-end="url(#d030f)"/>
<rect class="bx" x="40" y="100" width="400" height="216" rx="6"/>
<text class="s m" x="56" y="122">object</text>
<text class="s m" x="230" y="122">the call slot does</text>
<line class="gr" x1="40" y1="130" x2="440" y2="130"/>
<text class="s mono" x="56" y="154">function</text>
<text class="s" x="230" y="154">def / lambda</text>
<line class="gr" x1="56" y1="164" x2="424" y2="164"/>
<text class="s mono" x="56" y="182">method</text>
<text class="s" x="230" y="182">__func__ + __self__</text>
<line class="gr" x1="56" y1="192" x2="424" y2="192"/>
<text class="s mono" x="56" y="210">builtin function</text>
<text class="s" x="230" y="210">len, print</text>
<line class="gr" x1="56" y1="220" x2="424" y2="220"/>
<text class="s mono" x="56" y="238">class</text>
<text class="s" x="230" y="238">__new__ then __init__</text>
<line class="gr" x1="56" y1="248" x2="424" y2="248"/>
<text class="s mono" x="56" y="266">instance</text>
<text class="s" x="230" y="266">class defines __call__</text>
<line class="gr" x1="56" y1="276" x2="424" y2="276"/>
<text class="s mono" x="56" y="294">partial</text>
<text class="s" x="230" y="294">func + frozen args</text>
<text class="s m" x="20" y="340">the name is not what makes it callable: the type is</text>
</svg>
<figcaption>A function, a method, a builtin, a class, an instance and a partial are all just objects whose type answers the call protocol.</figcaption>
</figure>

## Pitfalls

- **Defaults are evaluated once, at `def` time.** `def batch(x, seen=[]): seen.append(x); return seen`
  returns the same list on every call: `[1]`, then `[1, 2]`, then `[1, 2, 3]`. Use `None` and create
  inside the body, or pass the list explicitly.
- **Globals are read at call time, not at def time.** A function returning a module-level `rate`
  sees the value `rate` has when called, so reassigning it changes every existing function's
  result.
- **Function attributes live on the function**, so they are shared by every instance that uses
  it: `Model.fit.mode = "fast"` is visible from `m1.fit` and `m2.fit`. Bound methods can read it
  but setting `m1.fit.mode = ...` raises `AttributeError` (PEP 232).
- **Identity, not value.** Two lambdas with the same body are not equal, and a dict keyed by
  functions keys on identity. Deduplicate callbacks by what they do or store them in a list.
- **Pickling is by qualified name.** Lambdas and functions nested inside another function cannot
  cross a process boundary, which is why a `DataLoader` worker or a `multiprocessing` target
  needs a top-level function (or a picklable callable class).
- **`__code__` is mutable but local to the object.** `a.__code__ = b.__code__` makes `a()` run
  `b`'s bytecode; the two functions still keep their own defaults, closure and dict. CPython also
  resets the function's specialization version, so previously specialized calls fall back.
- **`functools.partial` is not a function.** It has no `__name__`, no `__get__`, and no automatic
  `__doc__`; storing it on a class will not bind `self`.
- **Pass the function, not its result.** `map(clean, rows)` maps; `map(clean(rows), ...)` calls once
  and then tries to iterate the result. Callback bugs are usually this.

## The single fact

A function is an ordinary heap object carrying a code object, a globals dict, defaults, closure
cells and an attribute dict. `def` builds that object and binds a name to it; `name(...)` invokes
the call slot of whatever object the name points at. Methods, classes, instances and partials are
the same idea in other shapes: attribute access binds `self`, the type supplies the call slot, and
`__dict__` on the object is where frameworks hang their metadata.

## Source list

1. `cpython-funcobject-h.md` — `Include/cpython/funcobject.h`: `PyFunctionObject` fields, one code object to many functions, closure invariant
2. `python-ref-functions.md` — function definitions: executable statement, globals reference, defaults once, decorators, first-class objects
3. `python-ref-calls.md` — calls: callable kinds, argument binding, return value
4. `python-datamodel.md` — callable types, function and method attributes, `__call__`, classes and instances
5. `python-descriptor-howto.md` — functions as non-data descriptors, bound method creation, `self` origin
6. `cpython-funcobject-c.md` — `PyFunction_NewWithQualName`, `func_descr_get`, type slots, `func_version`
7. `cpython-classobject-c.md` — `PyMethod_New`, `method_vectorcall`, `im_func` / `im_self`
8. `cpython-call-ceval.md` — `_PyFunction_Vectorcall` → `_PyEval_Vector` → frame → eval loop
9. `pep-232-function-attributes.md` — function `__dict__`, method restrictions, empty by default
10. `pep-3155-qualname.md` — `__qualname__` for functions and classes
11. `pep-590-vectorcall.md` — vectorcall protocol, `tp_vectorcall_offset`, classes too
12. `python-functools-partial.md` — partial objects: callable, attributes, no automatic name/doc
13. `python-pickle.md` — functions pickled by qualified name; lambdas cannot be pickled
14. `pytorch-module.md` — `__call__` around `forward`, hooks as callables
15. `wikipedia-first-class-function.md` · `geeksforgeeks-first-class-functions.md` — first-class function definition and examples

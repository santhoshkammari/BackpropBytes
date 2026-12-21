# Python Under the Hood

## Idea
CPython is a C program: it compiles your code to bytecode, runs it in a loop, keeps every value as a `PyObject`, frees memory with reference counts, and guards it all with the GIL. This explains why code is fast or slow, leaks or not, scales or chokes.

## Picture
```mermaid
flowchart LR
    accTitle: Python Under the Hood
    accDescr: Flowchart: script.py; Parser: AST; Compiler: bytecode; VM loop: ceval.c; PyObject on heap; Refcount frees at zero; ...
  A["script.py"] --> B["Parser: AST"]
  B --> C["Compiler: bytecode"]
  C --> D["VM loop: ceval.c"]
  D --> E["PyObject on heap"]
  E --> F["Refcount frees at zero"]
  E --> G["Cyclic GC: 3 generations"]
  E --> H["pymalloc: arenas, pools, blocks"]
  D --> I["GIL: one thread runs bytecode"]
  I --> J["Threads for I/O, processes for CPU, asyncio for many I/O"]
  I --> K["Free-threaded 3.13"]
```

CPython internals — memory management, GIL, concurrency — explain why code fast or slow, leaks memory or not, scales or chokes. Dive here.

CPython — interpreter you almost certainly use — is C program. Compiles Python source to bytecode, then runs bytecode on virtual machine. Along way manages memory with reference counting, coordinates threads with global lock, provides event loop for concurrent I/O. Not obscure details. Reason code fast or slow, leaks memory or not, scales or chokes.

## What Happens When You Run python script.py

Tiny script. Three lines. Goal: build log ingestion pipeline — read log files, count errors, report. First version tiny on purpose:

```python
logs = ["ERROR: disk full", "INFO: started", "ERROR: timeout"]
errors = [line for line in logs if line.startswith("ERROR")]
print(len(errors))
```

Hit enter. CPython not run text direct. Pipeline time. First, **parser** reads source, builds Abstract Syntax Tree — structured representation of code meaning. Then **compiler** walks tree, produces **bytecode** — low-level instructions for CPython virtual machine. Finally, **VM** executes instructions one by one in giant C loop (file called `ceval.c`, beating heart of interpreter).

Can see bytecode. Python ships module `dis` — short for disassemble — that shows exact instructions VM executes:

```python
import dis

def count_errors(logs):
    errors = [line for line in logs if line.startswith("ERROR")]
    return len(errors)

dis.dis(count_errors)
#  2   0 LOAD_CONST        1 (<code object <listcomp>>)
#      2 MAKE_FUNCTION     0
#      4 LOAD_FAST         0 (logs)
#      6 GET_ITER
#      8 CALL_FUNCTION     1
#     10 STORE_FAST        1 (errors)
#  3  12 LOAD_GLOBAL       0 (len)
#     14 LOAD_FAST         1 (errors)
#     16 CALL_FUNCTION     1
#     18 RETURN_VALUE
```

Each line = one bytecode instruction. `LOAD_FAST` pushes local variable onto stack. `CALL_FUNCTION` pops arguments from stack, calls callable on top. `STORE_FAST` takes result, binds it to local name. VM does not know variable names at execution time — works with indices into arrays of names and constants, stored in **code object**.

<figure class="dg">
<svg viewBox="0 0 490 244" role="img" aria-label="Four steps for return len(errors): LOAD_GLOBAL pushes len, LOAD_FAST pushes errors, CALL_FUNCTION 1 pops both and pushes the result, RETURN_VALUE pops the result."><title>Four steps for return len(errors): LOAD_GLOBAL pushes len, LOAD_FAST pushes errors, CALL_FUNCTION 1 pops both and pushes the result, RETURN_VALUE pops the result.</title><desc>The VM works on a stack: loads push values, CALL_FUNCTION pops the function and its argument and pushes the result.</desc>
<defs><marker id="b0108ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="20">return len(errors) as stack ops</text>
<text class="s mono ac" x="65" y="48" text-anchor="middle">LOAD_GLOBAL</text>
<text class="s mono m" x="65" y="64" text-anchor="middle">len</text>
<rect class="bx" x="22" y="136" width="86" height="28" rx="5"/>
<text class="s mono" x="65" y="154.2" text-anchor="middle">len</text>
<path class="ln" d="M16,168 H114"/>
<path class="la" d="M116,56 H134" marker-end="url(#b0108ba)"/>
<text class="s mono ac" x="185" y="48" text-anchor="middle">LOAD_FAST</text>
<text class="s mono m" x="185" y="64" text-anchor="middle">errors</text>
<rect class="bx" x="142" y="136" width="86" height="28" rx="5"/>
<text class="s mono" x="185" y="154.2" text-anchor="middle">len</text>
<rect class="bx" x="142" y="106" width="86" height="28" rx="5"/>
<text class="s mono" x="185" y="124.2" text-anchor="middle">errors</text>
<path class="ln" d="M136,168 H234"/>
<path class="la" d="M236,56 H254" marker-end="url(#b0108ba)"/>
<text class="s mono ac" x="305" y="48" text-anchor="middle">CALL_FUNCTION</text>
<text class="s mono m" x="305" y="64" text-anchor="middle">1 arg</text>
<rect class="bxo" x="262" y="136" width="86" height="28" rx="5"/>
<text class="s mono" x="305" y="154.2" text-anchor="middle">result</text>
<path class="ln" d="M256,168 H354"/>
<path class="la" d="M356,56 H374" marker-end="url(#b0108ba)"/>
<text class="s mono ac" x="425" y="48" text-anchor="middle">RETURN_VALUE</text>
<path class="ln" d="M376,168 H474"/>
<text class="s m" x="415" y="140" text-anchor="middle">empty</text>
<text class="s m" x="10" y="190">stack after each op (top is up)</text>
<text class="s m" x="10" y="214">the VM uses indexes into the code object,</text>
<text class="s m" x="10" y="232">not variable names</text>
</svg>
<figcaption>The VM works on a stack: loads push values, CALL_FUNCTION pops the function and its argument and pushes the result.</figcaption>
</figure>

That code object gets saved to `.pyc` file in `__pycache__/`. Next import of same module skips parsing and compiling, loads cached bytecode direct. Reason first import slower than later ones.

<figure class="dg">
<svg viewBox="0 0 480 334" role="img" aria-label="script.py goes to the parser, which makes an AST; the compiler makes bytecode in a code object; the VM loop in ceval.c runs it. The code object is saved to a .pyc file, so the next import skips parsing and compiling."><title>script.py goes to the parser, which makes an AST; the compiler makes bytecode in a code object; the VM loop in ceval.c runs it. The code object is saved to a .pyc file, so the next import skips parsing and compiling.</title><desc>Source becomes an AST, then bytecode in a code object, which the ceval.c loop runs; the .pyc cache skips the first two steps next time.</desc>
<defs><marker id="b0108aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0108ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="120" y="14" width="200" height="34" rx="5"/>
<text class="mono" x="220" y="35.9" text-anchor="middle">script.py</text>
<rect class="bxa" x="120" y="72" width="200" height="44" rx="5"/>
<text x="220" y="89.9" text-anchor="middle">parser</text>
<text class="s m" x="220" y="107.2" text-anchor="middle">→ AST (tree)</text>
<rect class="bxa" x="120" y="140" width="200" height="44" rx="5"/>
<text x="220" y="157.9" text-anchor="middle">compiler</text>
<text class="s m" x="220" y="175.2" text-anchor="middle">→ bytecode</text>
<rect class="bxo" x="120" y="208" width="200" height="44" rx="5"/>
<text x="220" y="225.9" text-anchor="middle">code object</text>
<text class="s m" x="220" y="243.2" text-anchor="middle">ops, names, consts</text>
<rect class="bxa" x="120" y="276" width="200" height="44" rx="5"/>
<text x="220" y="293.9" text-anchor="middle">VM loop: ceval.c</text>
<text class="s m" x="220" y="311.2" text-anchor="middle">runs ops one by one</text>
<path class="la" d="M220,48 V70" marker-end="url(#b0108aa)"/>
<path class="la" d="M220,116 V138" marker-end="url(#b0108aa)"/>
<path class="la" d="M220,184 V206" marker-end="url(#b0108aa)"/>
<path class="la" d="M220,252 V274" marker-end="url(#b0108aa)"/>
<rect class="bx" x="350" y="208" width="120" height="44" rx="5"/>
<text class="s" x="410" y="225.2" text-anchor="middle">.pyc file</text>
<text class="s mono" x="410" y="243.2" text-anchor="middle">__pycache__/</text>
<path class="ln" d="M320,222 H348" marker-end="url(#b0108ab)"/>
<path class="ln dash" d="M350,240 H322" marker-end="url(#b0108ab)"/>
<path class="ln" d="M326,72 H336 V184 H326"/>
<text class="s m" x="344" y="124">skipped on</text>
<text class="s m" x="344" y="140">next import</text>
</svg>
<figcaption>Source becomes an AST, then bytecode in a code object, which the ceval.c loop runs; the .pyc cache skips the first two steps next time.</figcaption>
</figure>

Performance reason: each iteration of Python `for` loop is several bytecode instructions — load iterator, call `__next__`, check `StopIteration`, branch back. Call `np.sum(array)`, and one bytecode instruction (`CALL_FUNCTION`) drops into C code, rips through millions of elements without touching bytecode loop. Gap between "Python loop over million items" and "one C call over million items" not 2x. It is 100x. Now you know why.

## Everything Is a PyObject

C level — where CPython lives — every Python value is C struct called `PyObject`. Integers, lists, functions, classes, modules, `None` — all start with same two fields:

```c
typedef struct _object {
    Py_ssize_t ob_refcnt;       // how many references point here
    struct _typeobject *ob_type; // what type am I?
} PyObject;
```

`ob_refcnt` is reference count — more on that soon. `ob_type` is pointer to another object (`PyTypeObject`) that says what thing is and what operations it supports. Integer extends base struct with field for actual numeric value. List extends it with pointer to resizable array of other `PyObject` pointers. Top level: all look same to interpreter.

People say "everything in Python is an object." Not philosophy. Literal C struct. Every variable you create in Python is pointer to one of these structs on **heap** — memory region managed by allocator, not stack. Write `a = [1, 2, 3]`, list struct gets allocated on heap and `a` points to it. Write `b = a`, you do not copy list. You create second pointer to same struct. One list, two names.

<figure class="dg">
<svg viewBox="0 0 490 292" role="img" aria-label="Names a and b both point to one list object on the heap. The list object has ob_refcnt 2, ob_type pointing to the list type, and ob_item pointing to an array of three pointers to int objects 1, 2 and 3."><title>Names a and b both point to one list object on the heap. The list object has ob_refcnt 2, ob_type pointing to the list type, and ob_item pointing to an array of three pointers to int objects 1, 2 and 3.</title><desc>a and b are two pointers to one list struct on the heap; b = a copies the pointer, not the list.</desc>
<defs><marker id="b0108ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0108cb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h mono" x="10" y="24">a = [1, 2, 3];  b = a</text>
<text class="s m" x="10" y="60">names</text>
<rect class="bx" x="10" y="70" width="50" height="30" rx="5"/>
<text class="mono" x="35" y="89.9" text-anchor="middle">a</text>
<rect class="bx" x="10" y="124" width="50" height="30" rx="5"/>
<text class="mono" x="35" y="143.9" text-anchor="middle">b</text>
<path class="la" d="M60,85 L118,98" marker-end="url(#b0108ca)"/>
<path class="la" d="M60,139 L118,122" marker-end="url(#b0108ca)"/>
<rect class="bxa" x="120" y="56" width="230" height="110" rx="5"/>
<text class="s ac" x="130" y="76">list object (heap)</text>
<path class="gr" d="M120,84 H350 M120,112 H350 M120,140 H350"/>
<text class="s mono" x="130" y="103">ob_refcnt = 2</text>
<text class="s mono" x="130" y="131">ob_type → list type</text>
<text class="s mono" x="130" y="158">ob_item →</text>
<rect class="bx" x="380" y="140" width="30" height="28" rx="0"/>
<text class="s mono" x="395" y="158.2" text-anchor="middle">p0</text>
<rect class="bx" x="410" y="140" width="30" height="28" rx="0"/>
<text class="s mono" x="425" y="158.2" text-anchor="middle">p1</text>
<rect class="bx" x="440" y="140" width="30" height="28" rx="0"/>
<text class="s mono" x="455" y="158.2" text-anchor="middle">p2</text>
<path class="ln" d="M210,154 H330 V154 L378,154" marker-end="url(#b0108cb)"/>
<rect class="bx" x="290" y="222" width="60" height="34" rx="5"/>
<text class="s" x="320" y="243.2" text-anchor="middle">int 1</text>
<path class="ln" d="M395,168 L320,220" marker-end="url(#b0108cb)"/>
<rect class="bx" x="355" y="222" width="60" height="34" rx="5"/>
<text class="s" x="385" y="243.2" text-anchor="middle">int 2</text>
<path class="ln" d="M425,168 L385,220" marker-end="url(#b0108cb)"/>
<rect class="bx" x="420" y="222" width="60" height="34" rx="5"/>
<text class="s" x="450" y="243.2" text-anchor="middle">int 3</text>
<path class="ln" d="M455,168 L450,220" marker-end="url(#b0108cb)"/>
<text class="s ok" x="10" y="276">one list, two names: no copy</text>
<text class="s m" x="10" y="212">each int is a</text>
<text class="s m" x="10" y="228">PyObject too</text>
</svg>
<figcaption>a and b are two pointers to one list struct on the heap; b = a copies the pointer, not the list.</figcaption>
</figure>

Key insight. `df2 = df` does not copy DataFrame because assignment never copies. It creates new pointer to same heap object. Want real copy? Call `df.copy()`. Same with NumPy: slicing returns **view** — new object sharing same underlying memory buffer. Modify view, original changes.

## Reference Counting — The First Line of Defense

Back to `ob_refcnt`. Every `PyObject` carries integer tracking how many things point to it. Create new name pointing to object — count up. Delete name or reassign it — count down. Moment count hits zero, CPython frees memory immediately. No waiting. No background process. Instant reclamation.

Trace log pipeline. Watch it happen:

```python
import sys

logs = ["ERROR: disk full", "INFO: started", "ERROR: timeout"]
print(sys.getrefcount(logs))  # 2 (one for 'logs', one for the getrefcount argument itself)

backup = logs
print(sys.getrefcount(logs))  # 3 (logs + backup + getrefcount arg)

del backup
print(sys.getrefcount(logs))  # back to 2

del logs
# refcount hits 0 → list is freed immediately, along with any strings
# only it was holding alive
```

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Four steps: after logs = [...] one name holds the list, after backup = logs two names, after del backup one name, after del logs none and the list is freed. getrefcount prints 2, 3, 2 because it adds one for its own argument."><title>Four steps: after logs = [...] one name holds the list, after backup = logs two names, after del backup one name, after del logs none and the list is freed. getrefcount prints 2, 3, 2 because it adds one for its own argument.</title><desc>Each name adds one to the count; at zero CPython frees the list at once. getrefcount prints one more than the names.</desc>
<defs><marker id="b0108da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono ac" x="70" y="24" text-anchor="middle">logs = [...]</text>
<rect class="bx" x="28" y="120" width="84" height="26" rx="5"/>
<text class="s mono" x="70" y="137.2" text-anchor="middle">logs</text>
<text class="s" x="70" y="168" text-anchor="middle">refs: 1</text>
<text class="s m" x="70" y="186" text-anchor="middle">prints 2</text>
<text class="s mono ac" x="190" y="24" text-anchor="middle">backup = logs</text>
<rect class="bx" x="148" y="120" width="84" height="26" rx="5"/>
<text class="s mono" x="190" y="137.2" text-anchor="middle">logs</text>
<rect class="bx" x="148" y="90" width="84" height="26" rx="5"/>
<text class="s mono" x="190" y="107.2" text-anchor="middle">backup</text>
<text class="s" x="190" y="168" text-anchor="middle">refs: 2</text>
<text class="s m" x="190" y="186" text-anchor="middle">prints 3</text>
<text class="s mono ac" x="310" y="24" text-anchor="middle">del backup</text>
<rect class="bx" x="268" y="120" width="84" height="26" rx="5"/>
<text class="s mono" x="310" y="137.2" text-anchor="middle">logs</text>
<text class="s" x="310" y="168" text-anchor="middle">refs: 1</text>
<text class="s m" x="310" y="186" text-anchor="middle">prints 2</text>
<text class="s mono ac" x="430" y="24" text-anchor="middle">del logs</text>
<text class="s" x="430" y="168" text-anchor="middle">refs: 0</text>
<rect class="bxo" x="388" y="110" width="84" height="34" rx="5"/>
<text class="s" x="430" y="131.2" text-anchor="middle">freed</text>
<path class="ln" d="M20,40 H468" marker-end="url(#b0108da)"/>
<text class="s m" x="468" y="58" text-anchor="end">time</text>
<path class="gr" d="M10,150 H470"/>
<text class="s m" x="10" y="216">getrefcount adds 1 for its own argument</text>
</svg>
<figcaption>Each name adds one to the count; at zero CPython frees the list at once. getrefcount prints one more than the names.</figcaption>
</figure>

Elegant in common case. Most objects get created, used, discarded inside single function. Reference counting handles that with zero garbage-collector delay — memory reclaimed moment object no longer needed. Reason `del df` on huge DataFrame often frees gigabytes instantly. Count hits zero, memory goes back to allocator. Done.

But system has crack. Imagine two objects pointing to each other: object A references B, B references A. Even if nothing else in program uses either one, both reference counts stay at one. They never hit zero. They sit in memory forever.

## The Garbage Collector — Catching What Refcounting Misses

Here CPython's cyclic garbage collector steps in. One job: find and destroy reference cycles reference counting cannot handle.

Collector divides objects into three **generations**. Generation 0 holds new objects. When collector runs and object survives (still reachable), object moves to Generation 1. Survive again, move to Generation 2. Key insight: most objects die young. Temporary list inside function, string built for log message — created and destroyed in milliseconds. So Generation 0 gets collected often (every ~700 allocations by default), while Generation 2 gets collected rarely.

<figure class="dg">
<svg viewBox="0 0 500 340" role="img" aria-label="Top: objects A and B point to each other, so each count stays at 1 even with no outside names, and only the cyclic GC can free them. Bottom: generation 0 holds new objects and runs often, about every 700 allocations; survivors move to generation 1, then generation 2, which runs rarely."><title>Top: objects A and B point to each other, so each count stays at 1 even with no outside names, and only the cyclic GC can free them. Bottom: generation 0 holds new objects and runs often, about every 700 allocations; survivors move to generation 1, then generation 2, which runs rarely.</title><desc>A cycle keeps both counts at 1, so the cyclic GC must free it; it checks young objects often and old ones rarely.</desc>
<defs><marker id="b0108ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0108eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">reference cycle</text>
<rect class="bxw" x="80" y="38" width="110" height="46" rx="5"/>
<text x="135" y="56.9" text-anchor="middle">A</text>
<text class="s mono" x="135" y="74.2" text-anchor="middle">refcnt 1</text>
<rect class="bxw" x="290" y="38" width="110" height="46" rx="5"/>
<text x="345" y="56.9" text-anchor="middle">B</text>
<text class="s mono" x="345" y="74.2" text-anchor="middle">refcnt 1</text>
<path class="lw" d="M190,52 H288" marker-end="url(#b0108ea)"/>
<path class="lw" d="M290,72 H192" marker-end="url(#b0108ea)"/>
<text class="s wa" x="10" y="110">no names point here, counts never reach 0</text>
<text class="s ok" x="10" y="130">cyclic GC finds and frees such islands</text>
<path class="gr" d="M10,148 H490"/>
<text class="h" x="10" y="172">GC generations</text>
<rect class="bxa" x="10" y="186" width="120" height="50" rx="5"/>
<text x="70" y="206.9" text-anchor="middle">Gen 0</text>
<text class="s m" x="70" y="224.2" text-anchor="middle">new objects</text>
<rect class="bx" x="190" y="186" width="120" height="50" rx="5"/>
<text x="250" y="206.9" text-anchor="middle">Gen 1</text>
<text class="s m" x="250" y="224.2" text-anchor="middle">survived 1</text>
<rect class="bx" x="370" y="186" width="120" height="50" rx="5"/>
<text x="430" y="206.9" text-anchor="middle">Gen 2</text>
<text class="s m" x="430" y="224.2" text-anchor="middle">survived 2</text>
<path class="ln" d="M130,211 H188" marker-end="url(#b0108eb)"/>
<path class="ln" d="M310,211 H368" marker-end="url(#b0108eb)"/>
<text class="s m" x="160" y="204" text-anchor="middle">survive</text>
<text class="s m" x="340" y="204" text-anchor="middle">survive</text>
<path class="la" d="M22,248 V262"/>
<path class="la" d="M33,248 V262"/>
<path class="la" d="M43,248 V262"/>
<path class="la" d="M54,248 V262"/>
<path class="la" d="M65,248 V262"/>
<path class="la" d="M75,248 V262"/>
<path class="la" d="M86,248 V262"/>
<path class="la" d="M97,248 V262"/>
<path class="la" d="M107,248 V262"/>
<path class="la" d="M118,248 V262"/>
<path class="la" d="M202,248 V262"/>
<path class="la" d="M250,248 V262"/>
<path class="la" d="M298,248 V262"/>
<path class="la" d="M430,248 V262"/>
<text class="s" x="70" y="282" text-anchor="middle">runs often</text>
<text class="s m" x="70" y="298" text-anchor="middle">~700 allocs</text>
<text class="s" x="250" y="282" text-anchor="middle">less often</text>
<text class="s" x="430" y="282" text-anchor="middle">rarely</text>
<text class="s ok" x="10" y="328">most objects die young, in Gen 0</text>
</svg>
<figcaption>A cycle keeps both counts at 1, so the cyclic GC must free it; it checks young objects often and old ones rarely.</figcaption>
</figure>

Mailroom picture. Letters arriving today get checked tonight. Still unclaimed after week, move to shelf checked monthly. Survive month, move to storage room checked yearly. Most letters get picked up same day.

For ML work, know this pattern: some training frameworks call `gc.disable()` during training to avoid small periodic garbage-collection overhead. Fine if you call `gc.collect()` between epochs. If not, reference cycles formed during training — and frameworks with complex callback systems can create them — accumulate silently until OOM reaper kills process.

Real bug pattern: training run crashes around epoch 15 — always epoch 15, no matter batch size or model. Memory profiler shows slow steady climb unrelated to model or data. Cause: circular references between callback objects that disabled garbage collector never cleaned up. Fix: `gc.collect()` at top of each epoch.

## CPython's Secret Weapon: The Memory Allocator

Reference counting and garbage collector decide *when* memory gets freed. Allocator decides *how* underlying memory blocks get managed. CPython does not use system `malloc` for most objects. It uses allocator called **pymalloc**, tuned for Python pattern: millions of tiny objects created and destroyed fast.

Architecture has three levels. Bottom: CPython asks operating system for large chunks called **arenas** — each 256 KB. Each arena splits into **pools** of 4 KB. Each pool splits into fixed-size **blocks** tuned for one object size class. Objects up to 512 bytes go through pymalloc. Bigger ones go straight to system allocator.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="An arena of 256 KB holds 64 pools of 4 KB in an 8 by 8 grid. One pool is shown larger: it is split into blocks of one size, some used and some free. Objects up to 512 bytes use pymalloc; bigger ones use system malloc."><title>An arena of 256 KB holds 64 pools of 4 KB in an 8 by 8 grid. One pool is shown larger: it is split into blocks of one size, some used and some free. Objects up to 512 bytes use pymalloc; bigger ones use system malloc.</title><desc>pymalloc carves 256 KB arenas into 4 KB pools and each pool into same-size blocks; freed blocks stay in the arena for reuse.</desc>
<text class="s ac" x="10" y="28">arena: 256 KB</text>
<rect class="bx" x="10" y="40" width="200" height="200" rx="3"/>
<rect class="bx" x="22" y="52" width="20" height="20" rx="1"/>
<rect class="bx" x="44" y="52" width="20" height="20" rx="1"/>
<rect class="bx" x="66" y="52" width="20" height="20" rx="1"/>
<rect class="bx" x="88" y="52" width="20" height="20" rx="1"/>
<rect class="bx" x="110" y="52" width="20" height="20" rx="1"/>
<rect class="bx" x="132" y="52" width="20" height="20" rx="1"/>
<rect class="bx" x="154" y="52" width="20" height="20" rx="1"/>
<rect class="bxa" x="176" y="52" width="20" height="20" rx="1"/>
<rect class="bx" x="22" y="74" width="20" height="20" rx="1"/>
<rect class="bx" x="44" y="74" width="20" height="20" rx="1"/>
<rect class="bx" x="66" y="74" width="20" height="20" rx="1"/>
<rect class="bx" x="88" y="74" width="20" height="20" rx="1"/>
<rect class="bx" x="110" y="74" width="20" height="20" rx="1"/>
<rect class="bx" x="132" y="74" width="20" height="20" rx="1"/>
<rect class="bx" x="154" y="74" width="20" height="20" rx="1"/>
<rect class="bx" x="176" y="74" width="20" height="20" rx="1"/>
<rect class="bx" x="22" y="96" width="20" height="20" rx="1"/>
<rect class="bx" x="44" y="96" width="20" height="20" rx="1"/>
<rect class="bx" x="66" y="96" width="20" height="20" rx="1"/>
<rect class="bx" x="88" y="96" width="20" height="20" rx="1"/>
<rect class="bx" x="110" y="96" width="20" height="20" rx="1"/>
<rect class="bx" x="132" y="96" width="20" height="20" rx="1"/>
<rect class="bx" x="154" y="96" width="20" height="20" rx="1"/>
<rect class="bx" x="176" y="96" width="20" height="20" rx="1"/>
<rect class="bx" x="22" y="118" width="20" height="20" rx="1"/>
<rect class="bx" x="44" y="118" width="20" height="20" rx="1"/>
<rect class="bx" x="66" y="118" width="20" height="20" rx="1"/>
<rect class="bx" x="88" y="118" width="20" height="20" rx="1"/>
<rect class="bx" x="110" y="118" width="20" height="20" rx="1"/>
<rect class="bx" x="132" y="118" width="20" height="20" rx="1"/>
<rect class="bx" x="154" y="118" width="20" height="20" rx="1"/>
<rect class="bx" x="176" y="118" width="20" height="20" rx="1"/>
<rect class="bx" x="22" y="140" width="20" height="20" rx="1"/>
<rect class="bx" x="44" y="140" width="20" height="20" rx="1"/>
<rect class="bx" x="66" y="140" width="20" height="20" rx="1"/>
<rect class="bx" x="88" y="140" width="20" height="20" rx="1"/>
<rect class="bx" x="110" y="140" width="20" height="20" rx="1"/>
<rect class="bx" x="132" y="140" width="20" height="20" rx="1"/>
<rect class="bx" x="154" y="140" width="20" height="20" rx="1"/>
<rect class="bx" x="176" y="140" width="20" height="20" rx="1"/>
<rect class="bx" x="22" y="162" width="20" height="20" rx="1"/>
<rect class="bx" x="44" y="162" width="20" height="20" rx="1"/>
<rect class="bx" x="66" y="162" width="20" height="20" rx="1"/>
<rect class="bx" x="88" y="162" width="20" height="20" rx="1"/>
<rect class="bx" x="110" y="162" width="20" height="20" rx="1"/>
<rect class="bx" x="132" y="162" width="20" height="20" rx="1"/>
<rect class="bx" x="154" y="162" width="20" height="20" rx="1"/>
<rect class="bx" x="176" y="162" width="20" height="20" rx="1"/>
<rect class="bx" x="22" y="184" width="20" height="20" rx="1"/>
<rect class="bx" x="44" y="184" width="20" height="20" rx="1"/>
<rect class="bx" x="66" y="184" width="20" height="20" rx="1"/>
<rect class="bx" x="88" y="184" width="20" height="20" rx="1"/>
<rect class="bx" x="110" y="184" width="20" height="20" rx="1"/>
<rect class="bx" x="132" y="184" width="20" height="20" rx="1"/>
<rect class="bx" x="154" y="184" width="20" height="20" rx="1"/>
<rect class="bx" x="176" y="184" width="20" height="20" rx="1"/>
<rect class="bx" x="22" y="206" width="20" height="20" rx="1"/>
<rect class="bx" x="44" y="206" width="20" height="20" rx="1"/>
<rect class="bx" x="66" y="206" width="20" height="20" rx="1"/>
<rect class="bx" x="88" y="206" width="20" height="20" rx="1"/>
<rect class="bx" x="110" y="206" width="20" height="20" rx="1"/>
<rect class="bx" x="132" y="206" width="20" height="20" rx="1"/>
<rect class="bx" x="154" y="206" width="20" height="20" rx="1"/>
<rect class="bx" x="176" y="206" width="20" height="20" rx="1"/>
<text class="s m" x="10" y="258">64 pools × 4 KB</text>
<path class="ln dash" d="M198,52 L260,40 M198,72 L260,190"/>
<rect class="bxa" x="260" y="40" width="210" height="150" rx="3"/>
<text class="s ac" x="272" y="60">pool: 4 KB</text>
<rect class="bxo" x="272" y="70" width="28" height="22" rx="1"/>
<rect class="bxo" x="304" y="70" width="28" height="22" rx="1"/>
<rect class="bxo" x="336" y="70" width="28" height="22" rx="1"/>
<rect class="bx" x="368" y="70" width="28" height="22" rx="1"/>
<rect class="bxo" x="400" y="70" width="28" height="22" rx="1"/>
<rect class="bx" x="432" y="70" width="28" height="22" rx="1"/>
<rect class="bx" x="272" y="96" width="28" height="22" rx="1"/>
<rect class="bxo" x="304" y="96" width="28" height="22" rx="1"/>
<rect class="bxo" x="336" y="96" width="28" height="22" rx="1"/>
<rect class="bxo" x="368" y="96" width="28" height="22" rx="1"/>
<rect class="bx" x="400" y="96" width="28" height="22" rx="1"/>
<rect class="bx" x="432" y="96" width="28" height="22" rx="1"/>
<rect class="bx" x="272" y="122" width="28" height="22" rx="1"/>
<rect class="bxo" x="304" y="122" width="28" height="22" rx="1"/>
<rect class="bxo" x="336" y="122" width="28" height="22" rx="1"/>
<rect class="bxo" x="368" y="122" width="28" height="22" rx="1"/>
<rect class="bx" x="400" y="122" width="28" height="22" rx="1"/>
<rect class="bx" x="432" y="122" width="28" height="22" rx="1"/>
<rect class="bxo" x="272" y="148" width="28" height="22" rx="1"/>
<rect class="bx" x="304" y="148" width="28" height="22" rx="1"/>
<rect class="bxo" x="336" y="148" width="28" height="22" rx="1"/>
<rect class="bx" x="368" y="148" width="28" height="22" rx="1"/>
<rect class="bx" x="400" y="148" width="28" height="22" rx="1"/>
<rect class="bx" x="432" y="148" width="28" height="22" rx="1"/>
<text class="s m" x="272" y="208">blocks: one size each</text>
<text class="s mono ok" x="260" y="236">≤ 512 B → pymalloc</text>
<text class="s mono m" x="260" y="256">&gt; 512 B → system malloc</text>
<text class="s wa" x="10" y="288">freed blocks stay in the arena, not given back to the OS</text>
</svg>
<figcaption>pymalloc carves 256 KB arenas into 4 KB pools and each pool into same-size blocks; freed blocks stay in the arena for reuse.</figcaption>
</figure>

Why matter? Explains behavior that confuses everybody first time: Python processes often do not return memory to operating system, even after you `del` everything. Memory gets freed back to pymalloc pools and arenas, but pymalloc keeps those arenas for future allocations. OS sees process using same RAM. Python sees memory ready for new objects. Not leak. Optimization — OS reallocation is slow.

CPython also uses clever tricks for common objects. Integers from -5 to 256 get pre-allocated at startup and reused forever — common enough that creating fresh heap objects for every `0` and `1` would waste memory. `None`, `True`, `False` are singletons, alive for program lifetime. Variable names and short string literals get **interned** — stored once in global table and reused by identity, making dictionary lookups faster.

Subtle trap: `sys.getsizeof()` lies. It reports shallow size of container object itself — internal pointer array for list, hash table for dict — not things inside. `sys.getsizeof(my_list)` on list of million dictionaries returns maybe 8 MB (pointer array), not hundreds of megabytes dictionaries consume. For real memory numbers, use `memory_profiler` or `df.info(memory_usage='deep')` for DataFrames.

## The GIL — One Chef, One Kitchen

Kitchen with one stove. No matter how many chefs you hire, only one chef uses stove at time. Others wait. That is **Global Interpreter Lock**, or GIL — mutex inside CPython ensuring only one thread executes Python bytecode at time.

Reason goes straight back to `ob_refcnt`. Every object has reference count that changes constantly — every assignment, every function call, every scope exit. If two threads decrement same `ob_refcnt` at same time without coordination, count can go wrong. Object freed while still in use. Segfault. Memory corruption. GIL prevents this by serializing all bytecode execution through one lock.

C level: GIL lives in `ceval.c` beside bytecode evaluation loop. It is mutex with condition variable. Thread holds GIL, executes bytecode, and after configurable interval — about 5 milliseconds by default, tunable via `sys.setswitchinterval()` — checks whether another thread waits. If yes, thread releases lock, signals other thread, waits to reacquire. Handoff controlled by `gil_drop_request` flag so unnecessary context switches do not happen when no other thread cares.

Could CPython use fine-grained per-object locks instead? Theory: yes. Practice: adding lock to every `PyObject` slows single-threaded case — overwhelmingly common case — by 30-40%. Tradeoff got rejected decades ago and re-checked several times. Single coarse lock keeps common path fast.

Kitchen analogy goes further. Chef can step away from stove to check delivery (I/O), and while chef waits, another chef uses stove. Same thing here: **GIL gets released during I/O operations**. Network calls, disk reads, database queries — thread doing I/O drops GIL, waits for OS response, reacquires GIL when data arrives. Not loophole. Design. I/O-bound multithreaded Python works well because stove stays free while chefs wait for deliveries.

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="Two thread lanes over time. Thread 1 runs while thread 2 waits; after about 5 ms they switch. When thread 1 starts I/O it drops the GIL and thread 2 runs during the wait. Only one thread runs bytecode at a time."><title>Two thread lanes over time. Thread 1 runs while thread 2 waits; after about 5 ms they switch. When thread 1 starts I/O it drops the GIL and thread 2 runs during the wait. Only one thread runs bytecode at a time.</title><desc>Only one thread runs bytecode at a time; the GIL changes hands about every 5 ms, and a thread waiting on I/O lets the other run.</desc>
<defs><marker id="b0108ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="10" y="59">thread 1</text>
<rect class="bxa" x="90" y="40" width="100" height="28" rx="2"/>
<text class="s" x="140" y="58.2" text-anchor="middle">runs</text>
<rect class="bx" x="190" y="40" width="80" height="28" rx="2"/>
<text class="s" x="230" y="58.2" text-anchor="middle">waits</text>
<rect class="bxa" x="270" y="40" width="30" height="28" rx="2"/>
<text class="s" x="285" y="58.2" text-anchor="middle"></text>
<rect class="bxo" x="300" y="40" width="100" height="28" rx="2"/>
<text class="s" x="350" y="58.2" text-anchor="middle">I/O, no GIL</text>
<rect class="bxa" x="400" y="40" width="70" height="28" rx="2"/>
<text class="s" x="435" y="58.2" text-anchor="middle">runs</text>
<text class="s" x="10" y="109">thread 2</text>
<rect class="bx" x="90" y="90" width="100" height="28" rx="2"/>
<text class="s" x="140" y="108.2" text-anchor="middle">waits</text>
<rect class="bxa" x="190" y="90" width="80" height="28" rx="2"/>
<text class="s" x="230" y="108.2" text-anchor="middle">runs</text>
<rect class="bx" x="270" y="90" width="30" height="28" rx="2"/>
<text class="s" x="285" y="108.2" text-anchor="middle"></text>
<rect class="bxa" x="300" y="90" width="100" height="28" rx="2"/>
<text class="s" x="350" y="108.2" text-anchor="middle">runs</text>
<rect class="bx" x="400" y="90" width="70" height="28" rx="2"/>
<text class="s" x="435" y="108.2" text-anchor="middle">waits</text>
<path class="ln" d="M90,138 V144 H190 V138"/>
<text class="s m" x="140" y="160" text-anchor="middle">~5 ms</text>
<text class="s ok" x="350" y="160" text-anchor="middle">thread 1 drops the GIL</text>
<text class="s ok" x="350" y="176" text-anchor="middle">for I/O: thread 2 runs</text>
<path class="ln" d="M90,196 H470" marker-end="url(#b0108ga)"/>
<text class="s m" x="470" y="214" text-anchor="end">time</text>
<text class="s ac" x="90" y="214">one runs box at any moment</text>
</svg>
<figcaption>Only one thread runs bytecode at a time; the GIL changes hands about every 5 ms, and a thread waiting on I/O lets the other run.</figcaption>
</figure>

## Where the GIL Doesn't Matter (and Where It Bites)

Thing most people miss about GIL: for most ML work, it does not matter. NumPy, PyTorch, TensorFlow, XGBoost all release GIL when they enter C/C++/CUDA kernels. When NumPy crunches matrix multiplication, GIL gets released. When PyTorch runs forward pass on GPU, GIL gets released. `model.fit()` in scikit-learn with `n_jobs=-1` uses multiprocessing internally. GIL is not training bottleneck.

Where it *does* bite: pure Python loops doing computation. If you wrote `for` loop that processes ten million rows in Python — not vectorized through NumPy or Pandas — threading will not help. Threads take turns on GIL, one at time, maybe *slower* than single thread because lock acquisition and context switching cost extra. Like hiring three chefs for one stove — one stove throughput, minus time spent deciding who goes next.

Practical test: simple. If you profile multi-threaded Python program and CPU usage never goes above 100% (one core), you hit GIL. If it goes above 100%, you are either in C extension code that releases GIL or using multiprocessing.

| **Scenario** | **Bottleneck** | **Right Tool** | **Why** |
|---|---|---|---|
| Downloading 500 datasets from S3 | I/O (network) | `ThreadPoolExecutor` or `asyncio` | GIL released during I/O — threads genuinely overlap |
| Tokenizing 10M documents in Python | CPU (Python loops) | `ProcessPoolExecutor` | Each process has its own GIL — true parallelism |
| Training an XGBoost model | CPU (C code) | Let the library handle it (`n_jobs`) | Library releases GIL internally, uses threads or processes |
| Serving 1000 concurrent inference requests | I/O + CPU | `asyncio` + `ProcessPoolExecutor` | Async for HTTP concurrency, processes for CPU inference |
| 4 DataFrames in memory, only need 1 | Memory | Delete references, profile with `memory_profiler` | Not a concurrency problem — a reference management problem |

## Threading, Multiprocessing, and Picking the Right Tool

Expand log ingestion pipeline. Now need to process 10,000 log files: download from remote server, parse each file for error patterns (CPU-intensive regex work), push results to database. Three stages. Three bottleneck profiles. Here picking right concurrency tool stops being theory.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Three stages: download runs 20 threads inside one process with one GIL; parse runs 8 processes, each with its own GIL; results go to the database."><title>Three stages: download runs 20 threads inside one process with one GIL; parse runs 8 processes, each with its own GIL; results go to the database.</title><desc>I/O-bound downloads share one GIL across 20 threads; CPU-bound parsing needs 8 processes, each with its own GIL.</desc>
<defs><marker id="b0108ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="80" y="24" text-anchor="middle">1 download</text>
<text class="h" x="250" y="24" text-anchor="middle">2 parse</text>
<text class="h" x="410" y="24" text-anchor="middle">3 store</text>
<rect class="bx" x="10" y="40" width="140" height="170" rx="5"/>
<rect class="bxw" x="20" y="50" width="60" height="24" rx="5"/>
<text class="s" x="50" y="66.2" text-anchor="middle">1 GIL</text>
<circle class="bxa" cx="32" cy="98" r="6"/>
<circle class="bxa" cx="56" cy="98" r="6"/>
<circle class="bxa" cx="80" cy="98" r="6"/>
<circle class="bxa" cx="104" cy="98" r="6"/>
<circle class="bxa" cx="128" cy="98" r="6"/>
<circle class="bxa" cx="32" cy="120" r="6"/>
<circle class="bxa" cx="56" cy="120" r="6"/>
<circle class="bxa" cx="80" cy="120" r="6"/>
<circle class="bxa" cx="104" cy="120" r="6"/>
<circle class="bxa" cx="128" cy="120" r="6"/>
<circle class="bxa" cx="32" cy="142" r="6"/>
<circle class="bxa" cx="56" cy="142" r="6"/>
<circle class="bxa" cx="80" cy="142" r="6"/>
<circle class="bxa" cx="104" cy="142" r="6"/>
<circle class="bxa" cx="128" cy="142" r="6"/>
<circle class="bxa" cx="32" cy="164" r="6"/>
<circle class="bxa" cx="56" cy="164" r="6"/>
<circle class="bxa" cx="80" cy="164" r="6"/>
<circle class="bxa" cx="104" cy="164" r="6"/>
<circle class="bxa" cx="128" cy="164" r="6"/>
<text class="s" x="80" y="200" text-anchor="middle">20 threads</text>
<rect class="bxa" x="170" y="40" width="75" height="34" rx="5"/>
<text class="s" x="207.5" y="61.2" text-anchor="middle">proc+GIL</text>
<rect class="bxa" x="255" y="40" width="75" height="34" rx="5"/>
<text class="s" x="292.5" y="61.2" text-anchor="middle">proc+GIL</text>
<rect class="bxa" x="170" y="84" width="75" height="34" rx="5"/>
<text class="s" x="207.5" y="105.2" text-anchor="middle">proc+GIL</text>
<rect class="bxa" x="255" y="84" width="75" height="34" rx="5"/>
<text class="s" x="292.5" y="105.2" text-anchor="middle">proc+GIL</text>
<rect class="bxa" x="170" y="128" width="75" height="34" rx="5"/>
<text class="s" x="207.5" y="149.2" text-anchor="middle">proc+GIL</text>
<rect class="bxa" x="255" y="128" width="75" height="34" rx="5"/>
<text class="s" x="292.5" y="149.2" text-anchor="middle">proc+GIL</text>
<rect class="bxa" x="170" y="172" width="75" height="34" rx="5"/>
<text class="s" x="207.5" y="193.2" text-anchor="middle">proc+GIL</text>
<rect class="bxa" x="255" y="172" width="75" height="34" rx="5"/>
<text class="s" x="292.5" y="193.2" text-anchor="middle">proc+GIL</text>
<text class="s" x="250" y="226" text-anchor="middle">8 processes</text>
<rect class="bx" x="350" y="100" width="120" height="50" rx="5"/>
<text x="410" y="129.9" text-anchor="middle">database</text>
<path class="la" d="M150,125 H168" marker-end="url(#b0108ha)"/>
<path class="la" d="M330,125 H348" marker-end="url(#b0108ha)"/>
<text class="s ac" x="80" y="250" text-anchor="middle">I/O: threads</text>
<text class="s ac" x="250" y="250" text-anchor="middle">CPU: processes</text>
<text class="s mono m" x="80" y="270" text-anchor="middle">ThreadPool</text>
<text class="s mono m" x="250" y="270" text-anchor="middle">ProcessPool</text>
</svg>
<figcaption>I/O-bound downloads share one GIL across 20 threads; CPU-bound parsing needs 8 processes, each with its own GIL.</figcaption>
</figure>

**Stage 1: Downloading — I/O-bound.** GIL gets released while waiting for network responses, so threads work perfectly. Twenty threads. Twenty concurrent downloads. Each thread spends 95% of time waiting for data, and GIL stays free during wait.

```python
from concurrent.futures import ThreadPoolExecutor
import requests

def download_log(url: str) -> str:
    """I/O-bound: network wait dominates. GIL is released during .get()."""
    return requests.get(url, timeout=30).text

urls = [f"https://logs.example.com/files/{i}.log" for i in range(10_000)]

with ThreadPoolExecutor(max_workers=20) as pool:
    raw_logs = list(pool.map(download_log, urls))
# 20 downloads happening concurrently. Wall time: ~500x faster than sequential.
```

**Stage 2: Parsing — CPU-bound.** Regex over megabytes of text is pure computation. Threads would take turns on GIL. Need separate processes, each with own interpreter and own GIL.

```python
from concurrent.futures import ProcessPoolExecutor, as_completed
import re

ERROR_PATTERN = re.compile(r"^(ERROR|CRITICAL):.*", re.MULTILINE)

def parse_log(text: str) -> list[str]:
    """CPU-bound: regex matching across the full text."""
    return ERROR_PATTERN.findall(text)

with ProcessPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(parse_log, log): i for i, log in enumerate(raw_logs)}
    results = {}
    for future in as_completed(futures):
        idx = futures[future]
        try:
            results[idx] = future.result()
        except Exception as e:
            results[idx] = f"FAILED: {e}"
# 8 processes, true parallelism. One crashed file doesn't take down the others.
```

Key design choice: `submit()` with `as_completed()` instead of `map()`. With `map()`, you wait for results in order — one slow file blocks everything behind it. With `as_completed()`, you handle results as they finish, and one failure does not sink batch.

Beautiful part of `concurrent.futures`: `ThreadPoolExecutor` and `ProcessPoolExecutor` share exact same interface. Start with threads. If profiling shows CPU bottleneck, swap `Thread` for `Process` — one-word change. Good standard-library design pays off.

#### Pickle Trap

Multiprocessing sends data between processes using `pickle` serialization. Send 500MB DataFrame to 8 workers, and you burn 8 copies × 500MB = 4GB of memory on serialization alone. Fix: do not send data. Send file paths or row indices. Let each worker load own slice. Difference between pipeline that scales and pipeline that gets OOM-killed at 16 workers.

## Asyncio — Cooperative Multitasking from Scratch

Threads work well for tens or hundreds of concurrent I/O tasks. But what if you need thousands? Web server handling 5,000 concurrent inference requests. Scraper hitting 10,000 endpoints. Each OS thread uses memory (typically ~8 MB of stack space), and context-switching across thousands of threads gets expensive. Need different approach.

**Asyncio** is Python's answer: cooperative multitasking on single thread. Instead of operating system preemptively switching threads, coroutines voluntarily **yield** control at `await` points. One thread runs **event loop** that juggles thousands of tasks by resuming whichever one has data ready.

To see under hood, know this: coroutines grew out of generators. Generator pauses at `yield` and resumes when you call `next()`. Coroutine (defined with `async def`) pauses at `await` and resumes when event loop decides it is ready. Under C hood, both are state machines — function local variables and instruction pointer get saved on heap (not stack), so resumption is cheap.

Event loop itself sits on operating system I/O multiplexing primitives — `epoll` on Linux, `kqueue` on macOS, `IOCP` on Windows. These let one thread ask OS: "wake me when *any* of these 5,000 sockets has data." Loop calls `selector.select()`, blocks until events arrive, then resumes matching coroutines. No polling. No spinning. No wasted CPU cycles.

Rule of thumb: if you manage more than few hundred concurrent I/O operations, or need fine-grained control over cancellation and timeouts, async is worth cognitive overhead. For simpler workloads, threads are easier to reason about and work fine.

Production pattern in ML serving: async for HTTP traffic, process pool for actual computation:

```python
import asyncio
from concurrent.futures import ProcessPoolExecutor
from fastapi import FastAPI
import numpy as np

app = FastAPI()
executor = ProcessPoolExecutor(max_workers=4)

def predict_sync(features: list[float]) -> float:
    """CPU-bound inference — cannot be awaited directly."""
    X = np.array(features).reshape(1, -1)
    return float(X.sum() * 0.42)  # stand-in for model.predict(X)[0]

@app.post("/predict")
async def predict(features: list[float]):
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(executor, predict_sync, features)
    return {"prediction": result}

# The event loop handles thousands of concurrent HTTP connections.
# run_in_executor offloads each prediction to a separate process.
# The loop is never blocked. That's the whole trick.
```

`run_in_executor` bridges two worlds: async event loop stays responsive to incoming requests, while CPU-bound work happens in separate processes where GIL does not matter. Without this, one slow prediction blocks every other request in server. With it, chef keeps taking orders while prep cooks do heavy work in their own kitchens.

## The Future: Free-Threaded Python

Python 3.13, released in October 2024, ships with experimental **free-threaded** build — version of CPython where GIL can be disabled entirely. Result of PEP 703: years of work making reference counting thread-safe without global lock, using **biased reference counting**, where each object tracks its "owning" thread separately from other threads.

Tradeoffs are real. Single-threaded code runs about 10% slower in free-threaded build, because more complex reference counting operations — atomic increments, deferred decrements — add overhead GIL previously avoided. Multi-threaded CPU-bound code, on other hand, can finally achieve true parallelism, with dramatic speedups on multi-core machines.

As of mid-2025, ecosystem is catching up. NumPy and pandas are being updated. Many C extensions that relied on GIL for thread safety need auditing and modification. Build is opt-in, and if extension has not been updated, importing it silently re-enables GIL with warning.

Honest assessment: do not redesign production systems around it yet. Use multiprocessing for CPU-bound parallelism today — it works, battle-tested, and keeps working regardless of what happens with GIL. Watch ecosystem tracking pages. When libraries you depend on are certified free-threading-safe, then switch. Probably late 2025 earliest for adventurous teams, 2026 for most teams.

## Recall
1. Which three steps turn `script.py` into running instructions?
2. Why is a Python loop over a million items about 100x slower than one C call like `np.sum`?
3. What can reference counting not free, and what catches it?
4. Why does a Python process often not give memory back to the OS after `del`?
5. Why does CPython need the GIL?
6. Which tool fits I/O-bound work, and which fits CPU-bound pure-Python work?
7. What is the pickle trap in multiprocessing, and what is the fix?

<details><summary>Answers</summary>

1. The parser builds an AST, the compiler makes bytecode, the VM runs the bytecode in a C loop (`ceval.c`).
2. Each loop iteration is several bytecode instructions. One `CALL_FUNCTION` into C runs through all elements without touching the bytecode loop.
3. Reference cycles (A points to B, B points to A). The cyclic garbage collector, with three generations, finds and frees them.
4. Memory goes back to pymalloc pools and arenas, and pymalloc keeps the arenas for future objects. It is an optimization, not a leak.
5. Reference counts change all the time. Two threads changing the same `ob_refcnt` without coordination can free an object still in use. The GIL serializes bytecode execution; per-object locks would slow single-threaded code by 30-40%.
6. I/O-bound: threads (`ThreadPoolExecutor`) or `asyncio`, because the GIL is released during I/O. CPU-bound pure Python: processes (`ProcessPoolExecutor`), each with its own GIL.
7. Data sent to workers is pickled, so a 500MB DataFrame to 8 workers costs about 4GB. Send file paths or row indices and let each worker load its own slice.

</details>

## Related on BackpropBytes
- [The GIL](../learn/16-the-gil.html)
- [The three classic tools](../learn/17-the-three-classic-tools.html)
- [Concurrency vs parallelism](../learn/15-concurrency-vs-parallelism.html)
- [006 — Reference Counting — The First Line of Defense](../topics/006-reference-counting-first-line-defense.html)
- [007 — The Garbage Collector — Catching What Refcounting Misses](../topics/007-garbage-collector-catching-what-refcounting-misses.html)
- [032 — Asyncio — Cooperative Multitasking from Scratch](../topics/032-asyncio-cooperative-multitasking-from-scratch.html)

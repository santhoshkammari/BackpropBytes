# Nice to Know

## Idea
These are recognition tools, not everyday features. Knowing the silent gotchas, decorators, context managers, descriptors, metaclasses and modern syntax lets you read framework source and see machinery instead of magic.

## Picture
```mermaid
flowchart TD
    accTitle: Nice to Know
    accDescr: Flowchart: Tiny ML experiment tracker; Gotchas mutable defaults, late binding, is vs ==, shallow copy; Decorators wraps, factories, stacking; Context managers enter/exit, ...
  A["Tiny ML experiment tracker"] --> B["Gotchas<br/>mutable defaults, late binding,<br/>is vs ==, shallow copy"]
  A --> C["Decorators<br/>wraps, factories, stacking"]
  A --> D["Context managers<br/>enter/exit, contextmanager, ExitStack"]
  A --> E["Descriptors<br/>machinery behind property"]
  A --> F["Metaclasses<br/>or init_subclass"]
  A --> G["Modern Python<br/>walrus, match, f-string debug"]
  G --> H["Dataclasses, Protocol, 3.12 generics"]
  A --> I["GIL: threads vs processes vs asyncio"]
```

Things like `__get__`, `metaclass=`, or triple-nested decorator factory look impossible until you see machinery. Not everyday features. Spot them fast, get X-ray vision for framework source. "Magic" in Django, SQLAlchemy, and PyTorch stops being magic. Becomes machinery you can understand.

We use small mental scenario: you write tiny ML experiment tracker — logs runs, stores configs, wraps training functions. Each feature shows up because we *need* it. Not because syllabus says next.

## The Gotchas That Bite First

Before build, see traps. These bugs throw no errors. They silently give wrong results, and you blame model for hours when problem was Python quirk.

### Mutable Default Arguments

Suppose experiment tracker has function that collects tags for run.

```python
def log_run(name, tags=[]):
    tags.append("v1")
    return {"name": name, "tags": tags}

print(log_run("run_a"))  # {'name': 'run_a', 'tags': ['v1']}
print(log_run("run_b"))  # {'name': 'run_b', 'tags': ['v1', 'v1']}  ← wait, what?
```

Second call inherits tags from first. Default list `[]` gets created *once* — when Python reads function definition, not each call. Every call without `tags` shares same list object in memory. Like giving everyone in restaurant same plate — first person adds food, next person gets it too.

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="The def line creates one list object once. Both calls log_run('run_a') and log_run('run_b') append to that same list, which ends as ['v1', 'v1']."><title>The def line creates one list object once. Both calls log_run('run_a') and log_run('run_b') append to that same list, which ends as ['v1', 'v1'].</title><desc>The default list is made once at def time, so every call without tags appends to the same object.</desc>
<defs><marker id="b0109aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0109ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="14" width="260" height="30" rx="5"/>
<text class="s mono" x="140" y="33.2" text-anchor="middle">def log_run(name, tags=[])</text>
<path class="ln" d="M270,29 H385"/>
<path class="ln dash" d="M385,29 V68" marker-end="url(#b0109aa)"/>
<text class="s m" x="290" y="22">made once</text>
<rect class="bx" x="10" y="80" width="170" height="30" rx="5"/>
<text class="s mono" x="95" y="99.2" text-anchor="middle">log_run('run_a')</text>
<rect class="bx" x="10" y="140" width="170" height="30" rx="5"/>
<text class="s mono" x="95" y="159.2" text-anchor="middle">log_run('run_b')</text>
<rect class="bxw" x="300" y="70" width="170" height="50" rx="5"/>
<text class="s" x="385" y="90.2" text-anchor="middle">one list object</text>
<text class="s mono" x="385" y="108.2" text-anchor="middle">['v1', 'v1']</text>
<path class="lw" d="M180,95 L298,92" marker-end="url(#b0109ab)"/>
<path class="lw" d="M180,155 L298,112" marker-end="url(#b0109ab)"/>
<text class="s wa" x="300" y="150">both append here</text>
<text class="s ok" x="10" y="198">fix: tags=None, then tags = [] inside</text>
<text class="s ok" x="10" y="216">gives a new list on every call</text>
</svg>
<figcaption>The default list is made once at def time, so every call without tags appends to the same object.</figcaption>
</figure>

This burned me in production. Logging function accumulated metadata across requests, and bug showed only under load because sequential test calls hid it. Fix: use `None` as sentinel.

```python
def log_run(name, tags=None):
    if tags is None:
        tags = []
    tags.append("v1")
    return {"name": name, "tags": tags}
```

Now each call gets own fresh list. `None` sentinel pattern appears everywhere in Python codebases. When you see it, you know why.

### Late Binding Closures

Say we want batch of callback functions — one for each metric tracker records.

```python
metrics = ["loss", "accuracy", "f1"]
callbacks = []
for m in metrics:
    callbacks.append(lambda: print(f"Recording {m}"))

callbacks[0]()  # Recording f1
callbacks[1]()  # Recording f1
callbacks[2]()  # Recording f1
```

All three print "f1." All. Python closures capture variables by *reference*, not value. When callback runs, loop already finished and `m` points to last value. Like phone number on Post-it that always shows last number written on whiteboard, not value from when you stuck it.

```python
# Fix: bind the current value as a default argument
callbacks = []
for m in metrics:
    callbacks.append(lambda m=m: print(f"Recording {m}"))

callbacks[0]()  # Recording loss ✓
```

`m=m` trick captures value *at that moment* by binding it to default parameter. Looks odd. Standard pattern.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Top: three callbacks all look up the same loop variable m, which is 'f1' after the loop, so all print f1. Bottom: with m=m each callback stores its own value: loss, accuracy, f1."><title>Top: three callbacks all look up the same loop variable m, which is 'f1' after the loop, so all print f1. Bottom: with m=m each callback stores its own value: loss, accuracy, f1.</title><desc>A plain lambda reads m when it runs, after the loop ended; m=m copies the value when the lambda is made.</desc>
<defs><marker id="b0109ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0109bb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h mono" x="10" y="20">lambda: print(m)</text>
<rect class="bx" x="10" y="34" width="120" height="28" rx="5"/>
<text class="s mono" x="70" y="52.2" text-anchor="middle">callbacks[0]</text>
<rect class="bx" x="10" y="70" width="120" height="28" rx="5"/>
<text class="s mono" x="70" y="88.2" text-anchor="middle">callbacks[1]</text>
<rect class="bx" x="10" y="106" width="120" height="28" rx="5"/>
<text class="s mono" x="70" y="124.2" text-anchor="middle">callbacks[2]</text>
<rect class="bxw" x="200" y="58" width="90" height="48" rx="5"/>
<text class="mono" x="245" y="77.9" text-anchor="middle">m</text>
<text class="s m" x="245" y="95.2" text-anchor="middle">loop var</text>
<path class="lw" d="M130,48 L198,70" marker-end="url(#b0109ba)"/>
<path class="lw" d="M130,84 L198,78" marker-end="url(#b0109ba)"/>
<path class="lw" d="M130,120 L198,86" marker-end="url(#b0109ba)"/>
<path class="lw" d="M290,82 H348" marker-end="url(#b0109ba)"/>
<rect class="bxw" x="350" y="66" width="110" height="32" rx="5"/>
<text class="mono" x="405" y="86.9" text-anchor="middle">'f1'</text>
<text class="s wa" x="350" y="120">all print f1</text>
<path class="gr" d="M10,150 H470"/>
<text class="h mono" x="10" y="176">lambda m=m: print(m)</text>
<rect class="bx" x="10" y="190" width="120" height="28" rx="5"/>
<text class="s mono" x="70" y="208.2" text-anchor="middle">callbacks[0]</text>
<rect class="bxo" x="200" y="190" width="150" height="28" rx="5"/>
<text class="s mono" x="275" y="208.2" text-anchor="middle">m = 'loss'</text>
<path class="lo" d="M130,204 H198" marker-end="url(#b0109bb)"/>
<rect class="bx" x="10" y="226" width="120" height="28" rx="5"/>
<text class="s mono" x="70" y="244.2" text-anchor="middle">callbacks[1]</text>
<rect class="bxo" x="200" y="226" width="150" height="28" rx="5"/>
<text class="s mono" x="275" y="244.2" text-anchor="middle">m = 'accuracy'</text>
<path class="lo" d="M130,240 H198" marker-end="url(#b0109bb)"/>
<rect class="bx" x="10" y="262" width="120" height="28" rx="5"/>
<text class="s mono" x="70" y="280.2" text-anchor="middle">callbacks[2]</text>
<rect class="bxo" x="200" y="262" width="150" height="28" rx="5"/>
<text class="s mono" x="275" y="280.2" text-anchor="middle">m = 'f1'</text>
<path class="lo" d="M130,276 H198" marker-end="url(#b0109bb)"/>
<text class="s ok" x="360" y="226">own value each</text>
</svg>
<figcaption>A plain lambda reads m when it runs, after the loop ended; m=m copies the value when the lambda is made.</figcaption>
</figure>

### is vs ==

One more trap. `==` checks equal values. `is` checks *same object in memory*. Most times, you want `==`. But CPython caches small integers (-5 to 256) and some strings, so `is` can seem right for wrong reason.

```python
a = 256
b = 256
print(a is b)   # True — CPython caches this integer

a = 257
b = 257
print(a is b)   # False — not cached, different objects
print(a == b)   # True — same value
```

Rule: use `is` for `None` checks (`if x is None`). Use `==` for everything else. Code that uses `is` for value comparison may pass tests with small numbers and fail in production with large ones. I still catch this in code reviews, sometimes mine.

### Shallow vs Deep Copy

Tracker stores nested config dicts. Copy config to tweak for new run. Last gotcha hits here.

```python
import copy

config = {"model": "resnet", "params": {"lr": 0.001, "layers": [64, 128]}}
config_v2 = copy.copy(config)          # shallow copy
config_v2["params"]["lr"] = 0.01

print(config["params"]["lr"])           # 0.01 ← original is mutated!
```

`copy.copy` makes new outer dict, but inner objects stay shared references. Like photocopying folder — new folder, same physical pages inside. Mutate one, mutate both.

```python
config_v2 = copy.deepcopy(config)       # recursively copies everything
config_v2["params"]["lr"] = 0.01
print(config["params"]["lr"])           # 0.001 ✓ original untouched
```

`deepcopy` walks whole object tree and makes independent copies at every level. Slower, but only safe choice for nested mutable structures.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Shallow copy: config and config_v2 are two outer dicts that point to one shared params dict, so setting lr to 0.01 changes both. Deep copy: each has its own params dict; the original keeps lr 0.001."><title>Shallow copy: config and config_v2 are two outer dicts that point to one shared params dict, so setting lr to 0.01 changes both. Deep copy: each has its own params dict; the original keeps lr 0.001.</title><desc>copy.copy makes a new outer dict but shares the inner one; copy.deepcopy copies every level.</desc>
<defs><marker id="b0109ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0109cb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h mono" x="10" y="20">copy.copy (shallow)</text>
<rect class="bx" x="10" y="34" width="120" height="30" rx="5"/>
<text class="s mono" x="70" y="53.2" text-anchor="middle">config</text>
<rect class="bx" x="10" y="84" width="120" height="30" rx="5"/>
<text class="s mono" x="70" y="103.2" text-anchor="middle">config_v2</text>
<rect class="bxw" x="240" y="52" width="160" height="44" rx="5"/>
<text class="s mono" x="320" y="69.2" text-anchor="middle">params</text>
<text class="s mono" x="320" y="87.2" text-anchor="middle">lr: 0.01</text>
<path class="lw" d="M130,49 L238,66" marker-end="url(#b0109ca)"/>
<path class="lw" d="M130,99 L238,84" marker-end="url(#b0109ca)"/>
<text class="s wa" x="10" y="136">one inner dict: change one, both change</text>
<path class="gr" d="M10,150 H470"/>
<text class="h mono" x="10" y="176">copy.deepcopy</text>
<rect class="bx" x="10" y="190" width="120" height="30" rx="5"/>
<text class="s mono" x="70" y="209.2" text-anchor="middle">config</text>
<rect class="bx" x="10" y="240" width="120" height="30" rx="5"/>
<text class="s mono" x="70" y="259.2" text-anchor="middle">config_v2</text>
<rect class="bx" x="240" y="186" width="160" height="40" rx="5"/>
<text class="s mono" x="320" y="202.2" text-anchor="middle">params</text>
<text class="s mono" x="320" y="218.2" text-anchor="middle">lr: 0.001</text>
<rect class="bxo" x="240" y="236" width="160" height="40" rx="5"/>
<text class="s mono" x="320" y="252.2" text-anchor="middle">params (copy)</text>
<text class="s mono" x="320" y="268.2" text-anchor="middle">lr: 0.01</text>
<path class="lo" d="M130,205 L238,205" marker-end="url(#b0109cb)"/>
<path class="lo" d="M130,255 L238,255" marker-end="url(#b0109cb)"/>
<text class="s ok" x="10" y="292">independent at every level</text>
</svg>
<figcaption>copy.copy makes a new outer dict but shares the inner one; copy.deepcopy copies every level.</figcaption>
</figure>

## Decorators Under the Hood

Tracker needs timing and logging on every model-training function. We could paste timing code everywhere. Bad path. Decorators exist for this — and understanding how they work turns them from "syntax I copy" into "machinery I control."

Decorator is not special syntax. It is function that takes function and returns function. That is all. When you write this:

```python
@timer
def train(epochs):
    ...
```

Python does exactly this:

```python
def train(epochs):
    ...
train = timer(train)
```

`@` symbol is syntactic sugar. Nothing more. Real function `train` gets replaced by whatever `timer` returns. If `timer` returns wrapper function, that wrapper runs instead of original whenever anyone calls `train()`.

### Why functools.wraps Matters

Here is decorator without it.

```python
def timer(func):
    def wrapper(*args, **kwargs):
        import time
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {time.time() - start:.2f}s")
        return result
    return wrapper

@timer
def train(epochs): ...

print(train.__name__)  # "wrapper" — not "train"
```

Original function's name, docstring, and module vanish. Stack traces show "wrapper." Debug tools show "wrapper." Introspection breaks. In production, when you read logs at 2 AM trying to find slow function, "wrapper" tells you nothing.

```python
from functools import wraps

def timer(func):
    @wraps(func)          # copies __name__, __doc__, __module__ from func
    def wrapper(*args, **kwargs):
        import time
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {time.time() - start:.2f}s")
        return result
    return wrapper

print(train.__name__)  # "train" ✓
```

`@wraps(func)` is one-line fix that preserves decorated function's identity. Every decorator you write should include it. Every library decorator missing it has small bug.

### Decorator Factories — When You Need Arguments

Want timer to print only when execution passes threshold? We need decorator that takes parameters. That means one more nesting layer.

```python
def timer(threshold=1.0):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            import time
            start = time.time()
            result = func(*args, **kwargs)
            elapsed = time.time() - start
            if elapsed > threshold:
                print(f"⚠ {func.__name__} took {elapsed:.2f}s (threshold: {threshold}s)")
            return result
        return wrapper
    return decorator

@timer(threshold=0.5)
def train(epochs): ...
```

Three levels deep. Outermost function (`timer`) takes arguments and returns real decorator. Middle function (`decorator`) takes function. Innermost (`wrapper`) does work. I still double-check this nesting every time. Makes sense once you trace it. Feels confusing every time you write from scratch.

<figure class="dg">
<svg viewBox="0 0 480 284" role="img" aria-label="Three nested functions: timer takes threshold and returns decorator; decorator takes func and returns wrapper; wrapper times func and prints if elapsed is over threshold."><title>Three nested functions: timer takes threshold and returns decorator; decorator takes func and returns wrapper; wrapper times func and prints if elapsed is over threshold.</title><desc>The outer function takes the settings, the middle one takes the function, and the inner wrapper does the work and sees both.</desc>
<text class="h mono" x="10" y="18">@timer(threshold=0.5) on train</text>
<rect class="bx" x="10" y="30" width="460" height="200" rx="5"/>
<text class="s mono ac" x="22" y="50">timer(threshold)</text>
<text class="s m" x="458" y="50" text-anchor="end">returns decorator</text>
<rect class="bxa" x="30" y="64" width="420" height="150" rx="5"/>
<text class="s mono ac" x="42" y="84">decorator(func)</text>
<text class="s m" x="438" y="84" text-anchor="end">returns wrapper</text>
<rect class="bxo" x="50" y="98" width="380" height="100" rx="5"/>
<text class="s mono ok" x="62" y="118">wrapper(*args, **kwargs)</text>
<text class="s mono" x="72" y="144">result = func(*args)</text>
<text class="s mono" x="72" y="164">if elapsed &gt; threshold: print</text>
<text class="s mono" x="72" y="184">return result</text>
<text class="s mono" x="10" y="254">train = timer(threshold=0.5)(train)</text>
<text class="s m" x="10" y="272">name train now points to wrapper</text>
</svg>
<figcaption>The outer function takes the settings, the middle one takes the function, and the inner wrapper does the work and sees both.</figcaption>
</figure>

### Stacking Decorators

Stack decorators. They apply bottom-up, execute top-down.

```python
@authenticate    # outer: runs first on call
@timer           # inner: applied first at definition
def train(epochs): ...
```

Equivalent to `train = authenticate(timer(train))`. At definition time, `timer` wraps `train` first, then `authenticate` wraps result. On call, `authenticate`'s wrapper runs first (outermost layer), then `timer`'s, then original function. Like Russian dolls — build inside out, open outside in.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Nested boxes: authenticate's wrapper holds timer's wrapper, which holds train. timer is applied first, authenticate second. A call enters authenticate's wrapper first, then timer's, then train."><title>Nested boxes: authenticate's wrapper holds timer's wrapper, which holds train. timer is applied first, authenticate second. A call enters authenticate's wrapper first, then timer's, then train.</title><desc>Decorators build inside out (timer first) and a call opens them outside in (authenticate first).</desc>
<defs><marker id="b0109ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="60" y="30" width="360" height="170" rx="5"/>
<text class="s ac" x="70" y="48">authenticate's wrapper</text>
<text class="s m" x="412" y="48" text-anchor="end">applied 2nd</text>
<rect class="bx" x="90" y="70" width="300" height="100" rx="5"/>
<text class="s" x="100" y="88">timer's wrapper</text>
<text class="s m" x="382" y="88" text-anchor="end">applied 1st</text>
<rect class="bxo" x="130" y="110" width="220" height="40" rx="5"/>
<text class="mono" x="240" y="134.9" text-anchor="middle">train</text>
<path class="la" d="M270,8 V108" marker-end="url(#b0109ea)"/>
<text class="s ac" x="278" y="22">call</text>
<text class="s m" x="10" y="224">call: authenticate, then timer, then train</text>
<text class="s mono" x="10" y="244">train = authenticate(timer(train))</text>
</svg>
<figcaption>Decorators build inside out (timer first) and a call opens them outside in (authenticate first).</figcaption>
</figure>

## Context Managers — Cleanup You Can't Forget

Tracker opens files for logging, acquires database connections, temporarily changes working directories. Same pattern: acquire resource, use resource, guarantee cleanup even if something explodes. Context managers formalize that.

`with` statement does nothing fancy. It calls `__enter__` when block starts and `__exit__` when block ends — including on exceptions. That guarantee is whole point.

```python
class DatabaseConnection:
    def __enter__(self):
        self.conn = connect_to_db()
        return self.conn

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.conn.close()             # always runs, even on exception
        return False                  # don't suppress the exception

with DatabaseConnection() as conn:
    conn.execute("INSERT ...")
```

If INSERT fails, `__exit__` still runs and closes connection. No leaked handles. No `finally` blocks to remember. Cleanup baked into structure.

<figure class="dg">
<svg viewBox="0 0 440 300" role="img" aria-label="Flow of a with block: __enter__ connects, the body runs, then __exit__ closes the connection whether the body finished or raised. With return False an exception goes on after cleanup."><title>Flow of a with block: __enter__ connects, the body runs, then __exit__ closes the connection whether the body finished or raised. With return False an exception goes on after cleanup.</title><desc>__exit__ runs on both paths, so the connection always closes; returning False lets the error go on.</desc>
<defs><marker id="b0109fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0109fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0109fc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0109fd" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="60" y="10" width="320" height="30" rx="5"/>
<text class="s mono" x="220" y="29.2" text-anchor="middle">with DatabaseConnection() as conn</text>
<rect class="bxa" x="110" y="62" width="220" height="32" rx="5"/>
<text class="s mono" x="220" y="82.2" text-anchor="middle">__enter__: connect</text>
<rect class="bx" x="80" y="114" width="280" height="32" rx="5"/>
<text class="s mono" x="220" y="134.2" text-anchor="middle">conn.execute('INSERT ...')</text>
<path class="la" d="M220,40 V60" marker-end="url(#b0109fa)"/>
<path class="la" d="M220,94 V112" marker-end="url(#b0109fa)"/>
<path class="lo" d="M150,146 V198" marker-end="url(#b0109fb)"/>
<path class="lw" d="M290,146 V198" marker-end="url(#b0109fc)"/>
<text class="s ok" x="158" y="178">no error</text>
<text class="s wa" x="298" y="178">exception</text>
<rect class="bxo" x="60" y="200" width="320" height="32" rx="5"/>
<text class="s mono" x="220" y="220.2" text-anchor="middle">__exit__: conn.close()  always</text>
<rect class="bx" x="20" y="262" width="190" height="30" rx="5"/>
<text class="s" x="115" y="281.2" text-anchor="middle">code after with</text>
<rect class="bxw" x="230" y="262" width="200" height="30" rx="5"/>
<text class="s" x="330" y="281.2" text-anchor="middle">error goes on</text>
<path class="ln" d="M150,232 L118,260" marker-end="url(#b0109fd)"/>
<path class="lw" d="M290,232 L326,260" marker-end="url(#b0109fc)"/>
<text class="s mono m" x="436" y="252" text-anchor="end">return False</text>
</svg>
<figcaption>__exit__ runs on both paths, so the connection always closes; returning False lets the error go on.</figcaption>
</figure>

But writing class with `__enter__` and `__exit__` for every small cleanup task gets tedious. `contextlib` helps.

```python
from contextlib import contextmanager

@contextmanager
def temp_directory(path):
    original = os.getcwd()
    os.chdir(path)
    try:
        yield path          # everything before yield = __enter__
    finally:
        os.chdir(original)  # everything after yield = __exit__

with temp_directory("/data/experiment_42"):
    # we're in the temp dir here
    save_results()
# back to original directory, guaranteed
```

Code before `yield` is setup. Code after is teardown. `try/finally` guarantees cleanup even on exceptions. Most library authors write context managers this way — more readable than full class.

One more tool: `ExitStack`. When you do not know beforehand how many resources you need — say, variable number of log files — `ExitStack` manages them dynamically.

```python
from contextlib import ExitStack

with ExitStack() as stack:
    files = [stack.enter_context(open(f)) for f in log_paths]
    # all files open, all will be closed when we leave this block
```

## Descriptors — The Machinery Behind @property

When you put `@property` on method, it feels like special language feature. Not so. It is descriptor — object that implements `__get__`, `__set__`, or `__delete__`. Python calls these methods automatically on attribute access. Whole attribute access system runs on this protocol.

```python
class Celsius:
    def __init__(self):
        self._temp = 0

    @property
    def fahrenheit(self):
        return self._temp * 9/5 + 32

t = Celsius()
print(t.fahrenheit)   # 32.0
```

Under hood, `property` is class that defines `__get__`. When you access `t.fahrenheit`, Python does not find regular attribute — it finds descriptor object on class and calls its `__get__` method, which runs your getter. `@classmethod` and `@staticmethod` work same way — descriptor objects intercepting attribute access.

Subtle point. Python separates **data descriptors** (define `__set__` or `__delete__`) from **non-data descriptors** (only `__get__`). Data descriptors beat instance attributes. Non-data descriptors do not. That is why you cannot accidentally override property by assigning same name, but you *can* shadow regular method.

Lookup order (data descriptor → instance dict → non-data descriptor) takes time to internalize. I still draw it on paper when debugging weird behavior. No need to memorize it. But know it exists. Next time attribute access acts strange, you know where to look.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Lookup order for t.x: first a data descriptor on the class, such as a property; then the instance __dict__; then a non-data descriptor or class attribute, such as a method; else AttributeError."><title>Lookup order for t.x: first a data descriptor on the class, such as a property; then the instance __dict__; then a non-data descriptor or class attribute, such as a method; else AttributeError.</title><desc>Python checks data descriptors before the instance dict, and the instance dict before methods; that is why a property cannot be shadowed but a method can.</desc>
<defs><marker id="b0109ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0109gb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">t.x: Python checks in this order</text>
<rect class="bx" x="10" y="36" width="250" height="44" rx="5"/>
<text x="135" y="53.9" text-anchor="middle">data descriptor on class?</text>
<text class="s m" x="135" y="71.2" text-anchor="middle">has __set__</text>
<rect class="bxo" x="300" y="36" width="170" height="44" rx="5"/>
<text x="385" y="53.9" text-anchor="middle">call __get__</text>
<text class="s m" x="385" y="71.2" text-anchor="middle">e.g. property</text>
<path class="lo" d="M260,58 H298" marker-end="url(#b0109ga)"/>
<path class="ln dash" d="M60,80 V102" marker-end="url(#b0109gb)"/>
<rect class="bx" x="10" y="104" width="250" height="44" rx="5"/>
<text x="135" y="121.9" text-anchor="middle">x in t.__dict__?</text>
<text class="s m" x="135" y="139.2" text-anchor="middle">instance value</text>
<rect class="bxo" x="300" y="104" width="170" height="44" rx="5"/>
<text x="385" y="121.9" text-anchor="middle">return it</text>
<text class="s m" x="385" y="139.2" text-anchor="middle">plain attribute</text>
<path class="lo" d="M260,126 H298" marker-end="url(#b0109ga)"/>
<path class="ln dash" d="M60,148 V170" marker-end="url(#b0109gb)"/>
<rect class="bx" x="10" y="172" width="250" height="44" rx="5"/>
<text x="135" y="189.9" text-anchor="middle">non-data descr. on class?</text>
<text class="s m" x="135" y="207.2" text-anchor="middle">only __get__</text>
<rect class="bxo" x="300" y="172" width="170" height="44" rx="5"/>
<text x="385" y="189.9" text-anchor="middle">call __get__</text>
<text class="s m" x="385" y="207.2" text-anchor="middle">e.g. method</text>
<path class="lo" d="M260,194 H298" marker-end="url(#b0109ga)"/>
<path class="ln dash" d="M60,216 V238" marker-end="url(#b0109gb)"/>
<text class="s ok" x="279" y="48" text-anchor="middle">yes</text>
<text class="s m" x="68" y="98">no</text>
<rect class="bxw" x="10" y="240" width="250" height="34" rx="5"/>
<text class="mono" x="135" y="261.9" text-anchor="middle">AttributeError</text>
</svg>
<figcaption>Python checks data descriptors before the instance dict, and the instance dict before methods; that is why a property cannot be shadowed but a method can.</figcaption>
</figure>

## Metaclasses — The Nuclear Option

Metaclass is class whose instances are classes. If that sentence made you stop, good. Same here. Analogy: if class is blueprint for objects, metaclass is blueprint for blueprints. It controls what happens when class gets *defined*, not when instances get created.

Where do you see them? ORMs. When you write this in Django:

```python
class Article(models.Model):
    title = models.CharField(max_length=200)
    published = models.BooleanField(default=False)
```

You are not writing normal class. Metaclass `ModelBase` intercepts class definition and does big work: inspects every attribute, builds database column mappings from field objects, registers model with Django app registry, sets up query managers, wires signal handlers. All before single instance exists. That is why `Article.objects.filter(published=True)` works — metaclass created `objects` for you.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="ModelBase, the metaclass, makes the class Article when the class is defined. Article makes instances when called. At definition ModelBase maps fields to database columns, registers the model and adds Article.objects."><title>ModelBase, the metaclass, makes the class Article when the class is defined. Article makes instances when called. At definition ModelBase maps fields to database columns, registers the model and adds Article.objects.</title><desc>A metaclass makes classes the way a class makes objects; Django's ModelBase does its work once, when Article is defined.</desc>
<defs><marker id="b0109ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0109hb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0109hc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="10" y="20" width="170" height="46" rx="5"/>
<text class="mono" x="95" y="38.9" text-anchor="middle">ModelBase</text>
<text class="s m" x="95" y="56.2" text-anchor="middle">metaclass</text>
<rect class="bx" x="10" y="110" width="170" height="46" rx="5"/>
<text class="mono" x="95" y="128.9" text-anchor="middle">Article</text>
<text class="s m" x="95" y="146.2" text-anchor="middle">class</text>
<rect class="bx" x="10" y="200" width="170" height="46" rx="5"/>
<text class="mono" x="95" y="218.9" text-anchor="middle">article</text>
<text class="s m" x="95" y="236.2" text-anchor="middle">instance</text>
<path class="la" d="M95,66 V108" marker-end="url(#b0109ha)"/>
<path class="ln" d="M95,156 V198" marker-end="url(#b0109hb)"/>
<text class="s ac" x="104" y="92">class def</text>
<text class="s mono m" x="104" y="182">Article(...)</text>
<rect class="bxo" x="230" y="40" width="240" height="116" rx="5"/>
<text class="s ok" x="242" y="62">at class definition:</text>
<text class="s" x="248" y="88">• fields → DB columns</text>
<text class="s" x="248" y="110">• registers the model</text>
<text class="s" x="248" y="132">• adds Article.objects</text>
<path class="lo dash" d="M180,43 L228,62" marker-end="url(#b0109hc)"/>
<text class="s m" x="230" y="196">simpler, ~80% of uses:</text>
<text class="s mono ok" x="230" y="214">__init_subclass__</text>
<text class="s m" x="230" y="232">(auto registration)</text>
</svg>
<figcaption>A metaclass makes classes the way a class makes objects; Django's ModelBase does its work once, when Article is defined.</figcaption>
</figure>

But here is key point — you will read metaclass code far more often than you will write it. And for most cases where you *think* you need metaclass, Python 3.6+ has simpler alternative.

```python
class Plugin:
    registry = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        Plugin.registry[cls.__name__] = cls

class AudioPlugin(Plugin): ...
class VideoPlugin(Plugin): ...

print(Plugin.registry)  # {'AudioPlugin': <class '__main__.AudioPlugin'>, 'VideoPlugin': <class '__main__.VideoPlugin'>}
```

`__init_subclass__` runs every time subclass gets created. It handles most common metaclass use case — automatic registration — without metaclass machinery. Covers about 80% of cases that needed metaclass in older Python. Remaining 20% involves changing class namespace *before* class body executes. That truly needs metaclass, and you mainly meet it while reading ORM and framework source.

## Modern Python Worth Knowing

Python has changed faster in recent versions than most people think. Few features crossed line from "cool new thing" to "shows up in production code."

### The Walrus Operator ( := )

Assign and use value in single expression. Looks strange first time. Then becomes indispensable in specific patterns.

```python
# without walrus — compute len twice or use a temp variable
data = get_batch()
if len(data) > 0:
    process(data)

# with walrus — assign and test in one shot
if (n := len(data := get_batch())) > 0:
    print(f"Processing {n} items")
    process(data)
```

Best use: `while` loops and comprehension filters. Alternative is awkward repeated computation or clunky pre-assignment.

### Structural Pattern Matching

Python 3.10 added `match/case`. Much stronger than switch statement. It destructures data.

```python
def handle_event(event):
    match event:
        case {"type": "metric", "name": name, "value": float(v)}:
            record_metric(name, v)
        case {"type": "error", "message": msg}:
            log_error(msg)
        case [x, y, *rest]:
            print(f"Sequence starting with {x}, {y}")
        case _:
            print("Unknown event")
```

Not string matching. Structural matching — checks data *shape* and binds variables on way through. For parsing API responses, handling command-line arguments, routing messages — anywhere you write `if isinstance(...) elif isinstance(...)` chains — pattern matching is cleaner.

### f-string Debug Mode

Tiny 3.8 feature. Add `=` after expression, Python prints expression and value.

```python
batch_size = 64
lr = 3e-4
print(f"{batch_size=}, {lr=}")
# batch_size=64, lr=0.0003

print(f"{len(train_data)=}")
# len(train_data)=50000
```

Saves typing variable name twice while debugging. Small feature. Hard to give up once you use it.

### Dataclasses Beyond the Basics

Basic `@dataclass` gives `__init__`, `__repr__`, and `__eq__` for free. Advanced options make it far more powerful.

```python
from dataclasses import dataclass, field

@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    model: str
    lr: float = 0.001
    tags: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.lr <= 0:
            raise ValueError(f"Learning rate must be positive, got {self.lr}")
```

`frozen=True` makes instances immutable — changing field raises error. Great for configs that must not change mid-experiment. `slots=True` (Python 3.10+) removes instance `__dict__`, cuts memory use, speeds attribute access. `field(default_factory=list)` fixes mutable default gotcha from earlier — each instance gets own list. `__post_init__` runs after auto-generated `__init__`, giving place for validation without writing whole `__init__` yourself.

For configs, data transfer objects, and anything that is "bag of named values with validation," dataclasses with these options have mostly replaced manual `__init__` methods in modern Python.

### Type Hints That Actually Help

Beyond basic `int` and `str` annotations, two typing features are genuinely useful in production.

**Protocol** is structural subtyping — compile-time duck typing. Instead of requiring inheritance, you define methods type must have, and any class with them qualifies.

```python
from typing import Protocol

class Trainable(Protocol):
    def fit(self, X, y) -> None: ...
    def predict(self, X) -> list: ...

def evaluate(model: Trainable, test_X, test_y):
    preds = model.predict(test_X)
    ...
```

Any class with `fit` and `predict` satisfies `Trainable`. No inheritance needed. This is how you type-hint "anything that looks like scikit-learn model" without coupling to scikit-learn.

New type parameter syntax in Python 3.12 cleans up generics a lot.

```python
# old way — separate TypeVar declaration
from typing import TypeVar
T = TypeVar("T")
def first(items: list[T]) -> T: ...
# new way (3.12+) — inline, clean
def first[T](items: list[T]) -> T: ...
```

Same meaning. Less boilerplate. You will see this in newer libraries that dropped pre-3.12 support.

### The GIL — What It Actually Means

Global Interpreter Lock is Python's most misunderstood feature. In CPython (standard interpreter), only one thread can execute Python bytecode at time, even on multi-core machine. This does not make threading useless — it means you must know when it helps and when it does not.

For **I/O-bound** work (network requests, file reads, database queries), threading works fine. GIL releases while waiting for I/O, so threads can truly run concurrently. For **CPU-bound** work (matrix math, data processing), threads give zero speedup because GIL blocks parallel execution. Use `multiprocessing` instead — separate processes, separate GILs.

Then `asyncio`. It handles I/O concurrency with single thread using cooperative scheduling. No GIL contention, no threading overhead, scales to thousands of concurrent connections. Most modern Python web frameworks (FastAPI, newer Django) build on it.

## The Point of This Section

You will not use these every day. They are recognition tools — X-ray vision for framework source, so you see machinery instead of magic. Next time you hit triple-nested decorator, descriptor protocol method, or metaclass in someone's ORM, you will not back out of room. You will know what happens under hood. That changes everything.

## Recall
1. Why does `def log_run(name, tags=[])` share tags across calls, and what is the fix?
2. Why can `a is b` be True for 256 but False for 257?
3. What is the difference between `copy.copy` and `copy.deepcopy` on a nested config?
4. What does `@timer` above `def train` do, written without the `@`?
5. Why should every decorator use `@wraps(func)`?
6. Why can you not override a property by assigning the same name, but you can shadow a regular method?
7. What common metaclass use case does `__init_subclass__` handle?

<details><summary>Answers</summary>

1. The default list is created once, when Python reads the function definition, so every call without `tags` shares it. Use `None` as a sentinel and create a new list inside.
2. CPython caches small integers (-5 to 256), so both names point to the same object. 257 is not cached, so you get two objects. Use `==` for values.
3. `copy.copy` makes a new outer dict but inner objects stay shared. `copy.deepcopy` copies every level, so the original stays untouched.
4. `train = timer(train)`.
5. Without it the wrapper replaces the function's name, docstring and module, so stack traces, logs and introspection show "wrapper".
6. A property is a data descriptor (it defines `__set__`), and data descriptors beat instance attributes. A regular method is a non-data descriptor, so an instance attribute can shadow it.
7. Automatic registration of subclasses (a registry), without metaclass machinery.

</details>

## Related on BackpropBytes
- [The Gotchas That Bite First](../learn/02-the-gotchas-that-bite-first.html)
- [Modern Python Worth Knowing](../learn/03-modern-python-worth-knowing.html)
- [Decorators](../learn/09-decorators.html)
- [021 — Descriptors — The Machinery Behind @property](../topics/021-descriptors-the-machinery-behind-property.html)
- [062 — Metaclasses — The Nuclear Option](../topics/062-metaclasses-the-nuclear-option.html)
- [Context managers](../learn/10-context-managers.html)

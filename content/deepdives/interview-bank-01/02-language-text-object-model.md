# Band A — Language, text and the object model

Q1–Q22. The questions that separate "I use Python" from "I know what Python is doing".

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Left: two names a and b point to one list object, so a is b is true and a == b is true. Right: a and b point to two separate equal lists, so a is b is false but a == b is still true.">
<defs><marker id="ibAa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="22" text-anchor="middle">is asks "same object?", == asks "same value?"</text>
<text class="s m" x="122" y="44" text-anchor="middle">a = b = [1, 2]</text>
<rect class="bx" x="30" y="58" width="42" height="28" rx="4"/><text class="mono" x="51" y="77" text-anchor="middle">a</text>
<rect class="bx" x="30" y="100" width="42" height="28" rx="4"/><text class="mono" x="51" y="119" text-anchor="middle">b</text>
<rect class="bxa" x="150" y="72" width="76" height="44" rx="4"/>
<text class="mono" x="188" y="92" text-anchor="middle">[1, 2]</text><text class="s m" x="188" y="108" text-anchor="middle">one object</text>
<path class="la" d="M72,72 L146,84" marker-end="url(#ibAa)"/>
<path class="la" d="M72,114 L146,104" marker-end="url(#ibAa)"/>
<text class="s ok" x="122" y="146" text-anchor="middle">a is b → True</text>
<text class="s ok" x="122" y="164" text-anchor="middle">a == b → True</text>
<line class="gr dash" x1="240" y1="34" x2="240" y2="178"/>
<text class="s m" x="360" y="44" text-anchor="middle">a = [1, 2]; b = [1, 2]</text>
<rect class="bx" x="262" y="58" width="42" height="28" rx="4"/><text class="mono" x="283" y="77" text-anchor="middle">a</text>
<rect class="bx" x="262" y="100" width="42" height="28" rx="4"/><text class="mono" x="283" y="119" text-anchor="middle">b</text>
<rect class="bx" x="386" y="58" width="76" height="28" rx="4"/><text class="mono" x="424" y="77" text-anchor="middle">[1, 2]</text>
<rect class="bx" x="386" y="100" width="76" height="28" rx="4"/><text class="mono" x="424" y="119" text-anchor="middle">[1, 2]</text>
<path class="ln" d="M304,72 H382" marker-end="url(#ibAa)"/>
<path class="ln" d="M304,114 H382" marker-end="url(#ibAa)"/>
<text class="s wa" x="360" y="146" text-anchor="middle">a is b → False</text>
<text class="s ok" x="360" y="164" text-anchor="middle">a == b → True</text>
<text class="s m" x="240" y="202" text-anchor="middle">CPython caches small ints and interns some strings, so is can be true by accident.</text>
<text class="s m" x="240" y="220" text-anchor="middle">Use is only for None, True, False and sentinels.</text>
</svg>
<figcaption>Two names can share one object, or hold two equal ones. Identity sees the difference; value equality does not.</figcaption>
</figure>

### 1. Why can `a is b` be true for two equal ints, and when should you use `is`? (concept)

`==` compares values (it calls `__eq__`); `is` compares identity, meaning the two names point at the same object. CPython caches small integers and interns some strings, so two equal values can be the same object while two other equal values are not: `256 is int("256")` is true, `10**6 is int("1000000")` is false. That is an implementation detail, so never rely on it. Use `is` only for singletons: `None`, `True`, `False`, and a private sentinel such as `_MISSING = object()`. `x is None` is also faster and cannot be fooled by a class that overrides `__eq__`.

**Learn:** [The Gotchas That Bite First](../learn/02-the-gotchas-that-bite-first.html)

### 2. What is wrong with `def f(x, acc=[])`? (concept)

Default values are evaluated once, when the `def` statement runs, so every call shares the same list and mutations accumulate. Use `acc=None` and create the list inside, or a sentinel if `None` is a legal value:

```python
def f(x, acc=None):
    acc = [] if acc is None else acc
    acc.append(x)
    return acc
```

The same trap applies to `{}`, `set()` and any mutable default. It is also why `dataclasses.field(default_factory=list)` exists.

**Learn:** [The Gotchas That Bite First](../learn/02-the-gotchas-that-bite-first.html)

### 3. What do `id`, `is` and `sys.getrefcount` actually tell you? (concept)

`a = b = []` binds two names to one list; `a = []; b = []` creates two. `id(x)` is the object's address for its lifetime, and after an object is freed a new one can reuse the same id, so ids are only unique among live objects. `sys.getrefcount(x)` returns the reference count plus its own argument, so a single name shows 2, not 1. Mutating through `a` is visible through `b`; rebinding `a = [1]` is not, because it changes only the name. This distinction between shared mutation and rebinding explains most "why did my list change?" bugs.

**Learn:** [What an object is](../learn/05-what-an-object-is.html)

### 4. What is the difference between `str` and `bytes`, and what is `len("é")`? (concept)

`str` is a sequence of Unicode code points; `bytes` is a sequence of integers 0–255. `len("é")` is 1, but `len("é".encode("utf-8"))` is 2, because UTF-8 spends two bytes on that code point. Files and sockets hand you bytes, so decode at the boundary with an explicit encoding, do all work in `str`, and encode on the way out. Never rely on the platform default encoding. A wrong encoding often does not raise: it silently produces mojibake.

**Learn:** [Text: UTF-8 and str vs bytes](../learn/04-text-utf-8-and-str-vs-bytes.html)

### 5. How does UTF-8 decide how many bytes a character takes, and what are the codec errors? (math)

The leading byte encodes the length: `0xxxxxxx` is 1 byte (ASCII), `110xxxxx` is 2, `1110xxxx` is 3, `11110xxx` is 4; continuation bytes are `10xxxxxx`. So ASCII is 1 byte, most Latin/Greek/Cyrillic 2, Devanagari and CJK 3, emoji 4. That is why a byte offset can land in the middle of a character and why `len(s.encode()) != len(s)`. Bad input raises `UnicodeDecodeError`; unencodable output raises `UnicodeEncodeError`. `errors="replace"` or `"ignore"` hides data loss, so use them only when you have decided that is acceptable.

**Learn:** [Text: UTF-8 and str vs bytes](../learn/04-text-utf-8-and-str-vs-bytes.html)

### 6. What is the order of `try` / `except` / `else` / `finally`, and why avoid a bare `except`? (concept)

`try` runs; if it raises, the first matching `except` runs; if it does not, `else` runs; `finally` always runs, including on `return` or a re-raised exception. A bare `except:` catches `BaseException`, which includes `KeyboardInterrupt` and `SystemExit`; `except Exception` catches ordinary errors. A `return` inside `finally` silently discards a pending exception, so avoid it. Keep the `try` block to the one risky line, catch only what you can handle, and use `raise ... from e` to keep the cause.

**Learn:** [Strings, File I/O & Exceptions (Basics)](../learn/01-strings-file-i-o-exceptions-basics.html)

### 7. What does this print, and why? `fs = [lambda: i for i in range(3)]` (concept)

It prints `[2, 2, 2]` when you call the functions. A closure captures the variable (the cell), not its value at creation time, and by the time the lambdas run, `i` is 2. Fix it by binding the value at creation: `lambda i=i: i`, `functools.partial(lambda i: i, i)`, or a factory function. List comprehensions have their own scope in Python 3, but all the functions created inside one still share that scope's variable.

**Learn:** [Scope and closures](../learn/08-scope-and-closures.html)

### 8. Walk through LEGB, and explain `UnboundLocalError`. (concept)

Names resolve Local, then Enclosing function, then Global (module), then Built-in, at runtime. An assignment anywhere in a function makes that name local for the whole function, so this raises `UnboundLocalError` instead of reading the global:

```python
x = 1
def f():
    print(x)  # UnboundLocalError
    x = 2
```

Use `global x` or `nonlocal x` to declare the target scope. Default arguments are evaluated at definition time, which is why they behave unlike body names.

**Learn:** [Scope and closures](../learn/08-scope-and-closures.html)

### 9. What does it mean that functions are first-class objects? (concept)

A function is an ordinary object: you can store it in a variable or a list, pass it to another function, return it, and attach attributes. `sorted(words, key=len)` passes `len` as a value; `map`, callbacks and decorators all rely on this. Functions carry `__name__`, `__doc__`, `__defaults__` and `__code__`. Classes are callable objects too, which is why a class can be used anywhere a factory function is expected.

**Learn:** [Functions as first-class objects](../learn/07-functions-as-first-class-objects.html)

### 10. How does a decorator work, and why use `functools.wraps`? (concept)

`@deco` above `def f` is sugar for `f = deco(f)`. The decorator receives the function and returns something callable, usually a wrapper closure. Without `functools.wraps`, the wrapper's `__name__`, `__doc__` and annotations replace the original's, which breaks logs, docs and frameworks that dispatch on them. `wraps` copies that metadata and sets `__wrapped__`, which `inspect.signature` follows. Stacked decorators apply bottom-up: the one nearest the function runs first.

**Learn:** [Decorators](../learn/09-decorators.html)

### 11. Write a decorator that takes arguments. (coding)

```python
import functools, time

def retry(times=3, delay=0.0):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except Exception:
                    if attempt == times:
                        raise
                    time.sleep(delay)
        return wrapper
    return deco

@retry(times=2, delay=0.1)
def fetch(url): ...
```

`retry(times=2)` runs first and returns `deco`, which is then applied to `fetch`. The outer layer exists only to hold configuration; without it, `@retry` would receive the function as `times`.

**Learn:** [Decorators](../learn/09-decorators.html)

### 12. What protocol does `with` use, and how can a context manager suppress an exception? (concept)

`with` calls `__enter__` (binding its result after `as`), runs the block, then always calls `__exit__(exc_type, exc, tb)`. Returning a truthy value from `__exit__` suppresses the exception; returning `False` lets it propagate. `contextlib.contextmanager` builds one from a generator: the code before `yield` is the enter, the code after is the exit, and put it in `try/finally` so cleanup happens. Exceptions are thrown into the generator at the `yield` point.

**Learn:** [Context managers](../learn/10-context-managers.html)

### 13. Shallow copy vs deep copy: what is the difference and when does it matter? (concept)

A shallow copy (`copy.copy`, `list(x)`, `x[:]`, `dict(x)`) creates a new outer container whose elements are the same objects. A deep copy (`copy.deepcopy`) recursively copies everything and memoizes seen objects, so cycles and shared sub-objects are preserved correctly. A shallow copy of a list of lists still shares the inner lists: mutating `copy[0].append(...)` changes the original. Use deepcopy for nested mutable state, but it is slower and can fail on file handles, locks or open connections.

**Learn:** [Containers from the inside](../learn/06-containers-from-the-inside.html)

### 14. Why must dictionary keys be hashable? (concept)

A dict finds a key by hashing it to a bucket, then comparing `==` within collisions. If a key's hash or equality changed after insertion, the entry would become unreachable, so keys must be immutable in the ways hash and equality depend on. A tuple is hashable if all its elements are; a list is not. Defining `__eq__` without `__hash__` makes a class unhashable (`__hash__ = None`), so define both consistently or use `@dataclass(frozen=True)`. Average lookup is O(1), but a bad hash that collides everywhere degrades to O(n).

**Learn:** [Containers from the inside](../learn/06-containers-from-the-inside.html)

### 15. Why is `append` O(1) but `insert(0, x)` O(n)? (math)

CPython over-allocates list capacity (it grew 4 → 8 → 16 slots in a measured run, then roughly 12.5% afterwards), so most appends just write the next slot; only a resize copies. That is amortized O(1): the occasional O(n) copy is paid for by the cheap appends. `insert(0, x)` and `pop(0)` must shift every element, always O(n). Use `collections.deque` when you need both ends, or build a new list. Indexing is O(1), `x in list` is O(n).

**Learn:** [Containers from the inside](../learn/06-containers-from-the-inside.html)

### 16. How does `__slots__` save memory, and what does it cost you? (concept)

A normal instance is an object plus a `__dict__` hash table. `__slots__ = ("x", "y")` stores fixed attributes as direct pointers in the object, so there is no per-instance dict. Measured on CPython 3.10, 64-bit: a slots instance was 40 bytes, against 48 bytes plus a 104-byte dict for a regular one. That matters when you hold millions of small records. Costs: no dynamic attributes, no `__dict__`, weak references need a `__weakref__` slot, and multiple inheritance with non-empty slots is restricted. `@dataclass(slots=True)` does it for you (3.10+).

**Learn:** [The data model: dunders, properties, descriptors](../learn/13-the-data-model-dunders-properties-descriptors.html)

### 17. What connects `@property`, `@classmethod`, descriptors and `self`? (concept)

A descriptor is a class attribute that defines `__get__`, `__set__` or `__delete__`; attribute access calls it. `property` is a data descriptor, which is why `obj.x` can compute or validate and why it wins over an instance `__dict__` entry. Plain functions are descriptors too: that is how `obj.method()` binds `self` automatically. `@classmethod` binds the class (alternate constructors, factories), `@staticmethod` binds nothing (a plain function namespaced in the class). `functools.cached_property` is a non-data descriptor that writes into `__dict__`.

**Learn:** [The data model: dunders, properties, descriptors](../learn/13-the-data-model-dunders-properties-descriptors.html)

### 18. What is the MRO, and what does `super()` actually do? (concept)

Python linearizes the bases with C3: `D(B, C)` gives `D → B → C → A → object`. `super()` does not mean "the parent"; it means "the next class in the instance's MRO", which is why cooperative `__init__` methods each call `super().__init__()` and every base runs exactly once in a diamond. If one base forgets to call `super`, the classes after it are skipped silently. Reordering bases changes the MRO. Prefer composition when the hierarchy is not a real is-a.

**Learn:** [Reuse: inheritance vs composition](../learn/12-reuse-inheritance-vs-composition.html)

### 19. Why does defining `__eq__` make instances unhashable? (concept)

Python sets `__hash__ = None` when a class defines `__eq__`, because equal objects must have equal hashes and it cannot know whether your equality is consistent with the inherited identity hash. A mutable object with value equality should not be hashable: its hash would change while it sits in a set. If instances are immutable and you want them as dict keys, define `__hash__` from the same fields `__eq__` uses, or use `@dataclass(frozen=True)`. `eq=True` with `frozen=False` on a dataclass also leaves it unhashable.

**Learn:** [The data model: dunders, properties, descriptors](../learn/13-the-data-model-dunders-properties-descriptors.html)

### 20. Dataclass, NamedTuple or a hand-written class? (concept)

`@dataclass` generates `__init__`, `__repr__` and `__eq__` from annotations and gives you `order`, `frozen`, `slots` and `field(default_factory=...)`; use it for records and configs. A `NamedTuple` is an immutable tuple, so it unpacks and indexes and costs little, which suits small return values. A plain class is right when behavior dominates, or when you need custom initialization and invariants (`__post_init__` can help in a dataclass). Add `frozen=True` for hashable value objects. If you need validation from untrusted input, a validation library such as Pydantic is a better fit than all three.

**Learn:** [Modern classes and production design](../learn/14-modern-classes-and-production-design.html)

### 21. When should a script become a class? (concept)

When state and the behavior that changes it travel together, when you need more than one independent instance, or when tests want to swap a dependency. A class with one method and no state is just a function with extra steps; a module of functions is often the right answer. The usual evolution is script → functions with explicit parameters → a small class around the stateful part. Keep `if __name__ == "__main__":` as the entry point so the module stays importable.

**Learn:** [From script to class](../learn/11-from-script-to-class.html)

### 22. Which modern Python features do you actually reach for? (concept)

A defensible short list: f-strings (and `f"{x=}"` for debugging), `pathlib.Path` over `os.path`, `match` for structural destructuring rather than a two-branch if, the walrus `:=` to avoid a repeated call, `list[str]` and `X | None` annotations (PEP 585/604), dataclasses, `functools.cache`, and `tomllib` (3.11) for config. `itertools.batched` (3.12) and `except*` (3.11) are worth knowing. Name the version when a feature is recent, and do not use `match` where a plain `if` is clearer.

**Learn:** [Modern Python Worth Knowing](../learn/03-modern-python-worth-knowing.html)

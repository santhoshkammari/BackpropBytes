# 019 — The Dunder Methods That Earn Their Keep

**Status:** done

## What we are looking at

Python does not give each object its own operators. It gives every object the same fixed protocol, and the dunder methods are the sockets an object plugs into: `len(x)` is `type(x).__len__(x)`, `a + b` dispatches to `a.__add__(b)` and then, if that refuses, `b.__radd__(a)`, and `with x:` calls `x.__enter__()` and later `x.__exit__(...)`. The data model lists well over a hundred special names. A well-designed class implements a handful. The test for each one is not "can I implement it" but "does the syntax already mean what my object does, and will code I did not write then work with it". A dunder that fails that test costs clarity.

## How it works inside

### 1. Syntax is a call with a fixed name

Every operator, built-in and statement resolves to a method with a name the interpreter knows. You almost never call these methods yourself: write `len(x)`, not `x.__len__()`, because the built-in goes through the protocol lookup below and the direct call does not.

<figure class="dg">
<svg viewBox="0 0 500 372" role="img" aria-label="A table mapping syntax to the dunder method Python calls: repr to __repr__, str to __str__, equality to __eq__, hash to __hash__, len to __len__, subscript to __getitem__, a for loop to __iter__ and __next__, membership to __contains__, addition to __add__ or __radd__, and with to __enter__ and __exit__.">
<text class="h" x="20" y="24">you write</text>
<text class="h" x="225" y="24">Python calls</text>
<rect class="bx" x="20" y="36" width="190" height="24" rx="4"/><text class="s mono" x="30" y="52">repr(x)</text>
<rect class="bxa" x="225" y="36" width="255" height="24" rx="4"/><text class="s mono" x="235" y="52">x.__repr__()</text>
<rect class="bx" x="20" y="67" width="190" height="24" rx="4"/><text class="s mono" x="30" y="83">str(x)</text>
<rect class="bxa" x="225" y="67" width="255" height="24" rx="4"/><text class="s mono" x="235" y="83">x.__str__()</text>
<rect class="bx" x="20" y="98" width="190" height="24" rx="4"/><text class="s mono" x="30" y="114">x == y</text>
<rect class="bxa" x="225" y="98" width="255" height="24" rx="4"/><text class="s mono" x="235" y="114">x.__eq__(y)</text>
<rect class="bx" x="20" y="129" width="190" height="24" rx="4"/><text class="s mono" x="30" y="145">hash(x)</text>
<rect class="bxa" x="225" y="129" width="255" height="24" rx="4"/><text class="s mono" x="235" y="145">x.__hash__()</text>
<rect class="bx" x="20" y="160" width="190" height="24" rx="4"/><text class="s mono" x="30" y="176">len(x)</text>
<rect class="bxa" x="225" y="160" width="255" height="24" rx="4"/><text class="s mono" x="235" y="176">x.__len__()</text>
<rect class="bx" x="20" y="191" width="190" height="24" rx="4"/><text class="s mono" x="30" y="207">x[k]</text>
<rect class="bxa" x="225" y="191" width="255" height="24" rx="4"/><text class="s mono" x="235" y="207">x.__getitem__(k)</text>
<rect class="bx" x="20" y="222" width="190" height="24" rx="4"/><text class="s mono" x="30" y="238">for v in x</text>
<rect class="bxa" x="225" y="222" width="255" height="24" rx="4"/><text class="s mono" x="235" y="238">x.__iter__() / __next__()</text>
<rect class="bx" x="20" y="253" width="190" height="24" rx="4"/><text class="s mono" x="30" y="269">k in x</text>
<rect class="bxa" x="225" y="253" width="255" height="24" rx="4"/><text class="s mono" x="235" y="269">x.__contains__(k)</text>
<rect class="bx" x="20" y="284" width="190" height="24" rx="4"/><text class="s mono" x="30" y="300">a + b</text>
<rect class="bxa" x="225" y="284" width="255" height="24" rx="4"/><text class="s mono" x="235" y="300">a.__add__(b) / b.__radd__(a)</text>
<rect class="bx" x="20" y="315" width="190" height="24" rx="4"/><text class="s mono" x="30" y="331">with x:</text>
<rect class="bxa" x="225" y="315" width="255" height="24" rx="4"/><text class="s mono" x="235" y="331">x.__enter__() / __exit__(...)</text>
</svg>
<figcaption>Each syntax has one fixed method name; implementing it is how an object joins that syntax.</figcaption>
</figure>

### 2. The dispatcher looks on the type, not the instance

The lookup for a protocol call is not the ordinary attribute lookup. CPython looks the special method up on the type, bypassing the instance `__dict__`, and it also bypasses `__getattribute__` of the object's metaclass. The docs are explicit about this in "Special method lookup".

A probe shows the difference. A class with `__len__` returning 3, then `s.__len__ = lambda: 99` on the instance:

```python
class Special:
    def __len__(self): return 3

s = Special()
s.__len__ = lambda: 99
len(s)        # 3   -- protocol lookup, instance dict skipped
s.__len__()   # 99  -- ordinary attribute lookup, instance dict wins
```

The reason is correctness, not speed. Every object, including type objects, has `__hash__` and `__repr__`. If implicit lookup used the ordinary path, `hash(int)` would find `int.__hash__` as a plain function and fail with "descriptor '__hash__' of 'int' object needs an argument"; the docs show exactly this, while `type(int).__hash__(int)` works. Looking on the type keeps both the instance and the type object itself working.

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="Two lookup lanes for the same name. The explicit s.__len__ goes through normal attribute access: the instance __dict__ holds 99, so it returns 99. The implicit len(s) calls type(s).__len__(s) on the class only, skipping the instance dict, so it returns 3.">
<defs><marker id="d019b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="125" y="24" text-anchor="middle">s.__len__ (explicit)</text>
<text class="h" x="375" y="24" text-anchor="middle">len(s) (implicit)</text>
<rect class="bx" x="20" y="38" width="210" height="44" rx="5"/>
<text class="s" x="125" y="55" text-anchor="middle">normal attribute access</text>
<text class="s mono" x="125" y="71" text-anchor="middle">__getattribute__('__len__')</text>
<path class="la" d="M125,82 V108" marker-end="url(#d019b)"/>
<rect class="bx" x="20" y="110" width="210" height="32" rx="5"/>
<text class="s mono" x="125" y="131" text-anchor="middle">1. instance __dict__: 99</text>
<path class="la" d="M125,142 V168" marker-end="url(#d019b)"/>
<rect class="bx" x="20" y="170" width="210" height="32" rx="5"/>
<text class="s mono" x="125" y="191" text-anchor="middle">2. class MRO: __len__</text>
<text class="s ok" x="125" y="222" text-anchor="middle">returns 99</text>
<rect class="bxa" x="270" y="38" width="210" height="44" rx="5"/>
<text class="s" x="375" y="55" text-anchor="middle">protocol access</text>
<text class="s mono" x="375" y="71" text-anchor="middle">type(s).__len__(s)</text>
<path class="la" d="M375,82 V108" marker-end="url(#d019b)"/>
<rect class="bxa" x="270" y="110" width="210" height="32" rx="5"/>
<text class="s mono" x="375" y="131" text-anchor="middle">class MRO only</text>
<path class="la" d="M375,142 V168" marker-end="url(#d019b)"/>
<rect class="bxw" x="270" y="170" width="210" height="32" rx="5"/>
<text class="s" x="375" y="191" text-anchor="middle">s.__dict__ is skipped</text>
<text class="s ok" x="375" y="222" text-anchor="middle">returns 3</text>
<line class="gr" x1="20" y1="250" x2="480" y2="250"/>
<text class="s" x="20" y="272">Why: every object, type objects too, has __hash__ and __repr__.</text>
<text class="s" x="20" y="290">Conventional lookup would break hash(int); protocol lookup works.</text>
</svg>
<figcaption>The same name reads differently depending on who starts the lookup; only the implicit lane is the protocol.</figcaption>
</figure>

The practical consequence: monkey-patching a dunder on one instance does nothing. Patch the class, or give the object a normal named method.

### 3. Binary operators dispatch twice

`a + b` is not one call. Python first tries `type(a).__add__(a, b)`. If that returns the singleton `NotImplemented`, it tries the reflected method `type(b).__radd__(b, a)`. If that also returns `NotImplemented`, the operator raises `TypeError`. The same shape applies to `-`, `*`, `@`, `/`, comparisons and the rest.

There is one priority twist: when the operands have different types and the right operand's type is a proper subclass of the left operand's, the right operand's reflected method runs first. That lets a subclass refine how its type combines with its base. For comparisons the reflection pairs are `__lt__`/`__gt__`, `__le__`/`__ge__`, and `__eq__`/`__ne__` (their own reflection).

Two details that bite:

- Return `NotImplemented`, never `NotImplementedError`. The first is a singleton the interpreter checks; the second is an exception class for abstract methods. Returning `False` or raising `TypeError` inside `__add__` also stops the reflected call from ever running.
- `a += b` tries `__iadd__` first. If it is absent or returns `NotImplemented`, it falls back to `__add__` then `__radd__`, and the name is rebound to the result. An `__iadd__` that mutates and returns `self` keeps the object identity; the fallback creates a new object.

<figure class="dg">
<svg viewBox="0 0 500 384" role="img" aria-label="a + b first calls type(a).__add__(a, b). If it does not return NotImplemented, the result is used. If it does, type(b).__radd__(b, a) is tried; if that also returns NotImplemented, TypeError is raised. If type(b) is a subclass of type(a), b's reflected method runs first.">
<defs><marker id="d019c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d019cw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="190" y="14" width="120" height="30" rx="5"/>
<text class="mono" x="250" y="34" text-anchor="middle">a + b</text>
<path class="la" d="M250,44 V66" marker-end="url(#d019c)"/>
<rect class="bx" x="120" y="68" width="260" height="32" rx="5"/>
<text class="s mono" x="250" y="89" text-anchor="middle">type(a).__add__(a, b)</text>
<path class="la" d="M250,100 V122" marker-end="url(#d019c)"/>
<rect class="bxw" x="140" y="124" width="220" height="32" rx="5"/>
<text class="s" x="250" y="145" text-anchor="middle">returns NotImplemented?</text>
<path class="la" d="M360,140 H378" marker-end="url(#d019c)"/>
<text class="s ok" x="368" y="132">no</text>
<rect class="bxo" x="380" y="124" width="100" height="32" rx="5"/>
<text class="s" x="430" y="145" text-anchor="middle">use result</text>
<text class="s wa" x="258" y="170">yes</text>
<path class="la" d="M250,156 V180" marker-end="url(#d019c)"/>
<rect class="bxa" x="120" y="182" width="260" height="32" rx="5"/>
<text class="s mono" x="250" y="203" text-anchor="middle">type(b).__radd__(b, a)</text>
<path class="la" d="M250,214 V236" marker-end="url(#d019c)"/>
<rect class="bxw" x="140" y="238" width="220" height="32" rx="5"/>
<text class="s" x="250" y="259" text-anchor="middle">returns NotImplemented?</text>
<text class="s wa" x="258" y="284">yes</text>
<path class="lw" d="M250,270 V292" marker-end="url(#d019cw)"/>
<rect class="bxw" x="170" y="294" width="160" height="30" rx="5"/>
<text x="250" y="314" text-anchor="middle">TypeError</text>
<rect class="bxa" x="20" y="336" width="460" height="40" rx="5"/>
<text class="s" x="250" y="352" text-anchor="middle">if type(b) is a subclass of type(a):</text>
<text class="s" x="250" y="368" text-anchor="middle">b.__radd__ runs first, before a.__add__</text>
</svg>
<figcaption>One operator, up to three calls: left method, reflected method, then the error.</figcaption>
</figure>

### 4. One dunder buys several features

Several built-ins are defined in terms of others, so a single method can unlock more than the syntax you wrote it for:

- `bool(x)` calls `__bool__`; without it, `__len__`; without either, the object is true.
- `iter(x)` calls `__iter__`; without it, the old sequence protocol `x[0], x[1], ...` until `IndexError`.
- `k in x` calls `__contains__`; without it, iteration; without that, the sequence protocol.
- `reversed(x)` calls `__reversed__`; without it, `__len__` plus `__getitem__`.

This is why a class with only `__getitem__` can already be looped over and searched. It is also why a mapping that defines `__getitem__` but not `__iter__` surprises everyone: `for k in mapping` walks `mapping[0], mapping[1], ...` (usually raising `KeyError` on the first step) instead of the keys. Define the specific dunder when the generic fallback would guess wrong or be slow.

<figure class="dg">
<svg viewBox="0 0 500 280" role="img" aria-label="Three fallback ladders. For membership, __contains__ is tried, then __iter__, then __getitem__, then TypeError. For iteration, __iter__ is tried, then __getitem__, then TypeError. For truthiness, __bool__ is tried, then __len__, and otherwise the object is True.">
<defs><marker id="d019d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="95" y="24" text-anchor="middle">k in x</text>
<text class="h" x="250" y="24" text-anchor="middle">for v in x</text>
<text class="h" x="405" y="24" text-anchor="middle">bool(x)</text>
<rect class="bxa" x="20" y="36" width="150" height="30" rx="5"/><text class="s mono" x="95" y="56" text-anchor="middle">__contains__</text>
<path class="la" d="M95,66 V80" marker-end="url(#d019d)"/>
<rect class="bx" x="20" y="82" width="150" height="30" rx="5"/><text class="s mono" x="95" y="102" text-anchor="middle">__iter__</text>
<path class="la" d="M95,112 V126" marker-end="url(#d019d)"/>
<rect class="bx" x="20" y="128" width="150" height="30" rx="5"/><text class="s mono" x="95" y="148" text-anchor="middle">__getitem__</text>
<path class="la" d="M95,158 V172" marker-end="url(#d019d)"/>
<rect class="bxw" x="20" y="174" width="150" height="30" rx="5"/><text class="s" x="95" y="194" text-anchor="middle">TypeError</text>
<rect class="bxa" x="175" y="36" width="150" height="30" rx="5"/><text class="s mono" x="250" y="56" text-anchor="middle">__iter__</text>
<path class="la" d="M250,66 V80" marker-end="url(#d019d)"/>
<rect class="bx" x="175" y="82" width="150" height="30" rx="5"/><text class="s mono" x="250" y="102" text-anchor="middle">__getitem__</text>
<path class="la" d="M250,112 V126" marker-end="url(#d019d)"/>
<rect class="bxw" x="175" y="128" width="150" height="30" rx="5"/><text class="s" x="250" y="148" text-anchor="middle">TypeError</text>
<rect class="bxa" x="330" y="36" width="150" height="30" rx="5"/><text class="s mono" x="405" y="56" text-anchor="middle">__bool__</text>
<path class="la" d="M405,66 V80" marker-end="url(#d019d)"/>
<rect class="bx" x="330" y="82" width="150" height="30" rx="5"/><text class="s mono" x="405" y="102" text-anchor="middle">__len__</text>
<path class="la" d="M405,112 V126" marker-end="url(#d019d)"/>
<rect class="bxo" x="330" y="128" width="150" height="30" rx="5"/><text class="s" x="405" y="148" text-anchor="middle">True</text>
<line class="gr" x1="20" y1="222" x2="480" y2="222"/>
<text class="s" x="20" y="244">The first defined wins: __contains__ beats __iter__ beats __getitem__.</text>
<text class="s" x="20" y="262">bool falls back to __len__, and to True when neither exists.</text>
</svg>
<figcaption>Each column is a fallback chain: one method can serve several built-ins, and the specific one wins.</figcaption>
</figure>

### 5. Value objects: equality, hash, ordering

A value object stands for a value, not an identity, so it needs `__eq__`. Equality brings a contract: if `a == b`, then `hash(a)` must equal `hash(b)`, because a set or dict finds an object by hash first and only then asks `==`. Python enforces the consequence: a class that overrides `__eq__` and does not define `__hash__` gets `__hash__ = None`, so its instances become unhashable. That is why adding a perfectly good `__eq__` can break a set that used to work.

The fix depends on mutability. If the object is immutable, hash exactly the fields that `__eq__` compares (usually `hash((self.x, self.y))`), or set `__hash__ = Parent.__hash__` if the parent's equality is the same. If it is mutable, leave it unhashable and say so with `__hash__ = None`: a hash must never change while the object sits in a set or dict, and a mutated key is lost forever.

Ordering has its own defaults: `__ne__` inverts `__eq__` unless it returns `NotImplemented`, `==` and `!=` fall back to `is` and `is not` when both sides refuse, and there are no implied relations between `<`, `<=`, `>`, `>=`. `functools.total_ordering` fills the missing comparisons from `__eq__` plus one ordering method.

<figure class="dg">
<svg viewBox="0 0 500 330" role="img" aria-label="Two equal Money objects. On the left both hash to 7, so they land in the same set bucket and the set has one element. On the right they hash to 7 and 9, so they land in different buckets and the set has two elements even though the objects are equal.">
<text class="h" x="130" y="102" text-anchor="middle">hash agrees</text>
<text class="h" x="370" y="102" text-anchor="middle">hash disagrees</text>
<rect class="bxa" x="30" y="14" width="180" height="32" rx="5"/><text class="s mono" x="120" y="35" text-anchor="middle">a = Money(250)</text>
<text class="s" x="250" y="35" text-anchor="middle">==</text>
<rect class="bxa" x="290" y="14" width="180" height="32" rx="5"/><text class="s mono" x="380" y="35" text-anchor="middle">b = Money(250)</text>
<text class="s m" x="250" y="66" text-anchor="middle">a == b is True, so hash(a) must equal hash(b)</text>
<line class="gr" x1="250" y1="80" x2="250" y2="228"/>
<rect class="bxo" x="45" y="112" width="75" height="28" rx="5"/><text class="s mono" x="82" y="130" text-anchor="middle">hash 7</text>
<rect class="bxo" x="140" y="112" width="75" height="28" rx="5"/><text class="s mono" x="177" y="130" text-anchor="middle">hash 7</text>
<text class="s m" x="130" y="158" text-anchor="middle">same bucket</text>
<rect class="bx" x="42" y="168" width="32" height="26" rx="3"/>
<rect class="bxo" x="80" y="168" width="32" height="26" rx="3"/><text class="s" x="96" y="185" text-anchor="middle">a b</text>
<rect class="bx" x="118" y="168" width="32" height="26" rx="3"/>
<rect class="bx" x="156" y="168" width="32" height="26" rx="3"/>
<rect class="bx" x="194" y="168" width="32" height="26" rx="3"/>
<text class="s ok" x="130" y="214" text-anchor="middle">set: 1 element</text>
<rect class="bxw" x="285" y="112" width="75" height="28" rx="5"/><text class="s mono" x="322" y="130" text-anchor="middle">hash 7</text>
<rect class="bxw" x="380" y="112" width="75" height="28" rx="5"/><text class="s mono" x="417" y="130" text-anchor="middle">hash 9</text>
<text class="s m" x="370" y="158" text-anchor="middle">two buckets</text>
<rect class="bx" x="282" y="168" width="32" height="26" rx="3"/>
<rect class="bxw" x="320" y="168" width="32" height="26" rx="3"/><text class="s" x="336" y="185" text-anchor="middle">a</text>
<rect class="bx" x="358" y="168" width="32" height="26" rx="3"/>
<rect class="bxw" x="396" y="168" width="32" height="26" rx="3"/><text class="s" x="412" y="185" text-anchor="middle">b</text>
<rect class="bx" x="434" y="168" width="32" height="26" rx="3"/>
<text class="s wa" x="370" y="214" text-anchor="middle">set: 2 elements</text>
<line class="gr" x1="20" y1="236" x2="480" y2="236"/>
<text class="s" x="20" y="258">Rule: a == b implies hash(a) == hash(b).</text>
<text class="s" x="20" y="276">Python enforces it: define __eq__ and __hash__ becomes None.</text>
<text class="s" x="20" y="294">Fix: hash the fields __eq__ compares, only if immutable.</text>
<text class="s wa" x="20" y="316">A mutable key breaks the dict: its hash changes.</text>
</svg>
<figcaption>Hashing is the index into the bucket array; equal objects must land together or the set holds both.</figcaption>
</figure>

## The earning test

After the mechanics, the design question is short. Keep a dunder when the ordinary meaning of the syntax is the ordinary meaning of the object, and when some code you did not write will use it. Otherwise use a named method: `cart.merge(other)` reads better than a `+` whose meaning the reader has to look up.

<figure class="dg">
<svg viewBox="0 0 500 290" role="img" aria-label="A decision flow. Ask whether a reader can predict what the syntax means for this object. If yes, ask whether existing code will use it, such as for, in, len, sorted or with. If yes, implement the dunder and get interop for free. If no, use a named method instead.">
<defs><marker id="d019f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="60" y="14" width="380" height="44" rx="5"/>
<text class="s" x="250" y="32" text-anchor="middle">would a reader predict that this syntax</text>
<text class="s" x="250" y="48" text-anchor="middle">means what my object does?</text>
<path class="la" d="M250,58 V82" marker-end="url(#d019f)"/>
<text class="s wa" x="258" y="76">yes</text>
<rect class="bxw" x="60" y="84" width="380" height="44" rx="5"/>
<text class="s" x="250" y="102" text-anchor="middle">will existing code use it?</text>
<text class="s mono" x="250" y="118" text-anchor="middle">for, in, len, sorted, with, ==</text>
<path class="la" d="M150,128 L135,158" marker-end="url(#d019f)"/>
<text class="s wa" x="118" y="146">no</text>
<path class="la" d="M350,128 L365,158" marker-end="url(#d019f)"/>
<text class="s ok" x="372" y="146">yes</text>
<rect class="bxw" x="20" y="160" width="220" height="56" rx="5"/>
<text class="s" x="130" y="180" text-anchor="middle">use a named method</text>
<text class="s mono" x="130" y="198" text-anchor="middle">cart.merge(other)</text>
<text class="s m" x="130" y="212" text-anchor="middle">no surprise</text>
<rect class="bxo" x="260" y="160" width="220" height="56" rx="5"/>
<text class="s" x="370" y="180" text-anchor="middle">implement the dunder</text>
<text class="s mono" x="370" y="198" text-anchor="middle">for / in / len / sorted</text>
<text class="s m" x="370" y="212" text-anchor="middle">interop for free</text>
<line class="gr" x1="20" y1="244" x2="480" y2="244"/>
<text class="s" x="20" y="266">__repr__ is the one to write always: it is what tracebacks,</text>
<text class="s" x="20" y="284">logs and the debugger show you.</text>
</svg>
<figcaption>Two questions decide most dunders: is the meaning obvious, and does other code already speak the protocol?</figcaption>
</figure>

## Code that runs

A value object (`Money`) and a container (`Cart`) with only the dunders that earn their keep. `Money` is immutable, so it can be hashable and ordered; `Cart` is a thin container, so it gets the sequence protocol and nothing more.

```python
from functools import total_ordering

@total_ordering
class Money:
    __slots__ = ("cents",)
    def __init__(self, cents): self.cents = int(cents)
    def __repr__(self): return f"Money({self.cents})"
    def __eq__(self, other):
        return isinstance(other, Money) and self.cents == other.cents
    def __hash__(self): return hash(self.cents)
    def __lt__(self, other):
        if not isinstance(other, Money): return NotImplemented
        return self.cents < other.cents
    def __add__(self, other):
        if not isinstance(other, Money): return NotImplemented
        return Money(self.cents + other.cents)
    __radd__ = __add__
    def __bool__(self): return self.cents != 0

class Cart:
    def __init__(self, items=()): self._items = list(items)
    def __repr__(self): return f"Cart({self._items!r})"
    def __len__(self): return len(self._items)
    def __iter__(self): return iter(self._items)
    def __getitem__(self, i): return self._items[i]
    def __contains__(self, x): return x in self._items
```

What it gives, run in the interpreter:

```text
>>> m = Money(250) + Money(125); m
Money(375)
>>> m > Money(100), bool(Money(0))
(True, False)
>>> c = Cart([Money(250), Money(125), Money(125)])
>>> c
Cart([Money(250), Money(125), Money(125)])
>>> len(c), list(c), c[1], Money(125) in c
(3, [Money(250), Money(125), Money(125)], Money(125), True)
>>> sum(c, Money(0))
Money(500)
>>> sorted([Money(500), Money(125), Money(250)])
[Money(125), Money(250), Money(500)]
```

Two lines worth noticing. `total_ordering` wrote `__gt__` from `__lt__` and `__eq__`, so `m > Money(100)` works with one ordering method. `sum(c, Money(0))` works because the start value is a `Money`; plain `sum(c)` fails with `unsupported operand type(s) for +: 'int' and 'Money'`, because `0 + Money(125)` calls `int.__add__` (refuses) and then `Money.__radd__(Money(125), 0)`, which the alias rejects since `0` is not a `Money`. If `sum()` support matters, make `__radd__` accept `0` as the identity.

## Pitfalls that cost real time

1. **`__eq__` silently removes hashability.** Defining `__eq__` sets `__hash__` to `None`; `{obj}` then raises `TypeError: unhashable type`. Fix: define `__hash__` over the same fields, or keep the class unhashable on purpose (`__hash__ = None`).
2. **Hashing mutable state.** A key in a set or dict is found by hash first; mutate a hashed field and the entry is unreachable. Hash only what never changes, and prefer frozen objects.
3. **`__getattr__` recursion.** `def __getattr__(self, name): return getattr(self, name)` recurses until `RecursionError`. Raise `AttributeError` for names you do not handle; use `object.__getattribute__(self, ...)` if you must read attributes inside it.
4. **Returning the wrong refusal.** `NotImplemented` lets the other operand try; `NotImplementedError` is an exception, and returning `False` or raising `TypeError` stops the reflected call.
5. **`__exit__` returning a truthy value.** It suppresses the exception, so `with` looks like it succeeded. Return `False` (or nothing) unless suppression is the point.
6. **A `__repr__` that raises or is expensive.** `repr` is called by tracebacks, logs, the debugger, and by every container that prints its elements. Keep it total and cheap. Note that `print([p])` shows each element's `__repr__`, not its `__str__`.
7. **`__iter__` returning a list.** A `for` loop accepts it, but `next(obj)` does not: `__iter__` must return an iterator. If it returns `self`, also define `__next__`, and remember the object is then single-use.
8. **Truthiness of numeric arrays.** NumPy's `__eq__` returns an array, and `bool(array)` raises `ValueError` when the array has more than one element. That is a protocol working as designed (elementwise comparison), not a bug; use `.any()` or `.all()`.
9. **`__iadd__` that mutates when the caller expects a new value.** `x += y` binds whatever `__iadd__` returns; if it mutates and returns `None`, `x` becomes `None`. Return `self`.
10. **Expecting an instance patch to change the protocol.** Special lookup skips the instance `__dict__`; patch the class.
11. **`__init__` returning a value.** It must return `None`; anything else raises `TypeError`. Use `__new__` for immutable types.
12. **Using `__del__` for cleanup.** It is not a destructor guarantee: it may never run, its exceptions are printed and swallowed, and it can resurrect objects. Use `__exit__`, `contextlib.closing`, or an explicit `close()`.

## The single fact

Implement `__repr__` on every class: it is the one representation that tracebacks, logs and the debugger will show. Then add a dunder only when the syntax's ordinary meaning is the object's meaning and the protocol buys callers you did not write: `__len__`, `__iter__`, `__getitem__`, `__contains__` for containers; `__eq__` with a matching `__hash__` (and `total_ordering`) for immutable values; `__enter__`/`__exit__` for resources; `__add__`/`__radd__`/`__iadd__` only when `+` is obvious. Everything else is a named method in disguise.

## Source list

1. Python docs, Data model §3.3 "Special method names" and §3.3.13 "Special method lookup" — https://docs.python.org/3/reference/datamodel.html
2. Python docs, Expressions §6.10.2 "Membership test operations" and §6.7 "Binary arithmetic operations" — https://docs.python.org/3/reference/expressions.html
3. Python docs, `functools.total_ordering` — https://docs.python.org/3/library/functools.html#functools.total_ordering
4. Real Python, "Python's Magic Methods: Leverage Their Power in Your Classes" (2024) — https://realpython.com/python-magic-methods/
5. Real Python, "When Should You Use .__repr__() vs .__str__() in Python?" (2025) — https://realpython.com/python-repr-vs-str/
6. Python Morsels, "Overloading all attribute lookups: __getattribute__ versus __getattr__" (2024) — https://www.pythonmorsels.com/getattr-vs-getattribute/
7. Python Morsels, "Don't call dunder methods" — https://www.pythonmorsels.com/avoid-dunder-methods/
8. Ruff, rule `eq-without-hash` (PLW1641) — https://docs.astral.sh/ruff/rules/eq-without-hash/
9. attrs docs, "Hashing" — https://attrs.org/en/stable/hashing.html
10. Stack Overflow, "Types that define `__eq__` are unhashable?" — https://stackoverflow.com/questions/1608842/types-that-define-eq-are-unhashable

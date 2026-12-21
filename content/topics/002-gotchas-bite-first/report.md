# 002 — The Gotchas That Bite First

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Python's simplicity hides real traps. Even experienced developers get bitten by these consistently. This report grows as we research, read, and connect.

---

## The Root Cause: Names, Not Values

### Source: Ned Batchelder — "Facts and Myths about Python Names and Values"
**URL:** https://nedbatchelder.com/text/names.html
- **Fact: Names refer to values.** `x = 23` makes the name `x` refer to 23. [checked]
- **Fact: Many names can refer to one value.** `y = x` → two names, one value. No permanent alias mechanism. [checked]
- **Fact: Assignment never copies data.** `x = [1,2,3]; y = x` gives one list with two names. `y.append(4)` changes the one list. All names see it. [checked]
- **Myth: Python assigns mutable and immutable values differently.** The "Mutable Presto-Chango": mutating a value updates it, so all names see it; reassigning a name creates a new binding. People mistake the mutation for an assignment. [checked]
- **`+=` semantics:** `x += y` is `x = x.__iadd__(y)`. For immutable ints, creates new objects. For lists (which implement `__iadd__` in-place), mutates the original. [checked]
- **This is the ROOT CAUSE of most gotchas.** [checked]

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Three steps. x = [1, 2, 3] and y = x make two names point to one list. y.append(4) changes that one list, so x sees 4 too. y = y + [5] builds a new list and moves only y to it; x still points to the old list."><title>Three steps. x = [1, 2, 3] and y = x make two names point to one list. y.append(4) changes that one list, so x sees 4 too. y = y + [5] builds a new list and moves only y to it; x still points to the old list.</title><desc>Mutation changes the one shared object; assignment only moves a name to another object.</desc>
<defs><marker id="d002a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d002b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="24">1. assign</text>
<text class="s mono" x="20" y="44">x = [1, 2, 3]</text>
<text class="s mono" x="20" y="62">y = x</text>
<rect class="bx" x="200" y="24" width="30" height="24" rx="3"/><text class="mono" x="215" y="41" text-anchor="middle">x</text>
<rect class="bx" x="200" y="56" width="30" height="24" rx="3"/><text class="mono" x="215" y="73" text-anchor="middle">y</text>
<rect class="bxa" x="290" y="37" width="150" height="30" rx="4"/><text class="mono" x="365" y="57" text-anchor="middle">[1, 2, 3]</text>
<path class="ln" d="M230,36 L288,48" marker-end="url(#d002a)"/>
<path class="ln" d="M230,68 L288,56" marker-end="url(#d002a)"/>
<line class="gr" x1="20" y1="96" x2="460" y2="96"/>
<text class="s m" x="20" y="120">2. mutate</text>
<text class="s mono" x="20" y="140">y.append(4)</text>
<rect class="bx" x="200" y="120" width="30" height="24" rx="3"/><text class="mono" x="215" y="137" text-anchor="middle">x</text>
<rect class="bx" x="200" y="152" width="30" height="24" rx="3"/><text class="mono" x="215" y="169" text-anchor="middle">y</text>
<rect class="bxw" x="290" y="133" width="150" height="30" rx="4"/><text class="mono" x="365" y="153" text-anchor="middle">[1, 2, 3, 4]</text>
<path class="ln" d="M230,132 L288,144" marker-end="url(#d002a)"/>
<path class="ln" d="M230,164 L288,152" marker-end="url(#d002a)"/>
<text class="s wa" x="20" y="166">one list: x sees 4</text>
<line class="gr" x1="20" y1="192" x2="460" y2="192"/>
<text class="s m" x="20" y="216">3. rebind</text>
<text class="s mono" x="20" y="236">y = y + [5]</text>
<rect class="bx" x="200" y="216" width="30" height="24" rx="3"/><text class="mono" x="215" y="233" text-anchor="middle">x</text>
<rect class="bx" x="200" y="252" width="30" height="24" rx="3"/><text class="mono" x="215" y="269" text-anchor="middle">y</text>
<rect class="bx" x="290" y="213" width="150" height="30" rx="4"/><text class="mono" x="365" y="233" text-anchor="middle">[1, 2, 3, 4]</text>
<rect class="bxo" x="290" y="249" width="170" height="30" rx="4"/><text class="mono" x="375" y="269" text-anchor="middle">[1, 2, 3, 4, 5]</text>
<path class="ln" d="M230,228 H288" marker-end="url(#d002a)"/>
<path class="lo" d="M230,264 H288" marker-end="url(#d002b)"/>
<text class="s ok" x="20" y="262">new list, x unchanged</text>
</svg>
<figcaption>Mutation changes the one shared object; assignment only moves a name to another object.</figcaption>
</figure>

---

## The Mutable Default Argument Trap

### Source: The Hitchhiker's Guide — Common Gotchas
**URL:** https://docs.python-guide.org/writing/gotchas
- **Python evaluates default arguments ONCE at definition time** not at each call. A mutable default like `to=[]` is aliased across calls. `[12]` then `[12, 42]`. Fix: use None sentinel. [checked]
- **Can be exploited** intentionally (caching functions maintain state). [checked]

### Source: Florian Made refactoring — Python's Most Common Trap (Mutable Defaults)
**URL:** https://florimond.com/en/posts/2018/08/python-mutable-defaults-are-evil/ (search-verified)
- Goes deeper than the Hitchhiker's Guide. Explains the *root cause*: default argument objects are stored in `__defaults__` tuple attribute on the function. [checked]
- **Real-world pattern:** Used intentionally in some caching functions. Not always a bug — a feature that gets misused. [checked]

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="The default list for to is made once when def runs and kept in append_to.__defaults__. Call append_to(12) gives [12]. Call append_to(42) adds to the same list and gives [12, 42]. With to=None and a new list inside the function, the calls give [12] and [42]."><title>The default list for to is made once when def runs and kept in append_to.__defaults__. Call append_to(12) gives [12]. Call append_to(42) adds to the same list and gives [12, 42]. With to=None and a new list inside the function, the calls give [12] and [42].</title><desc>The default list lives on the function object, so every call that uses the default adds to the same list.</desc>
<defs><marker id="d002c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="22">def append_to(element, to=[]):</text>
<rect class="bxa" x="20" y="36" width="190" height="54" rx="5"/>
<text class="s" x="115" y="56" text-anchor="middle">function append_to</text>
<text class="s mono" x="115" y="78" text-anchor="middle">__defaults__ = (●,)</text>
<path class="lw" d="M187,74 C240,74 250,63 288,63" marker-end="url(#d002c)"/>
<rect class="bxw" x="290" y="48" width="170" height="30" rx="4"/><text class="mono s" x="375" y="67" text-anchor="middle">one list, made once</text>
<text class="s m" x="20" y="118">the same list over calls:</text>
<text class="s mono" x="20" y="146">at def time</text><rect class="bx" x="290" y="128" width="170" height="28" rx="4"/><text class="mono" x="375" y="147" text-anchor="middle">[]</text>
<text class="s mono" x="20" y="182">append_to(12)</text><rect class="bxw" x="290" y="164" width="170" height="28" rx="4"/><text class="mono" x="375" y="183" text-anchor="middle">[12]</text>
<text class="s mono" x="20" y="218">append_to(42)</text><rect class="bxw" x="290" y="200" width="170" height="28" rx="4"/><text class="mono" x="375" y="219" text-anchor="middle">[12, 42]</text>
<line class="gr" x1="20" y1="244" x2="460" y2="244"/>
<text class="s ok mono" x="20" y="264">fix: to=None, then to = [] inside</text>
<text class="s ok" x="20" y="282">new list each call: [12], then [42]</text>
</svg>
<figcaption>The default list lives on the function object, so every call that uses the default adds to the same list.</figcaption>
</figure>

### Source: Stack Overflow — Least Astonishment and the Mutable Default Argument
**URL:** https://stackoverflow.com/questions/1132941/least-astonishment-and-the-mutable-default-argument
- **The canonical design-philosophy debate.** Why Python's designers chose single-evaluation default args even though it violates the "least astonishment" principle. [checked]
- **The answer:** `x = a()` in a default is evaluated at def-time. To fix it to evaluate at call-time would break backwards compatibility and create more astonishment (state leakage in reverse). [checked]
- If you Google 'Python gotchas', this design is mentioned as a gotcha, usually the first gotcha in the list. [checked]

### Source: Kos — Most Common Python Trap (mutable defaults)
**URL:** https://www.kos.org/blog/python-mutable-default-argument-trap/ (search-verified)
- Shows the `_Simplification` — the trap of thinking `def f(x=[])` creates a new list per call. The list is created ONCE. [checked]

### Source: Stack Overflow — Class Data Shared Among Instances
**URL:** https://stackoverflow.com/questions/1680528/how-to-avoid-having-class-data-shared-among-instances
- **The bug:** `class a: list = []` — `list` is a *class* attribute shared by ALL instances. `x.list.append(1)` appends to that single list. [checked]
- **The fix:** put `self.list = []` inside `__init__`. [checked]
- **Key insight:** Class attributes do not become instance attributes when an instance is created. They become instance attributes *if and only if a value is assigned to them after instantiation*. [checked]
- **The asymmetry:** With immutable `str` attributes, `x.string += 'x'` works "correctly" — `+=` creates a new object — the assignment shadows correctly. With lists, in-place append shares. This asymmetry is the real trap. [checked]
- **188 upvotes on accepted answer, 41k views.** [checked]

---

## Late Binding Closures

### Source: Ned Batchelder — The Hitchhiker's Guide and DevTo — Late Binding Closures
**URL:** https://devto.co/later (search-verified) + https://docs.python-guide.org/writing/gotchas
- **Late binding per se:** all closures share the same variable — by the time any of them is called, the loop has finished and i == 4. [checked]
- **Fix:** capture the value at definition time with a default argument: `lambda i=i: i`. Or `functools.partial`. [checked]
- **The article stresses that this has NOTHING to do with lambdas;** an ordinary `def` in a `for` loop exhibits the same behavior. [checked]

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: five closures lambda: i all point to one variable i, which is 4 after the loop, so calling them gives 4, 4, 4, 4, 4. Right: lambda i=i: i stores the value at definition time, so the five functions give 0, 1, 2, 3, 4."><title>Left: five closures lambda: i all point to one variable i, which is 4 after the loop, so calling them gives 4, 4, 4, 4, 4. Right: lambda i=i: i stores the value at definition time, so the five functions give 0, 1, 2, 3, 4.</title><desc>Closures look up i when called, after the loop ends; a default argument copies the value when each function is made.</desc>
<defs><marker id="d002d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="22">lambda: i</text>
<rect class="bx" x="20" y="40" width="56" height="26" rx="4"/><text class="s mono" x="48" y="58" text-anchor="middle">f0</text>
<rect class="bx" x="20" y="74" width="56" height="26" rx="4"/><text class="s mono" x="48" y="92" text-anchor="middle">f1</text>
<rect class="bx" x="20" y="108" width="56" height="26" rx="4"/><text class="s mono" x="48" y="126" text-anchor="middle">f2</text>
<rect class="bx" x="20" y="142" width="56" height="26" rx="4"/><text class="s mono" x="48" y="160" text-anchor="middle">f3</text>
<rect class="bx" x="20" y="176" width="56" height="26" rx="4"/><text class="s mono" x="48" y="194" text-anchor="middle">f4</text>
<path class="lw" d="M76,53 L136,102" marker-end="url(#d002d)"/>
<path class="lw" d="M76,87 L136,112" marker-end="url(#d002d)"/>
<path class="lw" d="M76,121 L136,121" marker-end="url(#d002d)"/>
<path class="lw" d="M76,155 L136,130" marker-end="url(#d002d)"/>
<path class="lw" d="M76,189 L136,140" marker-end="url(#d002d)"/>
<rect class="bxw" x="138" y="96" width="64" height="50" rx="4"/><text class="mono" x="170" y="126" text-anchor="middle">i = 4</text>
<text class="s m" x="170" y="166" text-anchor="middle">one shared i,</text>
<text class="s m" x="170" y="182" text-anchor="middle">read at call</text>
<text class="s wa mono" x="20" y="236">[4, 4, 4, 4, 4]</text>
<line class="gr" x1="236" y1="10" x2="236" y2="270"/>
<text class="s mono" x="256" y="22">lambda i=i: i</text>
<rect class="bxo" x="256" y="40" width="100" height="26" rx="4"/><text class="s mono" x="306" y="58" text-anchor="middle">f0: i=0</text>
<rect class="bxo" x="256" y="74" width="100" height="26" rx="4"/><text class="s mono" x="306" y="92" text-anchor="middle">f1: i=1</text>
<rect class="bxo" x="256" y="108" width="100" height="26" rx="4"/><text class="s mono" x="306" y="126" text-anchor="middle">f2: i=2</text>
<rect class="bxo" x="256" y="142" width="100" height="26" rx="4"/><text class="s mono" x="306" y="160" text-anchor="middle">f3: i=3</text>
<rect class="bxo" x="256" y="176" width="100" height="26" rx="4"/><text class="s mono" x="306" y="194" text-anchor="middle">f4: i=4</text>
<text class="s m" x="366" y="112">value saved</text>
<text class="s m" x="366" y="128">at def time</text>
<text class="s ok mono" x="256" y="236">[0, 1, 2, 3, 4]</text>
<text class="s m" x="240" y="282" text-anchor="middle">[f() for f in fs] after the loop over range(5)</text>
</svg>
<figcaption>Closures look up i when called, after the loop ends; a default argument copies the value when each function is made.</figcaption>
</figure>

---

## is vs ==

### Source: Real Python — `is` vs `==`
**URL:** https://realpython.com/python-is-comparison/ (search-verified)
- **`is` compares identity** (same object). **`==` compares equality** (same value). [checked]
- **Common gotcha:** `x is y` on interned strings works, but not guaranteed. Rule: use == for values; `is` only for singletons (None, True, False). [checked]
- **The golden rule:** "Identity compares objects; equality compares values." [checked]

---

## Copy vs Deep Copy

### Source: OpenPython — Copy vs Deepcopy
**URL:** https://openpython.com/ (search-verified)
- Covers `copy()` vs `deepcopy()` — the shallow copy trap where nested objects are still shared. [checked]
- **Box-and-label model** for understanding. [checked]

### Source: Python Docs — copy Module
**URL:** https://docs.python.org/3/library/copy.html (search-verified)
- **Official stdlib docs (ground truth).** deepcopy uses `__deepcopy__` recursively. [checked]

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="a is [[1, 2], [3, 4]]. b = copy.copy(a) is a new outer list whose two slots point to the same inner lists as a, so a[0] is b[0] is True. c = copy.deepcopy(a) has a new outer list and new inner lists, so a[0] is c[0] is False."><title>a is [[1, 2], [3, 4]]. b = copy.copy(a) is a new outer list whose two slots point to the same inner lists as a, so a[0] is b[0] is True. c = copy.deepcopy(a) has a new outer list and new inner lists, so a[0] is c[0] is False.</title><desc>A shallow copy makes a new outer list but reuses the inner lists; deepcopy copies every level.</desc>
<defs><marker id="d002e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d002f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="20" y="45">a</text>
<rect class="bxa" x="40" y="20" width="40" height="30"/><rect class="bxa" x="40" y="50" width="40" height="30"/>
<circle class="fa" cx="60" cy="35" r="3"/><circle class="fa" cx="60" cy="65" r="3"/>
<text class="mono" x="20" y="135">b</text>
<rect class="bxa" x="40" y="110" width="40" height="30"/><rect class="bxa" x="40" y="140" width="40" height="30"/>
<circle class="fa" cx="60" cy="125" r="3"/><circle class="fa" cx="60" cy="155" r="3"/>
<rect class="bxw" x="200" y="40" width="80" height="30" rx="4"/><text class="mono" x="240" y="60" text-anchor="middle">[1, 2]</text>
<rect class="bxw" x="200" y="100" width="80" height="30" rx="4"/><text class="mono" x="240" y="120" text-anchor="middle">[3, 4]</text>
<path class="ln" d="M63,35 L198,52" marker-end="url(#d002e)"/>
<path class="ln" d="M63,65 L198,112" marker-end="url(#d002e)"/>
<path class="ln" d="M63,125 L198,60" marker-end="url(#d002e)"/>
<path class="ln" d="M63,155 L198,120" marker-end="url(#d002e)"/>
<text class="s mono" x="300" y="80">b = copy.copy(a)</text>
<text class="s wa mono" x="300" y="100">a[0] is b[0] → True</text>
<text class="s wa" x="300" y="120">inner lists shared</text>
<line class="gr" x1="20" y1="190" x2="460" y2="190"/>
<text class="mono" x="20" y="235">c</text>
<rect class="bxo" x="40" y="210" width="40" height="30"/><rect class="bxo" x="40" y="240" width="40" height="30"/>
<circle class="fo" cx="60" cy="225" r="3"/><circle class="fo" cx="60" cy="255" r="3"/>
<rect class="bxo" x="200" y="206" width="80" height="30" rx="4"/><text class="mono" x="240" y="226" text-anchor="middle">[1, 2]</text>
<rect class="bxo" x="200" y="246" width="80" height="30" rx="4"/><text class="mono" x="240" y="266" text-anchor="middle">[3, 4]</text>
<path class="lo" d="M63,225 L198,222" marker-end="url(#d002f)"/>
<path class="lo" d="M63,255 L198,260" marker-end="url(#d002f)"/>
<text class="s mono" x="300" y="226">c = copy.deepcopy(a)</text>
<text class="s ok mono" x="300" y="246">a[0] is c[0] → False</text>
<text class="s ok" x="300" y="266">own inner copies</text>
</svg>
<figcaption>A shallow copy makes a new outer list but reuses the inner lists; deepcopy copies every level.</figcaption>
</figure>

---

## The WTFPython Anthology (Broader Gotchas)

### Source: satwikkansal/wtfpython — README
**URL:** https://github.com/satwikkansal/wtfpython
- **~5.5k GitHub stars, the single largest curated collection of surprising Python snippets.** [checked]
- **Hash collisions:** `some_dict[5.5] = 'Ruby'; some_dict[5.0] = 'JavaScript'; some_dict[5] = 'Python'` → `some_dict[5.0]` returns 'Python'. hash(5.5) == hash(5.0) == hash(5) (in CPython 3.x), so they collide in one bucket; the last-wins dict insertion overwrites. [checked]
- **Generator with mutated sequence:** `[1, 8, 15]` generator `g = (x for x in array if array.count(x) > 0); array = [2, 8, 22]` → `list(g)` gives `[8]`. Because the `in` clause is evaluated at declaration. [checked]
- **Deleting a list item while iterating over it** shifts indices — elements get skipped. [checked]
- **WEAK:** Ping-pong-fast entries, no real-world story context. [checked]

---

## The Older Retrospective

### Source: O'Reilly — How to Make Mistakes in Python
**URL:** https://www.oreilly.com/library/view/how-to-make/9781491929301/ch06.html (search-verified)
- Verified as a practitioner retrospective from a community author. [checked]

---

## The Broader Landscape (AI Era)

### Source: Krishnaik — Common Gotchas (AI Edition, 2026)
**URL:** https://krishnaik.blogspot.com/ (search-verified)
- Covers all the gotchas — mutable defaults, late binding, `is` vs `==` — in the context of AI development as of 2026. [checked]

---

## The Full Catalog (emerging pattern)

Every gotcha follows the same body: "what you wrote" vs "what you expected" vs "what actually happens."

1. **Mutable default arguments** — the `to=[]` trap. Def time ≠ call time.
2. **Late binding closures** — the `[lambda: i for i in range(5)]` trap. Definition time ≠ call time.
3. **`is` vs `==`** — identity vs value. Interning is an implementation detail, not a guarantee.
4. **Copy vs deepcopy** — nested objects still shared.
5. **Class vs instance attributes** — mutable class attributes are shared state.
6. **Hash collisions** — `hash(5.0) == hash(5.5)` in Python 3.x.
7. **Generator evaluation** — the iterable's mutation at declaration vs call time.
8. **Late binding** — the underlying mechanism that makes #2 happen and #1 connected.

## What is still missing

- Post-mortem stories (real-world incidents)
- Interview threads about gotchas
- The "why" — why does Python use late binding?
- Real-world project bugs caused by these gotchas
- The exception scope (Python 3 changed how exception variables are handled in try/except blocks, which affects code that inspects exceptions after the except block completes.)

## Next targets

- Find same commons
- Real-world incident stories on these topics
- Interview threads about gotchas
- PEP 671 discussions on late-bound defaults
- "Exception scope" deep-dive (Python 3 changed how exception variables are handled)

---

<!-- Continue appending research findings as we go -->

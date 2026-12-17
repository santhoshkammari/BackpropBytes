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

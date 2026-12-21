# 034 — map, filter, reduce

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`map`, `filter`, `reduce` are the three pillars of functional programming in Python. `map()` applies a function to every item and returns a **lazy iterator** (a `map` object, not a list). `filter()` keeps elements where the predicate is true — also lazy. `reduce()` folds a sequence into a single value by cumulatively applying a binary function. They are builtins (`map`, `filter`) and a functools member (`reduce`), and each is usually replaced by a list comprehension or a loop for clarity.

---

## Deep reads

### Source 1: Python docs — builtins `map` and `zip`
**URL:** https://docs.python.org/3/library/functions.html

- `map(function, iterable, /, *iterables, strict=False)`: "Return an iterator that applies function to every item of iterable, yielding the results."
- "If additional iterables arguments are passed, function must take that many arguments and is applied to the items from all iterables in parallel."
- "With multiple iterables, the iterator stops when the shortest iterable is exhausted."
- "If strict is True and one of the iterables is exhausted before the others, a ValueError is raised." — added 3.14.
- `zip(*iterables, strict=False)`: "Iterate over several iterables in parallel, producing tuples with an item from each one." `zip()` is lazy — elements won't be processed until iterated.
- "By default, zip() stops when the shortest iterable is exhausted."

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="map with two lists: x is 1, 2, 3 and y is 10, 20. Pairs (1, 10) and (2, 20) give 11 and 22. The third x has no partner, so map stops. With strict=True it raises ValueError instead."><title>map with two lists: x is 1, 2, 3 and y is 10, 20. Pairs (1, 10) and (2, 20) give 11 and 22. The third x has no partner, so map stops. With strict=True it raises ValueError instead.</title><desc>map pairs items by position and stops when the shorter list runs out; strict=True turns that into a ValueError.</desc>
<defs><marker id="d042a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="24">map(lambda x, y: x + y, [1, 2, 3], [10, 20])</text>
<text class="m" x="70" y="64" text-anchor="middle">x</text>
<text class="m" x="70" y="114" text-anchor="middle">y</text>
<text class="m" x="70" y="184" text-anchor="middle">out</text>
<rect class="bx" x="110" y="44" width="60" height="30" rx="4"/>
<text x="140" y="64" text-anchor="middle">1</text>
<rect class="bx" x="200" y="44" width="60" height="30" rx="4"/>
<text x="230" y="64" text-anchor="middle">2</text>
<rect class="bx" x="290" y="44" width="60" height="30" rx="4"/>
<text x="320" y="64" text-anchor="middle">3</text>
<rect class="bx" x="110" y="94" width="60" height="30" rx="4"/>
<text x="140" y="114" text-anchor="middle">10</text>
<rect class="bx" x="200" y="94" width="60" height="30" rx="4"/>
<text x="230" y="114" text-anchor="middle">20</text>
<text class="s m" x="140" y="89" text-anchor="middle">+</text>
<text class="s m" x="230" y="89" text-anchor="middle">+</text>
<rect class="bx dash" x="290" y="94" width="60" height="30" rx="4"/>
<text class="s m" x="320" y="114" text-anchor="middle">none</text>
<path class="ln" d="M140,124 V162" marker-end="url(#d042a)"/>
<rect class="bxo" x="110" y="164" width="60" height="30" rx="4"/>
<text x="140" y="184" text-anchor="middle">11</text>
<path class="ln" d="M230,124 V162" marker-end="url(#d042a)"/>
<rect class="bxo" x="200" y="164" width="60" height="30" rx="4"/>
<text x="230" y="184" text-anchor="middle">22</text>
<text class="s wa" x="320" y="184" text-anchor="middle">stops</text>
<text class="s ok" x="20" y="226">strict=False (default): stop at the shortest</text>
<text class="s wa" x="20" y="248">strict=True (3.14+): raise ValueError</text>
</svg>
<figcaption>map pairs items by position and stops when the shorter list runs out; strict=True turns that into a ValueError.</figcaption>
</figure>

### Source 2: Python docs — `functools` (reduce lives here)
**URL:** https://docs.python.org/3/library/functools.html

- The `functools` module is described as: "higher-order functions: functions that act on or return other functions. In general, any callable object can be treated as a function for the purposes of this module."
- `functools.reduce(function, iterable, /[, initial])`: "Apply function of two arguments cumulatively to the items of iterable, from left to right, so as to reduce the iterable to a single value."
- Example: `reduce(lambda x, y: x+y, [1, 2, 3, 4, 5])` calculates `((((1+2)+3)+4)+5)`.
- `initial` is optional: if present, it is placed before the items and serves as a default when the iterable is empty.
- If `initial` is not given and the iterable contains only one item, the first item is returned.
- Equivalent to: `it = iter(iterable); value = next(it); for element in it: value = function(value, element)`.

<figure class="dg">
<svg viewBox="0 0 500 240" role="img" aria-label="reduce with plus over 1, 2, 3, 4, 5. The value starts at the first item, 1. Then 1+2 is 3, 3+3 is 6, 6+4 is 10, and 10+5 is 15."><title>reduce with plus over 1, 2, 3, 4, 5. The value starts at the first item, 1. Then 1+2 is 3, 3+3 is 6, 6+4 is 10, and 10+5 is 15.</title><desc>reduce carries one value left to right, combining it with each next item: 1, 3, 6, 10, 15.</desc>
<defs><marker id="d042b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d042c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="72">items</text>
<text class="s m" x="20" y="152">value</text>
<rect class="bx" x="100" y="50" width="56" height="34" rx="4"/>
<text x="128" y="72" text-anchor="middle">1</text>
<rect class="bxa" x="100" y="120" width="56" height="50" rx="4"/>
<text class="s m mono" x="128" y="138" text-anchor="middle">start</text>
<text class="l" x="128" y="161" text-anchor="middle">1</text>
<path class="ln" d="M128,84 V118" marker-end="url(#d042b)"/>
<rect class="bx" x="180" y="50" width="56" height="34" rx="4"/>
<text x="208" y="72" text-anchor="middle">2</text>
<rect class="bxa" x="180" y="120" width="56" height="50" rx="4"/>
<text class="s m mono" x="208" y="138" text-anchor="middle">1+2</text>
<text class="l" x="208" y="161" text-anchor="middle">3</text>
<path class="ln" d="M208,84 V118" marker-end="url(#d042b)"/>
<path class="la" d="M156,145 H178" marker-end="url(#d042c)"/>
<rect class="bx" x="260" y="50" width="56" height="34" rx="4"/>
<text x="288" y="72" text-anchor="middle">3</text>
<rect class="bxa" x="260" y="120" width="56" height="50" rx="4"/>
<text class="s m mono" x="288" y="138" text-anchor="middle">3+3</text>
<text class="l" x="288" y="161" text-anchor="middle">6</text>
<path class="ln" d="M288,84 V118" marker-end="url(#d042b)"/>
<path class="la" d="M236,145 H258" marker-end="url(#d042c)"/>
<rect class="bx" x="340" y="50" width="56" height="34" rx="4"/>
<text x="368" y="72" text-anchor="middle">4</text>
<rect class="bxa" x="340" y="120" width="56" height="50" rx="4"/>
<text class="s m mono" x="368" y="138" text-anchor="middle">6+4</text>
<text class="l" x="368" y="161" text-anchor="middle">10</text>
<path class="ln" d="M368,84 V118" marker-end="url(#d042b)"/>
<path class="la" d="M316,145 H338" marker-end="url(#d042c)"/>
<rect class="bx" x="420" y="50" width="56" height="34" rx="4"/>
<text x="448" y="72" text-anchor="middle">5</text>
<rect class="bxo" x="420" y="120" width="56" height="50" rx="4"/>
<text class="s m mono" x="448" y="138" text-anchor="middle">10+5</text>
<text class="l" x="448" y="161" text-anchor="middle">15</text>
<path class="ln" d="M448,84 V118" marker-end="url(#d042b)"/>
<path class="la" d="M396,145 H418" marker-end="url(#d042c)"/>
<text class="s mono" x="250" y="202" text-anchor="middle">((((1+2)+3)+4)+5) = 15</text>
<text class="s m" x="250" y="226" text-anchor="middle">with initial: it is the start value instead</text>
</svg>
<figcaption>reduce carries one value left to right, combining it with each next item: 1, 3, 6, 10, 15.</figcaption>
</figure>

### Source 3: freeCodeCamp — reduce in 10 minutes
**URL:** https://www.freecodecamp.org/news/learn-reduce-in-10-minutes/

- Reduce is called "fold, accumulate, aggregate, compress" — the core idea is "breaking a structure down into a single value."
- "[1,2,3,4,5] → 15 by adding them all up."
- **The Big Three:** map, filter, reduce. "map and filter can only return arrays, but we need a number!"
- The reducer takes two parameters: the accumulated value and the current element. Initial value is optional — `[1,2,3].reduce(add)` works but for non-numeric values a broken result occurs ("use an initial value").

### Source 4: GeeksforGeeks — `map()` function in Python
**URL:** https://www.geeksforgeeks.org/python/python-map-function/

- "map() function in Python applies a function to every element of one or more iterables and returns a map object (iterator) containing the transformed results."
- **Key claim:** "map() returns a lazy iterator, which means values are generated only when needed. Once a map object is consumed, it cannot be reused without creating a new one." This is the critical semantic fact.
- Syntax: `map(function, iterable,...)` — multiple iterables allowed if the function accepts multiple arguments.
- `map(int, s)` converts `['1','2','3','4']` → ints. `map(lambda x: x**2, a)` → squares.
- `tuple(map(...))` and `list(map(...))` materialize the iterator.

### Source 5: learnpython.org — Map, Filter, and Reduce
**URL:** https://www.learnpython.org/Map,_Filter,_Reduce

- "Map, Filter, and Reduce are paradigms of functional programming. They allow the programmer to write simpler, shorter code, without necessarily needing to bother about intricacies like loops and branching."
- `map(func, *iterables)`: "In Python 3, however, the function returns a map object which is a generator object. To get the result as a list, the built-in list() function can be called on the map object."
- The number of iterables must match the number of arguments of func. If lengths differ, map stops at the shortest.
- `filter(func, iterable)`: "requires the function to return boolean values (true or false)" — one iterable only.
- `reduce(func, iterable[, initial])`: "reduces iterable into a single value. func requires two arguments."

## The lazy iterator fact

`map()` and `filter()` return **generators**. `map_obj` can be iterated once and only once. `list(map_obj)` materializes it. `list(map_obj2)` — if `map_obj` is the same object, you get `[]`. This is the most important distinction from a list comprehension.

<figure class="dg">
<svg viewBox="0 0 480 245" role="img" aria-label="A lazy chain: list(m) asks map for an item, map asks filter, filter asks the list 1, 2, 3, 4. Filter keeps 2 and 4, map squares them to 4 and 16, and list builds [4, 16]. Calling list(m) a second time gives an empty list because m is used up."><title>A lazy chain: list(m) asks map for an item, map asks filter, filter asks the list 1, 2, 3, 4. Filter keeps 2 and 4, map squares them to 4 and 16, and list builds [4, 16]. Calling list(m) a second time gives an empty list because m is used up.</title><desc>Nothing runs until list() pulls items one by one through filter and map; after one full pass the map object is empty.</desc>
<defs><marker id="d042d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d042e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="24">m = map(sq, filter(even, [1, 2, 3, 4]))</text>
<rect class="bx" x="20" y="44" width="100" height="40" rx="5"/>
<text x="70" y="69" text-anchor="middle">1 2 3 4</text>
<rect class="bxa" x="150" y="44" width="90" height="40" rx="5"/>
<text x="195" y="69" text-anchor="middle">filter</text>
<rect class="bxa" x="270" y="44" width="80" height="40" rx="5"/>
<text x="310" y="69" text-anchor="middle">map</text>
<rect class="bxo" x="380" y="44" width="90" height="40" rx="5"/>
<text x="425" y="69" text-anchor="middle">list(m)</text>
<path class="la" d="M120,56 H148" marker-end="url(#d042e)"/>
<path class="la" d="M240,56 H268" marker-end="url(#d042e)"/>
<path class="la" d="M350,56 H378" marker-end="url(#d042e)"/>
<path class="ln dash" d="M380,74 H352" marker-end="url(#d042d)"/>
<path class="ln dash" d="M270,74 H242" marker-end="url(#d042d)"/>
<path class="ln dash" d="M150,74 H122" marker-end="url(#d042d)"/>
<text class="s m" x="70" y="104" text-anchor="middle">source</text>
<text class="s" x="195" y="104" text-anchor="middle">keeps 2, 4</text>
<text class="s" x="310" y="104" text-anchor="middle">4, 16</text>
<text class="s ok" x="425" y="104" text-anchor="middle">[4, 16]</text>
<text class="s m" x="20" y="130">dashed: next() asks for one item</text>
<text class="s m" x="20" y="148">solid: one item comes back</text>
<text class="h" x="20" y="184">Call list(m) again:</text>
<rect class="bxw" x="20" y="198" width="90" height="34" rx="5"/>
<text x="65" y="220" text-anchor="middle">list(m)</text>
<path class="ln" d="M110,215 H148" marker-end="url(#d042d)"/>
<rect class="bxw" x="150" y="198" width="60" height="34" rx="5"/>
<text x="180" y="220" text-anchor="middle">[]</text>
<text class="s wa" x="226" y="220">m is used up: no items left</text>
</svg>
<figcaption>Nothing runs until list() pulls items one by one through filter and map; after one full pass the map object is empty.</figcaption>
</figure>

## Source list

1. `docs-builtins.md` — `map`, `zip` from CPython docs: `strict` param in 3.14, parallel application
2. `docs-functools.md` — `functools.reduce`: accumulated value, initial value, loop equivalent
3. `freecodecamp-reduce.md` — reduce = fold. The "Big Three". Initial value semantics
4. `geeksforgeeks-map.md` — lazy iterator: map object consumed once
5. `learnpython.md` — Map/Filter/Reduce paradigms, filter predicate requirement, generator semantics

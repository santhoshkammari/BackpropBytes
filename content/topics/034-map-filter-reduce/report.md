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

### Source 2: Python docs — `functools` (reduce lives here)
**URL:** https://docs.python.org/3/library/functools.html

- The `functools` module is described as: "higher-order functions: functions that act on or return other functions. In general, any callable object can be treated as a function for the purposes of this module."
- `functools.reduce(function, iterable, /[, initial])`: "Apply function of two arguments cumulatively to the items of iterable, from left to right, so as to reduce the iterable to a single value."
- Example: `reduce(lambda x, y: x+y, [1, 2, 3, 4, 5])` calculates `((((1+2)+3)+4)+5)`.
- `initial` is optional: if present, it is placed before the items and serves as a default when the iterable is empty.
- If `initial` is not given and the iterable contains only one item, the first item is returned.
- Equivalent to: `it = iter(iterable); value = next(it); for element in it: value = function(value, element)`.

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

## Source list

1. `docs-builtins.md` — `map`, `zip` from CPython docs: `strict` param in 3.14, parallel application
2. `docs-functools.md` — `functools.reduce`: accumulated value, initial value, loop equivalent
3. `freecodecamp-reduce.md` — reduce = fold. The "Big Three". Initial value semantics
4. `geeksforgeeks-map.md` — lazy iterator: map object consumed once
5. `learnpython.md` — Map/Filter/Reduce paradigms, filter predicate requirement, generator semantics

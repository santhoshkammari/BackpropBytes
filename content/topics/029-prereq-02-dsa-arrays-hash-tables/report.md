# 029 — Prereq: 02 DSA Arrays, Hash Tables

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Arrays are the flat, cache-friendly storage you index directly; hash tables are the associative structure you solve with a modulus. Python's `list` is a dynamic array (C array of pointers, growth 0→4→8→16→24) and Python's `dict` is an open-addressed hash table whose load factor is kept under 2/3. A hash map turns O(n) searches into O(1) lookups — the single most common acceleration in both data structures and interviews.

---

## Deep reads

### Source 1: Adrian Mejia — Big-O cheat sheet, arrays and HashMaps
**URL:** https://adrianmejia.com/data-structures-time-complexity-for-beginners-arrays-hashmaps-linked-lists-stacks-queues-tutorial

- Array basics: access is O(1) (direct index), search is O(n) (linear scan), insert at tail is O(1) (`push`), insert at head is O(n) (`unshift`, shifts all elements), delete is O(n) in the worst case.
- HashMaps: use a hash function to map keys to array indices. The purpose is to reduce search/time from O(n) to O(1).
- A hash function should ideally be "perfect" (unique index per key). In practice collisions are unavoidable; Python heals them via linear/random probing and rehashing.
- Collision resolution: separate chaining (linked list per bucket) or open addressing (probe next slot).
- Load factor = items / bucket size. Python triggers rehash (double capacity) when load factor > 0.75. Rehash costs O(n) but is amortized; amortized insertion/lookup is O(1).
- Key example: word-count with an array of two parallel arrays is O(n²); with a HashMap it is O(n).
- Sets implemented on a HashMap: add/has/delete are amortized O(1) because keys are unique.
- Insert/lookup worst case is O(n) when all keys collide, and this is the case Big-O guards against.

### Source 2: freeCodeCamp — Big O Notation (why it matters and why it doesn't)
**URL:** https://www.freecodecamp.org/news/big-o-notation-why-it-matters-and-why-it-doesnt-1674cfa8a23c/

- Big O describes the limiting behavior (asymptotic complexity) as input size `n`. Formal definition: `f(n)` is `O(g(n))` iff ∃ constants c, N₀ such that `f(N) ≤ c·g(N)` ∀ N > N₀.
- Growth ranking: O(1) < O(log n) < O(√n) < O(n) < O(n log n) < O(n²) < O(n³) < O(2ⁿ) < O(n!).
- **Why Big O doesn't matter:** quick sort's worst case O(n²) beats merge sort's O(n log n) in practice — constant factors, cache behavior, and input distribution decide practical speed. Overgrown worst-case analysis can be misleading.
- Space complexity works the same way: insertion sort's space is O(1); bucket sort's is O(n) but reduces time to O(n).

### Source 3: freeCodeCamp — LeetCode DSA Concepts Handbook
**URL:** https://www.freecodecamp.org/news/leetcode-dsa-concepts-handbook/

- **Arrays:** "Dynamic arrays are, well, dynamic. They're flexible and can change their size during execution. Python's `list` type is a dynamic array." Accessing an element is O(1) because you have random access. Inserting or deleting is O(n) because you have to shift elements — amortized analysis reduces insert/delete at the end to O(1). Space is O(n).
- **Hash tables:** A hash table maps keys to values, implementing an associative array. Python's `dict` is one example. Two ingredients: an array of "buckets", and a hash function to map data to a specific index.
- **Collision resolution:** linear probing (probe through the array until finding an empty bucket) and chaining (chaining multiple elements as linked lists).
- Hash-table average: O(1) search/insert/delete, space O(n).
- **The simplification guard:** the handbook glosses over `hash()` usage, "The hash function in this case is the modulo (%) operation" — a simplification. CPython actually uses open addressing with perturbation probing, NOT chaining.

### Source 4: LevelUp — arrays and hashing patterns for LeetCode
**URL:** https://levelup.gitconnected.com/python-unleashed-cracking-the-leetcode-100-arrays-and-hashing-a187def7f66

- The goal of a hash function is to distribute keys uniformly.
- Hashing patterns for LeetCode:
  1. Count frequencies (dicts/Counter for Top K)
  2. Grouping based on a property (anagrams share same character counts)
  3. Prefix sums (Subarray Sum Equals K)
  4. Cumulative properties (Product of Array Except Self)
  5. Set operations (union, intersection, difference)
  6. Pairs with a given sum or difference (Two Sum)
  7. Tracking indices or positions (First Unique Character in a String)
- **Two Sum** (LeetCode 1): store number and index in a dict, check `target - num` — O(n) time, O(n) space.

## The plateau

Arrays give O(1) direct access but O(n) shifting. Hash tables give O(1) lookups but O(n) worst case on collision. Python's `list` at the C level carries the array cost (append amortized O(1) via growth), and `dict` carries the hash-table cost (open-addressed probing, 2/3 load factor).

The choice is the choice between **position** (index) and **identity** (hash). Index is deterministic; hash is probabilistic. If you need order and fast reads, use an array. If you need membership and fast lookups, use a hash table.

## Source list

1. `adrianmejia-arrays-hashmaps-dsa.md` — Big-O cheat sheet: arrays O(1) access, HashMaps O(1) lookup, load factor 0.75
2. `freecodecamp-big-o-notation.md` — Formal Big-O definition, growth ranking, "why it doesn't matter" caveat
3. `freecodecamp-dsa-concepts-handbook.md` — Handbook: arrays/dynamic arrays, hash tables O(1), linear probing vs chaining
4. `levelup-python-unleashed-arrays-hashing.md` — LeetCode Hashing patterns: Two Sum, frequency counting, groupings

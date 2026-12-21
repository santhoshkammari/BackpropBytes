# 029 — Prereq: 02 DSA Arrays, Hash Tables

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Arrays are the flat, cache-friendly storage you index directly; hash tables are the associative structure you solve with a modulus. Python's `list` is a dynamic array (C array of pointers, growth 0→4→8→16→24) and Python's `dict` is an open-addressed hash table whose load factor is kept under 2/3. A hash map turns O(n) searches into O(1) lookups — the single most common acceleration in both data structures and interviews.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Chart of a Python list's capacity as items are appended one by one: capacity steps 0, 4, 8, 16, 24 while the length grows by one each time. The gap between the steps and the length line is spare room."><title>Chart of a Python list's capacity as items are appended one by one: capacity steps 0, 4, 8, 16, 24 while the length grows by one each time. The gap between the steps and the length line is spare room.</title><desc>Capacity grows in jumps (0→4→8→16→24), so most appends land in a free slot without copying: amortized O(1).</desc>
<text class="h" x="18" y="22">list capacity as you append</text>
<line class="gr" x1="70.0" y1="230.0" x2="442.0" y2="230.0"/><text class="s m" x="62.0" y="234.0" text-anchor="end">0</text>
<line class="gr" x1="70.0" y1="174.0" x2="442.0" y2="174.0"/><text class="s m" x="62.0" y="178.0" text-anchor="end">8</text>
<line class="gr" x1="70.0" y1="118.0" x2="442.0" y2="118.0"/><text class="s m" x="62.0" y="122.0" text-anchor="end">16</text>
<line class="gr" x1="70.0" y1="62.0" x2="442.0" y2="62.0"/><text class="s m" x="62.0" y="66.0" text-anchor="end">24</text>
<text class="s m" x="70.0" y="248.0" text-anchor="middle">0</text>
<text class="s m" x="132.0" y="248.0" text-anchor="middle">4</text>
<text class="s m" x="194.0" y="248.0" text-anchor="middle">8</text>
<text class="s m" x="318.0" y="248.0" text-anchor="middle">16</text>
<text class="s m" x="442.0" y="248.0" text-anchor="middle">24</text>
<path class="ln dash" d="M70.0,230.0 L442.0,62.0"/>
<path class="la" d="M70.0,230.0 V202.0 H132.0 V174.0 H194.0 V118.0 H318.0 V62.0 H442.0"/>
<text class="s ac" x="101.0" y="196.0" text-anchor="middle">4</text>
<text class="s ac" x="163.0" y="168.0" text-anchor="middle">8</text>
<text class="s ac" x="256.0" y="112.0" text-anchor="middle">16</text>
<text class="s ac" x="380.0" y="56.0" text-anchor="middle">24</text>
<text class="s m" x="256.0" y="270" text-anchor="middle">items appended (len)</text>
<text class="s m" x="18" y="46">slots</text>
<path class="la" d="M300,170 H324"/><text class="s" x="332" y="174">capacity</text>
<path class="ln dash" d="M300,192 H324"/><text class="s" x="332" y="196">len</text>
</svg>
<figcaption>Capacity grows in jumps (0→4→8→16→24), so most appends land in a free slot without copying: amortized O(1).</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 344" role="img" aria-label="Keys 3, 11 and 5 go into 8 slots by key mod 8, so 3 and 11 both want slot 3. Chaining keeps a linked list in slot 3 holding 3 then 11. Open addressing finds slot 3 taken and puts 11 in the next free slot, 4. A CPython dict uses open addressing and stays at most two thirds full."><title>Keys 3, 11 and 5 go into 8 slots by key mod 8, so 3 and 11 both want slot 3. Chaining keeps a linked list in slot 3 holding 3 then 11. Open addressing finds slot 3 taken and puts 11 in the next free slot, 4. A CPython dict uses open addressing and stays at most two thirds full.</title><desc>A collision either grows a list in the bucket (chaining) or moves the key to another free slot (open addressing).</desc>
<defs><marker id="d037a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d037b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="18" y="22">Keys 3, 11, 5 into 8 slots</text>
<text class="s mono m" x="18" y="42">slot = key % 8 → 3, 3, 5</text>
<text class="h" x="18" y="70">Chaining</text>
<text class="h" x="262" y="70">Open addressing</text>
<text class="s m" x="36" y="101" text-anchor="end">0</text><rect class="bx" x="44" y="84" width="40" height="24"/>
<text class="s m" x="282" y="101" text-anchor="end">0</text>
<rect class="bx" x="290" y="84" width="60" height="24"/>
<text class="s m" x="36" y="125" text-anchor="end">1</text><rect class="bx" x="44" y="108" width="40" height="24"/>
<text class="s m" x="282" y="125" text-anchor="end">1</text>
<rect class="bx" x="290" y="108" width="60" height="24"/>
<text class="s m" x="36" y="149" text-anchor="end">2</text><rect class="bx" x="44" y="132" width="40" height="24"/>
<text class="s m" x="282" y="149" text-anchor="end">2</text>
<rect class="bx" x="290" y="132" width="60" height="24"/>
<text class="s m" x="36" y="173" text-anchor="end">3</text><rect class="bx" x="44" y="156" width="40" height="24"/>
<text class="s m" x="282" y="173" text-anchor="end">3</text>
<rect class="bxa" x="290" y="156" width="60" height="24"/><text class="mono" x="320" y="173" text-anchor="middle">3</text>
<text class="s m" x="36" y="197" text-anchor="end">4</text><rect class="bx" x="44" y="180" width="40" height="24"/>
<text class="s m" x="282" y="197" text-anchor="end">4</text>
<rect class="bxw" x="290" y="180" width="60" height="24"/><text class="mono" x="320" y="197" text-anchor="middle">11</text>
<text class="s m" x="36" y="221" text-anchor="end">5</text><rect class="bx" x="44" y="204" width="40" height="24"/>
<text class="s m" x="282" y="221" text-anchor="end">5</text>
<rect class="bxa" x="290" y="204" width="60" height="24"/><text class="mono" x="320" y="221" text-anchor="middle">5</text>
<text class="s m" x="36" y="245" text-anchor="end">6</text><rect class="bx" x="44" y="228" width="40" height="24"/>
<text class="s m" x="282" y="245" text-anchor="end">6</text>
<rect class="bx" x="290" y="228" width="60" height="24"/>
<text class="s m" x="36" y="269" text-anchor="end">7</text><rect class="bx" x="44" y="252" width="40" height="24"/>
<text class="s m" x="282" y="269" text-anchor="end">7</text>
<rect class="bx" x="290" y="252" width="60" height="24"/>
<path class="ln" d="M84,168 H108" marker-end="url(#d037a)"/><rect class="bxa" x="110" y="156" width="40" height="24"/><text class="mono" x="130" y="173" text-anchor="middle">3</text>
<path class="ln" d="M150,168 H174" marker-end="url(#d037a)"/><rect class="bxw" x="176" y="156" width="44" height="24"/><text class="mono" x="198" y="173" text-anchor="middle">11</text>
<path class="ln" d="M84,216 H108" marker-end="url(#d037a)"/><rect class="bxa" x="110" y="204" width="40" height="24"/><text class="mono" x="130" y="221" text-anchor="middle">5</text>
<text class="s m" x="110" y="146">linked list</text>
<path class="lw" d="M350,168 C372,168 372,192 352,192" marker-end="url(#d037b)"/>
<text class="s wa" x="376" y="174">3 taken</text><text class="s wa" x="376" y="192">→ next slot</text>
<line class="gr" x1="240" y1="56" x2="240" y2="280"/>
<line class="gr" x1="18" y1="290" x2="462" y2="290"/>
<text class="s ac" x="18" y="312">CPython dict: open addressing, at most 2/3 full</text>
<text class="s m" x="18" y="332">8 slots hold at most 5 keys, then it grows</text>
</svg>
<figcaption>A collision either grows a list in the bucket (chaining) or moves the key to another free slot (open addressing).</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two Sum on nums 2, 7, 11, 15 with target 9. Step i = 0: num 2 needs 7, seen is empty, so store 2 at index 0. Step i = 1: num 7 needs 2, which is in seen at index 0, so the answer is [0, 1]."><title>Two Sum on nums 2, 7, 11, 15 with target 9. Step i = 0: num 2 needs 7, seen is empty, so store 2 at index 0. Step i = 1: num 7 needs 2, which is in seen at index 0, so the answer is [0, 1].</title><desc>Each number asks the dict for its partner before storing itself, so one pass finds the pair.</desc>
<text class="h" x="18" y="24">Two Sum: target = 9</text>
<text class="s mono" x="18" y="66">nums</text><text class="s m" x="18" y="96">index</text>
<rect class="bxa" x="150" y="44" width="52" height="34"/><text class="mono" x="176" y="66" text-anchor="middle">2</text><text class="s m" x="176" y="96" text-anchor="middle">0</text>
<rect class="bxa" x="202" y="44" width="52" height="34"/><text class="mono" x="228" y="66" text-anchor="middle">7</text><text class="s m" x="228" y="96" text-anchor="middle">1</text>
<rect class="bx" x="254" y="44" width="52" height="34"/><text class="mono" x="280" y="66" text-anchor="middle">11</text><text class="s m" x="280" y="96" text-anchor="middle">2</text>
<rect class="bx" x="306" y="44" width="52" height="34"/><text class="mono" x="332" y="66" text-anchor="middle">15</text><text class="s m" x="332" y="96" text-anchor="middle">3</text>
<rect class="bx" x="18" y="112" width="444" height="56" rx="5"/>
<text class="s mono" x="30" y="134">i=0, num=2, need 9−2=7</text>
<text class="s mono" x="30" y="156">seen={}: 7 missing → seen[2]=0</text>
<rect class="bxo" x="18" y="180" width="444" height="56" rx="5"/>
<text class="s mono" x="30" y="202">i=1, num=7, need 9−7=2</text>
<text class="s mono ok" x="30" y="224">seen={2: 0}: 2 found → [0, 1]</text>
<text class="s m" x="18" y="260">one pass: O(n) time, O(n) space</text>
</svg>
<figcaption>Each number asks the dict for its partner before storing itself, so one pass finds the pair.</figcaption>
</figure>

## The plateau

Arrays give O(1) direct access but O(n) shifting. Hash tables give O(1) lookups but O(n) worst case on collision. Python's `list` at the C level carries the array cost (append amortized O(1) via growth), and `dict` carries the hash-table cost (open-addressed probing, 2/3 load factor).

The choice is the choice between **position** (index) and **identity** (hash). Index is deterministic; hash is probabilistic. If you need order and fast reads, use an array. If you need membership and fast lookups, use a hash table.

## Source list

1. `adrianmejia-arrays-hashmaps-dsa.md` — Big-O cheat sheet: arrays O(1) access, HashMaps O(1) lookup, load factor 0.75
2. `freecodecamp-big-o-notation.md` — Formal Big-O definition, growth ranking, "why it doesn't matter" caveat
3. `freecodecamp-dsa-concepts-handbook.md` — Handbook: arrays/dynamic arrays, hash tables O(1), linear probing vs chaining
4. `levelup-python-unleashed-arrays-hashing.md` — LeetCode Hashing patterns: Two Sum, frequency counting, groupings

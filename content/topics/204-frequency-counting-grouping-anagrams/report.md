# 204 — Frequency counting and grouping with hash maps (anagrams)

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Frequency counting** and **grouping by key** are the two highest-leverage hash-map patterns in DSA, and they are the *same move seen from two angles*: **one pass to build a map, then query the map.**
- **Frequency counting** builds `element → count`. It turns "how often does each thing happen?" and its derivatives (mode, top-K, first-unique, valid-anagram) from an O(n²) nested scan into an O(n) count-then-query.
- **Grouping by key** builds `signature → [elements]`. It turns "put these items in the same bucket if they share a property" into a one-pass hash map where the *property* is encoded as a **key (signature)**.

Conceptually, a frequency counter *is* a **multiset**: "a modification of the concept of a set that, unlike a set, allows for multiple instances for each of its elements. The number of instances given for each element is called the **multiplicity**." Formally "an ordered pair (U, m) where U is the underlying set, and m is a function from U to the nonnegative integers. The value m(x) for an element x is called the multiplicity of x." A frequency map `freq` is exactly that function m, with U = the distinct elements (the support) and m(x) = the count. The "multinumber" (Knuth) — "a function f(x) from a multiset to the natural numbers, giving the multiplicity of element x" — *is* the frequency function. So the item's two patterns are: **building a multiset** (frequency counting) and **partitioning a multiset by a key** (grouping).

## Pattern 1: Frequency counting — count, then query

The idiom is one pass to build the count map, then a second pass (or a separate query) to read it:
```python
freq = {}
for x in things:
    freq[x] = freq.get(x, 0) + 1   # element -> count (a multiset / multinumber)
```
Everything else is *reading the counts*. The canonical derived queries:

**Valid Anagram** (two strings, same multiset of letters?). Count the letters of the first string, then *decrement* as you walk the second: if a letter runs out (`char not in count`), they're not anagrams. Deleting zeroed entries keeps the map tight and the final `len(count) == 0` check means "every letter exactly cancelled out."
```python
def isAnagram(s, t):
    if len(s) != len(t):
        return False
    count = {}
    for char in s:
        count[char] = count.get(char, 0) + 1
    for char in t:
        if char not in count:
            return False
        count[char] -= 1
        if count[char] == 0:
            del count[char]
    return len(count) == 0
```
This is the multiset equality test: two strings are anagrams iff their *multisets of characters* are equal.

**First Unique Character** (two-pass: count, then scan for the first count-1).
```python
def firstUniqChar(s):
    freq = {}
    for char in s:
        freq[char] = freq.get(char, 0) + 1
    for i, char in enumerate(s):
        if freq[char] == 1:
            return i
    return -1
```

**Top K Frequent Elements** (the frequency map *plus* the **bucket-by-frequency** trick). "Build a frequency map, extract K highest. Optimal: **bucket sort by frequency** for O(n)." The trick: use the *count* as an array index. `bucket = [[] for _ in range(len(nums) + 1)]`; `bucket[freq].append(num)`; then walk the buckets from the highest index down, collecting until you have k. The counts become *positions* in an array, so you never need a comparison sort.
```python
def topKFrequent(nums, k):
    freq_map = {}
    for num in nums:
        freq_map[num] = freq_map.get(num, 0) + 1
    bucket = [[] for _ in range(len(nums) + 1)]
    for num, freq in freq_map.items():
        bucket[freq].append(num)
    result = []
    for i in range(len(bucket) - 1, 0, -1):   # high frequency first
        for num in bucket[i]:
            result.append(num)
            if len(result) == k:
                return result
    return result
```
The **bucket-sort-by-frequency** is itself a frequency-counting application: the *frequency* is now the thing being "counted/positioned," and we bucket by it.

### Why a hash map and not a raw array? — the bounded-keyspace insight
"Hash maps transform problems that might require O(n²) nested comparisons into O(n) single-pass solutions." But: "For problems with a **bounded key space** (like 26 lowercase letters), a **fixed-size array can be more efficient**." This is exactly the **Counting-sort** insight: when the key range k is small, you can index *directly* by the key (`count = [0]*(k+1); count[j] = count[j]+1`), skipping hashing entirely. Counting sort "uses **key values as indexes into an array** and the Ω(n log n) lower bound for comparison sorting will not apply," running in O(n + k). So the decision is:
- **Bounded, small key space** (0–9 digits, 26 letters, small range of integers) → **fixed-size array** (faster, less memory, no collisions, no rehashing). A character counter is `int[26]`, not a dict.
- **Unbounded / large / non-numeric key space** (arbitrary strings, hashes, arbitrary objects) → **hash map** (O(1) average).

The *pattern* is identical; only the *indexing mechanism* changes.

## Pattern 2: Grouping by key — signature → bucket

"Hash maps naturally group elements by a computed key." The idiom: pick a **signature function** `sig(x)` such that *elements that should land in the same group produce the same signature*, then
```python
groups = {}
for x in things:
    key = sig(x)
    groups.setdefault(key, []).append(x)
return list(groups.values())
```
The whole problem reduces to "what is the right signature?"

**Group Anagrams.** An anagram is a *rearrangement of the same letters* — i.e., the *same multiset of letters*. So the anagram class is a multiset, and there are **two canonical signatures** that both identify the same multiset:
- **Sorted string** (canonical ordering): `''.join(sorted(s))`. "All anagrams share the same sorted form."
- **Char-count tuple** (the multiset's *multinumber* directly): a 26-tuple of letter counts. "Alternatively, use a tuple of character counts."
Both are keys in the same `groups` dict — the two signatures are *equivalent encodings* of the same multiset, so they group the same anagrams together:
```python
def groupAnagrams(strs):
    groups = {}
    for s in strs:
        key = ''.join(sorted(s))            # signature 1: canonical order
        groups.setdefault(key, []).append(s)
    return list(groups.values())

def groupAnagramsCount(strs):
    groups = {}
    for s in strs:
        count = [0] * 26                     # signature 2: the multinumber
        for c in s:
            count[ord(c) - ord('a')] += 1
        key = tuple(count)
        groups.setdefault(key, []).append(s)
    return list(groups.values())
```
- `sorted(s)` costs O(|s| log |s|) but is simple and general (any character alphabet).
- The char-count tuple costs O(|s|) and is the *direct* multiset encoding (the multinumber) — it's the O(|s|)-version and the one that pairs with the bounded-keyspace array idea. For lowercase letters it's a fixed 26-length count — a *bounded-keyspace* signature.

The **anagram connection** (the item's parenthetical): an anagram class = a multiset of characters, and the two signatures (sorted string, char-count tuple) are two *ways to name the same multiset*. "The multiset of prime factors" is the same kind of object — `{2,2,2,3,5}` is the frequency map {2:3, 3:1, 5:1}; an anagram class is a frequency map of letters.

**Isomorphic Strings.** "Map characters **bidirectionally** between two strings. Check consistency with **two** hash maps." The two maps (`s_to_t` and `t_to_s`) enforce that the mapping is consistent *in both directions* (a bijection on the used letters):
```python
def isIsomorphic(s, t):
    if len(s) != len(t):
        return False
    s_to_t = {}
    t_to_s = {}
    for cs, ct in zip(s, t):
        if cs in s_to_t and s_to_t[cs] != ct:   # s->t inconsistent
            return False
        if ct in t_to_s and t_to_s[ct] != cs:   # t->s inconsistent
            return False
        s_to_t[cs] = ct
        t_to_s[ct] = cs
    return True
```
The *bidirectional* check is what makes it a grouping/consistency problem: one-way mapping allows "aabb → abcd" to pass (a→a, a→b contradiction hidden); the second map catches it.

## Common pitfalls (the things that bite)

1. **Hash collisions / worst case.** "Assume O(1) in interviews unless asked. If pressed, mention chaining or open addressing." Worst case is O(n) "if all keys hash to the same bucket." The O(1) is *average*.
2. **Mutable keys.** "In Python, convert lists to tuples for dict keys. In Java, override `hashCode` and `equals` for custom objects." "If you use a mutable object as a key and then change it, the hash code changes and the object becomes **unfindable** in the hash map." (A char-count list key must be a `tuple` to be hashable.)
3. **Overusing hash maps.** "If the key space is bounded and small (e.g., 26 letters), a fixed-size array is simpler and more memory efficient." — the array-vs-map decision from the counting-sort insight.
4. **Space underestimation.** "Hash maps provide O(1) operations but still require **O(n) space**." The map itself is the cost.

## The single fact

**Frequency counting and grouping by key are the same hash-map idiom seen from two angles: build a map in one pass, then query it. Frequency counting builds `element → count` (a multiset / multinumber — a function from distinct elements to multiplicities), and its derived queries (mode, top-K via bucketing the counts, first-unique, valid-anagram via count-cancelling) are all *reads* of those counts; grouping builds `signature → [elements]`, where the signature is a key that encodes the grouping property — and for anagrams the anagram class *is* a multiset of letters, nameable by two equivalent signatures, a **sorted string** (canonical order) or a **char-count tuple** (the multinumber directly), both of which land the same letters in the same bucket. The one design decision is array-vs-hash-map: bounded small key space (26 letters, 0–9) → index directly by the key like Counting Sort (O(n), no hashing, no collisions); unbounded key space → hash map (O(1) average, O(n) space, collisions possible). The four pitfalls are worst-case O(n) on collisions, unhashable/mutable keys, overusing a map where a fixed-size array is simpler, and forgetting the map costs O(n) space.**

## What is still missing

- A **worked multiset example** tracing the char-count tuple as the multinumber on a concrete anagram set (e.g. ["eat","tea","ate"] → the tuple `(1,0,0,1,1,0,...)` shared by all three) and showing *why* it equals the sorted-string key. (Lab work; the notes already carry the multiset definition.)
- The **top-K "bucket by frequency" intuition** worked on a concrete frequency map (e.g. frequencies {a:5, b:3, c:1, d:3} → buckets → walk from high index down) — the counting-sort-style "counts-as-indices" made visible. (Lab work.)
- The **LRU Cache** (Pattern 5: hash map + doubly linked list for O(1) get/put/evict) — named in CodeJeet's "Data Structure Design" but not implemented here. (Lab / likely a follow-up item.)
- A **comparative worked example**: same input, *three* ways — raw array (bounded), hash map (general), and multiset (the char-count tuple) — showing when each is the right tool. (Lab work.)
- The next item: 205 "Two-sum family."

## Next targets

- Item 205: "Two-sum family"
- Item 206: "Encode/decode design problems"

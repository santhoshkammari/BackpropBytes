# 203 — Hash maps and hash sets

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Hash maps** (dictionaries, associative arrays) store key→value pairs and give O(1) *average* lookup/insertion/deletion. A **hash set** is the same machine with the *value* dropped — it just tracks whether a key is present (membership). They are the two workhorse containers of DSA: the default reach when you need fast "have I seen this before?", "how many times does this occur?", "look up the value for this key", or "find the partner in an array." The entire topic is the mechanism (hash function + collision resolution) plus the patterns that use it.

## How a hash map works under the hood

The mechanism in one paragraph: "an array of length n is partially filled with k elements, where k <= n. A key is hashed using a hash function h to compute an index location in the hash table, where 0 <= h(k) < n. At this index, both the key and its associated value are stored. Storing the key alongside the value ensures that lookups can verify the key at the index to retrieve the correct value, even in the presence of collisions." So: **hash the key → get an array index → store/retrieve key+value at that slot → re-check the key** (because different keys can hash to the same slot).

### The load factor and resizing

Performance hinges on the **load factor** α = k/n (elements / slots). "The efficiency of a hash table depends on the load factor α... with lower load factors generally yielding faster operations." The table **resizes (rehashes)** when α crosses a threshold — double the slots, recompute every key's index. Two regimes:
- **Open addressing** (each slot holds one item, load factor can't exceed 1): "acceptable figures of max load factor α_max should range around 0.6 to 0.75"; performance "deteriorates" as α→1 and "the probing results in an infinite loop if the load factor reaches 1."
- **Separate chaining** (each slot holds a list): degrades *gradually*; "the value of α_max that gives best performance is typically between 1 and 3."

### Collision resolution: the two strategies

Two keys can hash to the same slot — **a collision**. "A small number of collisions is virtually inevitable, even if n is much larger than m" (birthday problem). Two resolution strategies:

1. **Separate chaining:** "building a linked list of key-value pairs for each search array index. The collided items are chained together through a single linked list." The CLRS-style ops:
   ```
   Chained-Hash-Insert(T, x)  → insert x at head of list T[h(k)]
   Chained-Hash-Search(T, k)  → search for key k in list T[h(k)]
   Chained-Hash-Delete(T, x)  → delete x from list T[h(k)]
   ```
   Cache-conscious variants use a dynamic array per bucket instead of a linked list (better locality; "array-based separate chaining to be 97% more performant under heavy load").
2. **Open addressing:** "every entry record is stored in the bucket array itself... the hash resolution is performed through probing." You scan slots along a *probe sequence* until you find a free one. The three classic sequences: **linear probing** (step = 1), **quadratic probing**, **double hashing** (a second hash function sets the step). Advanced variants: **cuckoo** (guarantees O(1) *worst-case* lookup), **hopscotch**, **Robin Hood**.

### What makes a good hash function

- **Uniformity:** "A good hash function should map the expected inputs as evenly as possible over its output range... The reason... is that the cost of hashing-based methods goes up sharply as the number of collisions... increases." Non-uniform → clustered buckets → more collisions.
- **Determinism:** "A hash procedure must be deterministic — for a given input value, it must always generate the same hash value." *Gotcha:* Python's `hash` uses a randomized seed set once per process — "still a valid hash function when used within a single run, but if the values are persisted... they can no longer be treated as valid hash values, since in the next run the random value might differ." Never persist Python's raw `hash()` output.
- **Efficiency:** hash should be cheap (min latency, then min instructions). "Because collisions should be infrequent, and cause a marginal delay but are otherwise harmless, it is usually preferable to choose a faster hash function over one that needs more computation but saves a few collisions." Division/modulo is expensive; for power-of-two sizes it's a bit mask/shift.
- **Normalization:** "any two inputs that are considered equivalent must yield the same hash value" (e.g. case-insensitive name lookup → normalize before hashing).

## Hash Map

**Key characteristics:** (1) Key-Value pairs; (2) **Unique keys** ("Keys in a Hash Map must be unique, but values can be duplicated"); (3) Fast access O(1) average; (4) Dynamic size; (5) **Unordered** ("Elements are not stored in any particular order").

**Operations:** insertion (add/put — "If the key already exists, the value is typically updated"), retrieval (get — "returns null or raises an exception" if absent), deletion (remove/delete), containment check (contains/has), size, clear.

**Use cases:** caching (store/retrieve computed results), counting occurrences (frequency counts per key), de-duplication, symbol tables (compilers/interpreters), database indexing.

**From-scratch (Python, chaining):** buckets = list of lists; `_hash(key) = hash(key) % size`; `put` scans the bucket for an existing key (update) or appends; `get` scans for a match and returns the value or None.

## Hash Set

**Key characteristics:** (1) **Unique elements** ("Each element in a Hash Set must be unique"); (2) **No key-value pairs** ("only store elements, not key-value pairs"); (3) Fast O(1) average; (4) Dynamic; (5) Unordered.

**Operations:** add ("If the element already exists, it is typically not added again"), remove, contains, size, clear — plus set algebra: **union, intersection, difference**.

**Use cases:** removing duplicates, membership testing, set operations, tracking unique visitors, spell-checking.

**The one-line relationship:** a hash set is a hash table "by omitting the stored value for each key and merely tracking whether the key is present." A set is a map where every value is implicitly the same (e.g. `True`).

## HashMap vs HashSet — the decision guide

| Feature | HashMap | HashSet |
|---|---|---|
| Stores | Key-Value pairs | Unique values only |
| Duplicates | Unique keys, values can repeat | No duplicates |
| Use Case | Frequency counting, lookups | Duplicate detection |
| Time | O(1) average | O(1) average |

**Use HashMap when:** you need to *associate values with keys*; you're *counting frequencies*; you need to *look up related information*. **Use HashSet when:** you only care about *presence/absence*; you need to *remove duplicates*; you're *checking membership*.

## The five interview patterns (the patterns that are the item)

All O(n) time, all built on "store what you've seen, then check for what you need."

**1. Two Sum** (THE most asked — "Use HashMap to store complements").
```python
def two_sum(nums, target):
    seen = {}  # value -> index
    for i, num in enumerate(nums):
        complement = target - num
        if complement in seen:
            return [seen[complement], i]
        seen[num] = i
    return []
```
"Store what you've seen, check for complement!" O(n), O(n).

**2. Group Anagrams** (key = the sorted word).
```python
def group_anagrams(words):
    groups = {}  # sorted_word -> [anagrams]
    for word in words:
        key = ''.join(sorted(word))
        if key not in groups:
            groups[key] = []
        groups[key].append(word)
    return list(groups.values())
```
"eat/tea/ate" all → key "aet" → one group.

**3. First Non-Repeating Character** (count, then scan).
```python
def first_non_repeating(s):
    freq = {}
    for char in s:
        freq[char] = freq.get(char, 0) + 1
    for char in s:
        if freq[char] == 1:
            return char
    return None
```

**4. Count Subarrays with Sum K** (prefix sum + hashmap — the "hash map" sibling of item 199).
```python
def subarray_sum_k(nums, k):
    prefix_sum = 0
    sum_count = {0: 1}
    result = 0
    for num in nums:
        prefix_sum += num
        if prefix_sum - k in sum_count:
            result += sum_count[prefix_sum - k]
        sum_count[prefix_sum] = sum_count.get(prefix_sum, 0) + 1
    return result
```
"Trick: Use HashMap to store prefix sums!" — the `prefix_sum - k in sum_count` check counts how many earlier prefixes make a subarray sum to k.

**5. Contains Duplicate** (set membership — O(n) vs O(n²) brute force).
```python
def contains_duplicate(nums):
    seen = set()
    for num in nums:
        if num in seen:
            return True
        seen.add(num)
    return False
```
"HashSet makes it O(n)!"

## Performance and the O(1) average caveat

- **O(1) is average, not worst-case.** The 8gwifi interview tips flag this explicitly: "Assuming O(1) worst case (it's average!)" is a classic mistake. Worst-case (all keys colliding into one bucket) is O(n); the *average* is O(1) *when* the load factor is bounded and the hash function is uniform.
- **Load factor** (α = k/n): keep it below the threshold or performance degrades; resize when it crosses.
- **Hash function quality**: uniform distribution is the single most important property.
- **Common mistakes:** forgetting None/null keys; ignoring collision resolution; assuming worst-case O(1).

## Where these show up

- **Interview questions:** Two Sum, LRU Cache (hash map + doubly linked list), First Non-Repeating Character, Group Anagrams, Implement HashMap from scratch.
- **Real-world:** caching, symbol tables, database indexing, spell-checking, unique-visitor tracking, de-duplication.
- **The language built-ins you'll actually use:** Python `dict`/`set`; Java `HashMap`/`HashSet` (+`LinkedHashMap`/`LinkedHashSet` which preserve insertion order); JS `Map`/`Set`; C++ `unordered_map`/`unordered_set`.

## The single fact

**A hash map is an array of buckets indexed by `hash(key) mod n`, storing key+value and re-checking the key to resolve collisions; a hash set is the same table with the value dropped, so it only tracks membership. Collisions are unavoidable (birthday problem) and are resolved by separate chaining (list per bucket, α_max ~1–3) or open addressing (probe sequences, α_max ~0.6–0.75, must stay <1). The interview layer is five patterns all built on "store what you've seen, check for what you need": Two Sum (complement lookup), Group Anagrams (sorted word as key), First Non-Repeating (count then scan), Subarray Sum K (prefix sum → hashmap), and Contains Duplicate (set membership) — all O(n) average time, O(1) average ops, and the O(1) is *average not worst-case*.**

## What is still missing

- A **worked hash-collision example** on a concrete key set showing two different keys landing in the same bucket and then being resolved via chaining vs open addressing (the "re-check the key" step). (Lab work.)
- The **LRU Cache** in code (hash map + doubly linked list for O(1) get/put and O(1) eviction) — named in both sources but not implemented. (Lab / likely a follow-up item.)
- The **Python randomized-hash-seed gotcha** demonstrated concretely (`hash('abc')` differs across runs; why you must not persist raw `hash()` output). (Lab work.)
- The **200/199 tie**: how "prefix sum into a hashmap" (item 203 pattern 4) generalizes the static prefix-sum trick of item 199 to handle the *counting* case. (Cross-reference, not new content.)
- The next item: 204 "Frequency counting and grouping with hash maps (anagrams)."

## Next targets

- Item 204: "Frequency counting and grouping with hash maps (anagrams)"
- Item 205: "Two-sum family"
- Item 206: "Encode/decode design problems"

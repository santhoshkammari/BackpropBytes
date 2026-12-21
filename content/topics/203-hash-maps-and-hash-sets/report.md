# 203 — Hash maps and hash sets

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Hash maps** (dictionaries, associative arrays) store key→value pairs and give O(1) *average* lookup/insertion/deletion. A **hash set** is the same machine with the *value* dropped — it just tracks whether a key is present (membership). They are the two workhorse containers of DSA: the default reach when you need fast "have I seen this before?", "how many times does this occur?", "look up the value for this key", or "find the partner in an array." The entire topic is the mechanism (hash function + collision resolution) plus the patterns that use it.

## How a hash map works under the hood

The mechanism in one paragraph: "an array of length n is partially filled with k elements, where k <= n. A key is hashed using a hash function h to compute an index location in the hash table, where 0 <= h(k) < n. At this index, both the key and its associated value are stored. Storing the key alongside the value ensures that lookups can verify the key at the index to retrieve the correct value, even in the presence of collisions." So: **hash the key → get an array index → store/retrieve key+value at that slot → re-check the key** (because different keys can hash to the same slot).

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Example: key &quot;cat&quot; hashes to 21; 21 mod 8 = 5; slot 5 of an 8-slot table stores the pair cat and 7. A lookup goes to slot 5 and checks that the stored key is &quot;cat&quot; before returning 7."><title>Example: key "cat" hashes to 21; 21 mod 8 = 5; slot 5 of an 8-slot table stores the pair cat and 7. A lookup goes to slot 5 and checks that the stored key is "cat" before returning 7.</title><desc>The key picks a slot by hash mod n; the slot keeps the key too, so a lookup can confirm it found the right one.</desc>
<defs><marker id="d202am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="40" width="150" height="34" rx="5"/>
<text class="mono" x="95" y="62" text-anchor="middle">key "cat"</text>
<path class="la" d="M95,74 V98" marker-end="url(#d202am)"/>
<rect class="bx" x="20" y="100" width="150" height="34" rx="5"/>
<text class="mono" x="95" y="122" text-anchor="middle">h(key) = 21</text>
<path class="la" d="M95,134 V158" marker-end="url(#d202am)"/>
<rect class="bx" x="20" y="160" width="150" height="34" rx="5"/>
<text class="mono" x="95" y="182" text-anchor="middle">21 mod 8 = 5</text>
<path class="la" d="M170,177 H226 V195 H296" marker-end="url(#d202am)"/>
<text class="s m" x="370" y="22" text-anchor="middle">table, n = 8</text>
<text class="s m" x="290" y="50" text-anchor="end">0</text>
<rect class="bx" x="300" y="30" width="140" height="30" rx="0"/>
<text class="s m" x="290" y="80" text-anchor="end">1</text>
<rect class="bx" x="300" y="60" width="140" height="30" rx="0"/>
<text class="s m" x="290" y="110" text-anchor="end">2</text>
<rect class="bx" x="300" y="90" width="140" height="30" rx="0"/>
<text class="mono" x="370" y="110" text-anchor="middle">dog → 2</text>
<text class="s m" x="290" y="140" text-anchor="end">3</text>
<rect class="bx" x="300" y="120" width="140" height="30" rx="0"/>
<text class="s m" x="290" y="170" text-anchor="end">4</text>
<rect class="bx" x="300" y="150" width="140" height="30" rx="0"/>
<text class="s m" x="290" y="200" text-anchor="end">5</text>
<rect class="bxa" x="300" y="180" width="140" height="30" rx="0"/>
<text class="mono" x="370" y="200" text-anchor="middle">cat → 7</text>
<text class="s m" x="290" y="230" text-anchor="end">6</text>
<rect class="bx" x="300" y="210" width="140" height="30" rx="0"/>
<text class="s m" x="290" y="260" text-anchor="end">7</text>
<rect class="bx" x="300" y="240" width="140" height="30" rx="0"/>
<text class="mono" x="370" y="260" text-anchor="middle">owl → 4</text>
<text class="s" x="20" y="232">get("cat"): go to slot 5,</text>
<text class="s" x="20" y="252">check stored key == "cat",</text>
<text class="s ok" x="20" y="272">then return 7</text>
<text class="s m" x="300" y="290">k = 3 of n = 8 used</text>
</svg>
<figcaption>The key picks a slot by hash mod n; the slot keeps the key too, so a lookup can confirm it found the right one.</figcaption>
</figure>

### The load factor and resizing

Performance hinges on the **load factor** α = k/n (elements / slots). "The efficiency of a hash table depends on the load factor α... with lower load factors generally yielding faster operations." The table **resizes (rehashes)** when α crosses a threshold — double the slots, recompute every key's index. Two regimes:
- **Open addressing** (each slot holds one item, load factor can't exceed 1): "acceptable figures of max load factor α_max should range around 0.6 to 0.75"; performance "deteriorates" as α→1 and "the probing results in an infinite loop if the load factor reaches 1."
- **Separate chaining** (each slot holds a list): degrades *gradually*; "the value of α_max that gives best performance is typically between 1 and 3."

<figure class="dg">
<svg viewBox="0 0 440 330" role="img" aria-label="Table with n = 4 holds A (h 5), B (h 6), C (h 11) at slots 1, 2, 3: load factor 0.75. After doubling to n = 8, the indexes are h mod 8: A at 5, B at 6, C at 3; load factor 3/8."><title>Table with n = 4 holds A (h 5), B (h 6), C (h 11) at slots 1, 2, 3: load factor 0.75. After doubling to n = 8, the indexes are h mod 8: A at 5, B at 6, C at 3; load factor 3/8.</title><desc>Doubling the table halves the load factor, but every key must be placed again, because h mod n can change.</desc>
<defs><marker id="d202bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="95" y="24" text-anchor="middle">n = 4</text>
<text class="s wa" x="95" y="44" text-anchor="middle">α = 3/4 = 0.75</text>
<text class="h" x="355" y="24" text-anchor="middle">n = 8</text>
<text class="s ok" x="355" y="44" text-anchor="middle">α = 3/8 ≈ 0.38</text>
<text class="s m" x="32" y="78" text-anchor="end">0</text>
<rect class="bx" x="40" y="60" width="110" height="26" rx="0"/>
<text class="s m" x="32" y="104" text-anchor="end">1</text>
<rect class="bxw" x="40" y="86" width="110" height="26" rx="0"/>
<text class="s" x="95" y="104" text-anchor="middle">A (h 5)</text>
<text class="s m" x="32" y="130" text-anchor="end">2</text>
<rect class="bxw" x="40" y="112" width="110" height="26" rx="0"/>
<text class="s" x="95" y="130" text-anchor="middle">B (h 6)</text>
<text class="s m" x="32" y="156" text-anchor="end">3</text>
<rect class="bxw" x="40" y="138" width="110" height="26" rx="0"/>
<text class="s" x="95" y="156" text-anchor="middle">C (h 11)</text>
<text class="s m" x="418" y="78">0</text>
<rect class="bx" x="300" y="60" width="110" height="26" rx="0"/>
<text class="s m" x="418" y="104">1</text>
<rect class="bx" x="300" y="86" width="110" height="26" rx="0"/>
<text class="s m" x="418" y="130">2</text>
<rect class="bx" x="300" y="112" width="110" height="26" rx="0"/>
<text class="s m" x="418" y="156">3</text>
<rect class="bxo" x="300" y="138" width="110" height="26" rx="0"/>
<text class="s" x="355" y="156" text-anchor="middle">C</text>
<text class="s m" x="418" y="182">4</text>
<rect class="bx" x="300" y="164" width="110" height="26" rx="0"/>
<text class="s m" x="418" y="208">5</text>
<rect class="bxo" x="300" y="190" width="110" height="26" rx="0"/>
<text class="s" x="355" y="208" text-anchor="middle">A</text>
<text class="s m" x="418" y="234">6</text>
<rect class="bxo" x="300" y="216" width="110" height="26" rx="0"/>
<text class="s" x="355" y="234" text-anchor="middle">B</text>
<text class="s m" x="418" y="260">7</text>
<rect class="bx" x="300" y="242" width="110" height="26" rx="0"/>
<path class="ln" d="M150,99 C220,99 230,203 296,203" marker-end="url(#d202bm)"/>
<path class="ln" d="M150,125 C220,125 230,229 296,229" marker-end="url(#d202bm)"/>
<path class="ln" d="M150,151 C220,151 230,151 296,151" marker-end="url(#d202bm)"/>
<text class="s" x="20" y="292">resize: double n, then put every key at h mod 8</text>
<text class="s m" x="20" y="314">5 mod 4 = 1, but 5 mod 8 = 5: A moves</text>
</svg>
<figcaption>Doubling the table halves the load factor, but every key must be placed again, because h mod n can change.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A and B both hash to slot 3, C to slot 4. Chaining keeps a list at slot 3 holding A then B, and C at slot 4. Linear probing puts A at 3, moves B to 4, then C finds 4 taken and moves to 5, so the keys bunch up in a run."><title>A and B both hash to slot 3, C to slot 4. Chaining keeps a list at slot 3 holding A then B, and C at slot 4. Linear probing puts A at 3, moves B to 4, then C finds 4 taken and moves to 5, so the keys bunch up in a run.</title><desc>Chaining hangs colliding keys on a list at their own slot; linear probing pushes them into the next free slots.</desc>
<defs><marker id="d202cm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d202cn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="20">slot = h(key) mod 8:  A→3, B→3, C→4</text>
<text class="h" x="20" y="46">chaining</text>
<text class="h" x="260" y="46">linear probing</text>
<text class="s m" x="38" y="78" text-anchor="end">0</text>
<rect class="bx" x="46" y="60" width="50" height="26" rx="0"/>
<text class="s m" x="282" y="78" text-anchor="end">0</text>
<rect class="bx" x="290" y="60" width="110" height="26" rx="0"/>
<text class="s m" x="38" y="104" text-anchor="end">1</text>
<rect class="bx" x="46" y="86" width="50" height="26" rx="0"/>
<text class="s m" x="282" y="104" text-anchor="end">1</text>
<rect class="bx" x="290" y="86" width="110" height="26" rx="0"/>
<text class="s m" x="38" y="130" text-anchor="end">2</text>
<rect class="bx" x="46" y="112" width="50" height="26" rx="0"/>
<text class="s m" x="282" y="130" text-anchor="end">2</text>
<rect class="bx" x="290" y="112" width="110" height="26" rx="0"/>
<text class="s m" x="38" y="156" text-anchor="end">3</text>
<rect class="bx" x="46" y="138" width="50" height="26" rx="0"/>
<text class="s m" x="282" y="156" text-anchor="end">3</text>
<rect class="bxa" x="290" y="138" width="110" height="26" rx="0"/>
<text class="s" x="345" y="156" text-anchor="middle">A</text>
<text class="s m" x="38" y="182" text-anchor="end">4</text>
<rect class="bx" x="46" y="164" width="50" height="26" rx="0"/>
<text class="s m" x="282" y="182" text-anchor="end">4</text>
<rect class="bxw" x="290" y="164" width="110" height="26" rx="0"/>
<text class="s" x="345" y="182" text-anchor="middle">B, wanted 3</text>
<text class="s m" x="38" y="208" text-anchor="end">5</text>
<rect class="bx" x="46" y="190" width="50" height="26" rx="0"/>
<text class="s m" x="282" y="208" text-anchor="end">5</text>
<rect class="bxw" x="290" y="190" width="110" height="26" rx="0"/>
<text class="s" x="345" y="208" text-anchor="middle">C, wanted 4</text>
<text class="s m" x="38" y="234" text-anchor="end">6</text>
<rect class="bx" x="46" y="216" width="50" height="26" rx="0"/>
<text class="s m" x="282" y="234" text-anchor="end">6</text>
<rect class="bx" x="290" y="216" width="110" height="26" rx="0"/>
<text class="s m" x="38" y="260" text-anchor="end">7</text>
<rect class="bx" x="46" y="242" width="50" height="26" rx="0"/>
<text class="s m" x="282" y="260" text-anchor="end">7</text>
<rect class="bx" x="290" y="242" width="110" height="26" rx="0"/>
<circle class="fa" cx="71" cy="151" r="4"/><circle class="fa" cx="71" cy="177" r="4"/>
<path class="la" d="M75,151 H118" marker-end="url(#d202cm)"/>
<rect class="bxa" x="120" y="139" width="36" height="24" rx="4"/>
<text class="mono" x="138" y="156" text-anchor="middle">A</text>
<path class="la" d="M156,151 H172" marker-end="url(#d202cm)"/>
<rect class="bxa" x="174" y="139" width="36" height="24" rx="4"/>
<text class="mono" x="192" y="156" text-anchor="middle">B</text>
<path class="la" d="M75,177 H118" marker-end="url(#d202cm)"/>
<rect class="bxa" x="120" y="165" width="36" height="24" rx="4"/>
<text class="mono" x="138" y="182" text-anchor="middle">C</text>
<path class="lw" d="M400,151 C424,151 424,177 404,177" marker-end="url(#d202cn)"/>
<path class="lw" d="M400,177 C424,177 424,203 404,203" marker-end="url(#d202cn)"/>
<text class="s" x="20" y="294">find B: walk the list at 3</text>
<text class="s" x="260" y="294">find C: try 4, then 5</text>
<text class="s wa" x="260" y="316">keys pile up in a run</text>
</svg>
<figcaption>Chaining hangs colliding keys on a list at their own slot; linear probing pushes them into the next free slots.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 302" role="img" aria-label="nums = 1, 2, 3 and k = 3. Prefix sums at the boundaries are 0, 1, 3, 6. At prefix 3, 3 - 3 = 0 is in the map, so [1, 2] counts. At prefix 6, 6 - 3 = 3 is in the map, so [3] counts. Result 2."><title>nums = 1, 2, 3 and k = 3. Prefix sums at the boundaries are 0, 1, 3, 6. At prefix 3, 3 - 3 = 0 is in the map, so [1, 2] counts. At prefix 6, 6 - 3 = 3 is in the map, so [3] counts. Result 2.</title><desc>A subarray sums to k when two prefix sums differ by k, so the map of earlier prefix sums answers each step in O(1).</desc>
<text class="h" x="20" y="22">nums = [1, 2, 3], k = 3</text>
<rect class="bx" x="130" y="36" width="70" height="34" rx="0"/>
<text class="mono" x="165" y="58" text-anchor="middle">1</text>
<rect class="bx" x="200" y="36" width="70" height="34" rx="0"/>
<text class="mono" x="235" y="58" text-anchor="middle">2</text>
<rect class="bx" x="270" y="36" width="70" height="34" rx="0"/>
<text class="mono" x="305" y="58" text-anchor="middle">3</text>
<text class="s m" x="20" y="100">prefix</text>
<line class="ln" x1="130" y1="70" x2="130" y2="82"/>
<text class="mono ac" x="130" y="100" text-anchor="middle">0</text>
<line class="ln" x1="200" y1="70" x2="200" y2="82"/>
<text class="mono ac" x="200" y="100" text-anchor="middle">1</text>
<line class="ln" x1="270" y1="70" x2="270" y2="82"/>
<text class="mono ac" x="270" y="100" text-anchor="middle">3</text>
<line class="ln" x1="340" y1="70" x2="340" y2="82"/>
<text class="mono ac" x="340" y="100" text-anchor="middle">6</text>
<path class="lo" d="M130,110 v6 H266 v-6"/>
<text class="s ok" x="198" y="134" text-anchor="middle">3 − 0 = 3</text>
<path class="lo" d="M274,110 v6 H340 v-6"/>
<text class="s ok" x="307" y="134" text-anchor="middle">6 − 3 = 3</text>
<text class="s m" x="40" y="166" text-anchor="middle">num</text>
<text class="s m" x="100" y="166" text-anchor="middle">prefix</text>
<text class="s m" x="160" y="166" text-anchor="middle">p − k</text>
<text class="s m" x="225" y="166" text-anchor="middle">in map</text>
<text class="s m" x="285" y="166" text-anchor="middle">result</text>
<text class="s m" x="320" y="166">map after</text>
<text class="s mono" x="40" y="190" text-anchor="middle">–</text>
<text class="s mono" x="100" y="190" text-anchor="middle">0</text>
<text class="s mono" x="160" y="190" text-anchor="middle">–</text>
<text class="s mono" x="225" y="190" text-anchor="middle">–</text>
<text class="s mono" x="285" y="190" text-anchor="middle">0</text>
<text class="s mono" x="320" y="190">{0:1}</text>
<text class="s mono" x="40" y="214" text-anchor="middle">1</text>
<text class="s mono" x="100" y="214" text-anchor="middle">1</text>
<text class="s mono" x="160" y="214" text-anchor="middle">−2</text>
<text class="s mono" x="225" y="214" text-anchor="middle">no</text>
<text class="s mono" x="285" y="214" text-anchor="middle">0</text>
<text class="s mono" x="320" y="214">{0:1, 1:1}</text>
<text class="s mono" x="40" y="238" text-anchor="middle">2</text>
<text class="s mono" x="100" y="238" text-anchor="middle">3</text>
<text class="s mono" x="160" y="238" text-anchor="middle">0</text>
<text class="s mono ok" x="225" y="238" text-anchor="middle">yes</text>
<text class="s mono" x="285" y="238" text-anchor="middle">1</text>
<text class="s mono" x="320" y="238">{0:1, 1:1, 3:1}</text>
<text class="s mono" x="40" y="262" text-anchor="middle">3</text>
<text class="s mono" x="100" y="262" text-anchor="middle">6</text>
<text class="s mono" x="160" y="262" text-anchor="middle">3</text>
<text class="s mono ok" x="225" y="262" text-anchor="middle">yes</text>
<text class="s mono ok" x="285" y="262" text-anchor="middle">2</text>
<text class="s mono" x="320" y="262">{0:1, 1:1, 3:1, 6:1}</text>
<line class="gr" x1="20" y1="174" x2="470" y2="174"/>
<text class="s m" x="20" y="294">start with {0:1} so a run from index 0 counts</text>
</svg>
<figcaption>A subarray sums to k when two prefix sums differ by k, so the map of earlier prefix sums answers each step in O(1).</figcaption>
</figure>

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

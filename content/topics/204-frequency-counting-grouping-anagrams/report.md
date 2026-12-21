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

<figure class="dg">
<svg viewBox="0 0 440 276" role="img" aria-label="Valid anagram for anagram and nagaram. Counts after s: a 3, n 1, g 1, r 1, m 1. Walking t decrements; zero entries are deleted. After nag: a 2, r 1, m 1. After nagar: a 1, m 1. After nagaram the map is empty, so they are anagrams."><title>Valid anagram for anagram and nagaram. Counts after s: a 3, n 1, g 1, r 1, m 1. Walking t decrements; zero entries are deleted. After nag: a 2, r 1, m 1. After nagar: a 1, m 1. After nagaram the map is empty, so they are anagrams.</title><desc>Letters of s add to the counts and letters of t take them away; an empty map at the end means the two multisets match.</desc>
<text class="mono ac" x="195" y="30" text-anchor="middle">a</text>
<text class="mono ac" x="245" y="30" text-anchor="middle">n</text>
<text class="mono ac" x="295" y="30" text-anchor="middle">g</text>
<text class="mono ac" x="345" y="30" text-anchor="middle">r</text>
<text class="mono ac" x="395" y="30" text-anchor="middle">m</text>
<text class="s" x="20" y="61">after s = anagram</text>
<rect class="bxa" x="170" y="40" width="50" height="32" rx="0"/>
<text class="mono" x="195" y="61" text-anchor="middle">3</text>
<rect class="bxa" x="220" y="40" width="50" height="32" rx="0"/>
<text class="mono" x="245" y="61" text-anchor="middle">1</text>
<rect class="bxa" x="270" y="40" width="50" height="32" rx="0"/>
<text class="mono" x="295" y="61" text-anchor="middle">1</text>
<rect class="bxa" x="320" y="40" width="50" height="32" rx="0"/>
<text class="mono" x="345" y="61" text-anchor="middle">1</text>
<rect class="bxa" x="370" y="40" width="50" height="32" rx="0"/>
<text class="mono" x="395" y="61" text-anchor="middle">1</text>
<text class="s" x="20" y="109">t: nag</text>
<rect class="bx" x="170" y="88" width="50" height="32" rx="0"/>
<text class="mono" x="195" y="109" text-anchor="middle">2</text>
<rect class="gr" x="220" y="88" width="50" height="32" rx="0"/>
<text class="s m" x="245" y="109" text-anchor="middle">–</text>
<rect class="gr" x="270" y="88" width="50" height="32" rx="0"/>
<text class="s m" x="295" y="109" text-anchor="middle">–</text>
<rect class="bx" x="320" y="88" width="50" height="32" rx="0"/>
<text class="mono" x="345" y="109" text-anchor="middle">1</text>
<rect class="bx" x="370" y="88" width="50" height="32" rx="0"/>
<text class="mono" x="395" y="109" text-anchor="middle">1</text>
<text class="s" x="20" y="157">t: nagar</text>
<rect class="bx" x="170" y="136" width="50" height="32" rx="0"/>
<text class="mono" x="195" y="157" text-anchor="middle">1</text>
<rect class="gr" x="220" y="136" width="50" height="32" rx="0"/>
<text class="s m" x="245" y="157" text-anchor="middle">–</text>
<rect class="gr" x="270" y="136" width="50" height="32" rx="0"/>
<text class="s m" x="295" y="157" text-anchor="middle">–</text>
<rect class="gr" x="320" y="136" width="50" height="32" rx="0"/>
<text class="s m" x="345" y="157" text-anchor="middle">–</text>
<rect class="bx" x="370" y="136" width="50" height="32" rx="0"/>
<text class="mono" x="395" y="157" text-anchor="middle">1</text>
<text class="s ok" x="20" y="205">t: nagaram</text>
<rect class="gr" x="170" y="184" width="50" height="32" rx="0"/>
<text class="s m" x="195" y="205" text-anchor="middle">–</text>
<rect class="gr" x="220" y="184" width="50" height="32" rx="0"/>
<text class="s m" x="245" y="205" text-anchor="middle">–</text>
<rect class="gr" x="270" y="184" width="50" height="32" rx="0"/>
<text class="s m" x="295" y="205" text-anchor="middle">–</text>
<rect class="gr" x="320" y="184" width="50" height="32" rx="0"/>
<text class="s m" x="345" y="205" text-anchor="middle">–</text>
<rect class="gr" x="370" y="184" width="50" height="32" rx="0"/>
<text class="s m" x="395" y="205" text-anchor="middle">–</text>
<text class="s m" x="20" y="252">– = count hit 0 and was deleted</text>
<text class="s ok" x="20" y="270">len(count) == 0 → anagrams</text>
</svg>
<figcaption>Letters of s add to the counts and letters of t take them away; an empty map at the end means the two multisets match.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="freq = a 5, b 3, c 1, d 3 from 12 numbers. Bucket array has 13 slots, index = count: bucket 1 holds c, bucket 3 holds b and d, bucket 5 holds a. Walking from 12 down with k = 2 takes a, then b."><title>freq = a 5, b 3, c 1, d 3 from 12 numbers. Bucket array has 13 slots, index = count: bucket 1 holds c, bucket 3 holds b and d, bucket 5 holds a. Walking from 12 down with k = 2 takes a, then b.</title><desc>The count is used as an array index, so walking the buckets from the top gives the most frequent items first.</desc>
<defs><marker id="d203bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="20" y="24">freq = {a: 5, b: 3, c: 1, d: 3}</text>
<text class="s m" x="20" y="50">bucket index = count</text>
<rect class="bx" x="20" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="37" y="76" text-anchor="middle">0</text>
<rect class="bx" x="54" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="71" y="76" text-anchor="middle">1</text>
<rect class="bx" x="57" y="90" width="28" height="26" rx="4"/>
<text class="mono" x="71" y="108" text-anchor="middle">c</text>
<rect class="bx" x="88" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="105" y="76" text-anchor="middle">2</text>
<rect class="bx" x="122" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="139" y="76" text-anchor="middle">3</text>
<rect class="bxo" x="125" y="90" width="28" height="26" rx="4"/>
<text class="mono ok" x="139" y="108" text-anchor="middle">b</text>
<rect class="bx" x="125" y="120" width="28" height="26" rx="4"/>
<text class="mono" x="139" y="138" text-anchor="middle">d</text>
<rect class="bx" x="156" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="173" y="76" text-anchor="middle">4</text>
<rect class="bx" x="190" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="207" y="76" text-anchor="middle">5</text>
<rect class="bxo" x="193" y="90" width="28" height="26" rx="4"/>
<text class="mono ok" x="207" y="108" text-anchor="middle">a</text>
<rect class="bx" x="224" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="241" y="76" text-anchor="middle">6</text>
<rect class="bx" x="258" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="275" y="76" text-anchor="middle">7</text>
<rect class="bx" x="292" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="309" y="76" text-anchor="middle">8</text>
<rect class="bx" x="326" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="343" y="76" text-anchor="middle">9</text>
<rect class="bx" x="360" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="377" y="76" text-anchor="middle">10</text>
<rect class="bx" x="394" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="411" y="76" text-anchor="middle">11</text>
<rect class="bx" x="428" y="58" width="34" height="26" rx="0"/>
<text class="s m" x="445" y="76" text-anchor="middle">12</text>
<path class="la" d="M462,164 H40" marker-end="url(#d203bm)"/>
<text class="s ac" x="250" y="182" text-anchor="middle">walk from 12 down</text>
<text class="ok" x="20" y="212">k = 2: take a (5), then b (3) → [a, b]</text>
<text class="s m" x="20" y="238">12 numbers, so len(nums) + 1 = 13 buckets; no sort</text>
</svg>
<figcaption>The count is used as an array index, so walking the buckets from the top gives the most frequent items first.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 346" role="img" aria-label="Words eat, tea, tan, ate, nat, bat. Sorted keys: aet for eat, tea, ate; ant for tan, nat; abt for bat. The count tuple of eat, tea and ate has 26 slots with 1 at a (index 0), e (index 4) and t (index 19)."><title>Words eat, tea, tan, ate, nat, bat. Sorted keys: aet for eat, tea, ate; ant for tan, nat; abt for bat. The count tuple of eat, tea and ate has 26 slots with 1 at a (index 0), e (index 4) and t (index 19).</title><desc>Both signatures give every anagram the same key: the sorted letters, or the count of each of the 26 letters.</desc>
<defs><marker id="d203cm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d203cn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="60" y="26" text-anchor="middle">word</text>
<text class="s m" x="235" y="26" text-anchor="middle">sorted key</text>
<text class="s m" x="390" y="26" text-anchor="middle">group</text>
<rect class="bx" x="20" y="40" width="80" height="24" rx="4"/>
<text class="mono" x="60" y="57" text-anchor="middle">eat</text>
<path class="ln" d="M100,52 L196,82" marker-end="url(#d203cm)"/>
<rect class="bx" x="20" y="70" width="80" height="24" rx="4"/>
<text class="mono" x="60" y="87" text-anchor="middle">tea</text>
<path class="ln" d="M100,82 L196,82" marker-end="url(#d203cm)"/>
<rect class="bx" x="20" y="100" width="80" height="24" rx="4"/>
<text class="mono" x="60" y="117" text-anchor="middle">tan</text>
<path class="ln" d="M100,112 L196,142" marker-end="url(#d203cm)"/>
<rect class="bx" x="20" y="130" width="80" height="24" rx="4"/>
<text class="mono" x="60" y="147" text-anchor="middle">ate</text>
<path class="ln" d="M100,142 L196,82" marker-end="url(#d203cm)"/>
<rect class="bx" x="20" y="160" width="80" height="24" rx="4"/>
<text class="mono" x="60" y="177" text-anchor="middle">nat</text>
<path class="ln" d="M100,172 L196,142" marker-end="url(#d203cm)"/>
<rect class="bx" x="20" y="190" width="80" height="24" rx="4"/>
<text class="mono" x="60" y="207" text-anchor="middle">bat</text>
<path class="ln" d="M100,202 L196,202" marker-end="url(#d203cm)"/>
<rect class="bxa" x="200" y="67" width="70" height="30" rx="5"/>
<text class="mono ac" x="235" y="87" text-anchor="middle">aet</text>
<path class="la" d="M270,82 H316" marker-end="url(#d203cn)"/>
<rect class="bxo" x="320" y="67" width="140" height="30" rx="5"/>
<text class="mono" x="390" y="87" text-anchor="middle">[eat, tea, ate]</text>
<rect class="bxa" x="200" y="127" width="70" height="30" rx="5"/>
<text class="mono ac" x="235" y="147" text-anchor="middle">ant</text>
<path class="la" d="M270,142 H316" marker-end="url(#d203cn)"/>
<rect class="bxo" x="320" y="127" width="140" height="30" rx="5"/>
<text class="mono" x="390" y="147" text-anchor="middle">[tan, nat]</text>
<rect class="bxa" x="200" y="187" width="70" height="30" rx="5"/>
<text class="mono ac" x="235" y="207" text-anchor="middle">abt</text>
<path class="la" d="M270,202 H316" marker-end="url(#d203cn)"/>
<rect class="bxo" x="320" y="187" width="140" height="30" rx="5"/>
<text class="mono" x="390" y="207" text-anchor="middle">[bat]</text>
<text class="s m" x="20" y="252">signature 2: count tuple of eat / tea / ate (26 slots)</text>
<rect class="bxa" x="32" y="262" width="16" height="24" rx="0"/>
<text class="s" x="40" y="279" text-anchor="middle">1</text>
<text class="s ac" x="40" y="302" text-anchor="middle">a</text>
<text class="s m" x="40" y="320" text-anchor="middle">0</text>
<rect class="bx" x="48" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="56" y="279" text-anchor="middle">0</text>
<rect class="bx" x="64" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="72" y="279" text-anchor="middle">0</text>
<rect class="bx" x="80" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="88" y="279" text-anchor="middle">0</text>
<rect class="bxa" x="96" y="262" width="16" height="24" rx="0"/>
<text class="s" x="104" y="279" text-anchor="middle">1</text>
<text class="s ac" x="104" y="302" text-anchor="middle">e</text>
<text class="s m" x="104" y="320" text-anchor="middle">4</text>
<rect class="bx" x="112" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="120" y="279" text-anchor="middle">0</text>
<rect class="bx" x="128" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="136" y="279" text-anchor="middle">0</text>
<rect class="bx" x="144" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="152" y="279" text-anchor="middle">0</text>
<rect class="bx" x="160" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="168" y="279" text-anchor="middle">0</text>
<rect class="bx" x="176" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="184" y="279" text-anchor="middle">0</text>
<rect class="bx" x="192" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="200" y="279" text-anchor="middle">0</text>
<rect class="bx" x="208" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="216" y="279" text-anchor="middle">0</text>
<rect class="bx" x="224" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="232" y="279" text-anchor="middle">0</text>
<rect class="bx" x="240" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="248" y="279" text-anchor="middle">0</text>
<rect class="bx" x="256" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="264" y="279" text-anchor="middle">0</text>
<rect class="bx" x="272" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="280" y="279" text-anchor="middle">0</text>
<rect class="bx" x="288" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="296" y="279" text-anchor="middle">0</text>
<rect class="bx" x="304" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="312" y="279" text-anchor="middle">0</text>
<rect class="bx" x="320" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="328" y="279" text-anchor="middle">0</text>
<rect class="bxa" x="336" y="262" width="16" height="24" rx="0"/>
<text class="s" x="344" y="279" text-anchor="middle">1</text>
<text class="s ac" x="344" y="302" text-anchor="middle">t</text>
<text class="s m" x="344" y="320" text-anchor="middle">19</text>
<rect class="bx" x="352" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="360" y="279" text-anchor="middle">0</text>
<rect class="bx" x="368" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="376" y="279" text-anchor="middle">0</text>
<rect class="bx" x="384" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="392" y="279" text-anchor="middle">0</text>
<rect class="bx" x="400" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="408" y="279" text-anchor="middle">0</text>
<rect class="bx" x="416" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="424" y="279" text-anchor="middle">0</text>
<rect class="bx" x="432" y="262" width="16" height="24" rx="0"/>
<text class="s m" x="440" y="279" text-anchor="middle">0</text>
<text class="s ok" x="20" y="340">same tuple, same key, same group</text>
</svg>
<figcaption>Both signatures give every anagram the same key: the sorted letters, or the count of each of the 26 letters.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 460 260" role="img" aria-label="egg and add: e maps to a and g maps to d both ways, so True. ab and aa: s_to_t alone accepts a to a and b to a, but t_to_s already has a mapped to a, not b, so False."><title>egg and add: e maps to a and g maps to d both ways, so True. ab and aa: s_to_t alone accepts a to a and b to a, but t_to_s already has a mapped to a, not b, so False.</title><desc>The second map catches two different letters of s landing on the same letter of t.</desc>
<defs><marker id="d203dm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d203dn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d203dp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">egg → add: True</text>
<text class="h" x="250" y="24">ab → aa: False</text>
<text class="s m" x="68" y="52" text-anchor="middle">s</text>
<text class="s m" x="178" y="52" text-anchor="middle">t</text>
<rect class="bx" x="50" y="60" width="36" height="30" rx="5"/>
<text class="mono" x="68" y="80" text-anchor="middle">e</text>
<rect class="bx" x="50" y="110" width="36" height="30" rx="5"/>
<text class="mono" x="68" y="130" text-anchor="middle">g</text>
<rect class="bxo" x="160" y="60" width="36" height="30" rx="5"/>
<text class="mono" x="178" y="80" text-anchor="middle">a</text>
<rect class="bxo" x="160" y="110" width="36" height="30" rx="5"/>
<text class="mono" x="178" y="130" text-anchor="middle">d</text>
<path class="lo" d="M88,75 H156" marker-end="url(#d203dm)"/>
<path class="lo" d="M88,125 H156" marker-end="url(#d203dm)"/>
<text class="s m" x="298" y="52" text-anchor="middle">s</text>
<text class="s m" x="408" y="52" text-anchor="middle">t</text>
<rect class="bx" x="280" y="60" width="36" height="30" rx="5"/>
<text class="mono" x="298" y="80" text-anchor="middle">a</text>
<rect class="bx" x="280" y="110" width="36" height="30" rx="5"/>
<text class="mono" x="298" y="130" text-anchor="middle">b</text>
<rect class="bxw" x="390" y="60" width="36" height="30" rx="5"/>
<text class="mono" x="408" y="80" text-anchor="middle">a</text>
<path class="ln" d="M318,75 H386" marker-end="url(#d203dn)"/>
<path class="lw" d="M318,122 L387,85" marker-end="url(#d203dp)"/>
<text class="s mono" x="20" y="176">s_to_t {e: a, g: d}</text>
<text class="s mono" x="20" y="196">t_to_s {a: e, d: g}</text>
<text class="s mono" x="250" y="176">s_to_t {a: a, b: a}  ok</text>
<text class="s mono wa" x="250" y="196">t_to_s[a] is a, not b</text>
<text class="s m" x="20" y="240">one map alone lets two letters share one target</text>
</svg>
<figcaption>The second map catches two different letters of s landing on the same letter of t.</figcaption>
</figure>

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

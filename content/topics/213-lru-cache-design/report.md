# 213 — LRU cache design

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The **Least Recently Used (LRU) cache** "holds a fixed number of items. When the cache is full and a new item arrives, it evicts the item that was accessed least recently. Every time you read or write a key, that key becomes the most recently used item in the cache." (Final Round AI: https://www.finalroundai.com/articles/lru-cache-interview). The LeetCode 146 class `LRUCache` exposes:

- `LRUCache(int capacity)` — initialize.
- `int get(int key)` — return the value, or `-1` if absent. **A `get` on a hit also updates recency.**
- `void put(int key, int value)` — update if present, else insert; if that pushes size past capacity, evict the LRU. "A key is considered used if a `get` or a `put` operation is called on it." (NeetCode: https://neetcode.io/solutions/lru-cache.)

Target: **`get` and `put` each O(1) average**. Example (capacity 2): `put(1,10)`, `get(1)`→10, `put(2,20)`, `put(3,30)` → evicts key 1 → `{2=20,3=30}`, `get(2)`→20, `get(1)`→-1.

## The design: one line of insight, two data structures

"Use a **doubly linked list** to **maintain elements in order of use** and a **hash map** to keep track of elements present in the cache." (Claire Lee: https://yuminlee2.medium.com/leetcode-146-lru-cache-c96aed010ab2). The "why FAANG asks it" framing: "You need O(1) lookup, which points to a hash map. You also need O(1) reordering, which points to a doubly linked list. A candidate who reaches for only one of these structures produces a correct but O(n) solution." (Final Round AI.) The two structures do different jobs:

- **Hash map** `key → node` — O(1) lookup of the node for a given key (the thing a bare linked list can only do in O(n)).
- **Doubly linked list** — O(1) reordering: move an accessed node to the MRU end, evict from the LRU end. "This lets us access or remove elements at the head or tail in O(1) time." (Claire Lee.)

Together they satisfy both conflicting constraints at once — "The hash map combined with a doubly linked list is the only standard approach that achieves O(1) for both operations at the same time." (Final Round AI.)

<figure class="dg">
<svg viewBox="0 0 440 250" role="img" aria-label="A hash map holds keys 1 and 2, each pointing to its node in a doubly linked list. The list runs left dummy, node 1:10, node 2:20, right dummy. Each link has a next arrow and a prev arrow. Evict next to the left dummy, insert before the right dummy."><title>A hash map holds keys 1 and 2, each pointing to its node in a doubly linked list. The list runs left dummy, node 1:10, node 2:20, right dummy. Each link has a next arrow and a prev arrow. Evict next to the left dummy, insert before the right dummy.</title><desc>The map finds the node for a key in O(1); the list keeps the use order, oldest next to the left dummy.</desc>
<defs><marker id="d212aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d212am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Two structures, one cache</text>
<text class="s m" x="14" y="42">state after put(1,10), get(1), put(2,20)</text>
<rect class="bx dash" x="112" y="58" width="228" height="44" rx="6"/>
<text class="s m" x="14" y="84">hash map</text>
<rect class="bxa" x="125" y="64" width="80" height="32" rx="4"/>
<text class="mono" x="165" y="85" text-anchor="middle">key 1</text>
<path class="la" d="M165.0,96 V138" marker-end="url(#d212aa)"/>
<rect class="bxa" x="237" y="64" width="80" height="32" rx="4"/>
<text class="mono" x="277" y="85" text-anchor="middle">key 2</text>
<path class="la" d="M277.0,96 V138" marker-end="url(#d212aa)"/>
<rect class="bx" x="14" y="140" width="78" height="48" rx="4"/>
<text x="53" y="161" text-anchor="middle">left</text>
<text class="s m" x="53" y="179" text-anchor="middle">dummy</text>
<rect class="bxo" x="126" y="140" width="78" height="48" rx="4"/>
<text class="mono" x="165" y="169" text-anchor="middle">1 : 10</text>
<rect class="bxo" x="238" y="140" width="78" height="48" rx="4"/>
<text class="mono" x="277" y="169" text-anchor="middle">2 : 20</text>
<rect class="bx" x="350" y="140" width="78" height="48" rx="4"/>
<text x="389" y="161" text-anchor="middle">right</text>
<text class="s m" x="389" y="179" text-anchor="middle">dummy</text>
<path class="ln" d="M92,155 H124" marker-end="url(#d212am)"/>
<path class="ln" d="M126,173 H94" marker-end="url(#d212am)"/>
<path class="ln" d="M204,155 H236" marker-end="url(#d212am)"/>
<path class="ln" d="M238,173 H206" marker-end="url(#d212am)"/>
<path class="ln" d="M316,155 H348" marker-end="url(#d212am)"/>
<path class="ln" d="M350,173 H318" marker-end="url(#d212am)"/>
<text class="s m" x="14" y="212">top arrows: next · bottom arrows: prev</text>
<text class="s wa" x="14" y="236">LRU: evict left.next</text>
<text class="s ac" x="426" y="236" text-anchor="end">MRU: insert before right</text>
</svg>
<figcaption>The map finds the node for a key in O(1); the list keeps the use order, oldest next to the left dummy.</figcaption>
</figure>

## The optimal implementation: hash map + doubly linked list + dummy sentinels

"The doubly linked list maintains access order, with the most recently used node at the head and the least recently used node at the tail. Two dummy sentinel nodes anchor the list: a dummy head and a dummy tail. They simplify insertion and deletion because no operation ever needs to check whether a neighboring pointer is null." (Final Round AI.)

```python
class Node:
    def __init__(self, key, val):
        self.key, self.val = key, val     # key stored for O(1) eviction
        self.prev = self.next = None

class LRUCache:
    def __init__(self, capacity):
        self.cap = capacity
        self.cache = {}                    # key -> node
        self.left, self.right = Node(0,0), Node(0,0)   # dummy LRU head, dummy MRU tail
        self.left.next, self.right.prev = self.right, self.left

    def _remove(self, node):
        prev, nxt = node.prev, node.next
        prev.next, nxt.prev = nxt, prev   # bypass the node (2 assignments)

    def _insert(self, node):              # insert just before right (= MRU)
        prev, nxt = self.right.prev, self.right
        prev.next = nxt.prev = node
        node.next, node.prev = nxt, prev

    def get(self, key):
        if key not in self.cache: return -1
        self._remove(self.cache[key])     # re-access updates recency
        self._insert(self.cache[key])
        return self.cache[key].val

    def put(self, key, value):
        if key in self.cache:
            self._remove(self.cache[key])  # detach so we can reinsert fresh
        self.cache[key] = Node(key, value)
        self._insert(self.cache[key])
        if len(self.cache) > self.cap:     # eviction AFTER the insert
            lru = self.left.next           # real node just after LRU dummy
            self._remove(lru)
            del self.cache[lru.key]
```

<figure class="dg">
<svg viewBox="0 0 440 346" role="img" aria-label="Trace with capacity 2. put(1,10): list 1. get(1) returns 10. put(2,20): list 1, 2. put(3,30): list 1, 2, 3, size 3 is over 2, so key 1 next to the left dummy is evicted, leaving 2, 3. get(2) returns 20 and moves 2 to the right end: 3, 2. get(1) returns -1."><title>Trace with capacity 2. put(1,10): list 1. get(1) returns 10. put(2,20): list 1, 2. put(3,30): list 1, 2, 3, size 3 is over 2, so key 1 next to the left dummy is evicted, leaving 2, 3. get(2) returns 20 and moves 2 to the right end: 3, 2. get(1) returns -1.</title><desc>Each hit or insert moves its key to the right (most recent) end; when size passes 2, the node next to the left dummy goes.</desc>
<text class="h" x="14" y="22">Capacity 2: list after each call</text>
<text class="s m" x="14" y="42">L = left dummy (LRU side), R = right dummy (MRU side)</text>
<text class="mono" x="14" y="78">put(1,10)</text>
<rect class="bx" x="112" y="60" width="28" height="26" rx="4"/>
<text class="s m" x="126" y="77.5" text-anchor="middle">L</text>
<path class="ln" d="M140,73.0 H152"/>
<rect class="bxa" x="152" y="60" width="48" height="26" rx="4"/>
<text class="mono" x="176" y="78" text-anchor="middle">1:10</text>
<path class="ln" d="M200,73.0 H212"/>
<rect class="bx" x="212" y="60" width="28" height="26" rx="4"/>
<text class="s m" x="226" y="77.5" text-anchor="middle">R</text>
<text class="mono" x="14" y="116">get(1)</text>
<rect class="bx" x="112" y="98" width="28" height="26" rx="4"/>
<text class="s m" x="126" y="115.5" text-anchor="middle">L</text>
<path class="ln" d="M140,111.0 H152"/>
<rect class="bxa" x="152" y="98" width="48" height="26" rx="4"/>
<text class="mono" x="176" y="116" text-anchor="middle">1:10</text>
<path class="ln" d="M200,111.0 H212"/>
<rect class="bx" x="212" y="98" width="28" height="26" rx="4"/>
<text class="s m" x="226" y="115.5" text-anchor="middle">R</text>
<text class="s ok" x="426" y="115" text-anchor="end">→ 10</text>
<text class="mono" x="14" y="154">put(2,20)</text>
<rect class="bx" x="112" y="136" width="28" height="26" rx="4"/>
<text class="s m" x="126" y="153.5" text-anchor="middle">L</text>
<path class="ln" d="M140,149.0 H152"/>
<rect class="bx" x="152" y="136" width="48" height="26" rx="4"/>
<text class="mono" x="176" y="154" text-anchor="middle">1:10</text>
<path class="ln" d="M200,149.0 H212"/>
<rect class="bxa" x="212" y="136" width="48" height="26" rx="4"/>
<text class="mono" x="236" y="154" text-anchor="middle">2:20</text>
<path class="ln" d="M260,149.0 H272"/>
<rect class="bx" x="272" y="136" width="28" height="26" rx="4"/>
<text class="s m" x="286" y="153.5" text-anchor="middle">R</text>
<text class="mono" x="14" y="192">put(3,30)</text>
<rect class="bx" x="112" y="174" width="28" height="26" rx="4"/>
<text class="s m" x="126" y="191.5" text-anchor="middle">L</text>
<path class="ln" d="M140,187.0 H152"/>
<rect class="bxw" x="152" y="174" width="48" height="26" rx="4"/>
<text class="mono" x="176" y="192" text-anchor="middle">1:10</text>
<path class="ln" d="M200,187.0 H212"/>
<rect class="bx" x="212" y="174" width="48" height="26" rx="4"/>
<text class="mono" x="236" y="192" text-anchor="middle">2:20</text>
<path class="ln" d="M260,187.0 H272"/>
<rect class="bxa" x="272" y="174" width="48" height="26" rx="4"/>
<text class="mono" x="296" y="192" text-anchor="middle">3:30</text>
<path class="ln" d="M320,187.0 H332"/>
<rect class="bx" x="332" y="174" width="28" height="26" rx="4"/>
<text class="s m" x="346" y="191.5" text-anchor="middle">R</text>
<text class="s wa" x="426" y="191" text-anchor="end">size 3</text>
<text class="s wa" x="14" y="230">evict</text>
<rect class="bx" x="112" y="212" width="28" height="26" rx="4"/>
<text class="s m" x="126" y="229.5" text-anchor="middle">L</text>
<path class="ln" d="M140,225.0 H152"/>
<rect class="bx" x="152" y="212" width="48" height="26" rx="4"/>
<text class="mono" x="176" y="230" text-anchor="middle">2:20</text>
<path class="ln" d="M200,225.0 H212"/>
<rect class="bx" x="212" y="212" width="48" height="26" rx="4"/>
<text class="mono" x="236" y="230" text-anchor="middle">3:30</text>
<path class="ln" d="M260,225.0 H272"/>
<rect class="bx" x="272" y="212" width="28" height="26" rx="4"/>
<text class="s m" x="286" y="229.5" text-anchor="middle">R</text>
<text class="s wa" x="426" y="229" text-anchor="end">del 1</text>
<text class="mono" x="14" y="268">get(2)</text>
<rect class="bx" x="112" y="250" width="28" height="26" rx="4"/>
<text class="s m" x="126" y="267.5" text-anchor="middle">L</text>
<path class="ln" d="M140,263.0 H152"/>
<rect class="bx" x="152" y="250" width="48" height="26" rx="4"/>
<text class="mono" x="176" y="268" text-anchor="middle">3:30</text>
<path class="ln" d="M200,263.0 H212"/>
<rect class="bxa" x="212" y="250" width="48" height="26" rx="4"/>
<text class="mono" x="236" y="268" text-anchor="middle">2:20</text>
<path class="ln" d="M260,263.0 H272"/>
<rect class="bx" x="272" y="250" width="28" height="26" rx="4"/>
<text class="s m" x="286" y="267.5" text-anchor="middle">R</text>
<text class="s ok" x="426" y="267" text-anchor="end">→ 20</text>
<text class="mono" x="14" y="306">get(1)</text>
<rect class="bx" x="112" y="288" width="28" height="26" rx="4"/>
<text class="s m" x="126" y="305.5" text-anchor="middle">L</text>
<path class="ln" d="M140,301.0 H152"/>
<rect class="bx" x="152" y="288" width="48" height="26" rx="4"/>
<text class="mono" x="176" y="306" text-anchor="middle">3:30</text>
<path class="ln" d="M200,301.0 H212"/>
<rect class="bx" x="212" y="288" width="48" height="26" rx="4"/>
<text class="mono" x="236" y="306" text-anchor="middle">2:20</text>
<path class="ln" d="M260,301.0 H272"/>
<rect class="bx" x="272" y="288" width="28" height="26" rx="4"/>
<text class="s m" x="286" y="305.5" text-anchor="middle">R</text>
<text class="s wa" x="426" y="305" text-anchor="end">→ -1</text>
<text class="s wa" x="14" y="334">size 3 &gt; cap 2: remove left.next (key 1)</text>
</svg>
<figcaption>Each hit or insert moves its key to the right (most recent) end; when size passes 2, the node next to the left dummy goes.</figcaption>
</figure>

The four core operations (Final Round AI):
1. **`get(key)`** — hash-map lookup; miss → `-1`; hit → `remove` + `insert` at MRU, return value.
2. **`put(key, value)`** — if exists, `remove` its node; create new node, `insert` at MRU, store in hash map; if over capacity, remove `left.next` (LRU) from both list and hash map.
3. **`remove(node)`** — "Update the prev and next pointers of the node's neighbors to bypass the node" (`node.prev.next = node.next; node.next.prev = node.prev`) — four pointer assignments.
4. **`insert_at_head(node)`** — "The head.next.prev assignment must happen before the head.next assignment, or you lose the reference to the current first node." Order matters.

<figure class="dg">
<svg viewBox="0 0 440 330" role="img" aria-label="Top: remove(node) sets prev.next to nxt and nxt.prev to prev, two assignments, so the list skips the node. Bottom: insert(node) before the right dummy sets four pointers: 1 prev.next, 2 right.prev, 3 node.next, 4 node.prev."><title>Top: remove(node) sets prev.next to nxt and nxt.prev to prev, two assignments, so the list skips the node. Bottom: insert(node) before the right dummy sets four pointers: 1 prev.next, 2 right.prev, 3 node.next, 4 node.prev.</title><desc>Remove rewires 2 pointers around the node; insert sets 4. The code saves prev and nxt first, so no node is lost.</desc>
<defs><marker id="d212ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">remove(node): 2 assignments</text>
<rect class="bx" x="30" y="96" width="90" height="34" rx="4"/>
<text class="mono" x="75" y="118" text-anchor="middle">prev</text>
<rect class="bxw" x="175" y="96" width="90" height="34" rx="4"/>
<text class="mono" x="220" y="118" text-anchor="middle">node</text>
<rect class="bx" x="320" y="96" width="90" height="34" rx="4"/>
<text class="mono" x="365" y="118" text-anchor="middle">nxt</text>
<path class="ln dash" d="M120,113.0 H175 M265,113.0 H320"/>
<path class="la" d="M75,94 C75,40 365,40 365,92" marker-end="url(#d212ca)"/>
<path class="la" d="M365,132 C365,186 75,186 75,134" marker-end="url(#d212ca)"/>
<text class="s mono ac" x="220" y="44" text-anchor="middle">prev.next = nxt</text>
<text class="s mono ac" x="220" y="194" text-anchor="middle">nxt.prev = prev</text>
<path class="gr" d="M14,208 H426"/>
<text class="h" x="14" y="230">insert(node) before right: 4 assignments</text>
<rect class="bx" x="30" y="268" width="90" height="34" rx="4"/>
<text class="mono" x="75" y="290" text-anchor="middle">prev</text>
<rect class="bxa" x="175" y="268" width="90" height="34" rx="4"/>
<text class="mono" x="220" y="290" text-anchor="middle">node</text>
<rect class="bx" x="320" y="268" width="90" height="34" rx="4"/>
<text class="mono" x="365" y="290" text-anchor="middle">right</text>
<path class="la" d="M120,278 H173" marker-end="url(#d212ca)"/>
<path class="la" d="M265,278 H318" marker-end="url(#d212ca)"/>
<path class="la" d="M320,292 H267" marker-end="url(#d212ca)"/>
<path class="la" d="M175,292 H122" marker-end="url(#d212ca)"/>
<text class="s mono ac" x="147" y="260" text-anchor="middle">1 prev.next</text>
<text class="s mono ac" x="292" y="260" text-anchor="middle">3 node.next</text>
<text class="s mono ac" x="292" y="320" text-anchor="middle">2 right.prev</text>
<text class="s mono ac" x="147" y="320" text-anchor="middle">4 node.prev</text>
</svg>
<figcaption>Remove rewires 2 pointers around the node; insert sets 4. The code saves prev and nxt first, so no node is lost.</figcaption>
</figure>

**Complexity:** **O(1)** time for `get`/`put` (hash-map O(1) lookup; link ops O(1) constant pointer updates); **O(n)** space (hash map + list, each ≤ capacity). "Both get and put run in O(1) average time ... Space complexity is O(n) where n is the cache capacity." (Final Round AI.)

## The brute force (and why it fails)

Store `(key, value)` in a list; on access, pop it and append (move to end); on put when full, `pop(0)` (the first = LRU). "This would result in an O(n) time complexity." (NeetCode.) The hash-map + DLL is the O(1) fix for exactly this O(n) ordering cost.

## The built-in shortcut (the "is this even worth it?" answer)

"Many languages provide a built-in ordered map / dictionary that: Stores key-value pairs; Keeps track of the order in which keys were inserted or recently updated." (NeetCode.)
- **Python:** `OrderedDict` with `move_to_end(key)` on a hit and `popitem(last=False)` to evict the oldest:
  ```python
  def get(self, key):
      if key not in self.cache: return -1
      self.cache.move_to_end(key); return self.cache[key]
  def put(self, key, value):
      if key in self.cache: self.cache.move_to_end(key)
      self.cache[key] = value
      if len(self.cache) > self.cap: self.cache.popitem(last=False)
  ```
- **Java:** `LinkedHashMap(capacity, 0.75f, true)` (accessOrder=true) with `removeEldestEntry` returning `size() > capacity`. Interviewers "frequently follow up with how LinkedHashMap implements access order internally, which brings you back to the doubly linked list mechanics." (Final Round AI.) The built-in is a concise answer; the manual design is what they actually want you to build.

## The bugs that sink the interview (5 from Final Round AI + 3 from NeetCode)

| # | Mistake | Why it fails |
|---|---|---|
| 1 | **Forgetting to update recency on `get`** | "Reads update recency in an LRU cache. They are never passive." A `get` must move its node to MRU, or eviction picks the wrong victim. |
| 2 | **Wrong pointer order in `insert_at_head`** | "You must set `head.next.prev = node` before `head.next = node`. Reversing overwrites the reference to the current first node before you use it." |
| 3 | **Missing the `key` field on Node** | "When you evict the tail.prev node, you need the key to remove it from the hash map. Nodes that store only the value cannot complete the eviction." (NeetCode: "Always store the key in each list node.") |
| 4 | **Off-by-one on the capacity check** | "The eviction check should trigger *after* insertion. Checking before inserting introduces a bug when capacity equals 1." |
| 5 | **Using a singly linked list** | "Singly linked list node removal requires O(n) time to find the predecessor. Doubly linked lists enable O(1) removal from any position." |

Plus NeetCode's pointer-pairing note: on removal you must update *both* `prev.next` and `next.prev`; on insertion *four* pointers (node.prev, node.next, and the two adjacent nodes). Missing any corrupts the list.

## Why it matters (real world)

"Browser history uses it to decide which pages to keep in memory. CPU caches use it at the hardware level for instruction and data locality. CDN servers including Cloudflare and Akamai use LRU eviction to manage which cached responses stay warm at edge nodes." (Final Round AI.)

## Follow-ups interviewers ask (the level separator)

1. **LFU Cache (LeetCode 460):** "Least Frequently Used eviction tracks how many times each key has been accessed and evicts the key with the fewest accesses. LFU requires a hash map of frequencies, where each frequency maps to a doubly linked list of nodes at that frequency."
2. **Thread safety:** "Making LRU Cache thread-safe requires protecting the doubly linked list from concurrent modification ... A ReadWriteLock approach is more efficient, though even reads require moving the accessed node to the head."
3. **TTL-based expiration:** "tracking insertion timestamps and either checking expiration lazily on each get call or running a background thread."
4. **Distributed LRU:** "build an LRU cache across multiple machines ... partitioning strategies using consistent hashing, and the tradeoff between a centralized coordinator like Redis and per-node caches with replication."

## The single fact

**An LRU cache is a *lookup* problem plus an *ordering* problem welded together: a hash map gives O(1) "which node is this key?" and a doubly linked list gives O(1) "move it to most-recent / evict the least-recent", and you need both because neither alone meets the spec (map alone = no order, list alone = O(n) lookup). The canonical build is hash map `key→node` + a doubly linked list with two dummy sentinels (LRU at the head, MRU at the tail) where every `get`/`put` hit moves its node to the tail via a 4-pointer insert and every overflow evicts the head's neighbor (2-pointer remove) and deletes its key from the map. The five live-interview bugs are: forgetting that a `get` updates recency, doing insert pointer updates in the wrong order (lose the current head), omitting the `key` from Node so eviction can't delete the map entry, checking capacity before instead of after insertion (breaks cap=1), and reaching for a singly linked list (O(n) removal). The built-in ordered map (Python `OrderedDict.move_to_end`/`popitem`, Java `LinkedHashMap(accessOrder=true)` with `removeEldestEntry`) is the concise shortcut, but the manual hash-map + doubly-linked-list design is what they want — and its natural extensions (LFU, thread safety, TTL, distributed) are the level separators.**

## What is still missing
- A **worked step-by-step trace** of a specific `get`/`put`/eviction sequence showing pointer states before/after (NeetCode has the code, Final Round AI has the ops, but neither has a single hand-traced `get(1)→put(3,30)`-evicts-1 pointer state diagram). (Lab work.)
- An **LFU implementation** (LeetCode 460) — described as a follow-up, not coded. (Lab / follow-up item.)
- The **Java LinkedHashMap internals** (how access-order=true reorders the internal DLL) — named as a follow-up, not explained. (Lab work.)
- The next item: 214 "Stack fundamentals."

## Next targets
- Item 214: "Stack fundamentals"
- Item 215: "Valid parentheses matching"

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

The four core operations (Final Round AI):
1. **`get(key)`** — hash-map lookup; miss → `-1`; hit → `remove` + `insert` at MRU, return value.
2. **`put(key, value)`** — if exists, `remove` its node; create new node, `insert` at MRU, store in hash map; if over capacity, remove `left.next` (LRU) from both list and hash map.
3. **`remove(node)`** — "Update the prev and next pointers of the node's neighbors to bypass the node" (`node.prev.next = node.next; node.next.prev = node.prev`) — four pointer assignments.
4. **`insert_at_head(node)`** — "The head.next.prev assignment must happen before the head.next assignment, or you lose the reference to the current first node." Order matters.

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

# Hashing, linked lists, stacks & queues

The four linear containers every later pattern is built from. Answers focus on what each structure gives you and what it costs.

### 1. Why are hash map operations O(1) on average, and when do they degrade?

**Answer.** A hash map computes `hash(key) % capacity` to pick a bucket, so lookup, insert and delete touch one bucket instead of scanning. With a good hash and a bounded load factor the buckets stay short, so the expected cost is O(1). It degrades to O(n) when many keys collide in one bucket, which happens with a bad hash or an adversary who knows it. CPython keeps its table at most about two-thirds full, probes with open addressing, and randomizes string hashes per process to make collision attacks harder.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A key is hashed modulo 8 to bucket 3. Bucket 3 holds a chain of two entries, cat with value 3 and dog with value 5. Empty buckets are dashed. A lookup walks the chain and compares keys.">
<defs><marker id="iv02a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Hash map: an array of buckets</text>
<rect class="bxa" x="20" y="40" width="90" height="32" rx="5"/>
<text class="s" x="65" y="61" text-anchor="middle">key "cat"</text>
<text class="s m" x="130" y="61">hash % 8 = 3</text>
<path class="la" d="M110,56 H176 L186,86" marker-end="url(#iv02a)"/>
<rect class="bx" x="20" y="100" width="44" height="34"/>
<rect class="bx" x="68" y="100" width="44" height="34"/>
<rect class="bx" x="116" y="100" width="44" height="34"/>
<rect class="bxa" x="164" y="100" width="44" height="34"/>
<rect class="bx dash" x="212" y="100" width="44" height="34"/>
<rect class="bx dash" x="260" y="100" width="44" height="34"/>
<rect class="bx dash" x="308" y="100" width="44" height="34"/>
<rect class="bx dash" x="356" y="100" width="44" height="34"/>
<text class="s mono m" x="42" y="122" text-anchor="middle">0</text>
<text class="s mono m" x="90" y="122" text-anchor="middle">1</text>
<text class="s mono m" x="138" y="122" text-anchor="middle">2</text>
<text class="s mono" x="186" y="122" text-anchor="middle">3</text>
<text class="s mono m" x="234" y="122" text-anchor="middle">4</text>
<text class="s mono m" x="282" y="122" text-anchor="middle">5</text>
<text class="s mono m" x="330" y="122" text-anchor="middle">6</text>
<text class="s mono m" x="378" y="122" text-anchor="middle">7</text>
<path class="ln" d="M186,134 V166" marker-end="url(#iv02a)"/>
<rect class="bx" x="140" y="170" width="92" height="32" rx="5"/>
<text class="s" x="186" y="191" text-anchor="middle">"cat": 3</text>
<path class="ln" d="M186,202 V232" marker-end="url(#iv02a)"/>
<rect class="bx" x="140" y="236" width="92" height="32" rx="5"/>
<text class="s" x="186" y="257" text-anchor="middle">"dog": 5</text>
<text class="s m" x="250" y="190">lookup walks the chain</text>
<text class="s m" x="250" y="210">and compares keys</text>
<text class="s m" x="20" y="272">Dashed buckets are empty.</text>
</svg>
<figcaption>Keys land in buckets by hash; colliding keys share a bucket and are compared one by one.</figcaption>
</figure>

**Explained in:** [Hash maps & sets](../learn/42-hash-maps-sets.html)

### 2. What does a set give you over a list, and when do you want a dict instead?

**Answer.** A set gives average O(1) membership, insert and delete, plus automatic de-duplication; a list gives O(n) membership but keeps order and allows duplicates. Reach for a set for "have I seen this?" and for set algebra (union, intersection, difference). Reach for a dict when each key also carries a value: a count, an index, a node. Both need hashable keys, so lists and dicts cannot be keys but tuples and frozensets can.

**Explained in:** [Hash maps & sets](../learn/42-hash-maps-sets.html)

### 3. Walk the two-sum family from brute force to optimal.

**Answer.** Brute force checks every pair in O(n²). One pass with a dict goes to O(n): for each x, check whether `target - x` is already in the dict of seen values, then store x with its index. If the array is sorted, opposite-end two pointers give O(n) with O(1) space. The variants are the same skeleton: return indices (dict), return values (two pointers), count pairs (dict of frequencies), or three-sum (sort, fix one, two-pointer the rest).

**Explained in:** [Hash maps & sets](../learn/42-hash-maps-sets.html)

### 4. Reverse a linked list: what are the three pointers, and what breaks without one?

**Answer.** Keep `prev` (already reversed part), `cur` (the node to flip) and `nxt` (the rest of the list). Save `nxt = cur.next` before you set `cur.next = prev`; otherwise you lose the only reference to the rest and the list is truncated. Then advance `prev, cur = cur, nxt`. It is O(n) time and O(1) space, and the new head is `prev` when `cur` becomes None.

**Explained in:** [Linked lists](../learn/43-linked-lists.html)

### 5. Why do fast and slow pointers meet inside a cycle?

**Answer.** Once the slow pointer is inside the cycle, the fast pointer is at most one lap ahead. Each step the fast pointer gains exactly one position on the slow one, so the gap decreases by one and must reach zero; the fast pointer cannot jump over the slow one. If there is no cycle, `fast` or `fast.next` becomes None and the loop ends. Time is O(n), space O(1).

**Explained in:** [Linked lists](../learn/43-linked-lists.html)

### 6. Stack or queue: which do you pick for DFS, BFS, and parsing?

**Answer.** A stack is LIFO, a queue is FIFO. DFS and backtracking use a stack (the call stack or an explicit list), BFS and level-order use a queue, and matching/parsing problems (parentheses, monotonic stack) use a stack. In Python, `list` is a fine stack (`append`, `pop`) but a bad queue (`pop(0)` is O(n)); use `collections.deque` for a queue.

**Explained in:** [Stacks & queues](../learn/44-stacks-queues.html)

### 7. Valid parentheses: what does the stack hold, and what do you check at the end?

**Answer.** Scan left to right. Push an opening bracket; on a closing bracket, pop and check that it matches the opener. The stack holds the openers that are still waiting for a closer. Two failure modes: a mismatched or empty pop, and a non-empty stack at the end (unclosed openers). O(n) time, O(n) space.

**Explained in:** [Stacks & queues](../learn/44-stacks-queues.html)

### 8. How does a min stack return the minimum in O(1)?

**Answer.** Store, with each pushed value, the minimum so far at that point: push `(value, min(value, current_min))`, so the top always carries the answer. A second variant keeps a separate min stack and pushes a new minimum only when the value is ≤ the current one. Both are O(1) for push, pop, top and min, and O(n) space.

**Explained in:** [Stacks & queues](../learn/44-stacks-queues.html)

### 9. Why is "queue built from two stacks" not O(n) per dequeue?

**Answer.** Keep an `in` stack for pushes and an `out` stack for pops. If `out` is empty, move everything from `in` to `out` (which reverses the order), then pop from `out`. Each element is moved at most once from `in` to `out`, so over any sequence of operations the total work is O(n) and each dequeue is amortized O(1). The worst single dequeue is still O(n).

**Explained in:** [Stacks & queues](../learn/44-stacks-queues.html)

### 10. Why does an LRU cache need both a hash map and a doubly linked list?

**Answer.** The map answers "where is key k?" in O(1); the linked list answers "which key was used least recently?" in O(1) because the least recently used node sits at the tail. Neither alone does both: a map has no recency order, and a list has no key lookup. A node is moved to the front on every access, and eviction unlinks the tail. All operations are O(1) on average, O(capacity) space.

**Explained in:** [Linked lists](../learn/43-linked-lists.html)

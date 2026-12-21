# 197 — Prereq: Python containers (list, dict, set, deque, heapq)

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Before touching a DSA problem in Python, you need to know **which of the five core containers solves each sub-problem, and what each operation costs**. This is a prerequisite summary — the vocabulary of the Linear Structures group (arrays, hashing, lists, stacks & queues). The five containers are: **list**, **dict**, **set**, **collections.deque**, and **heapq**. Each is a different shape of structure with a different "sweet spot," and the wrong choice is the most common source of a TLE in a Python interview (an O(n) list `pop(0)` loop where an O(1) deque `popleft()` was needed, or an O(n) `in` scan on a list where an O(1) set `in` test was available).

### The authoritative complexity table

The Python docs publish the operation-by-operation complexity for the three core containers. This is the table you are expected to know by heart:

**list** (a dynamic array — fast in the back, slow in the front):
- Append: **O(1)** amortized (the workhorse — use `append`, not `insert(0, x)`)
- Get/set item `l[k]`: **O(1)**
- `l.pop()` (end): **O(1)** amortized
- `l.insert(0, x)` / `l.pop(0)` / `del l[k]` / `l.insert(k, x)`: **O(n − k)** — this is the "front is expensive" trap (amortized note: "An individual operation may occasionally be O(n) when the underlying storage is resized, but this cost is spread over many operations")
- `l.sort()`: **O(n log n)**
- `x in l`: **O(n)** — linear scan, no hashing
- `min`/`max`: **O(n)**
- Copy / extend: **O(n)**

<figure class="dg">
<svg viewBox="0 0 420 306" role="img" aria-label="Three rows of slots. list.append writes x into the next free slot, O(1). list.pop(0) removes a and moves b, c, d and e one slot left, 4 moves, O(n). deque.popleft removes a and only moves the left-end marker from a to b, so nothing shifts, O(1)."><title>Three rows of slots. list.append writes x into the next free slot, O(1). list.pop(0) removes a and moves b, c, d and e one slot left, 4 moves, O(n). deque.popleft removes a and only moves the left-end marker from a to b, so nothing shifts, O(1).</title><desc>A list keeps items packed from slot 0, so taking the first one shifts all the rest; a deque only moves its left-end marker.</desc>
<defs><marker id="d196a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d196b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d196c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="220" y="22" text-anchor="middle">Back is cheap, front is not</text>
<text class="s" x="20" y="52">list.append(x): write one free slot</text>
<text class="s ok" x="400" y="52" text-anchor="end">O(1)</text>
<rect class="bxa" x="70" y="60" width="36" height="30"/>
<text class="mono" x="88" y="80" text-anchor="middle">a</text>
<rect class="bxa" x="106" y="60" width="36" height="30"/>
<text class="mono" x="124" y="80" text-anchor="middle">b</text>
<rect class="bxa" x="142" y="60" width="36" height="30"/>
<text class="mono" x="160" y="80" text-anchor="middle">c</text>
<rect class="bxa" x="178" y="60" width="36" height="30"/>
<text class="mono" x="196" y="80" text-anchor="middle">d</text>
<rect class="bxa" x="214" y="60" width="36" height="30"/>
<text class="mono" x="232" y="80" text-anchor="middle">e</text>
<rect class="bxo" x="250" y="60" width="36" height="30"/>
<text class="mono" x="268" y="80" text-anchor="middle">x</text>
<rect class="gr" x="286" y="60" width="36" height="30"/>
<rect class="gr" x="322" y="60" width="36" height="30"/>
<text class="s" x="20" y="124">list.pop(0): every other item moves left</text>
<text class="s wa" x="400" y="124" text-anchor="end">O(n)</text>
<rect class="bxw" x="70" y="132" width="36" height="30"/>
<text class="mono" x="88" y="152" text-anchor="middle">a</text>
<rect class="bxa" x="106" y="132" width="36" height="30"/>
<text class="mono" x="124" y="152" text-anchor="middle">b</text>
<rect class="bxa" x="142" y="132" width="36" height="30"/>
<text class="mono" x="160" y="152" text-anchor="middle">c</text>
<rect class="bxa" x="178" y="132" width="36" height="30"/>
<text class="mono" x="196" y="152" text-anchor="middle">d</text>
<rect class="bxa" x="214" y="132" width="36" height="30"/>
<text class="mono" x="232" y="152" text-anchor="middle">e</text>
<rect class="gr" x="250" y="132" width="36" height="30"/>
<rect class="gr" x="286" y="132" width="36" height="30"/>
<rect class="gr" x="322" y="132" width="36" height="30"/>
<path class="lw" d="M124,166 q-18,14 -34,2" marker-end="url(#d196a)"/>
<path class="lw" d="M160,166 q-18,14 -34,2" marker-end="url(#d196a)"/>
<path class="lw" d="M196,166 q-18,14 -34,2" marker-end="url(#d196a)"/>
<path class="lw" d="M232,166 q-18,14 -34,2" marker-end="url(#d196a)"/>
<text class="s wa" x="260" y="186">4 moves</text>
<text class="s" x="20" y="220">deque.popleft(): left end just moves</text>
<text class="s ok" x="400" y="220" text-anchor="end">O(1)</text>
<rect class="ln dash" x="70" y="228" width="36" height="30"/>
<text class="mono m" x="88" y="248" text-anchor="middle">a</text>
<rect class="bxa" x="106" y="228" width="36" height="30"/>
<text class="mono" x="124" y="248" text-anchor="middle">b</text>
<rect class="bxa" x="142" y="228" width="36" height="30"/>
<text class="mono" x="160" y="248" text-anchor="middle">c</text>
<rect class="bxa" x="178" y="228" width="36" height="30"/>
<text class="mono" x="196" y="248" text-anchor="middle">d</text>
<rect class="bxa" x="214" y="228" width="36" height="30"/>
<text class="mono" x="232" y="248" text-anchor="middle">e</text>
<rect class="gr" x="250" y="228" width="36" height="30"/>
<rect class="gr" x="286" y="228" width="36" height="30"/>
<rect class="gr" x="322" y="228" width="36" height="30"/>
<path class="la" d="M88,278 V262" marker-end="url(#d196b)"/>
<path class="lo" d="M124,278 V262" marker-end="url(#d196c)"/>
<text class="s m" x="88" y="294" text-anchor="middle">old left</text>
<text class="s ok" x="136" y="294" text-anchor="start">new left</text>
<text class="s ok" x="400" y="294" text-anchor="end">no item moves</text>
</svg>
<figcaption>A list keeps items packed from slot 0, so taking the first one shifts all the rest; a deque only moves its left-end marker.</figcaption>
</figure>

**tuple** (immutable list):
- Get item, get slice: **O(1)** / **O(j − i)**
- `x in t`: **O(n)**
- Iteration: **O(n)**

**dict** (a hash map — key → value, O(1) on every core op):
- `key in d`, get `d[key]`/`d.get(key)`: **O(1)**
- Set `d[key] = value`: **O(1)** amortized
- Delete `del d[key]` / `d.pop(key)`: **O(1)**
- `len(d)`, iteration: **O(1)** / **O(n)**

**set** (a hash set — unique values, O(1) membership):
- `x in s`, `s.add(x)`, `s.discard(x)`, `s.remove(x)`: **O(1)**
- `len(s)`: **O(1)**
- Union/intersection/difference: **O(len(s1)+len(s2))** / **O(min(len(s1),len(s2)))** / **O(len(s1))**

## The conceptual layer

The tutorial explains *what* each is, which is what lets you pick one:

- **list** is an ordered, mutable sequence. You use it for *sequence* problems where you need index access, ordering, or appending at the end. Its `in` is a slow linear scan — so "is this value in the collection?" on a list is O(n).
- **set** is "an unordered collection with no duplicate elements." Its two jobs: **membership testing** (`x in s` is "fast membership testing") and **eliminating duplicate entries**. The set operators (`-`, `|`, `&`, `^`) do the set algebra in near-linear time. Use a set when the answer to "have I seen this before?" is O(1), or when you need unique values / duplicates removed.
- **dict** is "a set of key: value pairs, with the requirement that the keys are unique." Its main operations are "storing a value with some key and extracting the value given the key" — both O(1). Keys must be immutable (strings, numbers, tuples of immutables; **not** lists, because "lists can be modified in place"). Use a dict when you need "look up the value for this key" — the workhorse of DSA (hashing, counting, two-sum, grouping).

<figure class="dg">
<svg viewBox="0 0 440 276" role="img" aria-label="Searching for 7. In the list 5, 9, 2, 7 the scan checks 5, then 9, then 2, then 7: 4 checks, O(n). In the set, hash of 7 points straight to slot 7 of an 8-slot table, one check, O(1) on average."><title>Searching for 7. In the list 5, 9, 2, 7 the scan checks 5, then 9, then 2, then 7: 4 checks, O(n). In the set, hash of 7 points straight to slot 7 of an 8-slot table, one check, O(1) on average.</title><desc>A list has to scan; a set jumps straight to the slot its hash points to (the table is simplified here).</desc>
<defs><marker id="d196d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="220" y="22" text-anchor="middle">Is 7 in it? list vs set</text>
<text class="s" x="20" y="52">list [5, 9, 2, 7]: check items one by one</text>
<rect class="bxa" x="60" y="62" width="44" height="30"/>
<text class="mono" x="82" y="82" text-anchor="middle">5</text>
<text class="s m" x="82" y="110" text-anchor="middle">#1</text>
<rect class="bxa" x="104" y="62" width="44" height="30"/>
<text class="mono" x="126" y="82" text-anchor="middle">9</text>
<text class="s m" x="126" y="110" text-anchor="middle">#2</text>
<rect class="bxa" x="148" y="62" width="44" height="30"/>
<text class="mono" x="170" y="82" text-anchor="middle">2</text>
<text class="s m" x="170" y="110" text-anchor="middle">#3</text>
<rect class="bxo" x="192" y="62" width="44" height="30"/>
<text class="mono" x="214" y="82" text-anchor="middle">7</text>
<text class="s ok" x="214" y="110" text-anchor="middle">#4</text>
<text class="s wa" x="250" y="82">4 checks = n</text>
<text class="s wa" x="250" y="100">O(n)</text>
<text class="s" x="20" y="138">set {5, 9, 2, 7}: hash picks the slot</text>
<rect class="bxa" x="20" y="162" width="80" height="30" rx="5"/>
<text class="s mono" x="60" y="182" text-anchor="middle">hash(7)</text>
<rect class="gr" x="140" y="162" width="34" height="30"/>
<text class="s m" x="157" y="210" text-anchor="middle">0</text>
<rect class="bx" x="174" y="162" width="34" height="30"/>
<text class="mono" x="191" y="182" text-anchor="middle">9</text>
<text class="s m" x="191" y="210" text-anchor="middle">1</text>
<rect class="bx" x="208" y="162" width="34" height="30"/>
<text class="mono" x="225" y="182" text-anchor="middle">2</text>
<text class="s m" x="225" y="210" text-anchor="middle">2</text>
<rect class="gr" x="242" y="162" width="34" height="30"/>
<text class="s m" x="259" y="210" text-anchor="middle">3</text>
<rect class="gr" x="276" y="162" width="34" height="30"/>
<text class="s m" x="293" y="210" text-anchor="middle">4</text>
<rect class="bx" x="310" y="162" width="34" height="30"/>
<text class="mono" x="327" y="182" text-anchor="middle">5</text>
<text class="s m" x="327" y="210" text-anchor="middle">5</text>
<rect class="gr" x="344" y="162" width="34" height="30"/>
<text class="s m" x="361" y="210" text-anchor="middle">6</text>
<rect class="bxo" x="378" y="162" width="34" height="30"/>
<text class="mono" x="395" y="182" text-anchor="middle">7</text>
<text class="s m" x="395" y="210" text-anchor="middle">7</text>
<path class="la" d="M100,177 C124,150 358,146 395,160" marker-end="url(#d196d)"/>
<text class="s m" x="276" y="232" text-anchor="middle">slot index (simplified table)</text>
<text class="s ok" x="20" y="262">1 check on average: O(1)</text>
</svg>
<figcaption>A list has to scan; a set jumps straight to the slot its hash points to (the table is simplified here).</figcaption>
</figure>

## The two extra containers

- **deque** (`collections.deque`) — "a generalization of stacks and queues... Deques support thread-safe, memory efficient appends and pops from either side of the deque with approximately the same *O*(1) performance in either direction." This is the container for **queues, stacks, sliding windows, and "remove from the front" problems**. The decisive line is why: "Though list objects support similar operations, they are optimized for fast fixed-length operations and incur *O*(*n*) memory movement costs for `pop(0)` and `insert(0, v)`." So: a plain list is O(n) to remove from the front; a deque is O(1). A bounded `maxlen` deque is a ready-made sliding window ("a corresponding number of items are discarded from the opposite end").
- **heapq** — a min-heap priority queue stored in a list, satisfying the heap property ("In a min heap, the key of P is less than or equal to the key of C," so **the smallest value is always at `heap[0]`**). Operations: `heapify(x)` **O(n)** linear build (not O(n log n)), `heappush` **O(log n)**, `heappop` **O(log n)** (removes/returns the min), `heapreplace` **O(log n)**, and `heapreplace`/`heappushpop` for a fixed-size top-k. It is "one maximally efficient implementation of... a priority queue" and it is the tool for **top-k / kth-smallest / k-way-merge / Dijkstra** problems. "The k-smallest element in a given heap can be found in O(k) time." The Python `heapq` module "implements a priority queue using a binary heap" and "exposes a heapreplace function to support k-way merging."

<figure class="dg">
<svg viewBox="0 0 440 338" role="img" aria-label="heapify turns 5, 3, 8, 1, 4 into the list 1, 3, 8, 5, 4. As a tree, 1 is the root with children 3 and 8, and 3 has children 5 and 4: every parent is smaller than or equal to its children. The children of index i sit at 2i+1 and 2i+2. heappop returns 1 and leaves 3, 4, 8, 5."><title>heapify turns 5, 3, 8, 1, 4 into the list 1, 3, 8, 5, 4. As a tree, 1 is the root with children 3 and 8, and 3 has children 5 and 4: every parent is smaller than or equal to its children. The children of index i sit at 2i+1 and 2i+2. heappop returns 1 and leaves 3, 4, 8, 5.</title><desc>The heap is just a list read as a tree: the smallest value is always at index 0, and each parent is no larger than its two children.</desc>
<text class="h" x="220" y="22" text-anchor="middle">heapify([5, 3, 8, 1, 4])</text>
<path class="ln" d="M220,74 L140,96"/>
<path class="ln" d="M220,74 L300,96"/>
<path class="ln" d="M140,128 L100,150"/>
<path class="ln" d="M140,128 L180,150"/>
<circle class="bxo" cx="220" cy="58" r="16"/>
<text class="mono" x="220" y="63" text-anchor="middle">1</text>
<text class="s m" x="242" y="48">[0]</text>
<circle class="bxa" cx="140" cy="112" r="16"/>
<text class="mono" x="140" y="117" text-anchor="middle">3</text>
<text class="s m" x="162" y="102">[1]</text>
<circle class="bxa" cx="300" cy="112" r="16"/>
<text class="mono" x="300" y="117" text-anchor="middle">8</text>
<text class="s m" x="322" y="102">[2]</text>
<circle class="bxa" cx="100" cy="166" r="16"/>
<text class="mono" x="100" y="171" text-anchor="middle">5</text>
<text class="s m" x="122" y="156">[3]</text>
<circle class="bxa" cx="180" cy="166" r="16"/>
<text class="mono" x="180" y="171" text-anchor="middle">4</text>
<text class="s m" x="202" y="156">[4]</text>
<text class="s m" x="220" y="206" text-anchor="middle">stored as a plain list:</text>
<rect class="bxo" x="130" y="214" width="36" height="30"/>
<text class="mono" x="148" y="234" text-anchor="middle">1</text>
<text class="s m" x="148" y="260" text-anchor="middle">0</text>
<rect class="bxa" x="166" y="214" width="36" height="30"/>
<text class="mono" x="184" y="234" text-anchor="middle">3</text>
<text class="s m" x="184" y="260" text-anchor="middle">1</text>
<rect class="bxa" x="202" y="214" width="36" height="30"/>
<text class="mono" x="220" y="234" text-anchor="middle">8</text>
<text class="s m" x="220" y="260" text-anchor="middle">2</text>
<rect class="bxa" x="238" y="214" width="36" height="30"/>
<text class="mono" x="256" y="234" text-anchor="middle">5</text>
<text class="s m" x="256" y="260" text-anchor="middle">3</text>
<rect class="bxa" x="274" y="214" width="36" height="30"/>
<text class="mono" x="292" y="234" text-anchor="middle">4</text>
<text class="s m" x="292" y="260" text-anchor="middle">4</text>
<text class="s" x="220" y="282" text-anchor="middle">children of [i] are [2i+1] and [2i+2]</text>
<text class="s ok" x="220" y="306" text-anchor="middle">heappop → 1, list becomes [3, 4, 8, 5]</text>
<text class="s m" x="220" y="326" text-anchor="middle">O(log n): fix one path from root to leaf</text>
</svg>
<figcaption>The heap is just a list read as a tree: the smallest value is always at index 0, and each parent is no larger than its two children.</figcaption>
</figure>

## Which container for which problem (the decision guide)

This is the part the item actually teaches. Given a DSA sub-task, the mapping is:

| Need | Container | Why (the O-fact) |
|---|---|---|
| Ordered sequence, index access, append at end | **list** | `l[k]` O(1), `append` O(1) amortized |
| "Is x in the collection?" (fast membership) | **set** | `x in s` O(1) (vs. O(n) on list) |
| "Look up value by key" / count frequencies / group | **dict** | `d[key]` O(1) get/set/delete |
| Remove from front / FIFO queue / sliding window | **deque** | `popleft`/`appendleft` O(1) (list `pop(0)` is O(n)) |
| Repeatedly pop the smallest/largest, top-k, kth smallest | **heapq** | `heappop` O(log n), `heap[0]` is the min, `heapify` O(n) |
| Unordered unique values / dedupe | **set** | no-duplicates + O(1) membership |
| Fixed-size "last k" window | bounded **deque** (`maxlen=k`) | discards oldest automatically |
| Sorted access / order statistics without a heap | **list** + `sort()` | `l[k]` O(1) after sort O(n log n) |

## The single fact

**The five Python containers are five different O-facts: list = O(1) at the end + O(1) index but O(n) at the front + O(n) membership; dict = O(1) key lookup (the hash-map workhorse); set = O(1) membership + dedupe; deque = O(1) at *both* ends (the queue/sliding-window fix for list's O(n) front); heapq = O(log n) push/pop with the min always at index 0 (the priority-queue / top-k tool). The DSA skill is matching each sub-task to the container whose O-fact fits it — and the most common TLE comes from using a list where a deque or set was O(1).**

## What is still missing

- A worked set of small problems where the *wrong* container causes a TLE and the *right* one saves it (e.g. "remove from front" → list O(n) vs. deque O(1)) — lab work.
- The hash-table internals of dict/set (already covered in items 23–24, Python & Scientific Computing).
- The linked-list container (the "Lists" leaf in the Linear Structures group is not yet written as its own item — the group's leaf structure lists "Stacks & Queues" and "Hash maps & sets" next; a dedicated singly-linked-list / two-pointer-lists item is a candidate follow-up).
- The next item: 198 "Dynamic arrays and amortized appends" (ties directly to list's O(1) amortized append).

## Next targets

- Item 198: "Dynamic arrays and amortized appends"
- Item 199: "Prefix sums and difference arrays"

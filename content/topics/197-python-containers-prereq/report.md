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

## The two extra containers

- **deque** (`collections.deque`) — "a generalization of stacks and queues... Deques support thread-safe, memory efficient appends and pops from either side of the deque with approximately the same *O*(1) performance in either direction." This is the container for **queues, stacks, sliding windows, and "remove from the front" problems**. The decisive line is why: "Though list objects support similar operations, they are optimized for fast fixed-length operations and incur *O*(*n*) memory movement costs for `pop(0)` and `insert(0, v)`." So: a plain list is O(n) to remove from the front; a deque is O(1). A bounded `maxlen` deque is a ready-made sliding window ("a corresponding number of items are discarded from the opposite end").
- **heapq** — a min-heap priority queue stored in a list, satisfying the heap property ("In a min heap, the key of P is less than or equal to the key of C," so **the smallest value is always at `heap[0]`**). Operations: `heapify(x)` **O(n)** linear build (not O(n log n)), `heappush` **O(log n)**, `heappop` **O(log n)** (removes/returns the min), `heapreplace` **O(log n)**, and `heapreplace`/`heappushpop` for a fixed-size top-k. It is "one maximally efficient implementation of... a priority queue" and it is the tool for **top-k / kth-smallest / k-way-merge / Dijkstra** problems. "The k-smallest element in a given heap can be found in O(k) time." The Python `heapq` module "implements a priority queue using a binary heap" and "exposes a heapreplace function to support k-way merging."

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

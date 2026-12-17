# 218 — Queue and deque

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A **queue** is a linear data structure that serves items in the order they arrived: **FIFO**, First In, First Out. "Items are added (we call this 'enqueue') at one end - the 'rear', and removed ('dequeue') from the other end - the 'front', following the principle of 'First In First Out' (FIFO)." (interviewing.io: https://interviewing.io/queue-interview-questions). "You add at the back (*enqueue*) and remove from the front (*dequeue*)." (VizLearn: https://vizlearn.in/dsa/queues.html). Two pointers define it: "**Front pointer: points to the element which was inserted at the first and still present in the list. Rear pointer: points to the element inserted last.**" (Medium: https://medium.com/swlh/stacks-and-queues-f281aa5462cf). The queue's four basic operations are **enqueue** (add to back), **dequeue** (remove from front), **peek** (look at front), **is_empty** — all O(1); search is O(n); space is O(n).

The contrast that defines the lane: a **stack** is LIFO (last in, first out, one end only) — items 214–217; a **queue** is FIFO (first in, first out, two ends, one add side, one remove side). "Unlikely to a queue, a stack follows the LIFO principle – the last element added to the stack is the first element removed." (interviewing.io.) This is the flip side of everything in 214–217: same linear container, opposite end-access rule.

## Why the naive implementation is wrong (the O(n) dequeue bug)

The single most common queue bug: building a queue on a plain Python list. "**If you implement a queue as a plain array and dequeue by removing element 0, every dequeue shifts all remaining elements down one position — that is O(n), not O(1).** Real implementations avoid this. A linked list with head and tail pointers gives O(1) at both ends. Or you keep the array and move *pointers* instead of data, which leads directly to the circular queue." (VizLearn.) "**A list is the wrong choice.** `list.pop(0)` shifts every remaining element, so it is O(n), and a loop dequeuing n items becomes O(n²). This is the single most common queue performance bug, and it is easy to miss because the code looks correct and works on small inputs." (VizLearn.) VizLearn proves it with a timing loop over 50,000 items ("the O(n) is a measurement, not a claim"); raising N to 200,000 shows the list version ~16× slower than the deque, not 4× (the quadratic gap).

## The Python rule: `collections.deque`, not a list

"In Python, use `collections.deque` and not a list." Code (VizLearn):
```
from collections import deque
q = deque()
q.append(1)          # enqueue at the back
q.append(2)
q.popleft()          # 1 - dequeue from the front, O(1)
```
`deque` "is implemented as a doubly linked list of fixed-size blocks, giving O(1) at both ends with far better cache behaviour than one node per element." (VizLearn.) Medium cites the CPython source for the same: "Python's deque objects are implemented as doubly-linked lists, which gives them O(1) time complexity for enqueuing and dequeuing elements, but O(n) time complexity for randomly accessing elements in the middle of the queue." (Medium.) Because both ends are equally fast, a deque doubles as a stack **and** a queue (Medium demos both: `s1.append(5)` / `s1.pop()` as a stack; `q1.appendleft(1)` / `q1.pop()` as a queue — the post uses the appendleft/pop form, which is FIFO but less idiomatic than the conventional `append`/`popleft()`).

## The insight that matters most: the data structure is the traversal order

Swap the data structure and the algorithm changes, without another line of code. "Swap a stack for a queue in a graph traversal and depth-first search becomes breadth-first, without changing another line." (VizLearn.) "Take from the **end** (stack, LIFO) → you dive deep down one branch first. That is **depth-first search**. Take from the **front** (queue, FIFO) → you sweep level by level. That is **breadth-first search**. One data-structure choice completely changes the traversal order — and with it, **whether the algorithm finds the shortest path. BFS does; DFS does not.**" (VizLearn.) "Breadth-first search must process all nodes at distance 1 before any at distance 2. A queue's first-in-first-out order produces exactly that: neighbours added later are processed later, so exploration proceeds in rings." (VizLearn.) The canonical BFS (VizLearn / Medium both give it):
```
def bfs(graph, start):
    visited = {start}
    q = deque([start])
    while q:
        node = q.popleft()
        for nbr in graph[node]:
            if nbr not in visited:
                visited.add(nbr)
                q.append(nbr)
    return visited
```
"Swap `popleft()` for `pop()` and the same code becomes depth-first search. The data structure *is* the algorithm's traversal order." (VizLearn.)

## The circular buffer (the ring): move pointers, not data

The second implementation (besides a linked list with head/tail) is a **fixed-size array with two indices that wrap via modulo**. "The modulo is what makes the buffer circular: index 4 of a 4-slot ring is index 0. Writing past the end wraps to the space the front has already vacated." "Dequeuing moves a pointer instead of moving data. That is the whole idea — the same fixed block of memory is reused forever, which is why ring buffers run in device drivers and audio pipelines." "A ring must track size separately: **head and tail meeting is ambiguous between full and empty.** Getting this wrong silently overwrites the oldest entry." (All VizLearn.) This is the "move pointers, not data" fix — the array version keeps the fixed block but advances `head`/`tail` instead of shifting elements, which is exactly what a plain-list pop(0) wastes.

## Variants worth knowing

- **Deque** (double-ended queue) — add/remove at both ends; can act as either a stack or a queue. (VizLearn.)
- **Priority queue** — serves the *highest priority* item rather than the oldest; built on a heap; the engine behind Dijkstra and A*. (VizLearn.)
- **Blocking queue** — waits when empty or full; the standard tool for passing work between threads. (VizLearn.)
- **Ring buffers / XOR-deques** — the advanced "recent activity in fixed memory" and memory-saving forms (interviewing.io, citing Wikipedia circular buffer / XOR linked list).

## The deque: strictly more general than a stack or a queue

"A stack lets you touch one end. A queue gives you the other. Both are principled, constrained, and will not negotiate. Then you hit a problem that needs both ends active at the same time. **The deque (pronounced 'deck,' short for double-ended queue) supports O(1) push and pop at both ends.** It is strictly more general than either a stack or a queue. You can simulate both with one." (spacecomplexity: https://spacecomplexity.ai/blog/deque-data-structure). The six operations: `push_front`, `push_back`, `pop_front`, `pop_back` all O(1), plus `peek_front` / `peek_back`. "If your problem only touches one end, use a stack or queue. **A deque where you only ever use one side is just a stack wearing a trench coat.**"

**Two implementations, one trade-off:**
- **Doubly-linked list:** O(1) end ops; pointer overhead + poor cache behavior (nodes scattered on the heap).
- **Circular array / ring buffer:** O(1) amortized, cache-friendly, no pointer chasing — "the smarter implementation for most use cases." "The key insight of the ring buffer: **instead of shifting elements, you move the indices.** ... No element ever moves. The positions are all bookkeeping." (spacecomplexity.)

**Language APIs (which to call in an interview):** Python `collections.deque` = doubly-linked list of fixed-size blocks (~64 pointers each); Java `ArrayDeque` = resizable circular array; C++ `std::deque` = chunked scheme with non-contiguous segments (O(1) ends, worse cache during iteration). "For interviews, you do not need to know the internals. You need to know which API to call." (spacecomplexity.)

**The JavaScript trap (the JS version of the pop(0) bug):** "JavaScript's `array.shift()` and `array.unshift()` are O(n). Every call shifts every element by one index. This is the kind of thing that works fine in your test cases and detonates at n = 10^5." Fix: "track a `left` index variable and increment it instead of calling `shift()`." (spacecomplexity.)

## The interview pattern that proves the deque matters: sliding window maximum

The problem that makes the two-ended advantage concrete — a deque acting as queue **and** stack at once. "Problem: given an array and a window size k, return the maximum element in each window as it slides across the array. Brute force is O(n x k): scan k elements per window. With n = 10^5 and k = 10^4, that is 10^9 operations. ... **The deque solution is O(n): each element enters and leaves the deque exactly once.**" The monotonic deque algorithm (spacecomplexity):
1. Pop from the front any index outside the current window.
2. Pop from the back any index whose value is smaller than the new element (they can never be the window max — the new element is larger and expires later).
3. Push the new index to the back.
4. The front holds the index of the current window's maximum.
"The deque acts as a queue (removing expired windows from the front via `popleft`) and a stack (removing dominated elements from the back via `pop`) at the same time. **A pure queue cannot do the back removal. A pure stack cannot do the front expiration.**" (spacecomplexity.) LeetCode 239 is the canonical starting problem.

## When to use a queue, and what to say in the interview (interviewing.io)

Five levers, from the coaching page:
1. **Graph algorithms** — BFS and level-order traversal are *specifically* queue-driven (the first node discovered is the first explored, so exploration proceeds level by level). "Unlike DFS that utilizes a stack (or recursion) for traversal, BFS specifically employs a queue."
2. **Sliding window** — a rolling window of fixed size is a natural queue / deque setup (with the caveat that many sliding-window problems are better solved with a simple array + two-pointers).
3. **Implementation choice** — a singly-linked list (saves memory, simpler) unless backward traversal is required (doubly-linked).
4. **Optimality** — question whether a queue is necessary at all; two-pointers on a plain array often beat a queue for sliding windows.
5. **Advanced** — ring buffers ("recent activity in a fixed amount of memory") and XOR-deques earn extra points.

And the four things to *say*: discuss complexity **per underlying structure** (array vs linked list), ask **clarifying questions** (bounded or unbounded? max size? element types? constraints?), demonstrate **use-case knowledge** (BFS, level-order, sliding window, linked-list choice), and **consider optimal solutions** (a simpler array + two-pointers may beat a queue).

**Common mistakes in queue answers:** (a) treating a Python list as a queue (pop(0) O(n) — the single most common bug, now the central warning of VizLearn); (b) not clarifying bounded vs unbounded; (c) reaching for a queue when a two-pointer array suffices; (d) forgetting the deque's two-ended nature when the problem needs front-insertion and back-expiration (the sliding-window case).

**The four canonical queue interview questions** (interviewing.io): Walls and Gates (MEDIUM, multi-source BFS distance fill); Even Odd Tree (MEDIUM, level-order verification); Infinite Binary Print (EASY, level-order over a value tree); Transformation Dictionary (HARD, BFS over word-space). **Adjacent topics:** Linked Lists, Arrays, BFS, Stacks.

## The two classic problems (Medium: balanced parentheses + BFS with a queue)

1. **Balanced parentheses (the stack side of the lane, item 215):** push openers, pop closers, reject on empty-stack pop or leftover stack. Full code in Medium. (This is the LIFO problem that pairs with the FIFO lane; the deque item closes the loop because the deque can do either.)
2. **BFS with a queue:** root in a deque, dequeue / print / enqueue children, loop until empty. Full code in Medium (the post's form appends children to the left, which is the same FIFO sweep in reverse orientation — the conventional `append`/`popleft` idiom is what VizLearn and the Python docs use).

## Complexity

Enqueue / dequeue / peek / is_empty all **O(1)** (linked-list head/tail or deque or circular buffer); search **O(n)**; space **O(n)** (VizLearn). The deque adds four more O(1) end ops with the same space bound (spacecomplexity). The only real performance risk is the *implementation choice*: a plain list is O(n) per dequeue (O(n²) to drain), which is why the rule "use `deque` in Python" is non-negotiable (VizLearn). The monotonic-deque sliding-window-max is O(n) time / O(n) space — each element enters and leaves exactly once, versus O(n×k) brute (spacecomplexity).

## The single fact

**A queue is FIFO: enqueue at the back, dequeue from the front, so the oldest item is served first — and the data structure *is* the traversal order, because taking pending nodes from the front (queue, FIFO) sweeps level-by-level (BFS, finds shortest paths) while taking from the end (stack, LIFO) dives deep (DFS, does not). The implementation must not shift data: a plain Python list is O(n) per dequeue (`pop(0)` shifts everything, O(n²) to drain — the single most common queue bug), so you use a doubly-linked list with head/tail, a fixed-size array with head/tail indices that wrap via modulo (a ring buffer, which also needs a separate size because head==tail is ambiguous between full and empty), or — in Python — `collections.deque`, a doubly-linked list of blocks giving O(1) at both ends. A deque extends a queue by also allowing O(1) push/pop at the front, making it strictly more general (it can be both a stack and a queue), and it is the right tool exactly when both ends are active at once — the canonical proof being the monotonic-deque sliding-window maximum, where the deque acts as a queue (expire old indices from the front) and a stack (drop dominated elements from the back) simultaneously, each element entering and leaving exactly once in O(n). In an interview, the mastery signals are: state the O(1)-per-op model, clarify bounded vs unbounded, pick the underlying structure for its complexity (linked list vs circular array), know BFS is the queue's home, know the deque / sliding-window-max pattern, and reach for a deque only when both ends are actually used.**

## What is still missing
- A **from-scratch deque class** (front/back pointers + resize) written in full — the two implementations are explained (spacecomplexity) but not coded here. (Lab work.)
- A **worked monotonic-deque trace** on a small array (spacecomplexity has the algorithm; a line-by-line index trace is a small lab exercise). (Lab work.)
- The **Walls and Gates / Transformation Dictionary** solutions (named by interviewing.io, not implemented). (Next lane.)
- The next item: 219 onward.

## Next targets
- Item 219 onward (continue the Stacks & queues lane).

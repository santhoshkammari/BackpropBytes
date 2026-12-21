# 218 — Queue and deque

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A **queue** is a linear data structure that serves items in the order they arrived: **FIFO**, First In, First Out. "Items are added (we call this 'enqueue') at one end - the 'rear', and removed ('dequeue') from the other end - the 'front', following the principle of 'First In First Out' (FIFO)." (interviewing.io: https://interviewing.io/queue-interview-questions). "You add at the back (*enqueue*) and remove from the front (*dequeue*)." (VizLearn: https://vizlearn.in/dsa/queues.html). Two pointers define it: "**Front pointer: points to the element which was inserted at the first and still present in the list. Rear pointer: points to the element inserted last.**" (Medium: https://medium.com/swlh/stacks-and-queues-f281aa5462cf). The queue's four basic operations are **enqueue** (add to back), **dequeue** (remove from front), **peek** (look at front), **is_empty** — all O(1); search is O(n); space is O(n).

The contrast that defines the lane: a **stack** is LIFO (last in, first out, one end only) — items 214–217; a **queue** is FIFO (first in, first out, two ends, one add side, one remove side). "Unlikely to a queue, a stack follows the LIFO principle – the last element added to the stack is the first element removed." (interviewing.io.) This is the flip side of everything in 214–217: same linear container, opposite end-access rule.

<figure class="dg">
<svg viewBox="0 0 440 232" role="img" aria-label="Queue: items 1, 2, 3 in a row; enqueue adds at the rear on the right, dequeue removes 1 from the front on the left. Stack: items 1, 2, 3; push and pop both happen at the top on the right, so pop removes 3."><title>Queue: items 1, 2, 3 in a row; enqueue adds at the rear on the right, dequeue removes 1 from the front on the left. Stack: items 1, 2, 3; push and pop both happen at the top on the right, so pop removes 3.</title><desc>A queue adds at one end and removes at the other (FIFO); a stack adds and removes at the same end (LIFO).</desc>
<defs><marker id="d217aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d217ao" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Queue (FIFO) vs stack (LIFO)</text>
<text class="s m" x="14" y="48">queue</text>
<rect class="bx" x="150" y="60" width="40" height="30" rx="4"/>
<text class="mono" x="170" y="80" text-anchor="middle">1</text>
<rect class="bx" x="194" y="60" width="40" height="30" rx="4"/>
<text class="mono" x="214" y="80" text-anchor="middle">2</text>
<rect class="bx" x="238" y="60" width="40" height="30" rx="4"/>
<text class="mono" x="258" y="80" text-anchor="middle">3</text>
<text class="s ac" x="170" y="108" text-anchor="middle">front</text>
<text class="s ac" x="258" y="108" text-anchor="middle">rear</text>
<path class="lo" d="M148,75 H104" marker-end="url(#d217ao)"/>
<text class="s ok" x="14" y="80">dequeue → 1</text>
<path class="la" d="M330,75 H284" marker-end="url(#d217aa)"/>
<text class="s ac" x="336" y="80">enqueue</text>
<path class="gr" d="M14,124 H426"/>
<text class="s m" x="14" y="148">stack</text>
<rect class="bx" x="150" y="160" width="40" height="30" rx="4"/>
<text class="mono" x="170" y="180" text-anchor="middle">1</text>
<rect class="bx" x="194" y="160" width="40" height="30" rx="4"/>
<text class="mono" x="214" y="180" text-anchor="middle">2</text>
<rect class="bx" x="238" y="160" width="40" height="30" rx="4"/>
<text class="mono" x="258" y="180" text-anchor="middle">3</text>
<text class="s ac" x="258" y="208" text-anchor="middle">top</text>
<path class="la" d="M330,168 H284" marker-end="url(#d217aa)"/>
<text class="s ac" x="336" y="173">push</text>
<path class="lo" d="M284,184 H328" marker-end="url(#d217ao)"/>
<text class="s ok" x="336" y="191">pop → 3</text>
<text class="s m" x="14" y="208">one end only</text>
</svg>
<figcaption>A queue adds at one end and removes at the other (FIFO); a stack adds and removes at the same end (LIFO).</figcaption>
</figure>

## Why the naive implementation is wrong (the O(n) dequeue bug)

The single most common queue bug: building a queue on a plain Python list. "**If you implement a queue as a plain array and dequeue by removing element 0, every dequeue shifts all remaining elements down one position — that is O(n), not O(1).** Real implementations avoid this. A linked list with head and tail pointers gives O(1) at both ends. Or you keep the array and move *pointers* instead of data, which leads directly to the circular queue." (VizLearn.) "**A list is the wrong choice.** `list.pop(0)` shifts every remaining element, so it is O(n), and a loop dequeuing n items becomes O(n²). This is the single most common queue performance bug, and it is easy to miss because the code looks correct and works on small inputs." (VizLearn.) VizLearn proves it with a timing loop over 50,000 items ("the O(n) is a measurement, not a claim"); raising N to 200,000 shows the list version ~16× slower than the deque, not 4× (the quadratic gap).

<figure class="dg">
<svg viewBox="0 0 440 252" role="img" aria-label="list.pop(0) on a, b, c, d, e removes a and then moves b, c, d and e one slot left: 4 moves for 5 items, O(n). deque.popleft() removes a by moving the head pointer to b; nothing else moves, O(1)."><title>list.pop(0) on a, b, c, d, e removes a and then moves b, c, d and e one slot left: 4 moves for 5 items, O(n). deque.popleft() removes a by moving the head pointer to b; nothing else moves, O(1).</title><desc>pop(0) shifts every other item one slot left on each dequeue; a deque only moves its head.</desc>
<defs><marker id="d217bw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Dequeue: shift data or move a pointer?</text>
<text class="s mono wa" x="14" y="50">list.pop(0)</text>
<rect class="bxw" x="120" y="62" width="40" height="30" rx="4"/>
<text class="mono" x="140" y="82" text-anchor="middle">a</text>
<rect class="bx" x="164" y="62" width="40" height="30" rx="4"/>
<text class="mono" x="184" y="82" text-anchor="middle">b</text>
<rect class="bx" x="208" y="62" width="40" height="30" rx="4"/>
<text class="mono" x="228" y="82" text-anchor="middle">c</text>
<rect class="bx" x="252" y="62" width="40" height="30" rx="4"/>
<text class="mono" x="272" y="82" text-anchor="middle">d</text>
<rect class="bx" x="296" y="62" width="40" height="30" rx="4"/>
<text class="mono" x="316" y="82" text-anchor="middle">e</text>
<path class="lw" d="M178,96 Q156,116 136,98" marker-end="url(#d217bw)"/>
<path class="lw" d="M222,96 Q200,116 180,98" marker-end="url(#d217bw)"/>
<path class="lw" d="M266,96 Q244,116 224,98" marker-end="url(#d217bw)"/>
<path class="lw" d="M310,96 Q288,116 268,98" marker-end="url(#d217bw)"/>
<text class="s wa" x="120" y="138">4 moves for 5 items → O(n) each</text>
<text class="s wa" x="120" y="156">drain n items → O(n²)</text>
<path class="gr" d="M14,172 H426"/>
<text class="s mono ok" x="14" y="196">deque.popleft()</text>
<rect class="bx dash" x="140" y="212" width="40" height="30" rx="4"/>
<text class="mono" x="160" y="232" text-anchor="middle">a</text>
<rect class="bxo" x="184" y="212" width="40" height="30" rx="4"/>
<text class="mono" x="204" y="232" text-anchor="middle">b</text>
<rect class="bx" x="228" y="212" width="40" height="30" rx="4"/>
<text class="mono" x="248" y="232" text-anchor="middle">c</text>
<rect class="bx" x="272" y="212" width="40" height="30" rx="4"/>
<text class="mono" x="292" y="232" text-anchor="middle">d</text>
<rect class="bx" x="316" y="212" width="40" height="30" rx="4"/>
<text class="mono" x="336" y="232" text-anchor="middle">e</text>
<text class="s ok" x="426" y="196" text-anchor="end">head → b: O(1)</text>
<text class="s ok" x="204" y="206" text-anchor="middle">head</text>
</svg>
<figcaption>pop(0) shifts every other item one slot left on each dequeue; a deque only moves its head.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 440 270" role="img" aria-label="A tree: A has children B and C; B has children D and E; C has child F. With a queue (popleft) the visit order is A, B, C, D, E, F, level by level. With a stack (pop) it is A, C, F, B, E, D, going deep first."><title>A tree: A has children B and C; B has children D and E; C has child F. With a queue (popleft) the visit order is A, B, C, D, E, F, level by level. With a stack (pop) it is A, C, F, B, E, D, going deep first.</title><desc>The same loop visits rings of equal distance with a queue, but dives down one branch with a stack.</desc>
<text class="h" x="14" y="22">Same code, different order</text>
<path class="ln" d="M220,61 L150,85"/>
<path class="ln" d="M220,61 L290,85"/>
<path class="ln" d="M150,111 L110,135"/>
<path class="ln" d="M150,111 L190,135"/>
<path class="ln" d="M290,111 L290,135"/>
<circle class="bx" cx="220" cy="48" r="14"/>
<text class="mono" x="220" y="53" text-anchor="middle">A</text>
<circle class="bx" cx="150" cy="98" r="14"/>
<text class="mono" x="150" y="103" text-anchor="middle">B</text>
<circle class="bx" cx="290" cy="98" r="14"/>
<text class="mono" x="290" y="103" text-anchor="middle">C</text>
<circle class="bx" cx="110" cy="148" r="14"/>
<text class="mono" x="110" y="153" text-anchor="middle">D</text>
<circle class="bx" cx="190" cy="148" r="14"/>
<text class="mono" x="190" y="153" text-anchor="middle">E</text>
<circle class="bx" cx="290" cy="148" r="14"/>
<text class="mono" x="290" y="153" text-anchor="middle">F</text>
<text class="s m" x="426" y="52" text-anchor="end">dist 0</text>
<text class="s m" x="426" y="102" text-anchor="end">dist 1</text>
<text class="s m" x="426" y="152" text-anchor="end">dist 2</text>
<text class="s ok" x="14" y="200">queue</text>
<text class="s mono m" x="14" y="216">popleft</text>
<rect class="bxo" x="100" y="188" width="34" height="28" rx="4"/>
<text class="mono" x="117" y="207" text-anchor="middle">A</text>
<rect class="bxo" x="138" y="188" width="34" height="28" rx="4"/>
<text class="mono" x="155" y="207" text-anchor="middle">B</text>
<rect class="bxo" x="176" y="188" width="34" height="28" rx="4"/>
<text class="mono" x="193" y="207" text-anchor="middle">C</text>
<rect class="bx" x="214" y="188" width="34" height="28" rx="4"/>
<text class="mono" x="231" y="207" text-anchor="middle">D</text>
<rect class="bx" x="252" y="188" width="34" height="28" rx="4"/>
<text class="mono" x="269" y="207" text-anchor="middle">E</text>
<rect class="bx" x="290" y="188" width="34" height="28" rx="4"/>
<text class="mono" x="307" y="207" text-anchor="middle">F</text>
<text class="s ok" x="336" y="206">by level</text>
<text class="s wa" x="14" y="246">stack</text>
<text class="s mono m" x="14" y="262">pop</text>
<rect class="bx" x="100" y="234" width="34" height="28" rx="4"/>
<text class="mono" x="117" y="253" text-anchor="middle">A</text>
<rect class="bxw" x="138" y="234" width="34" height="28" rx="4"/>
<text class="mono" x="155" y="253" text-anchor="middle">C</text>
<rect class="bxw" x="176" y="234" width="34" height="28" rx="4"/>
<text class="mono" x="193" y="253" text-anchor="middle">F</text>
<rect class="bx" x="214" y="234" width="34" height="28" rx="4"/>
<text class="mono" x="231" y="253" text-anchor="middle">B</text>
<rect class="bx" x="252" y="234" width="34" height="28" rx="4"/>
<text class="mono" x="269" y="253" text-anchor="middle">E</text>
<rect class="bx" x="290" y="234" width="34" height="28" rx="4"/>
<text class="mono" x="307" y="253" text-anchor="middle">D</text>
<text class="s wa" x="336" y="252">deep first</text>
</svg>
<figcaption>The same loop visits rings of equal distance with a queue, but dives down one branch with a stack.</figcaption>
</figure>

## The circular buffer (the ring): move pointers, not data

The second implementation (besides a linked list with head/tail) is a **fixed-size array with two indices that wrap via modulo**. "The modulo is what makes the buffer circular: index 4 of a 4-slot ring is index 0. Writing past the end wraps to the space the front has already vacated." "Dequeuing moves a pointer instead of moving data. That is the whole idea — the same fixed block of memory is reused forever, which is why ring buffers run in device drivers and audio pipelines." "A ring must track size separately: **head and tail meeting is ambiguous between full and empty.** Getting this wrong silently overwrites the oldest entry." (All VizLearn.) This is the "move pointers, not data" fix — the array version keeps the fixed block but advances `head`/`tail` instead of shifting elements, which is exactly what a plain-list pop(0) wastes.

<figure class="dg">
<svg viewBox="0 0 440 368" role="img" aria-label="A 4-slot ring. Empty: head 0, tail 0, size 0. Full after enqueue a, b, c, d: head 0, tail 0, size 4, the same head and tail as empty. After two dequeues: head 2, tail 0, size 2. Enqueue e writes slot 0 because 4 mod 4 is 0: head 2, tail 1, size 3."><title>A 4-slot ring. Empty: head 0, tail 0, size 0. Full after enqueue a, b, c, d: head 0, tail 0, size 4, the same head and tail as empty. After two dequeues: head 2, tail 0, size 2. Enqueue e writes slot 0 because 4 mod 4 is 0: head 2, tail 1, size 3.</title><desc>Head and tail only move forward and wrap with mod 4; empty and full have the same head and tail, so size must be kept.</desc>
<text class="h" x="14" y="22">Ring buffer, 4 slots</text>
<text class="s m" x="14" y="40">tail = next slot to write</text>
<text class="s" x="14" y="90">empty</text>
<rect class="bx dash" x="110" y="70" width="48" height="30" rx="4"/>
<rect class="bx dash" x="162" y="70" width="48" height="30" rx="4"/>
<rect class="bx dash" x="214" y="70" width="48" height="30" rx="4"/>
<rect class="bx dash" x="266" y="70" width="48" height="30" rx="4"/>
<text class="s ok" x="134" y="64" text-anchor="middle">head</text>
<text class="s ac" x="134" y="116" text-anchor="middle">tail</text>
<text class="s wa" x="426" y="90" text-anchor="end">size 0</text>
<text class="s" x="14" y="162">full</text>
<rect class="bx" x="110" y="142" width="48" height="30" rx="4"/>
<text class="mono" x="134" y="162" text-anchor="middle">a</text>
<rect class="bx" x="162" y="142" width="48" height="30" rx="4"/>
<text class="mono" x="186" y="162" text-anchor="middle">b</text>
<rect class="bx" x="214" y="142" width="48" height="30" rx="4"/>
<text class="mono" x="238" y="162" text-anchor="middle">c</text>
<rect class="bx" x="266" y="142" width="48" height="30" rx="4"/>
<text class="mono" x="290" y="162" text-anchor="middle">d</text>
<text class="s ok" x="134" y="136" text-anchor="middle">head</text>
<text class="s ac" x="134" y="188" text-anchor="middle">tail</text>
<text class="s ac" x="160" y="188">← 4 % 4 = 0, wrapped</text>
<text class="s wa" x="426" y="162" text-anchor="end">size 4</text>
<text class="s" x="14" y="234">2 × deq</text>
<rect class="bx dash" x="110" y="214" width="48" height="30" rx="4"/>
<rect class="bx dash" x="162" y="214" width="48" height="30" rx="4"/>
<rect class="bx" x="214" y="214" width="48" height="30" rx="4"/>
<text class="mono" x="238" y="234" text-anchor="middle">c</text>
<rect class="bx" x="266" y="214" width="48" height="30" rx="4"/>
<text class="mono" x="290" y="234" text-anchor="middle">d</text>
<text class="s ok" x="238" y="208" text-anchor="middle">head</text>
<text class="s ac" x="134" y="260" text-anchor="middle">tail</text>
<text class="s" x="426" y="234" text-anchor="end">size 2</text>
<text class="s" x="14" y="306">enq e</text>
<rect class="bxa" x="110" y="286" width="48" height="30" rx="4"/>
<text class="mono" x="134" y="306" text-anchor="middle">e</text>
<rect class="bx dash" x="162" y="286" width="48" height="30" rx="4"/>
<rect class="bx" x="214" y="286" width="48" height="30" rx="4"/>
<text class="mono" x="238" y="306" text-anchor="middle">c</text>
<rect class="bx" x="266" y="286" width="48" height="30" rx="4"/>
<text class="mono" x="290" y="306" text-anchor="middle">d</text>
<text class="s ok" x="238" y="280" text-anchor="middle">head</text>
<text class="s ac" x="186" y="332" text-anchor="middle">tail</text>
<text class="s" x="426" y="306" text-anchor="end">size 3</text>
<text class="s wa" x="14" y="358">empty and full: same head and tail</text>
</svg>
<figcaption>Head and tail only move forward and wrap with mod 4; empty and full have the same head and tail, so size must be kept.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 440 372" role="img" aria-label="Sliding window maximum on 1, 3, -1, -3, 5, 3, 6, 7 with k = 3. The deque holds indexes whose values fall from front to back. Its contents by step: 0; 1; 1,2; 1,2,3; 4; 4,5; 6; 7. The front gives maxima 3, 3, 5, 5, 6, 7."><title>Sliding window maximum on 1, 3, -1, -3, 5, 3, 6, 7 with k = 3. The deque holds indexes whose values fall from front to back. Its contents by step: 0; 1; 1,2; 1,2,3; 4; 4,5; 6; 7. The front gives maxima 3, 3, 5, 5, 6, 7.</title><desc>The deque keeps indexes with falling values; stale ones leave from the front, smaller ones from the back, and the front is the max.</desc>
<text class="h" x="14" y="22">Window max, k = 3 (LeetCode 239)</text>
<rect class="bx" x="80" y="34" width="38" height="26" rx="4"/>
<text class="s mono" x="99" y="51.5" text-anchor="middle">1</text>
<text class="s m" x="99" y="76" text-anchor="middle">0</text>
<rect class="bx" x="122" y="34" width="38" height="26" rx="4"/>
<text class="s mono" x="141" y="51.5" text-anchor="middle">3</text>
<text class="s m" x="141" y="76" text-anchor="middle">1</text>
<rect class="bx" x="164" y="34" width="38" height="26" rx="4"/>
<text class="s mono" x="183" y="51.5" text-anchor="middle">−1</text>
<text class="s m" x="183" y="76" text-anchor="middle">2</text>
<rect class="bx" x="206" y="34" width="38" height="26" rx="4"/>
<text class="s mono" x="225" y="51.5" text-anchor="middle">−3</text>
<text class="s m" x="225" y="76" text-anchor="middle">3</text>
<rect class="bx" x="248" y="34" width="38" height="26" rx="4"/>
<text class="s mono" x="267" y="51.5" text-anchor="middle">5</text>
<text class="s m" x="267" y="76" text-anchor="middle">4</text>
<rect class="bx" x="290" y="34" width="38" height="26" rx="4"/>
<text class="s mono" x="309" y="51.5" text-anchor="middle">3</text>
<text class="s m" x="309" y="76" text-anchor="middle">5</text>
<rect class="bx" x="332" y="34" width="38" height="26" rx="4"/>
<text class="s mono" x="351" y="51.5" text-anchor="middle">6</text>
<text class="s m" x="351" y="76" text-anchor="middle">6</text>
<rect class="bx" x="374" y="34" width="38" height="26" rx="4"/>
<text class="s mono" x="393" y="51.5" text-anchor="middle">7</text>
<text class="s m" x="393" y="76" text-anchor="middle">7</text>
<text class="s m" x="14" y="52">nums</text>
<text class="s m" x="14" y="76">index</text>
<text class="s m" x="14" y="104">i</text>
<text class="s m" x="44" y="104">deque (index:value)</text>
<text class="s m" x="232" y="104">max</text>
<text class="s m" x="268" y="104">removed</text>
<text class="s mono" x="14" y="129">0</text>
<rect class="bx" x="44" y="112" width="54" height="24" rx="4"/>
<text class="s mono" x="71" y="128.5" text-anchor="middle">0:1</text>
<text class="s mono" x="14" y="159">1</text>
<rect class="bx" x="44" y="142" width="54" height="24" rx="4"/>
<text class="s mono" x="71" y="158.5" text-anchor="middle">1:3</text>
<text class="s wa" x="268" y="159">pop back 0</text>
<text class="s mono" x="14" y="189">2</text>
<rect class="bxo" x="44" y="172" width="54" height="24" rx="4"/>
<text class="s mono" x="71" y="188.5" text-anchor="middle">1:3</text>
<rect class="bx" x="102" y="172" width="54" height="24" rx="4"/>
<text class="s mono" x="129" y="188.5" text-anchor="middle">2:−1</text>
<text class="s mono ok" x="232" y="189">3</text>
<text class="s mono" x="14" y="219">3</text>
<rect class="bxo" x="44" y="202" width="54" height="24" rx="4"/>
<text class="s mono" x="71" y="218.5" text-anchor="middle">1:3</text>
<rect class="bx" x="102" y="202" width="54" height="24" rx="4"/>
<text class="s mono" x="129" y="218.5" text-anchor="middle">2:−1</text>
<rect class="bx" x="160" y="202" width="54" height="24" rx="4"/>
<text class="s mono" x="187" y="218.5" text-anchor="middle">3:−3</text>
<text class="s mono ok" x="232" y="219">3</text>
<text class="s mono" x="14" y="249">4</text>
<rect class="bxo" x="44" y="232" width="54" height="24" rx="4"/>
<text class="s mono" x="71" y="248.5" text-anchor="middle">4:5</text>
<text class="s mono ok" x="232" y="249">5</text>
<text class="s wa" x="268" y="249">pop front 1, back 3, 2</text>
<text class="s mono" x="14" y="279">5</text>
<rect class="bxo" x="44" y="262" width="54" height="24" rx="4"/>
<text class="s mono" x="71" y="278.5" text-anchor="middle">4:5</text>
<rect class="bx" x="102" y="262" width="54" height="24" rx="4"/>
<text class="s mono" x="129" y="278.5" text-anchor="middle">5:3</text>
<text class="s mono ok" x="232" y="279">5</text>
<text class="s mono" x="14" y="309">6</text>
<rect class="bxo" x="44" y="292" width="54" height="24" rx="4"/>
<text class="s mono" x="71" y="308.5" text-anchor="middle">6:6</text>
<text class="s mono ok" x="232" y="309">6</text>
<text class="s wa" x="268" y="309">pop back 5, 4</text>
<text class="s mono" x="14" y="339">7</text>
<rect class="bxo" x="44" y="322" width="54" height="24" rx="4"/>
<text class="s mono" x="71" y="338.5" text-anchor="middle">7:7</text>
<text class="s mono ok" x="232" y="339">7</text>
<text class="s wa" x="268" y="339">pop back 6</text>
<text class="s ok" x="14" y="364">output: 3, 3, 5, 5, 6, 7</text>
</svg>
<figcaption>The deque keeps indexes with falling values; stale ones leave from the front, smaller ones from the back, and the front is the max.</figcaption>
</figure>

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

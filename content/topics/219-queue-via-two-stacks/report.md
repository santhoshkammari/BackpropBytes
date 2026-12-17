# 219 — Queue via two stacks

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Implement a **first-in, first-out (FIFO) queue using only two stacks**. A queue is FIFO ("the first element added will be the first one to be removed" — enqueue at the back, dequeue from the front); a stack is LIFO ("the last element added will be the first one to be removed" — push/pop at the top). "This may seem counterintuitive at first, as queues and stacks have different characteristics ... However, with the clever use of two stacks, we can mimic a queue's behavior." (Medium: https://medium.com/weekly-python/two-stacks-one-queue-implementing-a-queue-using-two-stacks-for-coding-interviews-12695498ab8f). "By cleverly combining two stacks, you can reverse the LIFO order to achieve the desired FIFO behavior." (codeanddebug: https://codeanddebug.in/blog/implement-queue-using-stacks/).

The canonical LeetCode 232 spec (codeanddebug): implement `MyQueue` with `push(x)` (push to the back), `pop()` (remove + return the front), `peek()` (return the front), `empty()` (true/false), using **only** standard stack operations (`push`/`pop`/`peek`/`empty`). The follow-up: "Can you implement the queue such that each operation is **amortized O(1)** time complexity? In other words, performing n operations will take overall O(n) time even if one of those operations may take longer."

## The core mechanism: one stack for pushes, one for pops

The design is three sentences (Medium): "we'll use one stack (`stack1`) for enqueuing and another (`stack2`) for dequeuing."
- "To `enqueue` an element, we simply push it onto `stack1`."
- "To `dequeue` an element, we pop an element from `stack2`. If `stack2` is empty, we first move all elements from `stack1` to `stack2`, effectively reversing their order."

The same idea, named (codeanddebug): "**in_stack** receives new elements (acts like the back of the queue). **out_stack** gives elements in 'queue order' (the front of the queue). When you need to pop or peek: * If out_stack is empty, dump all elements from in_stack into out_stack (reversing their order). * If out_stack is not empty, use it directly. This **'delayed reversal'** ensures each element is reversed only once, keeping operations efficient on average (amortized O(1) time)."

The invariant (devprep): "the invariant that **pouring into a non-empty outbox would break**." The outbox must always be in reverse-arrival order with the oldest element on top. Pouring fresh in_stack items on top of an already-reversed outbox would put the *newest* item on top, breaking FIFO. So you pour only when the outbox is empty.

## The canonical code (LeetCode 232)

```
class MyQueue:
    def __init__(self):
        self.in_stack = []
        self.out_stack = []
    def push(self, x: int) -> None:
        self.in_stack.append(x)
    def pop(self) -> int:
        self.peek()  # ensure out_stack has the current items
        return self.out_stack.pop()
    def peek(self) -> int:
        if not self.out_stack:
            while self.in_stack:
                self.out_stack.append(self.in_stack.pop())
        return self.out_stack[-1]
    def empty(self) -> bool:
        return not self.in_stack and not self.out_stack
```
(codeanddebug — the full MyQueue class. The minimal version, with just enqueue/dequeue, is the same idea in three bullets (Medium).)

**The minimal version** (Medium):
```
class Queue:
    def __init__(self):
        self.stack1 = []
        self.stack2 = []
    def enqueue(self, x):
        self.stack1.append(x)
    def dequeue(self):
        if not self.stack2:
            while self.stack1:
                self.stack2.append(self.stack1.pop())
        return self.stack2.pop()
```
"This solution ensures that the oldest element (the first one inserted) is always at the top of `stack2`, ready to be dequeued."

## The amortized analysis (the real interview question)

The brute force is to **move everything back and forth each time** — that's **O(n) per op**, O(n) space (solutiongigs comparison table). The optimal is **lazy transfer**: pour `inbox` → `outbox` **only when outbox is empty** — **O(1) amortized**, O(n) space.

The accounting (solutiongigs, stated three ways):
- "One dequeue can cost O(n), but **each element is moved at most once in its lifetime**, so the **amortised** cost per operation is O(1). **Explaining amortised analysis is the real interview question here.**"
- "Complexity: **O(1) amortised time, O(n) space. Each element is pushed to inbox once, moved to outbox once and popped once — three O(1) operations over its lifetime.**"
- "Lazy transfer (inbox → outbox only when outbox is empty): O(1) amortised time, O(n) space. Each element is moved at most once."

Why it's amortized O(1): push is always O(1). A dequeue only pays the O(k) pour when out_stack is empty, and that pour moves exactly the k elements that were pushed since the last pour. So over a sequence of n pushes and n pops, the total pour-cost is ≤ n (each element is moved into out_stack at most once and popped at most once) → n/(2n) → O(1) per op on average. Worst case for a *single* pop is O(n) (the first pop after many pushes, or a pop right after out_stack was emptied).

## The naive anti-pattern: pour back after every pop

The wrong design is to **empty in→out on every pop** (not just when out is empty). devprep names it: "The **naive design that pours back after every pop is O(n) per pop**." It re-pours already-reversed elements on every pop, so each pop costs O(n) even when out_stack already has the right element. The fix is the invariant: pour only when the outbox is empty.

## The worked trace (Medium: a, b, c, d)

```
queue.enqueue('a')
queue.enqueue('b')
queue.enqueue('c')
print(queue.dequeue())  # Output: 'a'
queue.enqueue('d')
print(queue.dequeue())  # Output: 'b'
```
The FIFO proof: **a** (oldest) comes out first, then **b** — the **d** that was enqueued last does *not* jump the queue. (The internal state: after a/b/c enqueue, stack1 = [a,b,c]; first dequeue pours c→stack2, b→stack2, a→stack2, so stack2 = [c,b,a] with a on top; pop a. Then enqueue d → stack1 = [d]; stack2 still = [c,b]; second dequeue pops b without pouring. That's why b, not d, comes out.)

## What a strong answer should cover (devprep)

The exact question: "Implement a first-in, first-out queue in Python using only two stacks. Support push, pop, peek and empty, and tell me the time complexity of each operation." A strong answer covers:
1. An **inbox** stack for pushes and an **outbox** stack for pops and peeks; **pour inbox into outbox only when the outbox is empty**.
2. Why **pouring reverses the order** so the oldest element is on top, and **the invariant** (pouring into a non-empty outbox would break it).
3. **Amortised O(1) per operation** (each element moves at most once), **worst case O(n) for a single pop**.
4. The **naive design that pours back after every pop is O(n) per pop**.
5. **Python specifics:** lists as stacks with `append`/`pop`; **in real code `collections.deque` is the queue to use**, because `list.pop(0)` is O(n). (This ties 219 back to 218's central warning: the two-stack design is the *interview* answer; in production Python you reach for `collections.deque`.)

**Clarifying questions expected** (devprep):
- "What should pop do on an empty queue: raise or return a sentinel?"
- "Is amortised O(1) acceptable, or do you need a worst-case bound per call?"

## The interviewer scoring rubric (solutiongigs, 9 steps)

1. **Understand the problem** — "Restate it, ask about edge cases and input size."
2. **Write a brute-force solution** — "Correct first, clever later." (The O(n)-per-op pour-back version.)
3. **Get the correct output** — pass all visible examples.
4. **Analyse time complexity** — commit to a Big-O (the O(n)-per-op of the brute force).
5. **Analyse space complexity** — "Extra memory, not the input." (O(n).)
6. **Identify the bottleneck** — the per-pop pour cost.
7. **Optimise** — lazy transfer (pour only when outbox is empty).
8. **Explain why it works** — the amortized accounting out loud.
9. **Test the edge cases** — dequeue-from-empty, interleaved enqueue/dequeue.

## Complexity summary

| Op | Lazy two-stack | Naive pour-back |
|---|---|---|
| push / enqueue | O(1) | O(1) |
| pop / dequeue | **amortized O(1)** (worst case O(n)) | O(n) per op |
| peek | amortized O(1) | O(n) per op |
| empty | O(1) | O(1) |
| Space | O(n) | O(n) |

(codeanddebug gives the per-op table; solutiongigs gives the brute-vs-optimal table; devprep states the worst-case O(n) per pop.)

## The single fact

**A queue built from two stacks works by splitting the ends: an `in_stack` for pushes (the back) and an `out_stack` for pops/peeks (the front), with the one rule "pour in→out only when out is empty."** Pouring reverses the order, so the oldest element lands on top of out_stack — that's the whole trick, and it's the invariant: pouring into a non-empty out_stack would put the newest item on top and break FIFO. The cost model is **amortized O(1)** per op (worst case O(n) for a single pop): push is always O(1), and the O(k) pour only happens when out is empty, moving exactly the k elements since the last pour — so each element is pushed once, moved once, and popped once (three O(1) ops over its lifetime), giving O(1) on average over n operations. The naive "pour on every pop" is O(n) per pop; the fix is the empty-only invariant. In a real Python codebase you wouldn't use this — `collections.deque` *is* the queue (and `list.pop(0)` is O(n)) — but the two-stack design is the interview classic that proves you can build FIFO from LIFO, and it pairs with its mirror "implement a stack using two queues."

## What is still missing
- A **line-by-line move-count trace** of the lazy vs naive pour (devprep has a counting playground; the concrete count is not written out here). (Lab work.)
- The **mirror problem "stack using two queues"** (LeetCode 225), named as the next question by solutiongigs/devprep — not implemented here. (Next lane.)
- The **worst-case construction** that makes a single pop O(n) spelled out (e.g., push 1..n, then pop → the first pop pours all n). (Lab work.)
- The next item: 220 onward.

## Next targets
- Item 220 onward (continue the Stacks & queues lane).

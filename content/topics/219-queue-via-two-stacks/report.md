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

<figure class="dg">
<svg viewBox="0 0 440 258" role="img" aria-label="in_stack holds a, b, c with c on top. Pouring pops each item and pushes it to out_stack, which then holds c, b, a with a, the oldest, on top."><title>in_stack holds a, b, c with c on top. Pouring pops each item and pushes it to out_stack, which then holds c, b, a with a, the oldest, on top.</title><desc>Pushes go into in_stack; one pour flips the order, so the oldest item sits on top of out_stack.</desc>
<defs><marker id="d218a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d218b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="105" y="22" text-anchor="middle">push(x)</text>
<path class="ln" d="M105,30 V76" marker-end="url(#d218a)"/>
<path class="ln" d="M70,70 V172 H140 V70"/>
<rect class="bx" x="72" y="80" width="66" height="30"/><text class="mono" x="105" y="100" text-anchor="middle">c</text>
<rect class="bx" x="72" y="110" width="66" height="30"/><text class="mono" x="105" y="130" text-anchor="middle">b</text>
<rect class="bx" x="72" y="140" width="66" height="30"/><text class="mono" x="105" y="160" text-anchor="middle">a</text>
<text class="s m" x="64" y="100" text-anchor="end">newest →</text>
<text class="ac" x="219" y="116" text-anchor="middle">pour</text>
<path class="la" d="M148,125 H290" marker-end="url(#d218b)"/>
<text class="s m" x="219" y="144" text-anchor="middle">pop each, push each</text>
<text class="s" x="335" y="22" text-anchor="middle">pop() / peek()</text>
<path class="ln" d="M335,78 V30" marker-end="url(#d218a)"/>
<path class="ln" d="M300,70 V172 H370 V70"/>
<rect class="bxo" x="302" y="80" width="66" height="30"/><text class="mono" x="335" y="100" text-anchor="middle">a</text>
<rect class="bx" x="302" y="110" width="66" height="30"/><text class="mono" x="335" y="130" text-anchor="middle">b</text>
<rect class="bx" x="302" y="140" width="66" height="30"/><text class="mono" x="335" y="160" text-anchor="middle">c</text>
<text class="s ok" x="376" y="100">← oldest</text>
<text x="105" y="194" text-anchor="middle">in_stack (back)</text>
<text class="s m" x="105" y="212" text-anchor="middle">before pour</text>
<text x="335" y="194" text-anchor="middle">out_stack (front)</text>
<text class="s m" x="335" y="212" text-anchor="middle">after pour</text>
<text class="s" x="220" y="244" text-anchor="middle">Reversing the order puts the oldest item on top.</text>
</svg>
<figcaption>Pushes go into in_stack; one pour flips the order, so the oldest item sits on top of out_stack.</figcaption>
</figure>

The invariant (devprep): "the invariant that **pouring into a non-empty outbox would break**." The outbox must always be in reverse-arrival order with the oldest element on top. Pouring fresh in_stack items on top of an already-reversed outbox would put the *newest* item on top, breaking FIFO. So you pour only when the outbox is empty.

<figure class="dg">
<svg viewBox="0 0 440 240" role="img" aria-label="Start with d in in_stack and c, b in out_stack. If we pour only when out is empty, pop gives b. If we pour d on top of a non-empty out_stack, pop gives d, which is wrong."><title>Start with d in in_stack and c, b in out_stack. If we pour only when out is empty, pop gives b. If we pour d on top of a non-empty out_stack, pop gives d, which is wrong.</title><desc>Pouring onto a non-empty out_stack puts the newest item on top and breaks FIFO.</desc>
<text class="s" x="220" y="24" text-anchor="middle">Start: in_stack = [d], out_stack = [c, b], b on top</text>
<line class="gr" x1="220" y1="40" x2="220" y2="228"/>
<text class="h ok" x="115" y="58" text-anchor="middle">pour only if empty</text>
<text class="s m" x="115" y="96" text-anchor="middle">d stays in in_stack</text>
<path class="ln" d="M80,112 V182 H150 V112"/>
<rect class="bxo" x="82" y="120" width="66" height="30"/><text class="mono" x="115" y="140" text-anchor="middle">b</text>
<rect class="bx" x="82" y="150" width="66" height="30"/><text class="mono" x="115" y="170" text-anchor="middle">c</text>
<text class="ok" x="115" y="206" text-anchor="middle">pop → b</text>
<text class="s m" x="115" y="224" text-anchor="middle">oldest leaves first</text>
<text class="h wa" x="325" y="58" text-anchor="middle">pour while not empty</text>
<path class="ln" d="M290,84 V182 H360 V84"/>
<rect class="bxw" x="292" y="90" width="66" height="30"/><text class="mono" x="325" y="110" text-anchor="middle">d</text>
<rect class="bx" x="292" y="120" width="66" height="30"/><text class="mono" x="325" y="140" text-anchor="middle">b</text>
<rect class="bx" x="292" y="150" width="66" height="30"/><text class="mono" x="325" y="170" text-anchor="middle">c</text>
<text class="wa" x="325" y="206" text-anchor="middle">pop → d</text>
<text class="s m" x="325" y="224" text-anchor="middle">newest jumps ahead</text>
</svg>
<figcaption>Pouring onto a non-empty out_stack puts the newest item on top and breaks FIFO.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 440 270" role="img" aria-label="Cost of each operation in the a, b, c, d trace: each enqueue costs 1 step, the first dequeue costs 4 steps (3 moves plus 1 pop), the second dequeue costs 1 step. Total 9 steps for 6 operations."><title>Cost of each operation in the a, b, c, d trace: each enqueue costs 1 step, the first dequeue costs 4 steps (3 moves plus 1 pop), the second dequeue costs 1 step. Total 9 steps for 6 operations.</title><desc>One dequeue spikes when it pours, but the pour is paid once per item, so the average stays O(1).</desc>
<text class="s m" x="50" y="46">cost (steps)</text>
<text class="s wa" x="264" y="56" text-anchor="middle">3 moves + 1 pop</text>
<line class="gr" x1="50" y1="170" x2="420" y2="170"/>
<line class="gr" x1="50" y1="140" x2="420" y2="140"/>
<line class="gr" x1="50" y1="110" x2="420" y2="110"/>
<line class="gr" x1="50" y1="80" x2="420" y2="80"/>
<text class="s m" x="42" y="174" text-anchor="end">1</text>
<text class="s m" x="42" y="144" text-anchor="end">2</text>
<text class="s m" x="42" y="114" text-anchor="end">3</text>
<text class="s m" x="42" y="84" text-anchor="end">4</text>
<rect class="bx" x="66" y="170" width="36" height="30"/>
<rect class="bx" x="126" y="170" width="36" height="30"/>
<rect class="bx" x="186" y="170" width="36" height="30"/>
<rect class="bxw" x="246" y="110" width="36" height="90"/>
<rect class="bxa" x="246" y="80" width="36" height="30"/>
<rect class="bx" x="306" y="170" width="36" height="30"/>
<rect class="bxa" x="366" y="170" width="36" height="30"/>
<text class="s ok" x="384" y="160" text-anchor="middle">no pour</text>
<path class="ln" d="M50,60 V200 H420"/>
<text class="s" x="84" y="218" text-anchor="middle">enq</text><text class="s mono" x="84" y="234" text-anchor="middle">a</text>
<text class="s" x="144" y="218" text-anchor="middle">enq</text><text class="s mono" x="144" y="234" text-anchor="middle">b</text>
<text class="s" x="204" y="218" text-anchor="middle">enq</text><text class="s mono" x="204" y="234" text-anchor="middle">c</text>
<text class="s" x="264" y="218" text-anchor="middle">deq</text><text class="s mono" x="264" y="234" text-anchor="middle">→ a</text>
<text class="s" x="324" y="218" text-anchor="middle">enq</text><text class="s mono" x="324" y="234" text-anchor="middle">d</text>
<text class="s" x="384" y="218" text-anchor="middle">deq</text><text class="s mono" x="384" y="234" text-anchor="middle">→ b</text>
<text class="s" x="220" y="260" text-anchor="middle">9 steps for 6 ops; each item moved at most once</text>
</svg>
<figcaption>One dequeue spikes when it pours, but the pour is paid once per item, so the average stays O(1).</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 430 296" role="img" aria-label="Trace: after enqueue a, b, c, in_stack is a, b, c. First dequeue pours and returns a, leaving out_stack c, b. Enqueue d puts d in in_stack. Second dequeue returns b with no pour."><title>Trace: after enqueue a, b, c, in_stack is a, b, c. First dequeue pours and returns a, leaving out_stack c, b. Enqueue d puts d in in_stack. Second dequeue returns b with no pour.</title><desc>The first dequeue pours once; the second just pops b, so d waits its turn.</desc>
<text class="s m" x="20" y="24">step</text>
<text class="s m" x="140" y="24">in_stack</text>
<text class="s m" x="250" y="24">out_stack</text>
<text class="s m" x="360" y="24">returns</text>
<text class="s" x="20" y="60">enq a, b, c</text>
<rect class="bx" x="140" y="40" width="26" height="30"/><text class="mono" x="153" y="60" text-anchor="middle">a</text>
<rect class="bx" x="166" y="40" width="26" height="30"/><text class="mono" x="179" y="60" text-anchor="middle">b</text>
<rect class="bx" x="192" y="40" width="26" height="30"/><text class="mono" x="205" y="60" text-anchor="middle">c</text>
<rect class="bx dash" x="250" y="40" width="78" height="30"/><text class="s m" x="289" y="60" text-anchor="middle">empty</text>
<text class="m" x="375" y="60" text-anchor="middle">—</text>
<text class="s" x="20" y="116">deq</text>
<rect class="bx dash" x="140" y="96" width="78" height="30"/><text class="s m" x="179" y="116" text-anchor="middle">empty</text>
<rect class="bx" x="250" y="96" width="26" height="30"/><text class="mono" x="263" y="116" text-anchor="middle">c</text>
<rect class="bxa" x="276" y="96" width="26" height="30"/><text class="mono" x="289" y="116" text-anchor="middle">b</text>
<rect class="bxo" x="360" y="96" width="30" height="30"/><text class="mono" x="375" y="116" text-anchor="middle">a</text>
<text class="s wa" x="250" y="140">poured 3, popped a</text>
<text class="s" x="20" y="172">enq d</text>
<rect class="bxa" x="140" y="152" width="26" height="30"/><text class="mono" x="153" y="172" text-anchor="middle">d</text>
<rect class="bx" x="250" y="152" width="26" height="30"/><text class="mono" x="263" y="172" text-anchor="middle">c</text>
<rect class="bxa" x="276" y="152" width="26" height="30"/><text class="mono" x="289" y="172" text-anchor="middle">b</text>
<text class="m" x="375" y="172" text-anchor="middle">—</text>
<text class="s" x="20" y="228">deq</text>
<rect class="bx" x="140" y="208" width="26" height="30"/><text class="mono" x="153" y="228" text-anchor="middle">d</text>
<rect class="bx" x="250" y="208" width="26" height="30"/><text class="mono" x="263" y="228" text-anchor="middle">c</text>
<rect class="bxo" x="360" y="208" width="30" height="30"/><text class="mono" x="375" y="228" text-anchor="middle">b</text>
<text class="s ok" x="250" y="252">no pour: out not empty</text>
<text class="s m" x="20" y="284">Each stack is a Python list: right end = top.</text>
</svg>
<figcaption>The first dequeue pours once; the second just pops b, so d waits its turn.</figcaption>
</figure>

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

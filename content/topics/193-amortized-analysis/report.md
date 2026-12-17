# 193 — Amortized analysis

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Amortized analysis asks: *over a long sequence of operations, what does each operation cost on average?* It exists because the per-operation worst-case bound can be misleadingly pessimistic. The key distinction from average-case analysis is that amortized analysis "does not make any assumption about the distribution of the data values" — it is "a worst case analysis, but for a sequence of operations, rather than for individual operations." The trick is to "spread out" the costs, "think of insurance where everyone can pay a relatively modest amount despite some catastrophic costs." The standard motivation: "the vast majority of the operations are cheap, but some of the operations are expensive. If we can show that the expensive operations are particularly rare we can 'charge them' to" the cheap ones.

The tool is the **amortized cost** — "an artificial cost" assigned to an operation such that the sum of amortized costs is an upper bound on the sum of true costs. Three methods compute it, "all of these give correct answers":
- **Aggregate analysis**: bound the total cost T(n) of n operations, amortized cost = T(n)/n.
- **Accounting method** (the intuitive one): "assigns to each operation an amortized cost which may differ from its actual cost." Early/cheap operations "accumulate a saved credit" that later pays for the expensive ones; the non-negative running balance guarantees the upper bound.
- **Potential method**: the credit is a function (the *potential*) of the data-structure state; "the amortized cost is the immediate cost plus the change in potential."

Two canonical worked examples make it click. **Dynamic array push**: the occasional O(n) resize copies all elements, but the resizes form a geometric series, so "the average time per push operation is O(1)." **Two-list FIFO queue**: an individual dequeue can take O(n) (emptying the output list), and a naive worst case over n operations gives O(n²), "not a very accurate characterization"; but each element is pushed at most twice and popped at most once, so the accounting method charges $2 to each element — "the cost of each enqueue is 3 and of each dequeue is 1," both amortized O(1). The binary-counter example (Cornell) is the third: n increments naively bound by O(n log n) because the worst increment flips O(log n) bits, but an accounting scheme "costing $2 per increment" banks enough to pay for every bit-flip, giving amortized O(1) per increment and O(n) total. The method was "formally introduced by Robert Tarjan in his 1985 paper Amortized Computational Complexity," and it now applies "ubiquitously" to data structures like the dynamic array (item 198) and union-find.

## Deep reads

### Source 1: Wikipedia — Amortized analysis
**URL:** https://en.wikipedia.org/wiki/Amortized_analysis
- "The motivation for amortized analysis is that looking at the worst-case run time can be too pessimistic. Instead, amortized analysis averages the running times of operations in a sequence over that sequence."
- "amortized analysis does not make any assumption about the distribution of the data values... a worst case analysis, but for a sequence of operations, rather than for individual operations."
- "Three approaches are commonly used... the aggregate method, the accounting method, and the potential method. All of these give correct answers."
- "formally introduced by Robert Tarjan in his 1985 paper Amortized Computational Complexity."
- Dynamic array: "the times for steps that scale the array add in a geometric series... the average time per push operation is [O(1)]."
- Queue: "we can perform a sequence of n dequeue operations in only O(n) time, which implies that the amortized time of each dequeue operation is [O(1)]."

### Source 2: Cornell CS 312 — Lecture 18 Amortized Algorithms
**URL:** https://www.cs.cornell.edu/courses/cs312/2006sp/lectures/lec18.html
- "It uses the fact that we are analyzing a sequence to 'spread out' the costs (think of insurance where everyone can pay a relatively modest amount despite some catastrophic costs)."
- Binary counter: "a sequence of increments of the [counter]... When the result of the increment operation is n, the number of bits that change is at most 1+floor(lg n)."
- Accounting: "simple scheme, costing $2 per increment, is to use up the $1 to flip each 1-bit... This shows that the amortized cost of the increment is 2, and the overall time is O(n) for n increments."
- Queue: "A conventional worst case analysis would establish that dequeue takes O(n)... O(n^2) is not a very accurate characterization."
- "an element enqueued and never dequeued then it is pushed at most twice and popped at most once. Thus the cost of each enqueue is 3 and of each dequeue is 1."

### Source 3: Wikipedia — Accounting method (computer science)
**URL:** https://en.wikipedia.org/wiki/Accounting_method_(computer_science)
- "the accounting method is a method of amortized analysis based on accounting."
- "The accounting method often gives a more intuitive account of the amortized cost of an operation than either aggregate analysis or the potential method."
- Assigns each operation an amortized cost; the running "credit"/bank balance must stay non-negative, which is what makes the amortized cost a valid upper bound on the true total.

## The single fact

**Amortized analysis spreads the cost of a long sequence of operations so that each operation is charged an amortized cost (upper bounded by the accounting method's banked credit), yielding the true per-operation cost — O(1) for dynamic-array push and two-list queue enqueue/dequeue — where the per-operation worst-case is O(n); it is a worst-case analysis of the *sequence*, not the individual operation, and it differs from average-case analysis because it assumes nothing about the data distribution.**

## What is still missing

- The potential-method worked example in full (the accounting method carries the worked examples here; CLRS §17.2–17.3 is the reference).
- Union-find and skip-list amortized bounds (the other canonical Tarjan uses).
- The connection to the dynamic-array amortized append (item 198) is the natural next application.
- The next item: recursion, call stack, iterative vs recursive.

## Next targets

- Item 194: "Recursion, call stack, iterative vs recursive"

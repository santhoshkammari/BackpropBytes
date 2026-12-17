# 192 — Complexity classes, time vs space, trade-offs

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Time and space are the two resources we pay for every algorithm. **Time complexity** is "the amount of resources required to run it" focused on computation time; **space complexity** is the "amount of memory space required to solve an instance of the computational problem as a function of characteristics of the input" — which splits into *input space* and *auxiliary space*. Both are usually expressed asymptotically (item 191) and measured in the **worst case** ("the maximum amount of time required for inputs of a given size") or, less commonly, the **average case**. The practical classes that matter in interviews, from fast to slow, are: logarithmic (binary search — "the search space within the dictionary decreases as the algorithm gets closer to the target word"), linear, linearithmic (`n log n` — "Fastest possible comparison sort. Fast Fourier Transform."), polynomial (the class **P**), exponential, and superpolynomial. **Cobham's thesis** gives the practical meaning: "polynomial time is a synonym for 'tractable', 'feasible', 'efficient', or 'fast'"; anything superpolynomial "lies outside the complexity class P" and is "impractical." The complexity classes formalize this: **P** = problems solvable in polynomial time on a deterministic Turing machine, **NP** = solvable in polynomial time on a non-deterministic machine (the non-deterministic machine "considers all possible choices simultaneously"), **ZPP/RP/BPP** = the zero-error / one-sided-error / two-sided-error polynomial-time classes with a probabilistic machine, and **BQP** = the quantum counterpart. The P vs NP question — "If any one of these problems [Knapsack, TSP, SAT, all NP-complete] could be solved in polynomial time on a deterministic machine, then all NP problems could also be solved in polynomial time, and one would have P = NP" — is unresolved and conjectured false, which is why NP-complete problems are "intrinsically difficult."

The **trade-off** dimension: time and space are not independent. The canonical one is **memoization / caching** (item 194's companion) — "reducing the runtime by increasing memory usage." Space complexity has its own hierarchy: the **space hierarchy theorem** says more space buys more problems, and **LOGSPACE** (sub-linear memory, O(log n), "a constant number of counters") is the workhorse for data too large for RAM. The **Immerman–Szelepcsényi theorem** even shows a qualitative difference between time and space: nondeterministic *time* classes are not believed to be closed under complementation, but space classes are. So "how much memory can I use?" is a real, independent constraint in the same family as "how much time do I have."

## Deep reads

### Source 1: Wikipedia — Time complexity
**URL:** https://en.wikipedia.org/wiki/Time_complexity
- "worst-case time complexity, which is the maximum amount of time required for inputs of a given size."
- "Problems for which a deterministic polynomial-time algorithm exist belong to the complexity class P, which is central in the field of computational complexity theory."
- "Cobham's thesis states that polynomial time is a synonym for 'tractable', 'feasible', 'efficient', or 'fast'."
- Table: linearithmic time `n log n` = "Fastest possible comparison sort. Fast Fourier Transform."; polynomial time (P) = "Karmarkar's algorithm for linear programming. AKS primality test."
- "Simulating an NP-algorithm on a deterministic computer usually takes 'exponential time'."
- "As of 2017 it is generally conjectured that P ≠ NP, with the practical implication that the worst cases of NP problems are intrinsically difficult to solve."

### Source 2: Wikipedia — Space complexity
**URL:** https://en.wikipedia.org/wiki/Space_complexity
- "the space complexity of an algorithm or a data structure is the amount of memory space required to solve an instance of the computational problem as a function of characteristics of the input."
- "This includes the memory space used by its inputs, called input space, and any other (auxiliary) memory it uses during execution, which is called auxiliary space."
- "L or LOGSPACE is the set of problems that can be solved by a deterministic Turing machine using only O(log n) memory space."
- "The space hierarchy theorem states that, for all space-constructible functions s(n) there exists a problem that can be solved by a machine with s(n) memory space, but cannot be solved by a machine with asymptotically less than s(n) space."
- "LOGSPACE and other sub-linear space complexity is useful when processing large data that cannot fit into a computer's RAM."

### Source 3: Wikipedia — Computational complexity
**URL:** https://en.wikipedia.org/wiki/Computational_complexity
- "the complexity of a problem is the complexity of the best algorithms that allow solving the problem."
- "the complexity of an algorithm is always an upper bound on the complexity of the problem solved by this algorithm."
- "the non-deterministic time complexity is the time needed, when the best choices are always made."
- "A problem is NP-complete if, roughly speaking, it is in NP and is not easier than any other NP problem."
- "Many combinatorial problems, such as the Knapsack problem, the travelling salesman problem, and the Boolean satisfiability problem are NP-complete."
- "If any one of these problems could be solved in polynomial time on a deterministic machine, then all NP problems could also be solved in polynomial time, and one would have P = NP."

## The single fact

**Time complexity = how long, space complexity = how much memory (input + auxiliary space); the useful classes are log → n log n → polynomial (P) → exponential, with Cobham's thesis marking polynomial = "tractable"; P vs NP is the unresolved question of whether "guess in polytime" equals "find in polytime," and time-space trade-offs (memoization, DP tables, LOGSPACE) are a real, independent dimension of algorithm cost.**

## What is still missing

- A worked "which class is my problem in" mapping (item 195 does this from constraints).
- The NP-complete reduction machinery (why TSP/SAT/Knapsack are *complete*, not just hard).
- The amortized-analysis distinction from average-case (item 193).
- The next item: amortized analysis.

## Next targets

- Item 193: "Amortized analysis"

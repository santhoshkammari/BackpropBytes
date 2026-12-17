# 195 — Reading constraints to guess complexity

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The skill is: before writing a single line of code, read two things from the problem statement — **the time limit** and **the maximum input size** (the constraint, e.g. "n ≤ 100 000") — and ask "which complexity will survive?" The mental model is "A modern computer can do roughly 10^8 (100 million) basic operations per second." So the procedure is: "take the worst case n, plug it into your guessed complexity, and compare against the 10^8 operations per second rule of thumb." Worked: "Let's say the time limit is 1 second and the constraints say n can be up to 100 000 (10^5): An O(n^2) idea needs 10^5 · 10^5 = 10^10 operations - about 100 seconds. Hopeless, don't even write it. An O(n log n) idea needs about 10^5 · 17 ≈ 2 · 10^6 operations - a few milliseconds. Go for it."

The **cheat sheet** (for a typical 1-second limit) is the whole art in one table:
- n ≤ 20 — O(2^n) is fine
- n ≤ 500 — O(n^3) is fine
- n ≤ 5 000 — O(n^2) is fine
- n ≤ 1 000 000 — O(n log n) is fine
- n larger than that — you need O(n), or better

Two caveats keep it honest. First, "it's a rule of thumb, it's implied that it's not exact and won't always work but it is intended to be a good approximation." Second, the per-second budget depends on the **operation type**, the **language**, and the **compiler flags** — the Codeforces thread makes this concrete with a measured C++ test: a loop of 10^9 `sum = (sum + i) % 10^9+7` costs "3260 ms" in a 2-second limit, while removing the modulo (unsigned addition only) drops it to "514 ms" — "mod(%) will cost 5 times more than plus(+)". The answerers' numbers span "2*10^8" to "5·10^8 operations in total for C++" over a 2-second limit, and "if you're jumping over values in a permutation... you could do that only a few million times per second" while "finding the maximum value in an array... you can do that for total array sizes of up to 10 billion ints." The theoretical underpinning is **asymptotic analysis** — the study of function growth "for large values of the argument," which is exactly why a constraint bound like n ≤ 10^6 (large) lets you "drop constants and lower-order terms" and compare n log n against n^2: at large n the dominant term wins.

So the workflow is: read the time limit + max n → estimate the worst-case n → guess the complexity of your idea (count loops: "a loop multiplies everything inside it by the number of times it runs"; nested loops multiply again) → plug into n and compare to 10^8 ops/sec → if it blows up, "don't even write it" and reach for a faster structure (the n log n target, a hash, a divide-and-conquer) — "Doing this five-second calculation before coding will save you from writing solutions that were doomed from the start."

## Deep reads

### Source 1: LearnToCP — Time Complexity (Basics)
**URL:** https://www.learntocp.com/en/Theory/Basics/Time%20Complexity
- "A modern computer can do roughly 10^8 (100 million) basic operations per second."
- "Before writing any code, look at two things in the problem statement: 1. The time limit 2. The maximum input size (the constraints, e.g. 'n ≤ 100 000')."
- "Then take the worst case n, plug it into your guessed complexity, and compare against the 10^8 operations per second rule of thumb."
- "An O(n^2) idea needs 10^5 · 10^5 = 10^10 operations - about 100 seconds. Hopeless, don't even write it."
- "For most problems O(n log n) is the target."
- Cheat sheet: "n ≤ 20 - O(2^n) is fine; n ≤ 500 - O(n^3) is fine; n ≤ 5 000 - O(n^2) is fine; n ≤ 1 000 000 - O(n log n) is fine; n larger than that - you need O(n), or better."

### Source 2: Codeforces blog — "How many operations per second can my solution be?"
**URL:** https://codeforces.com/blog/entry/17799
- "I know the topcoder judging system and that it will allow a 10^9 solution to pass provided every operation is trivial. Will a 10^9 solution pass in codeforces?"
- "If you do exactly 10^9 operations it may pass, but even a little more could not fit in 2 seconds. And also it depends on the language you are writing in."
- Empirical test: a C++ loop of 10^9 `sum = (sum + i) % 10^9+7` "spends 3260 ms"; removing the modulo drops it to "514 ms." "mod(%) will cost 5 times more than plus(+)".
- "I use 10^8 as a rule of thumb." / "it's a rule of thumb, it's implied that it's not exact and won't always work but it is intended to be a good approximation."
- "The general rule of thumb I'm aware of is 5·10^8 operations in total for C++."
- "Depends on what kind of operation you're doing. If you're jumping over values in a permutation... you could do that only a few million times per second. If you're finding the maximum value in an array... you can do that for total array sizes of up to 10 billion ints."

### Source 3: Wikipedia — Asymptotic analysis
**URL:** https://en.wikipedia.org/wiki/Asymptotic_analysis
- "Asymptotic analysis is a mathematical tool that helps in analyzing the behavior of a function for large values of the argument."
- "The idea is that successive terms provide an increasingly accurate description of the order of growth of f."
- "In case the asymptotic expansion does not converge, for any particular value of the argument there will be a particular partial sum which provides the best approximation."
- Asymptotic equivalence (~) has reflexive, symmetric, transitive properties and allows "asymptotically equivalent functions to be freely exchanged in many algebraic expressions."

## The single fact

**Reading constraints to guess complexity means: read the time limit + max n, plug worst-case n into your guessed complexity, and compare against the 10^8 ops/sec rule of thumb (n ≤ 20 → 2ⁿ, n ≤ 500 → n³, n ≤ 5000 → n², n ≤ 1e6 → n log n, larger → O(n) or better), remembering the per-second budget depends on operation type / language / flags, and that this is justified because asymptotic analysis only cares about growth "for large values of the argument."**

## What is still missing

- A full worked interview problem where the constraint drives the choice of algorithm (lab work, not report text).
- The memory-limit side of the constraint (space limit → auxiliary-space choice).
- The amortized-analysis connection (a "cheap" average operation may still blow a tight time limit on adversarial sequences — item 193).
- The next group: Linear Structures (arrays, hashing, lists, stacks & queues) from item 196.

## Next targets

- Item 196: "Brute force to optimal, and talking it through"
- Then item 197+: Linear Structures group (arrays, hashing, lists, stacks & queues)

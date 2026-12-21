# 195 — Reading constraints to guess complexity

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The skill is: before writing a single line of code, read two things from the problem statement — **the time limit** and **the maximum input size** (the constraint, e.g. "n ≤ 100 000") — and ask "which complexity will survive?" The mental model is "A modern computer can do roughly 10^8 (100 million) basic operations per second." So the procedure is: "take the worst case n, plug it into your guessed complexity, and compare against the 10^8 operations per second rule of thumb." Worked: "Let's say the time limit is 1 second and the constraints say n can be up to 100 000 (10^5): An O(n^2) idea needs 10^5 · 10^5 = 10^10 operations - about 100 seconds. Hopeless, don't even write it. An O(n log n) idea needs about 10^5 · 17 ≈ 2 · 10^6 operations - a few milliseconds. Go for it."

<figure class="dg">
<svg viewBox="0 0 440 242" role="img" aria-label="Log scale of operations for n equal 10 to the 5 and a 1 second limit. The n log n idea needs about 2 times 10 to the 6 operations, about 0.02 seconds, well under the 10 to the 8 budget line. The n squared idea needs 10 to the 10 operations, about 100 seconds, far past it."><title>Log scale of operations for n equal 10 to the 5 and a 1 second limit. The n log n idea needs about 2 times 10 to the 6 operations, about 0.02 seconds, well under the 10 to the 8 budget line. The n squared idea needs 10 to the 10 operations, about 100 seconds, far past it.</title><desc>Plug the worst n into each idea and compare with the 10⁸-per-second budget: n log n fits with room to spare, n² is 100 times over.</desc>
<text class="h" x="220" y="22" text-anchor="middle">n = 10⁵, time limit 1 s</text>
<text class="s" x="40" y="52">O(n log n): 10⁵ · 17 ≈ 2·10⁶ ops</text>
<rect class="bxo" x="40" y="60" width="214.2" height="24" rx="2"/>
<text class="s ok" x="246.2" y="77" text-anchor="end">≈ 0.02 s</text>
<text class="s" x="40" y="112">O(n²): 10⁵ · 10⁵ = 10¹⁰ ops</text>
<rect class="bxw" x="40" y="120" width="340" height="24" rx="2"/>
<text class="s wa" x="372" y="137" text-anchor="end">≈ 100 s</text>
<path class="la dash" d="M312,48 V160"/>
<text class="s ac" x="312" y="176" text-anchor="middle">budget: 10⁸ ops = 1 s</text>
<path class="ln" d="M40,196 H380"/>
<path class="ln" d="M40,196 v5"/>
<text class="s m" x="40" y="214" text-anchor="middle">1</text>
<path class="ln" d="M108,196 v5"/>
<text class="s m" x="108" y="214" text-anchor="middle">10²</text>
<path class="ln" d="M176,196 v5"/>
<text class="s m" x="176" y="214" text-anchor="middle">10⁴</text>
<path class="ln" d="M244,196 v5"/>
<text class="s m" x="244" y="214" text-anchor="middle">10⁶</text>
<path class="ln" d="M312,196 v5"/>
<text class="s m" x="312" y="214" text-anchor="middle">10⁸</text>
<path class="ln" d="M380,196 v5"/>
<text class="s m" x="380" y="214" text-anchor="middle">10¹⁰</text>
<text class="s m" x="210" y="232" text-anchor="middle">operations (log scale)</text>
</svg>
<figcaption>Plug the worst n into each idea and compare with the 10⁸-per-second budget: n log n fits with room to spare, n² is 100 times over.</figcaption>
</figure>

The **cheat sheet** (for a typical 1-second limit) is the whole art in one table:
- n ≤ 20 — O(2^n) is fine
- n ≤ 500 — O(n^3) is fine
- n ≤ 5 000 — O(n^2) is fine
- n ≤ 1 000 000 — O(n log n) is fine
- n larger than that — you need O(n), or better

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="Bars on a log scale of operations at the largest n of each cheat-sheet row: 2 to the 20 is about 1.0 times 10 to the 6, 500 cubed is 1.25 times 10 to the 8, 5000 squared is 2.5 times 10 to the 7, and 10 to the 6 times log n is about 2 times 10 to the 7. All end near or under the 10 to the 8 line."><title>Bars on a log scale of operations at the largest n of each cheat-sheet row: 2 to the 20 is about 1.0 times 10 to the 6, 500 cubed is 1.25 times 10 to the 8, 5000 squared is 2.5 times 10 to the 7, and 10 to the 6 times log n is about 2 times 10 to the 7. All end near or under the 10 to the 8 line.</title><desc>Each cutoff in the cheat sheet is just where that complexity reaches about 10⁸ operations, the one-second budget.</desc>
<text class="h" x="230" y="22" text-anchor="middle">Cheat sheet: work at the largest n</text>
<text class="s" x="130" y="62" text-anchor="end">n ≤ 20, 2ⁿ</text>
<rect class="bxa" x="140" y="46" width="61.2" height="22" rx="2"/>
<text class="s" x="452" y="62" text-anchor="end">≈1.0·10⁶</text>
<text class="s" x="130" y="98" text-anchor="end">n ≤ 500, n³</text>
<rect class="bxa" x="140" y="82" width="185.8" height="22" rx="2"/>
<text class="s" x="452" y="98" text-anchor="end">1.25·10⁸</text>
<text class="s" x="130" y="134" text-anchor="end">n ≤ 5 000, n²</text>
<rect class="bxa" x="140" y="118" width="143.9" height="22" rx="2"/>
<text class="s" x="452" y="134" text-anchor="end">2.5·10⁷</text>
<text class="s" x="130" y="170" text-anchor="end">n ≤ 10⁶, n log n</text>
<rect class="bxa" x="140" y="154" width="138" height="22" rx="2"/>
<text class="s" x="452" y="170" text-anchor="end">≈2·10⁷</text>
<path class="lw dash" d="M320,38 V190"/>
<text class="s wa" x="316" y="206" text-anchor="middle">10⁸ ops ≈ 1 s</text>
<path class="ln" d="M140,220 H380"/>
<path class="ln" d="M140,220 v5"/>
<text class="s m" x="140" y="238" text-anchor="middle">10⁵</text>
<path class="ln" d="M200,220 v5"/>
<text class="s m" x="200" y="238" text-anchor="middle">10⁶</text>
<path class="ln" d="M260,220 v5"/>
<text class="s m" x="260" y="238" text-anchor="middle">10⁷</text>
<path class="ln" d="M320,220 v5"/>
<text class="s m" x="320" y="238" text-anchor="middle">10⁸</text>
<path class="ln" d="M380,220 v5"/>
<text class="s m" x="380" y="238" text-anchor="middle">10⁹</text>
</svg>
<figcaption>Each cutoff in the cheat sheet is just where that complexity reaches about 10⁸ operations, the one-second budget.</figcaption>
</figure>

Two caveats keep it honest. First, "it's a rule of thumb, it's implied that it's not exact and won't always work but it is intended to be a good approximation." Second, the per-second budget depends on the **operation type**, the **language**, and the **compiler flags** — the Codeforces thread makes this concrete with a measured C++ test: a loop of 10^9 `sum = (sum + i) % 10^9+7` costs "3260 ms" in a 2-second limit, while removing the modulo (unsigned addition only) drops it to "514 ms" — "mod(%) will cost 5 times more than plus(+)". The answerers' numbers span "2*10^8" to "5·10^8 operations in total for C++" over a 2-second limit, and "if you're jumping over values in a permutation... you could do that only a few million times per second" while "finding the maximum value in an array... you can do that for total array sizes of up to 10 billion ints." The theoretical underpinning is **asymptotic analysis** — the study of function growth "for large values of the argument," which is exactly why a constraint bound like n ≤ 10^6 (large) lets you "drop constants and lower-order terms" and compare n log n against n^2: at large n the dominant term wins.

<figure class="dg">
<svg viewBox="0 0 440 220" role="img" aria-label="Bars of measured time for 10 to the 9 loop steps in C++. With a modulo in each step it takes 3260 milliseconds, past the 2 second limit. With plain addition it takes 514 milliseconds."><title>Bars of measured time for 10 to the 9 loop steps in C++. With a modulo in each step it takes 3260 milliseconds, past the 2 second limit. With plain addition it takes 514 milliseconds.</title><desc>Same count of steps, very different time: the kind of operation decides how many fit in a second.</desc>
<text class="h" x="220" y="22" text-anchor="middle">10⁹ loop steps, measured in C++</text>
<text class="s mono" x="30" y="52">sum = (sum + i) % (10⁹+7)</text>
<rect class="bxw" x="30" y="60" width="326" height="24" rx="2"/>
<text class="s wa" x="362" y="77">3260 ms</text>
<text class="s mono" x="30" y="112">sum = sum + i (no %)</text>
<rect class="bxo" x="30" y="120" width="51.4" height="24" rx="2"/>
<text class="s ok" x="87.4" y="137">514 ms</text>
<path class="la dash" d="M230.0,40 V156"/>
<text class="s ac" x="230" y="172" text-anchor="middle">2 s time limit</text>
<path class="ln" d="M30,190 H380.0"/>
<path class="ln" d="M30.0,190 v5"/>
<text class="s m" x="30" y="208" text-anchor="middle">0 s</text>
<path class="ln" d="M130.0,190 v5"/>
<text class="s m" x="130" y="208" text-anchor="middle">1 s</text>
<path class="ln" d="M230.0,190 v5"/>
<text class="s m" x="230" y="208" text-anchor="middle">2 s</text>
<path class="ln" d="M330.0,190 v5"/>
<text class="s m" x="330" y="208" text-anchor="middle">3 s</text>
</svg>
<figcaption>Same count of steps, very different time: the kind of operation decides how many fit in a second.</figcaption>
</figure>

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

# 192 — Complexity classes, time vs space, trade-offs

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Time and space are the two resources we pay for every algorithm. **Time complexity** is "the amount of resources required to run it" focused on computation time; **space complexity** is the "amount of memory space required to solve an instance of the computational problem as a function of characteristics of the input" — which splits into *input space* and *auxiliary space*. Both are usually expressed asymptotically (item 191) and measured in the **worst case** ("the maximum amount of time required for inputs of a given size") or, less commonly, the **average case**. The practical classes that matter in interviews, from fast to slow, are: logarithmic (binary search — "the search space within the dictionary decreases as the algorithm gets closer to the target word"), linear, linearithmic (`n log n` — "Fastest possible comparison sort. Fast Fourier Transform."), polynomial (the class **P**), exponential, and superpolynomial. **Cobham's thesis** gives the practical meaning: "polynomial time is a synonym for 'tractable', 'feasible', 'efficient', or 'fast'"; anything superpolynomial "lies outside the complexity class P" and is "impractical." The complexity classes formalize this: **P** = problems solvable in polynomial time on a deterministic Turing machine, **NP** = solvable in polynomial time on a non-deterministic machine (the non-deterministic machine "considers all possible choices simultaneously"), **ZPP/RP/BPP** = the zero-error / one-sided-error / two-sided-error polynomial-time classes with a probabilistic machine, and **BQP** = the quantum counterpart. The P vs NP question — "If any one of these problems [Knapsack, TSP, SAT, all NP-complete] could be solved in polynomial time on a deterministic machine, then all NP problems could also be solved in polynomial time, and one would have P = NP" — is unresolved and conjectured false, which is why NP-complete problems are "intrinsically difficult."

<figure class="dg">
<svg viewBox="0 0 460 302" role="img" aria-label="Bars on a log scale of steps at n equal 1000: log n about 10, n 1000, n log n about 10000, n squared a million, n cubed a billion, all polynomial and in P; 2 to the n is about 10 to the 301, far off the chart and outside P."><title>Bars on a log scale of steps at n equal 1000: log n about 10, n 1000, n log n about 10000, n squared a million, n cubed a billion, all polynomial and in P; 2 to the n is about 10 to the 301, far off the chart and outside P.</title><desc>At n = 1,000 every polynomial class stays at or below a billion steps, while 2ⁿ is about 10³⁰¹: this gap is the line Cobham’s thesis draws.</desc>
<text class="h" x="230" y="22" text-anchor="middle">Steps at n = 1,000 (log scale)</text>
<text class="s" x="86" y="59" text-anchor="end">log n</text>
<rect class="bxa" x="96" y="44" width="30" height="20" rx="2"/>
<text class="s" x="132" y="59">≈10</text>
<text class="s m" x="163.6" y="59">binary search</text>
<text class="s" x="86" y="89" text-anchor="end">n</text>
<rect class="bxa" x="96" y="74" width="90" height="20" rx="2"/>
<text class="s" x="192" y="89">1,000</text>
<text class="s" x="86" y="119" text-anchor="end">n log n</text>
<rect class="bxa" x="96" y="104" width="120" height="20" rx="2"/>
<text class="s" x="222" y="119">≈10,000</text>
<text class="s m" x="282.4" y="119">comparison sort</text>
<text class="s" x="86" y="149" text-anchor="end">n²</text>
<rect class="bxa" x="96" y="134" width="180" height="20" rx="2"/>
<text class="s" x="282" y="149">10⁶</text>
<text class="s" x="86" y="179" text-anchor="end">n³</text>
<rect class="bxa" x="96" y="164" width="270" height="20" rx="2"/>
<text class="s" x="372" y="179">10⁹</text>
<path class="ln dash" d="M20,210 H440"/>
<text class="s ok" x="20" y="204">↑ polynomial: in P, "tractable"</text>
<text class="s wa" x="440" y="226" text-anchor="end">↓ exponential: outside P</text>
<text class="s" x="86" y="253" text-anchor="end">2ⁿ</text>
<rect class="bxw" x="96" y="238" width="300" height="20" rx="2"/>
<path class="ln" d="M396,235 l6,13 l-6,13"/>
<text class="s wa" x="410" y="253">≈10³⁰¹</text>
<path class="ln" d="M96,274 H396"/>
<path class="ln" d="M96,274 v5"/>
<text class="s m" x="96" y="292" text-anchor="middle">1</text>
<path class="ln" d="M186,274 v5"/>
<text class="s m" x="186" y="292" text-anchor="middle">10³</text>
<path class="ln" d="M276,274 v5"/>
<text class="s m" x="276" y="292" text-anchor="middle">10⁶</text>
<path class="ln" d="M366,274 v5"/>
<text class="s m" x="366" y="292" text-anchor="middle">10⁹</text>
</svg>
<figcaption>At n = 1,000 every polynomial class stays at or below a billion steps, while 2ⁿ is about 10³⁰¹: this gap is the line Cobham’s thesis draws.</figcaption>
</figure>

The **trade-off** dimension: time and space are not independent. The canonical one is **memoization / caching** (item 194's companion) — "reducing the runtime by increasing memory usage." Space complexity has its own hierarchy: the **space hierarchy theorem** says more space buys more problems, and **LOGSPACE** (sub-linear memory, O(log n), "a constant number of counters") is the workhorse for data too large for RAM. The **Immerman–Szelepcsényi theorem** even shows a qualitative difference between time and space: nondeterministic *time* classes are not believed to be closed under complementation, but space classes are. So "how much memory can I use?" is a real, independent constraint in the same family as "how much time do I have."

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Two ways to find a duplicate in the input 4, 1, 7, 1. Nested loops keep only two counters i and j, so O(1) extra space, but take O(n squared) time. A hash set stores seen values, so O(n) extra space, but takes O(n) time."><title>Two ways to find a duplicate in the input 4, 1, 7, 1. Nested loops keep only two counters i and j, so O(1) extra space, but take O(n squared) time. A hash set stores seen values, so O(n) extra space, but takes O(n) time.</title><desc>Both read the same n inputs; the hash set buys O(n) time by paying O(n) extra (auxiliary) memory, the nested loops do the reverse.</desc>
<text class="h" x="230" y="22" text-anchor="middle">Any duplicate? Same answer, two costs</text>
<rect class="bx" x="20" y="36" width="200" height="252" rx="8"/>
<text x="120" y="58" text-anchor="middle">Nested loops</text>
<text class="s m" x="120" y="76" text-anchor="middle">compare every pair</text>
<rect class="bxa" x="56" y="90" width="32" height="28"/>
<text class="mono" x="72" y="109" text-anchor="middle">4</text>
<rect class="bxa" x="88" y="90" width="32" height="28"/>
<text class="mono" x="104" y="109" text-anchor="middle">1</text>
<rect class="bxa" x="120" y="90" width="32" height="28"/>
<text class="mono" x="136" y="109" text-anchor="middle">7</text>
<rect class="bxa" x="152" y="90" width="32" height="28"/>
<text class="mono" x="168" y="109" text-anchor="middle">1</text>
<text class="s m" x="120" y="134" text-anchor="middle">input space: n</text>
<rect class="bxo" x="70" y="148" width="40" height="28" rx="4"/>
<text class="mono" x="90" y="167" text-anchor="middle">i</text>
<rect class="bxo" x="130" y="148" width="40" height="28" rx="4"/>
<text class="mono" x="150" y="167" text-anchor="middle">j</text>
<text class="s ok" x="120" y="194" text-anchor="middle">aux space: O(1)</text>
<rect class="bxw" x="50" y="210" width="140" height="30" rx="5"/>
<text x="120" y="230" text-anchor="middle">O(n²) time</text>
<text class="s m" x="120" y="262" text-anchor="middle">n(n−1)/2 pairs</text>
<rect class="bx" x="240" y="36" width="200" height="252" rx="8"/>
<text x="340" y="58" text-anchor="middle">Hash set</text>
<text class="s m" x="340" y="76" text-anchor="middle">remember seen values</text>
<rect class="bxa" x="276" y="90" width="32" height="28"/>
<text class="mono" x="292" y="109" text-anchor="middle">4</text>
<rect class="bxa" x="308" y="90" width="32" height="28"/>
<text class="mono" x="324" y="109" text-anchor="middle">1</text>
<rect class="bxa" x="340" y="90" width="32" height="28"/>
<text class="mono" x="356" y="109" text-anchor="middle">7</text>
<rect class="bxa" x="372" y="90" width="32" height="28"/>
<text class="mono" x="388" y="109" text-anchor="middle">1</text>
<text class="s m" x="340" y="134" text-anchor="middle">input space: n</text>
<rect class="bxw" x="280" y="148" width="120" height="28" rx="4"/>
<text class="mono" x="340" y="167" text-anchor="middle">{4, 1, 7}</text>
<text class="s wa" x="340" y="194" text-anchor="middle">aux space: O(n)</text>
<rect class="bxo" x="270" y="210" width="140" height="30" rx="5"/>
<text x="340" y="230" text-anchor="middle">O(n) time</text>
<text class="s m" x="340" y="262" text-anchor="middle">one pass over n</text>
</svg>
<figcaption>Both read the same n inputs; the hash set buys O(n) time by paying O(n) extra (auxiliary) memory, the nested loops do the reverse.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 440 260" role="img" aria-label="Inside NP sit P, with examples AKS primality and linear programming, and NP-complete, with Knapsack, TSP and SAT. A dashed arrow says if one NP-complete problem moves into P then P equals NP, which is open and believed false."><title>Inside NP sit P, with examples AKS primality and linear programming, and NP-complete, with Knapsack, TSP and SAT. A dashed arrow says if one NP-complete problem moves into P then P equals NP, which is open and believed false.</title><desc>NP-complete problems are the hardest in NP: a fast algorithm for any one of them would pull all of NP into P.</desc>
<defs><marker id="d191a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="220" y="22" text-anchor="middle">P, NP and NP-complete (if P ≠ NP)</text>
<rect class="bx" x="20" y="36" width="400" height="166" rx="22"/>
<text class="s" x="40" y="60">NP: a guessed answer can be checked fast</text>
<rect class="bxo" x="40" y="74" width="160" height="108" rx="40"/>
<text class="h" x="120" y="104" text-anchor="middle">P</text>
<text class="s" x="120" y="126" text-anchor="middle">solved fast</text>
<text class="s m" x="120" y="146" text-anchor="middle">AKS primality</text>
<text class="s m" x="120" y="162" text-anchor="middle">linear programming</text>
<rect class="bxw" x="240" y="74" width="160" height="108" rx="40"/>
<text class="h" x="320" y="104" text-anchor="middle">NP-complete</text>
<text class="s m" x="320" y="126" text-anchor="middle">Knapsack</text>
<text class="s m" x="320" y="144" text-anchor="middle">TSP</text>
<text class="s m" x="320" y="162" text-anchor="middle">SAT</text>
<path class="lw dash" d="M238,128 H204" marker-end="url(#d191a)"/>
<text class="s" x="220" y="228" text-anchor="middle">one NP-complete problem in P ⇒ P = NP</text>
<text class="s m" x="220" y="246" text-anchor="middle">open question, believed false</text>
</svg>
<figcaption>NP-complete problems are the hardest in NP: a fast algorithm for any one of them would pull all of NP into P.</figcaption>
</figure>

## The single fact

**Time complexity = how long, space complexity = how much memory (input + auxiliary space); the useful classes are log → n log n → polynomial (P) → exponential, with Cobham's thesis marking polynomial = "tractable"; P vs NP is the unresolved question of whether "guess in polytime" equals "find in polytime," and time-space trade-offs (memoization, DP tables, LOGSPACE) are a real, independent dimension of algorithm cost.**

## What is still missing

- A worked "which class is my problem in" mapping (item 195 does this from constraints).
- The NP-complete reduction machinery (why TSP/SAT/Knapsack are *complete*, not just hard).
- The amortized-analysis distinction from average-case (item 193).
- The next item: amortized analysis.

## Next targets

- Item 193: "Amortized analysis"

# 191 — Big-O, Big-Theta, Big-Omega notation

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Three asymptotic notations describe how an algorithm's running time (or memory) grows as the input grows. The letter in each notation is the key: **O** (for German *Ordnung*, "order") is an **upper bound**, **Omega** is a **lower bound**, and **Theta** is a **tight** bound (both at once). All three come from the Bachmann–Landau family, proposed by Paul Bachmann in 1894 and extended by Edmund Landau in 1909. The shared rule is the same: we drop constants and lower-order terms because they matter far less than the dominant growth term when n is large — "the difference between n and 2n is nothing compared to the difference between n and n²." Formally, `f = O(g)` means `|f(x)| ≤ c·|g(x)|` for some constant `c`; `f = Ω(g)` means `|f(x)| ≥ c·|g(x)|` for some constant `c`; `f = Θ(g)` means both — equivalently, the ratio `f/g` is bounded between two constants. Wikipedia's crisp summary: "While all three statements are true, progressively more information is contained in each." In practice, Big O is the default tool (upper bounds are easy to prove and are all a user needs to know a solution is "fast enough"), Big Omega is a lower bound (harder, says the algorithm is at least this slow), and Big Theta is the tight answer (at both bounds). The worked simplification on the Theta page — `3n² + 4n + 5` simplifies to `Θ(n²)` because the n² term dominates and constants/lower-order terms are omitted — is the everyday mechanic you use when reading or writing a complexity claim.

## Deep reads

### Source 1: Wikipedia — Big O notation
**URL:** https://en.wikipedia.org/wiki/Big_O_notation
- "In computer science, big O notation is used to classify algorithms by how their run time or space requirements grow with the input."
- "A description of a function in terms of big O notation only provides an upper bound on the growth rate of the function."
- "The number [c] is called the implied constant because it is normally not specified."
- "In most applications, one chooses the function g appearing within the argument of the big O to be as simple a form as possible, omitting constant factors and lower order terms."
- "Bachmann proposed the notation in 1894 and Landau extended it in 1909."
- "While all three statements are true, progressively more information is contained in each."

### Source 2: Wikipedia — Big Omega notation
**URL:** https://en.wikipedia.org/wiki/Big_Omega_notation
- "Big Omega notation ... describes a function's growth rate as an asymptotic lower bound."
- `f(x) = Ω(g(x))` if `|f(x)| ≥ c·|g(x)|` for some positive constant `c`.
- Table of common classes, e.g. exponential row: "Finding the (exact) solution to the travelling salesman problem using dynamic programming."

### Source 3: Wikipedia — Theta notation
**URL:** https://en.wikipedia.org/wiki/Theta_notation
- "Big Theta notation ... describes a function's growth rate as a tight asymptotic bound."
- "If g is also never zero ... an equivalent definition is that the ratio f/g is bounded, i.e., ... c·g(x) ≤ |f(x)| ≤ C·g(x)."
- Worked example: "Let f(n) = 3n² + 4n + 5 ... Omitting this factor results in the simplified form [Θ(n²)]."
- "In computer science it is common to define big Theta as also defining a set of functions."

## The single fact

**Big O = upper bound, Big Omega = lower bound, Big Theta = tight (two-sided) bound; all three drop constants and lower-order terms, and "while all three statements are true, progressively more information is contained in each" (O ⊂ Θ ⊂ Ω in information content).**

## What is still missing

- A worked interview-style problem (e.g., "what is the complexity of this loop?") — lab work, not report text.
- The little-o / little-omega strict variants (strictly smaller/greater, not just bounded).
- The P vs NP and "tractability" story (item 192).
- The next item: complexity classes, time vs space, trade-offs.

## Next targets

- Item 192: "Complexity classes, time vs space, trade-offs"

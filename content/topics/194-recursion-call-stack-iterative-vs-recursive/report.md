# 194 — Recursion, call stack, iterative vs recursive

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Recursion** is when a function calls itself. It is supported in nearly every language by allowing "a function to call itself from within its own code," and a few functional languages (e.g. Clojure) have "no built-in looping constructs" and rely "solely on recursion." A correct recursive function has exactly two parts — a **base case** and a **recursive case**: "one or more base case(s) and one or more recursive case(s)." The base case "specifies input values for which the function can provide a result directly, without any further recursion" and "prevents infinite regress"; the recursive case "breaks down a problem into smaller sub-problems of the same form" so each step "approaches a base case, ensuring progress toward termination." This structure "mirrors the logic of mathematical induction." Without a base case, "the recursion may continue indefinitely, leading to non-termination or even stack overflow errors."

The **call stack** is the machine mechanism that makes recursion possible. It is "a stack data structure that stores information about the active subroutines and inline blocks of a computer program," whose main job is "to keep track of the point to which each active subroutine should return control when it finishes executing." Each call **pushes** a frame (return address + local variables + parameters) onto the stack; the call is "winding." When the subroutine returns, it **pops** the frame — "unwinding." Recursion works because "such activations of subroutines may be nested to any level (recursive as a special case), hence the stack structure," and "by providing reentrancy, recursion is automatically supported." The stack is finite, so "if the pushing consumes all of the space allocated for the call stack, an error called a stack overflow occurs, generally causing the program to crash." That finiteness is the reason recursion is more expensive: "Repeatedly calling a function from within itself may cause the call stack to have a size equal to the sum of the input sizes of all involved calls."

**Iterative vs recursive** is the decision. Recursion is "more natural and flexible" for expressing algorithms — "tree traversals, such as depth-first search... use a recursive case to process each subtree... eventually stopping at leaf nodes (the base case)"; "merge sort... recursively sorts and merges divided subarrays... until each subarray consists of one element"; Fibonacci is "summing the two previous numbers." But "for problems that can be solved easily by iteration, recursion is generally less efficient," because each level costs a stack frame (local variables, parameters, return address) and the finite stack can overflow. Two escapes: (1) **tail call optimization** — "compiler-optimization techniques such as tail call optimization may improve computational performance over a naive recursive implementation" (reuses one frame instead of growing); (2) **memoization** — "an optimization technique used primarily to speed up computer programs. It works by storing the results of expensive calls to pure functions" in "a hash table," trading memory for time. Memoization is "a typical example of a space–time trade-off, where the runtime of a program is reduced by increasing its memory usage," and it turns the exponential naive recursion (the reason recursion is slow) into a fast one — e.g. it made a top-down ambiguous-grammar parser run in "polynomial time" instead of exponential. Iteration (a loop) uses the heap or a constant-size local variable instead of the stack, so it avoids the overflow risk and the per-level frame cost; the classic rewrite of a recursive Fibonacci is a bottom-up DP loop — the *iterative* counterpart of memoization.

## Deep reads

### Source 1: Wikipedia — Recursion (computer science)
**URL:** https://en.wikipedia.org/wiki/Recursion_(computer_science)
- "Most computer programming languages support recursion by allowing a function to call itself from within its own code."
- "Some functional programming languages (for instance, Clojure) do not define any built-in looping constructs, and instead rely solely on recursion."
- "The definition of a recursive function is typically divided into two parts: one or more base case(s) and one or more recursive case(s)."
- "This structure mirrors the logic of mathematical induction."
- "Base cases are essential because they prevent infinite regress. In other words, they define a stopping condition that terminates the recursion."
- "Repeatedly calling a function from within itself may cause the call stack to have a size equal to the sum of the input sizes of all involved calls. It follows that, for problems that can be solved easily by iteration, recursion is generally less efficient."
- "Tail call optimization may improve computational performance over a naive recursive implementation."
- Examples: DFS (recursive case = each subtree, base case = leaf), merge sort (recursive case = sort+merge subarrays, base case = one element), Fibonacci (base cases n=0, n=1).

### Source 2: Wikipedia — Call stack
**URL:** https://en.wikipedia.org/wiki/Call_stack
- "a call stack is a stack data structure that stores information about the active subroutines and inline blocks of a computer program."
- "The main reason for having one is to keep track of the point to which each active subroutine should return control when it finishes executing."
- "Such activations of subroutines may be nested to any level (recursive as a special case), hence the stack structure."
- "If the pushing consumes all of the space allocated for the call stack, an error called a stack overflow occurs, generally causing the program to crash."
- "Adding a block's or subroutine's entry to the call stack is sometimes called 'winding', and removing entries 'unwinding'."
- "by providing reentrancy, recursion is automatically supported. When a function calls itself recursively, a return address needs to be stored for each activation... Stack structures provide this capability automatically."
- Local variables: "allocate space for this use by simply moving the top of the stack by enough to provide the space. This is very fast when compared to dynamic memory allocation, which uses the heap space."

### Source 3: Wikipedia — Memoization
**URL:** https://en.wikipedia.org/wiki/Memoization
- "memoization is an optimization technique used primarily to speed up computer programs. It works by storing the results of expensive calls to pure functions, so that these results can be returned quickly should the same inputs occur again."
- "It is a type of caching, normally implemented using a hash table."
- "It is a typical example of a space–time trade-off, where the runtime of a program is reduced by increasing its memory usage."
- "A function can only be memoized if it is referentially transparent."
- "introducing automatic memoization to a simple backtracking recursive descent parser to solve the problem of exponential time complexity."
- "a top-down parsing algorithm that uses memoization for refraining redundant computations to accommodate any form of ambiguous CFG in polynomial time."

## The single fact

**Recursion is a function calling itself, structured as base case + recursive case (mirroring induction), made possible by the call stack (which pushes a frame per activation and can overflow when exhausted); recursion is more natural and flexible but less efficient than iteration (stack-frame cost, overflow risk), and the two escapes are tail-call optimization and memoization — the latter a space–time trade-off that converts naive exponential recursion into fast polynomial time.**

## What is still missing

- A worked rewrite of a specific recursive algorithm into both an iterative loop and a memoized form (lab work, not report text).
- Concrete stack-overflow thresholds per environment (depends on frame size, stack size — not universal).
- Tail-call optimization's real-world availability (not all languages guarantee it; Python notably does not).
- The next item: reading constraints to guess complexity.

## Next targets

- Item 195: "Reading constraints to guess complexity"

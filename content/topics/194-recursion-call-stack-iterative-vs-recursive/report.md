# 194 — Recursion, call stack, iterative vs recursive

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Recursion** is when a function calls itself. It is supported in nearly every language by allowing "a function to call itself from within its own code," and a few functional languages (e.g. Clojure) have "no built-in looping constructs" and rely "solely on recursion." A correct recursive function has exactly two parts — a **base case** and a **recursive case**: "one or more base case(s) and one or more recursive case(s)." The base case "specifies input values for which the function can provide a result directly, without any further recursion" and "prevents infinite regress"; the recursive case "breaks down a problem into smaller sub-problems of the same form" so each step "approaches a base case, ensuring progress toward termination." This structure "mirrors the logic of mathematical induction." Without a base case, "the recursion may continue indefinitely, leading to non-termination or even stack overflow errors."

<figure class="dg">
<svg viewBox="0 0 440 314" role="img" aria-label="Call tree of fib(4). Inner calls fib(4), fib(3) and fib(2) are the recursive case and split into fib(n-1) and fib(n-2). Leaves fib(1) and fib(0) are base cases that return 1 and 0 directly. fib(4) equals 3."><title>Call tree of fib(4). Inner calls fib(4), fib(3) and fib(2) are the recursive case and split into fib(n-1) and fib(n-2). Leaves fib(1) and fib(0) are base cases that return 1 and 0 directly. fib(4) equals 3.</title><desc>Every path shrinks n until it hits a base case (n = 0 or 1); the base cases stop the recursion and their values add up to fib(4) = 3.</desc>
<defs><marker id="d193a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="220" y="22" text-anchor="middle">fib(4): recursive case and base case</text>
<path class="ln" d="M211.2,66 L132.5,94" marker-end="url(#d193a)"/>
<path class="ln" d="M211.2,66 L290,94" marker-end="url(#d193a)"/>
<path class="ln" d="M132.5,124 L80,152" marker-end="url(#d193a)"/>
<path class="ln" d="M132.5,124 L185,152" marker-end="url(#d193a)"/>
<path class="ln" d="M80,182 L45,210" marker-end="url(#d193a)"/>
<path class="ln" d="M80,182 L115,210" marker-end="url(#d193a)"/>
<path class="ln" d="M290,124 L255,152" marker-end="url(#d193a)"/>
<path class="ln" d="M290,124 L325,152" marker-end="url(#d193a)"/>
<rect class="bxa" x="181.2" y="38" width="60" height="28" rx="6"/>
<text class="s mono" x="211.2" y="57" text-anchor="middle">fib(4)</text>
<rect class="bxa" x="102.5" y="96" width="60" height="28" rx="6"/>
<text class="s mono" x="132.5" y="115" text-anchor="middle">fib(3)</text>
<rect class="bxa" x="50" y="154" width="60" height="28" rx="6"/>
<text class="s mono" x="80" y="173" text-anchor="middle">fib(2)</text>
<rect class="bxo" x="15" y="212" width="60" height="28" rx="6"/>
<text class="s mono" x="45" y="231" text-anchor="middle">fib(1)</text>
<text class="s ok" x="45" y="256" text-anchor="middle">= 1</text>
<rect class="bxo" x="85" y="212" width="60" height="28" rx="6"/>
<text class="s mono" x="115" y="231" text-anchor="middle">fib(0)</text>
<text class="s ok" x="115" y="256" text-anchor="middle">= 0</text>
<rect class="bxo" x="155" y="154" width="60" height="28" rx="6"/>
<text class="s mono" x="185" y="173" text-anchor="middle">fib(1)</text>
<text class="s ok" x="185" y="198" text-anchor="middle">= 1</text>
<rect class="bxa" x="260" y="96" width="60" height="28" rx="6"/>
<text class="s mono" x="290" y="115" text-anchor="middle">fib(2)</text>
<rect class="bxo" x="225" y="154" width="60" height="28" rx="6"/>
<text class="s mono" x="255" y="173" text-anchor="middle">fib(1)</text>
<text class="s ok" x="255" y="198" text-anchor="middle">= 1</text>
<rect class="bxo" x="295" y="154" width="60" height="28" rx="6"/>
<text class="s mono" x="325" y="173" text-anchor="middle">fib(0)</text>
<text class="s ok" x="325" y="198" text-anchor="middle">= 0</text>
<text class="s ac" x="249.2" y="57">= 3</text>
<rect class="bxa" x="40" y="267" width="14" height="14" rx="3"/>
<text class="s" x="60" y="278">recursive case: fib(n−1) + fib(n−2)</text>
<rect class="bxo" x="40" y="289" width="14" height="14" rx="3"/>
<text class="s" x="60" y="300">base case: n &lt; 2, return n, stop</text>
</svg>
<figcaption>Every path shrinks n until it hits a base case (n = 0 or 1); the base cases stop the recursion and their values add up to fib(4) = 3.</figcaption>
</figure>

The **call stack** is the machine mechanism that makes recursion possible. It is "a stack data structure that stores information about the active subroutines and inline blocks of a computer program," whose main job is "to keep track of the point to which each active subroutine should return control when it finishes executing." Each call **pushes** a frame (return address + local variables + parameters) onto the stack; the call is "winding." When the subroutine returns, it **pops** the frame — "unwinding." Recursion works because "such activations of subroutines may be nested to any level (recursive as a special case), hence the stack structure," and "by providing reentrancy, recursion is automatically supported." The stack is finite, so "if the pushing consumes all of the space allocated for the call stack, an error called a stack overflow occurs, generally causing the program to crash." That finiteness is the reason recursion is more expensive: "Repeatedly calling a function from within itself may cause the call stack to have a size equal to the sum of the input sizes of all involved calls."

<figure class="dg">
<svg viewBox="0 0 450 294" role="img" aria-label="Five snapshots of the call stack for fib(4). Calls push fib(4), fib(3), fib(2) and fib(1) one on top of the other; fib(1) is a base case at the top. Then fib(1) returns 1 and its frame is popped. A dashed line above marks the stack limit where overflow would happen."><title>Five snapshots of the call stack for fib(4). Calls push fib(4), fib(3), fib(2) and fib(1) one on top of the other; fib(1) is a base case at the top. Then fib(1) returns 1 and its frame is popped. A dashed line above marks the stack limit where overflow would happen.</title><desc>Each call pushes a frame on top (winding); a return pops the top frame (unwinding). Depth here reaches 4 frames for n = 4.</desc>
<defs><marker id="d193c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="225" y="22" text-anchor="middle">The call stack while fib(4) goes deep</text>
<path class="lw dash" d="M20,86 H430"/>
<text class="s wa" x="430" y="80" text-anchor="end">stack limit: overflow past here</text>
<text class="s ac" x="180" y="56" text-anchor="middle">winding (push) →</text>
<text class="s ok" x="386" y="56" text-anchor="middle">unwinding (pop)</text>
<rect class="bxa" x="30" y="208" width="68" height="26" rx="3"/>
<text class="s mono" x="64" y="227" text-anchor="middle">fib(4)</text>
<path class="ln" d="M26,236 H102"/>
<text class="s" x="64" y="254" text-anchor="middle">call 4</text>
<rect class="bx" x="110" y="208" width="68" height="26" rx="3"/>
<text class="s mono" x="144" y="227" text-anchor="middle">fib(4)</text>
<rect class="bxa" x="110" y="180" width="68" height="26" rx="3"/>
<text class="s mono" x="144" y="199" text-anchor="middle">fib(3)</text>
<path class="ln" d="M106,236 H182"/>
<text class="s" x="144" y="254" text-anchor="middle">call 3</text>
<rect class="bx" x="190" y="208" width="68" height="26" rx="3"/>
<text class="s mono" x="224" y="227" text-anchor="middle">fib(4)</text>
<rect class="bx" x="190" y="180" width="68" height="26" rx="3"/>
<text class="s mono" x="224" y="199" text-anchor="middle">fib(3)</text>
<rect class="bxa" x="190" y="152" width="68" height="26" rx="3"/>
<text class="s mono" x="224" y="171" text-anchor="middle">fib(2)</text>
<path class="ln" d="M186,236 H262"/>
<text class="s" x="224" y="254" text-anchor="middle">call 2</text>
<rect class="bx" x="270" y="208" width="68" height="26" rx="3"/>
<text class="s mono" x="304" y="227" text-anchor="middle">fib(4)</text>
<rect class="bx" x="270" y="180" width="68" height="26" rx="3"/>
<text class="s mono" x="304" y="199" text-anchor="middle">fib(3)</text>
<rect class="bx" x="270" y="152" width="68" height="26" rx="3"/>
<text class="s mono" x="304" y="171" text-anchor="middle">fib(2)</text>
<rect class="bxo" x="270" y="124" width="68" height="26" rx="3"/>
<text class="s mono" x="304" y="143" text-anchor="middle">fib(1)</text>
<path class="ln" d="M266,236 H342"/>
<text class="s" x="304" y="254" text-anchor="middle">call 1</text>
<rect class="bx" x="350" y="208" width="68" height="26" rx="3"/>
<text class="s mono" x="384" y="227" text-anchor="middle">fib(4)</text>
<rect class="bx" x="350" y="180" width="68" height="26" rx="3"/>
<text class="s mono" x="384" y="199" text-anchor="middle">fib(3)</text>
<rect class="bxa" x="350" y="152" width="68" height="26" rx="3"/>
<text class="s mono" x="384" y="171" text-anchor="middle">fib(2)</text>
<path class="ln" d="M346,236 H422"/>
<text class="s ok" x="384" y="254" text-anchor="middle">return 1</text>
<text class="s ok" x="304" y="116" text-anchor="middle">base case</text>
<path class="lo dash" d="M338,138 q14,-2 22,14" marker-end="url(#d193c)"/>
<text class="s m" x="225" y="280" text-anchor="middle">one frame = n + locals + return address</text>
</svg>
<figcaption>Each call pushes a frame on top (winding); a return pops the top frame (unwinding). Depth here reaches 4 frames for n = 4.</figcaption>
</figure>

**Iterative vs recursive** is the decision. Recursion is "more natural and flexible" for expressing algorithms — "tree traversals, such as depth-first search... use a recursive case to process each subtree... eventually stopping at leaf nodes (the base case)"; "merge sort... recursively sorts and merges divided subarrays... until each subarray consists of one element"; Fibonacci is "summing the two previous numbers." But "for problems that can be solved easily by iteration, recursion is generally less efficient," because each level costs a stack frame (local variables, parameters, return address) and the finite stack can overflow. Two escapes: (1) **tail call optimization** — "compiler-optimization techniques such as tail call optimization may improve computational performance over a naive recursive implementation" (reuses one frame instead of growing); (2) **memoization** — "an optimization technique used primarily to speed up computer programs. It works by storing the results of expensive calls to pure functions" in "a hash table," trading memory for time. Memoization is "a typical example of a space–time trade-off, where the runtime of a program is reduced by increasing its memory usage," and it turns the exponential naive recursion (the reason recursion is slow) into a fast one — e.g. it made a top-down ambiguous-grammar parser run in "polynomial time" instead of exponential. Iteration (a loop) uses the heap or a constant-size local variable instead of the stack, so it avoids the overflow risk and the per-level frame cost; the classic rewrite of a recursive Fibonacci is a bottom-up DP loop — the *iterative* counterpart of memoization.

<figure class="dg">
<svg viewBox="0 0 450 266" role="img" aria-label="A loop computes fib(5) with only two variables: a and b go from 0, 1 to 1, 1, then 1, 2, 2, 3, 3, 5 and 5, 8, and it returns a equal 5. Naive recursion instead holds frames fib(5) down to fib(1) on the stack at its deepest point."><title>A loop computes fib(5) with only two variables: a and b go from 0, 1 to 1, 1, then 1, 2, 2, 3, 3, 5 and 5, 8, and it returns a equal 5. Naive recursion instead holds frames fib(5) down to fib(1) on the stack at its deepest point.</title><desc>The loop keeps just a and b, while the recursive version stacks up to n frames before the first one returns.</desc>
<text class="h" x="225" y="22" text-anchor="middle">fib(5) as a loop: two numbers, no stack</text>
<text class="s mono" x="225" y="46" text-anchor="middle">a, b = 0, 1; repeat 5 times: a, b = b, a + b</text>
<text class="s m" x="50" y="74" text-anchor="middle">step</text>
<text class="s m" x="100" y="74" text-anchor="middle">a</text>
<text class="s m" x="150" y="74" text-anchor="middle">b</text>
<rect class="bx" x="76" y="82" width="48" height="22"/>
<rect class="bx" x="126" y="82" width="48" height="22"/>
<text class="s" x="50" y="98" text-anchor="middle">start</text>
<text class="mono" x="100" y="98" text-anchor="middle">0</text>
<text class="mono" x="150" y="98" text-anchor="middle">1</text>
<rect class="bx" x="76" y="106" width="48" height="22"/>
<rect class="bx" x="126" y="106" width="48" height="22"/>
<text class="s" x="50" y="122" text-anchor="middle">1</text>
<text class="mono" x="100" y="122" text-anchor="middle">1</text>
<text class="mono" x="150" y="122" text-anchor="middle">1</text>
<rect class="bx" x="76" y="130" width="48" height="22"/>
<rect class="bx" x="126" y="130" width="48" height="22"/>
<text class="s" x="50" y="146" text-anchor="middle">2</text>
<text class="mono" x="100" y="146" text-anchor="middle">1</text>
<text class="mono" x="150" y="146" text-anchor="middle">2</text>
<rect class="bx" x="76" y="154" width="48" height="22"/>
<rect class="bx" x="126" y="154" width="48" height="22"/>
<text class="s" x="50" y="170" text-anchor="middle">3</text>
<text class="mono" x="100" y="170" text-anchor="middle">2</text>
<text class="mono" x="150" y="170" text-anchor="middle">3</text>
<rect class="bx" x="76" y="178" width="48" height="22"/>
<rect class="bx" x="126" y="178" width="48" height="22"/>
<text class="s" x="50" y="194" text-anchor="middle">4</text>
<text class="mono" x="100" y="194" text-anchor="middle">3</text>
<text class="mono" x="150" y="194" text-anchor="middle">5</text>
<rect class="bxo" x="76" y="202" width="48" height="22"/>
<rect class="bx" x="126" y="202" width="48" height="22"/>
<text class="s" x="50" y="218" text-anchor="middle">5</text>
<text class="mono" x="100" y="218" text-anchor="middle">5</text>
<text class="mono" x="150" y="218" text-anchor="middle">8</text>
<text class="s ok" x="100" y="244" text-anchor="middle">return a = 5</text>
<text class="s m" x="330" y="74" text-anchor="middle">memory at the deepest point</text>
<text x="270" y="100" text-anchor="middle">loop</text>
<rect class="bxo" x="240" y="206" width="28" height="26" rx="3"/>
<text class="mono" x="254" y="224" text-anchor="middle">a</text>
<rect class="bxo" x="272" y="206" width="28" height="26" rx="3"/>
<text class="mono" x="286" y="224" text-anchor="middle">b</text>
<text class="s ok" x="270" y="252" text-anchor="middle">O(1)</text>
<text x="380" y="100" text-anchor="middle">recursion</text>
<rect class="bx" x="346" y="206" width="68" height="24" rx="3"/>
<text class="s mono" x="380" y="223" text-anchor="middle">fib(5)</text>
<rect class="bx" x="346" y="180" width="68" height="24" rx="3"/>
<text class="s mono" x="380" y="197" text-anchor="middle">fib(4)</text>
<rect class="bx" x="346" y="154" width="68" height="24" rx="3"/>
<text class="s mono" x="380" y="171" text-anchor="middle">fib(3)</text>
<rect class="bx" x="346" y="128" width="68" height="24" rx="3"/>
<text class="s mono" x="380" y="145" text-anchor="middle">fib(2)</text>
<rect class="bxw" x="346" y="102" width="68" height="24" rx="3"/>
<text class="s mono" x="380" y="119" text-anchor="middle">fib(1)</text>
<text class="s wa" x="380" y="252" text-anchor="middle">n frames: O(n)</text>
<path class="ln" d="M230,232 H430"/>
</svg>
<figcaption>The loop keeps just a and b, while the recursive version stacks up to n frames before the first one returns.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 460 306" role="img" aria-label="Call tree of fib(5) with 15 nodes, each labelled with its n. Nine calls remain with memoization: six compute a new value and three repeats of fib(1), fib(2) and fib(3) become memo hits; the six calls under those repeats are skipped. A memo table stores fib(0) to fib(5): 0, 1, 1, 2, 3, 5."><title>Call tree of fib(5) with 15 nodes, each labelled with its n. Nine calls remain with memoization: six compute a new value and three repeats of fib(1), fib(2) and fib(3) become memo hits; the six calls under those repeats are skipped. A memo table stores fib(0) to fib(5): 0, 1, 1, 2, 3, 5.</title><desc>Naive recursion recomputes fib(3) and fib(2) again and again; with a memo table each repeat becomes one lookup and the whole dashed subtree under it is skipped.</desc>
<text class="h" x="230" y="22" text-anchor="middle">fib(5): 15 calls, many repeats</text>
<path class="ln" d="M180.6,72 L114.8,92"/>
<path class="ln" d="M180.6,72 L246.5,92"/>
<path class="ln" d="M114.8,116 L76.5,136"/>
<path class="ln" d="M114.8,116 L153,136"/>
<path class="ln" d="M76.5,160 L51,180"/>
<path class="ln" d="M76.5,160 L102,180"/>
<path class="ln" d="M51,204 L34,224"/>
<path class="ln" d="M51,204 L68,224"/>
<path class="ln dash" d="M153,160 L136,180"/>
<path class="ln dash" d="M153,160 L170,180"/>
<path class="ln dash" d="M246.5,116 L221,136"/>
<path class="ln dash" d="M246.5,116 L272,136"/>
<path class="ln dash" d="M221,160 L204,180"/>
<path class="ln dash" d="M221,160 L238,180"/>
<circle class="bxa" cx="180.6" cy="60" r="12"/>
<text class="s mono" x="180.6" y="65" text-anchor="middle">5</text>
<circle class="bxa" cx="114.8" cy="104" r="12"/>
<text class="s mono" x="114.8" y="109" text-anchor="middle">4</text>
<circle class="bxa" cx="76.5" cy="148" r="12"/>
<text class="s mono" x="76.5" y="153" text-anchor="middle">3</text>
<circle class="bxa" cx="51" cy="192" r="12"/>
<text class="s mono" x="51" y="197" text-anchor="middle">2</text>
<circle class="bxa" cx="34" cy="236" r="12"/>
<text class="s mono" x="34" y="241" text-anchor="middle">1</text>
<circle class="bxa" cx="68" cy="236" r="12"/>
<text class="s mono" x="68" y="241" text-anchor="middle">0</text>
<circle class="bxw" cx="102" cy="192" r="12"/>
<text class="s mono" x="102" y="197" text-anchor="middle">1</text>
<circle class="bxw" cx="153" cy="148" r="12"/>
<text class="s mono" x="153" y="153" text-anchor="middle">2</text>
<circle class="ln dash" cx="136" cy="192" r="12"/>
<text class="s mono m" x="136" y="197" text-anchor="middle">1</text>
<circle class="ln dash" cx="170" cy="192" r="12"/>
<text class="s mono m" x="170" y="197" text-anchor="middle">0</text>
<circle class="bxw" cx="246.5" cy="104" r="12"/>
<text class="s mono" x="246.5" y="109" text-anchor="middle">3</text>
<circle class="ln dash" cx="221" cy="148" r="12"/>
<text class="s mono m" x="221" y="153" text-anchor="middle">2</text>
<circle class="ln dash" cx="204" cy="192" r="12"/>
<text class="s mono m" x="204" y="197" text-anchor="middle">1</text>
<circle class="ln dash" cx="238" cy="192" r="12"/>
<text class="s mono m" x="238" y="197" text-anchor="middle">0</text>
<circle class="ln dash" cx="272" cy="148" r="12"/>
<text class="s mono m" x="272" y="153" text-anchor="middle">1</text>
<text class="s" x="380" y="64" text-anchor="middle">memo table</text>
<rect class="bx" x="330" y="74" width="50" height="24"/>
<rect class="bxo" x="380" y="74" width="50" height="24"/>
<text class="s mono" x="355" y="91" text-anchor="middle">n=0</text>
<text class="mono" x="405" y="91" text-anchor="middle">0</text>
<rect class="bx" x="330" y="100" width="50" height="24"/>
<rect class="bxo" x="380" y="100" width="50" height="24"/>
<text class="s mono" x="355" y="117" text-anchor="middle">n=1</text>
<text class="mono" x="405" y="117" text-anchor="middle">1</text>
<rect class="bx" x="330" y="126" width="50" height="24"/>
<rect class="bxo" x="380" y="126" width="50" height="24"/>
<text class="s mono" x="355" y="143" text-anchor="middle">n=2</text>
<text class="mono" x="405" y="143" text-anchor="middle">1</text>
<rect class="bx" x="330" y="152" width="50" height="24"/>
<rect class="bxo" x="380" y="152" width="50" height="24"/>
<text class="s mono" x="355" y="169" text-anchor="middle">n=3</text>
<text class="mono" x="405" y="169" text-anchor="middle">2</text>
<rect class="bx" x="330" y="178" width="50" height="24"/>
<rect class="bxo" x="380" y="178" width="50" height="24"/>
<text class="s mono" x="355" y="195" text-anchor="middle">n=4</text>
<text class="mono" x="405" y="195" text-anchor="middle">3</text>
<rect class="bx" x="330" y="204" width="50" height="24"/>
<rect class="bxo" x="380" y="204" width="50" height="24"/>
<text class="s mono" x="355" y="221" text-anchor="middle">n=5</text>
<text class="mono" x="405" y="221" text-anchor="middle">5</text>
<circle class="bxa" cx="30" cy="266" r="7"/>
<text class="s" x="44" y="270">computed once</text>
<circle class="bxw" cx="170" cy="266" r="7"/>
<text class="s" x="184" y="270">repeat: memo hit</text>
<circle class="ln dash" cx="340" cy="266" r="7"/>
<text class="s m" x="354" y="270">skipped</text>
<text class="s" x="230" y="294" text-anchor="middle">naive: 15 calls · with memo: 9 calls, 6 results stored</text>
</svg>
<figcaption>Naive recursion recomputes fib(3) and fib(2) again and again; with a memo table each repeat becomes one lookup and the whole dashed subtree under it is skipped.</figcaption>
</figure>

## The single fact

**Recursion is a function calling itself, structured as base case + recursive case (mirroring induction), made possible by the call stack (which pushes a frame per activation and can overflow when exhausted); recursion is more natural and flexible but less efficient than iteration (stack-frame cost, overflow risk), and the two escapes are tail-call optimization and memoization — the latter a space–time trade-off that converts naive exponential recursion into fast polynomial time.**

## What is still missing

- A worked rewrite of a specific recursive algorithm into both an iterative loop and a memoized form (lab work, not report text).
- Concrete stack-overflow thresholds per environment (depends on frame size, stack size — not universal).
- Tail-call optimization's real-world availability (not all languages guarantee it; Python notably does not).
- The next item: reading constraints to guess complexity.

## Next targets

- Item 195: "Reading constraints to guess complexity"

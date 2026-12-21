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

<figure class="dg">
<svg viewBox="0 0 460 326" role="img" aria-label="Bar chart of bit flips for increments 1 to 16 of a binary counter: mostly 1 or 2, with spikes of 3, 4 and 5 at 4, 8 and 16. A dashed line at 2 is the amortized charge. A line of dots shows the saved bank, which equals the number of 1 bits and never drops below zero. Totals: 31 flips, 32 dollars paid."><title>Bar chart of bit flips for increments 1 to 16 of a binary counter: mostly 1 or 2, with spikes of 3, 4 and 5 at 4, 8 and 16. A dashed line at 2 is the amortized charge. A line of dots shows the saved bank, which equals the number of 1 bits and never drops below zero. Totals: 31 flips, 32 dollars paid.</title><desc>Real costs spike now and then, but a flat $2 per increment always covers them: the leftover credit (one per 1-bit) pays for the next spike.</desc>
<text class="h" x="230" y="22" text-anchor="middle">Binary counter: pay $2 per increment</text>
<path class="ln" d="M60,236 H418"/>
<path class="ln" d="M60,236 V74"/>
<path class="ln" d="M56,236 h4"/>
<text class="s m" x="52" y="240" text-anchor="end">0</text>
<path class="ln" d="M56,206 h4"/>
<text class="s m" x="52" y="210" text-anchor="end">1</text>
<path class="ln" d="M56,176 h4"/>
<text class="s m" x="52" y="180" text-anchor="end">2</text>
<path class="ln" d="M56,146 h4"/>
<text class="s m" x="52" y="150" text-anchor="end">3</text>
<path class="ln" d="M56,116 h4"/>
<text class="s m" x="52" y="120" text-anchor="end">4</text>
<path class="ln" d="M56,86 h4"/>
<text class="s m" x="52" y="90" text-anchor="end">5</text>
<rect class="bxa" x="64" y="206" width="14" height="30"/>
<text class="s m" x="71" y="252" text-anchor="middle">1</text>
<rect class="bxa" x="86" y="176" width="14" height="60"/>
<rect class="bxa" x="108" y="206" width="14" height="30"/>
<rect class="bxw" x="130" y="146" width="14" height="90"/>
<text class="s m" x="137" y="252" text-anchor="middle">4</text>
<rect class="bxa" x="152" y="206" width="14" height="30"/>
<rect class="bxa" x="174" y="176" width="14" height="60"/>
<rect class="bxa" x="196" y="206" width="14" height="30"/>
<rect class="bxw" x="218" y="116" width="14" height="120"/>
<text class="s m" x="225" y="252" text-anchor="middle">8</text>
<rect class="bxa" x="240" y="206" width="14" height="30"/>
<rect class="bxa" x="262" y="176" width="14" height="60"/>
<rect class="bxa" x="284" y="206" width="14" height="30"/>
<rect class="bxw" x="306" y="146" width="14" height="90"/>
<text class="s m" x="313" y="252" text-anchor="middle">12</text>
<rect class="bxa" x="328" y="206" width="14" height="30"/>
<rect class="bxa" x="350" y="176" width="14" height="60"/>
<rect class="bxa" x="372" y="206" width="14" height="30"/>
<rect class="bxw" x="394" y="86" width="14" height="150"/>
<text class="s m" x="401" y="252" text-anchor="middle">16</text>
<path class="la dash" d="M60,176 H412"/>
<path class="lo" d="M71,206 L93,206 L115,176 L137,206 L159,176 L181,176 L203,146 L225,206 L247,176 L269,176 L291,146 L313,176 L335,146 L357,146 L379,116 L401,206"/>
<circle class="fo" cx="71" cy="206" r="3"/>
<circle class="fo" cx="93" cy="206" r="3"/>
<circle class="fo" cx="115" cy="176" r="3"/>
<circle class="fo" cx="137" cy="206" r="3"/>
<circle class="fo" cx="159" cy="176" r="3"/>
<circle class="fo" cx="181" cy="176" r="3"/>
<circle class="fo" cx="203" cy="146" r="3"/>
<circle class="fo" cx="225" cy="206" r="3"/>
<circle class="fo" cx="247" cy="176" r="3"/>
<circle class="fo" cx="269" cy="176" r="3"/>
<circle class="fo" cx="291" cy="146" r="3"/>
<circle class="fo" cx="313" cy="176" r="3"/>
<circle class="fo" cx="335" cy="146" r="3"/>
<circle class="fo" cx="357" cy="146" r="3"/>
<circle class="fo" cx="379" cy="116" r="3"/>
<circle class="fo" cx="401" cy="206" r="3"/>
<text class="s m" x="236" y="270" text-anchor="middle">increment number</text>
<text class="s m" x="16" y="68">bit flips</text>
<rect class="bxa" x="20" y="282" width="14" height="12"/>
<text class="s" x="40" y="292">real cost</text>
<path class="la dash" d="M130,288 h24"/>
<text class="s ac" x="160" y="292">$2 paid</text>
<path class="lo" d="M240,288 h24"/>
<circle class="fo" cx="252" cy="288" r="3"/>
<text class="s ok" x="270" y="292">bank left</text>
<text class="s" x="230" y="314" text-anchor="middle">16 increments: 31 flips, $32 paid, bank never &lt; 0</text>
</svg>
<figcaption>Real costs spike now and then, but a flat $2 per increment always covers them: the leftover credit (one per 1-bit) pays for the next spike.</figcaption>
</figure>

Two canonical worked examples make it click. **Dynamic array push**: the occasional O(n) resize copies all elements, but the resizes form a geometric series, so "the average time per push operation is O(1)." **Two-list FIFO queue**: an individual dequeue can take O(n) (emptying the output list), and a naive worst case over n operations gives O(n²), "not a very accurate characterization"; but each element is pushed at most twice and popped at most once, so the accounting method charges $2 to each element — "the cost of each enqueue is 3 and of each dequeue is 1," both amortized O(1). The binary-counter example (Cornell) is the third: n increments naively bound by O(n log n) because the worst increment flips O(log n) bits, but an accounting scheme "costing $2 per increment" banks enough to pay for every bit-flip, giving amortized O(1) per increment and O(n) total. The method was "formally introduced by Robert Tarjan in his 1985 paper Amortized Computational Complexity," and it now applies "ubiquitously" to data structures like the dynamic array (item 198) and union-find.

<figure class="dg">
<svg viewBox="0 0 460 324" role="img" aria-label="Four steps of a queue built from two lists. Enqueue 1, 2, 3 pushes onto in. The first dequeue finds out empty, moves 3, 2, 1 from in to out, then pops 1. Enqueue 4 goes onto in. The next dequeue pops 2 from out with no move."><title>Four steps of a queue built from two lists. Enqueue 1, 2, 3 pushes onto in. The first dequeue finds out empty, moves 3, 2, 1 from in to out, then pops 1. Enqueue 4 goes onto in. The next dequeue pops 2 from out with no move.</title><desc>Only a dequeue on an empty out list moves items, and each item is moved at most once, so 3 per enqueue and 1 per dequeue pay for everything.</desc>
<defs><marker id="d192a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="230" y="22" text-anchor="middle">Queue from two lists</text>
<text class="s ac" x="195" y="46" text-anchor="middle">in</text>
<text class="s ok" x="325" y="46" text-anchor="middle">out</text>
<text class="s m" x="195" y="60" text-anchor="middle">push here →</text>
<text class="s m" x="325" y="60" text-anchor="middle">pop here →</text>
<text class="s" x="20" y="91">enqueue 1,2,3</text>
<rect class="gr" x="150" y="72" width="90" height="28"/>
<rect class="gr" x="280" y="72" width="90" height="28"/>
<rect class="bxa" x="150" y="72" width="30" height="28"/>
<text class="mono" x="165" y="91" text-anchor="middle">1</text>
<rect class="bxa" x="180" y="72" width="30" height="28"/>
<text class="mono" x="195" y="91" text-anchor="middle">2</text>
<rect class="bxa" x="210" y="72" width="30" height="28"/>
<text class="mono" x="225" y="91" text-anchor="middle">3</text>
<text class="s" x="20" y="137">dequeue</text>
<rect class="gr" x="150" y="118" width="90" height="28"/>
<rect class="gr" x="280" y="118" width="90" height="28"/>
<rect class="bxo" x="280" y="118" width="30" height="28"/>
<text class="mono" x="295" y="137" text-anchor="middle">3</text>
<rect class="bxo" x="310" y="118" width="30" height="28"/>
<text class="mono" x="325" y="137" text-anchor="middle">2</text>
<rect class="bxo" x="340" y="118" width="30" height="28"/>
<text class="mono" x="355" y="137" text-anchor="middle">1</text>
<text class="ok" x="378" y="137">→ 1</text>
<path class="lw dash" d="M230,156 C260,164 260,164 282,150" marker-end="url(#d192a)"/>
<text class="s wa" x="258" y="178" text-anchor="middle">move 3 items first</text>
<text class="s" x="20" y="209">enqueue 4</text>
<rect class="gr" x="150" y="190" width="90" height="28"/>
<rect class="gr" x="280" y="190" width="90" height="28"/>
<rect class="bxa" x="150" y="190" width="30" height="28"/>
<text class="mono" x="165" y="209" text-anchor="middle">4</text>
<rect class="bxo" x="280" y="190" width="30" height="28"/>
<text class="mono" x="295" y="209" text-anchor="middle">3</text>
<rect class="bxo" x="310" y="190" width="30" height="28"/>
<text class="mono" x="325" y="209" text-anchor="middle">2</text>
<text class="s" x="20" y="255">dequeue</text>
<rect class="gr" x="150" y="236" width="90" height="28"/>
<rect class="gr" x="280" y="236" width="90" height="28"/>
<rect class="bxa" x="150" y="236" width="30" height="28"/>
<text class="mono" x="165" y="255" text-anchor="middle">4</text>
<rect class="bxo" x="280" y="236" width="30" height="28"/>
<text class="mono" x="295" y="255" text-anchor="middle">3</text>
<rect class="bxo" x="310" y="236" width="30" height="28"/>
<text class="mono" x="325" y="255" text-anchor="middle">2</text>
<text class="ok" x="378" y="255">→ 2</text>
<text class="s" x="20" y="292">per item: enqueue pays 3 (push in, pop in, push out)</text>
<text class="s" x="20" y="312">dequeue pays 1 (pop out): both O(1) amortized</text>
</svg>
<figcaption>Only a dequeue on an empty out list moves items, and each item is moved at most once, so 3 per enqueue and 1 per dequeue pay for everything.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 380 352" role="img" aria-label="Table of a 4-bit counter from 0 to 8. Each row shows the bits with the flipped bits highlighted, the number of flips (1, 2, 1, 3, 1, 2, 1, 4) and the bank in dollars, equal to the number of 1 bits. Totals: 15 flips for 16 dollars paid."><title>Table of a 4-bit counter from 0 to 8. Each row shows the bits with the flipped bits highlighted, the number of flips (1, 2, 1, 3, 1, 2, 1, 4) and the bank in dollars, equal to the number of 1 bits. Totals: 15 flips for 16 dollars paid.</title><desc>Each increment sets exactly one bit to 1 and pays $1 for it now plus $1 saved on that bit, which later pays to reset it to 0.</desc>
<text class="h" x="190" y="22" text-anchor="middle">Increments 0 → 8, bit by bit</text>
<text class="s m" x="40" y="46" text-anchor="middle">n</text>
<text class="s m" x="140" y="46" text-anchor="middle">bits</text>
<text class="s m" x="240" y="46" text-anchor="middle">flips</text>
<text class="s m" x="320" y="46" text-anchor="middle">bank $</text>
<text class="mono" x="40" y="73" text-anchor="middle">0</text>
<rect class="bx" x="88" y="56" width="26" height="24"/>
<text class="mono" x="101" y="73" text-anchor="middle">0</text>
<rect class="bx" x="114" y="56" width="26" height="24"/>
<text class="mono" x="127" y="73" text-anchor="middle">0</text>
<rect class="bx" x="140" y="56" width="26" height="24"/>
<text class="mono" x="153" y="73" text-anchor="middle">0</text>
<rect class="bx" x="166" y="56" width="26" height="24"/>
<text class="mono" x="179" y="73" text-anchor="middle">0</text>
<text class="mono" x="240" y="73" text-anchor="middle">–</text>
<text class="mono ok" x="320" y="73" text-anchor="middle">0</text>
<text class="mono" x="40" y="101" text-anchor="middle">1</text>
<rect class="bx" x="88" y="84" width="26" height="24"/>
<text class="mono" x="101" y="101" text-anchor="middle">0</text>
<rect class="bx" x="114" y="84" width="26" height="24"/>
<text class="mono" x="127" y="101" text-anchor="middle">0</text>
<rect class="bx" x="140" y="84" width="26" height="24"/>
<text class="mono" x="153" y="101" text-anchor="middle">0</text>
<rect class="bxa" x="166" y="84" width="26" height="24"/>
<text class="mono" x="179" y="101" text-anchor="middle">1</text>
<text class="mono" x="240" y="101" text-anchor="middle">1</text>
<text class="mono ok" x="320" y="101" text-anchor="middle">1</text>
<text class="mono" x="40" y="129" text-anchor="middle">2</text>
<rect class="bx" x="88" y="112" width="26" height="24"/>
<text class="mono" x="101" y="129" text-anchor="middle">0</text>
<rect class="bx" x="114" y="112" width="26" height="24"/>
<text class="mono" x="127" y="129" text-anchor="middle">0</text>
<rect class="bxa" x="140" y="112" width="26" height="24"/>
<text class="mono" x="153" y="129" text-anchor="middle">1</text>
<rect class="bxa" x="166" y="112" width="26" height="24"/>
<text class="mono" x="179" y="129" text-anchor="middle">0</text>
<text class="mono" x="240" y="129" text-anchor="middle">2</text>
<text class="mono ok" x="320" y="129" text-anchor="middle">1</text>
<text class="mono" x="40" y="157" text-anchor="middle">3</text>
<rect class="bx" x="88" y="140" width="26" height="24"/>
<text class="mono" x="101" y="157" text-anchor="middle">0</text>
<rect class="bx" x="114" y="140" width="26" height="24"/>
<text class="mono" x="127" y="157" text-anchor="middle">0</text>
<rect class="bx" x="140" y="140" width="26" height="24"/>
<text class="mono" x="153" y="157" text-anchor="middle">1</text>
<rect class="bxa" x="166" y="140" width="26" height="24"/>
<text class="mono" x="179" y="157" text-anchor="middle">1</text>
<text class="mono" x="240" y="157" text-anchor="middle">1</text>
<text class="mono ok" x="320" y="157" text-anchor="middle">2</text>
<text class="mono" x="40" y="185" text-anchor="middle">4</text>
<rect class="bx" x="88" y="168" width="26" height="24"/>
<text class="mono" x="101" y="185" text-anchor="middle">0</text>
<rect class="bxa" x="114" y="168" width="26" height="24"/>
<text class="mono" x="127" y="185" text-anchor="middle">1</text>
<rect class="bxa" x="140" y="168" width="26" height="24"/>
<text class="mono" x="153" y="185" text-anchor="middle">0</text>
<rect class="bxa" x="166" y="168" width="26" height="24"/>
<text class="mono" x="179" y="185" text-anchor="middle">0</text>
<text class="mono" x="240" y="185" text-anchor="middle">3</text>
<text class="mono ok" x="320" y="185" text-anchor="middle">1</text>
<text class="mono" x="40" y="213" text-anchor="middle">5</text>
<rect class="bx" x="88" y="196" width="26" height="24"/>
<text class="mono" x="101" y="213" text-anchor="middle">0</text>
<rect class="bx" x="114" y="196" width="26" height="24"/>
<text class="mono" x="127" y="213" text-anchor="middle">1</text>
<rect class="bx" x="140" y="196" width="26" height="24"/>
<text class="mono" x="153" y="213" text-anchor="middle">0</text>
<rect class="bxa" x="166" y="196" width="26" height="24"/>
<text class="mono" x="179" y="213" text-anchor="middle">1</text>
<text class="mono" x="240" y="213" text-anchor="middle">1</text>
<text class="mono ok" x="320" y="213" text-anchor="middle">2</text>
<text class="mono" x="40" y="241" text-anchor="middle">6</text>
<rect class="bx" x="88" y="224" width="26" height="24"/>
<text class="mono" x="101" y="241" text-anchor="middle">0</text>
<rect class="bx" x="114" y="224" width="26" height="24"/>
<text class="mono" x="127" y="241" text-anchor="middle">1</text>
<rect class="bxa" x="140" y="224" width="26" height="24"/>
<text class="mono" x="153" y="241" text-anchor="middle">1</text>
<rect class="bxa" x="166" y="224" width="26" height="24"/>
<text class="mono" x="179" y="241" text-anchor="middle">0</text>
<text class="mono" x="240" y="241" text-anchor="middle">2</text>
<text class="mono ok" x="320" y="241" text-anchor="middle">2</text>
<text class="mono" x="40" y="269" text-anchor="middle">7</text>
<rect class="bx" x="88" y="252" width="26" height="24"/>
<text class="mono" x="101" y="269" text-anchor="middle">0</text>
<rect class="bx" x="114" y="252" width="26" height="24"/>
<text class="mono" x="127" y="269" text-anchor="middle">1</text>
<rect class="bx" x="140" y="252" width="26" height="24"/>
<text class="mono" x="153" y="269" text-anchor="middle">1</text>
<rect class="bxa" x="166" y="252" width="26" height="24"/>
<text class="mono" x="179" y="269" text-anchor="middle">1</text>
<text class="mono" x="240" y="269" text-anchor="middle">1</text>
<text class="mono ok" x="320" y="269" text-anchor="middle">3</text>
<text class="mono" x="40" y="297" text-anchor="middle">8</text>
<rect class="bxa" x="88" y="280" width="26" height="24"/>
<text class="mono" x="101" y="297" text-anchor="middle">1</text>
<rect class="bxa" x="114" y="280" width="26" height="24"/>
<text class="mono" x="127" y="297" text-anchor="middle">0</text>
<rect class="bxa" x="140" y="280" width="26" height="24"/>
<text class="mono" x="153" y="297" text-anchor="middle">0</text>
<rect class="bxa" x="166" y="280" width="26" height="24"/>
<text class="mono" x="179" y="297" text-anchor="middle">0</text>
<text class="mono" x="240" y="297" text-anchor="middle">4</text>
<text class="mono ok" x="320" y="297" text-anchor="middle">1</text>
<text class="s" x="190" y="322" text-anchor="middle">8 increments: 15 flips, $16 paid</text>
<text class="s m" x="190" y="340" text-anchor="middle">highlighted = bits flipped this step</text>
</svg>
<figcaption>Each increment sets exactly one bit to 1 and pays $1 for it now plus $1 saved on that bit, which later pays to reset it to 0.</figcaption>
</figure>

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

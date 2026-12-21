# 196 — Brute force to optimal, and talking it through

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Two skills live under one roof. The first is the algorithmic move: start from the **brute-force solution** — "systematically checking all possible candidates for whether or not each candidate satisfies the problem's statement" — and turn it into an optimal one. The second is the communication skill: **talking it through** while you do it, so the interviewer sees the thought process even when the final code is not perfect.

### Brute force: the baseline, not the end

Brute-force search, also known as **generate and test**, is "a very general problem-solving technique and algorithmic paradigm that consists of systematically checking all possible candidates for whether or not each candidate satisfies the problem's statement." It is always correct when a solution exists, and it is the fastest thing to write — which is exactly why it is the right first move in an interview: it proves you can solve the problem and gives you a baseline. The catch is the **combinatorial explosion**: "if we are seeking a particular rearrangement of 10 letters, then we have 10! = 3,628,800 candidates to consider... adding one more letter — which is only a 10% increase in the data size — will multiply the number of candidates by 11, a 1000% increase. For 20 letters, the number of candidates is 20!, which is about 2.4×10^18." So brute force is "typically used when the problem size is limited, or when there are problem-specific heuristics that can be used to reduce the set of candidate solutions to a manageable size" — and, importantly, "the simplicity of implementation is more important than processing speed." Ken Thompson's rule: "When in doubt, use brute force."

<figure class="dg">
<svg viewBox="0 0 440 258" role="img" aria-label="Log scale bars of candidates: 10 letters give 10 factorial, 3,628,800; one more letter gives 39,916,800, eleven times more; 20 letters give about 2.4 times 10 to the 18."><title>Log scale bars of candidates: 10 letters give 10 factorial, 3,628,800; one more letter gives 39,916,800, eleven times more; 20 letters give about 2.4 times 10 to the 18.</title><desc>One more letter (10% more data) multiplies the work by 11; doubling to 20 letters makes it about 2.4·10¹⁸ candidates.</desc>
<text class="h" x="220" y="22" text-anchor="middle">Candidates for rearranging letters</text>
<text class="s" x="30" y="48">10 letters: 10! = 3,628,800</text>
<rect class="bxa" x="30" y="56" width="131.2" height="22" rx="2"/>
<text class="s" x="30" y="106">11 letters: 11! = 39,916,800 (×11)</text>
<rect class="bxa" x="30" y="114" width="152" height="22" rx="2"/>
<text class="s" x="30" y="164">20 letters: 20! ≈ 2.4·10¹⁸</text>
<rect class="bxw" x="30" y="172" width="367.6" height="22" rx="2"/>
<text class="s wa" x="192" y="130">+10% data, ×11 work</text>
<path class="ln" d="M30,212 H410"/>
<path class="ln" d="M30,212 v5"/>
<text class="s m" x="30" y="230" text-anchor="middle">1</text>
<path class="ln" d="M90,212 v5"/>
<text class="s m" x="90" y="230" text-anchor="middle">10³</text>
<path class="ln" d="M150,212 v5"/>
<text class="s m" x="150" y="230" text-anchor="middle">10⁶</text>
<path class="ln" d="M210,212 v5"/>
<text class="s m" x="210" y="230" text-anchor="middle">10⁹</text>
<path class="ln" d="M270,212 v5"/>
<text class="s m" x="270" y="230" text-anchor="middle">10¹²</text>
<path class="ln" d="M330,212 v5"/>
<text class="s m" x="330" y="230" text-anchor="middle">10¹⁵</text>
<path class="ln" d="M390,212 v5"/>
<text class="s m" x="390" y="230" text-anchor="middle">10¹⁸</text>
<text class="s m" x="220" y="248" text-anchor="middle">candidates (log scale)</text>
</svg>
<figcaption>One more letter (10% more data) multiplies the work by 11; doubling to 20 letters makes it about 2.4·10¹⁸ candidates.</figcaption>
</figure>

The **basic algorithm** is four procedures — `first(P)`, `next(P, c)`, `valid(P, c)`, `output(P, c)` — and a loop: `c ← first(P); while c ≠ Λ do if valid(P,c) then output(P,c); c ← next(P,c)`. "The algorithm is easily modified to stop after finding the first solution, or a specified number of solutions; or after testing a specified number of candidates, or after spending a given amount of CPU time." That last point is the interview trick: you can *budget* brute force. For a constrained problem with n ≤ 20, O(2^n) brute force is exactly the right tool — you are not "failing"; you have used the optimal method for the constraint (item 195).

<figure class="dg">
<svg viewBox="0 0 420 300" role="img" aria-label="Flow chart: c gets first(P). If c is the empty marker, stop. Otherwise test valid(P, c); if valid, output(P, c). Then c gets next(P, c) and the loop goes back to the empty test."><title>Flow chart: c gets first(P). If c is the empty marker, stop. Otherwise test valid(P, c); if valid, output(P, c). Then c gets next(P, c) and the loop goes back to the empty test.</title><desc>Generate a candidate, test it, output it if valid, move to the next: the loop ends only when next runs out of candidates (Λ).</desc>
<defs><marker id="d195a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d195b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="210" y="22" text-anchor="middle">The brute-force loop</text>
<rect class="bx" x="130" y="36" width="160" height="30" rx="5"/>
<text class="s mono" x="210" y="56" text-anchor="middle">c ← first(P)</text>
<path class="ln" d="M210,66 V84" marker-end="url(#d195a)"/>
<rect class="bxw" x="130" y="86" width="160" height="30" rx="15"/>
<text class="s mono" x="210" y="106" text-anchor="middle">c = Λ ?</text>
<path class="ln" d="M290,101 H332" marker-end="url(#d195a)"/>
<text class="s m" x="311" y="95" text-anchor="middle">yes</text>
<rect class="bxo" x="334" y="86" width="66" height="30" rx="5"/>
<text x="367" y="106" text-anchor="middle">stop</text>
<path class="ln" d="M210,116 V140" marker-end="url(#d195a)"/>
<text class="s m" x="218" y="132">no</text>
<rect class="bxw" x="130" y="142" width="160" height="30" rx="15"/>
<text class="s mono" x="210" y="162" text-anchor="middle">valid(P, c) ?</text>
<path class="ln" d="M210,172 V196" marker-end="url(#d195a)"/>
<text class="s m" x="218" y="188">yes</text>
<rect class="bxo" x="130" y="198" width="160" height="30" rx="5"/>
<text class="s mono" x="210" y="218" text-anchor="middle">output(P, c)</text>
<path class="ln" d="M210,228 V252" marker-end="url(#d195a)"/>
<rect class="bxa" x="130" y="254" width="160" height="30" rx="5"/>
<text class="s mono" x="210" y="274" text-anchor="middle">c ← next(P, c)</text>
<path class="ln" d="M290,157 H350 V269 H292" marker-end="url(#d195a)"/>
<text class="s m" x="358" y="215">no</text>
<path class="la" d="M130,269 H70 V101 H128" marker-end="url(#d195b)"/>
<text class="s ac" x="62" y="190" text-anchor="end">loop</text>
</svg>
<figcaption>Generate a candidate, test it, output it if valid, move to the next: the loop ends only when next runs out of candidates (Λ).</figcaption>
</figure>

### Brute force to optimal: three levers

The Wikipedia article names the three concrete levers for moving from brute force to optimal. (1) **Reduce the search space** with problem-specific heuristics — for the eight queens puzzle this cuts the candidates from 64^8 = 2.8×10^14 (all arrangements) down to 64 choose 8 = 4,426,165,368 (choosing one square per row), and a little more analysis (columns) drops it further: "a little bit of analysis will often lead to dramatic reductions in the number of candidate solutions, and may turn an intractable problem into a trivial one." (2) **Reorder the search space** — "test the most promising candidates first," which turns a worst-case search into a best-case one for the instances that matter. (3) **Switch to an alternative** — the article points to minimax, constraint propagation, pruning, and (for some problems) algorithms that "turn an exponential search into a polynomial one."

<figure class="dg">
<svg viewBox="0 0 440 258" role="img" aria-label="Log scale bars for the eight queens puzzle: 64 to the 8, about 2.8 times 10 to the 14 arrangements if each queen picks any square; 64 choose 8, 4,426,165,368, if the 8 squares must differ; 8 factorial, 40,320, if there is one queen per row and per column."><title>Log scale bars for the eight queens puzzle: 64 to the 8, about 2.8 times 10 to the 14 arrangements if each queen picks any square; 64 choose 8, 4,426,165,368, if the 8 squares must differ; 8 factorial, 40,320, if there is one queen per row and per column.</title><desc>A little analysis shrinks the candidates from about 2.8·10¹⁴ to 40,320, turning a hopeless search into a quick one.</desc>
<text class="h" x="220" y="22" text-anchor="middle">Eight queens: cut the search space</text>
<text class="s" x="30" y="48">any square for each queen: 64⁸ ≈ 2.8·10¹⁴</text>
<rect class="bxw" x="30" y="56" width="346.8" height="22" rx="2"/>
<text class="s" x="30" y="106">8 different squares: C(64,8) ≈ 4.4·10⁹</text>
<rect class="bxa" x="30" y="114" width="231.5" height="22" rx="2"/>
<text class="s" x="30" y="164">one per row and column: 8! = 40,320</text>
<rect class="bxo" x="30" y="172" width="110.5" height="22" rx="2"/>
<path class="ln" d="M30,212 H390"/>
<path class="ln" d="M30,212 v5"/>
<text class="s m" x="30" y="230" text-anchor="middle">1</text>
<path class="ln" d="M102,212 v5"/>
<text class="s m" x="102" y="230" text-anchor="middle">10³</text>
<path class="ln" d="M174,212 v5"/>
<text class="s m" x="174" y="230" text-anchor="middle">10⁶</text>
<path class="ln" d="M246,212 v5"/>
<text class="s m" x="246" y="230" text-anchor="middle">10⁹</text>
<path class="ln" d="M318,212 v5"/>
<text class="s m" x="318" y="230" text-anchor="middle">10¹²</text>
<path class="ln" d="M390,212 v5"/>
<text class="s m" x="390" y="230" text-anchor="middle">10¹⁵</text>
<text class="s m" x="210" y="248" text-anchor="middle">candidates (log scale)</text>
</svg>
<figcaption>A little analysis shrinks the candidates from about 2.8·10¹⁴ to 40,320, turning a hopeless search into a quick one.</figcaption>
</figure>

The **Cynchrony template** is the interview version of those three levers, and it is the single most useful artifact for this item. It fixes the structure: (a) restate the problem and confirm inputs, outputs and edge cases; (b) describe a **simple correct approach and its complexity**; (c) find the **repeated work** in that solution and choose a data structure to remove it, **with a reason**; (d) write the improved plan as 3–5 plain steps and state its time and space complexity; (e) check with the interviewer ("Does this approach sound good before I start coding?"), then code from the plan. The key principle is "give a reason, not a label: 'because I need constant-time lookups by value' is a reason; 'because hash maps are fast' is not."

### The worked example: Two Sum, O(n²) → O(n)

Cynchrony's Two-Sum example is the full "brute force to optimal" explanation spoken aloud, and it is the cleanest model of the whole item:

- "So I need to find two different positions in the array whose values add up to the target, and return those positions. Can I assume there is exactly one valid pair, and that I can't use the same element twice? And what should I return if no pair exists?" — **restate + confirm constraints** (item 195's "read the constraints" in interview form).
- "The simple way is to check every pair with two loops. That works, but it is O(n squared) time, which will be slow for a large array." — **brute force + complexity named**.
- "The repeated work is that for each number I'm searching the rest of the array for its partner. If I store the numbers I've already seen in a hash map, from value to index, then for each new number I can check in constant time whether target minus that number is already in the map. If it is, I return both indices. If not, I add the current number and move on." — **find the repeated work, pick the data structure, give the reason**. This is the search-space-reduction lever (Wikipedia) made concrete: the inner O(n) scan is gone, replaced by an O(1) map lookup.
- "That's one pass, so O(n) time, and O(n) extra space for the map. I'm trading memory for speed." — **complexity + the trade-off named** (item 192's time-vs-space dimension).
- "Duplicates like [3, 3] with target 6 still work, because I check the map before adding the current number. Shall I code this?" — **edge case + confirm**.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Left: a 5 by 5 grid of index pairs with the 10 cells above the diagonal highlighted, the pairs two loops must check, n times n minus 1 over 2. Right: one pass on nums 3, 3 with target 6. At i 0 the map is empty, so 3 is stored at index 0; at i 1 the needed 3 is found, returning 0 and 1."><title>Left: a 5 by 5 grid of index pairs with the 10 cells above the diagonal highlighted, the pairs two loops must check, n times n minus 1 over 2. Right: one pass on nums 3, 3 with target 6. At i 0 the map is empty, so 3 is stored at index 0; at i 1 the needed 3 is found, returning 0 and 1.</title><desc>Two loops test every pair i &lt; j; the hash map replaces the inner loop with one lookup, so each number is handled once, at the cost of O(n) memory.</desc>
<text class="h" x="230" y="22" text-anchor="middle">Two Sum: every pair vs one pass</text>
<rect class="bx" x="16" y="34" width="200" height="254" rx="8"/>
<rect class="bx" x="236" y="34" width="210" height="254" rx="8"/>
<text x="116" y="56" text-anchor="middle">two loops</text>
<text x="341" y="56" text-anchor="middle">one pass + hash map</text>
<text class="s m" x="65" y="84" text-anchor="middle">0</text>
<text class="s m" x="91" y="84" text-anchor="middle">1</text>
<text class="s m" x="117" y="84" text-anchor="middle">2</text>
<text class="s m" x="143" y="84" text-anchor="middle">3</text>
<text class="s m" x="169" y="84" text-anchor="middle">4</text>
<text class="s m" x="42" y="109" text-anchor="end">0</text>
<rect class="gr" x="52" y="92" width="26" height="26"/>
<rect class="bxw" x="78" y="92" width="26" height="26"/>
<rect class="bxw" x="104" y="92" width="26" height="26"/>
<rect class="bxw" x="130" y="92" width="26" height="26"/>
<rect class="bxw" x="156" y="92" width="26" height="26"/>
<text class="s m" x="42" y="135" text-anchor="end">1</text>
<rect class="gr" x="52" y="118" width="26" height="26"/>
<rect class="gr" x="78" y="118" width="26" height="26"/>
<rect class="bxw" x="104" y="118" width="26" height="26"/>
<rect class="bxw" x="130" y="118" width="26" height="26"/>
<rect class="bxw" x="156" y="118" width="26" height="26"/>
<text class="s m" x="42" y="161" text-anchor="end">2</text>
<rect class="gr" x="52" y="144" width="26" height="26"/>
<rect class="gr" x="78" y="144" width="26" height="26"/>
<rect class="gr" x="104" y="144" width="26" height="26"/>
<rect class="bxw" x="130" y="144" width="26" height="26"/>
<rect class="bxw" x="156" y="144" width="26" height="26"/>
<text class="s m" x="42" y="187" text-anchor="end">3</text>
<rect class="gr" x="52" y="170" width="26" height="26"/>
<rect class="gr" x="78" y="170" width="26" height="26"/>
<rect class="gr" x="104" y="170" width="26" height="26"/>
<rect class="gr" x="130" y="170" width="26" height="26"/>
<rect class="bxw" x="156" y="170" width="26" height="26"/>
<text class="s m" x="42" y="213" text-anchor="end">4</text>
<rect class="gr" x="52" y="196" width="26" height="26"/>
<rect class="gr" x="78" y="196" width="26" height="26"/>
<rect class="gr" x="104" y="196" width="26" height="26"/>
<rect class="gr" x="130" y="196" width="26" height="26"/>
<rect class="gr" x="156" y="196" width="26" height="26"/>
<text class="s m" x="48" y="84" text-anchor="end">i\j</text>
<text class="s" x="116" y="246" text-anchor="middle">n = 5: 10 pairs</text>
<text class="s wa" x="116" y="266" text-anchor="middle">n(n−1)/2 → O(n²)</text>
<text class="s mono" x="250" y="84">nums = [3, 3], target 6</text>
<text class="s mono" x="250" y="112">i=0: need 6−3 = 3</text>
<text class="s mono wa" x="250" y="132">map {}: miss</text>
<text class="s mono" x="250" y="152">add 3 → 0</text>
<text class="s mono" x="250" y="184">i=1: need 6−3 = 3</text>
<text class="s mono ok" x="250" y="204">map {3: 0}: found</text>
<text class="s mono ok" x="250" y="224">return [0, 1]</text>
<text class="s ok" x="341" y="246" text-anchor="middle">n lookups → O(n) time</text>
<text class="s m" x="341" y="266" text-anchor="middle">O(n) space for the map</text>
</svg>
<figcaption>Two loops test every pair i &lt; j; the hash map replaces the inner loop with one lookup, so each number is handled once, at the cost of O(n) memory.</figcaption>
</figure>

### Talking it through: the second skill

The Codecademy source adds the complementary framing: "explaining your approach" is (1) **identifying the core problem** ("Core Problem: Organize a CSV of jumbled numbers into full, 10 digit telephone numbers"), (2) **breaking it into steps** (a numbered list: access CSV → print numbers → create output CSV → print seven numbers at a time → write the full number), and (3) **verbalizing each step as you code** ("I finished writing my steps on the whiteboard and started writing the code for each step. I verbalized each step as I wrote the code for each corresponding step."). The argument: "Interviewers across most companies want to see how you will tackle a problem. A solution isn't worth much if you're not able to explain how you got there." The author's Google interview closed with the interviewer saying the solution "wasn't perfect" but "me explaining my approach made up for not having a perfect solution... She told me she was more interested in my thought process rather than my solution." So the skill is not "talk while you code" as theater; it is that **naming the core problem forces you to actually define it**, **naming the steps forces you to sequence the work**, and **naming the brute-force baseline lets you improve it on the record** — each step of the talk is a step of the algorithm itself.

## Deep reads

### Source 1: Wikipedia — Brute-force search
**URL:** https://en.wikipedia.org/wiki/Brute-force_search
- "In computer science, brute-force search or exhaustive search, also known as generate and test, is a very general problem-solving technique and algorithmic paradigm that consists of systematically checking all possible candidates for whether or not each candidate satisfies the problem's statement."
- "While a brute-force search is simple to implement and will always find a solution if it exists, implementation costs are proportional to the number of candidate solutions — which in many practical problems tends to grow very quickly as the size of the problem increases (Combinatorial explosion)."
- "Therefore, brute-force search is typically used when the problem size is limited, or when there are problem-specific heuristics that can be used to reduce the set of candidate solutions to a manageable size."
- "The method is also used when the simplicity of implementation is more important than processing speed."
- "if we are seeking a particular rearrangement of 10 letters, then we have 10! = 3,628,800 candidates... For 20 letters, the number of candidates is 20!, which is about 2.4×10^18."
- "One way to speed up a brute-force algorithm is to reduce the search space, that is, the set of candidate solutions, by using heuristics specific to the problem class."
- "As this example shows, a little bit of analysis will often lead to dramatic reductions in the number of candidate solutions, and may turn an intractable problem into a trivial one."
- "test the most promising candidates first." (reordering)
- "When in doubt, use brute force." — Ken Thompson.

### Source 2: Cynchrony — "How to Explain Your Approach in a Coding Interview"
**URL:** https://www.cynchrony.in/resources/blogs/explain-your-approach-coding-interview
- "Start with the simplest correct solution, even if it is slow. It proves you can solve the problem and gives you a baseline. Then look for the repeated work in that solution and name the data structure that removes it."
- "Always give a reason, not a label: 'because I need constant-time lookups by value' is a reason; 'because hash maps are fast' is not."
- "Finish the plan with time and space complexity for the approach you have chosen, and say what you are trading. Then ask: 'Does this approach sound good before I start coding?'"
- Fixed structure: "Restate the problem and confirm inputs, outputs and edge cases; Describe a simple correct approach and its complexity; Find the repeated work and choose a data structure to remove it, with a reason; Write the improved plan as 3–5 plain steps and state its time and space complexity; Check with the interviewer, then code from the plan."
- Two Sum: "The simple way is to check every pair with two loops. That works, but it is O(n squared) time, which will be slow for a large array."
- Two Sum: "If I store the numbers I've already seen in a hash map, from value to index, then for each new number I can check in constant time whether target minus that number is already in the map."
- Two Sum: "That's one pass, so O(n) time, and O(n) extra space for the map. I'm trading memory for speed."
- "Confirm inputs and outputs"; "Ask about edge cases before you assume"; "Check constraints that change the approach"; "Say what you will do next: 'Let me start with a simple approach, then see if I can improve it.'"

### Source 3: Codecademy — "Why You Should Explain Your Approach During Technical Interviews"
**URL:** https://www.codecademy.com/resources/blog/explain-your-approach-during-interviews
- "I thought about the interviewer's prompt and identified my core problem: Core Problem: Organize a CSV of jumbled numbers into full, 10 digit telephone numbers. Then I broke the problem into several steps."
- "I finished writing my steps on the whiteboard and started writing the code for each step. I verbalized each step as I wrote the code for each corresponding step."
- "The interviewer... told me she was more interested in my thought process rather than my solution."
- "You'll have a solid strategy for generating a solution. You'll have an increased clarity for accomplishing the task at hand."
- "Interviewers across most companies want to see how you will tackle a problem. A solution isn't worth much if you're not able to explain how you got there."
- "Each respective interviewer... told me they wanted to see my thought process, even at the expense of a perfect solution."

## The single fact

**Brute force is the baseline: systematically check every candidate (always correct, always O(all-candidates), doomed by combinatorial explosion at scale); the interview move is to start there, name the repeated work, reduce the search space (or reorder it, or switch to an alternative like a hash map / constraint propagation), and say the complexity before and after — while talking it through as "core problem → brute force + its cost → what's repeated → the fix and its reason → the new cost + trade-off → confirm → code," because the talk is not theater, it is the algorithm: naming the baseline lets you improve it, and the interviewer grades the thought process even when the code is not perfect.**

## What is still missing

- A second worked example beyond Two-Sum (e.g., subset-sum → meet-in-the-middle, or a constraint-propagation example) to show the "alternative" lever from Wikipedia (lab work).
- The "budgeting brute force" discipline: when exactly the brute-force bound is the answer (item 195's cheat sheet) and when it is not.
- The "reason, not a label" principle applied to data-structure choice for a full class of problems (not just Two-Sum).
- The next group: Linear Structures from item 197.

## Next targets

- Item 197: "prereq Python containers: list, dict, set, deque, heapq"
- Item 198: "Dynamic arrays and amortized appends" (ties back to item 193 amortized analysis)

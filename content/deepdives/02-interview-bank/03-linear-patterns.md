# Linear patterns: two pointers, sliding window, monotonic stack

The patterns that walk an array once and keep a small piece of state. Learn to recognize the invariant each one maintains; the code is then short.

### 1. How do you recognize that a problem wants two pointers?

**Answer.** Look for a pair or a split over a sequence where moving one boundary only moves the answer in one direction. The classic signals: the array is sorted (or you may sort it), you want a pair/triplet with a sum, you need to partition in place, or one pointer reads while the other writes. If the predicate is monotone in the index, two pointers replaces an inner loop with pointer moves, turning O(n²) into O(n).

**Explained in:** [Two pointers](../learn/45-two-pointers.html)

### 2. Two sum on a sorted array: why is it correct to move just one pointer?

**Answer.** Put `lo` at the start and `hi` at the end. If `a[lo] + a[hi]` is too small, no pair with `a[lo]` can work (the largest partner is already too small), so `lo` moves right. If the sum is too large, no pair with `a[hi]` can work, so `hi` moves left. Each move permanently discards one candidate, which is why the loop is O(n) with O(1) space.

**Explained in:** [Two pointers](../learn/45-two-pointers.html)

### 3. Remove duplicates from a sorted array in place. What are the two pointers?

**Answer.** One read pointer scans every element; one write pointer marks the last unique element. When `a[read] != a[write]`, advance `write` and copy. The prefix `a[0..write]` is always the de-duplicated answer, so the invariant is easy to state out loud. Return `write + 1` as the new length; O(n) time, O(1) space.

**Explained in:** [Two pointers](../learn/45-two-pointers.html)

### 4. What breaks if you run opposite-end two pointers on an unsorted array?

**Answer.** Correctness. The discard argument in question 2 depends on the array being ordered: without it, "the sum is too small" says nothing about the elements you are about to skip. Sorting first restores the argument but costs O(n log n) and may lose original indices, which is why the hash-map solution is preferred when indices matter.

**Explained in:** [Two pointers](../learn/45-two-pointers.html)

### 5. Fast/slow pointers versus left/right pointers: what is the difference?

**Answer.** Opposite-end pointers squeeze a range from both sides and are driven by a comparison; they usually need sortedness. Fast/slow pointers move in the same direction at different speeds or with different roles, and they detect cycles, find the middle of a list, or implement a read/write split. Both are O(n); the invariant they maintain is the key difference.

**Explained in:** [Two pointers](../learn/45-two-pointers.html)

### 6. Fixed-size versus variable-size sliding window: what changes?

**Answer.** A fixed window of size k slides by adding `a[right]` and removing `a[right-k]`, updating the aggregate in O(1) each step. A variable window grows the right edge while the window is valid and shrinks the left edge while it is invalid, so `left` only moves forward. Both are O(n) because each index enters and leaves the window at most once.

**Explained in:** [Sliding window](../learn/46-sliding-window.html)

### 7. How do you know a problem is a sliding-window problem?

**Answer.** The answer is about a contiguous subarray or substring, and the window's property can be updated when one element enters and one leaves (sum, count, frequency map, distinct count). If the property is monotone under shrinking (removing elements can only help or only hurt), the left edge can advance safely. Classic phrasing: longest, shortest, maximum or minimum over a contiguous range.

**Explained in:** [Sliding window](../learn/46-sliding-window.html)

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two rows of an eight-element array. The window of three cells moves one step right: the leftmost cell leaves and a new rightmost cell enters, so the sum changes from 6 to 7.">
<defs><marker id="ib03a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="24" y="26">Window sum slides in O(1)</text>
<g>
<rect class="bx" x="24" y="46" width="44" height="36"/><text class="s" x="46" y="69" text-anchor="middle">2</text>
<rect class="bx" x="72" y="46" width="44" height="36"/><text class="s" x="94" y="69" text-anchor="middle">1</text>
<rect class="bxa" x="120" y="46" width="44" height="36"/><text class="s" x="142" y="69" text-anchor="middle">3</text>
<rect class="bxa" x="168" y="46" width="44" height="36"/><text class="s" x="190" y="69" text-anchor="middle">1</text>
<rect class="bxa" x="216" y="46" width="44" height="36"/><text class="s" x="238" y="69" text-anchor="middle">2</text>
<rect class="bx" x="264" y="46" width="44" height="36"/><text class="s" x="286" y="69" text-anchor="middle">4</text>
<rect class="bx" x="312" y="46" width="44" height="36"/><text class="s" x="334" y="69" text-anchor="middle">1</text>
<rect class="bx" x="360" y="46" width="44" height="36"/><text class="s" x="382" y="69" text-anchor="middle">2</text>
</g>
<text class="s m" x="120" y="100">left</text>
<text class="s m" x="228" y="100">right</text>
<text class="s" x="290" y="100">sum = 3+1+2 = 6</text>
<path class="ln" d="M250,120 V140" marker-end="url(#ib03a)"/>
<text class="s" x="258" y="136">remove a[left], add a[right]</text>
<g>
<rect class="bx" x="24" y="156" width="44" height="36"/><text class="s" x="46" y="179" text-anchor="middle">2</text>
<rect class="bx" x="72" y="156" width="44" height="36"/><text class="s" x="94" y="179" text-anchor="middle">1</text>
<rect class="bx" x="120" y="156" width="44" height="36"/><text class="s" x="142" y="179" text-anchor="middle">3</text>
<rect class="bxa" x="168" y="156" width="44" height="36"/><text class="s" x="190" y="179" text-anchor="middle">1</text>
<rect class="bxa" x="216" y="156" width="44" height="36"/><text class="s" x="238" y="179" text-anchor="middle">2</text>
<rect class="bxa" x="264" y="156" width="44" height="36"/><text class="s" x="286" y="179" text-anchor="middle">4</text>
<rect class="bx" x="312" y="156" width="44" height="36"/><text class="s" x="334" y="179" text-anchor="middle">1</text>
<rect class="bx" x="360" y="156" width="44" height="36"/><text class="s" x="382" y="179" text-anchor="middle">2</text>
</g>
<text class="s m" x="168" y="210">left</text>
<text class="s m" x="276" y="210">right</text>
<text class="s" x="338" y="210">sum = 7</text>
<text class="s m" x="24" y="238">Each index enters and leaves the window at most once, so the whole scan is O(n).</text>
</svg>
<figcaption>One slide: the leaving value is subtracted, the entering value is added, and the sum is never recomputed from scratch.</figcaption>
</figure>

### 8. Longest substring without repeating characters: what does the window hold?

**Answer.** A set (or count map) of the characters currently in the window, plus `left` and `right`. Expand `right`; if the new character is already present, advance `left` until the duplicate leaves. Record the best length after each step. Each character enters and leaves once, so O(n) time and O(alphabet) space; the invariant is "the window has no duplicates".

**Explained in:** [Sliding window](../learn/46-sliding-window.html)

### 9. Minimum window substring: how does the expand-shrink loop look?

**Answer.** Expand `right` until the window covers every required character (track how many requirements are satisfied). Then while it is still valid, record the window and shrink from `left`, updating the satisfied count when a required character drops below its needed frequency. The best window is the shortest valid one seen. O(n + m) with a count map, not O(n²), because both pointers only move forward.

**Explained in:** [Sliding window](../learn/46-sliding-window.html)

### 10. When does sliding window fail?

**Answer.** When adding or removing an element does not change the window's property in a predictable direction. With negative numbers, "the sum is too large, so shrink" is wrong because removing an element can increase the sum. In those cases use prefix sums with a hash map, a monotonic deque, or binary search on the answer instead.

**Explained in:** [Sliding window](../learn/46-sliding-window.html)

### 11. What does a monotonic stack hold, and why is it O(n)?

**Answer.** It holds indices whose values are increasing (or decreasing) from bottom to top. When a new element arrives, pop every element it dominates; each popped element has just found its next greater (or smaller) element. Each index is pushed once and popped once, so the outer loop plus all pops is O(n) amortized, not O(n²), even though the code has a nested `while`.

**Explained in:** [Monotonic stack & queue](../parts/02-data-structures-algorithms-coding-interviews.html#linear-patterns-two-pointers-sliding-window-monotonic-stack)

### 12. Next greater element and daily temperatures: what do you store?

**Answer.** Store indices, not values, in a stack whose values are decreasing. For each new index `i`, while the stack top has a smaller value, `i` is that top's next greater element: pop it and write `i - top` (days waited) or `a[i]`. Push `i`. Entries left on the stack have no greater element to their right, which is the answer's default.

**Explained in:** [Monotonic stack & queue](../parts/02-data-structures-algorithms-coding-interviews.html#linear-patterns-two-pointers-sliding-window-monotonic-stack)

### 13. Largest rectangle in histogram: why does popping give the full width?

**Answer.** For each popped bar of height h, the bar below it on the stack is the nearest shorter bar on the left and the current index is the nearest shorter bar on the right, so the rectangle with h can stretch exactly between them: width `i - stack[-1] - 1` (or `i` if the stack is empty). Appending a sentinel bar of height 0 flushes the stack at the end. O(n) time, O(n) space, one pass.

**Explained in:** [Monotonic stack & queue](../parts/02-data-structures-algorithms-coding-interviews.html#linear-patterns-two-pointers-sliding-window-monotonic-stack)

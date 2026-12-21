# 222 — Container with most water

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Two pointers > Opposite-end two pointers
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Container With Most Water (LeetCode 11)** is the canonical *opposite-end* two-pointer problem where the array is **not sorted** — the two-pointer power here comes not from monotonicity of values but from a **geometric elimination argument**. You are given `n` vertical lines; pick two to be walls; the water area is **`min(height[left], height[right]) × (right - left)`** — width × the *shorter* wall, since "water would overflow from the shorter side." "If one wall is height 10 and the other is height 3, water only fills up to height 3 before spilling over." (Hello Interview: https://www.hellointerview.com/learn/code/two-pointers/container-with-most-water). Example: `[1,8,6,2,5,4,8,3,7]` → choose indices 1 and 8 → width 7, height `min(8,7)=7` → area **49** (AlgoMonster: https://algo.monster/liteproblems/11).

<figure class="dg">
<svg viewBox="0 0 440 280" role="img" aria-label="Bar chart of heights 1, 8, 6, 2, 5, 4, 8, 3, 7. The best container uses lines 1 and 8: width 7, height min(8, 7) = 7, area 49."><title>Bar chart of heights 1, 8, 6, 2, 5, 4, 8, 3, 7. The best container uses lines 1 and 8: width 7, height min(8, 7) = 7, area 49.</title><desc>Water fills only up to the shorter wall, so the area is width × the shorter height.</desc>
<text x="220" y="28" text-anchor="middle">area = min(8, 7) × 7 = 49</text>
<rect class="bxa" x="100" y="80" width="280" height="140"/>
<rect class="fm" x="53" y="200" width="14" height="20"/>
<text class="s m" x="60" y="194" text-anchor="middle">1</text>
<text class="s mono m" x="60" y="238" text-anchor="middle">0</text>
<rect class="fa" x="93" y="60" width="14" height="160"/>
<text class="s m" x="100" y="54" text-anchor="middle">8</text>
<text class="s mono ac" x="100" y="238" text-anchor="middle">1</text>
<rect class="fm" x="133" y="100" width="14" height="120"/>
<text class="s m" x="140" y="94" text-anchor="middle">6</text>
<text class="s mono m" x="140" y="238" text-anchor="middle">2</text>
<rect class="fm" x="173" y="180" width="14" height="40"/>
<text class="s m" x="180" y="174" text-anchor="middle">2</text>
<text class="s mono m" x="180" y="238" text-anchor="middle">3</text>
<rect class="fm" x="213" y="120" width="14" height="100"/>
<text class="s m" x="220" y="114" text-anchor="middle">5</text>
<text class="s mono m" x="220" y="238" text-anchor="middle">4</text>
<rect class="fm" x="253" y="140" width="14" height="80"/>
<text class="s m" x="260" y="134" text-anchor="middle">4</text>
<text class="s mono m" x="260" y="238" text-anchor="middle">5</text>
<rect class="fm" x="293" y="60" width="14" height="160"/>
<text class="s m" x="300" y="54" text-anchor="middle">8</text>
<text class="s mono m" x="300" y="238" text-anchor="middle">6</text>
<rect class="fm" x="333" y="160" width="14" height="60"/>
<text class="s m" x="340" y="154" text-anchor="middle">3</text>
<text class="s mono m" x="340" y="238" text-anchor="middle">7</text>
<rect class="fa" x="373" y="80" width="14" height="140"/>
<text class="s m" x="380" y="74" text-anchor="middle">7</text>
<text class="s mono ac" x="380" y="238" text-anchor="middle">8</text>
<path class="la" d="M100,246 V254 H380 V246"/>
<text class="s ac" x="240" y="272" text-anchor="middle">width = 8 − 1 = 7</text>
</svg>
<figcaption>Water fills only up to the shorter wall, so the area is width × the shorter height.</figcaption>
</figure>

## Why two-pointer works here (the whole item)

Two-pointer is "generally perceived to work on sorted arrays and that's a common pattern, but **not a strict rule**. Two-pointer works whenever we can **eliminate possibilities** by moving pointers intelligently. In this problem, the array isn't sorted—but we don't need it to be." (Hello Interview.) We start at the **widest** container (pointers at both ends) and eliminate suboptimal containers by one rule: **always move the pointer at the shorter wall.** "moving the taller wall's pointer inward can never help us because: 1. The width decreases 2. The height is still limited by the shorter wall." (Hello Interview.)

**The greedy argument** (AlgoMonster): "If `height[l] < height[r]` and we move the right pointer left, any new container formed with the current left line will have: a smaller width than before; a height that's still limited by `height[l]` (since it's the shorter one). This means moving the pointer at the taller line can never give us a better result with the current shorter line. However, if we move the pointer at the shorter line, we might find a taller line that could potentially create a larger area despite the reduced width." "By always moving the pointer at the shorter line, we're essentially saying: 'This shorter line is the limiting factor, let's try to find a better one.'"

**The rigorous proof** (EnjoyAlgorithms, the strongest version of the argument). When `height[i] < height[j]`, the area of pair `(i,j)` is `A = (j-i)·h[i]` (since h[i] is the min). Compare to `(i, j-1)`:
- if `h[i] < h[j-1]`: `A' = (j-1-i)·h[i] < (j-i)·h[i] = A`;
- if `h[i] > h[j-1]`: `A' = (j-1-i)·h[j-1] < (j-i)·h[i] = A`.
So `A' < A` in **both** sub-cases — every pair `(i, j-1), (i, j-2), ...` is strictly worse, so discard all of them and move `i`. Case `height[i] > height[j]` is symmetric (move `j`). (EnjoyAlgorithms: https://www.enjoyalgorithms.com/blog/container-with-most-water.) This is the same one-sentence elimination Hello Interview makes concrete by enumeration: "Here are all containers ending at the right pointer ... Notice that every container ending at the right pointer (with smaller width) holds ≤16 units of water. This confirms our intuition: keeping the shorter wall and narrowing the container can't help."

<figure class="dg">
<svg viewBox="0 0 460 256" role="img" aria-label="Left: keep the short wall i and move the tall wall j inward; the new container is narrower and still capped at h[i], so it is always smaller. Right: move the short wall i inward; the next wall may be taller, so the area can grow."><title>Left: keep the short wall i and move the tall wall j inward; the new container is narrower and still capped at h[i], so it is always smaller. Right: move the short wall i inward; the next wall may be taller, so the area can grow.</title><desc>The dashed box is the current area; moving the tall wall can only shrink it, moving the short wall gives a chance to grow.</desc>
<text class="h wa" x="120" y="22" text-anchor="middle">keep short wall</text>
<text class="s m" x="120" y="40" text-anchor="middle">(move j inward)</text>
<rect class="ln dash" x="40" y="130" width="160" height="60"/>
<rect class="bxw" x="40" y="130" width="120" height="60"/>
<rect class="fm" x="34" y="130" width="12" height="60"/>
<text class="s mono" x="40" y="208" text-anchor="middle">i</text>
<rect class="fm" x="154" y="90" width="12" height="100"/>
<text class="s mono" x="160" y="208" text-anchor="middle">j−1</text>
<rect class="fm" x="194" y="70" width="12" height="120"/>
<text class="s mono" x="200" y="208" text-anchor="middle">j</text>
<text class="s wa" x="100" y="164" text-anchor="middle">A'</text>
<line class="gr" x1="230" y1="10" x2="230" y2="246"/>
<text class="h ok" x="345" y="22" text-anchor="middle">drop short wall</text>
<text class="s m" x="345" y="40" text-anchor="middle">(move i inward)</text>
<rect class="ln dash" x="260" y="130" width="160" height="60"/>
<rect class="bxo" x="300" y="70" width="120" height="120"/>
<rect class="fm" x="254" y="130" width="12" height="60"/>
<text class="s mono" x="260" y="208" text-anchor="middle">i</text>
<rect class="fm" x="294" y="50" width="12" height="140"/>
<text class="s mono" x="300" y="208" text-anchor="middle">i+1</text>
<rect class="fm" x="414" y="70" width="12" height="120"/>
<text class="s mono" x="420" y="208" text-anchor="middle">j</text>
<text class="s ok" x="360" y="104" text-anchor="middle">new</text>
<text class="s wa" x="120" y="230" text-anchor="middle">width −1, height ≤ h[i]</text>
<text class="s m" x="120" y="246" text-anchor="middle">always smaller</text>
<text class="s ok" x="345" y="230" text-anchor="middle">next wall may be taller</text>
<text class="s m" x="345" y="246" text-anchor="middle">area can grow</text>
</svg>
<figcaption>The dashed box is the current area; moving the tall wall can only shrink it, moving the short wall gives a chance to grow.</figcaption>
</figure>

## The algorithm

```
def max_area(heights):
    left, right = 0, len(heights) - 1
    current_max = 0
    while left < right:
        width = right - left
        height = min(heights[left], heights[right])
        current_area = width * height
        current_max = max(current_max, current_area)
        if heights[left] < heights[right]:
            left += 1        # move the shorter wall
        else:
            right -= 1       # (handles > and ==)
    return current_max
```
(Hello Interview. AlgoMonster's is identical: `l=0`, `r=len(height)-1`, `ans=0`; each iteration computes `min(h[l],h[r])*(r-l)`, updates `ans`, and moves the shorter — "either the left pointer moves right or the right pointer moves left, but never both.")

**Worked traces:**
- **AlgoMonster** on `[1,3,2,4,2]` → **6** (lines 1 & 4, width 3, height 2): iter1 l0/r4 area4→move l; iter2 l1/r4 area6→move r; iter3 l1/r3 area6→move l; iter4 l2/r3 area2; stop.

<figure class="dg">
<svg viewBox="0 0 460 284" role="img" aria-label="Trace on 1, 3, 2, 4, 2. Step 1: l=0, r=4, area 4, move l. Step 2: l=1, r=4, area 6, move r. Step 3: l=1, r=3, area 6, move l. Step 4: l=2, r=3, area 2, then l meets r. Best 6."><title>Trace on 1, 3, 2, 4, 2. Step 1: l=0, r=4, area 4, move l. Step 2: l=1, r=4, area 6, move r. Step 3: l=1, r=3, area 6, move l. Step 4: l=2, r=3, area 2, then l meets r. Best 6.</title><desc>Each step computes one area and moves the shorter wall inward; the best area, 6, appears at step 2.</desc>
<text class="s" x="20" y="20">1: l=0, r=4</text>
<rect class="bxa" x="40" y="84" width="144" height="16"/>
<rect class="fa" x="34" y="84" width="12" height="16"/>
<rect class="fm" x="70" y="52" width="12" height="48"/>
<rect class="fm" x="106" y="68" width="12" height="32"/>
<rect class="fm" x="142" y="36" width="12" height="64"/>
<rect class="fa" x="178" y="68" width="12" height="32"/>
<text class="s" x="20" y="120">area 4: move l</text>
<text class="s" x="250" y="20">2: l=1, r=4</text>
<rect class="bxo" x="306" y="68" width="108" height="32"/>
<rect class="fm" x="264" y="84" width="12" height="16"/>
<rect class="fa" x="300" y="52" width="12" height="48"/>
<rect class="fm" x="336" y="68" width="12" height="32"/>
<rect class="fm" x="372" y="36" width="12" height="64"/>
<rect class="fa" x="408" y="68" width="12" height="32"/>
<text class="s ok" x="250" y="120">area 6: move r</text>
<text class="s" x="20" y="150">3: l=1, r=3</text>
<rect class="bxa" x="76" y="182" width="72" height="48"/>
<rect class="fm" x="34" y="214" width="12" height="16"/>
<rect class="fa" x="70" y="182" width="12" height="48"/>
<rect class="fm" x="106" y="198" width="12" height="32"/>
<rect class="fa" x="142" y="166" width="12" height="64"/>
<rect class="fm" x="178" y="198" width="12" height="32"/>
<text class="s" x="20" y="250">area 6: move l</text>
<text class="s" x="250" y="150">4: l=2, r=3</text>
<rect class="bxa" x="342" y="198" width="36" height="32"/>
<rect class="fm" x="264" y="214" width="12" height="16"/>
<rect class="fm" x="300" y="182" width="12" height="48"/>
<rect class="fa" x="336" y="198" width="12" height="32"/>
<rect class="fa" x="372" y="166" width="12" height="64"/>
<rect class="fm" x="408" y="198" width="12" height="32"/>
<text class="s" x="250" y="250">area 2: then stop</text>
<line class="gr" x1="230" y1="8" x2="230" y2="250"/>
<line class="gr" x1="20" y1="128" x2="440" y2="128"/>
<text class="s ok" x="20" y="274">best = 6: lines 1 and 4, width 3, height 2</text>
</svg>
<figcaption>Each step computes one area and moves the shorter wall inward; the best area, 6, appears at step 2.</figcaption>
</figure>

- **Hello Interview** on the example: current container 16 (width 8, height `min(3,2)=2`); right wall (2) < left wall (3) → move right; new container **21**, new max.
- **EnjoyAlgorithms** on `[1,5,6,3,4,2]` → **12** (lines 5 & 4, width 3, height `min(5,4)=4`).
- **interviewing.io** on `[3,9,4,8,2,6,1]` → **24** (FAANG-author framing: brute O(n²) or two-pointer O(n); constraints n∈[2,10000], a[i]∈[0,1000]).

## The equal-height edge case

"What if both walls are the same height? Then it doesn't matter which one you move — both are equally 'the shorter wall.' Neither side can produce a better container with the other wall held fixed, because the width would shrink while the height stays the same (or drops). So moving either pointer is safe." (Hello Interview.) Same in AlgoMonster: "When heights are equal, either pointer can be moved; moving both is also safe after recording the current area because any container keeping either equal-height endpoint has smaller width and height capped by that same endpoint." So the code's `else` branch (move right when `<=`) is safe.

## Brute force vs two-pointer

Brute = "check every possible pair ... `n × (n-1) / 2` pairs" = **O(n²)** / O(1) (AlgoMonster, EnjoyAlgorithms, interviewing.io). Two-pointer = **O(n)** / O(1): "each element is visited at most once as pointers move toward each other" (AlgoMonster, HI). The win is not that the pointers are "smart" in a value sense but that **each step discards an entire family of containers that the geometry proves are all smaller** (the EnjoyAlgorithms inequality, the HI enumeration, the AlgoMonster greedy argument).

## Pitfalls (AlgoMonster, three)

1. **Moving the taller pointer.** Wrong: `if h[l] < h[r]: right -= 1` else `left += 1`. "If `height[left] < height[right]`, keeping the same shorter left line while reducing width can never improve the area." Fix: move the shorter. (Equal case: either / both-safe, see above.)
2. **Wrong width term.** Wrong: `min(h[l],h[r]) * min(left,right)` or `* max(left,right)`. Correct: `* (right - left)` (the *distance*, not an index).
3. **Off-by-one init.** Wrong: `right = len(height)` (index out of bounds). Correct: `right = len(height) - 1`.

## Complexity

| Version | Time | Space |
|---|---|---|
| Brute (nested loops) | O(n²) | O(1) |
| Two-pointer (move shorter) | O(n) | O(1) |

(AlgoMonster, EnjoyAlgorithms, interviewing.io, Hello Interview agree.)

## The single fact

**Container With Most Water is the opposite-end two-pointer problem where the array is *not* sorted and the whole trick is geometric, not value-monotonic: area = `min(height[l], height[r]) × (r - l)`, and the rule "always move the pointer at the shorter wall" is *provably* safe because with `height[l] < height[r]`, every container sharing the short wall `l` and a closer right wall is strictly smaller — same height cap (or less), strictly less width — so you discard the whole family and move the short wall to find a taller one.** Start at the widest pair, update the running max, shrink by one each step, stop when the pointers meet: O(n) time, O(1) space, versus O(n²) brute. It is the cleanest proof that "two pointers" is an *eliminate-possibilities* technique (not just a sorted-array trick), and it is the geometric sibling of item 220's value-monotonic converging pointers (Two Sum / 3Sum) and 221's pair-search — same converging-ends skeleton, but the "move which pointer" decision is driven by which wall is *shorter*, not by which sum is too big/small.

## What is still missing
- The **Trapping Rain Water** worked per-index trace (item 220 named it; it's the natural next two-pointer problem, where the "move the shorter side" rule reappears to accumulate water). (Next lane.)
- A **4Sum / multi-pointer** trace (the pattern's next-level reduction). (Next lane.)
- The next item: 223 onward.

## Next targets
- Item 223 onward (continue the Two Pointers lane).

# 223 — Trapping rain water

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Two pointers > Opposite-end two pointers
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Trapping Rain Water (LeetCode 42)** asks: given an elevation map of bars (each width 1), how much rainwater collects after it rains? "Water gets trapped between bars when there are taller bars on both sides that can act as walls. For any position `i`, water can be trapped above it if there exists a taller bar somewhere to its left and another taller bar somewhere to its right." "The amount of water that can be trapped at position `i` is determined by the **minimum height of the tallest bars on both sides minus the height of the current bar**." (AlgoMonster: https://algo.monster/liteproblems/42.) Example: `[0,1,0,2,1,0,1,3,2,1,2,1]` → **6** units. This is the opposite-end two-pointer pattern's *accumulation* problem — the geometric sibling of item 222's Container (which *finds the best pair*), here we *sum the water at every position*.

<figure class="dg">
<svg viewBox="0 0 448 214" role="img" aria-label="Elevation map 0,1,0,2,1,0,1,3,2,1,2,1 with water cells shaded: 1 unit at index 2, 1 at 4, 2 at 5, 1 at 6, 1 at 9. Total 6 units."><title>Elevation map 0,1,0,2,1,0,1,3,2,1,2,1 with water cells shaded: 1 unit at index 2, 1 at 4, 2 at 5, 1 at 6, 1 at 9. Total 6 units.</title><desc>Water sits in the dips, only where a taller bar stands on both sides.</desc>
<text class="s" x="32" y="24">[0,1,0,2,1,0,1,3,2,1,2,1] → 6 units</text>
<line class="gr" x1="32" y1="150" x2="416" y2="150"/>
<rect class="fm" x="65" y="119" width="30" height="30"/>
<rect class="bxa" x="97" y="119" width="30" height="30"/>
<rect class="fm" x="129" y="119" width="30" height="30"/>
<rect class="fm" x="129" y="87" width="30" height="30"/>
<rect class="fm" x="161" y="119" width="30" height="30"/>
<rect class="bxa" x="161" y="87" width="30" height="30"/>
<rect class="bxa" x="193" y="119" width="30" height="30"/>
<rect class="bxa" x="193" y="87" width="30" height="30"/>
<rect class="fm" x="225" y="119" width="30" height="30"/>
<rect class="bxa" x="225" y="87" width="30" height="30"/>
<rect class="fm" x="257" y="119" width="30" height="30"/>
<rect class="fm" x="257" y="87" width="30" height="30"/>
<rect class="fm" x="257" y="55" width="30" height="30"/>
<rect class="fm" x="289" y="119" width="30" height="30"/>
<rect class="fm" x="289" y="87" width="30" height="30"/>
<rect class="fm" x="321" y="119" width="30" height="30"/>
<rect class="bxa" x="321" y="87" width="30" height="30"/>
<rect class="fm" x="353" y="119" width="30" height="30"/>
<rect class="fm" x="353" y="87" width="30" height="30"/>
<rect class="fm" x="385" y="119" width="30" height="30"/>
<text class="s m mono" x="48" y="168" text-anchor="middle">0</text>
<text class="s m mono" x="80" y="168" text-anchor="middle">1</text>
<text class="s m mono" x="112" y="168" text-anchor="middle">2</text>
<text class="s m mono" x="144" y="168" text-anchor="middle">3</text>
<text class="s m mono" x="176" y="168" text-anchor="middle">4</text>
<text class="s m mono" x="208" y="168" text-anchor="middle">5</text>
<text class="s m mono" x="240" y="168" text-anchor="middle">6</text>
<text class="s m mono" x="272" y="168" text-anchor="middle">7</text>
<text class="s m mono" x="304" y="168" text-anchor="middle">8</text>
<text class="s m mono" x="336" y="168" text-anchor="middle">9</text>
<text class="s m mono" x="368" y="168" text-anchor="middle">10</text>
<text class="s m mono" x="400" y="168" text-anchor="middle">11</text>
<rect class="fm" x="32" y="186" width="16" height="16"/><text class="s" x="56" y="199">bar</text>
<rect class="bxa" x="110" y="186" width="16" height="16"/><text class="s" x="134" y="199">water: 1 + 1 + 2 + 1 + 1 = 6</text>
</svg>
<figcaption>Water sits in the dips, only where a taller bar stands on both sides.</figcaption>
</figure>

## The water-at-i formula

The whole problem is one formula: water above `i` = `min(tallest_left_of_i, tallest_right_of_i) - height[i]`, and total water is the sum over all `i`. "The water level at that position will be determined by the shorter of these two walls - water would overflow from the shorter side if we tried to fill it higher." (AlgoMonster.) That is the same "shorter wall caps the water" fact as Container — but now the two walls are *the global tallest on each side*, not the two chosen bars.

## The solution ladder: brute → better → optimal

codeanddebug (https://codeanddebug.in/blog/trapping-rain-water/) presents the three versions interviewers expect you to *progress through*:
1. **Brute — two arrays.** Build `prefixMax[i]` (tallest left-to-i) and `suffixMax[i]` (tallest i-to-end); water `i` = `min(prefixMax[i], suffixMax[i]) − height[i]`. "Precomputing both sides for every index makes calculation straightforward." **O(n²)→O(n)** time, O(n) space.
2. **Better — one array + running max.** Store only `rightMax` array; scan left-to-right keeping a running `leftMax`; water `i` = `min(leftMax, rightMax[i]) − height[i]`. Saves one array. **O(n)** time, **O(n)** space.
3. **Optimal — two pointers.** No arrays. **O(n)** time, **O(1)** space. (Below.)

AlgoMonster presents the two-array version as its primary (a DP-style prefix/suffix approach), with the same `left[i]`/`right[i]` arrays and the worked table (below). The two-pointer is the O(1) space *optimization* that drops the two arrays to two running maxima.

<figure class="dg">
<svg viewBox="0 0 470 214" role="img" aria-label="Table for the 12-bar example: heights, prefixMax from the left, suffixMax from the right, their minimum, and water = minimum minus height. Water is 1, 1, 2, 1, 1 at indexes 2, 4, 5, 6, 9; total 6."><title>Table for the 12-bar example: heights, prefixMax from the left, suffixMax from the right, their minimum, and water = minimum minus height. Water is 1, 1, 2, 1, 1 at indexes 2, 4, 5, 6, 9; total 6.</title><desc>Two max arrays give each bar its water level; subtract the bar height and add up.</desc>
<text class="s m" x="12" y="34">i</text>
<text class="s mono m" x="115" y="34" text-anchor="middle">0</text>
<text class="s mono m" x="145" y="34" text-anchor="middle">1</text>
<text class="s mono m" x="175" y="34" text-anchor="middle">2</text>
<text class="s mono m" x="205" y="34" text-anchor="middle">3</text>
<text class="s mono m" x="235" y="34" text-anchor="middle">4</text>
<text class="s mono m" x="265" y="34" text-anchor="middle">5</text>
<text class="s mono m" x="295" y="34" text-anchor="middle">6</text>
<text class="s mono m" x="325" y="34" text-anchor="middle">7</text>
<text class="s mono m" x="355" y="34" text-anchor="middle">8</text>
<text class="s mono m" x="385" y="34" text-anchor="middle">9</text>
<text class="s mono m" x="415" y="34" text-anchor="middle">10</text>
<text class="s mono m" x="445" y="34" text-anchor="middle">11</text>
<text class="s" x="12" y="62">height</text>
<text class="s mono" x="115" y="62" text-anchor="middle">0</text>
<text class="s mono" x="145" y="62" text-anchor="middle">1</text>
<text class="s mono" x="175" y="62" text-anchor="middle">0</text>
<text class="s mono" x="205" y="62" text-anchor="middle">2</text>
<text class="s mono" x="235" y="62" text-anchor="middle">1</text>
<text class="s mono" x="265" y="62" text-anchor="middle">0</text>
<text class="s mono" x="295" y="62" text-anchor="middle">1</text>
<text class="s mono" x="325" y="62" text-anchor="middle">3</text>
<text class="s mono" x="355" y="62" text-anchor="middle">2</text>
<text class="s mono" x="385" y="62" text-anchor="middle">1</text>
<text class="s mono" x="415" y="62" text-anchor="middle">2</text>
<text class="s mono" x="445" y="62" text-anchor="middle">1</text>
<text class="s" x="12" y="90">prefixMax</text>
<text class="s mono" x="115" y="90" text-anchor="middle">0</text>
<text class="s mono" x="145" y="90" text-anchor="middle">1</text>
<text class="s mono" x="175" y="90" text-anchor="middle">1</text>
<text class="s mono" x="205" y="90" text-anchor="middle">2</text>
<text class="s mono" x="235" y="90" text-anchor="middle">2</text>
<text class="s mono" x="265" y="90" text-anchor="middle">2</text>
<text class="s mono" x="295" y="90" text-anchor="middle">2</text>
<text class="s mono" x="325" y="90" text-anchor="middle">3</text>
<text class="s mono" x="355" y="90" text-anchor="middle">3</text>
<text class="s mono" x="385" y="90" text-anchor="middle">3</text>
<text class="s mono" x="415" y="90" text-anchor="middle">3</text>
<text class="s mono" x="445" y="90" text-anchor="middle">3</text>
<text class="s" x="12" y="118">suffixMax</text>
<text class="s mono" x="115" y="118" text-anchor="middle">3</text>
<text class="s mono" x="145" y="118" text-anchor="middle">3</text>
<text class="s mono" x="175" y="118" text-anchor="middle">3</text>
<text class="s mono" x="205" y="118" text-anchor="middle">3</text>
<text class="s mono" x="235" y="118" text-anchor="middle">3</text>
<text class="s mono" x="265" y="118" text-anchor="middle">3</text>
<text class="s mono" x="295" y="118" text-anchor="middle">3</text>
<text class="s mono" x="325" y="118" text-anchor="middle">3</text>
<text class="s mono" x="355" y="118" text-anchor="middle">2</text>
<text class="s mono" x="385" y="118" text-anchor="middle">2</text>
<text class="s mono" x="415" y="118" text-anchor="middle">2</text>
<text class="s mono" x="445" y="118" text-anchor="middle">1</text>
<text class="s" x="12" y="146">min(L,R)</text>
<text class="s mono ac" x="115" y="146" text-anchor="middle">0</text>
<text class="s mono ac" x="145" y="146" text-anchor="middle">1</text>
<text class="s mono ac" x="175" y="146" text-anchor="middle">1</text>
<text class="s mono ac" x="205" y="146" text-anchor="middle">2</text>
<text class="s mono ac" x="235" y="146" text-anchor="middle">2</text>
<text class="s mono ac" x="265" y="146" text-anchor="middle">2</text>
<text class="s mono ac" x="295" y="146" text-anchor="middle">2</text>
<text class="s mono ac" x="325" y="146" text-anchor="middle">3</text>
<text class="s mono ac" x="355" y="146" text-anchor="middle">2</text>
<text class="s mono ac" x="385" y="146" text-anchor="middle">2</text>
<text class="s mono ac" x="415" y="146" text-anchor="middle">2</text>
<text class="s mono ac" x="445" y="146" text-anchor="middle">1</text>
<text class="s" x="12" y="174">water</text>
<text class="s mono m" x="115" y="174" text-anchor="middle">0</text>
<text class="s mono m" x="145" y="174" text-anchor="middle">0</text>
<rect class="bxo" x="163" y="158" width="24" height="22"/>
<text class="s mono ok" x="175" y="174" text-anchor="middle">1</text>
<text class="s mono m" x="205" y="174" text-anchor="middle">0</text>
<rect class="bxo" x="223" y="158" width="24" height="22"/>
<text class="s mono ok" x="235" y="174" text-anchor="middle">1</text>
<rect class="bxo" x="253" y="158" width="24" height="22"/>
<text class="s mono ok" x="265" y="174" text-anchor="middle">2</text>
<rect class="bxo" x="283" y="158" width="24" height="22"/>
<text class="s mono ok" x="295" y="174" text-anchor="middle">1</text>
<text class="s mono m" x="325" y="174" text-anchor="middle">0</text>
<text class="s mono m" x="355" y="174" text-anchor="middle">0</text>
<rect class="bxo" x="373" y="158" width="24" height="22"/>
<text class="s mono ok" x="385" y="174" text-anchor="middle">1</text>
<text class="s mono m" x="415" y="174" text-anchor="middle">0</text>
<text class="s mono m" x="445" y="174" text-anchor="middle">0</text>
<line class="gr" x1="12" y1="42" x2="460" y2="42"/>
<line class="gr" x1="12" y1="154" x2="460" y2="154"/>
<text class="s" x="12" y="200">water = min(prefixMax, suffixMax) − height; sum = 6</text>
</svg>
<figcaption>Two max arrays give each bar its water level; subtract the bar height and add up.</figcaption>
</figure>

## Why the two-pointer works (the key insight)

The two-pointer version is correct because **"we don't need to know the exact height of both the highest bars to the left and right of every index."** (Hello Interview: https://www.hellointerview.com/learn/code/two-pointers/trapping-rain-water.) The argument: if we know the running max on *one* side (say the right) and we *also know there is a taller bar somewhere on the other side*, then the *minimum* of the two global maxima is fixed by the smaller running max. "let's say we know the highest bar to the right of index 7 (height 0) has a height of 2. If we also knew that there exists a higher bar than 2 *anywhere* to the left of index 7, then ... the minimum height of the highest bars to the left and right of index 7 is 2. This means we have enough information ... water at index 7 = 2 - 0 = 2."

So the algorithm: two pointers at the ends, two running maxima (`leftMax`, `rightMax`), and **move the pointer on the side whose running max is smaller** — because that side's running max is provably the min, so the water at that side's current bar is determined *without* seeing the far side. "We start by comparing leftMax and rightMax. In this case, rightMax is smaller than leftMax, so we know that: 1. The maximum height of the highest bar to the right of right-1 is rightMax. 2. There exists a higher bar than rightMax somewhere to the left of right. These two facts mean we have enough information to calculate the water at index right-1." (Hello Interview.)

## The optimal two-pointer code

```
class Solution:
    def trap(self, height):
        if not height or len(height) < 3:
            return 0
        left, right = 0, len(height) - 1
        leftMax, rightMax = 0, 0
        trapped_water = 0
        while left < right:
            if height[left] < height[right]:      # left side is the limiter
                if height[left] >= leftMax:
                    leftMax = height[left]
                else:
                    trapped_water += leftMax - height[left]
                left += 1
            else:                                  # right side is the limiter
                if height[right] >= rightMax:
                    rightMax = height[right]
                else:
                    trapped_water += rightMax - height[right]
                right -= 1
        return trapped_water
```
(codeanddebug — "We always process the side that is shorter because that side limits the water level there. If the current bar on that side is lower than the recorded max for that side, the difference is the water trapped on top of that bar." Hello Interview's equivalent initializes `leftMax,rightMax` to the end values; the logic is identical.) **O(n) time, O(1) space** — "fastest and most memory-efficient."

<figure class="dg">
<svg viewBox="0 0 470 250" role="img" aria-label="Two-pointer run on the 12-bar example. Each bar shows the step at which it is settled and which pointer settled it. The left pointer settles indexes 0 to 6, the right pointer settles 11, 10, 9, 8, and they meet at index 7, the tallest bar."><title>Two-pointer run on the 12-bar example. Each bar shows the step at which it is settled and which pointer settled it. The left pointer settles indexes 0 to 6, the right pointer settles 11, 10, 9, 8, and they meet at index 7, the tallest bar.</title><desc>Each step settles the bar on the lower side; the pointers meet at the tallest bar, index 7.</desc>
<text class="s m" x="10" y="22">step at which each bar is settled</text>
<line class="gr" x1="72" y1="130" x2="456" y2="130"/>
<rect class="fm" x="105" y="103" width="30" height="26"/>
<rect class="bxa" x="137" y="103" width="30" height="26"/>
<rect class="fm" x="169" y="103" width="30" height="26"/>
<rect class="fm" x="169" y="75" width="30" height="26"/>
<rect class="fm" x="201" y="103" width="30" height="26"/>
<rect class="bxa" x="201" y="75" width="30" height="26"/>
<rect class="bxa" x="233" y="103" width="30" height="26"/>
<rect class="bxa" x="233" y="75" width="30" height="26"/>
<rect class="fm" x="265" y="103" width="30" height="26"/>
<rect class="bxa" x="265" y="75" width="30" height="26"/>
<rect class="fm" x="297" y="103" width="30" height="26"/>
<rect class="fm" x="297" y="75" width="30" height="26"/>
<rect class="fm" x="297" y="47" width="30" height="26"/>
<rect class="fm" x="329" y="103" width="30" height="26"/>
<rect class="fm" x="329" y="75" width="30" height="26"/>
<rect class="fm" x="361" y="103" width="30" height="26"/>
<rect class="bxa" x="361" y="75" width="30" height="26"/>
<rect class="fm" x="393" y="103" width="30" height="26"/>
<rect class="fm" x="393" y="75" width="30" height="26"/>
<rect class="fm" x="425" y="103" width="30" height="26"/>
<text class="s m" x="10" y="148">i</text><text class="s m" x="10" y="170">step</text><text class="s m" x="10" y="192">side</text>
<text class="s m mono" x="88" y="148" text-anchor="middle">0</text>
<text class="s mono" x="88" y="170" text-anchor="middle">1</text>
<text class="s ac" x="88" y="192" text-anchor="middle">→</text>
<text class="s m mono" x="120" y="148" text-anchor="middle">1</text>
<text class="s mono" x="120" y="170" text-anchor="middle">3</text>
<text class="s ac" x="120" y="192" text-anchor="middle">→</text>
<text class="s m mono" x="152" y="148" text-anchor="middle">2</text>
<text class="s mono" x="152" y="170" text-anchor="middle">4</text>
<text class="s ac" x="152" y="192" text-anchor="middle">→</text>
<text class="s m mono" x="184" y="148" text-anchor="middle">3</text>
<text class="s mono" x="184" y="170" text-anchor="middle">8</text>
<text class="s ac" x="184" y="192" text-anchor="middle">→</text>
<text class="s m mono" x="216" y="148" text-anchor="middle">4</text>
<text class="s mono" x="216" y="170" text-anchor="middle">9</text>
<text class="s ac" x="216" y="192" text-anchor="middle">→</text>
<text class="s m mono" x="248" y="148" text-anchor="middle">5</text>
<text class="s mono" x="248" y="170" text-anchor="middle">10</text>
<text class="s ac" x="248" y="192" text-anchor="middle">→</text>
<text class="s m mono" x="280" y="148" text-anchor="middle">6</text>
<text class="s mono" x="280" y="170" text-anchor="middle">11</text>
<text class="s ac" x="280" y="192" text-anchor="middle">→</text>
<text class="s m mono" x="312" y="148" text-anchor="middle">7</text>
<text class="s m mono" x="344" y="148" text-anchor="middle">8</text>
<text class="s mono" x="344" y="170" text-anchor="middle">7</text>
<text class="s ok" x="344" y="192" text-anchor="middle">←</text>
<text class="s m mono" x="376" y="148" text-anchor="middle">9</text>
<text class="s mono" x="376" y="170" text-anchor="middle">6</text>
<text class="s ok" x="376" y="192" text-anchor="middle">←</text>
<text class="s m mono" x="408" y="148" text-anchor="middle">10</text>
<text class="s mono" x="408" y="170" text-anchor="middle">5</text>
<text class="s ok" x="408" y="192" text-anchor="middle">←</text>
<text class="s m mono" x="440" y="148" text-anchor="middle">11</text>
<text class="s mono" x="440" y="170" text-anchor="middle">2</text>
<text class="s ok" x="440" y="192" text-anchor="middle">←</text>
<text class="s wa" x="312" y="170" text-anchor="middle">—</text><text class="s wa" x="312" y="192" text-anchor="middle">meet</text>
<text class="s" x="10" y="220"><tspan class="ac">→</tspan> left pointer, <tspan class="ok">←</tspan> right pointer; the lower bar moves</text>
<text class="s" x="10" y="240">water: 1 + 1 + 2 + 1 (left) + 1 (right) = 6</text>
</svg>
<figcaption>Each step settles the bar on the lower side; the pointers meet at the tallest bar, index 7.</figcaption>
</figure>

## Worked trace (AlgoMonster, `[3, 0, 2, 0, 4]` → 7)

The DP table (left = tallest-from-left, right = tallest-from-right):

| pos | height | left | right | min(L,R) | water |
|----:|-------:|-----:|------:|---------:|------:|
| 0 | 3 | 3 | 4 | 3 | 0 |
| 1 | 0 | 3 | 4 | 3 | **3** |
| 2 | 2 | 3 | 4 | 3 | **1** |
| 3 | 0 | 3 | 4 | 3 | **3** |
| 4 | 4 | 4 | 4 | 4 | 0 |

**Total = 0+3+1+3+0 = 7.** ASCII: `# ≈ ≈ ≈ # / # ≈ # ≈ # / # ≈ # ≈ # / 3 0 2 0 4` — water 3 above idx1, 1 above idx2, 3 above idx3. (This is the same "shorter wall caps the level" as Container, but now summed over every position.)

<figure class="dg">
<svg viewBox="0 0 440 214" role="img" aria-label="Bars 3, 0, 2, 0, 4. The water level is min(3, 4) = 3. Water is 3 above index 1, 1 above index 2, and 3 above index 3, total 7."><title>Bars 3, 0, 2, 0, 4. The water level is min(3, 4) = 3. Water is 3 above index 1, 1 above index 2, and 3 above index 3, total 7.</title><desc>The lower outer wall, 3, sets the level; each bar holds level minus its height.</desc>
<rect class="fm" x="41" y="143" width="38" height="26"/>
<rect class="fm" x="41" y="115" width="38" height="26"/>
<rect class="fm" x="41" y="87" width="38" height="26"/>
<rect class="bxa" x="81" y="143" width="38" height="26"/>
<rect class="bxa" x="81" y="115" width="38" height="26"/>
<rect class="bxa" x="81" y="87" width="38" height="26"/>
<rect class="fm" x="121" y="143" width="38" height="26"/>
<rect class="fm" x="121" y="115" width="38" height="26"/>
<rect class="bxa" x="121" y="87" width="38" height="26"/>
<rect class="bxa" x="161" y="143" width="38" height="26"/>
<rect class="bxa" x="161" y="115" width="38" height="26"/>
<rect class="bxa" x="161" y="87" width="38" height="26"/>
<rect class="fm" x="201" y="143" width="38" height="26"/>
<rect class="fm" x="201" y="115" width="38" height="26"/>
<rect class="fm" x="201" y="87" width="38" height="26"/>
<rect class="fm" x="201" y="59" width="38" height="26"/>
<line class="gr" x1="40" y1="170" x2="240" y2="170"/>
<path class="la dash" d="M40,86 H250"/>
<text class="s m mono" x="60" y="188" text-anchor="middle">0</text>
<text class="s mono" x="60" y="206" text-anchor="middle">h=3</text>
<text class="s m mono" x="100" y="188" text-anchor="middle">1</text>
<text class="s mono" x="100" y="206" text-anchor="middle">h=0</text>
<text class="s ok" x="100" y="80" text-anchor="middle">+3</text>
<text class="s m mono" x="140" y="188" text-anchor="middle">2</text>
<text class="s mono" x="140" y="206" text-anchor="middle">h=2</text>
<text class="s ok" x="140" y="80" text-anchor="middle">+1</text>
<text class="s m mono" x="180" y="188" text-anchor="middle">3</text>
<text class="s mono" x="180" y="206" text-anchor="middle">h=0</text>
<text class="s ok" x="180" y="80" text-anchor="middle">+3</text>
<text class="s m mono" x="220" y="188" text-anchor="middle">4</text>
<text class="s mono" x="220" y="206" text-anchor="middle">h=4</text>
<text class="s ac" x="258" y="90">level = min(3, 4) = 3</text>
<text class="s ok" x="258" y="130">water: 3 + 1 + 3 = 7</text>
</svg>
<figcaption>The lower outer wall, 3, sets the level; each bar holds level minus its height.</figcaption>
</figure>

## Pitfalls (AlgoMonster, three)

1. **n≤2 edge case** — building `left_max[0]=height[0]` crashes on empty; fix `if n <= 2: return 0` ("Cannot trap water with fewer than 3 bars").
2. **Off-by-one when building the right array** — mixing indices in a combined loop (`right_max[n-i]`); fix with separate loops (`right_max[i]` from `n-2` down) or the correct combined form `right_max[n-i-1] = max(right_max[n-i], height[n-i-1])`.
3. **Two-pointer optimization confusion** — "developers often incorrectly update the pointers or water calculation logic" when converting O(n)-space → O(1); the invariant is "process the side whose *current bar* is shorter, against its *running* max" (see the code above).

## Complexity

| Version | Time | Space |
|---|---|---|
| Brute (two arrays) | O(n) | O(n) |
| Better (one array + running) | O(n) | O(n) |
| Two-pointer (optimal) | O(n) | **O(1)** |

(AlgoMonster, codeanddebug, Hello Interview agree on O(n)/O(1) for the optimal.)

## Relationship to 222 (Container)

Same skeleton — two opposite pointers, "the shorter side is the limiter." In Container the two walls *are* the chosen bars, and moving the shorter bar's pointer is safe because any container keeping that bar is smaller. In Trapping Rain Water the two walls are the *global tallest on each side*, and the two-pointer keeps running maxima of each side; moving the side with the smaller *running* max is safe because that running max is provably the min (the far side is guaranteed ≥ it), so we can settle that bar's water locally. Container *finds a max area*; Trapping *accumulates water at every position* — the "move the shorter side" geometric rule is the shared spine of the opposite-end lane.

## The single fact

**Trapping Rain Water is the opposite-end two-pointer *accumulation* problem: water above `i` = `min(tallest_left[i], tallest_right[i]) − height[i]`, and the optimal O(n)/O(1) solver keeps one running max per side and always processes the side whose *current bar* is shorter — because that side's running max is provably the global minimum of the two tallest walls, so the far side (guaranteed taller) is unnecessary and the bar's water is settled locally.** The three-version ladder to articulate: Brute (two max arrays, O(n)/O(n)) → Better (one array + running max, O(n)/O(n)) → Optimal (two pointers + two running maxima, O(n)/O(1)). It shares Container's "move the shorter side" geometric spine but now *sums* rather than *maxes*, and the classic bugs are the n≤2 edge case, the off-by-one when building the right max array, and losing the two-pointer "process the shorter bar against its running max" invariant when converting from the array version.

## What is still missing
- A **line-by-line two-pointer trace** on `[0,1,0,2,1,0,1,3,2,1,2,1]`→6 showing each pointer move and running-max update (the worked table is the DP version; the pointer trace is a lab exercise). (Lab work.)
- The **monotonic-stack alternative** (the "Monotonic Stack" half of the Linear Patterns lane, where bars form a stack of decreasing heights) — named by AlgoMonster's pattern link but not solved here. (Next lane.)
- The next item: 224 onward.

## Next targets
- Item 224 onward (continue the Two Pointers lane; the sibling is the next opposite-end problem, then the sliding-window half).

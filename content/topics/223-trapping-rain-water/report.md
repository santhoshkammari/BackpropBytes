# 223 — Trapping rain water

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Two pointers > Opposite-end two pointers
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Trapping Rain Water (LeetCode 42)** asks: given an elevation map of bars (each width 1), how much rainwater collects after it rains? "Water gets trapped between bars when there are taller bars on both sides that can act as walls. For any position `i`, water can be trapped above it if there exists a taller bar somewhere to its left and another taller bar somewhere to its right." "The amount of water that can be trapped at position `i` is determined by the **minimum height of the tallest bars on both sides minus the height of the current bar**." (AlgoMonster: https://algo.monster/liteproblems/42.) Example: `[0,1,0,2,1,0,1,3,2,1,2,1]` → **6** units. This is the opposite-end two-pointer pattern's *accumulation* problem — the geometric sibling of item 222's Container (which *finds the best pair*), here we *sum the water at every position*.

## The water-at-i formula

The whole problem is one formula: water above `i` = `min(tallest_left_of_i, tallest_right_of_i) - height[i]`, and total water is the sum over all `i`. "The water level at that position will be determined by the shorter of these two walls - water would overflow from the shorter side if we tried to fill it higher." (AlgoMonster.) That is the same "shorter wall caps the water" fact as Container — but now the two walls are *the global tallest on each side*, not the two chosen bars.

## The solution ladder: brute → better → optimal

codeanddebug (https://codeanddebug.in/blog/trapping-rain-water/) presents the three versions interviewers expect you to *progress through*:
1. **Brute — two arrays.** Build `prefixMax[i]` (tallest left-to-i) and `suffixMax[i]` (tallest i-to-end); water `i` = `min(prefixMax[i], suffixMax[i]) − height[i]`. "Precomputing both sides for every index makes calculation straightforward." **O(n²)→O(n)** time, O(n) space.
2. **Better — one array + running max.** Store only `rightMax` array; scan left-to-right keeping a running `leftMax`; water `i` = `min(leftMax, rightMax[i]) − height[i]`. Saves one array. **O(n)** time, **O(n)** space.
3. **Optimal — two pointers.** No arrays. **O(n)** time, **O(1)** space. (Below.)

AlgoMonster presents the two-array version as its primary (a DP-style prefix/suffix approach), with the same `left[i]`/`right[i]` arrays and the worked table (below). The two-pointer is the O(1) space *optimization* that drops the two arrays to two running maxima.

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

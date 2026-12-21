# 221 — Sorted-array pair search

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Two pointers > Opposite-end two pointers
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Sorted-array pair search** is the concrete application of the opposite-end two-pointer pattern to "find a pair (or triple) in a sorted array." Item 220 established the pattern; this item is where the pattern *earns its keep* on the two canonical LeetCode problems: **Two Sum II (LeetCode 167)** — the two-element pair — and **3Sum (LeetCode 15)** — the three-element generalization that *reduces* to the same pair search. Two complementary versions of the pair search are covered: the **O(n) two-pointer** version (Hello Interview) and the **O(n log n) binary-search** version (AlgoMonster 167).

The pair search is the *on-ramp*: "While this question is on the easier side for many coding interviews, it's a key step in harder questions such as 3Sum and 3Sum closest, which start by sorting an unsorted array in order to use the two-pointer technique described here." (Hello Interview, Two Sum: https://www.hellointerview.com/learn/code/two-pointers/two-sum)

## The core: the two-pointer pair search (LeetCode 167, O(n)/O(1))

The problem (Hello Interview): "Given a **sorted array** of integers nums, determine if there exists a pair of numbers that sum to a given target." The template:
```
def twoSum(nums, target):
    left, right = 0, len(nums) - 1
    while left < right:
        current_sum = nums[left] + nums[right]
        if current_sum == target:
            return True
        if current_sum < target:
            left += 1
        else:
            right -= 1
    return False
```

**Why the move is safe (the "eliminate unnecessary pairs" proof — the heart of this item).** Because the array is sorted, "moving left right increases the sum, while moving right left decreases it." If the current pair is too large, "all other pairs using 13 (the element at our right pointer) also have sums greater than our target, as they all use numbers greater than 1 (the element at our left pointer)." So "we move our right pointer back, which eliminates those unnecessary pairs from our search, and arrive at the next pair to consider." The symmetric case: if the sum is too small, "all other pairs using 1 also have sums less than our target," so move left forward. "Each time we move a pointer, we eliminate unnecessary pairs from our search." "This continues until either our pointers meet (no pair) or until we find a pair that sums to our target."

That is the single fact of the whole item: **a pointer move is not a blind step; sortedness guarantees every pair that crossed the moved pointer is *also* wrong, so one move discards a cone of pairs.** That guarantee is what makes the search O(n) instead of O(n²): "The two pointers start at opposite ends and only ever move toward each other, so each element is visited at most once before the pointers meet." (Hello Interview.)

<figure class="dg">
<svg viewBox="0 0 440 256" role="img" aria-label="Two pointers on 1, 3, 4, 7, 11 with target 10. 1 plus 11 is 12, too big, so right moves left. 1 plus 7 is 8, too small, so left moves right. 3 plus 7 is 10, found."><title>Two pointers on 1, 3, 4, 7, 11 with target 10. 1 plus 11 is 12, too big, so right moves left. 1 plus 7 is 8, too small, so left moves right. 3 plus 7 is 10, found.</title><desc>Each move rules out one end value for good; three checks find 3 + 7 = 10 on the array from the binary-search walkthrough below.</desc>
<text class="s" x="20" y="20">nums = [1, 3, 4, 7, 11], target = 10</text>
<text class="s m mono" x="42" y="40" text-anchor="middle">0</text>
<text class="s m mono" x="86" y="40" text-anchor="middle">1</text>
<text class="s m mono" x="130" y="40" text-anchor="middle">2</text>
<text class="s m mono" x="174" y="40" text-anchor="middle">3</text>
<text class="s m mono" x="218" y="40" text-anchor="middle">4</text>
<rect class="bxa" x="20" y="48" width="44" height="30"/>
<text class="mono" x="42" y="68" text-anchor="middle">1</text>
<rect class="bx" x="64" y="48" width="44" height="30"/>
<text class="mono" x="86" y="68" text-anchor="middle">3</text>
<rect class="bx" x="108" y="48" width="44" height="30"/>
<text class="mono" x="130" y="68" text-anchor="middle">4</text>
<rect class="bx" x="152" y="48" width="44" height="30"/>
<text class="mono" x="174" y="68" text-anchor="middle">7</text>
<rect class="bxa" x="196" y="48" width="44" height="30"/>
<text class="mono" x="218" y="68" text-anchor="middle">11</text>
<text class="s ac" x="42" y="94" text-anchor="middle">L</text>
<text class="s ac" x="218" y="94" text-anchor="middle">R</text>
<text class="s wa" x="256" y="61">1 + 11 = 12 &gt; 10</text>
<text class="s m" x="256" y="79">right −= 1</text>
<rect class="bxa" x="20" y="110" width="44" height="30"/>
<text class="mono" x="42" y="130" text-anchor="middle">1</text>
<rect class="bx" x="64" y="110" width="44" height="30"/>
<text class="mono" x="86" y="130" text-anchor="middle">3</text>
<rect class="bx" x="108" y="110" width="44" height="30"/>
<text class="mono" x="130" y="130" text-anchor="middle">4</text>
<rect class="bxa" x="152" y="110" width="44" height="30"/>
<text class="mono" x="174" y="130" text-anchor="middle">7</text>
<rect class="bx dash" x="196" y="110" width="44" height="30"/>
<text class="mono" x="218" y="130" text-anchor="middle">11</text>
<text class="s ac" x="42" y="156" text-anchor="middle">L</text>
<text class="s ac" x="174" y="156" text-anchor="middle">R</text>
<text class="s wa" x="256" y="123">1 + 7 = 8 &lt; 10</text>
<text class="s m" x="256" y="141">left += 1</text>
<rect class="bx dash" x="20" y="172" width="44" height="30"/>
<text class="mono" x="42" y="192" text-anchor="middle">1</text>
<rect class="bxo" x="64" y="172" width="44" height="30"/>
<text class="mono" x="86" y="192" text-anchor="middle">3</text>
<rect class="bx" x="108" y="172" width="44" height="30"/>
<text class="mono" x="130" y="192" text-anchor="middle">4</text>
<rect class="bxo" x="152" y="172" width="44" height="30"/>
<text class="mono" x="174" y="192" text-anchor="middle">7</text>
<rect class="bx dash" x="196" y="172" width="44" height="30"/>
<text class="mono" x="218" y="192" text-anchor="middle">11</text>
<text class="s ac" x="86" y="218" text-anchor="middle">L</text>
<text class="s ac" x="174" y="218" text-anchor="middle">R</text>
<text class="s ok" x="256" y="185">3 + 7 = 10 ✓</text>
<text class="s m" x="256" y="203">1-indexed: [2, 4]</text>
<text class="s m" x="20" y="248">dashed cells: ruled out by an earlier move</text>
</svg>
<figcaption>Each move rules out one end value for good; three checks find 3 + 7 = 10 on the array from the binary-search walkthrough below.</figcaption>
</figure>

**Complexity:** Time **O(n)** — single linear pass, constant work per step. Space **O(1)** — "we only keep the two pointer indices around. No matter how large the input gets, the extra memory we use stays fixed." (Hello Interview.)

## The variant: binary-search pair search (LeetCode 167, O(n log n)/O(1))

AlgoMonster 167 presents the *same* 1-indexed problem via **binary search** instead of two pointers (https://algo.monster/liteproblems/167). The spec: "a **1-indexed** array ... already sorted in non-decreasing order ... find two numbers ... that add up to a specific `target` value" ... return `[index1, index2]` with `index1 < index2` ... "add 1 to the actual array positions" ... "cannot use the same element twice" ... "exactly one solution" ... "constant extra space." The reduction: for each `numbers[i]`, the complement is exactly `complement = target - numbers[i]`, and since the array is sorted, binary-search the *remainder* (from `i+1` on) for it. Why only `i+1` onward? "We can't use the same element twice; if the complement existed before position `i`, we would have already found it; this prevents duplicate pairs like `[i, j]` and `[j, i]`."

The boundary template ("first position where `numbers[mid] >= complement`"):
```
left, right = i + 1, n - 1
first_true_index = -1
while left <= right:
    mid = (left + right) // 2
    if numbers[mid] >= complement:      # feasible condition
        first_true_index = mid
        right = mid - 1
    else:
        left = mid + 1
if first_true_index != -1 and numbers[first_true_index] == complement:
    return [i + 1, first_true_index + 1]
```
The worked walkthrough (`[1, 3, 4, 7, 11]`, target 10 → `[2, 4]`): i=0 (1) → complement 9 → first `>=9` is 11, but `11 != 9`, no match; i=1 (3) → complement 7 → first `>=7` is 7 and `7 == 7` ✓ → return `[2, 4]`. Complexity: **O(n log n)** (outer O(n) × inner O(log n)) / O(1) iterative. The named pitfall: **trusting the search result without checking the value** — the `>=` boundary finds the first index whose value is `>=` complement, which may hold a value *greater* than complement (the 11-vs-9 case); you must verify `numbers[first_true_index] == complement`, not just `!= -1`.

<figure class="dg">
<svg viewBox="0 0 460 252" role="img" aria-label="Binary search for the complement. For i=0 the complement is 9; mids land on 4, 7, 11; the first value at least 9 is 11, which is not 9. For i=1 the complement is 7; mids land on 7 then 4; the first value at least 7 is 7, a match, so the answer is 2, 4."><title>Binary search for the complement. For i=0 the complement is 9; mids land on 4, 7, 11; the first value at least 9 is 11, which is not 9. For i=1 the complement is 7; mids land on 7 then 4; the first value at least 7 is 7, a match, so the answer is 2, 4.</title><desc>The search finds the first value ≥ the complement; only the value check tells a real match (7) from a miss (11).</desc>
<text class="s" x="20" y="20">i=0: nums[0] = 1, complement = 9</text>
<text class="s m mono" x="42" y="40" text-anchor="middle">0</text>
<text class="s m mono" x="86" y="40" text-anchor="middle">1</text>
<text class="s m mono" x="130" y="40" text-anchor="middle">2</text>
<text class="s m mono" x="174" y="40" text-anchor="middle">3</text>
<text class="s m mono" x="218" y="40" text-anchor="middle">4</text>
<rect class="bxa" x="20" y="48" width="44" height="30"/>
<text class="mono" x="42" y="68" text-anchor="middle">1</text>
<rect class="bx" x="64" y="48" width="44" height="30"/>
<text class="mono" x="86" y="68" text-anchor="middle">3</text>
<rect class="bx" x="108" y="48" width="44" height="30"/>
<text class="mono" x="130" y="68" text-anchor="middle">4</text>
<rect class="bx" x="152" y="48" width="44" height="30"/>
<text class="mono" x="174" y="68" text-anchor="middle">7</text>
<rect class="bxw" x="196" y="48" width="44" height="30"/>
<text class="mono" x="218" y="68" text-anchor="middle">11</text>
<text class="s ac" x="42" y="96" text-anchor="middle">i</text>
<text class="s" x="130" y="96" text-anchor="middle">m1</text>
<text class="s" x="174" y="96" text-anchor="middle">m2</text>
<text class="s" x="218" y="96" text-anchor="middle">m3</text>
<text class="s" x="256" y="61">first ≥ 9 is 11</text>
<text class="s wa" x="256" y="79">11 ≠ 9: no match</text>
<text class="s" x="20" y="130">i=1: nums[1] = 3, complement = 7</text>
<text class="s m mono" x="42" y="150" text-anchor="middle">0</text>
<text class="s m mono" x="86" y="150" text-anchor="middle">1</text>
<text class="s m mono" x="130" y="150" text-anchor="middle">2</text>
<text class="s m mono" x="174" y="150" text-anchor="middle">3</text>
<text class="s m mono" x="218" y="150" text-anchor="middle">4</text>
<rect class="bx dash" x="20" y="158" width="44" height="30"/>
<text class="mono" x="42" y="178" text-anchor="middle">1</text>
<rect class="bxa" x="64" y="158" width="44" height="30"/>
<text class="mono" x="86" y="178" text-anchor="middle">3</text>
<rect class="bx" x="108" y="158" width="44" height="30"/>
<text class="mono" x="130" y="178" text-anchor="middle">4</text>
<rect class="bxo" x="152" y="158" width="44" height="30"/>
<text class="mono" x="174" y="178" text-anchor="middle">7</text>
<rect class="bx" x="196" y="158" width="44" height="30"/>
<text class="mono" x="218" y="178" text-anchor="middle">11</text>
<text class="s ac" x="86" y="206" text-anchor="middle">i</text>
<text class="s" x="174" y="206" text-anchor="middle">m1</text>
<text class="s" x="130" y="206" text-anchor="middle">m2</text>
<text class="s" x="256" y="171">first ≥ 7 is 7</text>
<text class="s ok" x="256" y="189">7 == 7 ✓ → [2, 4]</text>
<text class="s m" x="20" y="242">m1, m2, m3: the mid at each search step (range i+1 .. 4)</text>
</svg>
<figcaption>The search finds the first value ≥ the complement; only the value check tells a real match (7) from a miss (11).</figcaption>
</figure>

**Two versions, same problem.** The two-pointer version is O(n) — one linear pass, no binary search — because the *whole* pair search is a single guided sweep. The binary-search version is O(n log n) — it checks each element against its complement individually. Two pointers beat it when you want *all* pairs in a sum problem (3Sum); binary search shines when you just need *one* pair and the complement is a single value. Both are "pair search on a sorted array"; the two-pointer one is the pattern's native form.

## The 3Sum reduction (LeetCode 15, O(n²))

3Sum is where the pair search earns the whole item. "Given an input integer array nums (not necessarily sorted), write a function to find all unique triplets ... such that the sum ... equals zero." "The problem then reduces to finding two numbers in the rest of the array that sum to the **negative of the current element**, which follows the same logic as the Two Sum (Sorted Array) problem." (Hello Interview, 3-Sum: https://www.hellointerview.com/learn/code/two-pointers/3-sum.)

The canonical Python code:
```
nums.sort()
result = []
for i in range(n - 2):
    if nums[i] > 0: break                         # early exit: all-positive → no zero-sum
    if i > 0 and nums[i] == nums[i - 1]: continue  # skip duplicate first element
    left, right = i + 1, n - 1
    while left < right:
        s = nums[i] + nums[left] + nums[right]
        if s < 0:   left += 1
        elif s > 0: right -= 1
        else:
            result.append([nums[i], nums[left], nums[right]])
            while left < right and nums[left] == nums[left + 1]: left += 1
            while left < right and nums[right] == nums[right - 1]: right -= 1
            left += 1; right -= 1
return result
```
This is *exactly* the 2Sum-sorted inner loop, run once per fixed `i`, with the target `−nums[i]`.

**Why it's O(n²).** "The brute force approach would be to check all possible triplets using three nested loops ... O(n³)." "Fix one number `nums[i]` and then find two numbers in the remaining array that sum to `-nums[i]`. This is essentially the classic Two Sum problem." The outer O(n) loop × the inner O(n) two-pointer sweep = O(n²); the sort O(n log n) is dominated. (AlgoMonster 15.)

<figure class="dg">
<svg viewBox="0 0 440 226" role="img" aria-label="One row per fixed i on the sorted array -4, -1, -1, 0, 1, 2. Each row runs a two-pointer sweep on the cells to the right of i. i=0 checks 4 sums, i=1 checks 2 sums and finds 2 triplets, i=2 is skipped as a duplicate, i=3 checks 1 sum."><title>One row per fixed i on the sorted array -4, -1, -1, 0, 1, 2. Each row runs a two-pointer sweep on the cells to the right of i. i=0 checks 4 sums, i=1 checks 2 sums and finds 2 triplets, i=2 is skipped as a duplicate, i=3 checks 1 sum.</title><desc>Each fixed i runs one linear two-pointer sweep on the cells to its right, so n rows of O(n) work give O(n²).</desc>
<text class="s m" x="20" y="20">sorted [−4, −1, −1, 0, 1, 2]: one row per fixed i</text>
<text class="s" x="20" y="55">i=0</text>
<rect class="bxa" x="64" y="36" width="36" height="28"/>
<text class="mono" x="82" y="55" text-anchor="middle">−4</text>
<rect class="bx" x="100" y="36" width="36" height="28"/>
<text class="mono" x="118" y="55" text-anchor="middle">−1</text>
<rect class="bx" x="136" y="36" width="36" height="28"/>
<text class="mono" x="154" y="55" text-anchor="middle">−1</text>
<rect class="bx" x="172" y="36" width="36" height="28"/>
<text class="mono" x="190" y="55" text-anchor="middle">0</text>
<rect class="bx" x="208" y="36" width="36" height="28"/>
<text class="mono" x="226" y="55" text-anchor="middle">1</text>
<rect class="bx" x="244" y="36" width="36" height="28"/>
<text class="mono" x="262" y="55" text-anchor="middle">2</text>
<text class="s" x="296" y="55">4 sums, none</text>
<text class="s" x="20" y="95">i=1</text>
<text class="mono m" x="82" y="95" text-anchor="middle">−4</text>
<rect class="bxa" x="100" y="76" width="36" height="28"/>
<text class="mono" x="118" y="95" text-anchor="middle">−1</text>
<rect class="bx" x="136" y="76" width="36" height="28"/>
<text class="mono" x="154" y="95" text-anchor="middle">−1</text>
<rect class="bx" x="172" y="76" width="36" height="28"/>
<text class="mono" x="190" y="95" text-anchor="middle">0</text>
<rect class="bx" x="208" y="76" width="36" height="28"/>
<text class="mono" x="226" y="95" text-anchor="middle">1</text>
<rect class="bx" x="244" y="76" width="36" height="28"/>
<text class="mono" x="262" y="95" text-anchor="middle">2</text>
<text class="s ok" x="296" y="95">2 sums, 2 hits</text>
<text class="s" x="20" y="135">i=2</text>
<text class="mono m" x="82" y="135" text-anchor="middle">−4</text>
<text class="mono m" x="118" y="135" text-anchor="middle">−1</text>
<rect class="bxw dash" x="136" y="116" width="36" height="28"/>
<text class="mono" x="154" y="135" text-anchor="middle">−1</text>
<text class="mono m" x="190" y="135" text-anchor="middle">0</text>
<text class="mono m" x="226" y="135" text-anchor="middle">1</text>
<text class="mono m" x="262" y="135" text-anchor="middle">2</text>
<text class="s wa" x="296" y="135">dup of −1: skip</text>
<text class="s" x="20" y="175">i=3</text>
<text class="mono m" x="82" y="175" text-anchor="middle">−4</text>
<text class="mono m" x="118" y="175" text-anchor="middle">−1</text>
<text class="mono m" x="154" y="175" text-anchor="middle">−1</text>
<rect class="bxa" x="172" y="156" width="36" height="28"/>
<text class="mono" x="190" y="175" text-anchor="middle">0</text>
<rect class="bx" x="208" y="156" width="36" height="28"/>
<text class="mono" x="226" y="175" text-anchor="middle">1</text>
<rect class="bx" x="244" y="156" width="36" height="28"/>
<text class="mono" x="262" y="175" text-anchor="middle">2</text>
<text class="s" x="296" y="175">1 sum, none</text>
<path class="la" d="M100,200 H280"/>
<path class="la" d="M100,194 v12 M280,194 v12"/>
<text class="s ac" x="190" y="220" text-anchor="middle">inner sweep: O(n) per i</text>
<text class="s" x="296" y="205">× n rows = O(n²)</text>
</svg>
<figcaption>Each fixed i runs one linear two-pointer sweep on the cells to its right, so n rows of O(n) work give O(n²).</figcaption>
</figure>

**The worked trace** (AlgoMonster 15, `[-1, 0, 1, 2, -1, -4]` → sort `[-4, -1, -1, 0, 1, 2]`): i=0 (−4) all sums < 0, j runs to 5, stops; i=1 (−1) → j=2,k=5 → sum 0 → add `[−1,−1,2]` → skip dups (j→3, k→4) → sum 0 → add `[−1,0,1]` → stop; i=2 (−1) duplicate of i=1 → skip; i=3 (0) → sum > 0 → k→4, stop. Result: `[[-1,-1,2],[-1,0,1]]`.

## The five pitfalls that sink 3Sum (AlgoMonster 15)

1. **Not moving both pointers after a found triplet** → infinite loop (fix: `left += 1; right -= 1` then skip dups).
2. **Off-by-one duplicate skip** — comparing `nums[right - 1]` instead of `nums[right + 1]` (the value you moved *away* from); fix: after decrementing, compare `nums[right] == nums[right + 1]`.
3. **Missing bounds in the skip loop** — skip while `nums[left] == nums[left-1]` without `left < right` → index errors; fix: `while left < right and ...`.
4. **Wrong first-element duplicate check** — `nums[i] == nums[i-1]` without `i > 0` (reads `nums[-1]`, skips the first occurrence); fix: `if i > 0 and ...`.
5. **Not handling `n < 3`** — fix: `if len(nums) < 3: return []`.

Plus the binary-search pitfall (AlgoMonster 167): **trusting the index without checking the value** (the 11-vs-9 case).

## Complexity

| Problem | Version | Time | Space |
|---|---|---|---|
| Two Sum II (167) | Two pointers (HI) | O(n) | O(1) |
| Two Sum II (167) | Binary search (AlgoMonster) | O(n log n) | O(1) |
| 3Sum (15) | Sort + nested two-pointer | O(n²) | O(log n) extra* |

\* AlgoMonster 15 counts the algorithm's own extra space as O(log n) (Timsort stack) and excludes the required output; Hello Interview 3-Sum quotes O(n²) because it counts the output array. The algorithm itself is O(1)/O(log n) extra either way.

## The single fact

**Sorted-array pair search is the opposite-end two-pointer pattern applied to "find a pair (or triple) in a sorted array," and the sortedness is what makes it fast.** For a pair (LeetCode 167): two pointers at the ends; if the sum is too small advance left (sum grows), if too large retreat right (sum shrinks), and each move is *safe* because sortedness guarantees every pair that crossed the moved pointer is also wrong — so one move discards a cone of O(n) pairs, making the whole search O(n) instead of the brute-force O(n²). The same array also admits an O(n log n)/O(1) binary-search variant (per element, binary-search the remainder for its complement, searching only from `i+1` on to avoid double-use and `[i,j]`/`[j,i]` dups; and always *check the value* at the found index, not just its existence). The three-element 3Sum (LeetCode 15) *reduces* to this pair search: sort, then for each fixed first element `nums[i]` (skipping duplicate first elements, early-exiting at `nums[i] > 0`) run the O(n) two-pointer pair search on the remainder with target `−nums[i]` — giving O(n²) total. The bugs that sink it are all about the pointer/duplicate bookkeeping: not moving both pointers after a match (infinite loop), the off-by-one on the duplicate skip (`right+1` not `right−1`), missing `left < right` bounds in the skip loop, missing `i > 0` on the first-element dup check, and the binary-search case of trusting the index without verifying the value. It is the converging two-pointer half of the two-pointer family (item 220), the direct parent of the 3Sum/3Sum Closest lane, and the natural next step toward the sliding-window half of the same pattern.

## What is still missing
- A **step-by-step Container / Rain Water / 4Sum** trace (item 220 named the family; 4Sum is the next-level reduction). (Next lane.)
- A **line-by-line move-count** of 3Sum's duplicate skips on the worked array (AlgoMonster 15 has the algorithm; a per-step pointer table is a lab exercise). (Lab work.)
- The next item: 222 onward.

## Next targets
- Item 222 onward (continue the Two Pointers lane).

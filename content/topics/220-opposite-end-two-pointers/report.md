# 220 — Opposite-end two pointers

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Two pointers
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The **Opposite Ends Pattern** is one of four two-pointer variants (dev.to: https://dev.to/mohamad_mhana/two-pointer-technique-mastering-the-opposite-ends-pattern-2bdj): the others are Fast & Slow Pointers (two pointers at different speeds), Sliding Window (two pointers maintaining a window), and Same Direction (both moving the same way). The opposite-ends pattern: "place two pointers at the beginning and end of a data structure, then **move them toward each other** based on specific conditions. This pattern is particularly effective when dealing with **sorted arrays** or when we need to find **pairs** that satisfy certain criteria."

The basic setup (Karthik, Medium: https://medium.com/@krthiak/15-days-of-data-engineering-algorithms-day-2-two-pointers-opposite-direction-3014d980f9bc):
```
left  = 0          # start of array/string
right = n - 1      # end of array/string
while left < right:
    evaluate condition on arr[left] and arr[right]
    move one or both pointers inward
```
**Why it works:** "Sorted data provides **monotonicity**: increasing `left` → larger values, decreasing `right` → smaller values. This allows **guided search** without brute force." (Karthik.) This monotonicity is the whole engine: because the array is sorted, a wrong sum tells you *which direction to move and what you've eliminated for free.*

## The core idea: eliminate unnecessary pairs

The worked Two-Sum-sorted example (Hello Interview: https://www.hellointerview.com/learn/code/two-pointers/two-sum) states the correctness argument plainly: pointers start at opposite ends; the pair's sum is greater than the target; "Starting at opposite ends lets us efficiently adjust: **moving left right increases the sum, while moving right left decreases it.**" The sortedness is what makes the move *safe*: "all other pairs using 13 (the element at our right pointer) **also have sums greater than our target**, as they all use numbers greater than 1 (the element at our left pointer)." "So, we **move our right pointer back**, which **eliminates those unnecessary pairs** from our search, and arrive at the next pair to consider." The opposite case is symmetric: if the sum is less than target, all pairs through the left element are too small, so move left forward. "Each time we move a pointer, we **eliminate unnecessary pairs** from our search." "This continues until either our pointers meet (no pair) or we find a pair that sums to our target."

That is the single fact of the pattern: **a pointer move is not a blind step; it discards an entire cone of pairs that the sortedness guarantees are all wrong.**

## The two Sum-sorted template (the canonical problem, LeetCode 167)

Python (Hello Interview):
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
"Because the input is sorted, we can solve this question in **O(n)** time and **O(1)** space ... The two pointers start at opposite ends and only ever move toward each other, so each element is visited at most once before the pointers meet. We do constant work at every step, which adds up to a single linear pass." Space O(1) ("we only keep the two pointer indices around"). It's the on-ramp: "a key step in harder questions such as 3Sum and 3Sum closest, which start by **sorting an unsorted array** in order to use the two-pointer technique described here."

## The full opposite-ends problem family (dev.to, all O(n)/O(1) except 3Sum O(n²))

| Problem (LeetCode) | Move rule | Key insight |
|---|---|---|
| Two Sum II — sorted (167) | sum<target → `left++`; sum>target → `right--` | sortedness ⇒ move eliminates a cone of pairs |
| Valid Palindrome (125) | both pointers inward, compare chars | palindrome = symmetry from both ends |
| Container With Most Water (11) | always move the **shorter** side | moving the taller side can't increase the area (width shrinks, height capped by the short side) |
| 3Sum (15) | sort, then nested opposite-ends for `target = -nums[i]` | sort + two-pointer reduces 3Sum to O(n²) |
| Trapping Rain Water (42) | move the side with the smaller height; accumulate water on that side via `max − height` | the lower side is bounded by the higher side, so it's safe to settle its water |

**Container key insight (dev.to):** "We always move the pointer with the smaller height because moving the taller one cannot lead to a larger area." (The area is `min(h[left], h[right]) * width`; shrinking width while the height is capped by the short side can only help if you move the *short* side.)

**3Sum nested form:** sort first, then for each fixed `i`, run opposite-ends on `i+1 .. n-1` with target `-nums[i]`, skipping duplicates. Example `{-1,0,1,2,-1,-4}` → `[[-1,-1,2],[-1,0,1]]`. This is the "sort then two-pointer" recipe Hello Interview points to for 3Sum/3Sum Closest.

## The contrast that defines "opposite ends": same-direction (dev.to)

Remove Duplicates from Sorted Array (LeetCode 26) is flagged as the **same-direction** variant, for contrast: a slow pointer marks the next-unique slot, a fast pointer scans; copy `nums[fast]` to `nums[slow]` when `nums[fast] != nums[fast-1]`. Same O(n)/O(1), but the two pointers move in the *same* direction (not converging). Dev.to's point is that the opposite-ends pattern is specifically the *converging* one — `while left < right` moving inward — and confusing the two is a named pitfall ("Confusing Two Pointer patterns - Make sure you're using Opposite Ends when appropriate").

## When to use it (two lenses)

- **Narrow, opposite-ends triggers (dev.to):** "Sorted arrays and need to find pairs with specific properties; Palindrome checking problems; Target sum problems in sorted arrays; Container/area maximization problems; Reversing or rearranging elements."
- **Broad, two-pointers triggers (Fahad, Medium: https://fahadthedatascientist.medium.com/two-pointer-technique-for-interview-preparation-a9a10a85818c):** "Working with sorted arrays or linked lists; Searching for pairs or combinations of elements; Comparing elements from different positions; Detecting cycles or palindromes; Partitioning or rearranging elements." (Fahad frames it as "two pointers ... in opposite directions or at different speeds," reducing O(n²) to O(n).)

## Pitfalls (dev.to, five)

1. Confusing Two Pointer patterns (wrong variant — e.g., same-direction where converging is needed, or vice versa).
2. Forgetting to handle duplicates in sum problems (3Sum/4Sum).
3. Incorrect termination condition (**use `left < right`, not `left <= right`** — otherwise you index `arr[left]`/`arr[right]` at the same position).
4. Not considering edge cases like empty arrays.
5. Moving both pointers simultaneously when you should move one (e.g., Container: move only the shorter side).

**Pro tips:** master all four patterns; "Always sort first for sum-related problems in Opposite Ends pattern"; use `left`/`right` not `i`/`j`; document the movement logic; test `[], [1], [1,1]`.

## Complexity

Every opposite-ends problem on the list is **O(n) time, O(1) space** (dev.to reference table): Two Sum sorted, Palindrome, Container, Rain Water all O(n)/O(1); Three Sum is O(n²)/O(1) (the nested form — an outer loop times the O(n) inner two-pointer); Remove Duplicates (same-direction) is O(n)/O(1). The whole pattern's win is that it collapses a nested-loop O(n²) search into a single linear pass by *eliminating* wrong pairs via sortedness, instead of enumerating them.

## The single fact

**Opposite-end (converging) two pointers is the pattern for "two indices, one at each end, moving inward on a sorted array or string, where the sortedness tells you which way to move and — crucially — what you've eliminated."** The setup is `left=0`, `right=n-1`, `while left < right`; the move rule is "if the current pair is too small, advance left (sum grows); if too large, retreat right (sum shrinks)," and each move is safe because sortedness guarantees every pair that crossed the moved pointer is *also* wrong — so you discard a cone of O(n) pairs in one step, which is what makes the whole search O(n) instead of O(n²). The pattern owns the family — Two Sum sorted (167), Valid Palindrome (125), Container With Most Water (11, move the shorter side), 3Sum (15, sort + nested), Trapping Rain Water (42) — and it is *not* the same as the same-direction variant (Remove Duplicates, 26), and the classic bugs are the wrong termination (`<=`), missing duplicate-skip in sum problems, and moving both pointers at once when one is right. It is the converging-pointer half of the two-pointer family, the opposite of the sliding-window half, and it pairs with the sliding-window pattern (the other linear-patterns lane) and with the monotonic-stack pattern that follow it.

## What is still missing
- A **step-by-step Container With Most Water trace** (the code + insight are in dev.to; a line-by-line index/area trace on the example `{1,8,6,2,5,4,8,3,7}` → 49 is a small lab exercise). (Lab work.)
- A **3Sum duplicate-skip trace** (the algorithm is in dev.to; walking `{-1,0,1,2,-1,-4}` through the skip logic is a small lab exercise). (Lab work.)
- The **Trapping Rain Water** worked example with water heights per index (code + insight in dev.to; the per-index water array is a lab exercise). (Lab work.)
- The next item: 221 onward.

## Next targets
- Item 221 onward (continue the Two Pointers lane; the sibling is Sliding Window per the Linear Patterns grouping).

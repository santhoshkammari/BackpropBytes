# 205 — Two-sum family

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The **two-sum family** is one reduction rule applied over and over: **K-Sum = fix K−2 elements with nested loops, then two-pointer the final two; each extra fixed element adds one nesting level and one exponent to the complexity.** The family's members are:

- **Two Sum** (unsorted) — hash map, find the *complement* of each element in one pass. O(n).
- **Two Sum Sorted** — the array is already sorted; two pointers at the ends close in, moving the side whose side makes the sum too small or too large. O(n).
- **Three Sum** — sort, then **fix one element** and solve a Two-Sum-Sorted on the suffix with target = −nums[i]. O(n²).
- **Four Sum** — fix **two** elements with nested loops, two-pointer the remaining two with target = −(nums[i]+nums[j]). O(n³).
- **K-Sum** — fix K−2 elements, two-pointer the final two. O(n^(K-1)).

Two toolkits, chosen by whether the array is sorted: **hash map** when unsorted (you cannot two-pointer what is not ordered), **two pointers** when sorted (monotonicity lets the pair search scan without rechecks). "Given an array of numbers and a target value, find two numbers in the array that add up to the target. The naive approach of checking every pair takes quadratic time. There are much faster approaches using a Hash Map or Two Pointers." (NamasteDev: https://namastedev.com/guides/namaste-dsa/how-to-solve-two-sum-and-its-variations)

## Two Sum (unsorted): the complement in one hash-map pass

"Create an empty Hash Map. Iterate through the array. For each element, calculate the complement by subtracting the element from the target. Check if the complement already exists in the Hash Map. If it does, you have found your pair. If not, add the current element and its index to the Hash Map and continue." (NamasteDev, same URL.)

The underlying claim, stated by AlgoMonster: "for any number `x`, its complement `y = target - x` is the exact value we need to find. If we've seen `y` before in our traversal, then `x + y = target` and we have our answer." (AlgoMonster: https://algo.monster/liteproblems/1)

```python
def two_sum(nums, target):
    seen = {}                      # value -> index
    for i, x in enumerate(nums):
        y = target - x
        if y in seen:
            return [seen[y], i]
        seen[x] = i
```

"Why the Hash Map Works": "For every element you visit, you are asking whether the number needed to complete the pair has been seen before. The Hash Map gives you that answer in constant time, bringing the total time complexity down to linear." (NamasteDev.) Complexity: **time O(n)** — one pass; **space O(n)** — "in the worst case, we might store almost all elements in the hash table before finding the pair" (AlgoMonster). "This way, we only need one pass through the array, reducing the time complexity to O(n) while using O(n) extra space for the hash table. We're essentially trading space for time - a common optimization technique." (AlgoMonster.)

Worked: `nums = [2, 7, 9], target = 9`. i=0, x=2, y=7, not seen → seen={2:0}. i=1, x=7, y=2, **seen at 0 → return [0, 1]**. Two iterations, O(n). (AlgoMonster.)

## Two Sum Sorted: two pointers on a monotonic array

"If the array is sorted, use two pointers. Place one pointer at the very beginning and one at the very end. Calculate the sum of the two elements. If the sum equals the target, you found the pair. If the sum is less than the target, move the left pointer right. If the sum is greater, move the right pointer left." (NamasteDev.)

The invariant: after sorting, `nums[left] + nums[right]` is the only sum the sweep can produce while `left < right` stays valid. Sum too small → need a bigger sum → only `left++` can fix it (moving right left would make it smaller); sum too large → only `right--` can fix it. So both pointers converge monotonically, at most 2n-1 steps, no rechecks:

```python
def two_sum_sorted(nums, target):
    left, right = 0, len(nums) - 1
    while left < right:
        s = nums[left] + nums[right]
        if s == target:
            return [left, right]
        if s < target:
            left += 1
        else:
            right -= 1
```

This is the **subroutine** that Three Sum and Four Sum both call — the only thing they differ on is what gets "fixed" before it, and what the target becomes. (NamasteDev names it exactly as the "Two Pointer technique" applied "to the remaining elements to the right of the fixed element.")

## Three Sum: fix one, reduce to two-sum (the heart of the family)

"Three Sum asks for triplets that add to zero. Sort the array first. Fix one element by iterating through the array. For the remaining elements to the right of the fixed element, apply the Two Pointer technique to find pairs that sum to the negative of the fixed element." (NamasteDev.)

The reduction: "The key challenge is efficiently finding all such triplets while avoiding duplicates. The solution uses sorting combined with a two-pointer technique. After sorting the array, for each element `nums[i]`, we use two pointers to find pairs in the remaining array that sum to `-nums[i]`. This reduces the problem from finding three numbers that sum to zero to finding two numbers that sum to a target value." (AlgoMonster: https://algo.monster/liteproblems/15.) The two-pointer side works because "Sorting makes the triplet sum monotonic in the inner pointer positions, so two pointers converge on each valid triplet without rechecking." (Same URL.)

The full algorithm (AlgoMonster 3Sum):
1. **Sort** `nums`.
2. **Loop** `i` over `range(n - 2)` — fix `nums[i]`.
3. **Early break** `if nums[i] > 0: break` — "Since the array is sorted, all subsequent elements will also be positive, making it impossible to find three numbers that sum to zero."
4. **Skip duplicate first element** `if i > 0 and nums[i] == nums[i - 1]: continue`.
5. **Two pointers** `left = i + 1`, `right = n - 1`; sweep for `nums[i] + nums[left] + nums[right] == 0`, moving `left++` when sum < 0, `right--` when sum > 0.
6. **On a match:** append the triplet, move **both** pointers, then skip repeats.
7. **Skip duplicates for the two pointers:**
   ```python
   left += 1
   right -= 1
   while left < right and nums[left] == nums[left - 1]:
       left += 1
   while left < right and nums[right] == nums[right + 1]:
       right -= 1
   ```
8. **Return** the collected triplets.

```python
def three_sum(nums):
    nums.sort()
    n = len(nums)
    result = []
    for i in range(n - 2):
        if nums[i] > 0:
            break
        if i > 0 and nums[i] == nums[i - 1]:
            continue
        left, right = i + 1, n - 1
        while left < right:
            x = nums[i] + nums[left] + nums[right]
            if x < 0:
                left += 1
            elif x > 0:
                right -= 1
            else:
                result.append([nums[i], nums[left], nums[right]])
                left += 1
                right -= 1
                while left < right and nums[left] == nums[left - 1]:
                    left += 1
                while left < right and nums[right] == nums[right + 1]:
                    right -= 1
    return result
```

Complexity: **O(n²)** time — "sorting takes O(n log n), and the main loop runs in O(n²) (outer loop O(n) × inner two-pointer search O(n))"; **O(1)** extra space (not counting output). (AlgoMonster.)

Worked: `[-4, -1, -1, 0, 1, 2]` (sorted). i=0 (−4): pair target = 4; sweep finds none. i=1 (−1): pair target = 1 → `[-1, -1, 2]` (then left skips the duplicate −1), and `[-1, 0, 1]`. i=2 (−1): duplicate of i=1's value → skip. i=3 (0): pair target = 0 → no pair. Result `[[-1, -1, 2], [-1, 0, 1]]`. (AlgoMonster.)

## Four Sum and K-Sum: the generalization rule

"Four Sum extends the same pattern. Fix two elements using two nested loops and apply Two Pointers for the remaining two. **The pattern generalizes: for K Sum, fix K minus two elements with nested loops and use Two Pointers for the final two. Each additional fixed element adds one more level of iteration.**" (NamasteDev.)

Concrete shape:
- **2-Sum:** no fix loop, one two-pointer / hash-map pass → O(n)
- **3-Sum:** one fix loop (`for i`), two-pointer the suffix → O(n²)
- **4-Sum:** two nested fix loops (`for i` / `for j`), two-pointer the suffix → O(n³)
- **K-Sum:** K−2 nested fix loops, two-pointer the last two → O(n^(K-1))

Each added fixed element multiplies the work by a factor of n — that is why the family stops at 4-Sum in interviews: 5-Sum and beyond are O(n⁴) or worse, and hash-map approaches (count pair-sums) only help for 4-Sum, not K-Sum in general. The early-break optimization carries down: in K-Sum with target 0, once the fixed prefix sum exceeds what the smallest remaining (K−2) elements can bring, break. (NamasteDev states the generalization; the per-K complexity table is the report's synthesis of the family rule + the O(n²)/O(n³) facts from the 3Sum source.)

## The three pitfalls that actually bite

The AlgoMonster 3Sum page names the two that crash the two-pointer loop, plus one structural one:

1. **Forgetting to move both pointers after a match → infinite loop.** "A frequent mistake is forgetting to move both pointers after finding a valid triplet, or only moving one pointer. This causes an infinite loop because the same valid triplet keeps being found repeatedly." Correct form: `left += 1; right -= 1` *then* skip duplicates. (AlgoMonster 3Sum.)
2. **Off-by-one in duplicate skipping — wrong neighbor index.** "Using the wrong comparison indices when skipping duplicates, particularly comparing with the wrong neighboring element." The correct skips compare `nums[left]` to `nums[left - 1]` (the cell the pointer *just left*) and `nums[right]` to `nums[right + 1]`. Comparing `nums[right]` to `nums[right - 1]` skips the wrong cell. (AlgoMonster 3Sum, both the C++ code and the pitfall section use `nums[right + 1`.)
3. **Duplicate fixed elements** — without `if i > 0 and nums[i] == nums[i - 1]: continue`, the same first value is re-run as a fix, re-finding the same triplets. (AlgoMonster 3Sum.)

Plus the structural ones: the `nums[i] > 0` early break (zero-target, sorted), the `left < right` condition (not `<=`), and the "return a list of triplets, no duplicate triplets" contract that the whole duplicate machinery serves.

## Complexity table (the family)

| Problem | Fix loops | Pair search | Time | Space (extra) |
|---|---|---|---|---|
| Two Sum (unsorted) | none | hash-map pass | O(n) | O(n) |
| Two Sum Sorted | none | two pointers | O(n) | O(1) |
| Three Sum | one (`i`) | two pointers on suffix | O(n²) | O(1) |
| Four Sum | two nested (`i`, `j`) | two pointers on suffix | O(n³) | O(1) |
| K-Sum | K−2 nested | two pointers on final two | O(n^(K−1)) | O(1) |

The O(n) two-sum rows come from the hash-map note (O(n) time/space) and the two-pointer rule; the O(n²) 3Sum and O(1) space are explicit in the 3Sum note ("sorting takes O(n log n), and the main loop runs in O(n²) … Space complexity is O(1) if we don't count the output array"); the O(n³)/O(n^(K−1)) rows are the generalization rule applied — NamasteDev states the rule, the table extends it by one level.

## The single fact

**The two-sum family is one reduction rule: to find K numbers summing to a target, fix K−2 numbers (with K−2 nested loops on a sorted array, skipping duplicates at each fixed level and breaking early when the fixed prefix can no longer reach target), then two-pointer the final two — because once you sort, a pair-sum is monotonic in the two pointer positions, so the pair scan is O(n) with no rechecks. Two Sum is the base case (no fixed elements; use a hash map if unsorted, O(n); two pointers if already sorted, O(n)); Three Sum is the heart (fix one, reduce to pair-sum, O(n²) with three duplicate-skip sites — fixed element, left, right — and an early break at `nums[i] > 0`); Four Sum fixes two (O(n³)); and the rule "fix K−2, two-pointer the final two" is the whole family at once. The bugs are the ones that live in the two-pointer loop: not moving both pointers on a match (infinite loop), comparing to the wrong neighbor when skipping duplicates (off-by-one), and re-fixing a duplicate first element (duplicate triplets).**

## What is still missing

- A **worked 4-Sum** (fix two, two-pointer the rest) with code — the family rule is stated (NamasteDev) and the 3Sum heart is coded (AlgoMonster), but no source here gives 4-Sum code. (Lab work.)
- A **worked 2-Sum-Sorted** on a concrete sorted array (e.g. `[1, 3, 4, 5, 8], target 9` → `[3, 5]` via 1+8, 3+5 found after two steps) — the NamasteDev rule is prose-only. (Lab work.)
- The **K-Sum early-break** generalized: "fix prefix sum > remaining max sum → break" at each nesting level. (Lab work.)
- **Two Sum Variations** beyond the sum family (Two Sum II / Three Sum II / 4Sum II as *counting* variants with arrays instead of one array) — named in the broader hash-map pattern world but out of scope here. (Lab / follow-up item.)
- The next item: 206 "Encode/decode design problems."

## Next targets

- Item 206: "Encode/decode design problems"
- Item 207: (next in ledger)

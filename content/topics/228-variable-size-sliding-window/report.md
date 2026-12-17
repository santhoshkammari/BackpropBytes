# 228 — Variable-size sliding window

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Sliding Window > Variable-size sliding window
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Variable-size sliding window** is the second half of the Sliding Window lane. Unlike fixed-size windows (item 227), where the window size is given and slides uniformly, the variable-size window's size **changes based on conditions** — it expands until a condition is violated and then contracts to restore it. "Variable Size Window: Window size changes based on conditions." (C# Corner: https://www.c-sharpcorner.com/article/sliding-window-technique-in-dsa-longest-substring-without-repeating-characters.) "The variable-sized sliding window technique ... contracts or expands the window in each iteration as it slides through the array." (Codeintuition: https://www.codeintuition.io/courses/array/tFob_VIXJQJ8bUN3hlSMB.) The canonical problem is **Longest Substring Without Repeating Characters (LeetCode 3)**, and this is the *opener* of the variable-size lane (the prior items 220–227 were the Two Pointers and fixed-size-sliding-window halves of the Linear Patterns umbrella).

## The core difference from fixed-size (the whole item in one line)

Fixed-size (227) slides a constant-size window and updates the aggregate in O(1) by "add entering, subtract leaving" — the size is *given*. Variable-size (228) keeps the window's size *dynamic*: it expands right, and when a condition is broken (e.g., a duplicate appears) it shrinks the left until the condition holds again. The same O(1) per-window update applies, but **the shrink step is conditional** and the window size is never fixed. "The idea is to expand the window until a duplicate character appears, then shrink the window." (C# Corner.)

## The generic pattern (4 operations)

The variable-size sliding window is an `aggregate` over a moving `[start, end)` window, updated by an aggregate function `f` (e.g., `sum`) and its inverse `fInverse` (e.g., `subtraction`). You initialize `aggregate` (0 for sum, `-inf` for max) with `start = end = 0` (a zero-sized window), then each iteration you do some of: (1) **add `arr[end]` to the aggregate**, (2) **process the aggregate** (compare to best so far), (3) **contract** — increment `start` and subtract `arr[start]` from the aggregate when you can skip subarrays from `start`, (4) **expand** — increment `end` to consider the next subarray. "Both `start` and `end` are initialized with `0`, and at least one of them moves forward in each iteration, which means there can be a maximum of `2 * N` iterations ... leading to **O(2*N) ~ O(N)** runtime complexity ... the space complexity is constant **O(1)** in any case." (Codeintuition: https://www.codeintuition.io/courses/array/tFob_VIXJQJ8bUN3hlSMB.) The three driver conditions — `shouldComputeAggregate`, `shouldContractWindow`, `shouldExpandWindow` — are "problem specific" flags the solver writes. (Codeintuition.)

## The canonical problem: Longest Substring Without Repeating Characters (LeetCode 3)

"Given a string, find the length of the longest substring that does not contain any repeating characters." Example: "abcabcbb" → **3** (longest is "abc"). (C# Corner.)

### Brute force (O(n²))

"Check all possible substrings and verify whether they contain repeating characters" — too many substrings, O(n²) or worse. (C# Corner.) CodeandDebug's brute: for each start `i`, grow `j` until a repeat, keeping a set; O(n²) time, O(min(n,Σ)) space. (https://codeanddebug.in/blog/longest-substring-without-repeating-characters/)

### Optimal, form 1 — sliding window + hash map, `left = max(left, last_index + 1)` (O(n))

The most efficient form (CodeandDebug): use a hash map storing the **last seen index** of each character. As `right` advances, if `s[right]` is already in the window, "move `left` to `max(left, last_index + 1)` to skip past the duplicate." "This ensures each character is processed at most **twice**, yielding **O(n)** time."
```
def lengthOfLongestSubstring(s):
    hash_map = {}
    left = right = length = 0
    for right in range(len(s)):
        if s[right] in hash_map:
            left = max(hash_map[s[right]] + 1, left)   # jump past the duplicate
        hash_map[s[right]] = right
        length = max(length, right - left + 1)
    return length
```
The pitfall: "Always ensure `left` only moves **forward**: `left = max(left, last_index + 1)`" — without the `max`, an old `last_index` (outside the current window) could pull `left` *backward*. (CodeandDebug: https://codeanddebug.in/blog/longest-substring-without-repeating-characters/)

### Optimal, form 2 — sliding window + set, while-shrink (O(n))

The more beginner-accessible form (C# Corner): a set of the current window's characters; expand right, and while the new char is already in the set, drop the left char from the set and increment `left`. This is the while-shrink cousin of the hashmap jump. Same in **C++, Java, Python**:
```
def lengthOfLongestSubstring(s):
    seen = set(); left = max_length = 0
    for right in range(len(s)):
        while s[right] in seen:
            seen.remove(s[left]); left += 1
        seen.add(s[right])
        max_length = max(max_length, right - left + 1)
    return max_length
```
Both forms are O(n) time / O(n) (or O(min(n,Σ))) space; the hashmap form jumps `left` directly to the correct place, the while-shrink form peels off one element at a time (still O(n) overall because `left` only ever moves forward). (C# Corner: https://www.c-sharpcorner.com/article/sliding-window-technique-in-dsa-longest-substring-without-repeating-characters)

## A worked trace (the dry run)

On "abcabcbb" the window expands to "abc" (length 3), then on the repeated 'a' it shrinks and re-expands: (C# Corner's dry-run table)

| Left | Right | Window | Max |
|---:|---:|:--|---:|
| 0 | 0 | a | 1 |
| 0 | 1 | ab | 2 |
| 0 | 2 | abc | 3 |
| 1 | 3 | bca | 3 |
| 2 | 4 | cab | 3 |
| 3 | 5 | abc | 3 |

Final = **3**. (C# Corner.) This trace *is* the variable-size behavior made visible: the window grows to 3, then as duplicates appear `left` advances so the window stays a valid "no-repeat" window of size 3.

## Edge cases and variations

Edge cases: empty string; all-same-characters string; spaces/special characters. (C# Corner.) Interview variations that reuse the same pattern: "Longest substring with at most K distinct characters," "Longest substring with no repeating characters," "Smallest window containing all characters." (C# Corner.) The generic pattern (item 227's fixed-size, now variable) is what lets you reach each of these by changing the `shouldContractWindow` flag.

## Complexity

**Time O(n), Space O(n)** (or O(min(n,Σ)) for the character set). "The string is traversed only once, making the solution very efficient." (C# Corner.) "At least one of `start`/`end` moves forward each iteration → at most 2N iterations → O(N)" (Codeintuition). Space O(n) for the set/hashmap; the generic pattern's own bookkeeping is O(1).

## Relationship to the lane

This is the **variable-size half** of the sliding-window family, completing the lane that item 227 (fixed-size) opened. Fixed-size (227) = constant window, uniform slide, "add entering / subtract leaving." Variable-size (228) = dynamic window, expand-then-conditional-contract, the same O(1) per-step update but a conditional shrink. The prior lane (220–226) was Two Pointers (opposite-ends converging + fast/slow Floyd); 227–228+ is Sliding Window; next comes Monotonic Stack. Within sliding window, variable-size is the general case: the fixed-size window is just the special case where the "contract" flag never fires (window stays exactly k).

## The single fact

**A variable-size sliding window keeps an `aggregate` over a dynamic `[start, end)` window, expanding `end` to grow the window and contracting `start` (removing `arr[start]` via the inverse of the aggregate) only when a condition is violated — so the window size is not fixed but always valid. The LeetCode-3 instance (Longest Substring Without Repeating Characters) instantiates it two ways: the hash-map form that jumps `left = max(left, last_index + 1)` (the correct, O(n), forward-only move) and the set form that while-shrinks one element at a time; both O(n) time / O(n) space, versus O(n²) brute. The generic pattern's four operations (update-end, process, contract-start, expand-end) and its `start`/`end`-only-forward proof (≤ 2N steps → O(n)) are the transferable template, and the variations (at-most-K-distinct, smallest-window) are reached by changing the contract flag.**

## What is still missing
- The **hashmap-jump vs. while-shrink** worked trace on a single string (which exact index each form's `left` lands on at each duplicate) — a lab exercise. (Lab work.)
- **Smallest Window Substring** and **at-most-K-distinct** solved concretely (named in C# Corner, not implemented). (Next lane.)
- The next item: 229 onward (continue the Sliding Window lane / Monotonic Stack).

## Next targets
- Item 229 onward (continue the Linear Patterns lane).

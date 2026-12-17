# 231 — Window with at most K distinct

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Sliding Window > Variable-size sliding window
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Longest Substring with At Most K Distinct Characters (LeetCode 340)** is the "at most K" generalization of the variable-size sliding-window lane. Item 228 solved the `k = 1` special case (Longest Substring Without Repeating Characters — shrink whenever a *duplicate* appears); 231 replaces "no repeat" with "no more than `k` distinct characters" and keeps the exact same expand-then-shrink machinery, just with the shrink trigger changed from "saw a repeat" to "distinct-count exceeds `k`". Given a string `s` and an integer `k`, return the **length of the longest contiguous substring of `s` that contains at most `k` distinct characters** (NeetCode: https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters; AlgoMap: https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters; AlgoMonster: https://algo.monster/liteproblems/340). The classic example: `s = "eceba"`, `k = 2` → **3** (e.g. `"ece"`).

The constraint is the whole story: "you want the length of the longest continuous segment of `s` where there are no more than `k` different characters present" (AlgoMap: https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters). Constraints from LeetCode (via AlgoMap): `0 ≤ k ≤ 26`, `1 ≤ |s| ≤ 10^5` (AlgoMap: https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters).

## Brute force

Try every substring and count its distinct characters. AlgoMap: "For every possible substring, count the number of distinct characters. This takes O(N2) substrings, and for each, O(N) to count distinct characters, so total **O(N3)**" (https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters). The sliding window replaces this by never re-scanning characters that have already left the window.

## The optimal: sliding window (O(n))

The core idea (AlgoMap: https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters): "we can efficiently maintain a count of characters within the current window and adjust the window's size to always satisfy the 'at most k distinct characters' constraint." You keep a window `[left, right]`, a frequency map of its characters, and expand `right` while shrinking `left` whenever the distinct count exceeds `k`.

### Formulation A — the canonical `while`-loop shrink (explicit max)

This is the template most interviewers expect (AlgoMap: https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters; NeetCode: https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters):

```python
def lengthOfLongestSubstringKDistinct(s, k):
    if k == 0 or not s:      # edge case: no character allowed
        return 0
    left = 0
    max_len = 0
    char_map = {}
    for right, ch in enumerate(s):
        char_map[ch] = char_map.get(ch, 0) + 1          # expand
        while len(char_map) > k:                        # shrink to satisfy constraint
            lch = s[left]
            char_map[lch] -= 1
            if char_map[lch] == 0:
                del char_map[lch]                       # must delete zero-count keys
            left += 1
        max_len = max(max_len, right - left + 1)        # update while valid
    return max_len
```

- Expand: add `s[right]` to the map.
- **Shrink:** `while len(char_map) > k`, remove `s[left]`, decrement its count, **delete the entry when it hits 0** (NeetCode: https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters; AlgoMap: https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters).
- After the window is valid again, `max_len = max(max_len, right - left + 1)` (AlgoMap: https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters).

This form keeps the window at **at most `k` distinct characters** at all times, so the map holds at most `k+1` keys → space **O(k+1)** (NeetCode: https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters; AlgoMap: https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters, O(K)).

### Formulation B — the single-shrink / slide-by-one variant

An equivalent but slicker form (AlgoMonster: https://algo.monster/liteproblems/340; NeetCode "Sliding Window II": https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters): instead of a `while` loop that shrinks to validity, shrink by **exactly one** step only when the constraint is violated, and let the answer be the window size carried through to the end:

```python
def lengthOfLongestSubstringKDistinct(s, k):
    l = 0
    cnt = {}
    for c in s:
        cnt[c] = cnt.get(c, 0) + 1
        if len(cnt) > k:              # if, not while — one step only
            cnt[s[l]] -= 1
            if cnt[s[l]] == 0:
                del cnt[s[l]]
            l += 1
    return len(s) - l                 # the window never shrinks below max seen
```

"The window never shrinks below the maximum valid size found so far ... when we need to shrink the window due to having too many distinct characters, we only shrink it by exactly one position from the left. This ensures our window either maintains its current size or grows larger." (AlgoMonster: https://algo.monster/liteproblems/340.) The invariant makes `len(s) - l` at the end equal to the maximum valid window size (AlgoMonster: https://algo.monster/liteproblems/340).

**The two formulations are not interchangeable.** AlgoMonster is explicit: "The explicit `max_length` is required whenever the window shrinks with a `while` loop, and it becomes unnecessary only with the slide-by-one `if`" (https://algo.monster/liteproblems/340). Mixing a `while` loop with `return len(s) - left` is a named pitfall (AlgoMonster Pitfall 3; NeetCode: https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters).

## Complexity

Time **O(n)** — both forms scan each character at most twice (once entering, once exiting the window) and every map operation is O(1) (AlgoMonster: https://algo.monster/liteproblems/340; NeetCode: https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters; AlgoMap: https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters). Space: formulation A is **O(k+1)** (window ≤ k distinct, NeetCode/AlgoMap: https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters / https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters); formulation B is **O(min(n, σ))** where `σ` is the alphabet size, because the single-shrink window "can stay invalid for several steps and hold more than `k + 1` distinct characters" — for `s = "aaabc"` and `k = 1`, "the final window 'abc' holds 3 distinct characters, which is k + 2" (AlgoMonster: https://algo.monster/liteproblems/340). For a fixed alphabet (26 letters) both are O(1) in practice.

## Worked trace: `s="eceba"`, `k=2` → 3

AlgoMonster's single-shrink trace (https://algo.monster/liteproblems/340) and AlgoMap's while-trace (https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters) agree:

| step | right | char | map after expand | distinct | window | action |
|------|-------|------|------------------|----------|--------|--------|
| 1 | 0 | e | {e:1} | 1 ≤ 2 | "e" | valid, max=1 |
| 2 | 1 | c | {e:1,c:1} | 2 ≤ 2 | "ec" | valid, max=2 |
| 3 | 2 | e | {e:2,c:1} | 2 ≤ 2 | "ece" | valid, max=3 |
| 4 | 3 | b | {e:2,c:1,b:1} | 3 > 2 | — | shrink until ≤ 2 |
| 5 | 3 | — | {e:1,c:1,b:1} | 3 > 2 | "ceb" | (form A: remove e) |
| 6 | 3 | — | {e:1,b:1} (c del) | 2 ≤ 2 | "eb" | (form A: remove c) valid, max stays 3 |
| 7 | 4 | a | {e:1,b:1,a:1} | 3 > 2 | — | shrink until ≤ 2 |
| 8 | 4 | — | {b:1,a:1} (e del) | 2 ≤ 2 | "ba" | valid, max stays 3 |

Answer **3** ("ece"), per both AlgoMonster (`len(s)-l = 5-2 = 3`, https://algo.monster/liteproblems/340) and AlgoMap (`max_len` stays 3, https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters).

## Edge cases

- **k = 0:** no character is allowed, answer 0. "When `k` is zero, no characters are allowed in the substring, so the answer should be `0`. Some solutions forget this edge case, leading to incorrect results or infinite loops when the while condition never terminates" (NeetCode: https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters). AlgoMap's guard: `if k == 0 or not s: return 0` (https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters).
- **k ≥ number of distinct chars in `s`:** the whole string is valid → answer `len(s)` (e.g. `s="aa", k=1` → 2, AlgoMonster: https://algo.monster/liteproblems/340).
- **Empty `s`:** return 0 (AlgoMap guard, https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters).

## Canonical pitfalls

From NeetCode (https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters):
1. **Not removing zero-count characters from the map** — "failing to remove characters with zero count ... leads to incorrect distinct character counts. Always delete or remove entries when their count reaches zero."
2. **Off-by-one in window size** — use `right - left + 1`, not `right - left`.
3. **Handling k = 0** — return 0; otherwise the `while` may not terminate.

From AlgoMonster (https://algo.monster/liteproblems/340):
4. **Misunderstanding the window size calculation** — `len(s)-left` (form B) vs explicit `max_length` (form A); "the two styles cannot be mixed."
5. **Combining a while loop with `return len(s) - left`** — form-A loop + form-B answer is wrong.

## When to reach for this pattern

"you see 'substring' or 'contiguous,' think sliding window"; maintain a window, count distinct via a hash map (O(1) size = distinct count), expand `right`, shrink `left` while the constraint (distinct > k) holds (NeetCode: https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters; AlgoMap: https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters; AlgoMonster: https://algo.monster/liteproblems/340).

## Relationship to the lane

This is the **at-most-K** member of the variable-size sliding-window sub-lane and a direct generalization of item 228: 228 is exactly this problem with `k = 1` (shrink on a duplicate = shrink when distinct exceeds 1). The same expand/shrink/frequency-map machinery underlies the lane: 227 (fixed-size window), 228 (longest without repeats, k=1), 230 (minimum window substring — the "cover all of t" variant, opposite constraint), and this item (231, "at most k distinct"). It sits next to 232 (sliding window maximum with a deque), which is the only sliding-window problem in the lane that uses a deque instead of a frequency map.

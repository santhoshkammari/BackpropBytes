# 229 — Longest substring without repeats

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Sliding window > Variable-size sliding window > Longest substring without repeats
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Longest Substring Without Repeating Characters (LeetCode 3)** is the canonical problem of the variable-size sliding window lane. "The task is to identify the longest possible substring where every character appears at most once (no repeating characters), and return its length." Examples: `"abcabcbb"` → **3** ("abc"); `"bbbbb"` → **1** ("b"); `"pwwkew"` → **3** ("wke" / "kew"). (AlgoMonster: https://algo.monster/liteproblems/3.) The window size is *not* fixed — it grows until a duplicate appears, then shrinks from the left until the window is valid again. This is the *specific instance* that item 228 (the variable-size sliding window pattern) set up as a family; here the window validity condition is "no character count exceeds 1."

## Brute force: generate all substrings (O(n³))

"Generate all possible substrings and check each for duplicate characters. Use two nested loops: outer loop (`i`) for the start, inner loop (`j`) for the end. For each substring `s[i:j+1]`, check if `s[j]` is already in `s[i:j]`. If so, break; if no repeat, compute length and update the maximum." "Time Complexity: **O(n³)** — Two nested loops generate O(n²) substrings, and checking for repeats in a substring of length up to n takes O(n). Space Complexity: **O(n)** — slicing `s[i:j]` creates a new string." "The O(n³) time complexity is inefficient for large strings, and the repeated scanning of substrings is redundant." (AlgoMap: https://algomap.io/problems/longest-substring-without-repeating-characters/) NeetCode's brute force is the O(n²) set-per-start variant (same idea, set instead of slicing). (NeetCode: https://neetcode.io/solutions/longest-substring-without-repeating-characters/)

## The two optimal sliding-window forms

Both are O(n) time / O(min(n,|Σ|)) space (bounded by the character set — O(1) for a fixed alphabet like ASCII, where |Σ|=128).

**Form 1 — set-based, while-shrink** (AlgoMap, NeetCode, AlgoMonster). A set of the current window's characters; expand `r`, and while the new char is in the set, drop `s[l]` and increment `l`. "Each character is added and removed at most once." (NeetCode.) Python:
```
def lengthOfLongestSubstring(s):
    sett = set(); l = 0; longest = 0
    for r in range(len(s)):
        while s[r] in sett:
            sett.remove(s[l]); l += 1
        longest = max(longest, r - l + 1)
        sett.add(s[r])
    return longest
```

**Form 2 — hashmap, jump left** (NeetCode optimal; the key technique). A map of char → last seen index; on a duplicate, **jump** `l` to `max(mp[s[r]] + 1, l)` in one step rather than peeling off one element at a time. "Instead of removing characters one by one when we see a repeat, we can **jump the `left` pointer** directly to the correct position." "This lets us adjust the window in one step and always keep it valid." (NeetCode.) Python:
```
def lengthOfLongestSubstring(s):
    mp = {}; l = 0; res = 0
    for r in range(len(s)):
        if s[r] in mp:
            l = max(mp[s[r]] + 1, l)   # jump, never backward
        mp[s[r]] = r
        res = max(res, r - l + 1)
    return res
```
Form 3 (AlgoMonster) uses a `Counter` of frequencies and shrinks while `cnt[char] > 1` — the same window, expressed as counts. (AlgoMonster: https://algo.monster/liteproblems/3.)

## A worked trace: "pwwkew" → 3

The AlgoMonster counter walkthrough (cnt = character counts, l = left, ans = max) makes the variable-size behavior concrete: (AlgoMonster)

| r | char | window | action | ans |
|---:|:--:|:--|:--|---:|
| 0 | p | "p" | add | 1 |
| 1 | w | "pw" | add | 2 |
| 2 | w | "w" | **dup w** → shrink: drop p, drop w (l=2) | 2 |
| 3 | k | "wk" | add | 2 |
| 4 | e | "wke" | add | 3 |
| 5 | w | "kew" | **dup w** → shrink: drop w (l=3) | 3 |

The window is always valid; `ans` tracks the largest `r - l + 1`. Each character is visited at most twice (once when `r` includes it, once when `l` removes it) → O(n). (AlgoMonster.)

## Why sliding window (the pattern derivation)

AlgoMonster's flowchart pins the pattern: "Is it a graph? No (single string)." "Sorted/monotonic? No (character order matters)." "Substring problem? Yes." "Maintain a valid window? Yes — valid when every character appears exactly once; expand right, shrink left on duplicate." "Conclusion: **Sliding Window**. Move `r` right, and whenever the new character pushes a count above one, advance `l` until the window is valid again. Track the largest `r - l + 1` seen." (https://algo.monster/liteproblems/3.)

## Pitfalls (the bugs that sink it)

Combining NeetCode's three and AlgoMonster's five, the classic bugs:

1. **Forgetting `max` on the left jump** (hashmap form): `l = mp[s[r]] + 1` can move `l` *back* if the char's last occurrence is before the current window start; use `l = max(mp[s[r]] + 1, l)`. (NeetCode.)
2. **Forgetting to update the char's last index** — update `mp[s[r]] = r` even when it wasn't a duplicate, else stale positions. (NeetCode.)
3. **Off-by-one in window size** — use `r - l + 1`, not `r - l` (both inclusive). (NeetCode, AlgoMonster.)
4. **Updating max before the window is valid** — shrink first, then take `max`. (AlgoMonster.)
5. **Counter vs. plain-dict** — `char_count[char] += 1` on a plain dict raises `KeyError`; use `Counter()` or `get(char, 0) + 1`. (AlgoMonster.)
6. **Empty-string edge** — `""` → 0. (AlgoMonster.)

## Complexity

**Time O(n), Space O(min(n, |Σ|)).** "Each character is visited at most twice" → linear. (NeetCode, AlgoMonster.) Space is the window's set/map/counter, bounded by the character set (O(1) for a fixed alphabet like ASCII, 128). (AlgoMap: "O(n) ... but because we're limited to common characters only, it's actually O(1)"; AlgoMonster: O(min(n,|Σ|), |Σ|=128 ASCII.)

## Relationship to the lane

This is the *signature instance* of the variable-size sliding window lane that 228 set up. 228 gave the generic 4-operation pattern (update-end, process, contract-start, expand-end) and the O(n)/O(1) proof; 229 is that pattern with the "no character count exceeds 1" validity condition, solved three ways (set-shrink, hashmap-jump, Counter). It is the "opener" example that the variable-size pattern exists for — the at-most-K-distinct and smallest-window variations (named by NeetCode/AlgoMonster) are reached by changing the validity/contract condition, the same way the fixed-size window (227) was reached by freezing the size.

## The single fact

**Longest Substring Without Repeating Characters is the variable-size sliding window's signature instance: a window of unique characters, expanded by `r` and contracted by `l` (while the new char is already in the window), with the max window size as the answer — O(n) time / O(|Σ|) space because each char is touched at most twice. Three optimal forms: set-based while-shrink, hashmap left-jump (`l = max(mp[s[r]]+1, l)`), and Counter-shrink; the brute-force "check all substrings" is O(n³)/O(n). The classic bugs are the missing `max` on the left jump (moves it backward), stale last-index updates, the `r - l` vs `r - l + 1` off-by-one, and updating the max before the window is valid.**

## What is still missing
- A **hashmap-jump trace** on a single string (which exact index `l` lands on at each duplicate vs. the while-shrink index). (Lab work.)
- The **at-most-K-distinct** and **smallest window containing all characters** variations solved concretely. (Next lane.)
- The next item: 230 onward.

## Next targets
- Item 230 onward (continue the Sliding Window / Linear Patterns lane).

# 230 — Minimum window substring

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Sliding Window > Variable-size sliding window
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Minimum Window Substring (LeetCode 76)** is the "find the *smallest* valid window" half of the variable-size sliding-window lane. Item 228 solved the *longest* variant (Longest Substring Without Repeating Characters, LeetCode 3); 230 asks the dual question — not the longest run with a property, but the **shortest contiguous substring of `s` that covers every character of `t` (including duplicates)**. The window size is not given; it expands until it *becomes valid* and then contracts to the smallest valid one. This is the canonical "minimum window" pattern and the interview opener for the variable-size lane.

The problem: given strings `s` and `t`, return the **minimum window substring** in `s` that contains **all characters from `t`, including duplicates** — every character in `t` must appear in the window with **at least the same frequency** (if `t = "AAB"`, the window needs ≥ 2 A's and ≥ 1 B). The window must be contiguous; return `""` if no valid window exists; the minimum window is unique (AlgoMonster: https://algo.monster/liteproblems/76; NeetCode: https://neetcode.io/solutions/minimum-window-substring; AlgoMap: https://algomap.io/question-bank/minimum-window-substring). The classic example: `s = "ADOBECODEBANC"`, `t = "ABC"` → **`"BANC"`** (length 4).

This is variable-size (not fixed-size like item 227): the window "expands until it covers every needed letter, then contracts from the left to find the smallest valid one" (AlgoMonster: https://algo.monster/liteproblems/76).

## Brute force (O(n²))

Try every substring and test it. NeetCode's form: for each start `i`, grow `j` from `i`, keep a `countS` frequency map, and for each `c` in `countT` verify `countS[c] >= countT[c]`; update the best when valid and smaller (https://neetcode.io/solutions/minimum-window-substring). It "is simple to understand but very slow because we check many overlapping substrings" (NeetCode: https://neetcode.io/solutions/minimum-window-substring). StudyAlgorithms' variant starts from substrings of length `t.length()` (the answer can't be smaller) and increases length, checking each; "you're checking O(n^2) substrings in the worst case" (https://studyalgorithms.com/strings/minimum-window-substring/). AlgoMap states the cost explicitly: "Check all substrings of `s`: O(N2) substrings, each checked for O(M) characters → **O(N2 * M)** time. Space: O(M)" (https://algomap.io/question-bank/minimum-window-substring).

## The optimal: two-pointer sliding window (O(n))

The key insight (AlgoMap: https://algomap.io/question-bank/minimum-window-substring): "recognize that the problem is about finding the smallest 'window' in `s` that contains all the required characters. This hints at using a 'sliding window' technique, where we expand and contract a window over `s`." StudyAlgorithms frames it as "merg[ing] the sliding window technique with the two-pointer approach to achieve an efficient linear-time solution" (https://studyalgorithms.com/strings/minimum-window-substring/). You keep a window `[l, r)` and two frequency maps, then:

1. **Expand** — move `r` right, add `s[r]` to the window map.
2. **When the window is valid** (contains every char of `t` with enough count), **contract** — move `l` right, remove `s[l]` from the window map, as long as the window stays valid.
3. Track the smallest valid window seen.

Because each pointer only ever moves forward and each character is entered and exited at most once, "Each character in `s` is visited at most twice" (AlgoMonster: https://algo.monster/liteproblems/76); StudyAlgorithms says "Each character is visited at most twice (once by each pointer)" (https://studyalgorithms.com/strings/minimum-window-substring/).

### Two counter idioms

The sources agree on the algorithm but expose two equivalent ways to track *how many characters of `t` are currently satisfied*:

- **AlgoMonster — `cnt` / `need[c] >= window[c]`:** `cnt` counts t-characters whose window-count is *at least* the need. On expand, increment `cnt` when `need[c] >= window[c]` (i.e. this char instance is "necessary"); on contract, decrement `cnt` when `need[s[l]] >= window[s[l]]` (removing would break validity) (AlgoMonster: https://algo.monster/liteproblems/76).
- **NeetCode / AlgoMap — `have` / `need` / exact-match:** `need = len(countT)` (number of *distinct* chars required); `have` = how many distinct chars currently meet their count *exactly*. `have += 1` only when `window[c] == countT[c]` (just reached the requirement), and `have -= 1` only when the count falls *below* `countT[c]`. Validity is `have == need` (NeetCode: https://neetcode.io/solutions/minimum-window-substring; AlgoMap: https://algomap.io/question-bank/minimum-window-substring). NeetCode warns that "Incrementing `have` every time a required character is added leads to overcounting" (https://neetcode.io/solutions/minimum-window-substring).

Both give O(n); the second is the form most interviewers expect, the first is the one that makes the "crucial" condition explicit.

### Reference implementation (Python)

The `formed`/`required` loop (AlgoMap, also NeetCode's `have`/`need` form):
```python
from collections import Counter
class Solution:
    def minWindow(self, s: str, t: str) -> str:
        if not t or not s:
            return ""
        dict_t = Counter(t)
        required = len(dict_t)          # distinct chars to satisfy
        l = r = 0
        formed = 0                      # how many are satisfied right now
        window_counts = {}
        ans = float("inf"), None, None
        while r < len(s):
            c = s[r]
            window_counts[c] = window_counts.get(c, 0) + 1
            if c in dict_t and window_counts[c] == dict_t[c]:
                formed += 1
            while l <= r and formed == required:        # valid -> shrink
                if r - l + 1 < ans[0]:
                    ans = (r - l + 1, l, r)
                window_counts[s[l]] -= 1
                if s[l] in dict_t and window_counts[s[l]] < dict_t[s[l]]:
                    formed -= 1
                l += 1
            r += 1
        return "" if ans[0] == float("inf") else s[ans[1]:ans[2] + 1]
```
The contract inner loop "only shrink while the window remains valid" — update the answer *before* removing the left char, then remove `s[l]`, and drop `formed` only if the char falls below its requirement (NeetCode: https://neetcode.io/solutions/minimum-window-substring; AlgoMap: https://algomap.io/question-bank/minimum-window-substring). The same loop is given in C++, Java, and JavaScript (AlgoMap: https://algomap.io/question-bank/minimum-window-substring; NeetCode: https://neetcode.io/solutions/minimum-window-substring).

## Complexity

Time **O(n)** where `n = len(s)` — each character is visited at most twice, once by the right pointer and once by the left (AlgoMonster: https://algo.monster/liteproblems/76; StudyAlgorithms: https://studyalgorithms.com/strings/minimum-window-substring/; AlgoMap: https://algomap.io/question-bank/minimum-window-substring). Space **O(|Σ|)** / **O(|t|)** — constant for a fixed alphabet (ASCII/256), or the number of distinct characters in `t` (AlgoMonster: https://algo.monster/liteproblems/76; AlgoMap: https://algomap.io/question-bank/minimum-window-substring). StudyAlgorithms phrases the space as "Only constant space for frequency maps" (https://studyalgorithms.com/strings/minimum-window-substring/).

## Worked trace: `"ADOBECODEBANC"` → `"BANC"`

AlgoMonster gives the full table (https://algo.monster/liteproblems/76). `need = {'A':1,'B':1,'C':1}`, `window={}`, `cnt=0`, `l=0`.

**Expand** to r=5: window grows A,D,O,B,E,C; `cnt` reaches 3 (A, then B, then C) at r=5 → first valid window "ADOBEC" (len 6), `mi=6, k=0`.
**Contract:** removing `s[l='A']` would drop `cnt` below 3 (A is needed) → stop, `l` stays 0.
**Expand** r=6..9 (O,D,E,B): `cnt` stays 2 (A still missing).
**r=10 ('A'):** `cnt` back to 3 → valid; window "DOBECODEBA" (len 10) is not shorter than 6.
**Contract:** remove D (not needed), O (not needed), B (still valid because window[B]=2 > need[B]=1), E (not needed); removing C would drop `cnt` to 2 → stop at `l=6`. Window "CODEBA" (len 6), not shorter than `mi=6`.
**Expand to r=12 ('C')** and contract: the smallest valid window is **"BANC" (indices 9-12, len 4)** → `mi=4, k=9`. Return `s[9:13] = "BANC"`.
(AlgoMonster: https://algo.monster/liteproblems/76; AlgoMap's prose walkthrough lands on the same "BANC" (https://algomap.io/question-bank/minimum-window-substring); StudyAlgorithms traces a different string, `"AEBDECBCBA"` / `"ABCC"` (https://studyalgorithms.com/strings/minimum-window-substring/).)

## Why it works

StudyAlgorithms: "It explores all valid windows systematically; Contracting ensures you find the smallest valid window starting at each position; The two-pointer approach eliminates redundant checks; Character frequency maps enable constant-time validity checks" (https://studyalgorithms.com/strings/minimum-window-substring/). The invariant behind both counter idioms is that `cnt`/`formed`/`have` is always the number of t-characters satisfied by the current window, so validity is an O(1) test rather than a full frequency-map comparison (AlgoMonster: https://algo.monster/liteproblems/76).

## Edge cases

- **No valid window:** if `s` lacks all chars of `t`, return `""` (AlgoMonster: https://algo.monster/liteproblems/76; StudyAlgorithms: https://studyalgorithms.com/strings/minimum-window-substring/).
- **Insufficient counts:** e.g. `s="a", t="aa"` → `""` (not enough A's) (AlgoMonster: https://algo.monster/liteproblems/76).
- **Exact match:** `s == t` → return `s` (StudyAlgorithms: https://studyalgorithms.com/strings/minimum-window-substring/).
- **Empty target:** empty `t` → empty string (NeetCode: https://neetcode.io/solutions/minimum-window-substring).
- **Duplicates in target:** "The target string t may contain duplicate characters (e.g., 'AAB'). Simply checking for character presence is insufficient; you must track the exact count of each character" (NeetCode: https://neetcode.io/solutions/minimum-window-substring).

## Canonical pitfalls

From NeetCode's "Common Pitfalls" (https://neetcode.io/solutions/minimum-window-substring): (1) **Not handling duplicate characters in target** — presence ≠ count. (2) **Shrinking the window too aggressively** — update the result *before* shrinking; only shrink while valid. (3) **Incorrect validity check logic** — `have` must increment only when a count *exactly* reaches the requirement and decrement only when it falls below; adding on every add overcounts. (4) **Forgetting the empty target string.** (5) **Off-by-one in substring extraction** — keep inclusive/exclusive bounds consistent.

From AlgoMonster (https://algo.monster/liteproblems/76): (1) **Mismatched comparison when removing a character** — use the same `need[x] >= window[x]` test on contract as on expand. (2) **Using dictionary size instead of character count** — count satisfied characters, not distinct keys.

## When to reach for this pattern

StudyAlgorithms: "When you see 'substring' or 'contiguous,' think sliding window"; variable-size window; two pointers; character frequency maps for O(1) comparisons; "Combining these techniques transforms an O(n^2) solution into an O(n) solution" (https://studyalgorithms.com/strings/minimum-window-substring/).

## Relationship to the lane

This is the **minimum-window** member of the variable-size sliding-window sub-lane: item 227 (fixed-size window, "add entering / subtract leaving"), item 228 (longest-substring-without-repeating, the expand-until-violation-then-shrink opener), and **230** (minimum-window-substring, expand-until-valid-then-shrink-for-minimum). Its natural siblings in the lane are **231** (Window with at most K distinct — a variable-size window under a cardinality constraint, solved with the same expand/contract + frequency-map machinery) and **232** (Sliding window maximum with a deque). 230 is the template both later items inherit: maintain a window, test it in O(1) via a frequency count, expand/contract, and record the extremum.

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

<figure class="dg">
<svg viewBox="0 0 420 300" role="img" aria-label="Loop: expand by adding s at r. If the window does not cover all of t, move r and expand again. If it does, record it if shorter, drop s at l, move l, and check again."><title>Loop: expand by adding s at r. If the window does not cover all of t, move r and expand again. If it does, record it if shorter, drop s at l, move l, and check again.</title><desc>Grow the window until it covers t, then shrink it from the left while it still covers t, recording the shortest one.</desc>
<defs><marker id="d229a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="50" y="20" width="200" height="36" rx="6"/>
<text x="150" y="43" text-anchor="middle">expand: add s[r]</text>
<polygon class="bx" points="150,80 240,110 150,140 60,110"/>
<text class="s" x="150" y="114" text-anchor="middle">covers all t?</text>
<path class="ln" d="M150,56 V78" marker-end="url(#d229a)"/>
<path class="ln" d="M240,110 H330 V38 H252" marker-end="url(#d229a)"/>
<text class="s m" x="338" y="80">no: r + 1</text>
<path class="ln" d="M150,140 V168" marker-end="url(#d229a)"/>
<text class="s ok" x="160" y="158">yes</text>
<rect class="bxo" x="50" y="170" width="200" height="36" rx="6"/>
<text x="150" y="193" text-anchor="middle">record if shorter</text>
<path class="ln" d="M150,206 V228" marker-end="url(#d229a)"/>
<rect class="bx" x="50" y="230" width="200" height="36" rx="6"/>
<text x="150" y="253" text-anchor="middle">shrink: drop s[l]</text>
<path class="ln" d="M50,248 H24 V110 H58" marker-end="url(#d229a)"/>
<text class="s m" x="150" y="288" text-anchor="middle">then l + 1 and check again</text>
</svg>
<figcaption>Grow the window until it covers t, then shrink it from the left while it still covers t, recording the shortest one.</figcaption>
</figure>

### Two counter idioms

The sources agree on the algorithm but expose two equivalent ways to track *how many characters of `t` are currently satisfied*:

- **AlgoMonster — `cnt` / `need[c] >= window[c]`:** `cnt` counts t-characters whose window-count is *at least* the need. On expand, increment `cnt` when `need[c] >= window[c]` (i.e. this char instance is "necessary"); on contract, decrement `cnt` when `need[s[l]] >= window[s[l]]` (removing would break validity) (AlgoMonster: https://algo.monster/liteproblems/76).
- **NeetCode / AlgoMap — `have` / `need` / exact-match:** `need = len(countT)` (number of *distinct* chars required); `have` = how many distinct chars currently meet their count *exactly*. `have += 1` only when `window[c] == countT[c]` (just reached the requirement), and `have -= 1` only when the count falls *below* `countT[c]`. Validity is `have == need` (NeetCode: https://neetcode.io/solutions/minimum-window-substring; AlgoMap: https://algomap.io/question-bank/minimum-window-substring). NeetCode warns that "Incrementing `have` every time a required character is added leads to overcounting" (https://neetcode.io/solutions/minimum-window-substring).

Both give O(n); the second is the form most interviewers expect, the first is the one that makes the "crucial" condition explicit.

<figure class="dg">
<svg viewBox="0 0 420 212" role="img" aria-label="Target AAB needs two A and one B. Adding A, A, B: the exact-match have goes 0, 1, 2 and is valid only after B. A naive count that adds 1 on every needed char reaches 2 after A, A and wrongly calls the window valid."><title>Target AAB needs two A and one B. Adding A, A, B: the exact-match have goes 0, 1, 2 and is valid only after B. A naive count that adds 1 on every needed char reaches 2 after A, A and wrongly calls the window valid.</title><desc>With duplicates in t, have must grow only when a count exactly reaches its need; counting every needed char says valid too early.</desc>
<text class="h" x="20" y="24">t = AAB: need A×2 and B×1, need = 2</text>
<text class="s m" x="50" y="56" text-anchor="middle">add</text>
<text class="s m" x="150" y="56" text-anchor="middle">counts</text>
<text class="s ok" x="280" y="56" text-anchor="middle">have</text>
<text class="s wa" x="370" y="56" text-anchor="middle">naive</text>
<path class="gr" d="M20,66 H410"/>
<path class="gr" d="M20,94 H410"/>
<path class="gr" d="M20,122 H410"/>
<path class="gr" d="M20,150 H410"/>
<rect class="bxw" x="334" y="98" width="72" height="22" rx="3"/>
<rect class="bxo" x="240" y="126" width="80" height="22" rx="3"/>
<text class="mono" x="50" y="84" text-anchor="middle">A</text>
<text class="mono s" x="150" y="84" text-anchor="middle">A:1</text>
<text class="s" x="280" y="84" text-anchor="middle">0</text>
<text class="s" x="370" y="84" text-anchor="middle">1</text>
<text class="mono" x="50" y="112" text-anchor="middle">A</text>
<text class="mono s" x="150" y="112" text-anchor="middle">A:2</text>
<text class="s" x="280" y="112" text-anchor="middle">1</text>
<text class="s" x="370" y="112" text-anchor="middle">2 = need!</text>
<text class="mono" x="50" y="140" text-anchor="middle">B</text>
<text class="mono s" x="150" y="140" text-anchor="middle">A:2 B:1</text>
<text class="s" x="280" y="140" text-anchor="middle">2 = need ✓</text>
<text class="s" x="370" y="140" text-anchor="middle">3</text>
<text class="s wa" x="210" y="176" text-anchor="middle">naive count says valid after A, A: no B yet</text>
<text class="s ok" x="210" y="198" text-anchor="middle">have += 1 only when count == need</text>
</svg>
<figcaption>With duplicates in t, have must grow only when a count exactly reaches its need; counting every needed char says valid too early.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 420 224" role="img" aria-label="ADOBECODEBANC with three windows. At r equal 5 the first valid window is ADOBEC at indexes 0 to 5, length 6. At r equal 10 it shrinks to CODEBA at 5 to 10, length 6. At r equal 12 it shrinks to BANC at 9 to 12, length 4, the answer."><title>ADOBECODEBANC with three windows. At r equal 5 the first valid window is ADOBEC at indexes 0 to 5, length 6. At r equal 10 it shrinks to CODEBA at 5 to 10, length 6. At r equal 12 it shrinks to BANC at 9 to 12, length 4, the answer.</title><desc>Three key moments on ADOBECODEBANC: each valid window shrinks from the left, and the shortest is BANC.</desc>
<text class="s m" x="42" y="24" text-anchor="middle">0</text>
<text class="s m" x="70" y="24" text-anchor="middle">1</text>
<text class="s m" x="98" y="24" text-anchor="middle">2</text>
<text class="s m" x="126" y="24" text-anchor="middle">3</text>
<text class="s m" x="154" y="24" text-anchor="middle">4</text>
<text class="s m" x="182" y="24" text-anchor="middle">5</text>
<text class="s m" x="210" y="24" text-anchor="middle">6</text>
<text class="s m" x="238" y="24" text-anchor="middle">7</text>
<text class="s m" x="266" y="24" text-anchor="middle">8</text>
<text class="s m" x="294" y="24" text-anchor="middle">9</text>
<text class="s m" x="322" y="24" text-anchor="middle">10</text>
<text class="s m" x="350" y="24" text-anchor="middle">11</text>
<text class="s m" x="378" y="24" text-anchor="middle">12</text>
<text class="s" x="28" y="58">r = 5: first valid ADOBEC, len 6</text>
<rect class="bx" x="196" y="64" width="28" height="28"/>
<rect class="bx" x="224" y="64" width="28" height="28"/>
<rect class="bx" x="252" y="64" width="28" height="28"/>
<rect class="bx" x="280" y="64" width="28" height="28"/>
<rect class="bx" x="308" y="64" width="28" height="28"/>
<rect class="bx" x="336" y="64" width="28" height="28"/>
<rect class="bx" x="364" y="64" width="28" height="28"/>
<rect class="bxa" x="28" y="64" width="28" height="28"/>
<rect class="bxa" x="56" y="64" width="28" height="28"/>
<rect class="bxa" x="84" y="64" width="28" height="28"/>
<rect class="bxa" x="112" y="64" width="28" height="28"/>
<rect class="bxa" x="140" y="64" width="28" height="28"/>
<rect class="bxa" x="168" y="64" width="28" height="28"/>
<text class="mono s" x="42.0" y="82.0" text-anchor="middle">A</text>
<text class="mono s" x="70.0" y="82.0" text-anchor="middle">D</text>
<text class="mono s" x="98.0" y="82.0" text-anchor="middle">O</text>
<text class="mono s" x="126.0" y="82.0" text-anchor="middle">B</text>
<text class="mono s" x="154.0" y="82.0" text-anchor="middle">E</text>
<text class="mono s" x="182.0" y="82.0" text-anchor="middle">C</text>
<text class="mono s" x="210.0" y="82.0" text-anchor="middle">O</text>
<text class="mono s" x="238.0" y="82.0" text-anchor="middle">D</text>
<text class="mono s" x="266.0" y="82.0" text-anchor="middle">E</text>
<text class="mono s" x="294.0" y="82.0" text-anchor="middle">B</text>
<text class="mono s" x="322.0" y="82.0" text-anchor="middle">A</text>
<text class="mono s" x="350.0" y="82.0" text-anchor="middle">N</text>
<text class="mono s" x="378.0" y="82.0" text-anchor="middle">C</text>
<text class="s" x="28" y="118">r = 10: shrink to CODEBA, len 6</text>
<rect class="bx" x="28" y="124" width="28" height="28"/>
<rect class="bx" x="56" y="124" width="28" height="28"/>
<rect class="bx" x="84" y="124" width="28" height="28"/>
<rect class="bx" x="112" y="124" width="28" height="28"/>
<rect class="bx" x="140" y="124" width="28" height="28"/>
<rect class="bx" x="336" y="124" width="28" height="28"/>
<rect class="bx" x="364" y="124" width="28" height="28"/>
<rect class="bxa" x="168" y="124" width="28" height="28"/>
<rect class="bxa" x="196" y="124" width="28" height="28"/>
<rect class="bxa" x="224" y="124" width="28" height="28"/>
<rect class="bxa" x="252" y="124" width="28" height="28"/>
<rect class="bxa" x="280" y="124" width="28" height="28"/>
<rect class="bxa" x="308" y="124" width="28" height="28"/>
<text class="mono s" x="42.0" y="142.0" text-anchor="middle">A</text>
<text class="mono s" x="70.0" y="142.0" text-anchor="middle">D</text>
<text class="mono s" x="98.0" y="142.0" text-anchor="middle">O</text>
<text class="mono s" x="126.0" y="142.0" text-anchor="middle">B</text>
<text class="mono s" x="154.0" y="142.0" text-anchor="middle">E</text>
<text class="mono s" x="182.0" y="142.0" text-anchor="middle">C</text>
<text class="mono s" x="210.0" y="142.0" text-anchor="middle">O</text>
<text class="mono s" x="238.0" y="142.0" text-anchor="middle">D</text>
<text class="mono s" x="266.0" y="142.0" text-anchor="middle">E</text>
<text class="mono s" x="294.0" y="142.0" text-anchor="middle">B</text>
<text class="mono s" x="322.0" y="142.0" text-anchor="middle">A</text>
<text class="mono s" x="350.0" y="142.0" text-anchor="middle">N</text>
<text class="mono s" x="378.0" y="142.0" text-anchor="middle">C</text>
<text class="s ok" x="28" y="178">r = 12: shrink to BANC, len 4 (best)</text>
<rect class="bx" x="28" y="184" width="28" height="28"/>
<rect class="bx" x="56" y="184" width="28" height="28"/>
<rect class="bx" x="84" y="184" width="28" height="28"/>
<rect class="bx" x="112" y="184" width="28" height="28"/>
<rect class="bx" x="140" y="184" width="28" height="28"/>
<rect class="bx" x="168" y="184" width="28" height="28"/>
<rect class="bx" x="196" y="184" width="28" height="28"/>
<rect class="bx" x="224" y="184" width="28" height="28"/>
<rect class="bx" x="252" y="184" width="28" height="28"/>
<rect class="bxo" x="280" y="184" width="28" height="28"/>
<rect class="bxo" x="308" y="184" width="28" height="28"/>
<rect class="bxo" x="336" y="184" width="28" height="28"/>
<rect class="bxo" x="364" y="184" width="28" height="28"/>
<text class="mono s" x="42.0" y="202.0" text-anchor="middle">A</text>
<text class="mono s" x="70.0" y="202.0" text-anchor="middle">D</text>
<text class="mono s" x="98.0" y="202.0" text-anchor="middle">O</text>
<text class="mono s" x="126.0" y="202.0" text-anchor="middle">B</text>
<text class="mono s" x="154.0" y="202.0" text-anchor="middle">E</text>
<text class="mono s" x="182.0" y="202.0" text-anchor="middle">C</text>
<text class="mono s" x="210.0" y="202.0" text-anchor="middle">O</text>
<text class="mono s" x="238.0" y="202.0" text-anchor="middle">D</text>
<text class="mono s" x="266.0" y="202.0" text-anchor="middle">E</text>
<text class="mono s" x="294.0" y="202.0" text-anchor="middle">B</text>
<text class="mono s" x="322.0" y="202.0" text-anchor="middle">A</text>
<text class="mono s" x="350.0" y="202.0" text-anchor="middle">N</text>
<text class="mono s" x="378.0" y="202.0" text-anchor="middle">C</text>
</svg>
<figcaption>Three key moments on ADOBECODEBANC: each valid window shrinks from the left, and the shortest is BANC.</figcaption>
</figure>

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

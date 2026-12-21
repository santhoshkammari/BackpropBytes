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

<figure class="dg">
<svg viewBox="0 0 420 240" role="img" aria-label="Hash map jumps on pwwkew. At r equal 2 the map says w was at 1, so l jumps from 0 to 2. At r equal 5 the map says w was at 2, so l jumps from 2 to 3 and the window is kew."><title>Hash map jumps on pwwkew. At r equal 2 the map says w was at 1, so l jumps from 0 to 2. At r equal 5 the map says w was at 2, so l jumps from 2 to 3 and the window is kew.</title><desc>The map keeps the last index of each character, so l jumps in one move to one past the old copy.</desc>
<defs><marker id="d228a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">r = 2, char w</text>
<rect class="bx" x="20" y="32" width="32" height="30"/>
<rect class="bx" x="52" y="32" width="32" height="30"/>
<rect class="bx" x="116" y="32" width="32" height="30"/>
<rect class="bx" x="148" y="32" width="32" height="30"/>
<rect class="bx" x="180" y="32" width="32" height="30"/>
<rect class="bxo" x="84" y="32" width="32" height="30"/>
<text class="mono" x="36.0" y="52.0" text-anchor="middle">p</text>
<text class="mono" x="68.0" y="52.0" text-anchor="middle">w</text>
<text class="mono" x="100.0" y="52.0" text-anchor="middle">w</text>
<text class="mono" x="132.0" y="52.0" text-anchor="middle">k</text>
<text class="mono" x="164.0" y="52.0" text-anchor="middle">e</text>
<text class="mono" x="196.0" y="52.0" text-anchor="middle">w</text>
<path class="la" d="M36,64 C36,84 100,84 100,66" marker-end="url(#d228a)"/>
<text class="s ac" x="20" y="104">l = max(1+1, 0) = 2</text>
<rect class="bx" x="250" y="32" width="150" height="62" rx="5"/>
<text class="s m" x="262" y="52">map:</text>
<text class="s" x="310" y="52">p → 0</text>
<text class="s" x="310" y="72">w → 1</text>
<text class="h" x="20" y="136">r = 5, char w</text>
<rect class="bx" x="20" y="146" width="32" height="30"/>
<rect class="bx" x="52" y="146" width="32" height="30"/>
<rect class="bx" x="84" y="146" width="32" height="30"/>
<rect class="bxo" x="116" y="146" width="32" height="30"/>
<rect class="bxo" x="148" y="146" width="32" height="30"/>
<rect class="bxo" x="180" y="146" width="32" height="30"/>
<text class="mono" x="36.0" y="166.0" text-anchor="middle">p</text>
<text class="mono" x="68.0" y="166.0" text-anchor="middle">w</text>
<text class="mono" x="100.0" y="166.0" text-anchor="middle">w</text>
<text class="mono" x="132.0" y="166.0" text-anchor="middle">k</text>
<text class="mono" x="164.0" y="166.0" text-anchor="middle">e</text>
<text class="mono" x="196.0" y="166.0" text-anchor="middle">w</text>
<path class="la" d="M100,178 C100,196 132,196 132,180" marker-end="url(#d228a)"/>
<text class="s ac" x="20" y="216">l = max(2+1, 2) = 3</text>
<rect class="bx" x="250" y="146" width="150" height="84" rx="5"/>
<text class="s m" x="262" y="164">map:</text>
<text class="s" x="310" y="164">p → 0</text>
<text class="s" x="310" y="182">w → 2</text>
<text class="s" x="310" y="200">k → 3</text>
<text class="s" x="310" y="218">e → 4</text>
</svg>
<figcaption>The map keeps the last index of each character, so l jumps in one move to one past the old copy.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 420 240" role="img" aria-label="Trace on pwwkew. At r equal 2 the second w drops p and w, leaving w. At r equal 5 the last w drops the w at index 2, leaving kew. The answer grows 1, 2, 2, 2, 3, 3."><title>Trace on pwwkew. At r equal 2 the second w drops p and w, leaving w. At r equal 5 the last w drops the w at index 2, leaving kew. The answer grows 1, 2, 2, 2, 3, 3.</title><desc>Each row is one step of r; cells marked dropped leave the window when a duplicate w arrives, and the answer ends at 3.</desc>
<text class="s m" x="30" y="22" text-anchor="middle">r</text>
<text class="s m" x="296" y="22">window</text>
<text class="s m" x="380" y="22" text-anchor="middle">ans</text>
<text class="s m" x="30" y="49" text-anchor="middle">0</text>
<rect class="bx" x="102" y="32" width="32" height="24"/>
<rect class="bx" x="134" y="32" width="32" height="24"/>
<rect class="bx" x="166" y="32" width="32" height="24"/>
<rect class="bx" x="198" y="32" width="32" height="24"/>
<rect class="bx" x="230" y="32" width="32" height="24"/>
<rect class="bxa" x="70" y="32" width="32" height="24"/>
<text class="mono s" x="86.0" y="48.0" text-anchor="middle">p</text>
<text class="mono s" x="118.0" y="48.0" text-anchor="middle">w</text>
<text class="mono s" x="150.0" y="48.0" text-anchor="middle">w</text>
<text class="mono s" x="182.0" y="48.0" text-anchor="middle">k</text>
<text class="mono s" x="214.0" y="48.0" text-anchor="middle">e</text>
<text class="mono s" x="246.0" y="48.0" text-anchor="middle">w</text>
<text class="mono" x="296" y="49">p</text>
<text x="380" y="49" text-anchor="middle">1</text>
<text class="s m" x="30" y="79" text-anchor="middle">1</text>
<rect class="bx" x="134" y="62" width="32" height="24"/>
<rect class="bx" x="166" y="62" width="32" height="24"/>
<rect class="bx" x="198" y="62" width="32" height="24"/>
<rect class="bx" x="230" y="62" width="32" height="24"/>
<rect class="bxa" x="70" y="62" width="32" height="24"/>
<rect class="bxa" x="102" y="62" width="32" height="24"/>
<text class="mono s" x="86.0" y="78.0" text-anchor="middle">p</text>
<text class="mono s" x="118.0" y="78.0" text-anchor="middle">w</text>
<text class="mono s" x="150.0" y="78.0" text-anchor="middle">w</text>
<text class="mono s" x="182.0" y="78.0" text-anchor="middle">k</text>
<text class="mono s" x="214.0" y="78.0" text-anchor="middle">e</text>
<text class="mono s" x="246.0" y="78.0" text-anchor="middle">w</text>
<text class="mono" x="296" y="79">pw</text>
<text x="380" y="79" text-anchor="middle">2</text>
<text class="s m" x="30" y="109" text-anchor="middle">2</text>
<rect class="bx" x="166" y="92" width="32" height="24"/>
<rect class="bx" x="198" y="92" width="32" height="24"/>
<rect class="bx" x="230" y="92" width="32" height="24"/>
<rect class="bxw dash" x="70" y="92" width="32" height="24"/>
<rect class="bxw dash" x="102" y="92" width="32" height="24"/>
<rect class="bxa" x="134" y="92" width="32" height="24"/>
<text class="mono s" x="86.0" y="108.0" text-anchor="middle">p</text>
<text class="mono s" x="118.0" y="108.0" text-anchor="middle">w</text>
<text class="mono s" x="150.0" y="108.0" text-anchor="middle">w</text>
<text class="mono s" x="182.0" y="108.0" text-anchor="middle">k</text>
<text class="mono s" x="214.0" y="108.0" text-anchor="middle">e</text>
<text class="mono s" x="246.0" y="108.0" text-anchor="middle">w</text>
<text class="mono" x="296" y="109">w</text>
<text x="380" y="109" text-anchor="middle">2</text>
<text class="s m" x="30" y="139" text-anchor="middle">3</text>
<rect class="bx" x="70" y="122" width="32" height="24"/>
<rect class="bx" x="102" y="122" width="32" height="24"/>
<rect class="bx" x="198" y="122" width="32" height="24"/>
<rect class="bx" x="230" y="122" width="32" height="24"/>
<rect class="bxa" x="134" y="122" width="32" height="24"/>
<rect class="bxa" x="166" y="122" width="32" height="24"/>
<text class="mono s" x="86.0" y="138.0" text-anchor="middle">p</text>
<text class="mono s" x="118.0" y="138.0" text-anchor="middle">w</text>
<text class="mono s" x="150.0" y="138.0" text-anchor="middle">w</text>
<text class="mono s" x="182.0" y="138.0" text-anchor="middle">k</text>
<text class="mono s" x="214.0" y="138.0" text-anchor="middle">e</text>
<text class="mono s" x="246.0" y="138.0" text-anchor="middle">w</text>
<text class="mono" x="296" y="139">wk</text>
<text x="380" y="139" text-anchor="middle">2</text>
<text class="s m" x="30" y="169" text-anchor="middle">4</text>
<rect class="bx" x="70" y="152" width="32" height="24"/>
<rect class="bx" x="102" y="152" width="32" height="24"/>
<rect class="bx" x="230" y="152" width="32" height="24"/>
<rect class="bxa" x="134" y="152" width="32" height="24"/>
<rect class="bxa" x="166" y="152" width="32" height="24"/>
<rect class="bxa" x="198" y="152" width="32" height="24"/>
<text class="mono s" x="86.0" y="168.0" text-anchor="middle">p</text>
<text class="mono s" x="118.0" y="168.0" text-anchor="middle">w</text>
<text class="mono s" x="150.0" y="168.0" text-anchor="middle">w</text>
<text class="mono s" x="182.0" y="168.0" text-anchor="middle">k</text>
<text class="mono s" x="214.0" y="168.0" text-anchor="middle">e</text>
<text class="mono s" x="246.0" y="168.0" text-anchor="middle">w</text>
<text class="mono" x="296" y="169">wke</text>
<text class="ok" x="380" y="169" text-anchor="middle">3</text>
<text class="s m" x="30" y="199" text-anchor="middle">5</text>
<rect class="bx" x="70" y="182" width="32" height="24"/>
<rect class="bx" x="102" y="182" width="32" height="24"/>
<rect class="bxw dash" x="134" y="182" width="32" height="24"/>
<rect class="bxa" x="166" y="182" width="32" height="24"/>
<rect class="bxa" x="198" y="182" width="32" height="24"/>
<rect class="bxa" x="230" y="182" width="32" height="24"/>
<text class="mono s" x="86.0" y="198.0" text-anchor="middle">p</text>
<text class="mono s" x="118.0" y="198.0" text-anchor="middle">w</text>
<text class="mono s" x="150.0" y="198.0" text-anchor="middle">w</text>
<text class="mono s" x="182.0" y="198.0" text-anchor="middle">k</text>
<text class="mono s" x="214.0" y="198.0" text-anchor="middle">e</text>
<text class="mono s" x="246.0" y="198.0" text-anchor="middle">w</text>
<text class="mono" x="296" y="199">kew</text>
<text x="380" y="199" text-anchor="middle">3</text>
<rect class="bxw dash" x="70" y="218" width="12" height="12"/>
<text class="s" x="88" y="229">dropped</text>
<rect class="bxa" x="180" y="218" width="12" height="12"/>
<text class="s" x="198" y="229">window</text>
</svg>
<figcaption>Each row is one step of r; cells marked dropped leave the window when a duplicate w arrives, and the answer ends at 3.</figcaption>
</figure>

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

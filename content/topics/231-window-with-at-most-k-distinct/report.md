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

<figure class="dg">
<svg viewBox="0 0 420 184" role="img" aria-label="On eceba with k equal 2 at r equal 3, after dropping e and c. If the zero-count key is deleted, the map holds e and b, two keys, valid. If c with count 0 stays, the map has three keys and looks invalid."><title>On eceba with k equal 2 at r equal 3, after dropping e and c. If the zero-count key is deleted, the map holds e and b, two keys, valid. If c with count 0 stays, the map has three keys and looks invalid.</title><desc>len(map) counts keys, so a key left at count 0 still counts as a distinct character.</desc>
<text class="h" x="20" y="22">eceba, k = 2, r = 3: drop e, then c</text>
<rect class="bxo" x="20" y="36" width="180" height="110" rx="6"/>
<text class="s ok" x="110" y="58" text-anchor="middle">delete at 0</text>
<text class="mono" x="110" y="84" text-anchor="middle">e : 1</text>
<text class="mono" x="110" y="108" text-anchor="middle">b : 1</text>
<rect class="bxw" x="220" y="36" width="180" height="110" rx="6"/>
<text class="s wa" x="310" y="58" text-anchor="middle">keep the 0</text>
<text class="mono" x="310" y="82" text-anchor="middle">e : 1</text>
<text class="mono wa" x="310" y="104" text-anchor="middle">c : 0</text>
<text class="mono" x="310" y="126" text-anchor="middle">b : 1</text>
<text class="s ok" x="110" y="170" text-anchor="middle">2 keys: valid</text>
<text class="s wa" x="310" y="170" text-anchor="middle">3 keys: looks invalid</text>
</svg>
<figcaption>len(map) counts keys, so a key left at count 0 still counts as a distinct character.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 430 242" role="img" aria-label="Both forms on eceba with k equal 2. Form A shrinks with while, so windows are e, ec, ece, eb, ba with sizes 1, 2, 3, 2, 2 and the answer is the max seen, 3. Form B shrinks one step with if, so windows are e, ec, ece, ceb, eba with sizes 1, 2, 3, 3, 3; the last two hold 3 distinct characters, and the answer is 5 minus 2 equals 3."><title>Both forms on eceba with k equal 2. Form A shrinks with while, so windows are e, ec, ece, eb, ba with sizes 1, 2, 3, 2, 2 and the answer is the max seen, 3. Form B shrinks one step with if, so windows are e, ec, ece, ceb, eba with sizes 1, 2, 3, 3, 3; the last two hold 3 distinct characters, and the answer is 5 minus 2 equals 3.</title><desc>Form A keeps every window valid and tracks the max; form B never lets the window shrink, so its last windows can be invalid but its size is the answer.</desc>
<text class="s ac" x="135" y="24" text-anchor="middle">A: while shrink</text>
<text class="s ac" x="335" y="24" text-anchor="middle">B: if shrink</text>
<text class="s m" x="20" y="55">r=0</text>
<rect class="bx" x="90" y="38" width="30" height="24"/>
<rect class="bx" x="120" y="38" width="30" height="24"/>
<rect class="bx" x="150" y="38" width="30" height="24"/>
<rect class="bx" x="180" y="38" width="30" height="24"/>
<rect class="bxa" x="60" y="38" width="30" height="24"/>
<text class="mono s" x="75.0" y="54.0" text-anchor="middle">e</text>
<text class="mono s" x="105.0" y="54.0" text-anchor="middle">c</text>
<text class="mono s" x="135.0" y="54.0" text-anchor="middle">e</text>
<text class="mono s" x="165.0" y="54.0" text-anchor="middle">b</text>
<text class="mono s" x="195.0" y="54.0" text-anchor="middle">a</text>
<rect class="bx" x="290" y="38" width="30" height="24"/>
<rect class="bx" x="320" y="38" width="30" height="24"/>
<rect class="bx" x="350" y="38" width="30" height="24"/>
<rect class="bx" x="380" y="38" width="30" height="24"/>
<rect class="bxa" x="260" y="38" width="30" height="24"/>
<text class="mono s" x="275.0" y="54.0" text-anchor="middle">e</text>
<text class="mono s" x="305.0" y="54.0" text-anchor="middle">c</text>
<text class="mono s" x="335.0" y="54.0" text-anchor="middle">e</text>
<text class="mono s" x="365.0" y="54.0" text-anchor="middle">b</text>
<text class="mono s" x="395.0" y="54.0" text-anchor="middle">a</text>
<text class="s m" x="20" y="85">r=1</text>
<rect class="bx" x="120" y="68" width="30" height="24"/>
<rect class="bx" x="150" y="68" width="30" height="24"/>
<rect class="bx" x="180" y="68" width="30" height="24"/>
<rect class="bxa" x="60" y="68" width="30" height="24"/>
<rect class="bxa" x="90" y="68" width="30" height="24"/>
<text class="mono s" x="75.0" y="84.0" text-anchor="middle">e</text>
<text class="mono s" x="105.0" y="84.0" text-anchor="middle">c</text>
<text class="mono s" x="135.0" y="84.0" text-anchor="middle">e</text>
<text class="mono s" x="165.0" y="84.0" text-anchor="middle">b</text>
<text class="mono s" x="195.0" y="84.0" text-anchor="middle">a</text>
<rect class="bx" x="320" y="68" width="30" height="24"/>
<rect class="bx" x="350" y="68" width="30" height="24"/>
<rect class="bx" x="380" y="68" width="30" height="24"/>
<rect class="bxa" x="260" y="68" width="30" height="24"/>
<rect class="bxa" x="290" y="68" width="30" height="24"/>
<text class="mono s" x="275.0" y="84.0" text-anchor="middle">e</text>
<text class="mono s" x="305.0" y="84.0" text-anchor="middle">c</text>
<text class="mono s" x="335.0" y="84.0" text-anchor="middle">e</text>
<text class="mono s" x="365.0" y="84.0" text-anchor="middle">b</text>
<text class="mono s" x="395.0" y="84.0" text-anchor="middle">a</text>
<text class="s m" x="20" y="115">r=2</text>
<rect class="bx" x="150" y="98" width="30" height="24"/>
<rect class="bx" x="180" y="98" width="30" height="24"/>
<rect class="bxa" x="60" y="98" width="30" height="24"/>
<rect class="bxa" x="90" y="98" width="30" height="24"/>
<rect class="bxa" x="120" y="98" width="30" height="24"/>
<text class="mono s" x="75.0" y="114.0" text-anchor="middle">e</text>
<text class="mono s" x="105.0" y="114.0" text-anchor="middle">c</text>
<text class="mono s" x="135.0" y="114.0" text-anchor="middle">e</text>
<text class="mono s" x="165.0" y="114.0" text-anchor="middle">b</text>
<text class="mono s" x="195.0" y="114.0" text-anchor="middle">a</text>
<rect class="bx" x="350" y="98" width="30" height="24"/>
<rect class="bx" x="380" y="98" width="30" height="24"/>
<rect class="bxa" x="260" y="98" width="30" height="24"/>
<rect class="bxa" x="290" y="98" width="30" height="24"/>
<rect class="bxa" x="320" y="98" width="30" height="24"/>
<text class="mono s" x="275.0" y="114.0" text-anchor="middle">e</text>
<text class="mono s" x="305.0" y="114.0" text-anchor="middle">c</text>
<text class="mono s" x="335.0" y="114.0" text-anchor="middle">e</text>
<text class="mono s" x="365.0" y="114.0" text-anchor="middle">b</text>
<text class="mono s" x="395.0" y="114.0" text-anchor="middle">a</text>
<text class="s m" x="20" y="145">r=3</text>
<rect class="bx" x="60" y="128" width="30" height="24"/>
<rect class="bx" x="90" y="128" width="30" height="24"/>
<rect class="bx" x="180" y="128" width="30" height="24"/>
<rect class="bxa" x="120" y="128" width="30" height="24"/>
<rect class="bxa" x="150" y="128" width="30" height="24"/>
<text class="mono s" x="75.0" y="144.0" text-anchor="middle">e</text>
<text class="mono s" x="105.0" y="144.0" text-anchor="middle">c</text>
<text class="mono s" x="135.0" y="144.0" text-anchor="middle">e</text>
<text class="mono s" x="165.0" y="144.0" text-anchor="middle">b</text>
<text class="mono s" x="195.0" y="144.0" text-anchor="middle">a</text>
<rect class="bx" x="260" y="128" width="30" height="24"/>
<rect class="bx" x="380" y="128" width="30" height="24"/>
<rect class="bxw dash" x="290" y="128" width="30" height="24"/>
<rect class="bxw dash" x="320" y="128" width="30" height="24"/>
<rect class="bxw dash" x="350" y="128" width="30" height="24"/>
<text class="mono s" x="275.0" y="144.0" text-anchor="middle">e</text>
<text class="mono s" x="305.0" y="144.0" text-anchor="middle">c</text>
<text class="mono s" x="335.0" y="144.0" text-anchor="middle">e</text>
<text class="mono s" x="365.0" y="144.0" text-anchor="middle">b</text>
<text class="mono s" x="395.0" y="144.0" text-anchor="middle">a</text>
<text class="s m" x="20" y="175">r=4</text>
<rect class="bx" x="60" y="158" width="30" height="24"/>
<rect class="bx" x="90" y="158" width="30" height="24"/>
<rect class="bx" x="120" y="158" width="30" height="24"/>
<rect class="bxa" x="150" y="158" width="30" height="24"/>
<rect class="bxa" x="180" y="158" width="30" height="24"/>
<text class="mono s" x="75.0" y="174.0" text-anchor="middle">e</text>
<text class="mono s" x="105.0" y="174.0" text-anchor="middle">c</text>
<text class="mono s" x="135.0" y="174.0" text-anchor="middle">e</text>
<text class="mono s" x="165.0" y="174.0" text-anchor="middle">b</text>
<text class="mono s" x="195.0" y="174.0" text-anchor="middle">a</text>
<rect class="bx" x="260" y="158" width="30" height="24"/>
<rect class="bx" x="290" y="158" width="30" height="24"/>
<rect class="bxw dash" x="320" y="158" width="30" height="24"/>
<rect class="bxw dash" x="350" y="158" width="30" height="24"/>
<rect class="bxw dash" x="380" y="158" width="30" height="24"/>
<text class="mono s" x="275.0" y="174.0" text-anchor="middle">e</text>
<text class="mono s" x="305.0" y="174.0" text-anchor="middle">c</text>
<text class="mono s" x="335.0" y="174.0" text-anchor="middle">e</text>
<text class="mono s" x="365.0" y="174.0" text-anchor="middle">b</text>
<text class="mono s" x="395.0" y="174.0" text-anchor="middle">a</text>
<text class="s ok" x="135" y="208" text-anchor="middle">best = max seen = 3</text>
<text class="s ok" x="335" y="208" text-anchor="middle">5 − l = 5 − 2 = 3</text>
<text class="s m" x="135" y="230" text-anchor="middle">size 1,2,3,2,2</text>
<text class="s m" x="335" y="230" text-anchor="middle">size 1,2,3,3,3</text>
</svg>
<figcaption>Form A keeps every window valid and tracks the max; form B never lets the window shrink, so its last windows can be invalid but its size is the answer.</figcaption>
</figure>

## Complexity

Time **O(n)** — both forms scan each character at most twice (once entering, once exiting the window) and every map operation is O(1) (AlgoMonster: https://algo.monster/liteproblems/340; NeetCode: https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters; AlgoMap: https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters). Space: formulation A is **O(k+1)** (window ≤ k distinct, NeetCode/AlgoMap: https://neetcode.io/solutions/longest-substring-with-at-most-k-distinct-characters / https://algomap.io/question-bank/longest-substring-with-at-most-k-distinct-characters); formulation B is **O(min(n, σ))** where `σ` is the alphabet size, because the single-shrink window "can stay invalid for several steps and hold more than `k + 1` distinct characters" — for `s = "aaabc"` and `k = 1`, "the final window 'abc' holds 3 distinct characters, which is k + 2" (AlgoMonster: https://algo.monster/liteproblems/340). For a fixed alphabet (26 letters) both are O(1) in practice.

<figure class="dg">
<svg viewBox="0 0 420 240" role="img" aria-label="Form B on aaabc with k equal 1. Windows are a, aa, aaa, aab, abc. The last two hold 2 and 3 distinct characters, so the final window abc holds k plus 2 distinct characters."><title>Form B on aaabc with k equal 1. Windows are a, aa, aaa, aab, abc. The last two hold 2 and 3 distinct characters, so the final window abc holds k plus 2 distinct characters.</title><desc>With the single-step if, the window can stay invalid and hold more than k+1 distinct characters, so its map is not bounded by k.</desc>
<text class="h" x="20" y="22">Form B on aaabc, k = 1</text>
<text class="s m" x="300" y="44" text-anchor="middle">distinct</text>
<text class="s m" x="20" y="71">r=0</text>
<rect class="bx" x="102" y="54" width="32" height="24"/>
<rect class="bx" x="134" y="54" width="32" height="24"/>
<rect class="bx" x="166" y="54" width="32" height="24"/>
<rect class="bx" x="198" y="54" width="32" height="24"/>
<rect class="bxa" x="70" y="54" width="32" height="24"/>
<text class="mono s" x="86.0" y="70.0" text-anchor="middle">a</text>
<text class="mono s" x="118.0" y="70.0" text-anchor="middle">a</text>
<text class="mono s" x="150.0" y="70.0" text-anchor="middle">a</text>
<text class="mono s" x="182.0" y="70.0" text-anchor="middle">b</text>
<text class="mono s" x="214.0" y="70.0" text-anchor="middle">c</text>
<text x="300" y="71" text-anchor="middle">1</text>
<text class="s m" x="20" y="101">r=1</text>
<rect class="bx" x="134" y="84" width="32" height="24"/>
<rect class="bx" x="166" y="84" width="32" height="24"/>
<rect class="bx" x="198" y="84" width="32" height="24"/>
<rect class="bxa" x="70" y="84" width="32" height="24"/>
<rect class="bxa" x="102" y="84" width="32" height="24"/>
<text class="mono s" x="86.0" y="100.0" text-anchor="middle">a</text>
<text class="mono s" x="118.0" y="100.0" text-anchor="middle">a</text>
<text class="mono s" x="150.0" y="100.0" text-anchor="middle">a</text>
<text class="mono s" x="182.0" y="100.0" text-anchor="middle">b</text>
<text class="mono s" x="214.0" y="100.0" text-anchor="middle">c</text>
<text x="300" y="101" text-anchor="middle">1</text>
<text class="s m" x="20" y="131">r=2</text>
<rect class="bx" x="166" y="114" width="32" height="24"/>
<rect class="bx" x="198" y="114" width="32" height="24"/>
<rect class="bxa" x="70" y="114" width="32" height="24"/>
<rect class="bxa" x="102" y="114" width="32" height="24"/>
<rect class="bxa" x="134" y="114" width="32" height="24"/>
<text class="mono s" x="86.0" y="130.0" text-anchor="middle">a</text>
<text class="mono s" x="118.0" y="130.0" text-anchor="middle">a</text>
<text class="mono s" x="150.0" y="130.0" text-anchor="middle">a</text>
<text class="mono s" x="182.0" y="130.0" text-anchor="middle">b</text>
<text class="mono s" x="214.0" y="130.0" text-anchor="middle">c</text>
<text x="300" y="131" text-anchor="middle">1</text>
<text class="s m" x="20" y="161">r=3</text>
<rect class="bx" x="70" y="144" width="32" height="24"/>
<rect class="bx" x="198" y="144" width="32" height="24"/>
<rect class="bxw dash" x="102" y="144" width="32" height="24"/>
<rect class="bxw dash" x="134" y="144" width="32" height="24"/>
<rect class="bxw dash" x="166" y="144" width="32" height="24"/>
<text class="mono s" x="86.0" y="160.0" text-anchor="middle">a</text>
<text class="mono s" x="118.0" y="160.0" text-anchor="middle">a</text>
<text class="mono s" x="150.0" y="160.0" text-anchor="middle">a</text>
<text class="mono s" x="182.0" y="160.0" text-anchor="middle">b</text>
<text class="mono s" x="214.0" y="160.0" text-anchor="middle">c</text>
<text class="wa" x="300" y="161" text-anchor="middle">2</text>
<text class="s m" x="20" y="191">r=4</text>
<rect class="bx" x="70" y="174" width="32" height="24"/>
<rect class="bx" x="102" y="174" width="32" height="24"/>
<rect class="bxw dash" x="134" y="174" width="32" height="24"/>
<rect class="bxw dash" x="166" y="174" width="32" height="24"/>
<rect class="bxw dash" x="198" y="174" width="32" height="24"/>
<text class="mono s" x="86.0" y="190.0" text-anchor="middle">a</text>
<text class="mono s" x="118.0" y="190.0" text-anchor="middle">a</text>
<text class="mono s" x="150.0" y="190.0" text-anchor="middle">a</text>
<text class="mono s" x="182.0" y="190.0" text-anchor="middle">b</text>
<text class="mono s" x="214.0" y="190.0" text-anchor="middle">c</text>
<text class="wa" x="300" y="191" text-anchor="middle">3</text>
<text class="s wa" x="210" y="226" text-anchor="middle">final window abc: 3 = k + 2 distinct</text>
</svg>
<figcaption>With the single-step if, the window can stay invalid and hold more than k+1 distinct characters, so its map is not bounded by k.</figcaption>
</figure>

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

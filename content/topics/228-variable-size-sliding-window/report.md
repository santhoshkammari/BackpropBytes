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

<figure class="dg">
<svg viewBox="0 0 420 246" role="img" aria-label="String abba at r equal 3. The old a is at index 0, so last index plus 1 is 1, but left is already 2. With max, left stays 2 and the window ba is valid. Without max, left goes back to 1 and the window bba repeats b."><title>String abba at r equal 3. The old a is at index 0, so last index plus 1 is 1, but left is already 2. With max, left stays 2 and the window ba is valid. Without max, left goes back to 1 and the window bba repeats b.</title><desc>On abba the old a lies left of the window; without max the left pointer moves back and the window holds b twice.</desc>
<text class="h" x="20" y="22">At r = 3 (char a), left = 2</text>
<rect class="bx" x="40" y="36" width="40" height="32"/>
<rect class="bx" x="80" y="36" width="40" height="32"/>
<rect class="bx" x="120" y="36" width="40" height="32"/>
<rect class="bxa" x="160" y="36" width="40" height="32"/>
<text class="mono" x="60.0" y="57.0" text-anchor="middle">a</text>
<text class="mono" x="100.0" y="57.0" text-anchor="middle">b</text>
<text class="mono" x="140.0" y="57.0" text-anchor="middle">b</text>
<text class="mono" x="180.0" y="57.0" text-anchor="middle">a</text>
<text class="s m" x="60" y="86" text-anchor="middle">last a</text>
<text class="s ac" x="140" y="86" text-anchor="middle">left</text>
<text class="s ac" x="180" y="86" text-anchor="middle">r</text>
<text class="s" x="230" y="50">old a at 0, so 0 + 1 = 1</text>
<text class="s" x="230" y="68">but left is already 2</text>
<text class="ok" x="20" y="118">left = max(1, 2) = 2</text>
<rect class="bx" x="40" y="128" width="40" height="32"/>
<rect class="bx" x="80" y="128" width="40" height="32"/>
<rect class="bxo" x="120" y="128" width="40" height="32"/>
<rect class="bxo" x="160" y="128" width="40" height="32"/>
<text class="mono" x="60.0" y="149.0" text-anchor="middle">a</text>
<text class="mono" x="100.0" y="149.0" text-anchor="middle">b</text>
<text class="mono" x="140.0" y="149.0" text-anchor="middle">b</text>
<text class="mono" x="180.0" y="149.0" text-anchor="middle">a</text>
<text class="s ok" x="230" y="148">ba: size 2, valid</text>
<text class="wa" x="20" y="192">left = 1 (no max)</text>
<rect class="bx" x="40" y="202" width="40" height="32"/>
<rect class="bxw" x="80" y="202" width="40" height="32"/>
<rect class="bxw" x="120" y="202" width="40" height="32"/>
<rect class="bxw" x="160" y="202" width="40" height="32"/>
<text class="mono" x="60.0" y="223.0" text-anchor="middle">a</text>
<text class="mono" x="100.0" y="223.0" text-anchor="middle">b</text>
<text class="mono" x="140.0" y="223.0" text-anchor="middle">b</text>
<text class="mono" x="180.0" y="223.0" text-anchor="middle">a</text>
<text class="s wa" x="230" y="222">bba: b twice, wrong</text>
</svg>
<figcaption>On abba the old a lies left of the window; without max the left pointer moves back and the window holds b twice.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 420 226" role="img" aria-label="String abcabcbb at r equal 6. The window abc spans indexes 3 to 5 and the new b repeats the b at index 4. The hash map moves left from 3 to 5 in one jump; the set removes a, then b, in two steps. Both end with window cb at indexes 5 and 6."><title>String abcabcbb at r equal 6. The window abc spans indexes 3 to 5 and the new b repeats the b at index 4. The hash map moves left from 3 to 5 in one jump; the set removes a, then b, in two steps. Both end with window cb at indexes 5 and 6.</title><desc>At the duplicate b, the map form jumps left straight to 5, while the set form drops one character at a time; both reach the same window.</desc>
<defs><marker id="d227c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d227d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">r = 6: new b, old b at index 4</text>
<rect class="bx" x="20" y="34" width="32" height="32"/>
<rect class="bx" x="52" y="34" width="32" height="32"/>
<rect class="bx" x="84" y="34" width="32" height="32"/>
<rect class="bx" x="244" y="34" width="32" height="32"/>
<rect class="bxa" x="116" y="34" width="32" height="32"/>
<rect class="bxa" x="148" y="34" width="32" height="32"/>
<rect class="bxa" x="180" y="34" width="32" height="32"/>
<rect class="bxw" x="212" y="34" width="32" height="32"/>
<text class="mono" x="36.0" y="55.0" text-anchor="middle">a</text>
<text class="mono" x="68.0" y="55.0" text-anchor="middle">b</text>
<text class="mono" x="100.0" y="55.0" text-anchor="middle">c</text>
<text class="mono" x="132.0" y="55.0" text-anchor="middle">a</text>
<text class="mono" x="164.0" y="55.0" text-anchor="middle">b</text>
<text class="mono" x="196.0" y="55.0" text-anchor="middle">c</text>
<text class="mono" x="228.0" y="55.0" text-anchor="middle">b</text>
<text class="mono" x="260.0" y="55.0" text-anchor="middle">b</text>
<text class="s m" x="36" y="82" text-anchor="middle">0</text>
<text class="s m" x="68" y="82" text-anchor="middle">1</text>
<text class="s m" x="100" y="82" text-anchor="middle">2</text>
<text class="s m" x="132" y="82" text-anchor="middle">3</text>
<text class="s m" x="164" y="82" text-anchor="middle">4</text>
<text class="s m" x="196" y="82" text-anchor="middle">5</text>
<text class="s m" x="228" y="82" text-anchor="middle">6</text>
<text class="s m" x="260" y="82" text-anchor="middle">7</text>
<circle class="fa" cx="132" cy="94" r="3"/>
<circle class="fm" cx="132" cy="132" r="3"/>
<path class="la" d="M132,96 C132,118 196,118 196,98" marker-end="url(#d227c)"/>
<text class="s ac" x="290" y="112">map: 1 jump</text>
<path class="ln" d="M132,134 C132,152 164,152 164,136" marker-end="url(#d227d)"/>
<path class="ln" d="M164,134 C164,152 196,152 196,136" marker-end="url(#d227d)"/>
<text class="s wa" x="148" y="168" text-anchor="middle">−a</text>
<text class="s wa" x="180" y="168" text-anchor="middle">−b</text>
<text class="s" x="290" y="150">set: 2 steps</text>
<rect class="bx" x="20" y="180" width="32" height="32"/>
<rect class="bx" x="52" y="180" width="32" height="32"/>
<rect class="bx" x="84" y="180" width="32" height="32"/>
<rect class="bx" x="116" y="180" width="32" height="32"/>
<rect class="bx" x="148" y="180" width="32" height="32"/>
<rect class="bx" x="244" y="180" width="32" height="32"/>
<rect class="bxo" x="180" y="180" width="32" height="32"/>
<rect class="bxo" x="212" y="180" width="32" height="32"/>
<text class="mono" x="36.0" y="201.0" text-anchor="middle">a</text>
<text class="mono" x="68.0" y="201.0" text-anchor="middle">b</text>
<text class="mono" x="100.0" y="201.0" text-anchor="middle">c</text>
<text class="mono" x="132.0" y="201.0" text-anchor="middle">a</text>
<text class="mono" x="164.0" y="201.0" text-anchor="middle">b</text>
<text class="mono" x="196.0" y="201.0" text-anchor="middle">c</text>
<text class="mono" x="228.0" y="201.0" text-anchor="middle">b</text>
<text class="mono" x="260.0" y="201.0" text-anchor="middle">b</text>
<text class="s ok" x="290" y="201">both: left = 5</text>
</svg>
<figcaption>At the duplicate b, the map form jumps left straight to 5, while the set form drops one character at a time; both reach the same window.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 420 246" role="img" aria-label="Window over abcabcbb for each right index 0 to 7. Left index is 0, 0, 0, 1, 2, 3, 5, 7. Lengths are 1, 2, 3, 3, 3, 3, 2, 1 and the max is 3, first reached at r equal 2."><title>Window over abcabcbb for each right index 0 to 7. Left index is 0, 0, 0, 1, 2, 3, 5, 7. Lengths are 1, 2, 3, 3, 3, 3, 2, 1 and the max is 3, first reached at r equal 2.</title><desc>The highlighted cells are the window at each step: it grows to 3, slides at size 3, then shrinks at the last two b characters; the max stays 3.</desc>
<text class="s m" x="30" y="22" text-anchor="middle">r</text>
<text class="s m" x="340" y="22" text-anchor="middle">len</text>
<text class="s m" x="385" y="22" text-anchor="middle">max</text>
<text class="s m" x="85" y="22" text-anchor="middle">0</text>
<text class="s m" x="115" y="22" text-anchor="middle">1</text>
<text class="s m" x="145" y="22" text-anchor="middle">2</text>
<text class="s m" x="175" y="22" text-anchor="middle">3</text>
<text class="s m" x="205" y="22" text-anchor="middle">4</text>
<text class="s m" x="235" y="22" text-anchor="middle">5</text>
<text class="s m" x="265" y="22" text-anchor="middle">6</text>
<text class="s m" x="295" y="22" text-anchor="middle">7</text>
<text class="s m" x="30" y="47" text-anchor="middle">0</text>
<rect class="bx" x="100" y="32" width="30" height="22"/>
<rect class="bx" x="130" y="32" width="30" height="22"/>
<rect class="bx" x="160" y="32" width="30" height="22"/>
<rect class="bx" x="190" y="32" width="30" height="22"/>
<rect class="bx" x="220" y="32" width="30" height="22"/>
<rect class="bx" x="250" y="32" width="30" height="22"/>
<rect class="bx" x="280" y="32" width="30" height="22"/>
<rect class="bxa" x="70" y="32" width="30" height="22"/>
<text class="mono s" x="85.0" y="47.0" text-anchor="middle">a</text>
<text class="mono s" x="115.0" y="47.0" text-anchor="middle">b</text>
<text class="mono s" x="145.0" y="47.0" text-anchor="middle">c</text>
<text class="mono s" x="175.0" y="47.0" text-anchor="middle">a</text>
<text class="mono s" x="205.0" y="47.0" text-anchor="middle">b</text>
<text class="mono s" x="235.0" y="47.0" text-anchor="middle">c</text>
<text class="mono s" x="265.0" y="47.0" text-anchor="middle">b</text>
<text class="mono s" x="295.0" y="47.0" text-anchor="middle">b</text>
<text x="340" y="48" text-anchor="middle">1</text>
<text x="385" y="48" text-anchor="middle">1</text>
<text class="s m" x="30" y="73" text-anchor="middle">1</text>
<rect class="bx" x="130" y="58" width="30" height="22"/>
<rect class="bx" x="160" y="58" width="30" height="22"/>
<rect class="bx" x="190" y="58" width="30" height="22"/>
<rect class="bx" x="220" y="58" width="30" height="22"/>
<rect class="bx" x="250" y="58" width="30" height="22"/>
<rect class="bx" x="280" y="58" width="30" height="22"/>
<rect class="bxa" x="70" y="58" width="30" height="22"/>
<rect class="bxa" x="100" y="58" width="30" height="22"/>
<text class="mono s" x="85.0" y="73.0" text-anchor="middle">a</text>
<text class="mono s" x="115.0" y="73.0" text-anchor="middle">b</text>
<text class="mono s" x="145.0" y="73.0" text-anchor="middle">c</text>
<text class="mono s" x="175.0" y="73.0" text-anchor="middle">a</text>
<text class="mono s" x="205.0" y="73.0" text-anchor="middle">b</text>
<text class="mono s" x="235.0" y="73.0" text-anchor="middle">c</text>
<text class="mono s" x="265.0" y="73.0" text-anchor="middle">b</text>
<text class="mono s" x="295.0" y="73.0" text-anchor="middle">b</text>
<text x="340" y="74" text-anchor="middle">2</text>
<text x="385" y="74" text-anchor="middle">2</text>
<text class="s m" x="30" y="99" text-anchor="middle">2</text>
<rect class="bx" x="160" y="84" width="30" height="22"/>
<rect class="bx" x="190" y="84" width="30" height="22"/>
<rect class="bx" x="220" y="84" width="30" height="22"/>
<rect class="bx" x="250" y="84" width="30" height="22"/>
<rect class="bx" x="280" y="84" width="30" height="22"/>
<rect class="bxa" x="70" y="84" width="30" height="22"/>
<rect class="bxa" x="100" y="84" width="30" height="22"/>
<rect class="bxa" x="130" y="84" width="30" height="22"/>
<text class="mono s" x="85.0" y="99.0" text-anchor="middle">a</text>
<text class="mono s" x="115.0" y="99.0" text-anchor="middle">b</text>
<text class="mono s" x="145.0" y="99.0" text-anchor="middle">c</text>
<text class="mono s" x="175.0" y="99.0" text-anchor="middle">a</text>
<text class="mono s" x="205.0" y="99.0" text-anchor="middle">b</text>
<text class="mono s" x="235.0" y="99.0" text-anchor="middle">c</text>
<text class="mono s" x="265.0" y="99.0" text-anchor="middle">b</text>
<text class="mono s" x="295.0" y="99.0" text-anchor="middle">b</text>
<text x="340" y="100" text-anchor="middle">3</text>
<text class="ok" x="385" y="100" text-anchor="middle">3</text>
<text class="s m" x="30" y="125" text-anchor="middle">3</text>
<rect class="bx" x="70" y="110" width="30" height="22"/>
<rect class="bx" x="190" y="110" width="30" height="22"/>
<rect class="bx" x="220" y="110" width="30" height="22"/>
<rect class="bx" x="250" y="110" width="30" height="22"/>
<rect class="bx" x="280" y="110" width="30" height="22"/>
<rect class="bxa" x="100" y="110" width="30" height="22"/>
<rect class="bxa" x="130" y="110" width="30" height="22"/>
<rect class="bxa" x="160" y="110" width="30" height="22"/>
<text class="mono s" x="85.0" y="125.0" text-anchor="middle">a</text>
<text class="mono s" x="115.0" y="125.0" text-anchor="middle">b</text>
<text class="mono s" x="145.0" y="125.0" text-anchor="middle">c</text>
<text class="mono s" x="175.0" y="125.0" text-anchor="middle">a</text>
<text class="mono s" x="205.0" y="125.0" text-anchor="middle">b</text>
<text class="mono s" x="235.0" y="125.0" text-anchor="middle">c</text>
<text class="mono s" x="265.0" y="125.0" text-anchor="middle">b</text>
<text class="mono s" x="295.0" y="125.0" text-anchor="middle">b</text>
<text x="340" y="126" text-anchor="middle">3</text>
<text x="385" y="126" text-anchor="middle">3</text>
<text class="s m" x="30" y="151" text-anchor="middle">4</text>
<rect class="bx" x="70" y="136" width="30" height="22"/>
<rect class="bx" x="100" y="136" width="30" height="22"/>
<rect class="bx" x="220" y="136" width="30" height="22"/>
<rect class="bx" x="250" y="136" width="30" height="22"/>
<rect class="bx" x="280" y="136" width="30" height="22"/>
<rect class="bxa" x="130" y="136" width="30" height="22"/>
<rect class="bxa" x="160" y="136" width="30" height="22"/>
<rect class="bxa" x="190" y="136" width="30" height="22"/>
<text class="mono s" x="85.0" y="151.0" text-anchor="middle">a</text>
<text class="mono s" x="115.0" y="151.0" text-anchor="middle">b</text>
<text class="mono s" x="145.0" y="151.0" text-anchor="middle">c</text>
<text class="mono s" x="175.0" y="151.0" text-anchor="middle">a</text>
<text class="mono s" x="205.0" y="151.0" text-anchor="middle">b</text>
<text class="mono s" x="235.0" y="151.0" text-anchor="middle">c</text>
<text class="mono s" x="265.0" y="151.0" text-anchor="middle">b</text>
<text class="mono s" x="295.0" y="151.0" text-anchor="middle">b</text>
<text x="340" y="152" text-anchor="middle">3</text>
<text x="385" y="152" text-anchor="middle">3</text>
<text class="s m" x="30" y="177" text-anchor="middle">5</text>
<rect class="bx" x="70" y="162" width="30" height="22"/>
<rect class="bx" x="100" y="162" width="30" height="22"/>
<rect class="bx" x="130" y="162" width="30" height="22"/>
<rect class="bx" x="250" y="162" width="30" height="22"/>
<rect class="bx" x="280" y="162" width="30" height="22"/>
<rect class="bxa" x="160" y="162" width="30" height="22"/>
<rect class="bxa" x="190" y="162" width="30" height="22"/>
<rect class="bxa" x="220" y="162" width="30" height="22"/>
<text class="mono s" x="85.0" y="177.0" text-anchor="middle">a</text>
<text class="mono s" x="115.0" y="177.0" text-anchor="middle">b</text>
<text class="mono s" x="145.0" y="177.0" text-anchor="middle">c</text>
<text class="mono s" x="175.0" y="177.0" text-anchor="middle">a</text>
<text class="mono s" x="205.0" y="177.0" text-anchor="middle">b</text>
<text class="mono s" x="235.0" y="177.0" text-anchor="middle">c</text>
<text class="mono s" x="265.0" y="177.0" text-anchor="middle">b</text>
<text class="mono s" x="295.0" y="177.0" text-anchor="middle">b</text>
<text x="340" y="178" text-anchor="middle">3</text>
<text x="385" y="178" text-anchor="middle">3</text>
<text class="s m" x="30" y="203" text-anchor="middle">6</text>
<rect class="bx" x="70" y="188" width="30" height="22"/>
<rect class="bx" x="100" y="188" width="30" height="22"/>
<rect class="bx" x="130" y="188" width="30" height="22"/>
<rect class="bx" x="160" y="188" width="30" height="22"/>
<rect class="bx" x="190" y="188" width="30" height="22"/>
<rect class="bx" x="280" y="188" width="30" height="22"/>
<rect class="bxa" x="220" y="188" width="30" height="22"/>
<rect class="bxa" x="250" y="188" width="30" height="22"/>
<text class="mono s" x="85.0" y="203.0" text-anchor="middle">a</text>
<text class="mono s" x="115.0" y="203.0" text-anchor="middle">b</text>
<text class="mono s" x="145.0" y="203.0" text-anchor="middle">c</text>
<text class="mono s" x="175.0" y="203.0" text-anchor="middle">a</text>
<text class="mono s" x="205.0" y="203.0" text-anchor="middle">b</text>
<text class="mono s" x="235.0" y="203.0" text-anchor="middle">c</text>
<text class="mono s" x="265.0" y="203.0" text-anchor="middle">b</text>
<text class="mono s" x="295.0" y="203.0" text-anchor="middle">b</text>
<text class="ac" x="340" y="204" text-anchor="middle">2</text>
<text x="385" y="204" text-anchor="middle">3</text>
<text class="s m" x="30" y="229" text-anchor="middle">7</text>
<rect class="bx" x="70" y="214" width="30" height="22"/>
<rect class="bx" x="100" y="214" width="30" height="22"/>
<rect class="bx" x="130" y="214" width="30" height="22"/>
<rect class="bx" x="160" y="214" width="30" height="22"/>
<rect class="bx" x="190" y="214" width="30" height="22"/>
<rect class="bx" x="220" y="214" width="30" height="22"/>
<rect class="bx" x="250" y="214" width="30" height="22"/>
<rect class="bxa" x="280" y="214" width="30" height="22"/>
<text class="mono s" x="85.0" y="229.0" text-anchor="middle">a</text>
<text class="mono s" x="115.0" y="229.0" text-anchor="middle">b</text>
<text class="mono s" x="145.0" y="229.0" text-anchor="middle">c</text>
<text class="mono s" x="175.0" y="229.0" text-anchor="middle">a</text>
<text class="mono s" x="205.0" y="229.0" text-anchor="middle">b</text>
<text class="mono s" x="235.0" y="229.0" text-anchor="middle">c</text>
<text class="mono s" x="265.0" y="229.0" text-anchor="middle">b</text>
<text class="mono s" x="295.0" y="229.0" text-anchor="middle">b</text>
<text class="ac" x="340" y="230" text-anchor="middle">1</text>
<text x="385" y="230" text-anchor="middle">3</text>
</svg>
<figcaption>The highlighted cells are the window at each step: it grows to 3, slides at size 3, then shrinks at the last two b characters; the max stays 3.</figcaption>
</figure>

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

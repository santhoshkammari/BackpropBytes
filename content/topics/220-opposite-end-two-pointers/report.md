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

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="A sorted array with values rising left to right. left starts at index 0 and moves right so the sum grows; right starts at n minus 1 and moves left so the sum shrinks."><title>A sorted array with values rising left to right. left starts at index 0 and moves right so the sum grows; right starts at n minus 1 and moves left so the sum shrinks.</title><desc>Because the array is sorted, each pointer move changes the sum in a known direction.</desc>
<defs><marker id="d219a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="55" y="20">sorted: values rise →</text>
<rect class="fm" x="65" y="94" width="30" height="16"/>
<rect class="fm" x="115" y="82" width="30" height="28"/>
<rect class="fm" x="165" y="70" width="30" height="40"/>
<rect class="fm" x="265" y="46" width="30" height="64"/>
<rect class="fm" x="315" y="34" width="30" height="76"/>
<rect class="fm" x="365" y="22" width="30" height="88"/>
<rect class="bxa" x="55" y="116" width="50" height="30"/><text class="s mono" x="80" y="136" text-anchor="middle">0</text>
<rect class="bx" x="105" y="116" width="50" height="30"/><text class="s mono" x="130" y="136" text-anchor="middle">1</text>
<rect class="bx" x="155" y="116" width="50" height="30"/><text class="s mono" x="180" y="136" text-anchor="middle">2</text>
<rect class="bx" x="205" y="116" width="50" height="30"/><text class="s mono" x="230" y="136" text-anchor="middle">…</text>
<rect class="bx" x="255" y="116" width="50" height="30"/><text class="s mono" x="280" y="136" text-anchor="middle">n−3</text>
<rect class="bx" x="305" y="116" width="50" height="30"/><text class="s mono" x="330" y="136" text-anchor="middle">n−2</text>
<rect class="bxa" x="355" y="116" width="50" height="30"/><text class="s mono" x="380" y="136" text-anchor="middle">n−1</text>
<text class="ac" x="80" y="170" text-anchor="middle">left</text>
<text class="ac" x="380" y="170" text-anchor="middle">right</text>
<path class="la" d="M80,184 H138" marker-end="url(#d219a)"/>
<path class="la" d="M380,184 H322" marker-end="url(#d219a)"/>
<text class="s" x="55" y="212">left += 1: sum grows</text>
<text class="s" x="405" y="212" text-anchor="end">right −= 1: sum shrinks</text>
<text class="s m" x="230" y="240" text-anchor="middle">loop while left &lt; right</text>
</svg>
<figcaption>Because the array is sorted, each pointer move changes the sum in a known direction.</figcaption>
</figure>

## The core idea: eliminate unnecessary pairs

The worked Two-Sum-sorted example (Hello Interview: https://www.hellointerview.com/learn/code/two-pointers/two-sum) states the correctness argument plainly: pointers start at opposite ends; the pair's sum is greater than the target; "Starting at opposite ends lets us efficiently adjust: **moving left right increases the sum, while moving right left decreases it.**" The sortedness is what makes the move *safe*: "all other pairs using 13 (the element at our right pointer) **also have sums greater than our target**, as they all use numbers greater than 1 (the element at our left pointer)." "So, we **move our right pointer back**, which **eliminates those unnecessary pairs** from our search, and arrive at the next pair to consider." The opposite case is symmetric: if the sum is less than target, all pairs through the left element are too small, so move left forward. "Each time we move a pointer, we **eliminate unnecessary pairs** from our search." "This continues until either our pointers meet (no pair) or we find a pair that sums to our target."

That is the single fact of the pattern: **a pointer move is not a blind step; it discards an entire cone of pairs that the sortedness guarantees are all wrong.**

<figure class="dg">
<svg viewBox="0 0 460 276" role="img" aria-label="A grid of all pairs (left index, right index) for 6 items. Move 1, sum too big, removes the whole column for right index 5. Move 2, sum too small, removes the rest of row 0. The next pair to test is (1, 4)."><title>A grid of all pairs (left index, right index) for 6 items. Move 1, sum too big, removes the whole column for right index 5. Move 2, sum too small, removes the rest of row 0. The next pair to test is (1, 4).</title><desc>One pointer move throws away a full row or column of pairs, so at most n − 1 moves rule out all n(n − 1) / 2 pairs.</desc>
<text class="s m" x="60" y="30">right index →</text>
<text class="s m" x="10" y="54">left↓</text>
<text class="s mono" x="75" y="54" text-anchor="middle">0</text>
<text class="s mono" x="105" y="54" text-anchor="middle">1</text>
<text class="s mono" x="135" y="54" text-anchor="middle">2</text>
<text class="s mono" x="165" y="54" text-anchor="middle">3</text>
<text class="s mono" x="195" y="54" text-anchor="middle">4</text>
<text class="s mono" x="225" y="54" text-anchor="middle">5</text>
<text class="s mono" x="50" y="80" text-anchor="end">0</text>
<text class="s mono" x="50" y="110" text-anchor="end">1</text>
<text class="s mono" x="50" y="140" text-anchor="end">2</text>
<text class="s mono" x="50" y="170" text-anchor="end">3</text>
<text class="s mono" x="50" y="200" text-anchor="end">4</text>
<text class="s mono" x="50" y="230" text-anchor="end">5</text>
<path class="gr" d="M60,60 H240 V240 M60,60 V240 H240"/>
<rect class="bxw" x="90" y="60" width="30" height="30"/><text class="s wa" x="105" y="80" text-anchor="middle">2</text>
<rect class="bxw" x="120" y="60" width="30" height="30"/><text class="s wa" x="135" y="80" text-anchor="middle">2</text>
<rect class="bxw" x="150" y="60" width="30" height="30"/><text class="s wa" x="165" y="80" text-anchor="middle">2</text>
<rect class="bxw" x="180" y="60" width="30" height="30"/><text class="s wa" x="195" y="80" text-anchor="middle">2</text>
<rect class="bxw" x="210" y="60" width="30" height="30"/><text class="s wa" x="225" y="80" text-anchor="middle">1</text>
<rect class="bxw" x="210" y="90" width="30" height="30"/><text class="s wa" x="225" y="110" text-anchor="middle">1</text>
<rect class="bxw" x="210" y="120" width="30" height="30"/><text class="s wa" x="225" y="140" text-anchor="middle">1</text>
<rect class="bxw" x="210" y="150" width="30" height="30"/><text class="s wa" x="225" y="170" text-anchor="middle">1</text>
<rect class="bxw" x="210" y="180" width="30" height="30"/><text class="s wa" x="225" y="200" text-anchor="middle">1</text>
<rect class="bx" x="120" y="90" width="30" height="30"/>
<rect class="bx" x="150" y="90" width="30" height="30"/>
<rect class="bxa" x="180" y="90" width="30" height="30"/><text class="s ac" x="195" y="110" text-anchor="middle">?</text>
<rect class="bx" x="150" y="120" width="30" height="30"/>
<rect class="bx" x="180" y="120" width="30" height="30"/>
<rect class="bx" x="180" y="150" width="30" height="30"/>
<text class="s m" x="120" y="200" text-anchor="middle">same or</text>
<text class="s m" x="120" y="216" text-anchor="middle">swapped:</text>
<text class="s m" x="120" y="232" text-anchor="middle">not pairs</text>
<text class="s wa" x="260" y="80">1 sum too big: right−−</text>
<text class="s m" x="260" y="98">  column 5 gone: 5 pairs</text>
<text class="s wa" x="260" y="130">2 sum too small: left++</text>
<text class="s m" x="260" y="148">  row 0 gone: 4 pairs</text>
<text class="s ac" x="260" y="180">? next pair (1, 4)</text>
<text class="s" x="230" y="266" text-anchor="middle">Each move removes a whole row or column of pairs.</text>
</svg>
<figcaption>One pointer move throws away a full row or column of pairs, so at most n − 1 moves rule out all n(n − 1) / 2 pairs.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 460 336" role="img" aria-label="3Sum on the sorted array -4, -1, -1, 0, 1, 2. i=0 finds no pair. i=1 finds -1, -1, 2 and then -1, 0, 1. i=2 is a duplicate and is skipped. i=3 sums to 3, too big, and stops."><title>3Sum on the sorted array -4, -1, -1, 0, 1, 2. i=0 finds no pair. i=1 finds -1, -1, 2 and then -1, 0, 1. i=2 is a duplicate and is skipped. i=3 sums to 3, too big, and stops.</title><desc>Fix i, then run opposite-ends on the rest; the duplicate −1 at i=2 is skipped, giving [[−1,−1,2],[−1,0,1]].</desc>
<text class="s m" x="20" y="22">sorted: [−4, −1, −1, 0, 1, 2]</text>
<text class="s mono m" x="38" y="44" text-anchor="middle">0</text>
<text class="s mono m" x="74" y="44" text-anchor="middle">1</text>
<text class="s mono m" x="110" y="44" text-anchor="middle">2</text>
<text class="s mono m" x="146" y="44" text-anchor="middle">3</text>
<text class="s mono m" x="182" y="44" text-anchor="middle">4</text>
<text class="s mono m" x="218" y="44" text-anchor="middle">5</text>
<rect class="bxa" x="20" y="52" width="36" height="30"/><text class="s mono" x="38" y="72" text-anchor="middle">−4</text>
<rect class="bx" x="56" y="52" width="36" height="30"/><text class="s mono" x="74" y="72" text-anchor="middle">−1</text>
<rect class="bx" x="92" y="52" width="36" height="30"/><text class="s mono" x="110" y="72" text-anchor="middle">−1</text>
<rect class="bx" x="128" y="52" width="36" height="30"/><text class="s mono" x="146" y="72" text-anchor="middle">0</text>
<rect class="bx" x="164" y="52" width="36" height="30"/><text class="s mono" x="182" y="72" text-anchor="middle">1</text>
<rect class="bx" x="200" y="52" width="36" height="30"/><text class="s mono" x="218" y="72" text-anchor="middle">2</text>
<text class="s ac" x="38" y="96" text-anchor="middle">i</text><text class="s" x="74" y="96" text-anchor="middle">l</text><text class="s" x="218" y="96" text-anchor="middle">r</text>
<text class="s" x="250" y="66">i=0: sums −3, −3, −2, −1</text>
<text class="s m" x="250" y="84">all too small; l meets r</text>
<rect class="bx" x="20" y="108" width="36" height="30"/><text class="s mono" x="38" y="128" text-anchor="middle">−4</text>
<rect class="bxa" x="56" y="108" width="36" height="30"/><text class="s mono" x="74" y="128" text-anchor="middle">−1</text>
<rect class="bxo" x="92" y="108" width="36" height="30"/><text class="s mono" x="110" y="128" text-anchor="middle">−1</text>
<rect class="bx" x="128" y="108" width="36" height="30"/><text class="s mono" x="146" y="128" text-anchor="middle">0</text>
<rect class="bx" x="164" y="108" width="36" height="30"/><text class="s mono" x="182" y="128" text-anchor="middle">1</text>
<rect class="bxo" x="200" y="108" width="36" height="30"/><text class="s mono" x="218" y="128" text-anchor="middle">2</text>
<text class="s ac" x="74" y="152" text-anchor="middle">i</text><text class="s" x="110" y="152" text-anchor="middle">l</text><text class="s" x="218" y="152" text-anchor="middle">r</text>
<text class="s ok" x="250" y="128">−1 + −1 + 2 = 0 ✓</text>
<rect class="bx" x="20" y="164" width="36" height="30"/><text class="s mono" x="38" y="184" text-anchor="middle">−4</text>
<rect class="bxa" x="56" y="164" width="36" height="30"/><text class="s mono" x="74" y="184" text-anchor="middle">−1</text>
<rect class="bx" x="92" y="164" width="36" height="30"/><text class="s mono" x="110" y="184" text-anchor="middle">−1</text>
<rect class="bxo" x="128" y="164" width="36" height="30"/><text class="s mono" x="146" y="184" text-anchor="middle">0</text>
<rect class="bxo" x="164" y="164" width="36" height="30"/><text class="s mono" x="182" y="184" text-anchor="middle">1</text>
<rect class="bx" x="200" y="164" width="36" height="30"/><text class="s mono" x="218" y="184" text-anchor="middle">2</text>
<text class="s ac" x="74" y="208" text-anchor="middle">i</text><text class="s" x="146" y="208" text-anchor="middle">l</text><text class="s" x="182" y="208" text-anchor="middle">r</text>
<text class="s ok" x="250" y="176">−1 + 0 + 1 = 0 ✓</text>
<text class="s m" x="250" y="194">(l++ and r−− after a hit)</text>
<rect class="bx" x="20" y="220" width="36" height="30"/><text class="s mono" x="38" y="240" text-anchor="middle">−4</text>
<rect class="bx" x="56" y="220" width="36" height="30"/><text class="s mono" x="74" y="240" text-anchor="middle">−1</text>
<rect class="bxw dash" x="92" y="220" width="36" height="30"/><text class="s mono" x="110" y="240" text-anchor="middle">−1</text>
<rect class="bx" x="128" y="220" width="36" height="30"/><text class="s mono" x="146" y="240" text-anchor="middle">0</text>
<rect class="bx" x="164" y="220" width="36" height="30"/><text class="s mono" x="182" y="240" text-anchor="middle">1</text>
<rect class="bx" x="200" y="220" width="36" height="30"/><text class="s mono" x="218" y="240" text-anchor="middle">2</text>
<text class="s wa" x="110" y="264" text-anchor="middle">i</text>
<text class="s wa" x="250" y="240">i=2: same value: skip</text>
<rect class="bx" x="20" y="276" width="36" height="30"/><text class="s mono" x="38" y="296" text-anchor="middle">−4</text>
<rect class="bx" x="56" y="276" width="36" height="30"/><text class="s mono" x="74" y="296" text-anchor="middle">−1</text>
<rect class="bx" x="92" y="276" width="36" height="30"/><text class="s mono" x="110" y="296" text-anchor="middle">−1</text>
<rect class="bxa" x="128" y="276" width="36" height="30"/><text class="s mono" x="146" y="296" text-anchor="middle">0</text>
<rect class="bx" x="164" y="276" width="36" height="30"/><text class="s mono" x="182" y="296" text-anchor="middle">1</text>
<rect class="bx" x="200" y="276" width="36" height="30"/><text class="s mono" x="218" y="296" text-anchor="middle">2</text>
<text class="s ac" x="146" y="320" text-anchor="middle">i</text><text class="s" x="182" y="320" text-anchor="middle">l</text><text class="s" x="218" y="320" text-anchor="middle">r</text>
<text class="s" x="250" y="290">0 + 1 + 2 = 3: too big</text>
<text class="s m" x="250" y="308">r−− meets l: stop</text>
</svg>
<figcaption>Fix i, then run opposite-ends on the rest; the duplicate −1 at i=2 is skipped, giving [[−1,−1,2],[−1,0,1]].</figcaption>
</figure>

## The contrast that defines "opposite ends": same-direction (dev.to)

Remove Duplicates from Sorted Array (LeetCode 26) is flagged as the **same-direction** variant, for contrast: a slow pointer marks the next-unique slot, a fast pointer scans; copy `nums[fast]` to `nums[slow]` when `nums[fast] != nums[fast-1]`. Same O(n)/O(1), but the two pointers move in the *same* direction (not converging). Dev.to's point is that the opposite-ends pattern is specifically the *converging* one — `while left < right` moving inward — and confusing the two is a named pitfall ("Confusing Two Pointer patterns - Make sure you're using Opposite Ends when appropriate").

<figure class="dg">
<svg viewBox="0 0 460 210" role="img" aria-label="Opposite ends: left starts at the first cell and right at the last, and they move toward each other. Same direction: slow and fast both move right."><title>Opposite ends: left starts at the first cell and right at the last, and they move toward each other. Same direction: slow and fast both move right.</title><desc>Opposite-ends pointers close in from both sides; same-direction pointers both walk right.</desc>
<defs><marker id="d219b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d219c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Opposite ends (converging)</text>
<rect class="bxa" x="20" y="34" width="36" height="30"/>
<rect class="bx" x="56" y="34" width="36" height="30"/>
<rect class="bx" x="92" y="34" width="36" height="30"/>
<rect class="bx" x="128" y="34" width="36" height="30"/>
<rect class="bx" x="164" y="34" width="36" height="30"/>
<rect class="bx" x="200" y="34" width="36" height="30"/>
<rect class="bx" x="236" y="34" width="36" height="30"/>
<rect class="bxa" x="272" y="34" width="36" height="30"/>
<text class="s ac" x="38" y="82" text-anchor="middle">left</text>
<text class="s ac" x="290" y="82" text-anchor="middle">right</text>
<path class="la" d="M38,92 H90" marker-end="url(#d219b)"/>
<path class="la" d="M290,92 H238" marker-end="url(#d219b)"/>
<text class="s" x="322" y="46">while left &lt; right</text>
<text class="s m" x="322" y="64">Two Sum, Container</text>
<line class="gr" x1="20" y1="108" x2="440" y2="108"/>
<text class="h" x="20" y="132">Same direction</text>
<rect class="bx" x="20" y="144" width="36" height="30"/>
<rect class="bx" x="56" y="144" width="36" height="30"/>
<rect class="bx" x="92" y="144" width="36" height="30"/>
<rect class="bx" x="128" y="144" width="36" height="30"/>
<rect class="bx" x="164" y="144" width="36" height="30"/>
<rect class="bx" x="200" y="144" width="36" height="30"/>
<rect class="bx" x="236" y="144" width="36" height="30"/>
<rect class="bx" x="272" y="144" width="36" height="30"/>
<text class="s" x="74" y="192" text-anchor="middle">slow</text>
<text class="s" x="182" y="192" text-anchor="middle">fast</text>
<path class="ln" d="M74,200 H110" marker-end="url(#d219c)"/>
<path class="ln" d="M182,200 H218" marker-end="url(#d219c)"/>
<text class="s" x="322" y="156">both move right</text>
<text class="s m" x="322" y="174">Remove Duplicates</text>
</svg>
<figcaption>Opposite-ends pointers close in from both sides; same-direction pointers both walk right.</figcaption>
</figure>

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

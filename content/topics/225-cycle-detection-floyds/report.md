# 225 — Cycle detection (Floyd's)

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Two pointers > Fast and slow pointers
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Floyd's Cycle Detection Algorithm** ("Tortoise and Hare," named after Robert W. Floyd, 1967) is the fast/slow-pointer algorithm that finds, in a linked list, (1) **whether a cycle exists** and (2) **the node where the cycle begins** — in O(n) time and O(1) space, with no extra data structures. It is also applicable to an **array** (LeetCode 287, Find the Duplicate Number) when the array can be read as a hidden linked list. This item is the *focused* deep-dive on cycle detection, sitting under item 224 (Fast and slow pointers, the general pattern); here the "different-speeds" pointers are put to their signature work: **the pointers' meeting is the answer.**

## The two-phase algorithm

**Phase 1 — detect.** Two pointers start at the head; slow moves 1 step, fast moves 2 steps; if they ever meet → cycle, if fast hits `null` → no cycle. cp-algorithms: "`slow` will move one step at a time. `fast` will move two steps at a time. ... Check if at any point they point to the same node before any one (or both) reach null. If they point to the same node at any point of their journey, it indicates that a cycle indeed exists ... If we get null, it indicates that the linked list has no cycle." (https://cp-algorithms.com/others/tortoise_and_hare.html).

**Phase 2 — find the start.** "Reset the `slow` pointer to the **head** of the linked list. Move both pointers one step at a time. The point they will meet at will be the starting point of the cycle." The full `detectCycle` (AlgoMonster 142: https://algo.monster/liteproblems/142):
```
fast = slow = head
while fast and fast.next:
    slow = slow.next
    fast = fast.next.next
    if slow == fast:
        start = head
        while start != slow:
            start = start.next
            slow = slow.next
        return start
return None
```
Both phases are O(n) time, O(1) space; phase 2 uses only a third pointer (`start`/`ans`).

<figure class="dg">
<svg viewBox="0 0 450 236" role="img" aria-label="List 1 to 4 where 4 links back to 2. Phase 1: slow and fast are at 1,1 then 2,3 then 3,2 then 4,4, so they meet at 4. Phase 2: start from head and slow from 4 each move 1 step and meet at 2, the cycle start."><title>List 1 to 4 where 4 links back to 2. Phase 1: slow and fast are at 1,1 then 2,3 then 3,2 then 4,4, so they meet at 4. Phase 2: start from head and slow from 4 each move 1 step and meet at 2, the cycle start.</title><desc>Phase 1 meets inside the loop at node 4; phase 2 walks from head and from 4 and meets at node 2, the cycle start.</desc>
<defs><marker id="d224a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="40" y="48" text-anchor="middle">head</text>
<path class="ln" d="M58,84 L92,84" marker-end="url(#d224a)"/>
<path class="ln" d="M128,84 L182,84" marker-end="url(#d224a)"/>
<path class="ln" d="M191,99 L164,143" marker-end="url(#d224a)"/>
<path class="ln" d="M146,143 L119,99" marker-end="url(#d224a)"/>
<circle class="bx" cx="40" cy="84" r="16"/><text class="mono" x="40" y="89" text-anchor="middle">1</text>
<circle class="bxa" cx="110" cy="84" r="16"/><text class="mono" x="110" y="89" text-anchor="middle">2</text>
<circle class="bx" cx="200" cy="84" r="16"/><text class="mono" x="200" y="89" text-anchor="middle">3</text>
<circle class="bxo" cx="155" cy="158" r="16"/><text class="mono" x="155" y="163" text-anchor="middle">4</text>
<text class="s m" x="40" y="214">list 1→2→3→4→2</text>
<text class="h" x="270" y="22">phase 1</text>
<text class="s m" x="270" y="44">step</text><text class="s ac" x="330" y="44">slow</text><text class="s ok" x="390" y="44">fast</text>
<text class="s mono" x="284" y="66" text-anchor="middle">0</text><text class="s mono" x="344" y="66" text-anchor="middle">1</text><text class="s mono" x="404" y="66" text-anchor="middle">1</text>
<text class="s mono" x="284" y="86" text-anchor="middle">1</text><text class="s mono" x="344" y="86" text-anchor="middle">2</text><text class="s mono" x="404" y="86" text-anchor="middle">3</text>
<text class="s mono" x="284" y="106" text-anchor="middle">2</text><text class="s mono" x="344" y="106" text-anchor="middle">3</text><text class="s mono" x="404" y="106" text-anchor="middle">2</text>
<rect class="bxo" x="262" y="111" width="176" height="20" rx="4"/>
<text class="s mono" x="284" y="126" text-anchor="middle">3</text><text class="s mono" x="344" y="126" text-anchor="middle">4</text><text class="s mono" x="404" y="126" text-anchor="middle">4</text>
<text class="h" x="270" y="164">phase 2</text>
<text class="s m" x="270" y="186">step</text><text class="s ac" x="330" y="186">start</text><text class="s ok" x="390" y="186">slow</text>
<text class="s mono m" x="284" y="208" text-anchor="middle">0</text><text class="s mono m" x="344" y="208" text-anchor="middle">1</text><text class="s mono m" x="404" y="208" text-anchor="middle">4</text>
<rect class="bxa" x="262" y="213" width="176" height="20" rx="4"/>
<text class="s mono" x="284" y="228" text-anchor="middle">1</text><text class="s mono" x="344" y="228" text-anchor="middle">2</text><text class="s mono" x="404" y="228" text-anchor="middle">2</text>
</svg>
<figcaption>Phase 1 meets inside the loop at node 4; phase 2 walks from head and from 4 and meets at node 2, the cycle start.</figcaption>
</figure>

## The math proof (three independent notations)

The same argument appears in three variable sets across the sources — each makes the phase-2 "reset and walk" step transparent.

**cp-algorithms (a, b, x, y, L):** let a = steps to enter the cycle, b = distance from cycle start C to meeting point G, x/y = slow/fast loop counts, L = cycle length. `slowDist = a + xL + b`, `fastDist = a + yL + b`, and `fastDist = 2·slowDist`. Hence `a + yL + b = 2(a + xL + b)` ⇒ **`a = (y - 2x)L - b`**. "Since the fast pointer already is b steps ahead of the entry of cycle, if fast pointer moves another a steps it will end up at the entry of the cycle. And since we let the slow pointer start at the start of the linked list, after a steps it will also end up at the cycle entry." (cp-algorithms.)

**AlgoMonster 142 (x, y, z, k):** x = head→cycle start, y = start→meeting, z = meeting→start, cycle length = y+z. Slow traveled `x + y`; fast traveled `x + y + k(y+z)`; `2(x+y) = x + y + k(y+z)` ⇒ **`x = (k-1)(y+z) + z`**. "the distance from the head to the cycle start (x) equals the distance from the meeting point to the cycle start (z) plus some number of complete loops ... they will meet exactly at the cycle's starting node - because they'll both travel the same distance x to get there." (AlgoMonster.)

<figure class="dg">
<svg viewBox="0 0 450 214" role="img" aria-label="On the list 1 to 4 with 4 linking to 2: x = 1 from head to start, y = 2 from start to meeting node 4, z = 1 from meeting node back to start. Loop length 3. 2(x+y) = x+y+k(y+z) gives k = 1, so x = z = 1."><title>On the list 1 to 4 with 4 linking to 2: x = 1 from head to start, y = 2 from start to meeting node 4, z = 1 from meeting node back to start. Loop length 3. 2(x+y) = x+y+k(y+z) gives k = 1, so x = z = 1.</title><desc>On the example, x and z are both 1, so a pointer from head and a pointer from the meeting node reach the start together.</desc>
<defs><marker id="d224b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d224c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="40" y="48" text-anchor="middle">head</text>
<path class="la" d="M58,84 L92,84" marker-end="url(#d224b)"/>
<path class="lo" d="M128,84 L182,84" marker-end="url(#d224c)"/>
<path class="lo" d="M191,99 L164,143" marker-end="url(#d224c)"/>
<path class="la dash" d="M146,143 L119,99" marker-end="url(#d224b)"/>
<circle class="bx" cx="40" cy="84" r="16"/><text class="mono" x="40" y="89" text-anchor="middle">1</text>
<circle class="bxa" cx="110" cy="84" r="16"/><text class="mono" x="110" y="89" text-anchor="middle">2</text>
<circle class="bx" cx="200" cy="84" r="16"/><text class="mono" x="200" y="89" text-anchor="middle">3</text>
<circle class="bxo" cx="155" cy="158" r="16"/><text class="mono" x="155" y="163" text-anchor="middle">4</text>
<text class="s ac" x="75" y="70" text-anchor="middle">x</text>
<text class="s ok" x="155" y="70" text-anchor="middle">y</text>
<text class="s ok" x="190" y="130" text-anchor="middle">y</text>
<text class="s ac" x="118" y="130" text-anchor="middle">z</text>
<text class="s ac" x="110" y="56" text-anchor="middle">start</text>
<text class="s ok" x="155" y="196" text-anchor="middle">meet</text>
<text class="s ac" x="270" y="36">x = head → start = 1</text>
<text class="s ok" x="270" y="60">y = start → meet = 2</text>
<text class="s ac" x="270" y="84">z = meet → start = 1</text>
<text class="s m" x="270" y="108">loop length y + z = 3</text>
<text class="s" x="270" y="132">2(x+y) = x+y+k(y+z)</text>
<text class="s" x="270" y="156">6 = 3 + 3k, so k = 1</text>
<text class="s ok" x="270" y="180">x = (k−1)(y+z) + z = 1</text>
</svg>
<figcaption>On the example, x and z are both 1, so a pointer from head and a pointer from the meeting node reach the start together.</figcaption>
</figure>

**The presence proof (cp-algorithms):** "the difference between the distance covered by both pointers is increasing by 1." With cycle length L and `a` steps to entry, after `k·L` steps (k·L ≥ a) both pointers are inside the cycle a distance `k·L` apart; since the cycle length is L they coincide.

## The linked-list problems

- **LeetCode 141 (Detect Cycle)** — Phase 1 only: return bool.
- **LeetCode 142 (Linked List Cycle II)** — Phase 1 + Phase 2: return the node where the cycle begins. (AlgoMonster 142, NeetCode's section 7, cp-algorithms.)

## The array variant: LeetCode 287 (Find the Duplicate Number)

Floyd's also runs on **arrays**. "Treat the array like a **linked list**, where each index points to the next index given by its value. Because one number is duplicated, two indices will point into the **same chain**, creating a **cycle** — exactly like a linked list with a loop." (NeetCode: https://neetcode.io/solutions/find-the-duplicate-number.) The array is an n+1 list of values in [1,n] with exactly one duplicate; reading index→nums[index] builds a functional graph with a cycle whose entry is the duplicate. The same two-phase algorithm:

<figure class="dg">
<svg viewBox="0 0 460 236" role="img" aria-label="Example nums = 1, 3, 4, 2, 2. Read index i to nums[i]: 0 to 1, 1 to 3, 3 to 2, 2 to 4, 4 back to 2. Indexes 3 and 4 both point to 2, so 2 is the cycle entry and the duplicate."><title>Example nums = 1, 3, 4, 2, 2. Read index i to nums[i]: 0 to 1, 1 to 3, 3 to 2, 2 to 4, 4 back to 2. Indexes 3 and 4 both point to 2, so 2 is the cycle entry and the duplicate.</title><desc>Reading each value as a next pointer turns the array into a list with a loop; the loop entry is the repeated value.</desc>
<defs><marker id="d224d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d224e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="20" y="20">example: nums = [1, 3, 4, 2, 2]</text>
<text class="s m mono" x="42" y="42" text-anchor="middle">0</text>
<rect class="bx" x="20" y="50" width="44" height="30"/><text class="mono" x="42" y="70" text-anchor="middle">1</text>
<text class="s m mono" x="86" y="42" text-anchor="middle">1</text>
<rect class="bx" x="64" y="50" width="44" height="30"/><text class="mono" x="86" y="70" text-anchor="middle">3</text>
<text class="s m mono" x="130" y="42" text-anchor="middle">2</text>
<rect class="bx" x="108" y="50" width="44" height="30"/><text class="mono" x="130" y="70" text-anchor="middle">4</text>
<text class="s m mono" x="174" y="42" text-anchor="middle">3</text>
<rect class="bxw" x="152" y="50" width="44" height="30"/><text class="mono" x="174" y="70" text-anchor="middle">2</text>
<text class="s m mono" x="218" y="42" text-anchor="middle">4</text>
<rect class="bxw" x="196" y="50" width="44" height="30"/><text class="mono" x="218" y="70" text-anchor="middle">2</text>
<text class="s m" x="250" y="70">index i → nums[i]</text>
<circle class="bx" cx="40" cy="140" r="16"/><text class="mono" x="40" y="145" text-anchor="middle">0</text>
<circle class="bx" cx="100" cy="140" r="16"/><text class="mono" x="100" y="145" text-anchor="middle">1</text>
<circle class="bx" cx="160" cy="140" r="16"/><text class="mono" x="160" y="145" text-anchor="middle">3</text>
<circle class="bxa" cx="220" cy="140" r="16"/><text class="mono" x="220" y="145" text-anchor="middle">2</text>
<circle class="bx" cx="280" cy="140" r="16"/><text class="mono" x="280" y="145" text-anchor="middle">4</text>
<path class="ln" d="M58,140 H82" marker-end="url(#d224d)"/>
<path class="ln" d="M118,140 H142" marker-end="url(#d224d)"/>
<path class="ln" d="M178,140 H202" marker-end="url(#d224d)"/>
<path class="ln" d="M238,140 H262" marker-end="url(#d224d)"/>
<path class="la" d="M280,158 C280,196 220,196 220,160" marker-end="url(#d224e)"/>
<text class="s m" x="40" y="114" text-anchor="middle">start</text>
<text class="s ac" x="220" y="114" text-anchor="middle">entry</text>
<text class="s" x="304" y="112">nums[3] = nums[4] = 2</text>
<text class="s" x="304" y="130">two arrows enter 2</text>
<text class="s ok" x="304" y="154">cycle entry = 2</text>
<text class="s ok" x="304" y="172">= the duplicate</text>
<text class="s m" x="20" y="226">phase 1 meets at 4; phase 2 meets at 2</text>
</svg>
<figcaption>Reading each value as a next pointer turns the array into a list with a loop; the loop entry is the repeated value.</figcaption>
</figure>

```
slow, fast = 0, 0
while True:
    slow = nums[slow]
    fast = nums[nums[fast]]
    if slow == fast: break
slow2 = 0
while True:
    slow = nums[slow]
    slow2 = nums[slow2]
    if slow == slow2: return slow   # the duplicate
```
It is the only approach that is O(n) time and O(1) space **without modifying the array** — the reason it is the intended solution (the other six approaches on the page — sorting, hash set, array, negative marking, binary search, bit manipulation — either mutate the array or cost O(n) space or worse).

## Pitfalls (the bugs that sink it)

**AlgoMonster 142 (four):**
1. **Check before moving** — both pointers start at head, so `if slow==fast` is true on iteration 0 → false cycle. Fix: move first, then check.
2. **Missing null check** — `fast.next.next` throws if `fast.next` is None. Fix: `while fast and fast.next`.
3. **Meeting point ≠ cycle start** — returning the phase-1 meeting point is wrong (it's inside the cycle, not at the entrance). Fix: run phase 2.
4. **Phase-2 speed** — both pointers must move at speed 1 in phase 2.

**NeetCode 287 (three, array-specific):**
1. **Modifying the array** when not allowed (negative marking / in-place sort mutate).
2. **Off-by-one index mapping** — values are [1,n] but indices are [0,n-1]; value n maps to index n-1.
3. **Meeting point ≠ duplicate** — the phase-1 meeting is not the duplicate; the duplicate is the phase-2 meeting (the cycle entry).

## Complexity

| | Time | Space |
|---|---|---|
| Detect (141) / find start (142) | O(n) | O(1) |
| Find duplicate (287, array) | O(n) | O(1) |

"Three pointer variables ... no additional data structures ... constant independent of the number of nodes." (AlgoMonster 142.) The brute alternatives — visited set / hash — cost O(n) space; that is the whole win.

## Relationship to the lane

This is the **application** of the fast/slow pattern (item 224) to its canonical problem. Item 224 defined the pattern (slow 1, fast 2; their meeting is the answer — cycle, cycle-start, list middle); this item is the full treatment of the cycle case: the two-phase algorithm, the rigorous math proof (in three notations), and the array twist that makes it the O(1)-space answer to LeetCode 287. It is the "different-speeds" half of the two-pointer family at its most mathematical form, capping the fast/slow branch before the lane turns to the converging-opposite-ends problems already covered (220–223).

## The single fact

**Floyd's cycle detection is the two-pointer algorithm where the pointers' *meeting* is the answer: slow 1 step, fast 2 steps from the head; a meeting means a cycle exists, and resetting one pointer to the head and walking both at speed 1 makes them meet at the cycle's start — proven by the distance equation `2(x+y) = x+y+k(y+z)` ⇒ `x = (k-1)(y+z)+z`, where x (head→start) equals z (meeting→start) up to full loops, so both pointers cover the same x steps to the entrance.** The same algorithm runs on an **array** (LeetCode 287) when the array is a hidden linked list (index→value), where the cycle's entry **is the duplicate number**, giving O(n)/O(1) with no mutation. The four classic bugs: checking before moving (false cycle), missing the null check, returning the meeting point as the cycle start (it's inside, not at the entrance), and moving phase-2 pointers at the wrong speed.

## What is still missing
- A **node-by-node worked trace** of phase 1 + phase 2 on a specific list (1→2→3→4→2) showing which node each pointer holds at each step and where the phase-2 walk converges. (Lab work.)
- The **Remove loop** variant (named by cp-algorithms) and the **LeetCode 141 bool** solution as a distinct mini-problem. (Next lane.)
- The next item: 226 onward.

## Next targets
- Item 226 onward (continue the Two Pointers lane).

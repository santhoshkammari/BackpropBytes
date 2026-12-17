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

## The math proof (three independent notations)

The same argument appears in three variable sets across the sources — each makes the phase-2 "reset and walk" step transparent.

**cp-algorithms (a, b, x, y, L):** let a = steps to enter the cycle, b = distance from cycle start C to meeting point G, x/y = slow/fast loop counts, L = cycle length. `slowDist = a + xL + b`, `fastDist = a + yL + b`, and `fastDist = 2·slowDist`. Hence `a + yL + b = 2(a + xL + b)` ⇒ **`a = (y - 2x)L - b`**. "Since the fast pointer already is b steps ahead of the entry of cycle, if fast pointer moves another a steps it will end up at the entry of the cycle. And since we let the slow pointer start at the start of the linked list, after a steps it will also end up at the cycle entry." (cp-algorithms.)

**AlgoMonster 142 (x, y, z, k):** x = head→cycle start, y = start→meeting, z = meeting→start, cycle length = y+z. Slow traveled `x + y`; fast traveled `x + y + k(y+z)`; `2(x+y) = x + y + k(y+z)` ⇒ **`x = (k-1)(y+z) + z`**. "the distance from the head to the cycle start (x) equals the distance from the meeting point to the cycle start (z) plus some number of complete loops ... they will meet exactly at the cycle's starting node - because they'll both travel the same distance x to get there." (AlgoMonster.)

**The presence proof (cp-algorithms):** "the difference between the distance covered by both pointers is increasing by 1." With cycle length L and `a` steps to entry, after `k·L` steps (k·L ≥ a) both pointers are inside the cycle a distance `k·L` apart; since the cycle length is L they coincide.

## The linked-list problems

- **LeetCode 141 (Detect Cycle)** — Phase 1 only: return bool.
- **LeetCode 142 (Linked List Cycle II)** — Phase 1 + Phase 2: return the node where the cycle begins. (AlgoMonster 142, NeetCode's section 7, cp-algorithms.)

## The array variant: LeetCode 287 (Find the Duplicate Number)

Floyd's also runs on **arrays**. "Treat the array like a **linked list**, where each index points to the next index given by its value. Because one number is duplicated, two indices will point into the **same chain**, creating a **cycle** — exactly like a linked list with a loop." (NeetCode: https://neetcode.io/solutions/find-the-duplicate-number.) The array is an n+1 list of values in [1,n] with exactly one duplicate; reading index→nums[index] builds a functional graph with a cycle whose entry is the duplicate. The same two-phase algorithm:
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

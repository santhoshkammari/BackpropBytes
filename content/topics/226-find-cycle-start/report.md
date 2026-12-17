# 226 — Find cycle start

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Two pointers > Fast and slow pointers > Cycle detection (Floyd's)
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Find cycle start (LeetCode 142: Linked List Cycle II)** asks, on a linked list, to return the **node where the cycle begins**, or `null` if there is no cycle. It is the phase-2, *node-returning* sibling of item 225's full two-phase treatment, and it is the LeetCode-142 problem — the "find the start" half — rather than 141's bool. The task: "You are given a linked list, and your task is to determine if it contains a cycle. If a cycle exists, return the node where the cycle begins; otherwise, return `null`. This is **LeetCode Problem 142: Linked List Cycle II**." (Medium: https://medium.com/@passionshiv007/fast-and-slow-pointer-pattern-1-detecting-the-starting-node-of-a-cycle-in-a-linked-list-9b4d43c3f8d1.) The answer is a **node**, not a boolean — that distinction from 141 is the whole point of this item.

## The two-phase algorithm

The algorithm is **two phases**, and phase 1 *is* LeetCode 141's problem:

**Phase 1 — Detect.** "1. **Initialize Two Pointers**: Create two pointers, `slow` and `fast`. Start both at the head of the linked list. 2. **Movement Rules**: * Move `slow` one step at a time. * Move `fast` two steps at a time. 3. **Cycle Check**: * If `fast` or `fast.next` becomes `null`, it means the linked list does not contain a cycle. Return `null`. * If `slow` and `fast` meet at some point, it means a cycle is present. Break out of the loop." (Medium: https://medium.com/@passionshiv007/fast-and-slow-pointer-pattern-1-detecting-the-starting-node-of-a-cycle-in-a-linked-list-9b4d43c3f8d1.)

**Phase 2 — Find the start.** "1. **Reset the Slow Pointer**: Move the `slow` pointer back to the head of the linked list. 2. **Move Both Pointers**: Increment both `slow` and `fast` by one step each until they meet. 3. **Meeting Point**: When `slow` and `fast` meet again, the meeting point is the node where the cycle begins." (Medium.)

The canonical Java two-phase `detectCycle` (Medium: https://medium.com/@passionshiv007/fast-and-slow-pointer-pattern-1-detecting-the-starting-node-of-a-cycle-in-a-linked-list-9b4d43c3f8d1):

```
public class Solution {
    public ListNode detectCycle(ListNode head) {
        if(head == null){ return null; }
        boolean iscycle = false;
        ListNode slow = head;
        ListNode fast = head;
        while(fast != null && fast.next != null){
            slow = slow.next;
            fast = fast.next.next;
            if(slow == fast){ iscycle = true; break; }
        }
        if(iscycle == false){ return null; }
        slow = head;
        while(fast != slow){
            slow = slow.next;
            fast = fast.next;
        }
        return fast;
    }
}
```

## Why the two phases are separate (the 142 vs. 141 distinction)

141 (detect) returns a **bool**; 142 (find start) returns a **node**. (NeetCode 141: "Given the beginning of a linked list `head`, return `true` if there is a cycle in the linked list. Otherwise, return `false`." https://neetcode.io/solutions/linked-list-cycle; Medium 142: "If a cycle exists, return the node where the cycle begins; otherwise, return `null`." https://medium.com/@passionshiv007/fast-and-slow-pointer-pattern-1-detecting-the-starting-node-of-a-cycle-in-a-linked-list-9b4d43c3f8d1.) The phase-1 meeting point is **not** the cycle start — it is some node *inside* the cycle. The phase-2 reset is what converts "a cycle exists" into "here is the entry node." The key insight (Medium): "Resetting the slow pointer to the head ensures that both pointers meet at the start of the cycle due to the **unique relationship between their distances**." That relationship is the distance math below.

## The distance math (why phase 2 works)

Let **x** = distance from head to the cycle start, **y** = from the cycle start to the meeting point, **z** = from the meeting point back to the cycle start, and **c = y + z** = cycle length. When phase 1's pointers meet, slow has traveled `x + y` and fast has traveled `x + y + k·c` for some integer `k` (the number of full loops fast made inside the cycle). Since fast moves twice as fast: `2(x + y) = x + y + k·c`, which simplifies to **`x = (k - 1)·c + z`**. So the distance from head to the start (x) equals the distance from the meeting point to the start (z) plus an integer number of full loops. (Same derivation, different notation: cp-algorithms `a = (y - 2x)L - b` — https://cp-algorithms.com/others/tortoise_and_hare.html — and AlgoMonster 142 x/y/z/k — https://algo.monster/liteproblems/142.)

Therefore, if you put one pointer at the **head** and one at the **meeting point** and walk both **one step at a time**, both travel the same distance `x` (mod c) and they meet **exactly at the cycle start** — the head pointer after `x` steps reaches the start, and the meeting-point pointer after `x = z + (k-1)·c` steps makes `(k-1)` full loops and lands on the start. That is the entire phase-2 proof: **reset slow to head, walk both at speed 1, the meeting node is the start.**

## A worked trace on the classic list

The classic LeetCode example: `3 → 2 → 0 → -4`, with `-4` pointing back to `2` (cycle start = `2`, cycle = `2 → 0 → -4 → 2`, length c = 3). The detection phase (AlgoMap 141 walkthrough, https://algomap.io/problems/linked-list-cycle):

- slow = 3, fast = 3
- slow = 2, fast = 0
- slow = 0, fast = 2
- slow = -4, fast = -4 → **match** → cycle exists, meeting node = `-4`

Distance check: x (head 3 → start 2) = 1; y (start 2 → meeting -4) = 2; z (meeting -4 → start 2) = 1; c = 3. Slow traveled x+y = 3; fast traveled 2·3 = 6 = x+y + 1·c (k = 1). x = (k-1)·c + z = 0·3 + 1 = 1. ✓

The phase-2 reset: slow back to head (3), fast stays at meeting (-4), both walk one step:
- slow = 3→**2**, fast = -4→**2** → **match** after 1 step.

The meeting node is **`2`**, the cycle start. (x = 1: head pointer walks 1 step to `2`; meeting pointer walks 1 step from `-4` to `2`.)

## The detection prerequisite (141) and its two approaches

Phase 1 is exactly LeetCode 141. (NeetCode: https://neetcode.io/solutions/linked-list-cycle.) Two competing ways:

1. **Hash Set** — "remember every node we visit"; if a node repeats, cycle exists. "If we reach the end (`null`) without repeating a node, then there is no cycle." O(n) time, **O(n) space**.
2. **Fast And Slow Pointers** — "If the list has a cycle, the `fast` pointer will eventually 'lap' the `slow` pointer, meaning they will meet at some node inside the cycle. If the list has no cycle, the `fast` pointer will reach the end (`null`) and the loop stops. This method is efficient and uses **constant extra space**." O(n) time, **O(1) space**. (NeetCode.)

The two-pointer version is the one that carries into phase 2: it keeps no set, and its "fast laps the slow" meeting behavior is precisely what the distance math exploits. (AlgoMap: "Detecting cycles in a linked list is a foundational algorithm ... This problem is also a great introduction to the two-pointer (tortoise and hare) technique." https://algomap.io/problems/linked-list-cycle.)

## Edge cases and pitfalls

- **Empty / head is null** → return `null`. (Medium's `if(head == null){ return null; }`.)
- **No cycle** (fast hits `null`) → return `null`. (Medium; NeetCode 141: "If `fast` reaches the end (`null` or `fast.next` is `null`), no cycle exists, return `false`.")
- **Single node self-loop** → the start is that node. (AlgoMap 141 edge case: "Single node that points to itself → return `true`" for detection; for 142 the start node is the looped node itself.) (https://algomap.io/problems/linked-list-cycle)
- **Meeting point ≠ cycle start** — returning the phase-1 meeting node is wrong (it is inside the cycle, not at the entrance); you must run phase 2.
- **Phase-2 speed** — both pointers walk at speed 1 in phase 2; moving them at different speeds will not land on the start.
- **Check-before-move** in phase 1 — both pointers start at head, so `if slow == fast` before moving is true at step 0 (false cycle); move first, then check.
- **Null safety** — guard `fast.next` before `fast.next.next`.

These mirror the four named AlgoMonster 142 pitfalls (check-before-move, null check, meeting-point≠start, phase-2 speed). (AlgoMonster 142: https://algo.monster/liteproblems/142.)

## Complexity

**Time O(n), Space O(1).** "The Fast and Slow Pointer technique is also known as Floyd's Tortoise and Hare algorithm. It operates in **O(n) time complexity** and uses **O(1) space**." (Medium: https://medium.com/@passionshiv007/fast-and-slow-pointer-pattern-1-detecting-the-starting-node-of-a-cycle-in-a-linked-list-9b4d43c3f8d1.) Phase 1 is O(n) (fast visits each node at most twice); phase 2 is O(n) (at most x ≤ n steps). No extra data structures. (AlgoMap: "In the worst case, fast pointer visits each node at most twice" / "no additional data structures are used." https://algomap.io/problems/linked-list-cycle.)

## The single fact

**Find cycle start is the *node-returning* phase of Floyd's cycle detection: phase 1 (slow 1 / fast 2 until they meet or fast hits null) tells you a cycle exists; phase 2 resets slow to the head and walks both pointers at speed 1, and they meet at the cycle's start — because the distance from the head to the start (x) equals the distance from the meeting point to the start (z) plus whole loops, `x = (k-1)·c + z`.** The 142 problem is the "find the start node" half; 141 is its bool-returning prerequisite. The detection phase has two forms — a hash-set O(n)-space way to remember visited nodes, and the Floyd's O(1)-space "fast laps the slow" way that this item uses — and the phase-2 reset is what turns the bool into the answer. The classic bugs: returning the meeting node as the start (it is inside, not at the entrance), moving phase-2 pointers at the wrong speed, checking for equality before moving the pointers, and missing the null guards.

## What is still missing

- A **language-agnostic phase-2 trace table** on a longer list (showing both pointer positions at each phase-2 step for a list where x > 1). (Lab work.)
- The **array/duplicate-number variant** of "find the entry point" (LeetCode 287, covered in item 225) and the **remove the loop** variant. (Cross-referenced in 225.)
- The next item: 227 onward.

## Next targets

- Item 227 onward (continue the Two Pointers lane).

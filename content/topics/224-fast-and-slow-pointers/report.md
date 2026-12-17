# 224 — Fast and slow pointers

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Two pointers
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Fast and slow pointers** (Floyd's "tortoise and hare" algorithm) is the two-pointer variant where the pointers move at **different speeds** — not converging from opposite ends like items 220–223. "Think of them as a tortoise and a hare: * **Slow pointer (tortoise)**: Moves one step at a time * **Fast pointer (hare)**: Moves two steps at a time." (Piyush: https://medium.com/@piyushkashyap045/fast-slow-pointers-master-floyds-cycle-detection-55aff08d10fe.) It is named after **Robert W. Floyd**, who described it in **1967** (dev.to: https://dev.to/iamadhee/tortoise-and-hare-algorithm-2a5f). The signature application is **cycle detection in a linked list** — and it can find the cycle's start and even the middle of a list, all in **O(n) time, O(1) space**.

## Why this pattern matters (the O(1) space win)

The alternative to detecting a cycle is to **store visited nodes in a hash table** or **mark nodes as visited** — both cost O(n) extra space. "Floyd's approach is brilliant because it uses **constant space** and **linear time** — exactly what technical interviews love to see." (Piyush.) That is the whole pitch: two moving references instead of a visited set.

## Phase 1 — Detecting the cycle (LeetCode 141)

Init both pointers at the head; each step move slow 1, fast 2; if they meet → cycle, if fast hits `null` → no cycle. The dev.to code:
```
slow = head; fast = head
while fast and fast.next:
    slow = slow.next            # 1 step
    fast = fast.next.next       # 2 steps
    if slow == fast:
        return True             # cycle
return False                    # no cycle
```
"if the tail is connected to another node) the two pointers will meet together at some point. If not, the pointers will never meet." (dev.to.) The intuition: "When there's no cycle, the fast pointer simply reaches the end first. But when a cycle exists: 1. Both pointers enter the cycle 2. The fast pointer starts 'chasing' the slow pointer inside the cycle 3. Since the fast pointer moves faster, it will eventually catch up 4. When they meet, you've found your cycle!" (Piyush.)

## The math proof (why the pointers meet)

**Interview-friendly (C, k)** (Piyush): "Let's say the cycle has length `C`. When slow pointer enters the cycle, fast pointer is already `k` steps ahead. In each iteration, fast pointer gains one step on slow pointer. **They'll meet after `C - k` steps.** It's like two runners on a track — the faster one will always lap the slower one!"

**Rigorous (m, k, n, x)** (codeintuition, https://www.codeintuition.io/courses/singly-linked-list/gMcsAiqFQBSXwU4s5qntt). Cycle length n, cycle-start node b at distance m from head. After m iterations slow is at b; fast has gone 2m, so it's at node c in the cycle with forward distance **k = m % n** from b. Then each iteration shrinks the forward gap by 1; after **n - k** more iterations they meet at node d, **x = n - k** from b. This proves detection: the meeting is guaranteed, at node d (not necessarily b).

## Phase 2 — Finding the cycle start (LeetCode 142)

The two-phase trick: **reset fast to the head; walk both at speed 1; their meeting point is the cycle start.** The key insight (Piyush): "**Distance from head to cycle start = Distance from meeting point to cycle start.** This means if you reset one pointer to head and move both at the same speed, they'll meet at the cycle start!" The rigorous reason (codeintuition): after m iterations fast (now at head) reaches b; slow is at (x + m) % n from b; substituting x = n - k and k = m % n gives (n - (m % n) + m) % n = **0** (since m - (m % n) is a multiple of n) — so slow is exactly at b when fast arrives. Code (Piyush): phase-1 detect, then `slow = head` (fast stays at meeting point), `while slow != fast: slow = slow.next; fast = fast.next`; return slow.

## The non-cycle use — middle of the list

Fast/slow is **not only for cycles**. "Find the middle element" is solved identically: `slow = head; fast = head; while fast and fast.next: slow = slow.next; fast = fast.next.next; return slow` — odd length → exact middle (1→2→3→4→5 returns 3); even length → second middle. This is the same "slow is half the distance" property: when fast has traversed 2L steps to the end, slow has traversed L steps (the middle). (Piyush, two functions `find_middle_odd_length` / `find_middle_even_length`.)

## The full algorithm (codeintuition, 6 steps)

1. Init `slow`, `fast` to head. 2. Loop while `fast` and `fast.next` not null: move slow 1, fast 2; if `slow == fast` break (cycle). 3. If no meet, no cycle, terminate. 4. Set `fast` to head. 5. Loop while `fast != slow`, move both 1. 6. Return `slow` (cycle start).

## Complexity

**O(n) time, O(1) space** for detection, find-start, and middle. "the `fast` and `slow` pointers meet after a fixed number of iterations, so the worst-case time complexity is linear O(N). We don't create any additional data structures ... the space complexity is constant O(1)." (codeintuition.)

## Relationship to the lane

This is the **"two pointers at different speeds"** pattern — the second of the two-pointer family (item 220's umbrella: Opposite Ends, Fast & Slow, Sliding Window, Same Direction). Items 220–223 were the **opposite-ends (converging)** half, driven by geometric "move the shorter side" logic on a *sorted/linear* array; this item is the **fast/slow** half, driven by *relative speed* on a *linked list* (or an array, e.g. Find the Duplicate Number, LeetCode 42). The shared spine is "two indices advance together and one reaches a condition the other hasn't" — here the meeting *is* the answer (cycle present / cycle start / list middle).

## The single fact

**Fast and slow pointers is the "tortoise and hare" two-pointer pattern — slow advances 1 step, fast 2 steps — and their *meeting* is the answer: a meeting inside the cycle means a cycle exists (Phase 1), and resetting fast to the head and walking both at speed 1 makes them meet at the cycle's *start* (Phase 2), because distance(head→start) = distance(meeting→start).** The proof: with cycle length n and start b m steps from head, slow reaches b after m steps while fast is k = m % n ahead; they then meet x = n - k steps into the cycle, and (n - (m % n) + m) % n = 0 proves the reset walk lands on b. Beyond cycles it finds a list's **middle** (when fast ends, slow is halfway). The whole pattern's value is **O(n) time, O(1) space** where a visited-set approach costs O(n) space — the O(1)-space win interviews reward. It is the "different-speeds" half of the two-pointer family, the complement of the converging-opposite-ends half that fills the rest of this lane.

## What is still missing
- A **worked step-by-step pointer trace** (which node slow/fast point to at each step for a specific cycle) — the code and proof are in hand; a per-iteration node table is a lab exercise. (Lab work.)
- The **Find the Duplicate Number (LeetCode 42)** array-variant (Floyd applied to arrays, "Floyd cycle detection algorithm in array") and the **Remove loop** variant (named by codeintuition) — not implemented here. (Next lane.)
- The next item: 225 onward.

## Next targets
- Item 225 onward (continue the Two Pointers lane).

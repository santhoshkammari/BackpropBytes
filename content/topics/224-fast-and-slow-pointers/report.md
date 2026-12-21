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

<figure class="dg">
<svg viewBox="0 0 460 222" role="img" aria-label="Example list 1 to 6 where node 6 links back to node 3. Slow moves 1, fast moves 2. Positions by step: 0: 1,1; 1: 2,3; 2: 3,5; 3: 4,3; 4: 5,5, where they meet."><title>Example list 1 to 6 where node 6 links back to node 3. Slow moves 1, fast moves 2. Positions by step: 0: 1,1; 1: 2,3; 2: 3,5; 3: 4,3; 4: 5,5, where they meet.</title><desc>Inside the loop fast gains one node per step on slow, so it must land on slow; here at step 4, node 5.</desc>
<defs><marker id="d223a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="40" y="36" text-anchor="middle">head</text>
<path class="ln" d="M58,74 L82,74" marker-end="url(#d223a)"/>
<path class="ln" d="M118,74 L142,74" marker-end="url(#d223a)"/>
<path class="ln" d="M178,74 L222,74" marker-end="url(#d223a)"/>
<path class="ln" d="M240,92 L240,136" marker-end="url(#d223a)"/>
<path class="ln" d="M222,154 L178,154" marker-end="url(#d223a)"/>
<path class="ln" d="M160,136 L160,92" marker-end="url(#d223a)"/>
<circle class="bx" cx="40" cy="74" r="16"/><text class="mono" x="40" y="79" text-anchor="middle">1</text>
<circle class="bx" cx="100" cy="74" r="16"/><text class="mono" x="100" y="79" text-anchor="middle">2</text>
<circle class="bx" cx="160" cy="74" r="16"/><text class="mono" x="160" y="79" text-anchor="middle">3</text>
<circle class="bx" cx="240" cy="74" r="16"/><text class="mono" x="240" y="79" text-anchor="middle">4</text>
<circle class="bxo" cx="240" cy="154" r="16"/><text class="mono" x="240" y="159" text-anchor="middle">5</text>
<circle class="bx" cx="160" cy="154" r="16"/><text class="mono" x="160" y="159" text-anchor="middle">6</text>
<text class="s m" x="200" y="120" text-anchor="middle">loop</text>
<text class="s m" x="40" y="196">example: 6 links back to 3</text>
<text class="s m" x="300" y="30">step</text><text class="s ac" x="350" y="30">slow</text><text class="s ok" x="400" y="30">fast</text>
<text class="s mono" x="312" y="54" text-anchor="middle">0</text><text class="s mono" x="364" y="54" text-anchor="middle">1</text><text class="s mono" x="414" y="54" text-anchor="middle">1</text>
<text class="s mono" x="312" y="78" text-anchor="middle">1</text><text class="s mono" x="364" y="78" text-anchor="middle">2</text><text class="s mono" x="414" y="78" text-anchor="middle">3</text>
<text class="s mono" x="312" y="102" text-anchor="middle">2</text><text class="s mono" x="364" y="102" text-anchor="middle">3</text><text class="s mono" x="414" y="102" text-anchor="middle">5</text>
<text class="s mono" x="312" y="126" text-anchor="middle">3</text><text class="s mono" x="364" y="126" text-anchor="middle">4</text><text class="s mono" x="414" y="126" text-anchor="middle">3</text>
<rect class="bxo" x="290" y="133" width="156" height="24" rx="4"/>
<text class="s mono" x="312" y="150" text-anchor="middle">4</text><text class="s mono" x="364" y="150" text-anchor="middle">5</text><text class="s mono" x="414" y="150" text-anchor="middle">5</text>
<text class="s ok" x="300" y="196">meet at node 5</text>
<text class="s" x="300" y="214">→ cycle found</text>
</svg>
<figcaption>Inside the loop fast gains one node per step on slow, so it must land on slow; here at step 4, node 5.</figcaption>
</figure>

## The math proof (why the pointers meet)

**Interview-friendly (C, k)** (Piyush): "Let's say the cycle has length `C`. When slow pointer enters the cycle, fast pointer is already `k` steps ahead. In each iteration, fast pointer gains one step on slow pointer. **They'll meet after `C - k` steps.** It's like two runners on a track — the faster one will always lap the slower one!"

**Rigorous (m, k, n, x)** (codeintuition, https://www.codeintuition.io/courses/singly-linked-list/gMcsAiqFQBSXwU4s5qntt). Cycle length n, cycle-start node b at distance m from head. After m iterations slow is at b; fast has gone 2m, so it's at node c in the cycle with forward distance **k = m % n** from b. Then each iteration shrinks the forward gap by 1; after **n - k** more iterations they meet at node d, **x = n - k** from b. This proves detection: the meeting is guaranteed, at node d (not necessarily b).

## Phase 2 — Finding the cycle start (LeetCode 142)

The two-phase trick: **reset fast to the head; walk both at speed 1; their meeting point is the cycle start.** The key insight (Piyush): "**Distance from head to cycle start = Distance from meeting point to cycle start.** This means if you reset one pointer to head and move both at the same speed, they'll meet at the cycle start!" The rigorous reason (codeintuition): after m iterations fast (now at head) reaches b; slow is at (x + m) % n from b; substituting x = n - k and k = m % n gives (n - (m % n) + m) % n = **0** (since m - (m % n) is a multiple of n) — so slow is exactly at b when fast arrives. Code (Piyush): phase-1 detect, then `slow = head` (fast stays at meeting point), `while slow != fast: slow = slow.next; fast = fast.next`; return slow.

<figure class="dg">
<svg viewBox="0 0 460 222" role="img" aria-label="Same example: head to cycle start b (node 3) is m = 2 steps. The meeting node d (node 5) is x = 2 steps past b. From d back round to b is n minus x = 2 steps, equal to m, so walking both pointers at speed 1 meets at b."><title>Same example: head to cycle start b (node 3) is m = 2 steps. The meeting node d (node 5) is x = 2 steps past b. From d back round to b is n minus x = 2 steps, equal to m, so walking both pointers at speed 1 meets at b.</title><desc>The walk from head to b and the walk from d on to b are the same length, so the reset walk meets at the cycle start.</desc>
<defs><marker id="d223b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d223c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="40" y="36" text-anchor="middle">head</text>
<path class="la" d="M58,74 L82,74" marker-end="url(#d223b)"/>
<path class="la" d="M118,74 L142,74" marker-end="url(#d223b)"/>
<path class="lo" d="M178,74 L222,74" marker-end="url(#d223c)"/>
<path class="lo" d="M240,92 L240,136" marker-end="url(#d223c)"/>
<path class="la dash" d="M222,154 L178,154" marker-end="url(#d223b)"/>
<path class="la dash" d="M160,136 L160,92" marker-end="url(#d223b)"/>
<circle class="bx" cx="40" cy="74" r="16"/><text class="mono" x="40" y="79" text-anchor="middle">1</text>
<circle class="bx" cx="100" cy="74" r="16"/><text class="mono" x="100" y="79" text-anchor="middle">2</text>
<circle class="bxa" cx="160" cy="74" r="16"/><text class="mono" x="160" y="79" text-anchor="middle">3</text>
<circle class="bx" cx="240" cy="74" r="16"/><text class="mono" x="240" y="79" text-anchor="middle">4</text>
<circle class="bxo" cx="240" cy="154" r="16"/><text class="mono" x="240" y="159" text-anchor="middle">5</text>
<circle class="bx" cx="160" cy="154" r="16"/><text class="mono" x="160" y="159" text-anchor="middle">6</text>
<text class="s ac" x="160" y="44" text-anchor="middle">b</text>
<text class="s ok" x="270" y="158">d</text>
<text class="s ac" x="100" y="108" text-anchor="middle">m = 2</text>
<text class="s ok" x="200" y="62" text-anchor="middle">x = 2</text>
<text class="s ac" x="120" y="196">n − x = 2</text>
<text class="s m" x="296" y="40">cycle length n = 4</text>
<text class="s" x="296" y="64">k = m % n = 2</text>
<text class="s ok" x="296" y="88">x = n − k = 2 (b → d)</text>
<text class="s ac" x="296" y="112">d → b: n − x = 2 = m</text>
<text class="s m" x="296" y="136">reset fast to head;</text>
<text class="s m" x="296" y="160">both move 1 step:</text>
<text class="s ok" x="296" y="184">meet at b = node 3</text>
</svg>
<figcaption>The walk from head to b and the walk from d on to b are the same length, so the reset walk meets at the cycle start.</figcaption>
</figure>

## The non-cycle use — middle of the list

Fast/slow is **not only for cycles**. "Find the middle element" is solved identically: `slow = head; fast = head; while fast and fast.next: slow = slow.next; fast = fast.next.next; return slow` — odd length → exact middle (1→2→3→4→5 returns 3); even length → second middle. This is the same "slow is half the distance" property: when fast has traversed 2L steps to the end, slow has traversed L steps (the middle). (Piyush, two functions `find_middle_odd_length` / `find_middle_even_length`.)

<figure class="dg">
<svg viewBox="0 0 440 224" role="img" aria-label="Middle of 1 to 5. Step 0: slow and fast at 1. Step 1: slow at 2, fast at 3. Step 2: slow at 3, fast at 5; fast.next is null, so stop and return 3."><title>Middle of 1 to 5. Step 0: slow and fast at 1. Step 1: slow at 2, fast at 3. Step 2: slow at 3, fast at 5; fast.next is null, so stop and return 3.</title><desc>When fast reaches the last node, slow has gone half as far: the middle.</desc>
<defs><marker id="d223d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="10" y="40">t=0</text>
<rect class="bxa" x="56" y="20" width="36" height="30" rx="4"/><text class="mono" x="74" y="40" text-anchor="middle">1</text>
<path class="ln" d="M92,35 H114" marker-end="url(#d223d)"/>
<rect class="bx" x="116" y="20" width="36" height="30" rx="4"/><text class="mono" x="134" y="40" text-anchor="middle">2</text>
<path class="ln" d="M152,35 H174" marker-end="url(#d223d)"/>
<rect class="bx" x="176" y="20" width="36" height="30" rx="4"/><text class="mono" x="194" y="40" text-anchor="middle">3</text>
<path class="ln" d="M212,35 H234" marker-end="url(#d223d)"/>
<rect class="bx" x="236" y="20" width="36" height="30" rx="4"/><text class="mono" x="254" y="40" text-anchor="middle">4</text>
<path class="ln" d="M272,35 H294" marker-end="url(#d223d)"/>
<rect class="bx" x="296" y="20" width="36" height="30" rx="4"/><text class="mono" x="314" y="40" text-anchor="middle">5</text>
<text class="s" x="74" y="66" text-anchor="middle">s, f</text>
<text class="s m" x="10" y="102">t=1</text>
<rect class="bx" x="56" y="82" width="36" height="30" rx="4"/><text class="mono" x="74" y="102" text-anchor="middle">1</text>
<path class="ln" d="M92,97 H114" marker-end="url(#d223d)"/>
<rect class="bxa" x="116" y="82" width="36" height="30" rx="4"/><text class="mono" x="134" y="102" text-anchor="middle">2</text>
<path class="ln" d="M152,97 H174" marker-end="url(#d223d)"/>
<rect class="bxa" x="176" y="82" width="36" height="30" rx="4"/><text class="mono" x="194" y="102" text-anchor="middle">3</text>
<path class="ln" d="M212,97 H234" marker-end="url(#d223d)"/>
<rect class="bx" x="236" y="82" width="36" height="30" rx="4"/><text class="mono" x="254" y="102" text-anchor="middle">4</text>
<path class="ln" d="M272,97 H294" marker-end="url(#d223d)"/>
<rect class="bx" x="296" y="82" width="36" height="30" rx="4"/><text class="mono" x="314" y="102" text-anchor="middle">5</text>
<text class="s ac" x="134" y="128" text-anchor="middle">s</text>
<text class="s ac" x="194" y="128" text-anchor="middle">f</text>
<text class="s m" x="10" y="164">t=2</text>
<rect class="bx" x="56" y="144" width="36" height="30" rx="4"/><text class="mono" x="74" y="164" text-anchor="middle">1</text>
<path class="ln" d="M92,159 H114" marker-end="url(#d223d)"/>
<rect class="bx" x="116" y="144" width="36" height="30" rx="4"/><text class="mono" x="134" y="164" text-anchor="middle">2</text>
<path class="ln" d="M152,159 H174" marker-end="url(#d223d)"/>
<rect class="bxo" x="176" y="144" width="36" height="30" rx="4"/><text class="mono" x="194" y="164" text-anchor="middle">3</text>
<path class="ln" d="M212,159 H234" marker-end="url(#d223d)"/>
<rect class="bx" x="236" y="144" width="36" height="30" rx="4"/><text class="mono" x="254" y="164" text-anchor="middle">4</text>
<path class="ln" d="M272,159 H294" marker-end="url(#d223d)"/>
<rect class="bxa" x="296" y="144" width="36" height="30" rx="4"/><text class="mono" x="314" y="164" text-anchor="middle">5</text>
<text class="s ac" x="194" y="190" text-anchor="middle">s</text>
<text class="s ac" x="314" y="190" text-anchor="middle">f</text>
<text class="s ok" x="346" y="164">middle = 3</text>
<text class="s m" x="10" y="214">t=2: fast.next is null, so the loop stops</text>
</svg>
<figcaption>When fast reaches the last node, slow has gone half as far: the middle.</figcaption>
</figure>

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

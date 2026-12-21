# 212 — Merge two sorted lists

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Given two linked lists `list1` and `list2`, each already sorted in ascending order, produce **one** merged linked list that is sorted. "The merging should be done by **splicing** the existing nodes together - meaning you should reuse the nodes from the original lists rather than creating new nodes. You simply need to rearrange the `next` pointers to connect the nodes in the correct order." (AlgoMonster: https://algo.monster/liteproblems/21). Example: `1 -> 2 -> 4` + `1 -> 3 -> 4` → `1 -> 1 -> 2 -> 3 -> 4 -> 4`. Return the head of the merged list. (LeetCode 21.)

## Why it's easy to think, hard to get right: the card-pile model

"Think of it like merging two sorted piles of cards face-up. You can only see the top card of each pile, and you need to build a new sorted pile. The strategy is straightforward - always take the smaller top card and add it to your result pile." (AlgoMonster.) The smallest remaining element is always one of the two heads, because both lists are sorted. That single fact makes every step a two-way comparison plus one pointer advance. The self-similarity is what invites recursion: "after choosing one node, we're left with the same problem but slightly smaller - we still need to merge two sorted lists, just with one list having one fewer element." (AlgoMonster.)

## Method 1: recursive merge (the elegant, the stack-costly)

```python
def mergeTwoLists(self, list1, list2):
    if list1 is None or list2 is None:          # base case: one list is empty
        return list1 or list2
    if list1.val <= list2.val:
        list1.next = self.mergeTwoLists(list1.next, list2)   # splice + recurse
        return list1
    else:
        list2.next = self.mergeTwoLists(list1, list2.next)
        return list2
```
- *Base case:* "If either list is empty, return the other list" — `list1 or list2` handles both-empty → `None` with no extra `if`s.
- *Recursive step:* pick the smaller head, and that node's `next` becomes the merged tail of the *smaller remainder* of that list and the *whole other* list. "As the recursion unwinds, it builds the complete merged list by connecting nodes in sorted order." It reuses existing nodes and only touches `next`.
- *Worked* (`list1 = 1->3->5`, `list2 = 2->4`): pick 1 (recurse `[3,5]` vs `[2,4]`) → pick 2 (recurse `[3,5]` vs `[4]`) → pick 3 (recurse `[5]` vs `[4]`) → pick 4 (recurse `[5]` vs `[]`) → base case returns `[5]`. Unwind: 4→5, 3→(4,5), 2→(3,4,5), 1→(2,3,4,5) = `1->2->3->4->5`. (AlgoMonster.)
- *Complexity:* Time **O(m+n)** (each node visited once, m+n recursive calls); Space **O(m+n)** for the **recursion stack** in the worst case. (AlgoMonster.)

<figure class="dg">
<svg viewBox="0 0 440 314" role="img" aria-label="Recursive merge of 1, 3, 5 and 2, 4. The calls pick 1, 2, 3, 4, then reach the base case with 5 and an empty list, which returns 5. On the way back each frame links its node in front: 4 then 5, 3 to 5, 2 to 5, and finally 1, 2, 3, 4, 5."><title>Recursive merge of 1, 3, 5 and 2, 4. The calls pick 1, 2, 3, 4, then reach the base case with 5 and an empty list, which returns 5. On the way back each frame links its node in front: 4 then 5, 3 to 5, 2 to 5, and finally 1, 2, 3, 4, 5.</title><desc>Each call picks one node and recurses on the rest; the merged list is built as the calls return, one frame per node.</desc>
<defs><marker id="d211bk" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d211bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="20" y="20">calls go down</text>
<text class="s ok" x="420" y="20" text-anchor="end">returns go up</text>
<rect class="bxa" x="20" y="34" width="178" height="30" rx="4"/>
<text class="s mono" x="109" y="54" text-anchor="middle">merge([1,3,5], [2,4])</text>
<text class="s m" x="210" y="54">pick 1</text>
<text class="s ok" x="420" y="54" text-anchor="end">1→2→3→4→5</text>
<path class="la" d="M50,64 V84" marker-end="url(#d211bk)"/>
<rect class="bxa" x="34" y="86" width="178" height="30" rx="4"/>
<text class="s mono" x="123" y="106" text-anchor="middle">merge([3,5], [2,4])</text>
<text class="s m" x="224" y="106">pick 2</text>
<text class="s ok" x="420" y="106" text-anchor="end">2→3→4→5</text>
<path class="la" d="M64,116 V136" marker-end="url(#d211bk)"/>
<rect class="bxa" x="48" y="138" width="178" height="30" rx="4"/>
<text class="s mono" x="137" y="158" text-anchor="middle">merge([3,5], [4])</text>
<text class="s m" x="238" y="158">pick 3</text>
<text class="s ok" x="420" y="158" text-anchor="end">3→4→5</text>
<path class="la" d="M78,168 V188" marker-end="url(#d211bk)"/>
<rect class="bxa" x="62" y="190" width="178" height="30" rx="4"/>
<text class="s mono" x="151" y="210" text-anchor="middle">merge([5], [4])</text>
<text class="s m" x="252" y="210">pick 4</text>
<text class="s ok" x="420" y="210" text-anchor="end">4→5</text>
<path class="la" d="M92,220 V240" marker-end="url(#d211bk)"/>
<rect class="bxo" x="76" y="242" width="178" height="30" rx="4"/>
<text class="s mono" x="165" y="262" text-anchor="middle">merge([5], [])</text>
<text class="s m" x="266" y="262">base</text>
<text class="s ok" x="420" y="262" text-anchor="end">5</text>
<path class="lo" d="M426,92 V58" marker-end="url(#d211bo)"/>
<path class="lo" d="M426,144 V110" marker-end="url(#d211bo)"/>
<path class="lo" d="M426,196 V162" marker-end="url(#d211bo)"/>
<path class="lo" d="M426,248 V214" marker-end="url(#d211bo)"/>
<text class="s wa" x="20" y="302">Stack depth = m + n calls: O(m+n) space.</text>
</svg>
<figcaption>Each call picks one node and recurses on the rest; the merged list is built as the calls return, one frame per node.</figcaption>
</figure>

## Method 2: iterative dummy + tail (the safe default)

The same splicing, without the stack:

```python
def mergeTwoLists(self, list1, list2):
    dummy = ListNode(0); tail = dummy
    while list1 and list2:
        if list1.val <= list2.val:
            tail.next = list1; list1 = list1.next
        else:
            tail.next = list2; list2 = list2.next
        tail = tail.next
    tail.next = list1 or list2      # attach the leftover tail
    return dummy.next
```
A second author (Medium, Deepa Saw) writes the same shape with a strict `<` and two separate remainder-`if`s — functionally identical for sorted output:
```python
if list1 and list2:
    if list1.val < list2.val:
        tail.next = list1; list1 = list1.next
    else:
        tail.next = list2; list2 = list2.next
    tail = tail.next
if list1: tail.next = list1
if list2: tail.next = list2
return dummy.next
```
Complexity: Time **O(n+m)**; Space **O(1)** (the dummy is a constant). (Medium: https://sawdeepa.medium.com/leetcode-21-merge-two-sorted-l-509e3b3c5cae; AlgoMonster.)

<figure class="dg">
<svg viewBox="0 0 470 312" role="img" aria-label="Merging list1 1, 2, 4 with list2 1, 3, 4. The result is dummy, then 1 from list1, 1 from list2, 2 from list1, 3 from list2, 4 from list1, and the leftover 4 from list2 attached at the end."><title>Merging list1 1, 2, 4 with list2 1, 3, 4. The result is dummy, then 1 from list1, 1 from list2, 2 from list1, 3 from list2, 4 from list1, and the leftover 4 from list2 attached at the end.</title><desc>Each step splices the smaller head after tail; on a tie the list1 node goes first, and the leftover list is attached in one link.</desc>
<defs><marker id="d211a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d211ao" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="20" y="36">list1</text>
<rect class="bxa" x="90" y="16" width="40" height="30" rx="4"/>
<text class="mono" x="110" y="36" text-anchor="middle">1</text>
<path class="ln" d="M130,31 H158" marker-end="url(#d211a)"/>
<rect class="bxa" x="160" y="16" width="40" height="30" rx="4"/>
<text class="mono" x="180" y="36" text-anchor="middle">2</text>
<path class="ln" d="M200,31 H228" marker-end="url(#d211a)"/>
<rect class="bxa" x="230" y="16" width="40" height="30" rx="4"/>
<text class="mono" x="250" y="36" text-anchor="middle">4</text>
<text class="s" x="20" y="84">list2</text>
<rect class="bx" x="90" y="64" width="40" height="30" rx="4"/>
<text class="mono" x="110" y="84" text-anchor="middle">1</text>
<path class="ln" d="M130,79 H158" marker-end="url(#d211a)"/>
<rect class="bx" x="160" y="64" width="40" height="30" rx="4"/>
<text class="mono" x="180" y="84" text-anchor="middle">3</text>
<path class="ln" d="M200,79 H228" marker-end="url(#d211a)"/>
<rect class="bx" x="230" y="64" width="40" height="30" rx="4"/>
<text class="mono" x="250" y="84" text-anchor="middle">4</text>
<text class="h" x="20" y="140">Take the smaller head each time (&lt;= on a tie)</text>
<rect class="bx" x="20" y="176" width="56" height="30" rx="4"/>
<text class="s" x="48" y="196" text-anchor="middle">dummy</text>
<path class="ln" d="M76,191 H92" marker-end="url(#d211a)"/>
<rect class="bxa" x="94" y="176" width="40" height="30" rx="4"/>
<text class="mono" x="114" y="196" text-anchor="middle">1</text>
<text class="s ac" x="114" y="224" text-anchor="middle">L1</text>
<path class="ln" d="M134,191 H150" marker-end="url(#d211a)"/>
<text class="s m" x="114" y="168" text-anchor="middle">1</text>
<rect class="bx" x="152" y="176" width="40" height="30" rx="4"/>
<text class="mono" x="172" y="196" text-anchor="middle">1</text>
<text class="s m" x="172" y="224" text-anchor="middle">L2</text>
<path class="ln" d="M192,191 H208" marker-end="url(#d211a)"/>
<text class="s m" x="172" y="168" text-anchor="middle">2</text>
<rect class="bxa" x="210" y="176" width="40" height="30" rx="4"/>
<text class="mono" x="230" y="196" text-anchor="middle">2</text>
<text class="s ac" x="230" y="224" text-anchor="middle">L1</text>
<path class="ln" d="M250,191 H266" marker-end="url(#d211a)"/>
<text class="s m" x="230" y="168" text-anchor="middle">3</text>
<rect class="bx" x="268" y="176" width="40" height="30" rx="4"/>
<text class="mono" x="288" y="196" text-anchor="middle">3</text>
<text class="s m" x="288" y="224" text-anchor="middle">L2</text>
<path class="ln" d="M308,191 H324" marker-end="url(#d211a)"/>
<text class="s m" x="288" y="168" text-anchor="middle">4</text>
<rect class="bxa" x="326" y="176" width="40" height="30" rx="4"/>
<text class="mono" x="346" y="196" text-anchor="middle">4</text>
<text class="s ac" x="346" y="224" text-anchor="middle">L1</text>
<path class="lo" d="M366,191 H382" marker-end="url(#d211ao)"/>
<text class="s m" x="346" y="168" text-anchor="middle">5</text>
<rect class="bx" x="384" y="176" width="40" height="30" rx="4"/>
<text class="mono" x="404" y="196" text-anchor="middle">4</text>
<text class="s m" x="404" y="224" text-anchor="middle">L2</text>
<text class="s m" x="404" y="168" text-anchor="middle">rest</text>
<text class="s" x="20" y="256">Steps 1 to 5 compare two heads. Then list1 is empty,</text>
<text class="s" x="20" y="274">so tail.next = list2 attaches the last 4 (highlighted link).</text>
<text class="s ok" x="20" y="300">Tie 1 vs 1: the list1 node goes first (stable).</text>
</svg>
<figcaption>Each step splices the smaller head after tail; on a tie the list1 node goes first, and the leftover list is attached in one link.</figcaption>
</figure>

## Pitfalls

1. **Stack overflow on very long lists** (recursive): "the recursion depth equals the total number of nodes ... Python has a default recursion limit (usually around 1000)." Fix: iterative dummy. (AlgoMonster.)
2. **Destroying the input lists:** the recursive method "modifies the original linked lists by changing their `next` pointers. After merging, the original lists are destroyed and cannot be used independently." If the caller must keep them, build new nodes instead of reusing. (AlgoMonster.)
3. **Stability on equal values** — the subtle one. "The solution uses `<=`, so when two heads have equal values the node from list1 is taken first. Writing `<` instead still produces a correctly sorted list ... The difference is stability: with `<`, equal nodes from list2 come before those from list1. For plain integers the result looks identical, but if nodes carry extra data (records sorted by a key), a stable merge keeps equal keys in their original list order. Merge sort relies on this property. Best Practice: Use `<=`." (AlgoMonster.)

## The generalization: merge **k** sorted lists (LeetCode 23)

The two-list merge is the building block. Scale it to k lists with a **min-heap**: keep the k current heads in the heap; always pop the smallest, splice it into the result, and push its `next`. "Always have the smallest node available at the top of the heap." (AlgoMap: https://algomap.io/problems/merge-k-sorted-lists.)

```python
def mergeKLists(self, lists):
    heap = []
    for i, node in enumerate(lists):
        if node:
            heapq.heappush(heap, (node.val, i, node))   # i breaks value ties
    D = ListNode(); cur = D
    while heap:
        val, i, node = heapq.heappop(heap)
        cur.next = node; cur = node
        if node.next:
            heapq.heappush(heap, (node.val, i, node.next))
    return D.next
```
- *Why the `(val, i, node)` tuple:* the index `i` breaks ties so the heap never compares two `ListNode` objects against each other when values are equal.
- *Complexity:* Time **O(N log k)** (each of N nodes is pushed and popped once, O(log k) each); Space **O(k)** (the heap holds at most k nodes). (AlgoMap.)
- *Alternative:* **divide and conquer** — recursively pair-merge the k lists using the two-list merge; also **O(N log k)** and "often more memory-efficient in languages with heavier heap implementations." (AlgoMap.)

<figure class="dg">
<svg viewBox="0 0 420 292" role="img" aria-label="Four sorted lists are merged in pairs: L1 with L2 and L3 with L4, then the two results are merged. That is log2 of 4, or 2, rounds, and each round handles all N nodes."><title>Four sorted lists are merged in pairs: L1 with L2 and L3 with L4, then the two results are merged. That is log2 of 4, or 2, rounds, and each round handles all N nodes.</title><desc>Divide and conquer merges the lists in pairs, so there are only log k rounds of two-list merges.</desc>
<defs><marker id="d211c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">k = 4 sorted lists, N nodes in total</text>
<rect class="bx" x="20" y="36" width="80" height="30" rx="4"/>
<text class="mono" x="60" y="56" text-anchor="middle">L1</text>
<rect class="bx" x="120" y="36" width="80" height="30" rx="4"/>
<text class="mono" x="160" y="56" text-anchor="middle">L2</text>
<rect class="bx" x="220" y="36" width="80" height="30" rx="4"/>
<text class="mono" x="260" y="56" text-anchor="middle">L3</text>
<rect class="bx" x="320" y="36" width="80" height="30" rx="4"/>
<text class="mono" x="360" y="56" text-anchor="middle">L4</text>
<rect class="bxa" x="70" y="116" width="80" height="30" rx="4"/>
<text class="mono" x="110" y="136" text-anchor="middle">L1+L2</text>
<path class="ln" d="M60.0,66 L110.0,114" marker-end="url(#d211c)"/>
<path class="ln" d="M160.0,66 L110.0,114" marker-end="url(#d211c)"/>
<rect class="bxa" x="270" y="116" width="80" height="30" rx="4"/>
<text class="mono" x="310" y="136" text-anchor="middle">L3+L4</text>
<path class="ln" d="M260.0,66 L310.0,114" marker-end="url(#d211c)"/>
<path class="ln" d="M360.0,66 L310.0,114" marker-end="url(#d211c)"/>
<rect class="bxo" x="170" y="196" width="80" height="30" rx="4"/>
<text class="mono" x="210" y="216" text-anchor="middle">all 4</text>
<path class="ln" d="M110.0,146 L210,194" marker-end="url(#d211c)"/>
<path class="ln" d="M310.0,146 L210,194" marker-end="url(#d211c)"/>
<text class="s" x="20" y="260">2 rounds = log₂ 4. Each round moves all N nodes once.</text>
<text class="s ok" x="20" y="280">Total: O(N log k), like the heap.</text>
</svg>
<figcaption>Divide and conquer merges the lists in pairs, so there are only log k rounds of two-list merges.</figcaption>
</figure>

## The single fact

**Merging two sorted lists is "take the smaller of the two heads, splice it in, advance that pointer, repeat; when one list empties, attach the other whole" — O(m+n) time. You can do it recursively (clean, but O(m+n) stack, and it destroys the input lists) or iteratively with a dummy + tail pointer (O(1) space, the interview safe default). The three real bugs are stack overflow on long lists, destroying the inputs, and, the subtle one, stability: use `<=` so list1's equal-valued nodes precede list2's (merge sort depends on that). The whole thing generalizes to k sorted lists by keeping the k heads in a min-heap and splicing the pop — O(N log k) time, O(k) space, or divide-and-conquer with the same bound — because the two-list splice is the atomic operation and the heap just decides which two lists to splice next.**

## What is still missing
- A **worked k-merge trace** (e.g., 3 lists) showing the heap contents after each pop — the AlgoMap page explains the method but not a concrete heap-state trace. (Lab work.)
- A **divide-and-conquer k-merge implementation** with code — described in one sentence by AlgoMap, not coded. (Lab work.)
- **Merge by key/record (stability in practice)** with a concrete example where `<` vs `<=` visibly reorders equal keys. (AlgoMonster names it; no source here demonstrates it. Lab work.)
- The next item: 213 "LRU cache design."

## Next targets
- Item 213: "LRU cache design"
- Item 214: "Stack fundamentals"

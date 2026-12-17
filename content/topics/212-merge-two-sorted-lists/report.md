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

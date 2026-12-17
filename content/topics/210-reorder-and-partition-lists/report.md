# 210 — Reorder and partition lists

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

This item covers three closely related in-place link-manipulation problems on a **singly linked list**:

| # | Problem | What it groups | Split rule |
|---|---|---|---|
| 143 | **Reorder List** | by *position* (start vs end) | first half forward, second half backward, alternate |
| 86 | **Partition List** | by *value* | values `< x` before values `≥ x` |
| 328 | **Odd Even Linked List** | by *position* (odd vs even index) | odd-indexed nodes, then even-indexed nodes |

All three share the same skeleton and the same two non-negotiables: **no new nodes** (re-link the existing nodes; only pointers change), and **preserve the relative order within each group**. They all run in **O(n) time, O(1) extra space** — a single (or two) passes with a constant number of pointers. The difference between them is *which* pointer technique you use to build the two groups and then reconnect them.

The unifying insight (AlgoMonster on Partition 86): "The solution uses two pointers (or dummy nodes) to build two separate linked lists ... We traverse the original list once, appending each node to the appropriate list. At the end, we connect the 'before' list to the 'after' list." That "two groups, then reconnect" is the pattern all three solve.

## 143 — Reorder List: L0 → Ln → L1 → Ln-1

"reorder the list **in-place** such that the nodes are reordered to form the following pattern: 1st node -> last node -> 2nd node -> 2nd to last node -> 3rd node ..." (Hello Interview). "You need to rearrange it to follow this pattern: L0 → Ln → L1 → Ln-1 → L2 → Ln-2 → ..." The examples: `1 → 2 → 3 → 4` → `1 → 4 → 2 → 3`; `1 → 2 → 3 → 4 → 5` → `1 → 5 → 2 → 4 → 3`.

**The three-step decomposition** (AlgoMonster): "This breaks down a complex reordering problem into three well-known, simple operations on linked lists."
1. **Find the middle** with fast/slow pointers (slow 1 step, fast 2 steps).
2. **Reverse the second half** starting from the node after the middle.
3. **Merge alternately** — weave the forward first half with the reversed (backward) second half.

The intuition: "we're essentially weaving together two sequences - the first half of the list going forward (L0, L1, L2...) and the second half going backward (Ln, Ln-1, Ln-2...)."

**Worked trace** (`1→2→3→4→5`):
- *Find middle:* slow=fast=1; slow=2,fast=3; slow=3,fast=5 (stop, fast.next null). Middle = 3.
- *Split + reverse second half:* split into `1→2→3` and `4→5`; reverse `4→5` → `5→4→null`.
- *Merge:* insert 5 after 1 → `1→5→2→3`; insert 4 after 2 → `1→5→2→4→3`. Done.

**The Python code** (AlgoMonster / Hello Interview — two independent implementations agree):
```python
def reorderList(head):
    if not head or not head.next:      # edge: empty or single node
        return head
    # 1. find middle (safe split: first half >= second half)
    slow = fast = head
    while fast.next and fast.next.next:
        slow = slow.next
        fast = fast.next.next
    # 2. reverse second half + cut
    second = reverse_list(slow.next)
    slow.next = None
    # 3. merge alternately (save both successors before rewiring)
    cur = head
    while second:
        first_next  = cur.next
        second_next = second.next
        cur.next  = second
        second.next = first_next
        cur  = first_next
        second = second_next
```
**Complexity:** O(n) time (three O(n/2) phases), **O(1) space**.

**The four reorder-specific pitfalls** (AlgoMonster):
1. **Split point** — the merge loop runs `while pre`, inserting one second-half node per first-half node, so the first half must be at least as long as the second. The two *safe* loop conditions are `while fast.next and fast.next.next:` (splits `1→2→3→4` into `1→2`/`3→4`) or `while fast and fast.next:` (splits into `1→2→3`/`4`); both give the right answer. Moving the split earlier makes the second half longer and a node gets dropped.
2. **Forgetting to disconnect** — omitting `slow.next = None` "creates a cycle ... Without disconnecting, the first half still points to the second half, which gets reversed. This creates a circular reference that leads to infinite loops during merging."
3. **Incorrect merge pointer movement** — after inserting the second-half node, the original `cur.next` lives at `pre.next`; advancing to the wrong pointer "skips the newly inserted node." Fix: save `first_next` and `second_next` *before* rewiring (Hello Interview's form), or advance via `cur = pre.next`.
4. **Empty/single-node edge** — `if not head or not head.next: return`; without it, `fast.next` is read on `None`.

## 86 — Partition List: values `< x` before `≥ x`, order preserved

"all nodes with values less than x come before nodes with values greater than or equal to x. Importantly, you must preserve the original relative order of the nodes in each of the two partitions." And the constraint: "do not create new list nodes; just change the links between nodes." The `< x` vs `≥ x` split is the boundary: **equal values go to the after side**.

**The two-dummy-node method** (AlgoMap, 5 steps):
1. Initialize two dummy heads — `before_head` (for `< x`) and `after_head` (for `≥ x`) — which "help simplify edge cases, such as when all nodes are less than or greater than x."
2. Two tail pointers `before`/`after` start at the dummies.
3. Traverse once: `if current.val < x` append to before, else append to after; advance the matching tail.
4. Connect: `after.next = None` (terminate the after list); `before.next = after_head.next` (before → first real after node).
5. Return `before_head.next`.

```python
def partition(self, head, x):
    before_head = ListNode(0); after_head = ListNode(0)
    before, after = before_head, after_head
    current = head
    while current:
        if current.val < x:
            before.next = current; before = before.next
        else:
            after.next = current; after = after.next
        current = current.next
    after.next = None
    before.next = after_head.next
    return before_head.next
```
**Worked** (`[1,4,3,2,5,2]`, x=3): before = `1→2→2`, after = `4→3→5`; connect → **`[1,2,2,4,3,5]`**. **Complexity:** O(n) time, **O(1) space**; the brute force (two arrays) is O(n) time but O(n) space and would copy nodes, which is forbidden.

## 328 — Odd Even Linked List: odd indices, then even indices

"group all the nodes with odd indices together followed by the nodes with even indices, and return the reordered list. The first node is considered odd, and the second node is even, and so on." Note: **odd/even here is the position (index), not the value.** Examples: `[1,2,3,4,5]` → `[1,3,5,2,4]`; `[2,1,3,5,6,4,7]` → `[2,3,6,7,1,5,4]`. The relative order inside each group stays.

**The two-group + reconnect method** (Interviewing.io), but with pointers that **advance by two** (not one) so each group keeps its own internal order: "initializing two pointers: one for odd nodes and one for even nodes. Initially, the odd pointer will point to the head ... and the even pointer will point to the next node. We'll also keep track of the head of the even list to connect it later. ... advancing the odd pointer by two steps and the even pointer by two steps in each iteration." Then "merge the even list after the odd list by linking the last node of the odd group to the head of the even group." Two subtleties: save the **even head** up front (it would be lost if only tails were tracked), and null the odd group's last node's next before pointing it at the even head (avoids a cycle). **Complexity:** O(n) time, O(1) space.

## The common pattern (why these belong together)

All three are the same shape — **build two groups in one pass with O(1) pointers, then reconnect with one link**:
- **Reorder (143):** two groups = first half (forward) + reversed second half (backward); reconnect by *alternating* (merge).
- **Partition (86):** two groups = values `< x` + values `≥ x`; reconnect by *gluing* before-head to after-head; two dummy nodes kill the empty/all-one-side edge cases.
- **Odd-Even (328):** two groups = odd-indexed + even-indexed; reconnect by *gluing* odd-tail to saved even-head; pointers step by two to preserve intra-group order.

The shared discipline: **save the rest before you break a link** (the same law from 208/209), cut before reversing (208's cycle pitfall shows up here too), and guard the empty/single-node edge. The three "two-pointer" flavors are the same pointer skill pointing at different grouping criteria.

## What is still missing
- A **worked odd-even trace** on `[1,2,3,4,5]` showing the odd/even heads and the final reconnect link by link (the source states the method; the code is behind a JS tab). (Lab work.)
- **Stable vs unstable partition** and the *value*-based even/odd variant (a different, harder problem) — out of scope here; 328 is index-based. (Lab / follow-up.)
- A **single unified code skeleton** that parameterizes the "which two groups + which reconnect" so the three problems become one function (lab synthesis).
- The next item: 211 "Copy list with random pointer."

## Next targets
- Item 211: "Copy list with random pointer"
- Item 212: "Merge two sorted lists"

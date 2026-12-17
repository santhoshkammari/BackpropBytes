# 208 — Reverse a linked list

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Reversing a linked list means **flipping every arrow** so that the list points the other way. "In a singly linked list, each node contains a value and a pointer to the next node. The reversal means that all the arrows pointing from one node to the next should be flipped in the opposite direction." (AlgoMonster: https://algo.monster/liteproblems/206). The problem: given the head, reverse in place and return the **new head**. `1 -> 2 -> 3 -> 4 -> 5` → `5 -> 4 -> 3 -> 2 -> 1`; `1 -> 2` → `2 -> 1`; `1` → `1`; empty → empty. Constraints: 0–5000 nodes (LeetCode 206).

The fundamental fact that shapes the whole solution: **a singly linked list only gives sequential access — you can only walk head→tail.** "We'll need to visit each node at least once, so our solution space is limited to a linear traversal." (Interviewing.io: https://interviewing.io/questions/reverse-linked-list). So any method is a single forward walk that rewires each node's `next` to point at its parent, and the **one invariant** that makes all of them work is:

> **Save the rest of the list before you break the link.** Once you set `cur.next = prev`, the path to the unvisited suffix is gone. Every method fails if it rewrites a pointer before capturing where it was going.

## Method 1 — the 3-pointer flip (the standard iterative answer)

The tightest form (BitBootcamp): three pointers do the whole job — `prev` (the reversed part), `cur` (the node being flipped), `nxt` (the rest). "Walk the list once and flip one arrow per step." (BitBootcamp: https://bitbootcamp.com/problems/reverse-linked-list)

```python
def reverse_list(head):
    prev, cur = None, head
    while cur:
        nxt = cur.next      # save the rest before breaking the link
        cur.next = prev     # flip one arrow
        prev, cur = cur, nxt
    return prev             # old tail is the new head
```

Step by step: (1) `prev = None`, `cur = head`; (2) while `cur` is not None, save `nxt = cur.next`; (3) flip `cur.next = prev`; (4) `prev = cur`, `cur = nxt`; (5) when `cur` is None, `prev` is the new head. "At each iteration, we assign the current node's `next` pointer to the node at `prev` (reversing the reference). We then iterate forward by pointing `prev` to the current node and `curr` to the original `next` node." (Interviewing.io.)

**Why it works:** you build the reversed prefix behind you. `prev` always points at the head of the already-reversed part; by the time the loop ends, `prev` is the last original node — the old tail, now the head. "The old tail is the new head."

**Complexity:** Time O(n) (one visit per node), Space **O(1)** (three pointers). "Each node is visited once and only three pointers are kept, whatever the list length." (BitBootcamp.)

## Method 2 — head insertion onto a dummy node (AlgoMonster's alternative)

A second iterative strategy: instead of flipping in place, **build a new (reversed) list by always inserting each node at the front** of a list anchored by a dummy node. "The solution uses a head insertion technique with a dummy node." The intuition is a **stack of papers**: "take papers from the top of the original stack and place them one by one onto a new stack. The first paper from the original becomes the last in the new stack, and the last paper from the original becomes the first." (AlgoMonster.)

```python
def reverse_list(head):
    dummy = Node()          # consistent anchor; dummy.next is always the current head
    cur = head
    while cur:
        nxt = cur.next          # save the rest FIRST
        cur.next = dummy.next   # point cur at the existing reversed portion
        dummy.next = cur        # make dummy point at cur (insert at front)
        cur = nxt
    return dummy.next          # new head
```

Worked on `1 -> 2 -> 3`: iter 1 → `dummy -> 1`; iter 2 → `dummy -> 2 -> 1`; iter 3 → `dummy -> 3 -> 2 -> 1`; return `dummy.next` = node 3. The dummy node "eliminates edge cases. We don't need special handling for an empty list or the first node — `dummy.next` always points to the current head of our reversed portion." Complexity O(n) time, O(1) space.

**The order matters here** (a distinct bug from Method 1): if you set `dummy.next = cur` *before* `cur.next = dummy.next`, then when you later do `cur.next = dummy.next` you set it to *itself* — a **self-loop**. Correct order: set `cur.next = dummy.next` first, then `dummy.next = cur`. (AlgoMonster pitfall #2.)

## Method 3 — recursive (post-order), the call-stack does the flip

"Since a linked list is an inherently recursive data structure, it makes sense that we can employ a recursive approach. Let's consider a post-order recursive traversal to reverse the list." "The key here is to recurse on each subsequent node until the last node is reached, and then update the `next` pointers as each execution pops off the call stack." (Interviewing.io.)

The rule: recurse past the tail (base case = null / one-node list), then on the unwind, make the current node's child point back to the current node and set `head.next = None`. BitBootcamp's one-liner: "Reverse the rest of the list starting at head.next, then set head.next.next = head and head.next = None, and return the head of the reversed rest. The base case is an empty or one-node list."

```python
def reverse_list(head):
    if not head or not head.next:      # base case: empty or one node
        return head
    new_head = reverse_list(head.next)
    head.next.next = head             # the node that was after head now points back
    head.next = None                  # the old head is now the tail
    return new_head
```

**Complexity:** Time O(n), but Space **O(n)** — "recursion requires linear space on the call stack to maintain a reference to each execution context." (Interviewing.io.) ⚠️ *Note the source's own inconsistency:* interviewing.io's FAQ says "The recursive approach requires constant space, and the iterative approach requires O(n) space" — that is **backwards**; the article's own body and BitBootcamp's FAQ correctly state recursive = O(n) space, iterative = O(1) space. The corrected numbers are used throughout this report.

## The three pitfalls (across all methods)

The mistakes cluster around the same root — **rewriting a pointer before you captured where the list continues**.

1. **Lose the rest of the list** (cut it off): setting `cur.next = prev` (or `dummy.next = cur`) before saving the original `next`. "Because `current.next` was overwritten before its original value was saved, the first iteration sets `current` to `None` and the loop stops. For `1 -> 2 -> 3` the function returns just `1`, and nodes 2 and 3 are lost." (AlgoMonster pitfall #1 / BitBootcamp mistake #1.) Fix: save `nxt = cur.next` **first**.
2. **Wrong update order → self-loop / broken structure**: in head-insertion, setting `dummy.next = cur` before `cur.next = dummy.next` "creates a self-loop because `dummy_node.next` is already pointing to `current`." (AlgoMonster pitfall #2.)
3. **Return the wrong head / miss the tail null:** "Returning `head` at the end; after reversal the old head is the tail, and the new head is `prev`." (BitBootcamp mistake #2.) And in the recursive version, "forgetting `head.next = None`, which leaves a two-node cycle at the end of the list." (BitBootcamp mistake #3.)

## Why reverse a list at all (the motivation)

Reversal isn't a toy — three real uses (Interviewing.io FAQ):
1. **Performance:** searching a sorted list for a value at the end — reverse so you start at the cheap end.
2. **UX:** reversing sort order of a message list.
3. **Backward traversal:** browser/operation history stored as a list, traversed backward along the same path.

## Where it goes next (the follow-up family)

"This checks careful pointer handling under pressure, and it is a **building block for harder problems such as Reorder List, Palindrome Linked List and Reverse Nodes in k-Group**." (BitBootcamp.) The follow-ups reuse the same three-pointer flip:
- **Reverse Linked List II** (LeetCode 92) — reverse only a segment: "Walk to the node before position left, reverse the next right − left + 1 nodes with the same three-pointer loop, then reconnect both ends." (BitBootcamp FAQ.)
- **Reorder List**, **Palindrome Linked List**, **Reverse Nodes in k-Group** — all built from reverse + link rewiring.

## The single fact

**Reversing a singly linked list is one forward walk that flips each node's `next` to point at its parent, and the only law that matters is: capture the rest of the list before you break the link. There are three forms of that walk — (1) the 3-pointer flip (`prev/cur/nxt`, flip `cur.next=prev`, advance; O(n) time O(1) space, returns the old tail as head), (2) head-insertion onto a dummy node (build the reversed list by always pushing to the front; O(n)/O(1); the dummy node treats empty/single/multi uniformly), and (3) a post-order recursion (recurse to the tail, flip on the unwind; O(n) time but O(n) call-stack space). All three fail in the same two ways — overwriting a pointer before saving the suffix (losing nodes) and setting pointers in the wrong order (self-loop), plus returning the old head instead of the new one / forgetting `head.next=None` (leaves a cycle). The head/tail swap is the essence: the old tail (next==null) becomes the head and the old head becomes the tail (next==null). It's a building block for Reverse II (reverse a segment: walk to before-left, flip the segment, reconnect), Reorder List, Palindrome Linked List, and k-Group — the entire linked-list pointer-manipulation family hangs off this one move.**

## What is still missing

- A **worked 3-pointer trace** on `1->2->3` showing `prev/cur/nxt` values after each of the 3 iterations (the invariant: `prev` is always the head of the reversed prefix). (Lab work; the interview walkthroughs reference diagrams not preserved in text.)
- A **doubly-linked-list reversal** (trivial — walk and swap `next`/`prev` on each node, O(n)/O(1), no pointer-losing danger because both links survive) — the contrast that shows why the singly version needs the save-first invariant. (Lab work; the Wikipedia doubly note covers the layout.)
- A **segment reversal (Reverse II) in code** — described in the FAQ, not implemented. (Lab work / follow-up item 209+ territory.)
- The next item: 209 "Remove Nth node from end."

## Next targets

- Item 209: "Remove Nth node from end"
- Item 210: "Reorder and partition lists"

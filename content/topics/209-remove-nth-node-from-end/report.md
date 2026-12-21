# 209 — Remove Nth node from end

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Given the head of a singly linked list and an integer `n`, remove the n-th node from the end and return the (possibly new) head. `[1,2,3,4,5], n=2` → `[1,2,3,5]`; `[1], n=1` → `[]`; `[1,2], n=1` → `[1]`; if `n` equals the length, remove the head. The whole problem is one idea: **you can only delete a node by rewiring its predecessor** (in a singly list a node has no pointer back to its parent), so the task becomes **locate the node right before the target**, then bypass it: "If we have a pointer to that node current, we can delete node 2 by setting current.next = current.next.next, which removes node 2 from the list (as no nodes point to it)." (Hello Interview: https://www.hellointerview.com/learn/code/linked-list/remove-nth-node-from-end-of-list). The Wikipedia deletion operation is exactly this bypass: `node.next := node.next.next` (and `list.firstNode := list.firstNode.next` for the head case). So the entire item is "find the predecessor; then `removeAfter(predecessor)`."

The core technique is the **two-pointer gap**: keep `fast` and `slow` a fixed gap apart; when `fast` falls off the end, `slow` is exactly at the predecessor of the n-th-from-end node. "Maintaining a constant gap of `n` nodes between two pointers turns 'n-th from the end' into a single pass — when the leading pointer falls off the end, the trailing pointer is exactly at the predecessor we need." (AlgoMonster: https://algo.monster/liteproblems/19).

## The two-pointer + dummy solution (the canonical answer)

The runner-on-a-track intuition: "if we have two runners on a track, and one runner starts n steps ahead of the other, when the first runner reaches the finish line, where would the second runner be? The second runner would be exactly n steps behind the finish line." (AlgoMonster.) We want `slow` to stop at the node *before* the target, because that node's `next` is what we rewire.

```python
def removeNthFromEnd(head, n):
    dummy = ListNode(0)
    dummy.next = head
    fast, slow = dummy, dummy
    for _ in range(n):          # make a gap of n
        fast = fast.next
    while fast.next:            # walk until fast is at the last node
        fast = fast.next
        slow = slow.next
    slow.next = slow.next.next  # bypass the target
    return dummy.next
```

Why the gap is n and why the loop is `while fast.next`: after `fast` jumps n steps ahead of `slow`, moving them together preserves the n-gap. When `fast` sits on the *last* node, `slow` is n positions before it — i.e., on the node just before the n-th-from-end target. "When `fast.next` becomes `None` (meaning `fast` is at the last node), the `slow` pointer will be positioned right before the node that needs to be removed." (AlgoMonster.)

**The dummy node** is what makes the head-removal case uniform: "The dummy node technique emerges from considering the edge case where we need to remove the head itself (when the list has exactly n nodes). Without a dummy node, we'd need special handling for this case. By adding a dummy node before the head, we ensure there's always a predecessor node, making our logic uniform for all cases." (AlgoMonster.) Removing the head is just `dummy.next = dummy.next.next` with `dummy` as the predecessor; there's no special `if`.

<figure class="dg">
<svg viewBox="0 0 400 198" role="img" aria-label="List 1, 2, 3 with n equal to 3. After the n-jump fast is on node 3, the last node, so the loop does not run and slow stays on dummy. dummy.next is set to node 2, which removes the head."><title>List 1, 2, 3 with n equal to 3. After the n-jump fast is on node 3, the last node, so the loop does not run and slow stays on dummy. dummy.next is set to node 2, which removes the head.</title><desc>When the target is the head, slow stops on the dummy node, so the same bypass line removes the head with no special case.</desc>
<defs><marker id="d208a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d208ao" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">[1,2,3], n = 3: remove the head</text>
<rect class="bxo" x="20" y="56" width="56" height="28" rx="4"/>
<text class="s" x="48" y="75" text-anchor="middle">dummy</text>
<path class="ln dash" d="M76,70 H96" marker-end="url(#d208a)"/>
<rect class="bxw dash" x="98" y="56" width="40" height="28" rx="4"/>
<text class="mono m" x="118" y="75" text-anchor="middle">1</text>
<path class="ln dash" d="M138,70 H158" marker-end="url(#d208a)"/>
<rect class="bx" x="160" y="56" width="40" height="28" rx="4"/>
<text class="mono" x="180" y="75" text-anchor="middle">2</text>
<path class="ln" d="M200,70 H220" marker-end="url(#d208a)"/>
<rect class="bxa" x="222" y="56" width="40" height="28" rx="4"/>
<text class="mono" x="242" y="75" text-anchor="middle">3</text>
<text class="s m" x="268" y="74">None</text>
<text class="s ok" x="48" y="104" text-anchor="middle">slow</text>
<text class="s ac" x="242" y="104" text-anchor="middle">fast</text>
<path class="lo" d="M48.0,54 C48.0,30 180.0,30 180.0,52" marker-end="url(#d208ao)"/>
<text class="s" x="20" y="140">n-jump puts fast on 3. fast.next is None,</text>
<text class="s" x="20" y="158">so the loop runs 0 times: slow stays on dummy.</text>
<text class="s ok" x="20" y="184">dummy.next = dummy.next.next → return [2, 3]</text>
</svg>
<figcaption>When the target is the head, slow stops on the dummy node, so the same bypass line removes the head with no special case.</figcaption>
</figure>

**Worked trace** (`1->2->3->4->5`, n=2): dummy→1→2→3→4→5, fast=slow=dummy. Fast jumps 2 → fast@2, slow@dummy. Walk together: fast@3/slow@1; fast@4/slow@2; fast@5/slow@3; now `fast.next` is None, stop. slow@3, `slow.next`=4 (target). `slow.next=slow.next.next` → 3→5. Return `dummy.next` → `1->2->3->5`. (AlgoMonster walkthrough.)

<figure class="dg">
<svg viewBox="0 0 440 428" role="img" aria-label="Trace on 1 to 5 with n equal to 2. After the jump, slow is on dummy and fast on 2. They walk together: 1 and 3, 2 and 4, 3 and 5. fast.next is None, so stop. slow is on 3, and 3.next is set to 5, removing 4."><title>Trace on 1 to 5 with n equal to 2. After the jump, slow is on dummy and fast on 2. They walk together: 1 and 3, 2 and 4, 3 and 5. fast.next is None, so stop. slow is on 3, and 3.next is set to 5, removing 4.</title><desc>The gap between slow and fast stays 2 nodes; when fast reaches the last node, slow is on 3, the node just before the target 4.</desc>
<defs><marker id="d208b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d208bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="18">after the n-jump (n = 2)</text>
<rect class="bxo" x="20" y="26" width="56" height="28" rx="4"/>
<text class="s" x="48" y="45" text-anchor="middle">dummy</text>
<path class="ln" d="M76,40 H96" marker-end="url(#d208b)"/>
<rect class="bx" x="98" y="26" width="40" height="28" rx="4"/>
<text class="mono" x="118" y="45" text-anchor="middle">1</text>
<path class="ln" d="M138,40 H158" marker-end="url(#d208b)"/>
<rect class="bxa" x="160" y="26" width="40" height="28" rx="4"/>
<text class="mono" x="180" y="45" text-anchor="middle">2</text>
<path class="ln" d="M200,40 H220" marker-end="url(#d208b)"/>
<rect class="bx" x="222" y="26" width="40" height="28" rx="4"/>
<text class="mono" x="242" y="45" text-anchor="middle">3</text>
<path class="ln" d="M262,40 H282" marker-end="url(#d208b)"/>
<rect class="bx" x="284" y="26" width="40" height="28" rx="4"/>
<text class="mono" x="304" y="45" text-anchor="middle">4</text>
<path class="ln" d="M324,40 H344" marker-end="url(#d208b)"/>
<rect class="bx" x="346" y="26" width="40" height="28" rx="4"/>
<text class="mono" x="366" y="45" text-anchor="middle">5</text>
<text class="s m" x="392" y="44">None</text>
<text class="s ok" x="48" y="74" text-anchor="middle">slow</text>
<text class="s ac" x="180" y="74" text-anchor="middle">fast</text>
<text class="s m" x="20" y="96">walk 1</text>
<rect class="bx" x="20" y="104" width="56" height="28" rx="4"/>
<text class="s" x="48" y="123" text-anchor="middle">dummy</text>
<path class="ln" d="M76,118 H96" marker-end="url(#d208b)"/>
<rect class="bxo" x="98" y="104" width="40" height="28" rx="4"/>
<text class="mono" x="118" y="123" text-anchor="middle">1</text>
<path class="ln" d="M138,118 H158" marker-end="url(#d208b)"/>
<rect class="bx" x="160" y="104" width="40" height="28" rx="4"/>
<text class="mono" x="180" y="123" text-anchor="middle">2</text>
<path class="ln" d="M200,118 H220" marker-end="url(#d208b)"/>
<rect class="bxa" x="222" y="104" width="40" height="28" rx="4"/>
<text class="mono" x="242" y="123" text-anchor="middle">3</text>
<path class="ln" d="M262,118 H282" marker-end="url(#d208b)"/>
<rect class="bx" x="284" y="104" width="40" height="28" rx="4"/>
<text class="mono" x="304" y="123" text-anchor="middle">4</text>
<path class="ln" d="M324,118 H344" marker-end="url(#d208b)"/>
<rect class="bx" x="346" y="104" width="40" height="28" rx="4"/>
<text class="mono" x="366" y="123" text-anchor="middle">5</text>
<text class="s m" x="392" y="122">None</text>
<text class="s ok" x="118" y="152" text-anchor="middle">slow</text>
<text class="s ac" x="242" y="152" text-anchor="middle">fast</text>
<text class="s m" x="20" y="174">walk 2</text>
<rect class="bx" x="20" y="182" width="56" height="28" rx="4"/>
<text class="s" x="48" y="201" text-anchor="middle">dummy</text>
<path class="ln" d="M76,196 H96" marker-end="url(#d208b)"/>
<rect class="bx" x="98" y="182" width="40" height="28" rx="4"/>
<text class="mono" x="118" y="201" text-anchor="middle">1</text>
<path class="ln" d="M138,196 H158" marker-end="url(#d208b)"/>
<rect class="bxo" x="160" y="182" width="40" height="28" rx="4"/>
<text class="mono" x="180" y="201" text-anchor="middle">2</text>
<path class="ln" d="M200,196 H220" marker-end="url(#d208b)"/>
<rect class="bx" x="222" y="182" width="40" height="28" rx="4"/>
<text class="mono" x="242" y="201" text-anchor="middle">3</text>
<path class="ln" d="M262,196 H282" marker-end="url(#d208b)"/>
<rect class="bxa" x="284" y="182" width="40" height="28" rx="4"/>
<text class="mono" x="304" y="201" text-anchor="middle">4</text>
<path class="ln" d="M324,196 H344" marker-end="url(#d208b)"/>
<rect class="bx" x="346" y="182" width="40" height="28" rx="4"/>
<text class="mono" x="366" y="201" text-anchor="middle">5</text>
<text class="s m" x="392" y="200">None</text>
<text class="s ok" x="180" y="230" text-anchor="middle">slow</text>
<text class="s ac" x="304" y="230" text-anchor="middle">fast</text>
<text class="s m" x="20" y="252">walk 3: fast.next is None, stop</text>
<rect class="bx" x="20" y="260" width="56" height="28" rx="4"/>
<text class="s" x="48" y="279" text-anchor="middle">dummy</text>
<path class="ln" d="M76,274 H96" marker-end="url(#d208b)"/>
<rect class="bx" x="98" y="260" width="40" height="28" rx="4"/>
<text class="mono" x="118" y="279" text-anchor="middle">1</text>
<path class="ln" d="M138,274 H158" marker-end="url(#d208b)"/>
<rect class="bx" x="160" y="260" width="40" height="28" rx="4"/>
<text class="mono" x="180" y="279" text-anchor="middle">2</text>
<path class="ln" d="M200,274 H220" marker-end="url(#d208b)"/>
<rect class="bxo" x="222" y="260" width="40" height="28" rx="4"/>
<text class="mono" x="242" y="279" text-anchor="middle">3</text>
<path class="ln" d="M262,274 H282" marker-end="url(#d208b)"/>
<rect class="bx" x="284" y="260" width="40" height="28" rx="4"/>
<text class="mono" x="304" y="279" text-anchor="middle">4</text>
<path class="ln" d="M324,274 H344" marker-end="url(#d208b)"/>
<rect class="bxa" x="346" y="260" width="40" height="28" rx="4"/>
<text class="mono" x="366" y="279" text-anchor="middle">5</text>
<text class="s m" x="392" y="278">None</text>
<text class="s ok" x="242" y="308" text-anchor="middle">slow</text>
<text class="s ac" x="366" y="308" text-anchor="middle">fast</text>
<text class="s m" x="20" y="330">bypass: slow.next = slow.next.next</text>
<rect class="bx" x="20" y="360" width="56" height="28" rx="4"/>
<text class="s" x="48" y="379" text-anchor="middle">dummy</text>
<path class="ln" d="M76,374 H96" marker-end="url(#d208b)"/>
<rect class="bx" x="98" y="360" width="40" height="28" rx="4"/>
<text class="mono" x="118" y="379" text-anchor="middle">1</text>
<path class="ln" d="M138,374 H158" marker-end="url(#d208b)"/>
<rect class="bx" x="160" y="360" width="40" height="28" rx="4"/>
<text class="mono" x="180" y="379" text-anchor="middle">2</text>
<path class="ln" d="M200,374 H220" marker-end="url(#d208b)"/>
<rect class="bxo" x="222" y="360" width="40" height="28" rx="4"/>
<text class="mono" x="242" y="379" text-anchor="middle">3</text>
<path class="ln dash" d="M262,374 H282" marker-end="url(#d208b)"/>
<rect class="bxw dash" x="284" y="360" width="40" height="28" rx="4"/>
<text class="mono m" x="304" y="379" text-anchor="middle">4</text>
<path class="ln dash" d="M324,374 H344" marker-end="url(#d208b)"/>
<rect class="bx" x="346" y="360" width="40" height="28" rx="4"/>
<text class="mono" x="366" y="379" text-anchor="middle">5</text>
<text class="s m" x="392" y="378">None</text>
<path class="lo" d="M242.0,358 C242.0,340 366.0,340 366.0,356" marker-end="url(#d208bo)"/>
<text class="s ok" x="20" y="416">Result: 1 → 2 → 3 → 5</text>
</svg>
<figcaption>The gap between slow and fast stays 2 nodes; when fast reaches the last node, slow is on 3, the node just before the target 4.</figcaption>
</figure>

## Three solutions side by side (Hello Interview's comparison)

Hello Interview frames it as "locate the predecessor" and gives three ways to do that:

| # | Approach | Passes | Space | Head-removal handling |
|---|---|---|---|---|
| 1 | **Find the length**, then walk `length - n` from head | 2 | O(1) | special case: if `target == 0`, return `head.next` |
| 2 | **Two pointers, no dummy** (fast ahead n, then walk) | 1 | O(1) | special case: if `fast is None` after the n-jump, return `head.next` |
| 3 | **Two pointers + dummy** (cleanest) | 1 | O(1) | **none** — dummy is the predecessor |

Solution 1: "traverse the list to find its length... find the node right before the n-th node from the end by traversing length − n − 1 nodes from the head." "We have to handle the special case when n is equal to the length of the list... when n == length, we can remove the head node by returning head.next directly."
Solution 2: "if fast is None after advancing n nodes, we know that n is equal to the length of the list, and we can remove the head node by returning head.next directly."
Solution 3: the dummy version above — "the dummy node ... makes our logic uniform for all cases."

The dummy version is preferred because it **removes the special case** (the head removal) entirely.

## Complexity

Time O(N): the fast pointer walks the whole list once (n-jump + the shared walk ≈ 2N, still O(N)), plus O(1) to bypass. "The fast pointer always traverses the entire list once, taking O(N) time. At worst, when n = 1, the slow pointer traverses to the 2nd to last node, which also takes O(N) time. Removing the n-th node from the end takes O(1) time." (Hello Interview.) Space O(1): two pointers + one dummy node. "We only use a constant amount of extra space for the pointers and allocate one dummy node." (Hello Interview.) This beats the length-counting two-pass method on the constant (one pass vs two) and on clarity (no head special case).

## The pitfalls (the bugs that bite)

1. **Off-by-one in pointer positioning** — the #1 bug. "The gap between the pointers and the loop condition must agree." Two *consistent* pairings, and only two:
   - advance `fast` **n** times, then loop `while fast.next:` (the main solution); or
   - advance `fast` **n+1** times, then loop `while fast:`.
   Getting them mixed removes the wrong node: "With a gap of n and `while fast:`, the loop runs one extra time, so `slow` lands on the target node itself instead of its predecessor. For `1 -> 2 -> 3 -> 4 -> 5` and `n = 2`, `slow` stops at node `4` and the code removes node `5`." (AlgoMonster pitfall #2.)
2. **Not handling head removal** (if you skip the dummy): "When the list has exactly n nodes and we need to remove the head, after advancing fast by n steps, fast becomes None. Trying to access fast.next raises an AttributeError." Fix: dummy node, or an explicit special case. (AlgoMonster pitfall #1.)
3. **Losing the link / invalid values mid-rewire:** "When manipulating linked lists in-place, care must be taken to not use values that have been invalidated in previous assignments." (Wikipedia.) Save what you need before you overwrite.
4. **Memory leak (manual memory):** in C/C++ "forgetting to free the removed node can cause memory leaks" — save `toDelete`, bypass, `delete toDelete`, and free the dummy too. (AlgoMonster pitfall #4.)

<figure class="dg">
<svg viewBox="0 0 440 344" role="img" aria-label="Three loop pairings on 1 to 5 with n equal to 2. Jump n with while fast.next leaves slow on 3, right. Jump n with while fast runs one extra time and leaves slow on 4, so it removes 5, wrong. Jump n plus 1 with while fast leaves slow on 3, right."><title>Three loop pairings on 1 to 5 with n equal to 2. Jump n with while fast.next leaves slow on 3, right. Jump n with while fast runs one extra time and leaves slow on 4, so it removes 5, wrong. Jump n plus 1 with while fast leaves slow on 3, right.</title><desc>The jump size and the loop test must match; mixing them moves slow one node too far and removes the wrong node.</desc>
<defs><marker id="d208c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="18">jump n, loop while fast.next</text>
<rect class="bx" x="20" y="30" width="56" height="28" rx="4"/>
<text class="s" x="48" y="49" text-anchor="middle">dummy</text>
<path class="ln" d="M76,44 H96" marker-end="url(#d208c)"/>
<rect class="bx" x="98" y="30" width="40" height="28" rx="4"/>
<text class="mono" x="118" y="49" text-anchor="middle">1</text>
<path class="ln" d="M138,44 H158" marker-end="url(#d208c)"/>
<rect class="bx" x="160" y="30" width="40" height="28" rx="4"/>
<text class="mono" x="180" y="49" text-anchor="middle">2</text>
<path class="ln" d="M200,44 H220" marker-end="url(#d208c)"/>
<rect class="bxo" x="222" y="30" width="40" height="28" rx="4"/>
<text class="mono" x="242" y="49" text-anchor="middle">3</text>
<path class="ln dash" d="M262,44 H282" marker-end="url(#d208c)"/>
<rect class="bx dash" x="284" y="30" width="40" height="28" rx="4"/>
<text class="mono m" x="304" y="49" text-anchor="middle">4</text>
<path class="ln dash" d="M324,44 H344" marker-end="url(#d208c)"/>
<rect class="bxa" x="346" y="30" width="40" height="28" rx="4"/>
<text class="mono" x="366" y="49" text-anchor="middle">5</text>
<text class="s m" x="392" y="48">None</text>
<text class="s ok" x="242" y="78" text-anchor="middle">slow</text>
<text class="s ac" x="366" y="78" text-anchor="middle">fast</text>
<text class="s ok" x="20" y="102">slow on 3: removes 4 (right)</text>
<text class="h" x="20" y="132">jump n, loop while fast</text>
<rect class="bx" x="20" y="144" width="56" height="28" rx="4"/>
<text class="s" x="48" y="163" text-anchor="middle">dummy</text>
<path class="ln" d="M76,158 H96" marker-end="url(#d208c)"/>
<rect class="bx" x="98" y="144" width="40" height="28" rx="4"/>
<text class="mono" x="118" y="163" text-anchor="middle">1</text>
<path class="ln" d="M138,158 H158" marker-end="url(#d208c)"/>
<rect class="bx" x="160" y="144" width="40" height="28" rx="4"/>
<text class="mono" x="180" y="163" text-anchor="middle">2</text>
<path class="ln" d="M200,158 H220" marker-end="url(#d208c)"/>
<rect class="bx" x="222" y="144" width="40" height="28" rx="4"/>
<text class="mono" x="242" y="163" text-anchor="middle">3</text>
<path class="ln" d="M262,158 H282" marker-end="url(#d208c)"/>
<rect class="bxw" x="284" y="144" width="40" height="28" rx="4"/>
<text class="mono" x="304" y="163" text-anchor="middle">4</text>
<path class="ln dash" d="M324,158 H344" marker-end="url(#d208c)"/>
<rect class="bx dash" x="346" y="144" width="40" height="28" rx="4"/>
<text class="mono m" x="366" y="163" text-anchor="middle">5</text>
<text class="s m" x="392" y="162">None</text>
<text class="s wa" x="304" y="192" text-anchor="middle">slow</text>
<text class="s ac" x="406" y="192" text-anchor="middle">fast</text>
<text class="s wa" x="20" y="216">slow on 4: removes 5 (wrong)</text>
<text class="h" x="20" y="246">jump n+1, loop while fast</text>
<rect class="bx" x="20" y="258" width="56" height="28" rx="4"/>
<text class="s" x="48" y="277" text-anchor="middle">dummy</text>
<path class="ln" d="M76,272 H96" marker-end="url(#d208c)"/>
<rect class="bx" x="98" y="258" width="40" height="28" rx="4"/>
<text class="mono" x="118" y="277" text-anchor="middle">1</text>
<path class="ln" d="M138,272 H158" marker-end="url(#d208c)"/>
<rect class="bx" x="160" y="258" width="40" height="28" rx="4"/>
<text class="mono" x="180" y="277" text-anchor="middle">2</text>
<path class="ln" d="M200,272 H220" marker-end="url(#d208c)"/>
<rect class="bxo" x="222" y="258" width="40" height="28" rx="4"/>
<text class="mono" x="242" y="277" text-anchor="middle">3</text>
<path class="ln dash" d="M262,272 H282" marker-end="url(#d208c)"/>
<rect class="bx dash" x="284" y="258" width="40" height="28" rx="4"/>
<text class="mono m" x="304" y="277" text-anchor="middle">4</text>
<path class="ln dash" d="M324,272 H344" marker-end="url(#d208c)"/>
<rect class="bx" x="346" y="258" width="40" height="28" rx="4"/>
<text class="mono" x="366" y="277" text-anchor="middle">5</text>
<text class="s m" x="392" y="276">None</text>
<text class="s ok" x="242" y="306" text-anchor="middle">slow</text>
<text class="s ac" x="406" y="306" text-anchor="middle">fast</text>
<text class="s ok" x="20" y="330">slow on 3: removes 4 (right)</text>
</svg>
<figcaption>The jump size and the loop test must match; mixing them moves slow one node too far and removes the wrong node.</figcaption>
</figure>

## The single fact

**Removing the n-th node from the end of a singly linked list is a predecessor problem: you can only delete a node by rewiring its predecessor (`node.next = node.next.next`), so the task is to locate the node just before the target in one pass — and the two-pointer gap does exactly that, because holding `fast` exactly `n` nodes ahead of `slow` makes `slow` land on the predecessor the moment `fast` sits on the tail (use `while fast.next` with an n-jump, or equivalently an n+1-jump with `while fast`, and keep the pairing consistent or you remove the wrong node). The dummy node in front of the head makes the head-removal case uniform (no special `if`), which is why it's the canonical answer: one pass, O(N) time, O(1) space, three nodes of bookkeeping (fast, slow, dummy), bypassing `slow.next`. The alternative is count-then-walk (length − n) at the cost of a second pass and a head special case. The four bugs are the off-by-one pointer pairing (the big one), unhandled head removal, using an invalidated pointer mid-rewire, and the C++ memory leak — and it's a building block for the rest of the linked-list family (Reorder List, Palindrome Linked List, k-Group, Cycle detection).**

## What is still missing

- A **worked no-dummy two-pointer trace** showing the `if not fast: return head.next` branch on a head-removal input (e.g. `[1,2,3], n=3`). (Lab work; the Hello Interview viz covers it.)
- A **worked "advance n+1, loop while fast" variant** trace, to make the two consistent pairings concrete. (Lab work.)
- **Remove Nth node in a circular or doubly list** (where "n-th from end" and deletion differ) — out of scope here. (Lab / follow-up.)
- The next item: 210 "Reorder and partition lists."

## Next targets

- Item 210: "Reorder and partition lists"
- Item 211: "Copy list with random pointer"

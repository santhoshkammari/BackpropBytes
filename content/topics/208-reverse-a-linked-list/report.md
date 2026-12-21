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

<figure class="dg">
<svg viewBox="0 0 460 320" role="img" aria-label="Trace of the three-pointer flip on 1, 2, 3. Start: prev is None, cur is 1. After step 1, 1 points to null, prev is 1, cur is 2. After step 2, 2 points to 1, prev is 2, cur is 3. After step 3, 3 points to 2, prev is 3, cur is None. Return 3."><title>Trace of the three-pointer flip on 1, 2, 3. Start: prev is None, cur is 1. After step 1, 1 points to null, prev is 1, cur is 2. After step 2, 2 points to 1, prev is 2, cur is 3. After step 3, 3 points to 2, prev is 3, cur is None. Return 3.</title><desc>Each step flips one arrow to point back; prev always holds the head of the reversed part, so at the end it is the new head.</desc>
<defs><marker id="d207a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d207ak" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="20" y="34">start</text>
<rect class="bxa" x="190" y="14" width="40" height="30" rx="4"/>
<text class="mono" x="210" y="34" text-anchor="middle">1</text>
<rect class="bx" x="280" y="14" width="40" height="30" rx="4"/>
<text class="mono" x="300" y="34" text-anchor="middle">2</text>
<rect class="bx" x="370" y="14" width="40" height="30" rx="4"/>
<text class="mono" x="390" y="34" text-anchor="middle">3</text>
<path class="ln" d="M230,29 H278" marker-end="url(#d207a)"/>
<path class="ln" d="M320,29 H368" marker-end="url(#d207a)"/>
<path class="ln" d="M410,29 H422"/>
<text class="s m" x="424" y="33">null</text>
<text class="s ok" x="150" y="60" text-anchor="end">prev = None</text>
<text class="s ac" x="210" y="60" text-anchor="middle">cur</text>
<text class="s" x="20" y="106">after step 1</text>
<rect class="bxo" x="190" y="86" width="40" height="30" rx="4"/>
<text class="mono" x="210" y="106" text-anchor="middle">1</text>
<rect class="bxa" x="280" y="86" width="40" height="30" rx="4"/>
<text class="mono" x="300" y="106" text-anchor="middle">2</text>
<rect class="bx" x="370" y="86" width="40" height="30" rx="4"/>
<text class="mono" x="390" y="106" text-anchor="middle">3</text>
<path class="la" d="M190,101 H162" marker-end="url(#d207ak)"/>
<text class="s m" x="158" y="105" text-anchor="end">null</text>
<path class="ln" d="M320,101 H368" marker-end="url(#d207a)"/>
<path class="ln" d="M410,101 H422"/>
<text class="s m" x="424" y="105">null</text>
<text class="s ok" x="210" y="132" text-anchor="middle">prev</text>
<text class="s ac" x="300" y="132" text-anchor="middle">cur</text>
<text class="s" x="20" y="178">after step 2</text>
<rect class="bx" x="190" y="158" width="40" height="30" rx="4"/>
<text class="mono" x="210" y="178" text-anchor="middle">1</text>
<rect class="bxo" x="280" y="158" width="40" height="30" rx="4"/>
<text class="mono" x="300" y="178" text-anchor="middle">2</text>
<rect class="bxa" x="370" y="158" width="40" height="30" rx="4"/>
<text class="mono" x="390" y="178" text-anchor="middle">3</text>
<path class="la" d="M190,173 H162" marker-end="url(#d207ak)"/>
<text class="s m" x="158" y="177" text-anchor="end">null</text>
<path class="la" d="M280,173 H232" marker-end="url(#d207ak)"/>
<path class="ln" d="M410,173 H422"/>
<text class="s m" x="424" y="177">null</text>
<text class="s ok" x="300" y="204" text-anchor="middle">prev</text>
<text class="s ac" x="390" y="204" text-anchor="middle">cur</text>
<text class="s" x="20" y="250">after step 3</text>
<rect class="bx" x="190" y="230" width="40" height="30" rx="4"/>
<text class="mono" x="210" y="250" text-anchor="middle">1</text>
<rect class="bx" x="280" y="230" width="40" height="30" rx="4"/>
<text class="mono" x="300" y="250" text-anchor="middle">2</text>
<rect class="bxo" x="370" y="230" width="40" height="30" rx="4"/>
<text class="mono" x="390" y="250" text-anchor="middle">3</text>
<path class="la" d="M190,245 H162" marker-end="url(#d207ak)"/>
<text class="s m" x="158" y="249" text-anchor="end">null</text>
<path class="la" d="M280,245 H232" marker-end="url(#d207ak)"/>
<path class="la" d="M370,245 H322" marker-end="url(#d207ak)"/>
<text class="s ok" x="390" y="276" text-anchor="middle">prev</text>
<text class="s ac" x="150" y="276" text-anchor="end">cur = None</text>
<text class="s ok" x="20" y="308">Loop ends. Return prev = 3: the list is 3 → 2 → 1.</text>
</svg>
<figcaption>Each step flips one arrow to point back; prev always holds the head of the reversed part, so at the end it is the new head.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 460 308" role="img" aria-label="Head insertion on 1, 2, 3. Iteration 1: dummy points to 1. Iteration 2: 2 is put in front, dummy to 2 to 1. Iteration 3: dummy to 3 to 2 to 1. First set cur.next to dummy.next, then set dummy.next to cur."><title>Head insertion on 1, 2, 3. Iteration 1: dummy points to 1. Iteration 2: 2 is put in front, dummy to 2 to 1. Iteration 3: dummy to 3 to 2 to 1. First set cur.next to dummy.next, then set dummy.next to cur.</title><desc>Each node is pushed to the front, right after dummy; the link from the new node is set first, then dummy is moved to it.</desc>
<defs><marker id="d207b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d207bk" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="20" y="36">iter 1</text>
<rect class="bx" x="80" y="16" width="62" height="30" rx="4"/>
<text class="s" x="111" y="36" text-anchor="middle">dummy</text>
<rect class="bxa" x="178" y="16" width="40" height="30" rx="4"/>
<text class="mono" x="198" y="36" text-anchor="middle">1</text>
<path class="la" d="M142,31 H176" marker-end="url(#d207bk)"/>
<path class="ln" d="M218,31 H230"/>
<text class="s m" x="232" y="35">null</text>
<text class="s m" x="178" y="64">rest: 2 → 3</text>
<text class="s" x="20" y="114">iter 2</text>
<rect class="bx" x="80" y="94" width="62" height="30" rx="4"/>
<text class="s" x="111" y="114" text-anchor="middle">dummy</text>
<rect class="bxa" x="178" y="94" width="40" height="30" rx="4"/>
<text class="mono" x="198" y="114" text-anchor="middle">2</text>
<rect class="bx" x="254" y="94" width="40" height="30" rx="4"/>
<text class="mono" x="274" y="114" text-anchor="middle">1</text>
<path class="la" d="M142,109 H176" marker-end="url(#d207bk)"/>
<text class="s ac" x="160" y="90" text-anchor="middle">2nd</text>
<path class="la" d="M218,109 H252" marker-end="url(#d207bk)"/>
<text class="s ac" x="236" y="90" text-anchor="middle">1st</text>
<path class="ln" d="M294,109 H306"/>
<text class="s m" x="308" y="113">null</text>
<text class="s m" x="178" y="142">rest: 3</text>
<text class="s" x="20" y="192">iter 3</text>
<rect class="bx" x="80" y="172" width="62" height="30" rx="4"/>
<text class="s" x="111" y="192" text-anchor="middle">dummy</text>
<rect class="bxa" x="178" y="172" width="40" height="30" rx="4"/>
<text class="mono" x="198" y="192" text-anchor="middle">3</text>
<rect class="bx" x="254" y="172" width="40" height="30" rx="4"/>
<text class="mono" x="274" y="192" text-anchor="middle">2</text>
<rect class="bx" x="330" y="172" width="40" height="30" rx="4"/>
<text class="mono" x="350" y="192" text-anchor="middle">1</text>
<path class="la" d="M142,187 H176" marker-end="url(#d207bk)"/>
<text class="s ac" x="160" y="168" text-anchor="middle">2nd</text>
<path class="la" d="M218,187 H252" marker-end="url(#d207bk)"/>
<text class="s ac" x="236" y="168" text-anchor="middle">1st</text>
<path class="ln" d="M294,187 H328" marker-end="url(#d207b)"/>
<path class="ln" d="M370,187 H382"/>
<text class="s m" x="384" y="191">null</text>
<text class="s m" x="178" y="220">rest: none</text>
<text class="s mono" x="20" y="250">1st: cur.next = dummy.next</text>
<text class="s mono" x="20" y="270">2nd: dummy.next = cur</text>
<text class="s ok" x="20" y="296">Return dummy.next = 3.</text>
</svg>
<figcaption>Each node is pushed to the front, right after dummy; the link from the new node is set first, then dummy is moved to it.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 460 400" role="img" aria-label="reverse(1) calls reverse(2), which calls reverse(3), the base case, which returns 3. On the unwind in reverse(2), 3.next is set to 2 and 2.next to None. In reverse(1), 2.next is set to 1 and 1.next to None. The list is now 3, 2, 1."><title>reverse(1) calls reverse(2), which calls reverse(3), the base case, which returns 3. On the unwind in reverse(2), 3.next is set to 2 and 2.next to None. In reverse(1), 2.next is set to 1 and 1.next to None. The list is now 3, 2, 1.</title><desc>The recursion reaches the tail first; each frame then flips one arrow on the way back up and passes node 3 back as the new head.</desc>
<defs><marker id="d207c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d207ck" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Calls go down the list</text>
<rect class="bx" x="20" y="32" width="110" height="32" rx="4"/>
<text class="mono" x="75" y="53" text-anchor="middle">reverse(1)</text>
<path class="ln" d="M130,48 H158" marker-end="url(#d207c)"/>
<rect class="bx" x="160" y="32" width="110" height="32" rx="4"/>
<text class="mono" x="215" y="53" text-anchor="middle">reverse(2)</text>
<path class="ln" d="M270,48 H298" marker-end="url(#d207c)"/>
<rect class="bx" x="300" y="32" width="110" height="32" rx="4"/>
<text class="mono" x="355" y="53" text-anchor="middle">reverse(3)</text>
<text class="s ok" x="355" y="84" text-anchor="middle">base case: returns 3</text>
<text class="h" x="20" y="118">Unwind in reverse(2), head = 2</text>
<text class="s mono" x="20" y="140">head.next.next = head</text>
<text class="s ac" x="220" y="140">→ 3.next = 2</text>
<text class="s mono" x="20" y="158">head.next = None</text>
<text class="s ac" x="220" y="158">→ 2.next = None</text>
<rect class="bx" x="70" y="174" width="40" height="30" rx="4"/>
<text class="mono" x="90" y="194" text-anchor="middle">1</text>
<rect class="bx" x="170" y="174" width="40" height="30" rx="4"/>
<text class="mono" x="190" y="194" text-anchor="middle">2</text>
<rect class="bx" x="270" y="174" width="40" height="30" rx="4"/>
<text class="mono" x="290" y="194" text-anchor="middle">3</text>
<path class="ln" d="M110,189 H168" marker-end="url(#d207c)"/>
<path class="la" d="M270,189 H212" marker-end="url(#d207ck)"/>
<path class="la" d="M190.0,204 V216"/>
<text class="s m" x="190" y="230" text-anchor="middle">null</text>
<text class="h" x="20" y="270">Unwind in reverse(1), head = 1</text>
<text class="s mono" x="20" y="292">head.next.next = head</text>
<text class="s ac" x="220" y="292">→ 2.next = 1</text>
<text class="s mono" x="20" y="310">head.next = None</text>
<text class="s ac" x="220" y="310">→ 1.next = None</text>
<rect class="bx" x="70" y="326" width="40" height="30" rx="4"/>
<text class="mono" x="90" y="346" text-anchor="middle">1</text>
<rect class="bx" x="170" y="326" width="40" height="30" rx="4"/>
<text class="mono" x="190" y="346" text-anchor="middle">2</text>
<rect class="bx" x="270" y="326" width="40" height="30" rx="4"/>
<text class="mono" x="290" y="346" text-anchor="middle">3</text>
<path class="ln" d="M270,341 H212" marker-end="url(#d207c)"/>
<path class="la" d="M170,341 H112" marker-end="url(#d207ck)"/>
<path class="la" d="M70,341 H52" marker-end="url(#d207ck)"/>
<text class="s m" x="48" y="345" text-anchor="end">null</text>
<text class="s ok" x="20" y="388">Every frame returns new_head = 3.</text>
</svg>
<figcaption>The recursion reaches the tail first; each frame then flips one arrow on the way back up and passes node 3 back as the new head.</figcaption>
</figure>

**Complexity:** Time O(n), but Space **O(n)** — "recursion requires linear space on the call stack to maintain a reference to each execution context." (Interviewing.io.) ⚠️ *Note the source's own inconsistency:* interviewing.io's FAQ says "The recursive approach requires constant space, and the iterative approach requires O(n) space" — that is **backwards**; the article's own body and BitBootcamp's FAQ correctly state recursive = O(n) space, iterative = O(1) space. The corrected numbers are used throughout this report.

## The three pitfalls (across all methods)

The mistakes cluster around the same root — **rewriting a pointer before you captured where the list continues**.

1. **Lose the rest of the list** (cut it off): setting `cur.next = prev` (or `dummy.next = cur`) before saving the original `next`. "Because `current.next` was overwritten before its original value was saved, the first iteration sets `current` to `None` and the loop stops. For `1 -> 2 -> 3` the function returns just `1`, and nodes 2 and 3 are lost." (AlgoMonster pitfall #1 / BitBootcamp mistake #1.) Fix: save `nxt = cur.next` **first**.
2. **Wrong update order → self-loop / broken structure**: in head-insertion, setting `dummy.next = cur` before `cur.next = dummy.next` "creates a self-loop because `dummy_node.next` is already pointing to `current`." (AlgoMonster pitfall #2.)
3. **Return the wrong head / miss the tail null:** "Returning `head` at the end; after reversal the old head is the tail, and the new head is `prev`." (BitBootcamp mistake #2.) And in the recursive version, "forgetting `head.next = None`, which leaves a two-node cycle at the end of the list." (BitBootcamp mistake #3.)

<figure class="dg">
<svg viewBox="0 0 460 360" role="img" aria-label="Bug 1: the loop sets 1.next to None before saving the rest, so nodes 2 and 3 are lost and only 1 is returned. Bug 2: setting dummy.next to 2 first, then 2.next to dummy.next, makes 2 point to itself, and node 1 is lost."><title>Bug 1: the loop sets 1.next to None before saving the rest, so nodes 2 and 3 are lost and only 1 is returned. Bug 2: setting dummy.next to 2 first, then 2.next to dummy.next, makes 2 point to itself, and node 1 is lost.</title><desc>Both bugs overwrite a link before reading where it led: the rest of the list is cut off, or a node ends up pointing to itself.</desc>
<defs><marker id="d207d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d207dw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Bug 1: flip before saving the rest</text>
<rect class="bx" x="110" y="40" width="40" height="30" rx="4"/>
<text class="mono" x="130" y="60" text-anchor="middle">1</text>
<path class="lw" d="M110,55 H82" marker-end="url(#d207dw)"/>
<text class="s m" x="78" y="59" text-anchor="end">None</text>
<rect class="bxw dash" x="210" y="40" width="40" height="30" rx="4"/>
<text class="mono m" x="230" y="60" text-anchor="middle">2</text>
<rect class="bxw dash" x="300" y="40" width="40" height="30" rx="4"/>
<text class="mono m" x="320" y="60" text-anchor="middle">3</text>
<path class="ln dash" d="M250,55 H298" marker-end="url(#d207d)"/>
<path class="ln dash" d="M340,55 H352"/>
<text class="s m" x="356" y="59">null</text>
<text class="s wa" x="255" y="90" text-anchor="middle">lost: nothing points here</text>
<text class="s" x="20" y="120">cur.next = prev runs first, so cur = cur.next</text>
<text class="s wa" x="20" y="138">gives None. Loop stops. Returns just [1].</text>
<text class="h" x="20" y="184">Bug 2: dummy.next = cur set first</text>
<rect class="bx" x="20" y="220" width="62" height="30" rx="4"/>
<text class="s" x="51" y="240" text-anchor="middle">dummy</text>
<rect class="bxw" x="140" y="220" width="40" height="30" rx="4"/>
<text class="mono" x="160" y="240" text-anchor="middle">2</text>
<path class="ln" d="M82,235 H138" marker-end="url(#d207d)"/>
<path class="lw" d="M170,250 C170,280 210,280 210,235 C210,220 196,214 182,226" marker-end="url(#d207dw)"/>
<text class="s wa" x="222" y="232">2.next = dummy.next</text>
<text class="s wa" x="222" y="250">= 2 itself: a self-loop</text>
<rect class="bx dash" x="330" y="270" width="40" height="30" rx="4"/>
<text class="mono m" x="350" y="290" text-anchor="middle">1</text>
<text class="s m" x="350" y="318" text-anchor="middle">node 1 lost too</text>
<text class="s ok" x="20" y="348">Fix: cur.next = dummy.next first, then dummy.next = cur.</text>
</svg>
<figcaption>Both bugs overwrite a link before reading where it led: the rest of the list is cut off, or a node ends up pointing to itself.</figcaption>
</figure>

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

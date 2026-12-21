# 211 — Copy list with random pointer

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A node has three fields: `val`, `next` (points to the next node or `null`), and `random` (points to **any** node in the list, or `null`). "Construct a deep copy of the list. The deep copy should consist of exactly n brand new nodes, where each new node's next and random pointers point to new nodes in the copied list, such that none of the pointers in the new list point to nodes in the original list." (Vizly: https://vizly.dev/articles/copy-random-pointer-museum-replica). If in the original `X.random -> Y`, then in the copy `x.random` must point to `y` (the copy of Y), not the original Y. (AlgoMonster: https://algo.monster/liteproblems/138).

Key constraints: values are **not** unique (two nodes may both be 13 — the LeetCode example `[[5,Null],[13,0],[7,2],[13,2]]` has two 13s); random may point forward, backward, at itself, or be null; n is in [0, 10,000]. (Interviewing.io: https://interviewing.io/questions/copy-list-with-random-pointers.)

## Why it's hard: it's a lookup problem

The naive idea — copy nodes in order, set `next` as you go, wire randoms later — fails because "when we're creating a copy of a node, its `random` pointer might reference a node that we haven't created yet, or it might reference a node we've already passed." (AlgoMonster.) "Copy the cases in route order and you hit the trap immediately: while copying A, its plaque points at C, which you haven't built yet. There's nothing to aim the replica plaque at." (Vizly.) The diagnosis: **given a pointer to an original node, find its clone, fast.** That's what a hash map (original→clone, O(1) lookup) or the interleaving layout (clone = original.next) provides.

<figure class="dg">
<svg viewBox="0 0 400 272" role="img" aria-label="The original list A, B, C where A.random points to C. When the copy is made in order, A' exists but C' does not yet, so A'.random has nothing to point to."><title>The original list A, B, C where A.random points to C. When the copy is made in order, A' exists but C' does not yet, so A'.random has nothing to point to.</title><desc>Copying in order fails: the node a random pointer needs may not exist yet, so you need a fast lookup from a node to its clone.</desc>
<defs><marker id="d210a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d210ak" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d210aw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Original</text>
<rect class="bx" x="60" y="60" width="40" height="30" rx="4"/>
<text class="mono" x="80" y="80" text-anchor="middle">A</text>
<path class="ln" d="M100,75 H168" marker-end="url(#d210a)"/>
<rect class="bx" x="170" y="60" width="40" height="30" rx="4"/>
<text class="mono" x="190" y="80" text-anchor="middle">B</text>
<path class="ln" d="M210,75 H278" marker-end="url(#d210a)"/>
<rect class="bx" x="280" y="60" width="40" height="30" rx="4"/>
<text class="mono" x="300" y="80" text-anchor="middle">C</text>
<path class="la dash" d="M86.0,60 C86.0,20 294.0,20 294.0,58" marker-end="url(#d210ak)"/>
<text class="s ac" x="190" y="26" text-anchor="middle">A.random → C</text>
<text class="h" x="20" y="120">Copy in order, one node at a time</text>
<rect class="bxo" x="60" y="136" width="40" height="30" rx="4"/>
<text class="mono" x="80" y="156" text-anchor="middle">A'</text>
<rect class="bx dash" x="170" y="136" width="40" height="30" rx="4"/>
<text class="mono m" x="190" y="156" text-anchor="middle">B'</text>
<rect class="bx dash" x="280" y="136" width="40" height="30" rx="4"/>
<text class="mono m" x="300" y="156" text-anchor="middle">C'</text>
<path class="ln dash" d="M100,151 H168" marker-end="url(#d210a)"/>
<path class="ln dash" d="M210,151 H278" marker-end="url(#d210a)"/>
<text class="s m" x="245" y="184" text-anchor="middle">not built yet</text>
<path class="lw" d="M80.0,168 V194" marker-end="url(#d210aw)"/>
<text class="s wa" x="80" y="210" text-anchor="middle">A'.random = ?</text>
<text class="s" x="20" y="242">Fix: a fast way to find the clone of any node:</text>
<text class="s ok" x="20" y="260">a hash map, or put each clone right after X.</text>
</svg>
<figcaption>Copying in order fails: the node a random pointer needs may not exist yet, so you need a fast lookup from a node to its clone.</figcaption>
</figure>

## Method 1: hash map, two passes (the interview default)

"The solution uses a hash table approach: 1. First pass: Traverse the original list, create a copy of each node, and store the mapping between original nodes and their copies in a hash table d. During this pass, also connect the next pointers ... 2. Second pass: Traverse the original list again and use the hash table to set up the random pointers ... For each original node, find its copy in the hash table, then set the copy's random pointer to point to the copy of the original node's random target." (AlgoMonster.)

```python
def copy_random_list(head):
    if not head: return None
    original_to_copy = {}
    dummy = Node(0); tail = dummy
    cur = head
    # pass 1: create all nodes + wire next
    while cur:
        new_node = Node(cur.val)
        tail.next = new_node; tail = tail.next
        original_to_copy[cur] = new_node
        cur = cur.next
    # pass 2: wire randoms (guard null)
    cur = head
    while cur:
        if cur.random:
            original_to_copy[cur].random = original_to_copy[cur.random]
        else:
            original_to_copy[cur].random = None
        cur = cur.next
    return dummy.next
```
Complexity: **O(n) time, O(n) space** (the dictionary is n pairs). (AlgoMonster / AlgoMap: https://algomap.io/problems/copy-list-with-random-pointer.)

**Worked** (AlgoMonster): original `Node1(7)->Node2(13)->Node3(11)` with `1.random=null, 2.random->1, 3.random->2`. Pass 1 builds `1'->2'->3'` + `d={1:1',2:2',3:3'}`. Pass 2: `1'.random=None`; `2'.random=d[1]=1'`; `3'.random=d[2]=2'`. Result: `1'(7)->2'(13)->3'(11)` with identical internal random structure.

<figure class="dg">
<svg viewBox="0 0 440 440" role="img" aria-label="Original nodes 1, 2, 3 with values 7, 13, 11; node 2's random points to node 1 and node 3's to node 2. Pass 1 makes clones and a map from each original to its clone. Pass 2 sets each clone's random by looking up the clone of the original's random target."><title>Original nodes 1, 2, 3 with values 7, 13, 11; node 2's random points to node 1 and node 3's to node 2. Pass 1 makes clones and a map from each original to its clone. Pass 2 sets each clone's random by looking up the clone of the original's random target.</title><desc>The map turns "where is the clone of this node?" into one lookup, so pass 2 can copy every random pointer.</desc>
<defs><marker id="d210b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d210bk" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d210bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Original</text>
<rect class="bx" x="90" y="66" width="40" height="30" rx="4"/>
<text class="mono" x="110" y="86" text-anchor="middle">7</text>
<path class="ln" d="M130,81 H198" marker-end="url(#d210b)"/>
<rect class="bx" x="200" y="66" width="40" height="30" rx="4"/>
<text class="mono" x="220" y="86" text-anchor="middle">13</text>
<path class="ln" d="M240,81 H308" marker-end="url(#d210b)"/>
<rect class="bx" x="310" y="66" width="40" height="30" rx="4"/>
<text class="mono" x="330" y="86" text-anchor="middle">11</text>
<path class="la dash" d="M214.0,66 C214.0,32 116.0,32 116.0,64" marker-end="url(#d210bk)"/>
<path class="la dash" d="M324.0,66 C324.0,32 226.0,32 226.0,64" marker-end="url(#d210bk)"/>
<text class="s m" x="110" y="114" text-anchor="middle">Node1</text>
<text class="s m" x="220" y="114" text-anchor="middle">Node2</text>
<text class="s m" x="330" y="114" text-anchor="middle">Node3</text>
<text class="s m" x="110" y="132" text-anchor="middle">random: null</text>
<text class="h" x="20" y="162">Pass 1: make clones, fill map d</text>
<rect class="bx" x="90" y="174" width="90" height="26" rx="2"/>
<text class="s" x="135" y="192" text-anchor="middle">Node1</text>
<rect class="bxo" x="180" y="174" width="60" height="26" rx="2"/>
<text class="s mono" x="210" y="192" text-anchor="middle">1'</text>
<rect class="bx" x="90" y="202" width="90" height="26" rx="2"/>
<text class="s" x="135" y="220" text-anchor="middle">Node2</text>
<rect class="bxo" x="180" y="202" width="60" height="26" rx="2"/>
<text class="s mono" x="210" y="220" text-anchor="middle">2'</text>
<rect class="bx" x="90" y="230" width="90" height="26" rx="2"/>
<text class="s" x="135" y="248" text-anchor="middle">Node3</text>
<rect class="bxo" x="180" y="230" width="60" height="26" rx="2"/>
<text class="s mono" x="210" y="248" text-anchor="middle">3'</text>
<text class="s m" x="260" y="192">original → clone</text>
<text class="s wa" x="260" y="210">O(n) extra space</text>
<text class="h" x="20" y="288">Pass 2: wire randoms by lookup</text>
<rect class="bxo" x="90" y="304" width="40" height="30" rx="4"/>
<text class="mono" x="110" y="324" text-anchor="middle">7</text>
<path class="ln" d="M130,319 H198" marker-end="url(#d210b)"/>
<rect class="bxo" x="200" y="304" width="40" height="30" rx="4"/>
<text class="mono" x="220" y="324" text-anchor="middle">13</text>
<path class="ln" d="M240,319 H308" marker-end="url(#d210b)"/>
<rect class="bxo" x="310" y="304" width="40" height="30" rx="4"/>
<text class="mono" x="330" y="324" text-anchor="middle">11</text>
<path class="lo" d="M214.0,334 C214.0,368 116.0,368 116.0,336" marker-end="url(#d210bo)"/>
<path class="lo" d="M324.0,334 C324.0,368 226.0,368 226.0,336" marker-end="url(#d210bo)"/>
<text class="s ok" x="110" y="380" text-anchor="middle">1'</text>
<text class="s ok" x="220" y="380" text-anchor="middle">2'</text>
<text class="s ok" x="330" y="380" text-anchor="middle">3'</text>
<text class="s mono" x="20" y="408">2'.random = d[2.random] = d[Node1] = 1'</text>
<text class="s mono" x="20" y="428">3'.random = d[3.random] = d[Node2] = 2'</text>
</svg>
<figcaption>The map turns "where is the clone of this node?" into one lookup, so pass 2 can copy every random pointer.</figcaption>
</figure>

## Method 2: hash map, single pass (create on demand)

"Instead of waiting until all nodes are created for the replica list, we could alternatively create any missing nodes proactively and avoid a second traversal. ... initialize the hash table with the head node and its copy. Using a temporary pointer to iterate through the original list, we first check if the next and random nodes are mapped to their copies in the hash table. If they don't already exist, they are created immediately and added to the hash table. Then, the copied node can be linked to both its next and random nodes without waiting." (Interviewing.io.) Complexity: O(n) time, O(n) space — "the list is traversed once and the hash table contains mappings from each node to its copy."

## Method 3: interleaving / splicing, O(1) extra space (the follow-up)

The map answered "where's the clone of X?". The interleaving trick answers it with *geometry*: **park each clone immediately after its original**, so "the clone of X is simply X.next. The lookup structure is the list itself." (Vizly.)

```python
def copy_random_list(head):
    if not head: return None
    # pass 1: interleave clones — A → A' → B → B'
    node = head
    while node:
        node.next = Node(node.val, next=node.next)
        node = node.next.next
    # pass 2: wire randoms — THE ONE-LINER
    node = head
    while node:
        if node.random:
            node.next.random = node.random.next
        node = node.next.next
    # pass 3: unzip + RESTORE the original
    node = head
    clone_head = head.next
    while node:
        clone = node.next
        node.next = clone.next
        clone.next = clone.next.next if clone.next else None
        node = node.next
    return clone_head
```
The heart is one line: **"X.next.random = X.random.next"** — "my clone's plaque (X.next.random) points at the clone of whatever my plaque points at (X.random.next)." (Vizly.) Read it slowly; rehearse it until it reads like English.

**Worked** (Vizly) with self-pointers: `A(random→C), B(random→A), C(random→C)`:
- pass1: `A → A' → B → B' → C → C'`
- pass2: `A'.random = C.next = C'` ✓ ; `B'.random = A.next = A'` ✓ ; `C'.random = C.next = C'` ✓ ("The self-pointing plaque on C ... falls out for free.")
- pass3: originals `A→B→C`, clones `A'→B'→C'`.

<figure class="dg">
<svg viewBox="0 0 440 418" role="img" aria-label="Pass 1 makes the list A, A', B, B', C, C'. The given randoms are A to C, B to A, C to C. Pass 2 sets each clone's random to X.random.next: A' to C', B' to A', C' to C'. Pass 3 splits it back into A, B, C and A', B', C'."><title>Pass 1 makes the list A, A', B, B', C, C'. The given randoms are A to C, B to A, C to C. Pass 2 sets each clone's random to X.random.next: A' to C', B' to A', C' to C'. Pass 3 splits it back into A, B, C and A', B', C'.</title><desc>With each clone right after its original, the clone of any node X is X.next, so no map is needed; pass 3 puts the original list back.</desc>
<defs><marker id="d210c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d210ck" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d210co" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Pass 1: put each clone right after X</text>
<rect class="bx" x="20" y="96" width="40" height="30" rx="4"/>
<text class="mono" x="40" y="116" text-anchor="middle">A</text>
<path class="ln" d="M60,111 H84" marker-end="url(#d210c)"/>
<rect class="bxo" x="86" y="96" width="40" height="30" rx="4"/>
<text class="mono" x="106" y="116" text-anchor="middle">A'</text>
<path class="ln" d="M126,111 H150" marker-end="url(#d210c)"/>
<rect class="bx" x="152" y="96" width="40" height="30" rx="4"/>
<text class="mono" x="172" y="116" text-anchor="middle">B</text>
<path class="ln" d="M192,111 H216" marker-end="url(#d210c)"/>
<rect class="bxo" x="218" y="96" width="40" height="30" rx="4"/>
<text class="mono" x="238" y="116" text-anchor="middle">B'</text>
<path class="ln" d="M258,111 H282" marker-end="url(#d210c)"/>
<rect class="bx" x="284" y="96" width="40" height="30" rx="4"/>
<text class="mono" x="304" y="116" text-anchor="middle">C</text>
<path class="ln" d="M324,111 H348" marker-end="url(#d210c)"/>
<rect class="bxo" x="350" y="96" width="40" height="30" rx="4"/>
<text class="mono" x="370" y="116" text-anchor="middle">C'</text>
<path class="ln" d="M390,111 H398"/>
<text class="s m" x="400" y="115">None</text>
<path class="la dash" d="M32.0,96 C32.0,40 294.0,40 294.0,94" marker-end="url(#d210ck)"/>
<path class="la dash" d="M172.0,96 C172.0,66 48.0,66 48.0,94" marker-end="url(#d210ck)"/>
<path class="la dash" d="M306.0,96 C302.0,68 326.0,68 318.0,94" marker-end="url(#d210ck)"/>
<text class="s ac" x="20" y="42">given randoms: A→C, B→A, C→C</text>
<path class="lo" d="M98.0,126 C98.0,182 360.0,182 360.0,128" marker-end="url(#d210co)"/>
<path class="lo" d="M238.0,126 C238.0,156 114.0,156 114.0,128" marker-end="url(#d210co)"/>
<path class="lo" d="M372.0,126 C368.0,154 392.0,154 384.0,128" marker-end="url(#d210co)"/>
<text class="s ok" x="20" y="188">solid arcs: clone randoms, set in pass 2</text>
<text class="h" x="20" y="218">Pass 2: X.next.random = X.random.next</text>
<text class="s mono" x="20" y="240">A'.random = C.next = C'</text>
<text class="s mono" x="20" y="260">B'.random = A.next = A'</text>
<text class="s mono" x="20" y="280">C'.random = C.next = C'</text>
<text class="h" x="20" y="316">Pass 3: unzip and restore</text>
<rect class="bx" x="20" y="330" width="40" height="30" rx="4"/>
<text class="mono" x="40" y="350" text-anchor="middle">A</text>
<path class="ln" d="M60,345 H98" marker-end="url(#d210c)"/>
<rect class="bx" x="100" y="330" width="40" height="30" rx="4"/>
<text class="mono" x="120" y="350" text-anchor="middle">B</text>
<path class="ln" d="M140,345 H178" marker-end="url(#d210c)"/>
<rect class="bx" x="180" y="330" width="40" height="30" rx="4"/>
<text class="mono" x="200" y="350" text-anchor="middle">C</text>
<path class="ln" d="M220,345 H228"/>
<text class="s m" x="230" y="349">None</text>
<text class="s m" x="300" y="350">original, restored</text>
<rect class="bxo" x="20" y="374" width="40" height="30" rx="4"/>
<text class="mono" x="40" y="394" text-anchor="middle">A'</text>
<path class="ln" d="M60,389 H98" marker-end="url(#d210c)"/>
<rect class="bxo" x="100" y="374" width="40" height="30" rx="4"/>
<text class="mono" x="120" y="394" text-anchor="middle">B'</text>
<path class="ln" d="M140,389 H178" marker-end="url(#d210c)"/>
<rect class="bxo" x="180" y="374" width="40" height="30" rx="4"/>
<text class="mono" x="200" y="394" text-anchor="middle">C'</text>
<path class="ln" d="M220,389 H228"/>
<text class="s m" x="230" y="393">None</text>
<text class="s ok" x="300" y="394">the deep copy</text>
</svg>
<figcaption>With each clone right after its original, the clone of any node X is X.next, so no map is needed; pass 3 puts the original list back.</figcaption>
</figure>

Complexity: three passes, **O(n) time, O(1) extra space** ("the clones themselves are the output, not overhead"). (Vizly.)

**The restore contract:** "Restore the original. Always. Pass 3 isn't optional cleanup, it's part of the contract. LeetCode literally diffs your original list afterward." (Vizly.) The interleaving is *borrowed* structure — you mutate the input's `next` pointers to build the copy, and pass 3 must hand them back exactly.

## Pitfalls (across all methods)

1. **Setting random pointers before all nodes exist** (single-pass hash map): `original_to_copy[cur.random]` → `KeyError!` if `cur.random` hasn't been created. "Always use two separate passes - first create all nodes and establish the mapping, then set up the random pointers." (AlgoMonster.)
2. **Not handling `None` randoms:** `original_to_new[None]` / `node.random.next` when random is null. Fix: `if cur.random: ... else: None` (AlgoMonster), or the compact guards `old_to_new[curr.random] if curr.random else None` (AlgoMap), or seed the map with `{None: None}` (Vizly) so `clone[None]` is `None` with zero `if`s. "This is the most common submitted bug on this problem." (Vizly.)
3. **Forgetting to restore the original** (interleaving only): "the judge checks that the input list is unchanged, so skipping the restore step fails even when the copy itself is correct." Fix: third unzip pass, or use the hash-map approach "which never touches the original list." (AlgoMonster.)
4. **Returning the dummy / wrong head:** with a dummy helper, return `dummy.next`, not `dummy`. (AlgoMonster.)
5. **Sloppy unzip tail:** "The last clone's next must end as None, not dangle at an original." (Vizly.)
6. **Shallow copy (reusing original random targets):** passes an eyeball test, fails the deep-copy check. "Every pointer in the clone world must land in the clone world." (Vizly.)

## Edge cases that must work

- **Empty list** (head null) → return null/None.
- **Single node.**
- **All randoms null** → still works (the guards / null-seed handle it).
- **Self-referencing randoms** → "falls out for free" (the map stores self-mapping; interleaving uses `X.next` which is the clone of X).
- **Cycles in random pointers** → "handled by the mapping." (AlgoMap.)

## The single fact

**Copying a list with random pointers is a *lookup* problem in disguise: a random pointer can point to a node not yet built (or already passed), so "where is X's clone?" must be answered O(1) for every node, and there are two ways to answer it — a hash map (original→clone) or the list's own geometry (interleave so X.next is the clone). The hash-map method (two passes: create-all + build `d`, then wire next+random with a None guard; or one pass creating missing nodes on demand) is O(n) time / O(n) space and is the safe interview default. The interleaving trick (three passes: splice each clone after its original, wire via the one-liner `X.next.random = X.random.next`, unzip + restore) is O(n) time / O(1) extra space and is the follow-up. The six bugs cluster on the same root — using a pointer before its clone exists, or not handling null — namely: wire-random-before-all-nodes (KeyError), None lookup, forgetting to restore the original (interleaving), returning the dummy, sloppy unzip tail, and shallow copy that reuses original targets. Self-pointers and random cycles fall out of both methods for free because the map / the interleave geometry treats them as any other node.**

## What is still missing
- A **worked single-pass hash-map trace** (create-on-demand) on a concrete list — the method is described (Interviewing.io) but not hand-traced. (Lab work.)
- A **C++/Java/TS** version of the interleaving trick (the sources give it in Python only). (Lab work.)
- The **graph-generalization** — why this is the same as deep-copying an object graph / cloning a graph with edges, and the difference between a linked-list-with-random (a DAG/cycle graph) and a general graph. (AlgoMap gestures at it; no source here develops it. Lab / follow-up.)
- The next item: 212 "Merge two sorted lists."

## Next targets
- Item 212: "Merge two sorted lists"
- Item 213: "LRU cache design"

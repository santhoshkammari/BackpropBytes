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

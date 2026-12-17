# 207 — Singly vs doubly linked lists

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A **linked list** is a linear structure of **nodes**, each holding **data** plus one or more **links** to other nodes. "Each record of a linked list is often called an 'element' or 'node'. The field of each node that contains the address of the next node is usually called the 'next link' or 'next pointer'. The remaining fields are known as the 'data' ... fields." (Wikipedia: https://en.wikipedia.org/wiki/Linked_list). A reference to the first node is the **handle** of the list — "the word 'list' often means 'list handle'".

The item's two subjects differ in **how many links each node has**:
- **Singly linked list**: a node has `data` + `next`. "Singly linked lists contain nodes which have a 'value' field as well as 'next' field, which points to the next node." One pointer → less memory, but you can only walk **one way** (head→tail).
- **Doubly linked list**: a node has `data` + `next` + `prev`. "In a 'doubly linked list', each node contains, besides the link to the next node, a second link field pointing to the 'previous' node in the sequence." Two pointers → more memory, but you can walk **both ways** and delete/insert from *just the node*.

The three basic forms are **singly**, **doubly**, and **circular** (head and tail connected, so you can cycle forever / start from any node) (W3Schools: https://www.w3schools.com/python/python_dsa_linkedlists.asp).

## The core difference: can you delete a node knowing only its address?

This is the whole "vs." in one sentence. The Wikipedia tradeoff subsection says it exactly:

> "Double-linked lists require more space per node (unless one uses XOR-linking), and their elementary operations are more expensive; but they are often easier to manipulate because they allow fast and easy sequential access to the list in both directions. In a doubly linked list, **one can insert or delete a node in a constant number of operations given only that node's address.** To do the same in a singly linked list, one must have the **address of the pointer** to that node, which is either the handle for the whole list (in case of the first node) or the link field in the *previous* node." (Wikipedia: https://en.wikipedia.org/wiki/Linked_list)

**Why singly can't:** insertion/deletion is about rewiring *two* pointers. In a singly list, removing node `n` means the *previous* node's `.next` must skip over `n`. If you only have `n` (not `n.prev`), you don't know who points at `n` — so `removeBefore`/`insertBefore` need a forward walk to find the predecessor, worst case **O(n)**. The Wikipedia code makes it explicit: "Inserting a node before an existing one cannot be done directly; instead, one must keep track of the previous node and insert a node after it." and "Since it is not possible to iterate backwards, efficient `insertBefore` or `removeBefore` operations are not possible."

**Why doubly can:** the doubly `remove(node)` rewires `node.prev.next` and `node.next.prev` — it reaches both neighbors *from the node itself*. The Wikipedia doubly page: "One subtle consequence ... we also don't need separate 'removeBefore' or 'removeAfter' methods, **because in a doubly linked list we can just use remove(node.prev) or remove(node.next)**." A single `remove(node)` works for **any** node, first/last included.

## The operations side by side

**Singly** (from https://en.wikipedia.org/wiki/Linked_list):
```
insertAfter(node, newNode):  newNode.next := node.next ; node.next := newNode
removeAfter(node):           node.next := node.next.next   // no previous needed — remove node.next
```
Insertion *after* a node is O(1) (you have the node). Insertion/deletion *before* a node is O(n) (find the predecessor).

**Doubly** (from https://en.wikipedia.org/wiki/Doubly_linked_list):
```
remove(node):                // works from ANY node's address
    node.prev.next  := node.next
    node.next.prev  := node.prev
insertBefore(node, newNode): // symmetric, O(1), from the node alone
    newNode.prev  := node
    newNode.next  := node
    node.prev.next := newNode
    node.prev     := newNode
```
Insertion and deletion are **O(1) from any node** because the node knows both neighbors. The doubly list also keeps handles to **both ends** (`firstNode` + `lastNode`) so backward traversal starts at `list.lastNode` and follows `.prev`.

**Traversal:** singly is one direction only (head→null). Doubly goes either way — "The direction of traversal can change many times, if desired." (Wikipedia doubly: https://en.wikipedia.org/wiki/Doubly_linked_list.)

## The tradeoff (the decision)

| Dimension | Singly | Doubly |
|---|---|---|
| Space per node | data + 1 pointer | data + 2 pointers (more memory) |
| Walk direction | one way (head→tail) | both ways (any node, either way) |
| Delete node | O(1) *if you have the previous node*; else O(n) to find it | **O(1) from the node's address alone** |
| Insert node | O(1) after a known node; O(n) before (find prev) | **O(1) before/after from the node alone** |
| Tail-sharing / persistence | **Yes** (a node can end two lists — Lisp/persistent DS) | **No** (a node can never belong to two lists) |
| Recursive simplicity | **Yes** (recursive DS: merge, reverse are trivial) | harder |
| Random access | O(n) (sequential only) | O(n) (sequential only) |
| Cache/locality | worse (nodes scattered) | worse (nodes scattered, +1 pointer) |

**When to pick which:**
- **Singly** when you only walk forward (most lists, queues-as-linked-lists, persistent/immutable data, tail-sharing, simple recursive algorithms). "Linear singly linked lists also allow **tail-sharing** ... the use of a common final portion of sub-list as the terminal portion of two different lists. ... This is not true with the other variants." (Wikipedia)
- **Doubly** when you need bidirectional access or O(1) delete/insert *given a node* (OS process/thread lists — "Many modern operating systems use doubly linked lists to maintain references to active processes, threads" — LRU caches, in-place edits where you already hold the node).
- **Neither / array** when you need random access or small data (characters/bools) — "linked lists allow only sequential access... another disadvantage is the extra storage needed for references, which often makes them impractical for lists of small data items such as characters or Boolean values, because the storage overhead for the links may exceed by a factor of two or more the size of the data." (Wikipedia). The complexity table: linked list insert/delete at a *known* point = Θ(1), but peek/index = Θ(n), excess space Θ(n) — vs. dynamic array O(1) peek, O(1) amortized end-append, O(n) middle insert + O(1) space.

## The advanced third option: XOR linking (why the pointer isn't free)

A **doubly linked list** costs an extra pointer per node. A **XOR linked list** compresses prev+next into **one** field by storing `prev ⊕ next` in each node. "An XOR linked list compresses the same information into **one** address field by storing the bitwise XOR of the address for *previous* and the address for *next* in one field." You recover the next address with `next = link(current) ⊕ prev`, using XOR's `x⊕x=0` canceling the predecessor (Wikipedia: https://en.wikipedia.org/wiki/XOR_linked_list). It keeps bidirectional traversal with half the pointer storage — but at a price. Its listed drawbacks **include giving up the two defining doubly-linked advantages**:
> "XOR linked lists do **not** provide some of the important advantages of doubly linked lists, such as **the ability to delete a node from the list knowing only its address or the ability to insert a new node before or after an existing node when knowing only the address of the existing node**."

Plus: debuggers can't follow the chain, GC doesn't work (no literal pointers), pointer↔int XOR isn't legal in many languages, and "storage overhead is not generally an overriding issue outside specialized embedded systems" where **unrolling** is the practical alternative. **The lesson:** the doubly extra pointer is not free — it buys *both* two-way movement *and* O(1) address-based insert/delete. A compressed-doubly list keeps the movement but throws away the O(1) ops.

## The Python shape (concrete, from W3Schools)

```python
class Node:                 # singly: one next pointer
    def __init__(self, data):
        self.data = data
        self.next = None

def traverse(head):         # walk head -> null
    cur = head
    while cur:
        print(cur.data, end=" -> ")
        cur = cur.next
    print("null")
```
- Singly = "the simplest kind ... takes up less space in memory because each node has only one address to the next node."
- Doubly = "nodes with addresses to both the previous and the next node ... takes up more memory. But doubly linked lists are good if you want to be able to move both up and down in the list."
- The linked-list-vs-array table: linked = non-contiguous, no fixed size, **O(1) insert/delete with no shifting**, but no random access and more memory; array = contiguous, O(1) index, O(n) middle insert (shift), low memory.

## The single fact

**Singly vs. doubly is a one-pointer decision with three consequences: (1) memory (one next pointer vs. next+prev, the pointer overhead is often 2× for tiny items, so linked lists are bad for characters/bools and beat nothing on cache); (2) direction (singly walks head→tail only and so `insertBefore`/`removeBefore` need the previous node — O(n) to find; doubly walks both ways and can insert/delete from just a node's address because the node knows both neighbors — O(1), no `removeBefore`/`removeAfter` at all); (3) expressiveness (singly is a recursive data structure that tail-shares and supports cheap recursive merge/reverse and persistent structures, which doubly can never do because a node can't be in two lists). The tradeoff is exactly one line: doubly pays a second pointer per node for bidirectional access *and* O(1) delete/insert-from-address; the XOR-linked variant proves the pointer isn't free — it keeps the bidirectional walk but loses the O(1) address-based ops, and unrolled lists are the practical memory middle ground. Pick singly when you walk forward and want simplicity/persistence, doubly when you need two-way movement or in-place edits from a held node, and an array when you need random access or small data.**

## What is still missing

- A **worked interview decision** (a mini "given this problem, which structure?" table with 5–6 concrete problems: queue, LRU cache, in-place deletion, persistent list, Josephus) — the sources state the tradeoffs but not a ready-to-use decision rubric. (Lab work.)
- A **doubly-linked Python implementation** (the W3Schools page only codes singly; the Wikipedia doubly page uses Ada-flavored pseudocode). A runnable Python doubly with `prev`/`next` and O(1) remove-from-node. (Lab work.)
- The **circular** variant in code (both singly and doubly) and when circular genuinely wins over linear+two-handles. (Lab work.)
- A **memory-layout figure** showing how the pointer overhead actually looks (data + 1 vs. data + 2 pointers, contiguous vs. scattered) to make the cache/locality argument visual. (Lab work.)
- The next item: 208 (next in ledger).

## Next targets

- Item 208: (next in ledger)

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

<figure class="dg">
<svg viewBox="0 0 440 306" role="img" aria-label="A singly list: nodes A, B, C each hold data and one next pointer, from head to null. A doubly list: each node holds prev, data and next, with head and tail handles, and links go both ways."><title>A singly list: nodes A, B, C each hold data and one next pointer, from head to null. A doubly list: each node holds prev, data and next, with head and tail handles, and links go both ways.</title><desc>A singly node has one link forward; a doubly node has a link each way, so it costs one more pointer per node.</desc>
<defs><marker id="d206a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Singly: data + next</text>
<text class="s m" x="20" y="72">head</text>
<path class="ln" d="M54,67 H68" marker-end="url(#d206a)"/>
<rect class="bxa" x="70" y="50" width="46" height="34" rx="2"/>
<text class="mono" x="93" y="72" text-anchor="middle">A</text>
<rect class="bx" x="116" y="50" width="30" height="34" rx="2"/>
<circle class="fm" cx="131" cy="67" r="3"/>
<path class="ln" d="M134,67 H178" marker-end="url(#d206a)"/>
<rect class="bxa" x="180" y="50" width="46" height="34" rx="2"/>
<text class="mono" x="203" y="72" text-anchor="middle">B</text>
<rect class="bx" x="226" y="50" width="30" height="34" rx="2"/>
<circle class="fm" cx="241" cy="67" r="3"/>
<path class="ln" d="M244,67 H288" marker-end="url(#d206a)"/>
<rect class="bxa" x="290" y="50" width="46" height="34" rx="2"/>
<text class="mono" x="313" y="72" text-anchor="middle">C</text>
<rect class="bx" x="336" y="50" width="30" height="34" rx="2"/>
<path class="ln" d="M341,79 L361,55"/>
<text class="s m" x="108" y="104" text-anchor="middle">data</text>
<text class="s m" x="151" y="104">next</text>
<text class="s" x="20" y="130">Walk one way only. 1 pointer per node.</text>
<text class="h" x="20" y="168">Doubly: prev + data + next</text>
<rect class="bx" x="20" y="214" width="30" height="34" rx="2"/>
<rect class="bxa" x="50" y="214" width="44" height="34" rx="2"/>
<text class="mono" x="72" y="236" text-anchor="middle">A</text>
<rect class="bx" x="94" y="214" width="30" height="34" rx="2"/>
<path class="ln" d="M25,243 L45,219"/>
<circle class="fm" cx="109" cy="224" r="3"/>
<path class="ln" d="M112,224 H168" marker-end="url(#d206a)"/>
<circle class="fm" cx="185" cy="238" r="3"/>
<path class="ln" d="M182,238 H126" marker-end="url(#d206a)"/>
<rect class="bx" x="170" y="214" width="30" height="34" rx="2"/>
<rect class="bxa" x="200" y="214" width="44" height="34" rx="2"/>
<text class="mono" x="222" y="236" text-anchor="middle">B</text>
<rect class="bx" x="244" y="214" width="30" height="34" rx="2"/>
<circle class="fm" cx="259" cy="224" r="3"/>
<path class="ln" d="M262,224 H318" marker-end="url(#d206a)"/>
<circle class="fm" cx="335" cy="238" r="3"/>
<path class="ln" d="M332,238 H276" marker-end="url(#d206a)"/>
<rect class="bx" x="320" y="214" width="30" height="34" rx="2"/>
<rect class="bxa" x="350" y="214" width="44" height="34" rx="2"/>
<text class="mono" x="372" y="236" text-anchor="middle">C</text>
<rect class="bx" x="394" y="214" width="30" height="34" rx="2"/>
<path class="ln" d="M399,243 L419,219"/>
<text class="s m" x="20" y="192">head</text>
<path class="ln" d="M35,196 V212" marker-end="url(#d206a)"/>
<text class="s m" x="424" y="192" text-anchor="end">tail</text>
<path class="ln" d="M409,196 V212" marker-end="url(#d206a)"/>
<text class="s m" x="185" y="268" text-anchor="middle">prev</text>
<text class="s m" x="259" y="268" text-anchor="middle">next</text>
<text class="s" x="20" y="294">Walk both ways. 2 pointers per node.</text>
</svg>
<figcaption>A singly node has one link forward; a doubly node has a link each way, so it costs one more pointer per node.</figcaption>
</figure>

## The core difference: can you delete a node knowing only its address?

This is the whole "vs." in one sentence. The Wikipedia tradeoff subsection says it exactly:

> "Double-linked lists require more space per node (unless one uses XOR-linking), and their elementary operations are more expensive; but they are often easier to manipulate because they allow fast and easy sequential access to the list in both directions. In a doubly linked list, **one can insert or delete a node in a constant number of operations given only that node's address.** To do the same in a singly linked list, one must have the **address of the pointer** to that node, which is either the handle for the whole list (in case of the first node) or the link field in the *previous* node." (Wikipedia: https://en.wikipedia.org/wiki/Linked_list)

**Why singly can't:** insertion/deletion is about rewiring *two* pointers. In a singly list, removing node `n` means the *previous* node's `.next` must skip over `n`. If you only have `n` (not `n.prev`), you don't know who points at `n` — so `removeBefore`/`insertBefore` need a forward walk to find the predecessor, worst case **O(n)**. The Wikipedia code makes it explicit: "Inserting a node before an existing one cannot be done directly; instead, one must keep track of the previous node and insert a node after it." and "Since it is not possible to iterate backwards, efficient `insertBefore` or `removeBefore` operations are not possible."

**Why doubly can:** the doubly `remove(node)` rewires `node.prev.next` and `node.next.prev` — it reaches both neighbors *from the node itself*. The Wikipedia doubly page: "One subtle consequence ... we also don't need separate 'removeBefore' or 'removeAfter' methods, **because in a doubly linked list we can just use remove(node.prev) or remove(node.next)**." A single `remove(node)` works for **any** node, first/last included.

<figure class="dg">
<svg viewBox="0 0 440 372" role="img" aria-label="Singly: to remove B you must change A.next, but B has no link to A, so you walk from head in O(n). Doubly: B.prev.next is set to B.next and B.next.prev is set to B.prev, so A and C skip B in O(1)."><title>Singly: to remove B you must change A.next, but B has no link to A, so you walk from head in O(n). Doubly: B.prev.next is set to B.next and B.next.prev is set to B.prev, so A and C skip B in O(1).</title><desc>Removing B: the singly list must search for A first; the doubly node reaches both neighbours itself and rewires two links.</desc>
<defs><marker id="d206b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d206bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d206bk" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Singly: remove B, you hold only B</text>
<text class="s m" x="20" y="69">head</text>
<path class="ln" d="M54,64 H68" marker-end="url(#d206b)"/>
<rect class="bx" x="70" y="48" width="50" height="32" rx="4"/>
<text class="mono" x="95" y="69" text-anchor="middle">A</text>
<path class="ln" d="M120,64 H188" marker-end="url(#d206b)"/>
<rect class="bxa" x="190" y="48" width="50" height="32" rx="4"/>
<text class="mono" x="215" y="69" text-anchor="middle">B</text>
<path class="ln" d="M240,64 H308" marker-end="url(#d206b)"/>
<rect class="bx" x="310" y="48" width="50" height="32" rx="4"/>
<text class="mono" x="335" y="69" text-anchor="middle">C</text>
<text class="s m" x="370" y="69">null</text>
<path class="la" d="M215.0,108 V82" marker-end="url(#d206bk)"/>
<text class="s ac" x="215" y="122" text-anchor="middle">you hold B</text>
<text class="s" x="20" y="148">A.next must change, but B has no link back to A.</text>
<text class="s wa" x="20" y="166">Walk from head to find A: O(n).</text>
<text class="h" x="20" y="204">Doubly: remove B from B alone</text>
<rect class="bx" x="70" y="256" width="50" height="32" rx="4"/>
<text class="mono" x="95" y="277" text-anchor="middle">A</text>
<path class="ln dash" d="M120,266 H188" marker-end="url(#d206b)"/>
<path class="ln dash" d="M190,278 H122" marker-end="url(#d206b)"/>
<rect class="bx dash" x="190" y="256" width="50" height="32" rx="4"/>
<text class="mono m" x="215" y="277" text-anchor="middle">B</text>
<path class="ln dash" d="M240,266 H308" marker-end="url(#d206b)"/>
<path class="ln dash" d="M310,278 H242" marker-end="url(#d206b)"/>
<rect class="bx" x="310" y="256" width="50" height="32" rx="4"/>
<text class="mono" x="335" y="277" text-anchor="middle">C</text>
<path class="lo" d="M95.0,254 C95.0,222 335.0,222 335.0,252" marker-end="url(#d206bo)"/>
<text class="s ok" x="215" y="224" text-anchor="middle">B.prev.next = B.next</text>
<path class="lo" d="M335.0,290 C335.0,322 95.0,322 95.0,292" marker-end="url(#d206bo)"/>
<text class="s ok" x="215" y="330" text-anchor="middle">B.next.prev = B.prev</text>
<text class="s ok" x="20" y="360">B reaches both neighbours itself: O(1).</text>
</svg>
<figcaption>Removing B: the singly list must search for A first; the doubly node reaches both neighbours itself and rewires two links.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 460 226" role="img" aria-label="List 1 is X, Y, C, D. List 2 is P, C, D. Both lists share the tail C, D. In a doubly list, C.prev could point to only one of Y or P."><title>List 1 is X, Y, C, D. List 2 is P, C, D. Both lists share the tail C, D. In a doubly list, C.prev could point to only one of Y or P.</title><desc>Tail-sharing: two singly lists can end in the same nodes, which a doubly list cannot do.</desc>
<defs><marker id="d206c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="34">list 1</text>
<path class="ln" d="M66,29 H88" marker-end="url(#d206c)"/>
<rect class="bx" x="90" y="13" width="44" height="32" rx="4"/>
<text class="mono" x="112" y="34" text-anchor="middle">X</text>
<rect class="bx" x="180" y="13" width="44" height="32" rx="4"/>
<text class="mono" x="202" y="34" text-anchor="middle">Y</text>
<path class="ln" d="M134,29 H178" marker-end="url(#d206c)"/>
<text class="s m" x="20" y="154">list 2</text>
<path class="ln" d="M66,149 H178" marker-end="url(#d206c)"/>
<rect class="bx" x="180" y="133" width="44" height="32" rx="4"/>
<text class="mono" x="202" y="154" text-anchor="middle">P</text>
<rect class="bxo" x="270" y="73" width="44" height="32" rx="4"/>
<text class="mono" x="292" y="94" text-anchor="middle">C</text>
<rect class="bxo" x="360" y="73" width="44" height="32" rx="4"/>
<text class="mono" x="382" y="94" text-anchor="middle">D</text>
<path class="ln" d="M224,29 C250,29 250,89 268,89" marker-end="url(#d206c)"/>
<path class="ln" d="M224,149 C250,149 250,89 268,89" marker-end="url(#d206c)"/>
<path class="ln" d="M314,89 H358" marker-end="url(#d206c)"/>
<text class="s m" x="410" y="94">null</text>
<text class="s ok" x="315" y="132" text-anchor="middle">shared tail</text>
<text class="s" x="20" y="196">Singly: C has no prev, so two lists can share it.</text>
<text class="s wa" x="20" y="214">Doubly: C.prev can name only Y or P, not both.</text>
</svg>
<figcaption>Tail-sharing: two singly lists can end in the same nodes, which a doubly list cannot do.</figcaption>
</figure>

## The advanced third option: XOR linking (why the pointer isn't free)

A **doubly linked list** costs an extra pointer per node. A **XOR linked list** compresses prev+next into **one** field by storing `prev ⊕ next` in each node. "An XOR linked list compresses the same information into **one** address field by storing the bitwise XOR of the address for *previous* and the address for *next* in one field." You recover the next address with `next = link(current) ⊕ prev`, using XOR's `x⊕x=0` canceling the predecessor (Wikipedia: https://en.wikipedia.org/wiki/XOR_linked_list). It keeps bidirectional traversal with half the pointer storage — but at a price. Its listed drawbacks **include giving up the two defining doubly-linked advantages**:
> "XOR linked lists do **not** provide some of the important advantages of doubly linked lists, such as **the ability to delete a node from the list knowing only its address or the ability to insert a new node before or after an existing node when knowing only the address of the existing node**."

Plus: debuggers can't follow the chain, GC doesn't work (no literal pointers), pointer↔int XOR isn't legal in many languages, and "storage overhead is not generally an overriding issue outside specialized embedded systems" where **unrolling** is the practical alternative. **The lesson:** the doubly extra pointer is not free — it buys *both* two-way movement *and* O(1) address-based insert/delete. A compressed-doubly list keeps the movement but throws away the O(1) ops.

<figure class="dg">
<svg viewBox="0 0 450 282" role="img" aria-label="An XOR list with nodes A, B, C, D at example addresses 0x10, 0x20, 0x30, 0x40. Each link field is prev xor next: 0x20, 0x20, 0x60, 0x30. Walking forward, next equals link xor prev. Holding only C is not enough to find its neighbours."><title>An XOR list with nodes A, B, C, D at example addresses 0x10, 0x20, 0x30, 0x40. Each link field is prev xor next: 0x20, 0x20, 0x60, 0x30. Walking forward, next equals link xor prev. Holding only C is not enough to find its neighbours.</title><desc>An XOR list keeps one field per node and still walks both ways, but only if you know the node you came from.</desc>
<text class="s m" x="20" y="18">link = address of prev ⊕ address of next</text>
<text class="s m" x="60" y="46" text-anchor="middle">@0x10</text>
<rect class="bxa" x="20" y="52" width="80" height="46" rx="4"/>
<text class="h" x="60" y="71" text-anchor="middle">A</text>
<text class="s" x="60" y="89" text-anchor="middle">link 0x20</text>
<text class="s m" x="170" y="46" text-anchor="middle">@0x20</text>
<rect class="bxa" x="130" y="52" width="80" height="46" rx="4"/>
<text class="h" x="170" y="71" text-anchor="middle">B</text>
<text class="s" x="170" y="89" text-anchor="middle">link 0x20</text>
<text class="s m" x="280" y="46" text-anchor="middle">@0x30</text>
<rect class="bxa" x="240" y="52" width="80" height="46" rx="4"/>
<text class="h" x="280" y="71" text-anchor="middle">C</text>
<text class="s" x="280" y="89" text-anchor="middle">link 0x60</text>
<text class="s m" x="390" y="46" text-anchor="middle">@0x40</text>
<rect class="bxa" x="350" y="52" width="80" height="46" rx="4"/>
<text class="h" x="390" y="71" text-anchor="middle">D</text>
<text class="s" x="390" y="89" text-anchor="middle">link 0x30</text>
<path class="ln dash" d="M100,75 H130"/>
<path class="ln dash" d="M210,75 H240"/>
<path class="ln dash" d="M320,75 H350"/>
<text class="s m" x="60" y="118" text-anchor="middle">0x00⊕0x20</text>
<text class="s m" x="170" y="118" text-anchor="middle">0x10⊕0x30</text>
<text class="s m" x="280" y="118" text-anchor="middle">0x20⊕0x40</text>
<text class="s m" x="390" y="118" text-anchor="middle">0x30⊕0x00</text>
<text class="h" x="20" y="156">Walk forward: next = link ⊕ prev</text>
<text class="s mono" x="20" y="180">at A, prev 0x00: 0x20 ⊕ 0x00 = 0x20 → B</text>
<text class="s mono" x="20" y="200">at B, prev 0x10: 0x20 ⊕ 0x10 = 0x30 → C</text>
<text class="s mono" x="20" y="220">at C, prev 0x20: 0x60 ⊕ 0x20 = 0x40 → D</text>
<text class="s wa" x="20" y="252">Hold only C (0x30)? Its link 0x60 is useless</text>
<text class="s wa" x="20" y="270">without B or D, so no O(1) delete from C.</text>
</svg>
<figcaption>An XOR list keeps one field per node and still walks both ways, but only if you know the node you came from.</figcaption>
</figure>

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

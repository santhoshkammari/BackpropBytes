# 51 — Binary trees & BSTs

**Part:** Data Structures & Algorithms (Coding Interviews)
**Section:** Trees → Tries → Heaps
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A **binary tree** is a rooted tree where every node has at most two children. NIST gives the formal definition (after CLRS, page 94): "A binary tree either is empty (no nodes), or has a root node, a left binary tree, and a right binary tree" (https://xlinux.nist.gov/dads/HTML/binarytree.html). That definition is recursive, and so is almost every algorithm on trees: solve the left subtree, solve the right subtree, combine.

A **binary search tree (BST)** is a binary tree with an order invariant: everything in the left subtree is smaller than the node, everything in the right subtree is larger. Wikipedia phrases it as a strict total order: keys greater than node A go in A's right subtree, keys equal to or less than A go in A's left subtree (https://en.wikipedia.org/wiki/Binary_search_tree). The invariant turns a tree into a searchable dictionary.

This note covers the interview canon: the four traversals, recursion vs iteration, depth/height/diameter, balance checks and path sums, LCA, serialize/deserialize, the three BST operations, and BST validation.

## Where it sits

`content/tree.json` shows this section (Trees → Tries → Heaps) has only topics 51, 52 and 53, and no long reads or guides. So there is no book chapter to start from: this note is built from primary sources (Wikipedia, NIST DADS, cp-algorithms, GeeksforGeeks, Princeton Algorithms, MIT OCW).

## 1. The shape and the words

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A seven-node binary tree. Node 1 is the root at depth 0, nodes 2 and 3 sit at depth 1, and nodes 4, 5, 6, 7 are leaves at depth 2. The dashed box marks the subtree rooted at 2. The height is 2 edges, or three levels.">
<text class="h" x="20" y="22">Anatomy of a binary tree</text>
<path class="ln" d="M240,58 L150,92"/>
<path class="ln" d="M240,58 L330,92"/>
<path class="ln" d="M150,128 L100,162"/>
<path class="ln" d="M150,128 L200,162"/>
<path class="ln" d="M330,128 L280,162"/>
<path class="ln" d="M330,128 L380,162"/>
<rect class="gr dash" x="72" y="82" width="156" height="120"/>
<circle class="bxa" cx="240" cy="40" r="18"/>
<text x="240" y="45" text-anchor="middle">1</text>
<circle class="bxa" cx="150" cy="110" r="18"/>
<text x="150" y="115" text-anchor="middle">2</text>
<circle class="bxa" cx="330" cy="110" r="18"/>
<text x="330" y="115" text-anchor="middle">3</text>
<circle class="bxo" cx="100" cy="180" r="18"/>
<text x="100" y="185" text-anchor="middle">4</text>
<circle class="bxo" cx="200" cy="180" r="18"/>
<text x="200" y="185" text-anchor="middle">5</text>
<circle class="bxo" cx="280" cy="180" r="18"/>
<text x="280" y="185" text-anchor="middle">6</text>
<circle class="bxo" cx="380" cy="180" r="18"/>
<text x="380" y="185" text-anchor="middle">7</text>
<text class="s m" x="264" y="34">root</text>
<text class="s m" x="100" y="216" text-anchor="middle">leaf</text>
<text class="s m" x="80" y="100">subtree</text>
<text class="s m" x="20" y="45">depth 0</text>
<text class="s m" x="20" y="115">depth 1</text>
<text class="s m" x="20" y="185">depth 2</text>
<text class="s m" x="240" y="250" text-anchor="middle">height = 2 edges = 3 levels</text>
</svg>
<figcaption>Depth counts edges above a node; height counts edges below it. Here both are 2, and the tree has 7 nodes.</figcaption>
</figure>

The vocabulary is small but overloaded (Wikipedia: https://en.wikipedia.org/wiki/Binary_tree):

- **root**: the only node with no parent. **Leaf**: a node with no children. **Internal**: a node with at least one child.
- **edge**: a parent-child link. A tree of `n` nodes has exactly `n - 1` edges.
- **depth** of a node: edges from the root down to it. **height** of a node: edges on the longest path from it down to a leaf. The height of the tree is the height of its root, which is also the maximum depth.
- **level**: usually depth + 1 (root at level 1), but some texts start at 0. Say which one you mean.
- **subtree** at `x`: `x` plus all its descendants.
- **ancestor / descendant**: a node is an ancestor of itself in the standard reflexive convention; interview statements vary, read the problem.

Conventions on height differ and that is a real source of off-by-one bugs. NIST: "If a tree has only one node (the root), the height is zero. The height of an empty tree is not defined" (https://xlinux.nist.gov/dads/HTML/height.html). CLRS counts edges too but gives an empty tree height −1, which is exactly what makes the recurrence `h = 1 + max(hL, hR)` clean in code. Some books count nodes (leaf height 1). Pick one, write it in a comment.

Special shapes (all from the Wikipedia binary tree page):

- **full / proper / strict**: every node has 0 or 2 children.
- **perfect**: every internal node has 2 children and all leaves are at the same depth. With height `h` it has `2^(h+1) - 1` nodes and `2^h` leaves.
- **complete**: every level is full except possibly the last, and the last level is filled left to right. This is the shape a binary heap uses.
- **balanced**: usually "for every node, the heights of the two subtrees differ by at most 1". Other schemes (red-black, weight-balanced) use different definitions.
- **degenerate / pathological**: every node has one child. It behaves like a linked list, so search is `O(n)`.

Two counting facts show up in proofs and interviews: in any non-empty binary tree the number of leaves is one more than the number of nodes with two children (`l = i2 + 1`), and the number of null child links is `n + 1`. Both follow from `n = e + 1` (https://en.wikipedia.org/wiki/Binary_tree).

## 2. Two ways to store a tree

**Nodes and pointers** (the default in Python):

```python
class Node:
    def __init__(self, val, left=None, right=None):
        self.val, self.left, self.right = val, left, right
```

Each node holds its value and two references (plus an optional `parent`). Wikipedia notes this wastes memory because more than half of the child pointers are null in a typical binary tree; a threaded tree reclaims them.

**Array in level order** (the heap layout). For a complete tree, index `i` (0-based) has children `2i + 1` and `2i + 2` and parent `(i - 1) // 2`; with 1-based indexing children are `2i` and `2i + 1` and the parent is `i // 2` (https://en.wikipedia.org/wiki/Binary_tree, https://xlinux.nist.gov/dads/HTML/completeBinaryTree.html). It wastes no space for a complete tree and has great locality, but a skewed tree of `n` nodes needs an array of length `2^n - 1`: the array is exponential in the height.

## 3. The four traversals

Every traversal is the same three-step skeleton, with the "visit" placed differently relative to the two recursive calls:

- **preorder** (NLR): visit, left, right.
- **inorder** (LNR): left, visit, right.
- **postorder** (LRN): left, right, visit.
- **level order**: breadth-first, one queue, nodes in rows top to bottom.

<figure class="dg">
<svg viewBox="0 0 480 326" role="img" aria-label="One seven-node tree and its four traversal outputs. Preorder is 1 2 4 5 3 6 7, inorder is 4 2 5 1 6 3 7, postorder is 4 5 2 6 7 3 1, and level order is 1 2 3 4 5 6 7.">
<text class="h" x="20" y="22">One tree, four orders</text>
<path class="ln" d="M240,58 L150,92"/>
<path class="ln" d="M240,58 L330,92"/>
<path class="ln" d="M150,128 L100,162"/>
<path class="ln" d="M150,128 L200,162"/>
<path class="ln" d="M330,128 L280,162"/>
<path class="ln" d="M330,128 L380,162"/>
<circle class="bxa" cx="240" cy="40" r="18"/>
<text x="240" y="45" text-anchor="middle">1</text>
<circle class="bxa" cx="150" cy="110" r="18"/>
<text x="150" y="115" text-anchor="middle">2</text>
<circle class="bxa" cx="330" cy="110" r="18"/>
<text x="330" y="115" text-anchor="middle">3</text>
<circle class="bxa" cx="100" cy="180" r="18"/>
<text x="100" y="185" text-anchor="middle">4</text>
<circle class="bxa" cx="200" cy="180" r="18"/>
<text x="200" y="185" text-anchor="middle">5</text>
<circle class="bxa" cx="280" cy="180" r="18"/>
<text x="280" y="185" text-anchor="middle">6</text>
<circle class="bxa" cx="380" cy="180" r="18"/>
<text x="380" y="185" text-anchor="middle">7</text>
<text class="s mono m" x="20" y="230">pre</text>
<text class="s mono" x="70" y="230">1 2 4 5 3 6 7</text>
<text class="s mono m" x="20" y="258">in</text>
<text class="s mono" x="70" y="258">4 2 5 1 6 3 7</text>
<text class="s mono m" x="20" y="286">post</text>
<text class="s mono" x="70" y="286">4 5 2 6 7 3 1</text>
<text class="s mono m" x="20" y="314">level</text>
<text class="s mono" x="70" y="314">1 2 3 4 5 6 7</text>
</svg>
<figcaption>The same seven nodes, four orders. Inorder reads the tree as left column, root, right column; level order reads it row by row.</figcaption>
</figure>

What each order is for (Wikipedia, Tree traversal, https://en.wikipedia.org/wiki/Tree_traversal):

- **preorder**: copy a tree, print a prefix expression from an expression tree, serialize a tree.
- **inorder**: on a BST it yields the keys in ascending order (reverse inorder gives descending). This is the single most useful property in the whole topic.
- **postorder**: free/delete a tree (children before parent), evaluate an expression tree to postfix/RPN, and any bottom-up computation (heights, sums, diameter, balance).
- **level order**: row-by-row output, right-side view, zigzag, minimum depth, connecting siblings, serialization in LeetCode's `[1,2,3,null,...]` format.

No single traversal determines a tree. With distinct values, preorder + inorder or postorder + inorder do; preorder + postorder leaves ambiguity (Wikipedia: https://en.wikipedia.org/wiki/Tree_traversal). This is exactly why serialization needs null markers (section 8).

A note on level order's space: the queue holds at most one level, so it is `O(w)` where `w` is the maximum width; for a perfect tree the last level has about half the nodes. DFS uses `O(h)` instead, which is much smaller for a balanced tree but `O(n)` for a chain.

## 4. Recursive vs iterative

Recursion is the natural implementation, and the call stack *is* the traversal stack. Its depth is the height `h`, so space is `O(h)`. In Python that is a practical limit: CPython's default recursion limit is 1000 (`sys.getrecursionlimit()`, see https://docs.python.org/3/library/sys.html#sys.setrecursionlimit), so a chain of a few thousand nodes raises `RecursionError` even though the algorithm is correct. Two escapes: raise the limit (risky, the C stack can still overflow) or write the traversal iteratively.

<figure class="dg">
<svg viewBox="0 0 480 376" role="img" aria-label="Iterative inorder trace on a five-node tree. The stack starts empty. Push 1, 2, 4, so the stack is 1 2 4. Pop 4 and output 4. Pop 2, output 2, push 5. Pop 5 and output 5. Pop 1, output 1, push 3. Pop 3 and output 3. The final output is 4 2 5 1 3.">
<text class="h" x="20" y="22">Iterative inorder: the explicit stack</text>
<path class="ln" d="M240,50 L160,100"/>
<path class="ln" d="M240,50 L320,100"/>
<path class="ln" d="M160,100 L110,150"/>
<path class="ln" d="M160,100 L210,150"/>
<circle class="bxa" cx="240" cy="50" r="16"/>
<text x="240" y="55" text-anchor="middle">1</text>
<circle class="bxa" cx="160" cy="100" r="16"/>
<text x="160" y="105" text-anchor="middle">2</text>
<circle class="bxa" cx="320" cy="100" r="16"/>
<text x="320" y="105" text-anchor="middle">3</text>
<circle class="bxa" cx="110" cy="150" r="16"/>
<text x="110" y="155" text-anchor="middle">4</text>
<circle class="bxa" cx="210" cy="150" r="16"/>
<text x="210" y="155" text-anchor="middle">5</text>
<text class="s m" x="150" y="186">stack (bottom → top)</text>
<text class="s m" x="330" y="186">output</text>
<text class="s mono m" x="20" y="214">push 1,2,4</text>
<rect class="bx" x="150" y="198" width="34" height="24" rx="3"/>
<text class="s mono" x="167" y="214" text-anchor="middle">1</text>
<rect class="bx" x="184" y="198" width="34" height="24" rx="3"/>
<text class="s mono" x="201" y="214" text-anchor="middle">2</text>
<rect class="bx" x="218" y="198" width="34" height="24" rx="3"/>
<text class="s mono" x="235" y="214" text-anchor="middle">4</text>
<text class="s mono m" x="20" y="244">pop 4, visit</text>
<rect class="bx" x="150" y="228" width="34" height="24" rx="3"/>
<text class="s mono" x="167" y="244" text-anchor="middle">1</text>
<rect class="bx" x="184" y="228" width="34" height="24" rx="3"/>
<text class="s mono" x="201" y="244" text-anchor="middle">2</text>
<text class="s mono ok" x="330" y="244">4</text>
<text class="s mono m" x="20" y="274">pop 2, push 5</text>
<rect class="bx" x="150" y="258" width="34" height="24" rx="3"/>
<text class="s mono" x="167" y="274" text-anchor="middle">1</text>
<rect class="bx" x="184" y="258" width="34" height="24" rx="3"/>
<text class="s mono" x="201" y="274" text-anchor="middle">5</text>
<text class="s mono ok" x="330" y="274">4 2</text>
<text class="s mono m" x="20" y="304">pop 5, visit</text>
<rect class="bx" x="150" y="288" width="34" height="24" rx="3"/>
<text class="s mono" x="167" y="304" text-anchor="middle">1</text>
<text class="s mono ok" x="330" y="304">4 2 5</text>
<text class="s mono m" x="20" y="334">pop 1, push 3</text>
<rect class="bx" x="150" y="318" width="34" height="24" rx="3"/>
<text class="s mono" x="167" y="334" text-anchor="middle">3</text>
<text class="s mono ok" x="330" y="334">4 2 5 1</text>
<text class="s mono m" x="20" y="364">pop 3, visit</text>
<text class="s mono ok" x="330" y="364">4 2 5 1 3</text>
</svg>
<figcaption>The iterative version replaces the call stack with a list. Push every left child, pop and visit, then move to the right child. Time O(n), space O(h).</figcaption>
</figure>

The three iterative DFS forms:

- **inorder**: `while stack or cur:` then `while cur: push(cur); cur = cur.left`, then `cur = pop(); visit(cur); cur = cur.right`.
- **preorder**: pop, visit, push right then left (so left comes off first).
- **postorder**: either two stacks (push root to `s1`; pop to `s2`, push left then right to `s1`; finally reverse `s2`), or one stack with a `last_visited` pointer (GfG: https://www.geeksforgeeks.org/iterative-postorder-traversal/).
- **level order**: `collections.deque`; `popleft`, then append children.

**Morris traversal** removes the stack entirely: while going left, point the rightmost node of the left subtree (the inorder predecessor) back at the current node, then follow that thread back and undo it. Time stays `O(n)` (each edge is walked at most twice), space becomes `O(1)`, and the tree is restored on the way out (Wikipedia: https://en.wikipedia.org/wiki/Tree_traversal; https://en.wikipedia.org/wiki/Threaded_binary_tree). The price is mutation during the walk (not safe with concurrent readers) and much trickier code.

Rule of thumb: recursion for clarity, an explicit stack when the tree can be deep, Morris only when `O(1)` space is the point (or when asked "without recursion and without stack").

## 5. Depth, height, diameter

`max_depth(root)` is the height: `0` for null and `1 + max(left, right)` otherwise (a leaf is 1, i.e. height in nodes; subtract 1 for edges). `min_depth` is the same with `min`, but a node with only one child is not a leaf: the minimum-depth definition has to keep descending through the missing side. That asymmetry is the classic `minDepth` bug.

The **diameter** is the number of edges on the longest path between any two nodes in the tree (GfG: https://www.geeksforgeeks.org/diameter-of-a-binary-tree/). It does **not** have to pass through the root. The O(n) solution runs one postorder pass and keeps a global best:

```python
def diameter(root):
    best = 0                       # edges
    def h(n):                      # height in edges, null = -1
        nonlocal best
        if not n: return -1
        l, r = h(n.left), h(n.right)
        best = max(best, l + r + 2) # path that turns at n
        return 1 + max(l, r)        # best downward arm
    h(root)
    return best
```

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A tree where the longest path runs from node 7 up through 5, 2 and 1, then down through 3 to 6: five edges. At root 1 the left subtree height is 2 and the right subtree height is 1, so the path through the root is 2 plus 1 plus 2, five edges. The diameter is the maximum over every node of left height plus right height plus 2.">
<text class="h" x="20" y="22">Diameter: the longest path, not the root's path</text>
<path class="ln" d="M240,58 L140,82"/>
<path class="ln" d="M240,58 L340,82"/>
<path class="ln" d="M140,118 L90,142"/>
<path class="ln" d="M140,118 L190,142"/>
<path class="ln" d="M340,118 L390,142"/>
<path class="ln" d="M190,178 L150,202"/>
<path class="ln" d="M190,178 L230,202"/>
<path class="lo" d="M150,202 L190,178"/>
<path class="lo" d="M190,178 L140,118"/>
<path class="lo" d="M140,118 L240,58"/>
<path class="lo" d="M240,58 L340,118"/>
<path class="lo" d="M340,118 L390,142"/>
<circle class="bx" cx="240" cy="40" r="18"/>
<text x="240" y="45" text-anchor="middle">1</text>
<circle class="bxo" cx="140" cy="100" r="18"/>
<text x="140" y="105" text-anchor="middle">2</text>
<circle class="bxo" cx="340" cy="100" r="18"/>
<text x="340" y="105" text-anchor="middle">3</text>
<circle class="bx" cx="90" cy="160" r="18"/>
<text x="90" y="165" text-anchor="middle">4</text>
<circle class="bxo" cx="190" cy="160" r="18"/>
<text x="190" y="165" text-anchor="middle">5</text>
<circle class="bxo" cx="390" cy="160" r="18"/>
<text x="390" y="165" text-anchor="middle">6</text>
<circle class="bxo" cx="150" cy="220" r="18"/>
<text x="150" y="225" text-anchor="middle">7</text>
<circle class="bx" cx="230" cy="220" r="18"/>
<text x="230" y="225" text-anchor="middle">8</text>
<text class="s mono" x="20" y="262">through 1: 2 + 1 + 2 = 5 edges</text>
<text class="s mono" x="20" y="286">diameter = max(dL, dR, hL + hR + 2)</text>
<text class="s m" x="20" y="304">the best path can sit inside one subtree, so keep all three</text>
</svg>
<figcaption>The highlighted path 7-5-2-1-3-6 has 5 edges. At every node the best path is either in a subtree or turns there, which gives the one-pass recurrence.</figcaption>
</figure>

Why not compute the height at every node? That is `O(n)` work per node, `O(n^2)` total on a skewed tree. The single postorder pass returns the height and updates the best as a side effect, `O(n)` time and `O(h)` stack.

Watch the off-by-one: with `h(null) = -1` (height in edges), a leaf has `h = 0` and the path that turns at a node has `hL + 1 + hR + 1 = hL + hR + 2` edges. If you define height in nodes instead (leaf = 1), the same path is `hL + hR`.

Diameter in **nodes** is the edge diameter + 1. LeetCode's "Diameter of Binary Tree" asks for edges; read the return convention before typing.

## 6. Balanced checks and path sums

**Height-balanced** means: for every node, `|height(left) - height(right)| <= 1` (GfG: https://www.geeksforgeeks.org/how-to-determine-if-a-binary-tree-is-balanced/; Wikipedia: https://en.wikipedia.org/wiki/Binary_tree). AVL trees enforce exactly this, with the balance factor `BF(X) = height(right) - height(left)` kept in {-1, 0, 1} (https://en.wikipedia.org/wiki/AVL_tree).

The naive check calls `height()` at every node: `O(n^2)` on a skewed tree. The O(n) version returns the height, or a sentinel `-1` as soon as any subtree is unbalanced:

```python
def balanced(root):
    def h(n):
        if not n: return 0
        l, r = h(n.left), h(n.right)
        if l < 0 or r < 0 or abs(l - r) > 1: return -1
        return 1 + max(l, r)
    return h(root) >= 0
```

"Balanced" unqualified is ambiguous: a red-black tree is balanced by black height, not by this ±1 rule, yet both guarantee `O(log n)` height.

**Path sums** come in a family, and each one has a different "shape" of path:

- **root-to-leaf sum equals target** (LeetCode 112): subtract the node value and require the target to hit 0 *at a leaf* (`not node.left and not node.right`). Checking at `None` instead of at a leaf accepts a path that ends early. The empty tree with target 0 is the edge case.
- **all such paths** (113): same recursion plus a `path` list with append/backtrack.
- **maximum path sum, any node to any node** (124): at each node take `node.val + max(0, left) + max(0, right)` as a candidate, and return `node.val + max(0, max(left, right))` to the parent. Clamping at 0 drops negative arms, but the node itself is always counted, so an all-negative tree returns its largest value (GfG: https://www.geeksforgeeks.org/find-maximum-path-sum-in-a-binary-tree/).
- **count paths summing to k** (437): prefix sums on the root-to-node path plus a hash map of counts; `O(n)`.
- **sum root to leaf numbers** (129): carry `acc * 10 + val` down.

```python
def has_path_sum(root, target):
    if not root: return False
    if not root.left and not root.right: return target == root.val
    return has_path_sum(root.left, target - root.val) or \
           has_path_sum(root.right, target - root.val)
```

The common pattern: **state going down** (remaining sum, current path, bounds) versus **state coming up** (height, sum, count). Most tree problems are one of these two, or both at once.

## 7. Lowest common ancestor

The **LCA** of two nodes is the deepest node that has both as descendants (GfG: https://www.geeksforgeeks.org/lowest-common-ancestor-binary-tree-set-1/; cp-algorithms: https://cp-algorithms.com/graph/lca.html). For a general binary tree and one query, a postorder search is enough:

```python
def lca(root, p, q):
    if not root or root is p or root is q: return root
    left = lca(root.left, p, q)
    right = lca(root.right, p, q)
    return root if left and right else left or right
```

If both subtrees return something, the two targets split there, so the current node is the LCA. Otherwise pass the one non-null result up. `O(n)` time, `O(h)` space.

<figure class="dg">
<svg viewBox="0 0 480 460" role="img" aria-label="Top: a general binary tree with 7 and 4 highlighted; their lowest common ancestor is 2. Bottom: a BST with 4 and 9 highlighted; walking from 6 keeps the node because 4 is less than 6 and 9 is greater.">
<text class="h" x="20" y="22">LCA: where the two paths meet</text>
<path class="ln" d="M240,58 L150,82"/>
<path class="ln" d="M240,58 L330,82"/>
<path class="ln" d="M150,118 L100,142"/>
<path class="ln" d="M150,118 L200,142"/>
<path class="ln" d="M200,178 L170,202"/>
<path class="ln" d="M200,178 L230,202"/>
<circle class="bx" cx="240" cy="40" r="18"/>
<text x="240" y="45" text-anchor="middle">3</text>
<circle class="bx" cx="150" cy="100" r="18"/>
<text x="150" y="105" text-anchor="middle">5</text>
<circle class="bx" cx="330" cy="100" r="18"/>
<text x="330" y="105" text-anchor="middle">1</text>
<circle class="bx" cx="100" cy="160" r="18"/>
<text x="100" y="165" text-anchor="middle">6</text>
<circle class="bxa" cx="200" cy="160" r="18"/>
<text x="200" y="165" text-anchor="middle">2</text>
<circle class="bxo" cx="170" cy="220" r="18"/>
<text x="170" y="225" text-anchor="middle">7</text>
<circle class="bxo" cx="230" cy="220" r="18"/>
<text x="230" y="225" text-anchor="middle">4</text>
<text class="s ok" x="360" y="170">LCA(7,4) = 2</text>
<text class="s m" x="360" y="190">both sides returned</text>
<path class="ln" d="M240,298 L150,322"/>
<path class="ln" d="M240,298 L330,322"/>
<path class="ln" d="M150,358 L100,382"/>
<path class="ln" d="M150,358 L200,382"/>
<path class="ln" d="M330,358 L280,382"/>
<path class="ln" d="M330,358 L380,382"/>
<circle class="bxa" cx="240" cy="280" r="18"/>
<text x="240" y="285" text-anchor="middle">6</text>
<circle class="bx" cx="150" cy="340" r="18"/>
<text x="150" y="345" text-anchor="middle">2</text>
<circle class="bx" cx="330" cy="340" r="18"/>
<text x="330" y="345" text-anchor="middle">8</text>
<circle class="bx" cx="100" cy="400" r="18"/>
<text x="100" y="405" text-anchor="middle">0</text>
<circle class="bxo" cx="200" cy="400" r="18"/>
<text x="200" y="405" text-anchor="middle">4</text>
<circle class="bx" cx="280" cy="400" r="18"/>
<text x="280" y="405" text-anchor="middle">7</text>
<circle class="bxo" cx="380" cy="400" r="18"/>
<text x="380" y="405" text-anchor="middle">9</text>
<text class="s mono" x="20" y="440">4 &lt; 6 &lt; 9: 6 is between the keys, so 6 is the LCA</text>
</svg>
<figcaption>Top: the general-tree search returns a node from both sides at 2. Bottom: in a BST the first node whose value lies between the two keys is the LCA, so the walk is O(h).</figcaption>
</figure>

For a **BST** it is simpler: walk from the root. If both keys are smaller, go left; if both are larger, go right; otherwise the current node is between them and is the LCA. `O(h)`, no recursion needed:

```python
def lca_bst(root, p, q):
    lo, hi = min(p.val, q.val), max(p.val, q.val)
    while root:
        if root.val < lo: root = root.right
        elif root.val > hi: root = root.left
        else: return root
```

For **many queries** on a static tree, preprocess. Binary lifting stores `up[k][v]`, the `2^k`-th ancestor of `v`, costing `O(n log n)` space and time, `O(log n)` per query (cp-algorithms: https://cp-algorithms.com/graph/lca_binary_lifting.html). Euler tour + RMQ gives `O(1)` queries after `O(n)` preprocessing. LCA also gives tree distance: `dist(u, v) = depth(u) + depth(v) - 2 * depth(lca)`.

## 8. Serialize and deserialize

The goal: a string (or list) that captures the tree exactly, and a decoder that rebuilds the identical tree. The hard part is that a traversal alone is ambiguous: preorder `[1, 2]` could be 2 as the left child or as the right child. Two ways out:

- **Keep the nulls.** Preorder with a marker: `1,2,#,#,3,4,#,#,#`. Deserialization reads the tokens in the same order: a number creates a node and recursively consumes its left and right; `#` returns null. This is GfG's first solution (https://www.geeksforgeeks.org/serialize-deserialize-binary-tree/).
- **Use two orders.** Preorder + inorder rebuilds the tree when values are distinct: the first preorder item is the root, its position in inorder splits left/right, recurse. Use a hash map from value to inorder index for `O(n)`.

Level-order serialization with null markers is the format LeetCode displays, e.g. `[1,2,3,null,4]`; it is nice for humans and easy with a queue.

Gotchas: pick a delimiter that cannot appear in values (or escape it), distinguish `#` from the string `"#"`, handle the empty tree, negative numbers, duplicates (preorder + inorder needs distinct values; null markers do not), and deeply skewed trees (the recursive version hits Python's recursion limit; write the preorder decoder with an explicit stack or an index-based loop).

## 9. BST: search, insert, delete

The invariant: `left subtree < node < right subtree`, everywhere, not just at the direct children. Search and insert are just the walk, `O(h)`:

```python
def search(root, key):
    while root and root.val != key:
        root = root.left if key < root.val else root.right
    return root

def insert(root, key):
    if not root: return Node(key)
    if key < root.val: root.left = insert(root.left, key)
    elif key > root.val: root.right = insert(root.right, key)
    return root
```

Delete has three cases (Wikipedia: https://en.wikipedia.org/wiki/Binary_search_tree):

1. **Leaf**: remove it.
2. **One child**: splice the child in its place.
3. **Two children**: replace the value with its inorder successor (the minimum of the right subtree) or its inorder predecessor (max of the left), then delete that successor from the right subtree. The successor has at most a right child, so the recursive call lands in case 1 or 2.

```python
def delete(root, key):
    if not root: return None
    if key < root.val: root.left = delete(root.left, key)
    elif key > root.val: root.right = delete(root.right, key)
    else:
        if not root.left: return root.right
        if not root.right: return root.left
        succ = root.right
        while succ.left: succ = succ.left
        root.val = succ.val
        root.right = delete(root.right, succ.val)
    return root
```

The complexity is `O(h)` per operation. `h` is `log n` when balanced and `n - 1` in the worst case: insert sorted keys and the tree is a linked list (Wikipedia: https://en.wikipedia.org/wiki/Binary_search_tree). That is why balanced variants exist: AVL trees (`O(log n)` height, strict ±1 balance), red-black trees (height `< 2 log2(n + 1)`, fewer rotations), splay trees (amortized), treaps (random priority, expected `O(log n)`), and B-trees for disk. All of them keep the BST invariant and fix the height with **rotations**, local `O(1)` pointer rewiring that preserves inorder:

```text
right rotate at y:          left rotate at x:
      y                        x
     / \                      / \
    x   c    -------->       a   y
   / \                          / \
  a   b                        b   c
x.right (b) becomes y.left; y becomes x.right
```

The other BST-only tricks worth knowing: `min/max` walk left/right; **successor** is `min(node.right)` if there is a right child, else the nearest ancestor you reached from its left side; kth smallest is an inorder counter; floor/ceil are the last key seen on the way down; a range sum prunes subtrees outside the range; and a sorted array becomes a balanced BST by taking the middle as the root.

## 10. Validate a BST

The classic bug is checking only the parent-child pairs:

```python
def wrong(root):
    if not root: return True
    if root.left and root.left.val >= root.val: return False
    if root.right and root.right.val <= root.val: return False
    return wrong(root.left) and wrong(root.right)
```

The tree `10 -> right 20 -> left 9` passes this (`9 < 20`) but is not a BST, because 9 sits in the right subtree of 10 and must be greater than 10 (GfG's example: https://www.geeksforgeeks.org/a-program-to-check-if-a-binary-tree-is-bst-or-not/).

<figure class="dg">
<svg viewBox="0 0 480 315" role="img" aria-label="A tree with root 10, left child 5, right child 20, and 20's children 9 and 25. Each node carries the range it must fit: 10 is unbounded, 5 must be below 10, 20 must be above 10, 9 must be between 10 and 20, and 25 must be above 20. Node 9 fails because it is less than 10, even though it is less than its parent 20.">
<text class="h" x="20" y="22">Bounds, not just parent-child checks</text>
<path class="ln" d="M220,58 L100,102"/>
<path class="ln" d="M220,58 L320,102"/>
<path class="ln" d="M320,138 L260,182"/>
<path class="ln" d="M320,138 L390,182"/>
<circle class="bxa" cx="220" cy="40" r="18"/>
<text x="220" y="45" text-anchor="middle">10</text>
<circle class="bxa" cx="100" cy="120" r="18"/>
<text x="100" y="125" text-anchor="middle">5</text>
<circle class="bxa" cx="320" cy="120" r="18"/>
<text x="320" y="125" text-anchor="middle">20</text>
<circle class="bxw" cx="260" cy="200" r="18"/>
<text x="260" y="205" text-anchor="middle">9</text>
<circle class="bxa" cx="390" cy="200" r="18"/>
<text x="390" y="205" text-anchor="middle">25</text>
<text class="s mono m" x="242" y="45">(−∞, ∞)</text>
<text class="s mono m" x="122" y="125">(−∞, 10)</text>
<text class="s mono m" x="342" y="125">(10, ∞)</text>
<text class="s mono wa" x="282" y="205">(10, 20)</text>
<text class="s mono m" x="412" y="205">(20, ∞)</text>
<text class="s" x="20" y="250">9 is in 20's left subtree, but 9 &lt; 10.</text>
<text class="s wa" x="20" y="274">A local check at 20 passes: 9 &lt; 20.</text>
<text class="s m" x="20" y="298">Bounds remember every ancestor, not only the parent.</text>
</svg>
<figcaption>Each node inherits a range from all its ancestors. Node 9 is inside 20's range locally, but outside 10's right-subtree range, so the tree is not a BST.</figcaption>
</figure>

Two correct methods:

- **Bounds.** Pass `(low, high)` down. Going left tightens `high` to the node value; going right tightens `low`. Use `-inf/+inf` (or `None`) instead of `INT_MIN/INT_MAX` to avoid overflow, and choose strict or non-strict comparisons to match the duplicate policy.
- **Inorder.** A BST's inorder is strictly increasing. Keep the previous value and compare. `O(n)` time, `O(h)` space, and easy to make `O(1)` with Morris.

```python
def valid(root, lo=None, hi=None):
    if not root: return True
    if (lo is not None and root.val <= lo) or (hi is not None and root.val >= hi):
        return False
    return valid(root.left, lo, root.val) and valid(root.right, root.val, hi)
```

## 11. The pattern map

Most interview problems are one of these, so name the pattern before coding:

- **Traverse and aggregate**: sum, count nodes/leaves, max depth, min depth, same tree, symmetric, invert.
- **Return state up**: height, balanced flag, diameter, max path sum, longest univalue path, house robber on a tree.
- **Pass state down**: path sum, root-to-leaf numbers, BST bounds, LCA path, kth smallest counter.
- **Level order**: right side view, zigzag, average of levels, connect next pointers, minimum depth.
- **BST order**: kth smallest, validate, range sum, floor/ceil, successor, sorted array to BST.
- **Serialize / reconstruct**: codec, preorder + inorder, BST from preorder.
- **Ancestors**: LCA, path to a node, kth ancestor (binary lifting).
- **Tree DP with choices**: house robber III, binary tree cameras, distribute coins.

## The single fact

**A binary tree is recursion made visible: its definition is "root plus left tree plus right tree", so every algorithm is a visit order plus a combine step, and every interview question is asking you to choose two things deliberately: the traversal that matches the dependency (preorder when parents must be known first, inorder for BST order, postorder when children must be computed first, level order for rows), and the direction of information (what you pass down as arguments vs. what you return up as a value). Get those two right and the code is five lines. The BST adds one invariant that must hold over whole subtrees, not just parent-child pairs, which is why validation needs bounds or inorder, why search/insert/delete are O(h) and degrade to O(n) when the tree degenerates, and why every serious BST library is a balanced variant underneath.**

## What is still missing

- A **benchmark** of recursive vs iterative vs Morris traversal on skewed trees of 10^3..10^6 nodes (time and peak memory), to make the recursion-limit advice concrete. (Lab work.)
- A **side-by-side of AVL vs red-black vs treap** insert/delete costs on the same key stream, counting rotations. (Lab work.)
- A **worked serialize/deserialize** for the level-order format with nulls, including the trailing-null trimming rule. (Lab work.)
- A **problem set with solutions** for the pattern map above. (Lab work.)
- The next item: 52 (Tries).

## Sources

Read for this note (all fetched and cross-checked):

- Wikipedia: Tree traversal, Binary tree, Binary search tree, Tree rotation, Self-balancing binary search tree, AVL tree, Red–black tree, Treap, Threaded binary tree, Lowest common ancestor, Tree balancing, Splay tree, B-tree, Depth-first search, Breadth-first search, Tree (data structure).
- NIST DADS: binary tree, full binary tree, complete binary tree, perfect binary tree, height, diameter (https://xlinux.nist.gov/dads/).
- cp-algorithms: Lowest Common Ancestor, LCA binary lifting, Treap (https://cp-algorithms.com/).
- GeeksforGeeks: tree traversals, inorder without recursion, iterative postorder, level order, Morris preorder, BST data structure, serialize/deserialize, LCA in a binary tree, LCA in a BST, validate BST, diameter, balanced tree, root-to-leaf path sum, maximum path sum, construct tree from inorder+preorder, inorder successor.
- Princeton Algorithms 4th ed.: 3.2 Binary Search Trees, 3.3 Balanced Search Trees (https://algs4.cs.princeton.edu/).
- MIT OCW 6.006 Introduction to Algorithms (2020): Binary Trees, parts 1 and 2 (https://ocw.mit.edu/).
- NIU CS241 notes on binary tree traversals; University of Alberta CMPUT notes on tree traversal; Python docs on `sys.setrecursionlimit`.

## Next targets

- Item 52: Tries (prefix trees).

# 052 — Tries (prefix trees)

**Part:** Data Structures & Algorithms (Coding Interviews) > Trees → Tries → Heaps > Tries (prefix trees)
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## The idea

A **trie** (also *prefix tree*, *digital tree*) is a rooted tree where every edge is labelled with one character and every node stands for the prefix spelled by the path from the root. The root is the empty string, and a flag at a node marks that a complete key ends there. Unlike a binary search tree, no node stores the whole key: a node's *position* in the tree determines its key (Wikipedia, Trie: https://en.wikipedia.org/wiki/Trie). That is why lookup, insert and delete cost **O(m)** for a key of length `m`, independent of how many keys are stored, and why prefix queries are natural instead of bolted on.

The name comes from the middle syllable of *retrieval*. Axel Thue described the idea abstractly in 1912, René de la Briandais described it for computers in 1959, and Edward Fredkin independently described it in 1960 and coined the term (Wikipedia, Trie, citing Thue 1912, de la Briandais 1959, Fredkin 1960: https://en.wikipedia.org/wiki/Trie). Fredkin pronounced it "tree"; many people say "try" to tell it apart from tree (NIST DADS: https://xlinux.nist.gov/dads/HTML/trie.html).

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="A trie storing tea, ted, ten, to, in and inn. The root has children t and i. Under t, e leads to a, d, n and o is a word. Under i, n is a word and a further n makes inn. Shared prefixes share nodes.">
<rect class="bx" x="238" y="30" width="44" height="28" rx="4"/>
<text class="s" x="260" y="49" text-anchor="middle">root</text>
<rect class="bx" x="168" y="90" width="44" height="28" rx="4"/>
<text class="mono" x="190" y="109" text-anchor="middle">t</text>
<rect class="bx" x="328" y="90" width="44" height="28" rx="4"/>
<text class="mono" x="350" y="109" text-anchor="middle">i</text>
<rect class="bx" x="138" y="150" width="44" height="28" rx="4"/>
<text class="mono" x="160" y="169" text-anchor="middle">e</text>
<rect class="bxo" x="218" y="150" width="44" height="28" rx="4"/>
<text class="mono" x="240" y="169" text-anchor="middle">o</text>
<rect class="bxo" x="328" y="150" width="44" height="28" rx="4"/>
<text class="mono" x="350" y="169" text-anchor="middle">n</text>
<rect class="bxo" x="98" y="210" width="44" height="28" rx="4"/>
<text class="mono" x="120" y="229" text-anchor="middle">a</text>
<rect class="bxo" x="148" y="210" width="44" height="28" rx="4"/>
<text class="mono" x="170" y="229" text-anchor="middle">d</text>
<rect class="bxo" x="198" y="210" width="44" height="28" rx="4"/>
<text class="mono" x="220" y="229" text-anchor="middle">n</text>
<rect class="bxo" x="328" y="210" width="44" height="28" rx="4"/>
<text class="mono" x="350" y="229" text-anchor="middle">n</text>
<path class="ln" d="M260,58 L190,90"/>
<text class="s mono" x="214" y="78">t</text>
<path class="ln" d="M260,58 L350,90"/>
<text class="s mono" x="314" y="78">i</text>
<path class="ln" d="M190,118 L160,150"/>
<text class="s mono" x="164" y="138">e</text>
<path class="ln" d="M190,118 L240,150"/>
<text class="s mono" x="226" y="138">o</text>
<path class="ln" d="M160,178 L120,210"/>
<text class="s mono" x="128" y="198">a</text>
<path class="ln" d="M160,178 L170,210"/>
<text class="s mono" x="178" y="198">d</text>
<path class="ln" d="M160,178 L220,210"/>
<text class="s mono" x="200" y="198">n</text>
<path class="ln" d="M350,118 L350,150"/>
<text class="s mono" x="362" y="138">n</text>
<path class="ln" d="M350,178 L350,210"/>
<text class="s mono" x="362" y="198">n</text>
<rect class="bxo" x="20" y="262" width="14" height="14" rx="3"/>
<text class="s" x="42" y="274">word ends here (terminal)</text>
<text class="s m" x="240" y="274">shared prefix = shared nodes</text>
</svg>
<figcaption>A trie for tea, ted, ten, to, in, inn: the path spells the word, and green nodes mark where a word ends.</figcaption>
</figure>

## Node design

A trie node needs three things:

- **children** — a mapping from character to child node;
- **end** — a flag (or a count, or a value) saying a key finishes here;
- optionally **count / weight / word** for ranking, deletion or autocomplete.

```python
class TrieNode:
    __slots__ = ("children", "end", "count")
    def __init__(self):
        self.children = {}   # char -> TrieNode
        self.end = 0         # words that finish here
        self.count = 0       # words that pass through
```

`__slots__` removes the per-instance `__dict__`, which matters when a dictionary of a million words creates millions of nodes.

The children container is the real design choice:

| Representation | Child lookup | Memory | Use when |
|---|---|---|---|
| Array of size σ | O(1) | σ pointers per node, most null | small fixed alphabet (26 letters, 256 bytes); the interview default |
| Hash map | O(1) average | one entry per real edge plus hashing overhead | sparse edges, Unicode, unknown alphabet |
| Sorted array / linked list | O(log σ) / O(σ) | only real edges, compact | memory is tight and σ is small |
| Ternary search tree | O(log σ)-ish | 3 pointers per character node | space-efficient dictionary |

Sedgewick and Wayne's `TrieST` uses a 256-way array for extended ASCII (Algorithms 4e, §5.2 and `TrieST.java`: https://algs4.cs.princeton.edu/52trie/). Wikipedia notes the trade-off plainly: a vector of pointers per node consumes enormous space, a linked list saves memory at the cost of running time, and alphabet reduction (for example treating each byte as two 4-bit units) can cut memory by a factor of eight while doubling the nodes visited (https://en.wikipedia.org/wiki/Trie). A 256-bit bitmap plus packed pointers is another classic compression.

**How many nodes?** One per distinct prefix. For a set of keys with total length `L`, a trie has at most `L + 1` nodes (root included), and sharing prefixes only lowers it. A 26-slot array still pays 26 pointers for a leaf, which is why real libraries compress.

## Insert and search

```python
def insert(self, word):
    node = self
    for ch in word:
        node = node.children.setdefault(ch, TrieNode())
        node.count += 1
    node.end += 1

def walk(self, s):
    node = self
    for ch in s:
        node = node.children.get(ch)
        if node is None:
            return None
    return node

def search(self, word):
    node = self.walk(word)
    return bool(node and node.end)

def starts_with(self, prefix):
    return self.walk(prefix) is not None
```

The only difference between `search` and `starts_with` is the final `end` check; confusing them is the most common trie bug (NeetCode, Implement Trie: https://neetcode.io/solutions/implement-trie-prefix-tree).

Deletion is the reverse walk: clear `end`, then remove nodes that have no children and no `end`, bottom-up. A parent stack avoids recursion. Sedgewick's `delete` does exactly this pruning (https://algs4.cs.princeton.edu/52trie/TrieST.java.html).

**Why O(m) matters.** A balanced BST search is O(m log n) in the worst case because each of the O(log n) comparisons can cost O(m) character comparisons. A hash table is O(m) expected but has no prefix query, no ordered iteration and a collision worst case. A trie is O(m) worst case and keeps the keys sorted by construction (Wikipedia, Trie).

<figure class="dg">
<svg viewBox="0 0 520 320" role="img" aria-label="Three traces. Insert tea creates the nodes t, te and tea and marks tea terminal. Search te reaches the te node but its end flag is false, so it returns false. startsWith te reaches the same node and returns true because it only checks that the path exists.">
<defs><marker id="p340s2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="16" y="60">insert("tea")</text>
<rect class="bx" x="82" y="42" width="56" height="28" rx="4"/>
<text class="s" x="110" y="61" text-anchor="middle">root</text>
<rect class="bx" x="182" y="42" width="56" height="28" rx="4"/>
<text class="mono" x="210" y="61" text-anchor="middle">t</text>
<rect class="bx" x="282" y="42" width="56" height="28" rx="4"/>
<text class="mono" x="310" y="61" text-anchor="middle">te</text>
<rect class="bxo" x="382" y="42" width="56" height="28" rx="4"/>
<text class="mono" x="410" y="61" text-anchor="middle">tea</text>
<path class="ln" d="M138,56 H182" marker-end="url(#p340s2)"/>
<path class="ln" d="M238,56 H282" marker-end="url(#p340s2)"/>
<path class="ln" d="M338,56 H382" marker-end="url(#p340s2)"/>
<text class="s mono" x="160" y="48" text-anchor="middle">t</text>
<text class="s mono" x="260" y="48" text-anchor="middle">e</text>
<text class="s mono" x="360" y="48" text-anchor="middle">a</text>
<text class="s ok" x="410" y="88" text-anchor="middle">end = True</text>
<text class="s m" x="16" y="160">search("te")</text>
<rect class="bx" x="82" y="142" width="56" height="28" rx="4"/>
<text class="s" x="110" y="161" text-anchor="middle">root</text>
<rect class="bx" x="182" y="142" width="56" height="28" rx="4"/>
<text class="mono" x="210" y="161" text-anchor="middle">t</text>
<rect class="bxw" x="282" y="142" width="56" height="28" rx="4"/>
<text class="mono" x="310" y="161" text-anchor="middle">te</text>
<path class="ln" d="M138,156 H182" marker-end="url(#p340s2)"/>
<path class="ln" d="M238,156 H282" marker-end="url(#p340s2)"/>
<text class="s mono" x="160" y="148" text-anchor="middle">t</text>
<text class="s mono" x="260" y="148" text-anchor="middle">e</text>
<text class="s wa" x="310" y="188" text-anchor="middle">end = False → False</text>
<text class="s m" x="16" y="260">startsWith("te")</text>
<rect class="bx" x="82" y="242" width="56" height="28" rx="4"/>
<text class="s" x="110" y="261" text-anchor="middle">root</text>
<rect class="bx" x="182" y="242" width="56" height="28" rx="4"/>
<text class="mono" x="210" y="261" text-anchor="middle">t</text>
<rect class="bxo" x="282" y="242" width="56" height="28" rx="4"/>
<text class="mono" x="310" y="261" text-anchor="middle">te</text>
<path class="ln" d="M138,256 H182" marker-end="url(#p340s2)"/>
<path class="ln" d="M238,256 H282" marker-end="url(#p340s2)"/>
<text class="s mono" x="160" y="248" text-anchor="middle">t</text>
<text class="s mono" x="260" y="248" text-anchor="middle">e</text>
<text class="s ok" x="310" y="288" text-anchor="middle">path exists → True</text>
</svg>
<figcaption>Both queries walk the same path; only search asks whether a word ends there.</figcaption>
</figure>

## Prefix matching and autocomplete

A prefix query is two steps: walk to the prefix node (O(m)), then enumerate the subtree below it. Every terminal node reached is a completion. The cost is **O(m + k)** for `k` characters of output, plus the size of the explored subtree.

```python
def completions(self, prefix):
    node = self.walk(prefix)
    out = []
    def dfs(n, word):
        if n.end:
            out.append((word, n.end))
        for ch, child in n.children.items():
            dfs(child, word + ch)
    if node:
        dfs(node, prefix)
    return out
```

Ranking changes the design. An autocomplete box wants the top 3 by frequency, not every word. Two common approaches:

- **Cache top-k per node.** After building the trie, store a min-heap of the best (count, word) at each node. A query is then O(m + k log k) and independent of the subtree size. The cost is O(nodes · k) memory.
- **Collect and sort.** Simple and fine for small dictionaries; wasteful when one prefix has 100k completions.

LeetCode 642 (Design Search Autocomplete System) does the first in spirit: every node stores a `sentence → count` map for all sentences passing through it, and `input(c)` walks one edge, sorts by `(-count, sentence)` and returns three (NeetCode: https://neetcode.io/solutions/design-search-autocomplete-system). Typing `#` commits the sentence, increments its count and resets to the root.

Two classic variants:

- **T9 / predictive text.** The user presses digits; each digit stands for 3–4 letters. Traverse the trie treating the digit as a set of allowed characters instead of one character. T9 was developed by Tegic Communications for 3×4 phone keypads (Wikipedia, T9: https://en.wikipedia.org/wiki/T9_(predictive_text)).
- **Spell checking.** Walk the trie with an edit-distance budget: a Levenshtein automaton accepts all strings within `n` edits of a word, and the trie prunes whole subtrees as soon as the distance exceeds the budget (Wikipedia, Levenshtein automaton: https://en.wikipedia.org/wiki/Levenshtein_automaton). A BK-tree is the metric-space alternative.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="After typing te, the trie node for te has children a, d and n with counts 3, 1 and 7. Collecting the subtree gives three words, and ranking by count gives ten first, then tea, then ted.">
<text class="h" x="20" y="24">prefix "te"</text>
<rect class="bxa" x="120" y="42" width="60" height="28" rx="4"/>
<text class="mono" x="150" y="61" text-anchor="middle">te</text>
<path class="la" d="M150,70 V96"/>
<path class="ln" d="M150,96 H70 V122"/>
<path class="ln" d="M150,96 V122"/>
<path class="ln" d="M150,96 H230 V122"/>
<rect class="bxo" x="42" y="122" width="56" height="28" rx="4"/>
<text class="mono" x="70" y="141" text-anchor="middle">tea</text>
<rect class="bxo" x="122" y="122" width="56" height="28" rx="4"/>
<text class="mono" x="150" y="141" text-anchor="middle">ted</text>
<rect class="bxo" x="202" y="122" width="56" height="28" rx="4"/>
<text class="mono" x="230" y="141" text-anchor="middle">ten</text>
<text class="s mono" x="70" y="170" text-anchor="middle">3</text>
<text class="s mono" x="150" y="170" text-anchor="middle">1</text>
<text class="s mono" x="230" y="170" text-anchor="middle">7</text>
<text class="s m" x="70" y="100" text-anchor="middle">a</text>
<text class="s m" x="162" y="100">d</text>
<text class="s m" x="230" y="100" text-anchor="middle">n</text>
<rect class="bx" x="330" y="42" width="170" height="116" rx="6"/>
<text class="s m" x="344" y="64">ranked by count</text>
<text class="mono" x="344" y="88">1. ten   7</text>
<text class="mono" x="344" y="110">2. tea   3</text>
<text class="mono" x="344" y="132">3. ted   1</text>
<text class="s m" x="20" y="210">walk "te": O(2)</text>
<text class="s m" x="20" y="232">collect subtree: O(nodes)</text>
<text class="s m" x="20" y="254">sort, or keep top-k per node:</text>
<text class="s" x="20" y="276">a query stays cheap as the dictionary grows.</text>
</svg>
<figcaption>Autocomplete = walk the prefix, gather terminal words below it, rank by stored weight.</figcaption>
</figure>

## Longest common prefix

"Longest common prefix" means three different things, and interviews use all three:

1. **LCP of a set of strings** (LeetCode 14). Shrink a candidate prefix against each string: O(total characters). Sorting the strings and comparing only the first and last also works: after sorting, the common prefix of the extremes is common to all. With a trie: walk from the root while the node has exactly one child and is not terminal; the depth reached is the LCP. If a node is terminal, stop, because the shortest word is the LCP (NeetCode: https://neetcode.io/solutions/longest-common-prefix).
2. **Longest prefix of a query that is a stored key** (`longestPrefixOf`). Walk the query and remember the last terminal depth: O(m). This is exactly IP routing's *longest prefix match*, where a forwarding table maps address prefixes to next hops and the router picks the most specific matching prefix (Wikipedia, Longest prefix match: https://en.wikipedia.org/wiki/Longest_prefix_match).
3. **LCP array of a suffix array.** `lcp[i]` is the LCP of suffixes `i-1` and `i`. For any pair, the LCP is the minimum over that range, so a range-minimum query answers in O(1) after O(n) preprocessing (Wikipedia, LCP array: https://en.wikipedia.org/wiki/LCP_array). This is the bridge from tries to suffix trees.

## Wildcard and pattern matching

The interview version (LeetCode 211) lets `.` match any single character. At a normal character there is only one edge to follow; at `.` every child is a candidate:

```python
def search(node, word, i=0):
    if i == len(word):
        return node.end > 0
    ch = word[i]
    if ch == ".":
        return any(search(child, word, i + 1) for child in node.children.values())
    child = node.children.get(ch)
    return child is not None and search(child, word, i + 1)
```

This is DFS with branching. The worst case is O(σ^d · m) node visits for `d` wildcards over an alphabet of size σ, or more precisely the number of trie nodes whose depth-`i` prefix matches the pattern. Pruning is automatic: a missing child ends that branch. NeetCode's trie solution for 211 is the same DFS over `children.values()` at each `.` (https://neetcode.io/solutions/design-add-and-search-words-data-structure).

Other wildcard flavours:

- **Shell globs** (`*` = any run, `?` = one char): usually dynamic programming over pattern × text, O(mn). A trie can prune dictionary candidates, but `*` semantics do not map cleanly onto tree edges.
- **Regular expressions**: a trie is a DFA for a finite language, so matching a regex against it is a product construction between two automata.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="Pattern t dot n over a trie. After matching t, the dot may follow e or o. Under e there are children a, d and n, but only n matches the final n, giving ten. The o branch has no n child, so it dies.">
<text class="h" x="20" y="24">pattern = t . n</text>
<rect class="bx" x="238" y="40" width="44" height="28" rx="4"/>
<text class="s" x="260" y="59" text-anchor="middle">root</text>
<rect class="bxa" x="158" y="96" width="44" height="28" rx="4"/>
<text class="mono" x="180" y="115" text-anchor="middle">t</text>
<rect class="bx" x="338" y="96" width="44" height="28" rx="4"/>
<text class="mono" x="360" y="115" text-anchor="middle">i</text>
<rect class="bxa" x="128" y="152" width="44" height="28" rx="4"/>
<text class="mono" x="150" y="171" text-anchor="middle">e</text>
<rect class="bxw" x="193" y="152" width="44" height="28" rx="4"/>
<text class="mono" x="215" y="171" text-anchor="middle">o</text>
<rect class="bx" x="88" y="208" width="44" height="28" rx="4"/>
<text class="mono" x="110" y="227" text-anchor="middle">a</text>
<rect class="bx" x="148" y="208" width="44" height="28" rx="4"/>
<text class="mono" x="170" y="227" text-anchor="middle">d</text>
<rect class="bxo" x="208" y="208" width="44" height="28" rx="4"/>
<text class="mono" x="230" y="227" text-anchor="middle">n</text>
<path class="la" d="M260,68 L180,96"/>
<path class="ln" d="M260,68 L360,96"/>
<path class="la" d="M180,124 L150,152"/>
<path class="ln dash" d="M180,124 L215,152"/>
<path class="ln" d="M150,180 L110,208"/>
<path class="ln" d="M150,180 L170,208"/>
<path class="la" d="M150,180 L230,208"/>
<text class="s mono ac" x="206" y="88">t</text>
<text class="s mono ac" x="176" y="144">.</text>
<text class="s mono m" x="204" y="144">.</text>
<text class="s mono ac" x="198" y="200">n</text>
<text class="s wa" x="215" y="240" text-anchor="middle">no n child</text>
<text class="s ok" x="230" y="256" text-anchor="middle">ten matches</text>
<text class="s m" x="20" y="286">"." tries every child, then the next pattern char prunes.</text>
</svg>
<figcaption>A wildcard turns one edge choice into a branch; the next fixed character prunes most branches immediately.</figcaption>
</figure>

## Word search on a grid

Word Search I (LeetCode 79) is one word on a board: try every cell as a start, DFS to the four neighbours, mark the cell visited, restore it on the way back. Word Search II (LeetCode 212) gives a list of words, and the naive solution runs Word Search I once per word: O(W · R · C · 4^L).

The trie fix is to search all words at once. Build a trie of the word list, then run **one** DFS from every board cell, carrying a trie pointer. At each step the next board character must be a child of the current trie node; if it is not, the whole branch dies. When a terminal node is reached, record the word. Two pruning tricks matter:

- set the terminal flag to false after recording, so duplicate paths do not record the word twice;
- delete leaf nodes (or skip nodes with no children) so dead branches stop being explored.

The worst case is still O(R · C · 4^L) for maximum word length `L`, but shared prefixes are explored once per board path instead of once per word, which is the whole win (NeetCode, Word Search II: https://neetcode.io/solutions/word-search-ii).

```python
def find(board, words):
    root = build_trie(words)
    res = []
    def dfs(r, c, node):
        ch = board[r][c]
        nxt = node.children.get(ch)
        if not nxt:
            return
        if nxt.end:
            res.append(nxt.word); nxt.end = False
        board[r][c] = "#"
        for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nr, nc = r+dr, c+dc
            if 0 <= nr < len(board) and 0 <= nc < len(board[0]) and board[nr][nc] != "#":
                dfs(nr, nc, nxt)
        board[r][c] = ch
    for r in range(len(board)):
        for c in range(len(board[0])):
            dfs(r, c, root)
    return res
```

<figure class="dg">
<svg viewBox="0 0 520 320" role="img" aria-label="A 3 by 3 board with rows c a t, o a t, d o g. A trie holds cat, coat and dog. The highlighted path c a t spells cat, and the same c node also starts coat through o. Starting from every cell and following only trie edges finds all words in one pass.">
<text class="h" x="20" y="24">board</text>
<rect class="bxa" x="30" y="40" width="54" height="54"/>
<text class="mono" x="57" y="74" text-anchor="middle">c</text>
<rect class="bxa" x="84" y="40" width="54" height="54"/>
<text class="mono" x="111" y="74" text-anchor="middle">a</text>
<rect class="bxa" x="138" y="40" width="54" height="54"/>
<text class="mono" x="165" y="74" text-anchor="middle">t</text>
<rect class="bx" x="30" y="94" width="54" height="54"/>
<text class="mono" x="57" y="128" text-anchor="middle">o</text>
<rect class="bx" x="84" y="94" width="54" height="54"/>
<text class="mono" x="111" y="128" text-anchor="middle">a</text>
<rect class="bx" x="138" y="94" width="54" height="54"/>
<text class="mono" x="165" y="128" text-anchor="middle">t</text>
<rect class="bx" x="30" y="148" width="54" height="54"/>
<text class="mono" x="57" y="182" text-anchor="middle">d</text>
<rect class="bx" x="84" y="148" width="54" height="54"/>
<text class="mono" x="111" y="182" text-anchor="middle">o</text>
<rect class="bx" x="138" y="148" width="54" height="54"/>
<text class="mono" x="165" y="182" text-anchor="middle">g</text>
<text class="h" x="252" y="24">trie</text>
<rect class="bx" x="330" y="36" width="48" height="26" rx="4"/>
<text class="s" x="354" y="54" text-anchor="middle">root</text>
<rect class="bx" x="290" y="88" width="48" height="26" rx="4"/>
<text class="mono" x="314" y="106" text-anchor="middle">c</text>
<rect class="bx" x="380" y="88" width="48" height="26" rx="4"/>
<text class="mono" x="404" y="106" text-anchor="middle">d</text>
<rect class="bxa" x="240" y="140" width="48" height="26" rx="4"/>
<text class="mono" x="264" y="158" text-anchor="middle">a</text>
<rect class="bx" x="310" y="140" width="48" height="26" rx="4"/>
<text class="mono" x="334" y="158" text-anchor="middle">o</text>
<rect class="bx" x="380" y="140" width="48" height="26" rx="4"/>
<text class="mono" x="404" y="158" text-anchor="middle">o</text>
<rect class="bxo" x="240" y="192" width="48" height="26" rx="4"/>
<text class="mono" x="264" y="210" text-anchor="middle">t</text>
<rect class="bx" x="310" y="192" width="48" height="26" rx="4"/>
<text class="mono" x="334" y="210" text-anchor="middle">a</text>
<rect class="bx" x="380" y="192" width="48" height="26" rx="4"/>
<text class="mono" x="404" y="210" text-anchor="middle">g</text>
<rect class="bxo" x="310" y="244" width="48" height="26" rx="4"/>
<text class="mono" x="334" y="262" text-anchor="middle">t</text>
<path class="ln" d="M354,62 L314,88"/>
<path class="ln" d="M354,62 L404,88"/>
<path class="la" d="M314,114 L264,140"/>
<path class="ln" d="M314,114 L334,140"/>
<path class="ln" d="M404,114 L404,140"/>
<path class="la" d="M264,166 L264,192"/>
<path class="ln" d="M334,166 L334,192"/>
<path class="ln" d="M404,166 L404,192"/>
<path class="ln" d="M334,218 L334,244"/>
<text class="s m" x="20" y="236">start at every cell</text>
<text class="s m" x="20" y="258">follow only existing edges</text>
<text class="s" x="20" y="280">cat, coat, dog found in one DFS.</text>
</svg>
<figcaption>The trie turns "try each word" into "walk all words at once"; a mismatch kills the branch.</figcaption>
</figure>

## Suffix structure intuition

A trie indexes **prefixes**. Turn it around and index every **suffix** of a text and you can answer any substring question: a pattern `P` occurs in `T` iff `P` is a prefix of some suffix of `T`, i.e. iff you can walk `P` in the suffix trie.

The ladder:

- **Suffix trie** — insert all `n` suffixes of `T`. There are O(n²) characters in total, so the trie can have O(n²) nodes. Substring search is O(m), but the space is hopeless for real text.
- **Suffix tree** — compress every unary path into one edge labelled by a substring (stored as two indices into `T`). With a unique terminator, `T` of length `n` has `n` leaves, at most `n−1` internal nodes and one root: **≤ 2n nodes, O(n) space**. It can be built in O(n) time (Weiner 1973, McCreight 1976, Ukkonen 1995) and answers substring queries in O(m) (Wikipedia, Suffix tree: https://en.wikipedia.org/wiki/Suffix_tree).
- **Suffix array** — just the starting positions of all suffixes, sorted. `n` integers instead of a pointer-heavy tree. Binary search a pattern in O(m log n); with the LCP array plus an RMQ you get O(1) LCP between any two suffixes and faster searches (Wikipedia, Suffix array: https://en.wikipedia.org/wiki/Suffix_array; LCP array: https://en.wikipedia.org/wiki/LCP_array).
- **Suffix automaton** — the minimal DFA recognising all suffixes, equivalently a DAG of all substrings. For `|S| = n > 1` it has at most **2n−1 states and 3n−4 transitions**, linear construction, O(m) substring check (Wikipedia, Suffix automaton: https://en.wikipedia.org/wiki/Suffix_automaton).
- **FM-index** — Burrows–Wheeler transform plus a suffix array, a compressed self-index that still supports substring search (Wikipedia, FM-index: https://en.wikipedia.org/wiki/FM-index).

What these buy: substring search, longest repeated substring (deepest internal suffix-tree node), longest common substring (generalized suffix tree of several strings), matching statistics, palindrome and tandem-repeat finding, and the k-mer indexes used in bioinformatics (BLAST and friends) (Wikipedia, Suffix tree; K-mer: https://en.wikipedia.org/wiki/K-mer). A suffix tree can take 10–20× the memory of the text in good implementations, which is why suffix arrays and FM-indexes dominate in practice (Wikipedia, Suffix tree).

<figure class="dg">
<svg viewBox="0 0 520 280" role="img" aria-label="On the left, a suffix trie of banana has one node per character along a long chain. On the right, a suffix tree merges each unary chain into one edge labelled by a whole substring, so the same path is a single edge and the structure is linear in the text length.">
<text class="h" x="20" y="24">suffix trie</text>
<text class="h" x="300" y="24">suffix tree</text>
<rect class="bx" x="26" y="48" width="44" height="24" rx="4"/>
<text class="s" x="48" y="65" text-anchor="middle">root</text>
<rect class="bx" x="56" y="86" width="28" height="22" rx="3"/>
<text class="mono s" x="70" y="102" text-anchor="middle">b</text>
<rect class="bx" x="84" y="118" width="28" height="22" rx="3"/>
<text class="mono s" x="98" y="134" text-anchor="middle">a</text>
<rect class="bx" x="112" y="150" width="28" height="22" rx="3"/>
<text class="mono s" x="126" y="166" text-anchor="middle">n</text>
<rect class="bx" x="140" y="182" width="28" height="22" rx="3"/>
<text class="mono s" x="154" y="198" text-anchor="middle">a</text>
<rect class="bx" x="168" y="214" width="28" height="22" rx="3"/>
<text class="mono s" x="182" y="230" text-anchor="middle">n</text>
<rect class="bx" x="196" y="246" width="28" height="22" rx="3"/>
<text class="mono s" x="210" y="262" text-anchor="middle">$</text>
<path class="ln" d="M48,72 L64,86"/>
<path class="ln" d="M78,108 L90,118"/>
<path class="ln" d="M104,140 L118,150"/>
<path class="ln" d="M134,172 L146,182"/>
<path class="ln" d="M162,204 L174,214"/>
<path class="ln" d="M190,236 L202,246"/>
<text class="s m" x="20" y="120">one node</text>
<text class="s m" x="20" y="138">per char</text>
<text class="s m" x="20" y="156">O(n²)</text>
<rect class="bx" x="300" y="48" width="44" height="24" rx="4"/>
<text class="s" x="322" y="65" text-anchor="middle">root</text>
<rect class="bxo" x="440" y="140" width="56" height="24" rx="4"/>
<text class="s" x="468" y="157" text-anchor="middle">leaf 1</text>
<path class="ln" d="M322,72 Q400,90 452,140"/>
<rect class="bxa" x="356" y="94" width="104" height="26" rx="4"/>
<text class="mono s" x="408" y="112" text-anchor="middle">banana$</text>
<path class="ln" d="M322,72 V240"/>
<rect class="bx" x="440" y="228" width="56" height="24" rx="4"/>
<text class="s" x="468" y="245" text-anchor="middle">leaf 6</text>
<path class="ln" d="M322,240 H440"/>
<text class="s m" x="300" y="140">one edge</text>
<text class="s m" x="300" y="158">per path</text>
<text class="s m" x="300" y="176">≤ 2n nodes</text>
<text class="s" x="20" y="278">compress unary paths → linear space, same O(m) search.</text>
</svg>
<figcaption>Same suffixes, different amount of detail: the suffix tree stores each edge as a slice of the text.</figcaption>
</figure>

## Variants worth knowing

- **Radix tree / compressed trie / Patricia tree.** Merge any node with a single child into its parent and label edges with strings. Morrison invented it in 1968 (PATRICIA: Practical Algorithm to Retrieve Information Coded in Alphanumeric); Knuth calls them Patricia's trees (Wikipedia, Radix tree: https://en.wikipedia.org/wiki/Radix_tree). Used for IP routing tables, Redis's `rax`, the Linux page cache, and inverted indexes. A suffix tree is a Patricia tree of all suffixes.
- **Ternary search tree.** Each node is a character with left/mid/right children, like a BST that spells words. More space-efficient than an R-way trie, a bit slower; used in spell-checking and autocomplete (Wikipedia, Ternary search tree: https://en.wikipedia.org/wiki/Ternary_search_tree; Sedgewick & Wayne §5.2).
- **DAFSA / DAWG.** A minimal acyclic deterministic automaton: merges both common prefixes *and* common suffixes, so it can be much smaller than a trie. Used to store static dictionaries (Wikipedia, DAFSA: https://en.wikipedia.org/wiki/Deterministic_acyclic_finite_state_automaton).
- **HAT-trie, Judy array, x-fast / y-fast trie.** Cache- and space-conscious descendants. Judy is a 256-ary radix tree with many node layouts; x-fast/y-fast tries answer predecessor/successor over bounded integers in O(log log M) time (Wikipedia, Judy array: https://en.wikipedia.org/wiki/Judy_array; X-fast trie: https://en.wikipedia.org/wiki/X-fast_trie).
- **Aho–Corasick.** A trie plus failure links (the longest proper suffix that is also in the trie), giving multi-pattern matching in O(text length + matches). It was the engine behind the original `fgrep` and is the natural next step after a plain trie (Wikipedia, Aho–Corasick: https://en.wikipedia.org/wiki/Aho%E2%80%93Corasick_algorithm).

## Complexity summary

| Operation | Trie | Balanced BST | Hash table |
|---|---|---|---|
| Lookup | O(m) | O(m log n) | O(m) expected, O(mn) worst |
| Insert | O(m) | O(m log n) | O(m) expected |
| Delete | O(m) | O(m log n) | O(m) expected |
| Prefix query | O(m + k) | O(m + log n + k) | not supported |
| Ordered iteration | yes | yes | no |
| Space | O(nodes · σ) for arrays; O(nodes · edges) for maps | O(n) | O(n) |

`m` = key length, `n` = number of keys, `k` = output size, `σ` = alphabet size.

## Interview pattern map

| Problem | LeetCode | Trie role |
|---|---|---|
| Implement Trie | 208 | insert / search / startsWith, the base |
| Add and Search Word | 211 | DFS with `.` branching |
| Word Search II | 212 | trie of words + grid backtracking |
| Longest Common Prefix | 14 | shared path, or pairwise shrink |
| Replace Words | 648 | shortest dictionary prefix of each word |
| Search Suggestions System | 1268 | prefix node, sorted suggestions |
| Prefix and Suffix Search | 745 | combined keys, or a trie of suffixes |
| Design Search Autocomplete System | 642 | per-node sentence counts, top 3 |
| Maximum XOR of Two Numbers | 421 | bitwise trie, greedy opposite bit |
| Word Break | 139 | walk trie from each start index |
| Extra Characters in a String | 2707 | walk trie from each start, minimise leftovers |
| Stream of Characters | 1032 | trie of reversed words, or Aho–Corasick |
| Index Pairs of a String | 1065 | trie of dictionary words over text |
| Design File System | 1166 | trie of path components |
| Maximum XOR With an Element From Array | 1707 | bitwise trie with offline queries |
| Implement Trie II | 1804 | counts on nodes for prefix / word counts |

## Pitfalls

- **`search` vs `startsWith`.** Returning true after a successful walk in `search` is wrong unless the node's `end` flag is set. If you inserted "apple", `search("app")` is false while `startsWith("app")` is true (NeetCode, 208).
- **Forgetting to mark the terminal.** Insert must set `end` *after* the loop, on the last node, not on the root.
- **Wrong character index.** With a 26-array use `ord(c) - ord("a")`; using the raw code point overflows the array. Uppercase or Unicode needs a different container or normalisation.
- **Recursion depth.** A word of 10^5 characters overflows Python's default recursion limit in recursive insert/delete; use a loop.
- **Memory blow-up.** A 26-array per node is 26 pointers even for a leaf; shared prefixes save nodes, not slots. Use a dict or compress.
- **Duplicate words in grid search.** Two board paths can spell the same word; dedupe with a set or clear the terminal flag.
- **Not restoring the board.** Word search must put the character back after the DFS, or later starts see a corrupted board.
- **Assuming a trie is always faster.** For short random keys with no prefix queries, a hash table is smaller and often faster. The trie wins on prefix, ordered and longest-prefix operations.
- **Deletion that leaves dead nodes.** Clear the terminal and prune childless ancestors, or the trie leaks memory.

## Sources

- Wikipedia, *Trie*: https://en.wikipedia.org/wiki/Trie (history, node design, operations, applications)
- Wikipedia, *Radix tree*: https://en.wikipedia.org/wiki/Radix_tree (Patricia trees, compression, routing)
- Wikipedia, *Suffix tree*: https://en.wikipedia.org/wiki/Suffix_tree (definition, 2n bound, applications)
- Wikipedia, *Suffix automaton*: https://en.wikipedia.org/wiki/Suffix_automaton (2n−1 states, 3n−4 transitions)
- Wikipedia, *Aho–Corasick algorithm*: https://en.wikipedia.org/wiki/Aho%E2%80%93Corasick_algorithm
- Wikipedia, *LCP array*: https://en.wikipedia.org/wiki/LCP_array; *Suffix array*: https://en.wikipedia.org/wiki/Suffix_array; *FM-index*: https://en.wikipedia.org/wiki/FM-index
- Wikipedia, *Ternary search tree*: https://en.wikipedia.org/wiki/Ternary_search_tree; *T9*: https://en.wikipedia.org/wiki/T9_(predictive_text); *Longest prefix match*: https://en.wikipedia.org/wiki/Longest_prefix_match
- Wikipedia, *Levenshtein automaton*: https://en.wikipedia.org/wiki/Levenshtein_automaton; *Deterministic acyclic finite state automaton*: https://en.wikipedia.org/wiki/Deterministic_acyclic_finite_state_automaton
- Robert Sedgewick and Kevin Wayne, *Algorithms, 4th Edition*, §5.2 Tries: https://algs4.cs.princeton.edu/52trie/ and `TrieST.java`: https://algs4.cs.princeton.edu/52trie/TrieST.java.html
- Donald Knuth, *The Art of Computer Programming*, Vol. 3, §6.3 Digital Searching (cited by Wikipedia for the trie history)
- Edward Fredkin, "Trie Memory", *Communications of the ACM* 3(9), 1960, doi:10.1145/367390.367400
- René de la Briandais, "File searching using variable length keys", Western Joint Computer Conference, 1959, doi:10.1145/1457838.1457895
- Donald R. Morrison, "PATRICIA — Practical Algorithm to Retrieve Information Coded in Alphanumeric", *JACM* 15(4), 1968
- Alfred V. Aho and Margaret J. Corasick, "Efficient string matching: an aid to bibliographic search", *Communications of the ACM* 18(6), 1975, doi:10.1145/360825.360855
- Peter Weiner, "Linear pattern matching algorithms", 1973; Edward M. McCreight, "A space-economical suffix tree construction algorithm", *JACM* 1976; Esko Ukkonen, "On-line construction of suffix trees", *Algorithmica* 1995
- NeetCode solutions: Implement Trie https://neetcode.io/solutions/implement-trie-prefix-tree · Add and Search Word https://neetcode.io/solutions/design-add-and-search-words-data-structure · Word Search II https://neetcode.io/solutions/word-search-ii · Longest Common Prefix https://neetcode.io/solutions/longest-common-prefix · Design Search Autocomplete System https://neetcode.io/solutions/design-search-autocomplete-system

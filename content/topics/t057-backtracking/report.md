# 57 — Backtracking

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Backtracking** is a class of algorithms for finding solutions to computational problems, notably constraint satisfaction and enumeration problems, that "incrementally builds candidates to the solutions, and abandons a candidate ("backtracks") as soon as it determines that the candidate cannot possibly be completed to a valid solution" (Wikipedia, https://en.wikipedia.org/wiki/Backtracking). It is the systematic form of trial and error: build a partial answer, test it, keep going if it can still become valid, undo and try the next option if it cannot.

The clean mental model is a **state-space tree**. The root is the empty partial solution; each edge assigns one more decision; a node is a partial solution; a leaf is either a complete solution or a dead end. Backtracking is a **depth-first traversal** of that tree that never generates the children of a dead node. The tree is not stored in advance: "the tree is generated as it is traversed, and branches already visited are forgotten" (Sercan Kulcu, Advanced Algorithms notes, https://sercankulcu.github.io/files/advanced_algorithms/notes/Chapter_04_Backtracking_Lecture_Notes.html). Memory is only the current path plus its depth.

Three properties follow from the definition:

- **Complete:** if a solution exists, an unpruned backtracking search finds it; if none exists, it proves that too. The IEEE Technology Navigator puts it plainly: "The technique is complete: if a solution exists, backtracking will find it, and if the constraint system is unsatisfiable, backtracking will confirm this" (https://technav.ieee.org/topic/backtracking).
- **Exponential worst case:** the search space is a product of branching factors, so the worst case is exponential in the number of decisions. Pruning changes the constant and often the exponent's practical base, not the worst-case class.
- **Only for problems with a usable partial test:** "Backtracking can be applied only for problems which admit the concept of a 'partial candidate solution' and a relatively quick test of whether it can possibly be completed to a valid solution. It is useless, for example, for locating a given value in an unordered table" (Wikipedia). When the test is strong, backtracking is "often much faster than brute-force enumeration of all complete candidates, since it can eliminate many candidates with a single test".

The classic applications are the ones in this topic: subsets, permutations, combinations, combination sum, parentheses, palindrome partitioning, word search and N-Queens. The same skeleton also solves Sudoku, graph colouring, Hamiltonian paths, subset sum and SAT-style constraint problems.

## The template: choose, explore, unchoose

Every correct backtracking routine is the same three-move loop around a mutable partial state:

```python
def backtrack(state):
    if is_complete(state):
        record(copy(state))          # the state keeps changing; save a copy
        return
    for choice in choices(state):
        if not legal(state, choice):  # prune before recursing
            continue
        apply(state, choice)         # choose
        backtrack(state)             # explore
        undo(state, choice)          # unchoose: restore exactly
```

The Stanford CS106B lecture frames the same pattern: "for (each available option) { choose; explore; unchoose; }" and stresses that the unchoose step is mandatory when `soFar` is passed by reference, because the exclude path and later siblings reuse the same object (https://web.stanford.edu/class/archive/cs/cs106b/cs106b.1262/lectures/11-backtracking1). The unchoose is what makes it backtracking rather than plain recursion: after a call returns, the state must be exactly what it was before the call, so every sibling starts from the same baseline.

Three details decide whether an implementation is correct, and all three are the usual interview bugs:

1. **Undo must mirror choose exactly.** If choose appends to a list, marks a cell, and sets a `used` flag, unchoose pops the list, restores the cell and clears the flag. A missed restore corrupts every later branch and produces wrong answers, not a crash. Passing state by value (e.g. bitmasks as integer arguments, or building a new string `s + "("`) makes the undo automatic, at the cost of copies.
2. **Record a copy, not the live object.** `out.append(path)` stores a reference to the one list that will be emptied by later pops; `out.append(path[:])` stores the answer. The same applies to recording a board or an array.
3. **Test before recursing, not after.** A constraint checked at the top of the child still prunes, but pays for the call and the apply/undo pair. The `if not legal: continue` in the parent is cheaper.

A fourth detail is ordering: the same set of choices in a different order can change the search from minutes to milliseconds (see pruning below).

## The search tree and pruning

The **potential search tree** is every partial candidate the problem allows; the **actual search tree** is the part the algorithm visits. The total cost is "the number of nodes of the actual tree times the cost of obtaining and processing each node" (Wikipedia). Pruning is the test that decides which subtrees never enter the actual tree.

Two different tests do two different jobs:

- A **constraint** (feasibility) test rejects a partial assignment that already violates the problem's rules: two queens on one diagonal, a closing bracket before an opening one, a path sum already over target.
- A **bound** (optimization) test rejects a partial assignment that is legal but cannot beat the best answer found so far: a branch-and-bound node whose optimistic bound is worse than the incumbent.

The lecture notes summarize why the check must be early: "Pruning does not change the worst case: backtracking is still an exponential algorithm. In practice, though, only a tiny part of the state-space tree is visited. How much pruning helps depends on how early the constraint is checked, so the check must be applied to the partial solution at every new candidate. A check left until the end is no better than brute force" (Sercan Kulcu). This is the single most important performance idea in the topic: prune at the highest node where the impossibility is already provable.

For constraint satisfaction problems, three standard improvements to the order and amount of pruning are worth naming (Russell & Norvig, AIMA, chapter 5, http://aima.cs.berkeley.edu/newchap05.pdf):

- **MRV (minimum remaining values), a.k.a. most-constrained-variable / fail-first:** choose next the variable with the fewest legal values. If a variable has zero, failure is detected immediately instead of several levels later.
- **Degree heuristic:** break MRV ties by the variable involved in the most constraints on still-unassigned variables.
- **LCV (least constraining value):** for the chosen variable, try first the value that rules out the fewest values for its neighbours. Variables fail fast; values succeed fast.
- **Forward checking:** when a variable is assigned, delete inconsistent values from the domains of unassigned neighbours; if any domain empties, backtrack now. **Arc consistency (AC-3)** propagates those deletions further, and running it inside the search is called maintaining arc consistency (MAC).

These heuristics are the difference between N-Queens being a toy and being solvable for n ≈ 25 with plain backtracking (CS188 lecture, https://inst.eecs.berkeley.edu/~cs188/sp26/assets/lectures/cs188-sp26-lec05.pdf), and between a Sudoku solver that explores millions of assignments and one that solves most puzzles with no search at all.

**Symmetry breaking** is the other free pruning: if rotating or reflecting a solution gives another solution you do not need twice, fix one representative (for N-Queens, restrict the first queen to the left half of the first row). For n = 8 it cuts 92 solutions to 12 fundamental ones.

Two canonical tree shapes recur:

- **Subset tree** (include/exclude each of n items): 2^n leaves, 2^(n+1) − 1 nodes total.
- **Permutation tree** (choose one of the remaining items at each level): n! leaves, branching n, n−1, ..., 1.

## Subsets and the power set

The **power set** P(S) is the set of all subsets of S, including ∅ and S itself; for finite S with |S| = n, "the number of all the subsets of S is |P(S)| = 2^n" (Wikipedia, https://en.wikipedia.org/wiki/Power_set). The counting argument is also the algorithm: each element is in or out, independently, so there are 2 × 2 × ... × 2 = 2^n outcomes.

Two equivalent backtracking formulations:

```python
# include/exclude: a binary decision at each index
def subsets(nums):
    out, path = [], []
    def dfs(i):
        if i == len(nums):
            out.append(path[:]); return
        dfs(i + 1)                 # exclude nums[i]
        path.append(nums[i])       # include nums[i]
        dfs(i + 1)
        path.pop()
    dfs(0)
    return out

# start-index loop: every node is itself a subset
def subsets(nums):
    out, path = [], []
    def dfs(start):
        out.append(path[:])        # record at every node, not only leaves
        for i in range(start, len(nums)):
            path.append(nums[i])   # choose
            dfs(i + 1)             # explore later elements only
            path.pop()             # unchoose
    dfs(0)
    return out
```

The include/exclude form produces 2^n leaves, one per subset. The start-index form produces the same subsets at the nodes of a smaller tree (each subset appears once, at its own node), and generalizes directly to combinations and combination sum. Both are O(n · 2^n) time: 2^n subsets and up to n work to copy each one. Extra space is O(n) for the recursion and path, plus the O(n · 2^n) output. The output itself is exponential, so no algorithm can do asymptotically better; the goal is only to avoid generating duplicates.

**Duplicates (Subsets II).** For a multiset, the number of distinct subsets is the product over distinct values of (count + 1): for [1, 2, 2] that is 2 × 3 = 6. The backtracking fix is to sort, then at each level try each *value* once:

```python
if i > start and nums[i] == nums[i - 1]:
    continue        # same value already tried as a sibling at this level
```

The `i > start` (not `i > 0`) is the subtle part: a second copy may still be taken one level deeper, which is how [2, 2] is built; it is only banned as a sibling branch, where it would reproduce the first copy's whole subtree. The same rule fixes Combination Sum II and Permutations II.

The bitmask alternative is a loop over `range(1 << n)`, reading bit i as "include nums[i]"; the Python docs' `powerset` recipe is `chain.from_iterable(combinations(s, r) for r in range(len(s)+1))` (https://docs.python.org/3/library/itertools.html). Both are iterative views of the same decision tree.

## Permutations

A **permutation** is an ordering of all n elements; there are n! of them. Two standard backtracking forms:

```python
# used array: at each slot, try every element not yet placed
def permute(nums):
    out, path, used = [], [], [False] * len(nums)
    def dfs():
        if len(path) == len(nums):
            out.append(path[:]); return
        for i, x in enumerate(nums):
            if used[i]: continue
            used[i] = True; path.append(x)      # choose
            dfs()                              # explore
            path.pop(); used[i] = False         # unchoose (both!)
    dfs()
    return out

# swap in place: prefix [0, first) is fixed
def permute_swap(nums):
    out = []
    def dfs(first):
        if first == len(nums):
            out.append(nums[:]); return
        for i in range(first, len(nums)):
            nums[first], nums[i] = nums[i], nums[first]   # choose
            dfs(first + 1)                                # explore
            nums[first], nums[i] = nums[i], nums[first]   # unchoose
    dfs(0)
    return out
```

The used-array form restarts the loop at 0 every level and skips taken indices; the swap form keeps the unused elements in `nums[first:]`, so the swap itself is the used set. The used form is the one to prefer when duplicates are involved, because it preserves the sorted order the duplicate rule needs.

**Permutations II.** For repeated values, sort and skip an equal sibling when the earlier copy is not on the current path:

```python
if i > 0 and nums[i] == nums[i - 1] and not used[i - 1]:
    continue
```

Without the `not used[i - 1]` condition, two equal values could never appear together, losing permutations such as [1, 1, 2]. The count becomes n! divided by the factorials of the value counts (3! / 2! = 3 for [1, 1, 2]). Complexity is O(n · n!): n! leaves, O(n) to copy each. CPython's `itertools.permutations` yields the same set lazily in lexicographic order of the input (https://docs.python.org/3/library/itertools.html).

## Combinations and combination sum

A **k-combination** is a k-element subset; there are C(n, k) = n! / (k! (n−k)!) of them. The start-index loop with a fixed-length stop is the whole algorithm:

```python
def combine(n, k):
    out, path = [], []
    def dfs(start):
        if len(path) == k:
            out.append(path[:]); return
        for i in range(start, n + 1):
            if n - i + 1 < k - len(path):   # not enough numbers left
                break
            path.append(i); dfs(i + 1); path.pop()
    dfs(1)
    return out
```

The loop bound `i <= n - (k - len(path)) + 1` is pure pruning: it skips branches that cannot possibly collect k numbers. It changes no answer, only the work.

The **combination sum** family is the same template with three switches: reuse or not (`i` vs `i + 1`), duplicate skip, and a target/remaining sum.

```python
# Combination Sum (LC 39): reuse allowed, target sum
def combination_sum(candidates, target):
    candidates = sorted(candidates)
    out, path = [], []
    def dfs(start, remaining):
        if remaining == 0:
            out.append(path[:]); return
        for i in range(start, len(candidates)):
            if candidates[i] > remaining:
                break                          # sorted: all later ones are bigger
            path.append(candidates[i])
            dfs(i, remaining - candidates[i])  # i, not i + 1: reuse
            path.pop()
    dfs(0, target)
    return out
```

- **LC 39, reuse allowed:** recurse with `i`; `break` when the candidate exceeds the remainder (valid only because the list is sorted).
- **LC 40, each element once, input may have duplicates:** recurse with `i + 1`; add the same-level skip `if i > start and c[i] == c[i - 1]: continue`.
- **LC 216, exactly k digits from 1..9:** start at 1, recurse with `i + 1`, stop at length k, and prune with the min/max possible sum of the remaining slots (k digits sum to at least k(k+1)/2 and at most k(19−k)/2).
- **Count only:** drop the enumeration and use DP (coin change / knapsack), which counts combinations in O(n · target) instead of walking every path.

The complexity of the enumeration is exponential in the worst case (roughly O(n^(T/m)) nodes for target T and smallest candidate m, times the cost of copying each answer); pruning is what makes real instances fast. The counts are why the family is a family: `combinations_with_replacement` in CPython is the reuse variant, `combinations` the once variant (https://docs.python.org/3/library/itertools.html).

## Generating parentheses

The task: all strings of n opening and n closing brackets that are **well-formed** (every prefix has at least as many opens as closes, and the totals are equal). Brute force is 2^(2n) strings filtered by a stack check. Backtracking never builds an invalid prefix:

```python
def generate(n):
    out, path = [], []
    def dfs(opened, closed):
        if len(path) == 2 * n:
            out.append("".join(path)); return
        if opened < n:                 # an opener is still available
            path.append("("); dfs(opened + 1, closed); path.pop()
        if closed < opened:            # only close what is open
            path.append(")"); dfs(opened, closed + 1); path.pop()
    dfs(0, 0)
    return out
```

The two rules are exactly the two conditions of well-formedness applied to the prefix. Every branch that reaches length 2n is valid by construction, so there is no final filter and no wasted leaf.

The number of results is the **n-th Catalan number** C_n = (2n)! / ((n+1)! n!) = 1, 1, 2, 5, 14, 42, 132, ... for n = 0, 1, 2, ... (OEIS A000108; https://en.wikipedia.org/wiki/Catalan_number). Each string costs O(n) to build, so the total is O(n · C_n) = O(4^n / √n). The Catalan numbers also count Dyck paths (a bracket string is an up/down path that never goes below zero), full binary trees, polygon triangulations and non-crossing partitions, which is why the same recurrence shows up far from parentheses.

## Palindrome partitioning

Given a string, list every way to cut it into pieces that are each palindromes. At each position, try every end index whose slice is a palindrome, recurse on the rest, then pop:

```python
def partition(s):
    n = len(s)
    pal = [[False] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):                 # fill so pal[i+1][j-1] is ready
        for j in range(i, n):
            if s[i] == s[j] and (j - i < 2 or pal[i + 1][j - 1]):
                pal[i][j] = True

    out, path = [], []
    def dfs(start):
        if start == n:
            out.append(path[:]); return
        for end in range(start, n):
            if pal[start][end]:                   # prune non-palindromic pieces
                path.append(s[start:end + 1])
                dfs(end + 1)
                path.pop()
    dfs(0)
    return out
```

The palindrome table is itself a small interval DP, O(n²) time and space, and turns each "is this piece a palindrome?" test from O(n) into O(1). The search is the standard exponential enumeration: a string of n identical letters has 2^(n−1) valid partitions (every gap is cut or not), each copied in O(n), so the worst case is O(n · 2^n); typical strings prune almost everything. For "aab" the answers are [["a","a","b"], ["aa","b"]].

The optimization follow-up, **Palindrome Partitioning II** (minimum cuts), is the textbook backtracking-to-DP conversion. The exponential search asks "what is the fewest cuts from position i?" and reaches the same suffix from many different prefixes; memoizing that answer, or filling `cuts[j] = min(cuts[i−1] + 1)` over palindromic last pieces `s[i..j]`, gives an O(n²) algorithm. The search tree has overlapping subproblems, so memoization collapses it into a table.

## Word search

Given an m × n grid of letters and a word of length L, decide whether the word can be traced through horizontally or vertically adjacent cells without reusing a cell. Backtracking with in-place marking:

```python
def exist(board, word):
    rows, cols = len(board), len(board[0])
    def dfs(r, c, k):
        if k == len(word):
            return True
        if not (0 <= r < rows and 0 <= c < cols) or board[r][c] != word[k]:
            return False
        saved = board[r][c]
        board[r][c] = "#"                  # mark: this cell is on the path
        found = (dfs(r + 1, c, k + 1) or dfs(r - 1, c, k + 1) or
                 dfs(r, c + 1, k + 1) or dfs(r, c - 1, k + 1))
        board[r][c] = saved               # unmark: other paths may use it
        return found
    return any(dfs(r, c, 0) for r in range(rows) for c in range(cols))
```

The mark is the visited set; restoring it is not tidiness but correctness, because a cell that is wrong for one path can be right for another. The complexity: m·n possible starts, the first step has up to 4 directions and every later step at most 3 (the cell we came from is marked), so O(m·n·4·3^(L−1)) = O(m·n·3^L) time in the worst case, and O(L) recursion space. Pruning does not change that bound, but the character test kills almost every branch in practice; a letter-count pre-check rejects impossible words in O(m·n + L) before any search.

**Word Search II** (many words on one grid) is where the trie earns its place. Searching each word separately repeats every shared prefix. Put all words in a trie, then run one DFS per cell carrying a trie node: a branch continues only while the current letters are a prefix of some word, so a whole set of dead words is pruned by one failed child lookup. Record a word when its node is reached, clear it so it is reported once, and optionally delete exhausted trie branches. The worst case is O(m·n·4·3^(L−1)) for the longest word L, but with W words the trie shares all their prefixes instead of paying W separate walks.

## N-Queens

Place n queens on an n × n board so that no two share a row, column or diagonal. The naive space is n^n placements (or C(n², n) choices of squares); backtracking row by row with O(1) conflict checks is the canonical pruned search:

```python
def solve_n_queens(n):
    out, placement = [], []
    cols, diag1, diag2 = set(), set(), set()   # c, r+c, r-c
    def dfs(r):
        if r == n:
            out.append(placement[:]); return
        for c in range(n):
            if c in cols or r + c in diag1 or r - c in diag2:
                continue                       # prune: attacked
            cols.add(c); diag1.add(r + c); diag2.add(r - c); placement.append(c)
            dfs(r + 1)
            placement.pop(); diag2.remove(r - c); diag1.remove(r + c); cols.remove(c)
    dfs(0)
    return out
```

The two diagonal families are indexed by the invariants r + c (constant along one diagonal) and r − c (constant along the other), which is why a set or an array of size 2n−1 replaces a board scan. The bitmask version packs the same three sets into three integers:

```python
def count_n_queens(n):
    full = (1 << n) - 1
    def dfs(cols, d1, d2):
        if cols == full:
            return 1
        count, free = 0, full & ~(cols | d1 | d2)
        while free:
            bit = free & -free            # lowest available column
            free ^= bit
            count += dfs(cols | bit, (d1 | bit) << 1, (d2 | bit) >> 1)
        return count
    return dfs(0, 0, 0)
```

Shifting `d1` left and `d2` right moves each diagonal's attack one column as the row advances; bits shifted off the board are masked by `full`. There is no undo step because the masks are passed by value: the caller's integers are untouched.

The counts for n = 1..8 are 1, 0, 0, 2, 10, 4, 40, 92 (OEIS A000170; https://en.wikipedia.org/wiki/Eight_queens_puzzle). For n = 8 there are C(64, 8) = 4,426,165,368 raw placements, 8! = 40,320 permutations once one queen per row and column is enforced, and 92 legal boards; if rotations and reflections are identified, 12 fundamental solutions remain (one of the 12 has 180° symmetry, so the total is 11×8 + 1×4 = 92).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Log-scale bars for the eight queens problem: 4.4 billion raw placements of eight queens on 64 squares, 40,320 permutations with one queen per row and column, 92 legal solutions, and 12 solutions up to rotation and reflection.">
<text class="h" x="20" y="22">8-Queens: each constraint shrinks the space</text>
<text class="s m" x="460" y="22" text-anchor="end">log scale</text>
<text class="s mono" x="120" y="64" text-anchor="end">raw placements</text>
<rect class="bxw" x="130" y="46" width="300" height="24" rx="2"/>
<text class="s mono wa" x="436" y="63">4,426,165,368</text>
<text class="s mono" x="120" y="114" text-anchor="end">one per row, col</text>
<rect class="bxa" x="130" y="96" width="137.7" height="24" rx="2"/>
<text class="s mono ac" x="273.7" y="113">40,320</text>
<text class="s mono" x="120" y="164" text-anchor="end">legal boards</text>
<rect class="bxo" x="130" y="146" width="41.6" height="24" rx="2"/>
<text class="s mono ok" x="177.6" y="163">92</text>
<text class="s mono" x="120" y="214" text-anchor="end">up to symmetry</text>
<rect class="bxo" x="130" y="196" width="24" height="24" rx="2"/>
<text class="s mono ok" x="160" y="213">12</text>
<text class="s m" x="20" y="242">bar length is proportional to log10 of the count</text>
</svg>
<figcaption>Constraints and pruning remove whole subtrees: billions of placements become thousands of nodes and 92 answers.</figcaption>
</figure>

The eight-queens puzzle was posed by Max Bezzel in 1848; Franz Nauck published the first solutions in 1850 and generalized it to n queens. Dijkstra used it in 1972 to illustrate structured programming and published a detailed DFS backtracking algorithm. Modern CSP treatments (MRV, forward checking, AC-3) make much larger n feasible.

## Why it works: correctness in one paragraph

Claim: the search records exactly the complete valid solutions. Soundness: a path is recorded only when `is_complete` holds, and every choice on it passed the legality test, so it is a valid solution. Completeness: take any valid solution; its choices form a root-to-leaf path in which every prefix is extendable (the solution itself extends it), so no prefix is ever pruned; if the algorithm never reaches the leaf, it must have skipped a legal choice, contradicting the exhaustive loop. Uniqueness: the algorithm records each path once, and there is one path per solution if the choice rule is canonical (e.g. increasing start index). Pruning only removes nodes with no valid completion, so it can only remove non-solutions.

Induction on the recursion depth proves the state invariant: at the start of a call the state equals the path to that node, each iteration restores it after the recursive call (the undo), so the invariant holds for every sibling. A missing undo breaks exactly this induction.

## Backtracking vs dynamic programming

Both explore a space of partial states recursively; the discriminator is **overlap**. If the same state is reached from many different paths, memoize it: the recursion is DP with a cache (top-down), or can be rewritten as a table (bottom-up). If every state is unique to its path, memoization never hits and the right algorithm is pure backtracking with pruning.

CLRS names the property **overlapping subproblems** and defines DP as applicable when subproblems are not independent but share subsubproblems (https://mcube.lab.nycu.edu.tw/~cfung/docs/books/cormen2001algorithms.pdf, chapter 15). The practical test: write the state signature. If it is `(index, remaining)` and many paths share it, use DP; if it is the entire decision sequence (a board, a permutation prefix), memoization would store the search tree itself.

Examples of the same problem in both forms: palindrome partitioning (list all → backtracking, O(n·2^n); minimum cuts → DP, O(n²)); subset sum (list all subsets → backtracking; feasible/count → DP O(n·target)); combination sum (list → backtracking; count → coin-change DP). Backtracking is for *enumerating* solutions; DP is for *optimizing or counting* them.

## Complexity summary

| Problem | Search tree | Worst-case time | Extra space |
| --- | --- | --- | --- |
| Subsets | 2^n leaves | O(n·2^n) | O(n) |
| Subsets with duplicates | ∏(freq+1) leaves | O(n·2^n) | O(n) |
| Permutations | n! leaves | O(n·n!) | O(n) |
| k-combinations | C(n,k) leaves | O(k·C(n,k)) | O(k) |
| Combination sum | exponential | O(n^(T/m)) nodes, rough | O(T/m) |
| Parentheses (n pairs) | Catalan C_n leaves | O(n·C_n) = O(4^n/√n) | O(n) |
| Palindrome partitioning | up to 2^(n−1) leaves | O(n·2^n) | O(n²) table + O(n) |
| Word search | grid paths | O(m·n·3^L) | O(L) |
| N-Queens | pruned permutation tree | O(n!) worst case | O(n) |

The numbers to remember: 2^n subsets, n! permutations, C(n,k) combinations, C_n parentheses strings, and 92 N-Queens solutions for n = 8.

## Interview playbook

When the problem says "return all ...", "find every way", "generate all valid ...", or asks for a path under constraints with an undo, think backtracking. Then answer four questions before writing code:

1. **State:** what exactly do I carry down (path, start index, remaining target, used set, board marks)?
2. **Choices:** what can I append at this level?
3. **Goal:** when is the state a complete answer (and is every node an answer, as in subsets, or only leaves, as in permutations)?
4. **Constraint:** what makes a choice dead immediately, and can I test it before recursing?

Then apply the checklist:

- Prune as early as possible; sort when it enables `break` or duplicate skipping.
- Deduplicate at the source (sort + `i > start` skip), not with a set after the fact.
- Copy on record; restore on return.
- Pass by value when the undo would be error-prone (bitmasks, strings), mutate when copies dominate.
- Stop at the first success if only one solution is asked (`return True` early).
- If the same state repeats, memoize or switch to DP.
- Estimate the tree before coding: branching^depth tells you whether the constraints are strong enough.

The five classic bugs: forgetting the undo, storing the live path, skipping duplicates with `i > 0` instead of `i > start`, using `i` where `i + 1` was needed (or the reverse), and pruning with `continue` where sorted order allowed `break` (or breaking when the list was not sorted).

## Primary sources

- Wikipedia, *Backtracking*: https://en.wikipedia.org/wiki/Backtracking
- Wikipedia, *Eight queens puzzle*: https://en.wikipedia.org/wiki/Eight_queens_puzzle
- Wikipedia, *Power set*: https://en.wikipedia.org/wiki/Power_set
- Wikipedia, *Catalan number*: https://en.wikipedia.org/wiki/Catalan_number
- OEIS A000170 (N-Queens counts): https://oeis.org/A000170
- OEIS A000108 (Catalan numbers): https://oeis.org/A000108
- CPython documentation, *itertools*: https://docs.python.org/3/library/itertools.html
- Russell & Norvig, *AIMA*, chapter 5 (CSPs): http://aima.cs.berkeley.edu/newchap05.pdf
- van Beek, *Backtracking Search Algorithms* (survey): https://cs.uwaterloo.ca/~vanbeek/Publications/survey06.pdf
- Haralick & Elliott, *Increasing Tree Search Efficiency for CSPs* (IJCAI 1979): http://ijcai.org/proceedings/1979/78
- CLRS, *Introduction to Algorithms*, chapter 15 (dynamic programming)
- Stanford CS106B, *Backtracking 1*: https://web.stanford.edu/class/archive/cs/cs106b/cs106b.1262/lectures/11-backtracking1
- Sercan Kulcu, *Advanced Algorithms: Backtracking*: https://sercankulcu.github.io/files/advanced_algorithms/notes/Chapter_04_Backtracking_Lecture_Notes.html
- LeetCode problems: 22, 39, 40, 46, 47, 51, 52, 77, 78, 79, 90, 131, 132, 212, 216

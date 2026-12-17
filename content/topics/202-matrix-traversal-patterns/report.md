# 202 — Matrix traversal patterns

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A **matrix traversal pattern** is a *fixed order in which you visit every cell of a 2D grid*. The general concept is traversal: in graph theory, "graph traversal (also known as graph search) refers to the process of visiting (checking and/or updating) each vertex in a graph. Such traversals are classified by the order in which the vertices are visited." A matrix is a grid of vertices; a "pattern" is just a choice of visitation order. The three canonical patterns are **spiral** (peel the outer frame inward), **diagonal** (group cells by a shared diagonal index), and **zigzag** (diagonal order with alternating direction). They all run in O(rows × cols) time, and all the bugs live in the edge cases (non-square matrices, single row/column, the empty matrix, off-by-one boundaries).

There is one shared foundational trick that every pattern rests on: a 2D cell `(i, j)` is just a 1D position, and the *order* is encoded in the index math. The patterns differ in *which* index groups the cells together:

- **Spiral** groups cells into concentric rectangular frames (top, right, bottom, left edges); you peel the outermost frame and recurse on the inner one.
- **Diagonal** groups cells by `row + col` (anti-diagonals, top-right→bottom-left) or `col - row` (main diagonals, top-left→bottom-right).
- **Zigzag** is diagonal, but visits every other anti-diagonal in reverse.

## Spiral order: peel the outer frame (the four-boundary walk)

Spiral order "walks the outer ring clockwise, then repeats on the ring inside." The core data structure is **four shrinking boundaries**: `top`, `bottom`, `left`, `right`. The mental model: "Spiral order always finishes the outer frame of the matrix before entering the smaller rectangle inside it. Once the top edge is printed, those cells should never be touched again. The same idea applies to the right edge, bottom edge, and left edge." "This makes the traversal feel like peeling the matrix layer by layer."

The algorithm (takeUforward's six-step form):
1. If the matrix is empty or has no columns, return empty.
2. Initialize the four boundaries around the full matrix.
3. While the boundaries describe a valid remaining rectangle: collect the **top row** (left→right) and shrink `top`; collect the **right column** (top→bottom) and shrink `right`.
4. **If a row still remains** (`top <= bottom`), collect the **bottom row** (right→left) and shrink `bottom`.
5. **If a column still remains** (`left <= right`), collect the **left column** (bottom→top) and shrink `left`.
6. Stop when the boundaries cross; return the collected order.

The **collapse checks are the crux** — both sources make this the point. "The two `if` checks are the part that matters. After the top row and right column are done, the remaining ring may have collapsed into a single row or column (for example the middle row of a 3-row matrix). Without the checks, you would walk that row a second time in the opposite direction and output duplicates." (EnjoyAlgorithms frames it as the same: after the right column you've reduced `colEnd`, "there can be a chance that the matrix segment will get reduced to one column i.e. both left and right boundaries are the same. So we only print the left boundary if (colStart <= colEnd)." takeUforward: "When the matrix shrinks to a single row or a single column, the bottom row or left column must be checked before collecting it, otherwise the same cells could be added twice.")

A worked 4×5 input `[1,2,3,4,5; 6,7,8,9,10; 11,12,13,14,15; 16,17,18,19,20]` yields `[1, 2, 3, 4, 5, 10, 15, 20, 19, 18, 17, 16, 11, 6, 7, 8, 9, 14, 13, 12]` — top row, right column, bottom row reversed, left column up, then the inner 2×3 frame. And a single column `[[1],[2],[3],[4]]` is just `[1,2,3,4]` ("the matrix has only one column, so the spiral order is the same as reading the column from top to bottom").

**The walker alternative (when boundary bookkeeping feels fragile):** instead of four boundaries, simulate a walker: "keep going in the current direction, and turn right when the next cell is out of bounds or already visited." You keep a `seen` grid and a direction index (right, down, left, up), and a loop that runs exactly `R * C` times (a "safe frame" that "cannot terminate early or run forever"). "This is harder to get wrong but uses O(rows x cols) extra memory for `seen`. I checked that both versions return the same order on 500 random matrices from 1×1 to 7×7. It is a good fallback when you are under time pressure." The walker needs a *visited state*; the boundary walk does not — this is the difference between the general traversal notion (which, on a graph, requires remembering visited vertices) and the simple fixed-order grid walk (which never needs to, because the order is deterministic).

**Writing a spiral instead of reading one** ("Spiral Matrix II" — fill an n×n grid with 1..n² in spiral order): the boundary code is identical, but you *assign* (`grid[top][c] = k; k += 1`) instead of *append*. `generate_spiral(3)` → `[[1, 2, 3], [8, 9, 4], [7, 6, 5]]`. The read-vs-write distinction is the same machinery either way.

## Diagonal order: group by `row + col`

The cleanest index-math trick of all the patterns: "All cells on the same anti-diagonal (running from top-right to bottom-left) share the same value of `row + col`." So to enumerate them "with no special cases," loop over the sum `s` from `0` to `rows + cols - 2`, and for each `s` collect every cell `(r, s-r)` that falls inside the grid. On the shared 3×4 matrix the six anti-diagonals (R + C - 1 = 3 + 4 - 1) are `[[1], [2,5], [3,6,9], [4,7,10], [8,11], [12]]`. For the *other* direction (top-left→bottom-right, main diagonals): "cells share the same value of `col - row`, which ranges from `-(R - 1)` to `C - 1`."

The deep insight: "Knowing 'same diagonal means same `r + c` or same `c - r`' also solves problems that never mention traversal, such as placing queens in N-Queens (track used diagonals in a set) or grouping cells in 'Diagonal Traverse' and 'Sort the Matrix Diagonally'." The diagonal-index trick is a *data structure* (a set of used diagonals), not just a traversal.

## Zigzag order: alternating diagonals (LeetCode 498 "Diagonal Traverse")

Zigzag "visits the same anti-diagonals but alternates direction: the first goes up-right, the next down-left, and so on. Reusing `diagonals`, reverse every other one." One-liner: `out.extend(diag if s % 2 else diag[::-1])`. On the 3×4 matrix: `[1, 2, 5, 9, 6, 3, 4, 7, 10, 11, 8, 12]`.

An **O(1)-space walk** version simulates the walk instead: keep an `up` flag; when going up, step up-right and turn when you hit the right edge or top edge; when going down, step down-left and turn on the bottom edge or left edge. **The edge-check order is the pitfall:** "In the upward direction, check the right edge before the top edge, because in a corner such as the top-right cell you must go down, not right. The same applies in reverse for the bottom and left edges. Swapping these checks is the most common zigzag bug, and it only shows up on non-square matrices or specific corners. The two zigzag versions agree on 500 random matrices in my check."

## Complexity (the whole family)

| Pattern | Time | Extra space (besides output) |
|---|---|---|
| Spiral (boundaries) | O(R × C) | O(1) |
| Spiral (visited grid) | O(R × C) | O(R × C) |
| Diagonals by r + c | O(R × C) | O(min(R, C)) per diagonal |
| Zigzag walk | O(R × C) | O(1) |

"You cannot beat O(R × C) when every cell must be visited" — the lower bound is the output itself (every cell printed once). The iterative spiral is O(1) extra space; the recursive decrease-and-conquer version is O(max(m, n)) extra space (the recursion depth equals the number of rings); the walker spiral is O(R × C) (the `seen` grid); the diagonals-by-r+c version keeps O(min(R, C)) per diagonal.

## Common mistakes (where the bugs actually live)

The difficulty of this topic is not the happy path; it is the degenerate shapes. The five recurring mistakes (AlgoCademy):
1. **Assuming a square matrix.** "Always test a 1xN, an Nx1 and a 3×4. Most traversal bugs live there."
2. **Mixing up rows and columns.** "`len(matrix)` is the number of rows, `len(matrix[0])` is the number of columns. Index as `matrix[row][col]`."
3. **Forgetting the empty matrix.** "`[]` and `[[]]` are different, and `matrix[0]` fails on the first."
4. **Skipping the collapse checks in spiral.** "Duplicates in the middle row or column of an odd-sized matrix are the symptom."
5. **Counting by cells, not by structure.** "A loop that runs exactly `R * C` times, like the walker versions, cannot terminate early or run forever, which makes it a safe frame for unfamiliar patterns." (This is also why the walker is a good fallback: a fixed-iteration-count loop is the safest frame when you are unsure of the pattern.)

plus the zigzag-specific one: **edge-check order** (right-edge-before-top-edge when going up), which "only shows up on non-square matrices or specific corners."

## Where these patterns show up (the interview map)

- **Spiral order** → "Spiral Matrix" (LeetCode 54, read) and "Spiral Matrix II" (LeetCode 59, generate 1..n²).
- **Diagonal tricks** → "Diagonal Traverse" (LeetCode 498), "Sort the Matrix Diagonally", "Toeplitz Matrix" (a matrix where each diagonal is constant — checking diagonals).
- **The diagonal-index trick** (as a data structure) → **N-Queens** (track which of the two diagonal families are used).
- **Related matrix problems** that reuse the boundary/shrink machinery → rotate a matrix by 90 degrees, find row with max ones, transpose, set matrix zeroes, 01 Matrix, reshape the matrix (the EnjoyAlgorithms "practice" list).

The pattern family is the *precondition* for the next step: "Once you can traverse in order, the next step is traversing with a purpose: finding paths through a grid." (Matrix *path* problems are a different item — path-finding on a grid.)

## The single fact

**A matrix traversal pattern is a fixed visitation order over a 2D grid — spiral (four shrinking boundaries: peel the outer frame top→right→bottom-reversed→left-up, with collapse checks `if top<=bottom` / `if left<=right` so a thin row/column isn't walked twice, O(R×C)/O(1); or a walker with a `seen` grid, O(R×C) space, for a robust fallback), diagonal (group cells by `row + col` for anti-diagonals or `col − row` for main diagonals, enumerate by looping the sum — the same index trick that powers N-Queens), and zigzag (the same anti-diagonals, every other one reversed, walked in O(1) space with the edge-check order right-edge-before-top-edge when going up). All are O(R×C) — the output lower bound — and the bugs concentrate on non-square matrices, single row/column, the empty matrix, off-by-one boundaries, and (zigzag) edge-check order.**

## What is still missing

- A **hand-drawn step-through** of the spiral on the 3×4 matrix showing the four boundaries *after each ring* (top/bottom/left/right values after each of the 3 rings) — the dry-run the article references; reproduce on paper. (Lab work.)
- **The 2D↔1D index math stated explicitly** (row-major `flat = row × cols + col` and its inverse) — the foundational conversion that every pattern implicitly uses; the sources encode it in code rather than stating it. (Lab work.)
- The **reverse-spiral** modification (takeUfollow-up question 3) and **recursion useful? (question 4)** — the two follow-up questions takeUforward poses but the fetch does not answer; the EnjoyAlgorithms recursive variant partially covers the second. (Lab work.)
- A **BFS/DFS grid-walk** (traversing a grid *with purpose*, e.g. flood fill / unique paths) — the "traversing with a purpose" next-step the article points to, which is a path problem, not a fixed-order pattern. (Lab / follow-up item.)
- The next item: 203 "Hash maps and hash sets."

## Next targets

- Item 203: "Hash maps and hash sets"
- Item 204: "Frequency counting and grouping with hash maps (anagrams)"
- Item 205: "Two-sum family"

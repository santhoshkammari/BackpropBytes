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

<figure class="dg">
<svg viewBox="0 0 420 294" role="img" aria-label="3 by 4 matrix 1 to 12. After ring 1, top = bottom = 1, left = 1, right = 2, so only 6 and 7 remain in one row. Without the check, the bottom-row walk goes back over 6 and outputs it twice."><title>3 by 4 matrix 1 to 12. After ring 1, top = bottom = 1, left = 1, right = 2, so only 6 and 7 remain in one row. Without the check, the bottom-row walk goes back over 6 and outputs it twice.</title><desc>After the top row of the inner ring, top passes bottom; without the check the walk goes back over 6 and outputs it twice.</desc>
<defs><marker id="d201am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d201an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">3×4 matrix after ring 1</text>
<text class="s ac" x="154" y="46" text-anchor="middle">left</text>
<text class="s ac" x="198" y="46" text-anchor="middle">right</text>
<rect class="bx" x="110" y="54" width="44" height="44" rx="0"/>
<text class="mono m" x="132" y="81" text-anchor="middle">1</text>
<rect class="bx" x="154" y="54" width="44" height="44" rx="0"/>
<text class="mono m" x="176" y="81" text-anchor="middle">2</text>
<rect class="bx" x="198" y="54" width="44" height="44" rx="0"/>
<text class="mono m" x="220" y="81" text-anchor="middle">3</text>
<rect class="bx" x="242" y="54" width="44" height="44" rx="0"/>
<text class="mono m" x="264" y="81" text-anchor="middle">4</text>
<rect class="bx" x="110" y="98" width="44" height="44" rx="0"/>
<text class="mono m" x="132" y="125" text-anchor="middle">5</text>
<rect class="bxa" x="154" y="98" width="44" height="44" rx="0"/>
<text class="mono" x="176" y="125" text-anchor="middle">6</text>
<rect class="bxa" x="198" y="98" width="44" height="44" rx="0"/>
<text class="mono" x="220" y="125" text-anchor="middle">7</text>
<rect class="bx" x="242" y="98" width="44" height="44" rx="0"/>
<text class="mono m" x="264" y="125" text-anchor="middle">8</text>
<rect class="bx" x="110" y="142" width="44" height="44" rx="0"/>
<text class="mono m" x="132" y="169" text-anchor="middle">9</text>
<rect class="bx" x="154" y="142" width="44" height="44" rx="0"/>
<text class="mono m" x="176" y="169" text-anchor="middle">10</text>
<rect class="bx" x="198" y="142" width="44" height="44" rx="0"/>
<text class="mono m" x="220" y="169" text-anchor="middle">11</text>
<rect class="bx" x="242" y="142" width="44" height="44" rx="0"/>
<text class="mono m" x="264" y="169" text-anchor="middle">12</text>
<text class="s m" x="20" y="81">row 0</text>
<text class="s ac" x="20" y="125">top=bottom</text>
<text class="s m" x="20" y="169">row 2</text>
<path class="la" d="M140,112 H212" marker-end="url(#d201am)"/>
<path class="lw dash" d="M206,134 Q180,150 158,134" marker-end="url(#d201an)"/>
<text class="s wa" x="20" y="208">dashed: bottom-row walk goes back to 6</text>
<text class="s ok" x="20" y="234">check:    1 2 3 4 8 12 11 10 9 5 6 7</text>
<text class="s wa" x="20" y="256">no check: 1 2 3 4 8 12 11 10 9 5 6 7 6</text>
<text class="s m" x="20" y="282">if top &lt;= bottom fails here (2 &gt; 1), so skip</text>
</svg>
<figcaption>After the top row of the inner ring, top passes bottom; without the check the walk goes back over 6 and outputs it twice.</figcaption>
</figure>

A worked 4×5 input `[1,2,3,4,5; 6,7,8,9,10; 11,12,13,14,15; 16,17,18,19,20]` yields `[1, 2, 3, 4, 5, 10, 15, 20, 19, 18, 17, 16, 11, 6, 7, 8, 9, 14, 13, 12]` — top row, right column, bottom row reversed, left column up, then the inner 2×3 frame. And a single column `[[1],[2],[3],[4]]` is just `[1,2,3,4]` ("the matrix has only one column, so the spiral order is the same as reading the column from top to bottom").

<figure class="dg">
<svg viewBox="0 0 440 250" role="img" aria-label="Spiral order on the 4 by 5 matrix 1 to 20. Ring 1 walks the 14 outer cells: 1 to 5, down to 20, back to 16, up to 6. Ring 2 walks the inner 2 by 3: 7, 8, 9, 14, 13, 12."><title>Spiral order on the 4 by 5 matrix 1 to 20. Ring 1 walks the 14 outer cells: 1 to 5, down to 20, back to 16, up to 6. Ring 2 walks the inner 2 by 3: 7, 8, 9, 14, 13, 12.</title><desc>The walk finishes the whole outer frame before it steps into the inner 2×3 frame.</desc>
<defs><marker id="d201bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d201bn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="30" y="30" width="48" height="48" rx="0"/>
<text class="s" x="36" y="47">1</text>
<rect class="bx" x="78" y="30" width="48" height="48" rx="0"/>
<text class="s" x="84" y="47">2</text>
<rect class="bx" x="126" y="30" width="48" height="48" rx="0"/>
<text class="s" x="132" y="47">3</text>
<rect class="bx" x="174" y="30" width="48" height="48" rx="0"/>
<text class="s" x="180" y="47">4</text>
<rect class="bx" x="222" y="30" width="48" height="48" rx="0"/>
<text class="s" x="228" y="47">5</text>
<rect class="bx" x="30" y="78" width="48" height="48" rx="0"/>
<text class="s" x="36" y="95">6</text>
<rect class="bxo" x="78" y="78" width="48" height="48" rx="0"/>
<text class="s" x="84" y="95">7</text>
<rect class="bxo" x="126" y="78" width="48" height="48" rx="0"/>
<text class="s" x="132" y="95">8</text>
<rect class="bxo" x="174" y="78" width="48" height="48" rx="0"/>
<text class="s" x="180" y="95">9</text>
<rect class="bx" x="222" y="78" width="48" height="48" rx="0"/>
<text class="s" x="228" y="95">10</text>
<rect class="bx" x="30" y="126" width="48" height="48" rx="0"/>
<text class="s" x="36" y="143">11</text>
<rect class="bxo" x="78" y="126" width="48" height="48" rx="0"/>
<text class="s" x="84" y="143">12</text>
<rect class="bxo" x="126" y="126" width="48" height="48" rx="0"/>
<text class="s" x="132" y="143">13</text>
<rect class="bxo" x="174" y="126" width="48" height="48" rx="0"/>
<text class="s" x="180" y="143">14</text>
<rect class="bx" x="222" y="126" width="48" height="48" rx="0"/>
<text class="s" x="228" y="143">15</text>
<rect class="bx" x="30" y="174" width="48" height="48" rx="0"/>
<text class="s" x="36" y="191">16</text>
<rect class="bx" x="78" y="174" width="48" height="48" rx="0"/>
<text class="s" x="84" y="191">17</text>
<rect class="bx" x="126" y="174" width="48" height="48" rx="0"/>
<text class="s" x="132" y="191">18</text>
<rect class="bx" x="174" y="174" width="48" height="48" rx="0"/>
<text class="s" x="180" y="191">19</text>
<rect class="bx" x="222" y="174" width="48" height="48" rx="0"/>
<text class="s" x="228" y="191">20</text>
<path class="la" d="M62,62 L254,62 L254,206 L62,206 L62,112" marker-end="url(#d201bm)"/>
<path class="ln dash" d="M62,110 L108,110"/>
<path class="lo" d="M110,110 L206,110 L206,158 L114,158" marker-end="url(#d201bn)"/>
<text class="s ac" x="290" y="60">ring 1 (outer)</text>
<text class="s" x="290" y="78">14 cells</text>
<text class="s ok" x="290" y="120">ring 2 (inner 2×3)</text>
<text class="s" x="290" y="138">6 cells</text>
<text class="s m" x="290" y="180">then top &gt; bottom:</text>
<text class="s m" x="290" y="198">stop</text>
<text class="s" x="30" y="240">1 2 3 4 5 10 15 20 19 18 17 16 11 6 | 7 8 9 14 13 12</text>
</svg>
<figcaption>The walk finishes the whole outer frame before it steps into the inner 2×3 frame.</figcaption>
</figure>

**The walker alternative (when boundary bookkeeping feels fragile):** instead of four boundaries, simulate a walker: "keep going in the current direction, and turn right when the next cell is out of bounds or already visited." You keep a `seen` grid and a direction index (right, down, left, up), and a loop that runs exactly `R * C` times (a "safe frame" that "cannot terminate early or run forever"). "This is harder to get wrong but uses O(rows x cols) extra memory for `seen`. I checked that both versions return the same order on 500 random matrices from 1×1 to 7×7. It is a good fallback when you are under time pressure." The walker needs a *visited state*; the boundary walk does not — this is the difference between the general traversal notion (which, on a graph, requires remembering visited vertices) and the simple fixed-order grid walk (which never needs to, because the order is deterministic).

**Writing a spiral instead of reading one** ("Spiral Matrix II" — fill an n×n grid with 1..n² in spiral order): the boundary code is identical, but you *assign* (`grid[top][c] = k; k += 1`) instead of *append*. `generate_spiral(3)` → `[[1, 2, 3], [8, 9, 4], [7, 6, 5]]`. The read-vs-write distinction is the same machinery either way.

## Diagonal order: group by `row + col`

The cleanest index-math trick of all the patterns: "All cells on the same anti-diagonal (running from top-right to bottom-left) share the same value of `row + col`." So to enumerate them "with no special cases," loop over the sum `s` from `0` to `rows + cols - 2`, and for each `s` collect every cell `(r, s-r)` that falls inside the grid. On the shared 3×4 matrix the six anti-diagonals (R + C - 1 = 3 + 4 - 1) are `[[1], [2,5], [3,6,9], [4,7,10], [8,11], [12]]`. For the *other* direction (top-left→bottom-right, main diagonals): "cells share the same value of `col - row`, which ranges from `-(R - 1)` to `C - 1`."

<figure class="dg">
<svg viewBox="0 0 440 260" role="img" aria-label="Each cell of the 3 by 4 matrix with its s = r + c. Cells with the same s form one anti-diagonal: s = 0 is [1], s = 1 is [2, 5], s = 2 is [3, 6, 9], s = 3 is [4, 7, 10], s = 4 is [8, 11], s = 5 is [12]."><title>Each cell of the 3 by 4 matrix with its s = r + c. Cells with the same s form one anti-diagonal: s = 0 is [1], s = 1 is [2, 5], s = 2 is [3, 6, 9], s = 3 is [4, 7, 10], s = 4 is [8, 11], s = 5 is [12].</title><desc>Shaded and plain stripes alternate by s; each stripe running from top-right to bottom-left is one group.</desc>
<text class="h" x="20" y="22">same anti-diagonal = same r + c</text>
<text class="s m" x="70" y="52" text-anchor="middle">c=0</text>
<text class="s m" x="122" y="52" text-anchor="middle">c=1</text>
<text class="s m" x="174" y="52" text-anchor="middle">c=2</text>
<text class="s m" x="226" y="52" text-anchor="middle">c=3</text>
<text class="s m" x="10" y="89">r=0</text>
<rect class="bxa" x="44" y="58" width="52" height="52" rx="0"/>
<text class="mono" x="70" y="82" text-anchor="middle">1</text>
<text class="s m" x="70" y="100" text-anchor="middle">s=0</text>
<rect class="bx" x="96" y="58" width="52" height="52" rx="0"/>
<text class="mono" x="122" y="82" text-anchor="middle">2</text>
<text class="s m" x="122" y="100" text-anchor="middle">s=1</text>
<rect class="bxa" x="148" y="58" width="52" height="52" rx="0"/>
<text class="mono" x="174" y="82" text-anchor="middle">3</text>
<text class="s m" x="174" y="100" text-anchor="middle">s=2</text>
<rect class="bx" x="200" y="58" width="52" height="52" rx="0"/>
<text class="mono" x="226" y="82" text-anchor="middle">4</text>
<text class="s m" x="226" y="100" text-anchor="middle">s=3</text>
<text class="s m" x="10" y="141">r=1</text>
<rect class="bx" x="44" y="110" width="52" height="52" rx="0"/>
<text class="mono" x="70" y="134" text-anchor="middle">5</text>
<text class="s m" x="70" y="152" text-anchor="middle">s=1</text>
<rect class="bxa" x="96" y="110" width="52" height="52" rx="0"/>
<text class="mono" x="122" y="134" text-anchor="middle">6</text>
<text class="s m" x="122" y="152" text-anchor="middle">s=2</text>
<rect class="bx" x="148" y="110" width="52" height="52" rx="0"/>
<text class="mono" x="174" y="134" text-anchor="middle">7</text>
<text class="s m" x="174" y="152" text-anchor="middle">s=3</text>
<rect class="bxa" x="200" y="110" width="52" height="52" rx="0"/>
<text class="mono" x="226" y="134" text-anchor="middle">8</text>
<text class="s m" x="226" y="152" text-anchor="middle">s=4</text>
<text class="s m" x="10" y="193">r=2</text>
<rect class="bxa" x="44" y="162" width="52" height="52" rx="0"/>
<text class="mono" x="70" y="186" text-anchor="middle">9</text>
<text class="s m" x="70" y="204" text-anchor="middle">s=2</text>
<rect class="bx" x="96" y="162" width="52" height="52" rx="0"/>
<text class="mono" x="122" y="186" text-anchor="middle">10</text>
<text class="s m" x="122" y="204" text-anchor="middle">s=3</text>
<rect class="bxa" x="148" y="162" width="52" height="52" rx="0"/>
<text class="mono" x="174" y="186" text-anchor="middle">11</text>
<text class="s m" x="174" y="204" text-anchor="middle">s=4</text>
<rect class="bx" x="200" y="162" width="52" height="52" rx="0"/>
<text class="mono" x="226" y="186" text-anchor="middle">12</text>
<text class="s m" x="226" y="204" text-anchor="middle">s=5</text>
<text class="mono ac" x="280" y="74">s=0: [1]</text>
<text class="mono" x="280" y="98">s=1: [2, 5]</text>
<text class="mono ac" x="280" y="122">s=2: [3, 6, 9]</text>
<text class="mono" x="280" y="146">s=3: [4, 7, 10]</text>
<text class="mono ac" x="280" y="170">s=4: [8, 11]</text>
<text class="mono" x="280" y="194">s=5: [12]</text>
<text class="s" x="20" y="246">loop s = 0 .. rows + cols − 2 = 5: 6 groups</text>
</svg>
<figcaption>Shaded and plain stripes alternate by s; each stripe running from top-right to bottom-left is one group.</figcaption>
</figure>

The deep insight: "Knowing 'same diagonal means same `r + c` or same `c - r`' also solves problems that never mention traversal, such as placing queens in N-Queens (track used diagonals in a set) or grouping cells in 'Diagonal Traverse' and 'Sort the Matrix Diagonally'." The diagonal-index trick is a *data structure* (a set of used diagonals), not just a traversal.

## Zigzag order: alternating diagonals (LeetCode 498 "Diagonal Traverse")

Zigzag "visits the same anti-diagonals but alternates direction: the first goes up-right, the next down-left, and so on. Reusing `diagonals`, reverse every other one." One-liner: `out.extend(diag if s % 2 else diag[::-1])`. On the 3×4 matrix: `[1, 2, 5, 9, 6, 3, 4, 7, 10, 11, 8, 12]`.

<figure class="dg">
<svg viewBox="0 0 460 282" role="img" aria-label="Zigzag on the 3 by 4 matrix: 1, 2, 5, 9, 6, 3, 4, 7, 10, 11, 8, 12. Down-left runs are 2 to 5 and 4 to 7 to 10. Up-right runs are 9 to 6 to 3 and 11 to 8. Other steps are turns at an edge."><title>Zigzag on the 3 by 4 matrix: 1, 2, 5, 9, 6, 3, 4, 7, 10, 11, 8, 12. Down-left runs are 2 to 5 and 4 to 7 to 10. Up-right runs are 9 to 6 to 3 and 11 to 8. Other steps are turns at an edge.</title><desc>Each anti-diagonal is walked in the opposite direction from the one before; a short turn links them at the edges.</desc>
<defs><marker id="d201dm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d201dn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d201dp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<circle class="bx" cx="50" cy="60" r="17"/>
<text class="mono" x="50" y="65" text-anchor="middle">1</text>
<circle class="bx" cx="120" cy="60" r="17"/>
<text class="mono" x="120" y="65" text-anchor="middle">2</text>
<circle class="bx" cx="190" cy="60" r="17"/>
<text class="mono" x="190" y="65" text-anchor="middle">3</text>
<circle class="bx" cx="260" cy="60" r="17"/>
<text class="mono" x="260" y="65" text-anchor="middle">4</text>
<circle class="bx" cx="50" cy="130" r="17"/>
<text class="mono" x="50" y="135" text-anchor="middle">5</text>
<circle class="bx" cx="120" cy="130" r="17"/>
<text class="mono" x="120" y="135" text-anchor="middle">6</text>
<circle class="bx" cx="190" cy="130" r="17"/>
<text class="mono" x="190" y="135" text-anchor="middle">7</text>
<circle class="bx" cx="260" cy="130" r="17"/>
<text class="mono" x="260" y="135" text-anchor="middle">8</text>
<circle class="bx" cx="50" cy="200" r="17"/>
<text class="mono" x="50" y="205" text-anchor="middle">9</text>
<circle class="bx" cx="120" cy="200" r="17"/>
<text class="mono" x="120" y="205" text-anchor="middle">10</text>
<circle class="bx" cx="190" cy="200" r="17"/>
<text class="mono" x="190" y="205" text-anchor="middle">11</text>
<circle class="bx" cx="260" cy="200" r="17"/>
<text class="mono" x="260" y="205" text-anchor="middle">12</text>
<path class="ln" d="M69.0,60.0 L99.0,60.0" marker-end="url(#d201dm)"/>
<path class="lo" d="M106.6,73.4 L64.8,115.2" marker-end="url(#d201dn)"/>
<path class="ln" d="M50.0,149.0 L50.0,179.0" marker-end="url(#d201dm)"/>
<path class="la" d="M63.4,186.6 L105.2,144.8" marker-end="url(#d201dp)"/>
<path class="la" d="M133.4,116.6 L175.2,74.8" marker-end="url(#d201dp)"/>
<path class="ln" d="M209.0,60.0 L239.0,60.0" marker-end="url(#d201dm)"/>
<path class="lo" d="M246.6,73.4 L204.8,115.2" marker-end="url(#d201dn)"/>
<path class="lo" d="M176.6,143.4 L134.8,185.2" marker-end="url(#d201dn)"/>
<path class="ln" d="M139.0,200.0 L169.0,200.0" marker-end="url(#d201dm)"/>
<path class="la" d="M203.4,186.6 L245.2,144.8" marker-end="url(#d201dp)"/>
<path class="ln" d="M260.0,149.0 L260.0,179.0" marker-end="url(#d201dm)"/>
<text class="s m" x="50" y="24" text-anchor="middle">start at 1</text>
<path class="la" d="M318,70 H346"/>
<text class="s ac" x="354" y="74">up-right</text>
<path class="lo" d="M318,100 H346"/>
<text class="s ok" x="354" y="104">down-left</text>
<path class="ln" d="M318,130 H346"/>
<text class="s" x="354" y="134">turn at edge</text>
<text class="mono" x="20" y="262">1 2 5 9 6 3 4 7 10 11 8 12</text>
</svg>
<figcaption>Each anti-diagonal is walked in the opposite direction from the one before; a short turn links them at the edges.</figcaption>
</figure>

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

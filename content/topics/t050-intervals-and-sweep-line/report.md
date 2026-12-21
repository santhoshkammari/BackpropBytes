# Intervals & sweep line

**Part:** Data Structures & Algorithms (Coding Interviews) > Sorting, Binary Search & Intervals > Intervals & sweep line
**Status:** done
**Started:** 2026-12-21
**Method:** Primary problem statements (LeetCode) → algorithm sources (AlgoMap, GeeksforGeeks, Wikipedia, CP-Algorithms, Python docs) → own proofs → every snippet run on the examples and on random inputs.

## The one idea

An interval is a range on a line, written `[start, end]`. Nearly every problem in this family asks one of five things:

1. **Union** — merge everything that overlaps (LC 56).
2. **Union with one new piece** — insert an interval into a sorted union (LC 57).
3. **Intersection** of two interval sets (LC 986).
4. **Maximum concurrency** at any point on the line (LC 253, meeting rooms).
5. **Maximum selection** of pairwise disjoint intervals (LC 435, LC 452).

Sorting is the preprocessing step. After it, overlaps become neighbours, and a single pass with one invariant answers the question. The sweep line is the general form of that pass: split every interval into events, sort the events, and carry a running state (a counter, a heap, an ordered set) as the line moves.

## 1. Overlap is a definition, not a fact

Two intervals overlap when their intersection is non-empty. What "non-empty" means depends on whether the endpoints belong to the interval:

| convention | overlap condition | `[1,4]` vs `[4,5]` |
|---|---|---|
| closed `[a, b]` | `a <= d and c <= b` | overlap (share point 4) |
| half-open `[a, b)` | `a < d and c < b` | do not overlap |
| open `(a, b)` | `a < d and c < b` | do not overlap |

The formulas are symmetric: the first interval starts before the second ends, and the second starts before the first ends. For closed intervals `[a,b]` and `[c,d]`, that is `a <= d and c <= b`. For half-open and open intervals, replace `<=` with `<`. A degenerate interval `[5,5]` is a single point: it intersects `[5,7]` under the closed convention, but `[5,5)` is empty and intersects nothing.

The same word "overlap" is used with different conventions across problems. That is the single most common source of wrong answers in this topic:

- **LC 56 Merge Intervals** treats `[1,4]` and `[4,5]` as overlapping: the statement's second example merges them into `[1,5]` (LeetCode 56: https://leetcode.com/problems/merge-intervals/).
- **LC 57 Insert Interval** says two intervals overlap when they "share at least one point" (LeetCode 57: https://leetcode.com/problems/insert-interval/).
- **LC 986 Interval List Intersections** works with closed intervals and returns single points such as `[5,5]` (LeetCode 986: https://leetcode.com/problems/interval-list-intersections/).
- **LC 435 Non-overlapping Intervals** says the opposite of LC 56: intervals that only touch are non-overlapping, e.g. `[1,2]` and `[2,3]` (LeetCode 435: https://leetcode.com/problems/non-overlapping-intervals/).
- **LC 252/253 Meeting Rooms** follow the half-open convention in practice: a meeting that ends at 5 frees the room for one that starts at 5. The heap solution pops a room when `start >= earliest_end` (AlgoMap: https://algomap.io/question-bank/meeting-rooms-ii).
- **LC 2406 Divide Intervals Into Minimum Number of Groups** uses inclusive intervals: `[1,5]` and `[5,8]` intersect (LeetCode 2406: https://leetcode.com/problems/divide-intervals-into-minimum-number-of-groups/).
- **LC 729 My Calendar I** explicitly uses half-open `[start, end)` (LeetCode 729: https://leetcode.com/problems/my-calendar-i/).
- **GeeksforGeeks Minimum Platforms** treats a train arriving at another's departure time as needing an extra platform, i.e. closed overlap (GfG: https://www.geeksforgeeks.org/minimum-number-platforms-required-railwaybus-station/).

Practical rule: before writing code, decide whether `end == start` is a conflict, and encode that decision in exactly one comparison. Do not mix conventions inside one solution (for example, sorting by start with `<=` in one place and `<` in another).

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Intervals [1,4] and [4,5] share the point 4. With closed intervals they overlap and merge to [1,5]. With half-open intervals the first ends at 4 and the second starts at 4, so they do not overlap and a meeting room can be reused.">
<text class="h" x="20" y="22">One shared point, two answers</text>
<text class="s m" x="20" y="55">closed</text>
<rect class="bxa" x="80" y="38" width="180" height="24" rx="4"/>
<text class="s mono" x="170" y="55" text-anchor="middle">[1, 4]</text>
<rect class="bxo" x="260" y="38" width="60" height="24" rx="4"/>
<text class="s mono" x="290" y="55" text-anchor="middle">[4, 5]</text>
<path class="gr dash" d="M260,32 V72"/>
<text class="s ok" x="336" y="55">overlap → [1, 5]</text>
<text class="s m" x="20" y="125">half-open</text>
<rect class="bxa" x="80" y="108" width="180" height="24" rx="4"/>
<text class="s mono" x="170" y="125" text-anchor="middle">[1, 4)</text>
<rect class="bxo" x="260" y="108" width="60" height="24" rx="4"/>
<text class="s mono" x="290" y="125" text-anchor="middle">[4, 5)</text>
<path class="gr dash" d="M260,102 V142"/>
<text class="s wa" x="336" y="125">no overlap</text>
<text class="s m" x="20" y="170">Same numbers; only the ownership of point 4 differs.</text>
<text class="s m" x="20" y="194">LC 56 merges them. LC 253 can reuse the room at 4.</text>
</svg>
<figcaption>The endpoint convention decides whether touching intervals merge, overlap, or share a resource.</figcaption>
</figure>

## 2. Why sorting works

**Lemma.** Sort intervals by start. Suppose `last` is the last merged interval, covering a maximal block of the prefix. Let `s` be the start of the next unprocessed interval. If `s > last.end`, then no unprocessed interval can overlap `last`.

**Proof.** Every unprocessed interval starts at or after `s` (sorted order), and `s > last.end`, so each starts after `last` ends. Intervals with a later start cannot intersect `last` under any of the conventions above. Therefore `last` is final.

This is the induction step behind every one-pass interval algorithm: after sorting, the only interval that can extend the current block is the next one, so a local decision is globally safe.

The sort key is part of the algorithm, not a detail:

- Sorting by **start** answers questions about **connectivity** (merge, intersect, sweep).
- Sorting by **end** answers questions about **selection** (keep as many disjoint as possible), because finishing early leaves the most room.

Section 8 makes the second case precise.

## 3. Merge intervals (LC 56)

**Problem.** Given `intervals[i] = [start_i, end_i]`, merge all overlapping intervals and return the non-overlapping intervals that cover the input exactly (LeetCode 56: https://leetcode.com/problems/merge-intervals/).

```python
def merge(intervals):
    intervals.sort()
    out = []
    for s, e in intervals:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
```

**Trace** on `[[1,3],[2,6],[8,10],[15,18]]`:

| step | interval | `out` before | action | `out` after |
|---|---|---|---|---|
| 1 | `[1,3]` | `[]` | append | `[[1,3]]` |
| 2 | `[2,6]` | `[[1,3]]` | `2 <= 3`, extend to `max(3,6)` | `[[1,6]]` |
| 3 | `[8,10]` | `[[1,6]]` | `8 > 6`, append | `[[1,6],[8,10]]` |
| 4 | `[15,18]` | `[[1,6],[8,10]]` | `15 > 10`, append | `[[1,6],[8,10],[15,18]]` |

**Correctness.** Invariant: after processing the first `i` intervals, `out` is the merged union of them, sorted and disjoint.

- If `s <= out[-1][1]`, the new interval intersects or touches the last block, so the union of the two is one interval. The `max` is required when the new interval is nested, e.g. `[1,10]` then `[2,3]`: the end must stay 10.
- If `s > out[-1][1]`, the lemma in section 2 says the last block cannot grow any more, so appending it and starting a new block is safe.

At the end `out` is exactly the union. (LeetCode's editorial proves the same by contradiction: if two intervals that should merge were not merged, there is a chain of overlaps through a third interval that the sorted scan would have followed; LeetCode editorial 56: https://leetcode.com/problems/merge-intervals/solution/.)

**Complexity.** Sorting `O(n log n)` dominates; the scan is `O(n)`; output `O(n)`. Extra space is `O(n)` for the result (plus the sort), or `O(log n)` sort space if sorted in place.

**Common bugs.**
- Writing `out[-1][1] = e` instead of `max(...)`: fails on nested intervals.
- Using `<` when the problem merges touching intervals, or `<=` when it does not.
- Forgetting `intervals.sort()`: a single unsorted interval can break every later merge.
- Returning the input rows without copying, then mutating them.

## 4. Insert interval (LC 57)

**Problem.** `intervals` is sorted by start and non-overlapping. Insert `newInterval` so the result stays sorted and non-overlapping, merging where necessary (LeetCode 57: https://leetcode.com/problems/insert-interval/).

Because the list is already a union, no sort is needed. There are exactly three regions:

```python
def insert(intervals, new):
    out, i, n = [], 0, len(intervals)
    while i < n and intervals[i][1] < new[0]:      # strictly left
        out.append(intervals[i]); i += 1
    while i < n and intervals[i][0] <= new[1]:     # overlap or touch
        new = [min(new[0], intervals[i][0]), max(new[1], intervals[i][1])]
        i += 1
    out.append(new)
    out.extend(intervals[i:])                     # strictly right
    return out
```

**Correctness.** Phase 1 copies intervals that end before `new` starts; none can touch `new`. Phase 2 maintains the invariant that `new` is the union of the original new interval and every absorbed interval, so the next interval overlaps the union exactly when `interval.start <= new.end`. Phase 3 intervals start after the final `new.end`, so they are disjoint from it, and they were already sorted and disjoint among themselves.

**Complexity.** `O(n)` time and `O(n)` output; no comparisons are wasted on sorting. A binary-search variant finds the first interval whose end is at least `new.start` (`bisect_left` on the end values), then absorbs from there. That is `O(log n + k)` comparisons for `k` absorbed intervals, but producing the output is still `O(n)`.

**Edge cases.** Empty list; new interval before everything; after everything; swallowing every interval; landing inside a single interval; touching an interval exactly (with the `<=` above, touching merges, matching LC 57's "share at least one point"). Copy `newInterval` before mutating if the caller still needs it.

## 5. Interval list intersections (LC 986)

**Problem.** Two lists of closed intervals, each sorted and pairwise disjoint. Return every intersection (LeetCode 986: https://leetcode.com/problems/interval-list-intersections/).

The intersection of `[a1,a2]` and `[b1,b2]` is `[max(a1,b1), min(a2,b2)]`, and it exists when the left end is at most the right end.

```python
def intersect(A, B):
    i = j = 0
    out = []
    while i < len(A) and j < len(B):
        lo, hi = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if lo <= hi:
            out.append([lo, hi])
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return out
```

**Why the pointer rule is safe.** Suppose `A[i].end < B[j].end`. The next interval in B starts after `B[j].end` (B is sorted and disjoint), which is after `A[i].end`. So `A[i]` cannot intersect `B[j]` or any later interval of B, and it can be discarded. The symmetric argument holds for `B[j]`. One of the two pointers always advances, so the loop runs `O(n + m)` times.

**Example.** `A = [[0,2],[5,10],[13,23],[24,25]]`, `B = [[1,5],[8,12],[15,24],[25,26]]` gives `[[1,2],[5,5],[8,10],[15,23],[24,24],[25,25]]` (LeetCode 986 statement). Note the single-point intersections: under the closed convention, `[5,10]` and `[1,5]` intersect at exactly `5`, and the answer includes `[5,5]`.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two sorted disjoint lists. A has [0,2] and [5,10]; B has [1,5] and [8,12]. Their intersections are [1,2], [5,5] and [8,10]. The pointer advances on the list whose current interval ends first.">
<text class="h" x="20" y="22">Intersect two sorted lists</text>
<text class="s m" x="20" y="52">A</text>
<rect class="bxa" x="120" y="36" width="50" height="22"/>
<text class="s mono" x="145" y="52" text-anchor="middle">[0,2]</text>
<rect class="bxa" x="245" y="36" width="125" height="22"/>
<text class="s mono" x="307" y="52" text-anchor="middle">[5,10]</text>
<text class="s m" x="20" y="102">B</text>
<rect class="bxo" x="145" y="86" width="100" height="22"/>
<text class="s mono" x="195" y="102" text-anchor="middle">[1,5]</text>
<rect class="bxo" x="320" y="86" width="100" height="22"/>
<text class="s mono" x="370" y="102" text-anchor="middle">[8,12]</text>
<path class="gr dash" d="M145,58 V86"/>
<path class="gr dash" d="M170,58 V86"/>
<path class="gr dash" d="M245,58 V86"/>
<path class="gr dash" d="M320,58 V86"/>
<path class="gr dash" d="M370,58 V86"/>
<text class="s mono" x="157" y="78" text-anchor="middle">[1,2]</text>
<text class="s mono" x="245" y="78" text-anchor="middle">[5,5]</text>
<text class="s mono" x="345" y="78" text-anchor="middle">[8,10]</text>
<text class="s m" x="20" y="140">lo = max(start), hi = min(end)</text>
<text class="s m" x="20" y="162">if lo &lt;= hi: emit [lo, hi]</text>
<text class="s m" x="20" y="184">advance the list whose interval ends first</text>
</svg>
<figcaption>Three intersections from two pointers; each step retires the interval that ends first.</figcaption>
</figure>

**Variant.** If the inputs are not already sorted and disjoint, normalize them first (sort and merge each, section 3), then run the two pointers. "Normalize, then combine" is the standard move for every interval-set operation.

## 6. Sweep line: the general technique

A sweep line algorithm imagines a line moving across the plane (or the number line) and stops at event coordinates. Between two consecutive events nothing changes, so it is enough to update state at events. In computational geometry the state is an ordered set of the objects crossing the line; for interval problems it is usually a counter or a heap (Wikipedia: https://en.wikipedia.org/wiki/Sweep_line_algorithm).

**Events.** Each interval `[s, e]` becomes two events: `+1` at `s` and `-1` at `e` (half-open) or at `e+1` (closed, integer coordinates). Sorting the events and taking a running sum gives the number of active intervals over time; the maximum is the answer.

**Tie-breaking is part of the algorithm.** At the same coordinate:

| semantics | process first | reason |
|---|---|---|
| half-open `[s, e)` | end `-1` | the room is free at exactly `e` |
| closed `[s, e]` | start `+1` | the point `e` is still occupied |
| integer closed via `e+1` | no tie exists | the end event moved past the point |

Getting this backwards shifts the answer by one exactly on the test case that touches. It is the sweep-line equivalent of choosing `<` versus `<=`.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Sweep for three meetings: 0 to 30, 5 to 10, 15 to 20. Events: plus one at 0, 5 and 15; minus one at 10, 20 and 30. The running count goes 1, 2, 1, 2, 1, 0, so the maximum is 2 and two rooms are needed.">
<text class="h" x="20" y="22">Sweep: three meetings, two rooms</text>
<text class="s m" x="20" y="56">[0, 30]</text>
<rect class="bxa" x="80" y="40" width="360" height="22"/>
<text class="s mono" x="260" y="56" text-anchor="middle">0–30</text>
<text class="s m" x="20" y="88">[5, 10]</text>
<rect class="bxa" x="140" y="72" width="60" height="22"/>
<text class="s mono" x="170" y="88" text-anchor="middle">5–10</text>
<text class="s m" x="20" y="120">[15, 20]</text>
<rect class="bxa" x="260" y="104" width="60" height="22"/>
<text class="s mono" x="290" y="120" text-anchor="middle">15–20</text>
<text class="s mono ac" x="80" y="146" text-anchor="middle">+1</text>
<text class="s mono ac" x="140" y="146" text-anchor="middle">+1</text>
<text class="s mono wa" x="200" y="146" text-anchor="middle">−1</text>
<text class="s mono ac" x="260" y="146" text-anchor="middle">+1</text>
<text class="s mono wa" x="320" y="146" text-anchor="middle">−1</text>
<text class="s mono wa" x="438" y="146" text-anchor="end">−1</text>
<text class="s mono" x="80" y="168" text-anchor="middle">1</text>
<text class="s mono" x="140" y="168" text-anchor="middle">2</text>
<text class="s mono" x="200" y="168" text-anchor="middle">1</text>
<text class="s mono" x="260" y="168" text-anchor="middle">2</text>
<text class="s mono" x="320" y="168" text-anchor="middle">1</text>
<text class="s mono" x="438" y="168" text-anchor="end">0</text>
<rect class="bxo" x="80" y="220" width="60" height="20"/>
<rect class="bxo" x="140" y="200" width="60" height="40"/>
<rect class="bxo" x="200" y="220" width="60" height="20"/>
<rect class="bxo" x="260" y="200" width="60" height="40"/>
<rect class="bxo" x="320" y="220" width="120" height="20"/>
<path class="ln" d="M80,240 H440"/>
<text class="s m" x="20" y="236">rooms</text>
<text class="s ok" x="80" y="270">max = 2 → 2 rooms</text>
</svg>
<figcaption>Each start adds a room and each end frees one; the highest running count is the answer.</figcaption>
</figure>

**Difference array.** When coordinates are small integers, the sweep is a prefix sum:

```python
d = [0] * (C + 2)
for s, e in intervals:      # closed: half-open would use d[e] -= 1
    d[s] += 1
    d[e + 1] -= 1
cur = best = 0
for x in d:
    cur += x
    best = max(best, cur)
```

This is `O(n + C)` time and `O(C)` space (GfG Minimum Platforms: https://www.geeksforgeeks.org/minimum-number-platforms-required-railwaybus-station/). When `C` is huge (coordinates up to `10^9`), compress the coordinates or use the event list, which is `O(n log n)`.

**Beyond intervals.** The same skeleton solves segment intersection (status = ordered segments; Shamos–Hoey detect in `O(N log N)`, Bentley–Ottmann reports `K` intersections in `O((N + K) log N)`; Wikipedia: https://en.wikipedia.org/wiki/Bentley%E2%80%93Ottmann_algorithm), union area of rectangles, skyline, closest pair, and Fortune's algorithm for Voronoi diagrams.

**Recipe.**
1. Turn each object into events `(coordinate, type, payload)`.
2. Sort by coordinate, then by type using the semantics of the problem.
3. Keep state for the objects active at the current coordinate.
4. Update the state and record the answer.
5. Prove that nothing between events can change the answer.

## 7. Meeting rooms

### Can one person attend all meetings? (LC 252)

Sort by start and compare neighbours:

```python
def can_attend(intervals):
    intervals.sort()
    return all(intervals[i][0] >= intervals[i-1][1] for i in range(1, len(intervals)))
```

Under the half-open convention, `[1,5]` and `[5,8]` are fine. `O(n log n)` time, `O(1)` extra space. The same question is "is the maximum overlap at most 1?".

### Minimum rooms (LC 253)

**Problem.** Given meeting intervals, find the minimum number of rooms so all meetings run. Example `[[0,30],[5,10],[15,20]]` needs 2 (AlgoMap: https://algomap.io/question-bank/meeting-rooms-ii).

**Heap method.** Sort by start. Keep the end times of busy rooms in a min-heap. If the earliest end is at most the new start, that room is free; pop it, then push the new end.

```python
import heapq

def min_rooms(intervals):
    intervals.sort()
    heap = []
    for s, e in intervals:
        if heap and heap[0] <= s:
            heapq.heappop(heap)
        heapq.heappush(heap, e)
    return len(heap)
```

**Sweep method.** Count events, ends before starts:

```python
def min_rooms_sweep(intervals):
    ev = [(s, 1) for s, e in intervals] + [(e, -1) for s, e in intervals]
    ev.sort(key=lambda x: (x[0], x[1]))        # -1 before +1
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best
```

**Why it is optimal.** Lower bound: if `k` meetings overlap at a point, `k` rooms are necessary. Upper bound: the heap reuses a room whenever one is free and opens a new one only when all are busy, so it never has more than `k` rooms in use. Hence the answer is exactly the maximum overlap.

**Graph view.** Build the interval graph: one vertex per interval, an edge when two overlap. Assigning rooms is graph coloring, and the maximum number of mutually overlapping meetings is a maximum clique. In one dimension, pairwise-intersecting intervals share a common point (Helly's theorem: https://en.wikipedia.org/wiki/Helly%27s_theorem), so the maximum clique equals the maximum depth. Interval graphs are perfect graphs, where chromatic number equals clique number (Wikipedia: https://en.wikipedia.org/wiki/Interval_graph, https://en.wikipedia.org/wiki/Perfect_graph). This is the formal reason "min rooms = max overlap".

**Meeting Rooms III (LC 2402).** Rooms are fixed and meetings are delayed, not rejected. Keep a min-heap of free room indices and a min-heap of busy `(end, index)`; when a room frees, push its index; delayed meetings wait in start order. Each meeting is pushed and popped once: `O(n log n)` (LeetCode 2402: https://leetcode.com/problems/meeting-rooms-iii/).

**Divide intervals into groups (LC 2406).** Same max-overlap answer, but with inclusive endpoints: at equal coordinates, process starts before ends. The statement's example `[1,5]` and `[5,8]` intersecting is exactly the tie-break.

## 8. Selecting disjoint intervals: greedy by end

**Problem.** Keep as many pairwise non-overlapping intervals as possible (activity selection / interval scheduling maximization).

**Algorithm.** Sort by end, then keep an interval if it starts at or after the end of the last kept one.

```python
def max_non_overlap(intervals):
    intervals.sort(key=lambda x: x[1])
    end, kept = float("-inf"), 0
    for s, e in intervals:
        if s >= end:
            kept += 1
            end = e
    return kept
```

**Why greedy is optimal (exchange argument).** Let `g` be the interval with the earliest end. Take any optimal solution; its first interval `o` ends at or after `g.end`. Replacing `o` with `g` cannot hurt the remaining intervals, since `g` finishes no later. So some optimal solution starts with `g`; remove `g` and the intervals it conflicts with, and repeat. This is the standard proof for earliest-finish-first (Wikipedia: https://en.wikipedia.org/wiki/Interval_scheduling; the activity-selection formulation is at https://en.wikipedia.org/wiki/Activity_selection_problem).

**Applications.**
- **LC 435 Non-overlapping Intervals**: minimum removals = `n - max_non_overlap`. Touching intervals are allowed.
- **LC 452 Minimum Number of Arrows to Burst Balloons**: sort by end; if the balloon starts after the last arrow position, shoot at its end. One arrow at `x` bursts every balloon containing `x`. The condition is `start > last_arrow`, not `>=`, because a balloon ending at `x` and one starting at `x` are both hit by the arrow at `x` (LeetCode 452: https://leetcode.com/problems/minimum-number-of-arrows-to-burst-balloons/).
- **LC 1288 Remove Covered Intervals**: sort by start ascending, end descending; keep an interval if its end exceeds the largest end seen. Equal starts are ordered long-first so the short nested one is correctly discarded (AlgoMap: https://algomap.io/question-bank/remove-covered-intervals).
- **Weighted interval scheduling**: pick a maximum-weight disjoint subset with DP: sort by end, `p[j]` = last interval ending before `j` starts (binary search), `M[j] = max(M[j-1], w[j] + M[p[j]])`. `O(n log n)`. LC 1235 (Maximum Profit in Job Scheduling) is this problem.

**The contrast to remember:**

| question | sort by | scan test |
|---|---|---|
| union / merge | start | `s <= last_end` → extend |
| max selection | end | `s >= last_end` → keep |
| max concurrency | events | `+1` start, `-1` end, tie by semantics |

## 9. Other interval patterns worth knowing

- **Car pooling (LC 1094).** Difference array over stops: at each stop passengers leave before new ones board. In the difference array that is `d[from] += n; d[to] -= n` and a prefix sum, because the drop-off at `to` is applied before the pickup at the same coordinate when iterating the array (LeetCode 1094: https://leetcode.com/problems/car-pooling/; AlgoMap: https://algomap.io/question-bank/car-pooling).
- **My Calendar I (LC 729).** Keep booked half-open intervals sorted by start. A new booking is free iff it does not overlap its predecessor or successor. A Python list insert is `O(n)`; a balanced tree or `SortedList` is `O(log n)` (Python `bisect`: https://docs.python.org/3/library/bisect.html).
- **My Calendar II (LC 731).** A sweep counter over all bookings: `+1` at start, `-1` at end, and reject a booking if any point reaches 3. `O(n^2)` worst case, fine for the 1000-call limit. A `defaultdict` plus sorted keys is enough.
- **My Calendar III (LC 732).** Same counter but return the maximum after each booking; a difference map plus a segment tree handles large coordinates.
- **Employee Free Time (LC 759).** Merge every employee's busy intervals into one union, then take the gaps.
- **Partition labels (LC 763).** Record the last index of each character; sweep with `far = max(far, last[c])`; cut when the current index reaches `far` (LeetCode 763: https://leetcode.com/problems/partition-labels/).
- **Minimum interval to include each query (LC 1851).** Sort queries. Add intervals whose left end is at most the query to a min-heap keyed by `(size, right)`; pop intervals whose right end is less than the query. Each interval enters and leaves once: `O((n + q) log n)` (LeetCode 1851: https://leetcode.com/problems/minimum-interval-to-include-each-query/).
- **Meeting scheduler (LC 1229).** Intersection with a minimum duration: `lo = max(starts)`, `hi = min(ends)`; if `hi - lo >= duration`, done; otherwise advance the pointer whose interval ends first.
- **Interval tree.** A dynamic structure (usually an augmented BST storing max end in each subtree) for "which intervals contain this point?" when intervals arrive over time (GfG: https://www.geeksforgeeks.org/interval-tree/).

## 10. Edge cases checklist

- Empty input, and a single interval.
- Nested intervals (`[1,10]`, `[2,3]`) — the `max` in merge, the `max` in insert.
- Duplicate intervals.
- Touching endpoints — decide the convention, then use it everywhere.
- Unsorted input — sort once at the top, never inside the loop.
- Negative coordinates (LC 435 allows them).
- Degenerate `[x, x]` and single-point intersections `[5,5]`.
- New interval before all, after all, or swallowing all.
- Event ties at the same coordinate.
- Mutating the caller's list, or returning rows that alias the input.
- `end + 1` for closed difference arrays: fine in Python, can overflow in fixed-width languages at `INT_MAX`.
- Stale heap entries (remove them lazily when they reach the top).

## 11. Complexity table

| problem | key idea | time | space | endpoint convention |
|---|---|---|---|---|
| LC 56 merge | sort by start, extend | `O(n log n)` | `O(n)` | touching merges |
| LC 57 insert | three phases | `O(n)` | `O(n)` | touching merges |
| LC 986 intersect | two pointers | `O(n + m)` | `O(k)` | closed |
| LC 252 attend all | sort, neighbour check | `O(n log n)` | `O(1)` | half-open |
| LC 253 rooms | heap or sweep | `O(n log n)` | `O(n)` | half-open |
| LC 435 removals | sort by end, greedy | `O(n log n)` | `O(1)` | touching is fine |
| LC 452 arrows | sort by end, greedy | `O(n log n)` | `O(1)` | closed |
| LC 1288 covered | sort start asc, end desc | `O(n log n)` | `O(1)` | half-open in statement |
| LC 1094 pooling | difference array | `O(n + C)` | `O(C)` or `O(n)` | drop before pickup |
| LC 2402 rooms III | two heaps | `O(n log n)` | `O(n)` | half-open |
| LC 2406 groups | sweep, starts first | `O(n log n)` | `O(n)` | inclusive |
| LC 1851 queries | sweep + heap | `O((n+q) log n)` | `O(n)` | closed |

## 12. Practice ladder

1. **Core five:** 252, 56, 57, 986, 253.
2. **Greedy by end:** 435, 452.
3. **Variants:** 1288, 1094, 729.
4. **Harder:** 731, 759, 763, 2402, 2406, 1851.

When a new interval problem appears, ask in order: (1) what is the endpoint convention? (2) is the input sorted? (3) is the question union, intersection, concurrency, or selection? (4) which sort key makes the invariant local? That usually names the algorithm in under a minute.

## Sources

- LeetCode problem statements and editorials: 56, 57, 729, 731, 763, 986, 1094, 1288, 1851, 2402, 2406, 435, 452 (https://leetcode.com/problems/<slug>/).
- AlgoMap question bank: merge-intervals, insert-interval, meeting-rooms, meeting-rooms-ii, interval-list-intersections, non-overlapping-intervals, minimum-number-of-arrows-to-burst-balloons, remove-covered-intervals, car-pooling (https://algomap.io/question-bank/<slug>).
- GeeksforGeeks: Merging Intervals (https://www.geeksforgeeks.org/merging-intervals/), Minimum Platforms (https://www.geeksforgeeks.org/minimum-number-platforms-required-railwaybus-station/), Interval Tree (https://www.geeksforgeeks.org/interval-tree/).
- Wikipedia: Sweep line algorithm, Interval scheduling, Activity selection problem, Interval graph, Perfect graph, Helly's theorem, Interval (mathematics), Bentley–Ottmann algorithm.
- CP-Algorithms: line segment intersection (https://cp-algorithms.com/geometry/intersecting_segments.html).
- Python docs: heapq (https://docs.python.org/3/library/heapq.html), bisect (https://docs.python.org/3/library/bisect.html).

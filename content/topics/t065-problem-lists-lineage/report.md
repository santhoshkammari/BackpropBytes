# 065 — Problem lists (lineage)

**Part:** Data Structures & Algorithms (Coding Interviews) > Interview Patterns & Practice > Problem lists (lineage)
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The interview-prep **problem lists**: curated sets of LeetCode-style questions people grind before interviews. The famous ones form a lineage, not a set of rivals:

**Blind 75** (Yangshun Tay) → **Grind 75** (same author, personalized) → **NeetCode 150** → **NeetCode 250**.

Around that lineage grew a second one: **pattern taxonomies** (the 14-patterns article, Sean Prashad's LeetCode Patterns), which is the unit NeetCode's 18 groups encode. The question this topic answers: what does each list actually contain, how do they relate, and which one should you practice?

## The single core idea

Every list is the same curriculum at a different **resolution**: a small core you must know cold, a balanced middle that fills the gaps, and a broad superset for coverage. What changes between them is not the problems but the **buckets**: Blind 75 is grouped by data structure, while Grind 75 and NeetCode group by pattern.

## The single fact

**The lists nest: Blind 75 ⊂ NeetCode 150 ⊂ NeetCode 250.**

- All 75 Blind 75 problems appear in NeetCode 150 (75/75), so NeetCode 150 = Blind 75 + 75 more.
- All 150 NeetCode 150 problems appear in NeetCode 250 (150/150).
- Checked against the problem flags in NeetCode's own site data (https://neetcode.io/practice), not from memory.

That is why the lists are a lineage: each one keeps the previous one and grows it.

<figure class="dg">
<svg viewBox="0 0 480 366" role="img" aria-label="Chain of problem lists: Blind 75, grouped by data structure; Grind 75, 75 core problems picked from 169 candidates and tagged by pattern; NeetCode 150, which keeps all 75 and adds 75 more in 18 pattern groups; NeetCode 250, the same 18 groups with 100 more problems.">
<path class="gr" d="M70,45 V321"/>
<rect class="bxa" x="90" y="20" width="330" height="50" rx="6"/>
<circle class="fa" cx="70" cy="45" r="4"/>
<text class="h" x="110" y="42">Blind 75</text>
<text class="s m" x="110" y="61">75 problems, grouped by data structure</text>
<rect class="bx" x="90" y="112" width="330" height="50" rx="6"/>
<circle class="fa" cx="70" cy="137" r="4"/>
<text class="h" x="110" y="134">Grind 75</text>
<text class="s m" x="110" y="153">75 core of 169 candidates, by pattern</text>
<rect class="bx" x="90" y="204" width="330" height="50" rx="6"/>
<circle class="fa" cx="70" cy="229" r="4"/>
<text class="h" x="110" y="226">NeetCode 150</text>
<text class="s m" x="110" y="245">all 75 kept, plus 75 more, in 18 groups</text>
<rect class="bx" x="90" y="296" width="330" height="50" rx="6"/>
<circle class="fa" cx="70" cy="321" r="4"/>
<text class="h" x="110" y="318">NeetCode 250</text>
<text class="s m" x="110" y="337">the same 18 groups, 100 more problems</text>
</svg>
<figcaption>Each list keeps the previous one and grows: Blind 75 is grouped by data structure, the later lists by pattern.</figcaption>
</figure>

## The lineage, list by list

### Blind 75

Yangshun Tay, an ex-Meta staff engineer, posted "New Year Gift - Curated List of Top 75 LeetCode Questions" on Blind, the anonymous tech-industry forum. (Original post: https://www.teamblind.com/post/New-Year-Gift---Curated-List-of-Top-75-LeetCode-Questions-to-Save-Your-Time-OaM1orEU; it is no longer readable without an account, so the description here comes from the author's own Grind 75 about page: https://www.techinterviewhandbook.org/grind75/about.)

- **75 problems**, fixed forever. The author calls it "static, non-personalized" with "no priority": every problem has the same weight and there is no time budget (about page).
- **Grouped by data structure.** The commonly reproduced checklist (for example https://github.com/jaimin-bariya/blind-75-leetcode) has nine headings: Array, Binary, Dynamic Programming, Graph, Interval, Linked List, Matrix, String, Tree.
- **Six are LeetCode Premium** in that checklist: Encode and Decode Strings, Alien Dictionary, Graph Valid Tree, Number of Connected Components in an Undirected Graph, Meeting Rooms, Meeting Rooms II.

### Grind 75

The author's own "Blind 75 2.0", on the Tech Interview Handbook (https://www.techinterviewhandbook.org/grind75/about).

- A pool of **169 questions**; **75** of them are shown as the core list.
- **Personalizable**: you set hours per week, difficulty and topics, and it recomputes your list and schedule. Blind 75 cannot do that.
- **Built from** Blind 75, Sean Prashad's LeetCode Patterns, questions from *Elements of Programming Interviews* and "a few other resources related to coding interview patterns", then ranked by popularity, frequency, companies, likes and topics (FAQ: https://www.techinterviewhandbook.org/grind75/faq).
- **Tagged by pattern**, then ranked inside each pattern. Easy questions come first because they teach the pattern; harder ones come later.
- The companion study plan (https://www.techinterviewhandbook.org/coding-interview-study-plan/) turns it into a 3-month schedule at about 11 hours a week.

### NeetCode 150 and NeetCode 250

NeetCode's practice lists on https://neetcode.io/practice, grouped into **18 patterns** and arranged as the roadmap on https://neetcode.io/roadmap.

- **NeetCode 150**: 150 problems, every Blind 75 problem included.
- **NeetCode 250**: 250 problems, every NeetCode 150 problem included.
- Solutions live at https://github.com/neetcode-gh/leetcode.
- The 18 groups, in the site's own order: Arrays & Hashing, Two Pointers, Sliding Window, Binary Search, Linked List, Stack, Trees, Tries, Backtracking, Heap / Priority Queue, Graphs, Advanced Graphs, 1-D Dynamic Programming, 2-D Dynamic Programming, Greedy, Intervals, Bit Manipulation, Math & Geometry.

## The pattern taxonomies

### 14 patterns (2019)

Fahim ul Haq, co-founder of Educative, published "14 Patterns to Ace Any Coding Interview Question" (HackerNoon, 2019-05-29: https://hackernoon.com/14-patterns-to-ace-any-coding-interview-question-c5bb3357f6ed). The 14:

Sliding Window · Two Pointers · Fast & Slow Pointers · Merge Intervals · Cyclic Sort · In-place Reversal of a Linked List · Tree BFS · Tree DFS · Two Heaps · Subsets · Modified Binary Search · Top K Elements · K-way Merge · Topological Sort.

This is the "pattern-first" idea: learn 14 reusable shapes instead of 75 individual problems.

### Sean Prashad's LeetCode Patterns

A pattern-tagged problem tracker (https://github.com/seanprashad/leetcode-patterns), inspired by Grokking the Coding Interview, Blind 75 and the 14-patterns article. Its `questions.json` tags each problem with patterns such as Array, Hash Table, Two Pointers, Binary Search, Dynamic Programming. Grind 75 was built partly from it.

### NeetCode's 18 groups

NeetCode's groups are the same idea at a finer grain, and they are what the 150 and 250 lists are organized by. Where the 14 patterns are generic shapes ("Tree BFS"), NeetCode's groups are data-structure-and-shape hybrids ("Trees", "Advanced Graphs", "1-D Dynamic Programming").

## Same 75 problems, re-bucketed

Blind 75 spans **all 18** NeetCode groups, but very unevenly.

<figure class="dg">
<svg viewBox="0 0 480 366" role="img" aria-label="For each of the 18 NeetCode groups, a bar shows how many problems NeetCode 150 has; the green part is how many of those are in Blind 75. Blind 75 has problems in every group but only one each in Stack, Heap and Advanced Graphs, while Trees has 11 of 15 and 1-D DP 10 of 12.">
<rect class="fo" x="140" y="8" width="18" height="7"/>
<text class="s" x="163" y="15">Blind 75</text>
<rect class="fa" x="240" y="8" width="18" height="7"/>
<text class="s" x="263" y="15">added by NeetCode 150</text>
<text class="s" x="10" y="48">Arrays &amp; Hashing</text>
<rect class="fo" x="140" y="40" width="96" height="7"/>
<rect class="fa" x="236" y="40" width="12" height="7"/>
<text class="s mono m" x="390" y="48" text-anchor="end">8 / 9</text>
<text class="s" x="10" y="66">Two Pointers</text>
<rect class="fo" x="140" y="58" width="36" height="7"/>
<rect class="fa" x="176" y="58" width="24" height="7"/>
<text class="s mono m" x="390" y="66" text-anchor="end">3 / 5</text>
<text class="s" x="10" y="84">Sliding Window</text>
<rect class="fo" x="140" y="76" width="48" height="7"/>
<rect class="fa" x="188" y="76" width="24" height="7"/>
<text class="s mono m" x="390" y="84" text-anchor="end">4 / 6</text>
<text class="s" x="10" y="102">Binary Search</text>
<rect class="fo" x="140" y="94" width="24" height="7"/>
<rect class="fa" x="164" y="94" width="60" height="7"/>
<text class="s mono m" x="390" y="102" text-anchor="end">2 / 7</text>
<text class="s" x="10" y="120">Linked List</text>
<rect class="fo" x="140" y="112" width="72" height="7"/>
<rect class="fa" x="212" y="112" width="60" height="7"/>
<text class="s mono m" x="390" y="120" text-anchor="end">6 / 11</text>
<text class="s" x="10" y="138">Stack</text>
<rect class="fo" x="140" y="130" width="12" height="7"/>
<rect class="fa" x="152" y="130" width="60" height="7"/>
<text class="s mono m" x="390" y="138" text-anchor="end">1 / 6</text>
<text class="s" x="10" y="156">Trees</text>
<rect class="fo" x="140" y="148" width="132" height="7"/>
<rect class="fa" x="272" y="148" width="48" height="7"/>
<text class="s mono m" x="390" y="156" text-anchor="end">11 / 15</text>
<text class="s" x="10" y="174">Tries</text>
<rect class="fo" x="140" y="166" width="36" height="7"/>
<rect class="fa" x="176" y="166" width="0" height="7"/>
<text class="s mono m" x="390" y="174" text-anchor="end">3 / 3</text>
<text class="s" x="10" y="192">Backtracking</text>
<rect class="fo" x="140" y="184" width="24" height="7"/>
<rect class="fa" x="164" y="184" width="96" height="7"/>
<text class="s mono m" x="390" y="192" text-anchor="end">2 / 10</text>
<text class="s" x="10" y="210">Heap / PQ</text>
<rect class="fo" x="140" y="202" width="12" height="7"/>
<rect class="fa" x="152" y="202" width="72" height="7"/>
<text class="s mono m" x="390" y="210" text-anchor="end">1 / 7</text>
<text class="s" x="10" y="228">Graphs</text>
<rect class="fo" x="140" y="220" width="72" height="7"/>
<rect class="fa" x="212" y="220" width="84" height="7"/>
<text class="s mono m" x="390" y="228" text-anchor="end">6 / 13</text>
<text class="s" x="10" y="246">Adv. Graphs</text>
<rect class="fo" x="140" y="238" width="12" height="7"/>
<rect class="fa" x="152" y="238" width="60" height="7"/>
<text class="s mono m" x="390" y="246" text-anchor="end">1 / 6</text>
<text class="s" x="10" y="264">1-D DP</text>
<rect class="fo" x="140" y="256" width="120" height="7"/>
<rect class="fa" x="260" y="256" width="24" height="7"/>
<text class="s mono m" x="390" y="264" text-anchor="end">10 / 12</text>
<text class="s" x="10" y="282">2-D DP</text>
<rect class="fo" x="140" y="274" width="24" height="7"/>
<rect class="fa" x="164" y="274" width="108" height="7"/>
<text class="s mono m" x="390" y="282" text-anchor="end">2 / 11</text>
<text class="s" x="10" y="300">Greedy</text>
<rect class="fo" x="140" y="292" width="24" height="7"/>
<rect class="fa" x="164" y="292" width="72" height="7"/>
<text class="s mono m" x="390" y="300" text-anchor="end">2 / 8</text>
<text class="s" x="10" y="318">Intervals</text>
<rect class="fo" x="140" y="310" width="60" height="7"/>
<rect class="fa" x="200" y="310" width="12" height="7"/>
<text class="s mono m" x="390" y="318" text-anchor="end">5 / 6</text>
<text class="s" x="10" y="336">Bit Manipulation</text>
<rect class="fo" x="140" y="328" width="60" height="7"/>
<rect class="fa" x="200" y="328" width="24" height="7"/>
<text class="s mono m" x="390" y="336" text-anchor="end">5 / 7</text>
<text class="s" x="10" y="354">Math &amp; Geometry</text>
<rect class="fo" x="140" y="346" width="36" height="7"/>
<rect class="fa" x="176" y="346" width="60" height="7"/>
<text class="s mono m" x="390" y="354" text-anchor="end">3 / 8</text>
</svg>
<figcaption>Green is what Blind 75 already covers inside each NeetCode group; blue is what NeetCode 150 adds. Blind 75 touches every group but leaves Stack, Heap and Advanced Graphs at one problem.</figcaption>
</figure>

Counts by group (NeetCode's own data; totals 75, 150 and 250):

| Group | Blind 75 | NeetCode 150 | NeetCode 250 |
|---|---:|---:|---:|
| Arrays & Hashing | 8 | 9 | 22 |
| Two Pointers | 3 | 5 | 13 |
| Sliding Window | 4 | 6 | 9 |
| Binary Search | 2 | 7 | 14 |
| Linked List | 6 | 11 | 14 |
| Stack | 1 | 6 | 14 |
| Trees | 11 | 15 | 23 |
| Tries | 3 | 3 | 4 |
| Backtracking | 2 | 10 | 17 |
| Heap / Priority Queue | 1 | 7 | 12 |
| Graphs | 6 | 13 | 21 |
| Advanced Graphs | 1 | 6 | 10 |
| 1-D Dynamic Programming | 10 | 12 | 17 |
| 2-D Dynamic Programming | 2 | 11 | 16 |
| Greedy | 2 | 8 | 14 |
| Intervals | 5 | 6 | 7 |
| Math & Geometry | 3 | 8 | 13 |
| Bit Manipulation | 5 | 7 | 10 |
| **Total** | **75** | **150** | **250** |

Reading it:

- **Blind 75 is top-heavy.** Trees (11), 1-D DP (10) and Arrays & Hashing (8) hold 29 of the 75 problems, while Stack, Heap / Priority Queue and Advanced Graphs hold **one each**.
- **NeetCode 150 rebalances.** The biggest additions are 2-D DP (+9), Backtracking (+8), Graphs (+7), Heap (+6) and Greedy (+6); Stack, Binary Search, Linked List, Advanced Graphs and Math & Geometry each gain 5.
- **Tries is the one group that does not grow** from Blind 75 to NeetCode 150 (3 and 3). NeetCode 250 adds a fourth.
- **NeetCode 250 mostly deepens the same groups.** The largest groups become Trees (23), Arrays & Hashing (22) and Graphs (21).

## Difficulty mix

| List | Easy | Medium | Hard | Total |
|---|---:|---:|---:|---:|
| Blind 75 | 19 | 49 | 7 | 75 |
| NeetCode 150 | 28 | 101 | 21 | 150 |
| NeetCode 250 | 60 | 155 | 35 | 250 |

The share of Hards goes from 9% (Blind 75) to 14% (NeetCode 150) and stays at 14% (NeetCode 250). Easy is 25%, 19% and 24%. NeetCode 150 is the most Medium-heavy version (67%): it is the list that fills in the missing pattern reps rather than adding Easy warm-ups or Hards.

## The roadmap is a graph, not a list

NeetCode's roadmap page is not a flat list of 18 groups: each group lists its prerequisites. The edges, read from the site's data (https://neetcode.io/roadmap):

```
Arrays & Hashing -> Two Pointers, Stack
Two Pointers     -> Binary Search, Sliding Window, Linked List
Linked List      -> Trees
Binary Search    -> Trees
Trees            -> Tries, Heap / Priority Queue, Backtracking
Backtracking     -> Graphs, 1-D Dynamic Programming
Heap / PQ        -> Intervals, Greedy, Advanced Graphs
Graphs           -> Advanced Graphs, 2-D Dynamic Programming
1-D DP           -> 2-D Dynamic Programming, Bit Manipulation
2-D DP           -> Math & Geometry
Bit Manipulation -> Math & Geometry
```

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="The 18 NeetCode roadmap groups laid out by prerequisite depth, from Arrays and Hashing at level 0 to Math and Geometry at level 7. Each level holds the groups whose longest prerequisite chain has that length, so groups on the same level can be practised in any order.">
<path class="gr" d="M36,45 V269"/>
<text class="s mono m" x="26" y="49" text-anchor="end">0</text>
<circle class="fm" cx="36" cy="45" r="3"/>
<rect class="bx" x="50" y="34" width="129" height="22" rx="5"/>
<text class="s" x="114.5" y="49" text-anchor="middle">Arrays &amp; Hashing</text>
<text class="s mono m" x="26" y="81" text-anchor="end">1</text>
<circle class="fm" cx="36" cy="77" r="3"/>
<rect class="bx" x="50" y="66" width="100" height="22" rx="5"/>
<text class="s" x="100" y="81" text-anchor="middle">Two Pointers</text>
<rect class="bx" x="158" y="66" width="50" height="22" rx="5"/>
<text class="s" x="183" y="81" text-anchor="middle">Stack</text>
<text class="s mono m" x="26" y="113" text-anchor="end">2</text>
<circle class="fm" cx="36" cy="109" r="3"/>
<rect class="bx" x="50" y="98" width="108" height="22" rx="5"/>
<text class="s" x="104" y="113" text-anchor="middle">Binary Search</text>
<rect class="bx" x="166" y="98" width="115" height="22" rx="5"/>
<text class="s" x="223.5" y="113" text-anchor="middle">Sliding Window</text>
<rect class="bx" x="289" y="98" width="93" height="22" rx="5"/>
<text class="s" x="335.5" y="113" text-anchor="middle">Linked List</text>
<text class="s mono m" x="26" y="145" text-anchor="end">3</text>
<circle class="fm" cx="36" cy="141" r="3"/>
<rect class="bx" x="50" y="130" width="50" height="22" rx="5"/>
<text class="s" x="75" y="145" text-anchor="middle">Trees</text>
<text class="s mono m" x="26" y="177" text-anchor="end">4</text>
<circle class="fm" cx="36" cy="173" r="3"/>
<rect class="bx" x="50" y="162" width="50" height="22" rx="5"/>
<text class="s" x="75" y="177" text-anchor="middle">Tries</text>
<rect class="bx" x="108" y="162" width="165" height="22" rx="5"/>
<text class="s" x="190.5" y="177" text-anchor="middle">Heap / Priority Queue</text>
<rect class="bx" x="281" y="162" width="100" height="22" rx="5"/>
<text class="s" x="331" y="177" text-anchor="middle">Backtracking</text>
<text class="s mono m" x="26" y="209" text-anchor="end">5</text>
<circle class="fm" cx="36" cy="205" r="3"/>
<rect class="bx" x="50" y="194" width="57" height="22" rx="5"/>
<text class="s" x="78.5" y="209" text-anchor="middle">Graphs</text>
<rect class="bx" x="115" y="194" width="57" height="22" rx="5"/>
<text class="s" x="143.5" y="209" text-anchor="middle">1-D DP</text>
<rect class="bx" x="180" y="194" width="79" height="22" rx="5"/>
<text class="s" x="219.5" y="209" text-anchor="middle">Intervals</text>
<rect class="bx" x="267" y="194" width="57" height="22" rx="5"/>
<text class="s" x="295.5" y="209" text-anchor="middle">Greedy</text>
<text class="s mono m" x="26" y="241" text-anchor="end">6</text>
<circle class="fm" cx="36" cy="237" r="3"/>
<rect class="bx" x="50" y="226" width="122" height="22" rx="5"/>
<text class="s" x="111" y="241" text-anchor="middle">Advanced Graphs</text>
<rect class="bx" x="180" y="226" width="57" height="22" rx="5"/>
<text class="s" x="208.5" y="241" text-anchor="middle">2-D DP</text>
<rect class="bx" x="245" y="226" width="129" height="22" rx="5"/>
<text class="s" x="309.5" y="241" text-anchor="middle">Bit Manipulation</text>
<text class="s mono m" x="26" y="273" text-anchor="end">7</text>
<circle class="fm" cx="36" cy="269" r="3"/>
<rect class="bx" x="50" y="258" width="122" height="22" rx="5"/>
<text class="s" x="111" y="273" text-anchor="middle">Math &amp; Geometry</text>
</svg>
<figcaption>Prerequisite depth in the NeetCode roadmap: a group sits one level below its deepest parent, so a row can be done in any order, but not before the rows above it.</figcaption>
</figure>

- **Trees is the hub**: it unlocks three groups and needs two.
- **Advanced Graphs needs two different things** (Heap and Graphs), and so do 2-D DP (Graphs and 1-D DP) and Math & Geometry (2-D DP and Bit Manipulation).
- **Math & Geometry is the last group**: it needs the most chains behind it.
- Groups on the same level can be done in any order; a group cannot be done before its parents. That is what "prerequisite" means here.

## How to practice with this

1. **Start with Blind 75, ordered by the roadmap.** It is the smallest set that touches all 18 groups.
2. **Fix its blind spots first**: Stack, Heap and Advanced Graphs have one problem each. Add NeetCode 150 problems there early; that is where the list is thin.
3. **If you have a fixed number of hours**, use Grind 75: it reshuffles for your time budget and prefers Easy questions first.
4. **Use NeetCode 150 as the default full list**, and NeetCode 250 only when you have weeks, not days.
5. **Track by pattern, not by problem count.** "I did 40 problems" says less than "I did 3 per pattern".

## Code: measure a list's coverage

The whole idea in one function: count by pattern, then compare lists with `Counter`.

```python
from collections import Counter

blind = Counter({"Trees": 11, "Stack": 1, "Heap": 1, "Graphs": 6})
nc150 = Counter({"Trees": 15, "Stack": 6, "Heap": 7, "Graphs": 13})

thin = [p for p, n in blind.items() if n < 3]  # barely covered
print(thin)                                    # ['Stack', 'Heap']
print(sorted((nc150 - blind).items()))          # [('Graphs', 7), ('Heap', 6), ('Stack', 5), ('Trees', 4)]
```

`Counter` subtraction keeps only positive differences, so `nc150 - blind` is exactly "what the bigger list adds".

## What is still missing

- **The original Blind 75 post is not readable** without a Blind account. The grouping and the premium marks come from community reproductions, not from the original page.
- **No official dates** for NeetCode 150 or 250; the site does not state when each list appeared, so the lineage here is by content, not by year.
- **Grind 75's 169-problem pool** is rendered by JavaScript; I read its documented rules (about and FAQ pages), not the full ranked list.
- **Counts drift.** The numbers here are as of the NeetCode site data read in December 2026. NeetCode adds problems over time, so the 75/150 nesting should be re-checked rather than assumed.
- **Group names change.** Older NeetCode pages say "Heap and Priority Queue" where the current data says "Heap / Priority Queue".

## Next targets

- Topic 66, Recognition & execution: how to recognize which pattern a new problem is.
- Topic 67, ML-flavored coding: the same patterns applied to ML interview questions.

## Sources

- Blind 75 original post: https://www.teamblind.com/post/New-Year-Gift---Curated-List-of-Top-75-LeetCode-Questions-to-Save-Your-Time-OaM1orEU
- Grind 75 about: https://www.techinterviewhandbook.org/grind75/about
- Grind 75 FAQ: https://www.techinterviewhandbook.org/grind75/faq
- Study plan: https://www.techinterviewhandbook.org/coding-interview-study-plan/
- NeetCode practice: https://neetcode.io/practice
- NeetCode roadmap: https://neetcode.io/roadmap
- NeetCode solutions: https://github.com/neetcode-gh/leetcode
- 14 patterns: https://hackernoon.com/14-patterns-to-ace-any-coding-interview-question-c5bb3357f6ed
- Sean Prashad's patterns: https://github.com/seanprashad/leetcode-patterns
- Blind 75 checklist reproduction: https://github.com/jaimin-bariya/blind-75-leetcode

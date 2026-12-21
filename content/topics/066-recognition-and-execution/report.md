# 66 — Recognition & execution

**Part:** Data Structures & Algorithms (Coding Interviews)
**Section:** Interview Patterns & Practice
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Everything before this topic taught a tool: an array cost, a hash map, a window, a stack. This topic is the layer above the tools — the thing that decides *which* tool a problem is asking for, and then gets a working answer out of you inside the clock. It has six faces:

1. **Pattern recognition** — reading a problem and naming the family it belongs to.
2. **Data-structure choice** — turning "I need to do X repeatedly" into a concrete container.
3. **Communication and edge cases** — making your reasoning visible and your code hard to break.
4. **Time management** — spending the round's minutes where they buy the most.
5. **Mock-interview strategy** — rehearsing the whole performance, not just the problem.
6. **The AI-assisted coding round** — the new format (Meta, October 2025) where an assistant is in the room and the job is directing and verifying it.

The through-line: an interview is not a knowledge test with a conversation attached. The conversation *is* the test. Every source below says some version of the same thing.

### 1. The pattern-recognition cheat sheet

A coding interview draws from a small set of recurring shapes. Fahim ul Haq's HackerNoon article "14 Patterns to Ace Any Coding Interview Question" (he is ex-Microsoft, ex-Facebook) is one of the canonical lists:

1. Sliding window
2. Two pointers
3. Fast and slow pointers
4. Merge intervals
5. Cyclic sort
6. In-place reversal of a linked list
7. Tree breadth-first search
8. Tree depth-first search
9. Two heaps
10. Subsets
11. Modified binary search
12. Top K elements
13. K-way merge
14. Topological sort

The point of the list is not to memorize 14 names. It is that each name comes with a **trigger** and a **precondition**:

| Surface signal | Candidate family | Precondition to check |
|---|---|---|
| Contiguous subarray / substring, "longest", "at most k" | Sliding window | Window property must be maintainable as the ends move |
| Sorted array, pair/triplet sums, in-place partition | Two pointers | Order is given, or can be produced cheaply |
| Linked list cycle, middle node | Fast and slow pointers | Structure is a sequence of nodes |
| Overlapping ranges, meeting rooms | Merge intervals | Intervals can be sorted by start |
| Missing/duplicate numbers in 1..n | Cyclic sort | Values live in a known dense range |
| "Top k", "k closest", "k most frequent" | Heap (bounded) | You only need the k best, not full order |
| "All combinations", "all paths" | Backtracking / subsets | The search space is small enough (n ≤ 20-ish) |
| Shortest path, unweighted | BFS | Every edge costs the same |
| Dependency order | Topological sort | Graph is a DAG |
| Monotone predicate, "first true" | Binary search on the answer | The predicate flips once |

Two more lookup tables do the same job from different angles: AlgoMonster's keyword-to-algorithm page maps problem words ("sorted", "top k", "subtree", "shortest path") to techniques, and Sean Prashad's LeetCode Patterns heuristics is a condition table. Two of its rows, verbatim:

- "If input array is sorted | Binary search, Two pointers"
- "If need `O(1)` lookup | Hash table, Hash set"

The third filter is the **constraint budget**. The input size tells you which complexity class is even allowed: n ≤ 10 leaves room for n!, n ≤ 20 for 2^n, n ≤ 500 for O(n³), n ≤ 5,000 for O(n²), n ≈ 10⁵–10⁶ for O(n log n) or O(n), and 10⁸ for O(n) only if the constant is tiny. The Big-O Cheat Sheet's complexity chart is the reference for how violently those curves separate: at n = 1,000, an O(n²) algorithm does a million operations where O(n log n) does about ten thousand.

Recognition is a hypothesis, not a lookup. After a pattern fires, **falsify it**: take the smallest counterexample you can imagine. Sliding window dies if shrinking the left end can break the property you cannot restore. Binary search dies if the predicate is not monotone. Greedy dies on the first counterexample you cannot argue away. Naming the pattern and then checking its precondition is the whole skill; naming it and coding immediately is how people force a heap into a two-pointer problem.

### 2. Choosing the right data structure

The rule is one line: **find the operation you repeat, and make that one cheap.** A loop that scans a list is O(n) per iteration; the same loop over a set is O(1) average. The structure is chosen by the bottleneck, not by taste.

The Python docs' page on the time complexity of built-in types is the honest reference for the language you will actually interview in. Its own summary of list costs:

> "The largest costs come from growing beyond the current allocation size (because everything must move), or from inserting or deleting somewhere near the beginning (because everything after that must move). If you need to add or remove at both ends, consider using a `collections.deque` instead."

The load-bearing rows:

| Operation | Cost | Consequence |
|---|---|---|
| `l.append(x)` | O(1) amortized | Grow at the end, not the front |
| `l.insert(k, x)`, `l.pop(k)` | O(n − k) | Front insert/pop is O(n): use `deque` |
| `x in l` | O(n) | Membership in a list is a scan |
| `x in s` (set), `d[key]` (dict) | O(1) average | Pay O(n) memory for O(1) lookup |
| `l.sort()` | O(n log n) worst, O(n) on sorted input | Sorting is often the cheapest preprocessing |
| `d[key] = v`, `del d[key]` | O(1) average | But worst case O(n) if every key collides |

The dict/set caveat matters: the docs state the times are average-case, assuming a robust hash function. That is why "hash map = O(1)" is a claim about typical keys, not a theorem.

The Big-O Cheat Sheet's common-operations table says the same thing across languages: hash tables give average O(1) insert/delete/search, balanced BSTs give O(log n), arrays give O(n) search but O(1) index, and heaps give O(log n) push/pop with O(1) peek.

A working mapping from repeated operation to structure:

| You keep doing this | Use | Because |
|---|---|---|
| Look up by value/key | `dict`, `set` | O(1) average |
| Need min or max again and again | `heapq` | O(log n) push/pop, O(1) peek |
| Push and pop at both ends | `collections.deque` | O(1) at both ends |
| Keep a sequence sorted while inserting | `bisect.insort` on a list | O(log n) search, O(n) insert |
| Next greater / smaller element | Monotonic stack | Each element pushed and popped once |
| Prefix/range sums, static | Prefix-sum array | O(1) per range after O(n) build |
| Dynamic prefix sums | Fenwick tree / segment tree | O(log n) update and query |
| Merge groups, connectivity | Union-find | Near O(1) amortized |
| Prefix matching, autocomplete | Trie | O(len) per word |
| Top k of a stream | Bounded heap | O(n log k), O(k) memory |
| LRU / recent-first | `OrderedDict` or dict + list | Move-to-end in O(1) |

Two disciplines make this an interview answer rather than a table:

1. **Say the reason, not the label.** "I need constant-time lookups by value, so a hash map" is an answer; "hash maps are fast" is not.
2. **Say the trade.** A hash map buys O(1) lookups with O(n) memory. A heap buys cheap minimums with a loss of full order. A sorted list buys cheap range queries with an expensive insert. Interviews are mostly about which cost you chose to pay.

### 3. Communicating code and edge cases

George Pólya's *How to Solve It* gives the oldest and still best script:

1. **Understand the problem** — restate it, name the unknowns, the data, the condition.
2. **Devise a plan** — find a connection between the data and the unknown; consider related problems; work backwards; specialize; generalize.
3. **Carry out the plan** — check each step as you do it.
4. **Look back** — check the result, check the argument, ask whether the method generalizes.

An interview round is those four steps, out loud, with a clock:

- **Understand:** restate the input/output in your own words; ask about size, value range, duplicates, empty input, sortedness. Confirm with the interviewer.
- **Plan:** name the brute force, its cost, the repeated work, the fix, the new cost and the trade-off. Write the plan as 3–5 comments or plain steps.
- **Carry out:** code from the plan, naming variables after meaning, not type. Keep the code small enough that you can still hold it.
- **Look back:** dry-run the given example, then a tiny edge case, then a nasty one. State the final complexity. Mention what you would do with more time.

Edge cases are a checklist by shape, not inspiration:

- **Sequences:** empty, one element, two elements, all equal, sorted, reverse-sorted, duplicates, negatives, zeros, max/min values, overflow.
- **Strings:** empty, one char, spaces, unicode, repeated chars.
- **Linked lists:** empty, one node, two nodes, cycle, cycle at head.
- **Trees:** null, single node, left-skewed, right-skewed, duplicate values.
- **Graphs:** disconnected, self-loop, parallel edges, cycle.
- **Grids:** 1×1, 1×n, all walls, no path.
- **Numbers:** 0, 1, negative, divisor 0, off-by-one at both ends.

The Tech Interview Handbook's coding-interview rubrics page exists because interviewers grade dimensions, not just "solved". The usual four are **problem solving, code quality, communication, and testing/verification**. A correct solution with no tests and no explanation loses to a slightly imperfect one that is clearly reasoned and checked. That is why "look back" is not optional.

### 4. Time management

A 45-minute round is a budget, and most budgets look like this:

| Phase | Minutes | What "done" means |
|---|---|---|
| Understand + clarify + examples | 5 | You can restate it and have 2–3 edge cases |
| Plan + complexity + confirm | 8 | Approach agreed, complexity stated |
| Code | 20 | Compiles in your head; plan comments filled |
| Test + edge cases + fix | 10 | Given example plus two edges pass |
| Wrap | 2 | Complexity, trade-off, what you'd improve |

Three rules follow:

1. **Something running beats something perfect.** Get a brute force that passes the example, then improve it. A solver with a working baseline has something to fall back on; a solver chasing the optimal with nothing on screen has nothing.
2. **Plan in comments before typing.** Five comment lines take one minute and save five minutes of backtracking. Coding inside the plan is faster than coding and then discovering the plan was wrong.
3. **Leave the last ten minutes for testing.** Never say "done" without running at least one example by hand. The most common self-inflicted failure is not a wrong algorithm; it is an off-by-one nobody traced.

When stuck, the clock is not the enemy, silence is. Say where you are, name two candidate approaches, and pick one to try. Asking for a hint after a real attempt costs far less than ten silent minutes. Interviewers generally prefer a directed hint to a stalled candidate.

### 5. Mock-interview strategy

Interviewing is a performance, and performances are rehearsed. The Tech Interview Handbook's mock-interview page is blunt about it:

> "Interviewing is a skill that you can get better at."

> "A good way to practice is to find a friend to partner with and the both of you can take turns to interview each other."

The reason mocks work is that they expose the gap between *knowing* and *performing*: the long silence while thinking, the jump to code without clarifying, the missed edge case, the panic at a bug. A solo practice session never shows you those, because you already know the answer you memorized.

A mock loop that actually moves the needle:

1. **One behavior per mock.** Pick a single thing to fix ("clarify before coding", "test at the end", "state complexity before writing"), and tell the interviewer to watch only that.
2. **Replay the moment.** Ask for a specific timestamp and a second assessment of it, not a vague "communicate more".
3. **Record and re-watch.** Filler words, silence length, and when you started typing are all visible in a recording and invisible in memory.
4. **Rotate the problem.** New problems each time; re-solving a remembered one measures nothing.
5. **Use the rubric as the scorecard.** Track the four dimensions across mocks; whichever stays lowest is your next single behavior.

The Tech Interview Handbook points to interviewing.io for anonymous mocks with engineers from big companies, with feedback from both sides. The value is the stranger: the discomfort of performing for someone who does not know you is exactly the condition of the real round.

### 6. The AI-assisted coding round (Meta, October 2025)

In October 2025 Meta ran a pilot of an **AI-enabled coding interview**, built with CoderPad's platform, in which candidates may use an AI coding assistant during the round. The reporting agrees on the shape:

- It is a **60-minute** round, on site / virtual onsite, using CoderPad's built-in AI assistant.
- It **replaces one of the two standard coding rounds** Meta used to run.
- The task is a **multi-file codebase**, not a single function from scratch, with phases like **fix a bug, implement a feature, optimize it**.
- Candidates are graded on **problem solving, code quality, verification/testing, and communication** — not on whether they avoided the AI.

CoderPad's own post (October 30, 2025) is titled "AI in the interview isn't cheating—it's the job. Just ask Meta." Its framing:

> "AI coding assistants are now a standard part of many developers' workflows. So why ban them in interviews?"

That is the whole thesis: the interview is being aligned with the job, where you already have autocomplete, chat, and an agent in your editor. 404 Media covered the move as "Meta Is Going to Let Job Candidates Use AI During Coding Tests", which is a fair description of what changed from the candidate's side.

What is actually being measured is the new job: **directing, reviewing, and verifying** machine-written code. The failure modes are specific:

- Accepting a diff you did not read.
- Losing the mental model of the codebase after ten changes.
- Prompting at the level of "fix it" instead of naming the file, the function, the input, and the expected output.
- Letting the assistant consume the clock while you watch.
- Shipping code that passes no test.

A strategy that fits the 60 minutes:

1. **Orient (≈10 min).** Read the README/tests, find the entry point, run the test suite. Know what "green" looks like before changing anything.
2. **Plan (≈10 min).** State the change, the files it touches, and how you will verify it. Say it out loud; the interviewer is grading the plan.
3. **Loop (≈30 min).** One small diff at a time: give context → ask for the change → read every line → run the tests → keep or revert. Commit mentally after each green step.
4. **Verify + wrap (≈10 min).** Full suite, then the edge cases the tests miss. State what is done, what is not, and what you would do next.

The round generalizes beyond Meta: whenever an assistant is allowed, the differentiator stops being typing speed and becomes **taste plus verification**. The same loop applies to any AI-enabled interview.

## Deep reads

### Source 1: Tech Interview Handbook — coding interview chapters
**URLs:** https://www.techinterviewhandbook.org/coding-interview-prep/ · .../coding-interview-techniques/ · .../coding-interview-cheatsheet/ · .../coding-interview-rubrics/ · .../mock-interviews/ · .../coding-interview-study-plan/
- The prep path is: pick a language, follow a study plan, solve by pattern, do mocks, read the rubric.
- Techniques page: the solve loop is understand the problem, clarify constraints, think out loud, start with a brute force, optimize, code, test.
- Rubrics page: interviewers score problem solving, coding, communication and testing, so the process is part of the grade.
- Mock page: "Interviewing is a skill that you can get better at." Pair with a friend and take turns; interviewing.io for anonymous mocks with big-company engineers.

### Source 2: Tech Interview Handbook — algorithm cheatsheets
**URLs:** https://www.techinterviewhandbook.org/algorithms/study-cheatsheet/ · .../array/ · .../hash-table/
- The study cheatsheet is organized by data structure, and each entry carries "corner cases" and "techniques" sections.
- Array corner cases: empty, one element, two elements, repeated elements, duplicates.
- Hash table corner cases: empty, one element, duplicates, and the difference between "key exists" and "key has value None".
- The pattern here: every structure has a short list of ways it breaks, and the list is reusable.

### Source 3: HackerNoon — 14 Patterns to Ace Any Coding Interview Question
**URL:** https://hackernoon.com/14-patterns-to-ace-any-coding-interview-question-c5bb3357f6ed
- Fahim ul Haq, ex-Microsoft and ex-Facebook, co-founder of Educative.
- The 14 patterns are the ones listed in section 1; each pattern has a "when to use" signal and a small set of example problems.

### Source 4: AlgoMonster
**URLs:** https://algo.monster/problems/stats · .../keyword_to_algo · .../runtime_summary · .../data_structures_by_language · https://algo.monster/ai-coding-interview
- Pattern stats: which patterns cover the most real interview questions, so practice can be ordered by expected payoff.
- Keyword to algorithm: a lookup from problem words to techniques.
- Runtime summary: the cost of each operation per data structure, the table you want in your head when choosing one.
- Data structures by language: the same operation, the right built-in in Python/Java/C++.
- AI coding interview track: orientation, planning, driving the assistant, verification.

### Source 5: Sean Prashad — LeetCode Patterns
**URL:** https://seanprashad.com/leetcode-patterns/
- "Based on the problem constraints, use these heuristics to identify possible approaches when unsure."
- "If input array is sorted | Binary search, Two pointers"
- "If need `O(1)` lookup | Hash table, Hash set"
- 179 questions grouped by pattern; the heuristics table is the fast index.

### Source 6: Big-O Cheat Sheet
**URL:** https://www.bigocheatsheet.com/
- The complexity chart shows how fast classes separate with n.
- Common operations: array index O(1), search O(n); hash table average O(1) for insert/delete/search; binary heap O(log n) push/pop, O(1) peek; BST O(log n) average, O(n) worst.

### Source 7: Python docs — Time complexity of operations on built-in types
**URL:** https://docs.python.org/3/builtins/time-complexity.html
- "The largest costs come from growing beyond the current allocation size ... or from inserting or deleting somewhere near the beginning ... If you need to add or remove at both ends, consider using a `collections.deque` instead."
- List: append O(1) amortized, insert/pop at k O(n − k), `x in l` O(n), sort O(n log n) worst and O(n) on already-sorted input.
- Dict and set: O(1) average for lookup/insert/delete, O(n) worst if every key collides.
- Strings: `s + t` is O(len s + len t), and building a string by concatenating in a loop is quadratic overall.

### Source 8: Wikipedia — How to Solve It
**URL:** https://en.wikipedia.org/wiki/How_to_Solve_It
- Pólya's four steps: understand the problem, devise a plan, carry out the plan, look back.
- The heuristic list includes analogy, working backwards, generalization, specialization, and divide and conquer.
- The interview mapping is direct: the "look back" step is testing, edge cases, and complexity analysis.

### Source 9: Wikipedia — Coding interview
**URL:** https://en.wikipedia.org/wiki/Coding_interview
- "A coding interview, technical interview, programming interview or Microsoft interview is a technical problem-based job interview technique to assess applicants for a computer programming or software development position."
- "Modern coding interview techniques were pioneered by Microsoft during the 1990s and adopted by other large technology companies including Amazon, Facebook, and Google."
- "Coding interviews test candidates' technical knowledge, coding ability, problem solving skills, and creativity, typically on a whiteboard."
- It also records the decline of puzzle questions: a study by Chris Wright found applicants were annoyed by them, and transparent work-sample formats were perceived more favorably.

### Source 10: Hello Interview — AI coding
**URLs:** https://hellointerview.com/learn/ai-coding/overview/introduction · .../overview/patterns · .../overview/how-to-prepare · .../fundamentals/codebase-orientation · .../fundamentals/planning-your-approach · .../fundamentals/driving-the-ai · .../fundamentals/verification-and-testing · .../fundamentals/communication
- The AI coding track is organized as: orient in the codebase, plan, drive the assistant, verify and test, communicate.
- The recurring advice: read before prompting, prompt with specific context, review the diff, and let tests decide.

### Source 11: Hello Interview — Meta AI-enabled coding blog
**URL:** https://hellointerview.com/blog/meta-ai-enabled-coding
- Covers Meta's AI-enabled round: 60 minutes, CoderPad, one of the two coding rounds replaced, multi-file codebase, bug-fix → implement → optimize, and the four graded dimensions.

### Source 12: interviewing.io — Using AI in Meta's AI-assisted coding interview
**URL:** https://interviewing.io/blog/how-to-use-ai-in-meta-s-ai-assisted-coding-interview-with-real-prompts-and-examples
- Written by Githire (Brian) Wahome, a former Meta engineer who worked on ML platforms and LLM code completion.
- Real prompts and examples; the emphasis is on keeping ownership of the code: direct the AI, read its output, test it.

### Source 13: CoderPad — "AI in the interview isn't cheating—it's the job. Just ask Meta."
**URL:** https://coderpad.io/blog/hiring-developers/ai-in-the-interview-is-not-cheating-it-is-the-job-according-to-meta/
- Published October 30, 2025, by Frank Hauben.
- "AI coding assistants are now a standard part of many developers' workflows. So why ban them in interviews?"
- Describes Meta's pilot of "AI-enabled coding interviews" on CoderPad.

### Source 14: 404 Media
**URL:** https://www.404media.co/meta-is-going-to-let-job-candidates-use-ai-during-coding-tests/
- Reported Meta's decision to let candidates use AI during coding tests; the title is the fact.

## The single fact

**Recognition and execution are one loop: read the constraints, name a pattern, check its precondition with a counterexample, pick the data structure that makes the repeated operation cheap, say the plan and the trade-off out loud, code it small, then look back with tests and edge cases before the clock runs out — and in the new AI-enabled rounds, the same loop now includes directing an assistant and verifying every line it writes, because the interview is grading the job you will actually do.**

## What is still missing

- A worked "bad pattern force" example: a problem that looks like a sliding window but is not, traced to the counterexample.
- The exact rubrics used by more companies at the four dimensions, not just TIH's summary.
- A second AI-round source with concrete prompt transcripts (interviewing.io has some; I summarized rather than reproduced).
- Time-budget numbers from a first-hand account rather than a reconstructed table.

## Next targets

- Item 67: ML-flavored coding.
- Item 65: Problem lists (lineage).
- Part 02's remaining algorithm topics (47+): monotonic stack, sorting, binary search, intervals, trees, graphs, DP.

# 216 — Min stack design

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Design a **MinStack** supporting four operations, **each in O(1)**:
- `MinStack()` — initialize empty.
- `push(val)` — push `val` on top.
- `pop()` — remove the top element.
- `top()` — return the top without removing.
- `getMin()` — return the minimum element currently in the stack.

The constraint that defines the problem: "The key challenge is that all operations, including `getMin()`, must run in **O(1)** time ... you cannot simply scan through all elements to find the minimum each time." (AlgoMonster: https://algo.monster/liteproblems/155). "Design a stack that supports push, pop, top, and retrieving the minimum element in constant time." (Medium: https://medium.com/codex/leetcode-155-min-stack-python-programming-solution-0e256787cae0). Example: `push(1); push(2); push(0); getMin()→0; pop(); top()→2; getMin()→1`. Constraints: `-2^31 <= val <= 2^31-1`; `pop`/`top`/`getMin` only on non-empty stacks; at most 3·10⁴ calls.

## Why it's hard: the baseline and the fix

The naive approach is "on each `getMin()`, scan through the entire stack to find the minimum element, which costs **O(n)** time. This is inefficient and not acceptable." (codeanddebug.in: https://codeanddebug.in/blog/min-stack/). The fix is the same idea that made 215 work — **trade O(n) space for O(1) queries**: NeetCode frames it as a "prefix approach": "We can use a stack to maintain the elements. But how can we find the minimum element at any given time? Perhaps we should consider a **prefix approach**." (NeetCode: https://neetcode.io/solutions/min-stack.) The core insight is one line: "how to **keep track of the min at each index**. Since we know a stack only pops off the top we just have to keep track of the minimum value at the time the value at the top was added. To do this we can keep another array to track the minimum value for every index (i.e time step)." (Medium.)

The running minimum at any level depends on (1) the new element being pushed and (2) the minimum among everything below it: "push 5 → min 5; push 3 → min 3; push 7 → min 3 (unchanged); push 2 → min 2. If we pop 2, the minimum goes back to 3. If we pop 7, the minimum is still 3. If we pop 3, the minimum becomes 5." (AlgoMonster.) So every level must *remember* its own min-so-far — which is exactly what a parallel stack (or per-level pair) gives you, and why a plain counter or scan is not enough.

## The canonical design: two parallel stacks (running-minimum prefix)

"Instead of searching the whole stack to find the minimum every time, we can keep a **second stack** that always stores the minimum value *up to that point*." "This guarantees that the **top of `minStack` is always the minimum of the entire stack** — allowing `getMin()` to work in constant time." (NeetCode.)

**Two forms of the same idea:**
- *Form A — two separate stacks* (AlgoMonster / NeetCode / Medium): `stk` (all values) + `mins` (min-so-far at each level).
- *Form B — one stack of pairs* (codeanddebug): `stack` of `[value, current_min]` pairs.

**AlgoMonster two-stack (with `inf` sentinel):**
```python
def __init__(self):
    self.stk1 = []
    self.stk2 = [inf]          # sentinel handles the first push
def push(self, val):
    self.stk1.append(val)
    self.stk2.append(min(val, self.stk2[-1]))   # running min
def pop(self):
    self.stk1.pop(); self.stk2.pop()            # keep in sync
def top(self):
    return self.stk1[-1]
def getMin(self):
    return self.stk2[-1]                        # always current min
```
"The `stk2` is initialized with `inf` (infinity) to handle the edge case when comparing with the first element pushed ... when the first element is pushed, `min(val, inf)` will always be `val`, making it the minimum." (AlgoMonster.)

**Medium two-array (the compact form):**
```python
class MinStack:
    def __init__(self):
        self.vals = []; self.mins = []
    def push(self, val):
        self.vals.append(val)
        self.mins.append(min(self.mins[-1] if self.mins else val, val))  # the one fancy line
    def pop(self):
        self.mins.pop(); self.vals.pop()
    def top(self):
        return self.vals[-1]
    def getMin(self):
        return self.mins[-1]
```

**codeanddebug single-stack-of-pairs (Form B):**
```python
class MinStack:
    def __init__(self):
        self.stack = []   # each entry: [value, current_min]
    def push(self, val):
        if not self.stack:
            self.stack.append([val, val])
        else:
            self.stack.append([val, min(self.stack[-1][1], val)])
    def pop(self):
        if self.stack: self.stack.pop()
    def top(self):
        return None if not self.stack else self.stack[-1][0]
    def getMin(self):
        return None if not self.stack else self.stack[-1][1]
```

## Worked traces (the running min rolling back)

**AlgoMonster** (push 4, 7, 2 / getMin / pop / push 1 / top / getMin):
- `stk1=[]`, `stk2=[inf]`
- push(4): `stk1=[4]`, `stk2=[inf,4]`, min=4
- push(7): `stk1=[4,7]`, `stk2=[inf,4,4]`, min=4 (unchanged, 7>4)
- push(2): `stk1=[4,7,2]`, `stk2=[inf,4,4,2]`, min=2 (updated, 2<4)
- getMin() → `stk2[-1]`=2
- pop(): `stk1=[4,7]`, `stk2=[inf,4,4]`, min **automatically reverts to 4**
- push(1): `stk1=[4,7,1]`, `stk2=[inf,4,4,1]`, min=1
- top()→1; getMin()→1

**codeanddebug** (push 3,5,2,1,4) — the pair evolution:
- `[(3,3)] → [(3,3),(5,3)] → [(3,3),(5,3),(2,2)] → [(3,3),(5,3),(2,2),(1,1)] → [(3,3),(5,3),(2,2),(1,1),(4,1)]`
- getMin→1; pop (drops `(4,1)`); getMin→1 (still, from `(1,1)`); pop (drops `(1,1)`); getMin→**2** (from `(2,2)`) — the stored minimums *roll back* as you pop. "This shows how the stored minimum changes dynamically with push and pop."

## The space-optimal variant: one stack, encoded values (NeetCode)

A third form uses **one stack of encoded differences plus a single `min` variable**:
```python
class MinStack:
    def __init__(self):
        self.min = float('inf'); self.stack = []
    def push(self, val):
        if not self.stack:
            self.stack.append(0); self.min = val
        else:
            self.stack.append(val - self.min)      # store the difference
            if val < self.min: self.min = val      # new min → negative diff flags it
    def pop(self):
        if not self.stack: return
        p = self.stack.pop()
        if p < 0:                                   # p was a new-min marker
            self.min = self.min - p                 # decode previous min
    def top(self):
        t = self.stack[-1]
        return t + self.min if t > 0 else self.min
    def getMin(self):
        return self.min
```
"Record the *difference* between the pushed value and the current minimum. Whenever a new minimum is pushed, we store a **negative encoded value**, which signals that the minimum has changed. Later, when popping such a value, we can decode it to restore the previous minimum." (NeetCode.) This trades the second stack's O(n) for a single `min` int, at the cost of the encoding logic (and the overflow caveat, below).

## Complexity

All designs: **O(1)** time per `push`/`pop`/`top`/`getMin`; **O(n)** space (the extra per-level minimum record — either a parallel stack, a per-level pair, or the encoded stack). Brute force is O(1) for three ops but **O(n) for `getMin()`** — the baseline the whole design exists to beat. (AlgoMonster / NeetCode / codeanddebug.)

## Pitfalls (the bugs that sink submitted solutions)

| # | Bug (source) | Failure | Fix |
|---|---|---|---|
| 1 | **Recomputing min on `getMin()`** (AlgoMonster #4) | `return min(self.stack)` → O(n); "defeats the purpose of the problem" | Return the stored top min (`mins[-1]`) |
| 2 | **Missing the sentinel on `stk2` init** (AlgoMonster #2) | `stk2=[]` → `IndexError` on first push's `stk2[-1]` | `stk2=[float('inf')]` (or the `else val` base case, as in Medium) |
| 3 | **Not handling empty-stack ops** (AlgoMonster #1) | `pop`/`top`/`getMin` on empty → IndexError / wrong value | Guard with `if` (note: LeetCode guarantees non-empty for pop/top/getMin) |
| 4 | **Not synchronizing both stacks on pop** (AlgoMonster #5) | conditional `if popped==minStack[-1]: minStack.pop()` "breaks the correspondence between stack positions and their minimums" | Always pop from **both** stacks (the always-push-min form makes this safe) |
| 5 | **Desync from the conditional-push optimization** (NeetCode pitfall 1) | Only pushing to `minStack` when a new min arrives requires popping it *only* when popped value == current min; forgetting this misaligns the stacks | Either always push the running min (then always pop both), or carefully conditional-pop on equality |
| 6 | **Integer overflow in the encoded-difference form** (NeetCode pitfall 2) | `val - min` overflows with `INT_MIN`/`INT_MAX` in fixed-width languages | Use `long`/`int64` for the encoded values and `min` |
| 7 | *(style)* **Single-stack tuple storage** (AlgoMonster #3) | Storing `(value, current_min)` tuples "can be less intuitive and harder to debug" (though technically correct) | Prefer the clearer parallel-stacks or explicit pair form |

## The single fact

**A Min Stack is a running-minimum-per-level problem: the naive scan is O(n) for `getMin()`, so you pay O(n) space to remember, at every level, the minimum of everything pushed up to that level — and then `getMin()` is just "read the top." There are three forms of this: (1) two parallel stacks (`vals` + `mins` where `mins` is the running minimum, optionally seeded with `inf`), (2) one stack of `[value, current_min]` pairs, and (3) the space-optimal **encoded-difference** single stack (store `val - min`, mark new minima as negative, decode on pop) plus a single `min` variable. All give O(1) time / O(n) space for the four ops, and the min "rolls back" on pop because each level remembers its own min. The bugs cluster on (a) forgetting the per-level min so `getMin()` degrades to a scan, (b) missing the sentinel/base-case on init, (c) desynchronizing the auxiliary min record from the main stack on pop — either by conditional-popping when using a push-when-new-min optimization, or by forgetting to pop both stacks — and (d) integer overflow in the encoded form on fixed-width languages. This is the design cousin of 215 (valid parentheses) — both are "stack + auxiliary state to answer a query in O(1)" — and its natural next sibling is a **max stack** / constant-time median variant.**

## What is still missing
- A **max stack** (LeetCode 155's twin) or **constant-time median** (LeetCode 912-ish / median-of-stream family) treatment — named as variants by codeanddebug, not implemented here.
- The **encoded-difference worked trace** (only the two-stack/pair forms have full state traces). (Lab work.)
- The **conditional-push (only-on-new-min) variant** with its exact pop rule — named by NeetCode as the "requires careful handling" optimization, not fully coded. (Lab work.)
- The next item: 217 onward.

## Next targets
- Item 217 onward (continue the Stacks & queues lane).

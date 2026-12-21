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

<figure class="dg">
<svg viewBox="0 0 440 268" role="img" aria-label="After push 5, 3, 7, 2. Form A: vals stack 5, 3, 7, 2 beside mins stack 5, 3, 3, 2. Form B: one stack of pairs (5,5), (3,3), (7,3), (2,2). getMin reads the top min, 2. Pop 2 and the top min is 3 again."><title>After push 5, 3, 7, 2. Form A: vals stack 5, 3, 7, 2 beside mins stack 5, 3, 3, 2. Form B: one stack of pairs (5,5), (3,3), (7,3), (2,2). getMin reads the top min, 2. Pop 2 and the top min is 3 again.</title><desc>Each level stores the minimum of itself and everything below it, so getMin just reads the top.</desc>
<defs><marker id="d215aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">push 5, 3, 7, 2: two forms, same data</text>
<text class="s m" x="14" y="52">Form A: two stacks</text>
<text class="s m" x="250" y="52">Form B: pairs</text>
<rect class="bx" x="40" y="166" width="50" height="28" rx="4"/>
<text class="mono" x="65" y="185" text-anchor="middle">5</text>
<rect class="bx" x="110" y="166" width="50" height="28" rx="4"/>
<text class="mono" x="135" y="185" text-anchor="middle">5</text>
<rect class="bx" x="270" y="166" width="90" height="28" rx="4"/>
<text class="mono" x="315" y="185" text-anchor="middle">(5,5)</text>
<rect class="bx" x="40" y="136" width="50" height="28" rx="4"/>
<text class="mono" x="65" y="155" text-anchor="middle">3</text>
<rect class="bx" x="110" y="136" width="50" height="28" rx="4"/>
<text class="mono" x="135" y="155" text-anchor="middle">3</text>
<rect class="bx" x="270" y="136" width="90" height="28" rx="4"/>
<text class="mono" x="315" y="155" text-anchor="middle">(3,3)</text>
<rect class="bx" x="40" y="106" width="50" height="28" rx="4"/>
<text class="mono" x="65" y="125" text-anchor="middle">7</text>
<rect class="bx" x="110" y="106" width="50" height="28" rx="4"/>
<text class="mono" x="135" y="125" text-anchor="middle">3</text>
<rect class="bx" x="270" y="106" width="90" height="28" rx="4"/>
<text class="mono" x="315" y="125" text-anchor="middle">(7,3)</text>
<rect class="bx" x="40" y="76" width="50" height="28" rx="4"/>
<text class="mono" x="65" y="95" text-anchor="middle">2</text>
<rect class="bxa" x="110" y="76" width="50" height="28" rx="4"/>
<text class="mono" x="135" y="95" text-anchor="middle">2</text>
<rect class="bxa" x="270" y="76" width="90" height="28" rx="4"/>
<text class="mono" x="315" y="95" text-anchor="middle">(2,2)</text>
<path class="ln" d="M34,198 H166 M264,198 H366"/>
<text class="s mono" x="65" y="216" text-anchor="middle">vals</text>
<text class="s mono" x="135" y="216" text-anchor="middle">mins</text>
<text class="s mono" x="315" y="216" text-anchor="middle">(val, min)</text>
<path class="la" d="M200,80 H164" marker-end="url(#d215aa)"/>
<text class="s ac" x="204" y="84">getMin</text>
<path class="la" d="M374,80 H362" marker-end="url(#d215aa)"/>
<text class="s ac" x="378" y="84">= 2</text>
<text class="s ok" x="14" y="246">pop 2 → top min is 3 again (no rescan)</text>
</svg>
<figcaption>Each level stores the minimum of itself and everything below it, so getMin just reads the top.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 440 300" role="img" aria-label="AlgoMonster trace. Start: stk1 empty, stk2 holds inf. push 4: stk2 inf, 4. push 7: stk2 inf, 4, 4. push 2: stk2 inf, 4, 4, 2, min 2. pop: both stacks drop their top, min back to 4. push 1: stk2 inf, 4, 4, 1, min 1."><title>AlgoMonster trace. Start: stk1 empty, stk2 holds inf. push 4: stk2 inf, 4. push 7: stk2 inf, 4, 4. push 2: stk2 inf, 4, 4, 2, min 2. pop: both stacks drop their top, min back to 4. push 1: stk2 inf, 4, 4, 1, min 1.</title><desc>Both stacks grow and shrink together; the inf sentinel makes the first push work, and after a pop the min reverts by itself.</desc>
<text class="h" x="14" y="22">Two stacks in step (inf sentinel)</text>
<text class="s m" x="90" y="50">stk1 (values)</text>
<text class="s m" x="222" y="50">stk2 (running min)</text>
<text class="s m" x="426" y="50" text-anchor="end">getMin</text>
<text class="s mono" x="14" y="79">init</text>
<rect class="bx dash" x="222" y="62" width="36" height="24" rx="4"/>
<text class="s mono" x="240" y="78.5" text-anchor="middle">inf</text>
<text class="s mono" x="426" y="79" text-anchor="end">-</text>
<text class="s mono" x="14" y="115">push(4)</text>
<rect class="bxa" x="90" y="98" width="36" height="24" rx="4"/>
<text class="s mono" x="108" y="114.5" text-anchor="middle">4</text>
<rect class="bx dash" x="222" y="98" width="36" height="24" rx="4"/>
<text class="s mono" x="240" y="114.5" text-anchor="middle">inf</text>
<rect class="bxa" x="260" y="98" width="36" height="24" rx="4"/>
<text class="s mono" x="278" y="114.5" text-anchor="middle">4</text>
<text class="s mono" x="426" y="115" text-anchor="end">4</text>
<text class="s mono" x="14" y="151">push(7)</text>
<rect class="bx" x="90" y="134" width="36" height="24" rx="4"/>
<text class="s mono" x="108" y="150.5" text-anchor="middle">4</text>
<rect class="bxa" x="128" y="134" width="36" height="24" rx="4"/>
<text class="s mono" x="146" y="150.5" text-anchor="middle">7</text>
<rect class="bx dash" x="222" y="134" width="36" height="24" rx="4"/>
<text class="s mono" x="240" y="150.5" text-anchor="middle">inf</text>
<rect class="bx" x="260" y="134" width="36" height="24" rx="4"/>
<text class="s mono" x="278" y="150.5" text-anchor="middle">4</text>
<rect class="bxa" x="298" y="134" width="36" height="24" rx="4"/>
<text class="s mono" x="316" y="150.5" text-anchor="middle">4</text>
<text class="s mono" x="426" y="151" text-anchor="end">4</text>
<text class="s mono" x="14" y="187">push(2)</text>
<rect class="bx" x="90" y="170" width="36" height="24" rx="4"/>
<text class="s mono" x="108" y="186.5" text-anchor="middle">4</text>
<rect class="bx" x="128" y="170" width="36" height="24" rx="4"/>
<text class="s mono" x="146" y="186.5" text-anchor="middle">7</text>
<rect class="bxa" x="166" y="170" width="36" height="24" rx="4"/>
<text class="s mono" x="184" y="186.5" text-anchor="middle">2</text>
<rect class="bx dash" x="222" y="170" width="36" height="24" rx="4"/>
<text class="s mono" x="240" y="186.5" text-anchor="middle">inf</text>
<rect class="bx" x="260" y="170" width="36" height="24" rx="4"/>
<text class="s mono" x="278" y="186.5" text-anchor="middle">4</text>
<rect class="bx" x="298" y="170" width="36" height="24" rx="4"/>
<text class="s mono" x="316" y="186.5" text-anchor="middle">4</text>
<rect class="bxa" x="336" y="170" width="36" height="24" rx="4"/>
<text class="s mono" x="354" y="186.5" text-anchor="middle">2</text>
<text class="s mono" x="426" y="187" text-anchor="end">2</text>
<text class="s mono" x="14" y="223">pop()</text>
<rect class="bx" x="90" y="206" width="36" height="24" rx="4"/>
<text class="s mono" x="108" y="222.5" text-anchor="middle">4</text>
<rect class="bx" x="128" y="206" width="36" height="24" rx="4"/>
<text class="s mono" x="146" y="222.5" text-anchor="middle">7</text>
<rect class="bx dash" x="222" y="206" width="36" height="24" rx="4"/>
<text class="s mono" x="240" y="222.5" text-anchor="middle">inf</text>
<rect class="bx" x="260" y="206" width="36" height="24" rx="4"/>
<text class="s mono" x="278" y="222.5" text-anchor="middle">4</text>
<rect class="bx" x="298" y="206" width="36" height="24" rx="4"/>
<text class="s mono" x="316" y="222.5" text-anchor="middle">4</text>
<text class="s mono ok" x="426" y="223" text-anchor="end">4</text>
<text class="s mono" x="14" y="259">push(1)</text>
<rect class="bx" x="90" y="242" width="36" height="24" rx="4"/>
<text class="s mono" x="108" y="258.5" text-anchor="middle">4</text>
<rect class="bx" x="128" y="242" width="36" height="24" rx="4"/>
<text class="s mono" x="146" y="258.5" text-anchor="middle">7</text>
<rect class="bxa" x="166" y="242" width="36" height="24" rx="4"/>
<text class="s mono" x="184" y="258.5" text-anchor="middle">1</text>
<rect class="bx dash" x="222" y="242" width="36" height="24" rx="4"/>
<text class="s mono" x="240" y="258.5" text-anchor="middle">inf</text>
<rect class="bx" x="260" y="242" width="36" height="24" rx="4"/>
<text class="s mono" x="278" y="258.5" text-anchor="middle">4</text>
<rect class="bx" x="298" y="242" width="36" height="24" rx="4"/>
<text class="s mono" x="316" y="258.5" text-anchor="middle">4</text>
<rect class="bxa" x="336" y="242" width="36" height="24" rx="4"/>
<text class="s mono" x="354" y="258.5" text-anchor="middle">1</text>
<text class="s mono" x="426" y="259" text-anchor="end">1</text>
<text class="s ok" x="14" y="292">pop drops both tops; min goes back to 4</text>
</svg>
<figcaption>Both stacks grow and shrink together; the inf sentinel makes the first push work, and after a pop the min reverts by itself.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 440 322" role="img" aria-label="Encoded-difference trace for push 3, 5, 2, 1, 4. Stored values: 0, 2, -1, -1, 3 and min goes 3, 3, 2, 1, 1. Pop 3: it is not negative, min stays 1. Pop -1: it is negative, so min becomes 1 minus -1, which is 2."><title>Encoded-difference trace for push 3, 5, 2, 1, 4. Stored values: 0, 2, -1, -1, 3 and min goes 3, 3, 2, 1, 1. Pop 3: it is not negative, min stays 1. Pop -1: it is negative, so min becomes 1 minus -1, which is 2.</title><desc>A negative stored value marks a new minimum; popping it rebuilds the old minimum as min - p.</desc>
<text class="h" x="14" y="22">Encoded stack: store val - min</text>
<text class="s m" x="70" y="48">stack (stored)</text>
<text class="s m" x="270" y="48">min</text>
<text class="s m" x="310" y="48">why</text>
<text class="s mono" x="14" y="75">push 3</text>
<rect class="bx" x="70" y="58" width="36" height="24" rx="4"/>
<text class="s mono" x="88" y="74.5" text-anchor="middle">0</text>
<text class="s mono" x="270" y="75">3</text>
<text class="s" x="310" y="75">first: 0</text>
<text class="s mono" x="14" y="109">push 5</text>
<rect class="bx" x="70" y="92" width="36" height="24" rx="4"/>
<text class="s mono" x="88" y="108.5" text-anchor="middle">0</text>
<rect class="bx" x="108" y="92" width="36" height="24" rx="4"/>
<text class="s mono" x="126" y="108.5" text-anchor="middle">2</text>
<text class="s mono" x="270" y="109">3</text>
<text class="s" x="310" y="109">5−3 = 2</text>
<text class="s mono" x="14" y="143">push 2</text>
<rect class="bx" x="70" y="126" width="36" height="24" rx="4"/>
<text class="s mono" x="88" y="142.5" text-anchor="middle">0</text>
<rect class="bx" x="108" y="126" width="36" height="24" rx="4"/>
<text class="s mono" x="126" y="142.5" text-anchor="middle">2</text>
<rect class="bxa" x="146" y="126" width="36" height="24" rx="4"/>
<text class="s mono" x="164" y="142.5" text-anchor="middle">−1</text>
<text class="s mono" x="270" y="143">2</text>
<text class="s wa" x="310" y="143">2−3 = −1 &lt;0</text>
<text class="s mono" x="14" y="177">push 1</text>
<rect class="bx" x="70" y="160" width="36" height="24" rx="4"/>
<text class="s mono" x="88" y="176.5" text-anchor="middle">0</text>
<rect class="bx" x="108" y="160" width="36" height="24" rx="4"/>
<text class="s mono" x="126" y="176.5" text-anchor="middle">2</text>
<rect class="bxa" x="146" y="160" width="36" height="24" rx="4"/>
<text class="s mono" x="164" y="176.5" text-anchor="middle">−1</text>
<rect class="bxa" x="184" y="160" width="36" height="24" rx="4"/>
<text class="s mono" x="202" y="176.5" text-anchor="middle">−1</text>
<text class="s mono" x="270" y="177">1</text>
<text class="s wa" x="310" y="177">1−2 = −1 &lt;0</text>
<text class="s mono" x="14" y="211">push 4</text>
<rect class="bx" x="70" y="194" width="36" height="24" rx="4"/>
<text class="s mono" x="88" y="210.5" text-anchor="middle">0</text>
<rect class="bx" x="108" y="194" width="36" height="24" rx="4"/>
<text class="s mono" x="126" y="210.5" text-anchor="middle">2</text>
<rect class="bxa" x="146" y="194" width="36" height="24" rx="4"/>
<text class="s mono" x="164" y="210.5" text-anchor="middle">−1</text>
<rect class="bxa" x="184" y="194" width="36" height="24" rx="4"/>
<text class="s mono" x="202" y="210.5" text-anchor="middle">−1</text>
<rect class="bx" x="222" y="194" width="36" height="24" rx="4"/>
<text class="s mono" x="240" y="210.5" text-anchor="middle">3</text>
<text class="s mono" x="270" y="211">1</text>
<text class="s" x="310" y="211">4−1 = 3</text>
<text class="s mono" x="14" y="245">pop</text>
<rect class="bx" x="70" y="228" width="36" height="24" rx="4"/>
<text class="s mono" x="88" y="244.5" text-anchor="middle">0</text>
<rect class="bx" x="108" y="228" width="36" height="24" rx="4"/>
<text class="s mono" x="126" y="244.5" text-anchor="middle">2</text>
<rect class="bxa" x="146" y="228" width="36" height="24" rx="4"/>
<text class="s mono" x="164" y="244.5" text-anchor="middle">−1</text>
<rect class="bxa" x="184" y="228" width="36" height="24" rx="4"/>
<text class="s mono" x="202" y="244.5" text-anchor="middle">−1</text>
<text class="s mono" x="270" y="245">1</text>
<text class="s" x="310" y="245">p=3: keep min</text>
<text class="s mono" x="14" y="279">pop</text>
<rect class="bx" x="70" y="262" width="36" height="24" rx="4"/>
<text class="s mono" x="88" y="278.5" text-anchor="middle">0</text>
<rect class="bx" x="108" y="262" width="36" height="24" rx="4"/>
<text class="s mono" x="126" y="278.5" text-anchor="middle">2</text>
<rect class="bxa" x="146" y="262" width="36" height="24" rx="4"/>
<text class="s mono" x="164" y="278.5" text-anchor="middle">−1</text>
<text class="s mono ok" x="270" y="279">2</text>
<text class="s wa" x="310" y="279">p=−1: 1−(−1)</text>
<text class="s m" x="14" y="312">highlighted = negative = &quot;a new min was set here&quot;</text>
</svg>
<figcaption>A negative stored value marks a new minimum; popping it rebuilds the old minimum as min - p.</figcaption>
</figure>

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

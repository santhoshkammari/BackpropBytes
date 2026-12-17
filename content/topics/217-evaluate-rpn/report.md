# 217 — Evaluate reverse Polish notation

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Evaluate an arithmetic expression written in **Reverse Polish Notation (RPN)** (a.k.a. **postfix notation**), where **operators come after their operands** instead of between them. "Reverse Polish Notation is also called postfix notation. In this format, the operator comes **after** the operands." (sharooq: https://www.sharooq.com/leetcode-150-evaluate-reverse-polish-notation-explanation). Example: `["1","2","+","3","*","4","-"]` represents `((1 + 2) * 3) - 4` → **5**. LeetCode 150 spec: operators are `+ - * /`; **division truncates toward zero**; input is guaranteed valid (no division by zero, proper format).

RPN is "a mathematical notation where operators come after their operands instead of between them" (AlgoMonster: https://algo.monster/liteproblems/150). The key rules:
- Numbers (operands) are **pushed** onto a stack.
- When an **operator** is encountered, it operates on the required number of values **from the stack**, and the result is pushed back.
- For **subtraction and division, the order matters**: `a - b` means the *second-to-last popped* value minus the *last popped* value.
- Division **truncates toward zero** (e.g., `8 / -3 = -2`, not -3).

## Why a stack works (three reasons)

AlgoMonster gives the three "why a stack" reasons:
1. **"Operators always have their operands ready"** — by the time an operator is seen, its operands "have already been processed and are sitting on top of the stack."
2. **"The most recent values are what we need"** — "LIFO (Last In, First Out) behavior of stacks matches exactly how RPN consumes operands."
3. **"Intermediate results become operands"** — a sub-expression's result "stays on the stack to potentially be used by future operations."

sharooq: "Reverse Polish Notation naturally works with a stack because every operator uses the two most recent operands." This is the same "keep track and combine when you see an operator" behavior as a stack-based calculator/processor, and it's exactly why 215's "stacks are the engine of string parsing" and 216's "stack + auxiliary state for an O(1) query" both show up here: RPN evaluation is the *purest* stack application — the stack *is* the evaluator's state.

## The algorithm (push numbers; on an operator, pop two, apply, push result)

The method is one line: "We process each token one by one: * If the token is a number, push it into the stack. * If the token is an operator, pop the last two numbers from the stack. * Apply the operator. * Push the result back into the stack. At the end, the stack will contain only one value, which is the final answer." (sharooq.)

The **two subtleties** that sink RPN solutions are (a) **operand order** for the non-commutative `-` and `/`, and (b) **division truncation toward zero**.

**Subtlety (a) — operand order.** "Since we pop from a stack, the second value popped was actually pushed first, meaning it's the left operand. So for `'5 2 -'`, we push 5, push 2, then compute `5 - 2` (not `2 - 5`)." (AlgoMonster.) There are **three correct code styles** for this:
- *Style 1 — `pop(-2)` / `pop(-1)`* (AlgoMonster): `s.append(int(opt[token](s.pop(-2), s.pop(-1))))` — `pop(-2)` is the left operand, `pop(-1)` the right.
- *Style 2 — separate named pops* (sharoq): `a = stack.pop()` (right), `b = stack.pop()` (left), then `b - a` / `int(b / a)`. "The first popped value is `2`, and the second popped value is `5`. That is why we write: `a = stack.pop(); b = stack.pop(); stack.append(b - a)`."
- *Style 3 — tuple pop* (AlgoMap): `b, a = stk.pop(), stk.pop()` then `a op b`.
  All three are correct; the bug is doing the *opposite* argument order (e.g., `op(stack.pop(), stack.pop())` — AlgoMonster: "Python evaluates function arguments left to right, so the first `pop()` runs first and returns the top (right operand); the call becomes `op(right, left)`").

**Subtlety (b) — division truncates toward zero.** "The result should truncate toward zero (e.g., `8 / -3 = -2`, not -3)." The three division-handling idioms:
- *AlgoMonster / sharooq / Medium:* `int(a / b)` — "int() which automatically truncates toward zero in Python."
- *sharooq's counterexample:* "In Python, using `//` is not always correct for negative numbers because it rounds down. For example: `-3 // 2 == -2`. But truncating toward zero should give: **-1**. So we use: `int(b / a)`." (This is the concrete example that makes the rule tangible — floor division rounds to −∞, truncation rounds toward 0.)
- *AlgoMap:* explicit `ceil(division) if division < 0 else floor(division)` on `a / b`.
  The bug: using `//` (floor) for negatives — "floor division rounds toward negative infinity. For `-7 / 3`, floor division gives `-3`, but truncation toward zero should give `-2`." (AlgoMonster.)

## Worked traces

**AlgoMonster** (`["4","13","5","/","+"]` → `4 + (13/5) = 6`):
- Push 4 → `[4]`; push 13 → `[4,13]`; push 5 → `[4,13,5]`
- `/`: pop `13` (first), pop `5` (second); `13/5 = 2.6`; `int(2.6) = 2`; push → `[4,2]`
- `+`: pop `4` (first), pop `2` (second); `4+2 = 6`; push → `[6]`
- Return `6`. "This example demonstrates: how operands accumulate; how operators consume exactly two operands from the stack top; how intermediate results become operands; how division truncation works; why the final stack contains exactly one element."

**sharooq** (`["1","2","+","3","*","4","-"]` → 5): Push 1 → `[1]`; push 2 → `[1,2]`; apply `+` → `[3]`; push 3 → `[3,3]`; apply `*` → `[9]`; push 4 → `[9,4]`; apply `-` → `[5]`. Final **5**.

**Medium (the long one, →22):** `["10","6","9","3","+","-11","*","/","*","17","+","5","+"]`:
```
= ((10 * (6 / ((9 + 3) * -11))) + 17) + 5
= ((10 * (6 / (12 * -11))) + 17) + 5
= ((10 * (6 / -132)) + 17) + 5
= ((10 * 0) + 17) + 5        # 6 / -132 truncates to 0
= (0 + 17) + 5 = 22
```
This stress test is where the two subtleties both bite: the `(9+3)*-11 = -132` makes `6 / -132` a **negative** division that must **truncate toward zero** (→ 0, not −1), and every `*`/`/` must respect the `a op b` left-to-right order.

## The canonical implementations

**AlgoMonster** (operator dict + `int()`):
```python
import operator
opt = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
def evalRPN(self, tokens):
    s = []
    for token in tokens:
        if token in opt:
            s.append(int(opt[token](s.pop(-2), s.pop(-1))))
        else:
            s.append(int(token))
    return s[0]
```
**sharoq** (explicit per-operator):
```python
def evalRPN(self, tokens):
    stack = []
    for c in tokens:
        if c == "+": stack.append(stack.pop() + stack.pop())
        elif c == "-":
            a = stack.pop(); b = stack.pop(); stack.append(b - a)
        elif c == "*": stack.append(stack.pop() * stack.pop())
        elif c == "/":
            a = stack.pop(); b = stack.pop(); stack.append(int(b / a))
        else: stack.append(int(c))
    return stack.pop()
```
**Medium** (named `b`/`a` + `int(a/b)`):
```python
for t in tokens:
    if t not in operators: stack += [t]
    else:
        b = int(stack.pop()); a = int(stack.pop())
        exp = a + b if t == "+" else a - b if t == "-" else a * b if t == "*" else int(a / b)
    stack.append(exp)
return stack[0]
```
All three do the same work: push numbers, on an operator pop-left-pop-right-apply-push.

## Complexity

**Time O(n)** — process each token exactly once (AlgoMonster / sharooq / AlgoMap). **Space O(n)** — worst case all tokens are numbers and sit on the stack at once (no operations to shrink it). Brute force doesn't really exist here (there's no "scan for the answer" baseline to beat — RPN is *already* evaluation-ready), but the two things a naive coder gets wrong are the operand order and the truncation, not the asymptotics.

## Real-world relevance (why this problem exists)

"Since RPN eliminates parentheses and always places the operator after its operands, we can process the expression left to right using a stack." The application framing (AlgoMap): "Evaluating expressions in postfix form is a classic stack-based problem that helps reinforce how expression parsing works. This technique is commonly used in **compiler design, calculator implementations, and parsing tools** where performance and operator precedence are essential." RPN is the notation the classic **shunting-yard** compiler trick (Dijkstra, 1967) *produces* for exactly this reason — no precedence, no parentheses, and a stack evaluates it in one linear pass. It's the notation behind RPN (Reverse Polish / postfix) calculators and the instruction set of stack-based virtual machines (the Java VM, PostScript).

## The pitfalls (the bugs that sink submitted solutions)

| # | Bug (source) | Failure | Fix |
|---|---|---|---|
| 1 | **Operand order reversed** (AlgoMonster #1, #3) | `["5","2","-"]` → `2-5=-3` instead of `5-2=3` | `op(left, right)` where left = second-to-last popped |
| 2 | **One-line pop with side effects** (AlgoMonster #3) | `op(pop(), pop())` — arg-eval order gives `op(right, left)` | Pop into named `b` (right) then `a` (left); apply `a op b` |
| 3 | **Division floor instead of truncation** (AlgoMonster #2, sharooq) | `a // b` rounds to −∞: `-7//3 = -3` (should be `-2`); `-3//2 = -2` (should be `-1`) | `int(a / b)` (truncate toward zero) or `ceil`/`floor` on sign |
| 4 | **Negative number tokens** (AlgoMonster #4) | `int(token)` works but is unclear / fragile for `"-5"` | Explicit `if token in operators: ... else: push int(token)` |
| 5 | **Stack underflow not checked** (AlgoMonster #5) | `pop()` on <2 elements crashes on invalid input | `if len(stack) < 2: raise ValueError(...)` (input guaranteed valid on LeetCode) |

## The single fact

**Reverse Polish Notation (postfix) evaluation is the purest stack application: push each number, and on each operator pop the two most recent operands (left = second-to-last, right = top), apply `left op right`, and push the result — because RPN places operators *after* their operands, every operator's operands are already on the top of the stack, and the final answer is the single remaining element. Two subtleties do all the work: (a) operand **order** for the non-commutative `-` and `/` (the left operand is the *second-to-last* popped, so pop into `a`=right then `b`=left and apply `b op a` — or `pop(-2), pop(-1)`), and (b) division **truncates toward zero**, not floors (so `int(a/b)`, never `//`, since `-3//2=-2` but truncation gives `-1`). It runs O(n) time / O(n) space and is the notation behind RPN calculators, the shunting-yard compiler trick, and stack-based VMs — the reason the stack "helps us easily keep track of the values needed for each operation." It's the sibling of 215 (valid parentheses, the *parsing* side of expressions) and 216 (min stack, the *query* side): all three are "a stack that remembers state and answers a query in O(1) or O(n) via its top."**

## What is still missing
- The **shunting-yard algorithm** (infix → postfix conversion, Dijkstra's 1967 trick) — the *other* direction of the RPN pipeline; named as real-world relevance, not implemented. (Lab / follow-up.)
- **Infix evaluation with a stack** (the general case where you *do* need a stack plus precedence rules) — out of scope; RPN is the stack-friendly form. (Lab work.)
- A **Java VM / PostScript** concrete example of stack-based evaluation (named in the real-world framing, not coded). (Lab work.)
- The next item: 218 onward.

## Next targets
- Item 218 onward (continue the Stacks & queues lane).

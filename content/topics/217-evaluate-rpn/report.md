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

<figure class="dg">
<svg viewBox="0 0 440 188" role="img" aria-label="For 5 2 minus, the stack holds 5 under 2. The first pop gives 2, the right operand. The second pop gives 5, the left operand. Right: 5 minus 2 is 3. Wrong order gives 2 minus 5, which is -3."><title>For 5 2 minus, the stack holds 5 under 2. The first pop gives 2, the right operand. The second pop gives 5, the left operand. Right: 5 minus 2 is 3. Wrong order gives 2 minus 5, which is -3.</title><desc>The first pop is the right operand and the second pop is the left one, so "5 2 -" is 5 - 2.</desc>
<defs><marker id="d216aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Operand order: &quot;5 2 -&quot;</text>
<rect class="bx" x="40" y="82" width="56" height="30" rx="4"/>
<text class="mono" x="68" y="102" text-anchor="middle">5</text>
<rect class="bxa" x="40" y="50" width="56" height="30" rx="4"/>
<text class="mono" x="68" y="70" text-anchor="middle">2</text>
<path class="ln" d="M34,114 H102"/>
<text class="s m" x="68" y="134" text-anchor="middle">stack</text>
<path class="la" d="M100,65 H150" marker-end="url(#d216aa)"/>
<text class="s mono ac" x="156" y="69">1st pop → 2 = right (a)</text>
<path class="la" d="M100,97 H150" marker-end="url(#d216aa)"/>
<text class="s mono ac" x="156" y="101">2nd pop → 5 = left (b)</text>
<rect class="bxo" x="156" y="120" width="270" height="28" rx="4"/>
<text class="s mono" x="291" y="138.5" text-anchor="middle">b - a = 5 - 2 = 3</text>
<text class="s mono wa" x="14" y="176">op(pop(), pop()) → 2 - 5 = -3 (wrong)</text>
</svg>
<figcaption>The first pop is the right operand and the second pop is the left one, so &quot;5 2 -&quot; is 5 - 2.</figcaption>
</figure>

**Subtlety (b) — division truncates toward zero.** "The result should truncate toward zero (e.g., `8 / -3 = -2`, not -3)." The three division-handling idioms:
- *AlgoMonster / sharooq / Medium:* `int(a / b)` — "int() which automatically truncates toward zero in Python."
- *sharooq's counterexample:* "In Python, using `//` is not always correct for negative numbers because it rounds down. For example: `-3 // 2 == -2`. But truncating toward zero should give: **-1**. So we use: `int(b / a)`." (This is the concrete example that makes the rule tangible — floor division rounds to −∞, truncation rounds toward 0.)
- *AlgoMap:* explicit `ceil(division) if division < 0 else floor(division)` on `a / b`.
  The bug: using `//` (floor) for negatives — "floor division rounds toward negative infinity. For `-7 / 3`, floor division gives `-3`, but truncation toward zero should give `-2`." (AlgoMonster.)

<figure class="dg">
<svg viewBox="0 0 440 248" role="img" aria-label="Two number lines. -3 / 2 = -1.5: floor division // gives -2, int() truncation gives -1. 8 / -3 is about -2.67: floor gives -3, truncation gives -2. Truncation always moves toward zero."><title>Two number lines. -3 / 2 = -1.5: floor division // gives -2, int() truncation gives -1. 8 / -3 is about -2.67: floor gives -3, truncation gives -2. Truncation always moves toward zero.</title><desc>Floor (//) always moves left toward minus infinity; int(a / b) moves toward zero, which is what RPN wants.</desc>
<defs><marker id="d216bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d216bw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Truncate toward zero, not floor</text>
<path class="ln" d="M30,78 H390"/>
<path class="ln" d="M40,73 V83"/>
<text class="s m" x="40" y="100" text-anchor="middle">−4</text>
<path class="ln" d="M120,73 V83"/>
<text class="s m" x="120" y="100" text-anchor="middle">−3</text>
<path class="ln" d="M200,73 V83"/>
<text class="s m" x="200" y="100" text-anchor="middle">−2</text>
<path class="ln" d="M280,73 V83"/>
<text class="s m" x="280" y="100" text-anchor="middle">−1</text>
<path class="ln" d="M360,73 V83"/>
<text class="s m" x="360" y="100" text-anchor="middle">0</text>
<circle class="fm" cx="240" cy="78" r="5"/>
<text class="s mono" x="240" y="44" text-anchor="middle">−3 / 2 = −1.5</text>
<path class="ln" d="M240.0,50 V70"/>
<path class="lw" d="M234.0,112 H202" marker-end="url(#d216bw)"/>
<text class="s mono wa" x="196" y="130">// → −2</text>
<path class="lo" d="M246.0,68 Q260.0,52 278,70" marker-end="url(#d216bo)"/>
<text class="s mono ok" x="286" y="58">int() → −1</text>
<path class="ln" d="M30,190 H390"/>
<path class="ln" d="M40,185 V195"/>
<text class="s m" x="40" y="212" text-anchor="middle">−4</text>
<path class="ln" d="M120,185 V195"/>
<text class="s m" x="120" y="212" text-anchor="middle">−3</text>
<path class="ln" d="M200,185 V195"/>
<text class="s m" x="200" y="212" text-anchor="middle">−2</text>
<path class="ln" d="M280,185 V195"/>
<text class="s m" x="280" y="212" text-anchor="middle">−1</text>
<path class="ln" d="M360,185 V195"/>
<text class="s m" x="360" y="212" text-anchor="middle">0</text>
<circle class="fm" cx="146.667" cy="190" r="5"/>
<text class="s mono" x="146.667" y="156" text-anchor="middle">8 / −3 ≈ −2.67</text>
<path class="ln" d="M146.66666666666669,162 V182"/>
<path class="lw" d="M140.66666666666669,224 H122" marker-end="url(#d216bw)"/>
<text class="s mono wa" x="116" y="242">// → −3</text>
<path class="lo" d="M152.66666666666669,180 Q173.33333333333334,164 198,182" marker-end="url(#d216bo)"/>
<text class="s mono ok" x="206" y="170">int() → −2</text>
</svg>
<figcaption>Floor (//) always moves left toward minus infinity; int(a / b) moves toward zero, which is what RPN wants.</figcaption>
</figure>

## Worked traces

**AlgoMonster** (`["4","13","5","/","+"]` → `4 + (13/5) = 6`):
- Push 4 → `[4]`; push 13 → `[4,13]`; push 5 → `[4,13,5]`
- `/`: pop `13` (first), pop `5` (second); `13/5 = 2.6`; `int(2.6) = 2`; push → `[4,2]`
- `+`: pop `4` (first), pop `2` (second); `4+2 = 6`; push → `[6]`
- Return `6`. "This example demonstrates: how operands accumulate; how operators consume exactly two operands from the stack top; how intermediate results become operands; how division truncation works; why the final stack contains exactly one element."

**sharooq** (`["1","2","+","3","*","4","-"]` → 5): Push 1 → `[1]`; push 2 → `[1,2]`; apply `+` → `[3]`; push 3 → `[3,3]`; apply `*` → `[9]`; push 4 → `[9,4]`; apply `-` → `[5]`. Final **5**.

<figure class="dg">
<svg viewBox="0 0 440 214" role="img" aria-label="Stack after each token of 1 2 + 3 * 4 -: [1], [1,2], [3], [3,3], [9], [9,4], [5]. Each operator pops two values and pushes one result. Final answer 5."><title>Stack after each token of 1 2 + 3 * 4 -: [1], [1,2], [3], [3,3], [9], [9,4], [5]. Each operator pops two values and pushes one result. Final answer 5.</title><desc>Numbers grow the stack; each operator turns the top two values into one, and the last value left is the answer.</desc>
<text class="h" x="14" y="22">&quot;1 2 + 3 * 4 -&quot; step by step</text>
<rect class="bx" x="23" y="38" width="40" height="28" rx="4"/>
<text class="mono" x="43" y="57" text-anchor="middle">1</text>
<rect class="bx" x="23" y="120" width="40" height="28" rx="4"/>
<text class="mono" x="43" y="139" text-anchor="middle">1</text>
<path class="ln" d="M18,152 H68"/>
<rect class="bx" x="82" y="38" width="40" height="28" rx="4"/>
<text class="mono" x="102" y="57" text-anchor="middle">2</text>
<rect class="bx" x="82" y="120" width="40" height="28" rx="4"/>
<text class="mono" x="102" y="139" text-anchor="middle">1</text>
<rect class="bx" x="82" y="90" width="40" height="28" rx="4"/>
<text class="mono" x="102" y="109" text-anchor="middle">2</text>
<path class="ln" d="M77,152 H127"/>
<rect class="bxa" x="141" y="38" width="40" height="28" rx="4"/>
<text class="mono" x="161" y="57" text-anchor="middle">+</text>
<rect class="bxo" x="141" y="120" width="40" height="28" rx="4"/>
<text class="mono" x="161" y="139" text-anchor="middle">3</text>
<path class="ln" d="M136,152 H186"/>
<text class="s m" x="161" y="172" text-anchor="middle">1+2</text>
<rect class="bx" x="200" y="38" width="40" height="28" rx="4"/>
<text class="mono" x="220" y="57" text-anchor="middle">3</text>
<rect class="bx" x="200" y="120" width="40" height="28" rx="4"/>
<text class="mono" x="220" y="139" text-anchor="middle">3</text>
<rect class="bx" x="200" y="90" width="40" height="28" rx="4"/>
<text class="mono" x="220" y="109" text-anchor="middle">3</text>
<path class="ln" d="M195,152 H245"/>
<rect class="bxa" x="259" y="38" width="40" height="28" rx="4"/>
<text class="mono" x="279" y="57" text-anchor="middle">×</text>
<rect class="bxo" x="259" y="120" width="40" height="28" rx="4"/>
<text class="mono" x="279" y="139" text-anchor="middle">9</text>
<path class="ln" d="M254,152 H304"/>
<text class="s m" x="279" y="172" text-anchor="middle">3×3</text>
<rect class="bx" x="318" y="38" width="40" height="28" rx="4"/>
<text class="mono" x="338" y="57" text-anchor="middle">4</text>
<rect class="bx" x="318" y="120" width="40" height="28" rx="4"/>
<text class="mono" x="338" y="139" text-anchor="middle">9</text>
<rect class="bx" x="318" y="90" width="40" height="28" rx="4"/>
<text class="mono" x="338" y="109" text-anchor="middle">4</text>
<path class="ln" d="M313,152 H363"/>
<rect class="bxa" x="377" y="38" width="40" height="28" rx="4"/>
<text class="mono" x="397" y="57" text-anchor="middle">−</text>
<rect class="bxo" x="377" y="120" width="40" height="28" rx="4"/>
<text class="mono" x="397" y="139" text-anchor="middle">5</text>
<path class="ln" d="M372,152 H422"/>
<text class="s m" x="397" y="172" text-anchor="middle">9−4</text>
<text class="s ok" x="14" y="200">answer: the one value left = 5</text>
</svg>
<figcaption>Numbers grow the stack; each operator turns the top two values into one, and the last value left is the answer.</figcaption>
</figure>

**Medium (the long one, →22):** `["10","6","9","3","+","-11","*","/","*","17","+","5","+"]`:
```
= ((10 * (6 / ((9 + 3) * -11))) + 17) + 5
= ((10 * (6 / (12 * -11))) + 17) + 5
= ((10 * (6 / -132)) + 17) + 5
= ((10 * 0) + 17) + 5        # 6 / -132 truncates to 0
= (0 + 17) + 5 = 22
```
This stress test is where the two subtleties both bite: the `(9+3)*-11 = -132` makes `6 / -132` a **negative** division that must **truncate toward zero** (→ 0, not −1), and every `*`/`/` must respect the `a op b` left-to-right order.

<figure class="dg">
<svg viewBox="0 0 440 408" role="img" aria-label="Stack after each of the 13 tokens: 10; 10 6; 10 6 9; 10 6 9 3; then + gives 10 6 12; push -11; * gives 10 6 -132; / gives 10 0 because 6 / -132 truncates to 0; * gives 0; push 17; + gives 17; push 5; + gives 22."><title>Stack after each of the 13 tokens: 10; 10 6; 10 6 9; 10 6 9 3; then + gives 10 6 12; push -11; * gives 10 6 -132; / gives 10 0 because 6 / -132 truncates to 0; * gives 0; push 17; + gives 17; push 5; + gives 22.</title><desc>The stack never holds more than 4 values; the one risky step is 6 / -132, which must truncate to 0, giving 22 at the end.</desc>
<text class="h" x="14" y="22">The long one: 13 tokens → 22</text>
<text class="s m" x="14" y="46">token</text>
<text class="s m" x="84" y="46">stack (bottom → top)</text>
<text class="s m" x="300" y="46">op</text>
<text class="s mono" x="14" y="72">10</text>
<rect class="bx" x="84" y="56" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="71.5" text-anchor="middle">10</text>
<text class="s mono" x="14" y="98">6</text>
<rect class="bx" x="84" y="82" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="97.5" text-anchor="middle">10</text>
<rect class="bx" x="134" y="82" width="48" height="22" rx="4"/>
<text class="s mono" x="158" y="97.5" text-anchor="middle">6</text>
<text class="s mono" x="14" y="124">9</text>
<rect class="bx" x="84" y="108" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="123.5" text-anchor="middle">10</text>
<rect class="bx" x="134" y="108" width="48" height="22" rx="4"/>
<text class="s mono" x="158" y="123.5" text-anchor="middle">6</text>
<rect class="bx" x="184" y="108" width="48" height="22" rx="4"/>
<text class="s mono" x="208" y="123.5" text-anchor="middle">9</text>
<text class="s mono" x="14" y="150">3</text>
<rect class="bx" x="84" y="134" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="149.5" text-anchor="middle">10</text>
<rect class="bx" x="134" y="134" width="48" height="22" rx="4"/>
<text class="s mono" x="158" y="149.5" text-anchor="middle">6</text>
<rect class="bx" x="184" y="134" width="48" height="22" rx="4"/>
<text class="s mono" x="208" y="149.5" text-anchor="middle">9</text>
<rect class="bx" x="234" y="134" width="48" height="22" rx="4"/>
<text class="s mono" x="258" y="149.5" text-anchor="middle">3</text>
<text class="s mono ac" x="14" y="176">+</text>
<rect class="bx" x="84" y="160" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="175.5" text-anchor="middle">10</text>
<rect class="bx" x="134" y="160" width="48" height="22" rx="4"/>
<text class="s mono" x="158" y="175.5" text-anchor="middle">6</text>
<rect class="bxa" x="184" y="160" width="48" height="22" rx="4"/>
<text class="s mono" x="208" y="175.5" text-anchor="middle">12</text>
<text class="s mono m" x="300" y="176">9+3</text>
<text class="s mono" x="14" y="202">−11</text>
<rect class="bx" x="84" y="186" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="201.5" text-anchor="middle">10</text>
<rect class="bx" x="134" y="186" width="48" height="22" rx="4"/>
<text class="s mono" x="158" y="201.5" text-anchor="middle">6</text>
<rect class="bx" x="184" y="186" width="48" height="22" rx="4"/>
<text class="s mono" x="208" y="201.5" text-anchor="middle">12</text>
<rect class="bx" x="234" y="186" width="48" height="22" rx="4"/>
<text class="s mono" x="258" y="201.5" text-anchor="middle">−11</text>
<text class="s mono ac" x="14" y="228">×</text>
<rect class="bx" x="84" y="212" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="227.5" text-anchor="middle">10</text>
<rect class="bx" x="134" y="212" width="48" height="22" rx="4"/>
<text class="s mono" x="158" y="227.5" text-anchor="middle">6</text>
<rect class="bxa" x="184" y="212" width="48" height="22" rx="4"/>
<text class="s mono" x="208" y="227.5" text-anchor="middle">−132</text>
<text class="s mono m" x="300" y="228">12×−11</text>
<text class="s mono ac" x="14" y="254">/</text>
<rect class="bx" x="84" y="238" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="253.5" text-anchor="middle">10</text>
<rect class="bxw" x="134" y="238" width="48" height="22" rx="4"/>
<text class="s mono" x="158" y="253.5" text-anchor="middle">0</text>
<text class="s mono wa" x="300" y="254">6/−132 → 0</text>
<text class="s mono ac" x="14" y="280">×</text>
<rect class="bxa" x="84" y="264" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="279.5" text-anchor="middle">0</text>
<text class="s mono m" x="300" y="280">10×0</text>
<text class="s mono" x="14" y="306">17</text>
<rect class="bx" x="84" y="290" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="305.5" text-anchor="middle">0</text>
<rect class="bx" x="134" y="290" width="48" height="22" rx="4"/>
<text class="s mono" x="158" y="305.5" text-anchor="middle">17</text>
<text class="s mono ac" x="14" y="332">+</text>
<rect class="bxa" x="84" y="316" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="331.5" text-anchor="middle">17</text>
<text class="s mono m" x="300" y="332">0+17</text>
<text class="s mono" x="14" y="358">5</text>
<rect class="bx" x="84" y="342" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="357.5" text-anchor="middle">17</text>
<rect class="bx" x="134" y="342" width="48" height="22" rx="4"/>
<text class="s mono" x="158" y="357.5" text-anchor="middle">5</text>
<text class="s mono ac" x="14" y="384">+</text>
<rect class="bxo" x="84" y="368" width="48" height="22" rx="4"/>
<text class="s mono" x="108" y="383.5" text-anchor="middle">22</text>
<text class="s mono m" x="300" y="384">17+5</text>
</svg>
<figcaption>The stack never holds more than 4 values; the one risky step is 6 / -132, which must truncate to 0, giving 22 at the end.</figcaption>
</figure>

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

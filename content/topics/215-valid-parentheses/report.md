# 215 — Valid parentheses matching

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Given a string `s` of only the bracket characters `'('`, `')'`, `'{'`, `'}'`, `'['`, `']'`, decide whether it is a **valid** (well-parenthesized / balanced) string. The three rules (AlgoMonster: https://algo.monster/liteproblems/20):
1. **Same Type Matching:** "Every opening bracket must be closed by a bracket of the same type. `'('` must be closed by `')'`, not by `']'` or `'}'`."
2. **Correct Order:** "If you open bracket A then bracket B, you must close B before closing A. `\"([)]\"` is invalid because the brackets are not closed in the correct order."
3. **Complete Pairing:** "Every closing bracket must have a corresponding opening bracket that comes before it, and every opening bracket must have a corresponding closing bracket."
Examples: `"()"` ✓, `"()[]{}"` ✓ (several in a row), `"([{}])"` ✓ (proper nesting), `"(]"` ✗ (type mismatch), `"([)]"` ✗ (wrong order), `"((("` ✗ (unclosed). Valid iff `(`-`/`{`/`[` match `)`/`}`/`]` **in LIFO order**.

Formally, what you're validating is a **Dyck word** — "a balanced string of brackets," a member of the **Dyck language** (named after Walther von Dyck), "the simplest, Dyck-1, uses just two matching brackets" (Wikipedia: https://en.wikipedia.org/wiki/Balanced_parentheses). This is the formal home of "valid parentheses."

## Why a stack — and why not a counter

The core fact: "Each closing bracket must match the **most recent** unmatched opening one, which is exactly the LIFO matching a stack provides." (AlgoMonster.) "When you see an opening bracket like `'('`, you need to remember it and wait for its matching closing bracket `')'`. But here's the key insight: if there are nested brackets, the **most recently opened** bracket must be closed first before we can close the brackets that came before it. This 'last opened, first closed' pattern is exactly how a stack works." (AlgoMonster.)

The naive "just count opens and closes" **fails** (Hello Interview: https://www.hellointerview.com/learn/code/stack/valid-parentheses): "You might wonder if we can avoid the stack and just count brackets. **We can't — counting only tells us that the *number* of opens and closes match, not that they're *properly nested*.** For example, `([)]` has equal opens and closes, but the brackets **interleave instead of nesting. Only a stack can catch that, which is why this problem requires O(n) space.**" Wikipedia's typed-Dyck section says it formally: well-parenthesized words "one can read the word from left to right, **push every opening delimiter on the stack, and whenever we reach a closing delimiter then we must be able to pop the matching opening delimiter from the top of the stack**," and explicitly: "**the counting algorithm above does not generalise**" to multiple delimiters. So the stack is *required*, not just convenient — and so is O(n) space.

<figure class="dg">
<svg viewBox="0 0 440 262" role="img" aria-label="The string ([)] checked two ways. A counter sees 2 opens and 2 closes and wrongly says valid. A stack holds ( then [ ; when ) arrives the top is [ , not ( , so it reports invalid."><title>The string ([)] checked two ways. A counter sees 2 opens and 2 closes and wrongly says valid. A stack holds ( then [ ; when ) arrives the top is [ , not ( , so it reports invalid.</title><desc>Counts match in ([)], so a counter is fooled; the stack sees that ) meets [ on top and rejects.</desc>
<defs><marker id="d214aw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">Why a counter is not enough: &quot;([)]&quot;</text>
<rect class="bx" x="152" y="38" width="30" height="30" rx="4"/>
<text class="mono" x="167" y="58" text-anchor="middle">(</text>
<rect class="bx" x="186" y="38" width="30" height="30" rx="4"/>
<text class="mono" x="201" y="58" text-anchor="middle">[</text>
<rect class="bxw" x="220" y="38" width="30" height="30" rx="4"/>
<text class="mono" x="235" y="58" text-anchor="middle">)</text>
<rect class="bx" x="254" y="38" width="30" height="30" rx="4"/>
<text class="mono" x="269" y="58" text-anchor="middle">]</text>
<text class="s m" x="167" y="84" text-anchor="middle">0</text>
<text class="s m" x="201" y="84" text-anchor="middle">1</text>
<text class="s m" x="235" y="84" text-anchor="middle">2</text>
<text class="s m" x="269" y="84" text-anchor="middle">3</text>
<path class="gr" d="M220,98 V250"/>
<text class="h" x="14" y="118">counter</text>
<text class="s mono" x="14" y="146">opens  = 2</text>
<text class="s mono" x="14" y="168">closes = 2</text>
<text class="s mono wa" x="14" y="196">2 == 2 → &quot;valid&quot;</text>
<text class="s wa" x="14" y="220">wrong: they interleave</text>
<text class="h" x="236" y="118">stack</text>
<rect class="bx" x="250" y="196" width="50" height="28" rx="4"/>
<text class="mono" x="275" y="215" text-anchor="middle">(</text>
<rect class="bxa" x="250" y="166" width="50" height="28" rx="4"/>
<text class="mono" x="275" y="185" text-anchor="middle">[</text>
<path class="ln" d="M246,226 H304"/>
<text class="s m" x="275" y="244" text-anchor="middle">after 0, 1</text>
<rect class="bxw" x="360" y="166" width="40" height="28" rx="4"/>
<text class="mono" x="380" y="185" text-anchor="middle">)</text>
<path class="lw" d="M358,180 H302" marker-end="url(#d214aw)"/>
<text class="s mono wa" x="318" y="150">top [ ≠ (</text>
<text class="s ok" x="426" y="214" text-anchor="end">invalid</text>
<text class="s ok" x="426" y="232" text-anchor="end">at index 2</text>
</svg>
<figcaption>Counts match in ([)], so a counter is fooled; the stack sees that ) meets [ on top and rejects.</figcaption>
</figure>

## The two matching styles (same method, two code forms)

Both styles use the same skeleton — **push openers; on a closer, check empty then pop-and-compare against the top; end with an empty stack.** They differ only in *how* "matches" is expressed.

**Style A — set of pairs + concatenation (AlgoMonster).** Store the three valid pairs as strings `{'()', '[]', '{}'}` and check `top + closer`:
```python
def isValid(self, s):
    stk = []
    d = {'()', '[]', '{}'}
    for c in s:
        if c in '({[':
            stk.append(c)
        else:
            if not stk or stk[-1] + c not in d:
                return False
            stk.pop()
    return not stk
```
"The solution cleverly stores valid pairs as strings like `'()'`, `'[]'`, `'{}'` in a set, then checks if the popped opening bracket combined with the current closing bracket forms a valid pair by concatenating them and checking membership in this set." (AlgoMonster.)

**Style B — `close → open` mapping (NeetCode / AlgoMap / Hello Interview).** Map each closer to its opener and compare the popped top to the expected opener:
```python
def isValid(self, s):
    stk = []
    mapping = {")": "(", "}": "{", "]": "["}   # closing -> opening
    for c in s:
        if c in mapping:
            if not stk or stack[-1] != mapping[c]:
                return False
            stk.pop()
        else:
            stk.append(c)
    return not stk
```
NeetCode's Python: `closeToOpen = { ")" : "(", "]" : "[", "}" : "{" }` then `if c in closeToOpen: if stack and stack[-1] == closeToOpen[c]: stack.pop() else: return False; else: stack.append(c)`. AlgoMap gives the identical form in **C++** (`unordered_map<char,char>`, `stk.top()`, `stk.empty()`), **Java** (`HashMap`, `Stack<Character>`, `stk.peek()`-less `pop()`), and **JavaScript** (`{')':'(', '}':'{', ']':'['}`, `stk.length`).

## The worked example (AlgoMonster, `s = "{[()}"`... the valid `"([{}])"` family — `"{[()]}"`)

- char 1 `'{'` → opener → push. Stack `['{']`
- char 2 `'['` → opener → push. Stack `['{', '[']`
- char 3 `'('` → opener → push. Stack `['{', '[', '(']`
- char 4 `')'` → closer → top is `'('`; `'(' + ')' = '()'` in `d` ✓ → pop. Stack `['{', '[']`
- char 5 `']'` → closer → top is `'['`; `[]` ✓ → pop. Stack `['{']`
- char 6 `'}'` → closer → top is `'{'`; `{}` ✓ → pop. Stack `[]`
- final: `not stk` → **True** (valid).

<figure class="dg">
<svg viewBox="0 0 440 266" role="img" aria-label="Trace of {[()]}. Push {, push [, push (; then ) pops (, ] pops [, } pops {. Stack sizes are 1, 2, 3, 2, 1, 0. The stack ends empty, so the string is valid."><title>Trace of {[()]}. Push {, push [, push (; then ) pops (, ] pops [, } pops {. Stack sizes are 1, 2, 3, 2, 1, 0. The stack ends empty, so the string is valid.</title><desc>Each closer pops its own opener off the top; the stack size is the nesting depth and ends at 0, so the string is valid.</desc>
<text class="h" x="14" y="22">Trace of &quot;{[()]}&quot;</text>
<rect class="bxa" x="32" y="36" width="34" height="30" rx="4"/>
<text class="mono" x="49" y="56" text-anchor="middle">{</text>
<text class="s ac" x="49" y="86" text-anchor="middle">push</text>
<rect class="bx" x="32" y="156" width="34" height="24" rx="4"/>
<text class="mono" x="49" y="173" text-anchor="middle">{</text>
<path class="ln" d="M25,184 H73"/>
<text class="mono" x="49" y="204" text-anchor="middle">1</text>
<rect class="bxa" x="102" y="36" width="34" height="30" rx="4"/>
<text class="mono" x="119" y="56" text-anchor="middle">[</text>
<text class="s ac" x="119" y="86" text-anchor="middle">push</text>
<rect class="bx" x="102" y="156" width="34" height="24" rx="4"/>
<text class="mono" x="119" y="173" text-anchor="middle">{</text>
<rect class="bx" x="102" y="130" width="34" height="24" rx="4"/>
<text class="mono" x="119" y="147" text-anchor="middle">[</text>
<path class="ln" d="M95,184 H143"/>
<text class="mono" x="119" y="204" text-anchor="middle">2</text>
<rect class="bxa" x="172" y="36" width="34" height="30" rx="4"/>
<text class="mono" x="189" y="56" text-anchor="middle">(</text>
<text class="s ac" x="189" y="86" text-anchor="middle">push</text>
<rect class="bx" x="172" y="156" width="34" height="24" rx="4"/>
<text class="mono" x="189" y="173" text-anchor="middle">{</text>
<rect class="bx" x="172" y="130" width="34" height="24" rx="4"/>
<text class="mono" x="189" y="147" text-anchor="middle">[</text>
<rect class="bx" x="172" y="104" width="34" height="24" rx="4"/>
<text class="mono" x="189" y="121" text-anchor="middle">(</text>
<path class="ln" d="M165,184 H213"/>
<text class="mono" x="189" y="204" text-anchor="middle">3</text>
<rect class="bxo" x="242" y="36" width="34" height="30" rx="4"/>
<text class="mono" x="259" y="56" text-anchor="middle">)</text>
<text class="s ok" x="259" y="86" text-anchor="middle">pop ()</text>
<rect class="bx" x="242" y="156" width="34" height="24" rx="4"/>
<text class="mono" x="259" y="173" text-anchor="middle">{</text>
<rect class="bx" x="242" y="130" width="34" height="24" rx="4"/>
<text class="mono" x="259" y="147" text-anchor="middle">[</text>
<path class="ln" d="M235,184 H283"/>
<text class="mono" x="259" y="204" text-anchor="middle">2</text>
<rect class="bxo" x="312" y="36" width="34" height="30" rx="4"/>
<text class="mono" x="329" y="56" text-anchor="middle">]</text>
<text class="s ok" x="329" y="86" text-anchor="middle">pop []</text>
<rect class="bx" x="312" y="156" width="34" height="24" rx="4"/>
<text class="mono" x="329" y="173" text-anchor="middle">{</text>
<path class="ln" d="M305,184 H353"/>
<text class="mono" x="329" y="204" text-anchor="middle">1</text>
<rect class="bxo" x="382" y="36" width="34" height="30" rx="4"/>
<text class="mono" x="399" y="56" text-anchor="middle">}</text>
<text class="s ok" x="399" y="86" text-anchor="middle">pop {}</text>
<path class="ln" d="M375,184 H423"/>
<text class="mono" x="399" y="204" text-anchor="middle">0</text>
<text class="s m" x="14" y="226">numbers = stack size = nesting depth</text>
<text class="s ok" x="14" y="254">end: stack empty → True</text>
</svg>
<figcaption>Each closer pops its own opener off the top; the stack size is the nesting depth and ends at 0, so the string is valid.</figcaption>
</figure>

The failure example (AlgoMonster, `"([)]"`): `'('` push → `['(']`; `'['` push → `['(', '[']`; `')'` → "this should match with `'('`, but the top of stack is `'['` - **mismatch!** ... This immediately tells us the string is invalid because we're trying to close `'('` before closing `'['`."

## Brute force baseline (NeetCode) — and why O(n) wins

NeetCode (https://neetcode.io/solutions/valid-parentheses) gives an O(n²) baseline: "repeatedly **remove** all occurrences of `'()'`, `'{}'`, `'[]'` until none remain; if the string is empty, return true." Python: `while '()' in s or '{}' in s or '[]' in s: s = s.replace('()',''); s = s.replace('{}',''); s = s.replace('[]','') ; return s == ''`. Hint 1: "This would result in an **O(n^2)** solution. Can we think of a better approach? Perhaps a data structure could help." The stack is that data structure — O(n) time, O(n) space.

<figure class="dg">
<svg viewBox="0 0 440 232" role="img" aria-label="Brute force on ([{}]). Loop 1 removes {} to get ([]), then removes [] to get (). Loop 2 removes () to get the empty string, so it is valid. Each replace scans the whole string again."><title>Brute force on ([{}]). Loop 1 removes {} to get ([]), then removes [] to get (). Loop 2 removes () to get the empty string, so it is valid. Each replace scans the whole string again.</title><desc>The brute force deletes inner pairs and rescans the string each time; deep nesting needs many rescans, so it is O(n²).</desc>
<text class="h" x="14" y="22">Brute force: delete pairs until none left</text>
<rect class="bx" x="60" y="40" width="30" height="30" rx="4"/>
<text class="mono" x="75" y="60" text-anchor="middle">(</text>
<rect class="bx" x="94" y="40" width="30" height="30" rx="4"/>
<text class="mono" x="109" y="60" text-anchor="middle">[</text>
<rect class="bxw" x="128" y="40" width="30" height="30" rx="4"/>
<text class="mono" x="143" y="60" text-anchor="middle">{</text>
<rect class="bxw" x="162" y="40" width="30" height="30" rx="4"/>
<text class="mono" x="177" y="60" text-anchor="middle">}</text>
<rect class="bx" x="196" y="40" width="30" height="30" rx="4"/>
<text class="mono" x="211" y="60" text-anchor="middle">]</text>
<rect class="bx" x="230" y="40" width="30" height="30" rx="4"/>
<text class="mono" x="245" y="60" text-anchor="middle">)</text>
<text class="s wa" x="426" y="60" text-anchor="end">loop 1: drop {}</text>
<rect class="bx" x="60" y="82" width="30" height="30" rx="4"/>
<text class="mono" x="75" y="102" text-anchor="middle">(</text>
<rect class="bxw" x="94" y="82" width="30" height="30" rx="4"/>
<text class="mono" x="109" y="102" text-anchor="middle">[</text>
<rect class="bxw" x="128" y="82" width="30" height="30" rx="4"/>
<text class="mono" x="143" y="102" text-anchor="middle">]</text>
<rect class="bx" x="162" y="82" width="30" height="30" rx="4"/>
<text class="mono" x="177" y="102" text-anchor="middle">)</text>
<text class="s wa" x="426" y="102" text-anchor="end">loop 1: drop []</text>
<rect class="bxw" x="60" y="124" width="30" height="30" rx="4"/>
<text class="mono" x="75" y="144" text-anchor="middle">(</text>
<rect class="bxw" x="94" y="124" width="30" height="30" rx="4"/>
<text class="mono" x="109" y="144" text-anchor="middle">)</text>
<text class="s wa" x="426" y="144" text-anchor="end">loop 2: drop ()</text>
<text class="s m" x="60" y="186">(empty)</text>
<text class="s ok" x="426" y="186" text-anchor="end">&quot;&quot; → valid</text>
<text class="s m" x="14" y="222">each replace rescans the string: O(n) × many loops</text>
</svg>
<figcaption>The brute force deletes inner pairs and rescans the string each time; deep nesting needs many rescans, so it is O(n²).</figcaption>
</figure>

## Complexity

- **Time O(n)** — one pass, constant work per character (AlgoMonster: "we traverse the string once").
- **Space O(n)** worst case — all openers get pushed (`"(((((("` holds all n); the pair set / mapping is O(1). (AlgoMonster / NeetCode.)
- The stack's *size at any point* equals the current nesting **depth**; Wikipedia notes depth = "the maximal depth reached," and each opener +1, closer −1.

## The pitfalls (the bugs that sink submitted solutions)

| # | Bug (source) | Failure | Fix |
|---|---|---|---|
| 1 | **Pop on an empty stack** (AlgoMonster #1, NeetCode #1) | `")("` → first `')'` with empty stack → `IndexError: pop from empty list` | `if not stk or ...` — check empty *before* peek/pop |
| 2 | **Forgot the final empty check** (AlgoMonster #3, NeetCode #2) | `"((("` returns `True` — unclosed openers pass | `return not stk`, not `return True` |
| 3 | **Mapping direction reversed** (NeetCode #3) | `{'(':')',...}` and looking up the *closer* as a key → wrong/missing | `closeToOpen = {')':'(', ']':'[', '}':'{'}` — closer→opener |
| 4 | **Queue instead of stack** (NeetCode #4) | LIFO is required; a queue pops the *oldest*, so nesting order breaks | Use a stack |

Plus AlgoMonster's style note: the set-concatenation form (`stk[-1]+c in d`) and the mapping form are both correct; pick one and stay consistent — the set form hides the opener/closer direction in a membership check, the mapping form makes the direction explicit.

## The formal layer (why it's "context-free" and the count is Catalan)

- It's a **context-free language**: "The Dyck language is generated by the context-free grammar with a single non-terminal *S*, and the production: ***S* → *ε* | "[" *S* "]" *S*." (Wikipedia.) This recursive wrap-and-concatenate structure is exactly what LIFO nesting enforces — which is *why* a stack (recursion's runtime home) is the right tool, and not a counter.
- The **typed** version (multiple delimiters — LeetCode 20's case) is *defined* by the stack procedure: "read the word from left to right, push every opening delimiter on the stack, and whenever we reach a closing delimiter then we must be able to pop the matching opening delimiter from the top of the stack." (Wikipedia.)
- The count: "The number of distinct Dyck words with exactly n pairs of parentheses is the n-th **Catalan number**." So the validator is checking membership in a set of size C_n.
- Caveat: the Wikipedia "Balanced parentheses" page redirects to "Dyck language," and that page carries a Wikipedia **"reliance on a single source"** maintenance banner — the definitions are standard, but the page itself is under-cited (noted in the note).

## The single fact

**Valid parentheses is the canonical *LIFO matching* problem: read left to right, push every opener, and on a closer verify the top is its matching opener (via a set of pairs or a close→open map), popping on a match — the string is valid iff no mismatch occurs *and* the stack is empty at the end. It is O(n) time / O(n) space, and the space is not avoidable because counting only checks counts, not nesting (`([)]` has balanced counts but interleaves, not nests — "only a stack can catch that"). Formally, a valid string is a **Dyck word**, a member of a **context-free language** (`S → ε | [ S ] S`), and the stack push/pop procedure is the *definition* of the typed multi-delimiter case. The four bugs are: popping an empty stack, forgetting the final empty check, reversing the mapping direction, and reaching for a queue instead of a stack. This is the bridge problem into the Stack pattern family (Hello Interview's stack page lists it alongside Decode String, Longest Valid Parentheses, and Monotonic Stack) and it *is* the engine of "string parsing" — the next item, 216 "Min stack design," is the direct sibling that adds a query (`get_max`) on top of the same push/pop discipline.**

## What is still missing
- A **longest-valid-parentheses (LeetCode 32)** treatment — flagged as the sibling in Hello Interview's Stack page, not implemented here. (Next lane.)
- A **monotonic-stack** worked example (Daily Temperatures / Largest Rectangle in Histogram are Hello Interview's siblings) — out of scope for this item.
- A **Catalan-number** worked count for small n (C_0..C_3 = 1,1,2,5) to tie the "count is Catalan" claim to concrete strings. (Lab work.)
- The next item: 216 "Min stack design."

## Next targets
- Item 216: "Min stack design" (LeetCode 155)
- Item 217 onward: continue the stack/queue lane.

# 114 — Debugging shape problems and common mistakes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

When a shape error strikes, the first step is to print `a.shape`, `b.shape`, and the operation, then align shapes from the right and decide the intended alignment. The three fix primitives are `[:, None]` or `np.expand_dims` to add an axis, `squeeze(axis=...)` to remove a size-1 axis (never bare `squeeze`, which can drop what you meant to keep), and `transpose`/`moveaxis` to fix swapped axes. A missing `keepdims=True` on a row-wise reduction returns a shape that can't broadcast back — the matching shape is the signature of that omission. The symptom patterns are diagnostic: the right-aligned mismatch `ValueError: operands could not be broadcast together with shapes (3,4) (4,3)` labels the axis conflict in the last position; a result of shape `(4,3)` where `(3,4)` was expected means an operand was transposed earlier; `v.T` returns an unchanged `(3,)` — the 1-D vector trap, one axis, no swap to do; `reshape` gave a legal array with wrong content meaning — an axis-order problem, use `transpose` not `reshape`; reduced the feature axis instead of the token axis — name the axis before calling `mean`; `code works with x[0] but breaks on real batches` — dropped the batch axis during indexing; and the advanced-indexing rule: mixed basic and advanced indexing broadcasts the advanced indices and puts their shape at the front of the result. The test props: use `np.arange(24).reshape(2,3,4)` (every element unique) and a one-assertion check to capture transforms. Label shape as meaning — printing `.shape` before the failing line is the habit.

## Deep reads

### Source 1: TheLinuxCode — how to fix broadcasting errors
**URL:** https://thelinuxcode.com/how-to-fix-valueerror-operands-could-not-be-broadcast-together-with-shapes-in-numpy/
**Author:** TheLinuxCode

- "What the error actually means: you tried to line up a `(3, 2)` array with a `(2, 3)` array for an elementwise operation, but there's no legal broadcast alignment. ... NumPy aligns shapes from the right (trailing dimensions). That single fact explains most surprises."
- "My fastest debugging loop: see shapes, then force alignment. ... I don't start by guessing reshapes. I start by answering three questions: 1) What is each array supposed to represent? 2) Which axes correspond to which concepts (batch, time, features, height/width, channels)? 3) For an elementwise op, which axes must match?"
- "The fix: reshape bias to `(32, 1)` ... `per sample bias[:, None]`. My rule of thumb: if the vector length matches the last axis, you're fine; if it matches the first axis, you probably need `[:, None]`."
- "3) Remove 'accidental' size-1 axes with `squeeze` (carefully) ... 'I specify `axis=` with `squeeze` whenever I can. A bare `squeeze()` might remove a dimension you expected to keep, and then your code "works" but changes meaning.'"
- "4) Reorder axes with `transpose` / `moveaxis` ... 'A lot of broadcasting errors are really "axes are in a different order than I thought."'"
- The NCHW per-channel fix: "mean_nchw = mean.reshape(1, 3, 1, 1) ... the standard way to apply per-channel parameters across spatial axes."
- Checklist: "1) Print `a.shape`, `b.shape`, and the operation. 2) Align shapes from the right on paper. 3) Identify the first axis from the right that conflicts. 4) Decide the intended alignment. 5) If shapes are transposed semantically, reorder axes. 6) If you meant linear algebra, switch to `@` or `einsum`. 7) Add a one-line assertion so you don't fight the same bug twice."

### Source 2: HowToCodePage — reading broadcast and axis errors
**URL:** https://howtocodepage.com/learn/numpy/numpy-debugging-pitfalls/
**Author:** HowToCodePage

- "The message `operands could not be broadcast together with shapes (3,4) (4,3)` is a complete diagnosis if you read it the right way: NumPy aligns shapes from the right and finds `4` against `3` in the last position. Fix the shape, not the operator."
- "```a = np.ones((3, 4)); b = np.ones((4, 3)); a + b        # ValueError: shapes (3,4) and (4,3) are not aligned```"
- "```a + np.ones((3,))        # fails: compare 4 with 3``` ... `v = np.ones(3); a + v[:, None]           # (3,1) broadcasts against (3,4): rows`"

<figure class="dg">
<svg viewBox="0 0 420 206" role="img" aria-label="Left: a of shape (3,4) plus v of shape (3,). v lines up with the last axis of length 4, so 4 against 3 fails. Right: v[:, None] has shape (3,1); it stretches across the 4 columns, so row i gets vi."><title>Left: a of shape (3,4) plus v of shape (3,). v lines up with the last axis of length 4, so 4 against 3 fails. Right: v[:, None] has shape (3,1); it stretches across the 4 columns, so row i gets vi.</title><desc>A (3,) vector lines up with the last axis and fails; v[:, None] makes it a column that stretches across each row.</desc>
<text class="s mono wa" x="105" y="24" text-anchor="middle">a + v</text>
<text class="s mono m" x="105" y="42" text-anchor="middle">(3,4) + (3,)</text>
<rect class="bx" x="57" y="54" width="24" height="24"/>
<rect class="bx" x="81" y="54" width="24" height="24"/>
<rect class="bx" x="105" y="54" width="24" height="24"/>
<rect class="bx" x="129" y="54" width="24" height="24"/>
<rect class="bx" x="57" y="78" width="24" height="24"/>
<rect class="bx" x="81" y="78" width="24" height="24"/>
<rect class="bx" x="105" y="78" width="24" height="24"/>
<rect class="bx" x="129" y="78" width="24" height="24"/>
<rect class="bx" x="57" y="102" width="24" height="24"/>
<rect class="bx" x="81" y="102" width="24" height="24"/>
<rect class="bx" x="105" y="102" width="24" height="24"/>
<rect class="bx" x="129" y="102" width="24" height="24"/>
<rect class="bx dash" x="57" y="136" width="24" height="24"/>
<text class="s mono m" x="69" y="152.32" text-anchor="middle">?</text>
<rect class="bxw" x="81" y="136" width="24" height="24"/>
<text class="s mono" x="93" y="152.32" text-anchor="middle">v0</text>
<rect class="bxw" x="105" y="136" width="24" height="24"/>
<text class="s mono" x="117" y="152.32" text-anchor="middle">v1</text>
<rect class="bxw" x="129" y="136" width="24" height="24"/>
<text class="s mono" x="141" y="152.32" text-anchor="middle">v2</text>
<text class="s wa" x="105" y="182" text-anchor="middle">4 vs 3: ValueError</text>
<text class="s mono ac" x="315" y="24" text-anchor="middle">a + v[:, None]</text>
<text class="s mono m" x="315" y="42" text-anchor="middle">(3,4) + (3,1)</text>
<rect class="bxo" x="237" y="54" width="24" height="24"/>
<text class="s mono" x="249" y="70.32" text-anchor="middle">v0</text>
<rect class="bx dash" x="267" y="54" width="24" height="24"/>
<text class="s mono m" x="279" y="70.32" text-anchor="middle">v0</text>
<rect class="bx dash" x="291" y="54" width="24" height="24"/>
<text class="s mono m" x="303" y="70.32" text-anchor="middle">v0</text>
<rect class="bx dash" x="315" y="54" width="24" height="24"/>
<text class="s mono m" x="327" y="70.32" text-anchor="middle">v0</text>
<rect class="bx dash" x="339" y="54" width="24" height="24"/>
<text class="s mono m" x="351" y="70.32" text-anchor="middle">v0</text>
<rect class="bxo" x="237" y="78" width="24" height="24"/>
<text class="s mono" x="249" y="94.32" text-anchor="middle">v1</text>
<rect class="bx dash" x="267" y="78" width="24" height="24"/>
<text class="s mono m" x="279" y="94.32" text-anchor="middle">v1</text>
<rect class="bx dash" x="291" y="78" width="24" height="24"/>
<text class="s mono m" x="303" y="94.32" text-anchor="middle">v1</text>
<rect class="bx dash" x="315" y="78" width="24" height="24"/>
<text class="s mono m" x="327" y="94.32" text-anchor="middle">v1</text>
<rect class="bx dash" x="339" y="78" width="24" height="24"/>
<text class="s mono m" x="351" y="94.32" text-anchor="middle">v1</text>
<rect class="bxo" x="237" y="102" width="24" height="24"/>
<text class="s mono" x="249" y="118.32" text-anchor="middle">v2</text>
<rect class="bx dash" x="267" y="102" width="24" height="24"/>
<text class="s mono m" x="279" y="118.32" text-anchor="middle">v2</text>
<rect class="bx dash" x="291" y="102" width="24" height="24"/>
<text class="s mono m" x="303" y="118.32" text-anchor="middle">v2</text>
<rect class="bx dash" x="315" y="102" width="24" height="24"/>
<text class="s mono m" x="327" y="118.32" text-anchor="middle">v2</text>
<rect class="bx dash" x="339" y="102" width="24" height="24"/>
<text class="s mono m" x="351" y="118.32" text-anchor="middle">v2</text>
<text class="s ok" x="315" y="182" text-anchor="middle">1 stretches to 4: ok</text>
</svg>
<figcaption>A (3,) vector lines up with the last axis and fails; v[:, None] makes it a column that stretches across each row.</figcaption>
</figure>

- "```a.sum(axis=1).shape              # (3,)   - one value per row```"
- "```a.sum(axis=1, keepdims=True).shape  # (3,1) - keeps the axis for broadcasting```"

<figure class="dg">
<svg viewBox="0 0 420 214" role="img" aria-label="a has shape (3, 4). a.sum(axis=1) gives (3,), and a minus it fails because 4 meets 3. a.sum(axis=1, keepdims=True) gives (3, 1), and a minus it works because the 1 stretches to 4, giving (3, 4)."><title>a has shape (3, 4). a.sum(axis=1) gives (3,), and a minus it fails because 4 meets 3. a.sum(axis=1, keepdims=True) gives (3, 1), and a minus it works because the 1 stretches to 4, giving (3, 4).</title><desc>keepdims keeps the summed axis as size 1, so the result can broadcast back against the original array.</desc>
<defs><marker id="d124ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="150" y="24" width="120" height="30" rx="4"/>
<text class="s mono" x="210" y="43.32" text-anchor="middle">a (3, 4)</text>
<path class="ln" d="M190,56 L107,88" marker-end="url(#d124ba)"/>
<path class="ln" d="M230,56 L313,88" marker-end="url(#d124ba)"/>
<rect class="bx" x="20" y="90" width="175" height="30" rx="4"/>
<text class="s mono" x="107.5" y="109.32" text-anchor="middle">sum(axis=1) → (3,)</text>
<rect class="bxa" x="225" y="90" width="175" height="30" rx="4"/>
<text class="s mono" x="312.5" y="109.32" text-anchor="middle">keepdims=True → (3,1)</text>
<path class="ln" d="M107,122 V148" marker-end="url(#d124ba)"/>
<path class="ln" d="M313,122 V148" marker-end="url(#d124ba)"/>
<rect class="bxw" x="20" y="150" width="175" height="30" rx="4"/>
<text class="s mono" x="107.5" y="169.32" text-anchor="middle">a − s: ValueError</text>
<rect class="bxo" x="225" y="150" width="175" height="30" rx="4"/>
<text class="s mono" x="312.5" y="169.32" text-anchor="middle">a − s: (3, 4) ok</text>
<text class="s wa" x="107" y="200" text-anchor="middle">4 vs 3</text>
<text class="s ok" x="313" y="200" text-anchor="middle">1 stretches to 4</text>
</svg>
<figcaption>keepdims keeps the summed axis as size 1, so the result can broadcast back against the original array.</figcaption>
</figure>

- "- Print `.shape` for every operand before the failing line, not the line itself."
- "- Add `keepdims=True` when the result must broadcast against the original array."
- "- `v[:, None]` or `np.reshape` is almost always the fix for a shape mismatch."
- "- A result of shape (4, 3) where you expected (3, 4) means an operand was transposed earlier."

### Source 3: LeetLLM — common shape bugs: symptoms and fixes
**URL:** https://leetllm.com/learn/numpy-and-tensor-shapes
**Author:** LeetLLM

- "Common shape bugs: symptoms and fixes: Shape bugs become easier to fix when you name the symptom, the cause, and the correction."
- "```Symptom: ValueError: operands could not be broadcast together with shapes (2,3,4) (3,)``` → cause: 'you tried to match a token-sized vector with the feature axis' → fix: 'decide whether the smaller array should be `(D,)`, `(T, 1)`, or something else'."
- "```Symptom: output has shape (2,3) after mean, but you expected (2,4)``` → cause: 'you reduced the feature axis instead of the token axis' → fix: 'say the axis name before calling mean, then verify the kept axes'."
- "```Symptom: v.T still has shape (4,)``` → cause: 'a 1-D vector has a single axis' → fix: 'make the row or column explicit with `v[None, :]` or `v[:, None]`'."
- "```Symptom: reshape gave a legal array, but token meaning changed``` → cause: 'axis order was wrong, but you regrouped values instead of permuting axes' → fix: 'use transpose when the axis names must move'."
- "```Symptom: split heads have the right shape but attention output is garbage``` → cause: 'you reshaped straight to (B, H, T, D // H) instead of reshaping then transposing' → fix: 'reshape to (B, T, H, D // H) first, then transpose(0, 2, 1, 3)'."

<figure class="dg">
<svg viewBox="0 0 420 246" role="img" aria-label="x has 2 tokens with 4 features each, split into 2 heads. Reshaping straight to (B, H, T, D//H) gives head 0 both halves of token 0 and head 1 both halves of token 1. Reshaping to (B, T, H, D//H) then transposing gives each head its slice of both tokens."><title>x has 2 tokens with 4 features each, split into 2 heads. Reshaping straight to (B, H, T, D//H) gives head 0 both halves of token 0 and head 1 both halves of token 1. Reshaping to (B, T, H, D//H) then transposing gives each head its slice of both tokens.</title><desc>A direct reshape gives each head one whole token; reshape then transpose gives each head its own feature slice of every token.</desc>
<defs><marker id="d124ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">x: T=2 tokens, D=4, H=2 heads</text>
<text class="s m" x="142" y="58" text-anchor="end">t0</text>
<rect class="bxa" x="150" y="40" width="30" height="28"/>
<text class="s mono" x="165" y="58.32" text-anchor="middle">a0</text>
<rect class="bxa" x="180" y="40" width="30" height="28"/>
<text class="s mono" x="195" y="58.32" text-anchor="middle">a1</text>
<rect class="bxa" x="210" y="40" width="30" height="28"/>
<text class="s mono" x="225" y="58.32" text-anchor="middle">a2</text>
<rect class="bxa" x="240" y="40" width="30" height="28"/>
<text class="s mono" x="255" y="58.32" text-anchor="middle">a3</text>
<text class="s m" x="142" y="86" text-anchor="end">t1</text>
<rect class="bx" x="150" y="68" width="30" height="28"/>
<text class="s mono" x="165" y="86.32" text-anchor="middle">b0</text>
<rect class="bx" x="180" y="68" width="30" height="28"/>
<text class="s mono" x="195" y="86.32" text-anchor="middle">b1</text>
<rect class="bx" x="210" y="68" width="30" height="28"/>
<text class="s mono" x="225" y="86.32" text-anchor="middle">b2</text>
<rect class="bx" x="240" y="68" width="30" height="28"/>
<text class="s mono" x="255" y="86.32" text-anchor="middle">b3</text>
<path class="ln" d="M190,100 L118,118" marker-end="url(#d124ca)"/>
<path class="ln" d="M230,100 L302,118" marker-end="url(#d124ca)"/>
<text class="s mono wa" x="105" y="136" text-anchor="middle">reshape(B,H,T,D//H)</text>
<text class="s mono ok" x="315" y="136" text-anchor="middle">reshape + transpose</text>
<rect class="bxa" x="40" y="146" width="30" height="26"/>
<text class="s mono" x="55" y="163.32" text-anchor="middle">a0</text>
<rect class="bxa" x="70" y="146" width="30" height="26"/>
<text class="s mono" x="85" y="163.32" text-anchor="middle">a1</text>
<rect class="bxa" x="40" y="172" width="30" height="26"/>
<text class="s mono" x="55" y="189.32" text-anchor="middle">a2</text>
<rect class="bxa" x="70" y="172" width="30" height="26"/>
<text class="s mono" x="85" y="189.32" text-anchor="middle">a3</text>
<text class="s m" x="70" y="214" text-anchor="middle">head 0</text>
<rect class="bx" x="110" y="146" width="30" height="26"/>
<text class="s mono" x="125" y="163.32" text-anchor="middle">b0</text>
<rect class="bx" x="140" y="146" width="30" height="26"/>
<text class="s mono" x="155" y="163.32" text-anchor="middle">b1</text>
<rect class="bx" x="110" y="172" width="30" height="26"/>
<text class="s mono" x="125" y="189.32" text-anchor="middle">b2</text>
<rect class="bx" x="140" y="172" width="30" height="26"/>
<text class="s mono" x="155" y="189.32" text-anchor="middle">b3</text>
<text class="s m" x="140" y="214" text-anchor="middle">head 1</text>
<rect class="bxa" x="250" y="146" width="30" height="26"/>
<text class="s mono" x="265" y="163.32" text-anchor="middle">a0</text>
<rect class="bxa" x="280" y="146" width="30" height="26"/>
<text class="s mono" x="295" y="163.32" text-anchor="middle">a1</text>
<rect class="bx" x="250" y="172" width="30" height="26"/>
<text class="s mono" x="265" y="189.32" text-anchor="middle">b0</text>
<rect class="bx" x="280" y="172" width="30" height="26"/>
<text class="s mono" x="295" y="189.32" text-anchor="middle">b1</text>
<text class="s m" x="280" y="214" text-anchor="middle">head 0</text>
<rect class="bxa" x="320" y="146" width="30" height="26"/>
<text class="s mono" x="335" y="163.32" text-anchor="middle">a2</text>
<rect class="bxa" x="350" y="146" width="30" height="26"/>
<text class="s mono" x="365" y="163.32" text-anchor="middle">a3</text>
<rect class="bx" x="320" y="172" width="30" height="26"/>
<text class="s mono" x="335" y="189.32" text-anchor="middle">b2</text>
<rect class="bx" x="350" y="172" width="30" height="26"/>
<text class="s mono" x="365" y="189.32" text-anchor="middle">b3</text>
<text class="s m" x="350" y="214" text-anchor="middle">head 1</text>
<text class="s wa" x="105" y="236" text-anchor="middle">each head: one token</text>
<text class="s ok" x="315" y="236" text-anchor="middle">each head: both tokens</text>
</svg>
<figcaption>A direct reshape gives each head one whole token; reshape then transpose gives each head its own feature slice of every token.</figcaption>
</figure>

- "When both basic and advanced indexing are used, NumPy groups all advanced indices, broadcasts them together, and places their resulting shape at the front of the result. ... This is critical when working with high-dimensional array manipulations."
- "This is worth doing because the failure mode — correct shape, permuted contents — produces no error and often no obviously wrong output, just results that are subtly worse than they should be."

## The single fact

Shape-error debugging: print shapes, align right, decide intent, then fix with `[:, None]`, `squeeze(axis=...)`, or `transpose`; `keepdims` is the tell for the reduction-back-broadcasting bug, and `v.T` is the silent 1-D trap.

## Source list

1. `thelinuxcode-broadcast.md` — the debugging loop + 7-point checklist, NCHW per-channel fix
2. `howtocodepage.md` — reading the error as diagnosis, keepdims, `v[:, None]`, transposed-result symptom
3. `leetllm-shapes.md` — the symptom table, 1-D vector trap, transpose vs reshape, advanced-indexing
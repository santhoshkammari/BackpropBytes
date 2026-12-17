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
- "```a.sum(axis=1).shape              # (3,)   - one value per row```"
- "```a.sum(axis=1, keepdims=True).shape  # (3,1) - keeps the axis for broadcasting```"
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
- "When both basic and advanced indexing are used, NumPy groups all advanced indices, broadcasts them together, and places their resulting shape at the front of the result. ... This is critical when working with high-dimensional array manipulations."
- "This is worth doing because the failure mode — correct shape, permuted contents — produces no error and often no obviously wrong output, just results that are subtly worse than they should be."

## The single fact

Shape-error debugging: print shapes, align right, decide intent, then fix with `[:, None]`, `squeeze(axis=...)`, or `transpose`; `keepdims` is the tell for the reduction-back-broadcasting bug, and `v.T` is the silent 1-D trap.

## Source list

1. `thelinuxcode-broadcast.md` — the debugging loop + 7-point checklist, NCHW per-channel fix
2. `howtocodepage.md` — reading the error as diagnosis, keepdims, `v[:, None]`, transposed-result symptom
3. `leetllm-shapes.md` — the symptom table, 1-D vector trap, transpose vs reshape, advanced-indexing
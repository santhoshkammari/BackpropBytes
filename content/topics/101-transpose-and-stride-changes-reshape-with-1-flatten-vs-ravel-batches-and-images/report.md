# 101 — Transpose and stride changes, reshape with -1, flatten vs ravel, batches and images

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A transpose is a stride swap: it changes which axes the array thinks it sees without touching a single byte. A reshape is a reinterpretation of the same buffer under a new shape — and it is a view only when the new shape can be represented by strides. The copy decision is visible in `.base` (view) and `OWNDATA` (copy): `reshape` of a contiguous C-array stays a view; reshape after a nontrivial transpose or after a strided slice such as `arr[:, ::2]` (non-contiguous) forces a copy, because the layout must be reordered. `flatten` always copies; `ravel` copies only when it must. Non-contiguous transposes such as `img[..., ::-1]` get rejected by OpenCV's writing function and are fixed with `np.ascontiguousarray`. The image interface: channels-last `(H, W, C)` holds contiguous channels (`R, G, B, R, G, B`) with strides `(3W, 3, 1)` in row-major memory, while PyTorch wants channels-first `(C, H, W)`. The layout conversion must be `transpose((2, 0, 1))` — a free view that is then non-contiguous — never `reshape(3, H, W)`, which scrambles the channels because it only reinterprets the flat sequence. A batch of `N` such images is `np.stack` on a new leading axis, and the memory is `4NCHW` bytes for `float32`.

## Deep reads

### Source 1: datarekha — reshape and transpose: views, `base`, ravel vs flatten
**URL:** https://datarekha.com/numpy/reshape/
**Author:** datarekha

- "Reshape never moves data — it only changes how the same run of memory is read. `arr.reshape(new_shape)` returns a view with the same data, read under a new shape — no copy, the same memory just interpreted differently."
- "reshape returns a view when the memory layout allows it (contiguous arrays usually qualify). If not — e.g. after a non-trivial transpose — NumPy falls back to a copy. Check `arr.base is not None` to confirm you have a view."
- "`transpose((2, 0, 1))` reads as: 'old axis 2 becomes new axis 0, old axis 0 becomes new axis 1, old axis 1 becomes new axis 2.'"
- "`ravel()` — returns a view when possible (so cheap, but mutations propagate). `flatten()` — always returns a copy (safe to mutate)."
- "r[0] = 999 (affects A...); f[0] = -1 (never affects A)."

### Source 2: Jayanth Appalla — Images as arrays: strides, HWC vs CHW, reshape vs transpose
**URL:** https://jayanthappalla.com/cv-handbook/chapters/00-images-and-tools/04-images-as-arrays/
**Author:** Jayanth Appalla, The Computer Vision Handbook

- "For a `uint8` image of shape `(H, W, 3)`, the strides are `(3W, 3, 1)`: moving down one row skips a whole row of `3W` bytes, moving right one pixel skips 3 bytes, and moving to the next channel skips 1 byte."
- "Cropping, flipping, and transposing just create a new view: a new shape and new strides over the same bytes, with no copying. Operations that rearrange the bytes themselves, such as converting HWC to a contiguous CHW layout, must copy."
- "Common mistake: Using `reshape` to convert HWC to CHW. `img.reshape(3, H, W)` has the right shape but the wrong contents: it reinterprets the same flat sequence R, G, B, R, G, B, ... as three planes, so each 'channel' contains a scrambled mix of all three. Use `transpose` or `permute`, which move axes, never `reshape` or `view`, which only reinterpret."
- "A batch is a single 4D array holding several images. `np.stack([a, b, c])` creates a new leading axis: three `(H, W, 3)` images become `(3, H, W, 3)`. ... Memory adds up fast: a batch of N images of size C×H×W in float32 takes `4NCHW` bytes."

### Source 3: codegive — when reshape creates a copy: the transposed array case
**URL:** https://codegive.com/blog/numpy_reshape_without_copy.php
**Author:** codegive (NickCinz)

- "A copy is typically created when the internal memory layout needs to be reordered or when you reshape a non-contiguous array (e.g. a transposed array or a slice with non-unit strides) into a contiguous block."
- "How to check if it's a view or a copy: The `.base` attribute. If `reshaped_array.base is the original array`, it's a view. If `reshaped_array.base is None`, it's an independent copy. You can also check `array.flags['OWNDATA']` — False for a view, True for a copy."
- "`arr = np.arange(9).reshape((3,3))` → `arr_t = arr.T` → `arr_t.reshape((9,))` returns C-contiguous but a copy. `arr_slice = arr[:, ::2]` → `arr_slice.reshape(-1)` forces a copy."
- "Transposed arrays (.T) and slices that skip elements (::2 for example) often break contiguity, and subsequent reshape operations designed to restore contiguity will result in a copy."

## The single fact

Transpose swaps strides, reshape reinterprets the buffer, and the two power tools for copying are `.base`/`OWNDATA`: contiguous reshapes are free, and `reshape` on a strided view always forces a reorder.

## Source list

1. `datarekha-reshape.md` — reshape view/copy, `base` check, ravel vs flatten, transpose axes
2. `jayanth-images.md` — images, HWC vs CHW, strides `(3W, 3, 1)`, transpose vs reshape, batches
3. `codegive-copy.md` — copy boundary for transposed/strided arrays, `OWNDATA` check
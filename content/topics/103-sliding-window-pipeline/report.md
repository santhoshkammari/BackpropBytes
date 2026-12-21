# 103 — Sliding window pipeline

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The sliding-window pipeline is the production template: `np.lib.stride_tricks.sliding_window_view` is the responsible wrapper NumPy released for the old `as_strided` trick (NumPy 1.20). It creates the view with shape `(D1-W1+1, ..., Dm-Wm+1, W1, ..., Wm)` — the trimmed window positions followed by the window contents — with strides derived from the source array applied to the windowed axes. The pipeline itself — pad the source with `np.pad` for 'same'/'full' boundaries, create the view, then reduce over the window contents with `mean(axis=-1)` or `sum(axis=(-1,-2))` — applies the same strided mechanism to any local operation. The safety rule: by default the view is read-only (`writeable=False`) because every source element belongs to multiple windows, and a write to one element corrupts all the others. A step parameter is not on the function — slicing `view[::step]` post-slices; the view's default is step=1. The step-1 window is a "valid" convolution: the output is smaller, and padding before the view handles the edges. For non-overlapping windows `reshape` or block operations are easier; for specialized convolution `scipy.signal.convolve` or `scipy.ndimage.convolve` are the ready-built alternatives. The 2011 origin, `rolling_window` from `as_strided`, is now the builtin.

<figure class="dg">
<svg viewBox="0 0 420 318" role="img" aria-label="Example pipeline with 8 values and window 3. np.pad adds one value at each end, giving 10. sliding_window_view with window 3 gives an 8 by 3 view; row 0 reads padded values 0 to 2. mean over the last axis gives 8 outputs, the same length as the input."><title>Example pipeline with 8 values and window 3. np.pad adds one value at each end, giving 10. sliding_window_view with window 3 gives an 8 by 3 view; row 0 reads padded values 0 to 2. mean over the last axis gives 8 outputs, the same length as the input.</title><desc>Pad, view, reduce: padding one value at each end makes the 'same' output as long as the input (example: 8 values, window 3).</desc>
<defs><marker id="d119aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d119ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Pad, view, reduce: 8 values, W = 3</text>
<text class="s mono" x="20" y="47">x</text>
<text class="s mono m" x="20" y="63">(8,)</text>
<rect class="bx" x="202" y="32" width="22" height="22"/>
<rect class="bx" x="224" y="32" width="22" height="22"/>
<rect class="bx" x="246" y="32" width="22" height="22"/>
<rect class="bx" x="268" y="32" width="22" height="22"/>
<rect class="bx" x="290" y="32" width="22" height="22"/>
<rect class="bx" x="312" y="32" width="22" height="22"/>
<rect class="bx" x="334" y="32" width="22" height="22"/>
<rect class="bx" x="356" y="32" width="22" height="22"/>
<path class="ln" d="M290,58 V74" marker-end="url(#d119aa)"/>
<text class="s mono" x="20" y="93">np.pad</text>
<text class="s mono m" x="20" y="109">(10,)</text>
<rect class="bx dash" x="180" y="78" width="22" height="22"/>
<text class="s mono m" x="191" y="93.32" text-anchor="middle">p</text>
<rect class="bx" x="202" y="78" width="22" height="22"/>
<rect class="bx" x="224" y="78" width="22" height="22"/>
<rect class="bx" x="246" y="78" width="22" height="22"/>
<rect class="bx" x="268" y="78" width="22" height="22"/>
<rect class="bx" x="290" y="78" width="22" height="22"/>
<rect class="bx" x="312" y="78" width="22" height="22"/>
<rect class="bx" x="334" y="78" width="22" height="22"/>
<rect class="bx" x="356" y="78" width="22" height="22"/>
<rect class="bx dash" x="378" y="78" width="22" height="22"/>
<text class="s mono m" x="389" y="93.32" text-anchor="middle">p</text>
<path class="la" d="M180,78 h66 v22 h-66 z"/>
<path class="la" d="M213,104 V120" marker-end="url(#d119ab)"/>
<text class="s mono" x="20" y="180">sliding_window_</text>
<text class="s mono" x="20" y="196">view(xp, 3)</text>
<text class="s mono m" x="20" y="212">(8, 3)</text>
<rect class="bxa" x="180" y="124" width="22" height="16"/>
<rect class="bxa" x="202" y="124" width="22" height="16"/>
<rect class="bxa" x="224" y="124" width="22" height="16"/>
<rect class="bx" x="180" y="140" width="22" height="16"/>
<rect class="bx" x="202" y="140" width="22" height="16"/>
<rect class="bx" x="224" y="140" width="22" height="16"/>
<rect class="bx" x="180" y="156" width="22" height="16"/>
<rect class="bx" x="202" y="156" width="22" height="16"/>
<rect class="bx" x="224" y="156" width="22" height="16"/>
<rect class="bx" x="180" y="172" width="22" height="16"/>
<rect class="bx" x="202" y="172" width="22" height="16"/>
<rect class="bx" x="224" y="172" width="22" height="16"/>
<rect class="bx" x="180" y="188" width="22" height="16"/>
<rect class="bx" x="202" y="188" width="22" height="16"/>
<rect class="bx" x="224" y="188" width="22" height="16"/>
<rect class="bx" x="180" y="204" width="22" height="16"/>
<rect class="bx" x="202" y="204" width="22" height="16"/>
<rect class="bx" x="224" y="204" width="22" height="16"/>
<rect class="bx" x="180" y="220" width="22" height="16"/>
<rect class="bx" x="202" y="220" width="22" height="16"/>
<rect class="bx" x="224" y="220" width="22" height="16"/>
<rect class="bx" x="180" y="236" width="22" height="16"/>
<rect class="bx" x="202" y="236" width="22" height="16"/>
<rect class="bx" x="224" y="236" width="22" height="16"/>
<text class="s ac" x="258" y="136">row 0</text>
<text class="s ac" x="258" y="154">= first window</text>
<path class="ln" d="M213,256 V272" marker-end="url(#d119aa)"/>
<text class="s mono" x="20" y="290">mean(axis=-1)</text>
<text class="s mono m" x="20" y="306">(8,)</text>
<rect class="bxo" x="202" y="276" width="22" height="22"/>
<rect class="bx" x="224" y="276" width="22" height="22"/>
<rect class="bx" x="246" y="276" width="22" height="22"/>
<rect class="bx" x="268" y="276" width="22" height="22"/>
<rect class="bx" x="290" y="276" width="22" height="22"/>
<rect class="bx" x="312" y="276" width="22" height="22"/>
<rect class="bx" x="334" y="276" width="22" height="22"/>
<rect class="bx" x="356" y="276" width="22" height="22"/>
</svg>
<figcaption>Pad, view, reduce: padding one value at each end makes the 'same' output as long as the input (example: 8 values, window 3).</figcaption>
</figure>

## Deep reads

### Source 1: codegive — sliding_window_view: safe view mechanics
**URL:** https://codegive.com/blog/numpy_sliding_window_view.php
**Author:** codegive

- "`sliding_window_view` is a function in NumPy's `lib.stride_tricks` module that generates a view of the original array, where each element of the view is itself a window into the original array."
- "The most significant advantage of `sliding_window_view` is that it does not copy any data. It merely creates a new view into the existing array's memory by manipulating its strides."
- "For a 1D array of length `N` and a window size of `W`, the output view will have a shape of `(N - W + 1, W)`."
- "Read-Only Views: By default, `sliding_window_view` returns a read-only view (`writeable=False`). This is a critical safety feature. Because the view shares memory with the original array, inadvertently modifying an element in the view could lead to unexpected changes in the original data, potentially corrupting subsequent calculations."

<figure class="dg">
<svg viewBox="0 0 400 268" role="img" aria-label="x has values x0 to x5. Its window view with W 3 has 4 rows: x0 x1 x2, x1 x2 x3, x2 x3 x4, x3 x4 x5. The value x2 appears in rows 0, 1 and 2, so one write would change three windows. That is why the default is writeable False."><title>x has values x0 to x5. Its window view with W 3 has 4 rows: x0 x1 x2, x1 x2 x3, x2 x3 x4, x3 x4 x5. The value x2 appears in rows 0, 1 and 2, so one write would change three windows. That is why the default is writeable False.</title><desc>One source value sits in up to W windows, so a write through the view would change all of them; the view is read-only by default.</desc>
<text class="h" x="20" y="22">View (4, 3) of x, W = 3</text>
<text class="s mono" x="20" y="58">x</text>
<rect class="bx" x="110" y="40" width="40" height="26"/>
<text class="s mono" x="130" y="57.32" text-anchor="middle">x0</text>
<rect class="bx" x="150" y="40" width="40" height="26"/>
<text class="s mono" x="170" y="57.32" text-anchor="middle">x1</text>
<rect class="bxw" x="190" y="40" width="40" height="26"/>
<text class="s mono" x="210" y="57.32" text-anchor="middle">x2</text>
<rect class="bx" x="230" y="40" width="40" height="26"/>
<text class="s mono" x="250" y="57.32" text-anchor="middle">x3</text>
<rect class="bx" x="270" y="40" width="40" height="26"/>
<text class="s mono" x="290" y="57.32" text-anchor="middle">x4</text>
<rect class="bx" x="310" y="40" width="40" height="26"/>
<text class="s mono" x="330" y="57.32" text-anchor="middle">x5</text>
<text class="s mono" x="20" y="108">view</text>
<text class="s m" x="140" y="107" text-anchor="end">row 0</text>
<rect class="bx" x="150" y="90" width="40" height="26"/>
<text class="s mono" x="170" y="107.32" text-anchor="middle">x0</text>
<rect class="bx" x="190" y="90" width="40" height="26"/>
<text class="s mono" x="210" y="107.32" text-anchor="middle">x1</text>
<rect class="bxw" x="230" y="90" width="40" height="26"/>
<text class="s mono" x="250" y="107.32" text-anchor="middle">x2</text>
<text class="s m" x="140" y="137" text-anchor="end">row 1</text>
<rect class="bx" x="150" y="120" width="40" height="26"/>
<text class="s mono" x="170" y="137.32" text-anchor="middle">x1</text>
<rect class="bxw" x="190" y="120" width="40" height="26"/>
<text class="s mono" x="210" y="137.32" text-anchor="middle">x2</text>
<rect class="bx" x="230" y="120" width="40" height="26"/>
<text class="s mono" x="250" y="137.32" text-anchor="middle">x3</text>
<text class="s m" x="140" y="167" text-anchor="end">row 2</text>
<rect class="bxw" x="150" y="150" width="40" height="26"/>
<text class="s mono" x="170" y="167.32" text-anchor="middle">x2</text>
<rect class="bx" x="190" y="150" width="40" height="26"/>
<text class="s mono" x="210" y="167.32" text-anchor="middle">x3</text>
<rect class="bx" x="230" y="150" width="40" height="26"/>
<text class="s mono" x="250" y="167.32" text-anchor="middle">x4</text>
<text class="s m" x="140" y="197" text-anchor="end">row 3</text>
<rect class="bx" x="150" y="180" width="40" height="26"/>
<text class="s mono" x="170" y="197.32" text-anchor="middle">x3</text>
<rect class="bx" x="190" y="180" width="40" height="26"/>
<text class="s mono" x="210" y="197.32" text-anchor="middle">x4</text>
<rect class="bx" x="230" y="180" width="40" height="26"/>
<text class="s mono" x="250" y="197.32" text-anchor="middle">x5</text>
<text class="s wa" x="280" y="107">x2 here</text>
<text class="s wa" x="280" y="137">and here</text>
<text class="s wa" x="280" y="167">and here</text>
<text class="s wa" x="20" y="234">one write to x2 changes 3 windows</text>
<text class="s ok" x="20" y="256">so the default is writeable=False</text>
</svg>
<figcaption>One source value sits in up to W windows, so a write through the view would change all of them; the view is read-only by default.</figcaption>
</figure>

- "Interaction with `np.lib.stride_tricks.as_strided`: `np.sliding_window_view` is implemented on top of the lower-level and more dangerous `np.lib.stride_tricks.as_strided`. ... `sliding_window_view` wraps this complexity, ensuringthat the views it creates are always valid."
- "No `step` Parameter: `sliding_window_view` inherently slides by a step of 1 along each windowed axis. If you need a different step size ... you would typically apply the stride after creating the view, by slicing it: `window_view[::step]`."
- "Boundary Conditions: `sliding_window_view` produces a 'valid' convolution-like output, meaning the output array is smaller because windows only start where they can fully fit within the original array. It does not handle 'padding' ... directly. You would need to pad your original array manually (e.g., using `np.pad`) before creating the view."

### Source 2: NumPy v1.20.0rc2 release notes — sliding_window_view introduced
**URL:** https://github.com/numpy/numpy/releases/tag/v1.20.0rc2
**Author:** NumPy Documentation

- "`sliding_window_view` provides a sliding window view for numpy arrays. ... constructs views on numpy arrays that offer a sliding or moving window access to the array."
- "Returns: 'view : ndarray Sliding window view of the array. The sliding window dimensions are inserted at the end, and the original dimensions are trimmed as required by the size of the sliding window. That is, view.shape = x_shape_trimmed + window_shape'."

<figure class="dg">
<svg viewBox="0 0 420 256" role="img" aria-label="A 5 by 5 source with a 3 by 3 window. The view has shape (5 minus 3 plus 1, 5 minus 3 plus 1, 3, 3) which is (3, 3, 3, 3). Summing over the last two axes gives a 3 by 3 output; output cell (0,0) comes from the window at the top left, and cell (1,2) from the window one row down and two columns right."><title>A 5 by 5 source with a 3 by 3 window. The view has shape (5 minus 3 plus 1, 5 minus 3 plus 1, 3, 3) which is (3, 3, 3, 3). Summing over the last two axes gives a 3 by 3 output; output cell (0,0) comes from the window at the top left, and cell (1,2) from the window one row down and two columns right.</title><desc>In 2D the view adds two window axes at the end; summing them leaves one output per window position.</desc>
<defs><marker id="d119ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">3×3 window on a 5×5 array</text>
<rect class="bx" x="20" y="50" width="24" height="24"/>
<rect class="bx" x="44" y="50" width="24" height="24"/>
<rect class="bx" x="68" y="50" width="24" height="24"/>
<rect class="bx" x="92" y="50" width="24" height="24"/>
<rect class="bx" x="116" y="50" width="24" height="24"/>
<rect class="bx" x="20" y="74" width="24" height="24"/>
<rect class="bx" x="44" y="74" width="24" height="24"/>
<rect class="bx" x="68" y="74" width="24" height="24"/>
<rect class="bx" x="92" y="74" width="24" height="24"/>
<rect class="bx" x="116" y="74" width="24" height="24"/>
<rect class="bx" x="20" y="98" width="24" height="24"/>
<rect class="bx" x="44" y="98" width="24" height="24"/>
<rect class="bx" x="68" y="98" width="24" height="24"/>
<rect class="bx" x="92" y="98" width="24" height="24"/>
<rect class="bx" x="116" y="98" width="24" height="24"/>
<rect class="bx" x="20" y="122" width="24" height="24"/>
<rect class="bx" x="44" y="122" width="24" height="24"/>
<rect class="bx" x="68" y="122" width="24" height="24"/>
<rect class="bx" x="92" y="122" width="24" height="24"/>
<rect class="bx" x="116" y="122" width="24" height="24"/>
<rect class="bx" x="20" y="146" width="24" height="24"/>
<rect class="bx" x="44" y="146" width="24" height="24"/>
<rect class="bx" x="68" y="146" width="24" height="24"/>
<rect class="bx" x="92" y="146" width="24" height="24"/>
<rect class="bx" x="116" y="146" width="24" height="24"/>
<path class="la" d="M20,50 h72 v72 h-72 z"/>
<path class="la dash" d="M68,74 h72 v72 h-72 z"/>
<path class="ln" d="M148,110 H266" marker-end="url(#d119ca)"/>
<text class="s" x="207" y="100" text-anchor="middle">view + sum</text>
<text class="s mono m" x="207" y="130" text-anchor="middle">(3,3,3,3)</text>
<rect class="bxa" x="280" y="74" width="24" height="24"/>
<rect class="bx" x="304" y="74" width="24" height="24"/>
<rect class="bx" x="328" y="74" width="24" height="24"/>
<rect class="bx" x="280" y="98" width="24" height="24"/>
<rect class="bx" x="304" y="98" width="24" height="24"/>
<rect class="bx" x="328" y="98" width="24" height="24"/>
<rect class="bx" x="280" y="122" width="24" height="24"/>
<rect class="bx" x="304" y="122" width="24" height="24"/>
<rect class="bx" x="328" y="122" width="24" height="24"/>
<path class="la dash" d="M328,98 h24 v24 h-24 z"/>
<text class="s mono" x="80" y="192" text-anchor="middle">(5, 5) source</text>
<text class="s mono" x="316" y="192" text-anchor="middle">(3, 3) output</text>
<text class="s mono ac" x="210" y="222" text-anchor="middle">(D1−W1+1, D2−W2+1, W1, W2)</text>
<text class="s mono ac" x="210" y="242" text-anchor="middle">= (5−3+1, 5−3+1, 3, 3)</text>
</svg>
<figcaption>In 2D the view adds two window axes at the end; summing them leaves one output per window position.</figcaption>
</figure>

- "writeable : bool ... When true, allow writing to the returned view. The default is false, as this should be used with caution: the returned view contains the same memory location multiple times, so writing to one location will cause others to change."
- "For some cases there may be more efficient approaches to calculate transformations across multi-dimensional arrays, for instance scipy.signal.fftconvolve, where combining the iterating step with the calculation itself while storing partial results can result in significant speedups."

### Source 3: Erik Rigtorp — rolling statistics, the sliding window pipeline
**URL:** https://rigtorp.se/2011/01/01/rolling-statistics-numpy.html
**Author:** Erik Rigtorp, 2011

- "When working with time series data with NumPy I often find myself needing to compute rolling or moving statistics such as mean and standard deviation. The simplest way compute that is to use a for loop."
- "A loop in Python are however very slow compared to a loop in C code. Fortunately there is a trick to make NumPy perform this looping internally in C code. This is achieved by adding an extra dimension with the same size as the window and an appropriate stride: `shape = a.shape[:-1] + (a.shape[-1] - window + 1, window); strides = a.strides + (a.strides[-1],); return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)`."
- "Using this function it is easy to calculate for example a rolling mean without looping in Python: `np.mean(rolling_window(x, 3), -1)`."
- "Update 2021-04-21: NumPy now comes with a builtin function `sliding_window_view` that does exactly this."

## The single fact

The sliding-window pipeline is pad → view → reduce: `sliding_window_view` builds the `N-W+1, W` view with `writeable=False` and the `step` slicing after, so the windowed axis is reduced by the vectorized mean/sum/convolution.

## Source list

1. `codegive-swv.md` — sliding_window_view mechanics, writeable/read-only, padding, output shape
2. `numpy-release.md` — NumPy 1.20 origin, shape formula, fftconvolve note
3. `rigtorp.md` — the rolling statistics pipeline: as_strided window view + mean over the window axis
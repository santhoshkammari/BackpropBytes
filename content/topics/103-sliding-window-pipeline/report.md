# 103 — Sliding window pipeline

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The sliding-window pipeline is the production template: `np.lib.stride_tricks.sliding_window_view` is the responsible wrapper NumPy released for the old `as_strided` trick (NumPy 1.20). It creates the view with shape `(D1-W1+1, ..., Dm-Wm+1, W1, ..., Wm)` — the trimmed window positions followed by the window contents — with strides derived from the source array applied to the windowed axes. The pipeline itself — pad the source with `np.pad` for 'same'/'full' boundaries, create the view, then reduce over the window contents with `mean(axis=-1)` or `sum(axis=(-1,-2))` — applies the same strided mechanism to any local operation. The safety rule: by default the view is read-only (`writeable=False`) because every source element belongs to multiple windows, and a write to one element corrupts all the others. A step parameter is not on the function — slicing `view[::step]` post-slices; the view's default is step=1. The step-1 window is a "valid" convolution: the output is smaller, and padding before the view handles the edges. For non-overlapping windows `reshape` or block operations are easier; for specialized convolution `scipy.signal.convolve` or `scipy.ndimage.convolve` are the ready-built alternatives. The 2011 origin, `rolling_window` from `as_strided`, is now the builtin.

## Deep reads

### Source 1: codegive — sliding_window_view: safe view mechanics
**URL:** https://codegive.com/blog/numpy_sliding_window_view.php
**Author:** codegive

- "`sliding_window_view` is a function in NumPy's `lib.stride_tricks` module that generates a view of the original array, where each element of the view is itself a window into the original array."
- "The most significant advantage of `sliding_window_view` is that it does not copy any data. It merely creates a new view into the existing array's memory by manipulating its strides."
- "For a 1D array of length `N` and a window size of `W`, the output view will have a shape of `(N - W + 1, W)`."
- "Read-Only Views: By default, `sliding_window_view` returns a read-only view (`writeable=False`). This is a critical safety feature. Because the view shares memory with the original array, inadvertently modifying an element in the view could lead to unexpected changes in the original data, potentially corrupting subsequent calculations."
- "Interaction with `np.lib.stride_tricks.as_strided`: `np.sliding_window_view` is implemented on top of the lower-level and more dangerous `np.lib.stride_tricks.as_strided`. ... `sliding_window_view` wraps this complexity, ensuringthat the views it creates are always valid."
- "No `step` Parameter: `sliding_window_view` inherently slides by a step of 1 along each windowed axis. If you need a different step size ... you would typically apply the stride after creating the view, by slicing it: `window_view[::step]`."
- "Boundary Conditions: `sliding_window_view` produces a 'valid' convolution-like output, meaning the output array is smaller because windows only start where they can fully fit within the original array. It does not handle 'padding' ... directly. You would need to pad your original array manually (e.g., using `np.pad`) before creating the view."

### Source 2: NumPy v1.20.0rc2 release notes — sliding_window_view introduced
**URL:** https://github.com/numpy/numpy/releases/tag/v1.20.0rc2
**Author:** NumPy Documentation

- "`sliding_window_view` provides a sliding window view for numpy arrays. ... constructs views on numpy arrays that offer a sliding or moving window access to the array."
- "Returns: 'view : ndarray Sliding window view of the array. The sliding window dimensions are inserted at the end, and the original dimensions are trimmed as required by the size of the sliding window. That is, view.shape = x_shape_trimmed + window_shape'."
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
# 102 — Stride tricks for windows

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A stride trick takes a contiguous buffer and reinterprets it as a different shape — a view that lives at no memory cost. The window kernel of `as_strided` adds a new axis for the window contents: a 1D array of length `N` and a window of `W` becomes shape `(N - W + 1, W)`, with strides `a.strides + (a.strides[-1],)`; for N-dim the shape is `a.shape[:-1] + (a.shape[-1] - window + 1, window)`. A transpose is the reverse trick: it swaps strides, never copies. The safety boundary is where the view spills past the buffer — `as_strided` with a wrong shape reads unallocated memory (scrambled garbage). The copy bound is the memory blowup: a 100×100 array with a (3,3) window is 98×98×3×3; a copy of that view materializes the full blown size (`orders of magnitude larger than the original`), while reductions such as `mean(axis=-1)` are lazy. The savings narrative: a 1GB array windowed with size 1000, step 1 still needs only the view's metadata — roughly 11 orders of magnitude less than the ~1TB a real copy would take. Multidimensional windowing along several axes is possible, but the storages get big and scipy.ndimage is the better tool; one axis is where stride tricks shine.

## Deep reads

### Source 1: SciPy lecture notes — as_strided rolling window, transpose via strides
**URL:** https://scipy-lectures.org/advanced/advanced_numpy/index.html
**Author:** SciPy lecture notes

- "Everything can be represented by changing only shape, strides, and possibly adjusting the data pointer! Never makes copies of the data."
- "Similarly, transposes never make copies (it just swaps strides): x = np.zeros((10,10,10)) ... x.T.strides = (8, 80, 800)."
- "But: not all reshaping operations can be represented by playing with strides: a = np.arange(6, dtype=np.int8).reshape(3,2); b = a.T; c = b.reshape(3*2) = array([0,2,4,1,3,5]). Here, there is no way to represent the array c given one stride and the block of memory for a. Therefore, the reshape operation needs to make a copy here."

### Source 2: GIOV — A window on Numpy's views: windowing with as_strided
**URL:** https://giov.dev/2018/05/a-window-on-numpy-s-views.html
**Author:** Giorgio Fedeli, 2018

- "A numpy array is a pointer to a contiguous chunk of memory, bundled with information on how to interpret that memory. ... A view reinterprets the canon, but it doesn't own its memory – it shares it with the original array."
- "An array's `strides` tuple `(i_0, i_1, ..., i_N)` is the answer to the question 'If I am moving along dimension `j`, how many bytes of memory do I have to skip to get to the next element?'."
- "We can modify `strides` to get a memory-efficient windowed view of an array, and be able to apply fast numerical transformations to it."
- Safety spill-over: "what happens when the new shape makes the view 'spill over' the original memory chunk? `as_strided(arr, strides=(1,1), shape=(10,2))` gives garbage values... memory that we never allocated and were not supposed to access."
- The 1GB example: "If we were to actually create the windowed array from scratch, we would need ~1TB worth of memory to accommodate it. Thanks to the power of views, the new array only needs enough memory to contain the interpretation information (11 orders of magnitude less), and is created instantly."

### Source 3: StackOverflow — N-dimensional rolling window, copy blowup
**URL:** https://stackoverflow.com/questions/4936620/using-strides-for-an-efficient-moving-average-filter
**Author:** Stack Overflow (Paul and others), 2010

- "Moreover, if you're trying to get a multidimensional moving window, you risk having memory usage blow up whenever you inadvertently make a copy of your array. While the initial 'rolling' array is just a view into the memory of your original array, any intermediate steps that copy the array will make a copy that is orders of magnitude larger than your original array (i.e. Let's say that you're working with a 100x100 original array... The view into it (for a filter size of (3,3)) will be 98x98x3x3 but use the same memory as the original. However, any copies will use the amount of memory that a full 98x98x3x3 array would!!)"
- "So what we get when we do b = rolling_window(a, filtsize) is an 8x8x3x3 array, that's actually a view into the same memory as the original 10x10 array."
- "using crazy striding tricks is great for when you want to vectorize moving window operations on a single axis of an ndarray... When you want to start doing this along multiple axes, it's possible, but you're usually better off with more specialized functions. (Such as scipy.ndimage, etc)"
- The copy danger recap: "However, because we're storing temporary arrays that are much bigger than our original array on each step of mean (or std or whatever), this is not at all memory efficient!"

## The single fact

Strided window views are the full kernel of vectorizable windows at zero memory cost — the shape `(N-W+1, W)` and stride `(stride, last_stride)` trick — with the copy boundary where the view spills past the buffer and the blowup where a copy of the view materializes.

## Source list

1. `scipy-lecture.md` — as_strided rolling window kernel, transpose as stride swap
2. `giov-window.md` — windowing with as_strided, spill-over safety boundary, 1GB → ~1TB
3. `so-rolling.md` — N-dimensional rolling window, copy blowup warning, scipy.ndimage alternative
# 102 — Stride tricks for windows

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A stride trick takes a contiguous buffer and reinterprets it as a different shape — a view that lives at no memory cost. The window kernel of `as_strided` adds a new axis for the window contents: a 1D array of length `N` and a window of `W` becomes shape `(N - W + 1, W)`, with strides `a.strides + (a.strides[-1],)`; for N-dim the shape is `a.shape[:-1] + (a.shape[-1] - window + 1, window)`. A transpose is the reverse trick: it swaps strides, never copies. The safety boundary is where the view spills past the buffer — `as_strided` with a wrong shape reads unallocated memory (scrambled garbage). The copy bound is the memory blowup: a 100×100 array with a (3,3) window is 98×98×3×3; a copy of that view materializes the full blown size (`orders of magnitude larger than the original`), while reductions such as `mean(axis=-1)` are lazy. The savings narrative: a 1GB array windowed with size 1000, step 1 still needs only the view's metadata — roughly 11 orders of magnitude less than the ~1TB a real copy would take. Multidimensional windowing along several axes is possible, but the storages get big and scipy.ndimage is the better tool; one axis is where stride tricks shine.

<figure class="dg">
<svg viewBox="0 0 420 300" role="img" aria-label="A buffer of 6 eight-byte values x0 to x5 at byte offsets 0 to 40. With window W 3 the view has 4 rows: x0 x1 x2, x1 x2 x3, x2 x3 x4, x3 x4 x5. Shape is (N minus W plus 1, W) which is (4, 3), and strides are (8, 8)."><title>A buffer of 6 eight-byte values x0 to x5 at byte offsets 0 to 40. With window W 3 the view has 4 rows: x0 x1 x2, x1 x2 x3, x2 x3 x4, x3 x4 x5. Shape is (N minus W plus 1, W) which is (4, 3), and strides are (8, 8).</title><desc>Each window row starts one item later in the same buffer, so both strides are 8 bytes and nothing is copied.</desc>
<text class="h" x="20" y="22">N = 6, W = 3, 8-byte values</text>
<text class="s m" x="20" y="55">buffer</text>
<rect class="bxa" x="90" y="36" width="40" height="28"/>
<text class="s mono" x="110" y="54.32" text-anchor="middle">x0</text>
<text class="s m" x="110" y="80" text-anchor="middle">0</text>
<rect class="bxa" x="130" y="36" width="40" height="28"/>
<text class="s mono" x="150" y="54.32" text-anchor="middle">x1</text>
<text class="s m" x="150" y="80" text-anchor="middle">8</text>
<rect class="bxa" x="170" y="36" width="40" height="28"/>
<text class="s mono" x="190" y="54.32" text-anchor="middle">x2</text>
<text class="s m" x="190" y="80" text-anchor="middle">16</text>
<rect class="bxa" x="210" y="36" width="40" height="28"/>
<text class="s mono" x="230" y="54.32" text-anchor="middle">x3</text>
<text class="s m" x="230" y="80" text-anchor="middle">24</text>
<rect class="bxa" x="250" y="36" width="40" height="28"/>
<text class="s mono" x="270" y="54.32" text-anchor="middle">x4</text>
<text class="s m" x="270" y="80" text-anchor="middle">32</text>
<rect class="bxa" x="290" y="36" width="40" height="28"/>
<text class="s mono" x="310" y="54.32" text-anchor="middle">x5</text>
<text class="s m" x="310" y="80" text-anchor="middle">40</text>
<text class="s m" x="20" y="80">byte</text>
<text class="s m" x="20" y="114">row 0</text>
<rect class="bx" x="90" y="96" width="40" height="28"/>
<text class="s mono" x="110" y="114.32" text-anchor="middle">x0</text>
<rect class="bx" x="130" y="96" width="40" height="28"/>
<text class="s mono" x="150" y="114.32" text-anchor="middle">x1</text>
<rect class="bx" x="170" y="96" width="40" height="28"/>
<text class="s mono" x="190" y="114.32" text-anchor="middle">x2</text>
<text class="s m" x="20" y="148">row 1</text>
<rect class="bx" x="130" y="130" width="40" height="28"/>
<text class="s mono" x="150" y="148.32" text-anchor="middle">x1</text>
<rect class="bx" x="170" y="130" width="40" height="28"/>
<text class="s mono" x="190" y="148.32" text-anchor="middle">x2</text>
<rect class="bx" x="210" y="130" width="40" height="28"/>
<text class="s mono" x="230" y="148.32" text-anchor="middle">x3</text>
<text class="s m" x="20" y="182">row 2</text>
<rect class="bx" x="170" y="164" width="40" height="28"/>
<text class="s mono" x="190" y="182.32" text-anchor="middle">x2</text>
<rect class="bx" x="210" y="164" width="40" height="28"/>
<text class="s mono" x="230" y="182.32" text-anchor="middle">x3</text>
<rect class="bx" x="250" y="164" width="40" height="28"/>
<text class="s mono" x="270" y="182.32" text-anchor="middle">x4</text>
<text class="s m" x="20" y="216">row 3</text>
<rect class="bx" x="210" y="198" width="40" height="28"/>
<text class="s mono" x="230" y="216.32" text-anchor="middle">x3</text>
<rect class="bx" x="250" y="198" width="40" height="28"/>
<text class="s mono" x="270" y="216.32" text-anchor="middle">x4</text>
<rect class="bx" x="290" y="198" width="40" height="28"/>
<text class="s mono" x="310" y="216.32" text-anchor="middle">x5</text>
<text class="s mono ac" x="20" y="252">shape (N−W+1, W) = (4, 3)</text>
<text class="s mono ac" x="20" y="272">strides = a.strides + (8,) = (8, 8)</text>
<text class="s ok" x="20" y="292">12 values shown, 6 stored</text>
</svg>
<figcaption>Each window row starts one item later in the same buffer, so both strides are 8 bytes and nothing is copied.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 420 312" role="img" aria-label="The same 6-value buffer with a wrong view shape (6, 3). Rows 4 and 5 run past the end of the buffer and read memory that was never allocated, shown as question marks. The right shape (4, 3) stops at row 3."><title>The same 6-value buffer with a wrong view shape (6, 3). Rows 4 and 5 run past the end of the buffer and read memory that was never allocated, shown as question marks. The right shape (4, 3) stops at row 3.</title><desc>A wrong shape in as_strided makes the last windows read past the buffer end, so they show garbage.</desc>
<text class="h" x="20" y="22">Wrong shape (6, 3), N = 6, W = 3</text>
<text class="s m" x="20" y="54">buffer</text>
<rect class="bxa" x="90" y="36" width="36" height="26"/>
<text class="s mono" x="108" y="53.32" text-anchor="middle">x0</text>
<rect class="bxa" x="126" y="36" width="36" height="26"/>
<text class="s mono" x="144" y="53.32" text-anchor="middle">x1</text>
<rect class="bxa" x="162" y="36" width="36" height="26"/>
<text class="s mono" x="180" y="53.32" text-anchor="middle">x2</text>
<rect class="bxa" x="198" y="36" width="36" height="26"/>
<text class="s mono" x="216" y="53.32" text-anchor="middle">x3</text>
<rect class="bxa" x="234" y="36" width="36" height="26"/>
<text class="s mono" x="252" y="53.32" text-anchor="middle">x4</text>
<rect class="bxa" x="270" y="36" width="36" height="26"/>
<text class="s mono" x="288" y="53.32" text-anchor="middle">x5</text>
<text class="s m" x="20" y="92">row 0</text>
<rect class="bx" x="90" y="76" width="36" height="24"/>
<text class="s mono" x="108" y="92.32" text-anchor="middle">x0</text>
<rect class="bx" x="126" y="76" width="36" height="24"/>
<text class="s mono" x="144" y="92.32" text-anchor="middle">x1</text>
<rect class="bx" x="162" y="76" width="36" height="24"/>
<text class="s mono" x="180" y="92.32" text-anchor="middle">x2</text>
<text class="s m" x="20" y="120">row 1</text>
<rect class="bx" x="126" y="104" width="36" height="24"/>
<text class="s mono" x="144" y="120.32" text-anchor="middle">x1</text>
<rect class="bx" x="162" y="104" width="36" height="24"/>
<text class="s mono" x="180" y="120.32" text-anchor="middle">x2</text>
<rect class="bx" x="198" y="104" width="36" height="24"/>
<text class="s mono" x="216" y="120.32" text-anchor="middle">x3</text>
<text class="s m" x="20" y="148">row 2</text>
<rect class="bx" x="162" y="132" width="36" height="24"/>
<text class="s mono" x="180" y="148.32" text-anchor="middle">x2</text>
<rect class="bx" x="198" y="132" width="36" height="24"/>
<text class="s mono" x="216" y="148.32" text-anchor="middle">x3</text>
<rect class="bx" x="234" y="132" width="36" height="24"/>
<text class="s mono" x="252" y="148.32" text-anchor="middle">x4</text>
<text class="s m" x="20" y="176">row 3</text>
<rect class="bx" x="198" y="160" width="36" height="24"/>
<text class="s mono" x="216" y="176.32" text-anchor="middle">x3</text>
<rect class="bx" x="234" y="160" width="36" height="24"/>
<text class="s mono" x="252" y="176.32" text-anchor="middle">x4</text>
<rect class="bx" x="270" y="160" width="36" height="24"/>
<text class="s mono" x="288" y="176.32" text-anchor="middle">x5</text>
<text class="s m" x="20" y="204">row 4</text>
<rect class="bx" x="234" y="188" width="36" height="24"/>
<text class="s mono" x="252" y="204.32" text-anchor="middle">x4</text>
<rect class="bx" x="270" y="188" width="36" height="24"/>
<text class="s mono" x="288" y="204.32" text-anchor="middle">x5</text>
<rect class="bxw" x="306" y="188" width="36" height="24"/>
<text class="s mono wa" x="324" y="204.32" text-anchor="middle">?</text>
<text class="s m" x="20" y="232">row 5</text>
<rect class="bx" x="270" y="216" width="36" height="24"/>
<text class="s mono" x="288" y="232.32" text-anchor="middle">x5</text>
<rect class="bxw" x="306" y="216" width="36" height="24"/>
<text class="s mono wa" x="324" y="232.32" text-anchor="middle">?</text>
<rect class="bxw" x="342" y="216" width="36" height="24"/>
<text class="s mono wa" x="360" y="232.32" text-anchor="middle">?</text>
<path class="lw dash" d="M306,30 V246"/>
<text class="s wa" x="306" y="262" text-anchor="middle">end of buffer</text>
<text class="s wa" x="20" y="284">? = memory never allocated: garbage</text>
<text class="s ok" x="20" y="304">right shape (4, 3) stops at row 3</text>
</svg>
<figcaption>A wrong shape in as_strided makes the last windows read past the buffer end, so they show garbage.</figcaption>
</figure>

- The 1GB example: "If we were to actually create the windowed array from scratch, we would need ~1TB worth of memory to accommodate it. Thanks to the power of views, the new array only needs enough memory to contain the interpretation information (11 orders of magnitude less), and is created instantly."

### Source 3: StackOverflow — N-dimensional rolling window, copy blowup
**URL:** https://stackoverflow.com/questions/4936620/using-strides-for-an-efficient-moving-average-filter
**Author:** Stack Overflow (Paul and others), 2010

- "Moreover, if you're trying to get a multidimensional moving window, you risk having memory usage blow up whenever you inadvertently make a copy of your array. While the initial 'rolling' array is just a view into the memory of your original array, any intermediate steps that copy the array will make a copy that is orders of magnitude larger than your original array (i.e. Let's say that you're working with a 100x100 original array... The view into it (for a filter size of (3,3)) will be 98x98x3x3 but use the same memory as the original. However, any copies will use the amount of memory that a full 98x98x3x3 array would!!)"

<figure class="dg">
<svg viewBox="0 0 420 262" role="img" aria-label="Bar chart. The original 100 by 100 array holds 10,000 values. The 98 by 98 by 3 by 3 window view adds no values; it reads the same 10,000. A copy of the view holds 86,436 values, about 8.6 times the original."><title>Bar chart. The original 100 by 100 array holds 10,000 values. The 98 by 98 by 3 by 3 window view adds no values; it reads the same 10,000. A copy of the view holds 86,436 values, about 8.6 times the original.</title><desc>The window view is free, but a copy of it is 98×98×3×3 = 86,436 values, about 8.6 times the original.</desc>
<text class="h" x="20" y="22">Values in memory, 3×3 window</text>
<text class="s" x="20" y="50">original 100×100</text>
<rect class="bxa" x="20" y="58" width="34.7" height="24"/>
<text class="s mono" x="64" y="75">10,000</text>
<text class="s" x="20" y="108">window view 98×98×3×3</text>
<rect class="bxo" x="20" y="116" width="34.7" height="24"/>
<text class="s ok" x="64" y="133">no new values: reads the same 10,000</text>
<text class="s" x="20" y="166">copy of the view</text>
<rect class="bxw" x="20" y="174" width="300" height="24"/>
<text class="s mono wa" x="328" y="191">86,436</text>
<text class="s wa" x="20" y="224">a copy is ≈ 8.6× the original</text>
<text class="s m" x="20" y="248">1 GB array, window 1000: copy ≈ 1 TB</text>
</svg>
<figcaption>The window view is free, but a copy of it is 98×98×3×3 = 86,436 values, about 8.6 times the original.</figcaption>
</figure>

- "So what we get when we do b = rolling_window(a, filtsize) is an 8x8x3x3 array, that's actually a view into the same memory as the original 10x10 array."
- "using crazy striding tricks is great for when you want to vectorize moving window operations on a single axis of an ndarray... When you want to start doing this along multiple axes, it's possible, but you're usually better off with more specialized functions. (Such as scipy.ndimage, etc)"
- The copy danger recap: "However, because we're storing temporary arrays that are much bigger than our original array on each step of mean (or std or whatever), this is not at all memory efficient!"

## The single fact

Strided window views are the full kernel of vectorizable windows at zero memory cost — the shape `(N-W+1, W)` and stride `(stride, last_stride)` trick — with the copy boundary where the view spills past the buffer and the blowup where a copy of the view materializes.

## Source list

1. `scipy-lecture.md` — as_strided rolling window kernel, transpose as stride swap
2. `giov-window.md` — windowing with as_strided, spill-over safety boundary, 1GB → ~1TB
3. `so-rolling.md` — N-dimensional rolling window, copy blowup warning, scipy.ndimage alternative
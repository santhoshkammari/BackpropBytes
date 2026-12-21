# 095 — Shape, strides, Dtype and byte interpretation

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The ndarray consists of a contiguous one-dimensional segment of computer memory combined with an indexing scheme: the shape defines the N-dimensional bounds, the dtype defines how many bytes each element takes and how the bytes are interpreted, and the strides define how far to step each axis: the offset of an N-index (n0, n1, ..., nN-1) is noffset = sum(s_k * n_k) in bytes from the start of the buffer. C row-major order strides last = itemsize * prod(d_j for j > k); Fortran column-major order strides first = itemsize * prod(d_j for j < k); both are contiguous single-segment layouts. The memory layout attributes report this: shape, strides, ndim, itemsize, nbytes (= itemsize * size) and data. An array is aligned if the memory offsets for all elements and the base offset are multiples of itemsize, which matters for performance. The byte interpretation is explicit at the buffer level: `byteswap` exchanges byte order, `tobytes` returns the raw data bytes, and `ctypes.data` exposes a pointer that may be padded, misaligned or byte-swapped.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="A 2 by 3 float64 array with values 0 to 5. In C order the strides are 24 and 8 and the buffer reads 0 1 2 3 4 5, so element (1,1) is at byte 32. In Fortran order the strides are 8 and 16 and the buffer reads 0 3 1 4 2 5, so element (1,1) is at byte 24."><title>A 2 by 3 float64 array with values 0 to 5. In C order the strides are 24 and 8 and the buffer reads 0 1 2 3 4 5, so element (1,1) is at byte 32. In Fortran order the strides are 8 and 16 and the buffer reads 0 3 1 4 2 5, so element (1,1) is at byte 24.</title><desc>The same 2×3 array laid out two ways: the strides decide where each element sits, so (1,1) is at byte 32 in C order and byte 24 in F order.</desc>
<text class="h" x="20" y="20">shape (2,3), float64</text>
<rect class="bx" x="36" y="44" width="40" height="40"/><text class="mono" x="56" y="69" text-anchor="middle">0</text>
<rect class="bx" x="76" y="44" width="40" height="40"/><text class="mono" x="96" y="69" text-anchor="middle">1</text>
<rect class="bx" x="116" y="44" width="40" height="40"/><text class="mono" x="136" y="69" text-anchor="middle">2</text>
<rect class="bx" x="36" y="84" width="40" height="40"/><text class="mono" x="56" y="109" text-anchor="middle">3</text>
<rect class="bxo" x="76" y="84" width="40" height="40"/><text class="mono" x="96" y="109" text-anchor="middle">4</text>
<rect class="bx" x="116" y="84" width="40" height="40"/><text class="mono" x="136" y="109" text-anchor="middle">5</text>
<text class="s m" x="56" y="38" text-anchor="middle">0</text>
<text class="s m" x="96" y="38" text-anchor="middle">1</text>
<text class="s m" x="136" y="38" text-anchor="middle">2</text>
<text class="s m" x="26" y="68" text-anchor="middle">0</text>
<text class="s m" x="26" y="108" text-anchor="middle">1</text>
<text class="s" x="190" y="60">offset of (1,1) = Σ s_k·n_k</text>
<text class="s mono ac" x="190" y="84">C: 1·24 + 1·8  = 32</text>
<text class="s mono ac" x="190" y="106">F: 1·8  + 1·16 = 24</text>
<text class="s m" x="190" y="128">itemsize 8 bytes</text>
<text class="s" x="20" y="164">C order, strides (24, 8)</text>
<rect class="bx" x="20" y="172" width="64" height="30"/><text class="mono" x="52" y="192" text-anchor="middle">0</text><text class="s m" x="52" y="218" text-anchor="middle">0</text>
<rect class="bx" x="84" y="172" width="64" height="30"/><text class="mono" x="116" y="192" text-anchor="middle">1</text><text class="s m" x="116" y="218" text-anchor="middle">8</text>
<rect class="bx" x="148" y="172" width="64" height="30"/><text class="mono" x="180" y="192" text-anchor="middle">2</text><text class="s m" x="180" y="218" text-anchor="middle">16</text>
<rect class="bx" x="212" y="172" width="64" height="30"/><text class="mono" x="244" y="192" text-anchor="middle">3</text><text class="s m" x="244" y="218" text-anchor="middle">24</text>
<rect class="bxo" x="276" y="172" width="64" height="30"/><text class="mono" x="308" y="192" text-anchor="middle">4</text><text class="s m" x="308" y="218" text-anchor="middle">32</text>
<rect class="bx" x="340" y="172" width="64" height="30"/><text class="mono" x="372" y="192" text-anchor="middle">5</text><text class="s m" x="372" y="218" text-anchor="middle">40</text>
<text class="s" x="20" y="240">F order, strides (8, 16)</text>
<rect class="bx" x="20" y="248" width="64" height="30"/><text class="mono" x="52" y="268" text-anchor="middle">0</text><text class="s m" x="52" y="294" text-anchor="middle">0</text>
<rect class="bx" x="84" y="248" width="64" height="30"/><text class="mono" x="116" y="268" text-anchor="middle">3</text><text class="s m" x="116" y="294" text-anchor="middle">8</text>
<rect class="bx" x="148" y="248" width="64" height="30"/><text class="mono" x="180" y="268" text-anchor="middle">1</text><text class="s m" x="180" y="294" text-anchor="middle">16</text>
<rect class="bxo" x="212" y="248" width="64" height="30"/><text class="mono" x="244" y="268" text-anchor="middle">4</text><text class="s m" x="244" y="294" text-anchor="middle">24</text>
<rect class="bx" x="276" y="248" width="64" height="30"/><text class="mono" x="308" y="268" text-anchor="middle">2</text><text class="s m" x="308" y="294" text-anchor="middle">32</text>
<rect class="bx" x="340" y="248" width="64" height="30"/><text class="mono" x="372" y="268" text-anchor="middle">5</text><text class="s m" x="372" y="294" text-anchor="middle">40</text>
<text class="s m" x="410" y="218">byte</text>
<text class="s m" x="410" y="294">byte</text>
</svg>
<figcaption>The same 2×3 array laid out two ways: the strides decide where each element sits, so (1,1) is at byte 32 in C order and byte 24 in F order.</figcaption>
</figure>

## Deep reads

### Source 1: NumPy docs — internal memory layout: the strided offset formula, C/Fortran order, contiguity and alignment
**URL:** https://numpy.org/doc/stable/reference/arrays.ndarray.html
**Author:** NumPy Documentation

- "An instance of class ndarray consists of a contiguous one-dimensional segment of computer memory (owned by the array, or by some other object), combined with an indexing scheme that maps N integers into the location of an item in the block."
- "In a strided scheme, the N-dimensional index (n0, n1, ..., nN-1) corresponds to the offset (in bytes): noffset = sum(s_k * n_k) from the beginning of the memory block associated with the array."
- "The column-major order (used, for example, in the Fortran language and in Matlab) and row-major order (used in C) schemes are just specific kinds of strided scheme... scolumn k = itemsize * prod(d_j, j=0..k-1), srow k = itemsize * prod(d_j, j=k+1..N-1)."
- "Both the C and Fortran orders are contiguous, i.e., single-segment, memory layouts, in which every part of the memory block can be accessed by some combination of the indices."
- "An array is considered aligned if the memory offsets for all elements and the base offset itself is a multiple of self.itemsize. Understanding memory-alignment leads to better performance on most hardware."
- "Data in new ndarrays is in the row-major (C) order, unless otherwise specified, but, for example, basic array slicing often produces views in a different scheme."
- "It does not generally hold that self.strides[-1] == self.itemsize for C-style contiguous arrays or self.strides[0] == self.itemsize for Fortran-style contiguous arrays is true."

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="x is a 3 by 4 int64 array with strides 32 and 8. The slice y = x[:, ::2] is a 3 by 2 view with strides 32 and 16: it uses items 0, 2, 4, 6, 8 and 10 of the same buffer and skips the others, so it is not contiguous."><title>x is a 3 by 4 int64 array with strides 32 and 8. The slice y = x[:, ::2] is a 3 by 2 view with strides 32 and 16: it uses items 0, 2, 4, 6, 8 and 10 of the same buffer and skips the others, so it is not contiguous.</title><desc>Taking every second column only doubles the last stride, so y reads every other item of x's buffer.</desc>
<text class="h" x="20" y="22">a slice is a new stride, not a copy</text>
<text class="s mono" x="20" y="44">x = np.arange(12).reshape(3, 4)</text>
<rect class="bxo" x="20" y="60" width="40" height="40"/><text class="mono" x="40" y="85" text-anchor="middle">0</text><rect class="bx" x="60" y="60" width="40" height="40"/><text class="mono" x="80" y="85" text-anchor="middle">1</text><rect class="bxo" x="100" y="60" width="40" height="40"/><text class="mono" x="120" y="85" text-anchor="middle">2</text><rect class="bx" x="140" y="60" width="40" height="40"/><text class="mono" x="160" y="85" text-anchor="middle">3</text><rect class="bxo" x="20" y="100" width="40" height="40"/><text class="mono" x="40" y="125" text-anchor="middle">4</text><rect class="bx" x="60" y="100" width="40" height="40"/><text class="mono" x="80" y="125" text-anchor="middle">5</text><rect class="bxo" x="100" y="100" width="40" height="40"/><text class="mono" x="120" y="125" text-anchor="middle">6</text><rect class="bx" x="140" y="100" width="40" height="40"/><text class="mono" x="160" y="125" text-anchor="middle">7</text><rect class="bxo" x="20" y="140" width="40" height="40"/><text class="mono" x="40" y="165" text-anchor="middle">8</text><rect class="bx" x="60" y="140" width="40" height="40"/><text class="mono" x="80" y="165" text-anchor="middle">9</text><rect class="bxo" x="100" y="140" width="40" height="40"/><text class="mono" x="120" y="165" text-anchor="middle">10</text><rect class="bx" x="140" y="140" width="40" height="40"/><text class="mono" x="160" y="165" text-anchor="middle">11</text>
<text class="s mono" x="210" y="82">x.strides = (32, 8)</text>
<text class="s mono ac" x="210" y="112">y = x[:, ::2]</text>
<text class="s mono ac" x="210" y="134">y.strides = (32, 16)</text>
<text class="s mono" x="210" y="156">y.shape = (3, 2)</text>
<text class="s wa" x="210" y="178">not contiguous: gaps</text>
<text class="s" x="20" y="204">one shared buffer (int64, 8 bytes each)</text>
<rect class="bxo" x="20" y="212" width="36" height="28"/><text class="s mono" x="38" y="231" text-anchor="middle">0</text><text class="s m" x="38" y="256" text-anchor="middle">0</text><rect class="bx" x="56" y="212" width="36" height="28"/><text class="s mono" x="74" y="231" text-anchor="middle">1</text><text class="s m" x="74" y="256" text-anchor="middle">8</text><rect class="bxo" x="92" y="212" width="36" height="28"/><text class="s mono" x="110" y="231" text-anchor="middle">2</text><text class="s m" x="110" y="256" text-anchor="middle">16</text><rect class="bx" x="128" y="212" width="36" height="28"/><text class="s mono" x="146" y="231" text-anchor="middle">3</text><text class="s m" x="146" y="256" text-anchor="middle">24</text><rect class="bxo" x="164" y="212" width="36" height="28"/><text class="s mono" x="182" y="231" text-anchor="middle">4</text><text class="s m" x="182" y="256" text-anchor="middle">32</text><rect class="bx" x="200" y="212" width="36" height="28"/><text class="s mono" x="218" y="231" text-anchor="middle">5</text><text class="s m" x="218" y="256" text-anchor="middle">40</text><rect class="bxo" x="236" y="212" width="36" height="28"/><text class="s mono" x="254" y="231" text-anchor="middle">6</text><text class="s m" x="254" y="256" text-anchor="middle">48</text><rect class="bx" x="272" y="212" width="36" height="28"/><text class="s mono" x="290" y="231" text-anchor="middle">7</text><text class="s m" x="290" y="256" text-anchor="middle">56</text><rect class="bxo" x="308" y="212" width="36" height="28"/><text class="s mono" x="326" y="231" text-anchor="middle">8</text><text class="s m" x="326" y="256" text-anchor="middle">64</text><rect class="bx" x="344" y="212" width="36" height="28"/><text class="s mono" x="362" y="231" text-anchor="middle">9</text><text class="s m" x="362" y="256" text-anchor="middle">72</text><rect class="bxo" x="380" y="212" width="36" height="28"/><text class="s mono" x="398" y="231" text-anchor="middle">10</text><text class="s m" x="398" y="256" text-anchor="middle">80</text><rect class="bx" x="416" y="212" width="36" height="28"/><text class="s mono" x="434" y="231" text-anchor="middle">11</text><text class="s m" x="434" y="256" text-anchor="middle">88</text>
<text class="s m" x="20" y="280">byte offset; highlighted = items y uses</text>
</svg>
<figcaption>Taking every second column only doubles the last stride, so y reads every other item of x's buffer.</figcaption>
</figure>

### Source 2: NumPy 1.23 reference — itemsize, nbytes, dtype byte order, and the memory-location contract
**URL:** https://numpy.org/doc/1.23/numpy-ref.pdf
**Author:** NumPy Documentation

- "An associated data-type object describes the format of each element in the array (its byte-order, how many bytes it occupies in memory, whether it is an integer, a floating point number, or something else, etc.)"
- "`ndarray.itemsize`: Length of one array element in bytes. `x = np.array([1,2,3], dtype=np.float64)`, `x.itemsize` = 8. `x = np.array([1,2,3], dtype=np.complex128)`, `x.itemsize` = 16."
- "`ndarray.nbytes`: Total bytes consumed by the elements of the array. Notes: Does not include memory consumed by non-element attributes. `x = np.zeros((3,5,2), dtype=np.complex128)`, `x.nbytes` = 480."
- "`ndarray.base`: Base object if memory is from some other object. `y = x[2:]`, `y.base is x` = True."

### Source 3: NumPy 1.22 reference — byteswap, tobytes, and buffered reinterpretation of raw bytes
**URL:** https://numpy.org/doc/1.22/numpy-ref.pdf
**Author:** NumPy Documentation

- "`ndarray.byteswap` (inplace): Swap the bytes of the array elements."
- "`ndarray.tobytes` (order): Construct Python bytes containing the raw data bytes in the array."
- "An ndarray consists of a contiguous one-dimensional segment of computer memory (owned by the array, or by some other object), combined with an indexing scheme that maps N integers into the location of an item in the block."
- "The type of items in the array is specified by a separate data-type object (dtype)... How many bytes each item takes and how the bytes are interpreted is defined by the data-type object associated with the array."

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="The bytes 01 00 00 00 from np.array([1], dtype little-endian int32) read as 1 with little-endian int32, as 16777216 with big-endian int32, and as two int16 values 1 and 0. After byteswap the bytes are 00 00 00 01, which read as 16777216 with little-endian int32."><title>The bytes 01 00 00 00 from np.array([1], dtype little-endian int32) read as 1 with little-endian int32, as 16777216 with big-endian int32, and as two int16 values 1 and 0. After byteswap the bytes are 00 00 00 01, which read as 16777216 with little-endian int32.</title><desc>The buffer is only bytes; the dtype's size and byte order decide what number they mean, and byteswap reverses the bytes inside each element.</desc>
<text class="h" x="20" y="22">same 4 bytes, different readings</text>
<rect class="bxa" x="20" y="38" width="60" height="34"/><text class="mono" x="50" y="61" text-anchor="middle">01</text>
<rect class="bxa" x="80" y="38" width="60" height="34"/><text class="mono" x="110" y="61" text-anchor="middle">00</text>
<rect class="bxa" x="140" y="38" width="60" height="34"/><text class="mono" x="170" y="61" text-anchor="middle">00</text>
<rect class="bxa" x="200" y="38" width="60" height="34"/><text class="mono" x="230" y="61" text-anchor="middle">00</text>
<text class="s m" x="50" y="88" text-anchor="middle">+0</text><text class="s m" x="110" y="88" text-anchor="middle">+1</text><text class="s m" x="170" y="88" text-anchor="middle">+2</text><text class="s m" x="230" y="88" text-anchor="middle">+3</text>
<text class="s mono" x="276" y="52">np.array([1],</text>
<text class="s mono" x="276" y="68">  dtype='&lt;i4')</text>
<text class="s mono ok" x="20" y="120">'&lt;i4' little-endian → 1</text>
<text class="s mono wa" x="20" y="144">'&gt;i4' big-endian    → 16777216</text>
<text class="s mono" x="20" y="168">'&lt;i2' two items     → [1, 0]</text>
<text class="s" x="20" y="202">after byteswap():</text>
<rect class="bxw" x="20" y="212" width="60" height="34"/><text class="mono" x="50" y="235" text-anchor="middle">00</text>
<rect class="bxw" x="80" y="212" width="60" height="34"/><text class="mono" x="110" y="235" text-anchor="middle">00</text>
<rect class="bxw" x="140" y="212" width="60" height="34"/><text class="mono" x="170" y="235" text-anchor="middle">00</text>
<rect class="bxw" x="200" y="212" width="60" height="34"/><text class="mono" x="230" y="235" text-anchor="middle">01</text>
<text class="s mono" x="276" y="226">'&lt;i4' now reads</text>
<text class="s mono wa" x="276" y="244">16777216</text>
</svg>
<figcaption>The buffer is only bytes; the dtype's size and byte order decide what number they mean, and byteswap reverses the bytes inside each element.</figcaption>
</figure>

## The single fact

Shape/strides/byte-interpretation: the N-index maps to the 1D buffer via noffset = sum(s_k * n_k), C and Fortran orders are both contiguous, and the dtype says how the bytes are interpreted — `byteswap`, `tobytes`, `itemsize` and alignment complete the picture.

## Source list

1. `numpy-docs-layout.md` — the strided offset formula, C/Fortran strides, contiguity, alignment
2. `numpy123-bytes.md` — itemsize, nbytes, dtype byte order, buffer contract
3. `numpy122-bytes.md` — byteswap and tobytes, the raw-byte contract

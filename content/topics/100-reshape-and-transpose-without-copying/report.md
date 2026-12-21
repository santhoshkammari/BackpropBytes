# 100 — Reshape and transpose without copying

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Transposes and reshapes are view operations: a transpose swaps strides (never copies, never moves data), and reshape reinterprets the same buffer under a new shape. Both are visible via `.base`: `reshaped.base is arr` is a view; `arr.T.base is None` (for contiguous arrays). The boundary is when a reshape cannot be represented by changing strides — `a` reshaped (3,2).T `b = a.T`; `c = b.reshape(3*2)` yields `array([0,2,4,1,3,5])`, not the original byte order — the memory must be reordered by a copy. Other view cases: negative-stride `x[::-1]` with strides `-4`, strided slices `x[::2,::3,::4]`, `.view()` which only changes dtype/shape, and `ravel` (view when possible) versus `flatten` (always copy). Reshape uses C order by default (row-major), and the `order` parameter tells how to fill the new shape.

<figure class="dg">
<svg viewBox="0 0 480 324" role="img" aria-label="a is arange 6 as int8 reshaped to 3 by 2 with strides 2 and 1. b = a.T is 2 by 3 with strides 1 and 2 over the same 6 bytes. c = b.reshape(6) must read 0 2 4 1 3 5, which needs byte steps of +2, +2, −3, +2, +2. No single stride fits, so NumPy copies."><title>a is arange 6 as int8 reshaped to 3 by 2 with strides 2 and 1. b = a.T is 2 by 3 with strides 1 and 2 over the same 6 bytes. c = b.reshape(6) must read 0 2 4 1 3 5, which needs byte steps of +2, +2, −3, +2, +2. No single stride fits, so NumPy copies.</title><desc>b is a free view of a, but flattening b needs an uneven walk through the bytes, so reshape falls back to a copy.</desc>
<text class="h" x="20" y="22">when reshape must copy</text>
<text class="s mono" x="20" y="44">a = np.arange(6, dtype=np.int8).reshape(3,2)</text>
<rect class="bx" x="20" y="60" width="30" height="30"/><text class="s mono" x="35" y="80" text-anchor="middle">0</text><rect class="bx" x="50" y="60" width="30" height="30"/><text class="s mono" x="65" y="80" text-anchor="middle">1</text><rect class="bx" x="20" y="90" width="30" height="30"/><text class="s mono" x="35" y="110" text-anchor="middle">2</text><rect class="bx" x="50" y="90" width="30" height="30"/><text class="s mono" x="65" y="110" text-anchor="middle">3</text><rect class="bx" x="20" y="120" width="30" height="30"/><text class="s mono" x="35" y="140" text-anchor="middle">4</text><rect class="bx" x="50" y="120" width="30" height="30"/><text class="s mono" x="65" y="140" text-anchor="middle">5</text>
<text class="s" x="20" y="166">a (3,2) strides (2,1)</text>
<rect class="bx" x="240" y="60" width="30" height="30"/><text class="s mono" x="255" y="80" text-anchor="middle">0</text><rect class="bx" x="270" y="60" width="30" height="30"/><text class="s mono" x="285" y="80" text-anchor="middle">2</text><rect class="bx" x="300" y="60" width="30" height="30"/><text class="s mono" x="315" y="80" text-anchor="middle">4</text><rect class="bx" x="240" y="90" width="30" height="30"/><text class="s mono" x="255" y="110" text-anchor="middle">1</text><rect class="bx" x="270" y="90" width="30" height="30"/><text class="s mono" x="285" y="110" text-anchor="middle">3</text><rect class="bx" x="300" y="90" width="30" height="30"/><text class="s mono" x="315" y="110" text-anchor="middle">5</text>
<text class="s ac" x="240" y="166">b = a.T (2,3) strides (1,2)</text>
<text class="s" x="20" y="188">one shared buffer, 1 byte per item</text>
<rect class="bxa" x="20" y="196" width="50" height="30"/><text class="mono" x="45" y="216" text-anchor="middle">0</text><text class="s m" x="45" y="242" text-anchor="middle">0</text><rect class="bxa" x="70" y="196" width="50" height="30"/><text class="mono" x="95" y="216" text-anchor="middle">1</text><text class="s m" x="95" y="242" text-anchor="middle">1</text><rect class="bxa" x="120" y="196" width="50" height="30"/><text class="mono" x="145" y="216" text-anchor="middle">2</text><text class="s m" x="145" y="242" text-anchor="middle">2</text><rect class="bxa" x="170" y="196" width="50" height="30"/><text class="mono" x="195" y="216" text-anchor="middle">3</text><text class="s m" x="195" y="242" text-anchor="middle">3</text><rect class="bxa" x="220" y="196" width="50" height="30"/><text class="mono" x="245" y="216" text-anchor="middle">4</text><text class="s m" x="245" y="242" text-anchor="middle">4</text><rect class="bxa" x="270" y="196" width="50" height="30"/><text class="mono" x="295" y="216" text-anchor="middle">5</text><text class="s m" x="295" y="242" text-anchor="middle">5</text>
<text class="s m" x="330" y="242">byte</text>
<text class="s mono" x="20" y="272">c = b.reshape(6) → [0 2 4 1 3 5]</text>
<text class="s wa" x="20" y="294">byte steps needed: +2 +2 −3 +2 +2</text>
<text class="s wa" x="20" y="314">no single stride fits, so NumPy copies</text>
</svg>
<figcaption>b is a free view of a, but flattening b needs an uneven walk through the bytes, so reshape falls back to a copy.</figcaption>
</figure>

## Deep reads

### Source 1: Scipy lecture notes — transpose replaying strides, reshape copy fallback
**URL:** https://scipy-lectures.org/advanced/advanced_numpy/index.html
**Author:** SciPy lecture notes

- "Everything can be represented by changing only shape, strides, and possibly adjusting the data pointer! Never makes copies of the data."
- "Similarly, transposes never make copies (it just swaps strides): x = np.zeros((10,10,10)) with x.strides = (800, 80, 8); x.T.strides = (8, 80, 800)."
- "But: not all reshaping operations can be represented by playing with strides: a = np.arange(6, dtype=np.int8).reshape(3,2); b = a.T; c = b.reshape(3*2) = array([0,2,4,1,3,5]). Here, there is no way to represent the array c given one stride and the block of memory for a. Therefore, the reshape operation needs to make a copy here."
- "Transposition does not affect the memory layout of the data, only strides."
- `.view()`: "makes views, does not copy (or alter) the memory block — only changes the dtype (and adjusts array shape)."
- "Negative strides: y = x[::-1]; y.strides = (-4,)."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Transpose: x of shape 10 by 10 by 10 has strides 800, 80, 8, and x.T has strides 8, 80, 800 over the same buffer. Negative stride: for an int32 array of 6 items, y = x[::-1] starts at byte 20 and steps −4 bytes."><title>Transpose: x of shape 10 by 10 by 10 has strides 800, 80, 8, and x.T has strides 8, 80, 800 over the same buffer. Negative stride: for an int32 array of 6 items, y = x[::-1] starts at byte 20 and steps −4 bytes.</title><desc>A transpose reverses the stride tuple, and a reversed slice moves the start pointer to the last item and uses a negative stride.</desc>
<defs><marker id="d116a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d116b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">x.T swaps the strides</text>
<text class="s mono" x="20" y="54">x.strides</text>
<rect class="bx" x="200" y="36" width="60" height="28"/><text class="s mono" x="230" y="55" text-anchor="middle">800</text>
<rect class="bx" x="270" y="36" width="60" height="28"/><text class="s mono" x="300" y="55" text-anchor="middle">80</text>
<rect class="bx" x="340" y="36" width="60" height="28"/><text class="s mono" x="370" y="55" text-anchor="middle">8</text>
<text class="s mono ac" x="20" y="124">x.T.strides</text>
<rect class="bxa" x="200" y="106" width="60" height="28"/><text class="s mono" x="230" y="125" text-anchor="middle">8</text>
<rect class="bxa" x="270" y="106" width="60" height="28"/><text class="s mono" x="300" y="125" text-anchor="middle">80</text>
<rect class="bxa" x="340" y="106" width="60" height="28"/><text class="s mono" x="370" y="125" text-anchor="middle">800</text>
<path class="ln" d="M230,64 L366,104" marker-end="url(#d116a)"/>
<path class="ln" d="M300,64 V104" marker-end="url(#d116a)"/>
<path class="ln" d="M370,64 L234,104" marker-end="url(#d116a)"/>
<text class="s m" x="20" y="74">shape (10,10,10)</text>
<text class="s ok" x="20" y="160">same buffer, no data moved</text>
<text class="h" x="20" y="196">x[::-1]: a negative stride</text>
<rect class="bx" x="20" y="214" width="40" height="30"/><text class="s mono" x="40" y="234" text-anchor="middle">0</text><rect class="bx" x="60" y="214" width="40" height="30"/><text class="s mono" x="80" y="234" text-anchor="middle">4</text><rect class="bx" x="100" y="214" width="40" height="30"/><text class="s mono" x="120" y="234" text-anchor="middle">8</text><rect class="bx" x="140" y="214" width="40" height="30"/><text class="s mono" x="160" y="234" text-anchor="middle">12</text><rect class="bx" x="180" y="214" width="40" height="30"/><text class="s mono" x="200" y="234" text-anchor="middle">16</text><rect class="bxa" x="220" y="214" width="40" height="30"/><text class="s mono" x="240" y="234" text-anchor="middle">20</text>
<path class="la" d="M240,246 Q220,266 202,247" marker-end="url(#d116b)"/><path class="la" d="M200,246 Q180,266 162,247" marker-end="url(#d116b)"/><path class="la" d="M160,246 Q140,266 122,247" marker-end="url(#d116b)"/><path class="la" d="M120,246 Q100,266 82,247" marker-end="url(#d116b)"/><path class="la" d="M80,246 Q60,266 42,247" marker-end="url(#d116b)"/>
<text class="s mono" x="310" y="222">y = x[::-1]</text>
<text class="s mono ac" x="310" y="244">strides (-4,)</text>
<text class="s ac" x="310" y="266">starts at byte 20</text>
<text class="s m" x="20" y="290">int32 x, 6 items (byte offsets shown): no copy</text>
</svg>
<figcaption>A transpose reverses the stride tuple, and a reversed slice moves the start pointer to the last item and uses a negative stride.</figcaption>
</figure>

### Source 2: datarekha — reshape and transpose: views, base, ravel vs flatten
**URL:** https://datarekha.com/numpy/reshape/
**Author:** datarekha

- "Reshape never moves.data — it only changes how the same run of memory is read. `arr.reshape(new_shape)` returns a view with the same data, read under a new shape — no copy, the same memory just interpreted differently."
- "Note: reshape returns a view when the memory layout allows it (contiguous arrays usually qualify). If not — e.g. after a non-trivial transpose — NumPy falls back to a copy. Check `arr.base is not None` to confirm you have a view."
- "`transpose((2, 0, 1))` reads as: 'old axis 2 becomes new axis 0, old axis 0 becomes new axis 1, old axis 1 becomes new axis 2.'"
- "`ravel()` — returns a view when possible (so cheap, but mutations propagate). `flatten()` — always returns a copy (safe to mutate)."
- "r[0] = 999 (affects A...); f[0] = -1 (never affects A)."

<figure class="dg">
<svg viewBox="0 0 480 224" role="img" aria-label="transpose((2, 0, 1)) on a float64 array of shape 2, 3, 4 with strides 96, 32, 8: old axis 2 becomes new axis 0, old axis 0 becomes new axis 1, old axis 1 becomes new axis 2. The new shape is 4, 2, 3 with strides 8, 96, 32."><title>transpose((2, 0, 1)) on a float64 array of shape 2, 3, 4 with strides 96, 32, 8: old axis 2 becomes new axis 0, old axis 0 becomes new axis 1, old axis 1 becomes new axis 2. The new shape is 4, 2, 3 with strides 8, 96, 32.</title><desc>Each old axis moves to its new place and takes its size and stride with it; the bytes do not move.</desc>
<defs><marker id="d116c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="20">np.zeros((2,3,4)).transpose((2,0,1))</text>
<text class="s m" x="20" y="44">old shape (2,3,4), float64</text>
<rect class="bx" x="20" y="52" width="130" height="44" rx="5"/><text class="s" x="85" y="70" text-anchor="middle">old axis 0</text><text class="s m" x="85" y="87" text-anchor="middle">size 2, 96 B</text>
<rect class="bx" x="175" y="52" width="130" height="44" rx="5"/><text class="s" x="240" y="70" text-anchor="middle">old axis 1</text><text class="s m" x="240" y="87" text-anchor="middle">size 3, 32 B</text>
<rect class="bx" x="330" y="52" width="130" height="44" rx="5"/><text class="s" x="395" y="70" text-anchor="middle">old axis 2</text><text class="s m" x="395" y="87" text-anchor="middle">size 4, 8 B</text>
<path class="la" d="M395,96 L87,148" marker-end="url(#d116c)"/>
<path class="la" d="M85,96 L238,148" marker-end="url(#d116c)"/>
<path class="la" d="M240,96 L393,148" marker-end="url(#d116c)"/>
<rect class="bxa" x="20" y="150" width="130" height="44" rx="5"/><text class="s" x="85" y="168" text-anchor="middle">new axis 0</text><text class="s m" x="85" y="185" text-anchor="middle">size 4, 8 B</text>
<rect class="bxa" x="175" y="150" width="130" height="44" rx="5"/><text class="s" x="240" y="168" text-anchor="middle">new axis 1</text><text class="s m" x="240" y="185" text-anchor="middle">size 2, 96 B</text>
<rect class="bxa" x="330" y="150" width="130" height="44" rx="5"/><text class="s" x="395" y="168" text-anchor="middle">new axis 2</text><text class="s m" x="395" y="185" text-anchor="middle">size 3, 32 B</text>
<text class="s ac" x="20" y="214">new shape (4,2,3), strides (8,96,32)</text>
</svg>
<figcaption>Each old axis moves to its new place and takes its size and stride with it; the bytes do not move.</figcaption>
</figure>

### Source 3: codegive — when reshape creates a copy: the transposed array case
**URL:** https://codegive.com/blog/numpy_reshape_without_copy.php
**Author:** codegive (NickCinz)

- "A copy is typically created when the internal memory layout needs to be reordered or when you reshape a non-contiguous array (e.g. a transposed array or a slice with non-unit strides) into a contiguous block."
- "How to check if it's a view or a copy: the `.base` attribute. If `reshaped_array.base is the original array`, it's a view. If `reshaped_array.base is None`, it's an independent copy. You can also check `array.flags['OWNDATA']` — False for a view, True for a copy."
- Example: `arr = np.arange(9).reshape((3,3))` → `arr_t = arr.T` → `arr_t.reshape((9,))` returns C-contiguous but a copy ("Is arr_t_reshaped a view of arr_t? False"}, flags C_CONTIGUOUS True).
- "Transposed arrays (.T) and slices that skip elements (::2 for example) often break contiguity, and subsequent reshape operations designed to restore contiguity will result in a copy."

## The single fact

Transpose swaps strides; reshape reinterprets the same buffer. Both are views when strides suffice — check `.base` — and reshapes of non-contiguous arrays (transposed, strided) are forced to copy.

## Source list

1. `scipy-lecture.md` — transpose = stride swap (never copy), reshape copy fallback, view semantics
2. `datarekha-reshape.md` — reshape zero-copy, `base` check, ravel vs flatten, transpose permutation
3. `codegive-copy.md` — the copy boundary: transposed arrays, strided slices, OWNDATA check

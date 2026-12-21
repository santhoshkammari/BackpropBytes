# 101 — Transpose and stride changes, reshape with -1, flatten vs ravel, batches and images

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A transpose is a stride swap: it changes which axes the array thinks it sees without touching a single byte. A reshape is a reinterpretation of the same buffer under a new shape — and it is a view only when the new shape can be represented by strides. The copy decision is visible in `.base` (view) and `OWNDATA` (copy): `reshape` of a contiguous C-array stays a view; reshape after a nontrivial transpose or after a strided slice such as `arr[:, ::2]` (non-contiguous) forces a copy, because the layout must be reordered. `flatten` always copies; `ravel` copies only when it must. Non-contiguous transposes such as `img[..., ::-1]` get rejected by OpenCV's writing function and are fixed with `np.ascontiguousarray`. The image interface: channels-last `(H, W, C)` holds contiguous channels (`R, G, B, R, G, B`) with strides `(3W, 3, 1)` in row-major memory, while PyTorch wants channels-first `(C, H, W)`. The layout conversion must be `transpose((2, 0, 1))` — a free view that is then non-contiguous — never `reshape(3, H, W)`, which scrambles the channels because it only reinterprets the flat sequence. A batch of `N` such images is `np.stack` on a new leading axis, and the memory is `4NCHW` bytes for `float32`.

<figure class="dg">
<svg viewBox="0 0 420 258" role="img" aria-label="A uint8 image with H 2, W 2 and 3 channels is one buffer of 12 bytes R G B R G B. One step on the channel axis is 1 byte, on the width axis 3 bytes, on the height axis 3W which is 6 bytes. Strides are (3W, 3, 1)."><title>A uint8 image with H 2, W 2 and 3 channels is one buffer of 12 bytes R G B R G B. One step on the channel axis is 1 byte, on the width axis 3 bytes, on the height axis 3W which is 6 bytes. Strides are (3W, 3, 1).</title><desc>Channels-last memory: the 3 colours of one pixel sit side by side, so the strides are (3W, 3, 1).</desc>
<defs><marker id="d117aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">HWC buffer: H=2, W=2, uint8</text>
<path class="ln" d="M32,60 V54 H208 V60"/>
<text class="s m" x="120" y="47" text-anchor="middle">row 0</text>
<path class="ln" d="M212,60 V54 H388 V60"/>
<text class="s m" x="300" y="47" text-anchor="middle">row 1</text>
<path class="gr" d="M32,92 V86 H118 V92"/>
<text class="s mono m" x="75" y="79" text-anchor="middle">(0,0)</text>
<path class="gr" d="M122,92 V86 H208 V92"/>
<text class="s mono m" x="165" y="79" text-anchor="middle">(0,1)</text>
<path class="gr" d="M212,92 V86 H298 V92"/>
<text class="s mono m" x="255" y="79" text-anchor="middle">(1,0)</text>
<path class="gr" d="M302,92 V86 H388 V92"/>
<text class="s mono m" x="345" y="79" text-anchor="middle">(1,1)</text>
<rect class="bxa" x="30" y="100" width="30" height="30"/>
<text class="mono" x="45" y="120.04" text-anchor="middle">R</text>
<text class="s m" x="45" y="146" text-anchor="middle">0</text>
<rect class="bx" x="60" y="100" width="30" height="30"/>
<text class="mono" x="75" y="120.04" text-anchor="middle">G</text>
<text class="s m" x="75" y="146" text-anchor="middle">1</text>
<rect class="bx" x="90" y="100" width="30" height="30"/>
<text class="mono" x="105" y="120.04" text-anchor="middle">B</text>
<text class="s m" x="105" y="146" text-anchor="middle">2</text>
<rect class="bx" x="120" y="100" width="30" height="30"/>
<text class="mono" x="135" y="120.04" text-anchor="middle">R</text>
<text class="s m" x="135" y="146" text-anchor="middle">3</text>
<rect class="bx" x="150" y="100" width="30" height="30"/>
<text class="mono" x="165" y="120.04" text-anchor="middle">G</text>
<text class="s m" x="165" y="146" text-anchor="middle">4</text>
<rect class="bx" x="180" y="100" width="30" height="30"/>
<text class="mono" x="195" y="120.04" text-anchor="middle">B</text>
<text class="s m" x="195" y="146" text-anchor="middle">5</text>
<rect class="bx" x="210" y="100" width="30" height="30"/>
<text class="mono" x="225" y="120.04" text-anchor="middle">R</text>
<text class="s m" x="225" y="146" text-anchor="middle">6</text>
<rect class="bx" x="240" y="100" width="30" height="30"/>
<text class="mono" x="255" y="120.04" text-anchor="middle">G</text>
<text class="s m" x="255" y="146" text-anchor="middle">7</text>
<rect class="bx" x="270" y="100" width="30" height="30"/>
<text class="mono" x="285" y="120.04" text-anchor="middle">B</text>
<text class="s m" x="285" y="146" text-anchor="middle">8</text>
<rect class="bx" x="300" y="100" width="30" height="30"/>
<text class="mono" x="315" y="120.04" text-anchor="middle">R</text>
<text class="s m" x="315" y="146" text-anchor="middle">9</text>
<rect class="bx" x="330" y="100" width="30" height="30"/>
<text class="mono" x="345" y="120.04" text-anchor="middle">G</text>
<text class="s m" x="345" y="146" text-anchor="middle">10</text>
<rect class="bx" x="360" y="100" width="30" height="30"/>
<text class="mono" x="375" y="120.04" text-anchor="middle">B</text>
<text class="s m" x="375" y="146" text-anchor="middle">11</text>
<path class="gr" d="M45,152 V212"/>
<path class="gr" d="M75,152 V168"/>
<path class="la" d="M45,168 H73" marker-end="url(#d117aa)"/>
<text class="s" x="84" y="172">+1: next channel</text>
<path class="gr" d="M135,152 V190"/>
<path class="la" d="M45,190 H133" marker-end="url(#d117aa)"/>
<text class="s" x="144" y="194">+3: next pixel</text>
<path class="gr" d="M225,152 V212"/>
<path class="la" d="M45,212 H223" marker-end="url(#d117aa)"/>
<text class="s" x="234" y="216">+6 = 3W: next row</text>
<text class="s mono ac" x="210" y="244" text-anchor="middle">strides (3W, 3, 1) = (6, 3, 1)</text>
</svg>
<figcaption>Channels-last memory: the 3 colours of one pixel sit side by side, so the strides are (3W, 3, 1).</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 420 250" role="img" aria-label="The same 12-value HWC buffer read two ways. transpose((2,0,1)) gives three planes R, G and B, each with one colour. reshape(3,2,2) cuts the flat order into three planes that mix R, G and B."><title>The same 12-value HWC buffer read two ways. transpose((2,0,1)) gives three planes R, G and B, each with one colour. reshape(3,2,2) cuts the flat order into three planes that mix R, G and B.</title><desc>transpose moves whole axes, so each plane holds one colour; reshape cuts the flat R, G, B sequence, so the colours get mixed.</desc>
<defs><marker id="d117ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One buffer: H=2, W=2, C=3</text>
<rect class="bx" x="30" y="34" width="30" height="26"/>
<text class="s mono" x="45" y="51.32" text-anchor="middle">R0</text>
<rect class="bx" x="60" y="34" width="30" height="26"/>
<text class="s mono" x="75" y="51.32" text-anchor="middle">G0</text>
<rect class="bx" x="90" y="34" width="30" height="26"/>
<text class="s mono" x="105" y="51.32" text-anchor="middle">B0</text>
<rect class="bx" x="120" y="34" width="30" height="26"/>
<text class="s mono" x="135" y="51.32" text-anchor="middle">R1</text>
<rect class="bx" x="150" y="34" width="30" height="26"/>
<text class="s mono" x="165" y="51.32" text-anchor="middle">G1</text>
<rect class="bx" x="180" y="34" width="30" height="26"/>
<text class="s mono" x="195" y="51.32" text-anchor="middle">B1</text>
<rect class="bx" x="210" y="34" width="30" height="26"/>
<text class="s mono" x="225" y="51.32" text-anchor="middle">R2</text>
<rect class="bx" x="240" y="34" width="30" height="26"/>
<text class="s mono" x="255" y="51.32" text-anchor="middle">G2</text>
<rect class="bx" x="270" y="34" width="30" height="26"/>
<text class="s mono" x="285" y="51.32" text-anchor="middle">B2</text>
<rect class="bx" x="300" y="34" width="30" height="26"/>
<text class="s mono" x="315" y="51.32" text-anchor="middle">R3</text>
<rect class="bx" x="330" y="34" width="30" height="26"/>
<text class="s mono" x="345" y="51.32" text-anchor="middle">G3</text>
<rect class="bx" x="360" y="34" width="30" height="26"/>
<text class="s mono" x="375" y="51.32" text-anchor="middle">B3</text>
<path class="ln" d="M190,64 L114,92" marker-end="url(#d117ba)"/>
<path class="ln" d="M230,64 L306,92" marker-end="url(#d117ba)"/>
<text class="s mono ac" x="108" y="110" text-anchor="middle">transpose((2,0,1))</text>
<text class="s mono wa" x="312" y="110" text-anchor="middle">reshape(3,2,2)</text>
<rect class="bxo" x="20" y="120" width="26" height="26"/>
<text class="s mono" x="33" y="137.32" text-anchor="middle">R0</text>
<rect class="bxo" x="46" y="120" width="26" height="26"/>
<text class="s mono" x="59" y="137.32" text-anchor="middle">R1</text>
<rect class="bxo" x="20" y="146" width="26" height="26"/>
<text class="s mono" x="33" y="163.32" text-anchor="middle">R2</text>
<rect class="bxo" x="46" y="146" width="26" height="26"/>
<text class="s mono" x="59" y="163.32" text-anchor="middle">R3</text>
<rect class="bxw" x="224" y="120" width="26" height="26"/>
<text class="s mono" x="237" y="137.32" text-anchor="middle">R0</text>
<rect class="bxw" x="250" y="120" width="26" height="26"/>
<text class="s mono" x="263" y="137.32" text-anchor="middle">G0</text>
<rect class="bxw" x="224" y="146" width="26" height="26"/>
<text class="s mono" x="237" y="163.32" text-anchor="middle">B0</text>
<rect class="bxw" x="250" y="146" width="26" height="26"/>
<text class="s mono" x="263" y="163.32" text-anchor="middle">R1</text>
<rect class="bxo" x="82" y="120" width="26" height="26"/>
<text class="s mono" x="95" y="137.32" text-anchor="middle">G0</text>
<rect class="bxo" x="108" y="120" width="26" height="26"/>
<text class="s mono" x="121" y="137.32" text-anchor="middle">G1</text>
<rect class="bxo" x="82" y="146" width="26" height="26"/>
<text class="s mono" x="95" y="163.32" text-anchor="middle">G2</text>
<rect class="bxo" x="108" y="146" width="26" height="26"/>
<text class="s mono" x="121" y="163.32" text-anchor="middle">G3</text>
<rect class="bxw" x="286" y="120" width="26" height="26"/>
<text class="s mono" x="299" y="137.32" text-anchor="middle">G1</text>
<rect class="bxw" x="312" y="120" width="26" height="26"/>
<text class="s mono" x="325" y="137.32" text-anchor="middle">B1</text>
<rect class="bxw" x="286" y="146" width="26" height="26"/>
<text class="s mono" x="299" y="163.32" text-anchor="middle">R2</text>
<rect class="bxw" x="312" y="146" width="26" height="26"/>
<text class="s mono" x="325" y="163.32" text-anchor="middle">G2</text>
<rect class="bxo" x="144" y="120" width="26" height="26"/>
<text class="s mono" x="157" y="137.32" text-anchor="middle">B0</text>
<rect class="bxo" x="170" y="120" width="26" height="26"/>
<text class="s mono" x="183" y="137.32" text-anchor="middle">B1</text>
<rect class="bxo" x="144" y="146" width="26" height="26"/>
<text class="s mono" x="157" y="163.32" text-anchor="middle">B2</text>
<rect class="bxo" x="170" y="146" width="26" height="26"/>
<text class="s mono" x="183" y="163.32" text-anchor="middle">B3</text>
<rect class="bxw" x="348" y="120" width="26" height="26"/>
<text class="s mono" x="361" y="137.32" text-anchor="middle">B2</text>
<rect class="bxw" x="374" y="120" width="26" height="26"/>
<text class="s mono" x="387" y="137.32" text-anchor="middle">R3</text>
<rect class="bxw" x="348" y="146" width="26" height="26"/>
<text class="s mono" x="361" y="163.32" text-anchor="middle">G3</text>
<rect class="bxw" x="374" y="146" width="26" height="26"/>
<text class="s mono" x="387" y="163.32" text-anchor="middle">B3</text>
<text class="s" x="46" y="190" text-anchor="middle">R</text>
<text class="s" x="108" y="190" text-anchor="middle">G</text>
<text class="s" x="170" y="190" text-anchor="middle">B</text>
<text class="s" x="250" y="190" text-anchor="middle">ch 0</text>
<text class="s" x="312" y="190" text-anchor="middle">ch 1</text>
<text class="s" x="374" y="190" text-anchor="middle">ch 2</text>
<text class="s ok" x="108" y="212" text-anchor="middle">one colour per plane</text>
<text class="s wa" x="312" y="212" text-anchor="middle">colours mixed</text>
<text class="s m" x="108" y="232" text-anchor="middle">free view</text>
<text class="s m" x="312" y="232" text-anchor="middle">only regroups flat order</text>
</svg>
<figcaption>transpose moves whole axes, so each plane holds one colour; reshape cuts the flat R, G, B sequence, so the colours get mixed.</figcaption>
</figure>

- "A batch is a single 4D array holding several images. `np.stack([a, b, c])` creates a new leading axis: three `(H, W, 3)` images become `(3, H, W, 3)`. ... Memory adds up fast: a batch of N images of size C×H×W in float32 takes `4NCHW` bytes."

### Source 3: codegive — when reshape creates a copy: the transposed array case
**URL:** https://codegive.com/blog/numpy_reshape_without_copy.php
**Author:** codegive (NickCinz)

- "A copy is typically created when the internal memory layout needs to be reordered or when you reshape a non-contiguous array (e.g. a transposed array or a slice with non-unit strides) into a contiguous block."
- "How to check if it's a view or a copy: The `.base` attribute. If `reshaped_array.base is the original array`, it's a view. If `reshaped_array.base is None`, it's an independent copy. You can also check `array.flags['OWNDATA']` — False for a view, True for a copy."
- "`arr = np.arange(9).reshape((3,3))` → `arr_t = arr.T` → `arr_t.reshape((9,))` returns C-contiguous but a copy. `arr_slice = arr[:, ::2]` → `arr_slice.reshape(-1)` forces a copy."

<figure class="dg">
<svg viewBox="0 0 420 272" role="img" aria-label="arr is 0 to 8 in one buffer. arr.reshape(9) reads the buffer in order with one stride, so it is a view with OWNDATA False. arr.T.reshape(9) needs the order 0 3 6 1 4 7 2 5 8, with steps +3 +3 -5, which no single stride gives, so NumPy copies and OWNDATA is True."><title>arr is 0 to 8 in one buffer. arr.reshape(9) reads the buffer in order with one stride, so it is a view with OWNDATA False. arr.T.reshape(9) needs the order 0 3 6 1 4 7 2 5 8, with steps +3 +3 -5, which no single stride gives, so NumPy copies and OWNDATA is True.</title><desc>A reshape stays a view only if one stride can walk the buffer in the new order; after a transpose it cannot, so NumPy copies.</desc>
<text class="h" x="20" y="22">arr = np.arange(9).reshape(3,3)</text>
<text class="s m" x="20" y="52">memory</text>
<rect class="bx" x="75" y="34" width="30" height="26"/>
<text class="s mono" x="90" y="51.32" text-anchor="middle">0</text>
<rect class="bx" x="105" y="34" width="30" height="26"/>
<text class="s mono" x="120" y="51.32" text-anchor="middle">1</text>
<rect class="bx" x="135" y="34" width="30" height="26"/>
<text class="s mono" x="150" y="51.32" text-anchor="middle">2</text>
<rect class="bx" x="165" y="34" width="30" height="26"/>
<text class="s mono" x="180" y="51.32" text-anchor="middle">3</text>
<rect class="bx" x="195" y="34" width="30" height="26"/>
<text class="s mono" x="210" y="51.32" text-anchor="middle">4</text>
<rect class="bx" x="225" y="34" width="30" height="26"/>
<text class="s mono" x="240" y="51.32" text-anchor="middle">5</text>
<rect class="bx" x="255" y="34" width="30" height="26"/>
<text class="s mono" x="270" y="51.32" text-anchor="middle">6</text>
<rect class="bx" x="285" y="34" width="30" height="26"/>
<text class="s mono" x="300" y="51.32" text-anchor="middle">7</text>
<rect class="bx" x="315" y="34" width="30" height="26"/>
<text class="s mono" x="330" y="51.32" text-anchor="middle">8</text>
<text class="s mono ac" x="20" y="90">arr.reshape(9)</text>
<rect class="bxo" x="75" y="100" width="30" height="26"/>
<text class="s mono" x="90" y="117.32" text-anchor="middle">0</text>
<rect class="bxo" x="105" y="100" width="30" height="26"/>
<text class="s mono" x="120" y="117.32" text-anchor="middle">1</text>
<rect class="bxo" x="135" y="100" width="30" height="26"/>
<text class="s mono" x="150" y="117.32" text-anchor="middle">2</text>
<rect class="bxo" x="165" y="100" width="30" height="26"/>
<text class="s mono" x="180" y="117.32" text-anchor="middle">3</text>
<rect class="bxo" x="195" y="100" width="30" height="26"/>
<text class="s mono" x="210" y="117.32" text-anchor="middle">4</text>
<rect class="bxo" x="225" y="100" width="30" height="26"/>
<text class="s mono" x="240" y="117.32" text-anchor="middle">5</text>
<rect class="bxo" x="255" y="100" width="30" height="26"/>
<text class="s mono" x="270" y="117.32" text-anchor="middle">6</text>
<rect class="bxo" x="285" y="100" width="30" height="26"/>
<text class="s mono" x="300" y="117.32" text-anchor="middle">7</text>
<rect class="bxo" x="315" y="100" width="30" height="26"/>
<text class="s mono" x="330" y="117.32" text-anchor="middle">8</text>
<text class="s ok" x="20" y="146">one stride (+1) → view, OWNDATA False</text>
<text class="s mono wa" x="20" y="178">arr.T.reshape(9)</text>
<rect class="bxw" x="75" y="188" width="30" height="26"/>
<text class="s mono" x="90" y="205.32" text-anchor="middle">0</text>
<rect class="bxw" x="105" y="188" width="30" height="26"/>
<text class="s mono" x="120" y="205.32" text-anchor="middle">3</text>
<rect class="bxw" x="135" y="188" width="30" height="26"/>
<text class="s mono" x="150" y="205.32" text-anchor="middle">6</text>
<rect class="bxw" x="165" y="188" width="30" height="26"/>
<text class="s mono" x="180" y="205.32" text-anchor="middle">1</text>
<rect class="bxw" x="195" y="188" width="30" height="26"/>
<text class="s mono" x="210" y="205.32" text-anchor="middle">4</text>
<rect class="bxw" x="225" y="188" width="30" height="26"/>
<text class="s mono" x="240" y="205.32" text-anchor="middle">7</text>
<rect class="bxw" x="255" y="188" width="30" height="26"/>
<text class="s mono" x="270" y="205.32" text-anchor="middle">2</text>
<rect class="bxw" x="285" y="188" width="30" height="26"/>
<text class="s mono" x="300" y="205.32" text-anchor="middle">5</text>
<rect class="bxw" x="315" y="188" width="30" height="26"/>
<text class="s mono" x="330" y="205.32" text-anchor="middle">8</text>
<text class="s m" x="105" y="232" text-anchor="middle">+3</text>
<text class="s m" x="135" y="232" text-anchor="middle">+3</text>
<text class="s m" x="165" y="232" text-anchor="middle">−5</text>
<text class="s m" x="195" y="232" text-anchor="middle">+3</text>
<text class="s m" x="225" y="232" text-anchor="middle">+3</text>
<text class="s m" x="255" y="232" text-anchor="middle">−5</text>
<text class="s m" x="285" y="232" text-anchor="middle">+3</text>
<text class="s m" x="315" y="232" text-anchor="middle">+3</text>
<text class="s wa" x="20" y="258">no single stride → copy, OWNDATA True</text>
</svg>
<figcaption>A reshape stays a view only if one stride can walk the buffer in the new order; after a transpose it cannot, so NumPy copies.</figcaption>
</figure>

- "Transposed arrays (.T) and slices that skip elements (::2 for example) often break contiguity, and subsequent reshape operations designed to restore contiguity will result in a copy."

## The single fact

Transpose swaps strides, reshape reinterprets the buffer, and the two power tools for copying are `.base`/`OWNDATA`: contiguous reshapes are free, and `reshape` on a strided view always forces a reorder.

## Source list

1. `datarekha-reshape.md` — reshape view/copy, `base` check, ravel vs flatten, transpose axes
2. `jayanth-images.md` — images, HWC vs CHW, strides `(3W, 3, 1)`, transpose vs reshape, batches
3. `codegive-copy.md` — copy boundary for transposed/strided arrays, `OWNDATA` check
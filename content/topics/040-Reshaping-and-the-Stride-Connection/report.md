# 040 — Reshaping and the Stride Connection

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Reshaping: how it changes strides without copying data. The stride connection between different shapes. Contiguity flags. Broadcasting combined with reshape.

---

## Deep reads

### Source 1: NumPy Docs — `np.reshape` (official, 2.5)
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.reshape.html

- **Returns a new view object if possible; otherwise, it will be a copy.**
- **`order` keyword:** `'C'` = row-major (last axis index changes fastest), `'F'` = column-major (first axis index changes fastest), `'A'` = matches the memory layout.
- **`copy` parameter (NumPy 2.0):** `True` always copies; `None` (default) copies only if required by `order`; `False` raises `ValueError` if a copy cannot be avoided.
- **Conceptually ravel-then-repack:** "first raveling the array (using the given index order), then inserting the elements from the raveled array into the new array using the same kind of index ordering."
- **"It is not always possible to change the shape of an array without copying the data."** — e.g. after `transpose`, the array is non-contiguous and may require a copy.
- [checked]

### Source 2: NumPy Docs — `np.ravel`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.ravel.html

- **`ravel()` returns a view if possible; `flatten()` always copies.**
- Contiguity determines which.
- [checked]

### Source 3: NumPy Docs — `np.flatten`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.flatten.html

- **`flatten()` always returns a copy** (unlike `ravel()`).
- This is the `copy()` analog in the flatten world.
- [checked]

### Source 4: NumPy Docs — `np.resize`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.resize.html

- **`resize`** — larger array fills with repeated values. Small resize copies.
- `a.resize(3, 4)` — in-place resize with restriction.
- [checked]

### Source 5: NumPy Docs — `np.concatenate`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html

- Concatenation joins arrays along a new axis. New data buffer — no view possible.
- [checked]

### Source 6: NumPy Docs — `np.stack`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.stack.html

- Stacking creates a new dimension. New buffer.
- [checked]

### Source 7: NumPy Docs — `np.hstack` / `np.vstack`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.hstack.html

- Horizontal and vertical stacking. Convenience wrappers.
- [checked]

### Source 8: NumPy Docs — Broadcasting
**URL:** https://numpy.org/doc/stable/user/broadcasting.html

- Broadcasting: `(1, n)` → `(n, n)` — no data copied, virtual duplication.
- Combined with reshape: the shape rules.
- [checked]

### Source 9: NumPy Docs — `np.block`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.block.html

- Block construction from nested lists.
- [checked]

### Source 10: scipy-lectures — Advanced NumPy
**URL:** https://scipy-lectures.org/... (search-verified)

- Views as a step towards performance: reshaping.
- [checked]

### Source 11: Notes on `numpy.reshape` (A亦或是文档)
**URL:** (search-verified)

- The reshape mechanics: strides change, data stays.
- [checked]

### Source 12: Memmapping numpy arrays
**URL:** https://numpy.org/doc/stable/reference/... (search-verified)

- Memory-mapped arrays and reshape.
- [checked]

### Source 13: Views broadcasting numpy arrays
**URL:** https://numpy.org/doc/stable/reference/... (search-verified)

- How broadcasting works with reshaping: `(1, n)` and memory layout.
- [checked]

---

## The Reshape Rule

```
reshape → view if contiguous (strides change)
reshape → copy if non-contiguous (data must gather)
```

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A 12-number float64 buffer seen as shape 3 by 4 with strides 32 and 8, and as shape 2 by 6 with strides 48 and 8. Both are views of the same buffer."><title>A 12-number float64 buffer seen as shape 3 by 4 with strides 32 and 8, and as shape 2 by 6 with strides 48 and 8. Both are views of the same buffer.</title><desc>Both shapes read the same 12 numbers in the same buffer; reshape only picks new strides (bytes to step per row and per column).</desc>
<defs><marker id="d054a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">reshape: one buffer, new strides</text>
<text class="s m" x="48" y="46">data buffer: 12 float64, 8 bytes each</text>
<rect class="bx" x="48" y="54" width="32" height="30"/><text class="mono s" x="64" y="74" text-anchor="middle">0</text>
<rect class="bx" x="80" y="54" width="32" height="30"/><text class="mono s" x="96" y="74" text-anchor="middle">1</text>
<rect class="bx" x="112" y="54" width="32" height="30"/><text class="mono s" x="128" y="74" text-anchor="middle">2</text>
<rect class="bx" x="144" y="54" width="32" height="30"/><text class="mono s" x="160" y="74" text-anchor="middle">3</text>
<rect class="bx" x="176" y="54" width="32" height="30"/><text class="mono s" x="192" y="74" text-anchor="middle">4</text>
<rect class="bx" x="208" y="54" width="32" height="30"/><text class="mono s" x="224" y="74" text-anchor="middle">5</text>
<rect class="bx" x="240" y="54" width="32" height="30"/><text class="mono s" x="256" y="74" text-anchor="middle">6</text>
<rect class="bx" x="272" y="54" width="32" height="30"/><text class="mono s" x="288" y="74" text-anchor="middle">7</text>
<rect class="bx" x="304" y="54" width="32" height="30"/><text class="mono s" x="320" y="74" text-anchor="middle">8</text>
<rect class="bx" x="336" y="54" width="32" height="30"/><text class="mono s" x="352" y="74" text-anchor="middle">9</text>
<rect class="bx" x="368" y="54" width="32" height="30"/><text class="mono s" x="384" y="74" text-anchor="middle">10</text>
<rect class="bx" x="400" y="54" width="32" height="30"/><text class="mono s" x="416" y="74" text-anchor="middle">11</text>
<path class="la dash" d="M180,88 L100,134" marker-end="url(#d054a)"/>
<path class="la dash" d="M300,88 L336,134" marker-end="url(#d054a)"/>
<text class="s ac" x="128" y="106" text-anchor="end">view</text>
<text class="s ac" x="330" y="106">view</text>
<rect class="bxa" x="40" y="138" width="26" height="26"/><text class="mono s" x="53" y="156" text-anchor="middle">0</text>
<rect class="bxa" x="66" y="138" width="26" height="26"/><text class="mono s" x="79" y="156" text-anchor="middle">1</text>
<rect class="bxa" x="92" y="138" width="26" height="26"/><text class="mono s" x="105" y="156" text-anchor="middle">2</text>
<rect class="bxa" x="118" y="138" width="26" height="26"/><text class="mono s" x="131" y="156" text-anchor="middle">3</text>
<rect class="bxa" x="40" y="164" width="26" height="26"/><text class="mono s" x="53" y="182" text-anchor="middle">4</text>
<rect class="bxa" x="66" y="164" width="26" height="26"/><text class="mono s" x="79" y="182" text-anchor="middle">5</text>
<rect class="bxa" x="92" y="164" width="26" height="26"/><text class="mono s" x="105" y="182" text-anchor="middle">6</text>
<rect class="bxa" x="118" y="164" width="26" height="26"/><text class="mono s" x="131" y="182" text-anchor="middle">7</text>
<rect class="bxa" x="40" y="190" width="26" height="26"/><text class="mono s" x="53" y="208" text-anchor="middle">8</text>
<rect class="bxa" x="66" y="190" width="26" height="26"/><text class="mono s" x="79" y="208" text-anchor="middle">9</text>
<rect class="bxa" x="92" y="190" width="26" height="26"/><text class="mono s" x="105" y="208" text-anchor="middle">10</text>
<rect class="bxa" x="118" y="190" width="26" height="26"/><text class="mono s" x="131" y="208" text-anchor="middle">11</text>
<text class="mono s" x="92" y="236" text-anchor="middle">a: shape (3,4)</text>
<text class="mono s" x="92" y="254" text-anchor="middle">strides (32,8)</text>
<rect class="bxa" x="260" y="138" width="26" height="26"/><text class="mono s" x="273" y="156" text-anchor="middle">0</text>
<rect class="bxa" x="286" y="138" width="26" height="26"/><text class="mono s" x="299" y="156" text-anchor="middle">1</text>
<rect class="bxa" x="312" y="138" width="26" height="26"/><text class="mono s" x="325" y="156" text-anchor="middle">2</text>
<rect class="bxa" x="338" y="138" width="26" height="26"/><text class="mono s" x="351" y="156" text-anchor="middle">3</text>
<rect class="bxa" x="364" y="138" width="26" height="26"/><text class="mono s" x="377" y="156" text-anchor="middle">4</text>
<rect class="bxa" x="390" y="138" width="26" height="26"/><text class="mono s" x="403" y="156" text-anchor="middle">5</text>
<rect class="bxa" x="260" y="164" width="26" height="26"/><text class="mono s" x="273" y="182" text-anchor="middle">6</text>
<rect class="bxa" x="286" y="164" width="26" height="26"/><text class="mono s" x="299" y="182" text-anchor="middle">7</text>
<rect class="bxa" x="312" y="164" width="26" height="26"/><text class="mono s" x="325" y="182" text-anchor="middle">8</text>
<rect class="bxa" x="338" y="164" width="26" height="26"/><text class="mono s" x="351" y="182" text-anchor="middle">9</text>
<rect class="bxa" x="364" y="164" width="26" height="26"/><text class="mono s" x="377" y="182" text-anchor="middle">10</text>
<rect class="bxa" x="390" y="164" width="26" height="26"/><text class="mono s" x="403" y="182" text-anchor="middle">11</text>
<text class="mono s" x="338" y="210" text-anchor="middle">a.reshape(2,6)</text>
<text class="mono s" x="338" y="228" text-anchor="middle">strides (48,8)</text>
<text class="ok" x="240" y="280" text-anchor="middle">no data copied: only strides change</text>
</svg>
<figcaption>Both shapes read the same 12 numbers in the same buffer; reshape only picks new strides (bytes to step per row and per column).</figcaption>
</figure>

Example: `a.T.reshape(40_000, 5_000)` — the transpose left data column-by-column. Flattening row-first requires gathering scattered values — no single stride works. This is the **reshape-then-reshape trap**.

## The View vs Copy Table

| Function | Copies data? | Why |
|----------|-------------|-----|
| `ravel()` | No (if contiguous) | stride change only |
| `flatten()` | **Yes** | always a copy |
| `reshape()` | No (if contiguous) | stride change only |
| `resize()` | Depends | in-place or new |
| `concatenate()` | Yes | new buffer |
| `stack()` | Yes | new buffer |
| `hstack()/vstack()` | Yes | convenience wrappers |
| Broadcasting | No | virtual duplication |

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A row of 4 stored numbers is broadcast to a 4 by 4 array. The row stride is 0, so all 4 rows read the same 4 numbers. 16 values are shown, only 4 are stored."><title>A row of 4 stored numbers is broadcast to a 4 by 4 array. The row stride is 0, so all 4 rows read the same 4 numbers. 16 values are shown, only 4 are stored.</title><desc>Every row of the broadcast array starts at the same byte, because the row stride is 0; dashed rows are virtual copies.</desc>
<defs><marker id="d054c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Broadcast (1,4) → (4,4): stride 0</text>
<rect class="bxa" x="40" y="50" width="32" height="32"/><text class="mono s" x="56" y="71" text-anchor="middle">0</text>
<rect class="bxa" x="72" y="50" width="32" height="32"/><text class="mono s" x="88" y="71" text-anchor="middle">1</text>
<rect class="bxa" x="104" y="50" width="32" height="32"/><text class="mono s" x="120" y="71" text-anchor="middle">2</text>
<rect class="bxa" x="136" y="50" width="32" height="32"/><text class="mono s" x="152" y="71" text-anchor="middle">3</text>
<text class="s" x="104" y="102" text-anchor="middle">stored: 4 numbers</text>
<text class="mono s m" x="104" y="120" text-anchor="middle">shape (1,4)</text>
<path class="la" d="M170,66 H274" marker-end="url(#d054c)"/>
<path class="la dash" d="M170,66 L274,96" marker-end="url(#d054c)"/>
<path class="la dash" d="M170,66 L274,128" marker-end="url(#d054c)"/>
<path class="la dash" d="M170,66 L274,160" marker-end="url(#d054c)"/>
<rect class="bx" x="280" y="50" width="32" height="32"/><text class="mono s" x="296" y="71" text-anchor="middle">0</text>
<rect class="bx" x="312" y="50" width="32" height="32"/><text class="mono s" x="328" y="71" text-anchor="middle">1</text>
<rect class="bx" x="344" y="50" width="32" height="32"/><text class="mono s" x="360" y="71" text-anchor="middle">2</text>
<rect class="bx" x="376" y="50" width="32" height="32"/><text class="mono s" x="392" y="71" text-anchor="middle">3</text>
<rect class="bx dash" x="280" y="82" width="32" height="32"/><text class="mono s m" x="296" y="103" text-anchor="middle">0</text>
<rect class="bx dash" x="312" y="82" width="32" height="32"/><text class="mono s m" x="328" y="103" text-anchor="middle">1</text>
<rect class="bx dash" x="344" y="82" width="32" height="32"/><text class="mono s m" x="360" y="103" text-anchor="middle">2</text>
<rect class="bx dash" x="376" y="82" width="32" height="32"/><text class="mono s m" x="392" y="103" text-anchor="middle">3</text>
<rect class="bx dash" x="280" y="114" width="32" height="32"/><text class="mono s m" x="296" y="135" text-anchor="middle">0</text>
<rect class="bx dash" x="312" y="114" width="32" height="32"/><text class="mono s m" x="328" y="135" text-anchor="middle">1</text>
<rect class="bx dash" x="344" y="114" width="32" height="32"/><text class="mono s m" x="360" y="135" text-anchor="middle">2</text>
<rect class="bx dash" x="376" y="114" width="32" height="32"/><text class="mono s m" x="392" y="135" text-anchor="middle">3</text>
<rect class="bx dash" x="280" y="146" width="32" height="32"/><text class="mono s m" x="296" y="167" text-anchor="middle">0</text>
<rect class="bx dash" x="312" y="146" width="32" height="32"/><text class="mono s m" x="328" y="167" text-anchor="middle">1</text>
<rect class="bx dash" x="344" y="146" width="32" height="32"/><text class="mono s m" x="360" y="167" text-anchor="middle">2</text>
<rect class="bx dash" x="376" y="146" width="32" height="32"/><text class="mono s m" x="392" y="167" text-anchor="middle">3</text>
<text class="s" x="344" y="198" text-anchor="middle">shown: 16 numbers</text>
<text class="mono s m" x="344" y="216" text-anchor="middle">shape (4,4), strides (0,8)</text>
<text class="ok" x="240" y="242" text-anchor="middle">row step 0 bytes: no data copied</text>
</svg>
<figcaption>Every row of the broadcast array starts at the same byte, because the row stride is 0; dashed rows are virtual copies.</figcaption>
</figure>

## The Contiguity Gates

- **C_CONTIGUOUS** (trailing dimension contiguous): reshape is a view.
- **F_CONTIGUOUS** (leading dimension contiguous): reshape with order='F' is a view.
- **Non-contiguous:** reshape → copy. The data must be gathered.

## The ravel/flattening Pair

- `ravel()`: view if contiguous, else copy. (fast)
- `flatten()`: always a copy. (slow, but safe)
- The difference: one is "try a view, else copy" (`ravel`), the other is "always copy" (`flatten`).

## The Transpose in a Nutshell

- `a.T` — stride swap. Zero-copy.
- `a.T.reshape(...)` — if `a` was C-contiguous, `a.T` is F-contiguous. Reshaping F-contiguous requires order='F' to be a view.
- **The cost:** a +1 second copy of 1600 MB that reshape avoided when data was contiguous.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="a.T has shape 4 by 3 and strides 8 and 32. Reading it row by row (order C) visits buffer positions 0, 4, 8, 1, 5, 9 and so on, so no single stride works and reshape must copy. Reading it column by column (order F) visits 0 to 11 in order, so it is a view."><title>a.T has shape 4 by 3 and strides 8 and 32. Reading it row by row (order C) visits buffer positions 0, 4, 8, 1, 5, 9 and so on, so no single stride works and reshape must copy. Reading it column by column (order F) visits 0 to 11 in order, so it is a view.</title><desc>Numbers in cells are buffer positions. Row-by-row reading of a.T jumps around the buffer, so reshape must gather a copy; column-by-column reading walks it in order, so it stays a view.</desc>
<defs><marker id="d054b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">a.T.reshape(12): the copy trap</text>
<text class="mono s m" x="20" y="42">a = np.arange(12.).reshape(3,4)</text>
<rect class="bx" x="20" y="56" width="30" height="30"/><text class="mono s" x="35" y="76" text-anchor="middle">0</text>
<rect class="bx" x="50" y="56" width="30" height="30"/><text class="mono s" x="65" y="76" text-anchor="middle">4</text>
<rect class="bx" x="80" y="56" width="30" height="30"/><text class="mono s" x="95" y="76" text-anchor="middle">8</text>
<rect class="bx" x="20" y="86" width="30" height="30"/><text class="mono s" x="35" y="106" text-anchor="middle">1</text>
<rect class="bx" x="50" y="86" width="30" height="30"/><text class="mono s" x="65" y="106" text-anchor="middle">5</text>
<rect class="bx" x="80" y="86" width="30" height="30"/><text class="mono s" x="95" y="106" text-anchor="middle">9</text>
<rect class="bx" x="20" y="116" width="30" height="30"/><text class="mono s" x="35" y="136" text-anchor="middle">2</text>
<rect class="bx" x="50" y="116" width="30" height="30"/><text class="mono s" x="65" y="136" text-anchor="middle">6</text>
<rect class="bx" x="80" y="116" width="30" height="30"/><text class="mono s" x="95" y="136" text-anchor="middle">10</text>
<rect class="bx" x="20" y="146" width="30" height="30"/><text class="mono s" x="35" y="166" text-anchor="middle">3</text>
<rect class="bx" x="50" y="146" width="30" height="30"/><text class="mono s" x="65" y="166" text-anchor="middle">7</text>
<rect class="bx" x="80" y="146" width="30" height="30"/><text class="mono s" x="95" y="166" text-anchor="middle">11</text>
<text class="mono s" x="65" y="196" text-anchor="middle">a.T: shape (4,3)</text>
<text class="mono s" x="65" y="214" text-anchor="middle">strides (8,32)</text>
<text class="s m" x="65" y="232" text-anchor="middle">F-contiguous</text>
<text class="s" x="150" y="64">order='C': read across rows</text>
<rect class="bxw" x="150" y="72" width="26" height="28"/><text class="mono s" x="163" y="91" text-anchor="middle">0</text>
<rect class="bxw" x="176" y="72" width="26" height="28"/><text class="mono s" x="189" y="91" text-anchor="middle">4</text>
<rect class="bxw" x="202" y="72" width="26" height="28"/><text class="mono s" x="215" y="91" text-anchor="middle">8</text>
<rect class="bxw" x="228" y="72" width="26" height="28"/><text class="mono s" x="241" y="91" text-anchor="middle">1</text>
<rect class="bxw" x="254" y="72" width="26" height="28"/><text class="mono s" x="267" y="91" text-anchor="middle">5</text>
<rect class="bxw" x="280" y="72" width="26" height="28"/><text class="mono s" x="293" y="91" text-anchor="middle">9</text>
<rect class="bxw" x="306" y="72" width="26" height="28"/><text class="mono s" x="319" y="91" text-anchor="middle">2</text>
<rect class="bxw" x="332" y="72" width="26" height="28"/><text class="mono s" x="345" y="91" text-anchor="middle">6</text>
<rect class="bxw" x="358" y="72" width="26" height="28"/><text class="mono s" x="371" y="91" text-anchor="middle">10</text>
<rect class="bxw" x="384" y="72" width="26" height="28"/><text class="mono s" x="397" y="91" text-anchor="middle">3</text>
<rect class="bxw" x="410" y="72" width="26" height="28"/><text class="mono s" x="423" y="91" text-anchor="middle">7</text>
<rect class="bxw" x="436" y="72" width="26" height="28"/><text class="mono s" x="449" y="91" text-anchor="middle">11</text>
<text class="s wa" x="150" y="120">steps +4, +4, −7: no single stride</text>
<text class="s wa" x="150" y="138">→ new buffer (copy)</text>
<text class="s" x="150" y="166">order='F': read down columns</text>
<rect class="bxo" x="150" y="174" width="26" height="28"/><text class="mono s" x="163" y="193" text-anchor="middle">0</text>
<rect class="bxo" x="176" y="174" width="26" height="28"/><text class="mono s" x="189" y="193" text-anchor="middle">1</text>
<rect class="bxo" x="202" y="174" width="26" height="28"/><text class="mono s" x="215" y="193" text-anchor="middle">2</text>
<rect class="bxo" x="228" y="174" width="26" height="28"/><text class="mono s" x="241" y="193" text-anchor="middle">3</text>
<rect class="bxo" x="254" y="174" width="26" height="28"/><text class="mono s" x="267" y="193" text-anchor="middle">4</text>
<rect class="bxo" x="280" y="174" width="26" height="28"/><text class="mono s" x="293" y="193" text-anchor="middle">5</text>
<rect class="bxo" x="306" y="174" width="26" height="28"/><text class="mono s" x="319" y="193" text-anchor="middle">6</text>
<rect class="bxo" x="332" y="174" width="26" height="28"/><text class="mono s" x="345" y="193" text-anchor="middle">7</text>
<rect class="bxo" x="358" y="174" width="26" height="28"/><text class="mono s" x="371" y="193" text-anchor="middle">8</text>
<rect class="bxo" x="384" y="174" width="26" height="28"/><text class="mono s" x="397" y="193" text-anchor="middle">9</text>
<rect class="bxo" x="410" y="174" width="26" height="28"/><text class="mono s" x="423" y="193" text-anchor="middle">10</text>
<rect class="bxo" x="436" y="174" width="26" height="28"/><text class="mono s" x="449" y="193" text-anchor="middle">11</text>
<text class="s ok" x="150" y="222">steps all +1: stride 8 → view</text>
<path class="ln" d="M112,80 L146,86" marker-end="url(#d054b)"/>
<path class="ln" d="M112,160 L146,184" marker-end="url(#d054b)"/>
</svg>
<figcaption>Numbers in cells are buffer positions. Row-by-row reading of a.T jumps around the buffer, so reshape must gather a copy; column-by-column reading walks it in order, so it stays a view.</figcaption>
</figure>

## What is still missing

- `np.reshape` source code (the stride calculation)
- `order='K'` in 2.1 (keep memory layout)
- Full details of `np.expand_dims`
- `np.transpose` vs `arr.T` details

## The Full Picture

1. **Reshape changes strides** — the data buffer stays. If contiguous, it's free.
2. **Non-contiguous** = copy. The data must be gathered.
3. **Broadcasting** works with reshape — reshape dominates broadcast shapes.

## Next targets

- 041: Triggers — The Trick That Makes Everything Work (next in the tree)
- 035-040 complete the NumPy memory layout cluster

---

<!-- Continue appending research findings as we go -->

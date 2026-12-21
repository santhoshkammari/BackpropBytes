# 111 — einsum notation and tensordot

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

einsum turns a contraction into a label string: each letter labels a dimension of an operand, repeated letters multiply the values along that axis, letters omitted from the output are summed, and the output indices define both shape and order. `'ij,jk->ik'` is matmul; `'ii'` is the trace; `'i,j->ij'` is the outer product; `'i->'` is a sum; `'ij->ji'` is a transpose. In implicit mode the output is alphabetical; explicit mode with `->` sets the output order. The ellipsis `...` enables broadcasting (`'...i->...'` is `np.sum(a, axis=-1)`), and a leftmost product is spelled `'ij...,jk...->ik...'`. tensordot is the same operation: `np.tensordot(a,b,axes=([1,0],[0,1]))` matches `np.einsum('ijk,jil->kl', a, b)`. The practical statement: einsum is a compact tensor-contraction language for common operations, suitable for 3+ dimensions where `transpose + reshape + sum` gets hard to read. Performance: built-in einsum without `optimize=True` is not always BLAS-fast; `optimize=True` activates the contraction path via tensordot.

<figure class="dg">
<svg viewBox="0 0 420 240" role="img" aria-label="The string ij,jk-&gt;ik. j appears in both inputs and not in the output, so values along j are multiplied and summed. i and k stay and give the output shape (i, k). Row 0 of A and column 0 of B combine into C[0,0]."><title>The string ij,jk-&gt;ik. j appears in both inputs and not in the output, so values along j are multiplied and summed. i and k stay and give the output shape (i, k). Row 0 of A and column 0 of B combine into C[0,0].</title><desc>In 'ij,jk-&gt;ik' the shared letter j is multiplied and summed away; the kept letters i and k name the output axes.</desc>
<defs><marker id="d122aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="l mono ac" x="210" y="30" text-anchor="middle">'ij,jk-&gt;ik'</text>
<text class="s" x="210" y="56" text-anchor="middle">j in both inputs, not in output → sum</text>
<text class="s" x="210" y="76" text-anchor="middle">i, k kept → output shape (i, k)</text>
<rect class="bxa" x="30" y="110" width="26" height="26"/>
<rect class="bxa" x="56" y="110" width="26" height="26"/>
<rect class="bxa" x="82" y="110" width="26" height="26"/>
<rect class="bx" x="30" y="136" width="26" height="26"/>
<rect class="bx" x="56" y="136" width="26" height="26"/>
<rect class="bx" x="82" y="136" width="26" height="26"/>
<text class="l" x="126" y="134" text-anchor="middle">·</text>
<rect class="bxa" x="150" y="96" width="26" height="26"/>
<rect class="bx" x="176" y="96" width="26" height="26"/>
<rect class="bxa" x="150" y="122" width="26" height="26"/>
<rect class="bx" x="176" y="122" width="26" height="26"/>
<rect class="bxa" x="150" y="148" width="26" height="26"/>
<rect class="bx" x="176" y="148" width="26" height="26"/>
<path class="ln" d="M216,136 H286" marker-end="url(#d122aa)"/>
<rect class="bxo" x="300" y="110" width="26" height="26"/>
<rect class="bx" x="326" y="110" width="26" height="26"/>
<rect class="bx" x="300" y="136" width="26" height="26"/>
<rect class="bx" x="326" y="136" width="26" height="26"/>
<text class="s mono" x="69" y="196" text-anchor="middle">A (i, j)</text>
<text class="s mono" x="176" y="196" text-anchor="middle">B (j, k)</text>
<text class="s mono" x="326" y="196" text-anchor="middle">C (i, k)</text>
<text class="s mono ok" x="210" y="226" text-anchor="middle">C[i,k] = Σ over j of A[i,j]·B[j,k]</text>
</svg>
<figcaption>In 'ij,jk-&gt;ik' the shared letter j is multiplied and summed away; the kept letters i and k name the output axes.</figcaption>
</figure>

## Deep reads

### Source 1: NumPy docs — einsum notation
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.einsum
**Author:** NumPy Documentation

- "The Einstein summation convention can be used to compute many multi-dimensional, linear algebraic array operations. einsum provides a succinct way of representing these."
- "Whenever a label is repeated it is summed, so `np.einsum('i,i', a, b)` is equivalent to `np.inner(a,b)`. If a label appears only once, it is not summed, so `np.einsum('i', a)` produces a view of `a` with no changes."
- "A further example `np.einsum('ij,jk', a, b)` describes traditional matrix multiplication and is equivalent to `np.matmul(a,b)`. Repeated subscript labels in one operand take the diagonal. For example, `np.einsum('ii', a)` is equivalent to `np.trace(a)`."
- "In implicit mode, the chosen subscripts are important since the axes of the output are reordered alphabetically. This means that `np.einsum('ij', a)` doesn't affect a 2D array, while `np.einsum('ji', a)` takes its transpose."
- "In explicit mode the output can be directly controlled by specifying output subscript labels. This requires the identifier '->'. The call `np.einsum('i->', a)` is like `np.sum(a)` if `a` is a 1-D array, and `np.einsum('ii->i', a)` is like `np.diag(a)`."
- "To enable and control broadcasting, use an ellipsis. ... `np.einsum('...i->...', a)` is like `np.sum(a, axis=-1)` for array `a` of any shape."
- Tensor contraction: "np.einsum('ijk,jil->kl', a, b)" equals "np.tensordot(a,b, axes=([1,0],[0,1]))".

<figure class="dg">
<svg viewBox="0 0 420 262" role="img" aria-label="a has axes i j k and b has axes j i l. tensordot with axes ([1,0],[0,1]) pairs a&#x27;s axis 1 (j) with b&#x27;s axis 0 (j) and a&#x27;s axis 0 (i) with b&#x27;s axis 1 (i). The paired axes are summed; k and l stay and form the result (k, l). This is einsum ijk,jil-&gt;kl."><title>a has axes i j k and b has axes j i l. tensordot with axes ([1,0],[0,1]) pairs a's axis 1 (j) with b's axis 0 (j) and a's axis 0 (i) with b's axis 1 (i). The paired axes are summed; k and l stay and form the result (k, l). This is einsum ijk,jil-&gt;kl.</title><desc>tensordot names axis numbers to pair; einsum names the same pairs with shared letters; the leftover axes k and l form the result.</desc>
<defs><marker id="d122ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono ac" x="20" y="22">tensordot(a, b, axes=([1,0],[0,1]))</text>
<text class="mono" x="60" y="72">a</text>
<text class="mono" x="60" y="172">b</text>
<text class="s m" x="145" y="46" text-anchor="middle">axis 0</text>
<rect class="bxa" x="120" y="52" width="50" height="28"/>
<text class="mono" x="145" y="71.04" text-anchor="middle">i</text>
<text class="s m" x="205" y="46" text-anchor="middle">axis 1</text>
<rect class="bxa" x="180" y="52" width="50" height="28"/>
<text class="mono" x="205" y="71.04" text-anchor="middle">j</text>
<text class="s m" x="265" y="46" text-anchor="middle">axis 2</text>
<rect class="bxo" x="240" y="52" width="50" height="28"/>
<text class="mono" x="265" y="71.04" text-anchor="middle">k</text>
<rect class="bxa" x="120" y="150" width="50" height="28"/>
<text class="mono" x="145" y="169.04" text-anchor="middle">j</text>
<text class="s m" x="145" y="196" text-anchor="middle">axis 0</text>
<rect class="bxa" x="180" y="150" width="50" height="28"/>
<text class="mono" x="205" y="169.04" text-anchor="middle">i</text>
<text class="s m" x="205" y="196" text-anchor="middle">axis 1</text>
<rect class="bxo" x="240" y="150" width="50" height="28"/>
<text class="mono" x="265" y="169.04" text-anchor="middle">l</text>
<text class="s m" x="265" y="196" text-anchor="middle">axis 2</text>
<path class="la" d="M205,80 L145,148"/>
<path class="la" d="M145,80 L205,148"/>
<text class="s ac" x="108" y="118" text-anchor="end">pairs</text>
<path class="lo" d="M290,66 L332,104" marker-end="url(#d122ba)"/>
<path class="lo" d="M290,164 L332,126" marker-end="url(#d122ba)"/>
<rect class="bxo" x="334" y="100" width="64" height="30"/>
<text class="s mono" x="366" y="119.32" text-anchor="middle">(k, l)</text>
<text class="s mono" x="210" y="224" text-anchor="middle">einsum('ijk,jil-&gt;kl', a, b)</text>
<text class="s m" x="210" y="246" text-anchor="middle">paired axes are summed; k, l stay</text>
</svg>
<figcaption>tensordot names axis numbers to pair; einsum names the same pairs with shared letters; the leftover axes k and l form the result.</figcaption>
</figure>

### Source 2: ajcr — A basic introduction to NumPy's einsum: the three rules
**URL:** https://ajcr.net/Basic-guide-to-einsum/
**Author:** ajcr

- "To understand how the output array is calculated, remember these three rules: 1. Repeating letters between input arrays means that values along those axes will be multiplied together. 2. Omitting a letter from the output means that values along that axis will be summed. 3. We can return the unsummed axes in any order we like."
- "If we leave out the arrow `->`, NumPy will take the labels that appeared once and arrange them in alphabetical order."
- "Note that with `np.einsum('ij,jk->ik', A, B)`, the function doesn't construct a 3D array and then sum, it just accumulates the sums into a 2D array."
- Rosetta Stone: `('i,i->i', A, B)` = element-wise; `('i,i', A, B)` = inner; `('i,j->ij', A, B)` = outer; `('ii', A)` = trace; `('ij,jk', A, B)` = matmul; `('ii->i', A)` = diag.

<figure class="dg">
<svg viewBox="0 0 420 200" role="img" aria-label="Left: ii-&gt; on a 3 by 3 matrix picks the diagonal a00 a11 a22 and sums it, the trace. Right: i,j-&gt;ij with vectors a and b has no repeated letter, so nothing is summed; cell (i, j) holds ai times bj, the outer product."><title>Left: ii-&gt; on a 3 by 3 matrix picks the diagonal a00 a11 a22 and sums it, the trace. Right: i,j-&gt;ij with vectors a and b has no repeated letter, so nothing is summed; cell (i, j) holds ai times bj, the outer product.</title><desc>A letter repeated inside one operand walks the diagonal; letters that never repeat give every pair, with no sum.</desc>
<text class="s mono ac" x="105" y="24" text-anchor="middle">'ii-&gt;'  trace</text>
<rect class="bxa" x="54" y="40" width="34" height="30"/>
<text class="s mono" x="71" y="59.32" text-anchor="middle">a00</text>
<rect class="bx" x="88" y="40" width="34" height="30"/>
<text class="s mono" x="105" y="59.32" text-anchor="middle"></text>
<rect class="bx" x="122" y="40" width="34" height="30"/>
<text class="s mono" x="139" y="59.32" text-anchor="middle"></text>
<rect class="bx" x="54" y="70" width="34" height="30"/>
<text class="s mono" x="71" y="89.32" text-anchor="middle"></text>
<rect class="bxa" x="88" y="70" width="34" height="30"/>
<text class="s mono" x="105" y="89.32" text-anchor="middle">a11</text>
<rect class="bx" x="122" y="70" width="34" height="30"/>
<text class="s mono" x="139" y="89.32" text-anchor="middle"></text>
<rect class="bx" x="54" y="100" width="34" height="30"/>
<text class="s mono" x="71" y="119.32" text-anchor="middle"></text>
<rect class="bx" x="88" y="100" width="34" height="30"/>
<text class="s mono" x="105" y="119.32" text-anchor="middle"></text>
<rect class="bxa" x="122" y="100" width="34" height="30"/>
<text class="s mono" x="139" y="119.32" text-anchor="middle">a22</text>
<text class="s" x="105" y="164" text-anchor="middle">sum the diagonal</text>
<text class="s mono ok" x="105" y="184" text-anchor="middle">= np.trace(A)</text>
<text class="s mono ac" x="310" y="24" text-anchor="middle">'i,j-&gt;ij'  outer</text>
<rect class="bxa" x="250" y="36" width="40" height="24"/>
<text class="s mono" x="270" y="52.32" text-anchor="middle">b0</text>
<rect class="bxa" x="290" y="36" width="40" height="24"/>
<text class="s mono" x="310" y="52.32" text-anchor="middle">b1</text>
<rect class="bxa" x="330" y="36" width="40" height="24"/>
<text class="s mono" x="350" y="52.32" text-anchor="middle">b2</text>
<rect class="bxa" x="222" y="64" width="26" height="26"/>
<text class="s mono" x="235" y="81.32" text-anchor="middle">a0</text>
<rect class="bx" x="250" y="64" width="40" height="26"/>
<text class="s mono" x="270" y="81.32" text-anchor="middle">a0b0</text>
<rect class="bx" x="290" y="64" width="40" height="26"/>
<text class="s mono" x="310" y="81.32" text-anchor="middle">a0b1</text>
<rect class="bx" x="330" y="64" width="40" height="26"/>
<text class="s mono" x="350" y="81.32" text-anchor="middle">a0b2</text>
<rect class="bxa" x="222" y="90" width="26" height="26"/>
<text class="s mono" x="235" y="107.32" text-anchor="middle">a1</text>
<rect class="bx" x="250" y="90" width="40" height="26"/>
<text class="s mono" x="270" y="107.32" text-anchor="middle">a1b0</text>
<rect class="bx" x="290" y="90" width="40" height="26"/>
<text class="s mono" x="310" y="107.32" text-anchor="middle">a1b1</text>
<rect class="bx" x="330" y="90" width="40" height="26"/>
<text class="s mono" x="350" y="107.32" text-anchor="middle">a1b2</text>
<rect class="bxa" x="222" y="116" width="26" height="26"/>
<text class="s mono" x="235" y="133.32" text-anchor="middle">a2</text>
<rect class="bx" x="250" y="116" width="40" height="26"/>
<text class="s mono" x="270" y="133.32" text-anchor="middle">a2b0</text>
<rect class="bx" x="290" y="116" width="40" height="26"/>
<text class="s mono" x="310" y="133.32" text-anchor="middle">a2b1</text>
<rect class="bx" x="330" y="116" width="40" height="26"/>
<text class="s mono" x="350" y="133.32" text-anchor="middle">a2b2</text>
<text class="s" x="310" y="164" text-anchor="middle">no repeat, no sum</text>
<text class="s mono ok" x="310" y="184" text-anchor="middle">= np.outer(a, b)</text>
</svg>
<figcaption>A letter repeated inside one operand walks the diagonal; letters that never repeat give every pair, with no sum.</figcaption>
</figure>

- "Finally, einsum is not always the fastest option in NumPy. Functions such as `dot` and `inner` often link to lightening-quick BLAS routines which can outperform einsum... The `tensordot` function is also worth comparing for speed."

### Source 3: Joy of einsum — the three rules, Rosetta Stone, optimize
**URL:** https://einsum.com/
**Author:** Joy of einsum

- "One function to rule them all. NumPy's `np.einsum` uses Einstein summation notation to express tensor operations in a single, readable string."
- "The Three Rules of einsum: 1. Repeated indices are summed over... `'ik,kj->ij'` — k is repeated and absent from the output, so we sum over it. 2. Output indices determine the shape... `'ij->ji'` is a transpose; `'ij->i'` sums out j. 3. Free indices are broadcast... `'bi,ij->bj'` — b only appears in the first input, acting as a batch dimension."
- "Batch Matrix Multiply: `C = np.einsum('bik,bkj->bij', A, B)` — Just add 'b'. Done."
- Rosetta Stone table: vector dot `einsum('i,i->', a, b)` = `np.dot`; outer `einsum('i,j->ij', a, b)` = `np.outer`; matmul `einsum('ik,kj->ij', A, B)` = `A @ B`; transpose `einsum('ij->ji', A)` = `A.T`; trace `einsum('ii->', A)` = `np.trace`.
- "Use optimize=True for big contractions. `np.einsum('abc,bcd,cde->ae', X, Y, Z, optimize=True)` NumPy will find an efficient contraction order automatically (via `np.einsum_path`). For chains of 3+ tensors, this can be orders of magnitude faster."

## The single fact

einsum is a contraction language: repeat multiplies, omit sums, `->` names the output. `'ij,jk->ik'` is matmul, tensordot matches, and `optimize=True` activates the BLAS path.

## Source list

1. `numpy-docs-einsum.md` — the full spec: labels, repeated=so, omitted=sum, explicit/implicit, ellipsis, tensordot
2. `ajcr-einsum.md` — the three rules + Rosetta Stone table
3. `einsum-joy.md` — three rules, Rosetta Stone, optimize, tensordot-equivalence
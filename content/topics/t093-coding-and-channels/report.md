# 093 — Coding & Channels

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Read Shannon's two theorems from the primary papers and standard references → worked every example by hand → checked the numbers with code → drew the pictures.

## What we are looking at

Coding is where entropy stops being an abstraction and becomes a machine. Shannon's 1948 paper has two halves, and they answer two different questions:

- **Source coding (compression):** how few bits can describe data from a source? The answer is the entropy `H`.
- **Channel coding (error correction):** how many bits can be pushed through a noisy channel and still be recovered? The answer is the capacity `C`.

The same quantity, information measured in bits, is the floor of the first and the ceiling of the second. This note follows both, then lands on the codes that do the work: Huffman, arithmetic coding, ANS/tANS (inside Zstandard), Hamming and LDPC.

## 1. The two halves

<figure class="dg">
<svg viewBox="0 0 460 500" role="img" aria-label="Pipeline: a source is compressed by an entropy coder to at least its entropy in bits, then a channel encoder adds redundancy up to the channel capacity, the noisy channel flips bits, and the decoder recovers the message.">
<defs><marker id="t93p1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">two jobs, two limits</text>
<rect class="bx" x="100" y="40" width="260" height="44" rx="6"/><text x="230" y="67" text-anchor="middle">source X ~ p(x)</text>
<path class="ln" d="M230,84 V110" marker-end="url(#t93p1)"/>
<rect class="bxa" x="100" y="112" width="260" height="54" rx="6"/><text x="230" y="136" text-anchor="middle">entropy coder</text><text class="s m" x="230" y="156" text-anchor="middle">Huffman · arithmetic · ANS</text>
<text class="s ok" x="372" y="132">≥ H(X)</text><text class="s m" x="372" y="149">bits</text>
<path class="ln" d="M230,166 V192" marker-end="url(#t93p1)"/>
<rect class="bx" x="100" y="194" width="260" height="32" rx="4"/><text class="mono s" x="230" y="215" text-anchor="middle">0 1 0 1 1 0 …</text>
<path class="ln" d="M230,226 V252" marker-end="url(#t93p1)"/>
<rect class="bxa" x="100" y="254" width="260" height="54" rx="6"/><text x="230" y="278" text-anchor="middle">channel encoder</text><text class="s m" x="230" y="298" text-anchor="middle">Hamming · LDPC</text>
<text class="s ok" x="372" y="274">rate ≤ C</text><text class="s m" x="372" y="291">bits/use</text>
<path class="ln" d="M230,308 V334" marker-end="url(#t93p1)"/>
<rect class="bxw" x="100" y="336" width="260" height="48" rx="6"/><text x="230" y="357" text-anchor="middle">noisy channel p(y|x)</text><text class="s m" x="230" y="374" text-anchor="middle">flips bits</text>
<path class="ln" d="M230,384 V410" marker-end="url(#t93p1)"/>
<rect class="bxo" x="100" y="412" width="260" height="54" rx="6"/><text x="230" y="436" text-anchor="middle">decoder</text><text class="s m" x="230" y="456" text-anchor="middle">syndrome · belief propagation</text>
<text class="s m" x="20" y="490">entropy = floor on size · capacity = ceiling on rate</text>
</svg>
<figcaption>Compression removes redundancy down to entropy; channel coding puts back just enough redundancy to survive noise, and capacity says how much.</figcaption>
</figure>

Both halves are theorems about limits, not algorithms:

| | question | limit | theorem |
|---|---|---|---|
| source coding | how short can the description be? | `H(X)` bits/symbol | Shannon 1948, part I |
| channel coding | how fast can we send reliably? | `C = max I(X;Y)` | Shannon 1948, part II |

Lossy compression sits between them: for a distortion `D`, the best rate is `R(D) = min I(X; X̂)` over all reconstructions with `E[d(X, X̂)] ≤ D` (rate–distortion theory). This note sticks to lossless.

## 2. Entropy is a code length

A code assigns a binary string of length `ℓ(x)` to each symbol `x`. The ideal length is the surprise:

```
ℓ(x) = -log₂ p(x)     →     E[ℓ] = H(X)
```

You cannot always hit the ideal because lengths are integers, but you cannot do better than entropy on average.

**Kraft–McMillan.** A set of lengths `ℓ₁ … ℓₙ` is the length profile of a prefix code iff `Σᵢ 2^-ℓᵢ ≤ 1` (Kraft 1949). McMillan (1956) proved the same inequality is necessary even for merely uniquely decodable codes. So prefix codes lose nothing in achievable lengths.

**Shannon's source coding theorem (1948).** For a source with entropy `H(X)`:

```
H(X) ≤ E[L] < H(X) + 1        (symbol codes, binary alphabet)
```

Lower bound: `E[L] ≥ H(X)` by Gibbs' inequality applied with `qᵢ = 2^-ℓᵢ`. Upper bound: choose `ℓᵢ = ⌈-log₂ pᵢ⌉`, which satisfies Kraft, so a prefix code exists. For blocks of `N` i.i.d. symbols the entropy grows like `N·H` while the +1 overhead stays constant, so `E[L]/N → H` as `N → ∞`. That is the sense in which entropy is the exact compression limit.

**The model matters.** If you encode with lengths from a model `q` instead of the true `p`, the expected length is the cross-entropy:

```
E_p[ℓ] = -Σ p(x) log₂ q(x) = H(P) + D_KL(P ‖ Q)
```

This is the literal identity behind cross-entropy loss: a classifier's softmax is a model `q`, and its loss is the average number of bits it would spend describing labels it believes. A perfect model reaches `H(P)`; the gap is exactly the KL divergence.

**MDL.** Choosing a model means paying for it in the code too: `total bits = -log p(model) - log p(data | model)`. The first term is the cost of describing the model, the second the cost of the data given it. Minimizing the sum is the minimum description length principle, and L1/L2 regularization is just a prior on how many bits a weight should cost.

## 3. Huffman coding (1952)

Huffman's algorithm builds an optimal prefix code for a known distribution:

1. Make a leaf for every symbol, weighted by its probability.
2. Repeatedly merge the two lightest nodes into a parent whose weight is their sum.
3. Read the code off the tree: left edge 0, right edge 1.

It is greedy, it runs in `O(n log n)` with a heap, and it is optimal among prefix codes that code one symbol at a time (Huffman 1952, *Proc. IRE* 40(9):1098–1101).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Huffman tree for probabilities 0.4, 0.2, 0.2, 0.1, 0.1. Merging the two 0.1s, then the two 0.2s, then 0.2 with 0.4, then the last two gives codeword lengths 2, 2, 2, 3, 3 and average length 2.2 bits against entropy 2.1219.">
<defs><marker id="t93h1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="220" y="22" width="40" height="24" rx="4"/><text class="s" x="240" y="39" text-anchor="middle">1.0</text>
<path class="ln" d="M230,46 L150,96" marker-end="url(#t93h1)"/><text class="s m" x="180" y="76">0</text>
<path class="ln" d="M250,46 L340,96" marker-end="url(#t93h1)"/><text class="s m" x="300" y="76">1</text>
<rect class="bx" x="120" y="98" width="40" height="24" rx="4"/><text class="s" x="140" y="115" text-anchor="middle">.6</text>
<rect class="bx" x="330" y="98" width="40" height="24" rx="4"/><text class="s" x="350" y="115" text-anchor="middle">.4</text>
<path class="ln" d="M130,122 L80,170" marker-end="url(#t93h1)"/><text class="s m" x="95" y="150">0</text>
<path class="ln" d="M150,122 L205,246" marker-end="url(#t93h1)"/><text class="s m" x="190" y="150">1</text>
<path class="ln" d="M340,122 L310,246" marker-end="url(#t93h1)"/><text class="s m" x="310" y="150">0</text>
<path class="ln" d="M360,122 L390,246" marker-end="url(#t93h1)"/><text class="s m" x="390" y="150">1</text>
<rect class="bx" x="50" y="172" width="40" height="24" rx="4"/><text class="s" x="70" y="189" text-anchor="middle">.2</text>
<path class="ln" d="M60,196 L30,246" marker-end="url(#t93h1)"/><text class="s m" x="30" y="224">0</text>
<path class="ln" d="M80,196 L110,246" marker-end="url(#t93h1)"/><text class="s m" x="105" y="224">1</text>
<rect class="bx" x="187" y="248" width="56" height="36" rx="4"/><text class="s" x="215" y="264" text-anchor="middle">a .4</text><text class="s m" x="215" y="279" text-anchor="middle">01 · 2</text>
<rect class="bx" x="272" y="248" width="56" height="36" rx="4"/><text class="s" x="300" y="264" text-anchor="middle">b .2</text><text class="s m" x="300" y="279" text-anchor="middle">10 · 2</text>
<rect class="bx" x="372" y="248" width="56" height="36" rx="4"/><text class="s" x="400" y="264" text-anchor="middle">c .2</text><text class="s m" x="400" y="279" text-anchor="middle">11 · 2</text>
<rect class="bx" x="2" y="248" width="56" height="36" rx="4"/><text class="s" x="30" y="264" text-anchor="middle">d .1</text><text class="s m" x="30" y="279" text-anchor="middle">000 · 3</text>
<rect class="bx" x="82" y="248" width="56" height="36" rx="4"/><text class="s" x="110" y="264" text-anchor="middle">e .1</text><text class="s m" x="110" y="279" text-anchor="middle">001 · 3</text>
<text class="s" x="20" y="314">H = 2.1219 bits · Huffman = 2.2 bits · gap 0.078 bits</text>
</svg>
<figcaption>Merging the two lightest nodes bottom-up gives the optimal prefix tree; integer lengths leave a small gap to entropy.</figcaption>
</figure>

**Where Huffman pays and where it hurts.**

- It is optimal *for one-symbol-at-a-time prefix coding*, and fast: a table lookup per symbol.
- The redundancy comes from rounding. `ℓ = ⌈-log p⌉` wastes up to almost 1 bit per symbol. For `p = (0.99, 0.01)`, `H = 0.0808` but Huffman must spend 1 bit, a 0.919-bit waste.
- Blocking fixes it: code `N` symbols at a time and the gap per symbol vanishes, but the code table grows exponentially in `N`.
- Worst case is unbounded relative redundancy when the top probability exceeds ½.
- Canonical Huffman codes (lengths only, in symbol order) are what real formats transmit, because the lengths are all a decoder needs.

## 4. Arithmetic coding (1976 → 1987)

Arithmetic coding drops the integer-length constraint. It treats the whole message as one number in `[0, 1)`: start with the interval `[0, 1)`, and for each symbol shrink it to the sub-interval proportional to that symbol's probability. At the end, transmit any fraction inside the final interval. The shorter the interval, the more bits needed, and `-log₂(width) = -log₂ p(message)` exactly.

History: Rissanen (1976, IBM J. Res. Dev.) and Pasco (1976, Stanford PhD) independently; Rissanen & Langdon (1979) made it practical; Witten, Neal & Cleary (1987, *CACM* 30(6):520–540) published the reference implementation and the exposition everyone learned from.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Left: arithmetic coding of abba with p(a)=0.6, p(b)=0.4. Each symbol shrinks the interval: [0,1), then [0,0.6), [0.36,0.6), [0.504,0.6), and finally [0.504,0.5616). The final width 0.0576 is 4.118 bits of information; five bits, 0.10001 in binary = 0.53125, identify it. Right: ANS state mapping for M=4 with a having 3 slots and b 1 slot, showing encode and decode steps.">
<text class="h" x="20" y="22">arithmetic: the interval shrinks</text>
<text class="s m" x="30" y="44">start</text>
<rect class="bx" x="30" y="50" width="200" height="18"/>
<text class="s m" x="30" y="84">a ×0.6</text>
<rect class="bxa" x="30" y="90" width="120" height="18"/>
<text class="s m" x="30" y="124">b ×0.4</text>
<rect class="bxa" x="102" y="130" width="48" height="18"/>
<text class="s m" x="30" y="164">b ×0.4</text>
<rect class="bxa" x="130.8" y="170" width="19.2" height="18"/>
<text class="s m" x="30" y="204">a ×0.6</text>
<rect class="bxo" x="130.8" y="210" width="11.5" height="18"/>
<path class="gr dash" d="M130.8,228 V240 H142.3 V228"/>
<text class="s mono" x="152" y="244">[0.504, 0.5616)</text>
<text class="s" x="30" y="268">width 0.0576 = 2^−4.118</text>
<text class="s ok" x="30" y="288">5 bits: 0.10001₂ = 0.53125</text>
<line class="gr" x1="245" y1="34" x2="245" y2="330"/>
<text class="h" x="260" y="22">ANS: slots in one number</text>
<rect class="bxa" x="262" y="50" width="26" height="30"/><text class="s" x="275" y="70" text-anchor="middle">a</text>
<rect class="bxa" x="288" y="50" width="26" height="30"/><text class="s" x="301" y="70" text-anchor="middle">a</text>
<rect class="bxa" x="314" y="50" width="26" height="30"/><text class="s" x="327" y="70" text-anchor="middle">a</text>
<rect class="bxw" x="340" y="50" width="26" height="30"/><text class="s" x="353" y="70" text-anchor="middle">b</text>
<rect class="bxa" x="366" y="50" width="26" height="30"/><text class="s" x="379" y="70" text-anchor="middle">a</text>
<rect class="bxa" x="392" y="50" width="26" height="30"/><text class="s" x="405" y="70" text-anchor="middle">a</text>
<rect class="bxa" x="418" y="50" width="26" height="30"/><text class="s" x="431" y="70" text-anchor="middle">a</text>
<rect class="bxw" x="444" y="50" width="26" height="30"/><text class="s" x="457" y="70" text-anchor="middle">b</text>
<text class="s m" x="262" y="96">0</text><text class="s m" x="288" y="96">1</text><text class="s m" x="314" y="96">2</text><text class="s m" x="340" y="96">3</text><text class="s m" x="366" y="96">4</text><text class="s m" x="392" y="96">5</text><text class="s m" x="418" y="96">6</text><text class="s m" x="444" y="96">7</text>
<text class="s m" x="260" y="122">M = 4, f(a) = 3, f(b) = 1</text>
<text class="s" x="260" y="150">encode a: 3 → 4</text>
<text class="s" x="260" y="172">encode b: 1 → 7</text>
<text class="s" x="260" y="200">decode 7: slot 3 = b → 1</text>
<text class="s" x="260" y="222">decode 4: slot 0 = a → 3</text>
<text class="s mono" x="260" y="258">C = ⌊x/f⌋·M + x%f + c</text>
<text class="s mono" x="260" y="278">D = f·⌊x/M⌋ + x%M − c</text>
<text class="s m" x="260" y="306">cost ≈ log₂(M/f) bits</text>
</svg>
<figcaption>Arithmetic coding carries an interval (two numbers); ANS carries one integer whose slots are apportioned by the same probabilities.</figcaption>
</figure>

Properties:

- **Fractional bits.** A symbol with `p = 0.9` costs 0.152 bits, not 1.
- **Tiny overhead.** Witten et al. show the whole message costs at most about 2 bits more than its ideal length, independent of message length. In the example above the ideal is 4.118 bits and 5 bits suffice.
- **Renormalization.** Real coders use fixed-precision integers, not infinite fractions; whenever the interval's leading bits agree, they are shifted out and the interval widened. This is the "range coder" that made it fast.
- **Adaptive models.** The decoder can update the same frequency counts as the encoder, so no model needs to be transmitted.
- **Cost.** The interval arithmetic (a divide or multiplication per symbol) is the price for precision.

## 5. ANS: arithmetic ratio at Huffman speed

Asymmetric numeral systems, introduced by Jarek Duda (arXiv:1311.2540, November 2013, revised January 2014), keep arithmetic coding's precision but replace the interval with a single natural number. It is used in compressors since 2014 (Zstandard, LZFSE, JPEG XL, CRAM, Draco, nvCOMP, DivANS, BCPack).

The idea: in binary, appending a bit is `x' = 2x + s`, which is optimal only for `p = ½`. Generalize by splitting the natural numbers into subsets whose density is the symbol's probability. If a symbol `s` has frequency `f_s` out of `M` total, and `c_s` is the number of slots before it:

```
encode:  x' = ⌊x / f_s⌋ · M + (x mod f_s) + c_s
decode:  slot = x' mod M   → symbol s with c_s ≤ slot < c_s + f_s
         x  = f_s · ⌊x' / M⌋ + slot − c_s
```

Both maps are exact inverses on the integers, so nothing is lost and there is no interval underflow to guard against. The state grows by about `log₂(M/f_s)` bits per symbol; when it gets too big, the low bits are flushed to the stream (renormalization), and the decoder refills them.

Variants (Duda's own mapping to the arithmetic-coding family):

| arithmetic coding | ANS |
|---|---|
| very accurate, formula, binary alphabet | uABS |
| fast, tabled, binary alphabet | tABS |
| very accurate, formula, large alphabet | rANS |
| range coding | rANS |
| tabled for large alphabet | tANS |

- **rANS:** multiplication-based, memory-light, good for adapting probabilities.
- **tANS:** the whole machine is a table; no multiplication, one lookup per symbol. This is what Zstandard calls FSE.

Two practical details: encoding and decoding run in opposite directions (the state is a stack), so encoders usually process the data backwards; and the final state must be stored (or used as a checksum).

## 6. tANS inside Zstandard

Zstandard (Yann Collet, Facebook, released 2016; RFC 8478 in 2018, replaced by RFC 8878 in 2021) is an LZ77-style compressor with an entropy-coding back end:

- **Matches first.** A long-range window finds repeated strings; each block becomes literals plus a sequence of (literal length, match length, offset).
- **Literals → Huffman.** The literal bytes are compressed with a Huffman code (canonical, table-driven). Near-dyadic byte distributions make Huffman a good speed/ratio trade.
- **Sequences → FSE.** The three sequence codes use Finite State Entropy, which is tANS. The table has a power-of-two size; its `Accuracy_Log` is stored as `low4bits + 5`. Decoding reads the bitstream backwards because FSE is a stack.
- **Why a table?** The distribution is static within a block, so building one table per block is cheap, and decoding is one table lookup plus a few bit reads per symbol: arithmetic precision without arithmetic.

The FSE author's own benchmark shows the point. On a highly skewed source (`Proba80`), zlib's Huffman gets ratio 6.38 and FSE gets 8.84, while on nearly uniform data both give 1.13. Huffman cannot break 1 bit per symbol; ANS can.

## 7. Channels: capacity

A discrete memoryless channel is a conditional distribution `p(y|x)`: you send `x`, you receive `y`. Its **capacity** is

```
C = max over input distributions p(x) of I(X; Y)
```

Capacity is a property of the channel alone; the maximizing input distribution is the right way to use it. For any input `X`, `I(X;Y) ≤ H(X)`, so `C ≤ log₂|X|`.

The standard example is the **binary symmetric channel** BSC(p): a bit flips with probability `p` independently. Then

```
C = 1 − H₂(p) bits per channel use,   H₂(p) = −p log₂ p − (1−p) log₂(1−p)
```

Sanity checks: `p = 0` gives `C = 1` (perfect channel), `p = ½` gives `C = 0` (output independent of input), and `p > ½` is the same channel as `1 − p` after flipping the output.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Capacity of the binary symmetric channel against crossover probability p: it starts at 1 bit, falls to 0.531 at p=0.1 and 0.5 at p=0.11, and reaches 0 at p=0.5. A dashed line marks the rate 4/7 of the Hamming(7,4) code, which crosses the capacity curve near p=0.088.">
<defs><marker id="t93b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="60" y="26">BSC capacity C = 1 − H₂(p)</text>
<path class="ln" d="M60,240 H440" marker-end="url(#t93b1)"/><text class="s m" x="440" y="262" text-anchor="end">crossover probability p</text>
<path class="ln" d="M60,240 V60" marker-end="url(#t93b1)"/><text class="s m" x="52" y="56" text-anchor="end">bits</text>
<text class="s m" x="60" y="258" text-anchor="middle">0</text><text class="s m" x="136" y="258" text-anchor="middle">.1</text><text class="s m" x="212" y="258" text-anchor="middle">.2</text><text class="s m" x="288" y="258" text-anchor="middle">.3</text><text class="s m" x="364" y="258" text-anchor="middle">.4</text><text class="s m" x="440" y="258" text-anchor="middle">.5</text>
<text class="s m" x="52" y="244" text-anchor="end">0</text><text class="s m" x="52" y="154" text-anchor="end">.5</text><text class="s m" x="52" y="64" text-anchor="end">1</text>
<path class="gr dash" d="M60,137.1 H440"/>
<text class="s ac" x="436" y="130" text-anchor="end">Hamming(7,4) rate 4/7</text>
<polyline class="la" points="60.0,60.0 67.6,74.5 75.2,85.5 82.8,95.0 90.4,103.6 98.0,111.6 105.6,118.9 113.2,125.9 120.8,132.4 128.4,138.6 136.0,144.4 143.6,150.0 151.2,155.3 158.8,160.3 166.4,165.2 174.0,169.8 181.6,174.2 189.2,178.4 196.8,182.4 204.4,186.3 212.0,189.9 219.6,193.5 227.2,196.8 234.8,200.0 242.4,203.1 250.0,206.0 257.6,208.8 265.2,211.5 272.8,214.0 280.4,216.4 288.0,218.6 295.6,220.8 303.2,222.8 310.8,224.7 318.4,226.5 326.0,228.1 333.6,229.7 341.2,231.1 348.8,232.4 356.4,233.7 364.0,234.8 371.6,235.8 379.2,236.7 386.8,237.4 394.4,238.1 402.0,238.7 409.6,239.2 417.2,239.5 424.8,239.8 432.4,239.9 440.0,240.0"/>
<circle class="fw" cx="126.6" cy="137.1" r="4"/><text class="s wa" x="120" y="112" text-anchor="middle">p ≈ 0.088</text>
<circle class="fo" cx="136.0" cy="144.4" r="4"/><text class="s ok" x="150" y="166">p = 0.1: C = 0.531</text>
<circle class="fo" cx="440" cy="240" r="4"/><text class="s ok" x="430" y="228" text-anchor="end">p = ½: C = 0</text>
<text class="s m" x="60" y="292">above the dashed line a code of rate 4/7 cannot be reliable;</text>
<text class="s m" x="60" y="310">below it, error can be made small by longer codes.</text>
</svg>
<figcaption>Noise eats capacity: at 10% flips a bit carries only 0.531 bits. Hamming's rate 4/7 only fits below p ≈ 0.088.</figcaption>
</figure>

For the **AWGN channel** with bandwidth `B` and signal-to-noise ratio `S/N`, Shannon–Hartley gives `C = B log₂(1 + S/N)` bits per second. At 30 dB, `S/N = 1000`, so about 9.97 bits per second per hertz.

## 8. Shannon's noisy-channel coding theorem

Shannon's 1948 result (with Feinstein's 1954 rigorous proof for the discrete case):

- **Achievability:** for every `R < C` and every `ε > 0`, there is a code of block length `N` with `M ≥ 2^{NR}` codewords and a decoder whose block error probability is `< ε`, for `N` large enough.
- **Converse:** for `R > C`, error cannot be driven to zero; the error probability is bounded away from 0 (Fano's inequality).

So `C` is a sharp threshold: below it, reliable communication is possible at any rate; above it, nothing works. The proof is non-constructive: it averages over random codebooks and shows that the average code is good, so at least one code is good. It does not tell you how to build it.

That gap between existence and construction is where 75 years of coding theory went: Hamming (1950), Reed–Solomon (1960), convolutional codes and Viterbi decoding, turbo codes (1993), LDPC (1962, rediscovered 1996), polar codes (2008, the first provably capacity-achieving construction), and their way into 5G and Wi-Fi.

**L2: finite block length.** Capacity is an asymptotic statement. At block length `N` and allowed error `ε`, the best rate is below `C` by roughly `√(V/N)·Q⁻¹(ε)`, where `V` is the channel dispersion and `Q⁻¹` is the inverse Gaussian tail, plus a small `(log N)/(2N)` correction (Polyanskiy, Poor & Verdú 2010). Short packets pay a real penalty; that is why short-message 5G control channels use different codes than long data transfers.

**Where ML meets channels.** Any system that ships bits over an unreliable medium is a channel: distributed training over slow links, DNA storage with substitution/insertion/deletion errors, wireless federated learning, and "semantic communication" that encodes meaning instead of bits. The theorem also feeds back into ML: mutual information bounds, information bottleneck, and rate–distortion objectives all come from the same vocabulary.

## 9. Error-correcting codes

### Distance is the whole game

An `(n, k)` binary code uses `n` transmitted bits for `k` message bits, so its rate is `R = k/n`. Its minimum distance `d_min` is the smallest Hamming distance between two distinct codewords. A code with distance `d` can correct `t = ⌊(d−1)/2⌋ errors` and detect `d − 1`.

Counting limits:

```
Sphere-packing (Hamming) bound:   2^(n−k) ≥ Σ_{i=0}^{t} C(n, i)
Singleton bound:                  d ≤ n − k + 1
Gilbert–Varshamov:                 a code exists with d ≥ ... at a given rate
```

A **perfect code** meets the sphere-packing bound exactly: the radius-`t` Hamming balls around the codewords tile the whole space. Hamming codes are perfect; repetition of odd length is too.

### Hamming codes (1950)

Richard Hamming was annoyed by punched-card readers at Bell Labs and invented a way to correct their errors (Hamming 1950, *Bell System Technical Journal* 29(2):147–160).

For `r ≥ 2`, the Hamming code has `n = 2^r − 1`, `k = 2^r − 1 − r`, `d_min = 3`, so it corrects one error and detects two. The `(7,4)` case is the classic: 4 data bits, 3 parity bits, rate `4/7 ≈ 0.571`.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Hamming(7,4) word positions 1 to 7 with their parity-check columns, which are the binary numbers 1 to 7. Bit 5 is flipped, so the syndrome equals column 5, 101 in binary, and points exactly at bit 5.">
<defs><marker id="t93e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Hamming(7,4): syndrome points at the bad bit</text>
<rect class="bx" x="30" y="44" width="56" height="34"/><text class="s" x="58" y="65" text-anchor="middle">1 p1</text>
<rect class="bx" x="86" y="44" width="56" height="34"/><text class="s" x="114" y="65" text-anchor="middle">2 p2</text>
<rect class="bx" x="142" y="44" width="56" height="34"/><text class="s" x="170" y="65" text-anchor="middle">3 d1</text>
<rect class="bx" x="198" y="44" width="56" height="34"/><text class="s" x="226" y="65" text-anchor="middle">4 p3</text>
<rect class="bxw" x="254" y="44" width="56" height="34"/><text class="s" x="282" y="65" text-anchor="middle">5 d2</text>
<rect class="bx" x="310" y="44" width="56" height="34"/><text class="s" x="338" y="65" text-anchor="middle">6 d3</text>
<rect class="bx" x="366" y="44" width="56" height="34"/><text class="s" x="394" y="65" text-anchor="middle">7 d4</text>
<text class="s wa" x="282" y="36" text-anchor="middle">flipped!</text>
<text class="s mono m" x="58" y="98" text-anchor="middle">001</text><text class="s mono m" x="114" y="98" text-anchor="middle">010</text><text class="s mono m" x="170" y="98" text-anchor="middle">011</text><text class="s mono m" x="226" y="98" text-anchor="middle">100</text><text class="s mono wa" x="282" y="98" text-anchor="middle">101</text><text class="s mono m" x="338" y="98" text-anchor="middle">110</text><text class="s mono m" x="394" y="98" text-anchor="middle">111</text>
<text class="s m" x="20" y="122">columns of H are 1…7; syndrome = H·r = the column of the error</text>
<path class="la" d="M282,106 V146" marker-end="url(#t93e1)"/>
<rect class="bxo" x="110" y="148" width="260" height="40" rx="6"/>
<text class="s" x="240" y="164" text-anchor="middle">syndrome 101₂ = 5</text><text class="s ok" x="240" y="181" text-anchor="middle">→ flip bit 5 and it is fixed</text>
<text class="s" x="20" y="216">d_min = 3 → correct 1 error, detect 2</text>
<text class="s" x="20" y="236">rate 4/7 = 0.571, and it is perfect: 16 codewords × 8 neighbours = 128 = 2⁷</text>
<text class="s" x="20" y="256">checks: p1 = d1⊕d2⊕d4, p2 = d1⊕d3⊕d4, p3 = d2⊕d3⊕d4</text>
<text class="s m" x="20" y="284">extended Hamming (d = 4) is what ECC memory uses: SEC-DED</text>
</svg>
<figcaption>Because the parity-check columns are the binary numbers 1 to 7, the syndrome is not just an error flag: it is the address of the flipped bit.</figcaption>
</figure>

Two lessons that generalize:

- **Syndrome decoding.** `s = H·r` is zero for a valid word and equals the error's column otherwise. Decoding is a lookup, which is why Hamming is cheap.
- **Perfect packing.** `(7,4)` leaves no room: every 7-bit word is within one flip of exactly one codeword. That is why it cannot correct two errors.

At `p = 0.1` a 7-bit block has about a 15% chance of two or more errors, and `(7,4)` cannot fix those. Its rate `4/7` is above the BSC capacity `0.531` at that noise level, so failure is guaranteed by the theorem, not just by this code. At `p = 0.01` (capacity 0.919) the same code is comfortably below capacity and the two-error chance is about 0.2%.

### LDPC codes: capacity-approaching and practical

Robert Gallager invented low-density parity-check codes in his 1960 MIT dissertation, published as "Low-density parity-check codes" (*IRE Trans. Inf. Theory* 8(1):21–28, 1962). They were ignored for decades, then rediscovered in the mid-1990s (MacKay & Neal, *Electronics Letters* 32(18):1645–1646, 1996) when hardware caught up and turbo codes renewed interest.

An LDPC code is defined by a **sparse** parity-check matrix `H`: few 1s per row and column. The same matrix is a bipartite **Tanner graph**: variable nodes (bits) on one side, check nodes (parity constraints) on the other, one edge per 1 in `H`.

Decoding is **belief propagation** (sum-product). Each check node tells its variables what parity implies about each of them given the others; each variable combines what it heard from the channel with what its checks say. On the binary erasure channel this is literally peeling: a check with one unknown reveals it. On noisy channels messages are log-likelihood ratios. One iteration costs `O(edges) = O(n)` for a sparse code.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Tanner graph for a 7-bit LDPC code with 3 parity checks. The 7 variable nodes sit on top, the 3 check nodes below, and 12 edges follow the ones of the parity-check matrix. Messages pass up and down the edges until the checks are satisfied.">
<defs><marker id="t93l1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t93l2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">LDPC: a sparse graph, decoded by messages</text>
<rect class="bxa" x="20" y="40" width="30" height="26" rx="3"/><text class="s" x="35" y="58" text-anchor="middle">v1</text>
<rect class="bxa" x="90" y="40" width="30" height="26" rx="3"/><text class="s" x="105" y="58" text-anchor="middle">v2</text>
<rect class="bxa" x="160" y="40" width="30" height="26" rx="3"/><text class="s" x="175" y="58" text-anchor="middle">v3</text>
<rect class="bxa" x="230" y="40" width="30" height="26" rx="3"/><text class="s" x="245" y="58" text-anchor="middle">v4</text>
<rect class="bxa" x="300" y="40" width="30" height="26" rx="3"/><text class="s" x="315" y="58" text-anchor="middle">v5</text>
<rect class="bxa" x="370" y="40" width="30" height="26" rx="3"/><text class="s" x="385" y="58" text-anchor="middle">v6</text>
<rect class="bxa" x="440" y="40" width="30" height="26" rx="3"/><text class="s" x="455" y="58" text-anchor="middle">v7</text>
<path class="ln" d="M32,66 L145,240"/><path class="ln" d="M175,66 L152,240"/><path class="ln" d="M315,66 L165,240"/><path class="ln" d="M455,66 L178,240"/>
<path class="ln dash" d="M105,66 L232,240"/><path class="ln dash" d="M178,66 L240,240"/><path class="ln dash" d="M385,66 L248,240"/><path class="ln dash" d="M452,66 L256,240"/>
<path class="ln" d="M243,66 L328,240"/><path class="ln" d="M312,66 L340,240"/><path class="ln" d="M382,66 L352,240"/><path class="ln" d="M450,66 L364,240"/>
<rect class="bxo" x="120" y="242" width="52" height="30" rx="4"/><text class="s" x="146" y="262" text-anchor="middle">c1</text>
<rect class="bxo" x="214" y="242" width="52" height="30" rx="4"/><text class="s" x="240" y="262" text-anchor="middle">c2</text>
<rect class="bxo" x="308" y="242" width="52" height="30" rx="4"/><text class="s" x="334" y="262" text-anchor="middle">c3</text>
<path class="la" d="M200,208 V188" marker-end="url(#t93l1)"/>
<path class="lo" d="M212,188 V208" marker-end="url(#t93l2)"/>
<text class="s m" x="260" y="196">check → variable, then back</text>
<text class="s" x="20" y="306">each check enforces even parity; each variable combines what it heard</text>
<text class="s m" x="20" y="328">12 ones in H → 12 edges · cost O(edges) per iteration</text>
<text class="s m" x="20" y="350">repeats until checks pass or an iteration cap</text>
</svg>
<figcaption>A sparse parity-check matrix drawn as a bipartite graph: decoding is passing beliefs along its edges, not solving a giant linear system.</figcaption>
</figure>

Why they approach capacity: with irregular degree distributions (some variables in many checks, some in few) optimized by density evolution, LDPC ensembles have thresholds extremely close to capacity. Long-block simulations have come within 0.0045 dB of the Shannon limit on the AWGN channel. That is the "Shannon limit" number everyone quotes.

Where they live: DVB-S2 (2003), Wi-Fi 802.11n/ac/ax, 10GBASE-T Ethernet, G.hn, hard disks and SSDs, and 5G NR data channels (polar codes handle the control channels). The decoder is iterative, so latency and error floors are the engineering costs.

### Where ML meets codes

- **Neural decoders.** Short codes are hard for belief propagation; learned decoders (and BP with learned weights) recover some of the gap, trading generality for latency.
- **Structured redundancy as a prior.** A code is a strong prior on a message space; generation under constraints is the same idea.
- **Storage and science.** DNA storage and distributed storage use LDPC and Reed–Solomon variants under erasures.
- **The shared language.** Hamming distance, likelihood ratios and mutual information are the same objects you meet in loss functions and representation learning.

## Recall

1. Why is `H(X)` the exact compression limit for long blocks, while a single-symbol Huffman code can be up to 1 bit off?
2. What does the syndrome of a Hamming code tell you, and why is that possible?
3. What is the difference between the roles of the entropy coder and the channel encoder?
4. What does `C = 1 − H₂(p)` say at `p = ½`, and why?
5. How does ANS keep arithmetic coding's precision without carrying an interval?

<details><summary>Answers</summary>

1. For blocks of N symbols the entropy is N·H but the rounding overhead is at most 1 bit total, so the per-symbol gap goes to zero. A symbol-at-a-time prefix code must round each length to an integer, wasting up to nearly 1 bit per symbol.
2. It equals the column of the parity-check matrix of the flipped bit, so it identifies the error, not just detects it. It works because the 7 columns are all the nonzero 3-bit patterns.
3. The entropy coder removes redundancy to get close to H bits per symbol; the channel encoder adds structured redundancy so the receiver can correct errors, up to a rate C.
4. At p = ½ the output is independent of the input, so nothing can be transmitted: C = 1 − H(½) = 0.
5. The state is one integer whose subsets have densities equal to the symbol probabilities; each encode step maps x to the x-th slot of the symbol's subset, a bijection, so no interval or underflow handling is needed.

</details>

## Key facts

- Shannon's two theorems: compression can reach `H`, reliable transmission can reach `C = max I(X;Y)`, and neither can be beaten.
- Symbol codes satisfy `H ≤ E[L] < H + 1`; the gap vanishes with blocking. Huffman is optimal for one-symbol prefix codes.
- Expected code length with a wrong model is `H(P) + D_KL(P‖Q)`: cross-entropy is literally a bit count.
- Arithmetic coding assigns fractional bits and costs at most about 2 bits per message over the ideal.
- ANS (Duda 2013/2014) gets arithmetic precision at Huffman-like speed with one integer state; tANS is a table, used as FSE in Zstandard.
- BSC capacity is `1 − H₂(p)`: 1 bit at p = 0, 0.531 at p = 0.1, 0 at p = ½.
- Hamming(7,4) has rate 4/7, `d = 3`, and a syndrome that names the bad bit; Hamming codes are perfect.
- LDPC codes are sparse-graph codes decoded by belief propagation, linear cost per iteration, and they approach capacity (within 0.0045 dB on AWGN at long block lengths).
- 5G NR uses LDPC for data and polar for control; Wi-Fi, DVB-S2 and SSDs also use LDPC.

## Sources

Primary:

- C. E. Shannon, "A Mathematical Theory of Communication", *Bell System Technical Journal* 27(3):379–423 and 27(4):623–656, 1948.
- D. A. Huffman, "A Method for the Construction of Minimum-Redundancy Codes", *Proceedings of the IRE* 40(9):1098–1101, 1952.
- R. W. Hamming, "Error Detecting and Error Correcting Codes", *Bell System Technical Journal* 29(2):147–160, 1950.
- R. G. Gallager, "Low-density parity-check codes", *IRE Transactions on Information Theory* 8(1):21–28, 1962.
- J. Rissanen, "Generalized Kraft inequality and arithmetic coding", *IBM Journal of Research and Development*, 1976; J. J. Rissanen and G. G. Langdon, "Arithmetic coding", *IBM J. Res. Dev.* 23(2):149–162, 1979.
- I. H. Witten, R. M. Neal and J. G. Cleary, "Arithmetic Coding for Data Compression", *Communications of the ACM* 30(6):520–540, 1987.
- D. J. C. MacKay and R. M. Neal, "Near Shannon limit performance of low density parity check codes", *Electronics Letters* 32(18):1645–1646, 1996.
- J. Duda, "Asymmetric numeral systems: entropy coding combining speed of Huffman coding with compression rate of arithmetic coding", arXiv:1311.2540, 2013 (revised 2014).
- Y. Collet and M. Kucherawy (ed.), "Zstandard Compression and the 'application/zstd' Media Type", RFC 8878, 2021.
- Y. Polyanskiy, H. V. Poor and S. Verdú, "Channel Coding Rate in the Finite Blocklength Regime", *IEEE Transactions on Information Theory* 56(5):2307–2359, 2010.
- L. G. Kraft, "A device for quantizing, grouping, and coding amplitude-modulated pulses", MIT MS thesis, 1949; B. McMillan, "Two inequalities implied by unique decipherability", *IRE Trans. Inf. Theory*, 1956.
- C. E. Shannon, "Communication in the Presence of Noise", *Proceedings of the IRE* 37(1):10–21, 1949 (Shannon–Hartley).

Secondary and implementations:

- T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd ed., Wiley, 2006.
- D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms*, Cambridge University Press, 2003.
- J. Duda, K. Tahboub, N. J. Gadil and E. J. Delp, "The use of asymmetric numeral systems as an accurate replacement for Huffman coding", *Picture Coding Symposium*, 2015.
- Y. Collet, FiniteStateEntropy (FSE) implementation, https://github.com/Cyan4973/FiniteStateEntropy.
- G. Délétang et al., "Language Modeling Is Compression", arXiv:2309.10668, 2023.
- Wikipedia: Arithmetic coding, Huffman coding, Asymmetric numeral systems, Shannon's source coding theorem, Channel capacity, Binary symmetric channel, Noisy-channel coding theorem, Hamming(7,4), Low-density parity-check code, Zstandard, Kraft–McMillan inequality.

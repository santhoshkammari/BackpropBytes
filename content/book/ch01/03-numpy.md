# NumPy

## Idea
A NumPy array is one block of raw numbers plus metadata (data pointer, shape, dtype, strides). Strides explain views, transpose, broadcasting and reshape with no copy, and compiled C explains the big speed-up.

## Picture
```mermaid
flowchart LR
    accTitle: NumPy
    accDescr: Flowchart: Python list pointers to objects; ndarray contiguous block; Four ingredients pointer, shape, dtype, strides; Strides; Views vs copies; Transpose: swap strides; ...
  A["Python list<br/>pointers to objects"] --> B["ndarray<br/>contiguous block"]
  B --> C["Four ingredients<br/>pointer, shape, dtype, strides"]
  C --> D["Strides"]
  D --> E["Views vs copies"]
  D --> F["Transpose: swap strides"]
  D --> G["Broadcasting: stride 0"]
  D --> H["Reshape: new strides"]
  B --> I["Fast: C loop, SIMD, BLAS"]
  I --> J["einsum and production patterns"]
```

Used NumPy every day — `np.array`, `.reshape()`, broadcasting with prayer — but whenever something broke, tried random transposes until it worked. Every bug I couldn't explain, every one-liner someone wrote that would've taken me twenty lines — discomfort of not understanding grew. Here is that dive.

NumPy (Numerical Python) — created by Travis Oliphant 2005, unifying two earlier array libraries. Single data structure: **ndarray**. Stores numbers in contiguous memory block, operates in compiled C. Every major ML library — Pandas, scikit-learn, PyTorch, TensorFlow — built on top. `model.fit(X)`, computing loss, normalizing feature matrix → using NumPy whether you realize or not.

## Why Arrays Exist

To see why NumPy exists, feel pain of not having it. Three users, four movies, ratings 1-5. Pure Python → list of lists:

```python
ratings = [
    [5, 3, 1, 4],   # Alice
    [4, 5, 3, 2],   # Bob
    [1, 2, 5, 4],   # Carol
]
```

Looks fine. Want each user's average rating? Write loop, iterate inner list, sum, divide. Three users? Fine. Three million users with ten thousand movies? Loop hurts.

Reason: architectural. Python list ≠ block of numbers. It's collection of pointers, each pointing to separate Python object in memory. Like filing cabinet of sticky notes where each says "actual number in room 4,207 shelf B." To do math: follow pointer, find object, check type, unwrap value, do arithmetic, wrap result into new object, store pointer. For. every. single. element.

NumPy: stores all numbers side by side in one continuous memory block — books spine-to-spine on shelf. No pointers. No wrapping. No type-checking per element. "Add 1 to every element" → single C function walks through memory, adds 1 to each raw number in place. No Python interpreter involved.

```python
import numpy as np

ratings = np.array([
    [5, 3, 1, 4],
    [4, 5, 3, 2],
    [1, 2, 5, 4],
], dtype=np.float32)

# Average rating per user — one line, no loop
avg = ratings.mean(axis=1)
# array([3.25, 3.5 , 3.  ])
```

`axis=1` = "compute mean along axis 1" (columns). Key: no Python loop. Entire computation in compiled C, on contiguous memory, one call. That's entire promise of NumPy.

## Four Ingredients of an ndarray

Every NumPy array = exactly four things. Understanding these separates people who use NumPy from people who understand it.

Inspect ratings array:

```python
print(ratings.shape)    # (3, 4)
print(ratings.dtype)    # float32
print(ratings.strides)  # (16, 4)
print(ratings.data)     # <memory at 0x...>
```

**Data pointer** — memory address. "Numbers start here." Street address of contiguous byte block.

**Shape** — tuple telling NumPy how to interpret flat bytes as multi-dimensional structure. `(3, 4)` = "3 rows, 4 columns." Shape doesn't live in data. It's metadata — label on block.

**Dtype** — how many bytes each element occupies + how to interpret them. `float32` = 4 bytes each. `float64` (NumPy default) = 8 bytes — double memory for precision almost never needed in ML.

And **strides**. This unlocks everything.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="An ndarray is a small header (data pointer, shape 3 by 4, dtype float32, strides 16 and 4) that points to one flat block of 12 numbers. Rows start at bytes 0, 16 and 32."><title>An ndarray is a small header (data pointer, shape 3 by 4, dtype float32, strides 16 and 4) that points to one flat block of 12 numbers. Rows start at bytes 0, 16 and 32.</title><desc>The header is tiny metadata; the numbers sit in one flat block that the data pointer marks.</desc>
<defs><marker id="b0103aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="16" y="12" width="250" height="104" rx="5"/>
<text class="s mono" x="141" y="35.2" text-anchor="middle">data: pointer</text>
<text class="s mono" x="141" y="57.2" text-anchor="middle">shape = (3, 4)</text>
<text class="s mono" x="141" y="79.2" text-anchor="middle">dtype = float32 (4 B)</text>
<text class="s mono" x="141" y="101.2" text-anchor="middle">strides = (16, 4)</text>
<text class="s ac" x="282" y="40">header: metadata</text>
<text class="s m" x="282" y="58">no numbers inside</text>
<path class="la" d="M53,116 V166" marker-end="url(#b0103aa)"/>
<text class="s ac" x="64" y="146">numbers start here</text>
<rect class="bx" x="36" y="168" width="34" height="30"/>
<text class="mono" x="53" y="187.9" text-anchor="middle">5</text>
<rect class="bx" x="70" y="168" width="34" height="30"/>
<text class="mono" x="87" y="187.9" text-anchor="middle">3</text>
<rect class="bx" x="104" y="168" width="34" height="30"/>
<text class="mono" x="121" y="187.9" text-anchor="middle">1</text>
<rect class="bx" x="138" y="168" width="34" height="30"/>
<text class="mono" x="155" y="187.9" text-anchor="middle">4</text>
<rect class="bxa" x="172" y="168" width="34" height="30"/>
<text class="mono" x="189" y="187.9" text-anchor="middle">4</text>
<rect class="bxa" x="206" y="168" width="34" height="30"/>
<text class="mono" x="223" y="187.9" text-anchor="middle">5</text>
<rect class="bxa" x="240" y="168" width="34" height="30"/>
<text class="mono" x="257" y="187.9" text-anchor="middle">3</text>
<rect class="bxa" x="274" y="168" width="34" height="30"/>
<text class="mono" x="291" y="187.9" text-anchor="middle">2</text>
<rect class="bx" x="308" y="168" width="34" height="30"/>
<text class="mono" x="325" y="187.9" text-anchor="middle">1</text>
<rect class="bx" x="342" y="168" width="34" height="30"/>
<text class="mono" x="359" y="187.9" text-anchor="middle">2</text>
<rect class="bx" x="376" y="168" width="34" height="30"/>
<text class="mono" x="393" y="187.9" text-anchor="middle">5</text>
<rect class="bx" x="410" y="168" width="34" height="30"/>
<text class="mono" x="427" y="187.9" text-anchor="middle">4</text>
<path class="ln" d="M36,202 v8"/>
<text class="s m" x="40" y="218">byte 0</text>
<path class="ln" d="M172,202 v8"/>
<text class="s m" x="176" y="218">byte 16</text>
<path class="ln" d="M308,202 v8"/>
<text class="s m" x="312" y="218">byte 32</text>
<text class="s m" x="104" y="242" text-anchor="middle">Alice</text>
<text class="s m" x="240" y="242" text-anchor="middle">Bob</text>
<text class="s m" x="376" y="242" text-anchor="middle">Carol</text>
</svg>
<figcaption>The header is tiny metadata; the numbers sit in one flat block that the data pointer marks.</figcaption>
</figure>

## Strides — Trick That Makes Everything Work

Strides = *the* central idea making views, broadcasting, transpose, reshape all work without copying data.

Ratings array stored as 12 numbers side by side in memory:

```text
# In memory (float32 = 4 bytes each):
# [5.0][3.0][1.0][4.0][4.0][5.0][3.0][2.0][1.0][2.0][5.0][4.0]
#  ^--- byte 0          ^--- byte 16         ^--- byte 32
```

Strides tuple `(16, 4)`: to move to next row → jump 16 bytes. Next column → jump 4 bytes. NumPy uses strides to compute where any element lives.

Element `[1, 2]` — Bob's rating of third movie? Start at base address, jump `1 × 16 + 2 × 4 = 24` bytes forward. No search. No traversal. Direct computation.

```python
print(ratings[1, 2])  # 3.0 — Bob's rating of movie #3
# NumPy computed: base_address + 1*16 + 2*4 = base + 24 bytes
```

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="The 3 by 4 ratings grid with each cell byte offset. Moving right adds 4 bytes, moving down adds 16 bytes. Element row 1, column 2 is at 1 times 16 plus 2 times 4, which is 24 bytes, value 3.0."><title>The 3 by 4 ratings grid with each cell byte offset. Moving right adds 4 bytes, moving down adds 16 bytes. Element row 1, column 2 is at 1 times 16 plus 2 times 4, which is 24 bytes, value 3.0.</title><desc>Each step right adds 4 bytes, each step down adds 16, so [1, 2] sits at byte 24.</desc>
<defs><marker id="b0103ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="125" y="32" text-anchor="middle">col 0</text>
<text class="s m" x="195" y="32" text-anchor="middle">col 1</text>
<text class="s m" x="265" y="32" text-anchor="middle">col 2</text>
<text class="s m" x="335" y="32" text-anchor="middle">col 3</text>
<text class="s" x="16" y="67">Alice</text>
<rect class="bx" x="90" y="40" width="70" height="44"/>
<text class="mono" x="125" y="60" text-anchor="middle">5.0</text>
<text class="s m" x="125" y="77" text-anchor="middle">+0</text>
<rect class="bx" x="160" y="40" width="70" height="44"/>
<text class="mono" x="195" y="60" text-anchor="middle">3.0</text>
<text class="s m" x="195" y="77" text-anchor="middle">+4</text>
<rect class="bx" x="230" y="40" width="70" height="44"/>
<text class="mono" x="265" y="60" text-anchor="middle">1.0</text>
<text class="s m" x="265" y="77" text-anchor="middle">+8</text>
<rect class="bx" x="300" y="40" width="70" height="44"/>
<text class="mono" x="335" y="60" text-anchor="middle">4.0</text>
<text class="s m" x="335" y="77" text-anchor="middle">+12</text>
<text class="s" x="16" y="111">Bob</text>
<rect class="bx" x="90" y="84" width="70" height="44"/>
<text class="mono" x="125" y="104" text-anchor="middle">4.0</text>
<text class="s m" x="125" y="121" text-anchor="middle">+16</text>
<rect class="bx" x="160" y="84" width="70" height="44"/>
<text class="mono" x="195" y="104" text-anchor="middle">5.0</text>
<text class="s m" x="195" y="121" text-anchor="middle">+20</text>
<rect class="bxa" x="230" y="84" width="70" height="44"/>
<text class="mono ac" x="265" y="104" text-anchor="middle">3.0</text>
<text class="s m" x="265" y="121" text-anchor="middle">+24</text>
<rect class="bx" x="300" y="84" width="70" height="44"/>
<text class="mono" x="335" y="104" text-anchor="middle">2.0</text>
<text class="s m" x="335" y="121" text-anchor="middle">+28</text>
<text class="s" x="16" y="155">Carol</text>
<rect class="bx" x="90" y="128" width="70" height="44"/>
<text class="mono" x="125" y="148" text-anchor="middle">1.0</text>
<text class="s m" x="125" y="165" text-anchor="middle">+32</text>
<rect class="bx" x="160" y="128" width="70" height="44"/>
<text class="mono" x="195" y="148" text-anchor="middle">2.0</text>
<text class="s m" x="195" y="165" text-anchor="middle">+36</text>
<rect class="bx" x="230" y="128" width="70" height="44"/>
<text class="mono" x="265" y="148" text-anchor="middle">5.0</text>
<text class="s m" x="265" y="165" text-anchor="middle">+40</text>
<rect class="bx" x="300" y="128" width="70" height="44"/>
<text class="mono" x="335" y="148" text-anchor="middle">4.0</text>
<text class="s m" x="335" y="165" text-anchor="middle">+44</text>
<path class="la" d="M384,62 V104" marker-end="url(#b0103ba)"/>
<text class="s ac" x="392" y="90">+16 B</text>
<text class="s m" x="392" y="106">next row</text>
<path class="la" d="M125.0,186 H191.0" marker-end="url(#b0103ba)"/>
<text class="s ac" x="201" y="191">+4 B next column</text>
<text class="mono" x="16" y="238">ratings[1, 2] → 1×16 + 2×4 = 24 B → 3.0</text>
</svg>
<figcaption>Each step right adds 4 bytes, each step down adds 16, so [1, 2] sits at byte 24.</figcaption>
</figure>

Why 16 bytes per row? 4 elements × 4 bytes (float32) = 16. Stride = "how many bytes until next element along this axis."

Bookshelf analogy: numbers arranged spine-to-spine on one long shelf. Strides tell you how far to reach for next book in each direction. "Every 4 inches for next column, every 16 inches for next row." Books don't move. You change the rule for which book to grab.

Massive consequence: change strides without changing data → change array shape without copying anything.

## Views and Copies — Consequence of Strides

Slice array with basic indexing — `ratings[0]`, `ratings[:, 1:3]`, `ratings[::2]` — NumPy doesn't copy data. Creates new array object pointing to same memory, with different shape/strides. This = **view**.

```python
alice = ratings[0]        # Alice's ratings
print(alice.shape)         # (4,)
print(alice.strides)       # (4,)
print(np.shares_memory(alice, ratings))  # True — same data!
```

Alice's ratings live inside same memory block as full array. NumPy adjusted starting pointer + shape. Modifying `alice[0]` modifies `ratings[0, 0]`. Same bytes.

Common bug source. Slice array, modify slice thinking you have own copy, original array changes. Fix: `.copy()` when you need independence.

```python
alice_copy = ratings[0].copy()   # independent data
alice_copy[0] = 999
print(ratings[0, 0])              # still 5.0 — original untouched
```

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="alice equals ratings row 0 is a view that points at the first 4 numbers of the same block. ratings row 0 copy makes a new block of 4 numbers, so writing 999 there leaves ratings unchanged."><title>alice equals ratings row 0 is a view that points at the first 4 numbers of the same block. ratings row 0 copy makes a new block of 4 numbers, so writing 999 there leaves ratings unchanged.</title><desc>A view points into the same bytes; .copy() makes new bytes that change on their own.</desc>
<defs><marker id="b0103ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0103cb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="16" y="22">ratings: one block of 12 numbers</text>
<rect class="bxa" x="36" y="30" width="34" height="30"/>
<text class="mono" x="53" y="49.9" text-anchor="middle">5</text>
<rect class="bxa" x="70" y="30" width="34" height="30"/>
<text class="mono" x="87" y="49.9" text-anchor="middle">3</text>
<rect class="bxa" x="104" y="30" width="34" height="30"/>
<text class="mono" x="121" y="49.9" text-anchor="middle">1</text>
<rect class="bxa" x="138" y="30" width="34" height="30"/>
<text class="mono" x="155" y="49.9" text-anchor="middle">4</text>
<rect class="bx" x="172" y="30" width="34" height="30"/>
<text class="mono" x="189" y="49.9" text-anchor="middle">4</text>
<rect class="bx" x="206" y="30" width="34" height="30"/>
<text class="mono" x="223" y="49.9" text-anchor="middle">5</text>
<rect class="bx" x="240" y="30" width="34" height="30"/>
<text class="mono" x="257" y="49.9" text-anchor="middle">3</text>
<rect class="bx" x="274" y="30" width="34" height="30"/>
<text class="mono" x="291" y="49.9" text-anchor="middle">2</text>
<rect class="bx" x="308" y="30" width="34" height="30"/>
<text class="mono" x="325" y="49.9" text-anchor="middle">1</text>
<rect class="bx" x="342" y="30" width="34" height="30"/>
<text class="mono" x="359" y="49.9" text-anchor="middle">2</text>
<rect class="bx" x="376" y="30" width="34" height="30"/>
<text class="mono" x="393" y="49.9" text-anchor="middle">5</text>
<rect class="bx" x="410" y="30" width="34" height="30"/>
<text class="mono" x="427" y="49.9" text-anchor="middle">4</text>
<rect class="bxa" x="16" y="104" width="176" height="30" rx="5"/>
<text class="s mono" x="104" y="123.2" text-anchor="middle">alice = ratings[0]</text>
<path class="la" d="M104,104 V64" marker-end="url(#b0103ca)"/>
<text class="s ac" x="16" y="156">view: same bytes</text>
<text class="s m" x="16" y="174">alice[0] changes</text>
<text class="s m" x="16" y="190">ratings[0, 0] too</text>
<rect class="bx" x="236" y="104" width="232" height="30" rx="5"/>
<text class="s mono" x="352" y="123.2" text-anchor="middle">ratings[0].copy()</text>
<path class="lo" d="M352,134 V172" marker-end="url(#b0103cb)"/>
<rect class="bxo" x="284" y="174" width="34" height="30"/>
<text class="s mono" x="301" y="193.2" text-anchor="middle">999</text>
<rect class="bxo" x="318" y="174" width="34" height="30"/>
<text class="s mono" x="335" y="193.2" text-anchor="middle">3</text>
<rect class="bxo" x="352" y="174" width="34" height="30"/>
<text class="s mono" x="369" y="193.2" text-anchor="middle">1</text>
<rect class="bxo" x="386" y="174" width="34" height="30"/>
<text class="s mono" x="403" y="193.2" text-anchor="middle">4</text>
<text class="s ok" x="236" y="226">new bytes: ratings[0,0] stays 5</text>
<text class="s" x="16" y="260">basic slice → view · fancy index / mask → copy</text>
</svg>
<figcaption>A view points into the same bytes; .copy() makes new bytes that change on their own.</figcaption>
</figure>

Rule to memorize: **Basic slicing** (colons, integers) → **view**. **Fancy indexing** (list of indices like `arr[[0, 2]]`) and **boolean masking** (`arr[arr > 3]`) → **copies**. Reason: basic slicing = always expressible as stride change. Fancy indexing picks arbitrary elements, no regular memory pattern.

Unsure? `np.shares_memory(a, b)` tells truth.

Transpose: `ratings.T` — NumPy doesn't rearrange data. Swaps strides.

```python
print(ratings.strides)     # (16, 4) — rows are 16 bytes apart, columns 4
print(ratings.T.strides)   # (4, 16) — now columns are 4 bytes apart, rows 16

print(np.shares_memory(ratings, ratings.T))  # True — same data, different strides
```

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="One block of 12 numbers read two ways. ratings is 3 by 4 with strides 16 and 4. ratings.T is 4 by 3 with strides 4 and 16. No number moves."><title>One block of 12 numbers read two ways. ratings is 3 by 4 with strides 16 and 4. ratings.T is 4 by 3 with strides 4 and 16. No number moves.</title><desc>Transpose reads the same 12 numbers with swapped strides; nothing is copied.</desc>
<defs><marker id="b0103da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0103db" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="36" y="20" width="34" height="30"/>
<text class="mono" x="53" y="39.9" text-anchor="middle">5</text>
<rect class="bx" x="70" y="20" width="34" height="30"/>
<text class="mono" x="87" y="39.9" text-anchor="middle">3</text>
<rect class="bx" x="104" y="20" width="34" height="30"/>
<text class="mono" x="121" y="39.9" text-anchor="middle">1</text>
<rect class="bx" x="138" y="20" width="34" height="30"/>
<text class="mono" x="155" y="39.9" text-anchor="middle">4</text>
<rect class="bx" x="172" y="20" width="34" height="30"/>
<text class="mono" x="189" y="39.9" text-anchor="middle">4</text>
<rect class="bx" x="206" y="20" width="34" height="30"/>
<text class="mono" x="223" y="39.9" text-anchor="middle">5</text>
<rect class="bx" x="240" y="20" width="34" height="30"/>
<text class="mono" x="257" y="39.9" text-anchor="middle">3</text>
<rect class="bx" x="274" y="20" width="34" height="30"/>
<text class="mono" x="291" y="39.9" text-anchor="middle">2</text>
<rect class="bx" x="308" y="20" width="34" height="30"/>
<text class="mono" x="325" y="39.9" text-anchor="middle">1</text>
<rect class="bx" x="342" y="20" width="34" height="30"/>
<text class="mono" x="359" y="39.9" text-anchor="middle">2</text>
<rect class="bx" x="376" y="20" width="34" height="30"/>
<text class="mono" x="393" y="39.9" text-anchor="middle">5</text>
<rect class="bx" x="410" y="20" width="34" height="30"/>
<text class="mono" x="427" y="39.9" text-anchor="middle">4</text>
<text class="s m" x="240" y="74" text-anchor="middle">same 12 numbers, same memory</text>
<path class="ln dash" d="M104,80 V104" marker-end="url(#b0103da)"/>
<path class="ln dash" d="M368,80 V104" marker-end="url(#b0103da)"/>
<rect class="bxa" x="40" y="110" width="32" height="28"/>
<text class="s mono" x="56" y="128.2" text-anchor="middle">5</text>
<rect class="bxa" x="72" y="110" width="32" height="28"/>
<text class="s mono" x="88" y="128.2" text-anchor="middle">3</text>
<rect class="bxa" x="104" y="110" width="32" height="28"/>
<text class="s mono" x="120" y="128.2" text-anchor="middle">1</text>
<rect class="bxa" x="136" y="110" width="32" height="28"/>
<text class="s mono" x="152" y="128.2" text-anchor="middle">4</text>
<rect class="bx" x="40" y="138" width="32" height="28"/>
<text class="s mono" x="56" y="156.2" text-anchor="middle">4</text>
<rect class="bx" x="72" y="138" width="32" height="28"/>
<text class="s mono" x="88" y="156.2" text-anchor="middle">5</text>
<rect class="bx" x="104" y="138" width="32" height="28"/>
<text class="s mono" x="120" y="156.2" text-anchor="middle">3</text>
<rect class="bx" x="136" y="138" width="32" height="28"/>
<text class="s mono" x="152" y="156.2" text-anchor="middle">2</text>
<rect class="bx" x="40" y="166" width="32" height="28"/>
<text class="s mono" x="56" y="184.2" text-anchor="middle">1</text>
<rect class="bx" x="72" y="166" width="32" height="28"/>
<text class="s mono" x="88" y="184.2" text-anchor="middle">2</text>
<rect class="bx" x="104" y="166" width="32" height="28"/>
<text class="s mono" x="120" y="184.2" text-anchor="middle">5</text>
<rect class="bx" x="136" y="166" width="32" height="28"/>
<text class="s mono" x="152" y="184.2" text-anchor="middle">4</text>
<rect class="bxa" x="320" y="110" width="32" height="28"/>
<text class="s mono" x="336" y="128.2" text-anchor="middle">5</text>
<rect class="bx" x="352" y="110" width="32" height="28"/>
<text class="s mono" x="368" y="128.2" text-anchor="middle">4</text>
<rect class="bx" x="384" y="110" width="32" height="28"/>
<text class="s mono" x="400" y="128.2" text-anchor="middle">1</text>
<rect class="bxa" x="320" y="138" width="32" height="28"/>
<text class="s mono" x="336" y="156.2" text-anchor="middle">3</text>
<rect class="bx" x="352" y="138" width="32" height="28"/>
<text class="s mono" x="368" y="156.2" text-anchor="middle">5</text>
<rect class="bx" x="384" y="138" width="32" height="28"/>
<text class="s mono" x="400" y="156.2" text-anchor="middle">2</text>
<rect class="bxa" x="320" y="166" width="32" height="28"/>
<text class="s mono" x="336" y="184.2" text-anchor="middle">1</text>
<rect class="bx" x="352" y="166" width="32" height="28"/>
<text class="s mono" x="368" y="184.2" text-anchor="middle">3</text>
<rect class="bx" x="384" y="166" width="32" height="28"/>
<text class="s mono" x="400" y="184.2" text-anchor="middle">5</text>
<rect class="bxa" x="320" y="194" width="32" height="28"/>
<text class="s mono" x="336" y="212.2" text-anchor="middle">4</text>
<rect class="bx" x="352" y="194" width="32" height="28"/>
<text class="s mono" x="368" y="212.2" text-anchor="middle">2</text>
<rect class="bx" x="384" y="194" width="32" height="28"/>
<text class="s mono" x="400" y="212.2" text-anchor="middle">4</text>
<text class="s mono" x="40" y="214">ratings (3, 4)</text>
<text class="s mono ac" x="40" y="232">strides (16, 4)</text>
<text class="s mono" x="320" y="242">ratings.T (4, 3)</text>
<text class="s mono ac" x="320" y="260">strides (4, 16)</text>
<text class="s ac" x="243" y="150" text-anchor="middle">swap strides</text>
<path class="la" d="M182,160 H312" marker-end="url(#b0103db)"/>
<text class="s ok" x="40" y="266">a view: no copy</text>
</svg>
<figcaption>Transpose reads the same 12 numbers with swapped strides; nothing is copied.</figcaption>
</figure>

Transpose = free. Zero cost. Metadata change. Subtle consequence: transposed array no longer C-contiguous — rows not laid out consecutively. Some operations slower because CPU cache can't predict memory access pattern.

## Broadcasting from Scratch

Understanding strides → see how broadcasting works without copying data.

Recommendation engine: 3×4 ratings matrix. Want to center each user's ratings — subtract their mean. Common preprocessing step.

```python
user_means = ratings.mean(axis=1, keepdims=True)
print(user_means.shape)  # (3, 1)
print(user_means)
# [[3.25],
#  [3.5 ],
#  [3.  ]]

centered = ratings - user_means
print(centered.shape)  # (3, 4) — it worked. But how?
```

Subtracted `(3, 1)` from `(3, 4)` → got `(3, 4)`. NumPy "broadcast" means across columns. Behaved *as if* `(3, 1)` means repeated 4 times to become `(3, 4)`, but never copied data. Internally, set stride along axis 1 to zero — "move to next column → don't move in memory." Same number, read four times.

Broadcasting rules: applied from rightmost dimension, working left. Compare shapes dim by dim from right. Two dims compatible if: equal, or one is 1. Neither → `ValueError`. Fewer dimensions → pad shape with 1s on left.

Trace our example:

```python
# ratings shape:     (3, 4)
# user_means shape:  (3, 1)
#
# Rightmost dim: 4 vs 1 → 1 stretches to 4 ✓
# Next dim:      3 vs 3 → equal ✓
# Result shape:  (3, 4)
```

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="ratings 3 by 4 minus user_means 3 by 1. The single column 3.25, 3.5, 3.0 is read four times with stride 0. The result centered is 3 by 4."><title>ratings 3 by 4 minus user_means 3 by 1. The single column 3.25, 3.5, 3.0 is read four times with stride 0. The result centered is 3 by 4.</title><desc>The (3, 1) column is reused along axis 1 with stride 0, so no copy is made.</desc>
<text class="s mono" x="16" y="24">ratings (3, 4)</text>
<text class="s mono" x="232" y="24">user_means (3, 1)</text>
<rect class="bx" x="16" y="34" width="44" height="30"/>
<text class="s mono" x="38" y="53.2" text-anchor="middle">5</text>
<rect class="bx" x="60" y="34" width="44" height="30"/>
<text class="s mono" x="82" y="53.2" text-anchor="middle">3</text>
<rect class="bx" x="104" y="34" width="44" height="30"/>
<text class="s mono" x="126" y="53.2" text-anchor="middle">1</text>
<rect class="bx" x="148" y="34" width="44" height="30"/>
<text class="s mono" x="170" y="53.2" text-anchor="middle">4</text>
<rect class="bx" x="16" y="64" width="44" height="30"/>
<text class="s mono" x="38" y="83.2" text-anchor="middle">4</text>
<rect class="bx" x="60" y="64" width="44" height="30"/>
<text class="s mono" x="82" y="83.2" text-anchor="middle">5</text>
<rect class="bx" x="104" y="64" width="44" height="30"/>
<text class="s mono" x="126" y="83.2" text-anchor="middle">3</text>
<rect class="bx" x="148" y="64" width="44" height="30"/>
<text class="s mono" x="170" y="83.2" text-anchor="middle">2</text>
<rect class="bx" x="16" y="94" width="44" height="30"/>
<text class="s mono" x="38" y="113.2" text-anchor="middle">1</text>
<rect class="bx" x="60" y="94" width="44" height="30"/>
<text class="s mono" x="82" y="113.2" text-anchor="middle">2</text>
<rect class="bx" x="104" y="94" width="44" height="30"/>
<text class="s mono" x="126" y="113.2" text-anchor="middle">5</text>
<rect class="bx" x="148" y="94" width="44" height="30"/>
<text class="s mono" x="170" y="113.2" text-anchor="middle">4</text>
<text class="l" x="212" y="85" text-anchor="middle">−</text>
<rect class="bxa" x="232" y="34" width="44" height="30"/>
<text class="s mono" x="254" y="53.2" text-anchor="middle">3.25</text>
<rect class="bx dash" x="276" y="34" width="44" height="30"/>
<text class="s m" x="298" y="53.2" text-anchor="middle">3.25</text>
<rect class="bx dash" x="320" y="34" width="44" height="30"/>
<text class="s m" x="342" y="53.2" text-anchor="middle">3.25</text>
<rect class="bx dash" x="364" y="34" width="44" height="30"/>
<text class="s m" x="386" y="53.2" text-anchor="middle">3.25</text>
<rect class="bxa" x="232" y="64" width="44" height="30"/>
<text class="s mono" x="254" y="83.2" text-anchor="middle">3.5</text>
<rect class="bx dash" x="276" y="64" width="44" height="30"/>
<text class="s m" x="298" y="83.2" text-anchor="middle">3.5</text>
<rect class="bx dash" x="320" y="64" width="44" height="30"/>
<text class="s m" x="342" y="83.2" text-anchor="middle">3.5</text>
<rect class="bx dash" x="364" y="64" width="44" height="30"/>
<text class="s m" x="386" y="83.2" text-anchor="middle">3.5</text>
<rect class="bxa" x="232" y="94" width="44" height="30"/>
<text class="s mono" x="254" y="113.2" text-anchor="middle">3.0</text>
<rect class="bx dash" x="276" y="94" width="44" height="30"/>
<text class="s m" x="298" y="113.2" text-anchor="middle">3.0</text>
<rect class="bx dash" x="320" y="94" width="44" height="30"/>
<text class="s m" x="342" y="113.2" text-anchor="middle">3.0</text>
<rect class="bx dash" x="364" y="94" width="44" height="30"/>
<text class="s m" x="386" y="113.2" text-anchor="middle">3.0</text>
<text class="s ac" x="414" y="58">stride 0</text>
<text class="s ac" x="414" y="76">same</text>
<text class="s ac" x="414" y="94">number</text>
<text class="s ac" x="414" y="112">read 4×</text>
<text class="l" x="16" y="160">=</text>
<text class="s mono" x="40" y="160">centered (3, 4)</text>
<rect class="bxo" x="40" y="170" width="56" height="30"/>
<text class="s mono" x="68" y="189.2" text-anchor="middle">1.75</text>
<rect class="bxo" x="96" y="170" width="56" height="30"/>
<text class="s mono" x="124" y="189.2" text-anchor="middle">−0.25</text>
<rect class="bxo" x="152" y="170" width="56" height="30"/>
<text class="s mono" x="180" y="189.2" text-anchor="middle">−2.25</text>
<rect class="bxo" x="208" y="170" width="56" height="30"/>
<text class="s mono" x="236" y="189.2" text-anchor="middle">0.75</text>
<rect class="bxo" x="40" y="200" width="56" height="30"/>
<text class="s mono" x="68" y="219.2" text-anchor="middle">0.5</text>
<rect class="bxo" x="96" y="200" width="56" height="30"/>
<text class="s mono" x="124" y="219.2" text-anchor="middle">1.5</text>
<rect class="bxo" x="152" y="200" width="56" height="30"/>
<text class="s mono" x="180" y="219.2" text-anchor="middle">−0.5</text>
<rect class="bxo" x="208" y="200" width="56" height="30"/>
<text class="s mono" x="236" y="219.2" text-anchor="middle">−1.5</text>
<rect class="bxo" x="40" y="230" width="56" height="30"/>
<text class="s mono" x="68" y="249.2" text-anchor="middle">−2.0</text>
<rect class="bxo" x="96" y="230" width="56" height="30"/>
<text class="s mono" x="124" y="249.2" text-anchor="middle">−1.0</text>
<rect class="bxo" x="152" y="230" width="56" height="30"/>
<text class="s mono" x="180" y="249.2" text-anchor="middle">2.0</text>
<rect class="bxo" x="208" y="230" width="56" height="30"/>
<text class="s mono" x="236" y="249.2" text-anchor="middle">1.0</text>
<text class="s m" x="282" y="186">dims from right:</text>
<text class="s mono" x="282" y="206">4 vs 1 → 4</text>
<text class="s mono" x="282" y="226">3 vs 3 → 3</text>
<text class="s mono ok" x="282" y="246">result (3, 4)</text>
<text class="s m" x="16" y="278">shapes must be equal or 1, compared from the right</text>
</svg>
<figcaption>The (3, 1) column is reused along axis 1 with stride 0, so no copy is made.</figcaption>
</figure>

Another example — add "movie popularity bonus" to each column. 1D array of four bonuses, one per movie:

```python
bonus = np.array([0.5, 0.0, 0.2, 0.1])   # shape (4,)
adjusted = ratings + bonus

# ratings shape:  (3, 4)
# bonus shape:    (4,)    → padded to (1, 4)
#
# Rightmost dim: 4 vs 4 → equal ✓
# Next dim:      3 vs 1 → 1 stretches to 3 ✓
# Result shape:  (3, 4)
```

Bonus array treated as if leading dimension of 1, stretched to 3 rows. No loop. No copy. One C operation.

Danger: shapes `(1000, 1)` and `(1, 5000)` are broadcast-compatible. Both dimensions are 1, both stretch. Result = `(1000, 5000)` — five million elements from two small arrays. Silently allocates gigabytes when someone forgets `keepdims=True`.

Print shapes before any binary operation: `print(a.shape, b.shape)`. Single most effective NumPy debugging habit.

## Why NumPy Is Fast — Assembly Line Under the Hood

"Runs in C" and "no Python loop" — let's make concrete. Speed difference isn't 2× or 5× — often 100×+. Reason goes deeper than "C faster than Python."

Python `for` loop over list = craftsman hand-building each item. Every number: look up variable in dict, check type, unbox raw value from Python object, do arithmetic, box result into new object, update reference count for GC. Six-seven operations overhead per one addition.

NumPy = assembly line. `a + b` on two arrays → Python makes *one* call into C. C function knows type (no checking — same dtype), knows memory layout (contiguous, predictable), blasts through data in tight loop. Modern CPUs use **SIMD** (Single Instruction, Multiple Data) — add 4-8 float32 values in single CPU cycle. Assembly line doesn't inspect each item. Processes in bulk.

Matrix operations — `A @ B`, `np.linalg.solve`, `np.linalg.svd` — NumPy delegates to **BLAS** (Basic Linear Algebra Subprograms) and **LAPACK**. Libraries optimized for decades, hand-tuned assembly for specific CPU architectures. OpenBLAS and Intel MKL use cache-blocking, multi-threaded execution, instruction-level parallelism no Python code could touch.

Scale up: 10,000 users, 5,000 movies. Want each user's average:

```python
big_ratings = np.random.randn(10000, 5000).astype(np.float32)

# The Python loop way
def mean_loop(X):
    result = np.empty(X.shape[0])
    for i in range(X.shape[0]):
        total = 0.0
        for j in range(X.shape[1]):
            total += X[i, j]
        result[i] = total / X.shape[1]
    return result

# The NumPy way
means = big_ratings.mean(axis=1)

# The loop takes ~15 seconds. NumPy takes ~5 milliseconds.
# That's a 3000× difference. Not a typo.
```

Gap from all three layers stacking: no interpreter overhead, cache-friendly memory access on contiguous block, SIMD processing multiple values at once. Python loop hits none. NumPy hits all three.

Practical design principle: `for` loop over array elements in NumPy = almost certainly wrong. Express computation as operations on whole arrays — **vectorization**. Not because elegant (though is), because only way to access fast path.

## Reshaping and Stride Connection

Understanding strides → reshaping becomes transparent. `.reshape()` tries to find new strides making same flat memory look like different shape. Succeeds → returns view (zero cost). Can't (data not contiguous right way) → copies.

```python
# Our ratings: shape (3, 4), strides (16, 4)
flat = ratings.reshape(12)      # shape (12,), strides (4,)
print(np.shares_memory(flat, ratings))  # True — same data, new strides

# Reshape to (4, 3)
reshaped = ratings.reshape(4, 3)  # shape (4, 3), strides (12, 4)
print(np.shares_memory(reshaped, ratings))  # True — still a view
```

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="The same 12 numbers, numbered 0 to 11 in memory. reshape(12) reads them with stride 4. reshape(3, 4) groups them in rows of 4 with strides 16 and 4. reshape(4, 3) groups them in rows of 3 with strides 12 and 4."><title>The same 12 numbers, numbered 0 to 11 in memory. reshape(12) reads them with stride 4. reshape(3, 4) groups them in rows of 4 with strides 16 and 4. reshape(4, 3) groups them in rows of 3 with strides 12 and 4.</title><desc>Reshape keeps the flat order and only picks new strides, so the result is a view.</desc>
<text class="s mono" x="16" y="24">reshape(12): strides (4,)</text>
<rect class="bx" x="36" y="32" width="34" height="28"/>
<text class="s mono" x="53" y="50.2" text-anchor="middle">0</text>
<rect class="bx" x="70" y="32" width="34" height="28"/>
<text class="s mono" x="87" y="50.2" text-anchor="middle">1</text>
<rect class="bx" x="104" y="32" width="34" height="28"/>
<text class="s mono" x="121" y="50.2" text-anchor="middle">2</text>
<rect class="bx" x="138" y="32" width="34" height="28"/>
<text class="s mono" x="155" y="50.2" text-anchor="middle">3</text>
<rect class="bx" x="172" y="32" width="34" height="28"/>
<text class="s mono" x="189" y="50.2" text-anchor="middle">4</text>
<rect class="bx" x="206" y="32" width="34" height="28"/>
<text class="s mono" x="223" y="50.2" text-anchor="middle">5</text>
<rect class="bx" x="240" y="32" width="34" height="28"/>
<text class="s mono" x="257" y="50.2" text-anchor="middle">6</text>
<rect class="bx" x="274" y="32" width="34" height="28"/>
<text class="s mono" x="291" y="50.2" text-anchor="middle">7</text>
<rect class="bx" x="308" y="32" width="34" height="28"/>
<text class="s mono" x="325" y="50.2" text-anchor="middle">8</text>
<rect class="bx" x="342" y="32" width="34" height="28"/>
<text class="s mono" x="359" y="50.2" text-anchor="middle">9</text>
<rect class="bx" x="376" y="32" width="34" height="28"/>
<text class="s mono" x="393" y="50.2" text-anchor="middle">10</text>
<rect class="bx" x="410" y="32" width="34" height="28"/>
<text class="s mono" x="427" y="50.2" text-anchor="middle">11</text>
<text class="s mono" x="16" y="100">reshape(3, 4)</text>
<rect class="bxa" x="40" y="110" width="34" height="26"/>
<text class="s mono" x="57" y="127.2" text-anchor="middle">0</text>
<rect class="bxa" x="74" y="110" width="34" height="26"/>
<text class="s mono" x="91" y="127.2" text-anchor="middle">1</text>
<rect class="bxa" x="108" y="110" width="34" height="26"/>
<text class="s mono" x="125" y="127.2" text-anchor="middle">2</text>
<rect class="bxa" x="142" y="110" width="34" height="26"/>
<text class="s mono" x="159" y="127.2" text-anchor="middle">3</text>
<rect class="bx" x="40" y="136" width="34" height="26"/>
<text class="s mono" x="57" y="153.2" text-anchor="middle">4</text>
<rect class="bx" x="74" y="136" width="34" height="26"/>
<text class="s mono" x="91" y="153.2" text-anchor="middle">5</text>
<rect class="bx" x="108" y="136" width="34" height="26"/>
<text class="s mono" x="125" y="153.2" text-anchor="middle">6</text>
<rect class="bx" x="142" y="136" width="34" height="26"/>
<text class="s mono" x="159" y="153.2" text-anchor="middle">7</text>
<rect class="bxa" x="40" y="162" width="34" height="26"/>
<text class="s mono" x="57" y="179.2" text-anchor="middle">8</text>
<rect class="bxa" x="74" y="162" width="34" height="26"/>
<text class="s mono" x="91" y="179.2" text-anchor="middle">9</text>
<rect class="bxa" x="108" y="162" width="34" height="26"/>
<text class="s mono" x="125" y="179.2" text-anchor="middle">10</text>
<rect class="bxa" x="142" y="162" width="34" height="26"/>
<text class="s mono" x="159" y="179.2" text-anchor="middle">11</text>
<text class="s mono ac" x="16" y="210">strides (16, 4)</text>
<text class="s mono" x="264" y="100">reshape(4, 3)</text>
<rect class="bxa" x="280" y="110" width="34" height="26"/>
<text class="s mono" x="297" y="127.2" text-anchor="middle">0</text>
<rect class="bxa" x="314" y="110" width="34" height="26"/>
<text class="s mono" x="331" y="127.2" text-anchor="middle">1</text>
<rect class="bxa" x="348" y="110" width="34" height="26"/>
<text class="s mono" x="365" y="127.2" text-anchor="middle">2</text>
<rect class="bx" x="280" y="136" width="34" height="26"/>
<text class="s mono" x="297" y="153.2" text-anchor="middle">3</text>
<rect class="bx" x="314" y="136" width="34" height="26"/>
<text class="s mono" x="331" y="153.2" text-anchor="middle">4</text>
<rect class="bx" x="348" y="136" width="34" height="26"/>
<text class="s mono" x="365" y="153.2" text-anchor="middle">5</text>
<rect class="bxa" x="280" y="162" width="34" height="26"/>
<text class="s mono" x="297" y="179.2" text-anchor="middle">6</text>
<rect class="bxa" x="314" y="162" width="34" height="26"/>
<text class="s mono" x="331" y="179.2" text-anchor="middle">7</text>
<rect class="bxa" x="348" y="162" width="34" height="26"/>
<text class="s mono" x="365" y="179.2" text-anchor="middle">8</text>
<rect class="bx" x="280" y="188" width="34" height="26"/>
<text class="s mono" x="297" y="205.2" text-anchor="middle">9</text>
<rect class="bx" x="314" y="188" width="34" height="26"/>
<text class="s mono" x="331" y="205.2" text-anchor="middle">10</text>
<rect class="bx" x="348" y="188" width="34" height="26"/>
<text class="s mono" x="365" y="205.2" text-anchor="middle">11</text>
<text class="s mono ac" x="264" y="236">strides (12, 4)</text>
<text class="s ok" x="16" y="264">all three: shares_memory = True</text>
<text class="s m" x="16" y="284">reshape(-1, 2) → 12 / 2 = 6 rows</text>
</svg>
<figcaption>Reshape keeps the flat order and only picks new strides, so the result is a view.</figcaption>
</figure>

`-1` shorthand: NumPy computes one dimension for you. `ratings.reshape(-1, 2)` = "give 2 columns, figure out rows." Divides total elements (12) by 2 → 6 rows. Essential when you know one dimension but other depends on data size — batching.

`np.newaxis` (literally `None`) adds dimension of size 1 by inserting stride of 0. Tool for making broadcasting work when shapes don't line up.

```python
# user_means has shape (3,) — we need (3, 1) for broadcasting
user_means = ratings.mean(axis=1)          # shape (3,)
user_means_col = user_means[:, np.newaxis]  # shape (3, 1)
# Now we can subtract: (3, 4) - (3, 1) → (3, 4)
centered = ratings - user_means_col
```

`keepdims=True` does same thing inline — `ratings.mean(axis=1, keepdims=True)` directly gives shape `(3, 1)` instead of `(3,)`. Use `keepdims` almost always. Makes broadcasting intention explicit, avoids newaxis dance.

Subtlety: `.reshape()` returns view. `.flatten()` always returns copy. `.ravel()` returns view when can, copy when must. Want guaranteed independence → `.flatten()`. Want speed → `.ravel()`.

`.T` — transpose — swaps strides. 2D = rows-to-columns. Higher dims: `.transpose(2, 0, 1)` specifies axis order. Converting image formats: `(height, width, channels)` → `(channels, height, width)` = single `.transpose(2, 0, 1)` — zero copy, instant.

## einsum — Universal Tensor Language

`np.einsum` expresses transpose, batch matrix multiply, trace, outer product — each in single call.

Einstein summation: label each axis of each input tensor with letter. Letters in output → kept. Letters only in input → summed over. That's entire language.

Dot product between Alice's and Bob's ratings — similarity measure:

```python
alice = ratings[0]   # shape (4,)
bob = ratings[1]      # shape (4,)

# The familiar way
similarity = np.dot(alice, bob)   # 39.0

# The einsum way
similarity = np.einsum('i,i->', alice, bob)   # 39.0
```

Read subscript: both inputs have axis `i`. Output (after `->`) has no axes → `i` gets summed over. Multiply corresponding elements, sum. = dot product.

All pairwise similarities — 3×3 matrix where `[a, b]` = dot product of user `a` with user `b`:

```python
# The matmul way
sim_matrix = ratings @ ratings.T   # (3, 4) @ (4, 3) → (3, 3)

# The einsum way
sim_matrix = np.einsum('ik,jk->ij', ratings, ratings)   # (3, 3)
```

String: first array axes `i`, `k`. Second array axes `j`, `k`. Output keeps `i`, `j`, sums over `k`. = matrix multiplication — einsum makes contraction axis explicit. No mental tracking of transpose dimensions.

Where einsum becomes essential: batch operations. Embeddings for batch of sequences, need attention scores — dot product of every query with every key, separately per batch item:

```python
Q = np.random.randn(8, 10, 64).astype(np.float32)   # (batch, seq_len, d_model)
K = np.random.randn(8, 10, 64).astype(np.float32)

# Without einsum: transpose K, then batch matmul
scores = np.matmul(Q, K.transpose(0, 2, 1))   # (8, 10, 10)

# With einsum
scores = np.einsum('bid,bjd->bij', Q, K)   # (8, 10, 10)
```

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Q has shape 8, 10, 64 with letters b i d. K has shape 8, 10, 64 with letters b j d. The output scores has shape 8, 10, 10 with letters b i j. The letter d is only in the inputs, so it is summed."><title>Q has shape 8, 10, 64 with letters b i d. K has shape 8, 10, 64 with letters b j d. The output scores has shape 8, 10, 10 with letters b i j. The letter d is only in the inputs, so it is summed.</title><desc>In 'bid,bjd-&gt;bij' the letter d is missing from the output, so it is summed; b, i, j stay.</desc>
<text class="s m" x="16" y="22">8 stacked slices (one per batch b)</text>
<rect class="bx" x="28" y="46" width="128" height="44" rx="2"/>
<rect class="bx" x="24" y="50" width="128" height="44" rx="2"/>
<rect class="bxa" x="20" y="54" width="128" height="44" rx="2"/>
<text class="s" x="84" y="80.2" text-anchor="middle">10 × 64</text>
<rect class="bx" x="202" y="46" width="128" height="44" rx="2"/>
<rect class="bx" x="198" y="50" width="128" height="44" rx="2"/>
<rect class="bxa" x="194" y="54" width="128" height="44" rx="2"/>
<text class="s" x="258" y="80.2" text-anchor="middle">10 × 64</text>
<rect class="bx" x="388" y="46" width="52" height="44" rx="2"/>
<rect class="bx" x="384" y="50" width="52" height="44" rx="2"/>
<rect class="bxa" x="380" y="54" width="52" height="44" rx="2"/>
<text class="s" x="406" y="80.2" text-anchor="middle">10×10</text>
<text class="l" x="174" y="82" text-anchor="middle">·</text>
<text class="l" x="358" y="82" text-anchor="middle">→</text>
<text class="s mono" x="84" y="124" text-anchor="middle">Q (8, 10, 64)</text>
<text class="mono ok" x="63" y="146">b</text>
<text class="mono ok" x="79.8" y="146">i</text>
<text class="mono wa" x="96.6" y="146">d</text>
<text class="s mono" x="258" y="124" text-anchor="middle">K (8, 10, 64)</text>
<text class="mono ok" x="237" y="146">b</text>
<text class="mono ok" x="253.8" y="146">j</text>
<text class="mono wa" x="270.6" y="146">d</text>
<text class="s mono" x="406" y="124" text-anchor="middle">scores (8, 10, 10)</text>
<text class="mono ok" x="385" y="146">b</text>
<text class="mono ok" x="401.8" y="146">i</text>
<text class="mono ok" x="418.6" y="146">j</text>
<text class="mono" x="16" y="184">scores[b,i,j] = Σ_d Q[b,i,d] · K[b,j,d]</text>
<text class="s wa" x="16" y="208">d: in inputs, not in output → summed</text>
<text class="s ok" x="16" y="228">b, i, j: in output → kept</text>
</svg>
<figcaption>In 'bid,bjd-&gt;bij' the letter d is missing from the output, so it is summed; b, i, j stay.</figcaption>
</figure>

Einsum says exactly what we mean: for each batch `b`, dot product of query position `i` with key position `j`, summing over model dimension `d`. No transposing, no worrying about axis swaps. Letters *are* documentation.

When einsum faster vs equivalent to `@`: simple matrix multiplies → `@` delegates to BLAS more directly. Complex multi-axis contractions with batch dims → einsum can be faster (avoids intermediate arrays). `optimize=True` flag helps find efficient contraction orderings.

## Production Patterns and Gotchas

Gap between "can use NumPy" and "can use NumPy in production without burning compute money." Patterns learned hard way.

**Cast dtypes early.** NumPy defaults to `float64`. ML frameworks use `float32`. `(100000, 768)` embedding in float64 = 587 MB; float32 = 293 MB. Compounds across every operation, intermediate array, gradient. Cast on ingest: `X = np.array(data, dtype=np.float32)`.

```python
# Don't:
X = np.array(data)               # float64 by default
X = X.astype(np.float32)          # wasteful — allocated float64 first, then copied

# Do:
X = np.array(data, dtype=np.float32)   # right from the start
```

**Never grow arrays in loop.** Every `np.append()` or `np.concatenate()` inside loop allocates new array, copies everything. For `n` iterations = O(n²). Collect in Python list, convert once at end.

```python
# This is O(n²) and will destroy your performance:
result = np.array([])
for x in stream:
    result = np.append(result, process(x))

# This is O(n):
results = []
for x in stream:
    results.append(process(x))
result = np.array(results, dtype=np.float32)
```

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="Left: np.append copies the whole array each step, so step k copies k values and the total is about n squared over 2. Right: list append adds one value each step, then np.array copies the n values once."><title>Left: np.append copies the whole array each step, so step k copies k values and the total is about n squared over 2. Right: list append adds one value each step, then np.array copies the n values once.</title><desc>np.append re-copies everything each step; a list plus one np.array at the end copies once.</desc>
<text class="h" x="16" y="22">np.append in loop</text>
<rect class="bxw" x="24" y="155" width="20" height="15"/>
<rect class="bxw" x="48" y="140" width="20" height="30"/>
<rect class="bxw" x="72" y="125" width="20" height="45"/>
<rect class="bxw" x="96" y="110" width="20" height="60"/>
<rect class="bxw" x="120" y="95" width="20" height="75"/>
<rect class="bxw" x="144" y="80" width="20" height="90"/>
<rect class="bxw" x="168" y="65" width="20" height="105"/>
<rect class="bxw" x="192" y="50" width="20" height="120"/>
<line class="ln" x1="16" y1="170" x2="220" y2="170"/>
<text class="s m" x="16" y="190">step 1 … n: copy k values</text>
<text class="s wa" x="16" y="212">1+2+…+n ≈ n²/2 copies</text>
<text class="wa" x="16" y="234">O(n²)</text>
<line class="gr" x1="240" y1="8" x2="240" y2="236"/>
<text class="h" x="256" y="22">list, then np.array</text>
<rect class="bx" x="264" y="162" width="16" height="8"/>
<rect class="bx" x="284" y="162" width="16" height="8"/>
<rect class="bx" x="304" y="162" width="16" height="8"/>
<rect class="bx" x="324" y="162" width="16" height="8"/>
<rect class="bx" x="344" y="162" width="16" height="8"/>
<rect class="bx" x="364" y="162" width="16" height="8"/>
<rect class="bx" x="384" y="162" width="16" height="8"/>
<rect class="bx" x="404" y="162" width="16" height="8"/>
<rect class="bxo" x="436" y="50" width="24" height="120"/>
<text class="s ok" x="448" y="42" text-anchor="middle">n</text>
<line class="ln" x1="256" y1="170" x2="468" y2="170"/>
<text class="s m" x="256" y="190">n appends, then one copy</text>
<text class="s ok" x="256" y="212">about 2n work in total</text>
<text class="ok" x="256" y="234">O(n)</text>
</svg>
<figcaption>np.append re-copies everything each step; a list plus one np.array at the end copies once.</figcaption>
</figure>

**In-place operations when possible.** `a += b` modifies in place. `a = a + b` creates new array, points `a` at it, old one → GC. Large arrays in tight loops → allocation overhead adds up.

**Boolean masks compose.** Combine masks with `&` (and), `|` (or), `~` (not) before applying — rather than filtering multiple times.

```python
# Filter to confident positive predictions
mask = (predictions > 0.9) & (labels == 1)
selected = X[mask]   # one copy, one filter

# Not this — two intermediate arrays:
step1 = X[predictions > 0.9]      # copy
step2 = step1[labels_subset == 1]   # another copy
```

**Understand contiguity.** After transpose or non-trivial slice → array may not be C-contiguous. BLAS expects contiguous data; NumPy silently copies before calling BLAS. Repeated matrix ops on transposed data → call `np.ascontiguousarray()` once up front.

**Random numbers: modern API.** Legacy `np.random.seed(42)` sets global state — any imported library could read/write it, making experiments non-reproducible. Modern: create local generator.

```python
rng = np.random.default_rng(seed=42)
batch = rng.choice(dataset, size=256, replace=False)
noise = rng.normal(0, 0.1, size=(256, 768))
```

`default_rng` uses PCG64 algorithm — statistically better than old Mersenne Twister, state is local to that object. Pass `rng` through code → randomness fully controlled and reproducible.

**Memory-mapped arrays for datasets exceeding RAM.** `np.memmap` creates array backed by file on disk. Only accessed pages loaded into memory. 50 GB dataset → work as if normal array, OS handles paging.

```python
mmap = np.memmap('embeddings.dat', dtype=np.float32,
                  mode='r', shape=(10_000_000, 768))
batch = mmap[1000:2000]   # only loads these 1000 rows from disk
```

## Recall
1. What are the four ingredients of every ndarray?
2. For a `(3, 4)` `float32` array with strides `(16, 4)`, how does NumPy find element `[1, 2]`?
3. Which kinds of indexing give a view, and which give a copy?
4. How does broadcasting "stretch" a `(3, 1)` array to `(3, 4)` without copying data?
5. What are the broadcasting rules for two shapes?
6. In `np.einsum('ik,jk->ij', A, B)`, which axis is summed and why?
7. Why should you avoid `np.append()` inside a loop?

<details><summary>Answers</summary>

1. Data pointer, shape, dtype, strides.
2. Start at the base address and jump `1 × 16 + 2 × 4 = 24` bytes. No search, direct computation.
3. Basic slicing (colons, integers) gives a view. Fancy indexing (a list of indices) and boolean masking give copies.
4. NumPy sets the stride along axis 1 to zero, so it reads the same number four times.
5. Compare dimensions from the rightmost one, moving left. Two dims are compatible if equal or one is 1. A shape with fewer dims is padded with 1s on the left. Otherwise `ValueError`.
6. `k` is summed, because it appears in the inputs but not in the output. Letters in the output (`i`, `j`) are kept.
7. Each call allocates a new array and copies everything, so `n` iterations cost O(n²). Collect in a Python list and convert once at the end.

</details>

## Related on BackpropBytes
- [Why arrays: vectorization](../learn/20-why-arrays-vectorization.html)
- [Anatomy of an ndarray](../learn/21-anatomy-of-an-ndarray.html)
- [Reshaping and indexing](../learn/22-reshaping-and-indexing.html)
- [Broadcasting](../learn/23-broadcasting.html)
- [einsum and tensor contractions](../learn/24-einsum-and-tensor-contractions.html)
- [Production gotchas](../learn/25-production-gotchas.html)

# 198 — Dynamic arrays and amortized appends

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A **dynamic array** is "a random access, variable-size list data structure that allows elements to be added or removed" — the structure behind Python's `list`, Java's `ArrayList`, C++'s `std::vector`. The single question this item answers is: *why is `append` O(1) when the occasional resize looks like it takes O(n)?* The answer is **amortized analysis**, and the proof is a **geometric series**.

### Two sizes, one structure

A dynamic array has two numbers that are easy to confuse:
- **logical size** (length) — "the number of elements used by the dynamic array contents"
- **physical size** (capacity) — "the size of the underlying array," i.e. "the maximum possible size without relocating data."

You append into the reserved space between logical size and capacity. When logical size hits capacity, the next append triggers a resize: allocate a bigger array, copy all existing elements, write the new one. The copy is O(n) for that one append. That is the whole problem.

<figure class="dg">
<svg viewBox="0 0 440 318" role="img" aria-label="Top: an array with size 5 and capacity 8, so the next append writes into a free slot. Bottom: when size equals capacity 8, the next append makes a new array of capacity 16, copies all 8 items and writes the new item in slot 8."><title>Top: an array with size 5 and capacity 8, so the next append writes into a free slot. Bottom: when size equals capacity 8, the next append makes a new array of capacity 16, copies all 8 items and writes the new item in slot 8.</title><desc>Appends fill the spare slots for free; only when size reaches capacity does one append pay to copy everything into a bigger array.</desc>
<defs><marker id="d197a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="220" y="22" text-anchor="middle">Size, capacity, and a resize</text>
<text class="s" x="30" y="50">size 5, capacity 8: room for 3 more</text>
<rect class="bxa" x="30" y="58" width="24" height="26"/>
<rect class="bxa" x="54" y="58" width="24" height="26"/>
<rect class="bxa" x="78" y="58" width="24" height="26"/>
<rect class="bxa" x="102" y="58" width="24" height="26"/>
<rect class="bxa" x="126" y="58" width="24" height="26"/>
<rect class="gr" x="150" y="58" width="24" height="26"/>
<rect class="gr" x="174" y="58" width="24" height="26"/>
<rect class="gr" x="198" y="58" width="24" height="26"/>
<path class="la" d="M30,96 H148"/>
<text class="s ac" x="90" y="112" text-anchor="middle">size</text>
<path class="ln" d="M30,122 H222"/>
<text class="s m" x="126" y="138" text-anchor="middle">capacity</text>
<text class="s ok" x="236" y="76">append here: O(1)</text>
<text class="s" x="30" y="170">size 8 = capacity 8, append one more:</text>
<rect class="bxa" x="30" y="178" width="24" height="26"/>
<rect class="bxa" x="54" y="178" width="24" height="26"/>
<rect class="bxa" x="78" y="178" width="24" height="26"/>
<rect class="bxa" x="102" y="178" width="24" height="26"/>
<rect class="bxa" x="126" y="178" width="24" height="26"/>
<rect class="bxa" x="150" y="178" width="24" height="26"/>
<rect class="bxa" x="174" y="178" width="24" height="26"/>
<rect class="bxa" x="198" y="178" width="24" height="26"/>
<text class="s wa" x="236" y="196">full</text>
<rect class="bxa" x="30" y="262" width="24" height="26"/>
<rect class="bxa" x="54" y="262" width="24" height="26"/>
<rect class="bxa" x="78" y="262" width="24" height="26"/>
<rect class="bxa" x="102" y="262" width="24" height="26"/>
<rect class="bxa" x="126" y="262" width="24" height="26"/>
<rect class="bxa" x="150" y="262" width="24" height="26"/>
<rect class="bxa" x="174" y="262" width="24" height="26"/>
<rect class="bxa" x="198" y="262" width="24" height="26"/>
<rect class="bxo" x="222" y="262" width="24" height="26"/>
<rect class="gr" x="246" y="262" width="24" height="26"/>
<rect class="gr" x="270" y="262" width="24" height="26"/>
<rect class="gr" x="294" y="262" width="24" height="26"/>
<rect class="gr" x="318" y="262" width="24" height="26"/>
<rect class="gr" x="342" y="262" width="24" height="26"/>
<rect class="gr" x="366" y="262" width="24" height="26"/>
<rect class="gr" x="390" y="262" width="24" height="26"/>
<path class="lw dash" d="M42,206 L42,260" marker-end="url(#d197a)"/>
<path class="lw dash" d="M114,206 L114,260" marker-end="url(#d197a)"/>
<path class="lw dash" d="M210,206 L210,260" marker-end="url(#d197a)"/>
<text class="s wa" x="236" y="236">copy all 8: O(n) once</text>
<text class="s ok" x="284" y="306" text-anchor="middle">new item</text>
<path class="lo" d="M234,294 V290"/>
<text class="s m" x="30" y="306">new array, capacity 16</text>
</svg>
<figcaption>Appends fill the spare slots for free; only when size reaches capacity does one append pay to copy everything into a bigger array.</figcaption>
</figure>

### Why it is amortized O(1) anyway: geometric expansion

The fix is to **over-allocate**. Instead of growing by 1, the array grows by a constant factor (the *growth factor*, usually a ≈ 2 in textbooks). The key insight: **the capacities form a geometric progression.** After n appends, the total cost of all the resizes is the sum of a geometric series:

1 + 2 + 4 + 8 + … + 2^(log n) = 2·(2^(log n) − 1) ≈ 2n = O(n).

<figure class="dg">
<svg viewBox="0 0 460 308" role="img" aria-label="Bar chart of the cost of appends 1 to 16 into an array that doubles from capacity 1. Every append costs 1 write; appends 2, 3, 5 and 9 also copy 1, 2, 4 and 8 items. The total is 31, an average of about 1.9 per append."><title>Bar chart of the cost of appends 1 to 16 into an array that doubles from capacity 1. Every append costs 1 write; appends 2, 3, 5 and 9 also copy 1, 2, 4 and 8 items. The total is 31, an average of about 1.9 per append.</title><desc>Copies happen only at appends 2, 3, 5 and 9 and double each time, so they add up to less than n and the average stays near 2.</desc>
<text class="h" x="230" y="22" text-anchor="middle">Cost of 16 appends, doubling from 1</text>
<path class="ln" d="M50,214 H408"/>
<path class="ln" d="M50,214 V58"/>
<path class="ln" d="M46,214 h4"/>
<text class="s m" x="42" y="218" text-anchor="end">0</text>
<path class="ln" d="M46,166 h4"/>
<text class="s m" x="42" y="170" text-anchor="end">3</text>
<path class="ln" d="M46,118 h4"/>
<text class="s m" x="42" y="122" text-anchor="end">6</text>
<path class="ln" d="M46,70 h4"/>
<text class="s m" x="42" y="74" text-anchor="end">9</text>
<rect class="bxa" x="54" y="198" width="14" height="16"/>
<text class="s m" x="61" y="230" text-anchor="middle">1</text>
<rect class="bxa" x="76" y="198" width="14" height="16"/>
<rect class="bxw" x="76" y="182" width="14" height="16"/>
<text class="s wa" x="83" y="176" text-anchor="middle">+1</text>
<text class="s m" x="83" y="230" text-anchor="middle">2</text>
<rect class="bxa" x="98" y="198" width="14" height="16"/>
<rect class="bxw" x="98" y="166" width="14" height="32"/>
<text class="s wa" x="105" y="160" text-anchor="middle">+2</text>
<text class="s m" x="105" y="230" text-anchor="middle">3</text>
<rect class="bxa" x="120" y="198" width="14" height="16"/>
<rect class="bxa" x="142" y="198" width="14" height="16"/>
<rect class="bxw" x="142" y="134" width="14" height="64"/>
<text class="s wa" x="149" y="128" text-anchor="middle">+4</text>
<text class="s m" x="149" y="230" text-anchor="middle">5</text>
<rect class="bxa" x="164" y="198" width="14" height="16"/>
<rect class="bxa" x="186" y="198" width="14" height="16"/>
<rect class="bxa" x="208" y="198" width="14" height="16"/>
<rect class="bxa" x="230" y="198" width="14" height="16"/>
<rect class="bxw" x="230" y="70" width="14" height="128"/>
<text class="s wa" x="237" y="64" text-anchor="middle">+8</text>
<text class="s m" x="237" y="230" text-anchor="middle">9</text>
<rect class="bxa" x="252" y="198" width="14" height="16"/>
<rect class="bxa" x="274" y="198" width="14" height="16"/>
<rect class="bxa" x="296" y="198" width="14" height="16"/>
<rect class="bxa" x="318" y="198" width="14" height="16"/>
<rect class="bxa" x="340" y="198" width="14" height="16"/>
<rect class="bxa" x="362" y="198" width="14" height="16"/>
<rect class="bxa" x="384" y="198" width="14" height="16"/>
<text class="s m" x="391" y="230" text-anchor="middle">16</text>
<path class="la dash" d="M50,183 H402"/>
<text class="s ac" x="406" y="177" text-anchor="end">avg ≈ 1.9</text>
<text class="s m" x="226" y="248" text-anchor="middle">append number</text>
<rect class="bxa" x="20" y="262" width="14" height="12"/>
<text class="s" x="40" y="272">write: 1 each</text>
<rect class="bxw" x="170" y="262" width="14" height="12"/>
<text class="s" x="190" y="272">copy at resize</text>
<text class="s" x="230" y="296" text-anchor="middle">16 writes + copies 1+2+4+8 = 15 → total 31 ≈ 2n</text>
</svg>
<figcaption>Copies happen only at appends 2, 3, 5 and 9 and double each time, so they add up to less than n and the average stays near 2.</figcaption>
</figure>

Add the O(1) cost of each of the n normal appends, and the total is still O(n), so the **average (amortized) cost per append is O(1)**. The Wikipedia article states it precisely: "As *n* elements are inserted, the capacities form a geometric progression. Expanding the array by any constant proportion *a* ensures that inserting *n* elements takes O(*n*) time overall, meaning that each insertion takes amortized constant time." The dynamic-array article adds the space side of the trade-off: for growth factor *a*, "the average time per insertion is about *a*/(*a*−1)" but "the number of wasted cells is bounded above by (*a*−1)*n*" — so a larger factor wastes more memory but the time is still amortized constant; textbooks use *a* = 2 for clean analysis.

The **naive counterexample** is important to keep in mind: "Naïve resizable arrays — also called 'the worst implementation' — keep the allocated size exactly big enough for all the data it contains, perhaps by calling realloc for each and every item added to the array. They don't waste any memory, but appending to the end of the array always takes Θ(*n*) time." So the amortized O(1) is *not* free — it is bought by wasting up to O(n) memory. That is the space-time trade-off you will name when you say "a dynamic array is O(1) amortized."

### Hysteresis: shrinking without thrashing

Growing is easy; shrinking is where the subtle bug hides. If the array shrinks by the same factor it grew by, a pattern of append/pop/append/pop will resize forever (grow, shrink, grow, shrink — O(n) work every time). The fix is **hysteresis**: shrink only when size drops below a threshold *strictly smaller than 1/a* of the capacity, creating a "stable band." The dynamic-array article: "the threshold must be strictly smaller than 1/*a* in order to provide hysteresis (provide a stable band to avoid repeatedly growing and shrinking) and support mixed sequences of insertions and removals with amortized constant cost."

<figure class="dg">
<svg viewBox="0 0 460 380" role="img" aria-label="Two step charts of capacity over six operations alternating append and pop, starting from a full array of 8. If the array shrinks as soon as size is half the capacity, the capacity jumps 16, 8, 16, 8 and every operation copies 8 items. If it shrinks only below a quarter, the capacity stays 16 after the first copy."><title>Two step charts of capacity over six operations alternating append and pop, starting from a full array of 8. If the array shrinks as soon as size is half the capacity, the capacity jumps 16, 8, 16, 8 and every operation copies 8 items. If it shrinks only below a quarter, the capacity stays 16 after the first copy.</title><desc>With growth ×2, shrinking at exactly half makes every append and pop copy the array; a lower shrink threshold leaves a stable band where nothing is copied.</desc>
<text class="h" x="230" y="22" text-anchor="middle">append, pop, append, pop at the edge</text>
<text class="s" x="20" y="50">shrink as soon as size ≤ half: thrash</text>
<path class="ln" d="M60,162 H420"/>
<text class="s m" x="52" y="126" text-anchor="end">8</text>
<path class="gr dash" d="M60,122 H420"/>
<text class="s m" x="52" y="86" text-anchor="end">16</text>
<path class="gr dash" d="M60,82 H420"/>
<path class="lw" d="M60,82 120,82 L120,122 180,122 L180,82 240,82 L240,122 300,122 L300,82 360,82 L360,122 420,122"/>
<text class="s wa" x="90" y="74" text-anchor="middle">copy 8</text>
<text class="s wa" x="150" y="114" text-anchor="middle">copy 8</text>
<text class="s wa" x="210" y="74" text-anchor="middle">copy 8</text>
<text class="s wa" x="270" y="114" text-anchor="middle">copy 8</text>
<text class="s wa" x="330" y="74" text-anchor="middle">copy 8</text>
<text class="s wa" x="390" y="114" text-anchor="middle">copy 8</text>
<text class="s m" x="90" y="178" text-anchor="middle">append</text>
<text class="s m" x="150" y="178" text-anchor="middle">pop</text>
<text class="s m" x="210" y="178" text-anchor="middle">append</text>
<text class="s m" x="270" y="178" text-anchor="middle">pop</text>
<text class="s m" x="330" y="178" text-anchor="middle">append</text>
<text class="s m" x="390" y="178" text-anchor="middle">pop</text>
<text class="s" x="20" y="210">shrink only below a quarter: stable</text>
<path class="ln" d="M60,322 H420"/>
<text class="s m" x="52" y="286" text-anchor="end">8</text>
<path class="gr dash" d="M60,282 H420"/>
<text class="s m" x="52" y="246" text-anchor="end">16</text>
<path class="gr dash" d="M60,242 H420"/>
<path class="lo" d="M60,242 120,242 L120,242 180,242 L180,242 240,242 L240,242 300,242 L300,242 360,242 L360,242 420,242"/>
<text class="s wa" x="90" y="234" text-anchor="middle">copy 8</text>
<text class="s m" x="90" y="338" text-anchor="middle">append</text>
<text class="s m" x="150" y="338" text-anchor="middle">pop</text>
<text class="s m" x="210" y="338" text-anchor="middle">append</text>
<text class="s m" x="270" y="338" text-anchor="middle">pop</text>
<text class="s m" x="330" y="338" text-anchor="middle">append</text>
<text class="s m" x="390" y="338" text-anchor="middle">pop</text>
<text class="s m" x="20" y="368">line = capacity; size goes 9, 8, 9, 8 …</text>
</svg>
<figcaption>With growth ×2, shrinking at exactly half makes every append and pop copy the array; a lower shrink threshold leaves a stable band where nothing is copied.</figcaption>
</figure>

### The real code: CPython's ~1.125 factor

The textbook says "double it," but real Python does not double. The CPython source (`Objects/listobject.c`, `py_list_resize`) over-allocates by the formula:

```
new_allocated = newsize + (newsize >> 3) + 6      # 1/8 of size, padded to multiple of 4
```

`newsize >> 3` is `newsize // 8`, so the growth factor is **~1.125**, not 2.0. The code comments literally spell out the growth pattern: **"0, 4, 8, 16, 24, 32, 40, 52, 64, 76, ..."** — a ~1.125× growth with alignment padding, not a pure doubling. And the *reason* is documented in a comment: "The over-allocation is mild, but is enough to give linear-time amortized behavior over a long sequence of appends()." The shrinking side implements hysteresis: "Do not overallocate if the new size is closer to overallocated size than to the old size" — so Python keeps the slack buffer rather than reallocating smaller, avoiding the grow/shrink thrash. The fast path (append into existing slack) is "a few instructions"; only the slow path (no slack) reallocates. This is the theory (geometric series) and the method (amortized analysis) made concrete.

<figure class="dg">
<svg viewBox="0 0 470 296" role="img" aria-label="Step chart of capacity against size from 0 to 70 items. A doubling array jumps 4, 8, 16, 32, 64, 128. CPython lists step 4, 8, 16, 24, 32, 40, 52, 64, 76, staying much closer to the size line, so less space is wasted."><title>Step chart of capacity against size from 0 to 70 items. A doubling array jumps 4, 8, 16, 32, 64, 128. CPython lists step 4, 8, 16, 24, 32, 40, 52, 64, 76, staying much closer to the size line, so less space is wasted.</title><desc>CPython grows in smaller steps than doubling, so the gap between capacity and size (wasted slots) stays small, yet appends are still amortized O(1).</desc>
<text class="h" x="235" y="22" text-anchor="middle">Capacity as a list grows</text>
<path class="ln" d="M56,250 H412"/>
<path class="ln" d="M56,250 V46.0"/>
<path class="ln" d="M52,250 h4"/>
<text class="s m" x="48" y="254" text-anchor="end">0</text>
<path class="ln" d="M52,202 h4"/>
<text class="s m" x="48" y="206" text-anchor="end">32</text>
<path class="ln" d="M52,154 h4"/>
<text class="s m" x="48" y="158" text-anchor="end">64</text>
<path class="ln" d="M52,106 h4"/>
<text class="s m" x="48" y="110" text-anchor="end">96</text>
<path class="ln" d="M52,58 h4"/>
<text class="s m" x="48" y="62" text-anchor="end">128</text>
<path class="ln" d="M56,250 v5"/>
<text class="s m" x="56" y="268" text-anchor="middle">0</text>
<path class="ln" d="M156,250 v5"/>
<text class="s m" x="156" y="268" text-anchor="middle">20</text>
<path class="ln" d="M256,250 v5"/>
<text class="s m" x="256" y="268" text-anchor="middle">40</text>
<path class="ln" d="M356,250 v5"/>
<text class="s m" x="356" y="268" text-anchor="middle">60</text>
<text class="s m" x="231" y="286" text-anchor="middle">size (items appended)</text>
<text class="s m" x="14" y="46">capacity</text>
<path class="gr" d="M56,250 L406,145"/>
<text class="s m" x="331" y="187.5" text-anchor="middle">size</text>
<path class="lw dash" d="M56,244 61,244 L61,244 66,244 L66,244 71,244 L71,244 76,244 L76,238 81,238 L81,238 86,238 L86,238 91,238 L91,238 96,238 L96,226 101,226 L101,226 106,226 L106,226 111,226 L111,226 116,226 L116,226 121,226 L121,226 126,226 L126,226 131,226 L131,226 136,226 L136,202 141,202 L141,202 146,202 L146,202 151,202 L151,202 156,202 L156,202 161,202 L161,202 166,202 L166,202 171,202 L171,202 176,202 L176,202 181,202 L181,202 186,202 L186,202 191,202 L191,202 196,202 L196,202 201,202 L201,202 206,202 L206,202 211,202 L211,202 216,202 L216,154 221,154 L221,154 226,154 L226,154 231,154 L231,154 236,154 L236,154 241,154 L241,154 246,154 L246,154 251,154 L251,154 256,154 L256,154 261,154 L261,154 266,154 L266,154 271,154 L271,154 276,154 L276,154 281,154 L281,154 286,154 L286,154 291,154 L291,154 296,154 L296,154 301,154 L301,154 306,154 L306,154 311,154 L311,154 316,154 L316,154 321,154 L321,154 326,154 L326,154 331,154 L331,154 336,154 L336,154 341,154 L341,154 346,154 L346,154 351,154 L351,154 356,154 L356,154 361,154 L361,154 366,154 L366,154 371,154 L371,154 376,154 L376,58 381,58 L381,58 386,58 L386,58 391,58 L391,58 396,58 L396,58 401,58 L401,58 406,58"/>
<path class="la" d="M56,244 61,244 L61,244 66,244 L66,244 71,244 L71,244 76,244 L76,238 81,238 L81,238 86,238 L86,238 91,238 L91,238 96,238 L96,226 101,226 L101,226 106,226 L106,226 111,226 L111,226 116,226 L116,226 121,226 L121,226 126,226 L126,226 131,226 L131,226 136,226 L136,214 141,214 L141,214 146,214 L146,214 151,214 L151,214 156,214 L156,214 161,214 L161,214 166,214 L166,214 171,214 L171,214 176,214 L176,202 181,202 L181,202 186,202 L186,202 191,202 L191,202 196,202 L196,202 201,202 L201,202 206,202 L206,202 211,202 L211,202 216,202 L216,190 221,190 L221,190 226,190 L226,190 231,190 L231,190 236,190 L236,190 241,190 L241,190 246,190 L246,190 251,190 L251,190 256,190 L256,172 261,172 L261,172 266,172 L266,172 271,172 L271,172 276,172 L276,172 281,172 L281,172 286,172 L286,172 291,172 L291,172 296,172 L296,172 301,172 L301,172 306,172 L306,172 311,172 L311,172 316,172 L316,154 321,154 L321,154 326,154 L326,154 331,154 L331,154 336,154 L336,154 341,154 L341,154 346,154 L346,154 351,154 L351,154 356,154 L356,154 361,154 L361,154 366,154 L366,154 371,154 L371,154 376,154 L376,136 381,136 L381,136 386,136 L386,136 391,136 L391,136 396,136 L396,136 401,136 L401,136 406,136"/>
<text class="s wa" x="410" y="62">×2</text>
<text class="s ac" x="410" y="140">CPython</text>
<text class="s ac" x="410" y="156">≈×1.125</text>
<text class="s ac" x="66" y="70">CPython steps: 4, 8, 16, 24,</text>
<text class="s ac" x="66" y="86">32, 40, 52, 64, 76</text>
</svg>
<figcaption>CPython grows in smaller steps than doubling, so the gap between capacity and size (wasted slots) stays small, yet appends are still amortized O(1).</figcaption>
</figure>

## Deep reads

### Source 1: Wikipedia — "Dynamic array"
**URL:** https://en.wikipedia.org/wiki/Dynamic_array
- "a dynamic array... is a random access, variable-size list data structure that allows elements to be added or removed."
- "The number of elements used by the dynamic array contents is its *logical size* or *length*, while the size of the underlying array is called the dynamic array's *physical size* or *capacity*."
- "To avoid incurring the cost of resizing many times, dynamic arrays resize by a large amount, such as doubling in size."
- "As *n* elements are inserted, the capacities form a geometric progression... Expanding the array by any constant proportion *a* ensures that inserting *n* elements takes O(*n*) time overall, meaning that each insertion takes amortized constant time."
- "For growth factor *a*, the average time per insertion operation is about *a*/(*a*−1), while the number of wasted cells is bounded above by (*a*−1)*n*."
- Growth-factor table: Python PyListObject ≈ 1.125 (n + (n >> 3)); Java ArrayList = 1.5; Rust Vec = 2; Go slices = 1.25–2.
- "Naïve resizable arrays... keep the allocated size exactly big enough... appending to the end of the array always takes Θ(*n*) time."
- "In languages like Python or Java... the dynamic array generally will not store the actual data, but rather it will store references... the many advantages of the cache-friendliness of this data structure are lost."

### Source 2: Wikipedia — "Amortized analysis"
**URL:** https://en.wikipedia.org/wiki/Amortized_analysis
- "Aggregate analysis determines the upper bound T(*n*) on the total cost of a sequence of *n* operations, then calculates the amortized cost to be T(*n*) / *n*."
- "The accounting method... assigns to each operation an *amortized cost* which may differ from its actual cost... Because the credit is required to be non-negative, the amortized cost is an upper bound on the actual cost."
- "The potential method... where the saved credit is computed as a function (the 'potential') of the state of the data structure. The amortized cost is the immediate cost plus the change in potential."
- **Dynamic array example:** "the times for steps that scale the array add in a geometric series... the constant times for each remaining push also add to [n]. Therefore the average time per push operation is [O(1)]."
- "Dynamic arrays are a common example when teaching amortized analysis."

### Source 3: CPython Objects/listobject.c
**URL:** https://raw.githubusercontent.com/python/cpython/main/Objects/listobject.c
- Growth formula: `new_allocated = ((size_t)newsize + (newsize >> 3) + 6) & ~(size_t)3;`
- Comment: "The over-allocation is mild, but is enough to give linear-time amortized behavior over a long sequence of appends()."
- Comment: "The growth pattern is: 0, 4, 8, 16, 24, 32, 40, 52, 64, 76, ..."
- Hysteresis: "Do not overallocate if the new size is closer to overallocated size than to the old size."
- Fast path: "Always inlining list_resize() makes the fast path a few instructions."

## The single fact

**A dynamic array appends in amortized O(1) because it over-allocates by a constant factor (geometric expansion), so the total cost of all resizes over n appends is a geometric series summing to O(n); the price is up to O(n) wasted memory, and a hysteresis threshold (shrink only below <1/a of capacity) keeps grow/shrink from thrashing; Python specifically grows by ~1.125 (newsize + newsize//8 + 6), not 2, to cut the wasted-space cost.**

## What is still missing

- A hand-worked numeric example: start with capacity 4, append 32 elements, trace the capacities (4→8→16→32) and show the sum 4+8+16+32 = 62 ≈ 2·32 = O(n). (Lab work, not report text.)
- The potential-function derivation in full (potential = capacity − size) — CLRS §11.1 / §17.3; the two Wikipedia notes state the result but not the full potential math.
- The linked-list comparison (why you *don't* always pick a linked list — index access Θ(n) for linked list vs. Θ(1) for dynamic array, but mid-insertion Θ(n) vs. Θ(1)).
- The next item: 199 "Prefix sums and difference arrays".

## Next targets

- Item 199: "Prefix sums and difference arrays"
